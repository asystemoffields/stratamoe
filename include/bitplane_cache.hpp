#pragma once
// StrataMoE v2 Dual-Pool Suffix-First Gated-CRF Bitplane Slab Cache + Elastic OS Memory Governor
//
// Manages two 4 KiB-aligned mmap arenas with strict prefix invariant (P0 => P1 => Base):
//   - Pool A (Base 2-bit frames: Scales + hi2, 1.773 MiB/exp on Gemma 4 26B)
//   - Pool B (Single-plane Suffix frames: P1 or P0, 0.711 MiB/plane on Gemma 4 26B)
//
// Key Properties:
//   1. Unbiased xorshift64 sampling (immune to gcd(n, stride) resonance bugs).
//   2. Suffix-First eviction: sheds P0 (4b->3b, 16.78 dB) before P1 (3b->2b, 9.47 dB) before Base.
//   3. Gated-CRF utility score (frequency + 4x router-gate weight with exponential decay).
//   4. Zero-copy slab-swap promotion from transient O_DIRECT READV buffers into Pool A / Pool B.
//   5. Suffix-First Elastic OS Memory Governor: releases Pool B suffix frames via madvise(MADV_DONTNEED)
//      first when Linux MemAvailable drops below reserve_mib, keeping Base hit rate intact!

#include "expert_cache.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace stratamoe {

class BitplaneCache {
public:
    static constexpr int32_t INVALID_SLOT = -1;

    struct ExpertState {
        int32_t  base_slab = INVALID_SLOT; // Pool A slab index
        int32_t  p1_slab   = INVALID_SLOT; // Pool B slab index (requires base_slab >= 0)
        int32_t  p0_slab   = INVALID_SLOT; // Pool B slab index (requires p1_slab >= 0)
        float    crf_score = 0.0f;         // Gated-CRF utility (router-weight-boosted EMA)
        uint64_t last_step = 0;
        uint32_t pin_count = 0;
    };

    struct LookupResult {
        int32_t base_slab = INVALID_SLOT;
        int32_t p1_slab   = INVALID_SLOT;
        int32_t p0_slab   = INVALID_SLOT;
        void*   base_ptr  = nullptr;
        void*   p1_ptr    = nullptr;
        void*   p0_ptr    = nullptr;
        uint8_t cached_depth = 0; // 0 = miss, 2 = Base, 3 = Base+P1, 4 = Base+P1+P0
    };

    BitplaneCache() = default;
    ~BitplaneCache() { destroy(); }

    bool init(uint32_t n_layers,
              uint32_t n_experts,
              size_t base_bytes,
              size_t plane_bytes,
              uint32_t total_cache_mib,
              float base_ratio = 0.65f,
              uint32_t transient_experts = 64,
              uint64_t os_reserve_mib = 900,
              bool exact_coupled = false) {
        destroy();
        n_layers_       = n_layers;
        n_experts_      = n_experts;
        base_bytes_     = (base_bytes  + 4095ULL) & ~4095ULL;
        plane_bytes_    = plane_bytes ? ((plane_bytes + 4095ULL) & ~4095ULL) : 0;
        os_reserve_mib_ = os_reserve_mib;
        exact_coupled_  = exact_coupled;

        uint32_t total_keys  = n_layers * n_experts;
        uint64_t total_bytes = (uint64_t)total_cache_mib * 1048576ULL;
        if (plane_bytes_ == 0) {
            // Pure RAW v3 mode (e.g. IQ4_XS / Q3_K / Q5_K): allocate 100% of cache budget to Pool A!
            max_base_slots_   = std::min<uint32_t>(total_keys, std::max<uint32_t>(16, (uint32_t)(total_bytes / base_bytes_)));
            max_suffix_slots_ = 0;
        } else {
            uint64_t base_budget = (uint64_t)((double)total_bytes * (double)std::clamp(base_ratio, 0.30f, 0.88f));
            max_base_slots_      = std::min<uint32_t>(total_keys, std::max<uint32_t>(16, (uint32_t)(base_budget / base_bytes_)));
            uint64_t used_base_b = (uint64_t)max_base_slots_ * base_bytes_;
            uint64_t suff_budget = (total_bytes > used_base_b) ? (total_bytes - used_base_b) : 0;
            max_suffix_slots_    = std::min<uint32_t>(total_keys * 2, std::max<uint32_t>(16, (uint32_t)(suff_budget / plane_bytes_)));
        }

        active_base_limit_   = max_base_slots_;
        active_suffix_limit_ = max_suffix_slots_;

        meta_.assign(total_keys, ExpertState{});

        // Pool A: persistent Base cache + transient DMA Base slabs
        uint32_t tot_a = max_base_slots_ + transient_experts;
        arena_a_bytes_ = (size_t)tot_a * base_bytes_;
        arena_a_ = strata_vm_alloc(arena_a_bytes_);
        if (!arena_a_) return false;

        pool_a_ptrs_.resize(tot_a);
        for (uint32_t i = 0; i < tot_a; ++i) {
            pool_a_ptrs_[i] = (uint8_t*)arena_a_ + (size_t)i * base_bytes_;
            if (i < transient_experts) free_trans_a_.push_back((int32_t)i);
            else free_cache_a_.push_back((int32_t)i);
        }

        // Pool B: persistent Suffix (P1/P0) cache + transient DMA Suffix slabs (skipped if pure RAW!)
        if (plane_bytes_ > 0) {
            uint32_t trans_b = transient_experts * 2;
            uint32_t tot_b = max_suffix_slots_ + trans_b;
            arena_b_bytes_ = (size_t)tot_b * plane_bytes_;
            arena_b_ = strata_vm_alloc(arena_b_bytes_);
            if (!arena_b_) { destroy(); return false; }

            pool_b_ptrs_.resize(tot_b);
            for (uint32_t i = 0; i < tot_b; ++i) {
                pool_b_ptrs_[i] = (uint8_t*)arena_b_ + (size_t)i * plane_bytes_;
                if (i < trans_b) free_trans_b_.push_back((int32_t)i);
                else free_cache_b_.push_back((int32_t)i);
            }
        }
        return true;
    }

    void destroy() {
        if (arena_a_) { strata_vm_free(arena_a_, arena_a_bytes_); arena_a_ = nullptr; }
        if (arena_b_) { strata_vm_free(arena_b_, arena_b_bytes_); arena_b_ = nullptr; }
        pool_a_ptrs_.clear(); pool_b_ptrs_.clear();
        free_cache_a_.clear(); free_trans_a_.clear();
        free_cache_b_.clear(); free_trans_b_.clear();
        cached_base_keys_.clear(); cached_p1_keys_.clear(); cached_p0_keys_.clear();
        meta_.clear();
        current_step_     = 0;
        next_decay_step_  = 32;
        next_gov_step_    = 8;
        last_shrink_step_ = 0;
        has_shrunk_       = false;
    }

    inline uint32_t make_key(uint32_t layer, uint32_t expert) const {
        return layer * n_experts_ + expert;
    }

    void begin_step(uint64_t step) {
        current_step_ = step;
        if (step >= next_decay_step_) {
            for (auto& m : meta_) m.crf_score *= 0.88f;
            next_decay_step_ = ((step / 32ULL) + 1ULL) * 32ULL;
        }
        if (step >= next_gov_step_) {
            enforce_memory_governor();
            next_gov_step_ = ((step / 8ULL) + 1ULL) * 8ULL;
        }
    }

    inline void observe(uint32_t layer, uint32_t expert, float router_prob) {
        auto& m = meta_[make_key(layer, expert)];
        m.crf_score += 1.0f + 4.0f * router_prob;
        m.last_step = current_step_;
    }

    inline void record_miss_ewma(bool base_missed) {
        ewma_miss_rate_ = 0.992f * ewma_miss_rate_ + 0.008f * (base_missed ? 1.0f : 0.0f);
    }

    inline float ewma_miss_rate() const { return ewma_miss_rate_; }
    inline bool base_is_full() const { return cached_base_keys_.size() >= active_base_limit_; }
    inline bool is_hot_candidate(uint32_t layer, uint32_t expert) const {
        if (!base_is_full()) return true;
        return meta_[make_key(layer, expert)].crf_score >= evict_floor_a_ * 0.90f;
    }

    // Lookup and pin whatever bitplanes (0, 2, 3, or 4) are currently resident in Pool A + Pool B
    LookupResult lookup_and_pin(uint32_t layer, uint32_t expert) {
        LookupResult r;
        auto& m = meta_[make_key(layer, expert)];
        if (m.base_slab != INVALID_SLOT) {
            m.pin_count++;
            base_hits_++;
            r.base_slab = m.base_slab;
            r.base_ptr  = pool_a_ptrs_[m.base_slab];
            r.cached_depth = 2;
            if (m.p1_slab != INVALID_SLOT) {
                r.p1_slab = m.p1_slab;
                r.p1_ptr  = pool_b_ptrs_[m.p1_slab];
                r.cached_depth = 3;
                if (m.p0_slab != INVALID_SLOT) {
                    r.p0_slab = m.p0_slab;
                    r.p0_ptr  = pool_b_ptrs_[m.p0_slab];
                    r.cached_depth = 4;
                }
            }
            record_miss_ewma(false);
            return r;
        }
        base_misses_++;
        record_miss_ewma(true);
        return r;
    }

    void unpin(uint32_t layer, uint32_t expert) {
        auto& m = meta_[make_key(layer, expert)];
        if (m.pin_count > 0) m.pin_count--;
    }

    // Read-only peek for PATH B prefill cache-skip (returns full b=4 pointers, or Base-only for RAW layers!)
    bool peek_full_b4(uint32_t layer, uint32_t expert,
                      const void** out_base, const void** out_p1, const void** out_p0,
                      bool need_suffix = true) const {
        const auto& m = meta_[make_key(layer, expert)];
        if (m.base_slab == INVALID_SLOT) return false;
        if (need_suffix && (m.p1_slab == INVALID_SLOT || m.p0_slab == INVALID_SLOT)) return false;
        *out_base = pool_a_ptrs_[m.base_slab];
        *out_p1   = (m.p1_slab != INVALID_SLOT) ? pool_b_ptrs_[m.p1_slab] : nullptr;
        *out_p0   = (m.p0_slab != INVALID_SLOT) ? pool_b_ptrs_[m.p0_slab] : nullptr;
        return true;
    }

    int32_t acquire_transient_base(void** out_ptr) {
        if (free_trans_a_.empty()) return INVALID_SLOT;
        int32_t s = free_trans_a_.back(); free_trans_a_.pop_back();
        *out_ptr = pool_a_ptrs_[s];
        return s;
    }
    int32_t acquire_transient_suffix(void** out_ptr) {
        if (free_trans_b_.empty()) return INVALID_SLOT;
        int32_t s = free_trans_b_.back(); free_trans_b_.pop_back();
        *out_ptr = pool_b_ptrs_[s];
        return s;
    }

    // Zero-copy promote newly DMA-fetched Base / P1 / P0 transient slabs into Pool A / Pool B!
    // Maintains strict prefix invariant: P0 admitted only if P1 resident; P1 admitted only if Base resident!
    void finish_transient_and_maybe_admit(uint32_t layer, uint32_t expert,
                                          int32_t trans_base, int32_t trans_p1, int32_t trans_p0) {
        uint32_t key = make_key(layer, expert);
        auto& m = meta_[key];

        // 1. Base admission (Pool A)
        if (trans_base != INVALID_SLOT) {
            if (m.base_slab != INVALID_SLOT || active_base_limit_ == 0) {
                free_trans_a_.push_back(trans_base);
            } else if (cached_base_keys_.size() < active_base_limit_ && !free_cache_a_.empty()) {
                int32_t empty_a = free_cache_a_.back(); free_cache_a_.pop_back();
                m.base_slab = trans_base;
                cached_base_keys_.push_back(key);
                free_trans_a_.push_back(empty_a);
                admissions_++;
            } else if (!cached_base_keys_.empty()) {
                int32_t vpos = sample_victim(cached_base_keys_, evict_floor_a_);
                if (vpos >= 0 && m.crf_score > util_of(cached_base_keys_[vpos]) * 1.02f) {
                    uint32_t vkey = cached_base_keys_[vpos];
                    auto& vm = meta_[vkey];
                    // Enforce prefix invariant: drop victim's P0 & P1 first!
                    release_suffix_for_key(vkey);
                    int32_t vslab = vm.base_slab;
                    vm.base_slab = INVALID_SLOT;
                    m.base_slab = trans_base;
                    cached_base_keys_[vpos] = key;
                    free_trans_a_.push_back(vslab);
                    admissions_++;
                    evictions_++;
                } else {
                    free_trans_a_.push_back(trans_base);
                    rejections_++;
                }
            } else {
                free_trans_a_.push_back(trans_base);
            }
        }

        // 2. P1 admission (Pool B) — ONLY if Base is now resident!
        if (trans_p1 != INVALID_SLOT) {
            if (m.base_slab == INVALID_SLOT || m.p1_slab != INVALID_SLOT || active_suffix_limit_ == 0) {
                free_trans_b_.push_back(trans_p1);
            } else {
                admit_suffix_slab(key, trans_p1, /*is_p0=*/false);
            }
        }

        // 3. P0 admission (Pool B) — ONLY if P1 is now resident!
        if (trans_p0 != INVALID_SLOT) {
            if (m.p1_slab == INVALID_SLOT || m.p0_slab != INVALID_SLOT || active_suffix_limit_ == 0) {
                free_trans_b_.push_back(trans_p0);
            } else {
                admit_suffix_slab(key, trans_p0, /*is_p0=*/true);
            }
        }
    }

    // Zero-I/O prefill-to-cache warming directly from sequential prefill ping-pong buffer!
    void admit_from_prefill_buffers(uint32_t layer, uint32_t expert,
                                    const void* base_src, const void* p1_src, const void* p0_src,
                                    bool want_suffix,
                                    size_t copy_base = 0, size_t copy_p1 = 0, size_t copy_p0 = 0) {
        if (active_base_limit_ == 0 || !base_src) return;
        size_t cb  = (copy_base > 0 && copy_base <= base_bytes_)  ? copy_base : base_bytes_;
        size_t cp1 = (copy_p1   > 0 && copy_p1   <= plane_bytes_) ? copy_p1   : plane_bytes_;
        size_t cp0 = (copy_p0   > 0 && copy_p0   <= plane_bytes_) ? copy_p0   : plane_bytes_;
        uint32_t key = make_key(layer, expert);
        auto& m = meta_[key];

        // Admit Base into Pool A if free space or beats victim
        if (m.base_slab == INVALID_SLOT) {
            if (cached_base_keys_.size() < active_base_limit_ && !free_cache_a_.empty()) {
                int32_t s = free_cache_a_.back(); free_cache_a_.pop_back();
                memcpy(pool_a_ptrs_[s], base_src, cb);
                m.base_slab = s;
                cached_base_keys_.push_back(key);
                admissions_++;
            } else if (!cached_base_keys_.empty()) {
                int32_t vpos = sample_victim(cached_base_keys_, evict_floor_a_);
                if (vpos >= 0 && m.crf_score > util_of(cached_base_keys_[vpos]) * 1.10f) {
                    uint32_t vkey = cached_base_keys_[vpos];
                    release_suffix_for_key(vkey);
                    int32_t s = meta_[vkey].base_slab;
                    meta_[vkey].base_slab = INVALID_SLOT;
                    memcpy(pool_a_ptrs_[s], base_src, cb);
                    m.base_slab = s;
                    cached_base_keys_[vpos] = key;
                    admissions_++;
                    evictions_++;
                }
            }
        }

        if (want_suffix && plane_bytes_ > 0 && m.base_slab != INVALID_SLOT && p1_src && cp1 > 0 &&
            m.p1_slab == INVALID_SLOT && suffix_cached_count() < active_suffix_limit_ && !free_cache_b_.empty()) {
            int32_t s1 = free_cache_b_.back(); free_cache_b_.pop_back();
            memcpy(pool_b_ptrs_[s1], p1_src, cp1);
            m.p1_slab = s1;
            cached_p1_keys_.push_back(key);
        }
        if (want_suffix && plane_bytes_ > 0 && m.p1_slab != INVALID_SLOT && p0_src && cp0 > 0 &&
            m.p0_slab == INVALID_SLOT && suffix_cached_count() < active_suffix_limit_ && !free_cache_b_.empty()) {
            int32_t s0 = free_cache_b_.back(); free_cache_b_.pop_back();
            memcpy(pool_b_ptrs_[s0], p0_src, cp0);
            m.p0_slab = s0;
            cached_p0_keys_.push_back(key);
        }
    }

    // Suffix-First Elastic OS Memory Governor: sheds P0 -> P1 -> Base via strata_vm_release_pages
    void enforce_memory_governor() {
        HostMemStatus st = query_host_memory();
        if (st.mem_avail_mib == 0 || base_bytes_ == 0) return;

        if (st.mem_avail_mib < os_reserve_mib_) {
#if defined(_WIN32) || defined(__APPLE__)
            static constexpr uint64_t SHRINK_COOLDOWN_STEPS = 64;
#else
            static constexpr uint64_t SHRINK_COOLDOWN_STEPS = 16;
#endif
            // Cooldown prevents lazy VM reclamation on Windows/macOS (or transient dips on Linux)
            // from ratcheting active_base_limit_ down to 32 slots; bypass if critically low.
            const bool critical_low = (st.mem_avail_mib < (os_reserve_mib_ / 2));
            if (!critical_low && has_shrunk_ && current_step_ >= last_shrink_step_ &&
                (current_step_ - last_shrink_step_) < SHRINK_COOLDOWN_STEPS) {
                return;
            }

            uint64_t deficit = (os_reserve_mib_ - st.mem_avail_mib) * 1048576ULL;
            uint64_t freed = 0;

            if (exact_coupled_) {
                // In exact 4-bit mode, shed complete (Base+P1+P0) tuples together so cache hits never re-read P0!
                uint64_t tuple_b = base_bytes_ + 2 * plane_bytes_;
                uint32_t shed = (uint32_t)((deficit + tuple_b - 1) / tuple_b);
                shed = std::min(shed, (active_base_limit_ > 32) ? (active_base_limit_ - 32) : 0u);
                if (shed > 0) {
                    active_base_limit_ -= shed;
                    shrink_base_to_limit();
                }
            } else {
                // 1. Shed P0 & P1 suffix slabs FIRST (preserves Base hit rate!)
                while (freed < deficit && active_suffix_limit_ > 16) {
                    uint32_t shed = std::min<uint32_t>(16, active_suffix_limit_ - 16);
                    active_suffix_limit_ -= shed;
                    freed += shrink_suffix_to_limit();
                }
                // 2. Only shed Base slabs if OS is STILL below headroom floor
                if (freed < deficit && active_base_limit_ > 32) {
                    uint32_t shed = (uint32_t)((deficit - freed + base_bytes_ - 1) / base_bytes_);
                    shed = std::min(shed, active_base_limit_ - 32);
                    active_base_limit_ -= shed;
                    shrink_base_to_limit();
                }
            }
            last_shrink_step_ = current_step_;
            has_shrunk_ = true;
            governor_shrinks_++;
        } else if (st.mem_avail_mib > os_reserve_mib_ + 384) {
            if (active_base_limit_ < max_base_slots_) {
                active_base_limit_ = std::min(max_base_slots_, active_base_limit_ + 16);
            } else if (active_suffix_limit_ < max_suffix_slots_) {
                active_suffix_limit_ = std::min(max_suffix_slots_, active_suffix_limit_ + 32);
            }
        }
    }

    // Introspection & stats
    double base_hit_rate() const {
        uint64_t t = base_hits_ + base_misses_;
        return t > 0 ? (double)base_hits_ / (double)t : 0.0;
    }
    size_t   base_cached_count()   const { return cached_base_keys_.size(); }
    size_t   p1_cached_count()     const { return cached_p1_keys_.size(); }
    size_t   p0_cached_count()     const { return cached_p0_keys_.size(); }
    size_t   suffix_cached_count() const { return cached_p1_keys_.size() + cached_p0_keys_.size(); }
    uint32_t active_base_limit()   const { return active_base_limit_; }
    uint32_t active_suffix_limit() const { return active_suffix_limit_; }
    uint64_t governor_shrinks()    const { return governor_shrinks_; }

private:
    inline uint64_t next_rand() {
        uint64_t x = rng_;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        rng_ = x;
        return x;
    }

    inline float util_of(uint32_t key) const {
        const auto& m = meta_[key];
        float age = 1.0f / (1.0f + 0.01f * (float)(current_step_ - m.last_step));
        return m.crf_score * (0.7f + 0.3f * age);
    }

    static constexpr size_t VICTIM_SAMPLE_K = 48;

    int32_t sample_victim(const std::vector<uint32_t>& keys, float& floor_ema) {
        if (keys.empty()) return -1;
        int32_t best_pos = -1;
        float min_u = 1e30f;
        const size_t n = keys.size();
        const size_t k = std::min<size_t>(n, VICTIM_SAMPLE_K);
        for (size_t s = 0; s < k; ++s) {
            size_t pos = next_rand() % n;
            uint32_t ck = keys[pos];
            if (meta_[ck].pin_count > 0) continue;
            float u = util_of(ck);
            if (u < min_u) { min_u = u; best_pos = (int32_t)pos; }
        }
        if (best_pos >= 0 && min_u < 1e20f) {
            floor_ema = 0.85f * floor_ema + 0.15f * min_u;
        }
        return best_pos;
    }

    void remove_key_from_vec(std::vector<uint32_t>& vec, uint32_t key) {
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i] == key) {
                vec[i] = vec.back();
                vec.pop_back();
                return;
            }
        }
    }

    void release_suffix_for_key(uint32_t key, bool release_vm = false) {
        auto& m = meta_[key];
        if (m.p0_slab != INVALID_SLOT) {
            if (release_vm) strata_vm_release_pages(pool_b_ptrs_[m.p0_slab], plane_bytes_);
            free_cache_b_.push_back(m.p0_slab);
            m.p0_slab = INVALID_SLOT;
            remove_key_from_vec(cached_p0_keys_, key);
        }
        if (m.p1_slab != INVALID_SLOT) {
            if (release_vm) strata_vm_release_pages(pool_b_ptrs_[m.p1_slab], plane_bytes_);
            free_cache_b_.push_back(m.p1_slab);
            m.p1_slab = INVALID_SLOT;
            remove_key_from_vec(cached_p1_keys_, key);
        }
    }

    // Suffix-First Pool B admission: prefer evicting P0 (4b->3b) before evicting P1 (3b->2b)!
    void admit_suffix_slab(uint32_t key, int32_t trans_slab, bool is_p0) {
        auto& m = meta_[key];
        if (suffix_cached_count() < active_suffix_limit_ && !free_cache_b_.empty()) {
            int32_t empty_b = free_cache_b_.back(); free_cache_b_.pop_back();
            if (is_p0) { m.p0_slab = trans_slab; cached_p0_keys_.push_back(key); }
            else       { m.p1_slab = trans_slab; cached_p1_keys_.push_back(key); }
            free_trans_b_.push_back(empty_b);
            return;
        }

        // First try evicting a weaker P0 entry (degrades victim 4b -> 3b, minimal quality loss!)
        int32_t vpos0 = sample_victim(cached_p0_keys_, evict_floor_b_);
        if (vpos0 >= 0) {
            uint32_t vkey = cached_p0_keys_[vpos0];
            // P1 gets a 1.35x priority bonus over P0 (enforcing Suffix-First!)
            float incoming_eff = is_p0 ? m.crf_score : (m.crf_score * 1.35f);
            if (incoming_eff > util_of(vkey) * 1.02f) {
                int32_t vslab = meta_[vkey].p0_slab;
                meta_[vkey].p0_slab = INVALID_SLOT;
                if (is_p0) {
                    m.p0_slab = trans_slab;
                    cached_p0_keys_[vpos0] = key;
                } else {
                    cached_p0_keys_[vpos0] = cached_p0_keys_.back();
                    cached_p0_keys_.pop_back();
                    m.p1_slab = trans_slab;
                    cached_p1_keys_.push_back(key);
                }
                free_trans_b_.push_back(vslab);
                evictions_++;
                return;
            }
        }

        // Only if admitting P1 (not P0!) and no weaker P0 exists, try evicting an unpinned P1 that has NO P0!
        if (!is_p0 && !cached_p1_keys_.empty()) {
            int32_t best_pos = -1;
            float min_u = 1e30f;
            const size_t n = cached_p1_keys_.size();
            for (size_t s = 0; s < std::min<size_t>(n, VICTIM_SAMPLE_K); ++s) {
                size_t pos = next_rand() % n;
                uint32_t ck = cached_p1_keys_[pos];
                if (meta_[ck].pin_count > 0 || meta_[ck].p0_slab != INVALID_SLOT) continue;
                float u = util_of(ck);
                if (u < min_u) { min_u = u; best_pos = (int32_t)pos; }
            }
            if (best_pos >= 0 && m.crf_score > min_u * 1.02f) {
                uint32_t vkey = cached_p1_keys_[best_pos];
                int32_t vslab = meta_[vkey].p1_slab;
                meta_[vkey].p1_slab = INVALID_SLOT;
                m.p1_slab = trans_slab;
                cached_p1_keys_[best_pos] = key;
                free_trans_b_.push_back(vslab);
                evictions_++;
                return;
            }
        }

        free_trans_b_.push_back(trans_slab);
        rejections_++;
    }

    uint64_t shrink_suffix_to_limit() {
        uint64_t freed = 0;
        while (suffix_cached_count() > active_suffix_limit_) {
            // Shed P0 first, then P1 (without P0)
            if (!cached_p0_keys_.empty()) {
                int32_t vpos = sample_victim(cached_p0_keys_, evict_floor_b_);
                if (vpos < 0) break;
                uint32_t vk = cached_p0_keys_[vpos];
                int32_t sid = meta_[vk].p0_slab;
                meta_[vk].p0_slab = INVALID_SLOT;
                strata_vm_release_pages(pool_b_ptrs_[sid], plane_bytes_);
                free_cache_b_.push_back(sid);
                cached_p0_keys_[vpos] = cached_p0_keys_.back();
                cached_p0_keys_.pop_back();
                freed += plane_bytes_;
                evictions_++;
            } else if (!cached_p1_keys_.empty()) {
                int32_t vpos = sample_victim(cached_p1_keys_, evict_floor_b_);
                if (vpos < 0) break;
                uint32_t vk = cached_p1_keys_[vpos];
                if (meta_[vk].p0_slab != INVALID_SLOT) break;
                int32_t sid = meta_[vk].p1_slab;
                meta_[vk].p1_slab = INVALID_SLOT;
                strata_vm_release_pages(pool_b_ptrs_[sid], plane_bytes_);
                free_cache_b_.push_back(sid);
                cached_p1_keys_[vpos] = cached_p1_keys_.back();
                cached_p1_keys_.pop_back();
                freed += plane_bytes_;
                evictions_++;
            } else {
                break;
            }
        }
        return freed;
    }

    void shrink_base_to_limit() {
        while (cached_base_keys_.size() > active_base_limit_) {
            int32_t vpos = sample_victim(cached_base_keys_, evict_floor_a_);
            if (vpos < 0) break;
            uint32_t vk = cached_base_keys_[vpos];
            release_suffix_for_key(vk, /*release_vm=*/true);
            int32_t sid = meta_[vk].base_slab;
            meta_[vk].base_slab = INVALID_SLOT;
            strata_vm_release_pages(pool_a_ptrs_[sid], base_bytes_);
            free_cache_a_.push_back(sid);
            cached_base_keys_[vpos] = cached_base_keys_.back();
            cached_base_keys_.pop_back();
            evictions_++;
        }
    }

    uint32_t n_layers_ = 0, n_experts_ = 0;
    size_t   base_bytes_ = 0, plane_bytes_ = 0;
    uint32_t max_base_slots_ = 0, max_suffix_slots_ = 0;
    uint32_t active_base_limit_ = 0, active_suffix_limit_ = 0;
    uint64_t os_reserve_mib_ = 900;
    bool     exact_coupled_ = false;

    void*  arena_a_ = nullptr; size_t arena_a_bytes_ = 0;
    void*  arena_b_ = nullptr; size_t arena_b_bytes_ = 0;
    std::vector<void*>       pool_a_ptrs_, pool_b_ptrs_;
    std::vector<int32_t>     free_cache_a_, free_trans_a_;
    std::vector<int32_t>     free_cache_b_, free_trans_b_;
    std::vector<ExpertState> meta_;
    std::vector<uint32_t>    cached_base_keys_, cached_p1_keys_, cached_p0_keys_;

    uint64_t current_step_ = 0;
    uint64_t next_decay_step_ = 32;
    uint64_t next_gov_step_ = 8;
    uint64_t last_shrink_step_ = 0;
    bool     has_shrunk_ = false;
    uint64_t rng_ = 0xD1B54A32D192ED03ULL;
    float    evict_floor_a_ = 2.2f;
    float    evict_floor_b_ = 2.2f;
    float    ewma_miss_rate_ = 0.35f;

    uint64_t base_hits_ = 0, base_misses_ = 0;
    uint64_t admissions_ = 0, evictions_ = 0, rejections_ = 0;
    uint64_t governor_shrinks_ = 0;
};

} // namespace stratamoe
