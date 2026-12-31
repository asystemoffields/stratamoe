#pragma once
// StrataCache: Global Non-Uniform-Layer Scan-Resistant Hot-Expert RAM Cache
// + Zero-Copy Slab-Swap Allocator + Elastic OS Memory-Pressure Governor
//
// Key Design Properties:
//  1. Unified slab pool of 4 KiB-aligned expert buffers shared between:
//       - Stratum 1 (Resident Hot-Expert Cache)
//       - Stratum 2 (Transient O_DIRECT DMA Ring)
//     Promoting a cold DMA-loaded expert into Stratum 1 is a O(1) pointer swap (0 bytes memcpy!).
//  2. Global pool across all L layers -> automatically produces optimal non-uniform per-layer
//     cache quotas based on each layer's empirical Zipf skew.
//  3. Scan-Resistant Frequency-Decayed Admission Filter (W-TinyLFU / EMA utility score):
//     A one-hit-wonder cold expert is NEVER allowed to evict a hot core expert.
//  4. Elastic Memory Governor polls /proc/meminfo MemAvailable and releases slabs back to Linux
//     via madvise(MADV_DONTNEED) whenever OS free headroom drops below reserve_mib, preventing
//     desktop freezes or swap storms on 8 GB laptops.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace stratamoe {

struct HostMemStatus {
    uint64_t mem_total_mib = 0;
    uint64_t mem_avail_mib = 0;
    uint64_t cached_mib    = 0;
    uint64_t swap_used_mib = 0;
};

inline HostMemStatus query_host_memory() {
    HostMemStatus st;
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return st;
    char key[64];
    long val = 0;
    long swap_tot = 0, swap_free = 0;
    while (fscanf(f, "%63s %ld kB\n", key, &val) == 2) {
        if (strcmp(key, "MemTotal:") == 0)     st.mem_total_mib = (uint64_t)val / 1024;
        else if (strcmp(key, "MemAvailable:") == 0) st.mem_avail_mib = (uint64_t)val / 1024;
        else if (strcmp(key, "Cached:") == 0)  st.cached_mib = (uint64_t)val / 1024;
        else if (strcmp(key, "SwapTotal:") == 0) swap_tot = val;
        else if (strcmp(key, "SwapFree:") == 0)  swap_free = val;
    }
    fclose(f);
    st.swap_used_mib = (uint64_t)std::max<long>(0, swap_tot - swap_free) / 1024;
    return st;
}

class StrataCache {
public:
    static constexpr int32_t INVALID_SLOT = -1;

    struct ExpertMeta {
        int32_t  slab_id = INVALID_SLOT; // >= 0 if currently cached in Stratum 1
        bool     is_tier_l = false;      // true if cached slab holds Tier-L Q2_S instead of Tier-H Q4_0
        float    ema_score = 0.0f;       // Exponentially decayed utility (frequency + router weight)
        uint64_t last_step = 0;          // Last token step accessed
        uint32_t pin_count = 0;          // > 0 while actively in-flight or computing
    };

    struct Slab {
        void*    ptr = nullptr;
        int32_t  owner_key = -1;         // (layer * n_experts + expert_id), or -1 if free/transient
        bool     active_backing = true;  // false if released via MADV_DONTNEED by Memory Governor
    };

    StrataCache() = default;
    ~StrataCache() { destroy(); }

    bool init(uint32_t n_layers,
              uint32_t n_experts,
              size_t slab_bytes,
              uint32_t max_cache_slots,
              uint32_t transient_slots = 32,
              uint64_t os_reserve_mib = 768) {
        destroy();
        n_layers_ = n_layers;
        n_experts_ = n_experts;
        slab_bytes_ = (slab_bytes + 4095ULL) & ~4095ULL;
        max_cache_slots_ = max_cache_slots;
        active_cache_limit_ = max_cache_slots;
        transient_slots_ = transient_slots;
        os_reserve_mib_ = os_reserve_mib;

        uint32_t total_experts = n_layers * n_experts;
        meta_.assign(total_experts, ExpertMeta{});

        uint32_t total_slabs = max_cache_slots + transient_slots;
        slabs_.resize(total_slabs);

        // Allocate one contiguous mmap arena so MADV_DONTNEED cleanly returns physical pages
        arena_bytes_ = (size_t)total_slabs * slab_bytes_;
        arena_ = mmap(nullptr, arena_bytes_, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (arena_ == MAP_FAILED) {
            arena_ = nullptr;
            perror("StrataCache: mmap arena");
            return false;
        }
        for (uint32_t i = 0; i < total_slabs; ++i) {
            slabs_[i].ptr = (uint8_t*)arena_ + (size_t)i * slab_bytes_;
            slabs_[i].owner_key = -1;
            slabs_[i].active_backing = true;
            if (i < transient_slots) {
                free_transient_.push_back((int32_t)i);
            } else {
                free_cache_.push_back((int32_t)i);
            }
        }
        return true;
    }

    void destroy() {
        if (arena_) {
            munmap(arena_, arena_bytes_);
            arena_ = nullptr;
        }
        slabs_.clear();
        meta_.clear();
        free_cache_.clear();
        free_transient_.clear();
        cached_keys_.clear();
    }

    inline uint32_t make_key(uint32_t layer, uint32_t expert) const {
        return layer * n_experts_ + expert;
    }

    // Advance logical token step; periodically apply mild multiplicative decay to EMA scores
    void begin_step(uint64_t step) {
        current_step_ = step;
        if (step > 0 && (step % 32) == 0) {
            for (auto& m : meta_) m.ema_score *= 0.85f;
        }
        if (step > 0 && (step % 8) == 0) {
            enforce_memory_governor();
        }
    }

    // Record expert observation (updates frequency/weight EMA even on cache miss!)
    inline void observe(uint32_t layer, uint32_t expert, float router_prob) {
        auto& m = meta_[make_key(layer, expert)];
        m.ema_score += 1.0f + 2.0f * router_prob;
        m.last_step = current_step_;
    }

    // Read-only cache residency check (does not alter hit/miss counters; used by prefetcher)
    inline bool is_cached(uint32_t layer, uint32_t expert) const {
        return meta_[make_key(layer, expert)].slab_id != INVALID_SLOT;
    }

    // Direct pointer to an already-cached Tier-H expert (nullptr if not cached or Tier-L)
    inline const void* peek_cached_tier_h(uint32_t layer, uint32_t expert) const {
        const auto& m = meta_[make_key(layer, expert)];
        if (m.slab_id == INVALID_SLOT || m.is_tier_l) return nullptr;
        return slabs_[m.slab_id].ptr;
    }

    // Admit a full Tier-H record already in RAM (e.g., from sequential prefill buffer) into StrataCache!
    // Enables zero-I/O cache pre-warming during prompt prefill so Token #1 of decode starts warm.
    void admit_from_buffer(uint32_t layer, uint32_t expert, const void* src_buf, size_t bytes) {
        if (active_cache_limit_ == 0 || !src_buf) return;
        uint32_t key = make_key(layer, expert);
        auto& m = meta_[key];
        if (m.slab_id != INVALID_SLOT) return;

        if (cached_keys_.size() < active_cache_limit_ && !free_cache_.empty()) {
            int32_t sid = free_cache_.back();
            free_cache_.pop_back();
            memcpy(slabs_[sid].ptr, src_buf, std::min(bytes, slab_bytes_));
            slabs_[sid].owner_key = (int32_t)key;
            slabs_[sid].active_backing = true;
            m.slab_id = sid;
            m.is_tier_l = false;
            cached_keys_.push_back(key);
            admissions_++;
            return;
        }

        if (cached_keys_.empty()) return;
        int32_t best_victim_pos = -1;
        float min_score = 1e30f;
        const size_t n = cached_keys_.size();
        const size_t sample_k = std::min<size_t>(n, 24);
        for (size_t s = 0; s < sample_k; ++s) {
            size_t pos = next_rand() % n;
            uint32_t ck = cached_keys_[pos];
            const auto& cm = meta_[ck];
            if (cm.pin_count > 0) continue;
            float age_penalty = 1.0f / (1.0f + 0.01f * (float)(current_step_ - cm.last_step));
            float util = cm.ema_score * (0.7f + 0.3f * age_penalty);
            if (util < min_score) {
                min_score = util;
                best_victim_pos = (int32_t)pos;
            }
        }
        if (best_victim_pos >= 0 && m.ema_score > min_score * 1.10f) {
            uint32_t vk = cached_keys_[best_victim_pos];
            int32_t sid = meta_[vk].slab_id;
            meta_[vk].slab_id = INVALID_SLOT;
            memcpy(slabs_[sid].ptr, src_buf, std::min(bytes, slab_bytes_));
            slabs_[sid].owner_key = (int32_t)key;
            m.slab_id = sid;
            m.is_tier_l = false;
            cached_keys_[best_victim_pos] = key;
            admissions_++;
            evictions_++;
        }
    }

    inline bool is_full() const {
        return cached_keys_.size() >= active_cache_limit_;
    }

    // Check if an expert's EMA utility is hot enough to actually win admission into a full StrataCache
    inline bool is_hot_candidate(uint32_t layer, uint32_t expert) const {
        if (!is_full()) return true;
        return meta_[make_key(layer, expert)].ema_score >= evict_floor_ * 0.90f;
    }

    // Lookup expert in Stratum 1 RAM cache; pins slab so it cannot be evicted during compute
    // Returns slab_id >= 0 on hit (and sets out_ptr, out_is_tier_l), or INVALID_SLOT on miss.
    int32_t lookup_and_pin(uint32_t layer, uint32_t expert, void** out_ptr, bool* out_is_tier_l) {
        uint32_t key = make_key(layer, expert);
        auto& m = meta_[key];
        if (m.slab_id != INVALID_SLOT) {
            m.pin_count++;
            hits_++;
            *out_ptr = slabs_[m.slab_id].ptr;
            if (out_is_tier_l) *out_is_tier_l = m.is_tier_l;
            return m.slab_id;
        }
        misses_++;
        return INVALID_SLOT;
    }

    void unpin_cached(uint32_t layer, uint32_t expert) {
        auto& m = meta_[make_key(layer, expert)];
        if (m.pin_count > 0) m.pin_count--;
    }

    // Acquire a 4 KiB-aligned transient DMA buffer for a cache miss
    int32_t acquire_transient_slab(void** out_ptr) {
        if (free_transient_.empty()) return INVALID_SLOT;
        int32_t sid = free_transient_.back();
        free_transient_.pop_back();
        slabs_[sid].active_backing = true;
        *out_ptr = slabs_[sid].ptr;
        return sid;
    }

    // After a cold-miss DMA finishes and compute finishes, decide whether to:
    //  (A) Zero-copy promote this transient slab into Stratum 1 cache (swapping in a free/victim slab), OR
    //  (B) Reject admission (scan resistance!) and return the transient slab to the DMA free list.
    // Note: Only Tier-H (Q4_0) slabs are admitted to Stratum 1 by default so RAM cache stays full quality!
    void finish_transient_and_maybe_admit(uint32_t layer,
                                          uint32_t expert,
                                          int32_t transient_slab_id,
                                          bool is_tier_l) {
        uint32_t key = make_key(layer, expert);
        auto& m = meta_[key];

        // If already cached (e.g. concurrent prefetch), or Tier-L (don't pollute full-precision cache),
        // or cache limit == 0 -> simply recycle transient slab
        if (m.slab_id != INVALID_SLOT || is_tier_l || active_cache_limit_ == 0) {
            free_transient_.push_back(transient_slab_id);
            return;
        }

        // Case 1: Cache still has free capacity -> zero-copy swap with a free cache slab!
        if (cached_keys_.size() < active_cache_limit_ && !free_cache_.empty()) {
            int32_t empty_slab = free_cache_.back();
            free_cache_.pop_back();

            m.slab_id = transient_slab_id;
            m.is_tier_l = false;
            slabs_[transient_slab_id].owner_key = (int32_t)key;
            cached_keys_.push_back(key);

            // Recycle the unused cache slab into the transient DMA pool (0-byte copy!)
            slabs_[empty_slab].owner_key = -1;
            free_transient_.push_back(empty_slab);
            admissions_++;
            return;
        }

        // Case 2: Cache full -> scan-resistant admission filter (sample 16 candidates, pick weakest victim)
        // Only admit if incoming expert's utility score beats the weakest unpinned victim!
        if (cached_keys_.empty()) {
            free_transient_.push_back(transient_slab_id);
            return;
        }

        int32_t best_victim_pos = -1;
        float min_score = 1e30f;
        const size_t n = cached_keys_.size();
        const size_t sample_k = std::min<size_t>(n, 24);
        for (size_t s = 0; s < sample_k; ++s) {
            // Unbiased xorshift64 probing (immune to gcd(n, stride) resonance bugs!)
            size_t pos = next_rand() % n;
            uint32_t ck = cached_keys_[pos];
            const auto& cm = meta_[ck];
            if (cm.pin_count > 0) continue;
            // Combine decayed frequency with mild recency tie-breaker
            float age_penalty = 1.0f / (1.0f + 0.01f * (float)(current_step_ - cm.last_step));
            float util = cm.ema_score * (0.7f + 0.3f * age_penalty);
            if (util < min_score) {
                min_score = util;
                best_victim_pos = (int32_t)pos;
            }
        }

        if (best_victim_pos >= 0 && min_score < 1e20f) {
            evict_floor_ = 0.85f * evict_floor_ + 0.15f * min_score;
        }

        // Admission check: incoming expert must beat victim (with small hysteresis for scan resistance)
        if (best_victim_pos >= 0 && m.ema_score > min_score * 1.02f) {
            uint32_t victim_key = cached_keys_[best_victim_pos];
            int32_t victim_slab = meta_[victim_key].slab_id;

            // Evict victim
            meta_[victim_key].slab_id = INVALID_SLOT;
            slabs_[victim_slab].owner_key = -1;

            // Zero-copy swap: transient_slab becomes cached, victim_slab becomes transient!
            m.slab_id = transient_slab_id;
            m.is_tier_l = false;
            slabs_[transient_slab_id].owner_key = (int32_t)key;
            cached_keys_[best_victim_pos] = key;

            free_transient_.push_back(victim_slab);
            admissions_++;
            evictions_++;
        } else {
            // Scan-resistant reject! Hot cache untouched.
            free_transient_.push_back(transient_slab_id);
            rejections_++;
        }
    }

    // Elastic Memory Governor: shrink Stratum 1 immediately if OS MemAvailable drops below os_reserve_mib_
    void enforce_memory_governor() {
        HostMemStatus st = query_host_memory();
        if (st.mem_avail_mib == 0) return;

        if (st.mem_avail_mib < os_reserve_mib_ && active_cache_limit_ > 32) {
            uint64_t deficit_mib = os_reserve_mib_ - st.mem_avail_mib;
            uint32_t slots_to_shed = (uint32_t)((deficit_mib * 1048576ULL + slab_bytes_ - 1) / slab_bytes_);
            slots_to_shed = std::min(slots_to_shed, active_cache_limit_ - 32);
            active_cache_limit_ -= slots_to_shed;
            shrink_to_limit();
            governor_shrinks_++;
        } else if (st.mem_avail_mib > os_reserve_mib_ + 384 && active_cache_limit_ < max_cache_slots_) {
            uint32_t grow = std::min<uint32_t>(32, max_cache_slots_ - active_cache_limit_);
            active_cache_limit_ += grow;
            governor_grows_++;
        }
    }

    // Force-release excess cached slabs back to OS via MADV_DONTNEED
    void shrink_to_limit() {
        while (cached_keys_.size() > active_cache_limit_) {
            // Find lowest-score unpinned entry
            int32_t worst_pos = -1;
            float min_score = 1e30f;
            for (size_t i = 0; i < cached_keys_.size(); ++i) {
                const auto& cm = meta_[cached_keys_[i]];
                if (cm.pin_count > 0) continue;
                if (cm.ema_score < min_score) {
                    min_score = cm.ema_score;
                    worst_pos = (int32_t)i;
                }
            }
            if (worst_pos < 0) break;
            uint32_t vk = cached_keys_[worst_pos];
            int32_t sid = meta_[vk].slab_id;
            meta_[vk].slab_id = INVALID_SLOT;
            slabs_[sid].owner_key = -1;
            slabs_[sid].active_backing = false;
            madvise(slabs_[sid].ptr, slab_bytes_, MADV_DONTNEED);
            free_cache_.push_back(sid);
            cached_keys_[worst_pos] = cached_keys_.back();
            cached_keys_.pop_back();
            evictions_++;
        }
    }

    // Stats & introspection
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    double hit_rate() const {
        uint64_t t = hits_ + misses_;
        return t > 0 ? (double)hits_ / (double)t : 0.0;
    }
    size_t cached_count() const { return cached_keys_.size(); }
    uint32_t active_limit() const { return active_cache_limit_; }
    uint64_t admissions() const { return admissions_; }
    uint64_t rejections() const { return rejections_; }
    uint64_t governor_shrinks() const { return governor_shrinks_; }

    // Per-layer residency histogram (proves emergent non-uniform layer allocation!)
    std::vector<uint32_t> per_layer_counts() const {
        std::vector<uint32_t> counts(n_layers_, 0);
        for (uint32_t k : cached_keys_) {
            counts[k / n_experts_]++;
        }
        return counts;
    }

    void reset_stats() {
        hits_ = misses_ = admissions_ = evictions_ = rejections_ = 0;
    }

private:
    uint32_t n_layers_ = 0;
    uint32_t n_experts_ = 0;
    size_t   slab_bytes_ = 0;
    uint32_t max_cache_slots_ = 0;
    uint32_t active_cache_limit_ = 0;
    uint32_t transient_slots_ = 0;
    uint64_t os_reserve_mib_ = 768;

    void*    arena_ = nullptr;
    size_t   arena_bytes_ = 0;
    std::vector<Slab>       slabs_;
    std::vector<ExpertMeta> meta_;
    std::vector<int32_t>    free_cache_;
    std::vector<int32_t>    free_transient_;
    std::vector<uint32_t>   cached_keys_;

    inline uint64_t next_rand() {
        uint64_t x = evict_rng_;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        evict_rng_ = x;
        return x;
    }

    uint64_t current_step_ = 0;
    uint64_t evict_rng_ = 0x9E3779B97F4A7C15ULL;
    float    evict_floor_ = 2.2f;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t admissions_ = 0;
    uint64_t evictions_ = 0;
    uint64_t rejections_ = 0;
    uint64_t governor_shrinks_ = 0;
    uint64_t governor_grows_ = 0;
};

} // namespace stratamoe
