// StrataMoE High-Speed GGUF v3 -> .stmoe v1 Repacker (stmoe_pack)
//
// Features:
//  - Single-pass layer-buffered streaming (reads each layer sequentially at ~2-3 GB/s)
//  - 6-core parallel Q4_0 -> Q2_S (2.50 bpw) shadow-tier requantization
//  - Supports BOTH Gemma 4 fused (ffn_gate_up_exps + ffn_down_exps) AND
//    Qwen3/Mixtral/DeepSeek 3-tensor (ffn_gate_exps + ffn_up_exps + ffn_down_exps)
//  - Supports ANY GGML quantization type for Tier-H (Q4_0, Q4_K, IQ4_XS, Q3_K, Q5_K, Q6_K, Q8_0, MXFP4...)
//  - --sidecar mode: omits redundant Zone 0 Spine (used directly alongside original .gguf in llama.cpp!)
//  - Live progress output + integrity verification

#include "../include/bitplane_kernels.hpp"
#include "../include/quant_kernels.hpp"
#include "../include/stmoe_format.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace stratamoe;

namespace {

static bool pwrite_all(int fd, const void* buf, size_t len, uint64_t off) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        ssize_t r = ::pwrite(fd, p + done, chunk, (off_t)(off + done));
        if (r <= 0) { perror("pwrite"); return false; }
        done += (size_t)r;
    }
    return true;
}

static bool write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        ssize_t r = ::write(fd, p + done, chunk);
        if (r <= 0) { perror("write"); return false; }
        done += (size_t)r;
    }
    return true;
}

static bool write_zeros(int fd, size_t len) {
    if (len == 0) return true;
    static std::vector<uint8_t> zeros(65536, 0);
    while (len > 0) {
        size_t c = std::min(len, zeros.size());
        if (!write_all(fd, zeros.data(), c)) return false;
        len -= c;
    }
    return true;
}

static bool pread_all(int fd, void* buf, size_t len, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        ssize_t r = ::pread(fd, p + done, chunk, (off_t)(off + done));
        if (r <= 0) { perror("pread"); return false; }
        done += (size_t)r;
    }
    return true;
}

// ============================================================================
// GGUF v2/v3 Parser (supports ALL GGML quantization types + multi-file split GGUFs!)
// ============================================================================
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ttype = 0;
    uint64_t rel_offset = 0;
    uint64_t nbytes = 0;
    uint32_t shard_idx = 0;
    uint64_t shard_data_offset = 0;
};

struct GgufRawKv {
    std::string key;
    std::vector<uint8_t> raw;
};

struct GgufModel {
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    uint32_t gguf_version = 3;
    uint64_t alignment = 32;
    std::map<std::string, uint64_t> meta_u64;
    std::map<std::string, std::string> meta_str;
    std::vector<GgufRawKv> raw_kvs;
    std::vector<GgufTensor> tensors;
};

static const char* ggml_type_name_str(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1";
        case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0"; case 9: return "Q8_1";
        case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K"; case 13: return "Q5_K";
        case 14: return "Q6_K"; case 15: return "Q8_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL"; case 21: return "IQ3_S";
        case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 29: return "IQ1_M"; case 30: return "BF16";
        case 34: return "TQ1_0"; case 35: return "TQ2_0"; case 39: return "MXFP4"; case 43: return "F8_E4M3";
        default: return "RAW";
    }
}

static uint64_t ggml_exact_nbytes(uint32_t ttype, uint64_t nel) {
    switch (ttype) {
        case 0:  return nel * 4;                      // F32
        case 1:  return nel * 2;                      // F16
        case 2:  return (nel / 32) * 18;              // Q4_0
        case 3:  return (nel / 32) * 20;              // Q4_1
        case 6:  return (nel / 32) * 22;              // Q5_0
        case 7:  return (nel / 32) * 24;              // Q5_1
        case 8:  return (nel / 32) * 34;              // Q8_0
        case 9:  return (nel / 32) * 36;              // Q8_1
        case 10: return (nel / 256) * 84;             // Q2_K
        case 11: return (nel / 256) * 110;            // Q3_K
        case 12: return (nel / 256) * 144;            // Q4_K
        case 13: return (nel / 256) * 176;            // Q5_K
        case 14: return (nel / 256) * 210;            // Q6_K
        case 15: return (nel / 256) * 292;            // Q8_K
        case 16: return (nel / 256) * 66;             // IQ2_XXS
        case 17: return (nel / 256) * 74;             // IQ2_XS
        case 18: return (nel / 256) * 98;             // IQ3_XXS
        case 19: return (nel / 256) * 50;             // IQ1_S
        case 20: return (nel / 32) * 18;              // IQ4_NL
        case 21: return (nel / 256) * 110;            // IQ3_S
        case 22: return (nel / 256) * 82;             // IQ2_S
        case 23: return (nel / 256) * 136;            // IQ4_XS
        case 24: return nel * 1;                      // I8
        case 25: return nel * 2;                      // I16
        case 26: return nel * 4;                      // I32
        case 27: return nel * 8;                      // I64
        case 28: return nel * 8;                      // F64
        case 29: return (nel / 256) * 56;             // IQ1_M
        case 30: return nel * 2;                      // BF16
        case 34: return (nel / 256) * 54;             // TQ1_0
        case 35: return (nel / 256) * 66;             // TQ2_0
        case 39: return (nel / 32) * 17;              // MXFP4
        case 43: return nel * 1;                      // F8_E4M3
        default: return 0; // Fall back to offset delta
    }
}

static bool parse_gguf_shard(int fd, uint32_t shard_idx, GgufModel& out, bool merge_meta) {
    struct stat st;
    if (fstat(fd, &st) != 0) return false;
    uint64_t fsize = (uint64_t)st.st_size;
    if (shard_idx == 0) out.file_size = fsize;

    // Read up to 64 MiB for metadata header (handles 262k+ vocab tokenizers easily)
    size_t hdr_read = std::min<size_t>((size_t)fsize, 64ULL * 1024 * 1024);
    std::vector<uint8_t> buf(hdr_read);
    if (!pread_all(fd, buf.data(), hdr_read, 0)) return false;

    size_t pos = 0;
    auto read_u32 = [&]() { uint32_t v; memcpy(&v, buf.data() + pos, 4); pos += 4; return v; };
    auto read_u64 = [&]() { uint64_t v; memcpy(&v, buf.data() + pos, 8); pos += 8; return v; };
    auto read_str = [&]() {
        uint64_t len = read_u64();
        std::string s((const char*)buf.data() + pos, (size_t)len);
        pos += (size_t)len;
        return s;
    };

    if (memcmp(buf.data(), "GGUF", 4) != 0) {
        fprintf(stderr, "Error: input is not a GGUF file\n");
        return false;
    }
    pos = 4;
    uint32_t version = read_u32();
    uint64_t n_tensors = read_u64();
    uint64_t n_kv = read_u64();
    if (version < 2 || version > 3) {
        fprintf(stderr, "Unsupported GGUF version %u\n", version);
        return false;
    }
    if (shard_idx == 0) out.gguf_version = version;

    uint64_t shard_alignment = 32;
    auto skip_val = [&](auto& self, uint32_t vt, const std::string& key, bool store) -> void {
        switch (vt) {
            case 0: case 1: case 7: { uint8_t v = buf[pos++]; if (store) out.meta_u64[key] = v; break; }
            case 2: case 3: { uint16_t v; memcpy(&v, buf.data()+pos, 2); pos += 2; if (store) out.meta_u64[key] = v; break; }
            case 4: case 5: {
                uint32_t v = read_u32();
                if (key == "general.alignment") shard_alignment = v;
                if (store) out.meta_u64[key] = v;
                break;
            }
            case 6: { pos += 4; break; }
            case 8: { std::string s = read_str(); if (store) out.meta_str[key] = s; break; }
            case 9: {
                uint32_t at = read_u32();
                uint64_t al = read_u64();
                static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                if (at < 13 && sz[at] > 0) pos += (size_t)sz[at] * (size_t)al;
                else for (uint64_t i = 0; i < al; ++i) self(self, at, "", false);
                break;
            }
            case 10: case 11: {
                uint64_t v = read_u64();
                if (key == "general.alignment") shard_alignment = v;
                if (store) out.meta_u64[key] = v;
                break;
            }
            case 12: { pos += 8; break; }
            default: break;
        }
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        size_t kv_start = pos;
        std::string k = read_str();
        uint32_t vt = read_u32();
        bool keep = merge_meta && (k.rfind("tokenizer.", 0) != 0);
        skip_val(skip_val, vt, k, keep);
        if (shard_idx == 0) {
            out.raw_kvs.push_back({k, std::vector<uint8_t>(buf.begin() + kv_start, buf.begin() + pos)});
        }
    }
    if (shard_idx == 0) out.alignment = shard_alignment;

    size_t start_idx = out.tensors.size();
    out.tensors.reserve(start_idx + (size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name = read_str();
        uint32_t nd = read_u32();
        t.dims.resize(nd);
        uint64_t nel = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            t.dims[d] = read_u64();
            nel *= t.dims[d];
        }
        t.ttype = read_u32();
        t.rel_offset = read_u64();
        t.nbytes = ggml_exact_nbytes(t.ttype, nel);
        t.shard_idx = shard_idx;
        out.tensors.push_back(std::move(t));
    }
    uint64_t data_off = align_up(pos, shard_alignment);
    if (shard_idx == 0) out.data_offset = data_off;

    // Fill any unknown type sizes via per-shard sorted offset deltas
    std::vector<size_t> order((size_t)n_tensors);
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = start_idx + i;
        out.tensors[start_idx + i].shard_data_offset = data_off;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return out.tensors[a].rel_offset < out.tensors[b].rel_offset;
    });
    for (size_t i = 0; i < order.size(); ++i) {
        auto& t = out.tensors[order[i]];
        if (t.nbytes == 0) {
            uint64_t next_off = (i + 1 < order.size())
                ? out.tensors[order[i + 1]].rel_offset
                : (fsize - data_off);
            t.nbytes = next_off - t.rel_offset;
        }
    }
    return true;
}

static bool open_gguf_all_shards(const std::string& in_path, std::vector<int>& fds, GgufModel& gm) {
    int fd0 = ::open(in_path.c_str(), O_RDONLY);
    if (fd0 < 0) { perror("open input gguf"); return false; }
    fds.push_back(fd0);
    if (!parse_gguf_shard(fd0, 0, gm, true)) return false;

    uint32_t split_count = gm.meta_u64.count("split.count") ? (uint32_t)gm.meta_u64["split.count"] : 1;
    if (split_count > 1) {
        // Locate "-NNNNN-of-MMMMM.gguf" suffix to open all sibling shards
        size_t pos_of = in_path.rfind("-of-");
        if (pos_of != std::string::npos && pos_of >= 6 && in_path[pos_of - 6] == '-') {
            std::string prefix = in_path.substr(0, pos_of - 6);
            std::string suffix = in_path.substr(pos_of); // "-of-0000N.gguf"
            for (uint32_t s = 1; s < split_count; ++s) {
                char num[16];
                snprintf(num, sizeof(num), "-%05u", s + 1);
                std::string spath = prefix + num + suffix;
                int sfd = ::open(spath.c_str(), O_RDONLY);
                if (sfd < 0) {
                    fprintf(stderr, "Error: cannot open split GGUF shard %u/%u: '%s'\n", s + 1, split_count, spath.c_str());
                    return false;
                }
                fds.push_back(sfd);
                if (!parse_gguf_shard(sfd, s, gm, false)) return false;
            }
            printf("[stmoe_pack] Detected %u-shard split GGUF (%zu total tensors)\n",
                   split_count, gm.tensors.size());
        }
    }
    return true;
}

static void plan_role_encoding(const GgufTensor* t, uint32_t n_experts,
                               RoleLayout& rl, uint64_t& base_sz, uint64_t& p1_sz, uint64_t& p0_sz) {
    memset(&rl, 0, sizeof(rl));
    base_sz = p1_sz = p0_sz = 0;
    if (!t) return;
    uint64_t exp_b = t->nbytes / n_experts;
    rl.ggml_type = t->ttype;
    if (t->ttype == (uint32_t)QuantType::Q4_0 && (exp_b % sizeof(BlockQ4_0) == 0)) {
        uint64_t nb = exp_b / sizeof(BlockQ4_0);
        rl.encoding = (uint8_t)PlaneEncoding::BP_Q4_0;
        rl.n_blocks = (uint32_t)nb;
        base_sz = nb * sizeof(BlockBase2);
        p1_sz   = nb * sizeof(uint32_t);
        p0_sz   = nb * sizeof(uint32_t);
    } else if (t->ttype == (uint32_t)QuantType::Q4_K && (exp_b % sizeof(BlockQ4_K) == 0)) {
        uint64_t nb = exp_b / sizeof(BlockQ4_K);
        rl.encoding = (uint8_t)PlaneEncoding::BP_Q4_K;
        rl.n_blocks = (uint32_t)nb;
        base_sz = nb * sizeof(BlockBaseQ4K);
        p1_sz   = nb * 8 * sizeof(uint32_t);
        p0_sz   = nb * 8 * sizeof(uint32_t);
    } else if (t->ttype == (uint32_t)QuantType::Q5_K && (exp_b % sizeof(BlockQ5_K) == 0)) {
        uint64_t nb = exp_b / sizeof(BlockQ5_K);
        rl.encoding = (uint8_t)PlaneEncoding::BP_Q5_K;
        rl.n_blocks = (uint32_t)nb;
        base_sz = nb * sizeof(BlockBaseQ5K);
        p1_sz   = nb * 8 * sizeof(uint32_t);
        p0_sz   = nb * 64;
    } else if (t->ttype == (uint32_t)QuantType::Q6_K && (exp_b % sizeof(BlockQ6_K) == 0)) {
        uint64_t nb = exp_b / sizeof(BlockQ6_K);
        rl.encoding = (uint8_t)PlaneEncoding::BP_Q6_K;
        rl.n_blocks = (uint32_t)nb;
        base_sz = nb * sizeof(BlockBaseQ6K);
        p1_sz   = nb * 64;
        p0_sz   = nb * 64;
    } else if (t->ttype == (uint32_t)QuantType::MXFP4 && (exp_b % sizeof(BlockMXFP4) == 0)) {
        uint64_t nb = exp_b / sizeof(BlockMXFP4);
        rl.encoding = (uint8_t)PlaneEncoding::BP_MXFP4;
        rl.n_blocks = (uint32_t)nb;
        base_sz = nb * sizeof(BlockBaseMXFP4);
        p1_sz   = nb * sizeof(uint32_t);
        p0_sz   = nb * sizeof(uint32_t);
    } else {
        // Universal lossless fallback for ALL other GGML quant types (Q5_K, IQ4_XS, IQ4_NL, Q3_K, Q2_K, Q8_0, F16, BF16...)
        rl.encoding = (uint8_t)PlaneEncoding::RAW;
        rl.n_blocks = (uint32_t)exp_b;
        base_sz = exp_b;
        p1_sz   = 0;
        p0_sz   = 0;
    }
}

static void encode_role_expert(const RoleLayout& rl, const uint8_t* src,
                               uint8_t* base_dst, uint8_t* p1_dst, uint8_t* p0_dst) {
    switch ((PlaneEncoding)rl.encoding) {
        case PlaneEncoding::BP_Q4_0:
            q4_0_to_bitplane_v2((const BlockQ4_0*)src,
                                (BlockBase2*)(base_dst + rl.base_off),
                                (uint32_t*)(p1_dst + rl.p1_off),
                                (uint32_t*)(p0_dst + rl.p0_off),
                                (size_t)rl.n_blocks);
            break;
        case PlaneEncoding::BP_Q4_K:
            q4_K_to_bitplane((const BlockQ4_K*)src,
                             (BlockBaseQ4K*)(base_dst + rl.base_off),
                             (uint32_t*)(p1_dst + rl.p1_off),
                             (uint32_t*)(p0_dst + rl.p0_off),
                             (size_t)rl.n_blocks);
            break;
        case PlaneEncoding::BP_Q5_K:
            q5_K_to_bitplane((const BlockQ5_K*)src,
                             (BlockBaseQ5K*)(base_dst + rl.base_off),
                             (uint32_t*)(p1_dst + rl.p1_off),
                             (uint8_t*)(p0_dst + rl.p0_off),
                             (size_t)rl.n_blocks);
            break;
        case PlaneEncoding::BP_Q6_K:
            q6_K_to_bitplane((const BlockQ6_K*)src,
                             (BlockBaseQ6K*)(base_dst + rl.base_off),
                             (uint8_t*)(p1_dst + rl.p1_off),
                             (uint8_t*)(p0_dst + rl.p0_off),
                             (size_t)rl.n_blocks);
            break;
        case PlaneEncoding::BP_MXFP4:
            mxfp4_to_bitplane((const BlockMXFP4*)src,
                              (BlockBaseMXFP4*)(base_dst + rl.base_off),
                              (uint32_t*)(p1_dst + rl.p1_off),
                              (uint32_t*)(p0_dst + rl.p0_off),
                              (size_t)rl.n_blocks);
            break;
        case PlaneEncoding::RAW:
        default:
            memcpy(base_dst + rl.base_off, src, (size_t)rl.n_blocks);
            break;
    }
}

static bool is_routed_expert_tensor(const std::string& name, uint32_t& out_layer, std::string& out_kind) {
    if (name.rfind("blk.", 0) != 0) return false;
    size_t dot2 = name.find('.', 4);
    if (dot2 == std::string::npos) return false;
    std::string suffix = name.substr(dot2 + 1);
    if (suffix == "ffn_gate_up_exps.weight" ||
        suffix == "ffn_down_exps.weight" ||
        suffix == "ffn_gate_exps.weight" ||
        suffix == "ffn_up_exps.weight") {
        out_layer = (uint32_t)std::stoul(name.substr(4, dot2 - 4));
        out_kind = suffix;
        return true;
    }
    return false;
}

static bool is_offloaded_ple_tensor(const GgufTensor& t, uint64_t ple_min_bytes) {
    return (t.name == "per_layer_token_embd.weight") && (t.dims.size() >= 2) && (t.nbytes >= ple_min_bytes);
}

// ============================================================================
// Zero-Duplication .spine.gguf Writer (Strips Routed Experts + Offloaded PLE!)
// ============================================================================
static bool write_spine_gguf(const std::vector<int>& shard_fds, const GgufModel& gm,
                             const std::string& out_spine_path, uint64_t ple_min_bytes) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<const GgufTensor*> spine_tensors;
    std::vector<const GgufTensor*> expert_tensors;
    spine_tensors.reserve(gm.tensors.size());
    uint64_t spine_bytes = 0, expert_bytes = 0, ple_bytes = 0;

    for (const auto& t : gm.tensors) {
        uint32_t L = 0;
        std::string kind;
        if (is_routed_expert_tensor(t.name, L, kind)) {
            expert_tensors.push_back(&t);
            expert_bytes += t.nbytes;
        } else if (is_offloaded_ple_tensor(t, ple_min_bytes)) {
            expert_tensors.push_back(&t);
            ple_bytes += t.nbytes;
        } else {
            spine_tensors.push_back(&t);
            spine_bytes += t.nbytes;
        }
    }
    if (expert_tensors.empty()) {
        fprintf(stderr, "[stmoe_pack] Error: no routed MoE expert tensors found for .spine.gguf\n");
        return false;
    }

    // Filter out split.* metadata (merged into a single standalone .spine.gguf) and old spine flag
    std::vector<const GgufRawKv*> kept_kvs;
    kept_kvs.reserve(gm.raw_kvs.size() + 1);
    for (const auto& kv : gm.raw_kvs) {
        if (kv.key == "split.no" || kv.key == "split.count" ||
            kv.key == "split.tensors.count" || kv.key == "stratamoe.spine_only") {
            continue;
        }
        kept_kvs.push_back(&kv);
    }

    std::vector<const GgufTensor*> ordered;
    ordered.reserve(spine_tensors.size() + expert_tensors.size());
    ordered.insert(ordered.end(), spine_tensors.begin(), spine_tensors.end());
    ordered.insert(ordered.end(), expert_tensors.begin(), expert_tensors.end());

    uint64_t alignment = gm.alignment ? gm.alignment : 32;
    std::vector<uint8_t> hdr_buf;
    hdr_buf.reserve(4ULL * 1024 * 1024);
    auto put_raw = [&](const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        hdr_buf.insert(hdr_buf.end(), b, b + n);
    };
    auto put_u8  = [&](uint8_t v)  { hdr_buf.push_back(v); };
    auto put_u32 = [&](uint32_t v) { put_raw(&v, 4); };
    auto put_u64 = [&](uint64_t v) { put_raw(&v, 8); };
    auto put_str = [&](const std::string& s) { put_u64(s.size()); put_raw(s.data(), s.size()); };

    put_raw("GGUF", 4);
    put_u32(gm.gguf_version);
    put_u64(ordered.size());
    put_u64(kept_kvs.size() + 1);

    for (const auto* kv : kept_kvs) put_raw(kv->raw.data(), kv->raw.size());
    // Tag: stratamoe.spine_only = true (GGUF_TYPE_BOOL = 7)
    put_str("stratamoe.spine_only");
    put_u32(7);
    put_u8(1);

    uint64_t cur_rel = 0;
    for (const auto* t : ordered) {
        put_str(t->name);
        put_u32((uint32_t)t->dims.size());
        for (uint64_t d : t->dims) put_u64(d);
        put_u32(t->ttype);
        put_u64(cur_rel);
        cur_rel += align_up(t->nbytes, alignment);
    }

    size_t padded_hdr = (size_t)align_up(hdr_buf.size(), alignment);
    hdr_buf.resize(padded_hdr, 0);

    int ofd = ::open(out_spine_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (ofd < 0) { perror("open out_spine_path"); return false; }

    if (!write_all(ofd, hdr_buf.data(), hdr_buf.size())) { ::close(ofd); return false; }

    // Stream ONLY Resident Spine tensors (0 bytes written for trailing routed expert tensors!)
    std::vector<uint8_t> io_buf(16ULL * 1024 * 1024);
    uint64_t bytes_since_sync = 0;
    for (const auto* t : spine_tensors) {
        int sfd = shard_fds[t->shard_idx];
        uint64_t src_off = t->shard_data_offset + t->rel_offset;
        uint64_t rem = t->nbytes;
        while (rem > 0) {
            size_t chunk = (size_t)std::min<uint64_t>(rem, io_buf.size());
            if (!pread_all(sfd, io_buf.data(), chunk, src_off)) { ::close(ofd); return false; }
            if (!write_all(ofd, io_buf.data(), chunk)) { ::close(ofd); return false; }
            src_off += chunk;
            rem -= chunk;
            bytes_since_sync += chunk;
        }
        uint64_t pad = align_up(t->nbytes, alignment) - t->nbytes;
        if (pad > 0 && !write_zeros(ofd, (size_t)pad)) { ::close(ofd); return false; }

        if (bytes_since_sync >= 128ULL * 1024 * 1024) {
            fdatasync(ofd);
            posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
            for (int fd : shard_fds) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            bytes_since_sync = 0;
        }
    }

    fsync(ofd);
    posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
    struct stat ost;
    uint64_t out_size = (fstat(ofd, &ost) == 0) ? (uint64_t)ost.st_size : (hdr_buf.size() + spine_bytes);
    ::close(ofd);

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[stmoe_pack] Wrote zero-dup Spine GGUF: %s\n", out_spine_path.c_str());
    printf("  Spine tensors : %zu (%.2f GiB on disk, in %.1fs)\n",
           spine_tensors.size(), out_size / (1024.0 * 1024.0 * 1024.0), dt);
    if (ple_bytes > 0) {
        printf("  Stripped exps : %zu (%.2f GiB experts + %.2f GiB PLE/Engram -> stored only in .v2.stmoe)\n",
               expert_tensors.size(), expert_bytes / 1073741824.0, ple_bytes / 1073741824.0);
    } else {
        printf("  Stripped exps : %zu (%.2f GiB omitted -> stored only in .v2.stmoe)\n",
               expert_tensors.size(), expert_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    return true;
}

static int cmd_spine_gguf(const std::string& in_path, const std::string& out_spine_path, uint64_t ple_min_bytes) {
    std::vector<int> shard_fds;
    auto close_shards = [&]() { for (int fd : shard_fds) if (fd >= 0) ::close(fd); };
    GgufModel gm;
    if (!open_gguf_all_shards(in_path, shard_fds, gm)) { close_shards(); return 1; }
    bool ok = write_spine_gguf(shard_fds, gm, out_spine_path, ple_min_bytes);
    for (int fd : shard_fds) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close_shards();
    return ok ? 0 : 1;
}

// ============================================================================
// Mode 1: High-Speed Single-Pass Universal GGUF -> .stmoe (v1 / v2 / v3 / v4 PLE) Repacker
// ============================================================================
static int cmd_pack_gguf(const std::string& in_path, const std::string& out_path,
                         bool build_q2, bool sidecar, bool v2_bitplane, bool force_v3,
                         const std::string& cliques_path, const std::string& spine_out_path,
                         int n_threads, uint64_t ple_min_bytes) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> shard_fds;
    auto close_shards = [&]() { for (int fd : shard_fds) if (fd >= 0) ::close(fd); };

    GgufModel gm;
    if (!open_gguf_all_shards(in_path, shard_fds, gm)) { close_shards(); return 1; }

    std::string arch = gm.meta_str.count("general.architecture") ? gm.meta_str["general.architecture"] : "gemma4";
    auto get_m = [&](const std::string& suffix, uint64_t def) -> uint32_t {
        std::string k = arch + "." + suffix;
        return gm.meta_u64.count(k) ? (uint32_t)gm.meta_u64[k] : (uint32_t)def;
    };

    StmoeHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic   = STMOE_MAGIC;
    hdr.version = STMOE_VERSION;
    if      (arch == "gemma4")    hdr.arch = (uint32_t)ArchType::GEMMA4_MOE;
    else if (arch == "qwen3moe")  hdr.arch = (uint32_t)ArchType::QWEN3_MOE;
    else if (arch == "qwen3next") hdr.arch = (uint32_t)ArchType::QWEN3_NEXT;
    else if (arch == "gpt-oss")   hdr.arch = (uint32_t)ArchType::GPT_OSS;
    else if (arch == "olmoe")     hdr.arch = (uint32_t)ArchType::OLMOE;
    else if (arch == "deepseek2")  hdr.arch = (uint32_t)ArchType::DEEPSEEK_MOE;
    else if (arch == "deepseek4" || arch == "deepseek41") hdr.arch = (uint32_t)ArchType::DEEPSEEK4;
    else if (arch == "qwen4exp")   hdr.arch = (uint32_t)ArchType::QWEN4_EXP;
    else if (arch == "llama")      hdr.arch = (uint32_t)ArchType::MIXTRAL_MOE;
    else                           hdr.arch = (uint32_t)ArchType::GENERIC_MOE;
    hdr.flags = (arch == "gemma4" ? (FLAG_PARALLEL_SHARED_MLP | FLAG_K_EQ_V_GLOBAL) : 0);

    hdr.n_layers           = get_m("block_count", 30);
    hdr.hidden_size        = get_m("embedding_length", 2816);
    hdr.shared_inter_size  = get_m("feed_forward_length", 0);
    hdr.moe_inter_size     = get_m("expert_feed_forward_length", hdr.shared_inter_size);
    hdr.n_experts          = get_m("expert_count", 128);
    hdr.top_k              = get_m("expert_used_count", 8);
    hdr.n_heads            = get_m("attention.head_count", 16);
    hdr.head_dim_swa       = get_m("attention.key_length_swa", 256);
    hdr.head_dim_global    = get_m("attention.key_length", 512);
    hdr.sliding_window     = get_m("attention.sliding_window", 1024);
    hdr.global_attn_period = 6;
    snprintf(hdr.model_name, sizeof(hdr.model_name), "%s",
             gm.meta_str.count("general.name") ? gm.meta_str["general.name"].c_str() : arch.c_str());

    std::vector<const GgufTensor*> spine_tensors;
    const GgufTensor* ple_tensor = nullptr;
    struct LayerExpRefs {
        const GgufTensor* gate_up = nullptr;
        const GgufTensor* gate    = nullptr;
        const GgufTensor* up      = nullptr;
        const GgufTensor* down    = nullptr;
    };
    std::vector<LayerExpRefs> lexps(hdr.n_layers);

    for (const auto& t : gm.tensors) {
        if (t.name == "token_embd.weight" && t.dims.size() >= 2) {
            hdr.vocab_size = (uint32_t)t.dims[1];
        }
        uint32_t L = 0;
        std::string kind;
        if (is_routed_expert_tensor(t.name, L, kind) && L < hdr.n_layers) {
            if (kind == "ffn_gate_up_exps.weight")   lexps[L].gate_up = &t;
            else if (kind == "ffn_gate_exps.weight") lexps[L].gate    = &t;
            else if (kind == "ffn_up_exps.weight")   lexps[L].up      = &t;
            else if (kind == "ffn_down_exps.weight") lexps[L].down    = &t;
        } else if (is_offloaded_ple_tensor(t, ple_min_bytes)) {
            ple_tensor = &t;
        } else {
            spine_tensors.push_back(&t);
        }
    }

    int first_moe = -1;
    uint32_t n_moe_layers = 0;
    for (uint32_t L = 0; L < hdr.n_layers; ++L) {
        if (lexps[L].down && (lexps[L].gate_up || (lexps[L].gate && lexps[L].up))) {
            if (first_moe < 0) first_moe = (int)L;
            n_moe_layers++;
        }
    }
    if (first_moe < 0) {
        fprintf(stderr, "Error: No MoE routed expert tensors found in GGUF\n");
        close_shards();
        return 1;
    }

    const auto& refL = lexps[first_moe];
    // Derive exact geometry from tensor dimensions when metadata keys are omitted (e.g. OLMoE)
    if (refL.down->dims.size() >= 3) {
        hdr.moe_inter_size = (uint32_t)refL.down->dims[0];
        hdr.hidden_size    = (uint32_t)refL.down->dims[1];
        hdr.n_experts      = (uint32_t)refL.down->dims[2];
    }

    // Check if all layers are homogeneous MoE Q4_0 (eligible for compact legacy v2 layout)
    bool all_homo_q4_0 = (n_moe_layers == hdr.n_layers);
    if (all_homo_q4_0) {
        uint64_t ref_gu_b = refL.gate_up ? refL.gate_up->nbytes : (refL.gate->nbytes + refL.up->nbytes);
        uint64_t ref_dn_b = refL.down->nbytes;
        for (uint32_t L = 0; L < hdr.n_layers; ++L) {
            const auto& lr = lexps[L];
            bool ok_q4 = (lr.down->ttype == (uint32_t)QuantType::Q4_0) &&
                         (lr.gate_up ? (lr.gate_up->ttype == (uint32_t)QuantType::Q4_0)
                                     : (lr.gate->ttype == (uint32_t)QuantType::Q4_0 && lr.up->ttype == (uint32_t)QuantType::Q4_0));
            uint64_t gu_b = lr.gate_up ? lr.gate_up->nbytes : (lr.gate->nbytes + lr.up->nbytes);
            if (!ok_q4 || gu_b != ref_gu_b || lr.down->nbytes != ref_dn_b) {
                all_homo_q4_0 = false;
                break;
            }
        }
    }

    hdr.tier_h_quant = refL.down->ttype;
    hdr.spine_quant  = refL.down->ttype;
    hdr.tier_l_quant = (uint32_t)QuantType::Q2_S;

    // Choose container version:
    //   - v3 universal whenever --v3 OR (--v2 on any non-homogeneous/non-Q4_0 model) OR mixed/dense-layer GGUF!
    //   - v2 homogeneous MSB-Q4_0 when --v2 on homogeneous Q4_0 (100% compat with existing v2 readers/tests)
    //   - v1 legacy when explicitly not --v2/--v3 AND homogeneous
    bool use_v3 = force_v3 || (v2_bitplane && !all_homo_q4_0) || (!all_homo_q4_0 && !build_q2);
    // Even if build_q2=true (default CLI), non-Q4_0 or heterogeneous models MUST use v3!
    if (!all_homo_q4_0) {
        // Check if model is completely homogeneous raw (v1 safe) vs heterogeneous (requires v3)
        bool any_diff = (n_moe_layers != hdr.n_layers);
        uint64_t ref_gu_b = refL.gate_up ? refL.gate_up->nbytes : (refL.gate->nbytes + refL.up->nbytes);
        uint64_t ref_dn_b = refL.down->nbytes;
        uint32_t ref_t = refL.down->ttype;
        for (uint32_t L = 0; L < hdr.n_layers && !any_diff; ++L) {
            const auto& lr = lexps[L];
            uint64_t gu_b = lr.gate_up ? lr.gate_up->nbytes : (lr.gate->nbytes + lr.up->nbytes);
            bool same_t = (lr.down->ttype == ref_t) &&
                          (lr.gate_up ? (lr.gate_up->ttype == ref_t)
                                      : (lr.gate->ttype == ref_t && lr.up->ttype == ref_t));
            if (!same_t || gu_b != ref_gu_b || lr.down->nbytes != ref_dn_b) any_diff = true;
        }
        if (any_diff || v2_bitplane) use_v3 = true;
    }
    bool use_v2 = (!use_v3) && v2_bitplane && all_homo_q4_0;
    bool can_q2 = false;

    uint64_t gu_exp_bytes = refL.gate_up
        ? (refL.gate_up->nbytes / hdr.n_experts)
        : ((refL.gate->nbytes + refL.up->nbytes) / hdr.n_experts);
    uint64_t dn_exp_bytes = refL.down->nbytes / hdr.n_experts;
    uint64_t v2_gu_blks = 0, v2_dn_blks = 0, v2_base_b = 0, v2_plane_b = 0;

    std::vector<LayerExpertDesc> ldescs;
    bool any_v3_bitplanes = false;
    uint64_t v3_max_base = 0, v3_max_plane = 0, v3_max_rec = 0;

    if (use_v3) {
        hdr.version = STMOE_VERSION_V3;
        hdr.flags |= FLAG_PER_LAYER_DESC;
        ldescs.resize(hdr.n_layers);
        for (uint32_t L = 0; L < hdr.n_layers; ++L) {
            LayerExpertDesc& ld = ldescs[L];
            memset(&ld, 0, sizeof(ld));
            const auto& lr = lexps[L];
            if (!lr.down || (!lr.gate_up && (!lr.gate || !lr.up))) {
                ld.has_moe = 0;
                continue;
            }
            ld.has_moe = 1;
            ld.is_fused_gu = lr.gate_up ? 1 : 0;

            uint64_t base_cur = 0, p1_cur = 0, p0_cur = 0;
            auto add_role = [&](int ridx, const GgufTensor* t) {
                uint64_t bs = 0, s1 = 0, s0 = 0;
                plan_role_encoding(t, hdr.n_experts, ld.roles[ridx], bs, s1, s0);
                if (!t) return;
                base_cur = align_up(base_cur, 64);
                ld.roles[ridx].base_off = (uint32_t)base_cur;
                base_cur += bs;
                if (s1 > 0) {
                    p1_cur = align_up(p1_cur, 64);
                    ld.roles[ridx].p1_off = (uint32_t)p1_cur;
                    p1_cur += s1;
                }
                if (s0 > 0) {
                    p0_cur = align_up(p0_cur, 64);
                    ld.roles[ridx].p0_off = (uint32_t)p0_cur;
                    p0_cur += s0;
                }
            };
            if (ld.is_fused_gu) {
                add_role(0, lr.gate_up);
                add_role(2, lr.down);
            } else {
                add_role(0, lr.gate);
                add_role(1, lr.up);
                add_role(2, lr.down);
            }
            ld.base_bytes   = (uint32_t)align_up(base_cur, STMOE_ALIGN);
            ld.p1_bytes     = p1_cur ? (uint32_t)align_up(p1_cur, STMOE_ALIGN) : 0;
            ld.p0_bytes     = p0_cur ? (uint32_t)align_up(p0_cur, STMOE_ALIGN) : 0;
            ld.record_bytes = ld.base_bytes + ld.p1_bytes + ld.p0_bytes;
            ld.has_bitplanes = (ld.p1_bytes > 0 || ld.p0_bytes > 0) ? 1 : 0;
            if (ld.has_bitplanes) any_v3_bitplanes = true;

            v3_max_base  = std::max<uint64_t>(v3_max_base, ld.base_bytes);
            v3_max_plane = std::max<uint64_t>(v3_max_plane, std::max(ld.p1_bytes, ld.p0_bytes));
            v3_max_rec   = std::max<uint64_t>(v3_max_rec, ld.record_bytes);
        }
        if (any_v3_bitplanes) hdr.flags |= FLAG_BITPLANE_V2;
        hdr.tier_h_gate_up_bytes = v3_max_base;
        hdr.tier_h_down_bytes    = v3_max_plane;
        hdr.tier_h_record_bytes  = v3_max_rec;
        hdr.tier_l_gate_up_bytes = v3_max_base;
        hdr.tier_l_down_bytes    = v3_max_plane;
        hdr.tier_l_record_bytes  = 0;
    } else if (use_v2) {
        hdr.version = STMOE_VERSION_V2;
        hdr.flags |= FLAG_BITPLANE_V2;
        v2_gu_blks = gu_exp_bytes / sizeof(BlockQ4_0);
        v2_dn_blks = dn_exp_bytes / sizeof(BlockQ4_0);
        uint64_t tot_blks = v2_gu_blks + v2_dn_blks;
        v2_base_b  = align_up(tot_blks * sizeof(BlockBase2), STMOE_ALIGN);
        v2_plane_b = align_up(tot_blks * sizeof(uint32_t), STMOE_ALIGN);

        hdr.tier_h_gate_up_bytes = v2_gu_blks;
        hdr.tier_h_down_bytes    = v2_dn_blks;
        hdr.tier_l_gate_up_bytes = v2_base_b;
        hdr.tier_l_down_bytes    = v2_plane_b;
        hdr.tier_h_record_bytes  = v2_base_b + 2 * v2_plane_b;
        hdr.tier_l_record_bytes  = 0;
    } else {
        hdr.tier_h_gate_up_bytes = gu_exp_bytes;
        hdr.tier_h_down_bytes    = dn_exp_bytes;
        hdr.tier_h_record_bytes  = align_up(gu_exp_bytes + dn_exp_bytes, STMOE_ALIGN);

        can_q2 = build_q2 &&
                 (refL.down->ttype == (uint32_t)QuantType::Q4_0) &&
                 (hdr.hidden_size % 64 == 0) &&
                 (hdr.moe_inter_size % 64 == 0);
        if (can_q2) {
            uint64_t gu_elems = (gu_exp_bytes / 18) * 32;
            uint64_t dn_elems = (dn_exp_bytes / 18) * 32;
            hdr.tier_l_gate_up_bytes = (gu_elems / 64) * sizeof(BlockQ2_S);
            hdr.tier_l_down_bytes    = (dn_elems / 64) * sizeof(BlockQ2_S);
            hdr.tier_l_record_bytes  = align_up(hdr.tier_l_gate_up_bytes + hdr.tier_l_down_bytes, STMOE_ALIGN);
            hdr.flags |= FLAG_HAS_Q2_SHADOW;
        }
    }

    // Build Spine index (empty in --sidecar mode to save 1.5 GiB disk!)
    std::vector<SpineTensorDesc> sdescs;
    uint64_t spine_cursor = 0;
    if (!sidecar) {
        for (const auto* t : spine_tensors) {
            SpineTensorDesc d;
            memset(&d, 0, sizeof(d));
            snprintf(d.name, sizeof(d.name), "%s", t->name.c_str());
            spine_cursor = align_up(spine_cursor, 64);
            d.offset_in_spine = spine_cursor;
            d.nbytes = t->nbytes;
            d.quant_type = t->ttype;
            d.ndims = (uint32_t)std::min<size_t>(t->dims.size(), 4);
            for (uint32_t i = 0; i < d.ndims; ++i) d.dims[i] = t->dims[i];
            sdescs.push_back(d);
            spine_cursor += t->nbytes;
        }
    }

    uint64_t total_exps    = (uint64_t)hdr.n_layers * hdr.n_experts;
    hdr.spine_index_offset = STMOE_ALIGN;
    hdr.spine_index_count  = sdescs.size();
    uint64_t idx_bytes     = align_up(std::max<size_t>(1, sdescs.size() * sizeof(SpineTensorDesc)), STMOE_ALIGN);

    hdr.lba_map_offset     = hdr.spine_index_offset + idx_bytes;
    hdr.lba_map_bytes      = total_exps * sizeof(uint16_t);
    uint64_t map_aligned   = align_up(hdr.lba_map_bytes, STMOE_ALIGN);

    uint64_t after_map = hdr.lba_map_offset + map_aligned;
    if (use_v3) {
        hdr.layer_desc_offset = after_map;
        hdr.layer_desc_bytes  = ldescs.size() * sizeof(LayerExpertDesc);
        after_map += align_up(std::max<uint64_t>(1, hdr.layer_desc_bytes), STMOE_ALIGN);
    }

    hdr.spine_data_offset  = after_map;
    hdr.spine_data_bytes   = sidecar ? 0 : align_up(spine_cursor, STMOE_ALIGN);

    hdr.tier_h_offset      = hdr.spine_data_offset + hdr.spine_data_bytes;
    if (use_v3) {
        uint64_t fcur = hdr.tier_h_offset;
        for (uint32_t L = 0; L < hdr.n_layers; ++L) {
            if (!ldescs[L].has_moe) continue;
            ldescs[L].file_offset = fcur;
            fcur += (uint64_t)hdr.n_experts * ldescs[L].record_bytes;
        }
        hdr.tier_h_total_bytes = fcur - hdr.tier_h_offset;
    } else {
        hdr.tier_h_total_bytes = total_exps * hdr.tier_h_record_bytes;
    }

    hdr.tier_l_offset      = hdr.tier_h_offset + hdr.tier_h_total_bytes;
    hdr.tier_l_total_bytes = can_q2 ? (total_exps * hdr.tier_l_record_bytes) : 0;

    uint64_t final_size = hdr.tier_l_offset + hdr.tier_l_total_bytes;

    // Optional Zone 3: NVMe-offloaded sparse PLE / Engram lookup table ("per_layer_token_embd.weight")
    if (ple_tensor && ple_tensor->dims.size() >= 2 && ple_tensor->dims[1] > 0) {
        hdr.ple_offset    = align_up(final_size, STMOE_ALIGN);
        hdr.ple_bytes     = ple_tensor->nbytes;
        hdr.ple_n_rows    = ple_tensor->dims[1];
        hdr.ple_row_elems = (uint32_t)ple_tensor->dims[0];
        hdr.ple_row_bytes = (uint32_t)(ple_tensor->nbytes / ple_tensor->dims[1]);
        hdr.ple_ggml_type = ple_tensor->ttype;
        hdr.flags        |= FLAG_HAS_PLE_TABLE;
        final_size        = align_up(hdr.ple_offset + hdr.ple_bytes, STMOE_ALIGN);
    }

    // Optional Co-Activation Clique ordering (CLIQ0001)
    std::vector<uint16_t> lba_map((size_t)total_exps);
    for (uint32_t L = 0; L < hdr.n_layers; ++L)
        for (uint32_t e = 0; e < hdr.n_experts; ++e)
            lba_map[L * hdr.n_experts + e] = (uint16_t)e;
    bool custom_cliques = false;
    if (!cliques_path.empty()) {
        FILE* cf = fopen(cliques_path.c_str(), "rb");
        if (!cf) { perror("open cliques"); close_shards(); return 1; }
        char cmagic[8]; uint32_t cl = 0, ce = 0;
        bool ok = (fread(cmagic, 1, 8, cf) == 8 && memcmp(cmagic, "CLIQ0001", 8) == 0 &&
                   fread(&cl, 4, 1, cf) == 1 && fread(&ce, 4, 1, cf) == 1 &&
                   cl == hdr.n_layers && ce == hdr.n_experts &&
                   fread(lba_map.data(), sizeof(uint16_t), lba_map.size(), cf) == lba_map.size());
        fclose(cf);
        if (!ok) { fprintf(stderr, "Error: invalid cliques file %s\n", cliques_path.c_str()); close_shards(); return 1; }
        hdr.flags |= FLAG_CLIQUE_ORDERED;
        custom_cliques = true;
    }

    printf("[stmoe_pack] Packing %s -> %s (%s, %s%s)\n",
           in_path.c_str(), out_path.c_str(),
           sidecar ? "sidecar" : "standalone",
           use_v3 ? (any_v3_bitplanes ? "v3 universal 3-plane" : "v3 universal RAW")
                  : (use_v2 ? "v2 3-plane MSB-Q4_0" : "v1"),
           custom_cliques ? " + CLIQ0001" : "");
    if (use_v3) {
        std::map<std::string, int> qhist;
        for (uint32_t L = 0; L < hdr.n_layers; ++L) {
            if (!ldescs[L].has_moe) continue;
            for (int r = 0; r < 3; ++r) {
                if (ldescs[L].roles[r].n_blocks == 0) continue;
                std::string k = std::string(ggml_type_name_str(ldescs[L].roles[r].ggml_type)) +
                                (ldescs[L].roles[r].encoding != (uint8_t)PlaneEncoding::RAW ? "(3-plane)" : "(raw)");
                qhist[k]++;
            }
        }
        std::string qsummary;
        for (const auto& kv : qhist) {
            if (!qsummary.empty()) qsummary += ", ";
            qsummary += kv.first + "x" + std::to_string(kv.second);
        }
        printf("  Arch=%s | MoE Layers=%u/%u | Experts=%u (top-%u) | MaxBase=%.3f MiB + MaxPlane=%.3f MiB (Total %.2f GiB, 0%% dup!)\n",
               arch.c_str(), n_moe_layers, hdr.n_layers, hdr.n_experts, hdr.top_k,
               v3_max_base / 1048576.0, v3_max_plane / 1048576.0, hdr.tier_h_total_bytes / 1073741824.0);
        printf("  Expert Tensor Encodings: %s\n", qsummary.c_str());
    } else if (use_v2) {
        printf("  Arch=%s | Layers=%u | Experts=%u (top-%u) | Base2=%.3f MiB + P1=%.3f MiB + P0=%.3f MiB = %.3f MiB/exp (Total %.2f GiB, 0%% dup!)\n",
               arch.c_str(), hdr.n_layers, hdr.n_experts, hdr.top_k,
               v2_base_b / 1048576.0, v2_plane_b / 1048576.0, v2_plane_b / 1048576.0,
               hdr.tier_h_record_bytes / 1048576.0, hdr.tier_h_total_bytes / 1073741824.0);
    } else {
        printf("  Arch=%s | Layers=%u | Experts=%u (top-%u) | Tier-H=%.3f MiB/exp (%.2f GiB) | Tier-L=%s (%.2f GiB)\n",
               arch.c_str(), hdr.n_layers, hdr.n_experts, hdr.top_k,
               hdr.tier_h_record_bytes / 1048576.0, hdr.tier_h_total_bytes / 1073741824.0,
               can_q2 ? "Q2_S 2.5bpw" : "disabled", hdr.tier_l_total_bytes / 1073741824.0);
    }
    fflush(stdout);

    int ofd = ::open(out_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (ofd < 0) { perror("open output stmoe"); close_shards(); return 1; }
    if (ftruncate(ofd, (off_t)final_size) != 0) { perror("ftruncate"); ::close(ofd); close_shards(); return 1; }

    // 1. Write 4 KiB Header + Spine Index + LBA map + v3 LayerExpertDesc table
    uint8_t hdr_page[STMOE_ALIGN];
    memset(hdr_page, 0, sizeof(hdr_page));
    memcpy(hdr_page, &hdr, sizeof(hdr));
    if (!pwrite_all(ofd, hdr_page, STMOE_ALIGN, 0)) { ::close(ofd); close_shards(); return 1; }
    if (!sdescs.empty()) {
        if (!pwrite_all(ofd, sdescs.data(), sdescs.size() * sizeof(SpineTensorDesc), hdr.spine_index_offset)) return 1;
    }
    if (!pwrite_all(ofd, lba_map.data(), hdr.lba_map_bytes, hdr.lba_map_offset)) return 1;
    if (use_v3 && !ldescs.empty()) {
        if (!pwrite_all(ofd, ldescs.data(), hdr.layer_desc_bytes, hdr.layer_desc_offset)) return 1;
    }

    // 2. Write Zone 0 Spine (if not --sidecar)
    if (!sidecar && !spine_tensors.empty()) {
        std::vector<uint8_t> copy_buf;
        for (size_t i = 0; i < spine_tensors.size(); ++i) {
            const auto* t = spine_tensors[i];
            const auto& d = sdescs[i];
            copy_buf.resize((size_t)t->nbytes);
            if (!pread_all(shard_fds[t->shard_idx], copy_buf.data(), (size_t)t->nbytes,
                           t->shard_data_offset + t->rel_offset)) return 1;
            if (!pwrite_all(ofd, copy_buf.data(), (size_t)t->nbytes, hdr.spine_data_offset + d.offset_in_spine)) return 1;
        }
    }

    // 3. Single-pass Low-RAM Micro-Batched Expert Repacking
    if (use_v3) {
        std::vector<uint8_t> rbuf[3];
        std::vector<uint8_t> out_batch;

        for (uint32_t L = 0; L < hdr.n_layers; ++L) {
            const LayerExpertDesc& ld = ldescs[L];
            if (!ld.has_moe) continue;
            const auto& lr = lexps[L];
            const GgufTensor* rtens[3] = {
                ld.is_fused_gu ? lr.gate_up : lr.gate,
                ld.is_fused_gu ? nullptr    : lr.up,
                lr.down
            };
            uint64_t rsz[3] = {0, 0, 0};
            for (int r = 0; r < 3; ++r) {
                if (rtens[r]) rsz[r] = rtens[r]->nbytes / hdr.n_experts;
            }
            // Cap micro-batch memory to <= 64 MiB even for coarse 96 MiB experts!
            uint32_t batch_e = (uint32_t)std::clamp<uint64_t>(
                (64ULL * 1024 * 1024) / std::max<uint64_t>(1, ld.record_bytes), 1ULL, 16ULL);
            for (int r = 0; r < 3; ++r) rbuf[r].resize((size_t)batch_e * rsz[r]);
            out_batch.resize((size_t)batch_e * ld.record_bytes);

            for (uint32_t e0 = 0; e0 < hdr.n_experts; e0 += batch_e) {
                uint32_t cnt = std::min(batch_e, hdr.n_experts - e0);
                for (int r = 0; r < 3; ++r) {
                    if (!rtens[r]) continue;
                    if (!pread_all(shard_fds[rtens[r]->shard_idx], rbuf[r].data(), (size_t)cnt * rsz[r],
                                   rtens[r]->shard_data_offset + rtens[r]->rel_offset + (uint64_t)e0 * rsz[r])) {
                        ::close(ofd); close_shards(); return 1;
                    }
                }
                int nt = std::max(1, std::min<int>(n_threads, (int)cnt));
                std::vector<std::thread> workers;
                for (int t = 0; t < nt; ++t) {
                    workers.emplace_back([&, t]() {
                        for (uint32_t j = (uint32_t)t; j < cnt; j += (uint32_t)nt) {
                            uint8_t* dst = out_batch.data() + (size_t)j * ld.record_bytes;
                            memset(dst, 0, ld.record_bytes);
                            uint8_t* base_dst = dst;
                            uint8_t* p1_dst   = dst + ld.base_bytes;
                            uint8_t* p0_dst   = dst + ld.base_bytes + ld.p1_bytes;
                            for (int r = 0; r < 3; ++r) {
                                if (!rtens[r]) continue;
                                encode_role_expert(ld.roles[r], rbuf[r].data() + (size_t)j * rsz[r],
                                                   base_dst, p1_dst, p0_dst);
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();

                if (!custom_cliques) {
                    uint64_t off = layer_base_offset(ld, e0);
                    if (!pwrite_all(ofd, out_batch.data(), (size_t)cnt * ld.record_bytes, off)) return 1;
                } else {
                    for (uint32_t j = 0; j < cnt; ++j) {
                        uint16_t dslot = lba_map[L * hdr.n_experts + (e0 + j)];
                        uint64_t off   = layer_base_offset(ld, dslot);
                        if (!pwrite_all(ofd, out_batch.data() + (size_t)j * ld.record_bytes,
                                        ld.record_bytes, off)) return 1;
                    }
                }
            }
            for (int fd : shard_fds) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            fdatasync(ofd);
            posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
            if ((L + 1) % 4 == 0 || (L + 1) == hdr.n_layers) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  [%2u/%2u layers] %.1f%% elapsed=%.1fs\n",
                       L + 1, hdr.n_layers, 100.0 * (L + 1) / hdr.n_layers, dt);
                fflush(stdout);
            }
        }
    } else {
        const uint32_t BATCH_E = (uint32_t)std::clamp<uint64_t>(
            (64ULL * 1024 * 1024) / std::max<uint64_t>(1, hdr.tier_h_record_bytes), 1ULL, 16ULL);
        std::vector<uint8_t> buf_gu_batch((size_t)BATCH_E * gu_exp_bytes);
        std::vector<uint8_t> buf_dn_batch((size_t)BATCH_E * dn_exp_bytes);
        std::vector<uint8_t> out_h_batch((size_t)BATCH_E * hdr.tier_h_record_bytes, 0);
        std::vector<uint8_t> out_l_batch(can_q2 ? (size_t)BATCH_E * hdr.tier_l_record_bytes : 0, 0);

        uint64_t gu_elems = can_q2 ? ((gu_exp_bytes / 18) * 32) : 0;
        uint64_t dn_elems = can_q2 ? ((dn_exp_bytes / 18) * 32) : 0;

        for (uint32_t L = 0; L < hdr.n_layers; ++L) {
            const auto& lr = lexps[L];
            if (!lr.down) continue;

            for (uint32_t e0 = 0; e0 < hdr.n_experts; e0 += BATCH_E) {
                uint32_t cnt = std::min(BATCH_E, hdr.n_experts - e0);

                if (lr.gate_up) {
                    if (!pread_all(shard_fds[lr.gate_up->shard_idx], buf_gu_batch.data(), (size_t)cnt * gu_exp_bytes,
                                   lr.gate_up->shard_data_offset + lr.gate_up->rel_offset + (uint64_t)e0 * gu_exp_bytes)) return 1;
                } else {
                    uint64_t g_sz = lr.gate->nbytes / hdr.n_experts;
                    uint64_t u_sz = lr.up->nbytes / hdr.n_experts;
                    std::vector<uint8_t> tg((size_t)cnt * g_sz), tu((size_t)cnt * u_sz);
                    if (!pread_all(shard_fds[lr.gate->shard_idx], tg.data(), tg.size(),
                                   lr.gate->shard_data_offset + lr.gate->rel_offset + (uint64_t)e0 * g_sz)) return 1;
                    if (!pread_all(shard_fds[lr.up->shard_idx], tu.data(), tu.size(),
                                   lr.up->shard_data_offset + lr.up->rel_offset + (uint64_t)e0 * u_sz)) return 1;
                    for (uint32_t j = 0; j < cnt; ++j) {
                        memcpy(buf_gu_batch.data() + j * gu_exp_bytes,        tg.data() + j * g_sz, g_sz);
                        memcpy(buf_gu_batch.data() + j * gu_exp_bytes + g_sz, tu.data() + j * u_sz, u_sz);
                    }
                }
                if (!pread_all(shard_fds[lr.down->shard_idx], buf_dn_batch.data(), (size_t)cnt * dn_exp_bytes,
                               lr.down->shard_data_offset + lr.down->rel_offset + (uint64_t)e0 * dn_exp_bytes)) return 1;

                int nt = std::max(1, std::min<int>(n_threads, (int)cnt));
                std::vector<std::thread> workers;
                for (int t = 0; t < nt; ++t) {
                    workers.emplace_back([&, t]() {
                        for (uint32_t j = (uint32_t)t; j < cnt; j += (uint32_t)nt) {
                            uint8_t* dst_h = out_h_batch.data() + j * hdr.tier_h_record_bytes;
                            const uint8_t* src_gu = buf_gu_batch.data() + j * gu_exp_bytes;
                            const uint8_t* src_dn = buf_dn_batch.data() + j * dn_exp_bytes;
                            if (use_v2) {
                                memset(dst_h, 0, (size_t)hdr.tier_h_record_bytes);
                                BlockBase2* bptr = (BlockBase2*)dst_h;
                                uint32_t*   p1   = (uint32_t*)(dst_h + v2_base_b);
                                uint32_t*   p0   = (uint32_t*)(dst_h + v2_base_b + v2_plane_b);
                                q4_0_to_bitplane_v2((const BlockQ4_0*)src_gu, bptr, p1, p0, (size_t)v2_gu_blks);
                                q4_0_to_bitplane_v2((const BlockQ4_0*)src_dn,
                                                    bptr + v2_gu_blks, p1 + v2_gu_blks, p0 + v2_gu_blks,
                                                    (size_t)v2_dn_blks);
                            } else {
                                memcpy(dst_h, src_gu, (size_t)gu_exp_bytes);
                                memcpy(dst_h + gu_exp_bytes, src_dn, (size_t)dn_exp_bytes);
                                size_t pad_h = (size_t)(hdr.tier_h_record_bytes - gu_exp_bytes - dn_exp_bytes);
                                if (pad_h > 0) memset(dst_h + gu_exp_bytes + dn_exp_bytes, 0, pad_h);

                                if (can_q2) {
                                    uint8_t* dst_l = out_l_batch.data() + j * hdr.tier_l_record_bytes;
                                    requantize_q4_0_to_q2_s((const BlockQ4_0*)src_gu, (BlockQ2_S*)dst_l, (size_t)gu_elems);
                                    requantize_q4_0_to_q2_s((const BlockQ4_0*)src_dn,
                                                            (BlockQ2_S*)(dst_l + hdr.tier_l_gate_up_bytes), (size_t)dn_elems);
                                    size_t pad_l = (size_t)(hdr.tier_l_record_bytes - hdr.tier_l_gate_up_bytes - hdr.tier_l_down_bytes);
                                    if (pad_l > 0) memset(dst_l + hdr.tier_l_gate_up_bytes + hdr.tier_l_down_bytes, 0, pad_l);
                                }
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();

                if (!custom_cliques) {
                    uint64_t off_h = expert_disk_offset(hdr, L, e0, false);
                    if (!pwrite_all(ofd, out_h_batch.data(), (size_t)cnt * hdr.tier_h_record_bytes, off_h)) return 1;
                    if (can_q2) {
                        uint64_t off_l = expert_disk_offset(hdr, L, e0, true);
                        if (!pwrite_all(ofd, out_l_batch.data(), (size_t)cnt * hdr.tier_l_record_bytes, off_l)) return 1;
                    }
                } else {
                    for (uint32_t j = 0; j < cnt; ++j) {
                        uint16_t dslot = lba_map[L * hdr.n_experts + (e0 + j)];
                        uint64_t off_h = expert_disk_offset(hdr, L, dslot, false);
                        if (!pwrite_all(ofd, out_h_batch.data() + j * hdr.tier_h_record_bytes,
                                        (size_t)hdr.tier_h_record_bytes, off_h)) return 1;
                        if (can_q2) {
                            uint64_t off_l = expert_disk_offset(hdr, L, dslot, true);
                            if (!pwrite_all(ofd, out_l_batch.data() + j * hdr.tier_l_record_bytes,
                                            (size_t)hdr.tier_l_record_bytes, off_l)) return 1;
                        }
                    }
                }
            }

            for (int fd : shard_fds) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            if ((L + 1) % 4 == 0 || (L + 1) == hdr.n_layers) {
                fdatasync(ofd);
                posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
            }
            if ((L + 1) % 5 == 0 || (L + 1) == hdr.n_layers) {
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  [%2u/%2u layers] %.1f%% elapsed=%.1fs\n",
                       L + 1, hdr.n_layers, 100.0 * (L + 1) / hdr.n_layers, dt);
                fflush(stdout);
            }
        }
    }

    // 4. Stream Zone 3: PLE / Engram sparse table verbatim (4 KiB-aligned, zero OS cache bloat!)
    if (ple_tensor && has_ple_table(hdr)) {
        auto tp0 = std::chrono::steady_clock::now();
        printf("[stmoe_pack] Streaming PLE/Engram table '%s' (%llu rows x %u elems, %s, %.2f GiB) -> Zone 3...\n",
               ple_tensor->name.c_str(), (unsigned long long)hdr.ple_n_rows, hdr.ple_row_elems,
               ggml_type_name_str(hdr.ple_ggml_type), hdr.ple_bytes / 1073741824.0);
        fflush(stdout);
        std::vector<uint8_t> ple_buf(16ULL * 1024 * 1024);
        int sfd = shard_fds[ple_tensor->shard_idx];
        uint64_t src_off = ple_tensor->shard_data_offset + ple_tensor->rel_offset;
        uint64_t dst_off = hdr.ple_offset;
        uint64_t rem = hdr.ple_bytes;
        uint64_t since_sync = 0;
        while (rem > 0) {
            size_t chunk = (size_t)std::min<uint64_t>(rem, ple_buf.size());
            if (!pread_all(sfd, ple_buf.data(), chunk, src_off)) { ::close(ofd); close_shards(); return 1; }
            if (!pwrite_all(ofd, ple_buf.data(), chunk, dst_off)) { ::close(ofd); close_shards(); return 1; }
            src_off += chunk;
            dst_off += chunk;
            rem -= chunk;
            since_sync += chunk;
            if (since_sync >= 128ULL * 1024 * 1024) {
                fdatasync(ofd);
                posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
                posix_fadvise(sfd, 0, 0, POSIX_FADV_DONTNEED);
                since_sync = 0;
            }
        }
        double dp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        printf("  PLE/Engram Zone 3 written (%.2f GiB in %.1fs)\n", hdr.ple_bytes / 1073741824.0, dp);
    }

    fsync(ofd);
    posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(ofd);

    if (!spine_out_path.empty()) {
        if (!write_spine_gguf(shard_fds, gm, spine_out_path, ple_min_bytes)) {
            close_shards();
            return 1;
        }
    }
    close_shards();

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Packed %s -> %s (%.2f GB in %.1f s, %.2f GB/s)\n",
           in_path.c_str(), out_path.c_str(), final_size / 1e9, dt, (final_size / 1e9) / std::max(dt, 1e-3));
    return 0;
}

// ============================================================================
// Mode 2: Full-Scale Gemma 4 26B A4B Exact-Geometry .stmoe Generator
// ============================================================================
static int cmd_gen_gemma4_26b(const std::string& out_path, bool build_q2, uint32_t n_layers) {
    auto t0 = std::chrono::steady_clock::now();
    StmoeHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = STMOE_MAGIC;
    hdr.version = STMOE_VERSION;
    hdr.arch = (uint32_t)ArchType::GEMMA4_MOE;
    hdr.flags = (build_q2 ? FLAG_HAS_Q2_SHADOW : 0) | FLAG_PARALLEL_SHARED_MLP | FLAG_K_EQ_V_GLOBAL;

    hdr.n_layers           = n_layers;
    hdr.hidden_size        = 2816;
    hdr.shared_inter_size  = 2112;
    hdr.moe_inter_size     = 704;
    hdr.n_experts          = 128;
    hdr.top_k              = 8;
    hdr.vocab_size         = 262144;
    hdr.n_heads            = 16;
    hdr.n_kv_heads_swa     = 8;
    hdr.n_kv_heads_global  = 2;
    hdr.head_dim_swa       = 256;
    hdr.head_dim_global    = 512;
    hdr.sliding_window     = 1024;
    hdr.global_attn_period = 6;
    hdr.spine_quant        = (uint32_t)QuantType::Q4_0;
    hdr.tier_h_quant       = (uint32_t)QuantType::Q4_0;
    hdr.tier_l_quant       = (uint32_t)QuantType::Q2_S;
    snprintf(hdr.model_name, sizeof(hdr.model_name), "Gemma-4-26B-A4B-QAT-Q4_0-ExactGeo");

    uint64_t gu_elems = (uint64_t)(2 * hdr.moe_inter_size) * hdr.hidden_size;
    uint64_t dn_elems = (uint64_t)hdr.hidden_size * hdr.moe_inter_size;
    hdr.tier_h_gate_up_bytes = (gu_elems / 32) * sizeof(BlockQ4_0);
    hdr.tier_h_down_bytes    = (dn_elems / 32) * sizeof(BlockQ4_0);
    hdr.tier_h_record_bytes  = align_up(hdr.tier_h_gate_up_bytes + hdr.tier_h_down_bytes, STMOE_ALIGN);

    if (build_q2) {
        hdr.tier_l_gate_up_bytes = (gu_elems / 64) * sizeof(BlockQ2_S);
        hdr.tier_l_down_bytes    = (dn_elems / 64) * sizeof(BlockQ2_S);
        hdr.tier_l_record_bytes  = align_up(hdr.tier_l_gate_up_bytes + hdr.tier_l_down_bytes, STMOE_ALIGN);
    }

    std::vector<SpineTensorDesc> sdescs;
    uint64_t spine_cursor = 0;
    auto add_spine = [&](const std::string& name, uint64_t nbytes, QuantType qt, uint64_t d0, uint64_t d1 = 0) {
        SpineTensorDesc d;
        memset(&d, 0, sizeof(d));
        snprintf(d.name, sizeof(d.name), "%s", name.c_str());
        spine_cursor = align_up(spine_cursor, 64);
        d.offset_in_spine = spine_cursor;
        d.nbytes = nbytes;
        d.quant_type = (uint32_t)qt;
        d.ndims = d1 ? 2 : 1;
        d.dims[0] = d0; d.dims[1] = d1;
        sdescs.push_back(d);
        spine_cursor += nbytes;
    };

    uint64_t emb_bytes = ((uint64_t)hdr.vocab_size * hdr.hidden_size / 32) * sizeof(BlockQ4_0);
    add_spine("token_embd.weight", emb_bytes, QuantType::Q4_0, hdr.hidden_size, hdr.vocab_size);
    add_spine("output_norm.weight", hdr.hidden_size * 4, QuantType::F32, hdr.hidden_size);

    for (uint32_t L = 0; L < hdr.n_layers; ++L) {
        bool is_global = ((L + 1) % hdr.global_attn_period == 0);
        uint64_t hdim = is_global ? hdr.head_dim_global : hdr.head_dim_swa;
        uint64_t kv_h = is_global ? hdr.n_kv_heads_global : hdr.n_kv_heads_swa;
        uint64_t q_dim = hdr.n_heads * hdim;
        uint64_t kv_dim = kv_h * hdim;
        std::string p = "blk." + std::to_string(L) + ".";

        add_spine(p + "attn_q.weight", (q_dim * hdr.hidden_size / 32) * 18, QuantType::Q4_0, hdr.hidden_size, q_dim);
        add_spine(p + "attn_k.weight", (kv_dim * hdr.hidden_size / 32) * 18, QuantType::Q4_0, hdr.hidden_size, kv_dim);
        if (!is_global)
            add_spine(p + "attn_v.weight", (kv_dim * hdr.hidden_size / 32) * 18, QuantType::Q4_0, hdr.hidden_size, kv_dim);
        add_spine(p + "attn_output.weight", (hdr.hidden_size * q_dim / 32) * 18, QuantType::Q4_0, q_dim, hdr.hidden_size);

        uint64_t mlp_b = ((uint64_t)hdr.shared_inter_size * hdr.hidden_size / 32) * 18;
        add_spine(p + "ffn_gate.weight", mlp_b, QuantType::Q4_0, hdr.hidden_size, hdr.shared_inter_size);
        add_spine(p + "ffn_up.weight",   mlp_b, QuantType::Q4_0, hdr.hidden_size, hdr.shared_inter_size);
        add_spine(p + "ffn_down.weight", mlp_b, QuantType::Q4_0, hdr.shared_inter_size, hdr.hidden_size);
        add_spine(p + "ffn_gate_inp.weight", (uint64_t)hdr.n_experts * hdr.hidden_size * 4, QuantType::F32, hdr.hidden_size, hdr.n_experts);
        add_spine(p + "ffn_gate_inp.scale",  hdr.hidden_size * 4, QuantType::F32, hdr.hidden_size);
        add_spine(p + "ffn_down_exps.scale", hdr.n_experts * 4, QuantType::F32, hdr.n_experts);
    }

    uint64_t total_exps    = (uint64_t)hdr.n_layers * hdr.n_experts;
    hdr.spine_index_offset = STMOE_ALIGN;
    hdr.spine_index_count  = sdescs.size();
    uint64_t idx_bytes     = align_up(sdescs.size() * sizeof(SpineTensorDesc), STMOE_ALIGN);
    hdr.lba_map_offset     = hdr.spine_index_offset + idx_bytes;
    hdr.lba_map_bytes      = total_exps * sizeof(uint16_t);
    uint64_t map_aligned   = align_up(hdr.lba_map_bytes, STMOE_ALIGN);
    hdr.spine_data_offset  = hdr.lba_map_offset + map_aligned;
    hdr.spine_data_bytes   = align_up(spine_cursor, STMOE_ALIGN);
    hdr.tier_h_offset      = hdr.spine_data_offset + hdr.spine_data_bytes;
    hdr.tier_h_total_bytes = total_exps * hdr.tier_h_record_bytes;
    hdr.tier_l_offset      = hdr.tier_h_offset + hdr.tier_h_total_bytes;
    hdr.tier_l_total_bytes = build_q2 ? (total_exps * hdr.tier_l_record_bytes) : 0;

    int ofd = ::open(out_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (ofd < 0) { perror("open out_path"); return 1; }

    uint8_t hdr_page[STMOE_ALIGN];
    memset(hdr_page, 0, sizeof(hdr_page));
    memcpy(hdr_page, &hdr, sizeof(hdr));
    if (!write_all(ofd, hdr_page, STMOE_ALIGN)) return 1;
    if (!write_all(ofd, sdescs.data(), sdescs.size() * sizeof(SpineTensorDesc))) return 1;
    if (!write_zeros(ofd, (size_t)(idx_bytes - sdescs.size() * sizeof(SpineTensorDesc)))) return 1;

    std::vector<uint16_t> lba_map((size_t)total_exps);
    for (uint32_t L = 0; L < hdr.n_layers; ++L)
        for (uint32_t e = 0; e < hdr.n_experts; ++e)
            lba_map[L * hdr.n_experts + e] = (uint16_t)e;
    if (!write_all(ofd, lba_map.data(), hdr.lba_map_bytes)) return 1;
    if (!write_zeros(ofd, (size_t)(map_aligned - hdr.lba_map_bytes))) return 1;

    std::mt19937 rng(20261230);
    std::vector<uint8_t> chunk_q4(16ULL * 1024 * 1024);
    BlockQ4_0* bq4 = (BlockQ4_0*)chunk_q4.data();
    uint16_t small_scale = f32_to_f16(0.004f);
    for (size_t i = 0; i < chunk_q4.size() / sizeof(BlockQ4_0); ++i) {
        bq4[i].d = small_scale;
        for (int j = 0; j < 16; ++j) bq4[i].qs[j] = (uint8_t)rng();
    }
    uint64_t rem = hdr.spine_data_bytes;
    while (rem > 0) {
        size_t c = (size_t)std::min<uint64_t>(rem, chunk_q4.size());
        if (!write_all(ofd, chunk_q4.data(), c)) return 1;
        rem -= c;
    }

    const uint32_t BATCH = 16;
    std::vector<uint8_t> batch_buf((size_t)BATCH * hdr.tier_h_record_bytes);
    for (uint32_t i = 0; i < BATCH; ++i)
        memcpy(batch_buf.data() + i * hdr.tier_h_record_bytes, chunk_q4.data(), (size_t)hdr.tier_h_record_bytes);
    for (uint64_t w = 0; w < total_exps; ) {
        uint32_t cnt = (uint32_t)std::min<uint64_t>(BATCH, total_exps - w);
        for (uint32_t i = 0; i < cnt; ++i) {
            uint64_t gid = w + i;
            uint64_t* tail = (uint64_t*)(batch_buf.data() + (i + 1) * hdr.tier_h_record_bytes - 16);
            tail[0] = 0x51345F3000000000ULL | gid;
            tail[1] = gid * 0x9E3779B97F4A7C15ULL;
        }
        if (!write_all(ofd, batch_buf.data(), (size_t)cnt * hdr.tier_h_record_bytes)) return 1;
        w += cnt;
    }
    if (build_q2) {
        std::vector<uint8_t> tmpl_q2((size_t)hdr.tier_l_record_bytes, 0);
        BlockQ2_S* bq2 = (BlockQ2_S*)tmpl_q2.data();
        uint16_t q2_d = f32_to_f16(0.01f), q2_m = f32_to_f16(-0.015f);
        for (size_t i = 0; i < (hdr.tier_l_gate_up_bytes + hdr.tier_l_down_bytes) / sizeof(BlockQ2_S); ++i) {
            bq2[i].d = q2_d; bq2[i].m = q2_m;
            for (int j = 0; j < 16; ++j) bq2[i].qs[j] = (uint8_t)rng();
        }
        std::vector<uint8_t> b2((size_t)32 * hdr.tier_l_record_bytes);
        for (uint32_t i = 0; i < 32; ++i) memcpy(b2.data() + i * hdr.tier_l_record_bytes, tmpl_q2.data(), tmpl_q2.size());
        for (uint64_t w = 0; w < total_exps; ) {
            uint32_t cnt = (uint32_t)std::min<uint64_t>(32, total_exps - w);
            if (!write_all(ofd, b2.data(), (size_t)cnt * hdr.tier_l_record_bytes)) return 1;
            w += cnt;
        }
    }
    fsync(ofd);
    ::close(ofd);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Generated %s in %.2f s\n", out_path.c_str(), dt);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n"
                        "  %s pack <input.gguf> <output.stmoe> [--v2|--v3] [--no-q2] [--sidecar] [--cliques FILE] [--spine FILE] [--threads N]\n"
                        "  %s spine <input.gguf> <output.spine.gguf>\n"
                        "  %s gen-gemma4-26b <output.stmoe> [--no-q2] [--layers N]\n",
                argv[0], argv[0], argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    bool build_q2 = true;
    bool sidecar = false;
    bool v2_bitplane = false;
    bool force_v3 = false;
    std::string cliques_path;
    std::string spine_out_path;
    uint32_t layers = 30;
    uint64_t ple_min_bytes = 256ULL * 1024 * 1024; // Auto-offload PLE/Engram tables >= 256 MiB
    int threads = (int)std::max(1u, std::thread::hardware_concurrency() / 2);
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--no-q2") == 0) build_q2 = false;
        else if (strcmp(argv[i], "--sidecar") == 0) sidecar = true;
        else if (strcmp(argv[i], "--v2") == 0) v2_bitplane = true;
        else if (strcmp(argv[i], "--v3") == 0) { v2_bitplane = true; force_v3 = true; }
        else if (strcmp(argv[i], "--cliques") == 0 && i + 1 < argc) cliques_path = argv[++i];
        else if (strcmp(argv[i], "--spine") == 0 && i + 1 < argc) spine_out_path = argv[++i];
        else if (strcmp(argv[i], "--ple-min-mb") == 0 && i + 1 < argc) ple_min_bytes = (uint64_t)atoll(argv[++i]) * 1024ULL * 1024ULL;
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    }
    if (mode == "pack" && argc >= 4) return cmd_pack_gguf(argv[2], argv[3], build_q2, sidecar, v2_bitplane, force_v3, cliques_path, spine_out_path, threads, ple_min_bytes);
    if (mode == "spine" && argc >= 4) return cmd_spine_gguf(argv[2], argv[3], ple_min_bytes);
    if (mode == "gen-gemma4-26b" && argc >= 3) return cmd_gen_gemma4_26b(argv[2], build_q2, layers);
    fprintf(stderr, "Invalid arguments\n");
    return 1;
}
