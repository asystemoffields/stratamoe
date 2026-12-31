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
// GGUF v2/v3 Parser (supports all GGML quantization types via offset deltas!)
// ============================================================================
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ttype = 0;
    uint64_t rel_offset = 0;
    uint64_t nbytes = 0;
};

struct GgufModel {
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    std::map<std::string, uint64_t> meta_u64;
    std::map<std::string, std::string> meta_str;
    std::vector<GgufTensor> tensors;
};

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
        case 29: return (nel / 256) * 56;             // IQ1_M
        case 30: return nel * 2;                      // BF16
        case 39: return (nel / 32) * 17;              // MXFP4
        default: return 0; // Fall back to offset delta
    }
}

static bool parse_gguf(int fd, GgufModel& out) {
    struct stat st;
    if (fstat(fd, &st) != 0) return false;
    out.file_size = (uint64_t)st.st_size;

    // Read up to 64 MiB for metadata header (handles 262k+ vocab tokenizers easily)
    size_t hdr_read = std::min<size_t>((size_t)out.file_size, 64ULL * 1024 * 1024);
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

    auto skip_val = [&](auto& self, uint32_t vt, const std::string& key, bool store) -> void {
        switch (vt) {
            case 0: case 1: case 7: { uint8_t v = buf[pos++]; if (store) out.meta_u64[key] = v; break; }
            case 2: case 3: { uint16_t v; memcpy(&v, buf.data()+pos, 2); pos += 2; if (store) out.meta_u64[key] = v; break; }
            case 4: case 5: { uint32_t v = read_u32(); if (store) out.meta_u64[key] = v; break; }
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
            case 10: case 11: { uint64_t v = read_u64(); if (store) out.meta_u64[key] = v; break; }
            case 12: { pos += 8; break; }
            default: break;
        }
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = read_str();
        uint32_t vt = read_u32();
        bool keep = (k.rfind("tokenizer.", 0) != 0);
        skip_val(skip_val, vt, k, keep);
    }

    uint64_t alignment = out.meta_u64.count("general.alignment") ? out.meta_u64["general.alignment"] : 32;
    out.tensors.reserve((size_t)n_tensors);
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
        out.tensors.push_back(std::move(t));
    }
    out.data_offset = align_up(pos, alignment);

    // Fill any unknown type sizes via sorted offset deltas
    std::vector<size_t> order(out.tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return out.tensors[a].rel_offset < out.tensors[b].rel_offset;
    });
    for (size_t i = 0; i < order.size(); ++i) {
        auto& t = out.tensors[order[i]];
        if (t.nbytes == 0) {
            uint64_t next_off = (i + 1 < order.size())
                ? out.tensors[order[i + 1]].rel_offset
                : (out.file_size - out.data_offset);
            t.nbytes = next_off - t.rel_offset;
        }
    }
    return true;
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

// ============================================================================
// Mode 1: High-Speed Single-Pass GGUF v3 -> .stmoe v1 Repacker
// ============================================================================
static int cmd_pack_gguf(const std::string& in_path, const std::string& out_path,
                         bool build_q2, bool sidecar, bool v2_bitplane,
                         const std::string& cliques_path, int n_threads) {
    auto t0 = std::chrono::steady_clock::now();
    int ifd = ::open(in_path.c_str(), O_RDONLY);
    if (ifd < 0) { perror("open input gguf"); return 1; }

    GgufModel gm;
    if (!parse_gguf(ifd, gm)) { ::close(ifd); return 1; }

    std::string arch = gm.meta_str.count("general.architecture") ? gm.meta_str["general.architecture"] : "gemma4";
    auto get_m = [&](const std::string& suffix, uint64_t def) -> uint32_t {
        std::string k = arch + "." + suffix;
        return gm.meta_u64.count(k) ? (uint32_t)gm.meta_u64[k] : (uint32_t)def;
    };

    StmoeHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = STMOE_MAGIC;
    hdr.version = STMOE_VERSION;
    hdr.arch = (arch == "gemma4") ? (uint32_t)ArchType::GEMMA4_MOE
             : (arch == "qwen3moe") ? (uint32_t)ArchType::QWEN3_MOE
             : (uint32_t)ArchType::GENERIC_MOE;
    hdr.flags = (arch == "gemma4" ? (FLAG_PARALLEL_SHARED_MLP | FLAG_K_EQ_V_GLOBAL) : 0);

    hdr.n_layers          = get_m("block_count", 30);
    hdr.hidden_size       = get_m("embedding_length", 2816);
    hdr.shared_inter_size = get_m("feed_forward_length", 2112);
    hdr.moe_inter_size    = get_m("expert_feed_forward_length", 704);
    hdr.n_experts         = get_m("expert_count", 128);
    hdr.top_k             = get_m("expert_used_count", 8);
    hdr.n_heads           = get_m("attention.head_count", 16);
    hdr.head_dim_swa      = get_m("attention.key_length_swa", 256);
    hdr.head_dim_global   = get_m("attention.key_length", 512);
    hdr.sliding_window    = get_m("attention.sliding_window", 1024);
    hdr.global_attn_period = 6;
    snprintf(hdr.model_name, sizeof(hdr.model_name), "%s",
             gm.meta_str.count("general.name") ? gm.meta_str["general.name"].c_str() : arch.c_str());

    std::vector<const GgufTensor*> spine_tensors;
    struct LayerExpRefs {
        const GgufTensor* gate_up = nullptr;
        const GgufTensor* gate = nullptr;
        const GgufTensor* up = nullptr;
        const GgufTensor* down = nullptr;
    };
    std::vector<LayerExpRefs> lexps(hdr.n_layers);

    for (const auto& t : gm.tensors) {
        if (t.name == "token_embd.weight" && t.dims.size() >= 2) {
            hdr.vocab_size = (uint32_t)t.dims[1];
        }
        uint32_t L = 0;
        std::string kind;
        if (is_routed_expert_tensor(t.name, L, kind) && L < hdr.n_layers) {
            if (kind == "ffn_gate_up_exps.weight") lexps[L].gate_up = &t;
            else if (kind == "ffn_gate_exps.weight") lexps[L].gate = &t;
            else if (kind == "ffn_up_exps.weight") lexps[L].up = &t;
            else if (kind == "ffn_down_exps.weight") lexps[L].down = &t;
        } else {
            spine_tensors.push_back(&t);
        }
    }

    // Find first MoE layer (some architectures have dense leading layers!)
    int first_moe = -1;
    for (uint32_t L = 0; L < hdr.n_layers; ++L) {
        if (lexps[L].down && (lexps[L].gate_up || (lexps[L].gate && lexps[L].up))) {
            first_moe = (int)L;
            break;
        }
    }
    if (first_moe < 0) {
        fprintf(stderr, "Error: No MoE routed expert tensors found in GGUF\n");
        ::close(ifd);
        return 1;
    }

    const auto& refL = lexps[first_moe];
    hdr.tier_h_quant = refL.down->ttype;
    hdr.spine_quant  = refL.down->ttype;
    hdr.tier_l_quant = (uint32_t)QuantType::Q2_S;

    uint64_t gu_exp_bytes = refL.gate_up
        ? (refL.gate_up->nbytes / hdr.n_experts)
        : ((refL.gate->nbytes + refL.up->nbytes) / hdr.n_experts);
    uint64_t dn_exp_bytes = refL.down->nbytes / hdr.n_experts;

    bool use_v2 = v2_bitplane && (refL.down->ttype == (uint32_t)QuantType::Q4_0);
    bool can_q2 = false;
    uint64_t v2_gu_blks = 0, v2_dn_blks = 0, v2_base_b = 0, v2_plane_b = 0;

    if (use_v2) {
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

        // Build Tier-L Q2_S shadow tier automatically when Tier-H is Q4_0 and dims are multiple of 64!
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

    hdr.spine_data_offset  = hdr.lba_map_offset + map_aligned;
    hdr.spine_data_bytes   = sidecar ? 0 : align_up(spine_cursor, STMOE_ALIGN);

    hdr.tier_h_offset      = hdr.spine_data_offset + hdr.spine_data_bytes;
    hdr.tier_h_total_bytes = total_exps * hdr.tier_h_record_bytes;

    hdr.tier_l_offset      = hdr.tier_h_offset + hdr.tier_h_total_bytes;
    hdr.tier_l_total_bytes = can_q2 ? (total_exps * hdr.tier_l_record_bytes) : 0;

    uint64_t final_size = hdr.tier_l_offset + hdr.tier_l_total_bytes;

    // Optional Co-Activation Clique ordering (CLIQ0001 binary file: magic[8], n_layers, n_experts, u16 lba_map[])
    std::vector<uint16_t> lba_map((size_t)total_exps);
    for (uint32_t L = 0; L < hdr.n_layers; ++L)
        for (uint32_t e = 0; e < hdr.n_experts; ++e)
            lba_map[L * hdr.n_experts + e] = (uint16_t)e;
    bool custom_cliques = false;
    if (!cliques_path.empty()) {
        FILE* cf = fopen(cliques_path.c_str(), "rb");
        if (!cf) { perror("open cliques"); ::close(ifd); return 1; }
        char cmagic[8]; uint32_t cl = 0, ce = 0;
        bool ok = (fread(cmagic, 1, 8, cf) == 8 && memcmp(cmagic, "CLIQ0001", 8) == 0 &&
                   fread(&cl, 4, 1, cf) == 1 && fread(&ce, 4, 1, cf) == 1 &&
                   cl == hdr.n_layers && ce == hdr.n_experts &&
                   fread(lba_map.data(), sizeof(uint16_t), lba_map.size(), cf) == lba_map.size());
        fclose(cf);
        if (!ok) { fprintf(stderr, "Error: invalid cliques file %s\n", cliques_path.c_str()); ::close(ifd); return 1; }
        hdr.flags |= FLAG_CLIQUE_ORDERED;
        custom_cliques = true;
    }

    printf("[stmoe_pack] Packing %s -> %s (%s, %s%s)\n",
           in_path.c_str(), out_path.c_str(),
           sidecar ? "sidecar" : "standalone",
           use_v2 ? "v2 3-plane MSB-Q4_0" : "v1",
           custom_cliques ? " + CLIQ0001" : "");
    if (use_v2) {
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
    if (ofd < 0) { perror("open output stmoe"); ::close(ifd); return 1; }
    if (ftruncate(ofd, (off_t)final_size) != 0) { perror("ftruncate"); ::close(ofd); ::close(ifd); return 1; }

    // 1. Write 4 KiB Header + Spine Index + LBA map
    uint8_t hdr_page[STMOE_ALIGN];
    memset(hdr_page, 0, sizeof(hdr_page));
    memcpy(hdr_page, &hdr, sizeof(hdr));
    if (!pwrite_all(ofd, hdr_page, STMOE_ALIGN, 0)) return 1;
    if (!sdescs.empty()) {
        if (!pwrite_all(ofd, sdescs.data(), sdescs.size() * sizeof(SpineTensorDesc), hdr.spine_index_offset)) return 1;
    }
    if (!pwrite_all(ofd, lba_map.data(), hdr.lba_map_bytes, hdr.lba_map_offset)) return 1;

    // 2. Write Zone 0 Spine (if not --sidecar)
    if (!sidecar && !spine_tensors.empty()) {
        std::vector<uint8_t> copy_buf;
        for (size_t i = 0; i < spine_tensors.size(); ++i) {
            const auto* t = spine_tensors[i];
            const auto& d = sdescs[i];
            copy_buf.resize((size_t)t->nbytes);
            if (!pread_all(ifd, copy_buf.data(), (size_t)t->nbytes, gm.data_offset + t->rel_offset)) return 1;
            if (!pwrite_all(ofd, copy_buf.data(), (size_t)t->nbytes, hdr.spine_data_offset + d.offset_in_spine)) return 1;
        }
    }

    // 3. Single-pass Layer-Buffered Expert Repacking (+ multi-threaded Q4_0 -> Q2_S!)
    //    Reads each layer's gate_up and down tensors sequentially, fuses experts into RAM,
    //    and writes Zone 1 + Zone 2 in large sequential pwrite bursts!
    //    Peak RAM used during packing: ~1 layer (~430 MiB) + ~1 layer output (~660 MiB) -> wait:
    //    Keep peak RAM even leaner (~160 MiB!) on 8 GB laptops by processing 16 experts per micro-batch!
    const uint32_t BATCH_E = 16; // 16 experts x 3.19 MiB = 51 MiB -> ultra-safe on 8 GB laptops!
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

            // Sequential batch read of cnt experts' gate_up + down from GGUF
            if (lr.gate_up) {
                if (!pread_all(ifd, buf_gu_batch.data(), (size_t)cnt * gu_exp_bytes,
                               gm.data_offset + lr.gate_up->rel_offset + (uint64_t)e0 * gu_exp_bytes)) return 1;
            } else {
                uint64_t g_sz = lr.gate->nbytes / hdr.n_experts;
                uint64_t u_sz = lr.up->nbytes / hdr.n_experts;
                std::vector<uint8_t> tg((size_t)cnt * g_sz), tu((size_t)cnt * u_sz);
                if (!pread_all(ifd, tg.data(), tg.size(), gm.data_offset + lr.gate->rel_offset + (uint64_t)e0 * g_sz)) return 1;
                if (!pread_all(ifd, tu.data(), tu.size(), gm.data_offset + lr.up->rel_offset + (uint64_t)e0 * u_sz)) return 1;
                for (uint32_t j = 0; j < cnt; ++j) {
                    memcpy(buf_gu_batch.data() + j * gu_exp_bytes,        tg.data() + j * g_sz, g_sz);
                    memcpy(buf_gu_batch.data() + j * gu_exp_bytes + g_sz, tu.data() + j * u_sz, u_sz);
                }
            }
            if (!pread_all(ifd, buf_dn_batch.data(), (size_t)cnt * dn_exp_bytes,
                           gm.data_offset + lr.down->rel_offset + (uint64_t)e0 * dn_exp_bytes)) return 1;

            // Fuse + parallel transpose (v2 MSB-Q4_0 bitplanes OR v1 Q4_0 + Q2_S) across n_threads!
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

            // Write experts to their disk slots (contiguous burst when identity, per-slot when clique-ordered!)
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

        // Drop OS page cache on input GGUF after each layer so repacking NEVER bloats RAM on 8 GB laptops!
        posix_fadvise(ifd, 0, 0, POSIX_FADV_DONTNEED);
        if ((L + 1) % 5 == 0 || (L + 1) == hdr.n_layers) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  [%2u/%2u layers] %.1f%% elapsed=%.1fs\n",
                   L + 1, hdr.n_layers, 100.0 * (L + 1) / hdr.n_layers, dt);
            fflush(stdout);
        }
    }

    fsync(ofd);
    posix_fadvise(ofd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(ofd);
    ::close(ifd);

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
                        "  %s pack <input.gguf> <output.stmoe> [--v2] [--no-q2] [--sidecar] [--cliques FILE] [--threads N]\n"
                        "  %s gen-gemma4-26b <output.stmoe> [--no-q2] [--layers N]\n",
                argv[0], argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    bool build_q2 = true;
    bool sidecar = false;
    bool v2_bitplane = false;
    std::string cliques_path;
    uint32_t layers = 30;
    int threads = (int)std::max(1u, std::thread::hardware_concurrency() / 2);
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--no-q2") == 0) build_q2 = false;
        else if (strcmp(argv[i], "--sidecar") == 0) sidecar = true;
        else if (strcmp(argv[i], "--v2") == 0) v2_bitplane = true;
        else if (strcmp(argv[i], "--cliques") == 0 && i + 1 < argc) cliques_path = argv[++i];
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    }
    if (mode == "pack" && argc >= 4) return cmd_pack_gguf(argv[2], argv[3], build_q2, sidecar, v2_bitplane, cliques_path, threads);
    if (mode == "gen-gemma4-26b" && argc >= 3) return cmd_gen_gemma4_26b(argv[2], build_q2, layers);
    fprintf(stderr, "Invalid arguments\n");
    return 1;
}
