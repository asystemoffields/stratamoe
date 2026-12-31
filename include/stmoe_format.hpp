#pragma once
// StrataMoE Binary Container Format Specification (.stmoe v1 / v2 / v3 Universal Multi-GGUF)
// Designed for O_DIRECT 4 KiB-aligned zero-copy NVMe streaming of sparse MoE models
// on memory-constrained consumer hardware (4 GB - 16 GB RAM).
//
// Format generations (100% backward compatible):
//   v1: Homogeneous Tier-H (raw GGML) + optional Tier-L (Q2_S shadow)
//   v2: Homogeneous 3-plane exact-lossless MSB-Q4_0 [Base(2.5b) | P1(1b) | P0(1b)]
//   v3: Universal per-layer/per-role descriptor table (LayerExpertDesc[n_layers]):
//       - Native lossless 3-plane bitplanes for Q4_0, Q4_K, Q5_K, Q6_K, and MXFP4 (0% disk dup!)
//       - Mixed per-layer & per-role quants (e.g. Q4_K_M / UD-Q4_K_XL with Q4_K + Q5_K + Q6_K)
//       - Universal ENC_RAW lossless streaming for ALL other GGML types (IQ4_XS, IQ4_NL,
//         Q3_K, Q2_K, Q8_0, F16, BF16, etc.)
//       - Dense leading/alternating layers (has_moe=0), fused or separate gate/up, split GGUFs

#include <cstdint>
#include <cstring>

namespace stratamoe {

static constexpr uint32_t STMOE_MAGIC      = 0x454F4D53; // "SMOE"
static constexpr uint32_t STMOE_VERSION    = 1;
static constexpr uint32_t STMOE_VERSION_V2 = 2;          // Homogeneous 3-plane MSB-Q4_0
static constexpr uint32_t STMOE_VERSION_V3 = 3;          // Universal per-layer descriptor + multi-quant 3-plane/RAW
static constexpr uint64_t STMOE_ALIGN      = 4096ULL;    // Mandatory 4 KiB alignment for O_DIRECT

inline constexpr uint64_t align_up(uint64_t v, uint64_t a = STMOE_ALIGN) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

enum class QuantType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,   // GGML Q4_0:  32w ->  18 B (4.50 bpw)
    Q4_1    = 3,   // GGML Q4_1:  32w ->  20 B (5.00 bpw)
    Q5_0    = 6,   // GGML Q5_0:  32w ->  22 B (5.50 bpw)
    Q5_1    = 7,   // GGML Q5_1:  32w ->  24 B (6.00 bpw)
    Q8_0    = 8,   // GGML Q8_0:  32w ->  34 B (8.50 bpw)
    Q2_K    = 10,  // GGML Q2_K: 256w ->  84 B (2.63 bpw)
    Q3_K    = 11,  // GGML Q3_K: 256w -> 110 B (3.44 bpw)
    Q4_K    = 12,  // GGML Q4_K: 256w -> 144 B (4.50 bpw)
    Q5_K    = 13,  // GGML Q5_K: 256w -> 176 B (5.50 bpw)
    Q6_K    = 14,  // GGML Q6_K: 256w -> 210 B (6.56 bpw)
    IQ4_NL  = 20,  // GGML IQ4_NL: 32w -> 18 B (4.50 bpw)
    IQ4_XS  = 23,  // GGML IQ4_XS: 256w -> 136 B (4.25 bpw)
    BF16    = 30,
    MXFP4   = 39,  // GGML MXFP4: 32w ->  17 B (4.25 bpw)
    Q2_S    = 100, // Legacy StrataMoE v1 Q2_S: 64w -> 20 B (2.50 bpw)
};

enum class PlaneEncoding : uint8_t {
    RAW      = 0, // Raw GGML tensor bytes in Base (lossless universal fallback for ALL GGML quant types)
    BP_Q4_0  = 1, // Lossless 3-plane MSB-Q4_0:  10 B Base +  4 B P1 +  4 B P0 per  32w (2.5/3.5/4.5 bpw)
    BP_Q4_K  = 2, // Lossless 3-plane MSB-Q4_K:  80 B Base + 32 B P1 + 32 B P0 per 256w (2.5/3.5/4.5 bpw)
    BP_Q6_K  = 3, // Lossless 3-plane MSB-Q6_K:  82 B Base + 64 B P1 + 64 B P0 per 256w (2.56/4.56/6.56 bpw)
    BP_MXFP4 = 4, // Lossless 3-plane MSB-MXFP4:  9 B Base +  4 B P1 +  4 B P0 per  32w (2.25/3.25/4.25 bpw)
    BP_Q5_K  = 5, // Lossless 3-plane MSB-Q5_K:  80 B Base + 32 B P1 + 64 B P0 per 256w (2.50/3.50/5.50 bpw)
};

enum class ArchType : uint32_t {
    GEMMA4_MOE   = 1,
    QWEN3_MOE    = 2,
    GENERIC_MOE  = 3,
    QWEN3_NEXT   = 4,
    GPT_OSS      = 5,
    OLMOE        = 6,
    DEEPSEEK_MOE = 7,
    MIXTRAL_MOE  = 8,
    QWEN4_EXP    = 9,
    DEEPSEEK4    = 10,
};

// Per-role tensor layout inside an expert record (v3)
// Role indices: [0] = GATE_UP (if fused) or GATE (if separate), [1] = UP (if separate), [2] = DOWN
struct RoleLayout {
    uint32_t ggml_type;  // Original GGML_TYPE_* of this tensor in this layer
    uint8_t  encoding;   // PlaneEncoding (RAW, BP_Q4_0, BP_Q4_K, BP_Q6_K, BP_MXFP4)
    uint8_t  pad[3];
    uint32_t n_blocks;   // Number of quant blocks per expert (or raw byte size if RAW)
    uint32_t base_off;   // Byte offset inside expert's Base buffer
    uint32_t p1_off;     // Byte offset inside expert's P1 buffer (0 if RAW)
    uint32_t p0_off;     // Byte offset inside expert's P0 buffer (0 if RAW)
};
static_assert(sizeof(RoleLayout) == 24, "RoleLayout must be 24 bytes");

// Per-layer descriptor stored in v3 .stmoe files (supports heterogeneous quants & dense layers!)
struct LayerExpertDesc {
    uint8_t    has_moe;       // 0 = dense layer (no routed experts), 1 = MoE layer
    uint8_t    is_fused_gu;   // 1 = gate_up fused (roles[0]=gate_up, roles[2]=down), 0 = gate + up + down
    uint8_t    has_bitplanes; // 1 = at least one role uses BP_* (p1_bytes > 0), 0 = all RAW
    uint8_t    pad0;
    uint32_t   record_bytes;  // align_up(base_bytes + p1_bytes + p0_bytes, 4096)
    uint32_t   base_bytes;    // 4 KiB-aligned Base size for this layer (<= max_base_bytes)
    uint32_t   p1_bytes;      // 4 KiB-aligned P1 size for this layer   (<= max_plane_bytes; 0 if all RAW)
    uint32_t   p0_bytes;      // 4 KiB-aligned P0 size for this layer   (<= max_plane_bytes; 0 if all RAW)
    uint32_t   pad1;
    uint64_t   file_offset;   // 4 KiB-aligned start offset of Layer L's [n_experts] records in .stmoe
    RoleLayout roles[3];      // [0]=GATE_UP or GATE, [1]=UP, [2]=DOWN
};
static_assert(sizeof(LayerExpertDesc) == 104, "LayerExpertDesc must be 104 bytes");

// Fixed 4 KiB header at file offset 0 (100% ABI compatible across v1, v2, v3)
struct alignas(64) StmoeHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t arch;
    uint32_t flags;             // See FLAG_* constants below

    // Model geometry
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t shared_inter_size; // 0 if no dense shared MLP
    uint32_t moe_inter_size;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t vocab_size;
    uint32_t n_heads;
    uint32_t n_kv_heads_swa;
    uint32_t n_kv_heads_global;
    uint32_t head_dim_swa;
    uint32_t head_dim_global;
    uint32_t sliding_window;
    uint32_t global_attn_period;

    // Quantization & expert record sizes (bytes, aligned to 4 KiB)
    uint32_t spine_quant;       // Primary QuantType for Spine
    uint32_t tier_h_quant;      // Primary QuantType for Tier-H experts (v3 uses LayerExpertDesc per tensor)
    uint32_t tier_l_quant;      // Legacy v1 Tier-L quant (Q2_S)
    uint32_t pad0;

    uint64_t tier_h_gate_up_bytes; // v1: raw bytes | v2: n_blocks_gu | v3: max_base_bytes (compat mirror)
    uint64_t tier_h_down_bytes;    // v1: raw bytes | v2: n_blocks_dn | v3: max_plane_bytes (compat mirror)
    uint64_t tier_h_record_bytes;  // Max 4 KiB-aligned record bytes across all MoE layers

    uint64_t tier_l_gate_up_bytes; // v1: Q2_S gu bytes | v2/v3: max_base_bytes (Pool A slab size)
    uint64_t tier_l_down_bytes;    // v1: Q2_S dn bytes | v2/v3: max_plane_bytes (Pool B slab size; 0 if pure RAW)
    uint64_t tier_l_record_bytes;  // v1: Q2_S record bytes | v2/v3: 0

    // Zone offsets & sizes (all 4 KiB aligned)
    uint64_t spine_index_offset;   // Array of SpineTensorDesc
    uint64_t spine_index_count;
    uint64_t spine_data_offset;    // Zone 0: Sequential Resident Spine blob
    uint64_t spine_data_bytes;

    uint64_t tier_h_offset;        // Zone 1: Contiguous expert records
    uint64_t tier_h_total_bytes;

    uint64_t tier_l_offset;        // Zone 2: Legacy v1 Tier-L shadow experts (0 in v2/v3)
    uint64_t tier_l_total_bytes;

    uint64_t lba_map_offset;       // [n_layers][n_experts] uint16_t logical->disk slot map
    uint64_t lba_map_bytes;

    char model_name[128];

    // v3 extension fields (occupy first 16 bytes of former reserved[], zero in v1/v2!)
    uint64_t layer_desc_offset;    // 4 KiB-aligned offset of LayerExpertDesc[n_layers] (0 in v1/v2)
    uint64_t layer_desc_bytes;     // n_layers * sizeof(LayerExpertDesc) (0 in v1/v2)

    // v4 extension fields: NVMe-offloaded sparse PLE / Engram lookup table ("per_layer_token_embd.weight")
    // Zero in all existing v1/v2/v3 packs -> 100% backwards-compatible!
    uint64_t ple_offset;           // 4 KiB-aligned file offset of raw per_layer_token_embd.weight blob
    uint64_t ple_bytes;            // Exact byte size of per_layer_token_embd.weight (0 if absent)
    uint64_t ple_n_rows;           // Number of rows ne[1] (e.g. 160,003,584 for Qwen4-35B-A3B)
    uint32_t ple_row_elems;        // Elements per row ne[0] (e.g. 128 for Qwen4, 256 for DeepSeek-V4.1)
    uint32_t ple_row_bytes;        // Byte stride per row (e.g. 72 B for 128 IQ4_NL)
    uint32_t ple_ggml_type;        // GGML type ID (e.g. 20 = IQ4_NL, 2 = Q4_0, 30 = BF16, 8 = Q8_0)
    uint32_t ple_pad;

    uint8_t reserved[4096 - 128 - 256 - 16 - 40]; // Padded cleanly to 4 KiB
};

static_assert(sizeof(StmoeHeader) <= 4096, "StmoeHeader must fit inside 4 KiB");

struct SpineTensorDesc {
    char name[64];
    uint64_t offset_in_spine;
    uint64_t nbytes;
    uint32_t quant_type;
    uint32_t ndims;
    uint64_t dims[4];
};

static constexpr uint32_t FLAG_HAS_Q2_SHADOW       = 1u << 0;
static constexpr uint32_t FLAG_PARALLEL_SHARED_MLP = 1u << 1;
static constexpr uint32_t FLAG_K_EQ_V_GLOBAL       = 1u << 2;
static constexpr uint32_t FLAG_BITPLANE_V2         = 1u << 3; // Uses progressive 3-plane bitplanes (v2 or v3)
static constexpr uint32_t FLAG_CLIQUE_ORDERED      = 1u << 4; // lba_map_ uses co-activation clique disk ordering
static constexpr uint32_t FLAG_PER_LAYER_DESC      = 1u << 5; // v3 per-layer/per-role LayerExpertDesc table present
static constexpr uint32_t FLAG_HAS_PLE_TABLE       = 1u << 6; // v4 NVMe-offloaded per_layer_token_embd.weight zone

inline bool has_ple_table(const StmoeHeader& h) {
    return ((h.flags & FLAG_HAS_PLE_TABLE) != 0) && h.ple_bytes > 0 && h.ple_row_bytes > 0 && h.ple_n_rows > 0;
}

inline bool is_v3_universal(const StmoeHeader& h) {
    return (h.version >= STMOE_VERSION_V3) && ((h.flags & FLAG_PER_LAYER_DESC) != 0);
}

inline bool is_v2_bitplane(const StmoeHeader& h) {
    return (h.version >= STMOE_VERSION_V2) && ((h.flags & FLAG_BITPLANE_V2) != 0);
}

// Whether runtime should use the Dual-Pool BitplaneCache engine (v2 homogeneous OR v3 universal)
inline bool uses_bp_engine(const StmoeHeader& h) {
    return is_v2_bitplane(h) || is_v3_universal(h);
}

inline uint64_t v2_n_blocks_gu(const StmoeHeader& h)   { return h.tier_h_gate_up_bytes; }
inline uint64_t v2_n_blocks_down(const StmoeHeader& h) { return h.tier_h_down_bytes; }
inline uint64_t v2_base_bytes(const StmoeHeader& h)    { return h.tier_l_gate_up_bytes; }
inline uint64_t v2_plane_bytes(const StmoeHeader& h)   { return h.tier_l_down_bytes; }

inline uint64_t v2_base_offset(const StmoeHeader& h, uint32_t layer, uint32_t disk_slot) {
    return h.tier_h_offset + ((uint64_t)layer * h.n_experts + disk_slot) * h.tier_h_record_bytes;
}
inline uint64_t v2_p1_offset(const StmoeHeader& h, uint32_t layer, uint32_t disk_slot) {
    return v2_base_offset(h, layer, disk_slot) + v2_base_bytes(h);
}
inline uint64_t v2_p0_offset(const StmoeHeader& h, uint32_t layer, uint32_t disk_slot) {
    return v2_base_offset(h, layer, disk_slot) + v2_base_bytes(h) + v2_plane_bytes(h);
}

// Per-layer exact disk offset helpers for v3 (work identically for synthesized v2 descriptors too!)
inline uint64_t layer_base_offset(const LayerExpertDesc& ld, uint32_t disk_slot) {
    return ld.file_offset + (uint64_t)disk_slot * ld.record_bytes;
}
inline uint64_t layer_p1_offset(const LayerExpertDesc& ld, uint32_t disk_slot) {
    return layer_base_offset(ld, disk_slot) + ld.base_bytes;
}
inline uint64_t layer_p0_offset(const LayerExpertDesc& ld, uint32_t disk_slot) {
    return layer_base_offset(ld, disk_slot) + ld.base_bytes + ld.p1_bytes;
}

// Helper to compute exact byte offset of an expert on disk (v1 & v2 base)
inline uint64_t expert_disk_offset(const StmoeHeader& h,
                                   uint32_t layer,
                                   uint32_t disk_slot,
                                   bool use_tier_l) {
    uint64_t idx = (uint64_t)layer * h.n_experts + disk_slot;
    if (use_tier_l && !is_v2_bitplane(h) && !is_v3_universal(h)) {
        return h.tier_l_offset + idx * h.tier_l_record_bytes;
    }
    return h.tier_h_offset + idx * h.tier_h_record_bytes;
}

} // namespace stratamoe
