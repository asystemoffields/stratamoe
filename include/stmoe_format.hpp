#pragma once
// StrataMoE Binary Container Format Specification (.stmoe v1)
// Designed for O_DIRECT 4 KiB-aligned zero-copy NVMe streaming of sparse MoE models
// on memory-constrained consumer hardware (4 GB - 16 GB RAM).

#include <cstdint>
#include <cstring>

namespace stratamoe {

static constexpr uint32_t STMOE_MAGIC      = 0x454F4D53; // "SMOE"
static constexpr uint32_t STMOE_VERSION    = 1;
static constexpr uint32_t STMOE_VERSION_V2 = 2;          // Progressive 3-plane exact-lossless MSB-Q4_0
static constexpr uint64_t STMOE_ALIGN      = 4096ULL;    // Mandatory 4 KiB alignment for O_DIRECT

inline constexpr uint64_t align_up(uint64_t v, uint64_t a = STMOE_ALIGN) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

enum class QuantType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,   // GGML Q4_0: 32 weights -> fp16 scale + 16B nibbles = 18B (4.5 bpw)
    Q2_S = 100, // StrataMoE Q2_S: 64 weights -> fp16 scale + fp16 min + 16B 2-bit = 20B (2.5 bpw)
    Q6_K = 14,
};

enum class ArchType : uint32_t {
    GEMMA4_MOE = 1,
    QWEN3_MOE  = 2,
    GENERIC_MOE = 3,
};

// Fixed 4 KiB header at file offset 0
struct alignas(64) StmoeHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t arch;
    uint32_t flags;             // bit 0: has_q2_shadow, bit 1: parallel_shared_mlp, bit 2: k_eq_v_global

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
    uint32_t global_attn_period; // e.g., 6 for Gemma 4 (layers 5,11,17,23,29 are full_attention)

    // Quantization & expert record sizes (bytes, aligned to 4 KiB)
    uint32_t spine_quant;       // QuantType for attn & shared MLP
    uint32_t tier_h_quant;      // QuantType for Tier-H experts (Q4_0)
    uint32_t tier_l_quant;      // QuantType for Tier-L shadow experts (Q2_S)
    uint32_t pad0;

    uint64_t tier_h_gate_up_bytes; // Exact unpadded byte size of gate_up[e]
    uint64_t tier_h_down_bytes;    // Exact unpadded byte size of down[e]
    uint64_t tier_h_record_bytes;  // align_up(gate_up + down, 4096)

    uint64_t tier_l_gate_up_bytes;
    uint64_t tier_l_down_bytes;
    uint64_t tier_l_record_bytes;  // align_up(gate_up + down, 4096)

    // Zone offsets & sizes (all 4 KiB aligned)
    uint64_t spine_index_offset;   // Array of SpineTensorDesc
    uint64_t spine_index_count;
    uint64_t spine_data_offset;    // Zone 0: Sequential Resident Spine blob
    uint64_t spine_data_bytes;

    uint64_t tier_h_offset;        // Zone 1: [n_layers][n_experts] contiguous Tier-H experts
    uint64_t tier_h_total_bytes;

    uint64_t tier_l_offset;        // Zone 2: [n_layers][n_experts] contiguous Tier-L shadow experts
    uint64_t tier_l_total_bytes;

    uint64_t lba_map_offset;       // Optional [n_layers][n_experts] uint16_t logical->disk slot map
    uint64_t lba_map_bytes;        // (Supports co-activation LBA clustering without changing expert IDs!)

    char model_name[128];
    uint8_t reserved[4096 - 128 - 256]; // Padded cleanly to 4 KiB
};

static_assert(sizeof(StmoeHeader) <= 4096, "StmoeHeader must fit inside 4 KiB");

struct SpineTensorDesc {
    char name[64];
    uint64_t offset_in_spine; // Byte offset relative to header.spine_data_offset
    uint64_t nbytes;
    uint32_t quant_type;
    uint32_t ndims;
    uint64_t dims[4];
};

static constexpr uint32_t FLAG_HAS_Q2_SHADOW       = 1u << 0;
static constexpr uint32_t FLAG_PARALLEL_SHARED_MLP = 1u << 1;
static constexpr uint32_t FLAG_K_EQ_V_GLOBAL       = 1u << 2;
static constexpr uint32_t FLAG_BITPLANE_V2         = 1u << 3; // Progressive 3-plane [Base(2b) | P1(1b) | P0(1b)]
static constexpr uint32_t FLAG_CLIQUE_ORDERED      = 1u << 4; // lba_map_ uses co-activation clique disk ordering

inline bool is_v2_bitplane(const StmoeHeader& h) {
    return (h.version >= STMOE_VERSION_V2) && ((h.flags & FLAG_BITPLANE_V2) != 0);
}

// v2 bitplane geometry helpers (stored inside existing header slots for 100% 4 KiB ABI compatibility):
//   tier_h_gate_up_bytes = n_blocks_gu   (number of 32-weight blocks in gate_up)
//   tier_h_down_bytes    = n_blocks_down (number of 32-weight blocks in down)
//   tier_l_gate_up_bytes = base_bytes    (align_up((gu+down)*10, 4096))
//   tier_l_down_bytes    = plane_bytes   (align_up((gu+down)*4,  4096))
//   tier_h_record_bytes  = base_bytes + 2 * plane_bytes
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

// Helper to compute exact byte offset of an expert on disk (v1 & v2 base)
inline uint64_t expert_disk_offset(const StmoeHeader& h,
                                   uint32_t layer,
                                   uint32_t disk_slot,
                                   bool use_tier_l) {
    uint64_t idx = (uint64_t)layer * h.n_experts + disk_slot;
    if (use_tier_l && !is_v2_bitplane(h)) {
        return h.tier_l_offset + idx * h.tier_l_record_bytes;
    }
    return h.tier_h_offset + idx * h.tier_h_record_bytes;
}

} // namespace stratamoe
