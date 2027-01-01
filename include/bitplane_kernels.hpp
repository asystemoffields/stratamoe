#pragma once
// StrataMoE v2 Progressive 3-Plane Exact-Lossless MSB-Q4_0 Bitplane Kernels (AVX2/FMA/F16C)
//
// Stores each 32-weight Q4_0 block across 3 4 KiB-aligned planes with ZERO duplicate disk storage:
//   - Base (10 B/blk = 2.5 bpw): FP16 exact Q4_0 scale + 2-bit MSB (u4 >> 2)  -> 9.47 dB SNR on Gemma 4
//   - P1   ( 4 B/blk = 1.0 bpw): bit 1 of u4 ((u4 >> 1) & 1)                  -> 16.78 dB SNR (+7.3 dB!)
//   - P0   ( 4 B/blk = 1.0 bpw): bit 0 of u4 (u4 & 1)                         -> LOSSLESS (inf dB, bit-exact Q4_0!)
//
// All 6 GEMV (4-row unrolled) and Batched B=4 GEMM kernels use sign-free unsigned vpmaddubsw
// (eliminating sub_epi8 + 2x sign_epi8) and accept any generic Q8_0 struct with { uint16_t d; int8_t qs[32]; }.

#include "quant_kernels.hpp"
#include <cstdint>
#include <cstring>

namespace stratamoe {

#pragma pack(push, 1)
struct BlockBase2 {
    uint16_t d;      // Exact FP16 scale from BlockQ4_0
    uint8_t  hi2[8]; // hi2[i] packs 4 weights: [1:0]=w[i], [3:2]=w[i+8], [5:4]=w[i+16], [7:6]=w[i+24]
};
#pragma pack(pop)
static_assert(sizeof(BlockBase2) == 10, "BlockBase2 must be exactly 10 bytes");

// Empirical MMSE linear fits calibrated on real Gemma 4 26B Q4_0 weights:
//   b=2: q ≈ 3.80 * hi2 - 6.22  (9.47 dB SNR; beats Gaussian Lloyd-Max 2-bit 8.26 dB by +1.21 dB)
//   b=3: q ≈ 2.02 * hi3 - 7.52  (16.78 dB SNR; beats Gaussian Lloyd-Max 3-bit 14.92 dB by +1.86 dB)
//   b=4: q = 1.00 * u4  - 8.00  (100% bit-exact lossless Q4_0!)
static constexpr float BP2_SCALE =  3.80f;
static constexpr float BP2_BIAS  = -6.22f;
static constexpr float BP3_SCALE =  2.02f;
static constexpr float BP3_BIAS  = -7.52f;
static constexpr float BP4_BIAS  = -8.00f;

// Lossless MSB-to-LSB bit-transpose: BlockQ4_0[n_blocks] -> (BlockBase2, P1, P0)
inline void q4_0_to_bitplane_v2(const BlockQ4_0* STRATA_RESTRICT src,
                                BlockBase2* STRATA_RESTRICT base_out,
                                uint32_t* STRATA_RESTRICT p1_out,
                                uint32_t* STRATA_RESTRICT p0_out,
                                size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ4_0& sb = src[b];
        BlockBase2& db = base_out[b];
        db.d = sb.d;
        uint32_t p1 = 0, p0 = 0;
        uint8_t u[32];
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = sb.qs[i];
            u[i]      = byte & 0x0Fu;
            u[i + 16] = byte >> 4;
        }
        for (int i = 0; i < 8; ++i) {
            db.hi2[i] = (uint8_t)((u[i] >> 2)
                                | ((u[i + 8]  >> 2) << 2)
                                | ((u[i + 16] >> 2) << 4)
                                | ((u[i + 24] >> 2) << 6));
        }
        for (int k = 0; k < 32; ++k) {
            p1 |= (uint32_t)((u[k] >> 1) & 1u) << k;
            p0 |= (uint32_t)(u[k] & 1u) << k;
        }
        p1_out[b] = p1;
        p0_out[b] = p0;
    }
}

#if defined(STRATAMOE_USE_AVX2)
// Fast AVX2 unpackers: 3-instruction vpbroadcastq + vpsrlvq + vpand (replaces 8-op XMM shift/unpack/insert!)
static inline __m256i unpack_hi2_32(const uint8_t* STRATA_RESTRICT hi2, __m256i mask2) {
    uint64_t raw64;
    memcpy(&raw64, hi2, sizeof(raw64));
    __m256i v = _mm256_set1_epi64x((long long)raw64);
    const __m256i shifts = _mm256_setr_epi64x(0, 2, 4, 6);
    return _mm256_and_si256(_mm256_srlv_epi64(v, shifts), mask2);
}

static inline __m256i unpack_bitplane_32(uint32_t mask32, __m256i shuf_b, __m256i bit_m, __m256i ones8) {
    __m256i v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)mask32), shuf_b), bit_m);
    return _mm256_min_epu8(v, ones8);
}

// Faster sign-mask unpacker: returns 0xFF (-1) if bit==1 else 0x00 (0); subtracting it adds +1 without ones8!
static inline __m256i unpack_bitplane_ff_32(uint32_t mask32, __m256i shuf_b, __m256i bit_m) {
    __m256i v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)mask32), shuf_b), bit_m);
    return _mm256_cmpeq_epi8(v, bit_m);
}

static inline __m256i bp_shuf_vec() {
    return _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
}
static inline __m256i bp_bitmask_vec() {
    return _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
}

static inline void hsum4_store(__m256 a0, __m256 a1, __m256 a2, __m256 a3,
                               float m0, float m1, float m2, float m3, float* out4) {
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    __m128 res = _mm_hadd_ps(_mm_hadd_ps(s0, s1), _mm_hadd_ps(s2, s3));
    _mm_storeu_ps(out4, _mm_add_ps(res, _mm_set_ps(m3, m2, m1, m0)));
}

// ============================================================================
// 4-Row-Unrolled AVX2 GEMV Kernels (b = 2, 3, 4) — templated on Q8Block ({d, qs[32]})
// ============================================================================
template <typename Q8Block>
static inline void dot4_bp2_q8_avx2(const BlockBase2* STRATA_RESTRICT b0,
                                    size_t blk_stride,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    float* STRATA_RESTRICT out4,
                                    int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const BlockBase2* w0 = b0 + 0 * blk_stride;
    const BlockBase2* w1 = b0 + 1 * blk_stride;
    const BlockBase2* w2 = b0 + 2 * blk_stride;
    const BlockBase2* w3 = b0 + 3 * blk_stride;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        float xds  = BP2_SCALE * f16_to_f32(x[b].d);
        float bias = BP2_BIAS  * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, __m256& acc, float& m_acc) {
            float wd = f16_to_f32(wb.d);
            m_acc += wd * bias;
            __m256i u = unpack_hi2_32(wb.hi2, mask2);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xds), _mm256_cvtepi32_ps(p32), acc);
        };
        step(w0[b], acc0, m0); step(w1[b], acc1, m1);
        step(w2[b], acc2, m2); step(w3[b], acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

template <typename Q8Block>
static inline void dot4_bp3_q8_avx2(const BlockBase2* STRATA_RESTRICT b0,
                                    const uint32_t* STRATA_RESTRICT p1_0,
                                    size_t blk_stride,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    float* STRATA_RESTRICT out4,
                                    int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();

    const BlockBase2* w0 = b0 + 0 * blk_stride; const uint32_t* q1_0 = p1_0 + 0 * blk_stride;
    const BlockBase2* w1 = b0 + 1 * blk_stride; const uint32_t* q1_1 = p1_0 + 1 * blk_stride;
    const BlockBase2* w2 = b0 + 2 * blk_stride; const uint32_t* q1_2 = p1_0 + 2 * blk_stride;
    const BlockBase2* w3 = b0 + 3 * blk_stride; const uint32_t* q1_3 = p1_0 + 3 * blk_stride;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        float xds  = BP3_SCALE * f16_to_f32(x[b].d);
        float bias = BP3_BIAS  * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, uint32_t p1m, __m256& acc, float& m_acc) {
            float wd = f16_to_f32(wb.d);
            m_acc += wd * bias;
            __m256i h2 = unpack_hi2_32(wb.hi2, mask2);
            __m256i b1 = unpack_bitplane_ff_32(p1m, shuf_b, bit_m);
            __m256i u3 = _mm256_sub_epi8(_mm256_add_epi8(h2, h2), b1);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xds), _mm256_cvtepi32_ps(p32), acc);
        };
        step(w0[b], q1_0[b], acc0, m0); step(w1[b], q1_1[b], acc1, m1);
        step(w2[b], q1_2[b], acc2, m2); step(w3[b], q1_3[b], acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

template <typename Q8Block>
static inline void dot4_bp4_q8_avx2(const BlockBase2* STRATA_RESTRICT b0,
                                    const uint32_t* STRATA_RESTRICT p1_0,
                                    const uint32_t* STRATA_RESTRICT p0_0,
                                    size_t blk_stride,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    float* STRATA_RESTRICT out4,
                                    int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();

    const BlockBase2* w0 = b0 + 0 * blk_stride; const uint32_t* q1_0 = p1_0 + 0 * blk_stride; const uint32_t* q0_0 = p0_0 + 0 * blk_stride;
    const BlockBase2* w1 = b0 + 1 * blk_stride; const uint32_t* q1_1 = p1_0 + 1 * blk_stride; const uint32_t* q0_1 = p0_0 + 1 * blk_stride;
    const BlockBase2* w2 = b0 + 2 * blk_stride; const uint32_t* q1_2 = p1_0 + 2 * blk_stride; const uint32_t* q0_2 = p0_0 + 2 * blk_stride;
    const BlockBase2* w3 = b0 + 3 * blk_stride; const uint32_t* q1_3 = p1_0 + 3 * blk_stride; const uint32_t* q0_3 = p0_0 + 3 * blk_stride;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        float xd   = f16_to_f32(x[b].d);
        float bias = BP4_BIAS * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, uint32_t p1m, uint32_t p0m, __m256& acc, float& m_acc) {
            float wd = f16_to_f32(wb.d);
            m_acc += wd * bias;
            __m256i h2  = unpack_hi2_32(wb.hi2, mask2);
            __m256i b1  = unpack_bitplane_ff_32(p1m, shuf_b, bit_m);
            __m256i b0v = unpack_bitplane_ff_32(p0m, shuf_b, bit_m);
            __m256i h3  = _mm256_sub_epi8(_mm256_add_epi8(h2, h2), b1);
            __m256i u4  = _mm256_sub_epi8(_mm256_add_epi8(h3, h3), b0v);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u4, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xd), _mm256_cvtepi32_ps(p32), acc);
        };
        step(w0[b], q1_0[b], q0_0[b], acc0, m0);
        step(w1[b], q1_1[b], q0_1[b], acc1, m1);
        step(w2[b], q1_2[b], q0_2[b], acc2, m2);
        step(w3[b], q1_3[b], q0_3[b], acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

// Template-specialized 1-row sequential AVX2 GEMV (Q4_0): saturates Zen 3 L1/L2 hardware
// prefetcher cleanly with 0 register spills (1.31x faster than 4-row strided dot4 on Zen 3!)
template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;
    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float wd = f16_to_f32(w[b].d);
        m_acc += wd * (bias * x_sums[b]);
        __m256i u = unpack_hi2_32(w[b].hi2, mask2);
        if constexpr (DEPTH >= 3) {
            u = _mm256_sub_epi8(_mm256_add_epi8(u, u), unpack_bitplane_ff_32(p1[b], shuf_b, bit_m));
        }
        if constexpr (DEPTH >= 4) {
            u = _mm256_sub_epi8(_mm256_add_epi8(u, u), unpack_bitplane_ff_32(p0[b], shuf_b, bit_m));
        }
        __m256i qx  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * sc * f16_to_f32(x[b].d)), _mm256_cvtepi32_ps(p32), acc);
    }
    return hsum256_ps(acc) + m_acc;
}

template <typename Q8Block>
static inline float dot1_bp_q8_avx2(const BlockBase2* STRATA_RESTRICT w,
                                    const uint32_t* STRATA_RESTRICT p1,
                                    const uint32_t* STRATA_RESTRICT p0,
                                    int depth,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q8_tmpl_avx2<4>(w, p1, p0, x, x_sums, K);
    if (depth >= 3 && p1)       return dot1_bp_q8_tmpl_avx2<3>(w, p1, nullptr, x, x_sums, K);
    return dot1_bp_q8_tmpl_avx2<2>(w, nullptr, nullptr, x, x_sums, K);
}

// ============================================================================
// Batched B=4 AVX2 GEMM Kernels (b = 2, 3, 4) — Amortizes Weight Unpack 4x!
// Crucial for MTP Speculative Verification (M=2..6) and Prefill!
// ============================================================================
template <typename Q8Block>
static inline void dot_bp_q8_batch4_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         int depth,
                                         const Q8Block* const* STRATA_RESTRICT xs,
                                         const float* const* STRATA_RESTRICT xsums,
                                         float* STRATA_RESTRICT out4,
                                         int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const float sc   = (depth == 4) ? 1.0f     : (depth == 3) ? BP3_SCALE : BP2_SCALE;
    const float bias = (depth == 4) ? BP4_BIAS : (depth == 3) ? BP3_BIAS  : BP2_BIAS;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        float wd   = f16_to_f32(w[b].d);
        float wds  = wd * sc;
        float wdb  = wd * bias;
        __m256i u = unpack_hi2_32(w[b].hi2, mask2);
        if (depth >= 3) {
            u = _mm256_or_si256(_mm256_add_epi8(u, u), unpack_bitplane_32(p1[b], shuf_b, bit_m, ones8));
        }
        if (depth >= 4) {
            u = _mm256_or_si256(_mm256_add_epi8(u, u), unpack_bitplane_32(p0[b], shuf_b, bit_m, ones8));
        }

        auto step = [&](const Q8Block& xb, float xs_b, __m256& acc, float& m_acc) {
            m_acc += wdb * xs_b;
            __m256i qx  = _mm256_loadu_si256((const __m256i*)xb.qs);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wds * f16_to_f32(xb.d)), _mm256_cvtepi32_ps(p32), acc);
        };
        step(xs[0][b], xsums[0][b], acc0, m0);
        step(xs[1][b], xsums[1][b], acc1, m1);
        step(xs[2][b], xsums[2][b], acc2, m2);
        step(xs[3][b], xsums[3][b], acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}
#else // ARM64 NEON / Portable Scalar (Q4_0 bitplanes + shared unpack/dot helpers)

static inline void unpack_hi2_32_arr(const uint8_t* STRATA_RESTRICT hi2, uint8_t u[32]) {
    for (int i = 0; i < 8; ++i) {
        uint8_t b = hi2[i];
        u[i]      = b & 3u;
        u[i + 8]  = (b >> 2) & 3u;
        u[i + 16] = (b >> 4) & 3u;
        u[i + 24] = (b >> 6) & 3u;
    }
}

static inline void add_bitplane_32_arr(uint32_t mask32, uint8_t u[32]) {
    for (int k = 0; k < 32; ++k) {
        u[k] = (uint8_t)((u[k] << 1) | ((mask32 >> k) & 1u));
    }
}

static inline void add_hi2_32_arr(const uint8_t* STRATA_RESTRICT lo2, uint8_t u[32]) {
    for (int i = 0; i < 8; ++i) {
        uint8_t b = lo2[i];
        u[i]      = (uint8_t)((u[i]      << 2) | (b & 3u));
        u[i + 8]  = (uint8_t)((u[i + 8]  << 2) | ((b >> 2) & 3u));
        u[i + 16] = (uint8_t)((u[i + 16] << 2) | ((b >> 4) & 3u));
        u[i + 24] = (uint8_t)((u[i + 24] << 2) | ((b >> 6) & 3u));
    }
}

static inline int32_t dot_u8_i8_16(const uint8_t* STRATA_RESTRICT u, const int8_t* STRATA_RESTRICT qx) {
#if defined(STRATAMOE_USE_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int8x16_t vu = vld1q_s8((const int8_t*)u); // all u[i] <= 63
    int8x16_t vx = vld1q_s8(qx);
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vu, vx));
#elif defined(STRATAMOE_USE_NEON)
    int8x16_t vu = vld1q_s8((const int8_t*)u);
    int8x16_t vx = vld1q_s8(qx);
    int16x8_t p0 = vmull_s8(vget_low_s8(vu),  vget_low_s8(vx));
    int16x8_t p1 = vmull_s8(vget_high_s8(vu), vget_high_s8(vx));
    return vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#else
    int32_t s = 0;
    for (int i = 0; i < 16; ++i) s += (int32_t)u[i] * (int32_t)qx[i];
    return s;
#endif
}

static inline int32_t dot_u8_i8_32(const uint8_t* STRATA_RESTRICT u, const int8_t* STRATA_RESTRICT qx) {
#if defined(STRATAMOE_USE_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t*)u), vld1q_s8(qx));
    acc = vdotq_s32(acc, vld1q_s8((const int8_t*)(u + 16)), vld1q_s8(qx + 16));
    return vaddvq_s32(acc);
#else
    return dot_u8_i8_16(u, qx) + dot_u8_i8_16(u + 16, qx + 16);
#endif
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         int K) {
    const int nb = K >> 5;
    constexpr float sc = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bi = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS : BP2_BIAS;
    float acc = 0.0f;
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = f16_to_f32(w[b].d);
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        int32_t sumi = dot_u8_i8_32(u, x[b].qs);
        acc += wd * (sc * f16_to_f32(x[b].d) * (float)sumi + bi * x_sums[b]);
    }
    return acc;
}

template <typename Q8Block>
static inline float dot1_bp_q8_avx2(const BlockBase2* STRATA_RESTRICT w,
                                    const uint32_t* STRATA_RESTRICT p1,
                                    const uint32_t* STRATA_RESTRICT p0,
                                    int depth,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q8_tmpl_avx2<4>(w, p1, p0, x, x_sums, K);
    if (depth >= 3 && p1)       return dot1_bp_q8_tmpl_avx2<3>(w, p1, nullptr, x, x_sums, K);
    return dot1_bp_q8_tmpl_avx2<2>(w, nullptr, nullptr, x, x_sums, K);
}

template <typename Q8Block>
static inline void dot4_bp2_q8_avx2(const BlockBase2* STRATA_RESTRICT b0,
                                    size_t blk_stride,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    float* STRATA_RESTRICT out4,
                                    int K) {
    for (int r = 0; r < 4; ++r) out4[r] = dot1_bp_q8_tmpl_avx2<2>(b0 + r * blk_stride, nullptr, nullptr, x, x_sums, K);
}

template <typename Q8Block>
static inline void dot4_bp3_q8_avx2(const BlockBase2* STRATA_RESTRICT b0,
                                    const uint32_t* STRATA_RESTRICT p1_0,
                                    size_t blk_stride,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    float* STRATA_RESTRICT out4,
                                    int K) {
    for (int r = 0; r < 4; ++r) out4[r] = dot1_bp_q8_tmpl_avx2<3>(b0 + r * blk_stride, p1_0 + r * blk_stride, nullptr, x, x_sums, K);
}

template <typename Q8Block>
static inline void dot4_bp4_q8_avx2(const BlockBase2* STRATA_RESTRICT b0,
                                    const uint32_t* STRATA_RESTRICT p1_0,
                                    const uint32_t* STRATA_RESTRICT p0_0,
                                    size_t blk_stride,
                                    const Q8Block* STRATA_RESTRICT x,
                                    const float* STRATA_RESTRICT x_sums,
                                    float* STRATA_RESTRICT out4,
                                    int K) {
    for (int r = 0; r < 4; ++r) out4[r] = dot1_bp_q8_tmpl_avx2<4>(b0 + r * blk_stride, p1_0 + r * blk_stride, p0_0 + r * blk_stride, x, x_sums, K);
}

template <typename Q8Block>
static inline void dot_bp_q8_batch4_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         int depth,
                                         const Q8Block* const* STRATA_RESTRICT xs,
                                         const float* const* STRATA_RESTRICT xsums,
                                         float* STRATA_RESTRICT out4,
                                         int K) {
    const int nb = K >> 5;
    const float sc = (depth == 4) ? 1.0f : (depth == 3) ? BP3_SCALE : BP2_SCALE;
    const float bi = (depth == 4) ? BP4_BIAS : (depth == 3) ? BP3_BIAS : BP2_BIAS;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = f16_to_f32(w[b].d);
        unpack_hi2_32_arr(w[b].hi2, u);
        if (depth >= 3) add_bitplane_32_arr(p1[b], u);
        if (depth >= 4) add_bitplane_32_arr(p0[b], u);
        for (int t = 0; t < 4; ++t) {
            int32_t sumi = dot_u8_i8_32(u, xs[t][b].qs);
            acc[t] += wd * (sc * f16_to_f32(xs[t][b].d) * (float)sumi + bi * xsums[t][b]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}
#endif // STRATAMOE_USE_AVX2 (Q4_0)

// ============================================================================
// MSB-Q4_K: Lossless 3-Plane Bitplane Format & Kernels (256w / block)
//   Raw GGML block_q4_K = 144 B (4.50 bpw)
//   -> BlockBaseQ4K (80 B = 2.50 bpw) + P1 (32 B = 1.00 bpw) + P0 (32 B = 1.00 bpw) = 144 B (0% overhead!)
//   -> b=4 is 100% BIT-EXACT LOSSLESS with ggml_vec_dot_q4_K_q8_K!
// ============================================================================
#pragma pack(push, 1)
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

#pragma pack(push, 1)
struct BlockBaseQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  hi2[64]; // 8 sub-blocks x 8 bytes (4-lane 2-bit layout per 32w sub-block)
};
#pragma pack(pop)
static_assert(sizeof(BlockBaseQ4K) == 80, "BlockBaseQ4K must be 80 bytes");

struct BlockQ8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(BlockQ8_K) == 292, "BlockQ8_K must be 292 bytes");

static inline void get_scale_min_k4_u8(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m  = q[j + 4] & 63u;
    } else {
        sc = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m  = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

static inline void pack_hi2_32(const uint8_t u[32], uint8_t out[8]) {
    for (int i = 0; i < 8; ++i) {
        out[i] = (uint8_t)((u[i] & 3u)
                         | ((u[i + 8]  & 3u) << 2)
                         | ((u[i + 16] & 3u) << 4)
                         | ((u[i + 24] & 3u) << 6));
    }
}

// Lossless MSB-to-LSB transpose: BlockQ4_K[n_blocks] -> (BlockBaseQ4K[n], uint32_t[n*8], uint32_t[n*8])
inline void q4_K_to_bitplane(const BlockQ4_K* STRATA_RESTRICT src,
                             BlockBaseQ4K* STRATA_RESTRICT base_out,
                             uint32_t* STRATA_RESTRICT p1_out,
                             uint32_t* STRATA_RESTRICT p0_out,
                             size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ4_K& sb = src[b];
        BlockBaseQ4K& db = base_out[b];
        db.d    = sb.d;
        db.dmin = sb.dmin;
        memcpy(db.scales, sb.scales, 12);

        for (int c = 0; c < 4; ++c) {
            const uint8_t* q = sb.qs + c * 32;
            uint8_t h2_lo[32], h2_hi[32];
            uint32_t p1_lo = 0, p0_lo = 0, p1_hi = 0, p0_hi = 0;
            for (int l = 0; l < 32; ++l) {
                uint8_t vl = q[l] & 0x0Fu;
                uint8_t vh = q[l] >> 4;
                h2_lo[l] = vl >> 2;
                h2_hi[l] = vh >> 2;
                p1_lo |= (uint32_t)((vl >> 1) & 1u) << l;
                p0_lo |= (uint32_t)(vl & 1u) << l;
                p1_hi |= (uint32_t)((vh >> 1) & 1u) << l;
                p0_hi |= (uint32_t)(vh & 1u) << l;
            }
            int sb0 = 2 * c, sb1 = 2 * c + 1;
            pack_hi2_32(h2_lo, db.hi2 + sb0 * 8);
            pack_hi2_32(h2_hi, db.hi2 + sb1 * 8);
            p1_out[b * 8 + sb0] = p1_lo;
            p0_out[b * 8 + sb0] = p0_lo;
            p1_out[b * 8 + sb1] = p1_hi;
            p0_out[b * 8 + sb1] = p0_hi;
        }
    }
}

// Linear MMSE reconstruction for unsigned 4-bit q in [0..15] (empirically verified on real OLMoE Q4_K):
//   b=2: q ≈ 3.85 * hi2 + 1.71  (10.48 dB SNR!)
//   b=3: q ≈ 1.99 * hi3 + 0.52  (17.49 dB SNR!)
//   b=4: q = 1.00 * q4  + 0.00  (100% bit-exact lossless Q4_K!)
static constexpr float BP_Q4K_A2 = 3.85f;
static constexpr float BP_Q4K_C2 = 1.71f;
static constexpr float BP_Q4K_A3 = 1.99f;
static constexpr float BP_Q4K_C3 = 0.52f;

#if defined(STRATAMOE_USE_AVX2)
static inline int32_t hsum_epi32_128(__m128i v) {
    __m128i t = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    t = _mm_add_epi32(t, _mm_srli_si128(t, 4));
    return _mm_cvtsi128_si32(t);
}

// Template-specialized 1-row sequential AVX2 GEMV (MSB-Q4_K):
// Hoists all 8 scales & mins out of the inner sub-block loop via branchless 32-bit bit-tricks,
// computes min/scale bsum dots in SIMD (_mm_hadd_epi16 + _mm_madd_epi16), and keeps a single
// sequential stream for Base/P1/P0 (1.44x–1.88x faster than 4-row strided dot4 on Zen 3!).
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    const int nb = K >> 8; // K / 256
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ4K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;

        // Decode all 8x6-bit scales & mins branchlessly from 12 bytes
        uint32_t u0, u1, u2;
        memcpy(&u0, wb.scales + 0, 4);
        memcpy(&u1, wb.scales + 4, 4);
        memcpy(&u2, wb.scales + 8, 4);
        uint32_t sc_lo = u0 & 0x3f3f3f3fu;
        uint32_t mn_lo = u1 & 0x3f3f3f3fu;
        uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
        __m128i mn_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int)mn_hi, (int)mn_lo));
        __m128i s_sb8 = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 0)),
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 8)));

        int32_t sum_m = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
        int32_t sum_sc_bsum = 0;
        if constexpr (DEPTH < 4) {
            __m128i sc_16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc64));
            sum_sc_bsum = hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8));
        }

        __m256i sumi = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i qx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i u  = unpack_hi2_32(wb.hi2 + sb * 8, mask2);
            if constexpr (DEPTH >= 3) {
                __m256i b1 = unpack_bitplane_ff_32(p1[pb + sb], shuf_b, bit_m);
                u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b1);
            }
            if constexpr (DEPTH >= 4) {
                __m256i b0v = unpack_bitplane_ff_32(p0[pb + sb], shuf_b, bit_m);
                u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b0v);
            }
            int16_t scv = (int16_t)((sc64 >> (sb * 8)) & 0xFFu);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), _mm256_set1_epi16(scv)));
        }
        const float wd = f16_to_f32(wb.d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd * a_mul), _mm256_cvtepi32_ps(sumi), acc);
        if constexpr (DEPTH < 4) {
            m_acc += xd * (wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            m_acc -= xd * f16_to_f32(wb.dmin) * (float)sum_m;
        }
    }
    return hsum256_ps(acc) + m_acc;
}

template <typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                           const uint32_t* STRATA_RESTRICT p1,
                                           const uint32_t* STRATA_RESTRICT p0,
                                           int depth,
                                           const Q8KBlock* STRATA_RESTRICT x,
                                           int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q4_K_q8_K_tmpl_avx2<4>(w, p1, p0, x, K);
    if (depth >= 3 && p1)       return dot1_bp_q4_K_q8_K_tmpl_avx2<3>(w, p1, nullptr, x, K);
    return dot1_bp_q4_K_q8_K_tmpl_avx2<2>(w, nullptr, nullptr, x, K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot4_bp_q4_K_q8_K_avx2(const BlockBaseQ4K* STRATA_RESTRICT b0,
                                          const uint32_t* STRATA_RESTRICT p1_0,
                                          const uint32_t* STRATA_RESTRICT p0_0,
                                          size_t blk_stride,
                                          const Q8KBlock* STRATA_RESTRICT x,
                                          float* STRATA_RESTRICT out4,
                                          int K) {
    const int nb = K >> 8;
    const size_t p_stride = blk_stride * 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    const BlockBaseQ4K* w0 = b0 + 0 * blk_stride;
    const BlockBaseQ4K* w1 = b0 + 1 * blk_stride;
    const BlockBaseQ4K* w2 = b0 + 2 * blk_stride;
    const BlockBaseQ4K* w3 = b0 + 3 * blk_stride;
    const uint32_t* q1_0 = p1_0 ? (p1_0 + 0 * p_stride) : nullptr;
    const uint32_t* q1_1 = p1_0 ? (p1_0 + 1 * p_stride) : nullptr;
    const uint32_t* q1_2 = p1_0 ? (p1_0 + 2 * p_stride) : nullptr;
    const uint32_t* q1_3 = p1_0 ? (p1_0 + 3 * p_stride) : nullptr;
    const uint32_t* q0_0 = p0_0 ? (p0_0 + 0 * p_stride) : nullptr;
    const uint32_t* q0_1 = p0_0 ? (p0_0 + 1 * p_stride) : nullptr;
    const uint32_t* q0_2 = p0_0 ? (p0_0 + 2 * p_stride) : nullptr;
    const uint32_t* q0_3 = p0_0 ? (p0_0 + 3 * p_stride) : nullptr;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        int32_t sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;
        int32_t sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;

        for (int sb = 0; sb < 8; ++sb) {
            const int32_t s_sb = (int32_t)x[b].bsums[2 * sb] + (int32_t)x[b].bsums[2 * sb + 1];
            const __m256i qx   = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));

            auto step_row = [&](const BlockBaseQ4K& wb, const uint32_t* rp1, const uint32_t* rp0,
                                __m256i& si, int32_t& sm, int32_t& ssc) {
                uint8_t sc, m;
                get_scale_min_k4_u8(sb, wb.scales, sc, m);
                sm += (int32_t)m * s_sb;
                if constexpr (DEPTH < 4) ssc += (int32_t)sc * s_sb;
                __m256i u = unpack_hi2_32(wb.hi2 + sb * 8, mask2);
                if constexpr (DEPTH >= 3) {
                    __m256i b1 = unpack_bitplane_ff_32(rp1[pb + sb], shuf_b, bit_m);
                    u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b1);
                }
                if constexpr (DEPTH >= 4) {
                    __m256i b0v = unpack_bitplane_ff_32(rp0[pb + sb], shuf_b, bit_m);
                    u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b0v);
                }
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, _mm256_set1_epi16((int16_t)sc)));
            };
            step_row(w0[b], q1_0, q0_0, s0, sm0, sc0);
            step_row(w1[b], q1_1, q0_1, s1, sm1, sc1);
            step_row(w2[b], q1_2, q0_2, s2, sm2, sc2);
            step_row(w3[b], q1_3, q0_3, s3, sm3, sc3);
        }

        auto fin_row = [&](const BlockBaseQ4K& wb, __m256i si, int32_t sm, int32_t ssc,
                           __m256& acc, float& ma) {
            const float wd = f16_to_f32(wb.d);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd * a_mul), _mm256_cvtepi32_ps(si), acc);
            if constexpr (DEPTH < 4) {
                ma += xd * (wd * c_off * (float)ssc - f16_to_f32(wb.dmin) * (float)sm);
            } else {
                ma -= xd * f16_to_f32(wb.dmin) * (float)sm;
            }
        };
        fin_row(w0[b], s0, sm0, sc0, acc0, m0);
        fin_row(w1[b], s1, sm1, sc1, acc1, m1);
        fin_row(w2[b], s2, sm2, sc2, acc2, m2);
        fin_row(w3[b], s3, sm3, sc3, acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

template <typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const float a_mul = (depth == 4) ? 1.0f : (depth == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    const float c_off = (depth == 4) ? 0.0f : (depth == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ4K& wb = w[b];
        const float wd   = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        const uint32_t* p1_b = p1 ? (p1 + (size_t)b * 8) : nullptr;
        const uint32_t* p0_b = p0 ? (p0 + (size_t)b * 8) : nullptr;

        uint32_t u0, u1, u2;
        memcpy(&u0, wb.scales + 0, 4);
        memcpy(&u1, wb.scales + 4, 4);
        memcpy(&u2, wb.scales + 8, 4);
        uint32_t sc_lo = u0 & 0x3f3f3f3fu, mn_lo = u1 & 0x3f3f3f3fu;
        uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
        __m128i sc_16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc64));
        __m128i mn_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int)mn_hi, (int)mn_lo));

        int32_t sm[4], ssc[4];
        for (int idx = 0; idx < 4; ++idx) {
            __m128i s_sb8 = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 0)),
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 8)));
            sm[idx]  = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
            ssc[idx] = (depth < 4) ? hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8)) : 0;
        }

        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

        for (int sb = 0; sb < 8; ++sb) {
            __m256i scv = _mm256_set1_epi16((int16_t)((sc64 >> (sb * 8)) & 0xFFu));
            __m256i u = unpack_hi2_32(wb.hi2 + sb * 8, mask2);
            if (depth >= 3) {
                __m256i b1 = unpack_bitplane_ff_32(p1_b[sb], shuf_b, bit_m);
                u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b1);
            }
            if (depth >= 4) {
                __m256i b0v = unpack_bitplane_ff_32(p0_b[sb], shuf_b, bit_m);
                u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b0v);
            }
            auto step = [&](int idx, __m256i& si) {
                __m256i qx  = _mm256_loadu_si256((const __m256i*)(xs[idx][b].qs + sb * 32));
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, scv));
            };
            step(0, s0); step(1, s1); step(2, s2); step(3, s3);
        }
        float wda = wd * a_mul;
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(xs[0][b].d * wda), _mm256_cvtepi32_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(xs[1][b].d * wda), _mm256_cvtepi32_ps(s1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(xs[2][b].d * wda), _mm256_cvtepi32_ps(s2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(xs[3][b].d * wda), _mm256_cvtepi32_ps(s3), acc3);
        m0 += xs[0][b].d * (wd * c_off * (float)ssc[0] - wmin * (float)sm[0]);
        m1 += xs[1][b].d * (wd * c_off * (float)ssc[1] - wmin * (float)sm[1]);
        m2 += xs[2][b].d * (wd * c_off * (float)ssc[2] - wmin * (float)sm[2]);
        m3 += xs[3][b].d * (wd * c_off * (float)ssc[3] - wmin * (float)sm[3]);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}
#else // ARM64 NEON / Portable Scalar (MSB-Q4_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    const int nb = K >> 8;
    constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;
    float acc = 0.0f;
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ4K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;
        int32_t sumi = 0, sum_m = 0, sum_sc_bsum = 0;
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            int32_t s_sb = (int32_t)x[b].bsums[2 * sb] + (int32_t)x[b].bsums[2 * sb + 1];
            sum_m += (int32_t)mn * s_sb;
            if constexpr (DEPTH < 4) sum_sc_bsum += (int32_t)sc * s_sb;
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[pb + sb], u);
            if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[pb + sb], u);
            sumi += (int32_t)sc * dot_u8_i8_32(u, x[b].qs + sb * 32);
        }
        const float wd = f16_to_f32(wb.d);
        acc += xd * (wd * a_mul * (float)sumi + (DEPTH < 4 ? wd * c_off * (float)sum_sc_bsum : 0.0f) - f16_to_f32(wb.dmin) * (float)sum_m);
    }
    return acc;
}

template <typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                           const uint32_t* STRATA_RESTRICT p1,
                                           const uint32_t* STRATA_RESTRICT p0,
                                           int depth,
                                           const Q8KBlock* STRATA_RESTRICT x,
                                           int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q4_K_q8_K_tmpl_avx2<4>(w, p1, p0, x, K);
    if (depth >= 3 && p1)       return dot1_bp_q4_K_q8_K_tmpl_avx2<3>(w, p1, nullptr, x, K);
    return dot1_bp_q4_K_q8_K_tmpl_avx2<2>(w, nullptr, nullptr, x, K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot4_bp_q4_K_q8_K_avx2(const BlockBaseQ4K* STRATA_RESTRICT b0,
                                          const uint32_t* STRATA_RESTRICT p1_0,
                                          const uint32_t* STRATA_RESTRICT p0_0,
                                          size_t blk_stride,
                                          const Q8KBlock* STRATA_RESTRICT x,
                                          float* STRATA_RESTRICT out4,
                                          int K) {
    const size_t p_stride = blk_stride * 8;
    for (int r = 0; r < 4; ++r) {
        out4[r] = dot1_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(
            b0 + r * blk_stride,
            p1_0 ? (p1_0 + r * p_stride) : nullptr,
            p0_0 ? (p0_0 + r * p_stride) : nullptr,
            x, K);
    }
}

template <typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    const int nb = K >> 8;
    const float a_mul = (depth == 4) ? 1.0f : (depth == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    const float c_off = (depth == 4) ? 0.0f : (depth == 3) ? BP_Q4K_C3 : BP_Q4K_C2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ4K& wb = w[b];
        const size_t pb = (size_t)b * 8;
        int32_t sumi[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0}, ssc[4] = {0, 0, 0, 0};
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if (depth >= 3) add_bitplane_32_arr(p1[pb + sb], u);
            if (depth >= 4) add_bitplane_32_arr(p0[pb + sb], u);
            for (int t = 0; t < 4; ++t) {
                int32_t s_sb = (int32_t)xs[t][b].bsums[2 * sb] + (int32_t)xs[t][b].bsums[2 * sb + 1];
                sm[t] += (int32_t)mn * s_sb;
                if (depth < 4) ssc[t] += (int32_t)sc * s_sb;
                sumi[t] += (int32_t)sc * dot_u8_i8_32(u, xs[t][b].qs + sb * 32);
            }
        }
        const float wd = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        for (int t = 0; t < 4; ++t) {
            acc[t] += xs[t][b].d * (wd * a_mul * (float)sumi[t] + wd * c_off * (float)ssc[t] - wmin * (float)sm[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}
#endif // STRATAMOE_USE_AVX2 (Q4_K)

// ============================================================================
// MSB-Q5_K: Lossless 3-Plane Bitplane Format & Kernels (256w / block)
//   Raw GGML block_q5_K = 176 B (5.50 bpw)
//   -> BlockBaseQ5K (80 B = 2.50 bpw, d + dmin + scales[12] + [b4,b3])
//    + P1           (32 B = 1.00 bpw, [b2]     -> 3-bit [b4,b3,b2]!)
//    + P0           (64 B = 2.00 bpw, [b1,b0]  -> 100% BIT-EXACT 5-bit Q5_K!)
//   Total = 176 B (0% disk overhead; enables 100% 3-plane UD-Q4_K_XL / Q5_K_M!)
// ============================================================================
#pragma pack(push, 1)
struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");

using BlockBaseQ5K = BlockBaseQ4K;
static_assert(sizeof(BlockBaseQ5K) == 80, "BlockBaseQ5K must be 80 bytes");

// Lossless MSB-to-LSB transpose: BlockQ5_K[n] -> (BlockBaseQ5K[n], uint32_t[n*8], uint8_t[n*64])
inline void q5_K_to_bitplane(const BlockQ5_K* STRATA_RESTRICT src,
                             BlockBaseQ5K* STRATA_RESTRICT base_out,
                             uint32_t* STRATA_RESTRICT p1_out,
                             uint8_t* STRATA_RESTRICT p0_out,
                             size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ5_K& sb = src[b];
        BlockBaseQ5K& db = base_out[b];
        db.d    = sb.d;
        db.dmin = sb.dmin;
        memcpy(db.scales, sb.scales, 12);

        uint8_t* p0_b = p0_out + b * 64;
        for (int sb_idx = 0; sb_idx < 8; ++sb_idx) {
            const uint8_t* qpair = sb.qs + (sb_idx >> 1) * 32;
            const int hi_nib = sb_idx & 1;
            uint8_t h2[32], l2[32];
            uint32_t p1_mask = 0;
            for (int l = 0; l < 32; ++l) {
                uint8_t lo4 = hi_nib ? (qpair[l] >> 4) : (qpair[l] & 0x0Fu);
                uint8_t bit4 = (sb.qh[l] >> sb_idx) & 1u;
                uint8_t q5 = (uint8_t)(lo4 | (bit4 << 4));
                h2[l] = (q5 >> 3) & 3u;
                p1_mask |= (uint32_t)((q5 >> 2) & 1u) << l;
                l2[l] = q5 & 3u;
            }
            pack_hi2_32(h2, db.hi2 + sb_idx * 8);
            p1_out[b * 8 + sb_idx] = p1_mask;
            pack_hi2_32(l2, p0_b + sb_idx * 8);
        }
    }
}

// Linear MMSE reconstruction for unsigned 5-bit q5 in [0..31]:
//   b=2: q5 ≈ 7.75 * hi2 + 3.88  (~10.6 dB SNR)
//   b=3: q5 ≈ 3.98 * hi3 + 1.57  (~17.6 dB SNR)
//   b=4: q5 = 1.00 * q5  + 0.00  (100% BIT-EXACT LOSSLESS Q5_K!)
static constexpr float BP_Q5K_A2 = 7.75f;
static constexpr float BP_Q5K_C2 = 3.88f;
static constexpr float BP_Q5K_A3 = 3.98f;
static constexpr float BP_Q5K_C3 = 1.57f;

#if defined(STRATAMOE_USE_AVX2)
// Template-specialized 1-row sequential AVX2 GEMV (MSB-Q5_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    const int nb = K >> 8; // K / 256
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ5K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;

        uint32_t u0, u1, u2;
        memcpy(&u0, wb.scales + 0, 4);
        memcpy(&u1, wb.scales + 4, 4);
        memcpy(&u2, wb.scales + 8, 4);
        uint32_t sc_lo = u0 & 0x3f3f3f3fu;
        uint32_t mn_lo = u1 & 0x3f3f3f3fu;
        uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
        __m128i mn_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int)mn_hi, (int)mn_lo));
        __m128i s_sb8 = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 0)),
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 8)));

        int32_t sum_m = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
        int32_t sum_sc_bsum = 0;
        if constexpr (DEPTH < 4) {
            __m128i sc_16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc64));
            sum_sc_bsum = hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8));
        }

        __m256i sumi = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i qx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i u  = unpack_hi2_32(wb.hi2 + sb * 8, mask2);
            if constexpr (DEPTH >= 3) {
                __m256i b2 = unpack_bitplane_ff_32(p1[pb1 + sb], shuf_b, bit_m);
                u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b2);
            }
            if constexpr (DEPTH >= 4) {
                // u in [0..7] -> slli_epi16 by 2 has zero cross-byte spill, OR with lo2 in [0..3] -> [0..31]!
                u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p0_b + sb * 8, mask2));
            }
            int16_t scv = (int16_t)((sc64 >> (sb * 8)) & 0xFFu);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), _mm256_set1_epi16(scv)));
        }
        const float wd = f16_to_f32(wb.d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd * a_mul), _mm256_cvtepi32_ps(sumi), acc);
        if constexpr (DEPTH < 4) {
            m_acc += xd * (wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            m_acc -= xd * f16_to_f32(wb.dmin) * (float)sum_m;
        }
    }
    return hsum256_ps(acc) + m_acc;
}

template <typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                           const uint32_t* STRATA_RESTRICT p1,
                                           const uint8_t* STRATA_RESTRICT p0,
                                           int depth,
                                           const Q8KBlock* STRATA_RESTRICT x,
                                           int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q5_K_q8_K_tmpl_avx2<4>(w, p1, p0, x, K);
    if (depth >= 3 && p1)       return dot1_bp_q5_K_q8_K_tmpl_avx2<3>(w, p1, nullptr, x, K);
    return dot1_bp_q5_K_q8_K_tmpl_avx2<2>(w, nullptr, nullptr, x, K);
}

template <typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const float a_mul = (depth == 4) ? 1.0f : (depth == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    const float c_off = (depth == 4) ? 0.0f : (depth == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ5K& wb = w[b];
        const float wd   = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        const uint32_t* p1_b = p1 ? (p1 + (size_t)b * 8)  : nullptr;
        const uint8_t*  p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;

        uint32_t u0, u1, u2;
        memcpy(&u0, wb.scales + 0, 4);
        memcpy(&u1, wb.scales + 4, 4);
        memcpy(&u2, wb.scales + 8, 4);
        uint32_t sc_lo = u0 & 0x3f3f3f3fu, mn_lo = u1 & 0x3f3f3f3fu;
        uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
        __m128i sc_16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc64));
        __m128i mn_16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, (int)mn_hi, (int)mn_lo));

        int32_t sm[4], ssc[4];
        for (int idx = 0; idx < 4; ++idx) {
            __m128i s_sb8 = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 0)),
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 8)));
            sm[idx]  = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
            ssc[idx] = (depth < 4) ? hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8)) : 0;
        }

        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

        for (int sb = 0; sb < 8; ++sb) {
            __m256i scv = _mm256_set1_epi16((int16_t)((sc64 >> (sb * 8)) & 0xFFu));
            __m256i u = unpack_hi2_32(wb.hi2 + sb * 8, mask2);
            if (depth >= 3 && p1_b) {
                __m256i b2 = unpack_bitplane_ff_32(p1_b[sb], shuf_b, bit_m);
                u = _mm256_sub_epi8(_mm256_add_epi8(u, u), b2);
            }
            if (depth >= 4 && p0_b) {
                u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p0_b + sb * 8, mask2));
            }
            auto step = [&](int idx, __m256i& si) {
                __m256i qx  = _mm256_loadu_si256((const __m256i*)(xs[idx][b].qs + sb * 32));
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, scv));
            };
            step(0, s0); step(1, s1); step(2, s2); step(3, s3);
        }
        float wda = wd * a_mul;
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(xs[0][b].d * wda), _mm256_cvtepi32_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(xs[1][b].d * wda), _mm256_cvtepi32_ps(s1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(xs[2][b].d * wda), _mm256_cvtepi32_ps(s2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(xs[3][b].d * wda), _mm256_cvtepi32_ps(s3), acc3);
        m0 += xs[0][b].d * (wd * c_off * (float)ssc[0] - wmin * (float)sm[0]);
        m1 += xs[1][b].d * (wd * c_off * (float)ssc[1] - wmin * (float)sm[1]);
        m2 += xs[2][b].d * (wd * c_off * (float)ssc[2] - wmin * (float)sm[2]);
        m3 += xs[3][b].d * (wd * c_off * (float)ssc[3] - wmin * (float)sm[3]);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}
#else // ARM64 NEON / Portable Scalar (MSB-Q5_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    const int nb = K >> 8;
    constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;
    float acc = 0.0f;
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ5K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;
        int32_t sumi = 0, sum_m = 0, sum_sc_bsum = 0;
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            int32_t s_sb = (int32_t)x[b].bsums[2 * sb] + (int32_t)x[b].bsums[2 * sb + 1];
            sum_m += (int32_t)mn * s_sb;
            if constexpr (DEPTH < 4) sum_sc_bsum += (int32_t)sc * s_sb;
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[pb1 + sb], u);
            if constexpr (DEPTH >= 4) add_hi2_32_arr(p0_b + sb * 8, u);
            sumi += (int32_t)sc * dot_u8_i8_32(u, x[b].qs + sb * 32);
        }
        const float wd = f16_to_f32(wb.d);
        acc += xd * (wd * a_mul * (float)sumi + (DEPTH < 4 ? wd * c_off * (float)sum_sc_bsum : 0.0f) - f16_to_f32(wb.dmin) * (float)sum_m);
    }
    return acc;
}

template <typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                           const uint32_t* STRATA_RESTRICT p1,
                                           const uint8_t* STRATA_RESTRICT p0,
                                           int depth,
                                           const Q8KBlock* STRATA_RESTRICT x,
                                           int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q5_K_q8_K_tmpl_avx2<4>(w, p1, p0, x, K);
    if (depth >= 3 && p1)       return dot1_bp_q5_K_q8_K_tmpl_avx2<3>(w, p1, nullptr, x, K);
    return dot1_bp_q5_K_q8_K_tmpl_avx2<2>(w, nullptr, nullptr, x, K);
}

template <typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    const int nb = K >> 8;
    const float a_mul = (depth == 4) ? 1.0f : (depth == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    const float c_off = (depth == 4) ? 0.0f : (depth == 3) ? BP_Q5K_C3 : BP_Q5K_C2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ5K& wb = w[b];
        const size_t pb1 = (size_t)b * 8;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;
        int32_t sumi[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0}, ssc[4] = {0, 0, 0, 0};
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if (depth >= 3) add_bitplane_32_arr(p1[pb1 + sb], u);
            if (depth >= 4) add_hi2_32_arr(p0_b + sb * 8, u);
            for (int t = 0; t < 4; ++t) {
                int32_t s_sb = (int32_t)xs[t][b].bsums[2 * sb] + (int32_t)xs[t][b].bsums[2 * sb + 1];
                sm[t] += (int32_t)mn * s_sb;
                if (depth < 4) ssc[t] += (int32_t)sc * s_sb;
                sumi[t] += (int32_t)sc * dot_u8_i8_32(u, xs[t][b].qs + sb * 32);
            }
        }
        const float wd = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        for (int t = 0; t < 4; ++t) {
            acc[t] += xs[t][b].d * (wd * a_mul * (float)sumi[t] + wd * c_off * (float)ssc[t] - wmin * (float)sm[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}
#endif // STRATAMOE_USE_AVX2 (Q5_K)

// ============================================================================
// MSB-Q6_K: Lossless 3-Plane Bitplane Format & Kernels (256w / block)
//   Raw GGML block_q6_K = 210 B (6.5625 bpw)
//   -> BlockBaseQ6K (82 B = 2.56 bpw, [b5,b4])
//    + P1           (64 B = 2.00 bpw, [b3,b2] -> 4-bit!)
//    + P0           (64 B = 2.00 bpw, [b1,b0] -> 100% BIT-EXACT 6-bit Q6_K!)
//   Total = 210 B (0% disk overhead; P1 == P0 == 64 B symmetric Pool B slabs!)
// ============================================================================
#pragma pack(push, 1)
struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

#pragma pack(push, 1)
struct BlockBaseQ6K {
    uint16_t d;
    int8_t   scales[16];
    uint8_t  hi2[64]; // 8 x 32w chunks in 4-lane 2-bit layout ([b5,b4])
};
#pragma pack(pop)
static_assert(sizeof(BlockBaseQ6K) == 82, "BlockBaseQ6K must be 82 bytes");

// Lossless MSB-to-LSB transpose: BlockQ6_K[n] -> (BlockBaseQ6K[n], uint8_t[n*64], uint8_t[n*64])
inline void q6_K_to_bitplane(const BlockQ6_K* STRATA_RESTRICT src,
                             BlockBaseQ6K* STRATA_RESTRICT base_out,
                             uint8_t* STRATA_RESTRICT p1_out,
                             uint8_t* STRATA_RESTRICT p0_out,
                             size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const BlockQ6_K& sb = src[b];
        BlockBaseQ6K& db = base_out[b];
        db.d = sb.d;
        memcpy(db.scales, sb.scales, 16);

        uint8_t q6[256];
        for (int n = 0; n < 256; n += 128) {
            const uint8_t* ql = sb.ql + (n >> 1);
            const uint8_t* qh = sb.qh + (n >> 2);
            for (int l = 0; l < 32; ++l) {
                q6[n + l +  0] = (uint8_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4));
                q6[n + l + 32] = (uint8_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4));
                q6[n + l + 64] = (uint8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4));
                q6[n + l + 96] = (uint8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4));
            }
        }
        uint8_t* p1_b = p1_out + b * 64;
        uint8_t* p0_b = p0_out + b * 64;
        for (int ch = 0; ch < 8; ++ch) {
            uint8_t h2[32], m2[32], l2[32];
            for (int k = 0; k < 32; ++k) {
                uint8_t v = q6[ch * 32 + k];
                h2[k] = (v >> 4) & 3u;
                m2[k] = (v >> 2) & 3u;
                l2[k] = v & 3u;
            }
            pack_hi2_32(h2, db.hi2 + ch * 8);
            pack_hi2_32(m2, p1_b   + ch * 8);
            pack_hi2_32(l2, p0_b   + ch * 8);
        }
    }
}

#if defined(STRATAMOE_USE_AVX2)
static inline __m128i bp_q6k_scale_shuf(int ch) {
    static const uint8_t k_shuf[128] = {
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,   2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,
        4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5,   6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7,
        8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9,  10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13, 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)(k_shuf + ch * 16));
}

// Template-specialized 1-row sequential AVX2 GEMV (MSB-Q6_K):
// Vectorizes bsums*scales via _mm256_madd_epi16, uses vpshufb scale broadcast, fuses -(bs8<<5)
// directly into sumi at DEPTH==4 (zero scalar bias!), and keeps a single sequential stream!
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    const int nb = K >> 8;
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    // depth=2: 2-bit [b5,b4] -> 15.6*hi2 - 24.35 (10.15 dB SNR on real Q6_K!)
    // depth=3: 4-bit [b5..b2] -> 4.0*hi4 - 30.5  (22.70 dB SNR!)
    // depth=4: 6-bit [b5..b0] -> 1.0*q6  - 32.0  (100% BIT-EXACT LOSSLESS Q6_K!)
    constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ6K& wb = w[b];
        const float d_eff = x[b].d * f16_to_f32(wb.d);
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[b].bsums);
        const __m128i sc = _mm_loadu_si128((const __m128i*)wb.scales);
        const uint8_t* p1_b = p1 ? (p1 + (size_t)b * 64) : nullptr;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;

        __m256i sumi = _mm256_setzero_si256();
        for (int ch = 0; ch < 8; ++ch) {
            __m256i qx = _mm256_loadu_si256((const __m256i*)(x[b].qs + ch * 32));
            __m256i u  = unpack_hi2_32(wb.hi2 + ch * 8, mask2);
            if constexpr (DEPTH >= 3) {
                u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p1_b + ch * 8, mask2));
            }
            if constexpr (DEPTH >= 4) {
                u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p0_b + ch * 8, mask2));
            }
            __m256i scv = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc, bp_q6k_scale_shuf(ch)));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), scv));
        }
        __m256i bs8 = _mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(sc));
        if constexpr (DEPTH == 4) {
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d_eff), _mm256_cvtepi32_ps(_mm256_sub_epi32(sumi, _mm256_slli_epi32(bs8, 5))), acc);
        } else {
            __m256 v = _mm256_fmadd_ps(_mm256_set1_ps(sc_mul), _mm256_cvtepi32_ps(sumi),
                                       _mm256_mul_ps(_mm256_set1_ps(bias), _mm256_cvtepi32_ps(bs8)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d_eff), v, acc);
        }
    }
    return hsum256_ps(acc);
}

template <typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                           const uint8_t* STRATA_RESTRICT p1,
                                           const uint8_t* STRATA_RESTRICT p0,
                                           int depth,
                                           const Q8KBlock* STRATA_RESTRICT x,
                                           int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q6_K_q8_K_tmpl_avx2<4>(w, p1, p0, x, K);
    if (depth >= 3 && p1)       return dot1_bp_q6_K_q8_K_tmpl_avx2<3>(w, p1, nullptr, x, K);
    return dot1_bp_q6_K_q8_K_tmpl_avx2<2>(w, nullptr, nullptr, x, K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot4_bp_q6_K_q8_K_avx2(const BlockBaseQ6K* STRATA_RESTRICT b0,
                                          const uint8_t* STRATA_RESTRICT p1_0,
                                          const uint8_t* STRATA_RESTRICT p0_0,
                                          size_t blk_stride,
                                          const Q8KBlock* STRATA_RESTRICT x,
                                          float* STRATA_RESTRICT out4,
                                          int K) {
    const int nb = K >> 8;
    const size_t p_stride = blk_stride * 64;
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    const BlockBaseQ6K* w0 = b0 + 0 * blk_stride;
    const BlockBaseQ6K* w1 = b0 + 1 * blk_stride;
    const BlockBaseQ6K* w2 = b0 + 2 * blk_stride;
    const BlockBaseQ6K* w3 = b0 + 3 * blk_stride;
    const uint8_t* q1_0 = p1_0 ? (p1_0 + 0 * p_stride) : nullptr;
    const uint8_t* q1_1 = p1_0 ? (p1_0 + 1 * p_stride) : nullptr;
    const uint8_t* q1_2 = p1_0 ? (p1_0 + 2 * p_stride) : nullptr;
    const uint8_t* q1_3 = p1_0 ? (p1_0 + 3 * p_stride) : nullptr;
    const uint8_t* q0_0 = p0_0 ? (p0_0 + 0 * p_stride) : nullptr;
    const uint8_t* q0_1 = p0_0 ? (p0_0 + 1 * p_stride) : nullptr;
    const uint8_t* q0_2 = p0_0 ? (p0_0 + 2 * p_stride) : nullptr;
    const uint8_t* q0_3 = p0_0 ? (p0_0 + 3 * p_stride) : nullptr;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 64;
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        int32_t bs0 = 0, bs1 = 0, bs2 = 0, bs3 = 0;

        for (int ch = 0; ch < 8; ++ch) {
            const int g0 = 2 * ch, g1 = 2 * ch + 1;
            const int32_t xb0 = (int32_t)x[b].bsums[g0];
            const int32_t xb1 = (int32_t)x[b].bsums[g1];
            const __m256i qx  = _mm256_loadu_si256((const __m256i*)(x[b].qs + ch * 32));

            auto step_row = [&](const BlockBaseQ6K& wb, const uint8_t* rp1, const uint8_t* rp0,
                                __m256i& si, int32_t& bsc) {
                bsc += (int32_t)wb.scales[g0] * xb0 + (int32_t)wb.scales[g1] * xb1;
                __m256i u = unpack_hi2_32(wb.hi2 + ch * 8, mask2);
                if constexpr (DEPTH >= 3) {
                    u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(rp1 + pb + ch * 8, mask2));
                }
                if constexpr (DEPTH >= 4) {
                    u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(rp0 + pb + ch * 8, mask2));
                }
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t)wb.scales[g1]),
                                               _mm_set1_epi16((int16_t)wb.scales[g0]));
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, scv));
            };
            step_row(w0[b], q1_0, q0_0, s0, bs0);
            step_row(w1[b], q1_1, q0_1, s1, bs1);
            step_row(w2[b], q1_2, q0_2, s2, bs2);
            step_row(w3[b], q1_3, q0_3, s3, bs3);
        }

        auto fin_row = [&](const BlockBaseQ6K& wb, __m256i si, int32_t bsc, __m256& acc, float& ma) {
            const float d_eff = xd * f16_to_f32(wb.d);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d_eff * sc_mul), _mm256_cvtepi32_ps(si), acc);
            ma += d_eff * (bias * (float)bsc);
        };
        fin_row(w0[b], s0, bs0, acc0, m0);
        fin_row(w1[b], s1, bs1, acc1, m1);
        fin_row(w2[b], s2, bs2, acc2, m2);
        fin_row(w3[b], s3, bs3, acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

template <typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const float sc_mul = (depth == 4) ? 1.0f   : (depth == 3) ? 4.0f   : 15.60f;
    const float bias   = (depth == 4) ? -32.0f : (depth == 3) ? -30.5f : -24.35f;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ6K& wb = w[b];
        const float wd = f16_to_f32(wb.d);
        const __m128i sc = _mm_loadu_si128((const __m128i*)wb.scales);
        const __m256i sc16 = _mm256_cvtepi8_epi16(sc);
        const uint8_t* p1_b = p1 ? (p1 + (size_t)b * 64) : nullptr;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;

        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

        for (int ch = 0; ch < 8; ++ch) {
            __m256i scv = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc, bp_q6k_scale_shuf(ch)));
            __m256i u = unpack_hi2_32(wb.hi2 + ch * 8, mask2);
            if (depth >= 3) {
                u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p1_b + ch * 8, mask2));
            }
            if (depth >= 4) {
                u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p0_b + ch * 8, mask2));
            }
            auto step = [&](int idx, __m256i& si) {
                __m256i qx  = _mm256_loadu_si256((const __m256i*)(xs[idx][b].qs + ch * 32));
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, scv));
            };
            step(0, s0); step(1, s1); step(2, s2); step(3, s3);
        }
        auto fin = [&](int idx, __m256i si, __m256& acc) {
            const float d_eff = xs[idx][b].d * wd;
            __m256i bs8 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)xs[idx][b].bsums), sc16);
            if (depth == 4) {
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d_eff), _mm256_cvtepi32_ps(_mm256_sub_epi32(si, _mm256_slli_epi32(bs8, 5))), acc);
            } else {
                __m256 v = _mm256_fmadd_ps(_mm256_set1_ps(sc_mul), _mm256_cvtepi32_ps(si),
                                           _mm256_mul_ps(_mm256_set1_ps(bias), _mm256_cvtepi32_ps(bs8)));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d_eff), v, acc);
            }
        };
        fin(0, s0, acc0); fin(1, s1, acc1); fin(2, s2, acc2); fin(3, s3, acc3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, 0.0f, 0.0f, 0.0f, 0.0f, out4);
}
#else // ARM64 NEON / Portable Scalar (MSB-Q6_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    const int nb = K >> 8;
    constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;
    float acc = 0.0f;
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ6K& wb = w[b];
        const float d_eff = x[b].d * f16_to_f32(wb.d);
        const uint8_t* p1_b = p1 ? (p1 + (size_t)b * 64) : nullptr;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;
        int32_t sumi = 0, bs = 0;
        for (int j = 0; j < 16; ++j) bs += (int32_t)x[b].bsums[j] * (int32_t)wb.scales[j];
        for (int ch = 0; ch < 8; ++ch) {
            unpack_hi2_32_arr(wb.hi2 + ch * 8, u);
            if constexpr (DEPTH >= 3) add_hi2_32_arr(p1_b + ch * 8, u);
            if constexpr (DEPTH >= 4) add_hi2_32_arr(p0_b + ch * 8, u);
            const int8_t* qx = x[b].qs + ch * 32;
            sumi += (int32_t)wb.scales[2 * ch + 0] * dot_u8_i8_16(u,      qx)
                  + (int32_t)wb.scales[2 * ch + 1] * dot_u8_i8_16(u + 16, qx + 16);
        }
        if constexpr (DEPTH == 4) {
            acc += d_eff * (float)(sumi - (bs << 5));
        } else {
            acc += d_eff * (sc_mul * (float)sumi + bias * (float)bs);
        }
    }
    return acc;
}

template <typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                           const uint8_t* STRATA_RESTRICT p1,
                                           const uint8_t* STRATA_RESTRICT p0,
                                           int depth,
                                           const Q8KBlock* STRATA_RESTRICT x,
                                           int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_q6_K_q8_K_tmpl_avx2<4>(w, p1, p0, x, K);
    if (depth >= 3 && p1)       return dot1_bp_q6_K_q8_K_tmpl_avx2<3>(w, p1, nullptr, x, K);
    return dot1_bp_q6_K_q8_K_tmpl_avx2<2>(w, nullptr, nullptr, x, K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot4_bp_q6_K_q8_K_avx2(const BlockBaseQ6K* STRATA_RESTRICT b0,
                                          const uint8_t* STRATA_RESTRICT p1_0,
                                          const uint8_t* STRATA_RESTRICT p0_0,
                                          size_t blk_stride,
                                          const Q8KBlock* STRATA_RESTRICT x,
                                          float* STRATA_RESTRICT out4,
                                          int K) {
    const size_t p_stride = blk_stride * 64;
    for (int r = 0; r < 4; ++r) {
        out4[r] = dot1_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(
            b0 + r * blk_stride,
            p1_0 ? (p1_0 + r * p_stride) : nullptr,
            p0_0 ? (p0_0 + r * p_stride) : nullptr,
            x, K);
    }
}

template <typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    const int nb = K >> 8;
    const float sc_mul = (depth == 4) ? 1.0f   : (depth == 3) ? 4.0f   : 15.60f;
    const float bias   = (depth == 4) ? -32.0f : (depth == 3) ? -30.5f : -24.35f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ6K& wb = w[b];
        const float wd = f16_to_f32(wb.d);
        const uint8_t* p1_b = p1 ? (p1 + (size_t)b * 64) : nullptr;
        const uint8_t* p0_b = p0 ? (p0 + (size_t)b * 64) : nullptr;
        int32_t sumi[4] = {0, 0, 0, 0}, bs[4] = {0, 0, 0, 0};
        for (int t = 0; t < 4; ++t) {
            for (int j = 0; j < 16; ++j) bs[t] += (int32_t)xs[t][b].bsums[j] * (int32_t)wb.scales[j];
        }
        for (int ch = 0; ch < 8; ++ch) {
            unpack_hi2_32_arr(wb.hi2 + ch * 8, u);
            if (depth >= 3) add_hi2_32_arr(p1_b + ch * 8, u);
            if (depth >= 4) add_hi2_32_arr(p0_b + ch * 8, u);
            int32_t sc0 = wb.scales[2 * ch + 0], sc1 = wb.scales[2 * ch + 1];
            for (int t = 0; t < 4; ++t) {
                const int8_t* qx = xs[t][b].qs + ch * 32;
                sumi[t] += sc0 * dot_u8_i8_16(u, qx) + sc1 * dot_u8_i8_16(u + 16, qx + 16);
            }
        }
        for (int t = 0; t < 4; ++t) {
            const float d_eff = xs[t][b].d * wd;
            if (depth == 4) acc[t] += d_eff * (float)(sumi[t] - (bs[t] << 5));
            else            acc[t] += d_eff * (sc_mul * (float)sumi[t] + bias * (float)bs[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}
#endif // STRATAMOE_USE_AVX2 (Q6_K)

// ============================================================================
// MSB-MXFP4: Lossless 3-Plane Bitplane Format & Kernels (32w / block)
//   Raw GGML block_mxfp4 = 17 B (4.25 bpw; used by gpt-oss-20b / gpt-oss-120b!)
//   -> BlockBaseMXFP4 (9 B = 2.25 bpw, [sign, exp_hi])
//    + P1             (4 B = 1.00 bpw, [exp_lo]   -> 3-bit E2M0!)
//    + P0             (4 B = 1.00 bpw, [mantissa] -> 100% BIT-EXACT MXFP4 E2M1!)
//   Total = 17 B (0% disk overhead)
// ============================================================================
#pragma pack(push, 1)
struct BlockMXFP4 {
    uint8_t e;      // E8M0 shared exponent
    uint8_t qs[16]; // 32x 4-bit FP4 (E2M1): qs[j]&0xF = w[j], qs[j]>>4 = w[j+16]
};
#pragma pack(pop)
static_assert(sizeof(BlockMXFP4) == 17, "BlockMXFP4 must be 17 bytes");

#pragma pack(push, 1)
struct BlockBaseMXFP4 {
    uint8_t e;      // Exact E8M0 exponent
    uint8_t hi2[8]; // 4-lane 2-bit layout for [sign, exp_hi]
};
#pragma pack(pop)
static_assert(sizeof(BlockBaseMXFP4) == 9, "BlockBaseMXFP4 must be 9 bytes");

static inline float e8m0_to_fp32_half_bp(uint8_t x) {
    uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float res;
    memcpy(&res, &bits, sizeof(res));
    return res;
}

inline void mxfp4_to_bitplane(const BlockMXFP4* STRATA_RESTRICT src,
                              BlockBaseMXFP4* STRATA_RESTRICT base_out,
                              uint32_t* STRATA_RESTRICT p1_out,
                              uint32_t* STRATA_RESTRICT p0_out,
                              size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const BlockMXFP4& sb = src[b];
        BlockBaseMXFP4& db = base_out[b];
        db.e = sb.e;
        uint8_t u[32], h2[32];
        uint32_t p1 = 0, p0 = 0;
        for (int i = 0; i < 16; ++i) {
            u[i]      = sb.qs[i] & 0x0Fu;
            u[i + 16] = sb.qs[i] >> 4;
        }
        for (int k = 0; k < 32; ++k) {
            h2[k] = u[k] >> 2;
            p1 |= (uint32_t)((u[k] >> 1) & 1u) << k;
            p0 |= (uint32_t)(u[k] & 1u) << k;
        }
        pack_hi2_32(h2, db.hi2);
        p1_out[b] = p1;
        p0_out[b] = p0;
    }
}

#if defined(STRATAMOE_USE_AVX2)
static inline __m256i mxfp4_lut_vec(int depth) {
    if (depth == 4) {
        // Exact kvalues_mxfp4 + 12 (unsigned [0..24], scale=1.0, bias=-12.0)
        // kvalues = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
        return _mm256_broadcastsi128_si256(_mm_setr_epi8(
            12, 13, 14, 15, 16, 18, 20, 24,  12, 11, 10, 9, 8, 6, 4, 0));
    } else if (depth == 3) {
        // 3-bit E2M0 pair means * 2 + 20: {+1,+5,+10,+20, -1,-5,-10,-20} + 20 (scale=0.5, bias=-10.0)
        return _mm256_broadcastsi128_si256(_mm_setr_epi8(
            21, 25, 30, 40, 19, 15, 10, 0,  0, 0, 0, 0, 0, 0, 0, 0));
    } else {
        // 2-bit quad means * 2 + 15: {+3,+15,-3,-15} + 15 (scale=0.5, bias=-7.5)
        return _mm256_broadcastsi128_si256(_mm_setr_epi8(
            18, 30, 12, 0,  0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0));
    }
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                               const uint32_t* STRATA_RESTRICT p1,
                                               const uint32_t* STRATA_RESTRICT p0,
                                               const Q8Block* STRATA_RESTRICT x,
                                               const float* STRATA_RESTRICT x_sums,
                                               int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(DEPTH);
    constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float wd = e8m0_to_fp32_half_bp(w[b].e);
        m_acc += wd * (bias * x_sums[b]);
        __m256i idx = unpack_hi2_32(w[b].hi2, mask2);
        if constexpr (DEPTH >= 3) {
            idx = _mm256_sub_epi8(_mm256_add_epi8(idx, idx), unpack_bitplane_ff_32(p1[b], shuf_b, bit_m));
        }
        if constexpr (DEPTH >= 4) {
            idx = _mm256_sub_epi8(_mm256_add_epi8(idx, idx), unpack_bitplane_ff_32(p0[b], shuf_b, bit_m));
        }
        __m256i wu  = _mm256_shuffle_epi8(lut, idx);
        __m256i qx  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * sc * f16_to_f32(x[b].d)), _mm256_cvtepi32_ps(p32), acc);
    }
    return hsum256_ps(acc) + m_acc;
}

template <typename Q8Block>
static inline float dot1_bp_mxfp4_q8_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                          const uint32_t* STRATA_RESTRICT p1,
                                          const uint32_t* STRATA_RESTRICT p0,
                                          int depth,
                                          const Q8Block* STRATA_RESTRICT x,
                                          const float* STRATA_RESTRICT x_sums,
                                          int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_mxfp4_q8_tmpl_avx2<4>(w, p1, p0, x, x_sums, K);
    if (depth >= 3 && p1)       return dot1_bp_mxfp4_q8_tmpl_avx2<3>(w, p1, nullptr, x, x_sums, K);
    return dot1_bp_mxfp4_q8_tmpl_avx2<2>(w, nullptr, nullptr, x, x_sums, K);
}

template <int DEPTH, typename Q8Block>
static inline void dot4_bp_mxfp4_q8_avx2(const BlockBaseMXFP4* STRATA_RESTRICT b0,
                                         const uint32_t* STRATA_RESTRICT p1_0,
                                         const uint32_t* STRATA_RESTRICT p0_0,
                                         size_t blk_stride,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         float* STRATA_RESTRICT out4,
                                         int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(DEPTH);
    constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;

    const BlockBaseMXFP4* w0 = b0 + 0 * blk_stride;
    const BlockBaseMXFP4* w1 = b0 + 1 * blk_stride;
    const BlockBaseMXFP4* w2 = b0 + 2 * blk_stride;
    const BlockBaseMXFP4* w3 = b0 + 3 * blk_stride;
    const uint32_t* q1_0 = p1_0 ? (p1_0 + 0 * blk_stride) : nullptr;
    const uint32_t* q1_1 = p1_0 ? (p1_0 + 1 * blk_stride) : nullptr;
    const uint32_t* q1_2 = p1_0 ? (p1_0 + 2 * blk_stride) : nullptr;
    const uint32_t* q1_3 = p1_0 ? (p1_0 + 3 * blk_stride) : nullptr;
    const uint32_t* q0_0 = p0_0 ? (p0_0 + 0 * blk_stride) : nullptr;
    const uint32_t* q0_1 = p0_0 ? (p0_0 + 1 * blk_stride) : nullptr;
    const uint32_t* q0_2 = p0_0 ? (p0_0 + 2 * blk_stride) : nullptr;
    const uint32_t* q0_3 = p0_0 ? (p0_0 + 3 * blk_stride) : nullptr;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const float xds  = sc   * f16_to_f32(x[b].d);
        const float xbs  = bias * x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step_row = [&](const BlockBaseMXFP4& wb, const uint32_t* rp1, const uint32_t* rp0,
                            __m256& acc, float& ma) {
            const float wd = e8m0_to_fp32_half_bp(wb.e);
            ma += wd * xbs;
            __m256i idx = unpack_hi2_32(wb.hi2, mask2);
            if constexpr (DEPTH >= 3) {
                __m256i b1 = unpack_bitplane_ff_32(rp1[b], shuf_b, bit_m);
                idx = _mm256_sub_epi8(_mm256_add_epi8(idx, idx), b1);
            }
            if constexpr (DEPTH >= 4) {
                __m256i b0v = unpack_bitplane_ff_32(rp0[b], shuf_b, bit_m);
                idx = _mm256_sub_epi8(_mm256_add_epi8(idx, idx), b0v);
            }
            __m256i wu  = _mm256_shuffle_epi8(lut, idx);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xds), _mm256_cvtepi32_ps(p32), acc);
        };
        step_row(w0[b], q1_0, q0_0, acc0, m0);
        step_row(w1[b], q1_1, q0_1, acc1, m1);
        step_row(w2[b], q1_2, q0_2, acc2, m2);
        step_row(w3[b], q1_3, q0_3, acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

template <typename Q8Block>
static inline void dot_bp_mxfp4_q8_batch4_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                               const uint32_t* STRATA_RESTRICT p1,
                                               const uint32_t* STRATA_RESTRICT p0,
                                               int depth,
                                               const Q8Block* const* STRATA_RESTRICT xs,
                                               const float* const* STRATA_RESTRICT xsums,
                                               float* STRATA_RESTRICT out4,
                                               int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(depth);
    const float sc   = (depth == 4) ? 1.0f   : 0.5f;
    const float bias = (depth == 4) ? -12.0f : (depth == 3) ? -10.0f : -7.5f;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        float wd  = e8m0_to_fp32_half_bp(w[b].e);
        float wds = wd * sc, wdb = wd * bias;
        __m256i idx = unpack_hi2_32(w[b].hi2, mask2);
        if (depth >= 3) {
            __m256i b1 = unpack_bitplane_ff_32(p1[b], shuf_b, bit_m);
            idx = _mm256_sub_epi8(_mm256_add_epi8(idx, idx), b1);
        }
        if (depth >= 4) {
            __m256i b0v = unpack_bitplane_ff_32(p0[b], shuf_b, bit_m);
            idx = _mm256_sub_epi8(_mm256_add_epi8(idx, idx), b0v);
        }
        __m256i wu = _mm256_shuffle_epi8(lut, idx);
        auto step = [&](const Q8Block& xb, float xs_b, __m256& acc, float& m_acc) {
            m_acc += wdb * xs_b;
            __m256i qx  = _mm256_loadu_si256((const __m256i*)xb.qs);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wds * f16_to_f32(xb.d)), _mm256_cvtepi32_ps(p32), acc);
        };
        step(xs[0][b], xsums[0][b], acc0, m0);
        step(xs[1][b], xsums[1][b], acc1, m1);
        step(xs[2][b], xsums[2][b], acc2, m2);
        step(xs[3][b], xsums[3][b], acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}
#else // ARM64 NEON / Portable Scalar (MSB-MXFP4)
static inline const uint8_t* mxfp4_lut_table(int depth) {
    static constexpr uint8_t k_lut4[16] = { 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0 };
    static constexpr uint8_t k_lut3[16] = { 21, 25, 30, 40, 19, 15, 10,  0,  0,  0,  0, 0, 0, 0, 0, 0 };
    static constexpr uint8_t k_lut2[16] = { 18, 30, 12,  0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0 };
    return (depth == 4) ? k_lut4 : (depth == 3) ? k_lut3 : k_lut2;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                               const uint32_t* STRATA_RESTRICT p1,
                                               const uint32_t* STRATA_RESTRICT p0,
                                               const Q8Block* STRATA_RESTRICT x,
                                               const float* STRATA_RESTRICT x_sums,
                                               int K) {
    const int nb = K >> 5;
    const uint8_t* lut = mxfp4_lut_table(DEPTH);
    constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;
    float acc = 0.0f;
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        for (int k = 0; k < 32; ++k) u[k] = lut[u[k] & 15u];
        int32_t sumi = dot_u8_i8_32(u, x[b].qs);
        acc += wd * (sc * f16_to_f32(x[b].d) * (float)sumi + bias * x_sums[b]);
    }
    return acc;
}

template <typename Q8Block>
static inline float dot1_bp_mxfp4_q8_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                          const uint32_t* STRATA_RESTRICT p1,
                                          const uint32_t* STRATA_RESTRICT p0,
                                          int depth,
                                          const Q8Block* STRATA_RESTRICT x,
                                          const float* STRATA_RESTRICT x_sums,
                                          int K) {
    if (depth == 4 && p1 && p0) return dot1_bp_mxfp4_q8_tmpl_avx2<4>(w, p1, p0, x, x_sums, K);
    if (depth >= 3 && p1)       return dot1_bp_mxfp4_q8_tmpl_avx2<3>(w, p1, nullptr, x, x_sums, K);
    return dot1_bp_mxfp4_q8_tmpl_avx2<2>(w, nullptr, nullptr, x, x_sums, K);
}

template <int DEPTH, typename Q8Block>
static inline void dot4_bp_mxfp4_q8_avx2(const BlockBaseMXFP4* STRATA_RESTRICT b0,
                                         const uint32_t* STRATA_RESTRICT p1_0,
                                         const uint32_t* STRATA_RESTRICT p0_0,
                                         size_t blk_stride,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         float* STRATA_RESTRICT out4,
                                         int K) {
    for (int r = 0; r < 4; ++r) {
        out4[r] = dot1_bp_mxfp4_q8_tmpl_avx2<DEPTH>(
            b0 + r * blk_stride,
            p1_0 ? (p1_0 + r * blk_stride) : nullptr,
            p0_0 ? (p0_0 + r * blk_stride) : nullptr,
            x, x_sums, K);
    }
}

template <typename Q8Block>
static inline void dot_bp_mxfp4_q8_batch4_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                               const uint32_t* STRATA_RESTRICT p1,
                                               const uint32_t* STRATA_RESTRICT p0,
                                               int depth,
                                               const Q8Block* const* STRATA_RESTRICT xs,
                                               const float* const* STRATA_RESTRICT xsums,
                                               float* STRATA_RESTRICT out4,
                                               int K) {
    const int nb = K >> 5;
    const uint8_t* lut = mxfp4_lut_table(depth);
    const float sc   = (depth == 4) ? 1.0f   : 0.5f;
    const float bias = (depth == 4) ? -12.0f : (depth == 3) ? -10.0f : -7.5f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    alignas(16) uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        unpack_hi2_32_arr(w[b].hi2, u);
        if (depth >= 3) add_bitplane_32_arr(p1[b], u);
        if (depth >= 4) add_bitplane_32_arr(p0[b], u);
        for (int k = 0; k < 32; ++k) u[k] = lut[u[k] & 15u];
        for (int t = 0; t < 4; ++t) {
            int32_t sumi = dot_u8_i8_32(u, xs[t][b].qs);
            acc[t] += wd * (sc * f16_to_f32(xs[t][b].d) * (float)sumi + bias * xsums[t][b]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}
#endif // STRATAMOE_USE_AVX2 (MXFP4)

} // namespace stratamoe
