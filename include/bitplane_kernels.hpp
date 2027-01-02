#pragma once
// StrataMoE v2/v3 Progressive 3-Plane Exact-Lossless Bitplane Kernels
// Backends: x86_64 AVX2/FMA/F16C, ARM64 NEON (DOTPROD & baseline), Portable Scalar
//
// Formats (0% disk overhead; DEPTH=4 is 100% bit-exact lossless with GGML):
//   - MSB-Q4_0  (32w/blk):  Base (10 B) + P1 (4 B)  + P0 (4 B)  = 18 B
//   - MSB-Q4_K  (256w/blk): Base (80 B) + P1 (32 B) + P0 (32 B) = 144 B
//   - MSB-Q5_K  (256w/blk): Base (80 B) + P1 (32 B) + P0 (64 B) = 176 B
//   - MSB-Q6_K  (256w/blk): Base (82 B) + P1 (64 B) + P0 (64 B) = 210 B
//   - MSB-MXFP4 (32w/blk):  Base (9 B)  + P1 (4 B)  + P0 (4 B)  = 17 B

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

// ============================================================================
// MSB-Q4_0 Bitplane Kernels + Shared SIMD/NEON/Scalar Unpack Helpers
// ============================================================================
#if defined(STRATAMOE_USE_AVX2)

// Zero-GP-crossing AVX2 hi2 unpacker: vmovq + vpbroadcastq + vpsrlvq + vpand
static inline __m256i unpack_hi2_32(const uint8_t* STRATA_RESTRICT hi2, __m256i mask2) {
    __m256i v = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)hi2));
    const __m256i shifts = _mm256_setr_epi64x(0, 2, 4, 6);
    return _mm256_and_si256(_mm256_srlv_epi64(v, shifts), mask2);
}

static inline __m256i unpack_bitplane_32(uint32_t mask32, __m256i shuf_b, __m256i bit_m, __m256i ones8) {
    __m256i v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)mask32), shuf_b), bit_m);
    return _mm256_min_epu8(v, ones8);
}

// Fast sign-mask unpacker: returns 0xFF (-1) if bit==1 else 0x00 (0); subtracting adds +1 without ones8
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

// DEPTH==3 combine: hi2 in [0..3], b1_ff in {0x00, 0xFF} -> 2*hi2 + bit1 in [0..7]
static inline __m256i combine_bp3_32(__m256i hi2, __m256i b1_ff) {
    return _mm256_sub_epi8(_mm256_add_epi8(hi2, hi2), b1_ff);
}

// Parallel DEPTH==4 combine: hi2 in [0..3], b1_ff/b0_ff in {0x00, 0xFF} -> 4*hi2 + 2*bit1 + bit0 in [0..15]
// Zero cross-byte spill in _mm256_slli_epi16(hi2, 2) because bits 7..2 of every hi2 byte are 0.
static inline __m256i combine_bp4_32(__m256i hi2, __m256i b1_ff, __m256i b0_ff) {
    __m256i hi4 = _mm256_slli_epi16(hi2, 2);
    __m256i lo2_neg = _mm256_add_epi8(_mm256_add_epi8(b1_ff, b1_ff), b0_ff);
    return _mm256_sub_epi8(hi4, lo2_neg);
}

template <int DEPTH>
static inline __m256i unpack_bp4_at(const uint8_t* STRATA_RESTRICT hi2,
                                    const uint32_t* STRATA_RESTRICT p1,
                                    const uint32_t* STRATA_RESTRICT p0,
                                    size_t idx,
                                    __m256i mask2, __m256i shuf_b, __m256i bit_m) {
    __m256i h2 = unpack_hi2_32(hi2, mask2);
    if constexpr (DEPTH == 4) {
        __m256i b1 = unpack_bitplane_ff_32(p1[idx], shuf_b, bit_m);
        __m256i b0 = unpack_bitplane_ff_32(p0[idx], shuf_b, bit_m);
        return combine_bp4_32(h2, b1, b0);
    } else if constexpr (DEPTH == 3) {
        (void)p0;
        __m256i b1 = unpack_bitplane_ff_32(p1[idx], shuf_b, bit_m);
        return combine_bp3_32(h2, b1);
    } else {
        (void)p1; (void)p0; (void)idx; (void)shuf_b; (void)bit_m;
        return h2;
    }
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

static inline void hsum4_scale_store(__m256 a0, __m256 a1, __m256 a2, __m256 a3, float sc,
                                     float m0, float m1, float m2, float m3, float bias, float* out4) {
    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 s2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 s3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));
    __m128 res = _mm_hadd_ps(_mm_hadd_ps(s0, s1), _mm_hadd_ps(s2, s3));
    __m128 mv  = _mm_set_ps(m3, m2, m1, m0);
    _mm_storeu_ps(out4, _mm_add_ps(_mm_mul_ps(_mm_set1_ps(sc), res), _mm_mul_ps(_mm_set1_ps(bias), mv)));
}

// ============================================================================
// 4-Row-Unrolled AVX2 GEMV Kernels (Q4_0, b = 2, 3, 4)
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
        const float xd = f16_to_f32(x[b].d);
        const float xs = x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, __m256& acc, float& m_acc) {
            float wd = f16_to_f32(wb.d);
            m_acc += wd * xs;
            __m256i u = unpack_hi2_32(wb.hi2, mask2);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xd), _mm256_cvtepi32_ps(p32), acc);
        };
        step(w0[b], acc0, m0); step(w1[b], acc1, m1);
        step(w2[b], acc2, m2); step(w3[b], acc3, m3);
    }
    hsum4_scale_store(acc0, acc1, acc2, acc3, BP2_SCALE, m0, m1, m2, m3, BP2_BIAS, out4);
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
        const float xd = f16_to_f32(x[b].d);
        const float xs = x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, uint32_t p1m, __m256& acc, float& m_acc) {
            float wd = f16_to_f32(wb.d);
            m_acc += wd * xs;
            __m256i h2 = unpack_hi2_32(wb.hi2, mask2);
            __m256i b1 = unpack_bitplane_ff_32(p1m, shuf_b, bit_m);
            __m256i u3 = combine_bp3_32(h2, b1);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u3, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xd), _mm256_cvtepi32_ps(p32), acc);
        };
        step(w0[b], q1_0[b], acc0, m0); step(w1[b], q1_1[b], acc1, m1);
        step(w2[b], q1_2[b], acc2, m2); step(w3[b], q1_3[b], acc3, m3);
    }
    hsum4_scale_store(acc0, acc1, acc2, acc3, BP3_SCALE, m0, m1, m2, m3, BP3_BIAS, out4);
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
        const float xd = f16_to_f32(x[b].d);
        const float xs = x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, uint32_t p1m, uint32_t p0m, __m256& acc, float& m_acc) {
            float wd = f16_to_f32(wb.d);
            m_acc += wd * xs;
            __m256i h2  = unpack_hi2_32(wb.hi2, mask2);
            __m256i b1  = unpack_bitplane_ff_32(p1m, shuf_b, bit_m);
            __m256i b0v = unpack_bitplane_ff_32(p0m, shuf_b, bit_m);
            __m256i u4  = combine_bp4_32(h2, b1, b0v);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u4, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xd), _mm256_cvtepi32_ps(p32), acc);
        };
        step(w0[b], q1_0[b], q0_0[b], acc0, m0);
        step(w1[b], q1_1[b], q0_1[b], acc1, m1);
        step(w2[b], q1_2[b], q0_2[b], acc2, m2);
        step(w3[b], q1_3[b], q0_3[b], acc3, m3);
    }
    hsum4_scale_store(acc0, acc1, acc2, acc3, 1.0f, m0, m1, m2, m3, BP4_BIAS, out4);
}

// Template-specialized 1-row sequential AVX2 GEMV (Q4_0)
template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;
    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + b + 16), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + b + 16), _MM_HINT_T0);
        const float wd = f16_to_f32(w[b].d);
        m_acc += wd * x_sums[b];
        __m256i u   = unpack_bp4_at<DEPTH>(w[b].hi2, p1, p0, (size_t)b, mask2, shuf_b, bit_m);
        __m256i qx  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * f16_to_f32(x[b].d)), _mm256_cvtepi32_ps(p32), acc);
    }
    if constexpr (DEPTH == 4) return hsum256_ps(acc) + bias * m_acc;
    else                      return sc * hsum256_ps(acc) + bias * m_acc;
}

// 1-row sequential AVX2 GEMV (Q4_0) with precomputed FP32 x_d (eliminates per-row x[b].d F16C convert)
template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_xd_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                            const uint32_t* STRATA_RESTRICT p1,
                                            const uint32_t* STRATA_RESTRICT p0,
                                            const Q8Block* STRATA_RESTRICT x,
                                            const float* STRATA_RESTRICT x_d,
                                            const float* STRATA_RESTRICT x_sums,
                                            int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;
    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + b + 16), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + b + 16), _MM_HINT_T0);
        const float wd = f16_to_f32(w[b].d);
        m_acc += wd * x_sums[b];
        __m256i u   = unpack_bp4_at<DEPTH>(w[b].hi2, p1, p0, (size_t)b, mask2, shuf_b, bit_m);
        __m256i qx  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * x_d[b]), _mm256_cvtepi32_ps(p32), acc);
    }
    if constexpr (DEPTH == 4) return hsum256_ps(acc) + bias * m_acc;
    else                      return sc * hsum256_ps(acc) + bias * m_acc;
}

// 2-row sequential AVX2 GEMV (Q4_0) reusing qx, x_d, x_sums across 2 consecutive weight rows
template <int DEPTH, typename Q8Block>
static inline void dot2_bp_q8_xd_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w0,
                                           const uint32_t* STRATA_RESTRICT p1_0,
                                           const uint32_t* STRATA_RESTRICT p0_0,
                                           const BlockBase2* STRATA_RESTRICT w1,
                                           const uint32_t* STRATA_RESTRICT p1_1,
                                           const uint32_t* STRATA_RESTRICT p0_1,
                                           const Q8Block* STRATA_RESTRICT x,
                                           const float* STRATA_RESTRICT x_d,
                                           const float* STRATA_RESTRICT x_sums,
                                           float& out0,
                                           float& out1,
                                           int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w0 + b + 8), _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) {
            _mm_prefetch((const char*)(p1_0 + b + 16), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1_1 + b + 16), _MM_HINT_T0);
        }
        if constexpr (DEPTH >= 4) {
            _mm_prefetch((const char*)(p0_0 + b + 16), _MM_HINT_T0);
            _mm_prefetch((const char*)(p0_1 + b + 16), _MM_HINT_T0);
        }
        const float xd = x_d[b];
        const float xs = x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        const float wd0 = f16_to_f32(w0[b].d);
        m0 += wd0 * xs;
        __m256i u0 = unpack_bp4_at<DEPTH>(w0[b].hi2, p1_0, p0_0, (size_t)b, mask2, shuf_b, bit_m);
        __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qx), ones16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xd), _mm256_cvtepi32_ps(p32_0), acc0);

        const float wd1 = f16_to_f32(w1[b].d);
        m1 += wd1 * xs;
        __m256i u1 = unpack_bp4_at<DEPTH>(w1[b].hi2, p1_1, p0_1, (size_t)b, mask2, shuf_b, bit_m);
        __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qx), ones16);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(wd1 * xd), _mm256_cvtepi32_ps(p32_1), acc1);
    }
    if constexpr (DEPTH == 4) {
        out0 = hsum256_ps(acc0) + bias * m0;
        out1 = hsum256_ps(acc1) + bias * m1;
    } else {
        out0 = sc * hsum256_ps(acc0) + bias * m0;
        out1 = sc * hsum256_ps(acc1) + bias * m1;
    }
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
// Batched B=4 AVX2 GEMM Kernels (Q4_0, b = 2, 3, 4) — Amortizes Weight Unpack 4x
// ============================================================================
template <int DEPTH, typename Q8Block>
static inline void dot_bp_q8_batch4_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                              const uint32_t* STRATA_RESTRICT p1,
                                              const uint32_t* STRATA_RESTRICT p0,
                                              const Q8Block* const* STRATA_RESTRICT xs,
                                              const float* const* STRATA_RESTRICT xsums,
                                              float* STRATA_RESTRICT out4,
                                              int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + b + 16), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + b + 16), _MM_HINT_T0);
        const float wd = f16_to_f32(w[b].d);
        const __m256i u = unpack_bp4_at<DEPTH>(w[b].hi2, p1, p0, (size_t)b, mask2, shuf_b, bit_m);

        auto step = [&](const Q8Block& xb, float xs_b, __m256& acc, float& m_acc) {
            m_acc += wd * xs_b;
            __m256i qx  = _mm256_loadu_si256((const __m256i*)xb.qs);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * f16_to_f32(xb.d)), _mm256_cvtepi32_ps(p32), acc);
        };
        step(xs[0][b], xsums[0][b], acc0, m0);
        step(xs[1][b], xsums[1][b], acc1, m1);
        step(xs[2][b], xsums[2][b], acc2, m2);
        step(xs[3][b], xsums[3][b], acc3, m3);
    }
    hsum4_scale_store(acc0, acc1, acc2, acc3, sc, m0, m1, m2, m3, bias, out4);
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
    if (depth == 4 && p1 && p0) { dot_bp_q8_batch4_tmpl_avx2<4>(w, p1, p0, xs, xsums, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q8_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, xsums, out4, K); return; }
    dot_bp_q8_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, xsums, out4, K);
}

#elif defined(STRATAMOE_USE_NEON) // Native Vectorized ARM64 NEON (Q4_0 + shared NEON bitplane helpers)

static inline void strata_neon_prefetch(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

static inline int8x16_t bp_neon_shift_lo() {
    return vcombine_s8(vdup_n_s8(0), vdup_n_s8(-2));
}
static inline int8x16_t bp_neon_shift_hi() {
    return vcombine_s8(vdup_n_s8(-4), vdup_n_s8(-6));
}
static inline uint8x16_t bp_neon_shuf_lo() {
    static const uint8_t k[16] = { 0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1 };
    return vld1q_u8(k);
}
static inline uint8x16_t bp_neon_shuf_hi() {
    static const uint8_t k[16] = { 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3 };
    return vld1q_u8(k);
}
static inline uint8x16_t bp_neon_bitm() {
    static const uint8_t k[16] = { 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128 };
    return vld1q_u8(k);
}

// Vectorized 32-weight hi2 unpack: hi2[0..7] -> u_lo[0..15] (bits 1:0, 3:2) & u_hi[16..31] (bits 5:4, 7:6)
static inline void unpack_hi2_32_neon(const uint8_t* STRATA_RESTRICT hi2,
                                      uint8x16_t& u_lo, uint8x16_t& u_hi,
                                      int8x16_t sh_lo, int8x16_t sh_hi, uint8x16_t mask2) {
    const uint8x8_t h8 = vld1_u8(hi2);
    const uint8x16_t h = vcombine_u8(h8, h8);
    u_lo = vandq_u8(vshlq_u8(h, sh_lo), mask2);
    u_hi = vandq_u8(vshlq_u8(h, sh_hi), mask2);
}

// Vectorized 32-bit bitplane unpack: returns 0xFF (-1) where bit==1 else 0x00 (0)
static inline void unpack_bitplane_ff_32_neon(uint32_t mask32,
                                              uint8x16_t& b_lo, uint8x16_t& b_hi,
                                              uint8x16_t shuf_lo, uint8x16_t shuf_hi, uint8x16_t bitm) {
    const uint8x16_t m = vreinterpretq_u8_u32(vdupq_n_u32(mask32));
    b_lo = vtstq_u8(vqtbl1q_u8(m, shuf_lo), bitm);
    b_hi = vtstq_u8(vqtbl1q_u8(m, shuf_hi), bitm);
}

// Vectorized DEPTH-specialized 4-bit bitplane unpack -> signed int8x16_t in [0..15]
template <int DEPTH>
static inline void unpack_bp4_32_neon(const uint8_t* STRATA_RESTRICT hi2,
                                      const uint32_t* STRATA_RESTRICT p1,
                                      const uint32_t* STRATA_RESTRICT p0,
                                      size_t idx,
                                      int8x16_t& u_lo, int8x16_t& u_hi,
                                      int8x16_t sh_lo, int8x16_t sh_hi, uint8x16_t mask2,
                                      uint8x16_t shuf_lo, uint8x16_t shuf_hi, uint8x16_t bitm) {
    uint8x16_t h_lo, h_hi;
    unpack_hi2_32_neon(hi2, h_lo, h_hi, sh_lo, sh_hi, mask2);
    if constexpr (DEPTH == 4) {
        uint8x16_t b1_lo, b1_hi, b0_lo, b0_hi;
        unpack_bitplane_ff_32_neon(p1[idx], b1_lo, b1_hi, shuf_lo, shuf_hi, bitm);
        unpack_bitplane_ff_32_neon(p0[idx], b0_lo, b0_hi, shuf_lo, shuf_hi, bitm);
        int8x16_t b1s_lo = vreinterpretq_s8_u8(b1_lo), b1s_hi = vreinterpretq_s8_u8(b1_hi);
        int8x16_t lo2_lo = vaddq_s8(vaddq_s8(b1s_lo, b1s_lo), vreinterpretq_s8_u8(b0_lo));
        int8x16_t lo2_hi = vaddq_s8(vaddq_s8(b1s_hi, b1s_hi), vreinterpretq_s8_u8(b0_hi));
        u_lo = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_lo), 2), lo2_lo);
        u_hi = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_hi), 2), lo2_hi);
    } else if constexpr (DEPTH == 3) {
        (void)p0;
        uint8x16_t b1_lo, b1_hi;
        unpack_bitplane_ff_32_neon(p1[idx], b1_lo, b1_hi, shuf_lo, shuf_hi, bitm);
        u_lo = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_lo), 1), vreinterpretq_s8_u8(b1_lo));
        u_hi = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_hi), 1), vreinterpretq_s8_u8(b1_hi));
    } else {
        (void)p1; (void)p0; (void)idx; (void)shuf_lo; (void)shuf_hi; (void)bitm;
        u_lo = vreinterpretq_s8_u8(h_lo);
        u_hi = vreinterpretq_s8_u8(h_hi);
    }
}

static inline int32x4_t dot_s8_16_acc_neon(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a),  vget_low_s8(b));
    int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

static inline int32x4_t dot_s8_32_acc_neon(int32x4_t acc,
                                           int8x16_t a0, int8x16_t a1,
                                           int8x16_t b0, int8x16_t b1) {
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, a0, b0);
    acc = vdotq_s32(acc, a1, b1);
    return acc;
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a0),  vget_low_s8(b0));
    p0 = vmlal_s8(p0, vget_high_s8(a0), vget_high_s8(b0));
    int16x8_t p1 = vmull_s8(vget_low_s8(a1),  vget_low_s8(b1));
    p1 = vmlal_s8(p1, vget_high_s8(a1), vget_high_s8(b1));
    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
#endif
}

static inline int32_t dot_u8_i8_32(const uint8_t* STRATA_RESTRICT u, const int8_t* STRATA_RESTRICT qx) {
    int8x16_t a0 = vreinterpretq_s8_u8(vld1q_u8(u));
    int8x16_t a1 = vreinterpretq_s8_u8(vld1q_u8(u + 16));
    int8x16_t b0 = vld1q_s8(qx);
    int8x16_t b1 = vld1q_s8(qx + 16);
    return vaddvq_s32(dot_s8_32_acc_neon(vdupq_n_s32(0), a0, a1, b0, b1));
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;

    float32x4_t acc = vdupq_n_f32(0.0f);
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 8);
        const float wd = f16_to_f32(w[b].d);
        m_acc += wd * x_sums[b];
        int8x16_t u_lo, u_hi;
        unpack_bp4_32_neon<DEPTH>(w[b].hi2, p1, p0, (size_t)b, u_lo, u_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t qx_lo = vld1q_s8(x[b].qs);
        int8x16_t qx_hi = vld1q_s8(x[b].qs + 16);
        int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(wd * f16_to_f32(x[b].d)));
    }
    if constexpr (DEPTH == 4) return vaddvq_f32(acc) + bias * m_acc;
    else                      return sc * vaddvq_f32(acc) + bias * m_acc;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_xd_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                            const uint32_t* STRATA_RESTRICT p1,
                                            const uint32_t* STRATA_RESTRICT p0,
                                            const Q8Block* STRATA_RESTRICT x,
                                            const float* STRATA_RESTRICT x_d,
                                            const float* STRATA_RESTRICT x_sums,
                                            int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;

    float32x4_t acc = vdupq_n_f32(0.0f);
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 8);
        const float wd = f16_to_f32(w[b].d);
        m_acc += wd * x_sums[b];
        int8x16_t u_lo, u_hi;
        unpack_bp4_32_neon<DEPTH>(w[b].hi2, p1, p0, (size_t)b, u_lo, u_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t qx_lo = vld1q_s8(x[b].qs);
        int8x16_t qx_hi = vld1q_s8(x[b].qs + 16);
        int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(wd * x_d[b]));
    }
    if constexpr (DEPTH == 4) return vaddvq_f32(acc) + bias * m_acc;
    else                      return sc * vaddvq_f32(acc) + bias * m_acc;
}

template <int DEPTH, typename Q8Block>
static inline void dot2_bp_q8_xd_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w0,
                                           const uint32_t* STRATA_RESTRICT p1_0,
                                           const uint32_t* STRATA_RESTRICT p0_0,
                                           const BlockBase2* STRATA_RESTRICT w1,
                                           const uint32_t* STRATA_RESTRICT p1_1,
                                           const uint32_t* STRATA_RESTRICT p0_1,
                                           const Q8Block* STRATA_RESTRICT x,
                                           const float* STRATA_RESTRICT x_d,
                                           const float* STRATA_RESTRICT x_sums,
                                           float& out0,
                                           float& out1,
                                           int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;

    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float m0 = 0.0f, m1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w0 + b + 8);
        strata_neon_prefetch(w1 + b + 8);
        const float xd = x_d[b];
        const float xs = x_sums[b];
        const int8x16_t qx_lo = vld1q_s8(x[b].qs);
        const int8x16_t qx_hi = vld1q_s8(x[b].qs + 16);

        const float wd0 = f16_to_f32(w0[b].d);
        m0 += wd0 * xs;
        int8x16_t u0_lo, u0_hi;
        unpack_bp4_32_neon<DEPTH>(w0[b].hi2, p1_0, p0_0, (size_t)b, u0_lo, u0_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int32x4_t p32_0 = dot_s8_32_acc_neon(vdupq_n_s32(0), u0_lo, u0_hi, qx_lo, qx_hi);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(p32_0), vdupq_n_f32(wd0 * xd));

        const float wd1 = f16_to_f32(w1[b].d);
        m1 += wd1 * xs;
        int8x16_t u1_lo, u1_hi;
        unpack_bp4_32_neon<DEPTH>(w1[b].hi2, p1_1, p0_1, (size_t)b, u1_lo, u1_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int32x4_t p32_1 = dot_s8_32_acc_neon(vdupq_n_s32(0), u1_lo, u1_hi, qx_lo, qx_hi);
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(p32_1), vdupq_n_f32(wd1 * xd));
    }
    if constexpr (DEPTH == 4) {
        out0 = vaddvq_f32(acc0) + bias * m0;
        out1 = vaddvq_f32(acc1) + bias * m1;
    } else {
        out0 = sc * vaddvq_f32(acc0) + bias * m0;
        out1 = sc * vaddvq_f32(acc1) + bias * m1;
    }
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

template <int DEPTH, typename Q8Block>
static inline void dot_bp_q8_batch4_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                              const uint32_t* STRATA_RESTRICT p1,
                                              const uint32_t* STRATA_RESTRICT p0,
                                              const Q8Block* const* STRATA_RESTRICT xs,
                                              const float* const* STRATA_RESTRICT xsums,
                                              float* STRATA_RESTRICT out4,
                                              int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f     : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bias = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS  : BP2_BIAS;

    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    float m_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 8);
        const float wd = f16_to_f32(w[b].d);
        int8x16_t u_lo, u_hi;
        unpack_bp4_32_neon<DEPTH>(w[b].hi2, p1, p0, (size_t)b, u_lo, u_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        for (int t = 0; t < 4; ++t) {
            m_acc[t] += wd * xsums[t][b];
            int8x16_t qx_lo = vld1q_s8(xs[t][b].qs);
            int8x16_t qx_hi = vld1q_s8(xs[t][b].qs + 16);
            int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(p32), vdupq_n_f32(wd * f16_to_f32(xs[t][b].d)));
        }
    }
    for (int t = 0; t < 4; ++t) {
        if constexpr (DEPTH == 4) out4[t] = vaddvq_f32(acc[t]) + bias * m_acc[t];
        else                      out4[t] = sc * vaddvq_f32(acc[t]) + bias * m_acc[t];
    }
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
    if (depth == 4 && p1 && p0) { dot_bp_q8_batch4_tmpl_avx2<4>(w, p1, p0, xs, xsums, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q8_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, xsums, out4, K); return; }
    dot_bp_q8_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, xsums, out4, K);
}

#else // Portable Scalar (Q4_0 bitplanes + shared scalar unpack/dot helpers)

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
    int32_t s = 0;
    for (int i = 0; i < 16; ++i) s += (int32_t)u[i] * (int32_t)qx[i];
    return s;
}

static inline int32_t dot_u8_i8_32(const uint8_t* STRATA_RESTRICT u, const int8_t* STRATA_RESTRICT qx) {
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += (int32_t)u[i] * (int32_t)qx[i];
    return s;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                         const uint32_t* STRATA_RESTRICT p1,
                                         const uint32_t* STRATA_RESTRICT p0,
                                         const Q8Block* STRATA_RESTRICT x,
                                         const float* STRATA_RESTRICT x_sums,
                                         int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    [[maybe_unused]] constexpr float sc = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bi = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS : BP2_BIAS;
    float acc = 0.0f, m_acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = f16_to_f32(w[b].d);
        m_acc += wd * x_sums[b];
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        int32_t sumi = dot_u8_i8_32(u, x[b].qs);
        acc += wd * f16_to_f32(x[b].d) * (float)sumi;
    }
    if constexpr (DEPTH == 4) return acc + bi * m_acc;
    else                      return sc * acc + bi * m_acc;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_q8_xd_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                            const uint32_t* STRATA_RESTRICT p1,
                                            const uint32_t* STRATA_RESTRICT p0,
                                            const Q8Block* STRATA_RESTRICT x,
                                            const float* STRATA_RESTRICT x_d,
                                            const float* STRATA_RESTRICT x_sums,
                                            int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    [[maybe_unused]] constexpr float sc = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bi = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS : BP2_BIAS;
    float acc = 0.0f, m_acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = f16_to_f32(w[b].d);
        m_acc += wd * x_sums[b];
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        int32_t sumi = dot_u8_i8_32(u, x[b].qs);
        acc += wd * x_d[b] * (float)sumi;
    }
    if constexpr (DEPTH == 4) return acc + bi * m_acc;
    else                      return sc * acc + bi * m_acc;
}

template <int DEPTH, typename Q8Block>
static inline void dot2_bp_q8_xd_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w0,
                                           const uint32_t* STRATA_RESTRICT p1_0,
                                           const uint32_t* STRATA_RESTRICT p0_0,
                                           const BlockBase2* STRATA_RESTRICT w1,
                                           const uint32_t* STRATA_RESTRICT p1_1,
                                           const uint32_t* STRATA_RESTRICT p0_1,
                                           const Q8Block* STRATA_RESTRICT x,
                                           const float* STRATA_RESTRICT x_d,
                                           const float* STRATA_RESTRICT x_sums,
                                           float& out0,
                                           float& out1,
                                           int K) {
    out0 = dot1_bp_q8_xd_tmpl_avx2<DEPTH>(w0, p1_0, p0_0, x, x_d, x_sums, K);
    out1 = dot1_bp_q8_xd_tmpl_avx2<DEPTH>(w1, p1_1, p0_1, x, x_d, x_sums, K);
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

template <int DEPTH, typename Q8Block>
static inline void dot_bp_q8_batch4_tmpl_avx2(const BlockBase2* STRATA_RESTRICT w,
                                              const uint32_t* STRATA_RESTRICT p1,
                                              const uint32_t* STRATA_RESTRICT p0,
                                              const Q8Block* const* STRATA_RESTRICT xs,
                                              const float* const* STRATA_RESTRICT xsums,
                                              float* STRATA_RESTRICT out4,
                                              int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    [[maybe_unused]] constexpr float sc = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP3_SCALE : BP2_SCALE;
    constexpr float bi = (DEPTH == 4) ? BP4_BIAS : (DEPTH == 3) ? BP3_BIAS : BP2_BIAS;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = f16_to_f32(w[b].d);
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        for (int t = 0; t < 4; ++t) {
            m_acc[t] += wd * xsums[t][b];
            int32_t sumi = dot_u8_i8_32(u, xs[t][b].qs);
            acc[t] += wd * f16_to_f32(xs[t][b].d) * (float)sumi;
        }
    }
    for (int t = 0; t < 4; ++t) {
        if constexpr (DEPTH == 4) out4[t] = acc[t] + bi * m_acc[t];
        else                      out4[t] = sc * acc[t] + bi * m_acc[t];
    }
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
    if (depth == 4 && p1 && p0) { dot_bp_q8_batch4_tmpl_avx2<4>(w, p1, p0, xs, xsums, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q8_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, xsums, out4, K); return; }
    dot_bp_q8_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, xsums, out4, K);
}
#endif // Q4_0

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

// Pure-SIMD 16-bit lane broadcast shuffle mask for Q4_K / Q5_K scales (0 GP->XMM crossings in sb loop!)
static inline __m256i bp_q4k_scale_shuf(int sb) {
    alignas(32) static const uint8_t k_shuf[8][32] = {
        { 0,1, 0,1, 0,1, 0,1, 0,1, 0,1, 0,1, 0,1,  0,1, 0,1, 0,1, 0,1, 0,1, 0,1, 0,1, 0,1 },
        { 2,3, 2,3, 2,3, 2,3, 2,3, 2,3, 2,3, 2,3,  2,3, 2,3, 2,3, 2,3, 2,3, 2,3, 2,3, 2,3 },
        { 4,5, 4,5, 4,5, 4,5, 4,5, 4,5, 4,5, 4,5,  4,5, 4,5, 4,5, 4,5, 4,5, 4,5, 4,5, 4,5 },
        { 6,7, 6,7, 6,7, 6,7, 6,7, 6,7, 6,7, 6,7,  6,7, 6,7, 6,7, 6,7, 6,7, 6,7, 6,7, 6,7 },
        { 8,9, 8,9, 8,9, 8,9, 8,9, 8,9, 8,9, 8,9,  8,9, 8,9, 8,9, 8,9, 8,9, 8,9, 8,9, 8,9 },
        {10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11},
        {12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13},
        {14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15}
    };
    return _mm256_loadu_si256((const __m256i*)k_shuf[sb]);
}

static inline void decode_q4k_scales_avx2(const uint8_t* STRATA_RESTRICT scales,
                                          __m128i& sc_16, __m128i& mn_16) {
    uint32_t u0, u1, u2;
    memcpy(&u0, scales + 0, 4);
    memcpy(&u1, scales + 4, 4);
    memcpy(&u2, scales + 8, 4);
    uint32_t sc_lo = u0 & 0x3f3f3f3fu;
    uint32_t mn_lo = u1 & 0x3f3f3f3fu;
    uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
    uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
    uint64_t sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
    uint64_t mn64 = (uint64_t)mn_lo | ((uint64_t)mn_hi << 32);
    sc_16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc64));
    mn_16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mn64));
}

// Template-specialized 1-row sequential AVX2 GEMV (MSB-Q4_K):
// Zero GP->XMM scale crossings via _mm256_broadcastsi128_si256 + _mm256_shuffle_epi8.
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8; // K / 256
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + (size_t)(b + 2) * 8), _MM_HINT_T0);

        const BlockBaseQ4K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;

        __m128i sc_16, mn_16;
        decode_q4k_scales_avx2(wb.scales, sc_16, mn_16);
        const __m128i s_sb8 = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 0)),
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 8)));

        const int32_t sum_m = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
        [[maybe_unused]] int32_t sum_sc_bsum = 0;
        if constexpr (DEPTH < 4) {
            sum_sc_bsum = hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8));
        }

        const __m256i sc_vec = _mm256_broadcastsi128_si256(sc_16);
        __m256i sumi = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i qx  = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i u   = unpack_bp4_at<DEPTH>(wb.hi2 + sb * 8, p1, p0, pb + (size_t)sb, mask2, shuf_b, bit_m);
            __m256i scv = _mm256_shuffle_epi8(sc_vec, bp_q4k_scale_shuf(sb));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), scv));
        }
        const float wd = f16_to_f32(wb.d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd), _mm256_cvtepi32_ps(sumi), acc);
        if constexpr (DEPTH < 4) {
            m_acc += xd * (wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            m_acc -= xd * f16_to_f32(wb.dmin) * (float)sum_m;
        }
    }
    if constexpr (DEPTH == 4) return hsum256_ps(acc) + m_acc;
    else                      return a_mul * hsum256_ps(acc) + m_acc;
}

// 2-row sequential AVX2 GEMV (MSB-Q4_K): reuses qx and s_sb8 across 2 rows with pure-SIMD scale broadcast
template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w0,
                                               const uint32_t* STRATA_RESTRICT p1_0,
                                               const uint32_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ4K* STRATA_RESTRICT w1,
                                               const uint32_t* STRATA_RESTRICT p1_1,
                                               const uint32_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float m_acc0 = 0.0f, m_acc1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w0 + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w0 + b + 2) + 64, _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) {
            _mm_prefetch((const char*)(p1_0 + (size_t)(b + 2) * 8), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1_1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        }
        if constexpr (DEPTH >= 4) {
            _mm_prefetch((const char*)(p0_0 + (size_t)(b + 2) * 8), _MM_HINT_T0);
            _mm_prefetch((const char*)(p0_1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        }

        const BlockBaseQ4K& wb0 = w0[b];
        const BlockBaseQ4K& wb1 = w1[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;

        __m128i sc_16_0, mn_16_0, sc_16_1, mn_16_1;
        decode_q4k_scales_avx2(wb0.scales, sc_16_0, mn_16_0);
        decode_q4k_scales_avx2(wb1.scales, sc_16_1, mn_16_1);

        const __m128i s_sb8 = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 0)),
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 8)));

        const int32_t sum_m0 = hsum_epi32_128(_mm_madd_epi16(mn_16_0, s_sb8));
        const int32_t sum_m1 = hsum_epi32_128(_mm_madd_epi16(mn_16_1, s_sb8));
        [[maybe_unused]] int32_t sum_sc0 = 0, sum_sc1 = 0;
        if constexpr (DEPTH < 4) {
            sum_sc0 = hsum_epi32_128(_mm_madd_epi16(sc_16_0, s_sb8));
            sum_sc1 = hsum_epi32_128(_mm_madd_epi16(sc_16_1, s_sb8));
        }

        const __m256i sc_vec0 = _mm256_broadcastsi128_si256(sc_16_0);
        const __m256i sc_vec1 = _mm256_broadcastsi128_si256(sc_16_1);
        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();

        for (int sb = 0; sb < 8; ++sb) {
            const __m256i shuf_sc = bp_q4k_scale_shuf(sb);
            const __m256i qx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));

            __m256i u0 = unpack_bp4_at<DEPTH>(wb0.hi2 + sb * 8, p1_0, p0_0, pb + (size_t)sb, mask2, shuf_b, bit_m);
            __m256i scv0 = _mm256_shuffle_epi8(sc_vec0, shuf_sc);
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qx), scv0));

            __m256i u1 = unpack_bp4_at<DEPTH>(wb1.hi2 + sb * 8, p1_1, p0_1, pb + (size_t)sb, mask2, shuf_b, bit_m);
            __m256i scv1 = _mm256_shuffle_epi8(sc_vec1, shuf_sc);
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qx), scv1));
        }

        const float wd0 = f16_to_f32(wb0.d);
        const float wd1 = f16_to_f32(wb1.d);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd1), _mm256_cvtepi32_ps(sumi1), acc1);
        if constexpr (DEPTH < 4) {
            m_acc0 += xd * (wd0 * c_off * (float)sum_sc0 - f16_to_f32(wb0.dmin) * (float)sum_m0);
            m_acc1 += xd * (wd1 * c_off * (float)sum_sc1 - f16_to_f32(wb1.dmin) * (float)sum_m1);
        } else {
            m_acc0 -= xd * f16_to_f32(wb0.dmin) * (float)sum_m0;
            m_acc1 -= xd * f16_to_f32(wb1.dmin) * (float)sum_m1;
        }
    }

    if constexpr (DEPTH == 4) {
        out0 = hsum256_ps(acc0) + m_acc0;
        out1 = hsum256_ps(acc1) + m_acc1;
    } else {
        out0 = a_mul * hsum256_ps(acc0) + m_acc0;
        out1 = a_mul * hsum256_ps(acc1) + m_acc1;
    }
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
    dot2_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 0 * blk_stride, p1_0 ? (p1_0 + 0 * p_stride) : nullptr, p0_0 ? (p0_0 + 0 * p_stride) : nullptr,
        b0 + 1 * blk_stride, p1_0 ? (p1_0 + 1 * p_stride) : nullptr, p0_0 ? (p0_0 + 1 * p_stride) : nullptr,
        x, out4[0], out4[1], K);
    dot2_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 2 * blk_stride, p1_0 ? (p1_0 + 2 * p_stride) : nullptr, p0_0 ? (p0_0 + 2 * p_stride) : nullptr,
        b0 + 3 * blk_stride, p1_0 ? (p1_0 + 3 * p_stride) : nullptr, p0_0 ? (p0_0 + 3 * p_stride) : nullptr,
        x, out4[2], out4[3], K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                     const uint32_t* STRATA_RESTRICT p1,
                                                     const uint32_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + (size_t)(b + 2) * 8), _MM_HINT_T0);

        const BlockBaseQ4K& wb = w[b];
        const float wd   = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        const size_t pb  = (size_t)b * 8;

        __m128i sc_16, mn_16;
        decode_q4k_scales_avx2(wb.scales, sc_16, mn_16);

        int32_t sm[4];
        [[maybe_unused]] int32_t ssc[4] = {0, 0, 0, 0};
        for (int idx = 0; idx < 4; ++idx) {
            __m128i s_sb8 = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 0)),
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 8)));
            sm[idx] = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
            if constexpr (DEPTH < 4) ssc[idx] = hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8));
        }

        const __m256i sc_vec = _mm256_broadcastsi128_si256(sc_16);
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

        for (int sb = 0; sb < 8; ++sb) {
            const __m256i scv = _mm256_shuffle_epi8(sc_vec, bp_q4k_scale_shuf(sb));
            const __m256i u   = unpack_bp4_at<DEPTH>(wb.hi2 + sb * 8, p1, p0, pb + (size_t)sb, mask2, shuf_b, bit_m);
            auto step = [&](int idx, __m256i& si) {
                __m256i qx  = _mm256_loadu_si256((const __m256i*)(xs[idx][b].qs + sb * 32));
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, scv));
            };
            step(0, s0); step(1, s1); step(2, s2); step(3, s3);
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(xs[0][b].d * wd), _mm256_cvtepi32_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(xs[1][b].d * wd), _mm256_cvtepi32_ps(s1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(xs[2][b].d * wd), _mm256_cvtepi32_ps(s2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(xs[3][b].d * wd), _mm256_cvtepi32_ps(s3), acc3);
        if constexpr (DEPTH < 4) {
            m0 += xs[0][b].d * (wd * c_off * (float)ssc[0] - wmin * (float)sm[0]);
            m1 += xs[1][b].d * (wd * c_off * (float)ssc[1] - wmin * (float)sm[1]);
            m2 += xs[2][b].d * (wd * c_off * (float)ssc[2] - wmin * (float)sm[2]);
            m3 += xs[3][b].d * (wd * c_off * (float)ssc[3] - wmin * (float)sm[3]);
        } else {
            m0 -= xs[0][b].d * wmin * (float)sm[0];
            m1 -= xs[1][b].d * wmin * (float)sm[1];
            m2 -= xs[2][b].d * wmin * (float)sm[2];
            m3 -= xs[3][b].d * wmin * (float)sm[3];
        }
    }
    if constexpr (DEPTH == 4) hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
    else                      hsum4_scale_store(acc0, acc1, acc2, acc3, a_mul, m0, m1, m2, m3, 1.0f, out4);
}

template <typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q4_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q4_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q4_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}

#elif defined(STRATAMOE_USE_NEON) // Native Vectorized ARM64 NEON (MSB-Q4_K)

static inline void decode_q4k_scales_neon(const uint8_t* STRATA_RESTRICT scales,
                                          uint64_t& sc64,
                                          int16x8_t& sc_16,
                                          int16x8_t& mn_16) {
    uint32_t u0, u1, u2;
    memcpy(&u0, scales + 0, 4);
    memcpy(&u1, scales + 4, 4);
    memcpy(&u2, scales + 8, 4);
    uint32_t sc_lo = u0 & 0x3f3f3f3fu;
    uint32_t mn_lo = u1 & 0x3f3f3f3fu;
    uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
    uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
    sc64 = (uint64_t)sc_lo | ((uint64_t)sc_hi << 32);
    uint64_t mn64 = (uint64_t)mn_lo | ((uint64_t)mn_hi << 32);
    sc_16 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u64(vcreate_u64(sc64))));
    mn_16 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u64(vcreate_u64(mn64))));
}

static inline int32_t dot_s16_8_neon(int16x8_t a, int16x8_t b) {
    int32x4_t p = vmull_s16(vget_low_s16(a), vget_low_s16(b));
    p = vmlal_s16(p, vget_high_s16(a), vget_high_s16(b));
    return vaddvq_s32(p);
}

template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    float32x4_t acc = vdupq_n_f32(0.0f);
    float m_acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 2);
        const BlockBaseQ4K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;

        uint64_t sc64;
        int16x8_t sc_16, mn_16;
        decode_q4k_scales_neon(wb.scales, sc64, sc_16, mn_16);
        const int16x8_t s_sb8 = vpaddq_s16(vld1q_s16(x[b].bsums + 0), vld1q_s16(x[b].bsums + 8));

        const int32_t sum_m = dot_s16_8_neon(mn_16, s_sb8);
        [[maybe_unused]] int32_t sum_sc_bsum = 0;
        if constexpr (DEPTH < 4) sum_sc_bsum = dot_s16_8_neon(sc_16, s_sb8);

        int32x4_t sumi_v = vdupq_n_s32(0);
        for (int sb = 0; sb < 8; ++sb) {
            int8x16_t u_lo, u_hi;
            unpack_bp4_32_neon<DEPTH>(wb.hi2 + sb * 8, p1, p0, pb + (size_t)sb, u_lo, u_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            int8x16_t qx_lo = vld1q_s8(x[b].qs + sb * 32);
            int8x16_t qx_hi = vld1q_s8(x[b].qs + sb * 32 + 16);
            int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
            int32_t scv = (int32_t)((sc64 >> (sb * 8)) & 0xFFu);
            sumi_v = vmlaq_n_s32(sumi_v, p32, scv);
        }

        const float wd = f16_to_f32(wb.d);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi_v), vdupq_n_f32(xd * wd));
        if constexpr (DEPTH < 4) {
            m_acc += xd * (wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            m_acc -= xd * f16_to_f32(wb.dmin) * (float)sum_m;
        }
    }
    if constexpr (DEPTH == 4) return vaddvq_f32(acc) + m_acc;
    else                      return a_mul * vaddvq_f32(acc) + m_acc;
}

template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w0,
                                               const uint32_t* STRATA_RESTRICT p1_0,
                                               const uint32_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ4K* STRATA_RESTRICT w1,
                                               const uint32_t* STRATA_RESTRICT p1_1,
                                               const uint32_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 8;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float m_acc0 = 0.0f, m_acc1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w0 + b + 2);
        strata_neon_prefetch(w1 + b + 2);
        const BlockBaseQ4K& wb0 = w0[b];
        const BlockBaseQ4K& wb1 = w1[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;

        uint64_t sc64_0, sc64_1;
        int16x8_t sc_16_0, mn_16_0, sc_16_1, mn_16_1;
        decode_q4k_scales_neon(wb0.scales, sc64_0, sc_16_0, mn_16_0);
        decode_q4k_scales_neon(wb1.scales, sc64_1, sc_16_1, mn_16_1);
        const int16x8_t s_sb8 = vpaddq_s16(vld1q_s16(x[b].bsums + 0), vld1q_s16(x[b].bsums + 8));

        const int32_t sum_m0 = dot_s16_8_neon(mn_16_0, s_sb8);
        const int32_t sum_m1 = dot_s16_8_neon(mn_16_1, s_sb8);
        [[maybe_unused]] int32_t sum_sc0 = 0, sum_sc1 = 0;
        if constexpr (DEPTH < 4) {
            sum_sc0 = dot_s16_8_neon(sc_16_0, s_sb8);
            sum_sc1 = dot_s16_8_neon(sc_16_1, s_sb8);
        }

        int32x4_t sumi0 = vdupq_n_s32(0), sumi1 = vdupq_n_s32(0);
        for (int sb = 0; sb < 8; ++sb) {
            const int8x16_t qx_lo = vld1q_s8(x[b].qs + sb * 32);
            const int8x16_t qx_hi = vld1q_s8(x[b].qs + sb * 32 + 16);

            int8x16_t u0_lo, u0_hi;
            unpack_bp4_32_neon<DEPTH>(wb0.hi2 + sb * 8, p1_0, p0_0, pb + (size_t)sb, u0_lo, u0_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            int32x4_t p0_32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u0_lo, u0_hi, qx_lo, qx_hi);
            sumi0 = vmlaq_n_s32(sumi0, p0_32, (int32_t)((sc64_0 >> (sb * 8)) & 0xFFu));

            int8x16_t u1_lo, u1_hi;
            unpack_bp4_32_neon<DEPTH>(wb1.hi2 + sb * 8, p1_1, p0_1, pb + (size_t)sb, u1_lo, u1_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            int32x4_t p1_32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u1_lo, u1_hi, qx_lo, qx_hi);
            sumi1 = vmlaq_n_s32(sumi1, p1_32, (int32_t)((sc64_1 >> (sb * 8)) & 0xFFu));
        }

        const float wd0 = f16_to_f32(wb0.d);
        const float wd1 = f16_to_f32(wb1.d);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sumi0), vdupq_n_f32(xd * wd0));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sumi1), vdupq_n_f32(xd * wd1));
        if constexpr (DEPTH < 4) {
            m_acc0 += xd * (wd0 * c_off * (float)sum_sc0 - f16_to_f32(wb0.dmin) * (float)sum_m0);
            m_acc1 += xd * (wd1 * c_off * (float)sum_sc1 - f16_to_f32(wb1.dmin) * (float)sum_m1);
        } else {
            m_acc0 -= xd * f16_to_f32(wb0.dmin) * (float)sum_m0;
            m_acc1 -= xd * f16_to_f32(wb1.dmin) * (float)sum_m1;
        }
    }
    if constexpr (DEPTH == 4) {
        out0 = vaddvq_f32(acc0) + m_acc0;
        out1 = vaddvq_f32(acc1) + m_acc1;
    } else {
        out0 = a_mul * vaddvq_f32(acc0) + m_acc0;
        out1 = a_mul * vaddvq_f32(acc1) + m_acc1;
    }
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
    dot2_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 0 * blk_stride, p1_0 ? (p1_0 + 0 * p_stride) : nullptr, p0_0 ? (p0_0 + 0 * p_stride) : nullptr,
        b0 + 1 * blk_stride, p1_0 ? (p1_0 + 1 * p_stride) : nullptr, p0_0 ? (p0_0 + 1 * p_stride) : nullptr,
        x, out4[0], out4[1], K);
    dot2_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 2 * blk_stride, p1_0 ? (p1_0 + 2 * p_stride) : nullptr, p0_0 ? (p0_0 + 2 * p_stride) : nullptr,
        b0 + 3 * blk_stride, p1_0 ? (p1_0 + 3 * p_stride) : nullptr, p0_0 ? (p0_0 + 3 * p_stride) : nullptr,
        x, out4[2], out4[3], K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                     const uint32_t* STRATA_RESTRICT p1,
                                                     const uint32_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;

    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    float m_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 2);
        const BlockBaseQ4K& wb = w[b];
        const size_t pb = (size_t)b * 8;

        uint64_t sc64;
        int16x8_t sc_16, mn_16;
        decode_q4k_scales_neon(wb.scales, sc64, sc_16, mn_16);

        int32_t sm[4];
        [[maybe_unused]] int32_t ssc[4] = {0, 0, 0, 0};
        for (int t = 0; t < 4; ++t) {
            int16x8_t s_sb8 = vpaddq_s16(vld1q_s16(xs[t][b].bsums + 0), vld1q_s16(xs[t][b].bsums + 8));
            sm[t] = dot_s16_8_neon(mn_16, s_sb8);
            if constexpr (DEPTH < 4) ssc[t] = dot_s16_8_neon(sc_16, s_sb8);
        }

        int32x4_t sumi_v[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int sb = 0; sb < 8; ++sb) {
            int8x16_t u_lo, u_hi;
            unpack_bp4_32_neon<DEPTH>(wb.hi2 + sb * 8, p1, p0, pb + (size_t)sb, u_lo, u_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            const int32_t scv = (int32_t)((sc64 >> (sb * 8)) & 0xFFu);
            for (int t = 0; t < 4; ++t) {
                int8x16_t qx_lo = vld1q_s8(xs[t][b].qs + sb * 32);
                int8x16_t qx_hi = vld1q_s8(xs[t][b].qs + sb * 32 + 16);
                int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
                sumi_v[t] = vmlaq_n_s32(sumi_v[t], p32, scv);
            }
        }
        const float wd   = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        for (int t = 0; t < 4; ++t) {
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sumi_v[t]), vdupq_n_f32(xs[t][b].d * wd));
            if constexpr (DEPTH < 4) m_acc[t] += xs[t][b].d * (wd * c_off * (float)ssc[t] - wmin * (float)sm[t]);
            else                     m_acc[t] -= xs[t][b].d * wmin * (float)sm[t];
        }
    }
    for (int t = 0; t < 4; ++t) {
        if constexpr (DEPTH == 4) out4[t] = vaddvq_f32(acc[t]) + m_acc[t];
        else                      out4[t] = a_mul * vaddvq_f32(acc[t]) + m_acc[t];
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
    if (depth == 4 && p1 && p0) { dot_bp_q4_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q4_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q4_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}

#else // Portable Scalar (MSB-Q4_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;
    float acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ4K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb = (size_t)b * 8;
        int32_t sumi = 0, sum_m = 0;
        [[maybe_unused]] int32_t sum_sc_bsum = 0;
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            int32_t s_sb = (int32_t)x[b].bsums[2 * sb] + (int32_t)x[b].bsums[2 * sb + 1];
            sum_m += (int32_t)mn * s_sb;
            if constexpr (DEPTH < 4) sum_sc_bsum += (int32_t)sc * s_sb;
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[pb + (size_t)sb], u);
            if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[pb + (size_t)sb], u);
            sumi += (int32_t)sc * dot_u8_i8_32(u, x[b].qs + sb * 32);
        }
        const float wd = f16_to_f32(wb.d);
        if constexpr (DEPTH < 4) {
            acc += xd * (wd * a_mul * (float)sumi + wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            acc += xd * (wd * (float)sumi - f16_to_f32(wb.dmin) * (float)sum_m);
        }
    }
    return acc;
}

template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q4_K_q8_K_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w0,
                                               const uint32_t* STRATA_RESTRICT p1_0,
                                               const uint32_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ4K* STRATA_RESTRICT w1,
                                               const uint32_t* STRATA_RESTRICT p1_1,
                                               const uint32_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    out0 = dot1_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(w0, p1_0, p0_0, x, K);
    out1 = dot1_bp_q4_K_q8_K_tmpl_avx2<DEPTH>(w1, p1_1, p0_1, x, K);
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

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                     const uint32_t* STRATA_RESTRICT p1,
                                                     const uint32_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q4K_A3 : BP_Q4K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q4K_C3 : BP_Q4K_C2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ4K& wb = w[b];
        const size_t pb = (size_t)b * 8;
        int32_t sumi[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t ssc[4] = {0, 0, 0, 0};
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[pb + (size_t)sb], u);
            if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[pb + (size_t)sb], u);
            for (int t = 0; t < 4; ++t) {
                int32_t s_sb = (int32_t)xs[t][b].bsums[2 * sb] + (int32_t)xs[t][b].bsums[2 * sb + 1];
                sm[t] += (int32_t)mn * s_sb;
                if constexpr (DEPTH < 4) ssc[t] += (int32_t)sc * s_sb;
                sumi[t] += (int32_t)sc * dot_u8_i8_32(u, xs[t][b].qs + sb * 32);
            }
        }
        const float wd = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        for (int t = 0; t < 4; ++t) {
            if constexpr (DEPTH < 4) acc[t] += xs[t][b].d * (wd * a_mul * (float)sumi[t] + wd * c_off * (float)ssc[t] - wmin * (float)sm[t]);
            else                     acc[t] += xs[t][b].d * (wd * (float)sumi[t] - wmin * (float)sm[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}

template <typename Q8KBlock>
static inline void dot_bp_q4_K_q8_K_batch4_avx2(const BlockBaseQ4K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint32_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q4_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q4_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q4_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}
#endif // Q4_K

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
template <int DEPTH>
static inline __m256i unpack_bp5_at(const uint8_t* STRATA_RESTRICT hi2,
                                    const uint32_t* STRATA_RESTRICT p1,
                                    const uint8_t* STRATA_RESTRICT p0_b,
                                    size_t p1_idx,
                                    size_t p0_off,
                                    __m256i mask2, __m256i shuf_b, __m256i bit_m) {
    __m256i u = unpack_hi2_32(hi2, mask2);
    if constexpr (DEPTH >= 3) {
        __m256i b2 = unpack_bitplane_ff_32(p1[p1_idx], shuf_b, bit_m);
        u = combine_bp3_32(u, b2);
    }
    if constexpr (DEPTH >= 4) {
        // u in [0..7] -> slli_epi16 by 2 has zero cross-byte spill, OR with lo2 in [0..3] -> [0..31]
        u = _mm256_or_si256(_mm256_slli_epi16(u, 2), unpack_hi2_32(p0_b + p0_off, mask2));
    }
    if constexpr (DEPTH < 3) { (void)p1; (void)p1_idx; (void)shuf_b; (void)bit_m; }
    if constexpr (DEPTH < 4) { (void)p0_b; (void)p0_off; }
    return u;
}

// Template-specialized 1-row sequential AVX2 GEMV (MSB-Q5_K): pure-SIMD scale broadcast
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8; // K / 256
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + (size_t)(b + 2) * 64), _MM_HINT_T0);

        const BlockBaseQ5K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        __m128i sc_16, mn_16;
        decode_q4k_scales_avx2(wb.scales, sc_16, mn_16);
        const __m128i s_sb8 = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 0)),
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 8)));

        const int32_t sum_m = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
        [[maybe_unused]] int32_t sum_sc_bsum = 0;
        if constexpr (DEPTH < 4) {
            sum_sc_bsum = hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8));
        }

        const __m256i sc_vec = _mm256_broadcastsi128_si256(sc_16);
        __m256i sumi = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            __m256i qx  = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));
            __m256i u   = unpack_bp5_at<DEPTH>(wb.hi2 + sb * 8, p1, p0_b,
                                               pb1 + (size_t)sb, (size_t)sb * 8, mask2, shuf_b, bit_m);
            __m256i scv = _mm256_shuffle_epi8(sc_vec, bp_q4k_scale_shuf(sb));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), scv));
        }
        const float wd = f16_to_f32(wb.d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd), _mm256_cvtepi32_ps(sumi), acc);
        if constexpr (DEPTH < 4) {
            m_acc += xd * (wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            m_acc -= xd * f16_to_f32(wb.dmin) * (float)sum_m;
        }
    }
    if constexpr (DEPTH == 4) return hsum256_ps(acc) + m_acc;
    else                      return a_mul * hsum256_ps(acc) + m_acc;
}

// 2-row sequential AVX2 GEMV (MSB-Q5_K): reuses qx and s_sb8 across 2 rows with pure-SIMD scale broadcast
template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w0,
                                               const uint32_t* STRATA_RESTRICT p1_0,
                                               const uint8_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ5K* STRATA_RESTRICT w1,
                                               const uint32_t* STRATA_RESTRICT p1_1,
                                               const uint8_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float m_acc0 = 0.0f, m_acc1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w0 + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w0 + b + 2) + 64, _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) {
            _mm_prefetch((const char*)(p1_0 + (size_t)(b + 2) * 8), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1_1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        }
        if constexpr (DEPTH >= 4) {
            _mm_prefetch((const char*)(p0_0 + (size_t)(b + 2) * 64), _MM_HINT_T0);
            _mm_prefetch((const char*)(p0_1 + (size_t)(b + 2) * 64), _MM_HINT_T0);
        }

        const BlockBaseQ5K& wb0 = w0[b];
        const BlockBaseQ5K& wb1 = w1[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        const uint8_t* p0_b0 = nullptr;
        const uint8_t* p0_b1 = nullptr;
        if constexpr (DEPTH >= 4) {
            p0_b0 = p0_0 + (size_t)b * 64;
            p0_b1 = p0_1 + (size_t)b * 64;
        }

        __m128i sc_16_0, mn_16_0, sc_16_1, mn_16_1;
        decode_q4k_scales_avx2(wb0.scales, sc_16_0, mn_16_0);
        decode_q4k_scales_avx2(wb1.scales, sc_16_1, mn_16_1);

        const __m128i s_sb8 = _mm_hadd_epi16(
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 0)),
            _mm_loadu_si128((const __m128i*)(x[b].bsums + 8)));

        const int32_t sum_m0 = hsum_epi32_128(_mm_madd_epi16(mn_16_0, s_sb8));
        const int32_t sum_m1 = hsum_epi32_128(_mm_madd_epi16(mn_16_1, s_sb8));
        [[maybe_unused]] int32_t sum_sc0 = 0, sum_sc1 = 0;
        if constexpr (DEPTH < 4) {
            sum_sc0 = hsum_epi32_128(_mm_madd_epi16(sc_16_0, s_sb8));
            sum_sc1 = hsum_epi32_128(_mm_madd_epi16(sc_16_1, s_sb8));
        }

        const __m256i sc_vec0 = _mm256_broadcastsi128_si256(sc_16_0);
        const __m256i sc_vec1 = _mm256_broadcastsi128_si256(sc_16_1);
        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();

        for (int sb = 0; sb < 8; ++sb) {
            const __m256i shuf_sc = bp_q4k_scale_shuf(sb);
            const __m256i qx = _mm256_loadu_si256((const __m256i*)(x[b].qs + sb * 32));

            __m256i u0 = unpack_bp5_at<DEPTH>(wb0.hi2 + sb * 8, p1_0, p0_b0,
                                              pb1 + (size_t)sb, (size_t)sb * 8, mask2, shuf_b, bit_m);
            __m256i scv0 = _mm256_shuffle_epi8(sc_vec0, shuf_sc);
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qx), scv0));

            __m256i u1 = unpack_bp5_at<DEPTH>(wb1.hi2 + sb * 8, p1_1, p0_b1,
                                              pb1 + (size_t)sb, (size_t)sb * 8, mask2, shuf_b, bit_m);
            __m256i scv1 = _mm256_shuffle_epi8(sc_vec1, shuf_sc);
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qx), scv1));
        }

        const float wd0 = f16_to_f32(wb0.d);
        const float wd1 = f16_to_f32(wb1.d);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(xd * wd1), _mm256_cvtepi32_ps(sumi1), acc1);
        if constexpr (DEPTH < 4) {
            m_acc0 += xd * (wd0 * c_off * (float)sum_sc0 - f16_to_f32(wb0.dmin) * (float)sum_m0);
            m_acc1 += xd * (wd1 * c_off * (float)sum_sc1 - f16_to_f32(wb1.dmin) * (float)sum_m1);
        } else {
            m_acc0 -= xd * f16_to_f32(wb0.dmin) * (float)sum_m0;
            m_acc1 -= xd * f16_to_f32(wb1.dmin) * (float)sum_m1;
        }
    }

    if constexpr (DEPTH == 4) {
        out0 = hsum256_ps(acc0) + m_acc0;
        out1 = hsum256_ps(acc1) + m_acc1;
    } else {
        out0 = a_mul * hsum256_ps(acc0) + m_acc0;
        out1 = a_mul * hsum256_ps(acc1) + m_acc1;
    }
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

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                     const uint32_t* STRATA_RESTRICT p1,
                                                     const uint8_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + (size_t)(b + 2) * 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + (size_t)(b + 2) * 64), _MM_HINT_T0);

        const BlockBaseQ5K& wb = w[b];
        const float wd   = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        const size_t pb1 = (size_t)b * 8;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        __m128i sc_16, mn_16;
        decode_q4k_scales_avx2(wb.scales, sc_16, mn_16);

        int32_t sm[4];
        [[maybe_unused]] int32_t ssc[4] = {0, 0, 0, 0};
        for (int idx = 0; idx < 4; ++idx) {
            __m128i s_sb8 = _mm_hadd_epi16(
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 0)),
                _mm_loadu_si128((const __m128i*)(xs[idx][b].bsums + 8)));
            sm[idx] = hsum_epi32_128(_mm_madd_epi16(mn_16, s_sb8));
            if constexpr (DEPTH < 4) ssc[idx] = hsum_epi32_128(_mm_madd_epi16(sc_16, s_sb8));
        }

        const __m256i sc_vec = _mm256_broadcastsi128_si256(sc_16);
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

        for (int sb = 0; sb < 8; ++sb) {
            const __m256i scv = _mm256_shuffle_epi8(sc_vec, bp_q4k_scale_shuf(sb));
            const __m256i u   = unpack_bp5_at<DEPTH>(wb.hi2 + sb * 8, p1, p0_b,
                                                     pb1 + (size_t)sb, (size_t)sb * 8, mask2, shuf_b, bit_m);
            auto step = [&](int idx, __m256i& si) {
                __m256i qx  = _mm256_loadu_si256((const __m256i*)(xs[idx][b].qs + sb * 32));
                __m256i p16 = _mm256_maddubs_epi16(u, qx);
                si = _mm256_add_epi32(si, _mm256_madd_epi16(p16, scv));
            };
            step(0, s0); step(1, s1); step(2, s2); step(3, s3);
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(xs[0][b].d * wd), _mm256_cvtepi32_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(xs[1][b].d * wd), _mm256_cvtepi32_ps(s1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(xs[2][b].d * wd), _mm256_cvtepi32_ps(s2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(xs[3][b].d * wd), _mm256_cvtepi32_ps(s3), acc3);
        if constexpr (DEPTH < 4) {
            m0 += xs[0][b].d * (wd * c_off * (float)ssc[0] - wmin * (float)sm[0]);
            m1 += xs[1][b].d * (wd * c_off * (float)ssc[1] - wmin * (float)sm[1]);
            m2 += xs[2][b].d * (wd * c_off * (float)ssc[2] - wmin * (float)sm[2]);
            m3 += xs[3][b].d * (wd * c_off * (float)ssc[3] - wmin * (float)sm[3]);
        } else {
            m0 -= xs[0][b].d * wmin * (float)sm[0];
            m1 -= xs[1][b].d * wmin * (float)sm[1];
            m2 -= xs[2][b].d * wmin * (float)sm[2];
            m3 -= xs[3][b].d * wmin * (float)sm[3];
        }
    }
    if constexpr (DEPTH == 4) hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
    else                      hsum4_scale_store(acc0, acc1, acc2, acc3, a_mul, m0, m1, m2, m3, 1.0f, out4);
}

template <typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q5_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q5_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q5_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}

#elif defined(STRATAMOE_USE_NEON) // Native Vectorized ARM64 NEON (MSB-Q5_K)

template <int DEPTH>
static inline void unpack_bp5_32_neon(const uint8_t* STRATA_RESTRICT hi2,
                                      const uint32_t* STRATA_RESTRICT p1,
                                      const uint8_t* STRATA_RESTRICT p0_b,
                                      size_t p1_idx,
                                      size_t p0_off,
                                      int8x16_t& u_lo, int8x16_t& u_hi,
                                      int8x16_t sh_lo, int8x16_t sh_hi, uint8x16_t mask2,
                                      uint8x16_t shuf_lo, uint8x16_t shuf_hi, uint8x16_t bitm) {
    uint8x16_t h_lo, h_hi;
    unpack_hi2_32_neon(hi2, h_lo, h_hi, sh_lo, sh_hi, mask2);
    if constexpr (DEPTH == 4) {
        uint8x16_t b2_lo, b2_hi, l_lo, l_hi;
        unpack_bitplane_ff_32_neon(p1[p1_idx], b2_lo, b2_hi, shuf_lo, shuf_hi, bitm);
        unpack_hi2_32_neon(p0_b + p0_off, l_lo, l_hi, sh_lo, sh_hi, mask2);
        int8x16_t h3_lo = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_lo), 1), vreinterpretq_s8_u8(b2_lo));
        int8x16_t h3_hi = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_hi), 1), vreinterpretq_s8_u8(b2_hi));
        u_lo = vorrq_s8(vshlq_n_s8(h3_lo, 2), vreinterpretq_s8_u8(l_lo));
        u_hi = vorrq_s8(vshlq_n_s8(h3_hi, 2), vreinterpretq_s8_u8(l_hi));
    } else if constexpr (DEPTH == 3) {
        (void)p0_b; (void)p0_off;
        uint8x16_t b2_lo, b2_hi;
        unpack_bitplane_ff_32_neon(p1[p1_idx], b2_lo, b2_hi, shuf_lo, shuf_hi, bitm);
        u_lo = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_lo), 1), vreinterpretq_s8_u8(b2_lo));
        u_hi = vsubq_s8(vshlq_n_s8(vreinterpretq_s8_u8(h_hi), 1), vreinterpretq_s8_u8(b2_hi));
    } else {
        (void)p1; (void)p0_b; (void)p1_idx; (void)p0_off; (void)shuf_lo; (void)shuf_hi; (void)bitm;
        u_lo = vreinterpretq_s8_u8(h_lo);
        u_hi = vreinterpretq_s8_u8(h_hi);
    }
}

template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    float32x4_t acc = vdupq_n_f32(0.0f);
    float m_acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 2);
        const BlockBaseQ5K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        uint64_t sc64;
        int16x8_t sc_16, mn_16;
        decode_q4k_scales_neon(wb.scales, sc64, sc_16, mn_16);
        const int16x8_t s_sb8 = vpaddq_s16(vld1q_s16(x[b].bsums + 0), vld1q_s16(x[b].bsums + 8));

        const int32_t sum_m = dot_s16_8_neon(mn_16, s_sb8);
        [[maybe_unused]] int32_t sum_sc_bsum = 0;
        if constexpr (DEPTH < 4) sum_sc_bsum = dot_s16_8_neon(sc_16, s_sb8);

        int32x4_t sumi_v = vdupq_n_s32(0);
        for (int sb = 0; sb < 8; ++sb) {
            int8x16_t u_lo, u_hi;
            unpack_bp5_32_neon<DEPTH>(wb.hi2 + sb * 8, p1, p0_b,
                                      pb1 + (size_t)sb, (size_t)sb * 8, u_lo, u_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            int8x16_t qx_lo = vld1q_s8(x[b].qs + sb * 32);
            int8x16_t qx_hi = vld1q_s8(x[b].qs + sb * 32 + 16);
            int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
            sumi_v = vmlaq_n_s32(sumi_v, p32, (int32_t)((sc64 >> (sb * 8)) & 0xFFu));
        }

        const float wd = f16_to_f32(wb.d);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sumi_v), vdupq_n_f32(xd * wd));
        if constexpr (DEPTH < 4) {
            m_acc += xd * (wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            m_acc -= xd * f16_to_f32(wb.dmin) * (float)sum_m;
        }
    }
    if constexpr (DEPTH == 4) return vaddvq_f32(acc) + m_acc;
    else                      return a_mul * vaddvq_f32(acc) + m_acc;
}

template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w0,
                                               const uint32_t* STRATA_RESTRICT p1_0,
                                               const uint8_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ5K* STRATA_RESTRICT w1,
                                               const uint32_t* STRATA_RESTRICT p1_1,
                                               const uint8_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 8;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float m_acc0 = 0.0f, m_acc1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w0 + b + 2);
        strata_neon_prefetch(w1 + b + 2);
        const BlockBaseQ5K& wb0 = w0[b];
        const BlockBaseQ5K& wb1 = w1[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        const uint8_t* p0_b0 = nullptr;
        const uint8_t* p0_b1 = nullptr;
        if constexpr (DEPTH >= 4) {
            p0_b0 = p0_0 + (size_t)b * 64;
            p0_b1 = p0_1 + (size_t)b * 64;
        }

        uint64_t sc64_0, sc64_1;
        int16x8_t sc_16_0, mn_16_0, sc_16_1, mn_16_1;
        decode_q4k_scales_neon(wb0.scales, sc64_0, sc_16_0, mn_16_0);
        decode_q4k_scales_neon(wb1.scales, sc64_1, sc_16_1, mn_16_1);
        const int16x8_t s_sb8 = vpaddq_s16(vld1q_s16(x[b].bsums + 0), vld1q_s16(x[b].bsums + 8));

        const int32_t sum_m0 = dot_s16_8_neon(mn_16_0, s_sb8);
        const int32_t sum_m1 = dot_s16_8_neon(mn_16_1, s_sb8);
        [[maybe_unused]] int32_t sum_sc0 = 0, sum_sc1 = 0;
        if constexpr (DEPTH < 4) {
            sum_sc0 = dot_s16_8_neon(sc_16_0, s_sb8);
            sum_sc1 = dot_s16_8_neon(sc_16_1, s_sb8);
        }

        int32x4_t sumi0 = vdupq_n_s32(0), sumi1 = vdupq_n_s32(0);
        for (int sb = 0; sb < 8; ++sb) {
            const int8x16_t qx_lo = vld1q_s8(x[b].qs + sb * 32);
            const int8x16_t qx_hi = vld1q_s8(x[b].qs + sb * 32 + 16);

            int8x16_t u0_lo, u0_hi;
            unpack_bp5_32_neon<DEPTH>(wb0.hi2 + sb * 8, p1_0, p0_b0,
                                      pb1 + (size_t)sb, (size_t)sb * 8, u0_lo, u0_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            int32x4_t p0_32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u0_lo, u0_hi, qx_lo, qx_hi);
            sumi0 = vmlaq_n_s32(sumi0, p0_32, (int32_t)((sc64_0 >> (sb * 8)) & 0xFFu));

            int8x16_t u1_lo, u1_hi;
            unpack_bp5_32_neon<DEPTH>(wb1.hi2 + sb * 8, p1_1, p0_b1,
                                      pb1 + (size_t)sb, (size_t)sb * 8, u1_lo, u1_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            int32x4_t p1_32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u1_lo, u1_hi, qx_lo, qx_hi);
            sumi1 = vmlaq_n_s32(sumi1, p1_32, (int32_t)((sc64_1 >> (sb * 8)) & 0xFFu));
        }

        const float wd0 = f16_to_f32(wb0.d);
        const float wd1 = f16_to_f32(wb1.d);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sumi0), vdupq_n_f32(xd * wd0));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sumi1), vdupq_n_f32(xd * wd1));
        if constexpr (DEPTH < 4) {
            m_acc0 += xd * (wd0 * c_off * (float)sum_sc0 - f16_to_f32(wb0.dmin) * (float)sum_m0);
            m_acc1 += xd * (wd1 * c_off * (float)sum_sc1 - f16_to_f32(wb1.dmin) * (float)sum_m1);
        } else {
            m_acc0 -= xd * f16_to_f32(wb0.dmin) * (float)sum_m0;
            m_acc1 -= xd * f16_to_f32(wb1.dmin) * (float)sum_m1;
        }
    }
    if constexpr (DEPTH == 4) {
        out0 = vaddvq_f32(acc0) + m_acc0;
        out1 = vaddvq_f32(acc1) + m_acc1;
    } else {
        out0 = a_mul * vaddvq_f32(acc0) + m_acc0;
        out1 = a_mul * vaddvq_f32(acc1) + m_acc1;
    }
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

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                     const uint32_t* STRATA_RESTRICT p1,
                                                     const uint8_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;

    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    float m_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 2);
        const BlockBaseQ5K& wb = w[b];
        const size_t pb1 = (size_t)b * 8;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        uint64_t sc64;
        int16x8_t sc_16, mn_16;
        decode_q4k_scales_neon(wb.scales, sc64, sc_16, mn_16);

        int32_t sm[4];
        [[maybe_unused]] int32_t ssc[4] = {0, 0, 0, 0};
        for (int t = 0; t < 4; ++t) {
            int16x8_t s_sb8 = vpaddq_s16(vld1q_s16(xs[t][b].bsums + 0), vld1q_s16(xs[t][b].bsums + 8));
            sm[t] = dot_s16_8_neon(mn_16, s_sb8);
            if constexpr (DEPTH < 4) ssc[t] = dot_s16_8_neon(sc_16, s_sb8);
        }

        int32x4_t sumi_v[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int sb = 0; sb < 8; ++sb) {
            int8x16_t u_lo, u_hi;
            unpack_bp5_32_neon<DEPTH>(wb.hi2 + sb * 8, p1, p0_b,
                                      pb1 + (size_t)sb, (size_t)sb * 8, u_lo, u_hi,
                                      sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
            const int32_t scv = (int32_t)((sc64 >> (sb * 8)) & 0xFFu);
            for (int t = 0; t < 4; ++t) {
                int8x16_t qx_lo = vld1q_s8(xs[t][b].qs + sb * 32);
                int8x16_t qx_hi = vld1q_s8(xs[t][b].qs + sb * 32 + 16);
                int32x4_t p32 = dot_s8_32_acc_neon(vdupq_n_s32(0), u_lo, u_hi, qx_lo, qx_hi);
                sumi_v[t] = vmlaq_n_s32(sumi_v[t], p32, scv);
            }
        }
        const float wd   = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        for (int t = 0; t < 4; ++t) {
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sumi_v[t]), vdupq_n_f32(xs[t][b].d * wd));
            if constexpr (DEPTH < 4) m_acc[t] += xs[t][b].d * (wd * c_off * (float)ssc[t] - wmin * (float)sm[t]);
            else                     m_acc[t] -= xs[t][b].d * wmin * (float)sm[t];
        }
    }
    for (int t = 0; t < 4; ++t) {
        if constexpr (DEPTH == 4) out4[t] = vaddvq_f32(acc[t]) + m_acc[t];
        else                      out4[t] = a_mul * vaddvq_f32(acc[t]) + m_acc[t];
    }
}

template <typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q5_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q5_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q5_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}

#else // Portable Scalar (MSB-Q5_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;
    float acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ5K& wb = w[b];
        const float xd = x[b].d;
        const size_t pb1 = (size_t)b * 8;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;
        int32_t sumi = 0, sum_m = 0;
        [[maybe_unused]] int32_t sum_sc_bsum = 0;
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            int32_t s_sb = (int32_t)x[b].bsums[2 * sb] + (int32_t)x[b].bsums[2 * sb + 1];
            sum_m += (int32_t)mn * s_sb;
            if constexpr (DEPTH < 4) sum_sc_bsum += (int32_t)sc * s_sb;
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[pb1 + (size_t)sb], u);
            if constexpr (DEPTH >= 4) add_hi2_32_arr(p0_b + sb * 8, u);
            sumi += (int32_t)sc * dot_u8_i8_32(u, x[b].qs + sb * 32);
        }
        const float wd = f16_to_f32(wb.d);
        if constexpr (DEPTH < 4) {
            acc += xd * (wd * a_mul * (float)sumi + wd * c_off * (float)sum_sc_bsum - f16_to_f32(wb.dmin) * (float)sum_m);
        } else {
            acc += xd * (wd * (float)sumi - f16_to_f32(wb.dmin) * (float)sum_m);
        }
    }
    return acc;
}

template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q5_K_q8_K_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w0,
                                               const uint32_t* STRATA_RESTRICT p1_0,
                                               const uint8_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ5K* STRATA_RESTRICT w1,
                                               const uint32_t* STRATA_RESTRICT p1_1,
                                               const uint8_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    out0 = dot1_bp_q5_K_q8_K_tmpl_avx2<DEPTH>(w0, p1_0, p0_0, x, K);
    out1 = dot1_bp_q5_K_q8_K_tmpl_avx2<DEPTH>(w1, p1_1, p0_1, x, K);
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

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                     const uint32_t* STRATA_RESTRICT p1,
                                                     const uint8_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    [[maybe_unused]] constexpr float a_mul = (DEPTH == 4) ? 1.0f : (DEPTH == 3) ? BP_Q5K_A3 : BP_Q5K_A2;
    [[maybe_unused]] constexpr float c_off = (DEPTH == 4) ? 0.0f : (DEPTH == 3) ? BP_Q5K_C3 : BP_Q5K_C2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ5K& wb = w[b];
        const size_t pb1 = (size_t)b * 8;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;
        int32_t sumi[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0};
        [[maybe_unused]] int32_t ssc[4] = {0, 0, 0, 0};
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t sc = 0, mn = 0;
            get_scale_min_k4_u8(sb, wb.scales, sc, mn);
            unpack_hi2_32_arr(wb.hi2 + sb * 8, u);
            if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[pb1 + (size_t)sb], u);
            if constexpr (DEPTH >= 4) add_hi2_32_arr(p0_b + sb * 8, u);
            for (int t = 0; t < 4; ++t) {
                int32_t s_sb = (int32_t)xs[t][b].bsums[2 * sb] + (int32_t)xs[t][b].bsums[2 * sb + 1];
                sm[t] += (int32_t)mn * s_sb;
                if constexpr (DEPTH < 4) ssc[t] += (int32_t)sc * s_sb;
                sumi[t] += (int32_t)sc * dot_u8_i8_32(u, xs[t][b].qs + sb * 32);
            }
        }
        const float wd = f16_to_f32(wb.d);
        const float wmin = f16_to_f32(wb.dmin);
        for (int t = 0; t < 4; ++t) {
            if constexpr (DEPTH < 4) acc[t] += xs[t][b].d * (wd * a_mul * (float)sumi[t] + wd * c_off * (float)ssc[t] - wmin * (float)sm[t]);
            else                     acc[t] += xs[t][b].d * (wd * (float)sumi[t] - wmin * (float)sm[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}

template <typename Q8KBlock>
static inline void dot_bp_q5_K_q8_K_batch4_avx2(const BlockBaseQ5K* STRATA_RESTRICT w,
                                                const uint32_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q5_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q5_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q5_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}
#endif // Q5_K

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

// Parallel 3-plane 2-bit combine for Q6_K: h2/m2/l2 in [0..3] -> (h2<<4)|(m2<<2)|l2 in [0..63]
template <int DEPTH>
static inline __m256i unpack_bp6_at(const uint8_t* STRATA_RESTRICT hi2_b,
                                    const uint8_t* STRATA_RESTRICT p1_b,
                                    const uint8_t* STRATA_RESTRICT p0_b,
                                    size_t ch_off,
                                    __m256i mask2) {
    __m256i h2 = unpack_hi2_32(hi2_b + ch_off, mask2);
    if constexpr (DEPTH == 4) {
        __m256i m2 = unpack_hi2_32(p1_b + ch_off, mask2);
        __m256i l2 = unpack_hi2_32(p0_b + ch_off, mask2);
        return _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi16(h2, 4), _mm256_slli_epi16(m2, 2)), l2);
    } else if constexpr (DEPTH == 3) {
        (void)p0_b;
        __m256i m2 = unpack_hi2_32(p1_b + ch_off, mask2);
        return _mm256_or_si256(_mm256_slli_epi16(h2, 2), m2);
    } else {
        (void)p1_b; (void)p0_b;
        return h2;
    }
}

// Template-specialized 1-row sequential AVX2 GEMV (MSB-Q6_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    // depth=2: 2-bit [b5,b4] -> 15.6*hi2 - 24.35 (10.15 dB SNR on real Q6_K!)
    // depth=3: 4-bit [b5..b2] -> 4.0*hi4 - 30.5  (22.70 dB SNR!)
    // depth=4: 6-bit [b5..b0] -> 1.0*q6  - 32.0  (100% BIT-EXACT LOSSLESS Q6_K!)
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + (size_t)(b + 2) * 64), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + (size_t)(b + 2) * 64), _MM_HINT_T0);

        const BlockBaseQ6K& wb = w[b];
        const float d_eff = x[b].d * f16_to_f32(wb.d);
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[b].bsums);
        const __m128i sc = _mm_loadu_si128((const __m128i*)wb.scales);
        [[maybe_unused]] const uint8_t* p1_b = nullptr;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 3) p1_b = p1 + (size_t)b * 64;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        __m256i sumi = _mm256_setzero_si256();
        for (int ch = 0; ch < 8; ++ch) {
            __m256i qx  = _mm256_loadu_si256((const __m256i*)(x[b].qs + ch * 32));
            __m256i u   = unpack_bp6_at<DEPTH>(wb.hi2, p1_b, p0_b, (size_t)ch * 8, mask2);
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

// 2-row sequential AVX2 GEMV (MSB-Q6_K): reuses qx, q8sums, and scale shuffle masks across 2 rows
template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w0,
                                               const uint8_t* STRATA_RESTRICT p1_0,
                                               const uint8_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ6K* STRATA_RESTRICT w1,
                                               const uint8_t* STRATA_RESTRICT p1_1,
                                               const uint8_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 8;
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w0 + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w0 + b + 2) + 64, _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) {
            _mm_prefetch((const char*)(p1_0 + (size_t)(b + 2) * 64), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1_1 + (size_t)(b + 2) * 64), _MM_HINT_T0);
        }
        if constexpr (DEPTH >= 4) {
            _mm_prefetch((const char*)(p0_0 + (size_t)(b + 2) * 64), _MM_HINT_T0);
            _mm_prefetch((const char*)(p0_1 + (size_t)(b + 2) * 64), _MM_HINT_T0);
        }

        const BlockBaseQ6K& wb0 = w0[b];
        const BlockBaseQ6K& wb1 = w1[b];
        const float xd = x[b].d;
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)x[b].bsums);
        const __m128i sc0 = _mm_loadu_si128((const __m128i*)wb0.scales);
        const __m128i sc1 = _mm_loadu_si128((const __m128i*)wb1.scales);
        const uint8_t* p1_b0 = nullptr; const uint8_t* p0_b0 = nullptr;
        const uint8_t* p1_b1 = nullptr; const uint8_t* p0_b1 = nullptr;
        if constexpr (DEPTH >= 3) { p1_b0 = p1_0 + (size_t)b * 64; p1_b1 = p1_1 + (size_t)b * 64; }
        if constexpr (DEPTH >= 4) { p0_b0 = p0_0 + (size_t)b * 64; p0_b1 = p0_1 + (size_t)b * 64; }

        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();
        for (int ch = 0; ch < 8; ++ch) {
            const __m128i shuf_ch = bp_q6k_scale_shuf(ch);
            const __m256i qx = _mm256_loadu_si256((const __m256i*)(x[b].qs + ch * 32));

            __m256i u0   = unpack_bp6_at<DEPTH>(wb0.hi2, p1_b0, p0_b0, (size_t)ch * 8, mask2);
            __m256i scv0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc0, shuf_ch));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, qx), scv0));

            __m256i u1   = unpack_bp6_at<DEPTH>(wb1.hi2, p1_b1, p0_b1, (size_t)ch * 8, mask2);
            __m256i scv1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc1, shuf_ch));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, qx), scv1));
        }

        const float d_eff0 = xd * f16_to_f32(wb0.d);
        const float d_eff1 = xd * f16_to_f32(wb1.d);
        __m256i bs8_0 = _mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(sc0));
        __m256i bs8_1 = _mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(sc1));
        if constexpr (DEPTH == 4) {
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d_eff0), _mm256_cvtepi32_ps(_mm256_sub_epi32(sumi0, _mm256_slli_epi32(bs8_0, 5))), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d_eff1), _mm256_cvtepi32_ps(_mm256_sub_epi32(sumi1, _mm256_slli_epi32(bs8_1, 5))), acc1);
        } else {
            __m256 v0 = _mm256_fmadd_ps(_mm256_set1_ps(sc_mul), _mm256_cvtepi32_ps(sumi0),
                                        _mm256_mul_ps(_mm256_set1_ps(bias), _mm256_cvtepi32_ps(bs8_0)));
            __m256 v1 = _mm256_fmadd_ps(_mm256_set1_ps(sc_mul), _mm256_cvtepi32_ps(sumi1),
                                        _mm256_mul_ps(_mm256_set1_ps(bias), _mm256_cvtepi32_ps(bs8_1)));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d_eff0), v0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d_eff1), v1, acc1);
        }
    }
    out0 = hsum256_ps(acc0);
    out1 = hsum256_ps(acc1);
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
    dot2_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 0 * blk_stride, p1_0 ? (p1_0 + 0 * p_stride) : nullptr, p0_0 ? (p0_0 + 0 * p_stride) : nullptr,
        b0 + 1 * blk_stride, p1_0 ? (p1_0 + 1 * p_stride) : nullptr, p0_0 ? (p0_0 + 1 * p_stride) : nullptr,
        x, out4[0], out4[1], K);
    dot2_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 2 * blk_stride, p1_0 ? (p1_0 + 2 * p_stride) : nullptr, p0_0 ? (p0_0 + 2 * p_stride) : nullptr,
        b0 + 3 * blk_stride, p1_0 ? (p1_0 + 3 * p_stride) : nullptr, p0_0 ? (p0_0 + 3 * p_stride) : nullptr,
        x, out4[2], out4[3], K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                     const uint8_t* STRATA_RESTRICT p1,
                                                     const uint8_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 2), _MM_HINT_T0);
        _mm_prefetch((const char*)(w + b + 2) + 64, _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + (size_t)(b + 2) * 64), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + (size_t)(b + 2) * 64), _MM_HINT_T0);

        const BlockBaseQ6K& wb = w[b];
        const float wd = f16_to_f32(wb.d);
        const __m128i sc = _mm_loadu_si128((const __m128i*)wb.scales);
        const __m256i sc16 = _mm256_cvtepi8_epi16(sc);
        [[maybe_unused]] const uint8_t* p1_b = nullptr;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 3) p1_b = p1 + (size_t)b * 64;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();

        for (int ch = 0; ch < 8; ++ch) {
            const __m256i scv = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sc, bp_q6k_scale_shuf(ch)));
            const __m256i u   = unpack_bp6_at<DEPTH>(wb.hi2, p1_b, p0_b, (size_t)ch * 8, mask2);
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
            if constexpr (DEPTH == 4) {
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

template <typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q6_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q6_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q6_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}

#elif defined(STRATAMOE_USE_NEON) // Native Vectorized ARM64 NEON (MSB-Q6_K)

template <int DEPTH>
static inline void unpack_bp6_32_neon(const uint8_t* STRATA_RESTRICT hi2_b,
                                      const uint8_t* STRATA_RESTRICT p1_b,
                                      const uint8_t* STRATA_RESTRICT p0_b,
                                      size_t ch_off,
                                      int8x16_t& u_lo, int8x16_t& u_hi,
                                      int8x16_t sh_lo, int8x16_t sh_hi, uint8x16_t mask2) {
    uint8x16_t h_lo, h_hi;
    unpack_hi2_32_neon(hi2_b + ch_off, h_lo, h_hi, sh_lo, sh_hi, mask2);
    if constexpr (DEPTH == 4) {
        uint8x16_t m_lo, m_hi, l_lo, l_hi;
        unpack_hi2_32_neon(p1_b + ch_off, m_lo, m_hi, sh_lo, sh_hi, mask2);
        unpack_hi2_32_neon(p0_b + ch_off, l_lo, l_hi, sh_lo, sh_hi, mask2);
        u_lo = vreinterpretq_s8_u8(vorrq_u8(vorrq_u8(vshlq_n_u8(h_lo, 4), vshlq_n_u8(m_lo, 2)), l_lo));
        u_hi = vreinterpretq_s8_u8(vorrq_u8(vorrq_u8(vshlq_n_u8(h_hi, 4), vshlq_n_u8(m_hi, 2)), l_hi));
    } else if constexpr (DEPTH == 3) {
        (void)p0_b;
        uint8x16_t m_lo, m_hi;
        unpack_hi2_32_neon(p1_b + ch_off, m_lo, m_hi, sh_lo, sh_hi, mask2);
        u_lo = vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(h_lo, 2), m_lo));
        u_hi = vreinterpretq_s8_u8(vorrq_u8(vshlq_n_u8(h_hi, 2), m_hi));
    } else {
        (void)p1_b; (void)p0_b;
        u_lo = vreinterpretq_s8_u8(h_lo);
        u_hi = vreinterpretq_s8_u8(h_hi);
    }
}

static inline int32_t dot_q6k_bsums_neon(const int8_t* STRATA_RESTRICT scales, const int16_t* STRATA_RESTRICT bsums) {
    int8x16_t sc8 = vld1q_s8(scales);
    int16x8_t sc_lo = vmovl_s8(vget_low_s8(sc8));
    int16x8_t sc_hi = vmovl_s8(vget_high_s8(sc8));
    int16x8_t bs_lo = vld1q_s16(bsums + 0);
    int16x8_t bs_hi = vld1q_s16(bsums + 8);
    int32x4_t acc = vmull_s16(vget_low_s16(sc_lo), vget_low_s16(bs_lo));
    acc = vmlal_s16(acc, vget_high_s16(sc_lo), vget_high_s16(bs_lo));
    acc = vmlal_s16(acc, vget_low_s16(sc_hi),  vget_low_s16(bs_hi));
    acc = vmlal_s16(acc, vget_high_s16(sc_hi), vget_high_s16(bs_hi));
    return vaddvq_s32(acc);
}

template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const int8x16_t  sh_lo = bp_neon_shift_lo();
    const int8x16_t  sh_hi = bp_neon_shift_hi();
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 2);
        const BlockBaseQ6K& wb = w[b];
        const float d_eff = x[b].d * f16_to_f32(wb.d);
        [[maybe_unused]] const uint8_t* p1_b = nullptr;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 3) p1_b = p1 + (size_t)b * 64;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        const int32_t bs = dot_q6k_bsums_neon(wb.scales, x[b].bsums);
        int32x4_t sumi_v = vdupq_n_s32(0);
        for (int ch = 0; ch < 8; ++ch) {
            int8x16_t u_lo, u_hi;
            unpack_bp6_32_neon<DEPTH>(wb.hi2, p1_b, p0_b, (size_t)ch * 8,
                                      u_lo, u_hi, sh_lo, sh_hi, mask2);
            int8x16_t qx_lo = vld1q_s8(x[b].qs + ch * 32);
            int8x16_t qx_hi = vld1q_s8(x[b].qs + ch * 32 + 16);
            int32x4_t p_lo = dot_s8_16_acc_neon(vdupq_n_s32(0), u_lo, qx_lo);
            int32x4_t p_hi = dot_s8_16_acc_neon(vdupq_n_s32(0), u_hi, qx_hi);
            sumi_v = vmlaq_n_s32(sumi_v, p_lo, (int32_t)wb.scales[2 * ch + 0]);
            sumi_v = vmlaq_n_s32(sumi_v, p_hi, (int32_t)wb.scales[2 * ch + 1]);
        }
        const int32_t sumi = vaddvq_s32(sumi_v);
        if constexpr (DEPTH == 4) {
            acc += d_eff * (float)(sumi - (bs << 5));
        } else {
            acc += d_eff * (sc_mul * (float)sumi + bias * (float)bs);
        }
    }
    return acc;
}

template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w0,
                                               const uint8_t* STRATA_RESTRICT p1_0,
                                               const uint8_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ6K* STRATA_RESTRICT w1,
                                               const uint8_t* STRATA_RESTRICT p1_1,
                                               const uint8_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 8;
    const int8x16_t  sh_lo = bp_neon_shift_lo();
    const int8x16_t  sh_hi = bp_neon_shift_hi();
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w0 + b + 2);
        strata_neon_prefetch(w1 + b + 2);
        const BlockBaseQ6K& wb0 = w0[b];
        const BlockBaseQ6K& wb1 = w1[b];
        const float xd = x[b].d;
        const uint8_t* p1_b0 = nullptr; const uint8_t* p0_b0 = nullptr;
        const uint8_t* p1_b1 = nullptr; const uint8_t* p0_b1 = nullptr;
        if constexpr (DEPTH >= 3) { p1_b0 = p1_0 + (size_t)b * 64; p1_b1 = p1_1 + (size_t)b * 64; }
        if constexpr (DEPTH >= 4) { p0_b0 = p0_0 + (size_t)b * 64; p0_b1 = p0_1 + (size_t)b * 64; }

        const int32_t bs0 = dot_q6k_bsums_neon(wb0.scales, x[b].bsums);
        const int32_t bs1 = dot_q6k_bsums_neon(wb1.scales, x[b].bsums);
        int32x4_t sumi0 = vdupq_n_s32(0), sumi1 = vdupq_n_s32(0);
        for (int ch = 0; ch < 8; ++ch) {
            const int8x16_t qx_lo = vld1q_s8(x[b].qs + ch * 32);
            const int8x16_t qx_hi = vld1q_s8(x[b].qs + ch * 32 + 16);

            int8x16_t u0_lo, u0_hi;
            unpack_bp6_32_neon<DEPTH>(wb0.hi2, p1_b0, p0_b0, (size_t)ch * 8,
                                      u0_lo, u0_hi, sh_lo, sh_hi, mask2);
            int32x4_t p0_lo = dot_s8_16_acc_neon(vdupq_n_s32(0), u0_lo, qx_lo);
            int32x4_t p0_hi = dot_s8_16_acc_neon(vdupq_n_s32(0), u0_hi, qx_hi);
            sumi0 = vmlaq_n_s32(sumi0, p0_lo, (int32_t)wb0.scales[2 * ch + 0]);
            sumi0 = vmlaq_n_s32(sumi0, p0_hi, (int32_t)wb0.scales[2 * ch + 1]);

            int8x16_t u1_lo, u1_hi;
            unpack_bp6_32_neon<DEPTH>(wb1.hi2, p1_b1, p0_b1, (size_t)ch * 8,
                                      u1_lo, u1_hi, sh_lo, sh_hi, mask2);
            int32x4_t p1_lo = dot_s8_16_acc_neon(vdupq_n_s32(0), u1_lo, qx_lo);
            int32x4_t p1_hi = dot_s8_16_acc_neon(vdupq_n_s32(0), u1_hi, qx_hi);
            sumi1 = vmlaq_n_s32(sumi1, p1_lo, (int32_t)wb1.scales[2 * ch + 0]);
            sumi1 = vmlaq_n_s32(sumi1, p1_hi, (int32_t)wb1.scales[2 * ch + 1]);
        }
        const float d_eff0 = xd * f16_to_f32(wb0.d);
        const float d_eff1 = xd * f16_to_f32(wb1.d);
        const int32_t s0 = vaddvq_s32(sumi0), s1 = vaddvq_s32(sumi1);
        if constexpr (DEPTH == 4) {
            acc0 += d_eff0 * (float)(s0 - (bs0 << 5));
            acc1 += d_eff1 * (float)(s1 - (bs1 << 5));
        } else {
            acc0 += d_eff0 * (sc_mul * (float)s0 + bias * (float)bs0);
            acc1 += d_eff1 * (sc_mul * (float)s1 + bias * (float)bs1);
        }
    }
    out0 = acc0;
    out1 = acc1;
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
    dot2_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 0 * blk_stride, p1_0 ? (p1_0 + 0 * p_stride) : nullptr, p0_0 ? (p0_0 + 0 * p_stride) : nullptr,
        b0 + 1 * blk_stride, p1_0 ? (p1_0 + 1 * p_stride) : nullptr, p0_0 ? (p0_0 + 1 * p_stride) : nullptr,
        x, out4[0], out4[1], K);
    dot2_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(
        b0 + 2 * blk_stride, p1_0 ? (p1_0 + 2 * p_stride) : nullptr, p0_0 ? (p0_0 + 2 * p_stride) : nullptr,
        b0 + 3 * blk_stride, p1_0 ? (p1_0 + 3 * p_stride) : nullptr, p0_0 ? (p0_0 + 3 * p_stride) : nullptr,
        x, out4[2], out4[3], K);
}

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                     const uint8_t* STRATA_RESTRICT p1,
                                                     const uint8_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    const int8x16_t  sh_lo = bp_neon_shift_lo();
    const int8x16_t  sh_hi = bp_neon_shift_hi();
    const uint8x16_t mask2 = vdupq_n_u8(0x03);
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 2);
        const BlockBaseQ6K& wb = w[b];
        const float wd = f16_to_f32(wb.d);
        [[maybe_unused]] const uint8_t* p1_b = nullptr;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 3) p1_b = p1 + (size_t)b * 64;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;

        int32_t bs[4];
        for (int t = 0; t < 4; ++t) bs[t] = dot_q6k_bsums_neon(wb.scales, xs[t][b].bsums);

        int32x4_t sumi_v[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int ch = 0; ch < 8; ++ch) {
            int8x16_t u_lo, u_hi;
            unpack_bp6_32_neon<DEPTH>(wb.hi2, p1_b, p0_b, (size_t)ch * 8,
                                      u_lo, u_hi, sh_lo, sh_hi, mask2);
            const int32_t sc0 = (int32_t)wb.scales[2 * ch + 0];
            const int32_t sc1 = (int32_t)wb.scales[2 * ch + 1];
            for (int t = 0; t < 4; ++t) {
                int8x16_t qx_lo = vld1q_s8(xs[t][b].qs + ch * 32);
                int8x16_t qx_hi = vld1q_s8(xs[t][b].qs + ch * 32 + 16);
                int32x4_t p_lo = dot_s8_16_acc_neon(vdupq_n_s32(0), u_lo, qx_lo);
                int32x4_t p_hi = dot_s8_16_acc_neon(vdupq_n_s32(0), u_hi, qx_hi);
                sumi_v[t] = vmlaq_n_s32(sumi_v[t], p_lo, sc0);
                sumi_v[t] = vmlaq_n_s32(sumi_v[t], p_hi, sc1);
            }
        }
        for (int t = 0; t < 4; ++t) {
            const float d_eff = xs[t][b].d * wd;
            const int32_t sumi = vaddvq_s32(sumi_v[t]);
            if constexpr (DEPTH == 4) acc[t] += d_eff * (float)(sumi - (bs[t] << 5));
            else                      acc[t] += d_eff * (sc_mul * (float)sumi + bias * (float)bs[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}

template <typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q6_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q6_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q6_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}

#else // Portable Scalar (MSB-Q6_K)
template <int DEPTH, typename Q8KBlock>
static inline float dot1_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                const Q8KBlock* STRATA_RESTRICT x,
                                                int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;
    float acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ6K& wb = w[b];
        const float d_eff = x[b].d * f16_to_f32(wb.d);
        [[maybe_unused]] const uint8_t* p1_b = nullptr;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 3) p1_b = p1 + (size_t)b * 64;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;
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

template <int DEPTH, typename Q8KBlock>
static inline void dot2_bp_q6_K_q8_K_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w0,
                                               const uint8_t* STRATA_RESTRICT p1_0,
                                               const uint8_t* STRATA_RESTRICT p0_0,
                                               const BlockBaseQ6K* STRATA_RESTRICT w1,
                                               const uint8_t* STRATA_RESTRICT p1_1,
                                               const uint8_t* STRATA_RESTRICT p0_1,
                                               const Q8KBlock* STRATA_RESTRICT x,
                                               float& out0,
                                               float& out1,
                                               int K) {
    out0 = dot1_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(w0, p1_0, p0_0, x, K);
    out1 = dot1_bp_q6_K_q8_K_tmpl_avx2<DEPTH>(w1, p1_1, p0_1, x, K);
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

template <int DEPTH, typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_tmpl_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                     const uint8_t* STRATA_RESTRICT p1,
                                                     const uint8_t* STRATA_RESTRICT p0,
                                                     const Q8KBlock* const* STRATA_RESTRICT xs,
                                                     float* STRATA_RESTRICT out4,
                                                     int K) {
    (void)p1; (void)p0;
    const int nb = K >> 8;
    [[maybe_unused]] constexpr float sc_mul = (DEPTH == 4) ? 1.0f   : (DEPTH == 3) ? 4.0f   : 15.60f;
    [[maybe_unused]] constexpr float bias   = (DEPTH == 4) ? -32.0f : (DEPTH == 3) ? -30.5f : -24.35f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const BlockBaseQ6K& wb = w[b];
        const float wd = f16_to_f32(wb.d);
        [[maybe_unused]] const uint8_t* p1_b = nullptr;
        [[maybe_unused]] const uint8_t* p0_b = nullptr;
        if constexpr (DEPTH >= 3) p1_b = p1 + (size_t)b * 64;
        if constexpr (DEPTH >= 4) p0_b = p0 + (size_t)b * 64;
        int32_t sumi[4] = {0, 0, 0, 0}, bs[4] = {0, 0, 0, 0};
        for (int t = 0; t < 4; ++t) {
            for (int j = 0; j < 16; ++j) bs[t] += (int32_t)xs[t][b].bsums[j] * (int32_t)wb.scales[j];
        }
        for (int ch = 0; ch < 8; ++ch) {
            unpack_hi2_32_arr(wb.hi2 + ch * 8, u);
            if constexpr (DEPTH >= 3) add_hi2_32_arr(p1_b + ch * 8, u);
            if constexpr (DEPTH >= 4) add_hi2_32_arr(p0_b + ch * 8, u);
            int32_t sc0 = wb.scales[2 * ch + 0], sc1 = wb.scales[2 * ch + 1];
            for (int t = 0; t < 4; ++t) {
                const int8_t* qx = xs[t][b].qs + ch * 32;
                sumi[t] += sc0 * dot_u8_i8_16(u, qx) + sc1 * dot_u8_i8_16(u + 16, qx + 16);
            }
        }
        for (int t = 0; t < 4; ++t) {
            const float d_eff = xs[t][b].d * wd;
            if constexpr (DEPTH == 4) acc[t] += d_eff * (float)(sumi[t] - (bs[t] << 5));
            else                      acc[t] += d_eff * (sc_mul * (float)sumi[t] + bias * (float)bs[t]);
        }
    }
    for (int t = 0; t < 4; ++t) out4[t] = acc[t];
}

template <typename Q8KBlock>
static inline void dot_bp_q6_K_q8_K_batch4_avx2(const BlockBaseQ6K* STRATA_RESTRICT w,
                                                const uint8_t* STRATA_RESTRICT p1,
                                                const uint8_t* STRATA_RESTRICT p0,
                                                int depth,
                                                const Q8KBlock* const* STRATA_RESTRICT xs,
                                                float* STRATA_RESTRICT out4,
                                                int K) {
    if (depth == 4 && p1 && p0) { dot_bp_q6_K_q8_K_batch4_tmpl_avx2<4>(w, p1, p0, xs, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_q6_K_q8_K_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, out4, K); return; }
    dot_bp_q6_K_q8_K_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, out4, K);
}
#endif // Q6_K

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
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(DEPTH);
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + b + 16), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + b + 16), _MM_HINT_T0);
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        m_acc += wd * x_sums[b];
        __m256i idx = unpack_bp4_at<DEPTH>(w[b].hi2, p1, p0, (size_t)b, mask2, shuf_b, bit_m);
        __m256i wu  = _mm256_shuffle_epi8(lut, idx);
        __m256i qx  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * f16_to_f32(x[b].d)), _mm256_cvtepi32_ps(p32), acc);
    }
    if constexpr (DEPTH == 4) return hsum256_ps(acc) + bias * m_acc;
    else                      return sc * hsum256_ps(acc) + bias * m_acc;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_xd_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                                  const uint32_t* STRATA_RESTRICT p1,
                                                  const uint32_t* STRATA_RESTRICT p0,
                                                  const Q8Block* STRATA_RESTRICT x,
                                                  const float* STRATA_RESTRICT x_d,
                                                  const float* STRATA_RESTRICT x_sums,
                                                  int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(DEPTH);
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;

    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + b + 16), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + b + 16), _MM_HINT_T0);
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        m_acc += wd * x_sums[b];
        __m256i idx = unpack_bp4_at<DEPTH>(w[b].hi2, p1, p0, (size_t)b, mask2, shuf_b, bit_m);
        __m256i wu  = _mm256_shuffle_epi8(lut, idx);
        __m256i qx  = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * x_d[b]), _mm256_cvtepi32_ps(p32), acc);
    }
    if constexpr (DEPTH == 4) return hsum256_ps(acc) + bias * m_acc;
    else                      return sc * hsum256_ps(acc) + bias * m_acc;
}

template <int DEPTH, typename Q8Block>
static inline void dot2_bp_mxfp4_q8_xd_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w0,
                                                 const uint32_t* STRATA_RESTRICT p1_0,
                                                 const uint32_t* STRATA_RESTRICT p0_0,
                                                 const BlockBaseMXFP4* STRATA_RESTRICT w1,
                                                 const uint32_t* STRATA_RESTRICT p1_1,
                                                 const uint32_t* STRATA_RESTRICT p0_1,
                                                 const Q8Block* STRATA_RESTRICT x,
                                                 const float* STRATA_RESTRICT x_d,
                                                 const float* STRATA_RESTRICT x_sums,
                                                 float& out0,
                                                 float& out1,
                                                 int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(DEPTH);
    [[maybe_unused]] constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w0 + b + 8), _MM_HINT_T0);
        _mm_prefetch((const char*)(w1 + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) {
            _mm_prefetch((const char*)(p1_0 + b + 16), _MM_HINT_T0);
            _mm_prefetch((const char*)(p1_1 + b + 16), _MM_HINT_T0);
        }
        if constexpr (DEPTH >= 4) {
            _mm_prefetch((const char*)(p0_0 + b + 16), _MM_HINT_T0);
            _mm_prefetch((const char*)(p0_1 + b + 16), _MM_HINT_T0);
        }
        const float xd = x_d[b];
        const float xs = x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        const float wd0 = e8m0_to_fp32_half_bp(w0[b].e);
        m0 += wd0 * xs;
        __m256i wu0   = _mm256_shuffle_epi8(lut, unpack_bp4_at<DEPTH>(w0[b].hi2, p1_0, p0_0, (size_t)b, mask2, shuf_b, bit_m));
        __m256i p32_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, qx), ones16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(wd0 * xd), _mm256_cvtepi32_ps(p32_0), acc0);

        const float wd1 = e8m0_to_fp32_half_bp(w1[b].e);
        m1 += wd1 * xs;
        __m256i wu1   = _mm256_shuffle_epi8(lut, unpack_bp4_at<DEPTH>(w1[b].hi2, p1_1, p0_1, (size_t)b, mask2, shuf_b, bit_m));
        __m256i p32_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, qx), ones16);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(wd1 * xd), _mm256_cvtepi32_ps(p32_1), acc1);
    }
    if constexpr (DEPTH == 4) {
        out0 = hsum256_ps(acc0) + bias * m0;
        out1 = hsum256_ps(acc1) + bias * m1;
    } else {
        out0 = sc * hsum256_ps(acc0) + bias * m0;
        out1 = sc * hsum256_ps(acc1) + bias * m1;
    }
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
        const float xd = f16_to_f32(x[b].d);
        const float xs = x_sums[b];
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step_row = [&](const BlockBaseMXFP4& wb, const uint32_t* rp1, const uint32_t* rp0,
                            __m256& acc, float& ma) {
            const float wd = e8m0_to_fp32_half_bp(wb.e);
            ma += wd * xs;
            __m256i idx = unpack_bp4_at<DEPTH>(wb.hi2, rp1, rp0, (size_t)b, mask2, shuf_b, bit_m);
            __m256i wu  = _mm256_shuffle_epi8(lut, idx);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * xd), _mm256_cvtepi32_ps(p32), acc);
        };
        step_row(w0[b], q1_0, q0_0, acc0, m0);
        step_row(w1[b], q1_1, q0_1, acc1, m1);
        step_row(w2[b], q1_2, q0_2, acc2, m2);
        step_row(w3[b], q1_3, q0_3, acc3, m3);
    }
    hsum4_scale_store(acc0, acc1, acc2, acc3, sc, m0, m1, m2, m3, bias, out4);
}

template <int DEPTH, typename Q8Block>
static inline void dot_bp_mxfp4_q8_batch4_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                                    const uint32_t* STRATA_RESTRICT p1,
                                                    const uint32_t* STRATA_RESTRICT p0,
                                                    const Q8Block* const* STRATA_RESTRICT xs,
                                                    const float* const* STRATA_RESTRICT xsums,
                                                    float* STRATA_RESTRICT out4,
                                                    int K) {
    (void)p1; (void)p0;
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const __m256i lut    = mxfp4_lut_vec(DEPTH);
    constexpr float sc   = (DEPTH == 4) ? 1.0f   : 0.5f;
    constexpr float bias = (DEPTH == 4) ? -12.0f : (DEPTH == 3) ? -10.0f : -7.5f;

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        _mm_prefetch((const char*)(w + b + 8), _MM_HINT_T0);
        if constexpr (DEPTH >= 3) _mm_prefetch((const char*)(p1 + b + 16), _MM_HINT_T0);
        if constexpr (DEPTH >= 4) _mm_prefetch((const char*)(p0 + b + 16), _MM_HINT_T0);
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        const __m256i idx = unpack_bp4_at<DEPTH>(w[b].hi2, p1, p0, (size_t)b, mask2, shuf_b, bit_m);
        const __m256i wu  = _mm256_shuffle_epi8(lut, idx);
        auto step = [&](const Q8Block& xb, float xs_b, __m256& acc, float& m_acc) {
            m_acc += wd * xs_b;
            __m256i qx  = _mm256_loadu_si256((const __m256i*)xb.qs);
            __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, qx), ones16);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * f16_to_f32(xb.d)), _mm256_cvtepi32_ps(p32), acc);
        };
        step(xs[0][b], xsums[0][b], acc0, m0);
        step(xs[1][b], xsums[1][b], acc1, m1);
        step(xs[2][b], xsums[2][b], acc2, m2);
        step(xs[3][b], xsums[3][b], acc3, m3);
    }
    hsum4_scale_store(acc0, acc1, acc2, acc3, sc, m0, m1, m2, m3, bias, out4);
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
    if (depth == 4 && p1 && p0) { dot_bp_mxfp4_q8_batch4_tmpl_avx2<4>(w, p1, p0, xs, xsums, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_mxfp4_q8_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, xsums, out4, K); return; }
    dot_bp_mxfp4_q8_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, xsums, out4, K);
}

#elif defined(STRATAMOE_USE_NEON) // Native Vectorized ARM64 NEON (MSB-MXFP4, signed vqtbl1q_s8 LUT!)

static inline int8x16_t mxfp4_lut_s8_neon(int depth) {
    // Signed LUT maps [0..15] directly to exact signed MXFP4 values (scale=1.0 for d=4, 0.5 for d=2,3; bias=0!)
    static const int8_t k_lut4[16] = { 0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12 };
    static const int8_t k_lut3[16] = { 1, 5, 10, 20, -1, -5, -10, -20,  0, 0, 0, 0, 0, 0, 0, 0 };
    static const int8_t k_lut2[16] = { 3, 15, -3, -15,  0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0 };
    return vld1q_s8((depth == 4) ? k_lut4 : (depth == 3) ? k_lut3 : k_lut2);
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                               const uint32_t* STRATA_RESTRICT p1,
                                               const uint32_t* STRATA_RESTRICT p0,
                                               const Q8Block* STRATA_RESTRICT x,
                                               const float* STRATA_RESTRICT x_sums,
                                               int K) {
    (void)p1; (void)p0; (void)x_sums;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    const int8x16_t  lut     = mxfp4_lut_s8_neon(DEPTH);

    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 8);
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        int8x16_t idx_lo, idx_hi;
        unpack_bp4_32_neon<DEPTH>(w[b].hi2, p1, p0, (size_t)b, idx_lo, idx_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t w_lo  = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx_lo));
        int8x16_t w_hi  = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx_hi));
        int8x16_t qx_lo = vld1q_s8(x[b].qs);
        int8x16_t qx_hi = vld1q_s8(x[b].qs + 16);
        int32x4_t p32   = dot_s8_32_acc_neon(vdupq_n_s32(0), w_lo, w_hi, qx_lo, qx_hi);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(wd * f16_to_f32(x[b].d)));
    }
    if constexpr (DEPTH == 4) return vaddvq_f32(acc);
    else                      return 0.5f * vaddvq_f32(acc);
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_xd_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                                  const uint32_t* STRATA_RESTRICT p1,
                                                  const uint32_t* STRATA_RESTRICT p0,
                                                  const Q8Block* STRATA_RESTRICT x,
                                                  const float* STRATA_RESTRICT x_d,
                                                  const float* STRATA_RESTRICT x_sums,
                                                  int K) {
    (void)p1; (void)p0; (void)x_sums;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    const int8x16_t  lut     = mxfp4_lut_s8_neon(DEPTH);

    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 8);
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        int8x16_t idx_lo, idx_hi;
        unpack_bp4_32_neon<DEPTH>(w[b].hi2, p1, p0, (size_t)b, idx_lo, idx_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t w_lo  = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx_lo));
        int8x16_t w_hi  = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx_hi));
        int8x16_t qx_lo = vld1q_s8(x[b].qs);
        int8x16_t qx_hi = vld1q_s8(x[b].qs + 16);
        int32x4_t p32   = dot_s8_32_acc_neon(vdupq_n_s32(0), w_lo, w_hi, qx_lo, qx_hi);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(p32), vdupq_n_f32(wd * x_d[b]));
    }
    if constexpr (DEPTH == 4) return vaddvq_f32(acc);
    else                      return 0.5f * vaddvq_f32(acc);
}

template <int DEPTH, typename Q8Block>
static inline void dot2_bp_mxfp4_q8_xd_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w0,
                                                 const uint32_t* STRATA_RESTRICT p1_0,
                                                 const uint32_t* STRATA_RESTRICT p0_0,
                                                 const BlockBaseMXFP4* STRATA_RESTRICT w1,
                                                 const uint32_t* STRATA_RESTRICT p1_1,
                                                 const uint32_t* STRATA_RESTRICT p0_1,
                                                 const Q8Block* STRATA_RESTRICT x,
                                                 const float* STRATA_RESTRICT x_d,
                                                 const float* STRATA_RESTRICT x_sums,
                                                 float& out0,
                                                 float& out1,
                                                 int K) {
    (void)p1_0; (void)p0_0; (void)p1_1; (void)p0_1; (void)x_sums;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    const int8x16_t  lut     = mxfp4_lut_s8_neon(DEPTH);

    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w0 + b + 8);
        strata_neon_prefetch(w1 + b + 8);
        const float xd = x_d[b];
        const int8x16_t qx_lo = vld1q_s8(x[b].qs);
        const int8x16_t qx_hi = vld1q_s8(x[b].qs + 16);

        const float wd0 = e8m0_to_fp32_half_bp(w0[b].e);
        int8x16_t idx0_lo, idx0_hi;
        unpack_bp4_32_neon<DEPTH>(w0[b].hi2, p1_0, p0_0, (size_t)b, idx0_lo, idx0_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t w0_lo = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx0_lo));
        int8x16_t w0_hi = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx0_hi));
        int32x4_t p32_0 = dot_s8_32_acc_neon(vdupq_n_s32(0), w0_lo, w0_hi, qx_lo, qx_hi);
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(p32_0), vdupq_n_f32(wd0 * xd));

        const float wd1 = e8m0_to_fp32_half_bp(w1[b].e);
        int8x16_t idx1_lo, idx1_hi;
        unpack_bp4_32_neon<DEPTH>(w1[b].hi2, p1_1, p0_1, (size_t)b, idx1_lo, idx1_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t w1_lo = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx1_lo));
        int8x16_t w1_hi = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx1_hi));
        int32x4_t p32_1 = dot_s8_32_acc_neon(vdupq_n_s32(0), w1_lo, w1_hi, qx_lo, qx_hi);
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(p32_1), vdupq_n_f32(wd1 * xd));
    }
    if constexpr (DEPTH == 4) {
        out0 = vaddvq_f32(acc0);
        out1 = vaddvq_f32(acc1);
    } else {
        out0 = 0.5f * vaddvq_f32(acc0);
        out1 = 0.5f * vaddvq_f32(acc1);
    }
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

template <int DEPTH, typename Q8Block>
static inline void dot_bp_mxfp4_q8_batch4_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                                    const uint32_t* STRATA_RESTRICT p1,
                                                    const uint32_t* STRATA_RESTRICT p0,
                                                    const Q8Block* const* STRATA_RESTRICT xs,
                                                    const float* const* STRATA_RESTRICT xsums,
                                                    float* STRATA_RESTRICT out4,
                                                    int K) {
    (void)p1; (void)p0; (void)xsums;
    const int nb = K >> 5;
    const int8x16_t  sh_lo   = bp_neon_shift_lo();
    const int8x16_t  sh_hi   = bp_neon_shift_hi();
    const uint8x16_t mask2   = vdupq_n_u8(0x03);
    const uint8x16_t shuf_lo = bp_neon_shuf_lo();
    const uint8x16_t shuf_hi = bp_neon_shuf_hi();
    const uint8x16_t bitm    = bp_neon_bitm();
    const int8x16_t  lut     = mxfp4_lut_s8_neon(DEPTH);

    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    for (int b = 0; b < nb; ++b) {
        strata_neon_prefetch(w + b + 8);
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        int8x16_t idx_lo, idx_hi;
        unpack_bp4_32_neon<DEPTH>(w[b].hi2, p1, p0, (size_t)b, idx_lo, idx_hi,
                                  sh_lo, sh_hi, mask2, shuf_lo, shuf_hi, bitm);
        int8x16_t w_lo = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx_lo));
        int8x16_t w_hi = vqtbl1q_s8(lut, vreinterpretq_u8_s8(idx_hi));
        for (int t = 0; t < 4; ++t) {
            int8x16_t qx_lo = vld1q_s8(xs[t][b].qs);
            int8x16_t qx_hi = vld1q_s8(xs[t][b].qs + 16);
            int32x4_t p32   = dot_s8_32_acc_neon(vdupq_n_s32(0), w_lo, w_hi, qx_lo, qx_hi);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(p32), vdupq_n_f32(wd * f16_to_f32(xs[t][b].d)));
        }
    }
    for (int t = 0; t < 4; ++t) {
        if constexpr (DEPTH == 4) out4[t] = vaddvq_f32(acc[t]);
        else                      out4[t] = 0.5f * vaddvq_f32(acc[t]);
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
    if (depth == 4 && p1 && p0) { dot_bp_mxfp4_q8_batch4_tmpl_avx2<4>(w, p1, p0, xs, xsums, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_mxfp4_q8_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, xsums, out4, K); return; }
    dot_bp_mxfp4_q8_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, xsums, out4, K);
}

#else // Portable Scalar (MSB-MXFP4)
static inline const int8_t* mxfp4_lut_s8_table(int depth) {
    static constexpr int8_t k_lut4[16] = { 0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12 };
    static constexpr int8_t k_lut3[16] = { 1, 5, 10, 20, -1, -5, -10, -20,  0, 0, 0, 0, 0, 0, 0, 0 };
    static constexpr int8_t k_lut2[16] = { 3, 15, -3, -15,  0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0 };
    return (depth == 4) ? k_lut4 : (depth == 3) ? k_lut3 : k_lut2;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                               const uint32_t* STRATA_RESTRICT p1,
                                               const uint32_t* STRATA_RESTRICT p0,
                                               const Q8Block* STRATA_RESTRICT x,
                                               const float* STRATA_RESTRICT x_sums,
                                               int K) {
    (void)p1; (void)p0; (void)x_sums;
    const int nb = K >> 5;
    const int8_t* lut = mxfp4_lut_s8_table(DEPTH);
    float acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        int32_t sumi = 0;
        for (int k = 0; k < 32; ++k) sumi += (int32_t)lut[u[k] & 15u] * (int32_t)x[b].qs[k];
        acc += wd * f16_to_f32(x[b].d) * (float)sumi;
    }
    if constexpr (DEPTH == 4) return acc;
    else                      return 0.5f * acc;
}

template <int DEPTH, typename Q8Block>
static inline float dot1_bp_mxfp4_q8_xd_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                                  const uint32_t* STRATA_RESTRICT p1,
                                                  const uint32_t* STRATA_RESTRICT p0,
                                                  const Q8Block* STRATA_RESTRICT x,
                                                  const float* STRATA_RESTRICT x_d,
                                                  const float* STRATA_RESTRICT x_sums,
                                                  int K) {
    (void)p1; (void)p0; (void)x_sums;
    const int nb = K >> 5;
    const int8_t* lut = mxfp4_lut_s8_table(DEPTH);
    float acc = 0.0f;
    uint8_t u[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        int32_t sumi = 0;
        for (int k = 0; k < 32; ++k) sumi += (int32_t)lut[u[k] & 15u] * (int32_t)x[b].qs[k];
        acc += wd * x_d[b] * (float)sumi;
    }
    if constexpr (DEPTH == 4) return acc;
    else                      return 0.5f * acc;
}

template <int DEPTH, typename Q8Block>
static inline void dot2_bp_mxfp4_q8_xd_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w0,
                                                 const uint32_t* STRATA_RESTRICT p1_0,
                                                 const uint32_t* STRATA_RESTRICT p0_0,
                                                 const BlockBaseMXFP4* STRATA_RESTRICT w1,
                                                 const uint32_t* STRATA_RESTRICT p1_1,
                                                 const uint32_t* STRATA_RESTRICT p0_1,
                                                 const Q8Block* STRATA_RESTRICT x,
                                                 const float* STRATA_RESTRICT x_d,
                                                 const float* STRATA_RESTRICT x_sums,
                                                 float& out0,
                                                 float& out1,
                                                 int K) {
    out0 = dot1_bp_mxfp4_q8_xd_tmpl_avx2<DEPTH>(w0, p1_0, p0_0, x, x_d, x_sums, K);
    out1 = dot1_bp_mxfp4_q8_xd_tmpl_avx2<DEPTH>(w1, p1_1, p0_1, x, x_d, x_sums, K);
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

template <int DEPTH, typename Q8Block>
static inline void dot_bp_mxfp4_q8_batch4_tmpl_avx2(const BlockBaseMXFP4* STRATA_RESTRICT w,
                                                    const uint32_t* STRATA_RESTRICT p1,
                                                    const uint32_t* STRATA_RESTRICT p0,
                                                    const Q8Block* const* STRATA_RESTRICT xs,
                                                    const float* const* STRATA_RESTRICT xsums,
                                                    float* STRATA_RESTRICT out4,
                                                    int K) {
    (void)p1; (void)p0; (void)xsums;
    const int nb = K >> 5;
    const int8_t* lut = mxfp4_lut_s8_table(DEPTH);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t u[32];
    int8_t wv[32];
    for (int b = 0; b < nb; ++b) {
        const float wd = e8m0_to_fp32_half_bp(w[b].e);
        unpack_hi2_32_arr(w[b].hi2, u);
        if constexpr (DEPTH >= 3) add_bitplane_32_arr(p1[b], u);
        if constexpr (DEPTH >= 4) add_bitplane_32_arr(p0[b], u);
        for (int k = 0; k < 32; ++k) wv[k] = lut[u[k] & 15u];
        for (int t = 0; t < 4; ++t) {
            int32_t sumi = 0;
            for (int k = 0; k < 32; ++k) sumi += (int32_t)wv[k] * (int32_t)xs[t][b].qs[k];
            acc[t] += wd * f16_to_f32(xs[t][b].d) * (float)sumi;
        }
    }
    for (int t = 0; t < 4; ++t) {
        if constexpr (DEPTH == 4) out4[t] = acc[t];
        else                      out4[t] = 0.5f * acc[t];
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
    if (depth == 4 && p1 && p0) { dot_bp_mxfp4_q8_batch4_tmpl_avx2<4>(w, p1, p0, xs, xsums, out4, K); return; }
    if (depth >= 3 && p1)       { dot_bp_mxfp4_q8_batch4_tmpl_avx2<3>(w, p1, nullptr, xs, xsums, out4, K); return; }
    dot_bp_mxfp4_q8_batch4_tmpl_avx2<2>(w, nullptr, nullptr, xs, xsums, out4, K);
}
#endif // MXFP4

} // namespace stratamoe
