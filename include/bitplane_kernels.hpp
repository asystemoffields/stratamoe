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
#include <immintrin.h>

namespace stratamoe {

struct __attribute__((packed)) BlockBase2 {
    uint16_t d;      // Exact FP16 scale from BlockQ4_0
    uint8_t  hi2[8]; // hi2[i] packs 4 weights: [1:0]=w[i], [3:2]=w[i+8], [5:4]=w[i+16], [7:6]=w[i+24]
};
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
inline void q4_0_to_bitplane_v2(const BlockQ4_0* __restrict__ src,
                                BlockBase2* __restrict__ base_out,
                                uint32_t* __restrict__ p1_out,
                                uint32_t* __restrict__ p0_out,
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

// Fast AVX2 unpackers
static inline __m256i unpack_hi2_32(const uint8_t* __restrict__ hi2, __m256i mask2) {
    __m128i raw  = _mm_loadl_epi64((const __m128i*)hi2);
    __m128i lo16 = _mm_unpacklo_epi64(raw, _mm_srli_epi16(raw, 2));
    __m128i hi16 = _mm_unpacklo_epi64(_mm_srli_epi16(raw, 4), _mm_srli_epi16(raw, 6));
    return _mm256_and_si256(_mm256_set_m128i(hi16, lo16), mask2);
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
static inline void dot4_bp2_q8_avx2(const BlockBase2* __restrict__ b0,
                                    size_t blk_stride,
                                    const Q8Block* __restrict__ x,
                                    const float* __restrict__ x_sums,
                                    float* __restrict__ out4,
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
        float xds  = BP2_SCALE * _cvtsh_ss(x[b].d);
        float bias = BP2_BIAS  * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, __m256& acc, float& m_acc) {
            float wd = _cvtsh_ss(wb.d);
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
static inline void dot4_bp3_q8_avx2(const BlockBase2* __restrict__ b0,
                                    const uint32_t* __restrict__ p1_0,
                                    size_t blk_stride,
                                    const Q8Block* __restrict__ x,
                                    const float* __restrict__ x_sums,
                                    float* __restrict__ out4,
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
        float xds  = BP3_SCALE * _cvtsh_ss(x[b].d);
        float bias = BP3_BIAS  * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, uint32_t p1m, __m256& acc, float& m_acc) {
            float wd = _cvtsh_ss(wb.d);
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
static inline void dot4_bp4_q8_avx2(const BlockBase2* __restrict__ b0,
                                    const uint32_t* __restrict__ p1_0,
                                    const uint32_t* __restrict__ p0_0,
                                    size_t blk_stride,
                                    const Q8Block* __restrict__ x,
                                    const float* __restrict__ x_sums,
                                    float* __restrict__ out4,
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
        float xd   = _cvtsh_ss(x[b].d);
        float bias = BP4_BIAS * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        auto step = [&](const BlockBase2& wb, uint32_t p1m, uint32_t p0m, __m256& acc, float& m_acc) {
            float wd = _cvtsh_ss(wb.d);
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

// Single-row tail helpers (for rows % 4 != 0)
template <typename Q8Block>
static inline float dot1_bp_q8_avx2(const BlockBase2* __restrict__ w,
                                    const uint32_t* __restrict__ p1,
                                    const uint32_t* __restrict__ p0,
                                    int depth,
                                    const Q8Block* __restrict__ x,
                                    const float* __restrict__ x_sums,
                                    int K) {
    const int nb = K >> 5;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i shuf_b = bp_shuf_vec();
    const __m256i bit_m  = bp_bitmask_vec();
    const float sc   = (depth == 4) ? 1.0f     : (depth == 3) ? BP3_SCALE : BP2_SCALE;
    const float bias = (depth == 4) ? BP4_BIAS : (depth == 3) ? BP3_BIAS  : BP2_BIAS;
    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float wd = _cvtsh_ss(w[b].d);
        m_acc += wd * bias * x_sums[b];
        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i u = unpack_hi2_32(w[b].hi2, mask2);
        if (depth >= 3) {
            u = _mm256_or_si256(_mm256_add_epi8(u, u), unpack_bitplane_32(p1[b], shuf_b, bit_m, ones8));
        }
        if (depth >= 4) {
            u = _mm256_or_si256(_mm256_add_epi8(u, u), unpack_bitplane_32(p0[b], shuf_b, bit_m, ones8));
        }
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, qx), ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * sc * _cvtsh_ss(x[b].d)), _mm256_cvtepi32_ps(p32), acc);
    }
    return hsum256_ps(acc) + m_acc;
}

// ============================================================================
// Batched B=4 AVX2 GEMM Kernels (b = 2, 3, 4) — Amortizes Weight Unpack 4x!
// Crucial for MTP Speculative Verification (M=2..6) and Prefill!
// ============================================================================
template <typename Q8Block>
static inline void dot_bp_q8_batch4_avx2(const BlockBase2* __restrict__ w,
                                         const uint32_t* __restrict__ p1,
                                         const uint32_t* __restrict__ p0,
                                         int depth,
                                         const Q8Block* const* __restrict__ xs,
                                         const float* const* __restrict__ xsums,
                                         float* __restrict__ out4,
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
        float wd   = _cvtsh_ss(w[b].d);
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
            acc = _mm256_fmadd_ps(_mm256_set1_ps(wds * _cvtsh_ss(xb.d)), _mm256_cvtepi32_ps(p32), acc);
        };
        step(xs[0][b], xsums[0][b], acc0, m0);
        step(xs[1][b], xsums[1][b], acc1, m1);
        step(xs[2][b], xsums[2][b], acc2, m2);
        step(xs[3][b], xsums[3][b], acc3, m3);
    }
    hsum4_store(acc0, acc1, acc2, acc3, m0, m1, m2, m3, out4);
}

} // namespace stratamoe
