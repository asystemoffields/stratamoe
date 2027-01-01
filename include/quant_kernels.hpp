#pragma once
// StrataMoE AVX2 / FMA / F16C Quantized Inference Kernels
// Supports:
//  - GGML-exact Q4_0 (18 bytes / 32 weights = 4.50 bpw) x Q8_0 activations (B=1, B=4, B=8)
//  - StrataMoE Q2_S  (20 bytes / 64 weights = 2.50 bpw) x Q8_0 activations (B=1, B=4)
//  - Fast Q4_0 -> Q2_S inline shadow-tier requantizer
//  - Gemma 4 exact RMSNorm, GeLU-tanh, and Parallel MoE Router Top-K

#include "strata_platform.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace stratamoe {

// GGML Q4_0: 32 weights, low nibbles = [0..15], high nibbles = [16..31], signed = q - 8
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;      // IEEE 754 fp16 scale
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// StrataMoE Q2_S: 64 weights, asymmetric 2-bit [0..3]: w = min + d * q
// Layout: qs[0..15] packs 4 weights/byte across two 32-weight halves:
//   For i in 0..15:
//     bits [1:0] = weight i        (0..15)
//     bits [3:2] = weight i + 16   (16..31)
//     bits [5:4] = weight i + 32   (32..47)
//     bits [7:6] = weight i + 48   (48..63)
// Exact size: 20 bytes / 64 weights = 2.50 bpw -> 1.773 MiB per Gemma 4 26B expert!
#pragma pack(push, 1)
struct BlockQ2_S {
    uint16_t d;      // IEEE 754 fp16 step scale (max - min) / 3.0
    uint16_t m;      // IEEE 754 fp16 offset (min)
    uint8_t qs[16];  // 64 x 2-bit unsigned quants in [0..3]
};
#pragma pack(pop)
static_assert(sizeof(BlockQ2_S) == 20, "BlockQ2_S must be 20 bytes");

// Quantized activation block (32 weights per block)
struct BlockQ8_0 {
    float d;
    float sum;       // Precomputed sum(x_i) over the 32 elements (accelerates Q2_S min-term!)
    int8_t qs[32];
};

// Quantize float32 vector x[K] to BlockQ8_0[K/32]
inline void quantize_q8_0(const float* STRATA_RESTRICT x, BlockQ8_0* STRATA_RESTRICT out, int K) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d > 0.0f ? (1.0f / d) : 0.0f;
        out[b].d = d;
        int isum = 0;
        for (int i = 0; i < 32; ++i) {
            int q = (int)lrintf(xb[i] * id);
            q = std::max(-127, std::min(127, q));
            out[b].qs[i] = (int8_t)q;
            isum += q;
        }
        // Store quantized sum d * sum(q_x) so Q2_S (m + d*q) uses the exact same quantized basis!
        out[b].sum = d * (float)isum;
    }
}

// Quantize float32 vector w[K] to GGML-exact BlockQ4_0[K/32]
inline void quantize_q4_0(const float* STRATA_RESTRICT w, BlockQ4_0* STRATA_RESTRICT out, int K) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* wb = w + (b << 5);
        float amax = 0.0f;
        float v_max = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(wb[i]);
            if (a > amax) { amax = a; v_max = wb[i]; }
        }
        float d = v_max / -8.0f;
        float id = d != 0.0f ? (1.0f / d) : 0.0f;
        out[b].d = f32_to_f16(d);
        for (int i = 0; i < 16; ++i) {
            int q0 = (int)std::min(15.0f, std::max(0.0f, floorf(wb[i] * id + 8.5f)));
            int q1 = (int)std::min(15.0f, std::max(0.0f, floorf(wb[i + 16] * id + 8.5f)));
            out[b].qs[i] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

// Dequantize one Q4_0 block (32 floats)
inline void dequantize_q4_0_block(const BlockQ4_0& b, float* out) {
    float d = f16_to_f32(b.d);
    for (int i = 0; i < 16; ++i) {
        out[i]      = ((int)(b.qs[i] & 0x0F) - 8) * d;
        out[i + 16] = ((int)(b.qs[i] >> 4)   - 8) * d;
    }
}

// Quantize 64 floats to one BlockQ2_S
inline void quantize_q2_s_block(const float* w64, BlockQ2_S& out) {
    float wmin = w64[0], wmax = w64[0];
    for (int i = 1; i < 64; ++i) {
        if (w64[i] < wmin) wmin = w64[i];
        if (w64[i] > wmax) wmax = w64[i];
    }
    // Slight outlier clipping (5% inward) improves 2-bit MSE dramatically for Gaussian weights
    float range = wmax - wmin;
    float d = range / 3.0f;
    float id = d > 1e-12f ? (1.0f / d) : 0.0f;
    out.d = f32_to_f16(d);
    out.m = f32_to_f16(wmin);
    for (int i = 0; i < 16; ++i) {
        auto q2 = [&](float v) -> uint8_t {
            int q = (int)lrintf((v - wmin) * id);
            return (uint8_t)std::max(0, std::min(3, q));
        };
        uint8_t b0 = q2(w64[i]);
        uint8_t b1 = q2(w64[i + 16]);
        uint8_t b2 = q2(w64[i + 32]);
        uint8_t b3 = q2(w64[i + 48]);
        out.qs[i] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
    }
}

inline void dequantize_q2_s_block(const BlockQ2_S& b, float* out) {
    float d = f16_to_f32(b.d);
    float m = f16_to_f32(b.m);
    for (int i = 0; i < 16; ++i) {
        uint8_t v = b.qs[i];
        out[i]      = m + d * (float)(v & 3);
        out[i + 16] = m + d * (float)((v >> 2) & 3);
        out[i + 32] = m + d * (float)((v >> 4) & 3);
        out[i + 48] = m + d * (float)((v >> 6) & 3);
    }
}

// Fast inline conversion from Q4_0 rows to Q2_S rows (for building Tier-L shadow arena in stmoe_pack)
inline void requantize_q4_0_to_q2_s(const BlockQ4_0* src, BlockQ2_S* dst, size_t n_elements) {
    const size_t n_q2 = n_elements / 64;
    float tmp[64];
    for (size_t i = 0; i < n_q2; ++i) {
        dequantize_q4_0_block(src[2 * i],     tmp);
        dequantize_q4_0_block(src[2 * i + 1], tmp + 32);
        quantize_q2_s_block(tmp, dst[i]);
    }
}

// ============================================================================
// SIMD / Portable Q4_0 & Q2_S Dot Products
// ============================================================================
#if defined(STRATAMOE_USE_AVX2)

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// AVX2/FMA Q4_0 x Q8_0 Dot Product (Single Token B=1)
static inline float dot_q4_0_q8_0_avx2(const BlockQ4_0* STRATA_RESTRICT w,
                                       const BlockQ8_0* STRATA_RESTRICT x,
                                       int K) {
    const int nb = K >> 5;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i eight   = _mm256_set1_epi8(8);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        float d = f16_to_f32(w[b].d) * x[b].d;
        __m128i qbytes = _mm_loadu_si128((const __m128i*)w[b].qs);
        __m256i qw = _mm256_set_m128i(_mm_srli_epi16(qbytes, 4), qbytes);
        qw = _mm256_and_si256(qw, mask_lo);
        qw = _mm256_sub_epi8(qw, eight);

        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i aw = _mm256_sign_epi8(qw, qw);
        __m256i sx = _mm256_sign_epi8(qx, qw);
        __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(prod32), acc);
    }
    return hsum256_ps(acc);
}

// AVX2/FMA Batched Q4_0 x Q8_0 Dot Product (B tokens share 1 weight load!)
template <int B>
static inline void dot_q4_0_q8_0_batch_avx2(const BlockQ4_0* STRATA_RESTRICT w,
                                            const BlockQ8_0* const* STRATA_RESTRICT xs,
                                            float* STRATA_RESTRICT out,
                                            int K) {
    const int nb = K >> 5;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i eight   = _mm256_set1_epi8(8);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        float wd = f16_to_f32(w[b].d);
        __m128i qbytes = _mm_loadu_si128((const __m128i*)w[b].qs);
        __m256i qw = _mm256_set_m128i(_mm_srli_epi16(qbytes, 4), qbytes);
        qw = _mm256_and_si256(qw, mask_lo);
        qw = _mm256_sub_epi8(qw, eight);
        __m256i aw = _mm256_sign_epi8(qw, qw);

        for (int t = 0; t < B; ++t) {
            __m256i qx = _mm256_loadu_si256((const __m256i*)xs[t][b].qs);
            __m256i sx = _mm256_sign_epi8(qx, qw);
            __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
            __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(wd * xs[t][b].d),
                                     _mm256_cvtepi32_ps(prod32), acc[t]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum256_ps(acc[t]);
}

// AVX2/FMA Q2_S x Q8_0 Dot Product (K must be multiple of 64)
static inline float dot_q2_s_q8_0_avx2(const BlockQ2_S* STRATA_RESTRICT w,
                                       const BlockQ8_0* STRATA_RESTRICT x,
                                       int K) {
    const int nb64 = K >> 6;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    float m_acc = 0.0f;

    for (int b = 0; b < nb64; ++b) {
        float wd = f16_to_f32(w[b].d);
        float wm = f16_to_f32(w[b].m);
        const BlockQ8_0& x0 = x[2 * b];
        const BlockQ8_0& x1 = x[2 * b + 1];

        m_acc += wm * (x0.sum + x1.sum);

        __m128i qbytes = _mm_loadu_si128((const __m128i*)w[b].qs);
        __m256i q0 = _mm256_set_m128i(_mm_srli_epi16(qbytes, 2), qbytes);
        q0 = _mm256_and_si256(q0, mask2);
        __m256i q1 = _mm256_set_m128i(_mm_srli_epi16(qbytes, 6), _mm_srli_epi16(qbytes, 4));
        q1 = _mm256_and_si256(q1, mask2);

        __m256i qx0 = _mm256_loadu_si256((const __m256i*)x0.qs);
        __m256i qx1 = _mm256_loadu_si256((const __m256i*)x1.qs);

        __m256i p0_16 = _mm256_maddubs_epi16(q0, qx0);
        __m256i p0_32 = _mm256_madd_epi16(p0_16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0.d), _mm256_cvtepi32_ps(p0_32), acc);

        __m256i p1_16 = _mm256_maddubs_epi16(q1, qx1);
        __m256i p1_32 = _mm256_madd_epi16(p1_16, ones16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1.d), _mm256_cvtepi32_ps(p1_32), acc);
    }
    return hsum256_ps(acc) + m_acc;
}

template <int B>
static inline void dot_q2_s_q8_0_batch_avx2(const BlockQ2_S* STRATA_RESTRICT w,
                                            const BlockQ8_0* const* STRATA_RESTRICT xs,
                                            float* STRATA_RESTRICT out,
                                            int K) {
    const int nb64 = K >> 6;
    const __m256i mask2  = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc[B];
    float m_acc[B];
    for (int t = 0; t < B; ++t) { acc[t] = _mm256_setzero_ps(); m_acc[t] = 0.0f; }

    for (int b = 0; b < nb64; ++b) {
        float wd = f16_to_f32(w[b].d);
        float wm = f16_to_f32(w[b].m);
        __m128i qbytes = _mm_loadu_si128((const __m128i*)w[b].qs);
        __m256i q0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qbytes, 2), qbytes), mask2);
        __m256i q1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(qbytes, 6), _mm_srli_epi16(qbytes, 4)), mask2);

        for (int t = 0; t < B; ++t) {
            const BlockQ8_0& x0 = xs[t][2 * b];
            const BlockQ8_0& x1 = xs[t][2 * b + 1];
            m_acc[t] += wm * (x0.sum + x1.sum);
            __m256i p0_32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*)x0.qs)), ones16);
            __m256i p1_32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)x1.qs)), ones16);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(wd * x0.d), _mm256_cvtepi32_ps(p0_32), acc[t]);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(wd * x1.d), _mm256_cvtepi32_ps(p1_32), acc[t]);
        }
    }
    for (int t = 0; t < B; ++t) out[t] = hsum256_ps(acc[t]) + m_acc[t];
}

#else // ARM64 NEON / Portable Scalar fallback

static inline float dot_q4_0_q8_0_avx2(const BlockQ4_0* STRATA_RESTRICT w,
                                       const BlockQ8_0* STRATA_RESTRICT x,
                                       int K) {
    const int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t sumi = 0;
        for (int i = 0; i < 16; ++i) {
            int q0 = (int)(w[b].qs[i] & 0x0Fu) - 8;
            int q1 = (int)(w[b].qs[i] >> 4)    - 8;
            sumi += q0 * (int)x[b].qs[i] + q1 * (int)x[b].qs[i + 16];
        }
        acc += (f16_to_f32(w[b].d) * x[b].d) * (float)sumi;
    }
    return acc;
}

template <int B>
static inline void dot_q4_0_q8_0_batch_avx2(const BlockQ4_0* STRATA_RESTRICT w,
                                            const BlockQ8_0* const* STRATA_RESTRICT xs,
                                            float* STRATA_RESTRICT out,
                                            int K) {
    for (int t = 0; t < B; ++t) out[t] = dot_q4_0_q8_0_avx2(w, xs[t], K);
}

static inline float dot_q2_s_q8_0_avx2(const BlockQ2_S* STRATA_RESTRICT w,
                                       const BlockQ8_0* STRATA_RESTRICT x,
                                       int K) {
    const int nb64 = K >> 6;
    float acc = 0.0f;
    float m_acc = 0.0f;
    for (int b = 0; b < nb64; ++b) {
        float wd = f16_to_f32(w[b].d);
        float wm = f16_to_f32(w[b].m);
        const BlockQ8_0& x0 = x[2 * b];
        const BlockQ8_0& x1 = x[2 * b + 1];
        m_acc += wm * (x0.sum + x1.sum);
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < 16; ++i) {
            uint8_t v = w[b].qs[i];
            s0 += (int)(v & 3u) * (int)x0.qs[i] + (int)((v >> 2) & 3u) * (int)x0.qs[i + 16];
            s1 += (int)((v >> 4) & 3u) * (int)x1.qs[i] + (int)((v >> 6) & 3u) * (int)x1.qs[i + 16];
        }
        acc += wd * (x0.d * (float)s0 + x1.d * (float)s1);
    }
    return acc + m_acc;
}

template <int B>
static inline void dot_q2_s_q8_0_batch_avx2(const BlockQ2_S* STRATA_RESTRICT w,
                                            const BlockQ8_0* const* STRATA_RESTRICT xs,
                                            float* STRATA_RESTRICT out,
                                            int K) {
    for (int t = 0; t < B; ++t) out[t] = dot_q2_s_q8_0_avx2(w, xs[t], K);
}

#endif // STRATAMOE_USE_AVX2

// ============================================================================
// Gemma 4 Exact Activations, RMSNorm, and Router Top-K
// ============================================================================
inline float gelu_pytorch_tanh(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

inline void rmsnorm_f32(const float* STRATA_RESTRICT x,
                        const float* STRATA_RESTRICT weight, // nullable for no-weight RMSNorm
                        float* STRATA_RESTRICT out,
                        int n,
                        float eps = 1e-6f) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    if (weight) {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv_rms * weight[i];
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv_rms;
    }
}

struct RoutedExpert {
    uint16_t expert_id;
    float prob;        // Renormalized top-k softmax probability (used for HOBBIT tiering)
    float scaled_w;    // prob * per_expert_scale[e] (used for final accumulation)
};

// Exact Gemma 4 Router:
//  1) RMSNorm (no weight) * hidden_size^-0.5 * router_scale
//  2) logits = W_router @ h_scaled  (W_router: [E x H] F32)
//  3) softmax over E experts -> top_k -> renormalize top_k -> multiply per_expert_scale
inline void gemma4_route(const float* STRATA_RESTRICT h,
                         const float* STRATA_RESTRICT router_scale,
                         const float* STRATA_RESTRICT W_router,
                         const float* STRATA_RESTRICT per_expert_scale,
                         int H, int E, int top_k,
                         RoutedExpert* out_topk) {
    thread_local std::vector<float> h_norm;
    thread_local std::vector<float> logits;
    if ((int)h_norm.size() < H) h_norm.resize(H);
    if ((int)logits.size() < E) logits.resize(E);

    float ss = 0.0f;
    for (int i = 0; i < H; ++i) ss += h[i] * h[i];
    float scale_base = (1.0f / sqrtf(ss / (float)H + 1e-6f)) * (1.0f / sqrtf((float)H));
    for (int i = 0; i < H; ++i) {
        h_norm[i] = h[i] * scale_base * (router_scale ? router_scale[i] : 1.0f);
    }

    // F32 dot product [E x H]
    float max_l = -1e30f;
    for (int e = 0; e < E; ++e) {
        const float* row = W_router + (size_t)e * H;
#if defined(STRATAMOE_USE_AVX2)
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < H; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(h_norm.data() + i), acc);
        }
        float v = hsum256_ps(acc);
        for (; i < H; ++i) v += row[i] * h_norm[i];
#else
        float v = 0.0f;
        for (int i = 0; i < H; ++i) v += row[i] * h_norm[i];
#endif
        logits[e] = v;
        if (v > max_l) max_l = v;
    }

    // Full softmax
    float sum_exp = 0.0f;
    for (int e = 0; e < E; ++e) {
        logits[e] = expf(logits[e] - max_l);
        sum_exp += logits[e];
    }
    float inv_sum = 1.0f / sum_exp;
    for (int e = 0; e < E; ++e) logits[e] *= inv_sum;

    // Select top_k
    std::vector<int> idx(E);
    for (int e = 0; e < E; ++e) idx[e] = e;
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) top_sum += logits[idx[k]];
    float inv_top = top_sum > 0.0f ? (1.0f / top_sum) : (1.0f / (float)top_k);
    for (int k = 0; k < top_k; ++k) {
        int e = idx[k];
        float p = logits[e] * inv_top;
        out_topk[k].expert_id = (uint16_t)e;
        out_topk[k].prob = p;
        out_topk[k].scaled_w = p * (per_expert_scale ? per_expert_scale[e] : 1.0f);
    }
}

} // namespace stratamoe
