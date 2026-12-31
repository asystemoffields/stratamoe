// StrataMoE Hardware Physics Characterization Suite
// Measures real NVMe O_DIRECT + io_uring throughput/latency, GGUF vs contiguous layout,
// DRAM bandwidth, AVX2 Q4_0 GEMV/GEMM speed on exact Gemma 4 26B A4B dimensions,
// and simultaneous DMA + AVX2 compute bus contention.
//
// Build: g++ -O3 -march=native -mavx2 -mfma -mf16c -pthread -std=c++20 bench_hw.cpp -o bench_hw

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <linux/io_uring.h>
#include <numeric>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ============================================================================
// Minimal zero-dependency Linux io_uring wrapper (kernel 7.0 native syscalls)
// ============================================================================
struct MiniUring {
    int ring_fd = -1;
    void* sq_ptr = nullptr;
    size_t sq_map_sz = 0;
    void* cq_ptr = nullptr;
    size_t cq_map_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    bool init(uint32_t entries = 128) {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        ring_fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (ring_fd < 0) {
            perror("io_uring_setup");
            return false;
        }
        sq_map_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_map_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_map_sz > sq_map_sz) sq_map_sz = cq_map_sz;
            cq_map_sz = sq_map_sz;
        }
        sq_ptr = mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                      ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { perror("mmap sq"); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                          ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { perror("mmap cq"); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe*)mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                          MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) { perror("mmap sqes"); return false; }

        sq_head = (uint32_t*)((char*)sq_ptr + p.sq_off.head);
        sq_tail = (uint32_t*)((char*)sq_ptr + p.sq_off.tail);
        sq_mask = (uint32_t*)((char*)sq_ptr + p.sq_off.ring_mask);
        sq_array = (uint32_t*)((char*)sq_ptr + p.sq_off.array);

        cq_head = (uint32_t*)((char*)cq_ptr + p.cq_off.head);
        cq_tail = (uint32_t*)((char*)cq_ptr + p.cq_off.tail);
        cq_mask = (uint32_t*)((char*)cq_ptr + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe*)((char*)cq_ptr + p.cq_off.cqes);
        return true;
    }

    ~MiniUring() {
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ptr && cq_ptr != sq_ptr && cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_map_sz);
        if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_map_sz);
        if (ring_fd >= 0) close(ring_fd);
    }

    void prep_read(int fd, void* buf, uint32_t len, uint64_t offset, uint64_t user_data) {
        uint32_t tail = *sq_tail;
        uint32_t idx = tail & (*sq_mask);
        struct io_uring_sqe* sqe = &sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = fd;
        sqe->off = offset;
        sqe->addr = (uint64_t)(uintptr_t)buf;
        sqe->len = len;
        sqe->user_data = user_data;
        sq_array[idx] = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
    }

    int submit_and_wait(uint32_t to_submit, uint32_t min_complete) {
        return (int)syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete,
                            IORING_ENTER_GETEVENTS, nullptr, 0);
    }

    int reap_all(std::vector<std::pair<uint64_t, int32_t>>& out) {
        uint32_t head = *cq_head;
        uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        int count = 0;
        while (head != tail) {
            struct io_uring_cqe* cqe = &cqes[head & (*cq_mask)];
            out.emplace_back(cqe->user_data, cqe->res);
            head++;
            count++;
        }
        if (count > 0) {
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        }
        return count;
    }
};

// ============================================================================
// Memory info reader (/proc/meminfo)
// ============================================================================
struct MemSnap {
    long mem_avail_kb = 0;
    long cached_kb = 0;
    long swap_used_kb = 0;
};

static MemSnap read_meminfo() {
    MemSnap m;
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return m;
    char key[64];
    long val = 0;
    long swap_tot = 0, swap_free = 0;
    while (fscanf(f, "%63s %ld kB\n", key, &val) == 2) {
        if (strcmp(key, "MemAvailable:") == 0) m.mem_avail_kb = val;
        else if (strcmp(key, "Cached:") == 0) m.cached_kb = val;
        else if (strcmp(key, "SwapTotal:") == 0) swap_tot = val;
        else if (strcmp(key, "SwapFree:") == 0) swap_free = val;
    }
    fclose(f);
    m.swap_used_kb = swap_tot - swap_free;
    return m;
}

// ============================================================================
// Exact Q4_0 GGML block format & AVX2/FMA GEMV + Batched GEMM kernels
// Block: 32 weights -> fp16 scale (2 bytes) + 16 packed bytes = 18 bytes
// ============================================================================
struct __attribute__((packed)) BlockQ4_0 {
    uint16_t d;      // IEEE 754 float16 scale
    uint8_t qs[16];  // 32 4-bit unsigned quants (subtract 8)
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// Fast AVX2/FMA Q4_0 dot product for one row (K must be multiple of 32)
// Note: GGML Q4_0 layout packs low nibbles = weights 0..15, high nibbles = weights 16..31
static inline float dot_q4_0_avx2(const BlockQ4_0* __restrict__ w,
                                  const float* __restrict__ x,
                                  int K) {
    const int nb = K >> 5;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i eight   = _mm256_set1_epi8(8);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        // Convert fp16 scale to float using F16C
        float scale = _cvtsh_ss(w[b].d);
        __m256 vscale = _mm256_set1_ps(scale);

        // Load 16 bytes -> 32 nibbles
        __m128i qbytes = _mm_loadu_si128((const __m128i*)w[b].qs);
        // Low nibbles (0..15) in lower 128 bits, high nibbles (16..31) in upper 128 bits
        __m128i q_lo = _mm_and_si128(qbytes, _mm_set1_epi8(0x0F));
        __m128i q_hi = _mm_and_si128(_mm_srli_epi16(qbytes, 4), _mm_set1_epi8(0x0F));
        __m128i s_lo = _mm_sub_epi8(q_lo, _mm_set1_epi8(8));
        __m128i s_hi = _mm_sub_epi8(q_hi, _mm_set1_epi8(8));

        const float* xb = x + (b << 5);
        // 0..7
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s_lo));
        // 8..15
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s_lo, 8)));
        // 16..23
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s_hi));
        // 24..31
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s_hi, 8)));

        __m256 p0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + 0));
        p0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), p0);
        __m256 p1 = _mm256_mul_ps(f2, _mm256_loadu_ps(xb + 16));
        p1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), p1);

        acc0 = _mm256_fmadd_ps(vscale, p0, acc0);
        acc1 = _mm256_fmadd_ps(vscale, p1, acc1);
    }
    __m256 sum = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    (void)mask_lo; (void)eight;
    return _mm_cvtss_f32(s);
}

// Integer-quantized activation Q4_0 x Q8_0 AVX2 dot product (ggml style — much faster!)
// Quantizing input vector x to Q8_0 ONCE per layer makes every expert matmul integer maddubs!
struct BlockQ8_0 {
    float d;
    int8_t qs[32];
};

static void quantize_q8_0(const float* x, BlockQ8_0* out, int K) {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d ? (1.0f / d) : 0.0f;
        out[b].d = d;
        for (int i = 0; i < 32; ++i) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            out[b].qs[i] = (int8_t)v;
        }
    }
}

static inline float dot_q4_0_q8_0_avx2(const BlockQ4_0* __restrict__ w,
                                       const BlockQ8_0* __restrict__ x,
                                       int K) {
    const int nb = K >> 5;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i eight   = _mm256_set1_epi8(8);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        float d = _cvtsh_ss(w[b].d) * x[b].d;
        __m128i qbytes = _mm_loadu_si128((const __m128i*)w[b].qs);
        // Expand 16 bytes -> 32 signed bytes in one __m256i
        __m256i qw = _mm256_set_m128i(_mm_srli_epi16(qbytes, 4), qbytes);
        qw = _mm256_and_si256(qw, mask_lo);
        qw = _mm256_sub_epi8(qw, eight);

        __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);

        // Signed 8-bit x Signed 8-bit dot using sign trick for maddubs (u8 * i8 -> i16)
        __m256i aw = _mm256_sign_epi8(qw, qw);   // |qw| (fits in u8: 0..8)
        __m256i sx = _mm256_sign_epi8(qx, qw);   // sign(qw) * qx
        __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        __m256 f32 = _mm256_cvtepi32_ps(prod32);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), f32, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Batched Q4_0 x Q8_0 GEMM for B tokens (shares weight load across B tokens — speculative verify!)
template <int B>
static inline void dot_q4_0_q8_0_batch_avx2(const BlockQ4_0* __restrict__ w,
                                            const BlockQ8_0* const* __restrict__ xs,
                                            float* __restrict__ out,
                                            int K) {
    const int nb = K >> 5;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i eight   = _mm256_set1_epi8(8);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 acc[B];
    for (int t = 0; t < B; ++t) acc[t] = _mm256_setzero_ps();

    for (int b = 0; b < nb; ++b) {
        float wd = _cvtsh_ss(w[b].d);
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
    for (int t = 0; t < B; ++t) {
        __m128 lo = _mm256_castps256_ps128(acc[t]);
        __m128 hi = _mm256_extractf128_ps(acc[t], 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        out[t] = _mm_cvtss_f32(s);
    }
}

// ============================================================================
// Benchmark 1: DRAM STREAM Read Bandwidth
// ============================================================================
static void bench_dram_bw() {
    printf("\n=== 1. DRAM STREAM READ BANDWIDTH (64 MiB buffer, >4x L3) ===\n");
    const size_t N_BYTES = 64ULL * 1024 * 1024;
    void* raw = nullptr;
    if (posix_memalign(&raw, 4096, N_BYTES) != 0) return;
    uint8_t* buf = (uint8_t*)raw;
    memset(buf, 0x5A, N_BYTES);

    for (int nthreads : {1, 2, 4, 6, 12}) {
        const int iters = 32;
        std::atomic<uint64_t> sink{0};
        auto t0 = Clock::now();
        std::vector<std::thread> ths;
        size_t chunk = (N_BYTES / nthreads) & ~63ULL;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&, t]() {
                const __m256i* ptr = (const __m256i*)(buf + t * chunk);
                size_t nvec = chunk / 32;
                __m256i acc = _mm256_setzero_si256();
                for (int it = 0; it < iters; ++it) {
                    for (size_t i = 0; i < nvec; i += 4) {
                        acc = _mm256_xor_si256(acc, _mm256_load_si256(ptr + i));
                        acc = _mm256_xor_si256(acc, _mm256_load_si256(ptr + i + 1));
                        acc = _mm256_xor_si256(acc, _mm256_load_si256(ptr + i + 2));
                        acc = _mm256_xor_si256(acc, _mm256_load_si256(ptr + i + 3));
                    }
                }
                sink.fetch_add((uint64_t)_mm256_extract_epi64(acc, 0), std::memory_order_relaxed);
            });
        }
        for (auto& th : ths) th.join();
        double dt = elapsed_sec(t0);
        double gb = (double)(chunk * nthreads * (size_t)iters) / 1e9;
        printf("  threads=%2d: %6.2f GB/s  (%.3f s for %.2f GB)\n", nthreads, gb / dt, dt, gb);
    }
    free(raw);
}

// ============================================================================
// Benchmark 2: Exact Gemma 4 26B A4B Expert AVX2 Q4_0 GEMV & Batched GEMM
// Expert dimensions: gate_up [1408 x 2816] + down [2816 x 704] = 5,947,392 params = 3.190 MiB
// ============================================================================
static void bench_expert_compute() {
    printf("\n=== 2. AVX2/FMA GEMMA 4 26B EXPERT COMPUTE (Q4_0 x Q8_0) ===\n");
    const int H = 2816;
    const int M = 704;
    const int GU_ROWS = 2 * M; // 1408
    const int GU_BLOCKS = H / 32;
    const int DN_BLOCKS = M / 32;

    // Allocate 16 distinct experts (51 MiB > 16 MiB L3!) so weights stream from real DRAM
    const int N_EXPS = 16;
    std::vector<BlockQ4_0> w_gu((size_t)N_EXPS * GU_ROWS * GU_BLOCKS);
    std::vector<BlockQ4_0> w_dn((size_t)N_EXPS * H * DN_BLOCKS);
    std::mt19937 rng(42);
    for (auto& b : w_gu) { b.d = 0x3800; for (int i=0;i<16;++i) b.qs[i] = (uint8_t)rng(); }
    for (auto& b : w_dn) { b.d = 0x3800; for (int i=0;i<16;++i) b.qs[i] = (uint8_t)rng(); }

    const int MAX_B = 8;
    std::vector<std::vector<float>> x_f(MAX_B, std::vector<float>(H, 0.1f));
    std::vector<std::vector<BlockQ8_0>> x_q(MAX_B, std::vector<BlockQ8_0>(H / 32));
    std::vector<std::vector<float>> mid_f(MAX_B, std::vector<float>(M, 0.0f));
    std::vector<std::vector<BlockQ8_0>> mid_q(MAX_B, std::vector<BlockQ8_0>(M / 32));
    std::vector<std::vector<float>> out_f(MAX_B, std::vector<float>(H, 0.0f));
    for (int b = 0; b < MAX_B; ++b) {
        quantize_q8_0(x_f[b].data(), x_q[b].data(), H);
        quantize_q8_0(mid_f[b].data(), mid_q[b].data(), M);
    }

    auto run_one_expert_b1 = [&](int e, int nthreads) {
        const BlockQ4_0* gu = w_gu.data() + (size_t)e * GU_ROWS * GU_BLOCKS;
        const BlockQ4_0* dn = w_dn.data() + (size_t)e * H * DN_BLOCKS;
        // Gate+Up
        std::vector<float> gu_out(GU_ROWS);
        auto worker1 = [&](int tid) {
            int r0 = (GU_ROWS * tid) / nthreads;
            int r1 = (GU_ROWS * (tid + 1)) / nthreads;
            for (int r = r0; r < r1; ++r) {
                gu_out[r] = dot_q4_0_q8_0_avx2(gu + (size_t)r * GU_BLOCKS, x_q[0].data(), H);
            }
        };
        if (nthreads == 1) worker1(0);
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker1, t);
            for (auto& th : ts) th.join();
        }
        for (int i = 0; i < M; ++i) mid_f[0][i] = gu_out[i] * gu_out[M + i];
        quantize_q8_0(mid_f[0].data(), mid_q[0].data(), M);

        auto worker2 = [&](int tid) {
            int r0 = (H * tid) / nthreads;
            int r1 = (H * (tid + 1)) / nthreads;
            for (int r = r0; r < r1; ++r) {
                out_f[0][r] = dot_q4_0_q8_0_avx2(dn + (size_t)r * DN_BLOCKS, mid_q[0].data(), M);
            }
        };
        if (nthreads == 1) worker2(0);
        else {
            std::vector<std::thread> ts;
            for (int t = 0; t < nthreads; ++t) ts.emplace_back(worker2, t);
            for (auto& th : ts) th.join();
        }
    };

    // Use a persistent thread pool pattern via simple spin/barrier or measure coarse loop of 16 experts
    // Better: spawn threads ONCE per benchmark so thread creation overhead isn't measured!
    auto bench_threaded = [&](int nthreads, int batch_b) {
        const int rounds = 6; // 6 * 16 = 96 expert evals (306 MiB weight traffic)
        std::atomic<int> next_exp{0};
        auto t0 = Clock::now();
        // Parallelize across rows inside each expert? Actually across experts OR rows!
        // Note: in MoE inference, we have 8 active experts per layer -> we can parallelize ACROSS experts
        // (1 thread per expert) OR across rows (all 6 cores on 1 expert when waiting for next DMA)!
        // Let's measure BOTH: expert-parallel (zero sync!) and row-parallel!
        std::vector<std::thread> ts;
        for (int t = 0; t < nthreads; ++t) {
            ts.emplace_back([&, t]() {
                std::vector<float> local_gu(GU_ROWS * batch_b);
                std::vector<float> local_mid(M * batch_b);
                std::vector<BlockQ8_0> local_mid_q((M / 32) * batch_b);
                std::vector<float> local_out(H * batch_b);
                const BlockQ8_0* xptrs[8];
                const BlockQ8_0* mptrs[8];
                for (int b = 0; b < batch_b; ++b) {
                    xptrs[b] = x_q[b].data();
                    mptrs[b] = local_mid_q.data() + b * (M / 32);
                }
                while (true) {
                    int idx = next_exp.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= rounds * N_EXPS) break;
                    int e = idx % N_EXPS;
                    const BlockQ4_0* gu = w_gu.data() + (size_t)e * GU_ROWS * GU_BLOCKS;
                    const BlockQ4_0* dn = w_dn.data() + (size_t)e * H * DN_BLOCKS;
                    if (batch_b == 1) {
                        for (int r = 0; r < GU_ROWS; ++r)
                            local_gu[r] = dot_q4_0_q8_0_avx2(gu + (size_t)r * GU_BLOCKS, x_q[0].data(), H);
                        for (int i = 0; i < M; ++i) local_mid[i] = local_gu[i] * local_gu[M + i];
                        quantize_q8_0(local_mid.data(), local_mid_q.data(), M);
                        for (int r = 0; r < H; ++r)
                            local_out[r] = dot_q4_0_q8_0_avx2(dn + (size_t)r * DN_BLOCKS, local_mid_q.data(), M);
                    } else if (batch_b == 4) {
                        float tmp[4];
                        for (int r = 0; r < GU_ROWS; ++r) {
                            dot_q4_0_q8_0_batch_avx2<4>(gu + (size_t)r * GU_BLOCKS, xptrs, tmp, H);
                            for (int b = 0; b < 4; ++b) local_gu[b * GU_ROWS + r] = tmp[b];
                        }
                        for (int b = 0; b < 4; ++b) {
                            for (int i = 0; i < M; ++i)
                                local_mid[b * M + i] = local_gu[b * GU_ROWS + i] * local_gu[b * GU_ROWS + M + i];
                            quantize_q8_0(local_mid.data() + b * M, local_mid_q.data() + b * (M / 32), M);
                        }
                        for (int r = 0; r < H; ++r) {
                            dot_q4_0_q8_0_batch_avx2<4>(dn + (size_t)r * DN_BLOCKS, mptrs, tmp, M);
                            for (int b = 0; b < 4; ++b) local_out[b * H + r] = tmp[b];
                        }
                    } else if (batch_b == 8) {
                        float tmp[8];
                        for (int r = 0; r < GU_ROWS; ++r) {
                            dot_q4_0_q8_0_batch_avx2<8>(gu + (size_t)r * GU_BLOCKS, xptrs, tmp, H);
                            for (int b = 0; b < 8; ++b) local_gu[b * GU_ROWS + r] = tmp[b];
                        }
                        for (int b = 0; b < 8; ++b) {
                            for (int i = 0; i < M; ++i)
                                local_mid[b * M + i] = local_gu[b * GU_ROWS + i] * local_gu[b * GU_ROWS + M + i];
                            quantize_q8_0(local_mid.data() + b * M, local_mid_q.data() + b * (M / 32), M);
                        }
                        for (int r = 0; r < H; ++r) {
                            dot_q4_0_q8_0_batch_avx2<8>(dn + (size_t)r * DN_BLOCKS, mptrs, tmp, M);
                            for (int b = 0; b < 8; ++b) local_out[b * H + r] = tmp[b];
                        }
                    }
                    out_f[0][t] += local_out[0];
                }
            });
        }
        for (auto& th : ts) th.join();
        double dt = elapsed_sec(t0);
        int total_exps = rounds * N_EXPS;
        double ms_per_exp = (dt * 1000.0) / total_exps;
        double ms_per_token_240exps = (ms_per_exp * 240.0) / batch_b; // if all B tokens hit same expert
        double eff_bw = (total_exps * 3.345408e6) / dt / 1e9;
        double gflops = (total_exps * 2.0 * 5.947392e6 * batch_b) / dt / 1e9;
        printf("  threads=%2d, B=%d: %6.3f ms/expert | %5.2f GB/s eff weight BW | %5.1f GFLOP/s | 240-exp decode=%.1f ms/tok (if B-amortized)\n",
               nthreads, batch_b, ms_per_exp, eff_bw, gflops, ms_per_token_240exps);
    };

    for (int nt : {1, 4, 6, 8, 12}) bench_threaded(nt, 1);
    bench_threaded(6, 4);
    bench_threaded(6, 8);
    bench_threaded(12, 4);
    bench_threaded(12, 8);
    (void)run_one_expert_b1;
}

// ============================================================================
// Benchmark 3: NVMe O_DIRECT + io_uring vs pread vs mmap + Concurrent Compute
// ============================================================================
static void bench_nvme(const std::string& path) {
    printf("\n=== 3. NVMe STORAGE PHYSICS ON %s (KIOXIA BG5 DRAM-less PCIe Gen3 x4) ===\n", path.c_str());

    // Create a 2 GiB file filled with pseudo-random non-zero data (real NAND blocks allocated!)
    const uint64_t FILE_SZ = 2ULL * 1024 * 1024 * 1024;
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || (uint64_t)st.st_size < FILE_SZ) {
        printf("  Creating 2.0 GiB physical test blob on /data...\n");
        int wfd = open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_DIRECT, 0644);
        if (wfd < 0) { perror("open write"); return; }
        const size_t CHUNK = 16 * 1024 * 1024;
        void* wbuf = nullptr;
        posix_memalign(&wbuf, 4096, CHUNK);
        uint64_t* u64 = (uint64_t*)wbuf;
        for (size_t i = 0; i < CHUNK / 8; ++i) u64[i] = (i * 0x9E3779B97F4A7C15ULL) ^ 0xA5A5A5A55A5A5A5AULL;
        auto tw0 = Clock::now();
        for (uint64_t off = 0; off < FILE_SZ; off += CHUNK) {
            // Vary first qword per chunk so controller doesn't dedup/zero-optimize
            u64[0] = off + 1;
            ssize_t r = write(wfd, wbuf, CHUNK);
            if (r != (ssize_t)CHUNK) { perror("write"); break; }
        }
        fsync(wfd);
        close(wfd);
        free(wbuf);
        printf("  Created 2.0 GiB in %.2f s (%.2f GB/s write)\n",
               elapsed_sec(tw0), (FILE_SZ / 1e9) / elapsed_sec(tw0));
    }

    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); return; }

    // Align sizes to 4 KiB
    const uint32_t SZ_Q4_EXP  = ((3345408 + 4095) / 4096) * 4096; // 3,346,432? No 3,345,408 -> 3,346,432 (817*4096=3,346,432)
    const uint32_t SZ_Q2_EXP  = ((1740000 + 4095) / 4096) * 4096; // ~1.66 MiB (Q2 shadow expert)
    const uint32_t SZ_GU_SLICE = ((2230272 + 4095) / 4096) * 4096; // 2.13 MiB (GGUF gate_up)
    const uint32_t SZ_DN_SLICE = ((1115136 + 4095) / 4096) * 4096; // 1.06 MiB (GGUF down)

    printf("  Expert block sizes: Q4_0 contiguous=%u B (%.2f MiB), Q2 shadow=%u B (%.2f MiB), GGUF split=%u + %u B\n",
           SZ_Q4_EXP, SZ_Q4_EXP / 1048576.0, SZ_Q2_EXP, SZ_Q2_EXP / 1048576.0, SZ_GU_SLICE, SZ_DN_SLICE);

    const int MAX_QD = 32;
    std::vector<void*> bufs(MAX_QD);
    for (int i = 0; i < MAX_QD; ++i) posix_memalign(&bufs[i], 4096, 4 * 1024 * 1024);

    std::mt19937_64 rng(12345);

    // 3A. O_DIRECT pread (QD=1) across block sizes
    printf("\n  [3A] Random O_DIRECT pread (QD=1) by read size:\n");
    for (uint32_t bsz : {65536u, 262144u, 1048576u, SZ_Q2_EXP, SZ_Q4_EXP}) {
        uint64_t nslots = FILE_SZ / bsz;
        int nops = std::max(64, (int)(256ULL * 1024 * 1024 / bsz));
        auto t0 = Clock::now();
        uint64_t bytes = 0;
        for (int i = 0; i < nops; ++i) {
            uint64_t off = (rng() % nslots) * bsz;
            ssize_t r = pread(fd, bufs[0], bsz, off);
            if (r > 0) bytes += r;
        }
        double dt = elapsed_sec(t0);
        printf("    size=%7u B (%5.2f MiB): %6.2f MB/s | %6.3f ms/op\n",
               bsz, bsz / 1048576.0, (bytes / 1e6) / dt, (dt * 1000.0) / nops);
    }

    // 3B. Native io_uring O_DIRECT scaling across Queue Depth
    printf("\n  [3B] Random O_DIRECT io_uring scaling (3.19 MiB Q4_0 contiguous expert):\n");
    MiniUring ring;
    if (ring.init(128)) {
        auto run_uring_bench = [&](uint32_t bsz, int qd, int nops, const char* label) {
            uint64_t nslots = FILE_SZ / bsz;
            std::vector<uint64_t> offs(nops);
            for (int i = 0; i < nops; ++i) offs[i] = (rng() % nslots) * bsz;

            auto t0 = Clock::now();
            int submitted = 0, completed = 0;
            std::vector<int> free_slots;
            for (int i = 0; i < qd; ++i) free_slots.push_back(i);
            std::vector<std::pair<uint64_t, int32_t>> cq;
            cq.reserve(qd);
            uint64_t bytes = 0;

            while (completed < nops) {
                int newly_queued = 0;
                while (!free_slots.empty() && submitted < nops) {
                    int slot = free_slots.back();
                    free_slots.pop_back();
                    ring.prep_read(fd, bufs[slot], bsz, offs[submitted], (uint64_t)slot);
                    submitted++;
                    newly_queued++;
                }
                ring.submit_and_wait(newly_queued, 1);
                cq.clear();
                ring.reap_all(cq);
                for (auto& [ud, res] : cq) {
                    if (res > 0) bytes += res;
                    free_slots.push_back((int)ud);
                    completed++;
                }
            }
            double dt = elapsed_sec(t0);
            double mbps = (bytes / 1e6) / dt;
            double ms_per_exp = (dt * 1000.0) / nops;
            printf("    %-28s QD=%2d: %7.1f MB/s (%4.2f GB/s) | %.3f ms/exp\n",
                   label, qd, mbps, mbps / 1000.0, ms_per_exp);
            return mbps;
        };

        for (int qd : {1, 2, 4, 8, 16}) {
            run_uring_bench(SZ_Q4_EXP, qd, 240, "Contiguous Q4_0 (3.19 MiB)");
        }
        printf("\n  [3C] Random O_DIRECT io_uring (1.66 MiB Q2 shadow expert):\n");
        for (int qd : {1, 4, 8, 16}) {
            run_uring_bench(SZ_Q2_EXP, qd, 360, "Contiguous Q2   (1.66 MiB)");
        }

        // 3D. GGUF Split-Read (2 non-contiguous reads per expert: gate_up 2.13 MiB + down 1.06 MiB)
        printf("\n  [3D] GGUF Split Layout (2 separate reads/exp) vs Contiguous (1 read/exp):\n");
        {
            const int n_exps = 240;
            // Measure pread QD=1 for split
            auto t0 = Clock::now();
            uint64_t bytes = 0;
            uint64_t nslots1 = FILE_SZ / SZ_GU_SLICE;
            uint64_t nslots2 = FILE_SZ / SZ_DN_SLICE;
            for (int i = 0; i < n_exps; ++i) {
                uint64_t o1 = (rng() % nslots1) * SZ_GU_SLICE;
                uint64_t o2 = (rng() % nslots2) * SZ_DN_SLICE;
                bytes += pread(fd, bufs[0], SZ_GU_SLICE, o1);
                bytes += pread(fd, bufs[1], SZ_DN_SLICE, o2);
            }
            double dt = elapsed_sec(t0);
            printf("    GGUF Split pread QD=1:        %7.1f MB/s | %.3f ms/exp\n",
                   (bytes / 1e6) / dt, (dt * 1000.0) / n_exps);

            // Measure io_uring QD=8 for split (16 half-reads in flight)
            t0 = Clock::now();
            bytes = 0;
            int total_ops = n_exps * 2;
            std::vector<uint64_t> offs(total_ops);
            std::vector<uint32_t> lens(total_ops);
            for (int i = 0; i < n_exps; ++i) {
                offs[2*i] = (rng() % nslots1) * SZ_GU_SLICE; lens[2*i] = SZ_GU_SLICE;
                offs[2*i+1] = (rng() % nslots2) * SZ_DN_SLICE; lens[2*i+1] = SZ_DN_SLICE;
            }
            int submitted = 0, completed = 0;
            std::vector<int> free_slots;
            for (int i = 0; i < 8; ++i) free_slots.push_back(i);
            std::vector<std::pair<uint64_t, int32_t>> cq;
            while (completed < total_ops) {
                int nq = 0;
                while (!free_slots.empty() && submitted < total_ops) {
                    int s = free_slots.back(); free_slots.pop_back();
                    ring.prep_read(fd, bufs[s], lens[submitted], offs[submitted], (uint64_t)s);
                    submitted++; nq++;
                }
                ring.submit_and_wait(nq, 1);
                cq.clear(); ring.reap_all(cq);
                for (auto& [ud, res] : cq) {
                    if (res > 0) bytes += res;
                    free_slots.push_back((int)ud);
                    completed++;
                }
            }
            dt = elapsed_sec(t0);
            printf("    GGUF Split io_uring QD=8:     %7.1f MB/s | %.3f ms/exp\n",
                   (bytes / 1e6) / dt, (dt * 1000.0) / n_exps);
        }

        // 3E. Simultaneous NVMe io_uring DMA + 6-core AVX2 Q4_0 Compute Contention Test!
        printf("\n  [3E] CONCURRENT NVMe DMA (QD=8) + 6-core AVX2 Q4_0 COMPUTE CONTENTION TEST:\n");
        {
            const int H = 2816, M = 704, GU_ROWS = 1408;
            const int GU_BLOCKS = H / 32, DN_BLOCKS = M / 32;
            const int N_EXPS = 8;
            std::vector<BlockQ4_0> w_gu((size_t)N_EXPS * GU_ROWS * GU_BLOCKS);
            std::vector<BlockQ4_0> w_dn((size_t)N_EXPS * H * DN_BLOCKS);
            for (auto& b : w_gu) { b.d = 0x3800; b.qs[0] = 0x35; }
            for (auto& b : w_dn) { b.d = 0x3800; b.qs[0] = 0x35; }
            std::vector<BlockQ8_0> xq(H / 32);
            std::vector<float> xf(H, 0.1f);
            quantize_q8_0(xf.data(), xq.data(), H);

            std::atomic<bool> stop{false};
            std::atomic<uint64_t> exps_computed{0};
            std::vector<std::thread> compute_ths;
            for (int t = 0; t < 5; ++t) { // 5 compute threads + 1 I/O coordinator thread = 6 physical cores!
                compute_ths.emplace_back([&, t]() {
                    std::vector<float> gu_o(GU_ROWS);
                    std::vector<BlockQ8_0> mq(M / 32);
                    float sink = 0.0f;
                    int e = t % N_EXPS;
                    while (!stop.load(std::memory_order_relaxed)) {
                        const BlockQ4_0* gu = w_gu.data() + (size_t)e * GU_ROWS * GU_BLOCKS;
                        const BlockQ4_0* dn = w_dn.data() + (size_t)e * H * DN_BLOCKS;
                        for (int r = 0; r < GU_ROWS; ++r)
                            gu_o[r] = dot_q4_0_q8_0_avx2(gu + (size_t)r * GU_BLOCKS, xq.data(), H);
                        for (int r = 0; r < H; ++r)
                            sink += dot_q4_0_q8_0_avx2(dn + (size_t)r * DN_BLOCKS, mq.data(), M);
                        exps_computed.fetch_add(1, std::memory_order_relaxed);
                        e = (e + 1) % N_EXPS;
                    }
                    if (sink == 1e30f) printf("%f", sink);
                });
            }

            auto t0 = Clock::now();
            double io_mbps = run_uring_bench(SZ_Q4_EXP, 8, 300, "Concurrent DMA + 5c AVX2");
            double dt = elapsed_sec(t0);
            stop.store(true, std::memory_order_relaxed);
            for (auto& th : compute_ths) th.join();
            uint64_t comp = exps_computed.load();
            printf("    Concurrent AVX2 compute: %lu experts in %.2f s (%.3f ms/exp) while DMA ran at %.1f MB/s!\n",
                   (unsigned long)comp, dt, (dt * 1000.0) / std::max<uint64_t>(1, comp), io_mbps);
        }
    }

    // 3F. OS Page Cache Impact: O_DIRECT vs mmap!
    printf("\n  [3F] OS MEMORY / PAGE CACHE IMPACT (O_DIRECT vs mmap):\n");
    MemSnap m0 = read_meminfo();
    // Read 1 GiB via O_DIRECT
    for (int i = 0; i < 300; ++i) {
        uint64_t off = (uint64_t)(i % 600) * SZ_Q4_EXP;
        (void)pread(fd, bufs[0], SZ_Q4_EXP, off);
    }
    MemSnap m1 = read_meminfo();
    printf("    After 1.0 GiB O_DIRECT reads: MemAvail %ld -> %ld MiB (delta %+ld MiB), Cached %ld -> %ld MiB (delta %+ld MiB)\n",
           m0.mem_avail_kb/1024, m1.mem_avail_kb/1024, (m1.mem_avail_kb - m0.mem_avail_kb)/1024,
           m0.cached_kb/1024, m1.cached_kb/1024, (m1.cached_kb - m0.cached_kb)/1024);

    // Now test mmap (like llama.cpp) touching 1 GiB randomly
    int mfd = open(path.c_str(), O_RDONLY);
    if (mfd >= 0) {
        void* mp = mmap(nullptr, FILE_SZ, PROT_READ, MAP_PRIVATE, mfd, 0);
        if (mp != MAP_FAILED) {
            madvise(mp, FILE_SZ, MADV_RANDOM);
            auto tm0 = Clock::now();
            volatile uint64_t acc = 0;
            for (int i = 0; i < 300; ++i) {
                uint64_t off = (uint64_t)(i % 600) * SZ_Q4_EXP;
                const uint64_t* p = (const uint64_t*)((const char*)mp + off);
                for (size_t k = 0; k < SZ_Q4_EXP / 8; k += 512) acc += p[k];
            }
            double dtm = elapsed_sec(tm0);
            MemSnap m2 = read_meminfo();
            printf("    After 1.0 GiB mmap reads:     %7.1f MB/s | MemAvail %ld -> %ld MiB (delta %+ld MiB), Cached %ld -> %ld MiB (delta %+ld MiB), SwapUsed=%ld MiB\n",
                   (300.0 * SZ_Q4_EXP / 1e6) / dtm,
                   m1.mem_avail_kb/1024, m2.mem_avail_kb/1024, (m2.mem_avail_kb - m1.mem_avail_kb)/1024,
                   m1.cached_kb/1024, m2.cached_kb/1024, (m2.cached_kb - m1.cached_kb)/1024,
                   m2.swap_used_kb/1024);
            madvise(mp, FILE_SZ, MADV_DONTNEED);
            munmap(mp, FILE_SZ);
        }
        posix_fadvise(mfd, 0, 0, POSIX_FADV_DONTNEED);
        close(mfd);
    }

    close(fd);
    for (void* p : bufs) free(p);
}

int main(int argc, char** argv) {
    std::string test_file = (argc > 1) ? argv[1] : "/data/.stratamoe_bench_tmp/nvme_test.bin";
    printf("========================================================================\n");
    printf("StrataMoE Hardware Physics Characterization\n");
    printf("========================================================================\n");
    bench_dram_bw();
    bench_expert_compute();
    bench_nvme(test_file);
    return 0;
}
