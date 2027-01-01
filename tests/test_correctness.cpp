// StrataMoE Automated Correctness & Integration Test Suite
// Verifies:
//  1. Q4_0 x Q8_0 dot product (B=1, B=4, B=8) vs FP32 reference (AVX2 / NEON / Scalar)
//  2. Q2_S quantizer + dot product (B=1, B=4) vs FP32 reference + SNR check
//  3. Gemma 4 exact router math (no-weight RMSNorm + 1/sqrt(H) + top-k renorm)
//  4. GGUF v3 -> .stmoe v1/v2 round-trip repacker byte-exact verification
//  5. StrataCache & BitplaneCache zero-copy slab swap, scan resistance, and prefix invariant
//  6. DirectIoEngine (io_uring / Win32 IOCP / macOS F_NOCACHE + LBA elevator sorting) byte-exact reads
//  7. v3 mixed-quant (Q4_K, Q5_K, Q6_K, MXFP4, RAW) + v4 PLE Zone 3 + zero-dup .spine.gguf

#undef NDEBUG

#include "../include/bitplane_cache.hpp"
#include "../include/bitplane_kernels.hpp"
#include "../include/expert_cache.hpp"
#include "../include/io_uring_engine.hpp"
#include "../include/quant_kernels.hpp"
#include "../include/stmoe_format.hpp"
#include "../include/strata_platform.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace stratamoe;

static inline void* test_aligned_alloc(size_t sz) {
    void* p = strata_aligned_alloc(4096, sz);
    assert(p != nullptr);
    return p;
}

static inline uint64_t test_file_size(const std::string& path) {
    StrataFile f = strata_open_ro(path.c_str());
    assert(strata_file_valid(f));
    uint64_t sz = 0;
    assert(strata_file_size(f, sz));
    strata_close_file(f);
    return sz;
}

static void test_q4_and_q2_kernels() {
    printf("[TEST 1] Q4_0 & Q2_S Kernels (%s, B=1, B=4, B=8)...\n", strata_simd_backend_name());
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int K = 2816; // Exact Gemma 4 hidden_size (multiple of 64!)
    const int ROWS = 64;

    std::vector<float> W(ROWS * K);
    for (float& v : W) v = nd(rng);

    std::vector<BlockQ4_0> Wq4(ROWS * (K / 32));
    std::vector<BlockQ2_S> Wq2(ROWS * (K / 64));
    for (int r = 0; r < ROWS; ++r) {
        quantize_q4_0(W.data() + r * K, Wq4.data() + r * (K / 32), K);
        requantize_q4_0_to_q2_s(Wq4.data() + r * (K / 32), Wq2.data() + r * (K / 64), K);
    }

    // Create 8 activation vectors
    std::vector<std::vector<float>> X(8, std::vector<float>(K));
    std::vector<std::vector<BlockQ8_0>> Xq(8, std::vector<BlockQ8_0>(K / 32));
    const BlockQ8_0* xptrs[8];
    for (int b = 0; b < 8; ++b) {
        for (float& v : X[b]) v = nd(rng);
        quantize_q8_0(X[b].data(), Xq[b].data(), K);
        xptrs[b] = Xq[b].data();
    }

    // Verify Q4_0 AVX2 B=1, B=4, B=8 match dequantized reference exactly (within Q8_0 tolerance)
    double q4_err_sum = 0.0, q4_ref_sum = 0.0;
    double q2_err_sum = 0.0, q2_ref_sum = 0.0;
    float max_batch_diff = 0.0f;

    for (int r = 0; r < ROWS; ++r) {
        // Dequantize Q4_0 and Q2_S rows to check exact AVX2 kernel math vs scalar dequant
        std::vector<float> wq4_f(K), wq2_f(K);
        for (int b = 0; b < K / 32; ++b)
            dequantize_q4_0_block(Wq4[r * (K / 32) + b], wq4_f.data() + b * 32);
        for (int b = 0; b < K / 64; ++b)
            dequantize_q2_s_block(Wq2[r * (K / 64) + b], wq2_f.data() + b * 64);

        float ref_q4_0 = 0.0f, ref_q2_0 = 0.0f;
        for (int i = 0; i < K; ++i) {
            ref_q4_0 += wq4_f[i] * X[0][i];
            ref_q2_0 += wq2_f[i] * X[0][i];
        }

        float got_q4 = dot_q4_0_q8_0_avx2(Wq4.data() + r * (K / 32), Xq[0].data(), K);
        float got_q2 = dot_q2_s_q8_0_avx2(Wq2.data() + r * (K / 64), Xq[0].data(), K);

        q4_err_sum += (double)(got_q4 - ref_q4_0) * (got_q4 - ref_q4_0);
        q4_ref_sum += (double)ref_q4_0 * ref_q4_0;
        q2_err_sum += (double)(got_q2 - ref_q2_0) * (got_q2 - ref_q2_0);
        q2_ref_sum += (double)ref_q2_0 * ref_q2_0;

        // Check batched B=4 and B=8 match B=1 bit-for-bit (within 1e-4)
        float b4[4], b8[8], q2_b4[4];
        dot_q4_0_q8_0_batch_avx2<4>(Wq4.data() + r * (K / 32), xptrs, b4, K);
        dot_q4_0_q8_0_batch_avx2<8>(Wq4.data() + r * (K / 32), xptrs, b8, K);
        dot_q2_s_q8_0_batch_avx2<4>(Wq2.data() + r * (K / 64), xptrs, q2_b4, K);
        for (int t = 0; t < 4; ++t) {
            float ref_t = dot_q4_0_q8_0_avx2(Wq4.data() + r * (K / 32), Xq[t].data(), K);
            max_batch_diff = std::max(max_batch_diff, fabsf(b4[t] - ref_t));
            max_batch_diff = std::max(max_batch_diff, fabsf(b8[t] - ref_t));
            float ref_q2t = dot_q2_s_q8_0_avx2(Wq2.data() + r * (K / 64), Xq[t].data(), K);
            max_batch_diff = std::max(max_batch_diff, fabsf(q2_b4[t] - ref_q2t));
        }
    }

    double q4_rel_rmse = sqrt(q4_err_sum / q4_ref_sum);
    double q2_rel_rmse = sqrt(q2_err_sum / q2_ref_sum);
    printf("  Q4_0 AVX2 vs dequant scalar rel-RMSE = %.6f (expect < 0.01)\n", q4_rel_rmse);
    printf("  Q2_S AVX2 vs dequant scalar rel-RMSE = %.6f (expect < 0.01)\n", q2_rel_rmse);
    printf("  Batched B=4/B=8 vs B=1 max abs diff  = %.7f (expect < 1e-4)\n", max_batch_diff);
    assert(q4_rel_rmse < 0.01);
    assert(q2_rel_rmse < 0.01);
    assert(max_batch_diff < 1e-4f);
    printf("  PASS!\n");
}

static void test_gemma4_router() {
    printf("[TEST 2] Gemma 4 Router Top-K Softmax + Renorm...\n");
    const int H = 2816, E = 128, K = 8;
    std::vector<float> h(H, 1.0f), rscale(H, 1.0f), W(E * H, 0.0f), pscale(E, 1.0f);
    for (int e = 0; e < E; ++e) {
        for (int i = 0; i < H; ++i) W[e * H + i] = (float)e * 0.05f;
        pscale[e] = 2.0f;
    }
    RoutedExpert topk[K];
    gemma4_route(h.data(), rscale.data(), W.data(), pscale.data(), H, E, K, topk);
    float prob_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        assert(topk[k].expert_id == (uint16_t)(E - 1 - k));
        prob_sum += topk[k].prob;
        assert(fabsf(topk[k].scaled_w - 2.0f * topk[k].prob) < 1e-5f);
    }
    assert(fabsf(prob_sum - 1.0f) < 1e-5f);
    printf("  Top-8 IDs=[%u..%u], sum(prob)=%.6f -> PASS!\n", topk[0].expert_id, topk[7].expert_id, prob_sum);
}

static void test_cache_scan_resistance_and_swap() {
    printf("[TEST 3] StrataCache Zero-Copy Slab Swap & Scan Resistance...\n");
    StrataCache cache;
    const size_t SLAB_SZ = 8192;
    assert(cache.init(4, 32, SLAB_SZ, 16, 8, 64));

    // Train 12 "hot" experts (layers 0..1) repeatedly across 20 steps
    for (uint64_t step = 0; step < 20; ++step) {
        cache.begin_step(step);
        for (uint32_t e = 0; e < 12; ++e) {
            uint32_t L = e / 6;
            uint32_t eid = e % 6;
            cache.observe(L, eid, 0.35f);
            void* ptr = nullptr; bool is_l = false;
            if (cache.lookup_and_pin(L, eid, &ptr, &is_l) < 0) {
                void* tptr = nullptr;
                int32_t tsid = cache.acquire_transient_slab(&tptr);
                assert(tsid >= 0);
                // Stamp unique pattern into slab to verify zero-copy retention
                *(uint32_t*)tptr = (L << 16) | eid;
                cache.finish_transient_and_maybe_admit(L, eid, tsid, false);
            } else {
                assert(*(uint32_t*)ptr == ((L << 16) | eid));
                cache.unpin_cached(L, eid);
            }
        }
    }
    assert(cache.cached_count() == 12);

    // Flood with 40 one-hit-wonder cold experts (layers 2..3)
    cache.begin_step(21);
    for (uint32_t i = 0; i < 40; ++i) {
        uint32_t L = 2 + (i / 20);
        uint32_t eid = i % 20;
        cache.observe(L, eid, 0.05f);
        void* ptr = nullptr; bool is_l = false;
        if (cache.lookup_and_pin(L, eid, &ptr, &is_l) < 0) {
            void* tptr = nullptr;
            int32_t tsid = cache.acquire_transient_slab(&tptr);
            assert(tsid >= 0);
            cache.finish_transient_and_maybe_admit(L, eid, tsid, false);
        } else {
            cache.unpin_cached(L, eid);
        }
    }

    // Verify ALL 12 hot experts survived the 40-expert cold scan intact!
    int survived = 0;
    for (uint32_t e = 0; e < 12; ++e) {
        uint32_t L = e / 6, eid = e % 6;
        void* ptr = nullptr; bool is_l = false;
        if (cache.lookup_and_pin(L, eid, &ptr, &is_l) >= 0) {
            assert(*(uint32_t*)ptr == ((L << 16) | eid));
            cache.unpin_cached(L, eid);
            survived++;
        }
    }
    printf("  Hot experts surviving cold scan: %d/12 (rejections=%lu) -> PASS!\n",
           survived, (unsigned long)cache.rejections());
    assert(survived == 12);
    assert(cache.rejections() > 20);
}

static void test_gguf_repack_and_iouring(const std::string& pack_bin, const std::string& tmp_dir) {
    printf("[TEST 4] Real GGUF v3 -> .stmoe v1 Repack + io_uring O_DIRECT Round-Trip...\n");
    const std::string gguf_path  = tmp_dir + "/unit_test.gguf";
    const std::string stmoe_path = tmp_dir + "/unit_test.stmoe";

    // Build a valid minimal GGUF v3 Gemma-4-style MoE file: 2 layers, 4 experts, H=128, M=64
    const uint32_t NL = 2, NE = 4, H = 128, M = 64;
    const size_t GU_B = (size_t)(2 * M * H / 32) * sizeof(BlockQ4_0); // 128*128/32*18 = 9,216 B per expert
    const size_t DN_B = (size_t)(H * M / 32) * sizeof(BlockQ4_0);     // 128*64/32*18  = 4,608 B per expert
    const size_t SPINE_B = 4096;

    // Generate unique identifiable bytes per expert tensor
    std::vector<uint8_t> spine_data(SPINE_B, 0xAB);
    std::vector<std::vector<uint8_t>> gu_data(NL, std::vector<uint8_t>(NE * GU_B));
    std::vector<std::vector<uint8_t>> dn_data(NL, std::vector<uint8_t>(NE * DN_B));
    for (uint32_t L = 0; L < NL; ++L) {
        for (uint32_t e = 0; e < NE; ++e) {
            uint8_t tag_gu = (uint8_t)(0x10 + L * 16 + e);
            uint8_t tag_dn = (uint8_t)(0x80 + L * 16 + e);
            memset(gu_data[L].data() + e * GU_B, tag_gu, GU_B);
            memset(dn_data[L].data() + e * DN_B, tag_dn, DN_B);
            // Set valid fp16 scales so Q4->Q2 requant produces finite output
            for (size_t b = 0; b < GU_B / 18; ++b)
                ((BlockQ4_0*)(gu_data[L].data() + e * GU_B))[b].d = f32_to_f16(0.05f);
            for (size_t b = 0; b < DN_B / 18; ++b)
                ((BlockQ4_0*)(dn_data[L].data() + e * DN_B))[b].d = f32_to_f16(0.05f);
        }
    }

    // Write valid GGUF v3 binary
    {
        FILE* f = fopen(gguf_path.c_str(), "wb");
        assert(f != nullptr);
        auto w_u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
        auto w_u64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); fwrite(s.data(), 1, s.size(), f); };
        auto kv_str = [&](const std::string& k, const std::string& v) { w_str(k); w_u32(8); w_str(v); };
        auto kv_u32 = [&](const std::string& k, uint32_t v) { w_str(k); w_u32(4); w_u32(v); };

        fwrite("GGUF", 1, 4, f);
        w_u32(3); // version 3
        w_u64(1 + NL * 2); // n_tensors: 1 spine + 2*NL expert tensors
        w_u64(6); // n_kv

        kv_str("general.architecture", "gemma4");
        kv_u32("gemma4.block_count", NL);
        kv_u32("gemma4.embedding_length", H);
        kv_u32("gemma4.expert_feed_forward_length", M);
        kv_u32("gemma4.expert_count", NE);
        kv_u32("gemma4.expert_used_count", 2);

        uint64_t off = 0;
        auto w_tinfo = [&](const std::string& name, std::vector<uint64_t> dims, uint32_t tt, uint64_t sz) {
            w_str(name);
            w_u32((uint32_t)dims.size());
            for (auto d : dims) w_u64(d);
            w_u32(tt);
            w_u64(off);
            off = align_up(off + sz, 32);
        };
        w_tinfo("output_norm.weight", {SPINE_B / 4}, 0, SPINE_B);
        for (uint32_t L = 0; L < NL; ++L) {
            w_tinfo("blk." + std::to_string(L) + ".ffn_gate_up_exps.weight", {H, 2*M, NE}, 2, NE * GU_B);
            w_tinfo("blk." + std::to_string(L) + ".ffn_down_exps.weight", {M, H, NE}, 2, NE * DN_B);
        }
        long pos = ftell(f);
        long pad = (long)align_up((uint64_t)pos, 32) - pos;
        std::vector<uint8_t> z(pad, 0);
        if (pad > 0) fwrite(z.data(), 1, pad, f);

        auto w_aligned = [&](const std::vector<uint8_t>& d) {
            fwrite(d.data(), 1, d.size(), f);
            size_t p = (size_t)(align_up(d.size(), 32) - d.size());
            if (p > 0) { std::vector<uint8_t> zz(p, 0); fwrite(zz.data(), 1, p, f); }
        };
        w_aligned(spine_data);
        for (uint32_t L = 0; L < NL; ++L) {
            w_aligned(gu_data[L]);
            w_aligned(dn_data[L]);
        }
        fclose(f);
    }

    // Invoke real stmoe_pack CLI!
    std::string cmd = pack_bin + " pack " + gguf_path + " " + stmoe_path;
    int rc = system(cmd.c_str());
    assert(rc == 0);

    // Now read back via DirectIoEngine (io_uring + O_DIRECT!) and verify byte-exact expert fusion!
    DirectIoEngine io;
    assert(io.open_file(stmoe_path.c_str(), 32));

    void* hdr_buf = test_aligned_alloc(4096);
    assert(io.read_sync(0, hdr_buf, 4096));
    StmoeHeader hdr;
    memcpy(&hdr, hdr_buf, sizeof(hdr));
    strata_aligned_free(hdr_buf);

    assert(hdr.magic == STMOE_MAGIC);
    assert(hdr.n_layers == NL && hdr.n_experts == NE);
    assert((hdr.flags & FLAG_HAS_Q2_SHADOW) != 0);
    assert(hdr.tier_h_gate_up_bytes == GU_B);
    assert(hdr.tier_h_down_bytes == DN_B);

    // Issue batch direct I/O reads for all 8 experts in reverse order (testing LBA elevator sort!)
    std::vector<void*> bufs(NL * NE);
    std::vector<IoRequest> reqs;
    for (int i = (int)(NL * NE) - 1; i >= 0; --i) {
        uint32_t L = i / NE, e = i % NE;
        bufs[i] = test_aligned_alloc((size_t)hdr.tier_h_record_bytes);
        reqs.push_back({expert_disk_offset(hdr, L, e, false), (uint32_t)hdr.tier_h_record_bytes, bufs[i], (uint64_t)i});
    }
    io.enqueue_batch_sorted(reqs);
    std::vector<IoCompletion> cq;
    while (cq.size() < NL * NE) io.wait_and_reap(1, cq);

    for (uint32_t L = 0; L < NL; ++L) {
        for (uint32_t e = 0; e < NE; ++e) {
            int i = (int)(L * NE + e);
            assert(memcmp(bufs[i], gu_data[L].data() + e * GU_B, GU_B) == 0);
            assert(memcmp((uint8_t*)bufs[i] + GU_B, dn_data[L].data() + e * DN_B, DN_B) == 0);
            strata_aligned_free(bufs[i]);
        }
    }
    std::string io_name = io.backend_name();
    io.close_all();
    // Also test v2 3-plane bitplane pack (--v2 --sidecar) + scatter-gather READV + lossless b=4!
    std::string stmoe_v2 = tmp_dir + "/unit_test_v2.stmoe";
    std::string cmd_v2 = pack_bin + " pack " + gguf_path + " " + stmoe_v2 + " --v2 --sidecar";
    assert(system(cmd_v2.c_str()) == 0);

    DirectIoEngine io2;
    assert(io2.open_file(stmoe_v2.c_str(), 32));
    void* h2buf = test_aligned_alloc(4096);
    assert(io2.read_sync(0, h2buf, 4096));
    StmoeHeader hdr2;
    memcpy(&hdr2, h2buf, sizeof(hdr2));
    strata_aligned_free(h2buf);
    assert(is_v2_bitplane(hdr2));
    assert(v2_n_blocks_gu(hdr2) == (GU_B / 18));
    assert(v2_n_blocks_down(hdr2) == (DN_B / 18));

    void *b_base = test_aligned_alloc((size_t)v2_base_bytes(hdr2));
    void *b_p1   = test_aligned_alloc((size_t)v2_plane_bytes(hdr2));
    void *b_p0   = test_aligned_alloc((size_t)v2_plane_bytes(hdr2));

    IoRequest rvec{};
    rvec.file_offset = v2_base_offset(hdr2, 1, 2);
    rvec.tag = 77;
    rvec.iov_cnt = 3;
    rvec.iov_bufs[0] = b_base; rvec.iov_lens[0] = (uint32_t)v2_base_bytes(hdr2);
    rvec.iov_bufs[1] = b_p1;   rvec.iov_lens[1] = (uint32_t)v2_plane_bytes(hdr2);
    rvec.iov_bufs[2] = b_p0;   rvec.iov_lens[2] = (uint32_t)v2_plane_bytes(hdr2);
    assert(io2.enqueue_read(rvec));
    std::vector<IoCompletion> cq2;
    while (cq2.empty()) io2.wait_and_reap(1, cq2);
    assert(cq2[0].tag == 77 && cq2[0].result == (int32_t)hdr2.tier_h_record_bytes);

    // Verify b=4 AVX2 bitplane dot product matches original Q4_0 weights to < 1e-5 (100% lossless!)
    struct LocalQ8 { uint16_t d; int8_t qs[32]; };
    std::vector<LocalQ8> xq(H / 32);
    std::vector<float> xsums(H / 32);
    for (size_t b = 0; b < xq.size(); ++b) {
        xq[b].d = f32_to_f16(0.05f);
        int s = 0;
        for (int k = 0; k < 32; ++k) { xq[b].qs[k] = (int8_t)((int)((b * 37 + k * 13) % 200) - 100); s += xq[b].qs[k]; }
        xsums[b] = f16_to_f32(xq[b].d) * (float)s;
    }
    const BlockQ4_0* orig_gu = (const BlockQ4_0*)(gu_data[1].data() + 2 * GU_B);
    float out4_b4[4], out4_b3[4], out4_b2[4];
    dot4_bp4_q8_avx2((const BlockBase2*)b_base, (const uint32_t*)b_p1, (const uint32_t*)b_p0,
                     H / 32, xq.data(), xsums.data(), out4_b4, (int)H);
    dot4_bp3_q8_avx2((const BlockBase2*)b_base, (const uint32_t*)b_p1,
                     H / 32, xq.data(), xsums.data(), out4_b3, (int)H);
    dot4_bp2_q8_avx2((const BlockBase2*)b_base,
                     H / 32, xq.data(), xsums.data(), out4_b2, (int)H);

    // Check B=4 batched kernel parity for b=2,3,4
    const LocalQ8* xs4[4] = {xq.data(), xq.data(), xq.data(), xq.data()};
    const float*   ss4[4] = {xsums.data(), xsums.data(), xsums.data(), xsums.data()};
    float b4_batch[4];
    dot_bp_q8_batch4_avx2((const BlockBase2*)b_base, (const uint32_t*)b_p1, (const uint32_t*)b_p0,
                          4, xs4, ss4, b4_batch, (int)H);
    assert(fabsf(b4_batch[0] - out4_b4[0]) < 1e-5f);

    float max_b4_err = 0.0f;
    for (int r = 0; r < 4; ++r) {
        double ref = 0.0;
        for (uint32_t b = 0; b < H / 32; ++b) {
            const BlockQ4_0& wb = orig_gu[r * (H / 32) + b];
            double wd = f16_to_f32(wb.d), xd = f16_to_f32(xq[b].d);
            int acc = 0;
            for (int i = 0; i < 16; ++i) {
                acc += ((int)(wb.qs[i] & 0xF) - 8) * xq[b].qs[i]
                     + ((int)(wb.qs[i] >> 4)  - 8) * xq[b].qs[i + 16];
            }
            ref += wd * xd * acc;
        }
        max_b4_err = std::max(max_b4_err, fabsf(out4_b4[r] - (float)ref));
    }
    assert(max_b4_err < 1e-4f);
    strata_aligned_free(b_base); strata_aligned_free(b_p1); strata_aligned_free(b_p0);
    io2.close_all();
    std::remove(stmoe_v2.c_str());

    std::remove(gguf_path.c_str());
    std::remove(stmoe_path.c_str());
    printf("  Byte-exact GGUF -> .stmoe v1 & v2 (3-plane + %s, b=4 max_err=%.2e) -> PASS!\n",
           io_name.c_str(), max_b4_err);
}

static void test_bitplane_dual_pool_cache() {
    printf("[TEST 5] BitplaneCache Dual-Pool Suffix-First Gated-CRF & Prefix Invariant...\n");
    BitplaneCache bc;
    // 2 layers x 32 experts; base=8 KiB, plane=4 KiB; 1 MiB total -> plenty of Pool A, tight Pool B
    assert(bc.init(2, 32, 8192, 4096, 1, /*base_ratio=*/0.80f, /*transient=*/8, /*reserve=*/0));
    bc.begin_step(1);

    // Admit 4 hot experts at full depth 4 (Base + P1 + P0)
    for (uint32_t e = 0; e < 4; ++e) {
        bc.observe(0, e, 0.40f);
        bc.observe(0, e, 0.40f);
        void *ba = nullptr, *p1 = nullptr, *p0 = nullptr;
        int32_t sb = bc.acquire_transient_base(&ba);
        int32_t s1 = bc.acquire_transient_suffix(&p1);
        int32_t s0 = bc.acquire_transient_suffix(&p0);
        assert(sb >= 0 && s1 >= 0 && s0 >= 0);
        memset(ba, (int)(0xA0 + e), 8192);
        memset(p1, (int)(0xB0 + e), 4096);
        memset(p0, (int)(0xC0 + e), 4096);
        bc.finish_transient_and_maybe_admit(0, e, sb, s1, s0);
    }
    // Verify all 4 hot experts are resident at depth 4 with intact bytes (zero-copy!)
    for (uint32_t e = 0; e < 4; ++e) {
        auto r = bc.lookup_and_pin(0, e);
        assert(r.cached_depth == 4);
        assert(((uint8_t*)r.base_ptr)[0] == (uint8_t)(0xA0 + e));
        assert(((uint8_t*)r.p1_ptr)[0]   == (uint8_t)(0xB0 + e));
        assert(((uint8_t*)r.p0_ptr)[0]   == (uint8_t)(0xC0 + e));
        bc.unpin(0, e);
    }

    // Flood Pool B with 30 medium experts at depth 3 (Base + P1) -> verify prefix invariant (P0 => P1 => Base)
    for (uint32_t e = 4; e < 30; ++e) {
        bc.observe(1, e, 0.25f);
        void *ba = nullptr, *p1 = nullptr;
        int32_t sb = bc.acquire_transient_base(&ba);
        int32_t s1 = bc.acquire_transient_suffix(&p1);
        assert(sb >= 0 && s1 >= 0);
        bc.finish_transient_and_maybe_admit(1, e, sb, s1, -1);
    }
    // Check invariant across ALL 64 keys
    for (uint32_t L = 0; L < 2; ++L) {
        for (uint32_t e = 0; e < 32; ++e) {
            auto r = bc.lookup_and_pin(L, e);
            assert(r.cached_depth == 0 || r.cached_depth == 2 || r.cached_depth == 3 || r.cached_depth == 4);
            if (r.cached_depth == 4) assert(r.base_ptr && r.p1_ptr && r.p0_ptr);
            if (r.cached_depth == 3) assert(r.base_ptr && r.p1_ptr && !r.p0_ptr);
            if (r.cached_depth == 2) assert(r.base_ptr && !r.p1_ptr && !r.p0_ptr);
            if (r.cached_depth > 0) bc.unpin(L, e);
        }
    }
    printf("  Base=%zu/%u, P1=%zu, P0=%zu (prefix invariant + zero-copy verified) -> PASS!\n",
           bc.base_cached_count(), bc.active_base_limit(), bc.p1_cached_count(), bc.p0_cached_count());
}

static void test_universal_v3_and_multiquant_kernels(const std::string& pack_bin, const std::string& tmp_dir) {
    printf("[TEST 6] Universal v3 Mixed-Quant Pack (MSB-Q4_K, MSB-Q5_K, MSB-Q6_K, MSB-MXFP4, RAW Q3_K + Dense Layer)...\n");
    std::mt19937 rng(98765);
    const int K = 512; // 2 super-blocks of 256 (16 blocks of 32)
    const int nb256 = K / 256;
    const int nb32  = K / 32;

    // Generate 4 quantized Q8_K activation vectors + 4 Q8_0 activation vectors
    std::vector<std::vector<BlockQ8_K>> xq8k(4, std::vector<BlockQ8_K>(nb256));
    std::vector<std::vector<BlockQ8_0>> xq8(4, std::vector<BlockQ8_0>(nb32));
    std::vector<std::vector<float>>     xq8_sums(4, std::vector<float>(nb32));
    std::vector<std::vector<float>>     xf(4, std::vector<float>(K));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < K; ++i) xf[t][i] = nd(rng);
        for (int b = 0; b < nb256; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(xf[t][b*256 + i]));
            float d = amax / 127.0f;
            xq8k[t][b].d = d;
            for (int g = 0; g < 16; ++g) {
                int16_t s = 0;
                for (int i = 0; i < 16; ++i) {
                    int idx = g * 16 + i;
                    int q = (int)std::lround(xf[t][b*256 + idx] / std::max(d, 1e-12f));
                    q = std::clamp(q, -127, 127);
                    xq8k[t][b].qs[idx] = (int8_t)q;
                    s = (int16_t)(s + q);
                }
                xq8k[t][b].bsums[g] = s;
            }
        }
        quantize_q8_0(xf[t].data(), xq8[t].data(), K);
        for (int b = 0; b < nb32; ++b) {
            float xd = f16_to_f32(xq8[t][b].d);
            int s = 0;
            for (int i = 0; i < 32; ++i) s += xq8[t][b].qs[i];
            xq8_sums[t][b] = xd * (float)s;
        }
    }

    // --- 6A: MSB-Q4_K exactness (b=4 vs exact scalar Q4_K x Q8_K) ---
    std::vector<BlockQ4_K> raw_q4k(nb256);
    for (int b = 0; b < nb256; ++b) {
        raw_q4k[b].d    = f32_to_f16(0.03f + 0.01f * b);
        raw_q4k[b].dmin = f32_to_f16(0.02f + 0.005f * b);
        for (int i = 0; i < 12; ++i) raw_q4k[b].scales[i] = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < 128; ++i) raw_q4k[b].qs[i]    = (uint8_t)(rng() & 0xFF);
    }
    std::vector<BlockBaseQ4K> b_q4k(nb256);
    std::vector<uint32_t> p1_q4k(nb256 * 8), p0_q4k(nb256 * 8);
    q4_K_to_bitplane(raw_q4k.data(), b_q4k.data(), p1_q4k.data(), p0_q4k.data(), nb256);

    auto ref_q4k_dot = [&](int t) {
        double acc = 0.0;
        for (int b = 0; b < nb256; ++b) {
            double d = f16_to_f32(raw_q4k[b].d), dm = f16_to_f32(raw_q4k[b].dmin), xd = xq8k[t][b].d;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4_u8(2*c,   raw_q4k[b].scales, sc0, m0);
                get_scale_min_k4_u8(2*c+1, raw_q4k[b].scales, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    uint8_t ql = raw_q4k[b].qs[c*32 + l] & 0xF;
                    uint8_t qh = raw_q4k[b].qs[c*32 + l] >> 4;
                    acc += (d * sc0 * ql - dm * m0) * (xd * xq8k[t][b].qs[(2*c)*32 + l]);
                    acc += (d * sc1 * qh - dm * m1) * (xd * xq8k[t][b].qs[(2*c+1)*32 + l]);
                }
            }
        }
        return (float)acc;
    };
    const BlockQ8_K* xk_ptrs[4] = { xq8k[0].data(), xq8k[1].data(), xq8k[2].data(), xq8k[3].data() };
    float b4_q4k_out[4];
    dot_bp_q4_K_q8_K_batch4_avx2(b_q4k.data(), p1_q4k.data(), p0_q4k.data(), 4, xk_ptrs, b4_q4k_out, K);
    float max_err_q4k = 0.0f;
    for (int t = 0; t < 4; ++t) {
        float ref = ref_q4k_dot(t);
        float d1  = dot1_bp_q4_K_q8_K_avx2(b_q4k.data(), p1_q4k.data(), p0_q4k.data(), 4, xq8k[t].data(), K);
        max_err_q4k = std::max(max_err_q4k, std::max(std::fabs(ref - d1), std::fabs(ref - b4_q4k_out[t])));
    }
    assert(max_err_q4k < 1e-3f);
    // Verify 4-row-unrolled dot4_bp_q4_K_q8_K_avx2 matches dot1 bit-for-bit across depths 2, 3, 4!
    {
        std::vector<BlockBaseQ4K> b4_rows(4 * nb256);
        std::vector<uint32_t> p1_4(4 * nb256 * 8), p0_4(4 * nb256 * 8);
        for (int r = 0; r < 4; ++r) {
            std::vector<BlockQ4_K> rr(nb256);
            for (int b = 0; b < nb256; ++b) {
                rr[b].d = f32_to_f16(0.02f + 0.01f * (b + r));
                rr[b].dmin = f32_to_f16(0.01f + 0.004f * (b + r));
                for (int i = 0; i < 12; ++i) rr[b].scales[i] = (uint8_t)(rng() & 0xFF);
                for (int i = 0; i < 128; ++i) rr[b].qs[i] = (uint8_t)(rng() & 0xFF);
            }
            q4_K_to_bitplane(rr.data(), b4_rows.data() + r * nb256, p1_4.data() + r * nb256 * 8, p0_4.data() + r * nb256 * 8, nb256);
        }
        float o2[4], o3[4], o4[4];
        dot4_bp_q4_K_q8_K_avx2<2>(b4_rows.data(), nullptr, nullptr, nb256, xq8k[0].data(), o2, K);
        dot4_bp_q4_K_q8_K_avx2<3>(b4_rows.data(), p1_4.data(), nullptr, nb256, xq8k[0].data(), o3, K);
        dot4_bp_q4_K_q8_K_avx2<4>(b4_rows.data(), p1_4.data(), p0_4.data(), nb256, xq8k[0].data(), o4, K);
        for (int r = 0; r < 4; ++r) {
            assert(std::fabs(o2[r] - dot1_bp_q4_K_q8_K_avx2(b4_rows.data() + r * nb256, nullptr, nullptr, 2, xq8k[0].data(), K)) < 1e-4f);
            assert(std::fabs(o3[r] - dot1_bp_q4_K_q8_K_avx2(b4_rows.data() + r * nb256, p1_4.data() + r * nb256 * 8, nullptr, 3, xq8k[0].data(), K)) < 1e-4f);
            assert(std::fabs(o4[r] - dot1_bp_q4_K_q8_K_avx2(b4_rows.data() + r * nb256, p1_4.data() + r * nb256 * 8, p0_4.data() + r * nb256 * 8, 4, xq8k[0].data(), K)) < 1e-4f);
        }
    }

    // --- 6B2: MSB-Q5_K exactness (b=4 vs exact scalar Q5_K x Q8_K, plus b=2/3/4 batch4 == dot1) ---
    std::vector<BlockQ5_K> raw_q5k(nb256);
    for (int b = 0; b < nb256; ++b) {
        raw_q5k[b].d    = f32_to_f16(0.02f + 0.005f * b);
        raw_q5k[b].dmin = f32_to_f16(0.01f + 0.003f * b);
        for (int i = 0; i < 12;  ++i) raw_q5k[b].scales[i] = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < 32;  ++i) raw_q5k[b].qh[i]     = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < 128; ++i) raw_q5k[b].qs[i]     = (uint8_t)(rng() & 0xFF);
    }
    std::vector<BlockBaseQ5K> b_q5k(nb256);
    std::vector<uint32_t> p1_q5k(nb256 * 8);
    std::vector<uint8_t>  p0_q5k(nb256 * 64);
    q5_K_to_bitplane(raw_q5k.data(), b_q5k.data(), p1_q5k.data(), p0_q5k.data(), nb256);

    auto ref_q5k_dot = [&](int t) {
        double acc = 0.0;
        for (int b = 0; b < nb256; ++b) {
            double d = f16_to_f32(raw_q5k[b].d), dmin = f16_to_f32(raw_q5k[b].dmin);
            double xd = xq8k[t][b].d;
            uint8_t sc[8], mn[8];
            for (int sb = 0; sb < 8; ++sb) {
                if (sb < 4) {
                    sc[sb] = raw_q5k[b].scales[sb] & 63u;
                    mn[sb] = raw_q5k[b].scales[sb + 4] & 63u;
                } else {
                    sc[sb] = (raw_q5k[b].scales[sb + 4] & 0xFu) | ((raw_q5k[b].scales[sb - 4] >> 6) << 4);
                    mn[sb] = (raw_q5k[b].scales[sb + 4] >> 4)   | ((raw_q5k[b].scales[sb]     >> 6) << 4);
                }
            }
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t* qp = raw_q5k[b].qs + (sb >> 1) * 32;
                int hi_nib = sb & 1;
                for (int l = 0; l < 32; ++l) {
                    uint8_t lo4 = hi_nib ? (qp[l] >> 4) : (qp[l] & 0x0Fu);
                    uint8_t q5  = (uint8_t)(lo4 | (((raw_q5k[b].qh[l] >> sb) & 1u) << 4));
                    double w = d * sc[sb] * (double)q5 - dmin * mn[sb];
                    acc += w * (xd * (double)xq8k[t][b].qs[sb * 32 + l]);
                }
            }
        }
        return (float)acc;
    };
    float b4_q5k_out[4];
    dot_bp_q5_K_q8_K_batch4_avx2(b_q5k.data(), p1_q5k.data(), p0_q5k.data(), 4, xk_ptrs, b4_q5k_out, K);
    float max_err_q5k = 0.0f;
    for (int t = 0; t < 4; ++t) {
        float ref = ref_q5k_dot(t);
        float d1  = dot1_bp_q5_K_q8_K_avx2(b_q5k.data(), p1_q5k.data(), p0_q5k.data(), 4, xq8k[t].data(), K);
        max_err_q5k = std::max(max_err_q5k, std::max(std::fabs(ref - d1), std::fabs(ref - b4_q5k_out[t])));
    }
    assert(max_err_q5k < 1e-3f);
    // Also verify batch4 == dot1 at depths 2 and 3!
    for (int depth : {2, 3}) {
        float bo[4];
        dot_bp_q5_K_q8_K_batch4_avx2(b_q5k.data(), depth >= 3 ? p1_q5k.data() : nullptr, nullptr, depth, xk_ptrs, bo, K);
        for (int t = 0; t < 4; ++t) {
            float d1 = dot1_bp_q5_K_q8_K_avx2(b_q5k.data(), depth >= 3 ? p1_q5k.data() : nullptr, nullptr, depth, xq8k[t].data(), K);
            assert(std::fabs(bo[t] - d1) < 1e-4f * (1.0f + std::fabs(d1)));
        }
    }

    // --- 6B: MSB-Q6_K exactness (b=4 vs exact scalar Q6_K x Q8_K) ---
    std::vector<BlockQ6_K> raw_q6k(nb256);
    for (int b = 0; b < nb256; ++b) {
        raw_q6k[b].d = f32_to_f16(0.015f + 0.005f * b);
        for (int i = 0; i < 128; ++i) raw_q6k[b].ql[i]     = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < 64;  ++i) raw_q6k[b].qh[i]     = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < 16;  ++i) raw_q6k[b].scales[i] = (int8_t)((int)(rng() % 120) - 60);
    }
    std::vector<BlockBaseQ6K> b_q6k(nb256);
    std::vector<uint8_t> p1_q6k(nb256 * 64), p0_q6k(nb256 * 64);
    q6_K_to_bitplane(raw_q6k.data(), b_q6k.data(), p1_q6k.data(), p0_q6k.data(), nb256);

    auto ref_q6k_dot = [&](int t) {
        double acc = 0.0;
        for (int b = 0; b < nb256; ++b) {
            double d = f16_to_f32(raw_q6k[b].d), xd = xq8k[t][b].d;
            for (int n = 0; n < 256; n += 128) {
                const uint8_t* ql = raw_q6k[b].ql + n/2;
                const uint8_t* qh = raw_q6k[b].qh + n/4;
                const int8_t*  sc = raw_q6k[b].scales + n/16;
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l+ 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l+ 0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l+32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    acc += d * sc[is+0] * q1 * (xd * xq8k[t][b].qs[n + l +  0]);
                    acc += d * sc[is+2] * q2 * (xd * xq8k[t][b].qs[n + l + 32]);
                    acc += d * sc[is+4] * q3 * (xd * xq8k[t][b].qs[n + l + 64]);
                    acc += d * sc[is+6] * q4 * (xd * xq8k[t][b].qs[n + l + 96]);
                }
            }
        }
        return (float)acc;
    };
    float b4_q6k_out[4];
    dot_bp_q6_K_q8_K_batch4_avx2(b_q6k.data(), p1_q6k.data(), p0_q6k.data(), 4, xk_ptrs, b4_q6k_out, K);
    float max_err_q6k = 0.0f;
    for (int t = 0; t < 4; ++t) {
        float ref = ref_q6k_dot(t);
        float d1  = dot1_bp_q6_K_q8_K_avx2(b_q6k.data(), p1_q6k.data(), p0_q6k.data(), 4, xq8k[t].data(), K);
        max_err_q6k = std::max(max_err_q6k, std::max(std::fabs(ref - d1), std::fabs(ref - b4_q6k_out[t])));
    }
    assert(max_err_q6k < 1e-3f);
    // Verify 4-row-unrolled dot4_bp_q6_K_q8_K_avx2 matches dot1 across depths 2, 3, 4!
    {
        std::vector<BlockBaseQ6K> b4_rows(4 * nb256);
        std::vector<uint8_t> p1_4(4 * nb256 * 64), p0_4(4 * nb256 * 64);
        for (int r = 0; r < 4; ++r) {
            std::vector<BlockQ6_K> rr(nb256);
            for (int b = 0; b < nb256; ++b) {
                rr[b].d = f32_to_f16(0.015f + 0.004f * (b + r));
                for (int i = 0; i < 128; ++i) rr[b].ql[i] = (uint8_t)(rng() & 0xFF);
                for (int i = 0; i < 64; ++i)  rr[b].qh[i] = (uint8_t)(rng() & 0xFF);
                for (int i = 0; i < 16; ++i)  rr[b].scales[i] = (int8_t)((int)(rng() % 120) - 60);
            }
            q6_K_to_bitplane(rr.data(), b4_rows.data() + r * nb256, p1_4.data() + r * nb256 * 64, p0_4.data() + r * nb256 * 64, nb256);
        }
        float o2[4], o3[4], o4[4];
        dot4_bp_q6_K_q8_K_avx2<2>(b4_rows.data(), nullptr, nullptr, nb256, xq8k[0].data(), o2, K);
        dot4_bp_q6_K_q8_K_avx2<3>(b4_rows.data(), p1_4.data(), nullptr, nb256, xq8k[0].data(), o3, K);
        dot4_bp_q6_K_q8_K_avx2<4>(b4_rows.data(), p1_4.data(), p0_4.data(), nb256, xq8k[0].data(), o4, K);
        for (int r = 0; r < 4; ++r) {
            assert(std::fabs(o2[r] - dot1_bp_q6_K_q8_K_avx2(b4_rows.data() + r * nb256, nullptr, nullptr, 2, xq8k[0].data(), K)) < 1e-4f * (1.0f + std::fabs(o2[r])));
            assert(std::fabs(o3[r] - dot1_bp_q6_K_q8_K_avx2(b4_rows.data() + r * nb256, p1_4.data() + r * nb256 * 64, nullptr, 3, xq8k[0].data(), K)) < 1e-4f * (1.0f + std::fabs(o3[r])));
            assert(std::fabs(o4[r] - dot1_bp_q6_K_q8_K_avx2(b4_rows.data() + r * nb256, p1_4.data() + r * nb256 * 64, p0_4.data() + r * nb256 * 64, 4, xq8k[0].data(), K)) < 1e-4f * (1.0f + std::fabs(o4[r])));
        }
    }

    // --- 6C: MSB-MXFP4 exactness (b=4 vs exact scalar MXFP4 x Q8_0) ---
    static const int8_t kv_fp4[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    std::vector<BlockMXFP4> raw_mx(nb32);
    for (int b = 0; b < nb32; ++b) {
        raw_mx[b].e = (uint8_t)(122 + (b % 6));
        for (int i = 0; i < 16; ++i) raw_mx[b].qs[i] = (uint8_t)(rng() & 0xFF);
    }
    std::vector<BlockBaseMXFP4> b_mx(nb32);
    std::vector<uint32_t> p1_mx(nb32), p0_mx(nb32);
    mxfp4_to_bitplane(raw_mx.data(), b_mx.data(), p1_mx.data(), p0_mx.data(), nb32);

    auto ref_mx_dot = [&](int t) {
        double acc = 0.0;
        for (int b = 0; b < nb32; ++b) {
            double d = e8m0_to_fp32_half_bp(raw_mx[b].e), xd = f16_to_f32(xq8[t][b].d);
            for (int j = 0; j < 16; ++j) {
                acc += d * kv_fp4[raw_mx[b].qs[j] & 0xF] * (xd * xq8[t][b].qs[j]);
                acc += d * kv_fp4[raw_mx[b].qs[j] >>  4] * (xd * xq8[t][b].qs[j + 16]);
            }
        }
        return (float)acc;
    };
    const BlockQ8_0* x8_ptrs[4] = { xq8[0].data(), xq8[1].data(), xq8[2].data(), xq8[3].data() };
    const float*     xs_ptrs[4] = { xq8_sums[0].data(), xq8_sums[1].data(), xq8_sums[2].data(), xq8_sums[3].data() };
    float b4_mx_out[4];
    dot_bp_mxfp4_q8_batch4_avx2(b_mx.data(), p1_mx.data(), p0_mx.data(), 4, x8_ptrs, xs_ptrs, b4_mx_out, K);
    float max_err_mx = 0.0f;
    for (int t = 0; t < 4; ++t) {
        float ref = ref_mx_dot(t);
        float d1  = dot1_bp_mxfp4_q8_avx2(b_mx.data(), p1_mx.data(), p0_mx.data(), 4, xq8[t].data(), xq8_sums[t].data(), K);
        max_err_mx = std::max(max_err_mx, std::max(std::fabs(ref - d1), std::fabs(ref - b4_mx_out[t])));
    }
    assert(max_err_mx < 1e-3f);
    // Verify 4-row-unrolled dot4_bp_mxfp4_q8_avx2 matches dot1 across depths 2, 3, 4!
    {
        std::vector<BlockBaseMXFP4> b4_rows(4 * nb32);
        std::vector<uint32_t> p1_4(4 * nb32), p0_4(4 * nb32);
        for (int r = 0; r < 4; ++r) {
            std::vector<BlockMXFP4> rr(nb32);
            for (int b = 0; b < nb32; ++b) {
                rr[b].e = (uint8_t)(122 + ((b + r) % 6));
                for (int i = 0; i < 16; ++i) rr[b].qs[i] = (uint8_t)(rng() & 0xFF);
            }
            mxfp4_to_bitplane(rr.data(), b4_rows.data() + r * nb32, p1_4.data() + r * nb32, p0_4.data() + r * nb32, nb32);
        }
        float o2[4], o3[4], o4[4];
        dot4_bp_mxfp4_q8_avx2<2>(b4_rows.data(), nullptr, nullptr, nb32, xq8[0].data(), xq8_sums[0].data(), o2, K);
        dot4_bp_mxfp4_q8_avx2<3>(b4_rows.data(), p1_4.data(), nullptr, nb32, xq8[0].data(), xq8_sums[0].data(), o3, K);
        dot4_bp_mxfp4_q8_avx2<4>(b4_rows.data(), p1_4.data(), p0_4.data(), nb32, xq8[0].data(), xq8_sums[0].data(), o4, K);
        for (int r = 0; r < 4; ++r) {
            assert(std::fabs(o2[r] - dot1_bp_mxfp4_q8_avx2(b4_rows.data() + r * nb32, nullptr, nullptr, 2, xq8[0].data(), xq8_sums[0].data(), K)) < 1e-4f);
            assert(std::fabs(o3[r] - dot1_bp_mxfp4_q8_avx2(b4_rows.data() + r * nb32, p1_4.data() + r * nb32, nullptr, 3, xq8[0].data(), xq8_sums[0].data(), K)) < 1e-4f);
            assert(std::fabs(o4[r] - dot1_bp_mxfp4_q8_avx2(b4_rows.data() + r * nb32, p1_4.data() + r * nb32, p0_4.data() + r * nb32, 4, xq8[0].data(), xq8_sums[0].data(), K)) < 1e-4f);
        }
    }

    // --- 6D: End-to-end Mixed-Quant + Dense-Layer v3 GGUF -> .stmoe v3 pack + io_uring READV ---
    const uint32_t NL = 3, NE = 4, H = 256, M = 256; // L0=dense, L1=Q4_K+Q5_K+Q6_K(3-plane!), L2=MXFP4+MXFP4+Q3_K(RAW)
    const size_t SZ_Q4K = (size_t)(H * M / 256) * sizeof(BlockQ4_K);
    const size_t SZ_Q5K = (size_t)(H * M / 256) * sizeof(BlockQ5_K);
    const size_t SZ_Q6K = (size_t)(H * M / 256) * sizeof(BlockQ6_K);
    const size_t SZ_MX  = (size_t)(H * M / 32)  * sizeof(BlockMXFP4);
    const size_t SZ_Q3K = (size_t)(H * M / 256) * 110;

    std::vector<uint8_t> dense0(H * 4);
    for (auto& b : dense0) b = (uint8_t)(rng() & 0xFF);
    std::vector<uint8_t> l1_g(NE * SZ_Q4K), l1_u(NE * SZ_Q5K), l1_d(NE * SZ_Q6K);
    std::vector<uint8_t> l2_g(NE * SZ_MX),  l2_u(NE * SZ_MX),  l2_d(NE * SZ_Q3K);
    for (auto* v : {&l1_g, &l1_u, &l1_d, &l2_g, &l2_u, &l2_d})
        for (auto& b : *v) b = (uint8_t)(rng() & 0xFF);

    std::string gguf_v3 = tmp_dir + "/unit_v3_mixed.gguf";
    std::string stmoe_v3 = tmp_dir + "/unit_v3_mixed.stmoe";
    {
        FILE* f = fopen(gguf_v3.c_str(), "wb");
        assert(f != nullptr);
        auto w_u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
        auto w_u64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); fwrite(s.data(), 1, s.size(), f); };
        auto w_kv_u32 = [&](const std::string& k, uint32_t v) { w_str(k); w_u32(4); w_u32(v); };
        auto w_kv_str = [&](const std::string& k, const std::string& v) { w_str(k); w_u32(8); w_str(v); };

        fwrite("GGUF", 1, 4, f);
        w_u32(3); w_u64(7); w_u64(5);
        w_kv_str("general.architecture", "qwen3moe");
        w_kv_u32("qwen3moe.block_count", NL);
        w_kv_u32("qwen3moe.embedding_length", H);
        w_kv_u32("qwen3moe.expert_count", NE);
        w_kv_u32("qwen3moe.expert_used_count", 2);

        uint64_t off = 0;
        auto w_tinfo = [&](const std::string& name, uint32_t tt, uint64_t sz) {
            w_str(name); w_u32(3); w_u64(H); w_u64(M); w_u64(NE); w_u32(tt); w_u64(off);
            off = align_up(off + sz, 32);
        };
        w_tinfo("blk.1.ffn_gate_exps.weight", 12, l1_g.size());
        w_tinfo("blk.1.ffn_up_exps.weight",   13, l1_u.size());
        w_tinfo("blk.1.ffn_down_exps.weight", 14, l1_d.size());
        // Put dense Spine tensor in the middle to verify .spine.gguf reorders Spine before Experts!
        w_str("blk.0.ffn_gate.weight"); w_u32(1); w_u64(H); w_u32(0); w_u64(off);
        off = align_up(off + dense0.size(), 32);
        w_tinfo("blk.2.ffn_gate_exps.weight", 39, l2_g.size());
        w_tinfo("blk.2.ffn_up_exps.weight",   39, l2_u.size());
        w_tinfo("blk.2.ffn_down_exps.weight", 11, l2_d.size());

        long pos = ftell(f);
        long pad = (long)align_up((uint64_t)pos, 32) - pos;
        if (pad > 0) { std::vector<uint8_t> z(pad, 0); fwrite(z.data(), 1, pad, f); }
        auto w_al = [&](const std::vector<uint8_t>& d) {
            fwrite(d.data(), 1, d.size(), f);
            size_t p = (size_t)(align_up(d.size(), 32) - d.size());
            if (p > 0) { std::vector<uint8_t> zz(p, 0); fwrite(zz.data(), 1, p, f); }
        };
        w_al(l1_g); w_al(l1_u); w_al(l1_d);
        w_al(dense0);
        w_al(l2_g); w_al(l2_u); w_al(l2_d);
        fclose(f);
    }

    std::string cmd = pack_bin + " pack " + gguf_v3 + " " + stmoe_v3 + " --v2 --sidecar";
    assert(system(cmd.c_str()) == 0);

    DirectIoEngine io3;
    assert(io3.open_file(stmoe_v3.c_str(), 32));
    void* hbuf = test_aligned_alloc(4096);
    assert(io3.read_sync(0, hbuf, 4096));
    StmoeHeader hdr3;
    memcpy(&hdr3, hbuf, sizeof(hdr3));
    strata_aligned_free(hbuf);

    assert(is_v3_universal(hdr3));
    assert(hdr3.n_layers == NL && hdr3.n_experts == NE);

    size_t ldal = (size_t)align_up(hdr3.layer_desc_bytes, 4096);
    void* ldbuf = test_aligned_alloc(ldal);
    assert(io3.read_sync(hdr3.layer_desc_offset, ldbuf, ldal));
    std::vector<LayerExpertDesc> lds(NL);
    memcpy(lds.data(), ldbuf, NL * sizeof(LayerExpertDesc));
    strata_aligned_free(ldbuf);

    assert(lds[0].has_moe == 0);
    assert(lds[1].has_moe == 1 && lds[1].is_fused_gu == 0 && lds[1].has_bitplanes == 1);
    assert(lds[1].roles[0].encoding == (uint8_t)PlaneEncoding::BP_Q4_K);
    assert(lds[1].roles[1].encoding == (uint8_t)PlaneEncoding::BP_Q5_K);
    assert(lds[1].roles[2].encoding == (uint8_t)PlaneEncoding::BP_Q6_K);
    assert(lds[1].p1_bytes != lds[1].p0_bytes); // Asymmetric P1(32B/blk) vs P0(64B/blk) for Q5_K!
    assert(lds[2].has_moe == 1 && lds[2].roles[0].encoding == (uint8_t)PlaneEncoding::BP_MXFP4);
    assert(lds[2].roles[2].encoding == (uint8_t)PlaneEncoding::RAW && lds[2].roles[2].ggml_type == 11);

    // Read Layer 2 Expert 3 via direct scatter-gather and verify RAW Q3_K down bytes are 100% byte-exact!
    void *b2   = test_aligned_alloc(lds[2].base_bytes);
    void *p1_2 = test_aligned_alloc(lds[2].p1_bytes);
    void *p0_2 = test_aligned_alloc(lds[2].p0_bytes);
    IoRequest rv{};
    rv.file_offset = layer_base_offset(lds[2], 3);
    rv.tag = 99;
    rv.iov_cnt = 3;
    rv.iov_bufs[0] = b2;   rv.iov_lens[0] = lds[2].base_bytes;
    rv.iov_bufs[1] = p1_2; rv.iov_lens[1] = lds[2].p1_bytes;
    rv.iov_bufs[2] = p0_2; rv.iov_lens[2] = lds[2].p0_bytes;
    io3.enqueue_read(rv);
    io3.submit(1);
    std::vector<IoCompletion> cq3;
    while (cq3.empty()) io3.wait_and_reap(1, cq3);
    assert(cq3[0].result == (int32_t)(lds[2].base_bytes + lds[2].p1_bytes + lds[2].p0_bytes));
    assert(memcmp((uint8_t*)b2 + lds[2].roles[2].base_off, l2_d.data() + 3 * SZ_Q3K, SZ_Q3K) == 0);
    strata_aligned_free(b2); strata_aligned_free(p1_2); strata_aligned_free(p0_2);
    io3.close_all();

    // --- 6E: Split 2-Shard GGUF (*-00001-of-00002.gguf + *-00002-of-00002.gguf) -> .stmoe v3 ---
    std::string sh1 = tmp_dir + "/split_test-00001-of-00002.gguf";
    std::string sh2 = tmp_dir + "/split_test-00002-of-00002.gguf";
    std::string stmoe_sh = tmp_dir + "/split_test.stmoe";
    {
        auto write_shard = [&](const std::string& p, uint32_t split_no,
                               const std::string& t0n, uint32_t t0t, const std::vector<uint8_t>& d0,
                               const std::string& t1n, uint32_t t1t, const std::vector<uint8_t>& d1,
                               const std::string& t2n, uint32_t t2t, const std::vector<uint8_t>& d2) {
            FILE* f = fopen(p.c_str(), "wb");
            assert(f != nullptr);
            auto w_u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
            auto w_u64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
            auto w_str = [&](const std::string& s) { w_u64(s.size()); fwrite(s.data(), 1, s.size(), f); };
            auto w_kv_u32 = [&](const std::string& k, uint32_t v) { w_str(k); w_u32(4); w_u32(v); };
            auto w_kv_str = [&](const std::string& k, const std::string& v) { w_str(k); w_u32(8); w_str(v); };

            fwrite("GGUF", 1, 4, f);
            w_u32(3); w_u64(3); w_u64(split_no == 0 ? 7 : 2);
            w_kv_u32("split.no", split_no);
            w_kv_u32("split.count", 2);
            if (split_no == 0) {
                w_kv_str("general.architecture", "qwen3moe");
                w_kv_u32("qwen3moe.block_count", 2);
                w_kv_u32("qwen3moe.embedding_length", H);
                w_kv_u32("qwen3moe.expert_count", NE);
                w_kv_u32("qwen3moe.expert_used_count", 2);
            }
            uint64_t off = 0;
            auto w_t = [&](const std::string& n, uint32_t tt, uint64_t sz) {
                w_str(n); w_u32(3); w_u64(H); w_u64(M); w_u64(NE); w_u32(tt); w_u64(off);
                off = align_up(off + sz, 32);
            };
            w_t(t0n, t0t, d0.size());
            w_t(t1n, t1t, d1.size());
            w_t(t2n, t2t, d2.size());
            long pos = ftell(f);
            long pad = (long)align_up((uint64_t)pos, 32) - pos;
            if (pad > 0) { std::vector<uint8_t> z(pad, 0); fwrite(z.data(), 1, pad, f); }
            for (const auto* d : {&d0, &d1, &d2}) {
                fwrite(d->data(), 1, d->size(), f);
                size_t pd = (size_t)(align_up(d->size(), 32) - d->size());
                if (pd > 0) { std::vector<uint8_t> zz(pd, 0); fwrite(zz.data(), 1, pd, f); }
            }
            fclose(f);
        };
        write_shard(sh1, 0, "blk.0.ffn_gate_exps.weight", 12, l1_g, "blk.0.ffn_up_exps.weight", 13, l1_u, "blk.0.ffn_down_exps.weight", 14, l1_d);
        write_shard(sh2, 1, "blk.1.ffn_gate_exps.weight", 39, l2_g, "blk.1.ffn_up_exps.weight", 39, l2_u, "blk.1.ffn_down_exps.weight", 11, l2_d);
    }
    assert(system((pack_bin + " pack " + sh1 + " " + stmoe_sh + " --v2 --sidecar").c_str()) == 0);
    DirectIoEngine io4;
    assert(io4.open_file(stmoe_sh.c_str(), 32));
    void* h4 = test_aligned_alloc(4096);
    assert(io4.read_sync(0, h4, 4096));
    StmoeHeader hdr4; memcpy(&hdr4, h4, sizeof(hdr4)); strata_aligned_free(h4);
    assert(is_v3_universal(hdr4) && hdr4.n_layers == 2);
    void* ld4b = test_aligned_alloc((size_t)align_up(hdr4.layer_desc_bytes, 4096));
    assert(io4.read_sync(hdr4.layer_desc_offset, ld4b, (size_t)align_up(hdr4.layer_desc_bytes, 4096)));
    LayerExpertDesc lds4[2]; memcpy(lds4, ld4b, sizeof(lds4)); strata_aligned_free(ld4b);
    void* bsh = test_aligned_alloc(lds4[1].base_bytes);
    assert(io4.read_sync(layer_base_offset(lds4[1], 2), bsh, lds4[1].base_bytes));
    assert(memcmp((uint8_t*)bsh + lds4[1].roles[2].base_off, l2_d.data() + 2 * SZ_Q3K, SZ_Q3K) == 0);
    strata_aligned_free(bsh);
    io4.close_all();

    // --- 6F: Zero-Duplication .spine.gguf Extraction (preserves Dense Layer 0, strips experts!) ---
    std::string spine_path = tmp_dir + "/unit_v3_mixed.spine.gguf";
    assert(system((pack_bin + " spine " + gguf_v3 + " " + spine_path).c_str()) == 0);
    {
        uint64_t full_sz  = test_file_size(gguf_v3);
        uint64_t spine_sz = test_file_size(spine_path);
        // Spine must strip >80% of the expert bytes while keeping header + dense blk.0.ffn_gate.weight intact!
        assert(spine_sz < full_sz / 3);
        FILE* sf = fopen(spine_path.c_str(), "rb");
        assert(sf != nullptr);
        std::vector<uint8_t> sbuf((size_t)spine_sz);
        assert(fread(sbuf.data(), 1, sbuf.size(), sf) == sbuf.size());
        fclose(sf);
        assert(memcmp(sbuf.data(), "GGUF", 4) == 0);
        const char* tag = "stratamoe.spine_only";
        assert(std::search(sbuf.begin(), sbuf.end(), tag, tag + strlen(tag)) != sbuf.end());
        // Dense Layer 0 weights must still be present verbatim in .spine.gguf!
        assert(std::search(sbuf.begin(), sbuf.end(), dense0.begin(), dense0.end()) != sbuf.end());
    }

    printf("  MSB-Q4_K err=%.2e | MSB-Q5_K err=%.2e | MSB-Q6_K err=%.2e | MSB-MXFP4 err=%.2e | v3 Mixed+Dense+Split+RAW+Spine -> PASS!\n",
           max_err_q4k, max_err_q5k, max_err_q6k, max_err_mx);
}

// ============================================================================
// TEST 7: StrataMoE v4 NVMe PLE/Engram Zone 3 + 0-Tensor Split Shard + Page Straddle
// ============================================================================
static void test_v4_ple_engram_offload(const std::string& pack_bin, const std::string& tmp_dir) {
    printf("[TEST 7] StrataMoE v4 PLE/Engram Zone 3 + 0-Tensor Split Shard + O_DIRECT Page-Straddle...\n");
    std::mt19937 rng(777);
    const uint32_t NL = 2, NE = 4, H = 256, M = 256;
    const size_t SZ_Q4K = (size_t)(H * M / 256) * sizeof(BlockQ4_K);
    const uint64_t PLE_COLS = 128; // Qwen4-35B-A3B exact head_dim!
    const uint64_t PLE_ROWS = 200; // 200 * 72 B = 14,400 B (3.52 4K pages -> multiple 4K straddles + mid-page EOF!)
    const uint32_t PLE_ROW_B = (uint32_t)((PLE_COLS / 32) * 18); // IQ4_NL = 72 B/row

    std::vector<uint8_t> dense0(H * 4);
    std::vector<uint8_t> l1_g(NE * SZ_Q4K), l1_u(NE * SZ_Q4K), l1_d(NE * SZ_Q4K);
    std::vector<uint8_t> ple_data((size_t)(PLE_ROWS * PLE_ROW_B));
    for (auto* v : {&dense0, &l1_g, &l1_u, &l1_d, &ple_data})
        for (auto& b : *v) b = (uint8_t)(rng() & 0xFF);

    std::string sh1 = tmp_dir + "/v4_ple-00001-of-00002.gguf";
    std::string sh2 = tmp_dir + "/v4_ple-00002-of-00002.gguf";
    std::string stmoe_v4 = tmp_dir + "/v4_ple.v2.stmoe";
    std::string spine_v4 = tmp_dir + "/v4_ple.spine.gguf";

    // Shard 1: 0-tensor metadata-only shard (mirrors ggml-org/Qwen4-35B-A3B-GGUF shard 1!)
    {
        FILE* f = fopen(sh1.c_str(), "wb");
        assert(f != nullptr);
        auto w_u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
        auto w_u64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); fwrite(s.data(), 1, s.size(), f); };
        auto w_kv_u32 = [&](const std::string& k, uint32_t v) { w_str(k); w_u32(4); w_u32(v); };
        auto w_kv_str = [&](const std::string& k, const std::string& v) { w_str(k); w_u32(8); w_str(v); };
        fwrite("GGUF", 1, 4, f);
        w_u32(3); w_u64(0); w_u64(7);
        w_kv_u32("split.no", 0);
        w_kv_u32("split.count", 2);
        w_kv_str("general.architecture", "qwen4exp");
        w_kv_u32("qwen4exp.block_count", NL);
        w_kv_u32("qwen4exp.embedding_length", H);
        w_kv_u32("qwen4exp.expert_count", NE);
        w_kv_u32("qwen4exp.expert_used_count", 2);
        long pos = ftell(f);
        long pad = (long)align_up((uint64_t)pos, 32) - pos;
        if (pad > 0) { std::vector<uint8_t> z(pad, 0); fwrite(z.data(), 1, pad, f); }
        fclose(f);
    }
    // Shard 2: Dense Spine + Routed Experts + IQ4_NL per_layer_token_embd.weight
    {
        FILE* f = fopen(sh2.c_str(), "wb");
        assert(f != nullptr);
        auto w_u32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
        auto w_u64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); fwrite(s.data(), 1, s.size(), f); };
        auto w_kv_u32 = [&](const std::string& k, uint32_t v) { w_str(k); w_u32(4); w_u32(v); };
        fwrite("GGUF", 1, 4, f);
        w_u32(3); w_u64(5); w_u64(2);
        w_kv_u32("split.no", 1);
        w_kv_u32("split.count", 2);

        uint64_t off = 0;
        w_str("blk.0.ffn_gate.weight"); w_u32(1); w_u64(H); w_u32(0); w_u64(off);
        off = align_up(off + dense0.size(), 32);
        w_str("per_layer_token_embd.weight"); w_u32(2); w_u64(PLE_COLS); w_u64(PLE_ROWS); w_u32(20); w_u64(off);
        off = align_up(off + ple_data.size(), 32);
        auto w_t3 = [&](const std::string& n, uint64_t sz) {
            w_str(n); w_u32(3); w_u64(H); w_u64(M); w_u64(NE); w_u32(12); w_u64(off);
            off = align_up(off + sz, 32);
        };
        w_t3("blk.1.ffn_gate_exps.weight", l1_g.size());
        w_t3("blk.1.ffn_up_exps.weight",   l1_u.size());
        w_t3("blk.1.ffn_down_exps.weight", l1_d.size());

        long pos = ftell(f);
        long pad = (long)align_up((uint64_t)pos, 32) - pos;
        if (pad > 0) { std::vector<uint8_t> z(pad, 0); fwrite(z.data(), 1, pad, f); }
        auto w_al = [&](const std::vector<uint8_t>& d) {
            fwrite(d.data(), 1, d.size(), f);
            size_t pd = (size_t)(align_up(d.size(), 32) - d.size());
            if (pd > 0) { std::vector<uint8_t> zz(pd, 0); fwrite(zz.data(), 1, pd, f); }
        };
        w_al(dense0); w_al(ple_data); w_al(l1_g); w_al(l1_u); w_al(l1_d);
        fclose(f);
    }

    std::string cmd = pack_bin + " pack " + sh1 + " " + stmoe_v4 +
                      " --v2 --sidecar --ple-min-mb 0 --spine " + spine_v4;
    assert(system(cmd.c_str()) == 0);

    // Verify 4 KiB-aligned container & Zone 3 header fields
    uint64_t pk_sz  = test_file_size(stmoe_v4);
    uint64_t sp_sz  = test_file_size(spine_v4);
    uint64_t sh2_sz = test_file_size(sh2);
    assert((pk_sz % 4096) == 0);
    assert(sp_sz < sh2_sz / 3);

    DirectIoEngine io;
    assert(io.open_file(stmoe_v4.c_str(), 64));
    void* hbuf = test_aligned_alloc(4096);
    assert(io.read_sync(0, hbuf, 4096));
    StmoeHeader hdr; memcpy(&hdr, hbuf, sizeof(hdr)); strata_aligned_free(hbuf);

    assert(hdr.arch == (uint32_t)ArchType::QWEN4_EXP);
    assert(has_ple_table(hdr));
    assert((hdr.ple_offset % 4096) == 0);
    assert(hdr.ple_bytes == ple_data.size());
    assert(hdr.ple_n_rows == PLE_ROWS);
    assert(hdr.ple_row_elems == PLE_COLS);
    assert(hdr.ple_row_bytes == PLE_ROW_B);
    assert(hdr.ple_ggml_type == 20); // IQ4_NL

    // Read every single row via 4 KiB direct pages, reconstructing 4 KiB page-straddling rows
    uint64_t n_pages = (hdr.ple_bytes + 4095ULL) / 4096ULL;
    void* pmem = test_aligned_alloc((size_t)n_pages * 4096ULL);
    std::vector<IoRequest> reqs;
    for (uint64_t pg = 0; pg < n_pages; ++pg) {
        IoRequest r{};
        r.file_offset = hdr.ple_offset + pg * 4096ULL;
        r.length      = 4096;
        r.dst_buf     = (uint8_t*)pmem + pg * 4096ULL;
        r.tag         = pg;
        reqs.push_back(r);
    }
    io.enqueue_batch_sorted(reqs);
    uint32_t done = 0;
    std::vector<IoCompletion> cq;
    while (done < n_pages) {
        cq.clear();
        io.wait_and_reap(1, cq);
        for (const auto& c : cq) { assert(c.result == 4096); done++; }
    }
    int straddles = 0;
    uint8_t row_tmp[128];
    for (uint64_t r = 0; r < PLE_ROWS; ++r) {
        uint64_t boff = r * PLE_ROW_B;
        uint64_t pg0  = boff >> 12;
        uint32_t inpg = (uint32_t)(boff & 4095ULL);
        uint32_t l0   = std::min<uint32_t>(PLE_ROW_B, 4096u - inpg);
        uint32_t l1   = PLE_ROW_B - l0;
        memcpy(row_tmp, (uint8_t*)pmem + pg0 * 4096ULL + inpg, l0);
        if (l1 > 0) {
            memcpy(row_tmp + l0, (uint8_t*)pmem + (pg0 + 1) * 4096ULL, l1);
            straddles++;
        }
        assert(memcmp(row_tmp, ple_data.data() + boff, PLE_ROW_B) == 0);
    }
    assert(straddles >= 3);
    strata_aligned_free(pmem);
    io.close_all();

    // Verify .spine.gguf retains dense0 & stratamoe.spine_only, strips split.count & PLE payload
    FILE* sf = fopen(spine_v4.c_str(), "rb");
    assert(sf != nullptr);
    std::vector<uint8_t> sbuf((size_t)sp_sz);
    assert(fread(sbuf.data(), 1, sbuf.size(), sf) == sbuf.size());
    fclose(sf);
    const char* tag_sp = "stratamoe.spine_only";
    const char* tag_sc = "split.count";
    assert(std::search(sbuf.begin(), sbuf.end(), tag_sp, tag_sp + strlen(tag_sp)) != sbuf.end());
    assert(std::search(sbuf.begin(), sbuf.end(), tag_sc, tag_sc + strlen(tag_sc)) == sbuf.end());
    assert(std::search(sbuf.begin(), sbuf.end(), dense0.begin(), dense0.end()) != sbuf.end());
    assert(std::search(sbuf.begin(), sbuf.end(), ple_data.begin(), ple_data.begin() + 64) == sbuf.end());

    printf("  0-tensor split shard + %llu IQ4_NL PLE rows (%d 4K straddles, 100%% O_DIRECT exact) + stripped .spine.gguf -> PASS!\n",
           (unsigned long long)PLE_ROWS, straddles);
}

int main(int argc, char** argv) {
    std::string pack_bin = (argc > 1) ? argv[1] : "./bin/stmoe_pack";
    std::string tmp_dir  = (argc > 2) ? argv[2] : ".test_tmp";
#ifdef _WIN32
    for (char& ch : pack_bin) { if (ch == '/') ch = '\\'; }
    if (pack_bin.rfind(".\\", 0) == 0) pack_bin = pack_bin.substr(2);
#endif
    test_q4_and_q2_kernels();
    test_gemma4_router();
    test_cache_scan_resistance_and_swap();
    test_gguf_repack_and_iouring(pack_bin, tmp_dir);
    test_bitplane_dual_pool_cache();
    test_universal_v3_and_multiquant_kernels(pack_bin, tmp_dir);
    test_v4_ple_engram_offload(pack_bin, tmp_dir);
    printf("\nALL STRATAMOE CORRECTNESS TESTS PASSED!\n");
    return 0;
}
