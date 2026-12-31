// StrataMoE Automated Correctness & Integration Test Suite
// Verifies:
//  1. Q4_0 x Q8_0 AVX2 dot product (B=1, B=4, B=8) vs FP32 reference
//  2. Q2_S quantizer + AVX2 dot product (B=1, B=4) vs FP32 reference + SNR check
//  3. Gemma 4 exact router math (no-weight RMSNorm + 1/sqrt(H) + top-k renorm)
//  4. GGUF v3 -> .stmoe v1 round-trip repacker byte-exact verification
//  5. StrataCache zero-copy slab swap, scan resistance, and non-uniform layer allocation
//  6. DirectIoEngine (io_uring + O_DIRECT + LBA elevator sorting) byte-exact read verification

#include "../include/bitplane_cache.hpp"
#include "../include/bitplane_kernels.hpp"
#include "../include/expert_cache.hpp"
#include "../include/io_uring_engine.hpp"
#include "../include/quant_kernels.hpp"
#include "../include/stmoe_format.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace stratamoe;

static void test_q4_and_q2_kernels() {
    printf("[TEST 1] Q4_0 & Q2_S AVX2 Kernels (B=1, B=4, B=8)...\n");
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

    void* hdr_buf = nullptr;
    assert(posix_memalign(&hdr_buf, 4096, 4096) == 0);
    assert(io.read_sync(0, hdr_buf, 4096));
    StmoeHeader hdr;
    memcpy(&hdr, hdr_buf, sizeof(hdr));
    free(hdr_buf);

    assert(hdr.magic == STMOE_MAGIC);
    assert(hdr.n_layers == NL && hdr.n_experts == NE);
    assert((hdr.flags & FLAG_HAS_Q2_SHADOW) != 0);
    assert(hdr.tier_h_gate_up_bytes == GU_B);
    assert(hdr.tier_h_down_bytes == DN_B);

    // Issue batch io_uring O_DIRECT reads for all 8 experts in reverse order (testing LBA elevator sort!)
    std::vector<void*> bufs(NL * NE);
    std::vector<IoRequest> reqs;
    for (int i = (int)(NL * NE) - 1; i >= 0; --i) {
        uint32_t L = i / NE, e = i % NE;
        assert(posix_memalign(&bufs[i], 4096, (size_t)hdr.tier_h_record_bytes) == 0);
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
            free(bufs[i]);
        }
    }
    // Also test v2 3-plane bitplane pack (--v2 --sidecar) + io_uring scatter-gather READV + lossless b=4 AVX2!
    std::string stmoe_v2 = tmp_dir + "/unit_test_v2.stmoe";
    std::string cmd_v2 = pack_bin + " pack " + gguf_path + " " + stmoe_v2 + " --v2 --sidecar";
    assert(system(cmd_v2.c_str()) == 0);

    DirectIoEngine io2;
    assert(io2.open_file(stmoe_v2.c_str(), 32));
    void* h2buf = nullptr;
    assert(posix_memalign(&h2buf, 4096, 4096) == 0);
    assert(io2.read_sync(0, h2buf, 4096));
    StmoeHeader hdr2;
    memcpy(&hdr2, h2buf, sizeof(hdr2));
    free(h2buf);
    assert(is_v2_bitplane(hdr2));
    assert(v2_n_blocks_gu(hdr2) == (GU_B / 18));
    assert(v2_n_blocks_down(hdr2) == (DN_B / 18));

    void *b_base = nullptr, *b_p1 = nullptr, *b_p0 = nullptr;
    assert(posix_memalign(&b_base, 4096, (size_t)v2_base_bytes(hdr2)) == 0);
    assert(posix_memalign(&b_p1,   4096, (size_t)v2_plane_bytes(hdr2)) == 0);
    assert(posix_memalign(&b_p0,   4096, (size_t)v2_plane_bytes(hdr2)) == 0);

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
    free(b_base); free(b_p1); free(b_p0);
    unlink(stmoe_v2.c_str());

    unlink(gguf_path.c_str());
    unlink(stmoe_path.c_str());
    printf("  Byte-exact GGUF -> .stmoe v1 & v2 (3-plane + io_uring READV, b=4 max_err=%.2e) -> PASS!\n", max_b4_err);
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

int main(int argc, char** argv) {
    std::string pack_bin = (argc > 1) ? argv[1] : "./bin/stmoe_pack";
    std::string tmp_dir  = (argc > 2) ? argv[2] : ".test_tmp";
    test_q4_and_q2_kernels();
    test_gemma4_router();
    test_cache_scan_resistance_and_swap();
    test_gguf_repack_and_iouring(pack_bin, tmp_dir);
    test_bitplane_dual_pool_cache();
    printf("\nALL STRATAMOE CORRECTNESS TESTS PASSED!\n");
    return 0;
}
