#include "kernels_neon.h"
#include "thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

void ref_matmul(const std::vector<float>& W, const std::vector<float>& X,
                const std::vector<float>& bias, int M, int N, int K, std::vector<float>& Y) {
    Y.assign(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = bias.empty() ? 0.0 : bias[n];
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(X[m * K + k]) * W[n * K + k];
            }
            Y[m * N + n] = static_cast<float>(acc);
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    pv::ThreadPool pool(4, true);

    // 1. Test GEMV & GEMM Q8_0 and Q4_0 vs FP32 reference (Moonshine medium FFN dims: 2560 x 640)
    const int N = 2560, K = 640;
    std::vector<float> W(static_cast<size_t>(N) * K);
    std::vector<float> bias(N);
    for (auto& v : W) v = dist(rng);
    for (auto& v : bias) v = dist(rng) * 0.1f;

    const int nb = K / pv::kQuantBlock;
    const int ntiles = N / 4;
    std::vector<uint16_t> q8_sc(static_cast<size_t>(ntiles) * nb * 4);
    std::vector<int8_t> q8_qs(static_cast<size_t>(ntiles) * nb * 128);
    pv::pack_q8_0(W.data(), N, K, q8_sc.data(), q8_qs.data());
    pv::PackedQ8Matrix m_q8{N, K, q8_sc.data(), q8_qs.data(), bias.data()};

    std::vector<uint16_t> q4_sc(static_cast<size_t>(ntiles) * nb * 4);
    std::vector<uint8_t> q4_qs(static_cast<size_t>(ntiles) * nb * 64);
    pv::pack_q4_0(W.data(), N, K, q4_sc.data(), q4_qs.data());
    pv::PackedQ4Matrix m_q4{N, K, q4_sc.data(), q4_qs.data(), bias.data()};

    std::vector<uint16_t> k4x4_sc(static_cast<size_t>(ntiles) * nb * 4);
    std::vector<uint8_t> k4x4_qs(static_cast<size_t>(ntiles) * nb * 64);
    pv::pack_q4_0_k4x4(W.data(), N, K, k4x4_sc.data(), k4x4_qs.data());
    pv::PackedQ4Matrix m_k4x4{N, K, k4x4_sc.data(), k4x4_qs.data(), bias.data()};

    // Test M=1 (decoder step GEMV), M=13 (tail), and M=48 (multi-panel MC=32 + 16)
    for (int M : {1, 13, 48}) {
        std::vector<float> X(static_cast<size_t>(M) * K);
        for (auto& v : X) v = dist(rng);
        std::vector<float> ref_Y;
        ref_matmul(W, X, bias, M, N, K, ref_Y);

        std::vector<float> x_sc(static_cast<size_t>(M) * nb);
        std::vector<int8_t> x_qs(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; ++m) {
            pv::quantize_row_q8_0(X.data() + m * K, K, x_sc.data() + m * nb, x_qs.data() + m * K);
        }

        std::vector<float> out_q8(static_cast<size_t>(M) * N);
        std::vector<float> out_q4(static_cast<size_t>(M) * N);
        std::vector<float> out_k4x4(static_cast<size_t>(M) * N);
        pv::gemm_q8_0(m_q8, x_sc.data(), x_qs.data(), M, out_q8.data(), &pool);
        pv::gemm_q4_0(m_q4, x_sc.data(), x_qs.data(), M, out_q4.data(), &pool);
        if (M == 1) {
            pv::gemv_q4_0_k4x4(m_k4x4, pv::QuantActQ8{x_sc.data(), x_qs.data()}, out_k4x4.data(), &pool);
        } else {
            pv::gemm_q4_0_k4x4(m_k4x4, x_sc.data(), x_qs.data(), M, out_k4x4.data(), &pool);
        }

        double sim8 = cosine_sim(ref_Y, out_q8);
        double sim4 = cosine_sim(ref_Y, out_q4);
        double sim_k4x4 = cosine_sim(ref_Y, out_k4x4);
        std::printf("[M=%2d] Q8_0=%.6f | Q4_0=%.6f | Q4_0_K4X4=%.6f\n", M, sim8, sim4, sim_k4x4);
        if (sim8 < 0.9995 || sim4 < 0.990 || sim_k4x4 < 0.995) {
            std::fprintf(stderr, "FAIL: accuracy below threshold!\n");
            return 1;
        }
        if (M == 1) {
            pv::QuantActQ8 x1{x_sc.data(), x_qs.data()};
            int arg8 = pv::gemv_argmax_q8_0(m_q8, x1, &pool);
            int arg4 = pv::gemv_argmax_q4_0(m_q4, x1, &pool);
            int ref_arg8 = static_cast<int>(std::max_element(out_q8.begin(), out_q8.end()) - out_q8.begin());
            int ref_arg4 = static_cast<int>(std::max_element(out_q4.begin(), out_q4.end()) - out_q4.begin());
            std::printf("[Argmax] Q8_0=%d (ref=%d) | Q4_0=%d (ref=%d)\n", arg8, ref_arg8, arg4, ref_arg4);
            if (arg8 != ref_arg8 || arg4 != ref_arg4) {
                std::fprintf(stderr, "FAIL: fused gemv_argmax mismatch!\n");
                return 1;
            }
        }
    }

    // 2. Test Fused RMSNorm + Q8_0 quantize vs two-step reference
    {
        std::vector<float> x(K), gamma(K), ref_norm(K);
        for (auto& v : x) v = dist(rng);
        for (auto& v : gamma) v = 1.0f + 0.1f * dist(rng);
        pv::rmsnorm_f32(x.data(), gamma.data(), 1e-5f, K, ref_norm.data());

        std::vector<float> sc_ref(nb), sc_fused(nb);
        std::vector<int8_t> q_ref(K), q_fused(K);
        pv::quantize_row_q8_0(ref_norm.data(), K, sc_ref.data(), q_ref.data());
        pv::rmsnorm_quantize_q8_0(x.data(), gamma.data(), 1e-5f, K, sc_fused.data(), q_fused.data());

        int max_diff = 0;
        for (int i = 0; i < K; ++i) max_diff = std::max(max_diff, std::abs(q_ref[i] - q_fused[i]));
        std::printf("[RMSNorm+Q8] max_int8_diff=%d\n", max_diff);
        if (max_diff > 1) {
            std::fprintf(stderr, "FAIL: fused RMSNorm mismatch!\n");
            return 1;
        }
    }

    // 3. Test SDPA FP16 decode vs FP32 reference
    {
        const int kv_len = 128, hd = 64;
        std::vector<float> q(hd), K_f32(kv_len * hd), V_f32(kv_len * hd);
        for (auto& v : q) v = dist(rng);
        for (auto& v : K_f32) v = dist(rng);
        for (auto& v : V_f32) v = dist(rng);
        std::vector<uint16_t> K_f16(kv_len * hd), V_f16(kv_len * hd);
        pv::f32_to_f16_vec(K_f32.data(), K_f16.data(), kv_len * hd);
        pv::f32_to_f16_vec(V_f32.data(), V_f16.data(), kv_len * hd);

        std::vector<float> out_f16(hd), scratch(kv_len), ref_out(hd, 0.0f), scores(kv_len);
        float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        pv::sdpa_decode_fp16(q.data(), K_f16.data(), V_f16.data(), kv_len, hd, scale, out_f16.data(), scratch.data());

        for (int t = 0; t < kv_len; ++t) {
            float d = 0.0f;
            for (int j = 0; j < hd; ++j) d += q[j] * K_f32[t * hd + j];
            scores[t] = d * scale;
        }
        pv::softmax_f32(scores.data(), kv_len);
        for (int t = 0; t < kv_len; ++t)
            for (int j = 0; j < hd; ++j) ref_out[j] += scores[t] * V_f32[t * hd + j];

        double sim = cosine_sim(ref_out, out_f16);
        std::printf("[SDPA FP16] cos_sim=%.6f\n", sim);
        if (sim < 0.9995) {
            std::fprintf(stderr, "FAIL: SDPA FP16 accuracy!\n");
            return 1;
        }
    }

    // 4. Micro-benchmark Q8_0 vs Q4_0 GEMV (M=1) and GEMM (M=16) on Tensor G2 cpu4..7
    {
        std::vector<float> X(16 * K, 0.25f);
        std::vector<float> x_sc(16 * nb);
        std::vector<int8_t> x_qs(16 * K);
        for (int m = 0; m < 16; ++m) pv::quantize_row_q8_0(X.data() + m * K, K, x_sc.data() + m * nb, x_qs.data() + m * K);
        std::vector<float> Y(16 * N);

        auto bench = [&](const char* label, int M, int iters, auto&& fn) {
            for (int i = 0; i < 10; ++i) fn();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            double gops = (2.0 * M * N * K) / (us * 1e3);
            std::printf("  %-18s: %7.1f us (%6.2f GOPS)\n", label, us, gops);
        };

        std::printf("=== Tensor G2 (cpu4..7) Kernel Micro-Benchmarks [2560x640] ===\n");
        bench("GEMV Q8_0 (M=1)", 1, 500, [&]() { pv::gemm_q8_0(m_q8, x_sc.data(), x_qs.data(), 1, Y.data(), &pool); });
        bench("GEMV Q4_0 (M=1)", 1, 500, [&]() { pv::gemm_q4_0(m_q4, x_sc.data(), x_qs.data(), 1, Y.data(), &pool); });
        bench("GEMV K4X4 (M=1)", 1, 500, [&]() { pv::gemv_q4_0_k4x4(m_k4x4, pv::QuantActQ8{x_sc.data(), x_qs.data()}, Y.data(), &pool); });
        bench("GEMM Q8_0 (M=16)", 16, 100, [&]() { pv::gemm_q8_0(m_q8, x_sc.data(), x_qs.data(), 16, Y.data(), &pool); });
        bench("GEMM Q4_0 (M=16)", 16, 100, [&]() { pv::gemm_q4_0(m_q4, x_sc.data(), x_qs.data(), 16, Y.data(), &pool); });
        bench("GEMM K4X4 (M=16)", 16, 100, [&]() { pv::gemm_q4_0_k4x4(m_k4x4, x_sc.data(), x_qs.data(), 16, Y.data(), &pool); });
    }

    // 5. Parakeet FFN micro-benchmarks [4096x1024, M=96] & [1024x4096, M=48] (KC=1024 L1D anti-aliasing test!)
    for (auto [BN, BK, BM] : {std::tuple<int,int,int>{4096, 1024, 96}, std::tuple<int,int,int>{1024, 4096, 48}}) {
        const int bnb = BK / pv::kQuantBlock;
        const int bnt = BN / 4;
        std::vector<float> Wb(static_cast<size_t>(BN) * BK, 0.1f);
        std::vector<uint16_t> s4(static_cast<size_t>(bnt) * bnb * 4), sk(static_cast<size_t>(bnt) * bnb * 4);
        std::vector<uint8_t> q4(static_cast<size_t>(bnt) * bnb * 64), qk(static_cast<size_t>(bnt) * bnb * 64);
        pv::pack_q4_0(Wb.data(), BN, BK, s4.data(), q4.data());
        pv::pack_q4_0_k4x4(Wb.data(), BN, BK, sk.data(), qk.data());
        pv::PackedQ4Matrix m4{BN, BK, s4.data(), q4.data(), nullptr};
        pv::PackedQ4Matrix mk{BN, BK, sk.data(), qk.data(), nullptr};
        std::vector<float> Xb(static_cast<size_t>(BM) * BK, 0.25f), xsc(static_cast<size_t>(BM) * bnb), Yb(static_cast<size_t>(BM) * BN);
        std::vector<int8_t> xqs(static_cast<size_t>(BM) * BK);
        for (int m = 0; m < BM; ++m) pv::quantize_row_q8_0(Xb.data() + m * BK, BK, xsc.data() + m * bnb, xqs.data() + m * BK);

        auto bench_big = [&](const char* label, int iters, auto&& fn) {
            for (int i = 0; i < 4; ++i) fn();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            double gops = (2.0 * BM * BN * BK) / (us * 1e3);
            std::printf("  %-18s: %7.1f us (%6.2f GOPS)\n", label, us, gops);
        };
        std::printf("=== Parakeet FFN [%dx%d, M=%d] ===\n", BN, BK, BM);
        bench_big("GEMM Q4_0", 25, [&]() { pv::gemm_q4_0(m4, xsc.data(), xqs.data(), BM, Yb.data(), &pool); });
        bench_big("GEMM Q4_0_K4X4", 25, [&]() { pv::gemm_q4_0_k4x4(mk, xsc.data(), xqs.data(), BM, Yb.data(), &pool); });
    }

    std::printf("ALL KERNEL TESTS PASSED!\n");
    return 0;
}
