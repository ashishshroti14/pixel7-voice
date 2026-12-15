#include <arm_neon.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

namespace {

bool pin_to_big_mid_cores(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);
    return sched_setaffinity(0, sizeof(cpuset), &cpuset) == 0;
}

long read_vm_hwm_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            return std::atol(line.c_str() + 6);
        }
    }
    return -1;
}

double bench_sdot_on_core(int core_id, int iters) {
    pin_to_big_mid_cores(core_id);
    constexpr int K = 4096;
    alignas(64) int8_t a[K];
    alignas(64) int8_t b[K];
    for (int i = 0; i < K; ++i) {
        a[i] = static_cast<int8_t>((i * 7) % 127 - 63);
        b[i] = static_cast<int8_t>((i * 13) % 127 - 63);
    }

    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < K; i += 64) {
            acc0 = vdotq_s32(acc0, vld1q_s8(a + i + 0),  vld1q_s8(b + i + 0));
            acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
            acc2 = vdotq_s32(acc2, vld1q_s8(a + i + 32), vld1q_s8(b + i + 32));
            acc3 = vdotq_s32(acc3, vld1q_s8(a + i + 48), vld1q_s8(b + i + 48));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    volatile int32_t sink = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
    (void)sink;

    double sec = std::chrono::duration<double>(t1 - t0).count();
    // 2 ops (mul+add) per element * K * iters
    return (2.0 * static_cast<double>(K) * static_cast<double>(iters)) / (sec * 1e9);
}

double bench_fp16_on_core(int core_id, int iters) {
    pin_to_big_mid_cores(core_id);
    constexpr int K = 2048;
    alignas(64) __fp16 a[K];
    alignas(64) __fp16 b[K];
    for (int i = 0; i < K; ++i) {
        a[i] = static_cast<__fp16>(0.01f * (i % 17));
        b[i] = static_cast<__fp16>(0.02f * (i % 13));
    }

    float16x8_t acc0 = vdupq_n_f16(0);
    float16x8_t acc1 = vdupq_n_f16(0);
    float16x8_t acc2 = vdupq_n_f16(0);
    float16x8_t acc3 = vdupq_n_f16(0);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < K; i += 32) {
            acc0 = vfmaq_f16(acc0, vld1q_f16(a + i + 0),  vld1q_f16(b + i + 0));
            acc1 = vfmaq_f16(acc1, vld1q_f16(a + i + 8),  vld1q_f16(b + i + 8));
            acc2 = vfmaq_f16(acc2, vld1q_f16(a + i + 16), vld1q_f16(b + i + 16));
            acc3 = vfmaq_f16(acc3, vld1q_f16(a + i + 24), vld1q_f16(b + i + 24));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    float16x8_t sum = vaddq_f16(vaddq_f16(acc0, acc1), vaddq_f16(acc2, acc3));
    volatile float sink = static_cast<float>(vgetq_lane_f16(sum, 0));
    (void)sink;

    double sec = std::chrono::duration<double>(t1 - t0).count();
    return (2.0 * static_cast<double>(K) * static_cast<double>(iters)) / (sec * 1e9);
}

}  // namespace

int main() {
    std::printf("=== Tensor G2 ARMv8.2-A (+dotprod+fp16) Silicon Probe ===\n");
    const int cores[] = {0, 4, 6};  // A55, A78, X1
    const char* names[] = {"cpu0 (A55)", "cpu4 (A78)", "cpu6 (X1 )"};
    for (int i = 0; i < 3; ++i) {
        double sdot_gops = bench_sdot_on_core(cores[i], 30000);
        double fp16_gflops = bench_fp16_on_core(cores[i], 30000);
        std::printf("  %s: INT8 sdot = %6.2f GOPS | FP16 fmla = %6.2f GFLOPS\n",
                    names[i], sdot_gops, fp16_gflops);
    }

    // 4-thread aggregate on cpu4..7 (2x A78 + 2x X1)
    double gops[4] = {};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() { gops[t] = bench_sdot_on_core(4 + t, 40000); });
    }
    for (auto& th : threads) th.join();
    double total = gops[0] + gops[1] + gops[2] + gops[3];
    std::printf("  4-core (cpu4..7) INT8 sdot aggregate: %.2f GOPS (A78=%.1f,%.1f X1=%.1f,%.1f)\n",
                total, gops[0], gops[1], gops[2], gops[3]);
    std::printf("  VmHWM: %ld kB\n", read_vm_hwm_kb());
    return 0;
}
