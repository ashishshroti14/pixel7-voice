#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace pv {

// Ultra-low-latency 4-thread compute pool specifically tuned for Google Tensor G2 (GS201):
//   tid 0 -> cpu7 (Cortex-X1 @ 2.85 GHz, 4x 128-bit NEON, 1 MB L2)
//   tid 1 -> cpu6 (Cortex-X1 @ 2.85 GHz, 4x 128-bit NEON, 1 MB L2)
//   tid 2 -> cpu5 (Cortex-A78 @ 2.35 GHz, 2x 128-bit NEON, 512 KB L2)
//   tid 3 -> cpu4 (Cortex-A78 @ 2.35 GHz, 2x 128-bit NEON, 512 KB L2)
//
// Tensor G2-specific optimizations:
// - 64-byte cache-line isolation between epoch_, remaining_, sleeping_count_, and next_idx
//   eliminating X1 <-> A78 L3 cache-line bouncing on every barrier.
// - Zero std::function heap/indirection overhead (raw fn ptr + ctx).
// - Asymmetric tapered chunk stealing: Cortex-X1 cores take 2x-3x wider chunks while
//   2.4x slower Cortex-A78 cores take fine tail chunks so X1 never stalls waiting on A78.
class ThreadPool {
public:
    explicit ThreadPool(int num_threads = 4, bool pin_big_mid = true);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    template <typename Fn>
    void parallel_for(int total, int grain, Fn&& fn) {
        if (total <= grain || workers_.empty()) {
            fn(0, total);
            return;
        }
        struct Context {
            alignas(64) std::atomic<int> next_idx{0};
            int total;
            int grain;
            bool asymmetric;
            std::atomic<int>* x1_scale_pct;
            std::remove_reference_t<Fn>* fn;
        };
        Context ctx;
        ctx.total = total;
        ctx.grain = grain > 0 ? grain : 1;
        ctx.asymmetric = pin_big_mid_ && (num_threads_ == 4);
        ctx.x1_scale_pct = &x1_scale_pct_;
        ctx.fn = &fn;

        auto thunk = [](void* raw, int tid) {
            auto* c = static_cast<Context*>(raw);
            const int tot = c->total;
            const int g = c->grain;
            const bool is_x1 = (!c->asymmetric) || (tid < 2);
            const int a78_g = (g >= 2) ? (g >> 1) : 1;
            const int scale_pct = c->x1_scale_pct->load(std::memory_order_relaxed);
            const int x1_max = std::max(g, (g * scale_pct) / 100);
            int done_items = 0;
            while (true) {
                int cur = c->next_idx.load(std::memory_order_relaxed);
                if (cur >= tot) break;
                int rem = tot - cur;
                int chunk;
                if (is_x1) {
                    chunk = rem / 4;
                    if (chunk < g) chunk = g;
                    if (chunk > x1_max) chunk = x1_max;
                } else {
                    chunk = (rem > g * 6) ? g : a78_g;
                }
                int start = c->next_idx.fetch_add(chunk, std::memory_order_relaxed);
                if (start >= tot) break;
                int end = start + chunk;
                if (end > tot) end = tot;
                (*(c->fn))(start, end);
                done_items += (end - start);
            }
            // Adaptive thermal feedback: if X1 completes <= A78's share (throttled), smoothly dial back x1_max!
            if (c->asymmetric && tid == 0 && tot >= g * 12) {
                int share_pct = (done_items * 100) / tot;
                // Cool X1 handles ~33-38% per X1 core -> scale 250%; throttled X1 handles ~22% -> scale 125%
                int target = (share_pct >= 32) ? 250 : ((share_pct >= 26) ? 180 : 120);
                int prev = c->x1_scale_pct->load(std::memory_order_relaxed);
                c->x1_scale_pct->store((prev * 7 + target) / 8, std::memory_order_relaxed);
            }
        };
        dispatch(thunk, &ctx);
    }

    // Hint that no inference is imminent (between audio chunks) -> workers sleep immediately, saving battery!
    void hint_idle() { idle_hint_.store(true, std::memory_order_release); }

    int num_threads() const { return num_threads_; }

private:
    using TaskFn = void (*)(void*, int);

    void dispatch(TaskFn fn, void* ctx);
    void worker_loop(int worker_idx, int cluster_mask);
    static void pin_current_thread_mask(uint32_t cpu_mask);

    int num_threads_;
    bool pin_big_mid_;
    std::vector<std::thread> workers_;

    alignas(64) TaskFn active_fn_ = nullptr;
    void* active_ctx_ = nullptr;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> sleeping_count_{0};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<bool> idle_hint_{false};
    alignas(64) std::atomic<int> x1_scale_pct_{220};

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
};

}  // namespace pv
