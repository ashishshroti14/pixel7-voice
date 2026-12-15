#include "thread_pool.h"

#include <chrono>
#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#endif

namespace pv {

namespace {

inline void cpu_yield() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline uint64_t read_timer_ticks() {
#if defined(__aarch64__)
    uint64_t v = 0;
    __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
}

inline uint64_t timer_ticks_for_us(uint64_t us) {
#if defined(__aarch64__)
    uint64_t freq = 0;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq == 0) freq = 24576000ULL;  // Tensor G2 24.576 MHz arch timer fallback
    return (freq * us) / 1000000ULL;
#else
    return us;
#endif
}

// Tensor G2 2-core cluster masks:
//   tid 0, 1 -> {cpu6, cpu7} (Cortex-X1 cluster, dodges single-core Android preemption!)
//   tid 2, 3 -> {cpu4, cpu5} (Cortex-A78 cluster, strictly excludes slow Cortex-A55 cpu0..3)
constexpr uint32_t kClusterMaskX1 = (1u << 6) | (1u << 7);
constexpr uint32_t kClusterMaskA78 = (1u << 4) | (1u << 5);

}  // namespace

void ThreadPool::pin_current_thread_mask(uint32_t cpu_mask) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 0; c < 8; ++c) {
        if (cpu_mask & (1u << c)) CPU_SET(c, &set);
    }
    sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_mask;
#endif
}

ThreadPool::ThreadPool(int num_threads, bool pin_big_mid)
    : num_threads_(num_threads < 1 ? 1 : (num_threads > 4 ? 4 : num_threads)),
      pin_big_mid_(pin_big_mid) {
    if (pin_big_mid_) {
        pin_current_thread_mask(kClusterMaskX1);
    }
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int i = 1; i < num_threads_; ++i) {
        uint32_t mask = (i < 2) ? kClusterMaskX1 : kClusterMaskA78;
        workers_.emplace_back([this, i, mask]() { worker_loop(i, static_cast<int>(mask)); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(sleep_mtx_);
        stop_.store(true, std::memory_order_seq_cst);
        epoch_.fetch_add(1, std::memory_order_seq_cst);
    }
    sleep_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void ThreadPool::dispatch(TaskFn fn, void* ctx) {
    idle_hint_.store(false, std::memory_order_relaxed);
    active_fn_ = fn;
    active_ctx_ = ctx;
    const int n_workers = static_cast<int>(workers_.size());
    remaining_.store(n_workers, std::memory_order_release);
    // seq_cst pairs with worker's seq_cst fetch_add(sleeping_count_) + seq_cst load(epoch_)
    // to guarantee zero StoreLoad reordering (Dekker lost-wakeup) on ARM64 out-of-order cores.
    epoch_.fetch_add(1, std::memory_order_seq_cst);

    if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(sleep_mtx_);
        sleep_cv_.notify_all();
    }

    // Main thread participates as worker 0 (on Cortex-X1 cluster)
    fn(ctx, 0);

    // Wait for worker threads (bounded spin then OS yield so preempted worker never pegs X1 at 100%)
    if (remaining_.load(std::memory_order_acquire) > 0) {
        const uint64_t spin_deadline = read_timer_ticks() + timer_ticks_for_us(80);
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (read_timer_ticks() < spin_deadline) {
                cpu_yield();
            } else {
                std::this_thread::yield();
            }
        }
    }
    active_fn_ = nullptr;
    active_ctx_ = nullptr;
}

void ThreadPool::worker_loop(int worker_idx, int cluster_mask) {
    if (pin_big_mid_) {
        pin_current_thread_mask(static_cast<uint32_t>(cluster_mask));
    }
#ifdef __linux__
    setpriority(PRIO_PROCESS, 0, -8);
#endif
    uint64_t seen_epoch = 0;
    const uint64_t spin_ticks = timer_ticks_for_us(80);  // 80 us spin via ARM64 cntvct_el0 (bridges intra-layer gaps, low thermal!)

    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen_epoch && !idle_hint_.load(std::memory_order_acquire)) {
            const uint64_t deadline = read_timer_ticks() + spin_ticks;
            while (read_timer_ticks() < deadline) {
                cpu_yield();
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen_epoch || idle_hint_.load(std::memory_order_relaxed)) break;
            }
        }
        if (cur == seen_epoch) {
            std::unique_lock<std::mutex> lk(sleep_mtx_);
            sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen_epoch ||
                       stop_.load(std::memory_order_seq_cst);
            });
            sleeping_count_.fetch_sub(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) break;

        seen_epoch = cur;
        TaskFn fn = active_fn_;
        void* ctx = active_ctx_;
        if (fn) {
            fn(ctx, worker_idx);
        }
        remaining_.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace pv
