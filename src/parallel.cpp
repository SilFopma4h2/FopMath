#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define FM_CPU_RELAX() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
#define FM_CPU_RELAX() __asm__ __volatile__("yield")
#else
#define FM_CPU_RELAX() ((void)0)
#endif

namespace fopmath::par {
namespace {

thread_local bool tl_in_parallel = false;

class Pool {
public:
    explicit Pool(std::size_t workers) {
        for (std::size_t i = 0; i < workers; ++i) {
            std::thread([this] { loop(); }).detach();
        }
        workers_ = workers;
    }

    std::size_t size() const { return workers_ + 1; }

    void shutdown() {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
        generation_.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
    }

    void run(std::size_t n, std::size_t grain, std::size_t nchunks,
             const std::function<void(std::size_t, std::size_t)>& fn) {
        std::lock_guard<std::mutex> run_lock(run_mutex_);
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = &fn;
            n_ = n;
            grain_ = grain;
            nchunks_ = nchunks;
            next_.store(0, std::memory_order_relaxed);
            error_ = nullptr;
            generation_.fetch_add(1, std::memory_order_release);
            if (sleeping_ > 0) cv_.notify_all();  // spinning workers see the new generation themselves
        }
        work(&fn);
        // Workers are usually done within microseconds: spin briefly before sleeping.
        spin_until([this] { return busy_.load(std::memory_order_acquire) == 0; }, 200);
        std::unique_lock<std::mutex> lk(m_);
        // Checked under the lock: a worker can only join (busy_++) while holding it,
        // so once this holds no worker can touch this job any more.
        done_cv_.wait(lk, [this] { return busy_.load(std::memory_order_acquire) == 0; });
        fn_ = nullptr;
        if (error_) {
            std::exception_ptr e = error_;
            error_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    void work(const std::function<void(std::size_t, std::size_t)>* fn) {
        bool prev = tl_in_parallel;
        tl_in_parallel = true;
        for (;;) {
            std::size_t c = next_.fetch_add(1, std::memory_order_relaxed);
            if (c >= nchunks_) {
                break;
            }
            std::size_t b = c * grain_;
            std::size_t e = std::min(n_, b + grain_);
            try {
                (*fn)(b, e);
            } catch (...) {
                std::lock_guard<std::mutex> lk(m_);
                if (!error_) {
                    error_ = std::current_exception();
                }
            }
        }
        tl_in_parallel = prev;
    }

    template <class Pred>
    static bool spin_until(const Pred& pred, int max_us) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(max_us);
        for (;;) {
            for (int i = 0; i < 64; ++i) {
                if (pred()) return true;
                FM_CPU_RELAX();
            }
            if (std::chrono::steady_clock::now() > deadline) return pred();
        }
    }

    void loop() {
        std::uint64_t seen = 0;
        for (;;) {
            // Spin ~50 us for the next job (cheap), then sleep on the condition variable.
            spin_until([&] { return generation_.load(std::memory_order_acquire) != seen; }, 50);
            std::unique_lock<std::mutex> lk(m_);
            if (generation_.load(std::memory_order_acquire) == seen) {
                ++sleeping_;
                cv_.wait(lk, [&] { return generation_.load(std::memory_order_acquire) != seen; });
                --sleeping_;
            }
            seen = generation_.load(std::memory_order_acquire);
            if (stop_) {
                return;
            }
            if (!fn_) {
                continue;
            }
            busy_.fetch_add(1, std::memory_order_acq_rel);
            auto* fn = fn_;
            lk.unlock();
            work(fn);
            if (busy_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> g(m_);
                done_cv_.notify_all();
            }
        }
    }

    std::size_t workers_ = 0;
    std::mutex run_mutex_;
    std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    const std::function<void(std::size_t, std::size_t)>* fn_ = nullptr;
    std::size_t n_ = 0, grain_ = 1, nchunks_ = 0;
    std::atomic<std::size_t> next_{0};
    std::atomic<std::size_t> busy_{0};
    std::atomic<std::uint64_t> generation_{0};
    std::size_t sleeping_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
};

std::mutex g_pool_mutex;
Pool* g_pool = nullptr;          // intentionally leaked: no exit-time hangs
std::size_t g_requested = 0;
#ifndef _WIN32
pid_t g_pool_pid = 0;
#endif

std::size_t auto_threads() {
    if (const char* env = std::getenv("FOPMATH_NUM_THREADS")) {
        long v = std::strtol(env, nullptr, 10);
        if (v > 0) {
            return static_cast<std::size_t>(v);
        }
    }
    unsigned hw = std::thread::hardware_concurrency();
    return hw == 0 ? 1 : hw;
}

Pool* get_pool() {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
#ifndef _WIN32
    // After fork() the worker threads do not exist in the child: start fresh.
    if (g_pool && g_pool_pid != getpid()) {
        g_pool = nullptr;
    }
#endif
    if (!g_pool) {
        std::size_t n = g_requested ? g_requested : auto_threads();
        g_pool = new Pool(n - 1);
#ifndef _WIN32
        g_pool_pid = getpid();
#endif
    }
    return g_pool;
}

} // namespace

std::size_t num_threads() {
    return get_pool()->size();
}

void set_num_threads(std::size_t n) {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    g_requested = n;
    if (g_pool) {
        g_pool->shutdown();   // old threads exit; object leaked on purpose
        g_pool = nullptr;
    }
}

void parallel_for(std::size_t n, std::size_t grain,
                  const std::function<void(std::size_t, std::size_t)>& fn) {
    if (n == 0) {
        return;
    }
    if (grain == 0) {
        grain = 1;
    }
    std::size_t nchunks = (n + grain - 1) / grain;
    Pool* pool = (nchunks > 1 && !tl_in_parallel) ? get_pool() : nullptr;
    if (!pool || pool->size() == 1) {
        for (std::size_t b = 0; b < n; b += grain) {
            fn(b, std::min(n, b + grain));
        }
        return;
    }
    pool->run(n, grain, nchunks, fn);
}

} // namespace fopmath::par
