#pragma once

#include <cstddef>
#include <functional>

// Small persistent thread pool used by all heavy FopMath kernels.
namespace fopmath::par {

// Number of threads used (including the calling thread).
std::size_t num_threads();

// 0 = automatic (FOPMATH_NUM_THREADS env var, otherwise all CPU cores).
void set_num_threads(std::size_t n);

// Calls fn(begin, end) for the fixed chunks [i*grain, min(n, (i+1)*grain)).
// Chunks depend only on n and grain (never on the thread count), so
// reductions give bit-identical results on every machine.
// Runs serially when there is only one chunk or when called from inside a worker.
void parallel_for(std::size_t n, std::size_t grain,
                  const std::function<void(std::size_t, std::size_t)>& fn);

} // namespace fopmath::par
