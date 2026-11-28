#pragma once

#include "parallel.hpp"

#include <cstddef>
#include <vector>

namespace fopmath::detail {

constexpr std::size_t kReduce = 1 << 15;

// Pairwise summation of f(i) for i in [b, e): same accuracy class as numpy.
// 8 independent accumulators let the compiler use SIMD without -ffast-math.
template <class F>
double psum(std::size_t b, std::size_t e, const F& f) {
    const std::size_t n = e - b;
    if (n <= 256) {
        double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        std::size_t i = b;
        for (; i + 8 <= e; i += 8) {
            for (int k = 0; k < 8; ++k) {
                a[k] += f(i + k);
            }
        }
        double s = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        for (; i < e; ++i) {
            s += f(i);
        }
        return s;
    }
    std::size_t half = b + ((n / 2) & ~static_cast<std::size_t>(7));
    return psum(b, half, f) + psum(half, e, f);
}

// Parallel pairwise sum with fixed chunks: deterministic for any thread count.
template <class F>
double psum_par(std::size_t n, const F& f) {
    const std::size_t nch = (n + kReduce - 1) / kReduce;
    if (nch <= 1) {
        return psum(0, n, f);
    }
    std::vector<double> part(nch);
    par::parallel_for(n, kReduce, [&](std::size_t b, std::size_t e) { part[b / kReduce] = psum(b, e, f); });
    return psum(0, nch, [&](std::size_t i) { return part[i]; });
}

} // namespace fopmath::detail
