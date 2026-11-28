#pragma once

#include <cstddef>

namespace fopmath {

// C (m x n, row stride ldc) = alpha * A (m x k, lda) @ B (k x n, ldb)      if !accumulate
// C                        += alpha * A @ B                                  if accumulate
// C must not overlap A or B.
void gemm_ex(std::size_t m, std::size_t n, std::size_t k, const double* A, std::size_t lda, const double* B,
             std::size_t ldb, double* C, std::size_t ldc, double alpha, bool accumulate);

const char* gemm_kernel_name();

} // namespace fopmath
