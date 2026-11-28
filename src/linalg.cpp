#include "gemm.hpp"

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>  // LAPACK (dsyevd, dgesdd)
#define FM_USE_LAPACK 1
#endif
#include "ndarray.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#define FM_RESTRICT __restrict
#else
#define FM_RESTRICT __restrict__
#endif

namespace fopmath {

using par::parallel_for;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

inline void axpy1(const double* FM_RESTRICT b, double* FM_RESTRICT c, double x, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) c[j] += x * b[j];
}

} // namespace

py::object matmul(py::handle x, py::handle y) {
    ArrayRef a = as_input(x);
    ArrayRef b = as_input(y);
    if (a.ndim == 0 || b.ndim == 0) {
        throw py::value_error("matmul: use * for scalars");
    }
    const double* pa = a.ptr;
    const double* pb = b.ptr;
    if (a.ndim == 1 && b.ndim == 1) {
        if (a.d0 != b.d0) throw py::value_error("dot: vectors have different lengths");
        double r;
        {
            py::gil_scoped_release nogil;
            r = dot_parallel(pa, pb, a.d0);
        }
        return py::float_(r);
    }
    if (a.ndim == 2 && b.ndim == 1) {
        if (a.d1 != b.d0) throw py::value_error("matmul: shapes do not match");
        const std::size_t r = a.d0, k = a.d1;
        Array out = Array::vec(r);
        double* o = out.ptr;
        {
            py::gil_scoped_release nogil;
            parallel_for(r, std::max<std::size_t>(1, (1 << 15) / std::max<std::size_t>(k, 1)),
                         [&](std::size_t s, std::size_t e) {
                             for (std::size_t i = s; i < e; ++i) o[i] = dot_serial(pa + i * k, pb, k);
                         });
        }
        return py::cast(std::move(out));
    }
    if (a.ndim == 1 && b.ndim == 2) {
        if (a.d0 != b.d0) throw py::value_error("matmul: shapes do not match");
        const std::size_t k = b.d0, n = b.d1;
        Array out = Array::vec(n, true);
        double* o = out.ptr;
        {
            py::gil_scoped_release nogil;
            parallel_for(n, 512, [&](std::size_t s, std::size_t e) {
                for (std::size_t p = 0; p < k; ++p) axpy1(pb + p * n + s, o + s, pa[p], e - s);
            });
        }
        return py::cast(std::move(out));
    }
    if (a.d1 != b.d0) throw py::value_error("matmul: shapes do not match (A.cols != B.rows)");
    Array out = Array::mat(a.d0, b.d1);
    double* o = out.ptr;
    {
        py::gil_scoped_release nogil;
        gemm(pa, pb, o, a.d0, a.d1, b.d1);
    }
    return py::cast(std::move(out));
}

namespace {

// ------------------------------------------------------------------- LU

struct LU {
    Array a;                     // L (unit, below diag) and U (on/above diag)
    std::vector<std::size_t> piv;
    int sign = 1;
    bool singular = false;
};

constexpr std::size_t kNB = 64;  // block size for blocked LU / triangular solves

// Blocked right-looking LU with partial pivoting (like LAPACK getrf):
// most of the work ends up in gemm (A22 -= L21 @ U12), which is fast.
LU lu_decompose(py::handle obj) {
    LU f;
    f.a = as_matrix_copy(obj, "matrix");
    if (f.a.d0 != f.a.d1) throw py::value_error("matrix must be square");
    const std::size_t n = f.a.d0;
    double* A = f.a.ptr;
    f.piv.resize(n);
    std::iota(f.piv.begin(), f.piv.end(), 0);
    py::gil_scoped_release nogil;
    for (std::size_t k0 = 0; k0 < n; k0 += kNB) {
        const std::size_t kb = std::min(kNB, n - k0);
        const std::size_t kend = k0 + kb;
        // 1) factor the panel A[k0:, k0:kend]
        for (std::size_t k = k0; k < kend; ++k) {
            std::size_t p = k;
            double best = std::fabs(A[k * n + k]);
            for (std::size_t i = k + 1; i < n; ++i) {
                const double v = std::fabs(A[i * n + k]);
                if (v > best) {
                    best = v;
                    p = i;
                }
            }
            if (best == 0.0) {
                f.singular = true;
                continue;
            }
            if (p != k) {
                std::swap_ranges(A + k * n, A + k * n + n, A + p * n);  // full rows, like LAPACK
                std::swap(f.piv[k], f.piv[p]);
                f.sign = -f.sign;
            }
            const double inv = 1.0 / A[k * n + k];
            const std::size_t rows = n - k - 1, w = kend - k - 1;
            const double* rk = A + k * n + k + 1;
            const std::size_t grain = rows * (w + 1) > 32768 ? 512 : rows;
            parallel_for(rows, grain, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = k + 1 + b; i < k + 1 + e; ++i) {
                    double* ri = A + i * n;
                    const double l = (ri[k] *= inv);
                    if (l != 0.0 && w) axpy1(rk, ri + k + 1, -l, w);
                }
            });
        }
        if (kend >= n) break;
        // 2) U12 = L11^-1 A12 (unit lower triangular solve on the block row)
        const std::size_t right = n - kend;
        parallel_for(right, 256, [&](std::size_t c0, std::size_t c1) {
            for (std::size_t i = k0 + 1; i < kend; ++i) {
                double* xi = A + i * n + kend + c0;
                for (std::size_t kk = k0; kk < i; ++kk) {
                    const double l = A[i * n + kk];
                    if (l != 0.0) axpy1(A + kk * n + kend + c0, xi, -l, c1 - c0);
                }
            }
        });
        // 3) A22 -= L21 @ U12
        gemm_ex(n - kend, right, kb, A + kend * n + k0, n, A + k0 * n + kend, n, A + kend * n + kend, n, -1.0, true);
    }
    return f;
}

// Solve with an existing LU factorisation. X is n x r (row-major), overwritten.
// Few right-hand sides: column-blocked substitution. Many (e.g. inv): blocked,
// so the bulk of the work is gemm.
void lu_solve_inplace(const LU& f, double* X, std::size_t r) {
    const std::size_t n = f.a.d0;
    const double* A = f.a.ptr;
    auto lower_block = [&](std::size_t i0, std::size_t i1, std::size_t c0, std::size_t c1) {
        for (std::size_t i = i0; i < i1; ++i) {
            double* xi = X + i * r + c0;
            for (std::size_t k = i0; k < i; ++k) {
                const double l = A[i * n + k];
                if (l != 0.0) axpy1(X + k * r + c0, xi, -l, c1 - c0);
            }
        }
    };
    auto upper_block = [&](std::size_t i0, std::size_t i1, std::size_t c0, std::size_t c1) {
        for (std::size_t ii = i1; ii-- > i0;) {
            double* xi = X + ii * r + c0;
            for (std::size_t k = ii + 1; k < i1; ++k) {
                const double u = A[ii * n + k];
                if (u != 0.0) axpy1(X + k * r + c0, xi, -u, c1 - c0);
            }
            const double d = 1.0 / A[ii * n + ii];
            for (std::size_t j = c0; j < c1; ++j) X[ii * r + j] *= d;
        }
    };
    if (r < 16) {
        parallel_for(r, 64, [&](std::size_t c0, std::size_t c1) {
            lower_block(0, n, c0, c1);
            upper_block(0, n, c0, c1);
        });
        return;
    }
    for (std::size_t i0 = 0; i0 < n; i0 += kNB) {  // forward: L y = b
        const std::size_t i1 = std::min(n, i0 + kNB);
        parallel_for(r, 256, [&](std::size_t c0, std::size_t c1) { lower_block(i0, i1, c0, c1); });
        if (i1 < n) gemm_ex(n - i1, r, i1 - i0, A + i1 * n + i0, n, X + i0 * r, r, X + i1 * r, r, -1.0, true);
    }
    for (std::size_t i1 = n; i1 > 0;) {  // backward: U x = y
        const std::size_t i0 = i1 >= kNB ? i1 - kNB : 0;
        parallel_for(r, 256, [&](std::size_t c0, std::size_t c1) { upper_block(i0, i1, c0, c1); });
        if (i0 > 0) gemm_ex(i0, r, i1 - i0, A + i0, n, X + i0 * r, r, X, r, -1.0, true);
        i1 = i0;
    }
}

#ifdef FM_USE_LAPACK
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Our row-major A is A^T in LAPACK's column-major view, so dgetrf factors A^T.
// det(A^T) = det(A); inv(A^T) read back row-major is inv(A); and
// dgetrs with trans='T' solves (A^T)^T X = A X = B.
struct LapackLU {
    Array a;
    std::vector<__CLPK_integer> ipiv;
    __CLPK_integer n = 0, info = 0;
};

LapackLU lapack_lu(py::handle obj) {
    LapackLU f;
    f.a = as_matrix_copy(obj, "matrix");
    if (f.a.d0 != f.a.d1) throw py::value_error("matrix must be square");
    f.n = static_cast<__CLPK_integer>(f.a.d0);
    f.ipiv.resize(std::max<std::size_t>(1, f.a.d0));
    if (f.n == 0) return f;
    py::gil_scoped_release nogil;
    dgetrf_(&f.n, &f.n, f.a.ptr, &f.n, f.ipiv.data(), &f.info);
    return f;
}

double det_lapack(py::handle obj) {
    LapackLU f = lapack_lu(obj);
    if (f.info > 0) return 0.0;  // exactly singular
    double d = 1.0;
    for (__CLPK_integer i = 0; i < f.n; ++i) {
        d *= f.a.ptr[static_cast<std::size_t>(i) * f.a.d0 + static_cast<std::size_t>(i)];
        if (f.ipiv[static_cast<std::size_t>(i)] != i + 1) d = -d;
    }
    return d;
}

Array inv_lapack(py::handle obj) {
    LapackLU f = lapack_lu(obj);
    if (f.info > 0) throw py::value_error("singular matrix");
    if (f.n == 0) return f.a;
    __CLPK_integer lwork = -1, info = 0;
    double wq = 0.0;
    dgetri_(&f.n, f.a.ptr, &f.n, f.ipiv.data(), &wq, &lwork, &info);
    lwork = std::max<__CLPK_integer>(1, static_cast<__CLPK_integer>(wq));
    std::vector<double> work(static_cast<std::size_t>(lwork));
    {
        py::gil_scoped_release nogil;
        dgetri_(&f.n, f.a.ptr, &f.n, f.ipiv.data(), work.data(), &lwork, &info);
    }
    if (info != 0) throw py::value_error("singular matrix");
    return f.a;
}

py::object solve_lapack(py::handle a_obj, py::handle b_obj) {
    LapackLU f = lapack_lu(a_obj);
    if (f.info > 0) throw py::value_error("singular matrix");
    ArrayRef b = as_input(b_obj);
    const std::size_t n = f.a.d0;
    if (b.d0 != n || b.ndim == 0) throw py::value_error("solve: b must have as many rows as A");
    const std::size_t r = b.ndim == 2 ? b.d1 : 1;
    Array x = b.ndim == 2 ? Array::mat(n, r) : Array::vec(n);
    if (n == 0) return py::cast(std::move(x));
    std::vector<double> X(n * r);  // column-major right-hand sides
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < r; ++j) X[j * n + i] = b.ptr[i * r + j];
    char trans = 'T';
    __CLPK_integer nrhs = static_cast<__CLPK_integer>(r), info = 0;
    {
        py::gil_scoped_release nogil;
        dgetrs_(&trans, &f.n, &nrhs, f.a.ptr, &f.n, f.ipiv.data(), X.data(), &f.n, &info);
    }
    if (info != 0) throw py::value_error("solve failed");
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < r; ++j) x.ptr[i * r + j] = X[j * n + i];
    return py::cast(std::move(x));
}

#pragma clang diagnostic pop
#endif

py::object solve(py::handle a_obj, py::handle b_obj) {
#ifdef FM_USE_LAPACK
    return solve_lapack(a_obj, b_obj);
#endif
    LU f = lu_decompose(a_obj);
    if (f.singular) throw py::value_error("singular matrix");
    ArrayRef b = as_input(b_obj);
    const std::size_t n = f.a.d0;
    if (b.d0 != n || b.ndim == 0) throw py::value_error("solve: b must have as many rows as A");
    const std::size_t r = b.ndim == 2 ? b.d1 : 1;
    Array x = b.ndim == 2 ? Array::mat(n, r) : Array::vec(n);
    for (std::size_t i = 0; i < n; ++i) std::memcpy(x.ptr + i * r, b.ptr + f.piv[i] * r, r * sizeof(double));
    {
        py::gil_scoped_release nogil;
        lu_solve_inplace(f, x.ptr, r);
    }
    return py::cast(std::move(x));
}

Array identity(std::size_t n) {
    Array a = Array::mat(n, n, true);
    for (std::size_t i = 0; i < n; ++i) a.ptr[i * n + i] = 1.0;
    return a;
}

Array inverse(py::handle a_obj) {
#ifdef FM_USE_LAPACK
    return inv_lapack(a_obj);
#endif
    LU f = lu_decompose(a_obj);
    if (f.singular) throw py::value_error("singular matrix");
    const std::size_t n = f.a.d0;
    Array x = Array::mat(n, n, true);
    for (std::size_t i = 0; i < n; ++i) x.ptr[i * n + f.piv[i]] = 1.0;  // rows of P^T
    py::gil_scoped_release nogil;
    lu_solve_inplace(f, x.ptr, n);
    return x;
}

double determinant(py::handle a_obj) {
#ifdef FM_USE_LAPACK
    return det_lapack(a_obj);
#endif
    LU f = lu_decompose(a_obj);
    if (f.singular) return 0.0;
    const std::size_t n = f.a.d0;
    double d = f.sign;
    for (std::size_t i = 0; i < n; ++i) d *= f.a.ptr[i * n + i];
    return d;
}

py::tuple lu_py(py::handle a_obj) {
    LU f = lu_decompose(a_obj);
    const std::size_t n = f.a.d0;
    Array P = Array::mat(n, n, true), L = Array::mat(n, n, true), U = Array::mat(n, n, true);
    for (std::size_t i = 0; i < n; ++i) {
        P.ptr[f.piv[i] * n + i] = 1.0;
        for (std::size_t j = 0; j < n; ++j) {
            const double v = f.a.ptr[i * n + j];
            if (j < i) L.ptr[i * n + j] = v;
            else U.ptr[i * n + j] = v;
        }
        L.ptr[i * n + i] = 1.0;
    }
    return py::make_tuple(P, L, U);
}

// ------------------------------------------------------------------- QR

struct QR {
    Array Q, R;  // Q: m x K, R: K x n
};

QR qr_decompose(const ArrayRef& in) {
    if (in.ndim != 2) throw py::value_error("matrix must be 2-D");
    const std::size_t m = in.d0, n = in.d1, K = std::min(m, n);
    Array R = copy_of(in);
    double* r = R.ptr;
    std::vector<double> V(m * std::max<std::size_t>(K, 1), 0.0);  // Householder vectors in columns
    std::vector<double> beta(K, 0.0);
    std::vector<double> w(n);
    {
        py::gil_scoped_release nogil;
        for (std::size_t j = 0; j < K; ++j) {
            double norm2 = 0.0;
            for (std::size_t i = j; i < m; ++i) norm2 += r[i * n + j] * r[i * n + j];
            const double norm = std::sqrt(norm2);
            if (norm == 0.0) continue;
            const double alpha = r[j * n + j] > 0 ? -norm : norm;
            double vn2 = 0.0;
            for (std::size_t i = j; i < m; ++i) {
                double v = r[i * n + j] - (i == j ? alpha : 0.0);
                V[i * K + j] = v;
                vn2 += v * v;
            }
            if (vn2 == 0.0) continue;
            const double bt = 2.0 / vn2;
            beta[j] = bt;
            const std::size_t width = n - j;
            const std::size_t grain = std::max<std::size_t>(16, 16384 / std::max<std::size_t>(m - j, 1));
            parallel_for(width, grain, [&](std::size_t s, std::size_t e) {
                const std::size_t c0 = j + s, c1 = j + e;
                for (std::size_t c = c0; c < c1; ++c) w[c] = 0.0;
                for (std::size_t i = j; i < m; ++i) {
                    const double v = V[i * K + j];
                    const double* ri = r + i * n;
                    for (std::size_t c = c0; c < c1; ++c) w[c] += v * ri[c];
                }
                for (std::size_t i = j; i < m; ++i) {
                    const double v = bt * V[i * K + j];
                    double* ri = r + i * n;
                    for (std::size_t c = c0; c < c1; ++c) ri[c] -= v * w[c];
                }
            });
        }
    }
    QR out;
    out.Q = Array::mat(m, K, true);
    double* q = out.Q.ptr;
    for (std::size_t i = 0; i < K; ++i) q[i * K + i] = 1.0;
    std::vector<double> wq(K);
    {
        py::gil_scoped_release nogil;
        for (std::size_t jj = K; jj-- > 0;) {
            const double bt = beta[jj];
            if (bt == 0.0) continue;
            std::fill(wq.begin(), wq.end(), 0.0);
            for (std::size_t i = jj; i < m; ++i) {
                const double v = V[i * K + jj];
                const double* qi = q + i * K;
                for (std::size_t c = 0; c < K; ++c) wq[c] += v * qi[c];
            }
            for (std::size_t i = jj; i < m; ++i) {
                const double v = bt * V[i * K + jj];
                double* qi = q + i * K;
                for (std::size_t c = 0; c < K; ++c) qi[c] -= v * wq[c];
            }
        }
    }
    out.R = Array::mat(K, n, true);
    for (std::size_t i = 0; i < K; ++i)
        for (std::size_t j = i; j < n; ++j) out.R.ptr[i * n + j] = r[i * n + j];
    return out;
}

// ------------------------------------------------------------------ SVD

struct SVD {
    Array U, S, Vt;  // U: m x K, S: K, Vt: K x n
};

#ifdef FM_USE_LAPACK
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// Row-major A (m x n) is column-major A^T. With A^T = U' S V'^T we get
// A = V' S U'^T, and the column-major U' / V'^T buffers are exactly our
// row-major Vt / U: no copies needed.
SVD svd_lapack(const ArrayRef& in, bool vectors) {
    const std::size_t m = in.d0, n = in.d1, K = std::min(m, n);
    Array B = copy_of(in);
    SVD out;
    out.S = Array::vec(K);
    out.U = vectors ? Array::mat(m, K) : Array::mat(0, 0);
    out.Vt = vectors ? Array::mat(K, n) : Array::mat(0, 0);
    if (K == 0) return out;
    char jobz = vectors ? 'S' : 'N';
    __CLPK_integer M = static_cast<__CLPK_integer>(n), N = static_cast<__CLPK_integer>(m);
    __CLPK_integer lda = M, ldu = vectors ? M : 1, ldvt = vectors ? static_cast<__CLPK_integer>(K) : 1;
    __CLPK_integer info = 0, lwork = -1;
    std::vector<__CLPK_integer> iwork(8 * K);
    double dummy = 0.0, wq = 0.0;
    double* u = vectors ? out.Vt.ptr : &dummy;
    double* vt = vectors ? out.U.ptr : &dummy;
    dgesdd_(&jobz, &M, &N, B.ptr, &lda, out.S.ptr, u, &ldu, vt, &ldvt, &wq, &lwork, iwork.data(), &info);
    lwork = std::max<__CLPK_integer>(1, static_cast<__CLPK_integer>(wq));
    std::vector<double> work(static_cast<std::size_t>(lwork));
    {
        py::gil_scoped_release nogil;
        dgesdd_(&jobz, &M, &N, B.ptr, &lda, out.S.ptr, u, &ldu, vt, &ldvt, work.data(), &lwork, iwork.data(), &info);
    }
    if (info != 0) throw py::value_error("svd did not converge");
    return out;
}

#pragma clang diagnostic pop
#endif

// One-sided Jacobi SVD: slower than LAPACK for big matrices but very accurate.
SVD svd_decompose(const ArrayRef& in, bool vectors = true) {
    if (in.ndim != 2) throw py::value_error("matrix must be 2-D");
#ifdef FM_USE_LAPACK
    return svd_lapack(in, vectors);
#endif
    const bool flip = in.d0 < in.d1;
    // Work on M (rows x cols) with rows >= cols. W = M^T so columns of M are contiguous rows.
    Array W = flip ? copy_of(in) : transpose_of(in);
    const std::size_t n = W.d0;  // number of columns of M
    const std::size_t m = W.d1;  // number of rows of M
    Array Z = identity(n);
    double* w = W.ptr;
    double* z = Z.ptr;
    {
        py::gil_scoped_release nogil;
        std::vector<double> nrm(n);  // cached squared column norms
        for (int sweep = 0; sweep < 80; ++sweep) {
            for (std::size_t i = 0; i < n; ++i) nrm[i] = dot_serial(w + i * m, w + i * m, m);  // refresh: no drift
            bool rotated = false;
            for (std::size_t p = 0; p + 1 < n; ++p) {
                for (std::size_t q = p + 1; q < n; ++q) {
                    double* wp = w + p * m;
                    double* wq = w + q * m;
                    const double alpha = nrm[p];
                    const double beta = nrm[q];
                    const double gamma = dot_serial(wp, wq, m);
                    if (gamma == 0.0 || std::fabs(gamma) <= kEps * std::sqrt(alpha * beta)) continue;
                    rotated = true;
                    const double zeta = (beta - alpha) / (2.0 * gamma);
                    const double t = (zeta >= 0 ? 1.0 : -1.0) / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = c * t;
                    for (std::size_t i = 0; i < m; ++i) {
                        const double xp = wp[i], xq = wq[i];
                        wp[i] = c * xp - s * xq;
                        wq[i] = s * xp + c * xq;
                    }
                    nrm[p] = alpha - t * gamma;  // exact update for the rotation that zeroes gamma
                    nrm[q] = beta + t * gamma;
                    if (vectors) {
                        double* zp = z + p * n;
                        double* zq = z + q * n;
                        for (std::size_t i = 0; i < n; ++i) {
                            const double xp = zp[i], xq = zq[i];
                            zp[i] = c * xp - s * xq;
                            zq[i] = s * xp + c * xq;
                        }
                    }
                }
            }
            if (!rotated) break;
        }
    }
    std::vector<double> sig(n);
    for (std::size_t i = 0; i < n; ++i) sig[i] = std::sqrt(dot_serial(w + i * m, w + i * m, m));
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return sig[a] > sig[b]; });

    const std::size_t K = n;  // = min(rows, cols)
    Array Um = Array::mat(m, K, true);   // left vectors of M
    Array Sv = Array::vec(K);
    Array Vm = Array::mat(K, n);         // rows = right vectors of M
    const double smax = K ? sig[order[0]] : 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        const std::size_t i = order[k];
        Sv.ptr[k] = sig[i];
        if (sig[i] > smax * kEps * static_cast<double>(m) && sig[i] > 0.0) {
            for (std::size_t r = 0; r < m; ++r) Um.ptr[r * K + k] = w[i * m + r] / sig[i];
        }
        std::memcpy(Vm.ptr + k * n, z + i * n, n * sizeof(double));
    }
    SVD out;
    out.S = Sv;
    if (!flip) {
        out.U = Um;
        out.Vt = Vm;
    } else {
        // in = M^T = V S U^T
        out.U = transpose_of(as_input(py::cast(Vm)));
        out.Vt = transpose_of(as_input(py::cast(Um)));
    }
    return out;
}

// ----------------------------------------------------------------- eigh

#ifdef FM_USE_LAPACK
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"  // classic CLAPACK API: works on macOS 10.15+

// Row-major symmetric lower triangle == column-major upper triangle.
std::pair<Array, Array> eigh_lapack(py::handle obj, bool vectors) {
    Array a = as_matrix_copy(obj, "matrix");
    if (a.d0 != a.d1) throw py::value_error("matrix must be square");
    const std::size_t n = a.d0;
    Array w = Array::vec(n);
    if (n == 0) return {w, Array::mat(0, 0)};
    char jobz = vectors ? 'V' : 'N', uplo = 'U';
    __CLPK_integer N = static_cast<__CLPK_integer>(n), lda = N, info = 0, lwork = -1, liwork = -1, iq = 0;
    double wq = 0.0;
    dsyevd_(&jobz, &uplo, &N, a.ptr, &lda, w.ptr, &wq, &lwork, &iq, &liwork, &info);
    lwork = static_cast<__CLPK_integer>(wq);
    liwork = std::max<__CLPK_integer>(1, iq);
    std::vector<double> work(static_cast<std::size_t>(std::max<__CLPK_integer>(1, lwork)));
    std::vector<__CLPK_integer> iwork(static_cast<std::size_t>(liwork));
    {
        py::gil_scoped_release nogil;
        dsyevd_(&jobz, &uplo, &N, a.ptr, &lda, w.ptr, work.data(), &lwork, iwork.data(), &liwork, &info);
    }
    if (info != 0) throw py::value_error("eigh did not converge");
    if (!vectors) return {w, Array::mat(0, 0)};
    // Column k of the column-major result = row k of a.ptr -> transpose.
    return {w, transpose_of(as_input(py::cast(a)))};
}

#pragma clang diagnostic pop
#endif

// Symmetric eigenproblem: Householder reduction to tridiagonal form followed
// by the implicit QL algorithm (EISPACK tred2/tql2, as in JAMA). O(n^3) with a
// small constant. Uses the lower triangle of the input, like numpy.
std::pair<Array, Array> eigh_decompose(py::handle obj, bool vectors) {
#ifdef FM_USE_LAPACK
    return eigh_lapack(obj, vectors);
#endif
    Array a = as_matrix_copy(obj, "matrix");
    if (a.d0 != a.d1) throw py::value_error("matrix must be square");
    const std::size_t n = a.d0;
    Array w = Array::vec(n);
    Array vs = Array::mat(n, n);
    if (n == 0) return {w, vs};
    double* V = a.ptr;  // row-major n x n, becomes the eigenvectors (columns)
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) V[i * n + j] = V[j * n + i];
    std::vector<double> d(n), e(n);
    auto at = [V, n](std::size_t r, std::size_t c) -> double& { return V[r * n + c]; };
    {
        py::gil_scoped_release nogil;
        // ---- tred2: tridiagonalise, accumulating the transformations in V
        for (std::size_t j = 0; j < n; ++j) d[j] = at(n - 1, j);
        for (std::size_t i = n - 1; i > 0; --i) {
            double scale = 0.0, h = 0.0;
            for (std::size_t k = 0; k < i; ++k) scale += std::fabs(d[k]);
            if (scale == 0.0) {
                e[i] = d[i - 1];
                for (std::size_t j = 0; j < i; ++j) {
                    d[j] = at(i - 1, j);
                    at(i, j) = 0.0;
                    at(j, i) = 0.0;
                }
            } else {
                for (std::size_t k = 0; k < i; ++k) {
                    d[k] /= scale;
                    h += d[k] * d[k];
                }
                double f = d[i - 1];
                double g = std::sqrt(h);
                if (f > 0) g = -g;
                e[i] = scale * g;
                h -= f * g;
                d[i - 1] = f - g;
                for (std::size_t j = 0; j < i; ++j) e[j] = 0.0;
                for (std::size_t j = 0; j < i; ++j) {
                    f = d[j];
                    at(j, i) = f;
                    g = e[j] + at(j, j) * f;
                    for (std::size_t k = j + 1; k <= i - 1; ++k) {
                        g += at(k, j) * d[k];
                        e[k] += at(k, j) * f;
                    }
                    e[j] = g;
                }
                f = 0.0;
                for (std::size_t j = 0; j < i; ++j) {
                    e[j] /= h;
                    f += e[j] * d[j];
                }
                const double hh = f / (h + h);
                for (std::size_t j = 0; j < i; ++j) e[j] -= hh * d[j];
                for (std::size_t j = 0; j < i; ++j) {
                    f = d[j];
                    g = e[j];
                    for (std::size_t k = j; k <= i - 1; ++k) at(k, j) -= (f * e[k] + g * d[k]);
                    d[j] = at(i - 1, j);
                    at(i, j) = 0.0;
                }
            }
            d[i] = h;
        }
        for (std::size_t i = 0; i + 1 < n; ++i) {
            at(n - 1, i) = at(i, i);
            at(i, i) = 1.0;
            const double h = d[i + 1];
            if (h != 0.0) {
                for (std::size_t k = 0; k <= i; ++k) d[k] = at(k, i + 1) / h;
                for (std::size_t j = 0; j <= i; ++j) {
                    double g = 0.0;
                    for (std::size_t k = 0; k <= i; ++k) g += at(k, i + 1) * at(k, j);
                    for (std::size_t k = 0; k <= i; ++k) at(k, j) -= g * d[k];
                }
            }
            for (std::size_t k = 0; k <= i; ++k) at(k, i + 1) = 0.0;
        }
        for (std::size_t j = 0; j < n; ++j) {
            d[j] = at(n - 1, j);
            at(n - 1, j) = 0.0;
        }
        at(n - 1, n - 1) = 1.0;
        e[0] = 0.0;

        // ---- tql2: implicit QL on the tridiagonal matrix.
        // Rotations act on columns of V; store W = V^T so they touch contiguous rows.
        std::vector<double> W;
        if (vectors) {
            W.resize(n * n);
            for (std::size_t r = 0; r < n; ++r)
                for (std::size_t c = 0; c < n; ++c) W[c * n + r] = V[r * n + c];
        }
        for (std::size_t i = 1; i < n; ++i) e[i - 1] = e[i];
        e[n - 1] = 0.0;
        double f = 0.0, tst1 = 0.0;
        for (std::size_t l = 0; l < n; ++l) {
            tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
            std::size_t m = l;
            while (m < n) {
                if (std::fabs(e[m]) <= kEps * tst1) break;
                ++m;
            }
            if (m == n) m = n - 1;
            if (m > l) {
                int iter = 0;
                do {
                    if (++iter > 200) break;  // never seen in practice
                    double g = d[l];
                    double p = (d[l + 1] - g) / (2.0 * e[l]);
                    double r = std::hypot(p, 1.0);
                    if (p < 0) r = -r;
                    d[l] = e[l] / (p + r);
                    d[l + 1] = e[l] * (p + r);
                    const double dl1 = d[l + 1];
                    double h = g - d[l];
                    for (std::size_t i = l + 2; i < n; ++i) d[i] -= h;
                    f += h;
                    p = d[m];
                    double c = 1.0, c2 = c, c3 = c;
                    const double el1 = e[l + 1];
                    double s = 0.0, s2 = 0.0;
                    for (std::size_t i = m; i-- > l;) {
                        c3 = c2;
                        c2 = c;
                        s2 = s;
                        g = c * e[i];
                        h = c * p;
                        r = std::hypot(p, e[i]);
                        e[i + 1] = s * r;
                        s = e[i] / r;
                        c = p / r;
                        p = c * d[i] - s * g;
                        d[i + 1] = h + s * (c * g + s * d[i]);
                        if (vectors) {
                            double* wi = W.data() + i * n;
                            double* wi1 = wi + n;
                            for (std::size_t k = 0; k < n; ++k) {
                                const double hk = wi1[k];
                                wi1[k] = s * wi[k] + c * hk;
                                wi[k] = c * wi[k] - s * hk;
                            }
                        }
                    }
                    p = -s * s2 * c3 * el1 * e[l] / dl1;
                    e[l] = s * p;
                    d[l] = c * p;
                } while (std::fabs(e[l]) > kEps * tst1);
            }
            d[l] += f;
            e[l] = 0.0;
        }
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return d[x] < d[y]; });
        for (std::size_t k = 0; k < n; ++k) {
            w.ptr[k] = d[order[k]];
            if (vectors) {
                const double* src = W.data() + order[k] * n;
                for (std::size_t r = 0; r < n; ++r) vs.ptr[r * n + k] = src[r];
            }
        }
    }
    return {w, vs};
}

// -------------------------------------------------------- least squares

Array pinv_of(const ArrayRef& a, double rcond) {
    SVD s = svd_decompose(a);
    const std::size_t m = s.U.d0, K = s.S.d0, n = s.Vt.d1;
    const double cutoff = rcond * (K ? s.S.ptr[0] : 0.0);
    // pinv = V diag(1/s) U^T  -> (n x K) (K x m)
    Array tmp = Array::mat(K, m, true);  // diag(1/s) U^T
    for (std::size_t k = 0; k < K; ++k) {
        const double sv = s.S.ptr[k];
        if (sv <= cutoff || sv == 0.0) continue;
        for (std::size_t r = 0; r < m; ++r) tmp.ptr[k * m + r] = s.U.ptr[r * K + k] / sv;
    }
    Array Vm = transpose_of(as_input(py::cast(s.Vt)));  // n x K
    Array out = Array::mat(n, m);
    gemm(Vm.ptr, tmp.ptr, out.ptr, n, K, m);
    return out;
}

} // namespace

py::object least_squares(py::handle a_obj, py::handle b_obj) {
    ArrayRef a = as_input(a_obj);
    ArrayRef b = as_input(b_obj);
    if (a.ndim != 2) throw py::value_error("A must be a 2-D array");
    if (b.ndim == 0 || b.d0 != a.d0) throw py::value_error("b must have as many rows as A");
    const std::size_t m = a.d0, n = a.d1;
    const std::size_t r = b.ndim == 2 ? b.d1 : 1;
    if (m >= n) {
        QR f = qr_decompose(a);
        bool full_rank = true;
        double rmax = 0.0;
        for (std::size_t i = 0; i < n; ++i) rmax = std::max(rmax, std::fabs(f.R.ptr[i * n + i]));
        for (std::size_t i = 0; i < n; ++i)
            if (std::fabs(f.R.ptr[i * n + i]) <= rmax * kEps * static_cast<double>(m)) full_rank = false;
        if (full_rank) {
            // x = R^-1 (Q^T b)
            Array x = b.ndim == 2 ? Array::mat(n, r, true) : Array::vec(n, true);
            double* X = x.ptr;
            const double* Q = f.Q.ptr;
            for (std::size_t i = 0; i < m; ++i)
                for (std::size_t k = 0; k < n; ++k) {
                    const double qik = Q[i * n + k];
                    for (std::size_t c = 0; c < r; ++c) X[k * r + c] += qik * b.ptr[i * r + c];
                }
            for (std::size_t ii = n; ii-- > 0;) {
                for (std::size_t k = ii + 1; k < n; ++k) {
                    const double u = f.R.ptr[ii * n + k];
                    for (std::size_t c = 0; c < r; ++c) X[ii * r + c] -= u * X[k * r + c];
                }
                for (std::size_t c = 0; c < r; ++c) X[ii * r + c] /= f.R.ptr[ii * n + ii];
            }
            return py::cast(std::move(x));
        }
    }
    Array P = pinv_of(a, 1e-15);
    return matmul(py::cast(P), b_obj);
}

namespace {

double norm_of(py::handle x, py::handle ord) {
    ArrayRef a = as_input(x);
    const double* p = a.ptr;
    const std::size_t n = a.size();
    if (ord.is_none()) {
        return std::sqrt(dot_parallel(p, p, n));
    }
    if (PyUnicode_Check(ord.ptr())) {
        if (py::cast<std::string>(ord) == "fro") return std::sqrt(dot_parallel(p, p, n));
        throw py::value_error("unknown norm order");
    }
    const double o = py::cast<double>(ord);
    if (a.ndim == 2) {
        if (o == 2) {
            SVD s = svd_decompose(a, false);
            return s.S.d0 ? s.S.ptr[0] : 0.0;
        }
        throw py::value_error("for matrices use ord=None, 'fro' or 2");
    }
    if (o == 2) return std::sqrt(dot_parallel(p, p, n));
    if (std::isinf(o)) {
        double mx = 0.0;
        for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(p[i]));
        return mx;
    }
    if (o == 1) {
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) s += std::fabs(p[i]);
        return s;
    }
    if (o <= 0) throw py::value_error("ord must be > 0");
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += std::pow(std::fabs(p[i]), o);
    return std::pow(s, 1.0 / o);
}

} // namespace

void register_linalg(py::module_& m) {
    m.def("build_info", [] {
        py::dict d;
        d["threads"] = par::num_threads();
        d["matmul_kernel"] = gemm_kernel_name();
#ifdef FM_USE_LAPACK
        d["eigh_svd"] = "apple-accelerate";
        d["solve_inv_det"] = "apple-accelerate";
        d["exp_log_sin"] = "apple-vforce";
#else
        d["eigh_svd"] = "fopmath";
        d["solve_inv_det"] = "fopmath";
        d["exp_log_sin"] = "fopmath";
#endif
        return d;
    }, "Which optimisations are active on this machine");
    m.def("matmul", &matmul, py::arg("a"), py::arg("b"), "Matrix product (same as a @ b)");
    py::object multiply = m.attr("multiply");
    m.def("dot", [multiply](py::handle a, py::handle b) -> py::object {
        ArrayRef ra = as_input(a), rb = as_input(b);
        if (ra.ndim == 0 || rb.ndim == 0) {
            return multiply(a, b);
        }
        return matmul(a, b);
    }, py::arg("a"), py::arg("b"));
    m.def("transpose", [](py::handle a) { return transpose_of(as_input(a)); }, py::arg("a"));
    m.def("outer", [](py::handle x, py::handle y) {
        ArrayRef a = as_input(x), b = as_input(y);
        Array out = Array::mat(a.size(), b.size());
        const std::size_t n = b.size();
        for (std::size_t i = 0; i < a.size(); ++i)
            for (std::size_t j = 0; j < n; ++j) out.ptr[i * n + j] = a.ptr[i] * b.ptr[j];
        return out;
    }, py::arg("a"), py::arg("b"));
    m.def("cross", [](py::handle x, py::handle y) {
        ArrayRef a = as_input(x), b = as_input(y);
        if (a.size() != 3 || b.size() != 3) throw py::value_error("cross needs two 3-element vectors");
        const double* u = a.ptr;
        const double* v = b.ptr;
        Array out = Array::vec(3);
        out.ptr[0] = u[1] * v[2] - u[2] * v[1];
        out.ptr[1] = u[2] * v[0] - u[0] * v[2];
        out.ptr[2] = u[0] * v[1] - u[1] * v[0];
        return out;
    }, py::arg("a"), py::arg("b"));
    auto trace = [](py::handle x) {
        ArrayRef a = as_input(x);
        if (a.ndim != 2) throw py::value_error("trace needs a 2-D array");
        double s = 0.0;
        for (std::size_t i = 0; i < std::min(a.d0, a.d1); ++i) s += a.ptr[i * a.d1 + i];
        return s;
    };
    m.def("trace", trace, py::arg("a"));
    m.def("norm", &norm_of, py::arg("x"), py::arg("ord") = py::none());

    py::module_ la = m.def_submodule("linalg", "Linear algebra");
    la.def("det", &determinant, py::arg("a"), "Determinant (LU with partial pivoting)");
    la.def("inv", &inverse, py::arg("a"), "Matrix inverse");
    la.def("solve", &solve, py::arg("a"), py::arg("b"), "Solve A x = b (b may be a vector or a matrix)");
    la.def("lu", &lu_py, py::arg("a"), "Returns (P, L, U) with A = P @ L @ U");
    la.def("qr", [](py::handle a) {
        QR f = qr_decompose(as_input(a));
        return py::make_tuple(f.Q, f.R);
    }, py::arg("a"), "Reduced QR: returns (Q, R) with A = Q @ R");
    la.def("svd", [](py::handle a, bool compute_uv) -> py::object {
        SVD s = svd_decompose(as_input(a), compute_uv);
        if (!compute_uv) return py::cast(s.S);
        return py::make_tuple(s.U, s.S, s.Vt);
    }, py::arg("a"), py::arg("compute_uv") = true, "Reduced SVD: returns (U, S, Vt) with A = U @ diag(S) @ Vt");
    la.def("eigh", [](py::handle a) {
        auto r = eigh_decompose(a, true);
        return py::make_tuple(r.first, r.second);
    }, py::arg("a"), "Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix");
    la.def("eigvalsh", [](py::handle a) { return eigh_decompose(a, false).first; }, py::arg("a"));
    la.def("least_squares", &least_squares, py::arg("a"), py::arg("b"),
           "x that minimises ||A x - b|| (returns only x, unlike numpy.linalg.lstsq)");
    la.def("pinv", [](py::handle a, double rcond) { return pinv_of(as_input(a), rcond); },
           py::arg("a"), py::arg("rcond") = 1e-15, "Moore-Penrose pseudo-inverse");
    la.def("matrix_rank", [](py::handle a, py::handle tol) {
        ArrayRef r = as_input(a);
        if (r.ndim != 2) return static_cast<std::size_t>(r.size() && std::any_of(r.ptr, r.ptr + r.size(), [](double v) { return v != 0.0; }));
        SVD s = svd_decompose(r, false);
        const double smax = s.S.d0 ? s.S.ptr[0] : 0.0;
        const double t = tol.is_none() ? smax * static_cast<double>(std::max(r.d0, r.d1)) * kEps : py::cast<double>(tol);
        std::size_t rank = 0;
        for (std::size_t i = 0; i < s.S.d0; ++i) rank += s.S.ptr[i] > t;
        return rank;
    }, py::arg("a"), py::arg("tol") = py::none());
    la.def("cond", [](py::handle a) {
        SVD s = svd_decompose(as_input(a), false);
        const double smin = s.S.ptr[s.S.d0 - 1];
        return smin == 0.0 ? std::numeric_limits<double>::infinity() : s.S.ptr[0] / smin;
    }, py::arg("a"), "Condition number (2-norm)");
    la.def("matrix_power", [](py::handle a, long long k) {
        Array base = as_matrix_copy(a, "matrix");
        if (base.d0 != base.d1) throw py::value_error("matrix must be square");
        const std::size_t n = base.d0;
        if (k < 0) {
            base = inverse(py::cast(base));
            k = -k;
        }
        Array result = identity(n);
        Array tmp = Array::mat(n, n);
        py::gil_scoped_release nogil;
        while (k > 0) {
            if (k & 1) {
                gemm(result.ptr, base.ptr, tmp.ptr, n, n, n);
                std::swap(result, tmp);
            }
            k >>= 1;
            if (k > 0) {
                gemm(base.ptr, base.ptr, tmp.ptr, n, n, n);
                std::swap(base, tmp);
            }
        }
        return result;
    }, py::arg("a"), py::arg("n"));
    la.def("norm", &norm_of, py::arg("x"), py::arg("ord") = py::none());
    la.def("trace", trace, py::arg("a"));
}

} // namespace fopmath
