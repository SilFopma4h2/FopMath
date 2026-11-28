// Matrix multiply in the style of BLIS/OpenBLAS:
//   * B and A are copied ("packed") into small contiguous panels that fit in
//     the CPU caches,
//   * a 4x8 micro-kernel keeps 32 results in registers while it streams
//     through the panels,
//   * on x86 an AVX2+FMA version is chosen at runtime when the CPU has it
//     (wheels are built for the oldest x86-64, which only guarantees SSE2).

#include "gemm.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#if defined(_MSC_VER)
#define FM_RESTRICT __restrict
#define FM_INLINE __forceinline
#else
#define FM_RESTRICT __restrict__
#define FM_INLINE inline __attribute__((always_inline))
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define FM_X86_DISPATCH 1
#define FM_TARGET(x) __attribute__((target(x)))
#define FM_UNROLL _Pragma("GCC unroll 16")
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_X64)
#define FM_X86_DISPATCH 1
#define FM_TARGET(x)  // MSVC allows AVX intrinsics without flags
#define FM_UNROLL
#include <immintrin.h>
#include <intrin.h>
#endif

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define FM_USE_ACCELERATE 1
#endif

namespace fopmath {
namespace {

constexpr std::size_t KC = 256;   // depth of a panel
constexpr std::size_t MC = 96;    // rows of A per task (multiple of MR)
constexpr std::size_t NC = 2048;  // columns of B per outer block
constexpr std::size_t NG = 256;   // columns per task (multiple of NR)

using Kernel = void (*)(std::size_t kc, const double* a, const double* b, double* c, std::size_t ldc,
                        std::size_t mr, std::size_t nr, double alpha, bool overwrite);

// MR x NR block of C kept in registers while streaming through the panels.
template <std::size_t MR, std::size_t NR>
FM_INLINE void kernel_body(std::size_t kc, const double* FM_RESTRICT a, const double* FM_RESTRICT b,
                           double* FM_RESTRICT c, std::size_t ldc, std::size_t mr, std::size_t nr,
                           double alpha, bool overwrite) {
    double acc[MR][NR];
    for (std::size_t i = 0; i < MR; ++i)
        for (std::size_t j = 0; j < NR; ++j) acc[i][j] = 0.0;
    for (std::size_t p = 0; p < kc; ++p) {
        const double* bp = b + p * NR;
        const double* ap = a + p * MR;
        for (std::size_t i = 0; i < MR; ++i) {
            const double ai = ap[i];
            for (std::size_t j = 0; j < NR; ++j) acc[i][j] += ai * bp[j];
        }
    }
    if (mr == MR && nr == NR) {
        for (std::size_t i = 0; i < MR; ++i) {
            double* ci = c + i * ldc;
            if (overwrite) {
                for (std::size_t j = 0; j < NR; ++j) ci[j] = alpha * acc[i][j];
            } else {
                for (std::size_t j = 0; j < NR; ++j) ci[j] += alpha * acc[i][j];
            }
        }
    } else {
        for (std::size_t i = 0; i < mr; ++i) {
            double* ci = c + i * ldc;
            for (std::size_t j = 0; j < nr; ++j) ci[j] = overwrite ? alpha * acc[i][j] : ci[j] + alpha * acc[i][j];
        }
    }
}

#define FM_KERNEL_ARGS                                                                                  \
    std::size_t kc, const double *a, const double *b, double *c_out, std::size_t ldc, std::size_t mr, \
        std::size_t nr, double alpha, bool overwrite
#define FM_KERNEL_CALL(MR_, NR_) kernel_body<MR_, NR_>(kc, a, b, c_out, ldc, mr, nr, alpha, overwrite)

void kernel_generic(FM_KERNEL_ARGS) { FM_KERNEL_CALL(4, 8); }

#ifdef FM_X86_DISPATCH
// C tile <- alpha * t (+ C).  Plain loops: auto-vectorised, tiny cost next to the k loop.
template <std::size_t MR, std::size_t NR>
inline void store_tile(const double* t, double* c, std::size_t ldc, std::size_t mr, std::size_t nr, double alpha,
                       bool overwrite) {
    for (std::size_t i = 0; i < mr; ++i) {
        double* ci = c + i * ldc;
        const double* ti = t + i * NR;
        if (overwrite) {
            for (std::size_t j = 0; j < nr; ++j) ci[j] = alpha * ti[j];
        } else {
            for (std::size_t j = 0; j < nr; ++j) ci[j] += alpha * ti[j];
        }
    }
}

// AVX2 + FMA: 6 x 8 tile, 12 ymm accumulators held in named registers
// (GCC does not keep an array of vectors in registers reliably).
FM_TARGET("avx2,fma") void kernel_avx2(FM_KERNEL_ARGS) {
    constexpr std::size_t MR = 6, NR = 8;
    __m256d c00 = _mm256_setzero_pd(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
    __m256d c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    for (std::size_t p = 0; p < kc; ++p) {
        const __m256d b0 = _mm256_loadu_pd(b);
        const __m256d b1 = _mm256_loadu_pd(b + 4);
        __m256d ai;
        ai = _mm256_broadcast_sd(a + 0); c00 = _mm256_fmadd_pd(ai, b0, c00); c01 = _mm256_fmadd_pd(ai, b1, c01);
        ai = _mm256_broadcast_sd(a + 1); c10 = _mm256_fmadd_pd(ai, b0, c10); c11 = _mm256_fmadd_pd(ai, b1, c11);
        ai = _mm256_broadcast_sd(a + 2); c20 = _mm256_fmadd_pd(ai, b0, c20); c21 = _mm256_fmadd_pd(ai, b1, c21);
        ai = _mm256_broadcast_sd(a + 3); c30 = _mm256_fmadd_pd(ai, b0, c30); c31 = _mm256_fmadd_pd(ai, b1, c31);
        ai = _mm256_broadcast_sd(a + 4); c40 = _mm256_fmadd_pd(ai, b0, c40); c41 = _mm256_fmadd_pd(ai, b1, c41);
        ai = _mm256_broadcast_sd(a + 5); c50 = _mm256_fmadd_pd(ai, b0, c50); c51 = _mm256_fmadd_pd(ai, b1, c51);
        a += MR;
        b += NR;
    }
    alignas(32) double t[MR][NR];
    _mm256_store_pd(t[0], c00); _mm256_store_pd(t[0] + 4, c01);
    _mm256_store_pd(t[1], c10); _mm256_store_pd(t[1] + 4, c11);
    _mm256_store_pd(t[2], c20); _mm256_store_pd(t[2] + 4, c21);
    _mm256_store_pd(t[3], c30); _mm256_store_pd(t[3] + 4, c31);
    _mm256_store_pd(t[4], c40); _mm256_store_pd(t[4] + 4, c41);
    _mm256_store_pd(t[5], c50); _mm256_store_pd(t[5] + 4, c51);
    store_tile<MR, NR>(&t[0][0], c_out, ldc, mr, nr, alpha, overwrite);
}

// AVX-512: 12 x 16 tile, 24 zmm accumulators.
FM_TARGET("avx512f") void kernel_avx512(FM_KERNEL_ARGS) {
    constexpr std::size_t MR = 12, NR = 16;
    __m512d c[MR][2];
    FM_UNROLL
    for (std::size_t i = 0; i < MR; ++i) c[i][0] = c[i][1] = _mm512_setzero_pd();
    for (std::size_t p = 0; p < kc; ++p) {
        const __m512d b0 = _mm512_loadu_pd(b + p * NR);
        const __m512d b1 = _mm512_loadu_pd(b + p * NR + 8);
        const double* ap = a + p * MR;
        FM_UNROLL
        for (std::size_t i = 0; i < MR; ++i) {
            const __m512d ai = _mm512_set1_pd(ap[i]);
            c[i][0] = _mm512_fmadd_pd(ai, b0, c[i][0]);
            c[i][1] = _mm512_fmadd_pd(ai, b1, c[i][1]);
        }
    }
    alignas(64) double t[MR][NR];
    for (std::size_t i = 0; i < MR; ++i) {
        _mm512_store_pd(t[i], c[i][0]);
        _mm512_store_pd(t[i] + 8, c[i][1]);
    }
    store_tile<MR, NR>(&t[0][0], c_out, ldc, mr, nr, alpha, overwrite);
}
#endif

struct Config {
    Kernel kernel;
    std::size_t mr, nr;
    const char* name;
};

#if defined(FM_X86_DISPATCH) && defined(_MSC_VER)
struct CpuFeatures {
    bool avx2 = false, avx512 = false;
};
CpuFeatures detect_cpu() {
    CpuFeatures f;
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return f;
    __cpuid(r, 1);
    const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, fma = (r[2] >> 12) & 1;
    if (!(osxsave && avx && fma)) return f;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 6) != 6) return f;  // OS saves YMM state
    __cpuidex(r, 7, 0);
    f.avx2 = (r[1] >> 5) & 1;
    f.avx512 = ((r[1] >> 16) & 1) && (xcr0 & 0xE6) == 0xE6;  // AVX-512F + OS saves ZMM state
    return f;
}
#endif

Config pick() {
#if defined(FM_X86_DISPATCH) && defined(_MSC_VER)
    const CpuFeatures f = detect_cpu();
    if (f.avx512) return {kernel_avx512, 12, 16, "avx512"};
    if (f.avx2) return {kernel_avx2, 6, 8, "avx2+fma"};
#elif defined(FM_X86_DISPATCH)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return {kernel_avx512, 12, 16, "avx512"};
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return {kernel_avx2, 6, 8, "avx2+fma"};
#endif
    return {kernel_generic, 4, 8, "portable"};
}

[[maybe_unused]] const Config g_cfg = pick();

// B[pc:pc+kc, jc:jc+nc] -> slivers of NR columns, zero padded.
void pack_b(std::size_t kc, std::size_t nc, const double* B, std::size_t ldb, double* out, std::size_t NR,
            bool serial) {
    const std::size_t slivers = (nc + NR - 1) / NR;
    par::parallel_for(slivers, serial ? slivers : 16, [&](std::size_t s0, std::size_t s1) {
        for (std::size_t s = s0; s < s1; ++s) {
            const std::size_t j0 = s * NR, w = std::min(NR, nc - j0);
            double* dst = out + s * kc * NR;
            for (std::size_t p = 0; p < kc; ++p) {
                const double* src = B + p * ldb + j0;
                std::size_t j = 0;
                for (; j < w; ++j) dst[p * NR + j] = src[j];
                for (; j < NR; ++j) dst[p * NR + j] = 0.0;
            }
        }
    });
}

// A[ic:ic+mc, pc:pc+kc] -> slivers of MR rows, zero padded.
void pack_a(std::size_t mc, std::size_t kc, const double* A, std::size_t lda, double* out, std::size_t MR) {
    for (std::size_t i0 = 0; i0 < mc; i0 += MR) {
        const std::size_t h = std::min(MR, mc - i0);
        double* dst = out + i0 * kc;
        for (std::size_t p = 0; p < kc; ++p) {
            std::size_t i = 0;
            for (; i < h; ++i) dst[p * MR + i] = A[(i0 + i) * lda + p];
            for (; i < MR; ++i) dst[p * MR + i] = 0.0;
        }
    }
}

[[maybe_unused]] void gemm_own(std::size_t m, std::size_t n, std::size_t k, const double* A, std::size_t lda, const double* B,
              std::size_t ldb, double* C, std::size_t ldc, double alpha, bool accumulate) {
    const Kernel kernel = g_cfg.kernel;
    const std::size_t MR = g_cfg.mr, NR = g_cfg.nr;
    // Small products: waking threads costs more than it saves.
    const double flops = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const bool serial = flops < 3.0e6;
    // Smaller blocks for medium sizes so every core gets work.
    const std::size_t T = serial ? 1 : par::num_threads();
    std::size_t mcb = MC, ngb = NG;
    auto tasks = [&] { return ((m + mcb - 1) / mcb) * ((std::min(NC, n) + ngb - 1) / ngb); };
    while (tasks() < 3 * T && mcb > 24) mcb /= 2;   // 96 -> 48 -> 24 (multiples of 4, 6 and 12)
    while (tasks() < 3 * T && ngb > 64) ngb /= 2;   // 256 -> 128 -> 64 (multiples of 8 and 16)
    std::vector<double> bpack(std::min(KC, k) * ((std::min(NC, n) + NR - 1) / NR * NR));
    for (std::size_t jc = 0; jc < n; jc += NC) {
        const std::size_t nc = std::min(NC, n - jc);
        for (std::size_t pc = 0; pc < k; pc += KC) {
            const std::size_t kc = std::min(KC, k - pc);
            const bool overwrite = !accumulate && pc == 0;
            pack_b(kc, nc, B + pc * ldb + jc, ldb, bpack.data(), NR, serial);
            const double* bp = bpack.data();
            const std::size_t mblocks = (m + mcb - 1) / mcb;
            const std::size_t ngroups = (nc + ngb - 1) / ngb;
            const std::size_t ntasks = mblocks * ngroups;
            par::parallel_for(ntasks, serial ? ntasks : 1, [&](std::size_t t0, std::size_t t1) {
                thread_local std::vector<double> apack;
                apack.resize(MC * KC);
                for (std::size_t t = t0; t < t1; ++t) {
                    const std::size_t ic = (t / ngroups) * mcb;
                    const std::size_t g0 = (t % ngroups) * ngb;
                    const std::size_t mc = std::min(mcb, m - ic);
                    const std::size_t g1 = std::min(nc, g0 + ngb);
                    pack_a(mc, kc, A + ic * lda + pc, lda, apack.data(), MR);
                    for (std::size_t jr = g0; jr < g1; jr += NR) {
                        const std::size_t nr = std::min(NR, nc - jr);
                        const double* b = bp + (jr / NR) * kc * NR;
                        for (std::size_t ir = 0; ir < mc; ir += MR) {
                            const std::size_t mr = std::min(MR, mc - ir);
                            kernel(kc, apack.data() + ir * kc, b, C + (ic + ir) * ldc + jc + jr, ldc, mr, nr,
                                   alpha, overwrite);
                        }
                    }
                }
            });
        }
    }
}

} // namespace

void gemm_ex(std::size_t m, std::size_t n, std::size_t k, const double* A, std::size_t lda, const double* B,
             std::size_t ldb, double* C, std::size_t ldc, double alpha, bool accumulate) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        if (!accumulate)
            for (std::size_t i = 0; i < m; ++i) std::fill(C + i * ldc, C + i * ldc + n, 0.0);
        return;
    }
#ifdef FM_USE_ACCELERATE
    // Apple's Accelerate (AMX unit on Apple Silicon) beats any hand-written kernel.
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(m), static_cast<int>(n),
                static_cast<int>(k), alpha, A, static_cast<int>(lda), B, static_cast<int>(ldb),
                accumulate ? 1.0 : 0.0, C, static_cast<int>(ldc));
#else
    gemm_own(m, n, k, A, lda, B, ldb, C, ldc, alpha, accumulate);
#endif
}

const char* gemm_kernel_name() {
#ifdef FM_USE_ACCELERATE
    return "apple-accelerate";
#else
    return g_cfg.name;
#endif
}

} // namespace fopmath

namespace fopmath {

void gemm(const double* A, const double* B, double* C, std::size_t m, std::size_t k, std::size_t n) {
    gemm_ex(m, n, k, A, k, B, n, C, n, 1.0, false);
}

} // namespace fopmath
