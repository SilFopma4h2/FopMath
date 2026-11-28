#include "ndarray.hpp"
#include "parallel.hpp"

#include <pybind11/complex.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <vector>

// Polynomials use numpy's convention: coefficients from the HIGHEST power down,
// so [1, -3, 2] means x^2 - 3x + 2.

namespace fopmath {

using par::parallel_for;
using cd = std::complex<double>;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

std::vector<double> coeffs(py::handle obj) {
    ArrayRef a = as_input(obj);
    if (a.ndim == 2) throw py::value_error("coefficients must be 1-D");
    return std::vector<double>(a.ptr, a.ptr + a.size());
}

std::vector<double> trim(std::vector<double> c) {
    std::size_t i = 0;
    while (i + 1 < c.size() && c[i] == 0.0) ++i;
    c.erase(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(i));
    if (c.empty()) c.push_back(0.0);
    return c;
}

Array to_array(const std::vector<double>& v) {
    Array a = Array::vec(v.size());
    if (!v.empty()) std::memcpy(a.ptr, v.data(), v.size() * sizeof(double));
    return a;
}

py::object polyval(py::handle p_obj, py::handle x_obj) {
    std::vector<double> c = coeffs(p_obj);
    ArrayRef x = as_input(x_obj);
    const double* cp = c.data();
    const std::size_t nc = c.size();
    auto horner = [cp, nc](double v) {
        double r = 0.0;
        for (std::size_t k = 0; k < nc; ++k) r = r * v + cp[k];
        return r;
    };
    if (x.ndim == 0) return py::float_(horner(x.ptr[0]));
    Array out = Array::make(x.ndim == 2 ? 2 : 1, x.d0, x.d1);
    double* o = out.ptr;
    const double* px = x.ptr;
    {
        py::gil_scoped_release nogil;
        parallel_for(x.size(), std::max<std::size_t>(1024, (1 << 16) / std::max<std::size_t>(nc, 1)),
                     [&](std::size_t b, std::size_t e) {
                         for (std::size_t i = b; i < e; ++i) o[i] = horner(px[i]);
                     });
    }
    return py::cast(std::move(out));
}

std::vector<double> polyder_v(std::vector<double> c, int m) {
    for (int k = 0; k < m; ++k) {
        const std::size_t n = c.size();
        if (n <= 1) return {0.0};
        std::vector<double> d(n - 1);
        for (std::size_t i = 0; i + 1 < n; ++i) d[i] = c[i] * static_cast<double>(n - 1 - i);
        c.swap(d);
    }
    return c;
}

std::vector<double> polyint_v(std::vector<double> c, int m, double k0) {
    for (int k = 0; k < m; ++k) {
        const std::size_t n = c.size();
        std::vector<double> r(n + 1);
        for (std::size_t i = 0; i < n; ++i) r[i] = c[i] / static_cast<double>(n - i);
        r[n] = k0;
        c.swap(r);
    }
    return c;
}

std::vector<double> polyadd_v(const std::vector<double>& a, const std::vector<double>& b, double sign) {
    const std::size_t n = std::max(a.size(), b.size());
    std::vector<double> r(n, 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) r[n - a.size() + i] += a[i];
    for (std::size_t i = 0; i < b.size(); ++i) r[n - b.size() + i] += sign * b[i];
    return trim(r);
}

std::vector<double> convolve_v(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.empty() || b.empty()) return {};
    std::vector<double> r(a.size() + b.size() - 1, 0.0);
    const std::size_t nb = b.size();
    // parallel over output blocks: each output depends on a window of inputs
    parallel_for(r.size(), 4096, [&](std::size_t s, std::size_t e) {
        for (std::size_t k = s; k < e; ++k) {
            const std::size_t i0 = k >= nb - 1 ? k - (nb - 1) : 0;
            const std::size_t i1 = std::min(k, a.size() - 1);
            double acc = 0.0;
            for (std::size_t i = i0; i <= i1; ++i) acc += a[i] * b[k - i];
            r[k] = acc;
        }
    });
    return r;
}

py::tuple polydiv(py::handle u_obj, py::handle v_obj) {
    std::vector<double> u = trim(coeffs(u_obj));
    std::vector<double> v = trim(coeffs(v_obj));
    if (v.size() == 1 && v[0] == 0.0) throw py::value_error("division by the zero polynomial");
    if (u.size() < v.size()) return py::make_tuple(to_array({0.0}), to_array(u));
    const std::size_t nq = u.size() - v.size() + 1;
    std::vector<double> q(nq), r(u);
    for (std::size_t k = 0; k < nq; ++k) {
        const double f = r[k] / v[0];
        q[k] = f;
        for (std::size_t j = 0; j < v.size(); ++j) r[k + j] -= f * v[j];
    }
    std::vector<double> rem(r.begin() + static_cast<std::ptrdiff_t>(nq), r.end());
    // remove round-off noise
    double scale = 0.0;
    for (double x : u) scale = std::max(scale, std::fabs(x));
    for (double& x : rem)
        if (std::fabs(x) <= 1e-14 * scale) x = 0.0;
    return py::make_tuple(to_array(q), to_array(trim(rem)));
}

// Aberth-Ehrlich: all (complex) roots simultaneously, cubic convergence.
py::list roots(py::handle p_obj) {
    std::vector<double> c = trim(coeffs(p_obj));
    py::list out;
    if (c.size() <= 1) return out;
    std::size_t zeros = 0;
    while (c.size() > 1 && c.back() == 0.0) {
        c.pop_back();
        ++zeros;
    }
    const std::size_t n = c.size() - 1;
    std::vector<cd> z(n);
    if (n == 1) {
        z[0] = -c[1] / c[0];
    } else if (n > 1) {
        // radius from the coefficients (geometric bound)
        double r = 0.0;
        for (std::size_t k = 1; k <= n; ++k) r = std::max(r, std::pow(std::fabs(c[k] / c[0]), 1.0 / static_cast<double>(k)));
        if (r == 0.0) r = 1.0;
        for (std::size_t k = 0; k < n; ++k) {
            const double ang = 6.283185307179586476925286766559 * static_cast<double>(k) / static_cast<double>(n) + 0.4;
            z[k] = std::polar(r, ang);
        }
        auto eval = [&](cd x, cd& p, cd& dp) {
            p = c[0];
            dp = 0.0;
            for (std::size_t k = 1; k <= n; ++k) {
                dp = dp * x + p;
                p = p * x + c[k];
            }
        };
        for (int iter = 0; iter < 1000; ++iter) {
            bool done = true;
            for (std::size_t k = 0; k < n; ++k) {
                cd p, dp;
                eval(z[k], p, dp);
                if (p == 0.0) continue;
                if (dp == 0.0) {
                    z[k] += cd(1e-8, 1e-8) * std::max(1.0, std::abs(z[k]));
                    done = false;
                    continue;
                }
                const cd ratio = p / dp;
                cd sum = 0.0;
                for (std::size_t j = 0; j < n; ++j)
                    if (j != k) sum += 1.0 / (z[k] - z[j]);
                const cd w = ratio / (1.0 - ratio * sum);
                z[k] -= w;
                if (std::abs(w) > 4 * kEps * std::max(1.0, std::abs(z[k]))) done = false;
            }
            if (done) break;
        }
    }
    for (std::size_t k = 0; k < zeros; ++k) z.push_back(0.0);
    bool all_real = true;
    for (auto& x : z) {
        if (std::fabs(x.imag()) <= 1e-7 * std::max(1.0, std::abs(x))) x = cd(x.real(), 0.0);
        else all_real = false;
    }
    std::sort(z.begin(), z.end(), [](const cd& a, const cd& b) {
        return a.real() != b.real() ? a.real() > b.real() : a.imag() > b.imag();
    });
    for (const auto& x : z) {
        if (all_real) out.append(x.real());
        else out.append(x);
    }
    return out;
}

Array polyfit(py::handle x_obj, py::handle y_obj, int deg) {
    if (deg < 0) throw py::value_error("deg must be >= 0");
    ArrayRef x = as_input(x_obj);
    ArrayRef y = as_input(y_obj);
    const std::size_t m = x.size(), n = static_cast<std::size_t>(deg) + 1;
    if (y.size() != m) throw py::value_error("x and y must have the same length");
    if (m < n) throw py::value_error("need at least deg + 1 points");
    Array V = Array::mat(m, n);
    for (std::size_t i = 0; i < m; ++i) {
        double p = 1.0;
        for (std::size_t j = n; j-- > 0;) {
            V.ptr[i * n + j] = p;
            p *= x.ptr[i];
        }
    }
    // scale columns for better conditioning (like numpy)
    std::vector<double> scale(n, 0.0);
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) scale[j] += V.ptr[i * n + j] * V.ptr[i * n + j];
    for (auto& s : scale) s = s > 0 ? std::sqrt(s) : 1.0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) V.ptr[i * n + j] /= scale[j];
    Array yv = Array::vec(m);
    std::memcpy(yv.ptr, y.ptr, m * sizeof(double));
    py::object sol = least_squares(py::cast(V), py::cast(yv));
    Array c = sol.cast<Array>();
    Array out = Array::vec(n);
    for (std::size_t j = 0; j < n; ++j) out.ptr[j] = c.ptr[j] / scale[j];
    return out;
}

} // namespace

void register_algebra(py::module_& m) {
    m.def("polyval", &polyval, py::arg("p"), py::arg("x"),
          "Evaluate polynomial p (highest power first) at x (number or array)");
    m.def("polyder", [](py::handle p, int k) { return to_array(polyder_v(coeffs(p), k)); },
          py::arg("p"), py::arg("m") = 1, "Derivative of a polynomial");
    m.def("polyint", [](py::handle p, int k, double c) { return to_array(polyint_v(coeffs(p), k, c)); },
          py::arg("p"), py::arg("m") = 1, py::arg("k") = 0.0, "Antiderivative of a polynomial (constant k)");
    m.def("polyadd", [](py::handle a, py::handle b) { return to_array(polyadd_v(coeffs(a), coeffs(b), 1.0)); },
          py::arg("a"), py::arg("b"));
    m.def("polysub", [](py::handle a, py::handle b) { return to_array(polyadd_v(coeffs(a), coeffs(b), -1.0)); },
          py::arg("a"), py::arg("b"));
    m.def("polymul", [](py::handle a, py::handle b) { return to_array(convolve_v(coeffs(a), coeffs(b))); },
          py::arg("a"), py::arg("b"));
    m.def("convolve", [](py::handle a, py::handle b) { return to_array(convolve_v(coeffs(a), coeffs(b))); },
          py::arg("a"), py::arg("b"), "Full discrete convolution (same as numpy.convolve)");
    m.def("polydiv", &polydiv, py::arg("u"), py::arg("v"), "Polynomial division: returns (quotient, remainder)");
    m.def("roots", &roots, py::arg("p"),
          "All roots of a polynomial (list of floats, or complex numbers if any root is complex)");
    m.def("polyfit", &polyfit, py::arg("x"), py::arg("y"), py::arg("deg"),
          "Least-squares polynomial fit, coefficients highest power first");
}

} // namespace fopmath
