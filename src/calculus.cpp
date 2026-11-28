#include "kernels.hpp"
#include "ndarray.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <vector>

namespace fopmath {

using detail::psum_par;
using par::parallel_for;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kInf = std::numeric_limits<double>::infinity();

double call(py::handle f, double x) {
    return py::cast<double>(f(x));
}

// ------------------------------------------------------------ derivatives

// Central difference of order n (1..4), error O(h^2) for each.
template <class G>
double central(const G& g, double x, int n, double h) {
    switch (n) {
    case 1:
        return (g(x + h) - g(x - h)) / (2 * h);
    case 2:
        return (g(x + h) - 2 * g(x) + g(x - h)) / (h * h);
    case 3:
        return (g(x + 2 * h) - 2 * g(x + h) + 2 * g(x - h) - g(x - 2 * h)) / (2 * h * h * h);
    default:
        return (g(x + 2 * h) - 4 * g(x + h) + 6 * g(x) - 4 * g(x - h) + g(x - 2 * h)) / (h * h * h * h);
    }
}

// Ridders' method: Richardson extrapolation of shrinking central differences.
// Typically ~1e-10 relative accuracy instead of ~1e-6 for a single difference.
template <class G>
double ridders(const G& g, double x, int n, double h0) {
    constexpr int NTAB = 10;
    constexpr double CON = 1.4, CON2 = CON * CON, SAFE = 2.0;
    double a[NTAB][NTAB];
    double hh = h0;
    a[0][0] = central(g, x, n, hh);
    double err = kInf, ans = a[0][0];
    for (int i = 1; i < NTAB; ++i) {
        hh /= CON;
        a[0][i] = central(g, x, n, hh);
        double fac = CON2;
        for (int j = 1; j <= i; ++j) {
            a[j][i] = (a[j - 1][i] * fac - a[j - 1][i - 1]) / (fac - 1.0);
            fac *= CON2;
            const double errt = std::max(std::fabs(a[j][i] - a[j - 1][i]), std::fabs(a[j][i] - a[j - 1][i - 1]));
            if (errt <= err) {
                err = errt;
                ans = a[j][i];
            }
        }
        if (std::fabs(a[i][i] - a[i - 1][i - 1]) >= SAFE * err) break;
    }
    return ans;
}

double default_step(double x, int n) {
    const double scale = std::max(1.0, std::fabs(x));
    return scale * (n == 1 ? 0.1 : n == 2 ? 0.2 : 0.5);
}

double derivative(py::handle f, double x, int n, py::handle h) {
    if (n < 1 || n > 4) throw py::value_error("n must be 1, 2, 3 or 4");
    const double h0 = h.is_none() ? default_step(x, n) : py::cast<double>(h);
    if (!(h0 > 0)) throw py::value_error("h must be > 0");
    return ridders([&](double t) { return call(f, t); }, x, n, h0);
}

Array gradient_at(py::handle f, py::handle point) {
    ArrayRef p = as_input(point);
    const std::size_t n = p.size();
    std::vector<double> x(p.ptr, p.ptr + n);
    Array g = Array::vec(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double xi = x[i];
        auto gi = [&](double t) {
            py::list arg(n);
            for (std::size_t k = 0; k < n; ++k) PyList_SET_ITEM(arg.ptr(), k, PyFloat_FromDouble(k == i ? t : x[k]));
            return py::cast<double>(f(arg));
        };
        g.ptr[i] = ridders(gi, xi, 1, default_step(xi, 1));
    }
    return g;
}

// ---------------------------------------------------------- integration

// Gauss-Kronrod 7-15 nodes and weights (QUADPACK).
constexpr double xgk[8] = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                           0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                           0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                           0.207784955007898467600689403773245, 0.0};
constexpr double wgk[8] = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                           0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                           0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                           0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
constexpr double wg[4] = {0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
                          0.381830050505118944950369775488975, 0.417959183673469387755102040816327};

struct Segment {
    double a, b, value, error;
    bool operator<(const Segment& o) const { return error < o.error; }
};

template <class G>
Segment gk15(const G& g, double a, double b) {
    const double c = 0.5 * (a + b), h = 0.5 * (b - a);
    const double fc = g(c);
    double resk = fc * wgk[7];
    double resg = fc * wg[3];
    for (int j = 0; j < 3; ++j) {
        const int k = 2 * j + 1;
        const double s = g(c - h * xgk[k]) + g(c + h * xgk[k]);
        resg += wg[j] * s;
        resk += wgk[k] * s;
    }
    for (int j = 0; j < 4; ++j) {
        const int k = 2 * j;
        resk += wgk[k] * (g(c - h * xgk[k]) + g(c + h * xgk[k]));
    }
    return {a, b, resk * h, std::fabs((resk - resg) * h)};
}

template <class G>
double adaptive(const G& g, double a, double b, double abs_tol, double rel_tol, int max_intervals) {
    std::priority_queue<Segment> heap;
    Segment first = gk15(g, a, b);
    double total = first.value, err = first.error;
    heap.push(first);
    int count = 1;
    while (err > std::max(abs_tol, rel_tol * std::fabs(total))) {
        if (count >= max_intervals) {
            PyErr_WarnEx(PyExc_RuntimeWarning, "integrate: maximum number of intervals reached, result may be inaccurate", 1);
            break;
        }
        Segment worst = heap.top();
        heap.pop();
        const double mid = 0.5 * (worst.a + worst.b);
        Segment l = gk15(g, worst.a, mid), r = gk15(g, mid, worst.b);
        total += l.value + r.value - worst.value;
        err += l.error + r.error - worst.error;
        heap.push(l);
        heap.push(r);
        ++count;
    }
    // Re-sum to remove drift from the running updates.
    double sum = 0.0;
    while (!heap.empty()) {
        sum += heap.top().value;
        heap.pop();
    }
    return sum;
}

double integrate(py::handle f, double a, double b, double abs_tol, double rel_tol, int max_intervals) {
    if (std::isnan(a) || std::isnan(b)) throw py::value_error("bounds must not be NaN");
    if (a == b) return 0.0;
    if (a > b) return -integrate(f, b, a, abs_tol, rel_tol, max_intervals);
    if (std::isinf(a) && std::isinf(b)) {
        auto g = [&](double t) {
            const double d = 1.0 - t * t;
            return call(f, t / d) * (1.0 + t * t) / (d * d);
        };
        return adaptive(g, -1.0, 1.0, abs_tol, rel_tol, max_intervals);
    }
    if (std::isinf(b)) {
        auto g = [&](double t) {
            const double d = 1.0 - t;
            return call(f, a + t / d) / (d * d);
        };
        return adaptive(g, 0.0, 1.0, abs_tol, rel_tol, max_intervals);
    }
    if (std::isinf(a)) {
        auto g = [&](double t) { return call(f, b - (1.0 - t) / t) / (t * t); };
        return adaptive(g, 0.0, 1.0, abs_tol, rel_tol, max_intervals);
    }
    return adaptive([&](double x) { return call(f, x); }, a, b, abs_tol, rel_tol, max_intervals);
}

// --------------------------------------------------------------- roots

double brent_root(py::handle f, double a, double b, double tol, int max_iter) {
    double fa = call(f, a), fb = call(f, b);
    if (fa == 0.0) return a;
    if (fb == 0.0) return b;
    if ((fa > 0) == (fb > 0)) throw py::value_error("f(a) and f(b) must have opposite signs");
    double c = b, fc = fb, d = b - a, e = d;
    for (int iter = 0; iter < max_iter; ++iter) {
        if ((fb > 0) == (fc > 0)) {
            c = a;
            fc = fa;
            e = d = b - a;
        }
        if (std::fabs(fc) < std::fabs(fb)) {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        const double tol1 = 2.0 * kEps * std::fabs(b) + 0.5 * tol;
        const double xm = 0.5 * (c - b);
        if (std::fabs(xm) <= tol1 || fb == 0.0) return b;
        if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
            double p, q, r;
            const double s = fb / fa;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0) q = -q;
            p = std::fabs(p);
            const double min1 = 3.0 * xm * q - std::fabs(tol1 * q);
            const double min2 = std::fabs(e * q);
            if (2.0 * p < std::min(min1, min2)) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        b += std::fabs(d) > tol1 ? d : std::copysign(tol1, xm);
        fb = call(f, b);
    }
    throw py::value_error("find_root did not converge");
}

double newton(py::handle f, double x, py::handle fprime, double tol, int max_iter) {
    for (int i = 0; i < max_iter; ++i) {
        const double fx = call(f, x);
        if (fx == 0.0) return x;
        double d;
        if (fprime.is_none()) {
            const double h = std::cbrt(kEps) * std::max(1.0, std::fabs(x));
            d = (call(f, x + h) - call(f, x - h)) / (2 * h);
        } else {
            d = call(fprime, x);
        }
        if (d == 0.0 || !std::isfinite(d)) throw py::value_error("newton: derivative is zero or not finite");
        const double step = fx / d;
        x -= step;
        if (!std::isfinite(x)) throw py::value_error("newton diverged");
        if (std::fabs(step) <= tol * std::max(1.0, std::fabs(x))) return x;
    }
    throw py::value_error("newton did not converge (try find_root with a bracket)");
}

// Brent's minimisation (golden section + parabolic steps).
double brent_min(py::handle f, double a, double b, double tol, int max_iter, double sign) {
    if (a > b) std::swap(a, b);
    constexpr double CGOLD = 0.3819660112501051;
    constexpr double ZEPS = 1e-21;
    double x = a + CGOLD * (b - a), w = x, v = x;
    double fx = sign * call(f, x), fw = fx, fv = fx;
    double d = 0.0, e = 0.0;
    for (int iter = 0; iter < max_iter; ++iter) {
        const double xm = 0.5 * (a + b);
        const double tol1 = tol * std::fabs(x) + ZEPS, tol2 = 2.0 * tol1;
        if (std::fabs(x - xm) <= tol2 - 0.5 * (b - a)) return x;
        bool golden = true;
        if (std::fabs(e) > tol1) {
            double r = (x - w) * (fx - fv);
            double q = (x - v) * (fx - fw);
            double p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if (q > 0) p = -p;
            q = std::fabs(q);
            const double etemp = e;
            e = d;
            if (!(std::fabs(p) >= std::fabs(0.5 * q * etemp) || p <= q * (a - x) || p >= q * (b - x))) {
                d = p / q;
                const double u = x + d;
                if (u - a < tol2 || b - u < tol2) d = std::copysign(tol1, xm - x);
                golden = false;
            }
        }
        if (golden) {
            e = (x >= xm) ? a - x : b - x;
            d = CGOLD * e;
        }
        const double u = std::fabs(d) >= tol1 ? x + d : x + std::copysign(tol1, d);
        const double fu = sign * call(f, u);
        if (fu <= fx) {
            if (u >= x) a = x; else b = x;
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if (u < x) a = u; else b = u;
            if (fu <= fw || w == x) {
                v = w; w = u;
                fv = fw; fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u;
                fv = fu;
            }
        }
    }
    return x;
}

// ------------------------------------------------------------------ ODE

// Dormand-Prince 5(4) with adaptive step size (same method as scipy's RK45).
class OdeSolver {
public:
    OdeSolver(py::handle f, bool scalar, std::size_t dim, double rtol, double atol)
        : f_(f), scalar_(scalar), n_(dim), rtol_(rtol), atol_(atol) {
        for (auto* k : {&k1_, &k2_, &k3_, &k4_, &k5_, &k6_, &k7_, &tmp_, &ynew_}) k->resize(n_);
    }

    void eval(double t, const std::vector<double>& y, std::vector<double>& out) {
        py::object yo;
        if (scalar_) {
            yo = py::float_(y[0]);
        } else {
            py::list l(n_);
            for (std::size_t i = 0; i < n_; ++i) PyList_SET_ITEM(l.ptr(), i, PyFloat_FromDouble(y[i]));
            yo = std::move(l);
        }
        py::object r = f_(t, yo);
        ArrayRef v = as_input(r);
        if (v.size() != n_) throw py::value_error("f(t, y) must return as many values as y has");
        std::memcpy(out.data(), v.ptr, n_ * sizeof(double));
    }

    void start(double t, const std::vector<double>& y) { eval(t, y, k1_); }

    // Advances (t, y) to t_end. Calls record(t, y) after every accepted step if given.
    template <class Rec>
    void advance(double& t, std::vector<double>& y, double t_end, double& h, const Rec& record) {
        const double dir = t_end > t ? 1.0 : -1.0;
        while (dir * (t_end - t) > 0) {
            if (++steps_ > 5000000) throw py::value_error("solve_ode: too many steps (stiff problem?)");
            if (dir * (t + h - t_end) > 0) h = t_end - t;
            step(t, y, h);
            double err = 0.0;
            for (std::size_t i = 0; i < n_; ++i) {
                const double sc = atol_ + rtol_ * std::max(std::fabs(y[i]), std::fabs(ynew_[i]));
                const double e = tmp_[i] / sc;
                err += e * e;
            }
            err = std::sqrt(err / static_cast<double>(n_));
            if (!std::isfinite(err)) err = 1e10;
            const double factor = err == 0.0 ? 5.0 : std::min(5.0, std::max(0.2, 0.9 * std::pow(err, -0.2)));
            if (err <= 1.0) {
                t = (h == t_end - t) ? t_end : t + h;
                y.swap(ynew_);
                k1_.swap(k7_);  // FSAL
                record(t, y);
            }
            h *= factor;
            if (std::fabs(h) < 16 * kEps * std::max(1.0, std::fabs(t))) {
                throw py::value_error("solve_ode: step size became too small");
            }
        }
    }

private:
    void step(double t, const std::vector<double>& y, double h) {
        const std::size_t n = n_;
        auto stage = [&](std::vector<double>& out, double c, std::initializer_list<std::pair<const std::vector<double>*, double>> terms) {
            for (std::size_t i = 0; i < n; ++i) {
                double s = y[i];
                for (const auto& tm : terms) s += h * tm.second * (*tm.first)[i];
                tmp_[i] = s;
            }
            eval(t + c * h, tmp_, out);
        };
        stage(k2_, 1.0 / 5, {{&k1_, 1.0 / 5}});
        stage(k3_, 3.0 / 10, {{&k1_, 3.0 / 40}, {&k2_, 9.0 / 40}});
        stage(k4_, 4.0 / 5, {{&k1_, 44.0 / 45}, {&k2_, -56.0 / 15}, {&k3_, 32.0 / 9}});
        stage(k5_, 8.0 / 9, {{&k1_, 19372.0 / 6561}, {&k2_, -25360.0 / 2187}, {&k3_, 64448.0 / 6561}, {&k4_, -212.0 / 729}});
        stage(k6_, 1.0, {{&k1_, 9017.0 / 3168}, {&k2_, -355.0 / 33}, {&k3_, 46732.0 / 5247}, {&k4_, 49.0 / 176}, {&k5_, -5103.0 / 18656}});
        for (std::size_t i = 0; i < n; ++i) {
            ynew_[i] = y[i] + h * (35.0 / 384 * k1_[i] + 500.0 / 1113 * k3_[i] + 125.0 / 192 * k4_[i] -
                                   2187.0 / 6784 * k5_[i] + 11.0 / 84 * k6_[i]);
        }
        eval(t + h, ynew_, k7_);
        for (std::size_t i = 0; i < n; ++i) {
            tmp_[i] = h * (71.0 / 57600 * k1_[i] - 71.0 / 16695 * k3_[i] + 71.0 / 1920 * k4_[i] -
                           17253.0 / 339200 * k5_[i] + 22.0 / 525 * k6_[i] - 1.0 / 40 * k7_[i]);
        }
    }

    py::handle f_;
    bool scalar_;
    std::size_t n_;
    double rtol_, atol_;
    long long steps_ = 0;
    std::vector<double> k1_, k2_, k3_, k4_, k5_, k6_, k7_, tmp_, ynew_;
};

py::tuple solve_ode(py::handle f, py::handle y0_obj, py::handle t_span, py::handle t_eval,
                    double rtol, double atol) {
    ArrayRef y0r = as_input(y0_obj);
    const bool scalar = y0r.ndim == 0;
    const std::size_t n = y0r.size();
    if (n == 0) throw py::value_error("y0 must not be empty");
    py::sequence span = py::reinterpret_borrow<py::sequence>(t_span);
    if (span.size() != 2) throw py::value_error("t_span must be (t0, t1)");
    const double t0 = py::cast<double>(span[0]), t1 = py::cast<double>(span[1]);
    std::vector<double> y(y0r.ptr, y0r.ptr + n);

    OdeSolver solver(f, scalar, n, rtol, atol);
    solver.start(t0, y);
    std::vector<double> ts{t0};
    std::vector<double> ys(y);
    double t = t0;
    double h = (t1 - t0) * 1e-3;
    if (h == 0.0) h = 1e-3;

    if (t_eval.is_none()) {
        solver.advance(t, y, t1, h, [&](double tt, const std::vector<double>& yy) {
            ts.push_back(tt);
            ys.insert(ys.end(), yy.begin(), yy.end());
        });
    } else {
        ArrayRef te = as_input(t_eval);
        ts.clear();
        ys.clear();
        auto none = [](double, const std::vector<double>&) {};
        for (std::size_t i = 0; i < te.size(); ++i) {
            const double target = te.ptr[i];
            if ((t1 >= t0 && (target < t - 1e-15 || target > t1)) || (t1 < t0 && (target > t + 1e-15 || target < t1))) {
                throw py::value_error("t_eval must be sorted and inside t_span");
            }
            if (target != t) {
                if ((target - t) * h < 0) h = -h;
                solver.advance(t, y, target, h, none);
            }
            ts.push_back(t);
            ys.insert(ys.end(), y.begin(), y.end());
        }
    }
    Array T = Array::vec(ts.size());
    std::memcpy(T.ptr, ts.data(), ts.size() * sizeof(double));
    Array Y = scalar ? Array::vec(ts.size()) : Array::mat(ts.size(), n);
    std::memcpy(Y.ptr, ys.data(), ys.size() * sizeof(double));
    return py::make_tuple(T, Y);
}

// ------------------------------------------------------ calculus on data

double trapz(py::handle y_obj, py::handle x_obj, double dx) {
    ArrayRef y = as_input(y_obj);
    const std::size_t n = y.size();
    if (n < 2) return 0.0;
    const double* p = y.ptr;
    if (x_obj.is_none()) {
        py::gil_scoped_release nogil;
        const double inner = psum_par(n - 2, [p](std::size_t i) { return p[i + 1]; });
        return dx * (inner + 0.5 * (p[0] + p[n - 1]));
    }
    ArrayRef x = as_input(x_obj);
    if (x.size() != n) throw py::value_error("x and y must have the same length");
    const double* q = x.ptr;
    py::gil_scoped_release nogil;
    return 0.5 * psum_par(n - 1, [p, q](std::size_t i) { return (q[i + 1] - q[i]) * (p[i] + p[i + 1]); });
}

double simpson(py::handle y_obj, double dx) {
    ArrayRef y = as_input(y_obj);
    const std::size_t n = y.size();
    const double* p = y.ptr;
    if (n < 2) return 0.0;
    if (n == 2) return 0.5 * dx * (p[0] + p[1]);
    py::gil_scoped_release nogil;
    auto simpson_even = [p](std::size_t intervals) {  // intervals is even, starts at 0
        const std::size_t half = intervals / 2;
        const double odd = psum_par(half, [p](std::size_t i) { return p[2 * i + 1]; });
        const double even = half > 1 ? psum_par(half - 1, [p](std::size_t i) { return p[2 * i + 2]; }) : 0.0;
        return p[0] + 4.0 * odd + 2.0 * even + p[intervals];
    };
    const std::size_t N = n - 1;
    if (N % 2 == 0) return dx / 3.0 * simpson_even(N);
    // odd number of intervals: Simpson 3/8 rule on the last three
    const double tail = 3.0 * dx / 8.0 * (p[N - 3] + 3 * p[N - 2] + 3 * p[N - 1] + p[N]);
    return (N > 3 ? dx / 3.0 * simpson_even(N - 3) : 0.0) + tail;
}

Array cumtrapz(py::handle y_obj, double dx) {
    ArrayRef y = as_input(y_obj);
    const std::size_t n = y.size();
    Array out = Array::vec(n);
    if (n == 0) return out;
    out.ptr[0] = 0.0;
    double s = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        s += 0.5 * dx * (y.ptr[i - 1] + y.ptr[i]);
        out.ptr[i] = s;
    }
    return out;
}

Array gradient(py::handle y_obj, py::handle spacing) {
    ArrayRef y = as_input(y_obj);
    const std::size_t n = y.size();
    if (n < 2) throw py::value_error("gradient needs at least 2 values");
    const double* p = y.ptr;
    Array g = Array::vec(n);
    double* o = g.ptr;
    ArrayRef x;
    bool uniform = true;
    double dx = 1.0;
    if (!spacing.is_none()) {
        x = as_input(spacing);
        if (x.ndim == 0) {
            dx = x.ptr[0];
        } else {
            if (x.size() != n) throw py::value_error("x and y must have the same length");
            uniform = false;
        }
    }
    const double* q = x.ptr;
    py::gil_scoped_release nogil;
    if (uniform) {
        o[0] = (p[1] - p[0]) / dx;
        o[n - 1] = (p[n - 1] - p[n - 2]) / dx;
        const double inv2 = 1.0 / (2 * dx);
        parallel_for(n - 2, 1 << 16, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b + 1; i < e + 1; ++i) o[i] = (p[i + 1] - p[i - 1]) * inv2;
        });
    } else {
        o[0] = (p[1] - p[0]) / (q[1] - q[0]);
        o[n - 1] = (p[n - 1] - p[n - 2]) / (q[n - 1] - q[n - 2]);
        for (std::size_t i = 1; i + 1 < n; ++i) {
            const double hs = q[i] - q[i - 1], hd = q[i + 1] - q[i];
            o[i] = (hs * hs * p[i + 1] - hd * hd * p[i - 1] + (hd * hd - hs * hs) * p[i]) / (hs * hd * (hd + hs));
        }
    }
    return g;
}

Array diff(py::handle y_obj, int order) {
    if (order < 0) throw py::value_error("n must be >= 0");
    ArrayRef y = as_input(y_obj);
    std::vector<double> v(y.ptr, y.ptr + y.size());
    for (int k = 0; k < order && !v.empty(); ++k) {
        for (std::size_t i = 0; i + 1 < v.size(); ++i) v[i] = v[i + 1] - v[i];
        v.pop_back();
    }
    Array out = Array::vec(v.size());
    std::memcpy(out.ptr, v.data(), v.size() * sizeof(double));
    return out;
}

} // namespace

void register_calculus(py::module_& m) {
    m.def("derivative", &derivative, py::arg("f"), py::arg("x"), py::arg("n") = 1, py::arg("h") = py::none(),
          "n-th derivative (n = 1..4) of f at x, using Ridders' extrapolation (~1e-10 accurate)");
    m.def("grad", &gradient_at, py::arg("f"), py::arg("point"),
          "Gradient of f(list) -> float at point (list of partial derivatives)");
    m.def("integrate", &integrate, py::arg("f"), py::arg("a"), py::arg("b"), py::arg("abs_tol") = 1e-10,
          py::arg("rel_tol") = 1e-10, py::arg("max_intervals") = 2000,
          "Definite integral of f from a to b (adaptive Gauss-Kronrod). a/b may be float('inf').");
    m.def("find_root", &brent_root, py::arg("f"), py::arg("a"), py::arg("b"), py::arg("tol") = 1e-12,
          py::arg("max_iter") = 200, "Root of f in [a, b] (Brent's method). f(a) and f(b) must differ in sign.");
    m.def("newton", &newton, py::arg("f"), py::arg("x0"), py::arg("fprime") = py::none(), py::arg("tol") = 1e-12,
          py::arg("max_iter") = 100, "Root of f near x0 (Newton's method)");
    m.def("find_minimum", [](py::handle f, double a, double b, double tol, int it) { return brent_min(f, a, b, tol, it, 1.0); },
          py::arg("f"), py::arg("a"), py::arg("b"), py::arg("tol") = 1.5e-8, py::arg("max_iter") = 500,
          "x in [a, b] where f is minimal (Brent)");
    m.def("find_maximum", [](py::handle f, double a, double b, double tol, int it) { return brent_min(f, a, b, tol, it, -1.0); },
          py::arg("f"), py::arg("a"), py::arg("b"), py::arg("tol") = 1.5e-8, py::arg("max_iter") = 500,
          "x in [a, b] where f is maximal (Brent)");
    m.def("solve_ode", &solve_ode, py::arg("f"), py::arg("y0"), py::arg("t_span"), py::arg("t_eval") = py::none(),
          py::arg("rtol") = 1e-8, py::arg("atol") = 1e-10,
          "Solve y' = f(t, y) from t_span[0] to t_span[1] (adaptive RK45). Returns (t, y).");
    m.def("trapz", &trapz, py::arg("y"), py::arg("x") = py::none(), py::arg("dx") = 1.0,
          "Integral of sampled data (trapezoid rule)");
    m.def("simpson", &simpson, py::arg("y"), py::arg("dx") = 1.0, "Integral of evenly spaced data (Simpson's rule)");
    m.def("cumtrapz", &cumtrapz, py::arg("y"), py::arg("dx") = 1.0, "Running integral, starts at 0");
    m.def("gradient", &gradient, py::arg("y"), py::arg("spacing") = py::none(),
          "Numerical derivative of sampled data (like numpy.gradient). spacing: dx or x values.");
    m.def("diff", &diff, py::arg("y"), py::arg("n") = 1, "Differences y[i+1] - y[i], n times");
}

} // namespace fopmath
