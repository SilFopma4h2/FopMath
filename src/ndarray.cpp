#include "ndarray.hpp"

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>  // vForce: fast SIMD exp/log/sin/...
#endif
#include "kernels.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fopmath {

using par::parallel_for;

namespace {

// Elements per parallel chunk. Memory-bound ops need big chunks to be worth
// a thread; expensive math (exp, sin, pow) pays off much earlier.
constexpr std::size_t kCheap = 1 << 16;
constexpr std::size_t kHeavy = 1 << 12;
using detail::kReduce;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------- memory

// Cache for big freed blocks. A fresh 80 MB malloc costs ~20k page faults
// (the OS must zero every page on first touch); re-using an already-touched
// block skips all of that, which makes temporaries like (a * 2 + 1) much
// faster. Bounded, so memory use stays predictable.
class BlockCache {
public:
    static constexpr std::size_t kMinBytes = 1 << 20;   // only blocks >= 1 MB
    static constexpr std::size_t kMaxBlocks = 8;

    void* take(std::size_t bytes) {
        std::lock_guard<std::mutex> lk(m_);
        for (std::size_t i = 0; i < blocks_.size(); ++i) {
            if (blocks_[i].bytes == bytes) {
                void* p = blocks_[i].ptr;
                total_ -= bytes;
                blocks_.erase(blocks_.begin() + static_cast<std::ptrdiff_t>(i));
                return p;
            }
        }
        return nullptr;
    }

    void give(void* p, std::size_t bytes) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (limit_ > 0 && bytes <= limit_) {
                while (!blocks_.empty() && (blocks_.size() >= kMaxBlocks || total_ + bytes > limit_)) {
                    std::free(blocks_.front().ptr);  // drop the oldest
                    total_ -= blocks_.front().bytes;
                    blocks_.erase(blocks_.begin());
                }
                blocks_.push_back({p, bytes});
                total_ += bytes;
                return;
            }
        }
        std::free(p);
    }

    void set_limit(std::size_t bytes) {
        std::lock_guard<std::mutex> lk(m_);
        limit_ = bytes;
        while (!blocks_.empty() && total_ > limit_) {
            std::free(blocks_.front().ptr);
            total_ -= blocks_.front().bytes;
            blocks_.erase(blocks_.begin());
        }
    }

    std::size_t cached() {
        std::lock_guard<std::mutex> lk(m_);
        return total_;
    }

private:
    struct Block {
        void* ptr;
        std::size_t bytes;
    };
    std::mutex m_;
    std::vector<Block> blocks_;
    std::size_t total_ = 0;
    std::size_t limit_ = std::size_t(256) << 20;  // 256 MB
};

BlockCache& block_cache() {
    static BlockCache* cache = new BlockCache();  // leaked: safe during interpreter shutdown
    return *cache;
}

std::shared_ptr<double> allocate(std::size_t n, bool zero = false) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        throw std::bad_alloc();
    }
    std::size_t bytes = std::max<std::size_t>(n, 1) * sizeof(double);
    if (zero) {
        // calloc: the OS hands out zero pages lazily, so this is almost free.
        void* p = std::calloc(1, bytes);
        if (!p) throw std::bad_alloc();
        return std::shared_ptr<double>(static_cast<double*>(p), [](double* q) { std::free(q); });
    }
    if (bytes >= BlockCache::kMinBytes) {
        bytes = (bytes + 4095) & ~static_cast<std::size_t>(4095);  // page multiple -> more cache hits
        void* p = block_cache().take(bytes);
        if (!p) p = std::malloc(bytes);
        if (!p) throw std::bad_alloc();  // -> MemoryError in Python
        return std::shared_ptr<double>(static_cast<double*>(p),
                                       [bytes](double* q) { block_cache().give(q, bytes); });
    }
    void* p = std::malloc(bytes);
    if (!p) throw std::bad_alloc();
    return std::shared_ptr<double>(static_cast<double*>(p), [](double* q) { std::free(q); });
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::bad_alloc();
    }
    return a * b;
}

} // namespace

Array Array::make(int ndim, std::size_t d0, std::size_t d1, bool zero) {
    Array a;
    a.ndim = ndim;
    a.d0 = d0;
    a.d1 = ndim == 2 ? d1 : 1;
    a.buf = allocate(checked_mul(a.d0, a.d1), zero);
    a.ptr = a.buf.get();
    return a;
}

namespace {

// ------------------------------------------------------------ conversion

ArrayRef scalar_ref(double v) {
    ArrayRef r;
    r.owned = allocate(1);
    r.owned.get()[0] = v;
    r.ptr = r.owned.get();
    r.ndim = 0;
    r.d0 = 1;
    r.d1 = 1;
    return r;
}

double to_double(PyObject* o) {
    double v = PyFloat_AsDouble(o);
    if (v == -1.0 && PyErr_Occurred()) {
        throw py::error_already_set();
    }
    return v;
}

template <class T>
void convert_buffer(const py::buffer_info& info, double* dst) {
    const char* base = static_cast<const char*>(info.ptr);
    auto read = [](const char* p) {
        T v;
        std::memcpy(&v, p, sizeof(T));
        return static_cast<double>(v);
    };
    if (info.ndim == 0) {
        dst[0] = read(base);
    } else if (info.ndim == 1) {
        for (py::ssize_t i = 0; i < info.shape[0]; ++i) {
            dst[i] = read(base + i * info.strides[0]);
        }
    } else {
        std::size_t k = 0;
        for (py::ssize_t i = 0; i < info.shape[0]; ++i) {
            for (py::ssize_t j = 0; j < info.shape[1]; ++j) {
                dst[k++] = read(base + i * info.strides[0] + j * info.strides[1]);
            }
        }
    }
}

void convert_any(const py::buffer_info& info, char kind, double* dst) {
    const auto sz = info.itemsize;
    switch (kind) {
    case 'd':
        if (sz == 8) { convert_buffer<double>(info, dst); return; }
        break;
    case 'f':
        if (sz == 4) { convert_buffer<float>(info, dst); return; }
        break;
    case 'g':
        if (sz == static_cast<py::ssize_t>(sizeof(long double))) {
            convert_buffer<long double>(info, dst);
            return;
        }
        break;
    case '?':
        convert_buffer<std::uint8_t>(info, dst);
        return;
    case 'b': case 'h': case 'i': case 'l': case 'q': case 'n':
        if (sz == 1) { convert_buffer<std::int8_t>(info, dst); return; }
        if (sz == 2) { convert_buffer<std::int16_t>(info, dst); return; }
        if (sz == 4) { convert_buffer<std::int32_t>(info, dst); return; }
        if (sz == 8) { convert_buffer<std::int64_t>(info, dst); return; }
        break;
    case 'B': case 'H': case 'I': case 'L': case 'Q': case 'N':
        if (sz == 1) { convert_buffer<std::uint8_t>(info, dst); return; }
        if (sz == 2) { convert_buffer<std::uint16_t>(info, dst); return; }
        if (sz == 4) { convert_buffer<std::uint32_t>(info, dst); return; }
        if (sz == 8) { convert_buffer<std::uint64_t>(info, dst); return; }
        break;
    default:
        break;
    }
    throw py::type_error("unsupported array dtype '" + info.format + "' (use numbers)");
}

ArrayRef from_buffer(py::handle obj) {
    auto info = std::make_unique<py::buffer_info>(py::reinterpret_borrow<py::buffer>(obj).request());
    if (info->ndim > 2) {
        throw py::value_error("FopMath supports 1-D and 2-D arrays only");
    }
    ArrayRef r;
    r.ndim = static_cast<int>(info->ndim);
    r.d0 = info->ndim >= 1 ? static_cast<std::size_t>(info->shape[0]) : 1;
    r.d1 = info->ndim == 2 ? static_cast<std::size_t>(info->shape[1]) : 1;

    std::string f = info->format;
    std::size_t pos = 0;
    while (pos < f.size() && std::strchr("@=<", f[pos])) {
        ++pos;
    }
    if (pos < f.size() && (f[pos] == '>' || f[pos] == '!')) {
        throw py::type_error("big-endian arrays are not supported");
    }
    if (f.size() - pos != 1) {
        throw py::type_error("unsupported array dtype '" + f + "'");
    }
    char kind = f[pos];

    const auto it = info->itemsize;
    bool contiguous = true;
    if (info->ndim == 1) {
        contiguous = r.d0 <= 1 || info->strides[0] == it;
    } else if (info->ndim == 2) {
        contiguous = (r.d1 <= 1 || info->strides[1] == it) &&
                     (r.d0 <= 1 || info->strides[0] == it * static_cast<py::ssize_t>(r.d1));
    }
    if (kind == 'd' && it == 8 && contiguous) {
        r.ptr = static_cast<const double*>(info->ptr);  // zero-copy
        r.view = std::move(info);
        return r;
    }
    r.owned = allocate(r.size());
    convert_any(*info, kind, r.owned.get());
    r.ptr = r.owned.get();
    return r;
}

bool is_text(PyObject* o) {
    return PyUnicode_Check(o) || PyBytes_Check(o) || PyByteArray_Check(o);
}

ArrayRef from_sequence(py::handle obj) {
    py::object fast = py::reinterpret_steal<py::object>(PySequence_Fast(obj.ptr(), "expected a sequence"));
    if (!fast) {
        throw py::error_already_set();
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast.ptr());
    PyObject** items = PySequence_Fast_ITEMS(fast.ptr());
    ArrayRef r;
    const bool nested = n > 0 && PySequence_Check(items[0]) && !is_text(items[0]);
    if (!nested) {
        r.ndim = 1;
        r.d0 = static_cast<std::size_t>(n);
        r.owned = allocate(r.d0);
        double* dst = r.owned.get();
        for (Py_ssize_t i = 0; i < n; ++i) {
            dst[i] = to_double(items[i]);
        }
        r.ptr = dst;
        return r;
    }
    ArrayRef first = as_input(items[0]);
    if (first.ndim != 1) {
        throw py::value_error("FopMath supports 1-D and 2-D arrays only");
    }
    r.ndim = 2;
    r.d0 = static_cast<std::size_t>(n);
    r.d1 = first.d0;
    r.owned = allocate(checked_mul(r.d0, r.d1));
    double* dst = r.owned.get();
    std::memcpy(dst, first.ptr, r.d1 * sizeof(double));
    for (Py_ssize_t i = 1; i < n; ++i) {
        ArrayRef row = as_input(items[i]);
        if (row.ndim != 1 || row.d0 != r.d1) {
            throw py::value_error("all rows must be lists of the same length");
        }
        std::memcpy(dst + static_cast<std::size_t>(i) * r.d1, row.ptr, r.d1 * sizeof(double));
    }
    r.ptr = dst;
    return r;
}

} // namespace

ArrayRef as_input(py::handle obj) {
    PyObject* o = obj.ptr();
    if (py::isinstance<Array>(obj)) {
        Array& a = obj.cast<Array&>();
        ArrayRef r;
        r.ptr = a.ptr;
        r.ndim = a.ndim;
        r.d0 = a.d0;
        r.d1 = a.d1;
        r.owned = a.buf;
        return r;
    }
    if (PyFloat_Check(o) || PyLong_Check(o)) {
        return scalar_ref(to_double(o));
    }
    if (is_text(o)) {
        throw py::type_error("expected numbers, got text");
    }
    if (PyObject_CheckBuffer(o)) {
        return from_buffer(obj);
    }
    if (PySequence_Check(o)) {
        return from_sequence(obj);
    }
    if (PyNumber_Check(o)) {
        double v = PyFloat_AsDouble(o);
        if (v == -1.0 && PyErr_Occurred()) {
            PyErr_Clear();
            throw py::type_error("expected a number, list, fm.Array or numpy array");
        }
        return scalar_ref(v);
    }
    throw py::type_error("expected a number, list, fm.Array or numpy array");
}

Array copy_of(const ArrayRef& a) {
    Array out = Array::make(a.ndim == 2 ? 2 : 1, a.d0, a.d1);
    const double* src = a.ptr;
    double* dst = out.ptr;
    parallel_for(a.size(), kCheap, [&](std::size_t b, std::size_t e) {
        std::memcpy(dst + b, src + b, (e - b) * sizeof(double));
    });
    return out;
}

Array as_matrix_copy(py::handle obj, const char* what) {
    ArrayRef a = as_input(obj);
    if (a.ndim != 2) {
        throw py::value_error(std::string(what) + " must be a 2-D array");
    }
    return copy_of(a);
}

// ---------------------------------------------------------------- kernels

namespace {

using detail::psum;
using detail::psum_par;

template <bool IsMin>
double extreme_serial(const double* p, std::size_t n, bool& nan) {
    const double init = IsMin ? kInf : -kInf;
    double a[8] = {init, init, init, init, init, init, init, init};
    int bad = 0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            double v = p[i + k];
            a[k] = IsMin ? (v < a[k] ? v : a[k]) : (v > a[k] ? v : a[k]);
            bad |= (v != v);
        }
    }
    for (; i < n; ++i) {
        double v = p[i];
        a[0] = IsMin ? (v < a[0] ? v : a[0]) : (v > a[0] ? v : a[0]);
        bad |= (v != v);
    }
    double r = a[0];
    for (int k = 1; k < 8; ++k) {
        r = IsMin ? std::min(r, a[k]) : std::max(r, a[k]);
    }
    nan = bad != 0;
    return r;
}

template <bool IsMin>
double extreme_par(const double* p, std::size_t n) {
    if (n == 0) {
        throw py::value_error("zero-size array has no minimum/maximum");
    }
    const std::size_t nch = (n + kReduce - 1) / kReduce;
    std::vector<double> part(nch);
    std::vector<char> nan(nch, 0);
    parallel_for(n, kReduce, [&](std::size_t b, std::size_t e) {
        bool bad = false;
        part[b / kReduce] = extreme_serial<IsMin>(p + b, e - b, bad);
        nan[b / kReduce] = bad;
    });
    double r = part[0];
    for (std::size_t c = 0; c < nch; ++c) {
        if (nan[c]) {
            return kNaN;  // like numpy: NaN wins
        }
        r = IsMin ? std::min(r, part[c]) : std::max(r, part[c]);
    }
    return r;
}

template <bool IsMin>
std::size_t arg_extreme(const double* p, std::size_t n) {
    if (n == 0) {
        throw py::value_error("argmin/argmax of an empty array");
    }
    const std::size_t nch = (n + kReduce - 1) / kReduce;
    std::vector<std::size_t> idx(nch);
    parallel_for(n, kReduce, [&](std::size_t b, std::size_t e) {
        std::size_t best = b;
        for (std::size_t i = b; i < e; ++i) {
            double v = p[i];
            if (v != v) {
                best = i;  // first NaN wins, like numpy
                break;
            }
            if (IsMin ? v < p[best] : v > p[best]) {
                best = i;
            }
        }
        idx[b / kReduce] = best;
    });
    std::size_t best = idx[0];
    for (std::size_t c = 0; c < nch; ++c) {
        double v = p[idx[c]];
        if (v != v) {
            return idx[c];
        }
        if (p[best] != p[best]) {
            return best;
        }
        if (IsMin ? v < p[best] : v > p[best]) {
            best = idx[c];
        }
    }
    return best;
}

} // namespace

double sum_serial(const double* p, std::size_t n) {
    return psum(0, n, [p](std::size_t i) { return p[i]; });
}

double dot_serial(const double* a, const double* b, std::size_t n) {
    return psum(0, n, [a, b](std::size_t i) { return a[i] * b[i]; });
}

double dot_parallel(const double* a, const double* b, std::size_t n) {
    return psum_par(n, [a, b](std::size_t i) { return a[i] * b[i]; });
}

namespace {

// ------------------------------------------------------------ out= helper

struct Out {
    py::object obj;
    double* ptr;
};

Out make_out(py::handle out, int ndim, std::size_t d0, std::size_t d1) {
    if (out.is_none()) {
        Array a = Array::make(ndim, d0, d1);
        double* p = a.ptr;
        return {py::cast(std::move(a)), p};
    }
    if (py::isinstance<Array>(out)) {
        Array& a = out.cast<Array&>();
        if (a.ndim != ndim || a.d0 != d0 || a.d1 != (ndim == 2 ? d1 : 1)) {
            throw py::value_error("out= has the wrong shape");
        }
        return {py::reinterpret_borrow<py::object>(out), a.ptr};
    }
    if (!PyObject_CheckBuffer(out.ptr())) {
        throw py::type_error("out= must be an fm.Array or a numpy float64 array");
    }
    py::buffer_info info = py::reinterpret_borrow<py::buffer>(out).request(true);
    std::string f = info.format;
    bool is_double = info.itemsize == 8 && (f == "d" || f == "<d" || f == "=d" || f == "@d");
    bool shape_ok = info.ndim == ndim && static_cast<std::size_t>(info.shape[0]) == d0 &&
                    (ndim == 1 || static_cast<std::size_t>(info.shape[1]) == d1);
    bool contiguous = !shape_ok ? false
                    : (ndim == 1) ? (d0 <= 1 || info.strides[0] == 8)
                                  : ((d1 <= 1 || info.strides[1] == 8) &&
                                     (d0 <= 1 || info.strides[0] == static_cast<py::ssize_t>(8 * d1)));
    if (!is_double || !shape_ok || !contiguous || info.readonly) {
        throw py::value_error("out= must be a writable C-contiguous float64 array of the result shape");
    }
    return {py::reinterpret_borrow<py::object>(out), static_cast<double*>(info.ptr)};
}

// ------------------------------------------------------------ elementwise

template <class F>
py::object apply_unary(py::handle x, py::handle out, std::size_t grain, F f) {
    ArrayRef a = as_input(x);
    if (a.ndim == 0 && out.is_none()) {
        return py::float_(f(a.ptr[0]));
    }
    const int nd = a.ndim == 2 ? 2 : 1;
    Out o = make_out(out, nd, a.d0, a.d1);
    {
        py::gil_scoped_release nogil;
        const double* src = a.ptr;
        double* dst = o.ptr;
        parallel_for(a.size(), grain, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) {
                dst[i] = f(src[i]);
            }
        });
    }
    return o.obj;
}

// Same as apply_unary, but each chunk is handed to a whole-array function
// (Apple vForce on macOS).
template <class F, class Batch>
py::object apply_unary_batch(py::handle x, py::handle out, std::size_t grain, F f, Batch batch) {
    ArrayRef a = as_input(x);
    if (a.ndim == 0 && out.is_none()) {
        return py::float_(f(a.ptr[0]));
    }
    const int nd = a.ndim == 2 ? 2 : 1;
    Out o = make_out(out, nd, a.d0, a.d1);
    {
        py::gil_scoped_release nogil;
        const double* src = a.ptr;
        double* dst = o.ptr;
        parallel_for(a.size(), grain, [&](std::size_t b, std::size_t e) {
            if (src == dst) {  // in place: stay on the safe scalar path
                for (std::size_t i = b; i < e; ++i) dst[i] = f(src[i]);
            } else {
                batch(src + b, dst + b, e - b);
            }
        });
    }
    return o.obj;
}

enum class Bcast { Same, AScalar, BScalar, RowB, RowA };

template <class F>
py::object apply_binary(py::handle x, py::handle y, py::handle out, std::size_t grain, F f) {
    ArrayRef a = as_input(x);
    ArrayRef b = as_input(y);
    if (a.ndim == 0 && b.ndim == 0 && out.is_none()) {
        return py::float_(f(a.ptr[0], b.ptr[0]));
    }
    Bcast mode;
    int nd;
    std::size_t d0, d1;
    auto shape_of = [](const ArrayRef& r, int& n, std::size_t& s0, std::size_t& s1) {
        n = r.ndim == 2 ? 2 : 1;
        s0 = r.d0;
        s1 = r.d1;
    };
    const bool same = (a.ndim == 2) == (b.ndim == 2) && a.d0 == b.d0 && a.d1 == b.d1;
    if (same) {
        mode = Bcast::Same;
        shape_of(a, nd, d0, d1);
    } else if (b.size() == 1) {
        mode = Bcast::BScalar;
        shape_of(a, nd, d0, d1);
    } else if (a.size() == 1) {
        mode = Bcast::AScalar;
        shape_of(b, nd, d0, d1);
    } else if (a.ndim == 2 && b.ndim == 1 && b.d0 == a.d1) {
        mode = Bcast::RowB;
        shape_of(a, nd, d0, d1);
    } else if (b.ndim == 2 && a.ndim == 1 && a.d0 == b.d1) {
        mode = Bcast::RowA;
        shape_of(b, nd, d0, d1);
    } else {
        throw py::value_error("shapes do not match and cannot be broadcast");
    }
    Out o = make_out(out, nd, d0, d1);
    {
        py::gil_scoped_release nogil;
        const double* pa = a.ptr;
        const double* pb = b.ptr;
        double* dst = o.ptr;
        const std::size_t n = d0 * d1;
        switch (mode) {
        case Bcast::Same:
            parallel_for(n, grain, [&](std::size_t s, std::size_t e) {
                for (std::size_t i = s; i < e; ++i) dst[i] = f(pa[i], pb[i]);
            });
            break;
        case Bcast::BScalar: {
            const double v = pb[0];
            parallel_for(n, grain, [&](std::size_t s, std::size_t e) {
                for (std::size_t i = s; i < e; ++i) dst[i] = f(pa[i], v);
            });
            break;
        }
        case Bcast::AScalar: {
            const double v = pa[0];
            parallel_for(n, grain, [&](std::size_t s, std::size_t e) {
                for (std::size_t i = s; i < e; ++i) dst[i] = f(v, pb[i]);
            });
            break;
        }
        case Bcast::RowB:
        case Bcast::RowA: {
            const bool rowb = mode == Bcast::RowB;
            const std::size_t rg = std::max<std::size_t>(1, grain / std::max<std::size_t>(d1, 1));
            parallel_for(d0, rg, [&](std::size_t s, std::size_t e) {
                for (std::size_t r = s; r < e; ++r) {
                    double* o2 = dst + r * d1;
                    if (rowb) {
                        const double* a2 = pa + r * d1;
                        for (std::size_t j = 0; j < d1; ++j) o2[j] = f(a2[j], pb[j]);
                    } else {
                        const double* b2 = pb + r * d1;
                        for (std::size_t j = 0; j < d1; ++j) o2[j] = f(pa[j], b2[j]);
                    }
                }
            });
            break;
        }
        }
    }
    return o.obj;
}

py::object not_implemented() {
    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
}

template <class F>
py::object op_binary(py::handle a, py::handle b, std::size_t grain, F f) {
    try {
        return apply_binary(a, b, py::none(), grain, f);
    } catch (py::type_error&) {
        return not_implemented();  // let Python try the other operand
    }
}

double nan_max(double x, double y) { return (x != x || x > y) ? x : y; }
double nan_min(double x, double y) { return (x != x || x < y) ? x : y; }

// --------------------------------------------------------------- reductions

enum class Red { Sum, Mean, Min, Max, Var, Std };

double reduce_flat(const double* p, std::size_t n, Red op, int ddof) {
    auto value = [p](std::size_t i) { return p[i]; };
    switch (op) {
    case Red::Sum:
        return psum_par(n, value);
    case Red::Mean:
        if (n == 0) throw py::value_error("mean of an empty array");
        return psum_par(n, value) / static_cast<double>(n);
    case Red::Min:
        return extreme_par<true>(p, n);
    case Red::Max:
        return extreme_par<false>(p, n);
    case Red::Var:
    case Red::Std: {
        if (ddof < 0 || n <= static_cast<std::size_t>(ddof)) {
            throw py::value_error("not enough values for variance (need more than ddof)");
        }
        const double m = psum_par(n, value) / static_cast<double>(n);
        const double ss = psum_par(n, [p, m](std::size_t i) {
            const double d = p[i] - m;
            return d * d;
        });
        const double v = ss / static_cast<double>(n - static_cast<std::size_t>(ddof));
        return op == Red::Std ? std::sqrt(v) : v;
    }
    }
    return kNaN;
}

// Column-wise reduction of an r x c matrix with per-chunk partial rows.
template <class Acc, class Comb>
void col_reduce(const double* p, std::size_t r, std::size_t c, double* out, double init,
                const Acc& acc, const Comb& comb) {
    const std::size_t gr = std::max<std::size_t>(1, kReduce / std::max<std::size_t>(c, 1));
    const std::size_t nch = (r + gr - 1) / gr;
    if (nch <= 1) {
        std::fill(out, out + c, init);
        for (std::size_t i = 0; i < r; ++i) acc(out, p + i * c, c);
        return;
    }
    std::vector<double> part(nch * c, init);
    parallel_for(r, gr, [&](std::size_t b, std::size_t e) {
        double* dst = part.data() + (b / gr) * c;
        for (std::size_t i = b; i < e; ++i) acc(dst, p + i * c, c);
    });
    std::copy(part.begin(), part.begin() + static_cast<std::ptrdiff_t>(c), out);
    for (std::size_t ch = 1; ch < nch; ++ch) comb(out, part.data() + ch * c, c);
}

int parse_axis(py::handle axis, int ndim) {
    if (axis.is_none()) {
        return -100;
    }
    long ax = py::cast<long>(axis);
    const int nd = ndim == 2 ? 2 : 1;
    if (ax < 0) ax += nd;
    if (ax < 0 || ax >= nd) {
        throw py::value_error("axis out of range");
    }
    if (nd == 1) {
        return -100;  // the only axis == whole array
    }
    return static_cast<int>(ax);
}

py::object reduce(py::handle x, py::handle axis_obj, Red op, int ddof) {
    ArrayRef a = as_input(x);
    const int axis = parse_axis(axis_obj, a.ndim);
    if (axis == -100) {
        double v;
        {
            py::gil_scoped_release nogil;
            v = reduce_flat(a.ptr, a.size(), op, ddof);
        }
        return py::float_(v);
    }
    const std::size_t r = a.d0, c = a.d1;
    const double* p = a.ptr;
    if (axis == 1) {
        Array out = Array::vec(r);
        double* o = out.ptr;
        {
            py::gil_scoped_release nogil;
            const std::size_t gr = std::max<std::size_t>(1, kReduce / std::max<std::size_t>(c, 1));
            parallel_for(r, gr, [&](std::size_t b, std::size_t e) {
                for (std::size_t i = b; i < e; ++i) o[i] = reduce_flat(p + i * c, c, op, ddof);
            });
        }
        return py::cast(std::move(out));
    }
    // axis == 0
    Array out = Array::vec(c);
    double* o = out.ptr;
    {
        py::gil_scoped_release nogil;
        auto add_row = [](double* d, const double* row, std::size_t n) {
            for (std::size_t j = 0; j < n; ++j) d[j] += row[j];
        };
        auto add_comb = [](double* d, const double* s, std::size_t n) {
            for (std::size_t j = 0; j < n; ++j) d[j] += s[j];
        };
        switch (op) {
        case Red::Sum:
            col_reduce(p, r, c, o, 0.0, add_row, add_comb);
            break;
        case Red::Mean:
            if (r == 0) throw py::value_error("mean of an empty array");
            col_reduce(p, r, c, o, 0.0, add_row, add_comb);
            for (std::size_t j = 0; j < c; ++j) o[j] /= static_cast<double>(r);
            break;
        case Red::Min:
        case Red::Max: {
            if (r == 0) throw py::value_error("zero-size array has no minimum/maximum");
            const bool mn = op == Red::Min;
            auto acc = [mn](double* d, const double* row, std::size_t n) {
                if (mn) {
                    for (std::size_t j = 0; j < n; ++j) d[j] = nan_min(row[j], d[j]);
                } else {
                    for (std::size_t j = 0; j < n; ++j) d[j] = nan_max(row[j], d[j]);
                }
            };
            col_reduce(p, r, c, o, mn ? kInf : -kInf, acc, acc);
            break;
        }
        case Red::Var:
        case Red::Std: {
            if (ddof < 0 || r <= static_cast<std::size_t>(ddof)) {
                throw py::value_error("not enough values for variance (need more than ddof)");
            }
            std::vector<double> mean(c);
            col_reduce(p, r, c, mean.data(), 0.0, add_row, add_comb);
            for (auto& v : mean) v /= static_cast<double>(r);
            const double* m = mean.data();
            auto acc = [m](double* d, const double* row, std::size_t n) {
                for (std::size_t j = 0; j < n; ++j) {
                    const double t = row[j] - m[j];
                    d[j] += t * t;
                }
            };
            col_reduce(p, r, c, o, 0.0, acc, add_comb);
            const double div = static_cast<double>(r - static_cast<std::size_t>(ddof));
            for (std::size_t j = 0; j < c; ++j) {
                o[j] /= div;
                if (op == Red::Std) o[j] = std::sqrt(o[j]);
            }
            break;
        }
        }
    }
    return py::cast(std::move(out));
}

// ----------------------------------------------------------- shape helpers

struct Shape {
    int ndim;
    std::size_t d0, d1;
};

std::size_t to_dim(py::handle h) {
    long long v = py::cast<long long>(h);
    if (v < 0) throw py::value_error("negative dimensions are not allowed");
    return static_cast<std::size_t>(v);
}

Shape parse_shape(py::handle shape) {
    if (PyLong_Check(shape.ptr())) {
        return {1, to_dim(shape), 1};
    }
    py::sequence s = py::reinterpret_borrow<py::sequence>(shape);
    if (s.size() == 1) return {1, to_dim(s[0]), 1};
    if (s.size() == 2) return {2, to_dim(s[0]), to_dim(s[1])};
    throw py::value_error("shape must be an int or a (rows, cols) tuple");
}

Array filled(Shape s, double v) {
    Array a = Array::make(s.ndim, s.d0, s.d1);
    double* p = a.ptr;
    py::gil_scoped_release nogil;
    parallel_for(a.size(), kCheap, [&](std::size_t b, std::size_t e) { std::fill(p + b, p + e, v); });
    return a;
}

// ------------------------------------------------------------------ random

std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct Xoshiro256 {
    std::uint64_t s[4];
    Xoshiro256(std::uint64_t seed, std::uint64_t stream) {
        std::uint64_t x = seed ^ (stream * 0xD1B54A32D192ED03ULL);
        for (auto& v : s) v = splitmix64(x);
    }
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t next() {
        const std::uint64_t result = rotl(s[1] * 5, 7) * 9;
        const std::uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }           // [0, 1)
    double uniform_open() { return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53; } // (0, 1]
};

std::uint64_t resolve_seed(py::handle seed) {
    if (!seed.is_none()) {
        return static_cast<std::uint64_t>(py::cast<long long>(seed));
    }
    static std::atomic<std::uint64_t> counter{0};
    static const std::uint64_t base = [] {
        std::random_device rd;
        return (static_cast<std::uint64_t>(rd()) << 32) ^ rd() ^
               static_cast<std::uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    }();
    std::uint64_t c = counter.fetch_add(1);
    std::uint64_t x = base + c;
    return splitmix64(x);
}

constexpr std::size_t kRandGrain = 1 << 14;  // fixed: same seed -> same numbers on any CPU

Array random_uniform(Shape s, py::handle seed_obj, double lo, double hi) {
    const std::uint64_t seed = resolve_seed(seed_obj);
    Array a = Array::make(s.ndim, s.d0, s.d1);
    double* p = a.ptr;
    py::gil_scoped_release nogil;
    parallel_for(a.size(), kRandGrain, [&](std::size_t b, std::size_t e) {
        Xoshiro256 rng(seed, b / kRandGrain);
        for (std::size_t i = b; i < e; ++i) p[i] = lo + (hi - lo) * rng.uniform();
    });
    return a;
}

Array random_normal(Shape s, double mean, double stdv, py::handle seed_obj) {
    const std::uint64_t seed = resolve_seed(seed_obj);
    Array a = Array::make(s.ndim, s.d0, s.d1);
    double* p = a.ptr;
    py::gil_scoped_release nogil;
    parallel_for(a.size(), kRandGrain, [&](std::size_t b, std::size_t e) {
        Xoshiro256 rng(seed, b / kRandGrain);
        constexpr double two_pi = 6.283185307179586476925286766559;
        std::size_t i = b;
        for (; i + 2 <= e; i += 2) {
            const double r = std::sqrt(-2.0 * std::log(rng.uniform_open()));
            const double t = two_pi * rng.uniform();
            p[i] = mean + stdv * r * std::cos(t);
            p[i + 1] = mean + stdv * r * std::sin(t);
        }
        if (i < e) {
            const double r = std::sqrt(-2.0 * std::log(rng.uniform_open()));
            p[i] = mean + stdv * r * std::cos(two_pi * rng.uniform());
        }
    });
    return a;
}

// ----------------------------------------------------------- sort / scans

// Doubles -> unsigned keys with the same order (flip all bits of negatives,
// only the sign bit of positives), so an integer radix sort sorts the doubles.
inline std::uint64_t to_key(double d) {
    if (d != d) return ~0ULL;  // every NaN sorts last, like numpy
    std::uint64_t u;
    std::memcpy(&u, &d, 8);
    return (u >> 63) ? ~u : (u | 0x8000000000000000ULL);
}
inline double from_key(std::uint64_t k) {
    std::uint64_t u = (k >> 63) ? (k & 0x7FFFFFFFFFFFFFFFULL) : ~k;
    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

// Parallel LSD radix sort on 64-bit keys. O(n) instead of O(n log n).
template <int BITS>
void radix_sort(double* p, std::size_t m) {
    constexpr std::size_t B = std::size_t(1) << BITS;
    constexpr int PASSES = (64 + BITS - 1) / BITS;
    static_assert(sizeof(std::uint64_t) == sizeof(double), "key size");
    // Two scratch buffers from the block cache (no fresh page faults on reuse).
    std::shared_ptr<double> mem_a = allocate(m), mem_b = allocate(m);
    std::uint64_t* src = reinterpret_cast<std::uint64_t*>(mem_a.get());
    std::uint64_t* dst = reinterpret_cast<std::uint64_t*>(mem_b.get());
    const std::size_t T = par::num_threads();
    const std::size_t chunk = std::max<std::size_t>(1 << 16, (m + 4 * T - 1) / (4 * T));
    const std::size_t nch = (m + chunk - 1) / chunk;
    std::vector<std::size_t> hist(nch * B);
    parallel_for(m, chunk, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) src[i] = to_key(p[i]);
    });
    for (int pass = 0; pass < PASSES; ++pass) {
        const int shift = pass * BITS;
        parallel_for(m, chunk, [&](std::size_t b, std::size_t e) {
            std::size_t* h = hist.data() + (b / chunk) * B;
            std::fill(h, h + B, 0);
            for (std::size_t i = b; i < e; ++i) ++h[(src[i] >> shift) & (B - 1)];
        });
        bool trivial = false;  // all keys share this digit: skip the pass
        for (std::size_t d = 0; d < B && !trivial; ++d) {
            std::size_t t = 0;
            for (std::size_t c = 0; c < nch; ++c) t += hist[c * B + d];
            trivial = t == m;
        }
        if (trivial) continue;
        std::size_t running = 0;
        for (std::size_t d = 0; d < B; ++d) {
            for (std::size_t c = 0; c < nch; ++c) {
                const std::size_t cnt = hist[c * B + d];
                hist[c * B + d] = running;
                running += cnt;
            }
        }
        parallel_for(m, chunk, [&](std::size_t b, std::size_t e) {
            std::size_t* h = hist.data() + (b / chunk) * B;
            for (std::size_t i = b; i < e; ++i) {
                const std::uint64_t k = src[i];
                dst[h[(k >> shift) & (B - 1)]++] = k;
            }
        });
        std::swap(src, dst);
    }
    parallel_for(m, chunk, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) p[i] = from_key(src[i]);
    });
}

void sort_values(double* p, std::size_t n) {
    if (n < (1 << 16)) {
        // NaNs go last (like numpy); std::sort with NaN would be undefined behaviour.
        double* mid = std::partition(p, p + n, [](double v) { return v == v; });
        std::sort(p, mid);
    } else {
        radix_sort<11>(p, n);  // 11-bit digits (6 passes) measured fastest
    }
}

void cumsum_kernel(const double* src, double* dst, std::size_t n) {
    constexpr std::size_t grain = 1 << 16;
    const std::size_t nch = (n + grain - 1) / grain;
    std::vector<double> offset(nch + 1, 0.0);
    parallel_for(n, grain, [&](std::size_t b, std::size_t e) {
        double s = 0.0;
        for (std::size_t i = b; i < e; ++i) {
            s += src[i];
            dst[i] = s;
        }
        offset[b / grain + 1] = s;
    });
    for (std::size_t c = 1; c <= nch; ++c) offset[c] += offset[c - 1];
    parallel_for(n, grain, [&](std::size_t b, std::size_t e) {
        const double off = offset[b / grain];
        if (off != 0.0) {
            for (std::size_t i = b; i < e; ++i) dst[i] += off;
        }
    });
}

double median_of(const ArrayRef& a) {
    const std::size_t n = a.size();
    if (n == 0) throw py::value_error("median of an empty array");
    std::shared_ptr<double> tmp = allocate(n);
    double* p = tmp.get();
    std::memcpy(p, a.ptr, n * sizeof(double));
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] != p[i]) return kNaN;
    }
    const std::size_t mid = n / 2;
    std::nth_element(p, p + mid, p + n);
    double hi = p[mid];
    if (n % 2 == 1) return hi;
    double lo = *std::max_element(p, p + mid);
    return (lo + hi) / 2.0;
}

// --------------------------------------------------------------- indexing

struct Sel {
    std::vector<std::size_t> idx;
    bool scalar = false;
};

Sel select(py::handle key, std::size_t len) {
    Sel s;
    if (PySlice_Check(key.ptr())) {
        Py_ssize_t start, stop, step;
        if (PySlice_Unpack(key.ptr(), &start, &stop, &step) < 0) throw py::error_already_set();
        Py_ssize_t count = PySlice_AdjustIndices(static_cast<Py_ssize_t>(len), &start, &stop, step);
        s.idx.reserve(static_cast<std::size_t>(count));
        for (Py_ssize_t k = 0; k < count; ++k) {
            s.idx.push_back(static_cast<std::size_t>(start + k * step));
        }
        return s;
    }
    Py_ssize_t i = PyNumber_AsSsize_t(key.ptr(), PyExc_IndexError);
    if (i == -1 && PyErr_Occurred()) throw py::error_already_set();
    if (i < 0) i += static_cast<Py_ssize_t>(len);
    if (i < 0 || static_cast<std::size_t>(i) >= len) throw py::index_error("index out of range");
    s.idx.push_back(static_cast<std::size_t>(i));
    s.scalar = true;
    return s;
}

void select_2d(const Array& a, py::handle key, Sel& rows, Sel& cols) {
    if (PyTuple_Check(key.ptr())) {
        py::tuple t = py::reinterpret_borrow<py::tuple>(key);
        if (t.size() != 2 || a.ndim != 2) throw py::index_error("too many indices");
        rows = select(t[0], a.d0);
        cols = select(t[1], a.d1);
    } else {
        rows = select(key, a.d0);
        cols.idx.resize(a.d1);
        for (std::size_t j = 0; j < a.d1; ++j) cols.idx[j] = j;
    }
}

py::object getitem(const Array& a, py::handle key) {
    if (a.ndim == 1) {
        if (PyTuple_Check(key.ptr())) throw py::index_error("too many indices for a 1-D array");
        Sel s = select(key, a.d0);
        if (s.scalar) return py::float_(a.ptr[s.idx[0]]);
        Array out = Array::vec(s.idx.size());
        for (std::size_t k = 0; k < s.idx.size(); ++k) out.ptr[k] = a.ptr[s.idx[k]];
        return py::cast(std::move(out));
    }
    Sel rows, cols;
    select_2d(a, key, rows, cols);
    if (rows.scalar && cols.scalar) return py::float_(a.ptr[rows.idx[0] * a.d1 + cols.idx[0]]);
    const std::size_t nr = rows.idx.size(), nc = cols.idx.size();
    Array out = (rows.scalar || cols.scalar) ? Array::vec(nr * nc) : Array::mat(nr, nc);
    std::size_t k = 0;
    for (std::size_t r : rows.idx) {
        const double* row = a.ptr + r * a.d1;
        for (std::size_t c : cols.idx) out.ptr[k++] = row[c];
    }
    return py::cast(std::move(out));
}

void setitem(Array& a, py::handle key, py::handle value) {
    ArrayRef v = as_input(value);
    std::vector<std::size_t> flat;
    if (a.ndim == 1) {
        if (PyTuple_Check(key.ptr())) throw py::index_error("too many indices for a 1-D array");
        flat = select(key, a.d0).idx;
    } else {
        Sel rows, cols;
        select_2d(a, key, rows, cols);
        flat.reserve(rows.idx.size() * cols.idx.size());
        for (std::size_t r : rows.idx)
            for (std::size_t c : cols.idx) flat.push_back(r * a.d1 + c);
    }
    if (v.size() == 1) {
        for (std::size_t i : flat) a.ptr[i] = v.ptr[0];
    } else if (v.size() == flat.size()) {
        for (std::size_t k = 0; k < flat.size(); ++k) a.ptr[flat[k]] = v.ptr[k];
    } else {
        throw py::value_error("value has the wrong number of elements");
    }
}

std::string fmt_num(double v) {
    std::ostringstream os;
    os << std::setprecision(8) << v;
    std::string s = os.str();
    if (s.find_first_of(".einf") == std::string::npos) s += ".";
    return s;
}

std::string fmt_row(const double* p, std::size_t n) {
    std::string s = "[";
    auto add = [&](std::size_t i) {
        if (s.size() > 1) s += ", ";
        s += fmt_num(p[i]);
    };
    if (n <= 12) {
        for (std::size_t i = 0; i < n; ++i) add(i);
    } else {
        for (std::size_t i = 0; i < 3; ++i) add(i);
        s += ", ...";
        for (std::size_t i = n - 3; i < n; ++i) add(i);
    }
    return s + "]";
}

std::string repr(const Array& a) {
    if (a.ndim == 1) return "Array(" + fmt_row(a.ptr, a.d0) + ")";
    std::string s = "Array([";
    auto add = [&](std::size_t r) {
        if (s.size() > 7) s += ",\n       ";
        s += fmt_row(a.ptr + r * a.d1, a.d1);
    };
    if (a.d0 <= 12) {
        for (std::size_t r = 0; r < a.d0; ++r) add(r);
    } else {
        for (std::size_t r = 0; r < 3; ++r) add(r);
        s += ",\n       ...";
        for (std::size_t r = a.d0 - 3; r < a.d0; ++r) add(r);
    }
    return s + "])";
}

Array reshape_view(const Array& a, py::args args) {
    std::vector<long long> dims;
    if (args.size() == 1 && !PyLong_Check(args[0].ptr())) {
        for (auto h : py::reinterpret_borrow<py::sequence>(args[0])) dims.push_back(py::cast<long long>(h));
    } else {
        for (auto h : args) dims.push_back(py::cast<long long>(h));
    }
    if (dims.empty() || dims.size() > 2) throw py::value_error("reshape needs 1 or 2 dimensions");
    const std::size_t total = a.size();
    int unknown = -1;
    std::size_t known = 1;
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] == -1) {
            if (unknown >= 0) throw py::value_error("only one dimension can be -1");
            unknown = static_cast<int>(i);
        } else if (dims[i] < 0) {
            throw py::value_error("negative dimension");
        } else {
            known *= static_cast<std::size_t>(dims[i]);
        }
    }
    if (unknown >= 0) {
        if (known == 0 || total % known != 0) throw py::value_error("cannot reshape: sizes do not match");
        dims[static_cast<std::size_t>(unknown)] = static_cast<long long>(total / known);
        known = total;
    }
    if (known != total) throw py::value_error("cannot reshape: sizes do not match");
    Array v = a;  // shares memory
    v.ndim = static_cast<int>(dims.size());
    v.d0 = static_cast<std::size_t>(dims[0]);
    v.d1 = dims.size() == 2 ? static_cast<std::size_t>(dims[1]) : 1;
    return v;
}

py::list to_list(const Array& a) {
    if (a.ndim == 1) {
        py::list l(a.d0);
        for (std::size_t i = 0; i < a.d0; ++i) PyList_SET_ITEM(l.ptr(), i, PyFloat_FromDouble(a.ptr[i]));
        return l;
    }
    py::list outer(a.d0);
    for (std::size_t r = 0; r < a.d0; ++r) {
        py::list row(a.d1);
        for (std::size_t c = 0; c < a.d1; ++c)
            PyList_SET_ITEM(row.ptr(), c, PyFloat_FromDouble(a.ptr[r * a.d1 + c]));
        PyList_SET_ITEM(outer.ptr(), r, row.release().ptr());
    }
    return outer;
}

} // namespace

Array transpose_of(const ArrayRef& a) {
    if (a.ndim != 2) return copy_of(a);
    const std::size_t r = a.d0, c = a.d1;
    Array out = Array::mat(c, r);
    const double* src = a.ptr;
    double* dst = out.ptr;
    constexpr std::size_t B = 32;
    const std::size_t grain_rows = std::max<std::size_t>(B, (kCheap / std::max<std::size_t>(c, 1)) / B * B);
    parallel_for(r, grain_rows, [&](std::size_t rb, std::size_t re) {
        for (std::size_t i0 = rb; i0 < re; i0 += B) {
            const std::size_t i1 = std::min(re, i0 + B);
            for (std::size_t j0 = 0; j0 < c; j0 += B) {
                const std::size_t j1 = std::min(c, j0 + B);
                for (std::size_t i = i0; i < i1; ++i)
                    for (std::size_t j = j0; j < j1; ++j) dst[j * r + i] = src[i * c + j];
            }
        }
    });
    return out;
}

// ----------------------------------------------------------------- binding

void register_array(py::module_& m) {
    py::class_<Array> cls(m, "Array", py::buffer_protocol(), R"doc(
Fast 1-D / 2-D float64 array.

Create with FopMath.Array([1, 2, 3]), FopMath.array(...), zeros(), arange() ...
np.asarray(a) gives a numpy view WITHOUT copying, and every FopMath function
accepts numpy arrays directly (float64 C-contiguous arrays are not copied).
)doc");

    cls.def(py::init([](py::handle data) { return copy_of(as_input(data)); }), py::arg("data"))
        .def_buffer([](Array& a) -> py::buffer_info {
            if (a.ndim == 1) {
                return py::buffer_info(a.ptr, sizeof(double), py::format_descriptor<double>::format(), 1,
                                       {static_cast<py::ssize_t>(a.d0)}, {static_cast<py::ssize_t>(sizeof(double))});
            }
            return py::buffer_info(a.ptr, sizeof(double), py::format_descriptor<double>::format(), 2,
                                   {static_cast<py::ssize_t>(a.d0), static_cast<py::ssize_t>(a.d1)},
                                   {static_cast<py::ssize_t>(sizeof(double) * a.d1),
                                    static_cast<py::ssize_t>(sizeof(double))});
        })
        .def_property_readonly("shape", [](const Array& a) -> py::tuple {
            if (a.ndim == 1) return py::make_tuple(a.d0);
            return py::make_tuple(a.d0, a.d1);
        })
        .def_property_readonly("ndim", [](const Array& a) { return a.ndim; })
        .def_property_readonly("size", [](const Array& a) { return a.size(); })
        .def_property_readonly("nbytes", [](const Array& a) { return a.size() * sizeof(double); })
        .def_property_readonly("dtype", [](const Array&) { return "float64"; })
        .def_property_readonly("T", [](py::handle self) { return transpose_of(as_input(self)); })
        .def("__len__", [](const Array& a) { return a.d0; })
        .def("__getitem__", [](const Array& a, py::handle key) { return getitem(a, key); })
        .def("__setitem__", [](Array& a, py::handle key, py::handle v) { setitem(a, key, v); })
        .def("__repr__", [](const Array& a) { return repr(a); })
        .def("tolist", [](const Array& a) { return to_list(a); })
        .def("copy", [](py::handle self) { return copy_of(as_input(self)); })
        .def("fill", [](Array& a, double v) {
            double* p = a.ptr;
            py::gil_scoped_release nogil;
            parallel_for(a.size(), kCheap, [&](std::size_t b, std::size_t e) { std::fill(p + b, p + e, v); });
        }, py::arg("value"))
        .def("reshape", [](const Array& a, py::args args) { return reshape_view(a, args); },
             "Reshape without copying (shares memory with the original)")
        .def("ravel", [](const Array& a) {
            Array v = a;
            v.ndim = 1;
            v.d0 = a.size();
            v.d1 = 1;
            return v;
        }, "1-D view without copying")
        .def("flatten", [](py::handle self) {
            Array c = copy_of(as_input(self));
            c.d0 = c.size();
            c.d1 = 1;
            c.ndim = 1;
            return c;
        }, "1-D copy")
        .def("transpose", [](py::handle self) { return transpose_of(as_input(self)); })
        .def("sum", [](py::handle s, py::handle axis) { return reduce(s, axis, Red::Sum, 0); },
             py::arg("axis") = py::none())
        .def("mean", [](py::handle s, py::handle axis) { return reduce(s, axis, Red::Mean, 0); },
             py::arg("axis") = py::none())
        .def("min", [](py::handle s, py::handle axis) { return reduce(s, axis, Red::Min, 0); },
             py::arg("axis") = py::none())
        .def("max", [](py::handle s, py::handle axis) { return reduce(s, axis, Red::Max, 0); },
             py::arg("axis") = py::none())
        .def("var", [](py::handle s, py::handle axis, int ddof) { return reduce(s, axis, Red::Var, ddof); },
             py::arg("axis") = py::none(), py::arg("ddof") = 0)
        .def("std", [](py::handle s, py::handle axis, int ddof) { return reduce(s, axis, Red::Std, ddof); },
             py::arg("axis") = py::none(), py::arg("ddof") = 0)
        .def("argmin", [](py::handle s) { ArrayRef a = as_input(s); return arg_extreme<true>(a.ptr, a.size()); })
        .def("argmax", [](py::handle s) { ArrayRef a = as_input(s); return arg_extreme<false>(a.ptr, a.size()); })
        .def("dot", [](py::handle s, py::handle o) { return matmul(s, o); })
        // arithmetic (returns NotImplemented for unknown types so Python can try the other side)
        .def("__add__", [](py::handle a, py::handle b) { return op_binary(a, b, kCheap, [](double x, double y) { return x + y; }); })
        .def("__radd__", [](py::handle a, py::handle b) { return op_binary(b, a, kCheap, [](double x, double y) { return x + y; }); })
        .def("__sub__", [](py::handle a, py::handle b) { return op_binary(a, b, kCheap, [](double x, double y) { return x - y; }); })
        .def("__rsub__", [](py::handle a, py::handle b) { return op_binary(b, a, kCheap, [](double x, double y) { return x - y; }); })
        .def("__mul__", [](py::handle a, py::handle b) { return op_binary(a, b, kCheap, [](double x, double y) { return x * y; }); })
        .def("__rmul__", [](py::handle a, py::handle b) { return op_binary(b, a, kCheap, [](double x, double y) { return x * y; }); })
        .def("__truediv__", [](py::handle a, py::handle b) { return op_binary(a, b, kCheap, [](double x, double y) { return x / y; }); })
        .def("__rtruediv__", [](py::handle a, py::handle b) { return op_binary(b, a, kCheap, [](double x, double y) { return x / y; }); })
        .def("__pow__", [](py::handle a, py::handle b) { return op_binary(a, b, kHeavy, [](double x, double y) { return std::pow(x, y); }); })
        .def("__rpow__", [](py::handle a, py::handle b) { return op_binary(b, a, kHeavy, [](double x, double y) { return std::pow(x, y); }); })
        .def("__matmul__", [](py::handle a, py::handle b) { return matmul(a, b); })
        .def("__rmatmul__", [](py::handle a, py::handle b) { return matmul(b, a); })
        .def("__neg__", [](py::handle a) { return apply_unary(a, py::none(), kCheap, [](double x) { return -x; }); })
        .def("__pos__", [](py::handle a) { return copy_of(as_input(a)); })
        .def("__abs__", [](py::handle a) { return apply_unary(a, py::none(), kCheap, [](double x) { return std::fabs(x); }); })
        // in-place: no new memory is allocated
        .def("__iadd__", [](py::handle a, py::handle b) { return apply_binary(a, b, a, kCheap, [](double x, double y) { return x + y; }); })
        .def("__isub__", [](py::handle a, py::handle b) { return apply_binary(a, b, a, kCheap, [](double x, double y) { return x - y; }); })
        .def("__imul__", [](py::handle a, py::handle b) { return apply_binary(a, b, a, kCheap, [](double x, double y) { return x * y; }); })
        .def("__itruediv__", [](py::handle a, py::handle b) { return apply_binary(a, b, a, kCheap, [](double x, double y) { return x / y; }); });

    // ---------------------------------------------------------- creation
    m.def("array", [](py::handle data) { return copy_of(as_input(data)); }, py::arg("data"),
          "Create an fm.Array (always copies)");
    m.def("zeros", [](py::handle shape) { Shape s = parse_shape(shape); return Array::make(s.ndim, s.d0, s.d1, true); },
          py::arg("shape"));
    m.def("empty", [](py::handle shape) { Shape s = parse_shape(shape); return Array::make(s.ndim, s.d0, s.d1); },
          py::arg("shape"), "Uninitialised array: fastest allocation, values are garbage");
    m.def("ones", [](py::handle shape) { return filled(parse_shape(shape), 1.0); }, py::arg("shape"));
    m.def("full", [](py::handle shape, double v) { return filled(parse_shape(shape), v); },
          py::arg("shape"), py::arg("fill_value"));
    m.def("arange", [](double start, py::object stop_obj, double step) {
        double stop;
        if (stop_obj.is_none()) {
            stop = start;
            start = 0.0;
        } else {
            stop = py::cast<double>(stop_obj);
        }
        if (step == 0.0) throw py::value_error("step must not be 0");
        const double cnt = std::ceil((stop - start) / step);
        const std::size_t n = cnt > 0 ? static_cast<std::size_t>(cnt) : 0;
        Array a = Array::vec(n);
        double* p = a.ptr;
        parallel_for(n, kCheap, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) p[i] = start + static_cast<double>(i) * step;
        });
        return a;
    }, py::arg("start"), py::arg("stop") = py::none(), py::arg("step") = 1.0);
    m.def("linspace", [](double start, double stop, long long num, bool endpoint) {
        if (num < 0) throw py::value_error("num must be >= 0");
        const std::size_t n = static_cast<std::size_t>(num);
        Array a = Array::vec(n);
        double* p = a.ptr;
        const double div = endpoint ? static_cast<double>(n > 1 ? n - 1 : 1) : static_cast<double>(n ? n : 1);
        const double step = (stop - start) / div;
        parallel_for(n, kCheap, [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e; ++i) p[i] = start + static_cast<double>(i) * step;
        });
        if (endpoint && n > 1) p[n - 1] = stop;
        return a;
    }, py::arg("start"), py::arg("stop"), py::arg("num") = 50, py::arg("endpoint") = true);
    m.def("eye", [](std::size_t n) {
        Array a = Array::mat(n, n, true);
        for (std::size_t i = 0; i < n; ++i) a.ptr[i * n + i] = 1.0;
        return a;
    }, py::arg("n"), "n x n identity matrix");
    m.def("random", [](py::handle shape, py::handle seed, double lo, double hi) {
        return random_uniform(parse_shape(shape), seed, lo, hi);
    }, py::arg("shape"), py::arg("seed") = py::none(), py::arg("low") = 0.0, py::arg("high") = 1.0,
       "Uniform random numbers in [low, high). Same seed gives the same numbers on every machine.");
    m.def("random_normal", [](py::handle shape, double mean, double stdv, py::handle seed) {
        return random_normal(parse_shape(shape), mean, stdv, seed);
    }, py::arg("shape"), py::arg("mean") = 0.0, py::arg("std") = 1.0, py::arg("seed") = py::none());

    // ------------------------------------------------------- elementwise
#define FM_UNARY(name, grain, expr)                                                                   \
    m.def(name, [](py::handle x, py::handle out) {                                                    \
        return apply_unary(x, out, grain, [](double v) { return expr; });                             \
    }, py::arg("x"), py::arg("out") = py::none())

    FM_UNARY("sqrt", kCheap, std::sqrt(v));
    FM_UNARY("square", kCheap, v * v);
    FM_UNARY("abs", kCheap, std::fabs(v));
    FM_UNARY("negative", kCheap, -v);
    FM_UNARY("floor", kCheap, std::floor(v));
    FM_UNARY("ceil", kCheap, std::ceil(v));
    FM_UNARY("round", kCheap, std::nearbyint(v));
    FM_UNARY("sign", kCheap, (v > 0) ? 1.0 : (v < 0 ? -1.0 : v));
#if defined(__APPLE__)
#define FM_UNARY_V(name, grain, expr, vv)                                                             \
    m.def(name, [](py::handle x, py::handle out) {                                                    \
        return apply_unary_batch(x, out, 1 << 14, [](double v) { return expr; },                      \
                                 [](const double* s, double* d, std::size_t n) {                      \
                                     const int k = static_cast<int>(n);                               \
                                     vv(d, s, &k);                                                    \
                                 });                                                                  \
    }, py::arg("x"), py::arg("out") = py::none())
#else
#define FM_UNARY_V(name, grain, expr, vv) FM_UNARY(name, grain, expr)
#endif
    FM_UNARY_V("exp", kHeavy, std::exp(v), vvexp);
    FM_UNARY_V("log", kHeavy, std::log(v), vvlog);
    FM_UNARY_V("log2", kHeavy, std::log2(v), vvlog2);
    FM_UNARY_V("log10", kHeavy, std::log10(v), vvlog10);
    FM_UNARY_V("sin", kHeavy, std::sin(v), vvsin);
    FM_UNARY_V("cos", kHeavy, std::cos(v), vvcos);
    FM_UNARY_V("tan", kHeavy, std::tan(v), vvtan);
    FM_UNARY_V("arcsin", kHeavy, std::asin(v), vvasin);
    FM_UNARY_V("arccos", kHeavy, std::acos(v), vvacos);
    FM_UNARY_V("arctan", kHeavy, std::atan(v), vvatan);
    FM_UNARY_V("sinh", kHeavy, std::sinh(v), vvsinh);
    FM_UNARY_V("cosh", kHeavy, std::cosh(v), vvcosh);
    FM_UNARY_V("tanh", kHeavy, std::tanh(v), vvtanh);
#undef FM_UNARY_V
#undef FM_UNARY

#define FM_BINARY(name, a1, a2, grain, expr)                                                          \
    m.def(name, [](py::handle x, py::handle y, py::handle out) {                                      \
        return apply_binary(x, y, out, grain, [](double a, double b) { return expr; });               \
    }, py::arg(a1), py::arg(a2), py::arg("out") = py::none())

    FM_BINARY("add", "x1", "x2", kCheap, a + b);
    FM_BINARY("subtract", "x1", "x2", kCheap, a - b);
    FM_BINARY("multiply", "x1", "x2", kCheap, a * b);
    FM_BINARY("divide", "x1", "x2", kCheap, a / b);
    FM_BINARY("maximum", "x1", "x2", kCheap, nan_max(a, b));
    FM_BINARY("minimum", "x1", "x2", kCheap, nan_min(a, b));
    FM_BINARY("power", "base", "exponent", kHeavy, std::pow(a, b));
    FM_BINARY("arctan2", "y", "x", kHeavy, std::atan2(a, b));
#undef FM_BINARY

    m.def("clip", [](py::handle x, double lo, double hi, py::handle out) {
        return apply_unary(x, out, kCheap, [lo, hi](double v) { return v < lo ? lo : (v > hi ? hi : v); });
    }, py::arg("x"), py::arg("low"), py::arg("high"), py::arg("out") = py::none());

    // -------------------------------------------------------- reductions
    m.def("sum", [](py::handle x, py::handle axis) { return reduce(x, axis, Red::Sum, 0); },
          py::arg("x"), py::arg("axis") = py::none());
    m.def("mean", [](py::handle x, py::handle axis) { return reduce(x, axis, Red::Mean, 0); },
          py::arg("values"), py::arg("axis") = py::none());
    m.def("min", [](py::handle x, py::handle axis) { return reduce(x, axis, Red::Min, 0); },
          py::arg("x"), py::arg("axis") = py::none());
    m.def("max", [](py::handle x, py::handle axis) { return reduce(x, axis, Red::Max, 0); },
          py::arg("x"), py::arg("axis") = py::none());
    m.def("var", [](py::handle x, py::handle axis, int ddof) { return reduce(x, axis, Red::Var, ddof); },
          py::arg("x"), py::arg("axis") = py::none(), py::arg("ddof") = 0);
    m.def("std", [](py::handle x, py::handle axis, int ddof) { return reduce(x, axis, Red::Std, ddof); },
          py::arg("x"), py::arg("axis") = py::none(), py::arg("ddof") = 0);
    // 0.2.0 names, kept for compatibility (now accept numpy arrays too)
    m.def("variance", [](py::handle x, bool sample) { return reduce(x, py::none(), Red::Var, sample ? 1 : 0); },
          py::arg("values"), py::arg("sample") = false);
    m.def("std_dev", [](py::handle x, bool sample) { return reduce(x, py::none(), Red::Std, sample ? 1 : 0); },
          py::arg("values"), py::arg("sample") = false);
    m.def("median", [](py::handle x) { return median_of(as_input(x)); }, py::arg("values"));
    m.def("argmin", [](py::handle x) { ArrayRef a = as_input(x); return arg_extreme<true>(a.ptr, a.size()); },
          py::arg("x"), "Index of the smallest value (flattened)");
    m.def("argmax", [](py::handle x) { ArrayRef a = as_input(x); return arg_extreme<false>(a.ptr, a.size()); },
          py::arg("x"), "Index of the largest value (flattened)");
    m.def("cumsum", [](py::handle x) {
        ArrayRef a = as_input(x);
        Array out = Array::vec(a.size());
        py::gil_scoped_release nogil;
        cumsum_kernel(a.ptr, out.ptr, a.size());
        return out;
    }, py::arg("x"), "Cumulative sum (flattened)");
    m.def("sort", [](py::handle x) {
        Array out = copy_of(as_input(x));
        py::gil_scoped_release nogil;
        if (out.ndim == 1) {
            sort_values(out.ptr, out.d0);
        } else {
            double* p = out.ptr;
            const std::size_t c = out.d1;
            parallel_for(out.d0, std::max<std::size_t>(1, kCheap / std::max<std::size_t>(c, 1)),
                         [&](std::size_t b, std::size_t e) {
                             for (std::size_t r = b; r < e; ++r) sort_values(p + r * c, c);
                         });
        }
        return out;
    }, py::arg("x"), "Sorted copy (2-D: each row sorted). NaN goes last.");
    m.def("allclose", [](py::handle x, py::handle y, double rtol, double atol) {
        ArrayRef a = as_input(x), b = as_input(y);
        if (a.size() != b.size() && a.size() != 1 && b.size() != 1) return false;
        const std::size_t n = std::max(a.size(), b.size());
        for (std::size_t i = 0; i < n; ++i) {
            const double u = a.ptr[a.size() == 1 ? 0 : i], v = b.ptr[b.size() == 1 ? 0 : i];
            if (!(std::fabs(u - v) <= atol + rtol * std::fabs(v))) {
                if (u == v) continue;  // equal infinities
                return false;
            }
        }
        return true;
    }, py::arg("a"), py::arg("b"), py::arg("rtol") = 1e-5, py::arg("atol") = 1e-8);

    m.def("set_num_threads", [](std::size_t n) { par::set_num_threads(n); }, py::arg("n"),
          "Number of threads for heavy work (0 = all CPU cores)");
    m.def("get_num_threads", [] { return par::num_threads(); });
    m.def("set_cache_limit", [](std::size_t mb) { block_cache().set_limit(mb << 20); }, py::arg("megabytes"),
          "Max memory kept for re-using big temporary arrays (default 256 MB, 0 = off)");
    m.def("cache_size", [] { return block_cache().cached(); }, "Bytes currently held by the array cache");
}

} // namespace fopmath
