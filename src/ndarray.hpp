#pragma once

#include <pybind11/pybind11.h>

#include <cstddef>
#include <memory>

namespace py = pybind11;

namespace fopmath {

// Contiguous row-major float64 array, 1-D or 2-D.
// Memory is shared between views (reshape/ravel) via shared_ptr and is
// exported to numpy without copying through the buffer protocol.
struct Array {
    std::shared_ptr<double> buf;
    double* ptr = nullptr;
    int ndim = 1;
    std::size_t d0 = 0;  // length (1-D) or rows (2-D)
    std::size_t d1 = 1;  // 1 (1-D) or columns (2-D)

    std::size_t size() const { return d0 * d1; }

    // zero = true uses calloc: the OS hands out zeroed pages lazily, so
    // large zeros() arrays cost (almost) nothing until they are written.
    static Array make(int ndim, std::size_t d0, std::size_t d1, bool zero = false);
    static Array vec(std::size_t n, bool zero = false) { return make(1, n, 1, zero); }
    static Array mat(std::size_t r, std::size_t c, bool zero = false) { return make(2, r, c, zero); }
};

// Read-only view on any array-like input (fm.Array, numpy array, any buffer,
// list, nested list or number). float64 C-contiguous buffers are used
// zero-copy; everything else is converted once.
// ndim == 0 means the input was a single number.
struct ArrayRef {
    const double* ptr = nullptr;
    int ndim = 1;
    std::size_t d0 = 0;
    std::size_t d1 = 1;

    std::shared_ptr<double> owned;              // converted data / fm.Array memory
    std::unique_ptr<py::buffer_info> view;      // zero-copy foreign buffer

    std::size_t size() const { return d0 * d1; }
    std::size_t rows() const { return ndim == 2 ? d0 : 1; }
    std::size_t cols() const { return ndim == 2 ? d1 : d0; }
};

ArrayRef as_input(py::handle obj);
Array copy_of(const ArrayRef& a);
Array as_matrix_copy(py::handle obj, const char* what);
Array transpose_of(const ArrayRef& a);

// Serial kernels shared between modules.
double sum_serial(const double* p, std::size_t n);
double dot_serial(const double* a, const double* b, std::size_t n);
double dot_parallel(const double* a, const double* b, std::size_t n);

// Matrix products (all contiguous row-major, C must not alias A or B).
void gemm(const double* A, const double* B, double* C, std::size_t m, std::size_t k, std::size_t n);
py::object matmul(py::handle a, py::handle b);
py::object least_squares(py::handle a, py::handle b);

void register_array(py::module_& m);
void register_linalg(py::module_& m);
void register_calculus(py::module_& m);
void register_algebra(py::module_& m);

} // namespace fopmath
