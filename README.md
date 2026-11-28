# FopMath

FopMath is a fast C++ math library for Python (via pybind11): a numpy-style array type,
linear algebra, calculus and algebra, all multithreaded, with zero-copy numpy interop.

```python
import FopMath as fm
import numpy as np

x = fm.linspace(0, 10, 1_000_000)
y = fm.sin(x) * 2 + 1                       # multithreaded, no temporaries kept around
print(fm.mean(y), fm.std(y))

A = np.random.rand(500, 500)                # numpy arrays go in without copying
print(fm.linalg.det(A), fm.linalg.solve(A, np.ones(500))[:3])

print(fm.integrate(lambda t: t * t, 0, 3))  # 9.0
print(fm.derivative(np.sin, 0.0))           # 1.0
print(fm.roots([1, -6, 11, -6]))            # [3.0, 2.0, 1.0]

np.asarray(y)                               # back to numpy, also without copying
```

## Install

```bash
pip install FopMath
```

Prebuilt wheels: Windows, Linux, macOS (Apple Silicon and Intel). No compiler needed.

## Is it faster than numpy?

**Often, not always.** Measured with `python benchmarks/bench.py` (best of 5, numpy
float64 arrays as input for both, 10 million elements unless stated). Linux, 4-core Xeon
(AVX-512), numpy 2.5.5 with OpenBLAS:

**Linux / Windows-style build (own kernels):**

| Operation | numpy | FopMath | |
|---|---:|---:|---:|
| sum | 3.4 ms | 1.1 ms | **3.1x faster** |
| mean | 4.2 ms | 1.0 ms | **4.0x faster** |
| std | 38.8 ms | 3.0 ms | **13x faster** |
| min | 3.0 ms | 1.9 ms | **1.6x faster** |
| x + y (new array) | 24.1 ms | 2.7 ms | **8.9x faster** |
| x + y (out=) | 18.2 ms | 2.6 ms | **6.9x faster** |
| sqrt | 19.7 ms | 2.3 ms | **8.5x faster** |
| exp | 27.3 ms | 12.3 ms | **2.2x faster** |
| sin | 121.9 ms | 25.9 ms | **4.7x faster** |
| log | 33.3 ms | 12.3 ms | **2.7x faster** |
| polyval (degree 20) | 693 ms | 23.2 ms | **30x faster** |
| cumsum | 44.4 ms | 3.4 ms | **13x faster** |
| random | 36.5 ms | 3.5 ms | **10x faster** |
| trapz | 31.0 ms | 1.1 ms | **28x faster** |
| gradient | 43.9 ms | 2.4 ms | **18x faster** |
| sort | 124 ms | 123 ms | same |
| median | 127 ms | 119 ms | same |
| matmul 1000×1000 | 9.3 ms | 10.2 ms | same |
| dot | 1.7 ms | 2.5 ms | 1.5x slower |
| matmul 500×500 | 1.3 ms | 1.7 ms | 1.3x slower |
| matmul 100×100 | 26 µs | 57 µs | 2.2x slower |
| solve / det / inv 500×500 | 2.4–6.3 ms | 4.3–10.8 ms | 1.7–1.8x slower |
| eigh 100×100 | 0.9 ms | 1.1 ms | 1.2x slower |
| svd 100×100 | 1.5 ms | 9.4 ms | 6x slower |

**macOS, Apple Silicon** (GitHub's M1 runner, 3 cores, numpy 2.5.5 with Accelerate):

| Operation | numpy | FopMath | |
|---|---:|---:|---:|
| sum | 3.2 ms | 1.8 ms | **1.8x faster** |
| std | 24.2 ms | 3.8 ms | **6.4x faster** |
| dot | 5.2 ms | 3.6 ms | **1.4x faster** |
| x + y (new array) | 14.5 ms | 5.6 ms | **2.6x faster** |
| sqrt | 14.0 ms | 3.7 ms | **3.7x faster** |
| exp | 92.7 ms | 6.6 ms | **14x faster** |
| sin | 91.9 ms | 7.1 ms | **13x faster** |
| log | 78.9 ms | 8.9 ms | **8.9x faster** |
| polyval (degree 20) | 375 ms | 31.2 ms | **12x faster** |
| cumsum | 46.0 ms | 8.3 ms | **5.5x faster** |
| sort | 556 ms | 85.6 ms | **6.5x faster** |
| random | 63.0 ms | 9.6 ms | **6.6x faster** |
| trapz | 26.1 ms | 2.0 ms | **13x faster** |
| gradient | 29.9 ms | 3.2 ms | **9.4x faster** |
| solve 500×500 | 2.4 ms | 2.0 ms | **1.2x faster** |
| det 500×500 | 2.5 ms | 1.7 ms | **1.5x faster** |
| inv 500×500 | 6.2 ms | 5.4 ms | **1.2x faster** |
| matmul 100 / 500 / 1000 | 17 µs / 1.1 ms / 13.6 ms | 18 µs / 1.2 ms / 14.7 ms | same |
| eigh / svd 100×100 | 1.1 / 1.5 ms | 1.1 / 1.4 ms | same |
| median | 115 ms | 136 ms | 1.2x slower |

On a Mac nothing is clearly slower than numpy. Timings on shared CI machines vary by
±20%; run `python benchmarks/bench.py` to measure your own machine.

Why, honestly:

- **Where FopMath wins:** numpy runs most elementwise math and reductions on **one core**;
  FopMath uses all of them. FopMath also re-uses memory of big temporary arrays (see
  below), so it skips the page faults numpy pays on every new 80 MB array. And some numpy
  functions are just slow (`polyval`, `std`, `trapz`, `gradient` make several passes and
  temporaries; FopMath does one pass).
- **Where numpy wins:** linear algebra. numpy calls OpenBLAS/LAPACK, decades of
  hand-tuned assembly. FopMath has its own BLIS-style matrix multiply (AVX2 or AVX-512
  chosen at runtime) that gets close for large matrices, but not for small ones.
  `svd` uses one-sided Jacobi: very accurate, but slower.
- **On a Mac** FopMath uses Apple's **Accelerate** framework (built into macOS) for matrix
  multiply, `solve`/`inv`/`det`, `eigh` and `svd`, and **vForce** for `exp`/`log`/`sin`/...
  numpy uses Accelerate for linear algebra too (same speed), but not vForce: hence the
  9–14x on `exp`/`sin`/`log`.
- Small arrays (< ~30 000 elements) run on one thread; there FopMath and numpy are
  roughly equal (function call overhead dominates).
- With only 1 CPU core, most of the "x times faster" disappears.

Check what is active on your machine:

```python
>>> fm.build_info()
{'threads': 8, 'matmul_kernel': 'apple-accelerate', 'eigh_svd': 'apple-accelerate',
 'solve_inv_det': 'apple-accelerate', 'exp_log_sin': 'apple-vforce'}
```

## Arrays

`fm.Array` is a 1-D or 2-D float64 array.

```python
a = fm.Array([[1, 2, 3], [4, 5, 6]])
a.shape, a.ndim, a.size          # (2, 3), 2, 6
a[1, 2], a[0], a[:, 1]           # 6.0, row, column
a[0, 0] = 10
b = a * 2 + 1                    # + - * / ** with arrays or numbers, also 2-D (op) 1-D rows
a += b                           # in place: no new memory
c = a @ a.T                      # matrix product
a.sum(axis=0), a.mean(), a.std(ddof=1), a.min(), a.argmax()
a.reshape(3, 2), a.ravel()       # views: share memory, no copy
a.tolist(), a.copy()
np.asarray(a)                    # numpy view, no copy
```

Creation: `array`, `zeros`, `ones`, `full`, `empty`, `arange`, `linspace`, `eye`,
`random(shape, seed=None, low=0, high=1)`, `random_normal(shape, mean=0, std=1, seed=None)`.

Every function accepts numbers, lists, nested lists, `fm.Array` and numpy arrays of any
numeric dtype.

## Functions

| Category | Functions |
|---|---|
| Elementwise | `sqrt exp log log2 log10 sin cos tan arcsin arccos arctan sinh cosh tanh abs square negative floor ceil round sign clip`, `add subtract multiply divide power maximum minimum arctan2` (all take `out=`) |
| Reductions | `sum mean min max var std` (with `axis=`, `ddof=`), `median argmin argmax cumsum sort`, `allclose` |
| Linear algebra | `matmul dot outer cross transpose trace norm`, and `fm.linalg.`: `det inv solve lu qr svd eigh eigvalsh least_squares pinv matrix_rank cond matrix_power norm trace` |
| Calculus (functions) | `derivative(f, x, n=1..4)`, `grad(f, point)`, `integrate(f, a, b)` (also `float('inf')`), `find_root(f, a, b)`, `newton(f, x0)`, `find_minimum / find_maximum(f, a, b)`, `solve_ode(f, y0, (t0, t1), t_eval=None)` |
| Calculus (data) | `trapz simpson cumtrapz gradient diff` |
| Algebra (polynomials) | `polyval polyder polyint polyadd polysub polymul polydiv roots polyfit convolve` (coefficients highest power first, like numpy) |
| Number theory | `gcd lcm prime_factors fibonacci combinations permutations` |
| Other | `nth_root logarithm hypotenuse degrees_to_radians radians_to_degrees rectangle_area sphere_volume cylinder_volume cone_volume percentage percentage_change` |
| Original (print their result) | `quadratic_formula Square_root is_prime factorial circle_area circle_circumference triangle_area point_distance standart_diviation` |

Examples:

```python
fm.derivative(lambda x: x**3, 2.0)                    # ≈ 12.0 (error ~1e-14)
fm.derivative(np.exp, 0.0, n=2)                        # ≈ 1.0
fm.grad(lambda p: p[0]**2 * p[1], [1.0, 2.0])          # [4., 1.]
fm.integrate(lambda x: np.exp(-x*x), -np.inf, np.inf)  # 1.7724538509 = sqrt(pi)
fm.find_root(lambda x: x**3 - 2*x - 5, 2, 3)           # 2.0945514815
fm.find_minimum(lambda x: (x - 1.5)**2, 0, 4)          # 1.5
t, y = fm.solve_ode(lambda t, y: [y[1], -y[0]], [0, 1], (0, 10))   # harmonic oscillator

Q, R = fm.linalg.qr(A)
U, S, Vt = fm.linalg.svd(A)
w, V = fm.linalg.eigh(A + A.T)
x = fm.linalg.least_squares(A, b)

fm.polyfit(x, y, 3)                                    # least-squares cubic
fm.roots([1, 0, 1])                                    # [1j, -1j]
q, r = fm.polydiv([1, -6, 11, -6], [1, -1])            # x^2 - 5x + 6, remainder 0
```

## Memory management

- **Zero-copy in and out.** float64 C-contiguous numpy arrays are read directly; other
  dtypes/layouts are converted once. `np.asarray(fm_array)` is a view.
- **`out=` and in-place operators** (`+=`, `*=`, ...) write into existing memory.
- **Block cache.** Freed arrays ≥ 1 MB are kept (max 8 blocks, 256 MB) and re-used for the
  next array of the same size. This is what makes `a * 2 + 1` on big arrays fast. Change or
  disable it with `fm.set_cache_limit(megabytes)` (`0` = off); `fm.cache_size()` shows usage.
- `zeros()` uses `calloc`: the OS hands out zero pages lazily, so it is nearly free.
- The GIL is released during heavy work, so other Python threads keep running.
- Checked with AddressSanitizer + UndefinedBehaviorSanitizer and a 240 000-iteration leak test.

## Threads

FopMath uses all CPU cores. Change it with `fm.set_num_threads(n)` or the environment
variable `FOPMATH_NUM_THREADS`. Results are identical for every thread count (the work is
split in fixed chunks). After a job the worker threads spin for ~50 µs before sleeping,
so back-to-back calls start fast.

## Differences from numpy (be aware)

- Only **float64**, only **1-D and 2-D**.
- Broadcasting: same shape, scalar (or size-1 array), and 2-D with a 1-D row. Not more.
- Slicing (`a[2:5]`, `a[:, 0]`) returns a **copy**; numpy returns a view. `reshape`/`ravel`
  are views; `.T` is a copy.
- Errors are `ValueError` (numpy uses `LinAlgError` for linear algebra).
- `mean([])` raises `ValueError` (numpy returns `nan` with a warning).
- `linalg.least_squares` returns only `x` (numpy's `lstsq` returns 4 values).
- Calculus functions that take a Python function (`integrate`, `derivative`, `solve_ode`,
  ...) are limited by the speed of calling that Python function.

## Build from source

```bash
python -m pip install .
python tests/test_fopmath.py
python tests/test_numpy_compat.py   # compares everything against numpy
python benchmarks/bench.py          # FopMath vs numpy on your machine
```

Needs a C++17 compiler. Wheels are built without `-march=native` so they run on every
CPU; fast paths (AVX2/AVX-512) are picked at runtime.

### macOS

Wheels are built for Apple Silicon (arm64) and Intel (x86_64), macOS 10.15+. To build
yourself you only need the Xcode Command Line Tools:

```bash
xcode-select --install
python3 -m pip install .
```

With CMake (fetches pybind11 automatically):

```bash
cmake -B build -DPython_EXECUTABLE=$(which python3)
cmake --build build
# Universal binary (Apple Silicon + Intel):
cmake -B build -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
```
