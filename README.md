# FopMath

FopMath is a small C++ math toolkit exposed to Python through pybind11. It installs a
native extension module named `FopMath` that you can import directly in Python.

## Install

```bash
pip install FopMath
```

Prebuilt wheels are provided for supported platforms, so no C++ compiler is needed for
normal `pip install` usage.

## Usage

```python
import FopMath

FopMath.Square_root(16)
FopMath.quadratic_formula(1, -5, 6)
FopMath.point_distance(2, 6, 1, 8)
FopMath.triangle_area(2, 3, 3)
FopMath.standart_diviation(0.61, 5000)
```

## Functions

### Original (print the result)

- quadratic_formula(ax, bx, c)
- Square_root(root)
- is_prime(prime)
- factorial(factorial)
- circle_area(radius)
- circle_circumference(radius)
- triangle_area(a, b, c)
- point_distance(x1, x2, y1, y2)
- standart_diviation(p, n) — standard deviation of a proportion: `sqrt(p(1-p)/n)`

### New in 0.2.0 (return the result)

Invalid input raises `ValueError`.

| Category | Functions |
|---|---|
| Number theory | `gcd(a, b)`, `lcm(a, b)`, `prime_factors(n)`, `fibonacci(n)`, `combinations(n, k)`, `permutations(n, k)` |
| Powers & logs | `power(base, exponent)`, `nth_root(x, n)`, `logarithm(x, base=10)` |
| Angles | `degrees_to_radians(degrees)`, `radians_to_degrees(radians)` |
| Geometry | `hypotenuse(a, b)`, `rectangle_area(width, height)`, `sphere_volume(radius)`, `cylinder_volume(radius, height)`, `cone_volume(radius, height)` |
| Percentages | `percentage(part, whole)`, `percentage_change(old_value, new_value)` |
| Statistics | `mean(values)`, `median(values)`, `variance(values, sample=False)`, `std_dev(values, sample=False)` |

```python
x = FopMath.gcd(48, 18)              # 6
FopMath.prime_factors(360)           # [2, 2, 2, 3, 3, 5]
FopMath.std_dev([1, 2, 3, 4], sample=True)
```

## Build from source (optional)

```bash
python -m pip install --upgrade pip build
python -m build
pip install dist/*.whl
```

Building from source requires a C++ compiler and Python development headers.

### macOS

Wheels are built for both Apple Silicon (arm64) and Intel (x86_64), macOS 10.15+.
To build yourself you only need the Xcode Command Line Tools:

```bash
xcode-select --install
python3 -m pip install .
python3 tests/test_fopmath.py
```

With CMake (fetches pybind11 automatically):

```bash
cmake -B build -DPython_EXECUTABLE=$(which python3)
cmake --build build
# Universal binary (Apple Silicon + Intel):
cmake -B build -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
```
