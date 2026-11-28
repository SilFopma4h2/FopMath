"""FopMath vs numpy benchmark.  Run: python benchmarks/bench.py

Prints a markdown table. Times are the best of several runs (lower = better).
Inputs are numpy float64 arrays for BOTH libraries, so FopMath gets no unfair
advantage (it reads numpy arrays without copying).
"""
import math
import os
import platform
import time
import timeit
import warnings

import numpy as np

import FopMath as fm


def best(fn, number=None):
    t = timeit.Timer(fn)
    if number is None:
        n, _ = t.autorange()
        number = max(1, n)
    return min(t.repeat(repeat=5, number=number)) / number


def fmt(sec):
    if sec < 1e-3:
        return f"{sec * 1e6:.0f} µs"
    if sec < 1:
        return f"{sec * 1e3:.1f} ms"
    return f"{sec:.2f} s"


warnings.simplefilter("ignore")  # numpy warns about det overflow on random 500x500
rng = np.random.default_rng(0)
N = 10_000_000
x = rng.standard_normal(N)
y = rng.standard_normal(N)
pos = np.abs(x) + 0.1
out = np.empty(N)
small = rng.standard_normal(1000)
M = {n: rng.standard_normal((n, n)) for n in (100, 500, 1000)}
S = M[500] @ M[500].T
p20 = rng.standard_normal(21)

cases = [
    ("sum (10M)", lambda: np.sum(x), lambda: fm.sum(x)),
    ("mean (10M)", lambda: np.mean(x), lambda: fm.mean(x)),
    ("std (10M)", lambda: np.std(x), lambda: fm.std(x)),
    ("min (10M)", lambda: np.min(x), lambda: fm.min(x)),
    ("dot (10M)", lambda: np.dot(x, y), lambda: fm.dot(x, y)),
    ("x + y (10M, new array)", lambda: x + y, lambda: fm.add(x, y)),
    ("x + y (10M, out=)", lambda: np.add(x, y, out=out), lambda: fm.add(x, y, out=out)),
    ("x * 2.5 (10M)", lambda: x * 2.5, lambda: fm.multiply(x, 2.5)),
    ("sqrt (10M)", lambda: np.sqrt(pos), lambda: fm.sqrt(pos)),
    ("exp (10M)", lambda: np.exp(x), lambda: fm.exp(x)),
    ("sin (10M)", lambda: np.sin(x), lambda: fm.sin(x)),
    ("log (10M)", lambda: np.log(pos), lambda: fm.log(pos)),
    ("power x**1.5 (10M)", lambda: np.power(pos, 1.5), lambda: fm.power(pos, 1.5)),
    ("polyval deg 20 (10M)", lambda: np.polyval(p20, x), lambda: fm.polyval(p20, x)),
    ("cumsum (10M)", lambda: np.cumsum(x), lambda: fm.cumsum(x)),
    ("sort (10M)", lambda: np.sort(x), lambda: fm.sort(x)),
    ("median (10M)", lambda: np.median(x), lambda: fm.median(x)),
    ("random (10M)", lambda: rng.random(N), lambda: fm.random(N)),
    ("zeros (10M)", lambda: np.zeros(N), lambda: fm.zeros(N)),
    ("sum, small array (1000)", lambda: np.sum(small), lambda: fm.sum(small)),
    ("trapz (10M)", lambda: np.trapezoid(x) if hasattr(np, "trapezoid") else np.trapz(x), lambda: fm.trapz(x)),
    ("gradient (10M)", lambda: np.gradient(x), lambda: fm.gradient(x)),
    ("matmul 100x100", lambda: M[100] @ M[100], lambda: fm.matmul(M[100], M[100])),
    ("matmul 500x500", lambda: M[500] @ M[500], lambda: fm.matmul(M[500], M[500])),
    ("matmul 1000x1000", lambda: M[1000] @ M[1000], lambda: fm.matmul(M[1000], M[1000])),
    ("solve 500x500", lambda: np.linalg.solve(M[500], M[500][0]), lambda: fm.linalg.solve(M[500], M[500][0])),
    ("det 500x500", lambda: np.linalg.det(M[500]), lambda: fm.linalg.det(M[500])),
    ("inv 500x500", lambda: np.linalg.inv(M[500]), lambda: fm.linalg.inv(M[500])),
    ("eigh 100x100", lambda: np.linalg.eigh(M[100] + M[100].T), lambda: fm.linalg.eigh(M[100] + M[100].T)),
    ("svd 100x100", lambda: np.linalg.svd(M[100]), lambda: fm.linalg.svd(M[100])),
]

print(f"CPU: {platform.machine()}, {os.cpu_count()} cores | numpy {np.__version__} | "
      f"FopMath {fm.build_info()}\n")


def run_all(which):
    times = []
    for case in cases:
        f = case[which]
        f()  # warm-up
        times.append(best(f))
    return times


# Each library is measured in its own phase: both numpy (OpenBLAS) and FopMath
# keep their threads spinning briefly after a call, which would slow down
# whichever library runs right after the other.
t_numpy = run_all(1)
time.sleep(0.5)
t_fm = run_all(2)

print("| Operation | numpy | FopMath | FopMath vs numpy |")
print("|---|---:|---:|---:|")
for (name, _, _), a, b in zip(cases, t_numpy, t_fm):
    ratio = a / b
    verdict = f"**{ratio:.1f}x faster**" if ratio >= 1.1 else (f"{1 / ratio:.1f}x slower" if ratio < 0.9 else "same")
    print(f"| {name} | {fmt(a)} | {fmt(b)} | {verdict} |")
