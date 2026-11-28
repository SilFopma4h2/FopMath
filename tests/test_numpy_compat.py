"""Checks FopMath's array / linalg / calculus / algebra functions against numpy.

Run with: python tests/test_numpy_compat.py   (needs numpy installed)
"""
import math
import sys
import threading

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("numpy not installed: skipping numpy comparison tests")
    sys.exit(0)

import FopMath as fm

rng = np.random.default_rng(42)
failures = []


def check(name, cond):
    if not cond:
        failures.append(name)
        print("FAIL:", name)


def close(a, b, rtol=1e-10, atol=1e-12):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol)


def raises(exc, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc:
        return True
    return False


# ---------------------------------------------------------------- Array basics
a = fm.Array([[1, 2, 3], [4, 5, 6]])
check("shape", a.shape == (2, 3) and a.ndim == 2 and a.size == 6 and len(a) == 2)
check("tolist", a.tolist() == [[1, 2, 3], [4, 5, 6]])
check("getitem scalar", a[1, 2] == 6 and a[-1, -1] == 6)
check("getitem row", a[0].tolist() == [1, 2, 3])
check("getitem column", a[:, 1].tolist() == [2, 5])
check("getitem slice", fm.arange(10)[2:8:2].tolist() == [2, 4, 6])
b = a.copy()
b[0, 0] = 99
check("copy is independent", a[0, 0] == 1 and b[0, 0] == 99)
b[1] = [7, 8, 9]
check("setitem row", b[1].tolist() == [7, 8, 9])
check("iteration", [row.tolist() for row in a] == [[1, 2, 3], [4, 5, 6]])
check("repr", repr(fm.Array([1, 2.5])) == "Array([1., 2.5])")

# zero-copy numpy interop
x = fm.arange(5)
v = np.asarray(x)
v[0] = 42
check("np.asarray is a view (no copy)", x[0] == 42)
r = x.reshape(5, 1)
r[1, 0] = 7
check("reshape is a view", x[1] == 7 and r.shape == (5, 1))
check("ravel view", fm.zeros((2, 3)).ravel().shape == (6,))
check("T", close(a.T, np.asarray(a).T))

# all dtypes / layouts are accepted
for dt in [np.float32, np.int8, np.int32, np.int64, np.uint16, np.bool_]:
    arr = np.arange(6).astype(dt)
    check(f"dtype {dt.__name__}", close(fm.array(arr), arr.astype(float)))
nc = np.arange(20.0).reshape(4, 5)[:, ::2]  # non-contiguous
check("non-contiguous input", close(fm.array(nc), nc))
check("fortran order input", close(fm.array(np.asfortranarray(nc)), nc))
check("3-D rejected", raises(ValueError, fm.array, np.zeros((2, 2, 2))))
check("ragged rejected", raises(ValueError, fm.array, [[1, 2], [3]]))

# ---------------------------------------------------------------- creation
check("zeros", close(fm.zeros((3, 4)), np.zeros((3, 4))))
check("ones", close(fm.ones(5), np.ones(5)))
check("full", close(fm.full((2, 2), 7), np.full((2, 2), 7.0)))
check("arange", close(fm.arange(0, 1, 0.1), np.arange(0, 1, 0.1)))
check("arange stop only", close(fm.arange(7), np.arange(7)))
check("linspace", close(fm.linspace(-1, 1, 11), np.linspace(-1, 1, 11)))
check("linspace no endpoint", close(fm.linspace(0, 1, 4, endpoint=False), np.linspace(0, 1, 4, endpoint=False)))
check("eye", close(fm.eye(4), np.eye(4)))
u = np.asarray(fm.random(200000, seed=1))
check("random range", u.min() >= 0 and u.max() < 1 and abs(u.mean() - 0.5) < 0.01)
check("random seeded", close(fm.random(1000, seed=5), fm.random(1000, seed=5)))
check("random seeds differ", not close(fm.random(1000, seed=5), fm.random(1000, seed=6)))
g = np.asarray(fm.random_normal(200001, mean=3, std=2, seed=2))
check("random_normal", abs(g.mean() - 3) < 0.03 and abs(g.std() - 2) < 0.03)

# ---------------------------------------------------------------- elementwise
big = rng.standard_normal(300_000)   # larger than one chunk -> uses threads
pos = np.abs(big) + 0.1
for name, data in [("sqrt", pos), ("exp", big), ("log", pos), ("log10", pos), ("log2", pos),
                   ("sin", big), ("cos", big), ("tan", big), ("tanh", big), ("abs", big),
                   ("square", big), ("floor", big), ("ceil", big), ("sign", big), ("arctan", big),
                   ("sinh", big), ("cosh", big), ("negative", big), ("round", big)]:
    check(f"ufunc {name}", close(getattr(fm, name)(data), getattr(np, name)(data)))
check("arcsin", close(fm.arcsin(np.linspace(-1, 1, 101)), np.arcsin(np.linspace(-1, 1, 101))))
check("scalar in, float out", isinstance(fm.sqrt(16), float) and fm.sqrt(16) == 4.0)
check("clip", close(fm.clip(big, -1, 1), np.clip(big, -1, 1)))

m1 = rng.standard_normal((300, 400))
m2 = rng.standard_normal((300, 400))
row = rng.standard_normal(400)
for name in ["add", "subtract", "multiply", "divide", "maximum", "minimum"]:
    check(f"binary {name}", close(getattr(fm, name)(m1, m2), getattr(np, name)(m1, m2)))
    check(f"binary {name} scalar", close(getattr(fm, name)(m1, 2.5), getattr(np, name)(m1, 2.5)))
    check(f"binary {name} row-broadcast", close(getattr(fm, name)(m1, row), getattr(np, name)(m1, row)))
check("power", close(fm.power(pos, 1.7), np.power(pos, 1.7)))
check("power scalar (0.2.0 API)", fm.power(2, 10) == 1024.0)
check("shape mismatch", raises(ValueError, fm.add, np.ones(3), np.ones(4)))

A = fm.array(m1)
B = fm.array(m2)
check("operators", close(A + B * 2 - 1, m1 + m2 * 2 - 1) and close(1 / (A + 10), 1 / (m1 + 10)))
check("reflected ops", close(2 - A, 2 - m1) and close(2 ** fm.array([1, 2, 3]), [2, 4, 8]))
check("neg / abs", close(-A, -m1) and close(abs(A), np.abs(m1)))
C = A.copy()
before = id(C)
C += B
C *= 2
check("in-place ops", id(C) == before and close(C, (m1 + m2) * 2))
out = fm.empty((300, 400))
res = fm.add(m1, m2, out=out)
check("out= with fm.Array", res is out and close(out, m1 + m2))
npout = np.empty((300, 400))
fm.multiply(m1, m2, out=npout)
check("out= with numpy array", close(npout, m1 * m2))
fm.sqrt(np.abs(m1), out=npout)
check("unary out=", close(npout, np.sqrt(np.abs(m1))))
check("out= wrong shape", raises(ValueError, fm.add, m1, m2, out=np.empty(3)))
check("ndarray + fm.Array", close(m1 + A, 2 * m1))

# ---------------------------------------------------------------- reductions
data = rng.standard_normal(1_000_003)
check("sum", close(fm.sum(data), data.sum(), rtol=1e-12))
check("mean", close(fm.mean(data), data.mean(), rtol=1e-12))
check("var", close(fm.var(data), data.var()))
check("std ddof=1", close(fm.std(data, ddof=1), data.std(ddof=1)))
check("min/max", fm.min(data) == data.min() and fm.max(data) == data.max())
check("argmin/argmax", fm.argmin(data) == data.argmin() and fm.argmax(data) == data.argmax())
check("median odd", fm.median(data) == np.median(data))
check("median even", fm.median(data[:-1]) == np.median(data[:-1]))
for ax in (0, 1, -1):
    check(f"sum axis={ax}", close(fm.sum(m1, axis=ax), m1.sum(axis=ax)))
    check(f"mean axis={ax}", close(fm.mean(m1, axis=ax), m1.mean(axis=ax)))
    check(f"min axis={ax}", close(fm.min(m1, axis=ax), m1.min(axis=ax)))
    check(f"max axis={ax}", close(fm.max(m1, axis=ax), m1.max(axis=ax)))
    check(f"std axis={ax}", close(fm.std(m1, axis=ax, ddof=1), m1.std(axis=ax, ddof=1)))
tall = rng.standard_normal((100_000, 3))  # many rows -> parallel column reduction
check("sum axis=0 tall", close(fm.sum(tall, axis=0), tall.sum(axis=0)))
check("var axis=0 tall", close(fm.var(tall, axis=0), tall.var(axis=0)))
check("method reductions", close(A.sum(), m1.sum()) and close(A.mean(axis=0), m1.mean(axis=0)))
check("nan propagates", math.isnan(fm.max([1, float("nan"), 3])) and math.isnan(fm.median([1, float("nan")])))
check("empty mean raises", raises(ValueError, fm.mean, []))
check("empty sum is 0", fm.sum([]) == 0.0)
check("cumsum", close(fm.cumsum(data), np.cumsum(data), rtol=1e-9, atol=1e-9))
check("sort", close(fm.sort(data), np.sort(data)))
check("sort nan last", fm.sort([3, float("nan"), 1]).tolist()[:2] == [1, 3])
check("sort 2-D rows", close(fm.sort(m1), np.sort(m1)))
check("deterministic sum", all(fm.sum(data) == fm.sum(data) for _ in range(5)))
fm.set_num_threads(1)
s1 = fm.sum(data)
fm.set_num_threads(0)
check("same result with 1 thread", s1 == fm.sum(data))
check("num threads", fm.get_num_threads() >= 1)

# ---------------------------------------------------------------- linear algebra
M = rng.standard_normal((120, 120))
N = rng.standard_normal((120, 70))
vec = rng.standard_normal(120)
check("matmul", close(fm.matmul(M, N), M @ N))
check("@ operator", close(fm.array(M) @ fm.array(N), M @ N))
check("matmul odd sizes", close(fm.matmul(M[:37, :53], N[:53, :29]), M[:37, :53] @ N[:53, :29]))
check("mat @ vec", close(fm.matmul(M, vec), M @ vec))
check("vec @ mat", close(fm.matmul(vec, N), vec @ N))
check("dot vectors", close(fm.dot(vec, vec), vec @ vec))
check("dot scalar", close(fm.dot(M, 2.0), M * 2))
check("matmul shape error", raises(ValueError, fm.matmul, M, M[:5]))
check("outer", close(fm.outer([1, 2], [3, 4, 5]), np.outer([1, 2], [3, 4, 5])))
check("cross", close(fm.cross([1, 0, 0], [0, 1, 0]), [0, 0, 1]))
check("trace", close(fm.trace(M), np.trace(M)))
check("det", close(fm.linalg.det(M[:30, :30]), np.linalg.det(M[:30, :30]), rtol=1e-8))
check("det singular", fm.linalg.det([[1, 2], [2, 4]]) == 0.0)
check("inv", close(fm.linalg.inv(M), np.linalg.inv(M), rtol=1e-8, atol=1e-10))
check("solve vector", close(fm.linalg.solve(M, vec), np.linalg.solve(M, vec), rtol=1e-8))
check("solve matrix", close(fm.linalg.solve(M, N), np.linalg.solve(M, N), rtol=1e-8, atol=1e-10))
check("solve singular", raises(ValueError, fm.linalg.solve, [[1, 2], [2, 4]], [1, 2]))
P, L, U = (np.asarray(t) for t in fm.linalg.lu(M))
check("lu", close(P @ L @ U, M) and np.allclose(np.tril(L), L) and np.allclose(np.triu(U), U))
for shape in [(50, 30), (30, 50), (40, 40)]:
    X = rng.standard_normal(shape)
    Q, R = (np.asarray(t) for t in fm.linalg.qr(X))
    k = min(shape)
    check(f"qr {shape}", close(Q @ R, X) and close(Q.T @ Q, np.eye(k), atol=1e-12) and np.allclose(np.triu(R), R))
    Us, S, Vt = (np.asarray(t) for t in fm.linalg.svd(X))
    check(f"svd {shape}", close(Us @ np.diag(S) @ Vt, X) and close(S, np.linalg.svd(X, compute_uv=False)))
S_sym = M[:60, :60] + M[:60, :60].T
w, V = (np.asarray(t) for t in fm.linalg.eigh(S_sym))
check("eigh values", close(w, np.linalg.eigvalsh(S_sym), rtol=1e-9, atol=1e-10))
check("eigh vectors", close(S_sym @ V, V * w, rtol=1e-8, atol=1e-9))
check("eigvalsh", close(fm.linalg.eigvalsh(S_sym), np.linalg.eigvalsh(S_sym), rtol=1e-9, atol=1e-10))
Ao = rng.standard_normal((200, 5))
bo = rng.standard_normal(200)
check("least_squares", close(fm.linalg.least_squares(Ao, bo), np.linalg.lstsq(Ao, bo, rcond=None)[0], rtol=1e-9))
check("pinv", close(fm.linalg.pinv(Ao), np.linalg.pinv(Ao), rtol=1e-8, atol=1e-10))
check("matrix_rank", fm.linalg.matrix_rank([[1, 2], [2, 4]]) == 1 and fm.linalg.matrix_rank(M) == 120)
check("cond", close(fm.linalg.cond(M[:20, :20]), np.linalg.cond(M[:20, :20]), rtol=1e-8))
check("norm", close(fm.norm(vec), np.linalg.norm(vec)) and close(fm.norm(M), np.linalg.norm(M)))
check("norm ord", close(fm.norm(vec, 1), np.linalg.norm(vec, 1)) and close(fm.norm(vec, float("inf")), np.abs(vec).max()))
check("norm 2 matrix", close(fm.linalg.norm(M[:20, :20], 2), np.linalg.norm(M[:20, :20], 2), rtol=1e-9))
check("matrix_power", close(fm.linalg.matrix_power(M[:10, :10], 5), np.linalg.matrix_power(M[:10, :10], 5), rtol=1e-9))
check("matrix_power negative", close(fm.linalg.matrix_power(M[:10, :10], -2), np.linalg.matrix_power(M[:10, :10], -2), rtol=1e-7))

# ---------------------------------------------------------------- calculus
check("derivative sin", close(fm.derivative(math.sin, 1.0), math.cos(1.0), rtol=1e-10))
check("derivative n=2", close(fm.derivative(math.exp, 0.5, n=2), math.exp(0.5), rtol=1e-8))
check("derivative n=3", close(fm.derivative(lambda x: x ** 4, 2.0, n=3), 48.0, rtol=1e-6))
check("derivative n=4", close(fm.derivative(math.exp, 0.0, n=4), 1.0, rtol=1e-4))
check("grad", close(fm.grad(lambda p: p[0] ** 2 * p[1] + math.sin(p[1]), [1.0, 2.0]), [4.0, 1 + math.cos(2.0)], rtol=1e-9))
check("integrate sin", close(fm.integrate(math.sin, 0, math.pi), 2.0, rtol=1e-12))
check("integrate reversed", close(fm.integrate(math.sin, math.pi, 0), -2.0, rtol=1e-12))
check("integrate gauss -inf..inf", close(fm.integrate(lambda x: math.exp(-x * x), -math.inf, math.inf), math.sqrt(math.pi), rtol=1e-10))
check("integrate 0..inf", close(fm.integrate(lambda x: math.exp(-x), 0, math.inf), 1.0, rtol=1e-10))
check("integrate -inf..0", close(fm.integrate(lambda x: 1 / (1 + x * x), -math.inf, 0), math.pi / 2, rtol=1e-10))
check("integrate sqrt singularity", close(fm.integrate(math.sqrt, 0, 1), 2 / 3, rtol=1e-9))
check("find_root", close(fm.find_root(lambda x: x ** 3 - 2 * x - 5, 2, 3), 2.0945514815423265, rtol=1e-12))
check("find_root bad bracket", raises(ValueError, fm.find_root, lambda x: x * x + 1, -1, 1))
check("newton", close(fm.newton(lambda x: x * x - 2, 1.0), math.sqrt(2), rtol=1e-12))
check("newton fprime", close(fm.newton(math.cos, 1.0, fprime=lambda x: -math.sin(x)), math.pi / 2, rtol=1e-12))
check("find_minimum", close(fm.find_minimum(lambda x: (x - 1.5) ** 2 + 3, 0, 4), 1.5, rtol=1e-7))
check("find_maximum", close(fm.find_maximum(lambda x: math.sin(x), 0, 3), math.pi / 2, rtol=1e-7))
t, y = fm.solve_ode(lambda t, y: -2 * y, 1.0, (0, 2))
check("solve_ode scalar", close(np.asarray(y)[-1], math.exp(-4), rtol=1e-7) and np.asarray(t)[-1] == 2.0)
ts = np.linspace(0, 2 * math.pi, 9)
t, y = fm.solve_ode(lambda t, y: [y[1], -y[0]], [0.0, 1.0], (0, 2 * math.pi), t_eval=ts)
check("solve_ode system + t_eval", close(t, ts) and close(np.asarray(y)[:, 0], np.sin(ts), rtol=1e-6, atol=1e-7))
xs = np.linspace(0, math.pi, 1001)
ys = np.sin(xs)
check("trapz", close(fm.trapz(ys, dx=xs[1] - xs[0]), np.trapezoid(ys, dx=xs[1] - xs[0]) if hasattr(np, "trapezoid") else np.trapz(ys, dx=xs[1] - xs[0])))
check("trapz with x", close(fm.trapz(ys, x=xs), fm.trapz(ys, dx=xs[1] - xs[0]), rtol=1e-9))
check("simpson", close(fm.simpson(ys, dx=xs[1] - xs[0]), 2.0, rtol=1e-11))
check("simpson odd intervals", close(fm.simpson(ys[:-1], dx=xs[1] - xs[0]), -math.cos(xs[-2]) + 1, rtol=1e-10))
check("cumtrapz", close(np.asarray(fm.cumtrapz(ys, dx=xs[1] - xs[0]))[-1], fm.trapz(ys, dx=xs[1] - xs[0])))
check("gradient", close(fm.gradient(ys, xs[1] - xs[0]), np.gradient(ys, xs[1] - xs[0])))
xn = np.sort(rng.uniform(0, 5, 50))
check("gradient uneven x", close(fm.gradient(np.sin(xn), xn), np.gradient(np.sin(xn), xn)))
check("diff", close(fm.diff([1, 4, 9, 16]), [3, 5, 7]) and close(fm.diff([1, 4, 9, 16], n=2), [2, 2]))

# ---------------------------------------------------------------- algebra
p = [2, -3, 0, 5]
check("polyval scalar", fm.polyval(p, 2.0) == np.polyval(p, 2.0))
check("polyval array", close(fm.polyval(p, big), np.polyval(p, big)))
check("polyder", close(fm.polyder(p), np.polyder(p)) and close(fm.polyder(p, 2), np.polyder(p, 2)))
check("polyint", close(fm.polyint(p), np.polyint(p)) and close(fm.polyint(p, k=3), np.polyint(p, k=3)))
check("polyadd/sub", close(fm.polyadd([1, 2], [1, 0, 0]), np.polyadd([1, 2], [1, 0, 0])) and close(fm.polysub([1, 2, 3], [1, 2, 3]), [0]))
check("polymul", close(fm.polymul(p, [1, 1]), np.polymul(p, [1, 1])))
check("convolve", close(fm.convolve(big[:3000], big[:500]), np.convolve(big[:3000], big[:500])))
q, r = fm.polydiv([1, -6, 11, -6], [1, -1])
check("polydiv", close(q, [1, -5, 6]) and close(r, [0]))
check("roots real", close(fm.roots([1, -6, 11, -6]), [3, 2, 1]))
check("roots with zero roots", close(sorted(fm.roots([1, -1, 0, 0])), [0, 0, 1]))
cr = fm.roots([1, 0, 1])
check("roots complex", isinstance(cr[0], complex) and close(sorted(abs(z.imag) for z in cr), [1, 1]))
check("roots double root", close(fm.roots([1, -2, 1]), [1, 1], rtol=1e-7))
rp = rng.standard_normal(15)
mine = np.array(fm.roots(rp), dtype=complex)
theirs = np.roots(rp)
nearest = max(np.abs(theirs - z).min() for z in mine)  # order-independent comparison
check("roots degree 14 vs numpy", len(mine) == 14 and nearest < 1e-8)
check("roots residual", np.abs(np.polyval(rp, mine)).max() < 1e-9)
xf = np.linspace(-2, 2, 50)
yf = 3 * xf ** 3 - xf + 0.5 + 0.01 * rng.standard_normal(50)
check("polyfit", close(fm.polyfit(xf, yf, 3), np.polyfit(xf, yf, 3), rtol=1e-8))

# ---------------------------------------------------------------- threads
# The GIL is released during heavy work: several Python threads at once must give correct results.
results = [None] * 4


def worker(i):
    results[i] = fm.sum(fm.multiply(data, data))


threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
for th in threads:
    th.start()
for th in threads:
    th.join()
check("thread safety", all(close(r, (data * data).sum()) for r in results))

if failures:
    print(f"\n{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All numpy comparison tests passed")
