import sys

from pybind11.setup_helpers import ParallelCompile, Pybind11Extension, build_ext
from setuptools import setup

# Compile the C++ files in parallel (set NPY_NUM_BUILD_JOBS to override).
ParallelCompile("NPY_NUM_BUILD_JOBS").install()

SOURCES = [
    "main.cpp",
    "functies.cpp",
    "src/parallel.cpp",
    "src/ndarray.cpp",
    "src/linalg.cpp",
    "src/gemm.cpp",
    "src/calculus.cpp",
    "src/algebra.cpp",
]

if sys.platform == "win32":
    compile_args = ["/O2", "/fp:precise"]
    link_args = []
else:
    # -O3: full optimisation + auto-vectorisation (SIMD).
    # -fno-math-errno: lets sqrt etc. vectorise; results are unchanged.
    # No -march=native / -ffast-math on purpose: wheels must run on every CPU
    # and keep exact IEEE results (NaN handling, rounding).
    compile_args = ["-O3", "-fno-math-errno"]
    link_args = []
    if sys.platform == "darwin":
        # Apple's Accelerate framework (ships with every Mac) for matrix multiply.
        link_args += ["-framework", "Accelerate"]
    if sys.platform.startswith("linux"):
        compile_args.append("-pthread")
        link_args.append("-pthread")

ext_modules = [
    Pybind11Extension(
        "FopMath",
        SOURCES,
        cxx_std=17,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
