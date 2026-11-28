cmake_minimum_required(VERSION 3.16)

project(FopMath LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Works on Windows, macOS and Linux. CMake finds the active Python by itself.
# To pick a specific one, pass it on the command line, e.g.:
#   cmake -B build -DPython_EXECUTABLE=$(which python3)
#   cmake -B build -DPython_EXECUTABLE="C:/Program Files/Python312/python.exe"
#
# macOS: build for Apple Silicon + Intel in one go with
#   cmake -B build -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "Minimum macOS version")
endif()

set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)

include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6
)
FetchContent_MakeAvailable(pybind11)

find_package(Threads REQUIRED)

pybind11_add_module(FopMath
    main.cpp
    functies.cpp
    src/parallel.cpp
    src/ndarray.cpp
    src/linalg.cpp
    src/gemm.cpp
    src/calculus.cpp
    src/algebra.cpp
)
target_link_libraries(FopMath PRIVATE Threads::Threads)
if(APPLE)
    target_link_libraries(FopMath PRIVATE "-framework Accelerate")
endif()

if(MSVC)
    target_compile_options(FopMath PRIVATE /O2 /fp:precise)
else()
    target_compile_options(FopMath PRIVATE -O3 -fno-math-errno)
endif()
