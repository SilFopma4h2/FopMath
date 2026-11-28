#include "functies.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <string>
#include <cmath>
#include <cstdint>

namespace py = pybind11;

// Title: square_root
void square_root(double root){
    double real_root;
    real_root = std::sqrt(root);
    std::cout << "Square root: " << real_root << "\n";
}

// Title: is_prime
void is_prime(int prime){
    if (prime <= 1){
        std::cout << "No prime number\n";
        return;
    }
    for (long long i = 2; i * i <= prime; i++){
        if (prime % i == 0) {
            std::cout << "It is not a prime number\n";
            return;
        }
    }
    std::cout << "It is a prime number\n";
}

// Title: factorial
void factorial(int factorial){
    if (factorial < 0){
        std::cout << "No factorial for negative numbers\n";
        return;
    }
    if (factorial <= 20){
        // Exact up to 20! (fits in 64 bits).
        std::uint64_t result = 1;
        for (int i = 2; i <= factorial; i++){
            result *= static_cast<std::uint64_t>(i);
        }
        std::cout << result << "\n";
        return;
    }
    std::cout << std::tgamma(factorial + 1.0) << "\n";
}

// Title: circle_area
void circle_area(double radius){
    double ca;
    ca = fopmath::PI * radius * radius;
    std::cout << "Circle area: " << ca << "\n";
}

// Title: quadratic_formula
void quadratic_formula(double ax, double bx, double c){
    double d, x1, x2;
    if (ax == 0){
        std::cout << "No possible out come\n";
        return;
    }
    d = bx * bx - 4 * ax * c;
    if (d == 0){
        x1 = ( -bx + std::sqrt(d) ) / (2 * ax);
        x2 = ( -bx - std::sqrt(d) ) / (2 * ax);
        std::cout << "X1: " << x1 << "\n" << "X2: " << x2 << "\n";
    }

    else if (d > 0){
        x1 = ( -bx + std::sqrt(d) ) / (2 * ax);
        x2 = ( -bx - std::sqrt(d) ) / (2 * ax);
        std::cout << "X1: " << x1 << "\n" << "X2: " << x2 << "\n";
    }
    else if (d < 0){
        std::cout << "No possible out come\n";
    }
}

void circle_circumference(double radius){
    // Calculates circumference from radius and prints it.
    double cece = 2 * fopmath::PI * radius;
    std::cout << cece << "\n";
}

void triangle_area(double a, double b, double c){
    // Heron's formula for triangle area (prints result).
    if (a <= 0 || b <= 0 || c <= 0 || a + b <= c || a + c <= b || b + c <= a){
        std::cout << "Not a valid triangle\n";
        return;
    }
    double s = (a + b + c) / 2;
    double area = std::sqrt((s * (s - a) * (s - b) * (s - c)));
    std::cout << area << "\n";
}

void point_distance(double x1, double x2, double y1, double y2){
    // Euclidean distance between two points (x1,y1) and (x2,y2).
    double d = std::sqrt(std::pow(x2 - x1, 2) + std::pow(y2 - y1, 2));
    std::cout << d << "\n";
}

void standart_diviation(double p, int n){
    // Standard deviation (standard error) of a proportion p over n samples: sqrt(p(1-p)/n).
    if (n <= 0 || p < 0 || p > 1){
        std::cout << "p must be between 0 and 1 and n must be > 0\n";
        return;
    }
    double sigma  = std::sqrt((p * (1 - p)) / n);
    std::cout << sigma << "\n";
}


//aanmaak python functies en modules.
// Title: PYBIND11_MODULE
PYBIND11_MODULE(FopMath, m, py::mod_gil_not_used()) {
    m.doc() = "FopMath pybind11 module"; // optional module docstring

    m.def("quadratic_formula", &quadratic_formula, py::arg("ax"), py::arg("bx"), py::arg("c"));
    m.def("Square_root", &square_root, py::arg("root"));
    m.def("is_prime", &is_prime, py::arg("prime"));
    m.def("factorial", &factorial, py::arg("factorial"));
    m.def("circle_area", &circle_area, py::arg("radius"));
    m.def("circle_circumference", &circle_circumference, py::arg("radius"));
    m.def("triangle_area", &triangle_area, py::arg("a"), py::arg("b"), py::arg("c"));
    m.def("point_distance", &point_distance, py::arg("x1"), py::arg("x2"), py::arg("y1"), py::arg("y2"));
    m.def("standart_diviation", &standart_diviation, py::arg("p"), py::arg("n"));

    // ---- Extra operations (these RETURN a value instead of printing) ----
    using namespace fopmath;

    // Number theory
    m.def("gcd", &gcd, py::arg("a"), py::arg("b"), "Greatest common divisor");
    m.def("lcm", &lcm, py::arg("a"), py::arg("b"), "Least common multiple");
    m.def("prime_factors", &prime_factors, py::arg("n"), "Prime factorization, e.g. 12 -> [2, 2, 3]");
    m.def("fibonacci", &fibonacci, py::arg("n"), "n-th Fibonacci number (0 <= n <= 93)");
    m.def("combinations", &combinations, py::arg("n"), py::arg("k"), "nCr: ways to choose k from n");
    m.def("permutations", &permutations, py::arg("n"), py::arg("k"), "nPr: ordered ways to pick k from n");

    // Powers, roots, logarithms
    m.def("power", &power, py::arg("base"), py::arg("exponent"));
    m.def("nth_root", &nth_root, py::arg("x"), py::arg("n"), "n-th root (odd roots of negatives allowed)");
    m.def("logarithm", &logarithm, py::arg("x"), py::arg("base") = 10.0);

    // Angles
    m.def("degrees_to_radians", &degrees_to_radians, py::arg("degrees"));
    m.def("radians_to_degrees", &radians_to_degrees, py::arg("radians"));

    // Geometry
    m.def("hypotenuse", &hypotenuse, py::arg("a"), py::arg("b"));
    m.def("rectangle_area", &rectangle_area, py::arg("width"), py::arg("height"));
    m.def("sphere_volume", &sphere_volume, py::arg("radius"));
    m.def("cylinder_volume", &cylinder_volume, py::arg("radius"), py::arg("height"));
    m.def("cone_volume", &cone_volume, py::arg("radius"), py::arg("height"));

    // Percentages
    m.def("percentage", &percentage, py::arg("part"), py::arg("whole"));
    m.def("percentage_change", &percentage_change, py::arg("old_value"), py::arg("new_value"));

    // Statistics
    m.def("mean", &mean, py::arg("values"));
    m.def("median", &median, py::arg("values"));
    m.def("variance", &variance, py::arg("values"), py::arg("sample") = false);
    m.def("std_dev", &std_dev, py::arg("values"), py::arg("sample") = false);
}
