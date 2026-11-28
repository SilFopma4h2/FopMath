#pragma once

#include <cstdint>
#include <vector>

// Extra FopMath operations.
// Unlike the original functions in main.cpp (which print), these RETURN their
// result so you can use it in Python. Invalid input raises ValueError.

namespace fopmath {

constexpr double PI = 3.14159265358979323846;

// Number theory
std::int64_t gcd(std::int64_t a, std::int64_t b);
std::int64_t lcm(std::int64_t a, std::int64_t b);
std::vector<std::int64_t> prime_factors(std::int64_t n);
std::uint64_t fibonacci(int n);
std::uint64_t combinations(int n, int k);   // nCr
std::uint64_t permutations(int n, int k);   // nPr

// Powers, roots, logarithms
double power(double base, double exponent);
double nth_root(double x, int n);
double logarithm(double x, double base);

// Angles
double degrees_to_radians(double degrees);
double radians_to_degrees(double radians);

// Geometry
double hypotenuse(double a, double b);
double rectangle_area(double width, double height);
double sphere_volume(double radius);
double cylinder_volume(double radius, double height);
double cone_volume(double radius, double height);

// Percentages
double percentage(double part, double whole);
double percentage_change(double old_value, double new_value);

// Statistics on a list of numbers
double mean(const std::vector<double>& values);
double median(std::vector<double> values);
double variance(const std::vector<double>& values, bool sample);
double std_dev(const std::vector<double>& values, bool sample);

} // namespace fopmath
