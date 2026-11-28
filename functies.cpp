#include "functies.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fopmath {

namespace {

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::invalid_argument(message);
    }
}

void require_not_empty(const std::vector<double>& values) {
    require(!values.empty(), "values must not be empty");
}

} // namespace

// ---------- Number theory ----------

std::int64_t gcd(std::int64_t a, std::int64_t b) {
    require(a != std::numeric_limits<std::int64_t>::min() &&
            b != std::numeric_limits<std::int64_t>::min(),
            "value out of range");
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) {
        std::int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

std::int64_t lcm(std::int64_t a, std::int64_t b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    std::int64_t g = gcd(a, b);
    std::int64_t x = (a < 0 ? -a : a) / g;
    std::int64_t y = b < 0 ? -b : b;
    require(x <= std::numeric_limits<std::int64_t>::max() / y, "result too large");
    return x * y;
}

std::vector<std::int64_t> prime_factors(std::int64_t n) {
    require(n >= 2, "n must be >= 2");
    std::vector<std::int64_t> factors;
    while (n % 2 == 0) {
        factors.push_back(2);
        n /= 2;
    }
    for (std::int64_t i = 3; i <= n / i; i += 2) {
        while (n % i == 0) {
            factors.push_back(i);
            n /= i;
        }
    }
    if (n > 1) {
        factors.push_back(n);
    }
    return factors;
}

std::uint64_t fibonacci(int n) {
    // F(93) is the largest Fibonacci number that fits in 64 bits.
    require(n >= 0 && n <= 93, "n must be between 0 and 93");
    std::uint64_t a = 0, b = 1;
    for (int i = 0; i < n; ++i) {
        std::uint64_t t = a + b;
        a = b;
        b = t;
    }
    return a;
}

std::uint64_t combinations(int n, int k) {
    require(n >= 0 && k >= 0, "n and k must be >= 0");
    if (k > n) {
        return 0;
    }
    k = std::min(k, n - k);
    std::uint64_t result = 1;
    for (int i = 1; i <= k; ++i) {
        // result * (n - k + i) / i stays exact; divide by gcd first to delay overflow.
        std::uint64_t num = static_cast<std::uint64_t>(n - k + i);
        std::uint64_t den = static_cast<std::uint64_t>(i);
        std::uint64_t g = static_cast<std::uint64_t>(gcd(static_cast<std::int64_t>(result),
                                                         static_cast<std::int64_t>(den)));
        result /= g;
        den /= g;
        num /= den; // den now divides num
        require(result <= std::numeric_limits<std::uint64_t>::max() / num, "result too large");
        result *= num;
    }
    return result;
}

std::uint64_t permutations(int n, int k) {
    require(n >= 0 && k >= 0, "n and k must be >= 0");
    if (k > n) {
        return 0;
    }
    std::uint64_t result = 1;
    for (int i = 0; i < k; ++i) {
        std::uint64_t f = static_cast<std::uint64_t>(n - i);
        require(result <= std::numeric_limits<std::uint64_t>::max() / f, "result too large");
        result *= f;
    }
    return result;
}

// ---------- Powers, roots, logarithms ----------

double power(double base, double exponent) {
    return std::pow(base, exponent);
}

double nth_root(double x, int n) {
    require(n != 0, "n must not be 0");
    if (x < 0) {
        require(n % 2 != 0, "even root of a negative number");
        return -std::pow(-x, 1.0 / n);
    }
    return std::pow(x, 1.0 / n);
}

double logarithm(double x, double base) {
    require(x > 0, "x must be > 0");
    require(base > 0 && base != 1, "base must be > 0 and not 1");
    return std::log(x) / std::log(base);
}

// ---------- Angles ----------

double degrees_to_radians(double degrees) {
    return degrees * PI / 180.0;
}

double radians_to_degrees(double radians) {
    return radians * 180.0 / PI;
}

// ---------- Geometry ----------

double hypotenuse(double a, double b) {
    require(a >= 0 && b >= 0, "sides must be >= 0");
    return std::hypot(a, b);
}

double rectangle_area(double width, double height) {
    require(width >= 0 && height >= 0, "width and height must be >= 0");
    return width * height;
}

double sphere_volume(double radius) {
    require(radius >= 0, "radius must be >= 0");
    return 4.0 / 3.0 * PI * radius * radius * radius;
}

double cylinder_volume(double radius, double height) {
    require(radius >= 0 && height >= 0, "radius and height must be >= 0");
    return PI * radius * radius * height;
}

double cone_volume(double radius, double height) {
    return cylinder_volume(radius, height) / 3.0;
}

// ---------- Percentages ----------

double percentage(double part, double whole) {
    require(whole != 0, "whole must not be 0");
    return part / whole * 100.0;
}

double percentage_change(double old_value, double new_value) {
    require(old_value != 0, "old_value must not be 0");
    return (new_value - old_value) / std::fabs(old_value) * 100.0;
}

// ---------- Statistics ----------

double mean(const std::vector<double>& values) {
    require_not_empty(values);
    double sum = 0.0;
    for (double v : values) {
        sum += v;
    }
    return sum / static_cast<double>(values.size());
}

double median(std::vector<double> values) {
    require_not_empty(values);
    std::sort(values.begin(), values.end());
    std::size_t mid = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (values[mid - 1] + values[mid]) / 2.0;
    }
    return values[mid];
}

double variance(const std::vector<double>& values, bool sample) {
    require_not_empty(values);
    require(!sample || values.size() >= 2, "sample variance needs at least 2 values");
    double m = mean(values);
    double sum_sq = 0.0;
    for (double v : values) {
        sum_sq += (v - m) * (v - m);
    }
    double n = static_cast<double>(values.size());
    return sum_sq / (sample ? n - 1.0 : n);
}

double std_dev(const std::vector<double>& values, bool sample) {
    return std::sqrt(variance(values, sample));
}

} // namespace fopmath
