"""Smoke tests for FopMath. Run with: python tests/test_fopmath.py"""
import math

import FopMath as fm


def close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def raises_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


# Number theory
assert fm.gcd(48, 18) == 6
assert fm.gcd(-48, 18) == 6
assert fm.lcm(4, 6) == 12
assert fm.lcm(0, 5) == 0
assert fm.prime_factors(360) == [2, 2, 2, 3, 3, 5]
assert fm.prime_factors(97) == [97]
assert fm.fibonacci(0) == 0
assert fm.fibonacci(10) == 55
assert fm.fibonacci(93) == 12200160415121876738
assert fm.combinations(5, 2) == 10
assert fm.combinations(52, 5) == 2598960
assert fm.combinations(66, 33) == math.comb(66, 33)
assert fm.combinations(3, 5) == 0
assert fm.permutations(5, 2) == 20
assert raises_value_error(fm.fibonacci, 94)
assert raises_value_error(fm.prime_factors, 1)
assert raises_value_error(fm.combinations, 100, 50)  # does not fit in 64 bits

# Powers, roots, logs
assert close(fm.power(2, 10), 1024)
assert close(fm.nth_root(27, 3), 3)
assert close(fm.nth_root(-8, 3), -2)
assert raises_value_error(fm.nth_root, -16, 2)
assert close(fm.logarithm(1000), 3)
assert close(fm.logarithm(8, 2), 3)
assert raises_value_error(fm.logarithm, 0, 10)

# Angles
assert close(fm.degrees_to_radians(180), math.pi)
assert close(fm.radians_to_degrees(math.pi / 2), 90)

# Geometry
assert close(fm.hypotenuse(3, 4), 5)
assert close(fm.rectangle_area(3, 4), 12)
assert close(fm.sphere_volume(1), 4 / 3 * math.pi)
assert close(fm.cylinder_volume(2, 3), math.pi * 12)
assert close(fm.cone_volume(2, 3), math.pi * 4)

# Percentages
assert close(fm.percentage(25, 200), 12.5)
assert close(fm.percentage_change(50, 75), 50)
assert close(fm.percentage_change(-50, -25), 50)

# Statistics
data = [2, 4, 4, 4, 5, 5, 7, 9]
assert close(fm.mean(data), 5)
assert close(fm.median(data), 4.5)
assert close(fm.median([3, 1, 2]), 2)
assert close(fm.variance(data), 4)
assert close(fm.std_dev(data), 2)
assert close(fm.std_dev(data, sample=True), math.sqrt(32 / 7))
assert raises_value_error(fm.mean, [])

# Original printing functions must still run without crashing
fm.Square_root(16)
fm.is_prime(97)
fm.factorial(10)
fm.factorial(-1)
fm.circle_area(1)
fm.circle_circumference(1)
fm.triangle_area(3, 4, 5)
fm.triangle_area(1, 1, 5)
fm.point_distance(2, 6, 1, 8)
fm.quadratic_formula(1, -5, 6)
fm.standart_diviation(0.61, 5000)

print("All FopMath tests passed")
