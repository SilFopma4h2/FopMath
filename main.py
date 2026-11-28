import FopMath

# Original functions (these print their result)
FopMath.Square_root(16)
FopMath.quadratic_formula(1, -5, 6)
FopMath.point_distance(2, 6, 1, 8)
FopMath.triangle_area(2, 3, 3)
FopMath.standart_diviation(0.61, 5000)

# New functions (these return their result)
print(FopMath.gcd(48, 18))
print(FopMath.prime_factors(360))
print(FopMath.combinations(52, 5))
print(FopMath.logarithm(8, 2))
print(FopMath.hypotenuse(3, 4))
print(FopMath.mean([2, 4, 4, 4, 5, 5, 7, 9]))
print(FopMath.std_dev([2, 4, 4, 4, 5, 5, 7, 9], sample=True))
