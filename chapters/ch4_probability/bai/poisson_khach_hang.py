"""VD9 (slide Ch3-4, tr. 32) và VD15 (tr. 43): khách chọn 3 mức phí."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

lam = 30
pa = sum(ch4.poisson_pmf(k, lam) for k in range(28, 33))
print(f"VD9a: P(28 ≤ X ≤ 32), X ~ P(30) = {pa:.6f}")
print("VD9b: 25 khách, p = 0,2 chọn 200 ngàn → số có khả năng nhất", list(ch4.most_likely_successes(25, 0.2)))
pc = ch4.binomial_pmf(25, 30, 0.2)   # X3 = 25 và X1 + X2 = 5: gấp 5 lần
print(f"VD9c: P(X3 = 25, X1 + X2 = 5) = C(30,25)·0,2^25·0,8^5 = {pc:.4e}")
f = ch4.permutations
p15 = (f(3) / (f(0) * f(1) * f(2))) * 0.3 * 0.2**2 + (f(3) / (f(1) * f(0) * f(2))) * 0.5 * 0.2**2 + 0.2**3
print(f"VD15 (tỷ lệ 5:3:2): P(ít nhất 2 khách chọn 200 ngàn) = {p15:.4f}")
print(f"   đối chiếu nhị thức B(3; 0,2): {ch4.binomial_pmf(2, 3, 0.2) + ch4.binomial_pmf(3, 3, 0.2):.4f}")
