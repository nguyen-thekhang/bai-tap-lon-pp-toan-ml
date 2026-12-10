"""VD3 (slide Ch3-4, tr. 22): 10 câu, mỗi câu 5 phương án, đúng +10, sai −2; chọn ngẫu nhiên.
Điểm có nhiều khả năng nhất là bao nhiêu?"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

n, p = 10, 0.2
ks = ch4.most_likely_successes(n, p)
print("(n+1)p =", (n + 1) * p, "→ số câu đúng có khả năng nhất k* =", list(ks))
for k in range(0, 5):
    print(f"P(X={k}) = {ch4.binomial_pmf(k, n, p):.6f}")
print("điểm có nhiều khả năng nhất =", [10 * k - 2 * (n - k) for k in ks])
