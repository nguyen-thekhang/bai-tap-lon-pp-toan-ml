"""VD7 (slide Ch3-4, tr. 29): tỷ lệ đạt chuẩn 60%, P(ít nhất 4 trong 5 sản phẩm đạt).
VD8 (tr. 31): lô 10 sản phẩm (7 loại A giá 100, 3 loại B giá 80), lấy 4; X = tổng giá trị."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

p7 = ch4.binomial_pmf(4, 5, 0.6) + ch4.binomial_pmf(5, 5, 0.6)
print(f"VD7: P(X ≥ 4) = {p7:.5f}  | 1 − F(3) = {1 - ch4.binomial_cdf(3, 5, 0.6):.5f}")
print("VD8: bảng phân phối của X = 100k + 80(4 − k), k = số sản phẩm loại A")
tot = 0.0
for k in range(1, 5):
    pk = ch4.hypergeometric_pmf(k, 10, 7, 4)
    tot += pk
    print(f"  X = {100 * k + 80 * (4 - k)}  P = {pk:.6f}  ({ch4.combinations(7, k) * ch4.combinations(3, 4 - k)}/210)")
print("  tổng xác suất =", round(tot, 12))
p370 = sum(ch4.hypergeometric_pmf(k, 10, 7, 4) for k in range(1, 5) if 100 * k + 80 * (4 - k) >= 370)
print(f"  P(X ≥ 370) = {p370:.6f}")
