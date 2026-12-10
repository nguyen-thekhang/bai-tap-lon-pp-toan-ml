"""VD11 (slide Ch3-4, tr. 34): X ~ N(18, 16). VD12 (tr. 35): tuổi thọ ~ mũ, trung bình 4 năm."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

mu, s = 18.0, 4.0
print(f"VD11a: P(12 ≤ X ≤ 18) = {ch4.normal_cdf(18, mu, s) - ch4.normal_cdf(12, mu, s):.4f}")
print(f"VD11b: P(X < 8)  = {ch4.normal_cdf(8, mu, s):.4f}")
print(f"VD11c: P(X > 30) = {1 - ch4.normal_cdf(30, mu, s):.5f}")
lam = 1 / 4
loi = 180 - 300 * ch4.exponential_cdf(1.0, lam)
print(f"VD12(1): bảo hành 1 năm, lãi bình quân = 180 − 300·(1 − e^(−1/4)) = {loi:.2f} ngàn đồng")
t = -4 * np.log(1 - 60 / 300)
print(f"VD12(2): lãi ≥ 120 ⇔ 300·(1 − e^(−t/4)) ≤ 60 ⇔ t ≤ −4·ln 0,8 = {t:.4f} năm ≈ {t * 12:.1f} tháng")
