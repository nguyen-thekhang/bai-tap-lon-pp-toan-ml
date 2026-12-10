"""Vd1 (slide Ch5-6, tr. 18): thu nhập X (triệu đ/tháng) theo khoảng, 365 hộ.
Tính thu nhập bình quân và độ lệch mẫu."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

edges = [4.8, 5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4]
freqs = [5, 20, 65, 105, 100, 50, 15, 5]
n, m, s2, s2c = ch6.stats_from_intervals(edges, freqs)
print(f"n = {n}, X̄ = {m:.6f}")
print(f"S² = {s2:.6f} → S = {np.sqrt(s2):.6f};  S′² = {s2c:.6f} → S′ = {np.sqrt(s2c):.6f}")
mids = (np.array(edges[:-1]) + np.array(edges[1:])) / 2
print("trung điểm:", np.round(mids, 2))
