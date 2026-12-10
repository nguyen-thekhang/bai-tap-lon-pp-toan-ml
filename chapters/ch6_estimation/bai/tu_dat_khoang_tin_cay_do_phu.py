"""Tự đặt (cơ bản): khoảng tin cậy theo công thức slide Ch5-6 tr. 20–21 trên mẫu 10 giá trị, rồi mô phỏng
10 000 lần để kiểm tra độ phủ thực tế so với độ tin cậy 95%."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

x = np.array([4.2, 5.1, 3.9, 6.0, 5.5, 4.8, 5.2, 4.4, 5.9, 5.0])
print("X̄ =", round(ch6.sample_mean(x), 4), " S′ =", round(ch6.sample_std(x), 4))
print("KTC μ (biết σ = 0,6):", np.round(ch6.ci_mean_known_sigma(x, 0.6, 0.95), 4))
print("KTC μ (chưa biết σ, t₉):", np.round(ch6.ci_mean_unknown_sigma(x, 0.95), 4), " t₀,₉₇₅(9) =", round(ch6.t_ppf(0.975, 9), 4))
print("KTC σ²:", np.round(ch6.ci_variance(x, 0.95), 4), " χ²₀,₉₇₅(9) =", round(ch6.chi2_ppf(0.975, 9), 4))
print("KTC tỷ lệ (40/100):", np.round(ch6.ci_proportion(40, 100, 0.95), 4))
for kind, th in [("mean_known", 0.0), ("mean_unknown", 0.0), ("variance", 1.0), ("proportion", 0.1)]:
    print(f"độ phủ {kind:>12} (n = 20, 10 000 lần): {ch6.coverage_simulation(kind, th, 0.95, n=20, trials=10_000, seed=0):.4f}")
