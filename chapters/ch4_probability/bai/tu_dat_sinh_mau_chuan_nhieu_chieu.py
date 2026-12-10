"""Tự đặt (ứng dụng ML): sinh mẫu N(μ, Σ) bằng x = μ + L z với Σ = L Lᵀ (cholesky Ch2), rồi ước lượng lại."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

mu = np.array([1.0, -2.0, 0.5])
S = np.array([[2.0, 0.6, 0.3], [0.6, 1.0, -0.2], [0.3, -0.2, 0.5]])
rng = np.random.default_rng(42)
for n in (100, 1_000, 10_000, 100_000):
    X = ch4.sample_mvn(mu, S, n, rng)
    m, C = ch4.estimate_mvn(X)
    print(f"n = {n:>6}: max|μ̂ − μ| = {np.max(np.abs(m - mu)):.4f}, max|Σ̂ − Σ| = {np.max(np.abs(C - S)):.4f}")
