"""VD3 (slide Ch5-6, tr. 25): ước lượng ML cho μ và Λ của phân phối chuẩn k chiều: μ̂ = X̄, Λ̂ = (1/n)Σ(Xᵢ − X̄)(Xᵢ − X̄)ᵀ."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

rng = np.random.default_rng(3)
mu = np.array([1.0, -1.0, 2.0])
L = np.array([[1.0, 0, 0], [0.5, 1.2, 0], [-0.3, 0.4, 0.8]])
X = mu + rng.normal(size=(5000, 3)) @ L.T
m, C = ch6.mle_mvn(X)
print("μ̂ =", np.round(m, 4))
print("Λ̂ =\n", np.round(C, 4))
print("Λ thật = L Lᵀ =\n", np.round(L @ L.T, 4))
print("Λ̂ (MLE, chia n) = (n − 1)/n · S′²:", np.allclose(C, ch6.sample_mean_vector_and_cov(X)[1] * (len(X) - 1) / len(X)))
