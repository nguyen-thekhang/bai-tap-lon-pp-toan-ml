"""Bài tập (slide Ch5-6, tr. 26): ước lượng ML cho p của B(n, p), λ của Poisson, λ của phân phối mũ."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

rng = np.random.default_rng(5)
xb = rng.binomial(10, 0.3, 500); xp = rng.poisson(4.0, 500); xe = rng.exponential(1 / 2.5, 500)
print(f"B(10, p):  p̂ = Σxᵢ/(k·m) = {ch6.mle_binomial_p(xb, 10):.4f} (thật 0,3)")
print(f"Poisson:   λ̂ = X̄ = {ch6.mle_poisson(xp):.4f} (thật 4)")
print(f"Mũ:        λ̂ = 1/X̄ = {ch6.mle_exponential(xe):.4f} (thật 2,5)")
lp = ch6.mle_poisson(xp)
print("log L Poisson tại λ̂ ± 0,1 thấp hơn:", ch6.loglik_poisson(xp, lp + 0.1) < ch6.loglik_poisson(xp, lp) > ch6.loglik_poisson(xp, lp - 0.1))
