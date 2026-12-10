"""VD2 (slide Ch5-6, tr. 24): ước lượng ML cho μ, σ² của X ~ N(μ, σ²): μ̂ = X̄, σ̂² = S² (chia n)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

rng = np.random.default_rng(1)
x = rng.normal(5.0, 2.0, 200)
mu, var = ch6.mle_normal(x)
print(f"μ̂ = {mu:.6f} (X̄ = {x.sum() / x.size:.6f}),  σ̂² = {var:.6f} (S² chia n)")
best = ch6.loglik_normal(x, mu, var)
for dm, dv in [(0.1, 0), (-0.1, 0), (0, 0.2), (0, -0.2)]:
    print(f"  log L(μ̂{dm:+}, σ̂²{dv:+}) − log L(μ̂, σ̂²) = {ch6.loglik_normal(x, mu + dm, var + dv) - best:.6f}")
