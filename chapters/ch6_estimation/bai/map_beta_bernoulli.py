"""VD5 (slide Ch5-6, tr. 28): MAP cho θ = P(X = 1) của Bernoulli với tiên nghiệm Beta(α, β):
θ̂ = (m + α − 1)/(n + α + β − 2); α = β = 1 trùng MLE m/n."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

for m, n, a, b in [(7, 10, 2, 2), (7, 10, 1, 1), (0, 3, 2, 2), (3, 3, 2, 2), (70, 100, 2, 2)]:
    print(f"m = {m:>2}, n = {n:>3}, Beta({a},{b}): MAP = {ch6.map_bernoulli(m, n, a, b):.4f},  MLE = {ch6.mle_bernoulli(m, n):.4f}")
