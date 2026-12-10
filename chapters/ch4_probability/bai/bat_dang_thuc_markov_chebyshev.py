"""VD13, VD14 (slide Ch3-4, tr. 37): bất đẳng thức Markov và Chebyshev."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

print("VD13: P(X ≥ 600) ≤ 400/600 =", round(ch4.markov_bound(400, 600), 6))
print("VD14: P(|X − 100| ≥ 20) ≤ 64/400 =", ch4.chebyshev_bound(64, 20), "→ P(80 < X < 120) ≥", 1 - ch4.chebyshev_bound(64, 20))
rng = np.random.default_rng(0)
x = rng.poisson(400, 100_000)                # ví dụ phân phối cụ thể có trung bình 400
print("kiểm tra trên mẫu Poisson(400): tỷ lệ X ≥ 600 =", ch4.empirical_tail(x, 600), "(≤ 2/3)")
y = rng.normal(100, 8, 100_000)
print("kiểm tra trên mẫu N(100, 8²): tỷ lệ |X − 100| ≥ 20 =", round(ch4.empirical_deviation(y, 100, 20), 5), "(≤ 0,16)")
