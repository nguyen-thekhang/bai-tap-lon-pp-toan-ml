"""VD4 (slide Ch5-6, tr. 26): ước lượng ML cho tham số phân phối phân loại: λ̂ᵢ = Xᵢ/n."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

counts = np.array([12, 30, 18, 40])           # tung khối 4 mặt 100 lần (số liệu tự chọn)
lam = ch6.mle_categorical(counts)
print("λ̂ =", lam)
best = ch6.loglik_categorical(counts, lam)
for alt in ([0.25, 0.25, 0.25, 0.25], [0.1, 0.3, 0.2, 0.4], [0.13, 0.29, 0.18, 0.40]):
    print(f"  log L({alt}) − log L(λ̂) = {ch6.loglik_categorical(counts, alt) - best:.6f}")
