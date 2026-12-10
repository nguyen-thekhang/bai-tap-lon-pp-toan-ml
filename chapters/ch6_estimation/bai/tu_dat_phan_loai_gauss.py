"""Tự đặt (ứng dụng ML): bộ phân loại Gauss sinh, MLE μ_k, Λ_k theo từng lớp (VD3) + log P(y) + log N(x; μ_k, Λ_k)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

rng = np.random.default_rng(11)
A = rng.normal([0, 0], [1.0, 0.6], (300, 2)); B = rng.multivariate_normal([2.0, 1.5], [[0.6, 0.3], [0.3, 0.8]], 300)
X = np.vstack([A, B]); y = np.array([0] * 300 + [1] * 300)
idx = rng.permutation(600); tr, te = idx[:400], idx[400:]
clf = ch6.GaussianGenerativeClassifier().fit(X[tr], y[tr])
print("độ chính xác trên 200 mẫu test =", round(float(np.mean(clf.predict(X[te]) == y[te])), 3))
print("tổng xác suất mỗi hàng = 1:", bool(np.allclose(clf.predict_proba(X[te]).sum(axis=1), 1)))
for k in (0, 1):
    print(f"lớp {k}: μ̂ = {np.round(clf.mu_[k], 3)}")
