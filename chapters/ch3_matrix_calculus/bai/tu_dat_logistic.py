import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Tự đặt (ứng dụng ML, thêm): loss logistic, gradient, Hessian trên dữ liệu 1 chiều + hệ số chặn."""
x1 = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
X = np.column_stack([np.ones_like(x1), x1])
y = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
w = np.array([0.1, 0.5])
L = lambda v: ch3.loss_logistic(v, X, y)
g, gn = ch3.grad_logistic(w, X, y), ch3.numerical_gradient(L, w)
H, Hn = ch3.hess_logistic(w, X, y), ch3.numerical_hessian(L, w)
print("loss =", round(L(w), 6))
print("gradient giải tích:", g.round(6), "| số:", gn.round(6), "| sai số tương đối: %.1e" % rel_err(g, gn))
print("Hessian giải tích:\n", H.round(6), "\nsai số tương đối vs số: %.1e" % rel_err(H, Hn))
minors = [ch3._det(H[:k, :k]) for k in (1, 2)]
print("định thức con chính:", [round(m, 6) for m in minors], "→ xác định dương:", all(m > 0 for m in minors))
print("ổn định số học: loss với điểm số 1000 =", ch3.loss_logistic([1.0], [[1000.0]], [1.0]))
