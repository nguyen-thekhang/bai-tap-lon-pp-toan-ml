import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Tự đặt (ứng dụng ML): L(w) = ‖Xw − y‖², gradient, Hessian và xác nhận Hessian xác định dương."""
X = np.array([[1, 0], [1, 1], [1, 2], [1, 3]], dtype=float)    # cột 1: hệ số chặn, cột 2: biến x
y = np.array([1.0, 3.0, 2.0, 5.0])
w_star = np.array([1.1, 1.1])                                  # tính tay: (XᵀX)w = Xᵀy → w = (1.1, 1.1)
L = lambda w: ch3.loss_linreg(w, X, y)
g = ch3.grad_linreg(w_star, X, y)
print("gradient giải tích tại w* =", g, "(mong đợi 0)")
print("gradient số tại w*       =", ch3.numerical_gradient(L, w_star).round(6))
H = ch3.hess_linreg(w_star, X, y)
print("Hessian giải tích 2XᵀX =\n", H, "\nHessian số:\n", ch3.numerical_hessian(L, w_star).round(4))
# Sylvester: mọi định thức con chính > 0.
# TODO: thay bằng sylvester_positive_definite của mlmath.ch2 (Anh Hoàng) sau khi xác nhận chữ ký hàm.
minors = [ch3._det(H[:k, :k]) for k in (1, 2)]
print("định thức con chính:", minors, "→ xác định dương:", all(m > 0 for m in minors))
print("L(w*) =", L(w_star), "; L(w*+(0.1, 0)) =", round(L(w_star + np.array([0.1, 0.0])), 4), "(lớn hơn: w* là cực tiểu)")
lam = 0.5
print("với λ=0.5, Hessian = 2XᵀX + λ·2I:\n", ch3.hess_linreg(w_star, X, y, lam))
