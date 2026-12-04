import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Đề mẫu 1: f = x1² − 2x1x2 + 2x2², gradient và Hessian; thêm Jacobian g=(x+z, y−z)."""
f = lambda v: v[0] ** 2 - 2 * v[0] * v[1] + 2 * v[1] ** 2
x = np.array([1.5, -0.5])
grad_hand = np.array([2 * x[0] - 2 * x[1], -2 * x[0] + 4 * x[1]])   # (4, −5)
H_hand = np.array([[2.0, -2.0], [-2.0, 4.0]])
g = ch3.numerical_gradient(f, x); H = ch3.numerical_hessian(f, x)
print("gradient số :", g.round(6), "| tính tay:", grad_hand, "| sai số tương đối: %.1e" % rel_err(g, grad_hand))
print("Hessian số  :\n", H.round(5), "\nsai số tương đối vs [[2,-2],[-2,4]]: %.1e" % rel_err(H, H_hand))
print("đối xứng:", bool(np.allclose(H, H.T)))
# Sylvester: định thức con chính của Hessian tính tay: 2 > 0 và 2·4 − (−2)² = 4 > 0 → xác định dương
print("định thức con chính (từ Hessian số): %.4f, %.4f" % (H[0, 0], ch3._det(H)))
J = ch3.numerical_jacobian(lambda v: np.array([v[0] + v[2], v[1] - v[2]]), [0.3, 0.5, -0.2])
print("Jacobian g=(x+z, y−z):\n", J.round(6))
