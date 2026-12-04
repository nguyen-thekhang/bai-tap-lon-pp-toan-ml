import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Tự đặt (cơ bản): f(X) = ‖AXB − C‖²_F với ma trận 3×3, ∇f = 2Aᵀ(AXB − C)Bᵀ."""
A = np.diag([1.0, 2.0, 3.0]); B = np.eye(3); C = np.zeros((3, 3)); X = np.ones((3, 3))
hand = np.array([[2, 2, 2], [8, 8, 8], [18, 18, 18]], dtype=float)   # 2·A·A·X = 2·diag(1,4,9)·1
an = ch3.grad_composite(A, B, C, X)
num = ch3.numerical_matrix_gradient(lambda M: np.sum((A @ M @ B - C) ** 2), X)
print("giải tích:\n", an, "\nsố:\n", num.round(5))
print("sai số tương đối: giải tích vs tay %.1e | số vs tay %.1e" % (rel_err(an, hand), rel_err(num, hand)))
rng = np.random.default_rng(7)
A2, B2, C2, X2 = (rng.normal(size=(3, 3)) for _ in range(4))
print("ngẫu nhiên (seed 7): sai số tương đối %.1e" % rel_err(ch3.grad_composite(A2, B2, C2, X2),
      ch3.numerical_matrix_gradient(lambda M: np.sum((A2 @ M @ B2 - C2) ** 2), X2)))
