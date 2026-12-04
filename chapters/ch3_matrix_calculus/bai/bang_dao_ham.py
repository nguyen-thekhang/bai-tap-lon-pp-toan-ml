import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Bảng đạo hàm 10 hàm (gồm đề mẫu 4: ‖Ax−b‖², ‖X‖_F²) so với đạo hàm số."""
rng = np.random.default_rng(1)
n = 4
A = rng.normal(size=(n, n))            # cố ý không đối xứng
B, C, X = (rng.normal(size=(n, n)) for _ in range(3))
a, b, x = (rng.normal(size=n) for _ in range(3))
ng, nmg, nj = ch3.numerical_gradient, ch3.numerical_matrix_gradient, ch3.numerical_jacobian
rows = [
    ("aᵀx", ch3.grad_linear(a, x), ng(lambda v: a @ v, x)),
    ("Ax (Jacobian)", ch3.jac_linear_map(A, x), nj(lambda v: A @ v, x)),
    ("xᵀAx", ch3.grad_quadratic_form(A, x), ng(lambda v: v @ A @ v, x)),
    ("‖Ax−b‖²", ch3.grad_least_squares(A, b, x), ng(lambda v: np.sum((A @ v - b) ** 2), x)),
    ("tr(AX)", ch3.grad_trace_AX(A, X), nmg(lambda M: np.trace(A @ M), X)),
    ("tr(XᵀAX)", ch3.grad_trace_XtAX(A, X), nmg(lambda M: np.trace(M.T @ A @ M), X)),
    ("aᵀXb", ch3.grad_aXb(a, b, X), nmg(lambda M: a @ M @ b, X)),
    ("‖X‖_F²", ch3.grad_frobenius_sq(X), nmg(lambda M: np.sum(M * M), X)),
    ("det X", ch3.grad_det(X), nmg(lambda M: ch3._det(M), X)),
    ("‖AXB−C‖²_F", ch3.grad_composite(A, B, C, X), nmg(lambda M: np.sum((A @ M @ B - C) ** 2), X)),
]
print(f"{'hàm':<14}sai số tương đối (giải tích vs số)")
for name, an, num in rows:
    print(f"{name:<14}{rel_err(an, num):.2e}")
# Đáp án sai hay gặp: 2Ax cho xᵀAx khi A không đối xứng
print("sai số nếu dùng '2Ax' cho xᵀAx: %.2e (phải lớn)" % rel_err(2 * A @ x, ng(lambda v: v @ A @ v, x)))
