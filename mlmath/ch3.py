"""Chương 3 – Giải tích ma trận.

Cần cài đặt (xem chapters/ch3_matrix_calculus/spec.md):
    numerical_gradient (forward, central), numerical_jacobian, numerical_hessian, bảng đạo hàm giải tích (≥ 8 hàm), taylor_1, taylor_2

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# Quy ước: gradient f: R^n -> R có shape (n,) (vector cột); Hessian (n, n);
# Jacobian f: R^n -> R^m có shape (m, n); gradient theo ma trận X cùng shape với X.


def _as_vector(x: ArrayLike) -> np.ndarray:
    x = np.array(x, dtype=np.float64, copy=True)
    if x.ndim != 1:
        raise ValueError(f"x phải là mảng 1 chiều, nhận shape {x.shape}")
    return x


# ---------------------------------------------------------------- đạo hàm số
def numerical_gradient(f, x: ArrayLike, delta: float = 1e-5,
                       method: str = "central") -> np.ndarray:
    """Gradient số, shape (n,). central: O(δ²); forward: O(δ)."""
    if method not in ("central", "forward"):
        raise ValueError("method phải là 'central' hoặc 'forward'")
    x = _as_vector(x)
    grad = np.zeros_like(x)
    fx = float(f(x.copy())) if method == "forward" else 0.0
    for i in range(x.size):
        old = x[i]
        x[i] = old + delta
        f_plus = float(f(x.copy()))
        if method == "central":
            x[i] = old - delta
            f_minus = float(f(x.copy()))
            grad[i] = (f_plus - f_minus) / (2.0 * delta)
        else:
            grad[i] = (f_plus - fx) / delta
        x[i] = old
    return grad


def numerical_jacobian(f, x: ArrayLike, delta: float = 1e-5) -> np.ndarray:
    """Jacobian số shape (m, n); cột j = ∂f/∂x_j (sai phân trung tâm)."""
    x = _as_vector(x)
    cols = []
    for j in range(x.size):
        old = x[j]
        x[j] = old + delta
        fp = np.asarray(f(x.copy()), dtype=np.float64)
        x[j] = old - delta
        fm = np.asarray(f(x.copy()), dtype=np.float64)
        x[j] = old
        cols.append((fp - fm) / (2.0 * delta))
    return np.stack(cols, axis=1)


def numerical_hessian(f, x: ArrayLike, delta: float = 1e-4) -> np.ndarray:
    """Hessian số shape (n, n), đối xứng (sai phân trung tâm 4 điểm)."""
    x = _as_vector(x)
    n = x.size
    H = np.zeros((n, n))
    e = np.eye(n)
    val = lambda v: float(f(v.copy()))
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (
                val(x + delta * e[i] + delta * e[j])
                - val(x + delta * e[i] - delta * e[j])
                - val(x - delta * e[i] + delta * e[j])
                + val(x - delta * e[i] - delta * e[j])
            ) / (4.0 * delta**2)
    return H


def numerical_matrix_gradient(f, X: ArrayLike, delta: float = 1e-5) -> np.ndarray:
    """Gradient số của f(X), X shape (p, q); kết quả cùng shape với X."""
    X = np.array(X, dtype=np.float64, copy=True)
    g = numerical_gradient(lambda v: f(v.reshape(X.shape)), X.ravel(), delta)
    return g.reshape(X.shape)


# ------------------------------------------------------------ bảng đạo hàm
def grad_linear(a, x):            # f = aᵀx -> a
    return np.asarray(a, dtype=float).copy()

def jac_linear_map(A, x):         # f = Ax -> Jacobian = A
    return np.asarray(A, dtype=float).copy()

def grad_quadratic_form(A, x):    # f = xᵀAx -> (A + Aᵀ)x  (A bất kỳ)
    A = np.asarray(A, dtype=float)
    return (A + A.T) @ np.asarray(x, dtype=float)

def grad_least_squares(A, b, x):  # f = ‖Ax-b‖² -> 2Aᵀ(Ax-b)
    A = np.asarray(A, dtype=float)
    return 2.0 * A.T @ (A @ x - b)

def grad_trace_AX(A, X):          # f = tr(AX) -> Aᵀ
    return np.asarray(A, dtype=float).T.copy()

def grad_trace_XtAX(A, X):        # f = tr(XᵀAX) -> (A + Aᵀ)X
    A = np.asarray(A, dtype=float)
    return (A + A.T) @ np.asarray(X, dtype=float)

def grad_aXb(a, b, X):            # f = aᵀXb -> abᵀ
    return np.outer(a, b)

def grad_frobenius_sq(X):         # f = ‖X‖_F² -> 2X
    return 2.0 * np.asarray(X, dtype=float)

def grad_det(X):                  # f = det X -> det(X)·X^{-T}
    X = np.asarray(X, dtype=float)
    # có thể thay bằng inverse_gj / det của Ch1 sau khi merge
    return np.linalg.det(X) * np.linalg.inv(X).T

def grad_composite(A, B, C, X):   # f = ‖AXB - C‖_F² -> 2Aᵀ(AXB-C)Bᵀ
    A, B, C, X = (np.asarray(m, dtype=float) for m in (A, B, C, X))
    return 2.0 * A.T @ (A @ X @ B - C) @ B.T


# ------------------------------------------------------- hàm mất mát ML
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out

def loss_linreg(w, X, y, lam=0.0):          # ‖Xw-y‖² + λ‖w‖²
    r = X @ w - y
    return float(r @ r + lam * w @ w)

def grad_linreg(w, X, y, lam=0.0):
    return 2.0 * X.T @ (X @ w - y) + 2.0 * lam * w

def hess_linreg(w, X, y, lam=0.0):
    return 2.0 * X.T @ X + 2.0 * lam * np.eye(X.shape[1])

def loss_logistic(w, X, y):                 # trung bình entropy chéo, y ∈ {0,1}
    z = X @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z))

def grad_logistic(w, X, y):                 # (1/n) Xᵀ(σ(Xw) - y)
    return X.T @ (sigmoid(X @ w) - y) / X.shape[0]

def hess_logistic(w, X, y):                 # (1/n) Xᵀ diag(σ(1-σ)) X
    s = sigmoid(X @ w)
    return (X.T * (s * (1 - s))) @ X / X.shape[0]


# ------------------------------------------------------------------ Taylor
def taylor_1(f, grad, x0: ArrayLike, x: ArrayLike) -> float:
    """Taylor bậc 1 quanh x0: f(x0) + ∇f(x0)ᵀ(x - x0)."""
    x0, x = np.asarray(x0, float), np.asarray(x, float)
    return f(x0) + grad(x0) @ (x - x0)

def taylor_2(f, grad, hess, x0: ArrayLike, x: ArrayLike) -> float:
    """Taylor bậc 2 quanh x0: thêm ½ (x-x0)ᵀ H(x0) (x-x0)."""
    x0, x = np.asarray(x0, float), np.asarray(x, float)
    d = x - x0
    return f(x0) + grad(x0) @ d + 0.5 * d @ hess(x0) @ d

# Bí danh để test cũ vẫn chạy
taylor_order1 = taylor_1
taylor_order2 = taylor_2
