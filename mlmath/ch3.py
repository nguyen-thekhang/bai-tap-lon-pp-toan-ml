"""Chương 3 – Giải tích ma trận.

Cần cài đặt (xem chapters/ch3_matrix_calculus/spec.md):
    numerical_gradient (forward, central), numerical_jacobian, numerical_hessian, bảng đạo hàm giải tích (≥ 8 hàm), taylor_1, taylor_2

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.

Quy ước (thống nhất với Ch5, Ch6):
    gradient f: R^n -> R   shape (n,)   (vector cột)
    Hessian                shape (n, n) đối xứng
    Jacobian f: R^n -> R^m shape (m, n) hàng i = gradient của f_i
    gradient theo ma trận X (p, q) có cùng shape (p, q)
Chỉ dùng NumPy (không np.linalg.*, scipy, sympy, jax, torch).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

ScalarFn = Callable[[np.ndarray], float]
VectorFn = Callable[[np.ndarray], np.ndarray]


# ------------------------------------------------------------- tiện ích nội bộ
def _as_vector(x: ArrayLike, name: str = "x") -> np.ndarray:
    """Bản sao float64 shape (n,); ValueError nếu không phải mảng 1 chiều."""
    x = np.array(x, dtype=np.float64, copy=True)
    if x.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1 chiều, nhận shape {x.shape}")
    return x


def _as_matrix(X: ArrayLike, name: str = "X") -> np.ndarray:
    """Bản sao float64 shape (p, q); ValueError nếu không phải mảng 2 chiều."""
    X = np.array(X, dtype=np.float64, copy=True)
    if X.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2 chiều, nhận shape {X.shape}")
    return X


def _square(A: ArrayLike, name: str = "A") -> np.ndarray:
    A = _as_matrix(A, name)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} phải vuông, nhận shape {A.shape}")
    return A


def _det(M: np.ndarray, tol: float = 1e-14) -> float:
    """Định thức bằng khử Gauss chọn pivot lớn nhất (không dùng np.linalg).

    det = (±1) · tích các phần tử chéo sau khử; mỗi lần đổi hàng đổi dấu.
    Ma trận 0×0 có định thức 1. Độ phức tạp O(n³).
    """
    A = np.array(M, dtype=np.float64, copy=True)
    n = A.shape[0]
    det = 1.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[p, k]) < tol:
            return 0.0
        if p != k:
            A[[k, p]] = A[[p, k]]
            det = -det
        det *= A[k, k]
        A[k + 1:, k:] -= np.outer(A[k + 1:, k] / A[k, k], A[k, k:])
    return float(det)


# ---------------------------------------------------------------- đạo hàm số
def numerical_gradient(f: ScalarFn, x: ArrayLike, delta: float = 1e-5,
                       method: str = "central") -> np.ndarray:
    """Gradient số của f: R^n -> R.

    Công thức: central (f(x+δeᵢ) − f(x−δeᵢ))/(2δ), sai số O(δ²);
    forward (f(x+δeᵢ) − f(x))/δ, sai số O(δ).

    Parameters
    ----------
    f : callable nhận mảng shape (n,), trả số thực.
    x : ArrayLike shape (n,), điểm tính gradient.
    delta : bước sai phân (mặc định 1e-5).
    method : "central" hoặc "forward".

    Returns
    -------
    np.ndarray shape (n,), float64. Không sửa x.

    Raises
    ------
    ValueError nếu x không 1 chiều hoặc method không hợp lệ.

    Complexity: 2n (central) hoặc n+1 (forward) lần gọi f.

    Examples
    --------
    >>> numerical_gradient(lambda v: v @ v, [1.0, 2.0]).round(6)
    array([2., 4.])
    """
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
        x[i] = old  # khôi phục trước khi sang tọa độ kế tiếp
    return grad


def numerical_jacobian(f: VectorFn, x: ArrayLike, delta: float = 1e-5) -> np.ndarray:
    """Jacobian số của f: R^n -> R^m (sai phân trung tâm).

    Công thức: J[:, j] = (f(x+δeⱼ) − f(x−δeⱼ))/(2δ), sai số O(δ²).

    Parameters
    ----------
    f : callable nhận shape (n,), trả mảng shape (m,).
    x : ArrayLike shape (n,).
    delta : bước sai phân.

    Returns
    -------
    np.ndarray shape (m, n); hàng i là gradient của fᵢ.

    Raises
    ------
    ValueError nếu x không 1 chiều.

    Complexity: 2n lần gọi f.

    Examples
    --------
    >>> numerical_jacobian(lambda v: np.array([v[0] + v[1], v[0] - v[1]]), [1.0, 2.0]).round(6)
    array([[ 1.,  1.],
           [ 1., -1.]])
    """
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


def numerical_hessian(f: ScalarFn, x: ArrayLike, delta: float = 1e-4) -> np.ndarray:
    """Hessian số của f: R^n -> R (sai phân trung tâm 4 điểm).

    Công thức: Hᵢⱼ ≈ [f(++) − f(+−) − f(−+) + f(−−)]/(4δ²) với ± là x ± δeᵢ ± δeⱼ.
    δ mặc định 1e-4 (lớn hơn gradient) vì chia cho δ² khuếch đại sai số làm tròn.

    Parameters
    ----------
    f : callable nhận shape (n,), trả số thực.
    x : ArrayLike shape (n,).
    delta : bước sai phân.

    Returns
    -------
    np.ndarray shape (n, n), đối xứng.

    Raises
    ------
    ValueError nếu x không 1 chiều.

    Complexity: 2n(n+1) lần gọi f.

    Examples
    --------
    >>> numerical_hessian(lambda v: v[0]**2 + 3*v[1]**2, [1.0, 1.0]).round(3)
    array([[2., 0.],
           [0., 6.]])
    """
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


def numerical_matrix_gradient(f: Callable[[np.ndarray], float], X: ArrayLike,
                              delta: float = 1e-5) -> np.ndarray:
    """Gradient số của f(X) theo ma trận X (sai phân trung tâm).

    Công thức: duỗi X thành vector, dùng numerical_gradient, gấp lại shape của X.

    Parameters
    ----------
    f : callable nhận ma trận shape (p, q), trả số thực.
    X : ArrayLike shape (p, q).
    delta : bước sai phân.

    Returns
    -------
    np.ndarray shape (p, q).

    Raises
    ------
    ValueError nếu X không 2 chiều.

    Complexity: 2pq lần gọi f.

    Examples
    --------
    >>> numerical_matrix_gradient(lambda M: float((M * M).sum()), [[1.0, 2.0]]).round(6)
    array([[2., 4.]])
    """
    X = _as_matrix(X)
    g = numerical_gradient(lambda v: f(v.reshape(X.shape)), X.ravel(), delta)
    return g.reshape(X.shape)


# ------------------------------------------------------------ bảng đạo hàm
def grad_linear(a: ArrayLike, x: ArrayLike) -> np.ndarray:
    """∇ₓ(aᵀx) = a.

    Parameters: a shape (n,), x shape (n,). Returns: shape (n,).
    Raises: ValueError nếu a, x không cùng độ dài. Complexity: O(n).

    Examples
    --------
    >>> grad_linear([1.0, 2.0], [5.0, 6.0])
    array([1., 2.])
    """
    a, x = _as_vector(a, "a"), _as_vector(x)
    if a.shape != x.shape:
        raise ValueError("a và x phải cùng độ dài")
    return a


def jac_linear_map(A: ArrayLike, x: ArrayLike) -> np.ndarray:
    """Jacobian của x ↦ Ax là A.

    Parameters: A shape (m, n), x shape (n,). Returns: shape (m, n).
    Raises: ValueError nếu số cột của A khác độ dài x. Complexity: O(mn).

    Examples
    --------
    >>> jac_linear_map([[1.0, 2.0]], [0.0, 0.0])
    array([[1., 2.]])
    """
    A, x = _as_matrix(A, "A"), _as_vector(x)
    if A.shape[1] != x.size:
        raise ValueError("số cột của A phải bằng độ dài x")
    return A


def grad_quadratic_form(A: ArrayLike, x: ArrayLike) -> np.ndarray:
    """∇ₓ(xᵀAx) = (A + Aᵀ)x, đúng cho A bất kỳ (không cần đối xứng).

    Parameters: A shape (n, n), x shape (n,). Returns: shape (n,).
    Raises: ValueError nếu A không vuông hoặc không khớp x. Complexity: O(n²).

    Examples
    --------
    >>> grad_quadratic_form([[1.0, 2.0], [3.0, 4.0]], [1.0, 1.0])
    array([ 7., 13.])
    """
    A, x = _square(A), _as_vector(x)
    if A.shape[0] != x.size:
        raise ValueError("A và x không khớp kích thước")
    return (A + A.T) @ x


def grad_least_squares(A: ArrayLike, b: ArrayLike, x: ArrayLike) -> np.ndarray:
    """∇ₓ‖Ax − b‖² = 2Aᵀ(Ax − b).

    Parameters: A (m, n), b (m,), x (n,). Returns: shape (n,).
    Raises: ValueError nếu shape không khớp. Complexity: O(mn).

    Examples
    --------
    >>> grad_least_squares(np.eye(2), [1.0, 1.0], [2.0, 3.0])
    array([2., 4.])
    """
    A, b, x = _as_matrix(A, "A"), _as_vector(b, "b"), _as_vector(x)
    if A.shape[0] != b.size or A.shape[1] != x.size:
        raise ValueError("shape của A, b, x không khớp")
    return 2.0 * A.T @ (A @ x - b)


def grad_trace_AX(A: ArrayLike, X: ArrayLike) -> np.ndarray:
    """∇_X tr(AX) = Aᵀ.

    Parameters: A shape (p, q), X shape (q, p). Returns: shape (q, p).
    Raises: ValueError nếu A, X không nhân được thành ma trận vuông. Complexity: O(pq).

    Examples
    --------
    >>> grad_trace_AX([[1.0, 2.0], [3.0, 4.0]], np.eye(2))
    array([[1., 3.],
           [2., 4.]])
    """
    A, X = _as_matrix(A, "A"), _as_matrix(X)
    if A.shape != X.shape[::-1]:
        raise ValueError("cần A shape (p, q) và X shape (q, p)")
    return A.T


def grad_trace_XtAX(A: ArrayLike, X: ArrayLike) -> np.ndarray:
    """∇_X tr(XᵀAX) = (A + Aᵀ)X.

    Parameters: A shape (n, n), X shape (n, k). Returns: shape (n, k).
    Raises: ValueError nếu A không vuông hoặc không khớp X. Complexity: O(n²k).

    Examples
    --------
    >>> grad_trace_XtAX(np.eye(2), [[1.0, 2.0], [3.0, 4.0]])
    array([[2., 4.],
           [6., 8.]])
    """
    A, X = _square(A), _as_matrix(X)
    if A.shape[0] != X.shape[0]:
        raise ValueError("A và X không khớp kích thước")
    return (A + A.T) @ X


def grad_aXb(a: ArrayLike, b: ArrayLike, X: ArrayLike) -> np.ndarray:
    """∇_X (aᵀXb) = abᵀ.

    Parameters: a shape (p,), b shape (q,), X shape (p, q). Returns: shape (p, q).
    Raises: ValueError nếu shape không khớp. Complexity: O(pq).

    Examples
    --------
    >>> grad_aXb([1.0, 2.0], [3.0, 4.0], np.zeros((2, 2)))
    array([[3., 4.],
           [6., 8.]])
    """
    a, b, X = _as_vector(a, "a"), _as_vector(b, "b"), _as_matrix(X)
    if X.shape != (a.size, b.size):
        raise ValueError("cần X shape (len(a), len(b))")
    return np.outer(a, b)


def grad_frobenius_sq(X: ArrayLike) -> np.ndarray:
    """∇_X ‖X‖_F² = 2X.

    Parameters: X shape (p, q). Returns: shape (p, q).
    Raises: ValueError nếu X không 2 chiều. Complexity: O(pq).

    Examples
    --------
    >>> grad_frobenius_sq([[1.0, 2.0]])
    array([[2., 4.]])
    """
    return 2.0 * _as_matrix(X)


def grad_det(X: ArrayLike) -> np.ndarray:
    """∇_X det X = ma trận phụ hợp (cofactor): C_ij = (−1)^(i+j)·det(minor_ij).

    Bằng det(X)·X⁻ᵀ khi X khả nghịch, nhưng công thức cofactor cũng đúng khi X suy biến.
    Định thức con tính bằng khử Gauss tự cài (_det), không dùng np.linalg.
    (Có thể thay _det bằng hàm định thức của mlmath.ch1.)

    Parameters: X shape (n, n). Returns: shape (n, n).
    Raises: ValueError nếu X không vuông. Complexity: O(n⁵).

    Examples
    --------
    >>> grad_det([[1.0, 2.0], [3.0, 4.0]]).round(6)
    array([[ 4., -3.],
           [-2.,  1.]])
    """
    X = _square(X)
    n = X.shape[0]
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(X, i, axis=0), j, axis=1)
            C[i, j] = (-1) ** (i + j) * _det(minor)
    return C


def grad_composite(A: ArrayLike, B: ArrayLike, C: ArrayLike, X: ArrayLike) -> np.ndarray:
    """∇_X ‖AXB − C‖_F² = 2Aᵀ(AXB − C)Bᵀ.

    Parameters: A (m, p), X (p, q), B (q, r), C (m, r). Returns: shape (p, q).
    Raises: ValueError nếu shape không khớp. Complexity: O(mpq + mqr).

    Examples
    --------
    >>> grad_composite(np.eye(2), np.eye(2), np.zeros((2, 2)), [[1.0, 2.0], [3.0, 4.0]])
    array([[2., 4.],
           [6., 8.]])
    """
    A, B, C, X = (_as_matrix(m, n) for m, n in ((A, "A"), (B, "B"), (C, "C"), (X, "X")))
    if not (A.shape[1] == X.shape[0] and X.shape[1] == B.shape[0]
            and C.shape == (A.shape[0], B.shape[1])):
        raise ValueError("shape của A, X, B, C không khớp")
    return 2.0 * A.T @ (A @ X @ B - C) @ B.T


# ------------------------------------------------------- hàm mất mát ML
def sigmoid(z: ArrayLike) -> np.ndarray:
    """σ(z) = 1/(1+e^(−z)), tính ổn định (tách nhánh dấu của z).

    Parameters: z shape bất kỳ. Returns: cùng shape, giá trị trong (0, 1).
    Raises: không. Complexity: O(size).

    Examples
    --------
    >>> sigmoid([0.0, 1000.0, -1000.0])
    array([0.5, 1. , 0. ])
    """
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _check_xy(w, X, y):
    w, X, y = _as_vector(w, "w"), _as_matrix(X), _as_vector(y, "y")
    if X.shape != (y.size, w.size):
        raise ValueError("cần X shape (n, d), y shape (n,), w shape (d,)")
    return w, X, y


def loss_linreg(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> float:
    """L(w) = ‖Xw − y‖² + λ‖w‖².

    Parameters: w (d,), X (n, d), y (n,), lam ≥ 0. Returns: float.
    Raises: ValueError nếu shape không khớp. Complexity: O(nd).

    Examples
    --------
    >>> loss_linreg([1.0], [[1.0], [2.0]], [1.0, 2.0])
    0.0
    """
    w, X, y = _check_xy(w, X, y)
    r = X @ w - y
    return float(r @ r + lam * (w @ w))


def grad_linreg(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> np.ndarray:
    """∇L = 2Xᵀ(Xw − y) + 2λw.

    Parameters: w (d,), X (n, d), y (n,). Returns: shape (d,).
    Raises: ValueError nếu shape không khớp. Complexity: O(nd).

    Examples
    --------
    >>> grad_linreg([0.0], [[1.0]], [1.0])
    array([-2.])
    """
    w, X, y = _check_xy(w, X, y)
    return 2.0 * X.T @ (X @ w - y) + 2.0 * lam * w


def hess_linreg(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> np.ndarray:
    """∇²L = 2XᵀX + 2λI (không phụ thuộc w; xác định dương nếu X đủ hạng cột hoặc λ > 0).

    Parameters: w (d,), X (n, d), y (n,). Returns: shape (d, d).
    Raises: ValueError nếu shape không khớp. Complexity: O(nd²).

    Examples
    --------
    >>> hess_linreg([0.0], [[1.0], [2.0]], [0.0, 0.0])
    array([[10.]])
    """
    w, X, y = _check_xy(w, X, y)
    return 2.0 * X.T @ X + 2.0 * lam * np.eye(X.shape[1])


def loss_logistic(w: ArrayLike, X: ArrayLike, y: ArrayLike) -> float:
    """L(w) = (1/n) Σ [log(1+e^zᵢ) − yᵢzᵢ], z = Xw, y ∈ {0,1}; dùng logaddexp cho ổn định.

    Parameters: w (d,), X (n, d), y (n,). Returns: float.
    Raises: ValueError nếu shape không khớp. Complexity: O(nd).

    Examples
    --------
    >>> round(loss_logistic([0.0], [[1.0]], [1.0]), 6)
    0.693147
    """
    w, X, y = _check_xy(w, X, y)
    z = X @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def grad_logistic(w: ArrayLike, X: ArrayLike, y: ArrayLike) -> np.ndarray:
    """∇L = (1/n) Xᵀ(σ(Xw) − y).

    Parameters: w (d,), X (n, d), y (n,). Returns: shape (d,).
    Raises: ValueError nếu shape không khớp. Complexity: O(nd).

    Examples
    --------
    >>> grad_logistic([0.0], [[1.0]], [1.0])
    array([-0.5])
    """
    w, X, y = _check_xy(w, X, y)
    return X.T @ (sigmoid(X @ w) - y) / X.shape[0]


def hess_logistic(w: ArrayLike, X: ArrayLike, y: ArrayLike) -> np.ndarray:
    """∇²L = (1/n) Xᵀ diag(σ(1−σ)) X, với σ = σ(Xw).

    Parameters: w (d,), X (n, d), y (n,). Returns: shape (d, d), nửa xác định dương.
    Raises: ValueError nếu shape không khớp. Complexity: O(nd²).

    Examples
    --------
    >>> hess_logistic([0.0], [[1.0]], [1.0])
    array([[0.25]])
    """
    w, X, y = _check_xy(w, X, y)
    s = sigmoid(X @ w)
    return (X.T * (s * (1.0 - s))) @ X / X.shape[0]


# ------------------------------------------------------------------ Taylor
def taylor_1(f: ScalarFn, grad: Callable[[np.ndarray], np.ndarray],
             x0: ArrayLike, x: ArrayLike) -> float:
    """Taylor bậc 1: f(x) ≈ f(x₀) + ∇f(x₀)ᵀ(x − x₀); sai số O(‖x − x₀‖²).

    Parameters: f, grad callable; x0, x shape (n,). Returns: float.
    Raises: ValueError nếu x0, x không cùng độ dài. Complexity: 1 lần gọi f và grad.

    Examples
    --------
    >>> taylor_1(lambda v: v[0]**2, lambda v: np.array([2*v[0]]), [1.0], [1.5])
    2.0
    """
    x0, x = _as_vector(x0, "x0"), _as_vector(x)
    if x0.shape != x.shape:
        raise ValueError("x0 và x phải cùng độ dài")
    return float(f(x0) + grad(x0) @ (x - x0))


def taylor_2(f: ScalarFn, grad: Callable[[np.ndarray], np.ndarray],
             hess: Callable[[np.ndarray], np.ndarray],
             x0: ArrayLike, x: ArrayLike) -> float:
    """Taylor bậc 2: f(x) ≈ f(x₀) + ∇fᵀd + ½ dᵀH(x₀)d, d = x − x₀; sai số O(‖d‖³).

    Parameters: f, grad, hess callable; x0, x shape (n,). Returns: float.
    Raises: ValueError nếu x0, x không cùng độ dài. Complexity: 1 lần gọi f, grad, hess.

    Examples
    --------
    >>> taylor_2(lambda v: v[0]**2, lambda v: np.array([2*v[0]]), lambda v: np.array([[2.0]]), [1.0], [1.5])
    2.25
    """
    x0, x = _as_vector(x0, "x0"), _as_vector(x)
    if x0.shape != x.shape:
        raise ValueError("x0 và x phải cùng độ dài")
    d = x - x0
    return float(f(x0) + grad(x0) @ d + 0.5 * d @ hess(x0) @ d)
