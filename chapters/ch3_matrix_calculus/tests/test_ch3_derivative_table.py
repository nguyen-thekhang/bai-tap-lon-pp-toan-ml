"""Bảng đạo hàm: công thức giải tích (viết tay) so với đạo hàm số."""
import numpy as np
from mlmath import ch3

rng = np.random.default_rng(1)
n = 4
A = rng.normal(size=(n, n))          # không đối xứng
B = rng.normal(size=(n, n)); C = rng.normal(size=(n, n))
X = rng.normal(size=(n, n))
a, b, x = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)

def close(g_analytic, g_numeric, tol=1e-6):
    err = np.linalg.norm(g_analytic - g_numeric) / np.linalg.norm(g_numeric)
    assert err < tol, err

def test_1_linear():           close(ch3.grad_linear(a, x), ch3.numerical_gradient(lambda v: a @ v, x))
def test_2_Ax_jacobian():      close(ch3.jac_linear_map(A, x), ch3.numerical_jacobian(lambda v: A @ v, x))
def test_3_quadratic_form():   close(ch3.grad_quadratic_form(A, x), ch3.numerical_gradient(lambda v: v @ A @ v, x))
def test_4_least_squares():    close(ch3.grad_least_squares(A, b, x), ch3.numerical_gradient(lambda v: np.sum((A @ v - b) ** 2), x))
def test_5_trace_AX():         close(ch3.grad_trace_AX(A, X), ch3.numerical_matrix_gradient(lambda M: np.trace(A @ M), X))
def test_6_trace_XtAX():       close(ch3.grad_trace_XtAX(A, X), ch3.numerical_matrix_gradient(lambda M: np.trace(M.T @ A @ M), X))
def test_7_aXb():              close(ch3.grad_aXb(a, b, X), ch3.numerical_matrix_gradient(lambda M: a @ M @ b, X))
def test_8_frobenius_sq():     close(ch3.grad_frobenius_sq(X), ch3.numerical_matrix_gradient(lambda M: np.sum(M * M), X))
def test_9_det():              close(ch3.grad_det(X), ch3.numerical_matrix_gradient(lambda M: np.linalg.det(M), X), tol=1e-5)
def test_10_composite():       close(ch3.grad_composite(A, B, C, X), ch3.numerical_matrix_gradient(lambda M: np.sum((A @ M @ B - C) ** 2), X))

def test_known_wrong_answers_are_rejected():
    """Các đáp án sai hay gặp phải bị test bắt."""
    g = ch3.numerical_matrix_gradient(lambda M: np.trace(M.T @ A @ M), X)
    assert np.linalg.norm(2 * A @ X - g) / np.linalg.norm(g) > 1e-3      # thiếu Aᵀ
    g = ch3.numerical_matrix_gradient(lambda M: np.linalg.det(M), X)
    assert np.linalg.norm(np.linalg.det(X) * np.linalg.inv(X) - g) / np.linalg.norm(g) > 1e-3  # quên chuyển vị

