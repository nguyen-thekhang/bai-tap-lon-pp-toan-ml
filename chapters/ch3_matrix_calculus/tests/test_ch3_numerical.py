import numpy as np
import pytest

from mlmath.ch3 import (numerical_gradient, numerical_hessian,
                        numerical_jacobian)

def rel_err(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)

rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4))          # cố ý KHÔNG đối xứng (rủi ro R1)
b = rng.normal(size=4)
a = rng.normal(size=4)
x0 = rng.normal(size=4)

def test_linear():
    assert rel_err(numerical_gradient(lambda x: a @ x, x0), a) < 1e-6

def test_quadratic_nonsymmetric():
    g = numerical_gradient(lambda x: x @ A @ x, x0)
    assert rel_err(g, (A + A.T) @ x0) < 1e-6
    assert rel_err(g, 2 * A @ x0) > 1e-3      # chặn đáp án sai "2Ax"

def test_least_squares():
    g = numerical_gradient(lambda x: np.sum((A @ x - b) ** 2), x0)
    assert rel_err(g, 2 * A.T @ (A @ x0 - b)) < 1e-6

def test_sin_central_better_than_forward():
    x = np.array([0.3, -1.2, 2.0])
    f = lambda v: np.sum(np.sin(v))
    e_c = rel_err(numerical_gradient(f, x, 1e-5, "central"), np.cos(x))
    e_f = rel_err(numerical_gradient(f, x, 1e-5, "forward"), np.cos(x))
    assert e_c < 1e-9 and e_f > 10 * e_c

def test_does_not_mutate_input():
    x = np.array([1.0, 2.0]); c = x.copy()
    numerical_gradient(lambda v: v @ v, x)
    assert np.array_equal(x, c)

def test_edge_n1_zero_and_int_return():
    assert np.allclose(numerical_gradient(lambda v: v[0] ** 2, np.array([0.0])), 0, atol=1e-8)
    assert np.allclose(numerical_gradient(lambda v: int(v[0] * 0) + v[0], np.array([2.0])), 1.0)

def test_bad_shape_and_method():
    with pytest.raises(ValueError):
        numerical_gradient(lambda v: 0.0, np.ones((2, 2)))
    with pytest.raises(ValueError):
        numerical_gradient(lambda v: 0.0, np.ones(2), method="abc")

def test_hessian_lecture_example():
    f = lambda v: v[0] ** 2 - 2 * v[0] * v[1] + 2 * v[1] ** 2
    H = numerical_hessian(f, np.array([0.7, -0.4]))
    assert np.allclose(H, [[2, -2], [-2, 4]], atol=1e-5)
    assert np.allclose(H, H.T)

def test_jacobian_known():
    g = lambda v: np.array([v[0] + v[2], v[1] - v[2]])
    J = numerical_jacobian(g, np.array([0.3, 0.5, -0.2]))
    assert J.shape == (2, 3)
    assert np.allclose(J, [[1, 0, 1], [0, 1, -1]], atol=1e-8)
    
    # --- Bổ sung theo phản biện Issue #22 ---
def test_forward_value():
    g = numerical_gradient(lambda v: v @ v, np.array([1.0, 2.0]), delta=1e-5, method="forward")
    assert np.allclose(g, np.array([2.0, 4.0]), atol=1e-4)

def test_hessian_edge_cases():
    # Trường hợp n = 1
    H_1d = numerical_hessian(lambda v: v[0] ** 3, np.array([2.0]))
    assert H_1d.shape == (1, 1)
    assert np.allclose(H_1d, [[12.0]], atol=1e-4)

    # Trường hợp hàm tuyến tính (H = 0)
    H_lin = numerical_hessian(lambda v: 3.0 * v[0] - 2.0 * v[1], np.array([1.5, -0.7]))
    assert H_lin.shape == (2, 2)
    assert np.allclose(H_lin, np.zeros((2, 2)), atol=1e-5)

    # ValueError khi x không phải mảng 1 chiều
    with pytest.raises(ValueError):
        numerical_hessian(lambda v: 0.0, np.ones((2, 2)))
    with pytest.raises(ValueError):
        numerical_hessian(lambda v: 0.0, np.array(1.0))

def test_jacobian_edge_cases():
    # Trường hợp m = 1 (đầu ra 1 phần tử, n = 3)
    J_m1 = numerical_jacobian(lambda v: np.array([v[0] ** 2 + 2.0 * v[1] - v[2]]), np.array([1.0, 2.0, 3.0]))
    assert J_m1.shape == (1, 3)
    assert np.allclose(J_m1, [[2.0, 2.0, -1.0]], atol=1e-6)

    # Trường hợp n = 1 (đầu vào 1 biến, m = 2)
    J_n1 = numerical_jacobian(lambda v: np.array([v[0] ** 2, 3.0 * v[0]]), np.array([2.0]))
    assert J_n1.shape == (2, 1)
    assert np.allclose(J_n1, [[4.0], [3.0]], atol=1e-6)

    # ValueError khi x không phải mảng 1 chiều
    with pytest.raises(ValueError):
        numerical_jacobian(lambda v: np.array([0.0]), np.ones((2, 2)))
    with pytest.raises(ValueError):
        numerical_jacobian(lambda v: np.array([0.0]), np.array(1.0))


