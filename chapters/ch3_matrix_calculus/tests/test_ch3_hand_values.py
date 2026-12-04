"""Giá trị TÍNH TAY (nguồn độc lập) cho bảng đạo hàm và hàm mất mát, kèm trường hợp biên."""
import numpy as np
import pytest
from mlmath import ch3

A2 = [[1.0, 2.0], [3.0, 4.0]]

def test_hand_linear():          assert np.allclose(ch3.grad_linear([1, 2], [5, 6]), [1, 2])
def test_hand_quadratic_form():  assert np.allclose(ch3.grad_quadratic_form(A2, [1, 1]), [7, 13])   # (A+Aᵀ)x
def test_hand_least_squares():   assert np.allclose(ch3.grad_least_squares(np.eye(2), [1, 1], [2, 3]), [2, 4])
def test_hand_trace_AX():        assert np.allclose(ch3.grad_trace_AX(A2, np.eye(2)), [[1, 3], [2, 4]])
def test_hand_trace_XtAX_I():    assert np.allclose(ch3.grad_trace_XtAX(np.eye(2), A2), 2 * np.array(A2))
def test_hand_aXb():             assert np.allclose(ch3.grad_aXb([1, 2], [3, 4], np.zeros((2, 2))), [[3, 4], [6, 8]])
def test_hand_frobenius():       assert np.allclose(ch3.grad_frobenius_sq(A2), 2 * np.array(A2))
def test_hand_det_cofactor():    assert np.allclose(ch3.grad_det(A2), [[4, -3], [-2, 1]])
def test_hand_composite():       assert np.allclose(ch3.grad_composite(np.eye(2), np.eye(2), np.zeros((2, 2)), A2), 2 * np.array(A2))
def test_hand_logistic_at_zero():
    assert np.isclose(ch3.loss_logistic([0.0], [[1.0]], [1.0]), np.log(2))
    assert np.allclose(ch3.grad_logistic([0.0], [[1.0]], [1.0]), [-0.5])
    assert np.allclose(ch3.hess_logistic([0.0], [[1.0]], [1.0]), [[0.25]])
def test_hand_linreg():
    assert np.allclose(ch3.grad_linreg([0.0], [[1.0]], [1.0]), [-2.0])
    assert np.allclose(ch3.hess_linreg([0.0], [[1.0], [2.0]], [0.0, 0.0]), [[10.0]])

def test_det_gradient_singular_matrix():
    """X suy biến: det(X)·X⁻ᵀ không tồn tại, nhưng ma trận phụ hợp vẫn đúng."""
    X = np.array([[1.0, 2.0], [2.0, 4.0]])                        # det = 0
    assert np.allclose(ch3.grad_det(X), [[4, -2], [-2, 1]])
    num = ch3.numerical_matrix_gradient(lambda M: M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0], X)
    assert np.allclose(ch3.grad_det(X), num, atol=1e-6)

def test_det_gradient_n1():      assert np.allclose(ch3.grad_det([[5.0]]), [[1.0]])

@pytest.mark.parametrize("call", [
    lambda: ch3.grad_linear([1, 2], [1, 2, 3]),
    lambda: ch3.grad_quadratic_form(np.ones((2, 3)), [1, 2]),
    lambda: ch3.grad_least_squares(np.eye(2), [1, 2, 3], [1, 2]),
    lambda: ch3.grad_det(np.ones((2, 3))),
    lambda: ch3.grad_composite(np.eye(2), np.eye(3), np.zeros((2, 2)), np.eye(2)),
    lambda: ch3.loss_logistic([1.0, 2.0], [[1.0]], [1.0]),
    lambda: ch3.taylor_1(lambda v: 0.0, lambda v: v, [1.0], [1.0, 2.0]),
])
def test_shape_errors_raise_valueerror(call):
    with pytest.raises(ValueError):
        call()
