"""Test cho các bài ghép nhiều hàm Chương 1: tìm m, phương trình ma trận, hồi quy tuyến tính.

Đáp án lấy từ bảng đáp án đối chiếu trong các hồ sơ bai/tim_m_kha_nghich.md, bai/phuong_trinh_ma_tran.md,
bai/tu_dat_hoi_quy_tuyen_tinh.md (tính tay, SymPy / np.linalg làm oracle, tính chất).
"""
import numpy as np
import pytest
import sympy as sp

from chapters.ch1_linear_algebra.bai.phuong_trinh_ma_tran import residual, solve_X
from chapters.ch1_linear_algebra.bai.tim_m_kha_nghich import A_of, det_poly_coeffs, integer_roots
from chapters.ch1_linear_algebra.bai.tu_dat_hoi_quy_tuyen_tinh import W_TRUE, fit_normal_equation, make_data
from mlmath.ch1 import det_laplace, det_triangular, matrix_power


# ===================== Tìm m để A(m) khả nghịch =====================
def test_det_values_hand():
    assert [det_laplace(A_of(m)) for m in (0, 1, 2, 3)] == [2, 0, 4, 20]


def test_coefficients_match_sympy():
    m = sp.symbols("m")
    d = sp.Matrix([[m, 1, 1], [1, m, 1], [1, 1, m]]).det()
    assert sp.factor(d) == (m - 1) ** 2 * (m + 2)
    assert det_poly_coeffs(A_of, 3).tolist() == [int(sp.Poly(d, m).coeff_monomial(m ** k)) for k in range(4)]


def test_integer_roots_with_multiplicity():
    assert integer_roots(det_poly_coeffs(A_of, 3)) == [(-2, 1), (1, 2)]


def test_near_parameter_is_ill_conditioned_not_singular():
    assert float(det_triangular(A_of(1 + 1e-9))) == pytest.approx(3e-18, rel=1e-5)


# ===================== (X − A)·Aᵀ = B và Dᵏ =====================
def test_solve_X_hand_a():
    assert np.allclose(solve_X([[1, 2], [3, 5]], [[1, 0], [2, 1]]), [[-4, 5], [-5, 10]], atol=1e-12)


def test_solve_X_hand_b():
    X = solve_X([[1, 2, -1], [1, 2, 1], [2, 3, 0]], np.eye(3))
    assert np.allclose(X, [[-0.5, 3, -1.5], [-0.5, 3, 1.5], [4, 2, 0]], atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solve_X_matches_numpy_and_substitution(seed):
    rng = np.random.default_rng(seed)
    A, B = rng.normal(size=(4, 4)) + 4 * np.eye(4), rng.normal(size=(4, 4))
    X = solve_X(A, B)
    assert np.allclose(X, A + B @ np.linalg.inv(A.T), atol=1e-8)
    assert residual(X, A, B) < 1e-10


def test_solve_X_errors():
    with pytest.raises(ValueError):
        solve_X([[1, 2], [2, 4]], np.eye(2))             # A suy biến
    with pytest.raises(ValueError):
        solve_X(np.eye(2), np.ones((3, 2)))              # B phải cùng shape (n, n)


def test_diagonal_power():
    assert np.array_equal(matrix_power(np.diag([2, -1, 3]), 5), np.diag([32, -1, 243]))
    assert np.array_equal(matrix_power(np.diag([0, 4]), 3), np.diag([0, 64]))
    assert np.array_equal(matrix_power(np.diag([2, -1, 3]), 0), np.eye(3))


# ===================== Hồi quy tuyến tính bằng hệ phương trình chuẩn =====================
def test_regression_exact_without_noise():
    X, _, _ = make_data()
    assert np.allclose(fit_normal_equation(X, X @ W_TRUE), W_TRUE, atol=1e-10)


def test_regression_matches_lstsq_and_residual_orthogonal():
    X, y, _ = make_data()
    w = fit_normal_equation(X, y)
    assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-8)
    assert np.max(np.abs(X.T @ (y - X @ w))) < 1e-8 * np.max(np.abs(X.T @ y))
    assert np.max(np.abs(w - W_TRUE)) < 0.5             # kiểm tra thống kê lỏng: lệch do nhiễu


def test_regression_three_points_on_a_line():
    assert np.allclose(fit_normal_equation([[1, 0], [1, 1], [1, 2]], [1, 3, 5]), [1, 2], atol=1e-12)


def test_regression_fewer_samples_than_features():
    with pytest.raises(ValueError):
        fit_normal_equation([[1, 2, 3], [1, 5, 7]], [1, 2])
