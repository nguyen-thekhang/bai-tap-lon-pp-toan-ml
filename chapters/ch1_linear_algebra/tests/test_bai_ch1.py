"""Test cho các bài ghép nhiều hàm Chương 1: tìm m, phương trình ma trận, hồi quy tuyến tính.

Đáp án lấy từ bảng đáp án đối chiếu trong các hồ sơ bai/tim_m_kha_nghich.md, bai/phuong_trinh_ma_tran.md,
bai/tu_dat_hoi_quy_tuyen_tinh.md (tính tay, SymPy / np.linalg làm oracle, tính chất). Số liệu tìm m và phương trình
ma trận theo slide Chương 1, tr. 12 (thay ở GATE 1, [Ch1-09]).
"""
import numpy as np
import pytest
import sympy as sp

from chapters.ch1_linear_algebra.bai.phuong_trinh_ma_tran import A_SLIDE, B_SLIDE, residual, solve_X
from chapters.ch1_linear_algebra.bai.tim_m_kha_nghich import (A_of, det_poly_coeffs, integer_roots, poly_degree,
                                                               poly_eval)
from chapters.ch1_linear_algebra.bai.tu_dat_hoi_quy_tuyen_tinh import W_TRUE, fit_normal_equation, make_data
from mlmath.ch1 import det_laplace, det_triangular, inverse_gj, matmul, matrix_power, rank


# ===================== Tìm m để A(m) khả nghịch (slide tr. 12, Vd 6) =====================
def test_matrix_is_the_slide_one():
    assert A_of(5).tolist() == [[6, 1, 3], [2, 7, 0], [10, 1, 3]]


def test_det_values_hand():
    assert [det_laplace(A_of(m)) for m in (0, 1, 2, 3)] == [6, 0, -12, -30]


def test_coefficients_match_sympy():
    m = sp.symbols("m")
    d = sp.Matrix([[m + 1, 1, 3], [2, m + 2, 0], [2 * m, 1, 3]]).det()
    # So bằng factor_list: viết −3·(m − 1)·(m + 2) thì SymPy tự nhân −3 vào (m − 1), không còn dạng tích để so.
    assert sp.factor_list(d) == (-3, [(m - 1, 1), (m + 2, 1)])
    assert det_poly_coeffs(A_of, 3).tolist() == [int(sp.Poly(d, m).coeff_monomial(m ** k)) for k in range(4)]


def test_integer_roots_simple_and_complete():
    c = det_poly_coeffs(A_of, 3)
    roots = integer_roots(c)
    assert roots == [(-2, 1), (1, 1)]
    assert sum(mult for _, mult in roots) == poly_degree(c) == 2


def test_rank_and_inverse_at_special_values():
    assert [rank(A_of(m)) for m in (1, -2, 0)] == [2, 2, 3]
    for m in (1, -2):
        with pytest.raises(ValueError):
            inverse_gj(A_of(m))
    A0 = A_of(0)
    assert np.allclose(matmul(A0, inverse_gj(A0)), np.eye(3), atol=1e-12)


def test_near_parameter_is_invertible():
    assert float(det_triangular(A_of(1 + 1e-9))) == pytest.approx(-9.000000003e-9, rel=1e-6)


def test_roots_helper_detects_non_integer_root():
    # p(x) = 3x² − 4x + 1 = (x − 1)(3x − 1): nghiệm 1/3 không nguyên nên tổng bội (1) < bậc (2).
    c = np.array([1, -4, 3])
    assert integer_roots(c) == [(1, 1)]
    assert poly_degree(c) == 2
    assert poly_eval(c, 1) == 0


def test_old_group_matrix_still_double_root():
    # Ma trận nhóm chọn trước GATE 1 (nay dùng ở bài tự đặt hệ phương trình): det = (m − 1)²(m + 2).
    old = lambda m: np.array([[m, 1, 1], [1, m, 1], [1, 1, m]])    # noqa: E731
    assert integer_roots(det_poly_coeffs(old, 3)) == [(-2, 1), (1, 2)]


# ===================== (X − A)·Aᵀ = B và Dᵏ =====================
def test_solve_X_slide_vd2_matches_sympy():
    A, B = sp.Matrix(A_SLIDE), sp.Matrix(B_SLIDE)
    assert A.det() == -3 and B.det() == 0                 # bảng đáp án dòng 9–10: tính tay det A = −3; B có 2 cột bằng nhau
    expected = np.array((A + B * A.T.inv()).tolist(), dtype=float)
    X = solve_X(A_SLIDE, B_SLIDE)
    assert np.allclose(X, expected, atol=1e-12)
    assert np.allclose(3 * X, [[-14, 2, -6, -4], [-25, -5, -33, 13], [-35, 5, -36, 23], [-21, -3, -6, 3]], atol=1e-11)
    assert residual(X, A_SLIDE, B_SLIDE) < 1e-12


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
