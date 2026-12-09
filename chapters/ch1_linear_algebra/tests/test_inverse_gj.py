"""Test cho mlmath.ch1.inverse_gj.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/nghich_dao_gj.md),
được chốt ở bước hướng giải, TRƯỚC khi có code.
"""
import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath import ch1
from mlmath.ch1 import inverse_gj, matmul

ATOL = 1e-10
DE_MAU = [[1.0, 2.0, -1.0], [1.0, 2.0, 1.0], [2.0, 3.0, 0.0]]


# ---------- Đáp án 1–2: tính tay ----------
def test_hand_computed_2x2():
    # det = 4·6 − 7·2 = 10, A⁻¹ = (1/10)·[[6, −7], [−2, 4]]
    np.testing.assert_allclose(inverse_gj([[4.0, 7.0], [2.0, 6.0]]), [[0.6, -0.7], [-0.2, 0.4]], atol=ATOL)


def test_de_mau_equals_adjugate_over_det():
    # adj A tính tay từ các phần bù đại số, det A = 2 (slide tr. 10 cho cùng kết quả)
    adj = np.array([[-3.0, -3.0, 4.0], [2.0, 2.0, -2.0], [-1.0, 1.0, 0.0]])
    np.testing.assert_allclose(inverse_gj(DE_MAU), adj / 2.0, atol=ATOL)


# ---------- Đáp án 12–14: slide tr. 12, Vd 1 (thêm sau GATE 1) ----------
A1_SLIDE = [[-1, 0, 1, -1], [2, 1, -3, 4], [1, 2, -2, 8], [-2, 0, 2, 1]]
B1_SLIDE = [[1, 1, 1, 1], [2, 2, 3, 5], [3, 3, 4, 5], [1, 1, 1, 2]]


def test_slide_vd1_A_matches_sympy_rational():
    sp = pytest.importorskip("sympy")
    A = sp.Matrix(A1_SLIDE)
    assert A.det() == -3                                  # tính tay: hàng 4 − 2·hàng 1 = (0, 0, 0, 3), 3·(−1) = −3
    expected = np.array(A.inv().tolist(), dtype=float)
    np.testing.assert_allclose(inverse_gj(A1_SLIDE), expected, atol=1e-12)
    np.testing.assert_allclose(3 * inverse_gj(A1_SLIDE),
                               [[-4, -6, 3, -4], [7, -3, 3, -5], [-3, -6, 3, -3], [-2, 0, 0, 1]], atol=1e-11)


def test_slide_vd1_B_singular_raises():
    # Cột 1 = cột 2 ⇒ det B = 0 (T/c 4 trong slide)
    with pytest.raises(ValueError):
        inverse_gj(B1_SLIDE)


# ---------- Đáp án 3–4: oracle thư viện (chỉ dùng trong test) ----------
@pytest.mark.parametrize("n", [3, 5, 8])
def test_matches_numpy_oracle(n):
    rng = np.random.default_rng(42 + n)
    A = rng.normal(size=(n, n)) + n * np.eye(n)
    np.testing.assert_allclose(inverse_gj(A), np.linalg.inv(A), atol=1e-8)


def test_complex_matches_numpy_oracle():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) + 4 * np.eye(4)
    np.testing.assert_allclose(inverse_gj(A), np.linalg.inv(A), atol=1e-8)


# ---------- Đáp án 5: tính chất A·A⁻¹ = A⁻¹·A = I ----------
def test_inverse_on_both_sides():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    A_inv = inverse_gj(A)
    np.testing.assert_allclose(matmul(A, A_inv), np.eye(4), atol=1e-8)
    np.testing.assert_allclose(matmul(A_inv, A), np.eye(4), atol=1e-8)


# ---------- Đáp án 6–8: trường hợp biên có nghiệm ----------
def test_zero_first_pivot_needs_row_swap():
    P = [[0.0, 1.0], [1.0, 0.0]]  # ma trận hoán vị: P⁻¹ = P
    np.testing.assert_allclose(inverse_gj(P), P, atol=ATOL)


def test_one_by_one():
    np.testing.assert_allclose(inverse_gj([[5.0]]), [[0.2]], atol=ATOL)


def test_tiny_scale_is_still_invertible():
    # ngưỡng tương đối: 1e-14·I vẫn khả nghịch, nghịch đảo là 1e14·I
    np.testing.assert_allclose(inverse_gj(1e-14 * np.eye(3)), 1e14 * np.eye(3), rtol=1e-12)


def test_integer_input_returns_float():
    out = inverse_gj([[2, 0], [0, 4]])
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [[0.5, 0.0], [0.0, 0.25]], atol=ATOL)


# ---------- Đáp án 9–10: phải báo lỗi ----------
@pytest.mark.parametrize("A", [[[1.0, 2.0], [2.0, 4.0]], np.zeros((3, 3))], ids=["hang_ti_le", "ma_tran_0"])
def test_singular_raises(A):
    with pytest.raises(ValueError):
        inverse_gj(A)


@pytest.mark.parametrize("A", [np.ones((2, 3)), [1.0, 2.0], np.zeros((0, 0))], ids=["2x3", "vector_1d", "0x0"])
def test_bad_shape_raises(A):
    with pytest.raises(ValueError):
        inverse_gj(A)


# ---------- Đáp án 11: không sửa input ----------
def test_input_not_modified():
    A = np.array(DE_MAU)
    A_before = A.copy()
    inverse_gj(A)
    np.testing.assert_array_equal(A, A_before)


# ---------- Kiểm tra tĩnh ([Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    helpers = (ch1._as_square, ch1._working_copy, ch1._threshold, ch1._pivot_row)
    assert forbidden_uses(ch1.inverse_gj, *helpers) == []
