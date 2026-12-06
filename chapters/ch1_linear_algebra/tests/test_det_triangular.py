"""Test cho mlmath.ch1.det_triangular.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/dinh_thuc_tam_giac.md).
"""
import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath import ch1
from mlmath.ch1 import det_triangular, matmul

DE_MAU = [[1.0, 2.0, -1.0], [1.0, 2.0, 1.0], [2.0, 3.0, 0.0]]


# ---------- Đáp án 1–2: tính tay ----------
def test_hand_computed_2x2():
    assert det_triangular([[4.0, 7.0], [2.0, 6.0]]) == pytest.approx(10.0, abs=1e-10)


def test_de_mau():
    # khai triển theo hàng 1 và chạy tay khử Gauss đều ra 2
    assert det_triangular(DE_MAU) == pytest.approx(2.0, abs=1e-10)


# ---------- Đáp án 3: oracle thư viện ----------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_matches_numpy_oracle(n):
    rng = np.random.default_rng(100 + n)
    A = rng.normal(size=(n, n))
    assert det_triangular(A) == pytest.approx(np.linalg.det(A), rel=1e-9)


def test_complex_matches_numpy_oracle():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert complex(det_triangular(A)) == pytest.approx(complex(np.linalg.det(A)), rel=1e-9)


# ---------- Đáp án 4–5: tính chất ----------
def test_product_rule_and_transpose():
    rng = np.random.default_rng(11)
    A, B = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    assert det_triangular(matmul(A, B)) == pytest.approx(det_triangular(A) * det_triangular(B), rel=1e-9)
    assert det_triangular(A.T) == pytest.approx(det_triangular(A), rel=1e-9)


def test_upper_triangular_is_product_of_diagonal():
    U = [[2.0, 5.0, -1.0], [0.0, -3.0, 4.0], [0.0, 0.0, 0.5]]
    assert det_triangular(U) == pytest.approx(2.0 * -3.0 * 0.5, abs=1e-12)


# ---------- Đáp án 6–8: trường hợp biên ----------
def test_row_swap_flips_sign():
    assert det_triangular([[0.0, 1.0], [1.0, 0.0]]) == pytest.approx(-1.0, abs=1e-12)


@pytest.mark.parametrize("A", [[[1.0, 2.0], [2.0, 4.0]], [[1.0, 2.0], [0.0, 0.0]], np.zeros((3, 3))],
                         ids=["hang_ti_le", "hang_0", "ma_tran_0"])
def test_singular_returns_zero(A):
    assert det_triangular(A) == 0.0          # trả về 0, không báo lỗi


def test_one_by_one():
    assert det_triangular([[-3.0]]) == pytest.approx(-3.0, abs=1e-12)


# ---------- Đáp án 9: phải báo lỗi ----------
@pytest.mark.parametrize("A", [np.ones((2, 3)), [1.0, 2.0], np.zeros((0, 0))], ids=["2x3", "vector_1d", "0x0"])
def test_bad_shape_raises(A):
    with pytest.raises(ValueError):
        det_triangular(A)


# ---------- Đáp án 10: không sửa input ----------
def test_input_not_modified():
    A = np.array(DE_MAU)
    A_before = A.copy()
    det_triangular(A)
    np.testing.assert_array_equal(A, A_before)


# ---------- Kiểm tra tĩnh ([Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    assert forbidden_uses(ch1.det_triangular) == []
