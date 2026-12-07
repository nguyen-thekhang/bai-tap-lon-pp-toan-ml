"""Test cho mlmath.ch1.det_laplace.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/dinh_thuc_laplace.md).
"""
import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath import ch1
from mlmath.ch1 import det_laplace, det_triangular, matmul

DE_MAU = [[1, 2, -1], [1, 2, 1], [2, 3, 0]]


# ---------- Đáp án 1–5: tính tay ----------
def test_de_mau():
    assert det_laplace(DE_MAU) == 2


def test_hand_2x2():
    assert det_laplace([[3, 8], [4, 6]]) == -14


def test_integer_exact_and_type():
    d = det_laplace([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    assert d == -3
    assert isinstance(d, np.integer)                     # không chia nên giữ kiểu nguyên, chính xác


def test_triangular_4x4():
    U = [[2, 1, 3, 4], [0, -1, 5, 6], [0, 0, 3, 7], [0, 0, 0, 0.5]]
    assert det_laplace(U) == pytest.approx(-3.0, rel=1e-12)


def test_complex():
    assert det_laplace([[1j, 2], [3, 4]]) == pytest.approx(4j - 6, rel=1e-12)


# ---------- Đáp án 6: oracle thư viện (chỉ trong test) ----------
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_matches_numpy(n):
    A = np.random.default_rng(n).normal(size=(n, n))
    assert det_laplace(A) == pytest.approx(np.linalg.det(A), rel=1e-9)


# ---------- Đáp án 7: tính chất ----------
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_properties(seed):
    rng = np.random.default_rng(seed)
    A, B = rng.normal(size=(4, 4)), rng.normal(size=(4, 4))
    d = det_laplace(A)
    assert d == pytest.approx(det_triangular(A), rel=1e-9)
    assert det_laplace(A.T) == pytest.approx(d, rel=1e-9)
    assert det_laplace(A[[1, 0, 2, 3]]) == pytest.approx(-d, rel=1e-9)          # đổi 2 hàng đổi dấu
    assert det_laplace(matmul(A, B)) == pytest.approx(d * det_laplace(B), rel=1e-9)


# ---------- Đáp án 8–9: biên ----------
def test_one_by_one():
    assert det_laplace([[5]]) == 5


def test_singular_integer_is_exact_zero():
    d = det_laplace([[1, 2], [2, 4]])
    assert d == 0 and isinstance(d, np.integer)


# ---------- Đáp án 10: lỗi ----------
@pytest.mark.parametrize("bad", [np.ones((2, 3)), np.zeros((0, 0)), [1, 2, 3]])
def test_rejects_bad_shape(bad):
    with pytest.raises(ValueError):
        det_laplace(bad)


# ---------- Đáp án 11: không sửa input ----------
def test_input_not_modified():
    A = np.array(DE_MAU, dtype=float)
    A0 = A.copy()
    det_laplace(A)
    assert np.array_equal(A, A0)


# ---------- Kiểm tra tĩnh (quy tắc [Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    assert forbidden_uses(det_laplace, ch1._det_laplace_rec, ch1._minor) == []
