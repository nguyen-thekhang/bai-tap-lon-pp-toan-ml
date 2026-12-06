"""Test cho mlmath.ch1.inverse_adjugate.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/nghich_dao_phu_hop.md).
"""
import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath.ch1 import inverse_adjugate, inverse_gj, matmul

DE_MAU = [[1, 2, -1], [1, 2, 1], [2, 3, 0]]


# ---------- Đáp án 1–2: tính tay ----------
def test_de_mau_adjugate_is_C_transpose():
    # Đề mẫu KHÔNG đối xứng nên bắt được lỗi quên chuyển vị (dùng C thay cho Cᵀ).
    expected = 0.5 * np.array([[-3, -3, 4], [2, 2, -2], [-1, 1, 0]])
    assert np.allclose(inverse_adjugate(DE_MAU), expected, atol=1e-12)


def test_hand_2x2():
    assert np.allclose(inverse_adjugate([[4, 7], [2, 6]]), np.array([[6, -7], [-2, 4]]) / 10, atol=1e-12)


# ---------- Đáp án 3: oracle thư viện (chỉ trong test) ----------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_matches_numpy_real(n):
    A = np.random.default_rng(n).normal(size=(n, n)) + n * np.eye(n)
    assert np.allclose(inverse_adjugate(A), np.linalg.inv(A), rtol=1e-8, atol=1e-8)


def test_matches_numpy_complex():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert np.allclose(inverse_adjugate(A), np.linalg.inv(A), rtol=1e-8, atol=1e-8)


# ---------- Đáp án 4: tính chất ----------
@pytest.mark.parametrize("seed", [11, 12])
def test_agrees_with_gauss_jordan_and_identity(seed):
    A = np.random.default_rng(seed).normal(size=(5, 5))
    A_inv = inverse_adjugate(A)
    assert np.allclose(A_inv, inverse_gj(A), rtol=1e-8, atol=1e-10)
    assert np.allclose(matmul(A, A_inv), np.eye(5), atol=1e-9)


# ---------- Đáp án 5–6: biên ----------
def test_small_cases():
    assert np.allclose(inverse_adjugate([[5]]), [[0.2]])
    assert np.allclose(inverse_adjugate([[1j, 0], [0, 2]]), [[-1j, 0], [0, 0.5]])


def test_tiny_scale_is_still_invertible():
    # det = 1e-12 nhưng ma trận khả nghịch hoàn toàn: không được so det với ngưỡng cố định
    assert np.allclose(inverse_adjugate(1e-3 * np.eye(4)), 1000 * np.eye(4), rtol=1e-12)


# ---------- Đáp án 7–9: lỗi, nhất quán với inverse_gj ----------
@pytest.mark.parametrize("S", [[[1, 2], [2, 4]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]])
def test_singular_raises(S):
    with pytest.raises(ValueError, match="không khả nghịch"):
        inverse_adjugate(S)


def test_near_singular_consistent_with_gauss_jordan():
    B = [[1, 1], [1, 1 + 1e-14]]
    with pytest.raises(ValueError):
        inverse_adjugate(B)
    with pytest.raises(ValueError):
        inverse_gj(B)


def test_rejects_non_square():
    with pytest.raises(ValueError):
        inverse_adjugate(np.ones((2, 3)))


# ---------- Đáp án 10: không sửa input ----------
def test_input_not_modified():
    A = np.array(DE_MAU, dtype=float)
    A0 = A.copy()
    inverse_adjugate(A)
    assert np.array_equal(A, A0)


# ---------- Kiểm tra tĩnh (quy tắc [Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    assert forbidden_uses(inverse_adjugate) == []
