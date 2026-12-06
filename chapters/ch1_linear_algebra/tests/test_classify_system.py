"""Test cho mlmath.ch1.classify_system.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/tu_dat_he_phuong_trinh.md).
"""
import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath.ch1 import classify_system


def A_of(m):
    return np.array([[m, 1, 1], [1, m, 1], [1, 1, m]], dtype=float)


A4 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]


# ---------- Đáp án 1–3: tính tay, hệ có tham số ----------
@pytest.mark.parametrize("m", [0, 2, 5, -3])
def test_unique_when_m_not_1_or_minus_2(m):
    assert classify_system(A_of(m), np.ones(3)) == "duy_nhat"


def test_m_equals_1_infinite():
    assert classify_system(A_of(1), np.ones(3)) == "vo_so_nghiem"


def test_m_equals_minus_2_none():
    assert classify_system(A_of(-2), np.ones(3)) == "vo_nghiem"     # cộng 3 phương trình: 0 = 3


# ---------- Đáp án 4–6: hệ không vuông ----------
def test_overdetermined_consistent_and_inconsistent():
    assert classify_system(A4, [1, 2, 3, 6]) == "duy_nhat"
    assert classify_system(A4, [1, 2, 3, 7]) == "vo_nghiem"


def test_underdetermined():
    assert classify_system([[1, 1, 1], [0, 1, 2]], [3, 3]) == "vo_so_nghiem"


# ---------- Đáp án 7: oracle np.linalg.matrix_rank (chỉ trong test) ----------
def oracle(A, b):
    A = np.asarray(A, dtype=float)
    r, rb = np.linalg.matrix_rank(A), np.linalg.matrix_rank(np.column_stack([A, b]))
    return "vo_nghiem" if r < rb else ("duy_nhat" if r == A.shape[1] else "vo_so_nghiem")


@pytest.mark.parametrize("seed", range(6))
def test_random_systems_match_oracle(seed):
    rng = np.random.default_rng(seed)
    m, n, k = 5, 4, 2 + seed % 3                         # hạng k
    A = rng.normal(size=(m, k)) @ rng.normal(size=(k, n))   # @ chỉ dùng trong test để tạo dữ liệu
    b_in = A @ rng.normal(size=n)                        # b thuộc không gian cột ⇒ có nghiệm
    b_out = b_in + rng.normal(size=m)                    # gần như chắc chắn không thuộc ⇒ vô nghiệm
    for b in (b_in, b_out):
        assert classify_system(A, b) == oracle(A, b)
    Q = rng.normal(size=(n, n)) + n * np.eye(n)
    assert classify_system(Q, rng.normal(size=n)) == oracle(Q, np.ones(n)) == "duy_nhat"


# ---------- Đáp án 8–9: biên ----------
def test_column_vector_b():
    assert classify_system(A4, np.array([[1], [2], [3], [7]])) == "vo_nghiem"


def test_zero_matrix():
    assert classify_system(np.zeros((2, 2)), [0, 0]) == "vo_so_nghiem"
    assert classify_system(np.zeros((2, 2)), [1, 0]) == "vo_nghiem"


# ---------- Đáp án 10: lỗi ----------
@pytest.mark.parametrize("A, b", [(np.eye(3), [1, 2]), (np.eye(3), np.ones((3, 2))), ([1, 2, 3], [1]),
                                  (np.zeros((2, 0)), [1, 2])])
def test_rejects_bad_shapes(A, b):
    with pytest.raises(ValueError):
        classify_system(A, b)


def test_inputs_not_modified():
    A, b = A_of(2), np.ones(3)
    A0, b0 = A.copy(), b.copy()
    classify_system(A, b)
    assert np.array_equal(A, A0) and np.array_equal(b, b0)


# ---------- Kiểm tra tĩnh (quy tắc [Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    assert forbidden_uses(classify_system) == []
