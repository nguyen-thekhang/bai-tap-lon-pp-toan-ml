"""Test cho is_row_echelon, is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/nhan_dang_ma_tran.md).
"""
import numpy as np
import pytest
import sympy as sp

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath.ch1 import (is_diagonal, is_hermitian, is_lower_triangular, is_row_echelon, is_symmetric,
                        is_upper_triangular)

FUNCS = (is_row_echelon, is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian)
D, S = True, False

# ---------- Đáp án 1–9, 12: bảng tính tay (BT, TGT, TGD, Chéo, ĐX, Herm) ----------
TABLE = [
    ("I3", np.eye(3), (D, D, D, D, D, D)),
    ("tam giac tren", [[1, 2, 3], [0, 4, 5], [0, 0, 6]], (D, D, S, S, S, S)),
    ("tam giac duoi", [[1, 0, 0], [2, 3, 0], [4, 5, 6]], (S, S, D, S, S, S)),
    ("bac thang 3x5", [[1, 2, 0, 1, 3], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0]], (D, S, S, S, S, S)),
    ("hoan vi", [[0, 1], [1, 0]], (S, S, S, S, D, D)),
    ("hermitian", [[2, 1 - 1j], [1 + 1j, 3]], (S, S, S, S, S, D)),
    ("doi xung phuc", [[1, 2j], [2j, 1]], (S, S, S, S, D, S)),
    ("cheo phuc", [[1j, 0], [0, 2]], (D, D, D, D, D, S)),
    ("0 3x3", np.zeros((3, 3)), (D, D, D, D, D, D)),
    ("0 2x3", np.zeros((2, 3)), (D, S, S, S, S, S)),
]

# ---------- Đáp án 16–19: slide tr. 4, VD 2 (thêm sau GATE 1), suy từ 2 điều kiện bậc thang của slide ----------
SLIDE_VD2 = [
    ("A", [[1, 2, 3, 0], [0, 3, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], S),    # hàng 3 bắt đầu ở cột 1, lệch trái
    ("B", [[1, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]], S),    # hàng 0 nằm trên hàng khác 0
    ("C", [[2, 0, 1], [0, -1, 9], [0, 0, 4], [0, 0, 0]], D),
    ("D", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 5]], D),
]


@pytest.mark.parametrize("label, A, expected", SLIDE_VD2, ids=[t[0] for t in SLIDE_VD2])
def test_slide_vd2_row_echelon(label, A, expected):
    assert is_row_echelon(A) == expected


@pytest.mark.parametrize("label, A, expected", TABLE, ids=[t[0] for t in TABLE])
def test_hand_table(label, A, expected):
    assert tuple(f(A) for f in FUNCS) == expected


# ---------- Đáp án 10–11: biên ----------
def test_zero_row_in_middle_is_not_echelon():
    assert is_row_echelon([[1, 2], [0, 0], [0, 3]]) is False


def test_tiny_entry_depends_on_tol():
    near = [[1, 1e-15], [0, 1]]
    assert is_lower_triangular(near) is True            # 1e-15 ≤ 1e-12·max|a|
    assert is_lower_triangular(near, tol=0.0) is False
    assert is_row_echelon([[1e-20, 1], [0, 1]]) is False   # 1e-20 coi là 0 ⇒ hai pivot cùng cột 1


# ---------- Đáp án 13: oracle NumPy / SymPy (chỉ trong test) ----------
@pytest.mark.parametrize("seed", range(5))
def test_structure_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    A = rng.integers(-3, 4, size=(4, 4)).astype(float)
    for M in (A, np.triu(A), np.tril(A), np.diag(np.diag(A)), A + A.T):
        assert is_upper_triangular(M) == np.allclose(M, np.triu(M))
        assert is_lower_triangular(M) == np.allclose(M, np.tril(M))
        assert is_diagonal(M) == np.allclose(M, np.diag(np.diag(M)))
        assert is_symmetric(M) == np.allclose(M, M.T)
    C = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert is_hermitian(C + C.conj().T) and not is_hermitian(C)


@pytest.mark.parametrize("seed", range(3))
def test_sympy_echelon_form_is_echelon(seed):
    rng = np.random.default_rng(100 + seed)
    A = rng.integers(-3, 4, size=(4, 5))
    A[2] = A[0] + A[1]                                   # có hàng phụ thuộc ⇒ dạng bậc thang có hàng 0
    E = np.array(sp.Matrix(A.tolist()).echelon_form().tolist(), dtype=float)
    assert is_row_echelon(E) is True
    assert is_row_echelon(A) is False                    # ma trận đặc ngẫu nhiên: cột 0 có nhiều phần tử khác 0


# ---------- Đáp án 14–15: lỗi và không sửa input ----------
@pytest.mark.parametrize("f", FUNCS)
def test_rejects_non_2d(f):
    with pytest.raises(ValueError):
        f([1, 2, 3])


def test_inputs_not_modified():
    A = np.array([[2, 1 - 1j], [1 + 1j, 3]])
    A0 = A.copy()
    for f in FUNCS:
        f(A)
    assert np.array_equal(A, A0)


# ---------- Kiểm tra tĩnh (quy tắc [Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    assert forbidden_uses(*FUNCS) == []
