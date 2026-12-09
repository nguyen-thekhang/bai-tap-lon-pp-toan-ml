"""Test cho mlmath.ch1.rank.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/hang_ma_tran.md).
"""
import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath import ch1
from mlmath.ch1 import rank

VI_DU_3x5 = [[1, 2, 0, 1, 3], [2, 4, 1, 3, 7], [3, 6, 1, 4, 10]]


# ---------- Đáp án 1–2: tính tay ----------
def test_hand_computed_3x5():
    # R1 − 2R0 = R2 − 3R0 = (0, 0, 1, 1, 1) ⇒ còn 2 hàng khác 0
    assert rank(VI_DU_3x5) == 2


# ---------- Đáp án 11–12: ví dụ của slide (thêm sau GATE 1) ----------
def test_slide_vd1_hand():
    # Slide tr. 10. R1 − 5R0 = R2 − 4R0 = (0, −4, −8, −7) ⇒ còn 2 hàng khác 0
    assert rank([[1, 2, 3, 3], [5, 6, 7, 8], [4, 4, 4, 5]]) == 2


def test_slide_vd2_matches_slide_solution():
    # Slide tr. 11 giải ra bậc thang có 3 hàng khác 0
    assert rank([[1, 2, 3, 1, 2], [2, 3, 1, 2, 3], [3, 1, 2, 3, 1], [3, 5, 4, 3, 5]]) == 3


def test_identity_and_zero():
    assert rank(np.eye(4)) == 4
    assert rank(np.zeros((3, 4))) == 0


# ---------- Đáp án 3: oracle thư viện ----------
@pytest.mark.parametrize("m, n, k", [(5, 7, 3), (6, 4, 2), (8, 8, 5), (3, 6, 3)])
def test_low_rank_product_matches_oracle(m, n, k):
    rng = np.random.default_rng(m * 100 + n * 10 + k)
    A = rng.normal(size=(m, k)) @ rng.normal(size=(k, n))   # hạng k (@ chỉ dùng trong test để tạo dữ liệu)
    assert rank(A) == np.linalg.matrix_rank(A) == k


# ---------- Đáp án 4: tính chất ----------
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rank_of_transpose_and_bound(seed):
    rng = np.random.default_rng(seed)
    A = rng.integers(-2, 3, size=(4, 6)).astype(float)
    assert rank(A) == rank(A.T)
    assert rank(A) <= min(A.shape)


# ---------- Đáp án 5–7: trường hợp biên ----------
def test_near_singular_depends_on_tol():
    B = [[1.0, 1.0], [1.0, 1.0 + 1e-14]]
    assert rank(B) == 1                 # tol mặc định 1e-10: coi hai hàng là trùng nhau
    assert rank(B, tol=1e-16) == 2      # ngưỡng rất nhỏ: phân biệt được


def test_first_column_all_zero():
    assert rank([[0.0, 1.0], [0.0, 2.0]]) == 1


def test_skipped_column_keeps_row():
    # Bổ sung ở bước 8 (lỗi giả M7 lọt qua): cột 1 không có pivot nên r = 1 < c = 2;
    # pivot của cột 2 nằm ở hàng 1, phải tìm từ hàng r chứ không phải từ hàng c.
    # Ma trận đã ở dạng bậc thang, có 2 hàng khác 0 ⇒ hạng 2.
    assert rank([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]) == 2


def test_empty_matrix_has_rank_zero():
    assert rank(np.zeros((0, 3))) == 0


# ---------- Đáp án 8: phải báo lỗi ----------
def test_vector_1d_raises():
    with pytest.raises(ValueError):
        rank([1.0, 2.0, 3.0])


# ---------- Đáp án 9: không sửa input ----------
def test_input_not_modified():
    A = np.array(VI_DU_3x5, dtype=float)
    A_before = A.copy()
    rank(A)
    np.testing.assert_array_equal(A, A_before)


# ---------- Kiểm tra tĩnh ([Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    assert forbidden_uses(ch1.rank) == []
