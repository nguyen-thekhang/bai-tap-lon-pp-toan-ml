"""Chương 1 – Ma trận, định thức.

Cần cài đặt (xem chapters/ch1_linear_algebra/spec.md):
    matmul, transpose, conj_transpose, add, matrix_power,
    is_row_echelon, is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian,
    det_laplace, det_triangular, rank, inverse_gj, inverse_adjugate

Bị cấm trong module này: @, np.dot, np.matmul, np.einsum, np.linalg.* (xem flow/RULES.md §4).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _as_matrix(X: ArrayLike, name: str) -> np.ndarray:
    """Chuyển X thành ndarray 2 chiều (không sao chép, không sửa X); raise ValueError nếu không phải 2 chiều."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"{name} phải là ma trận 2 chiều, nhận ndim={X.ndim}")
    return X


def matmul(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    r"""Nhân hai ma trận theo định nghĩa.

    Công thức: với A shape (m, n), B shape (n, p), C = A·B có shape (m, p) và

        c_ij = sum_{k=0}^{n-1} a_ik * b_kj

    Parameters
    ----------
    A : array-like, shape (m, n)
    B : array-like, shape (n, p)

    Returns
    -------
    C : np.ndarray, shape (m, p), dtype = np.result_type(A, B)
        int × int giữ kiểu int (chính xác); có số phức → complex.

    Raises
    ------
    ValueError
        Nếu A hoặc B không phải mảng 2 chiều, hoặc số cột của A khác số hàng của B.

    Notes
    -----
    Độ phức tạp O(m·n·p). Ba vòng lặp viết tường minh để bám sát công thức (mục đích học tập),
    không dùng @ / np.dot / np.matmul. Khi n = 0 tổng rỗng bằng 0 nên C là ma trận 0 shape (m, p).

    Examples
    --------
    >>> matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    array([[19, 22],
           [43, 50]])
    """
    A = _as_matrix(A, "A")
    B = _as_matrix(B, "B")
    m, n = A.shape
    n_b, p = B.shape
    if n != n_b:
        raise ValueError(f"Không nhân được: A có {n} cột nhưng B có {n_b} hàng")

    C = np.zeros((m, p), dtype=np.result_type(A, B))
    for i in range(m):              # hàng i của C  <- hàng i của A
        for j in range(p):          # cột j của C   <- cột j của B
            s = C.dtype.type(0)
            for k in range(n):      # tổng theo chỉ số chung k
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C
