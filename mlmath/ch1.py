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


# ======================================================================================
# Hàm phụ dùng chung cho khử Gauss / Gauss–Jordan (inverse_gj, det_triangular, rank)
# ======================================================================================

def _as_square(A: ArrayLike, name: str) -> np.ndarray:
    """Chuyển A thành ma trận vuông n×n với n ≥ 1; raise ValueError nếu không phải."""
    A = _as_matrix(A, name)
    if A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"{name} phải là ma trận vuông n×n với n ≥ 1, nhận shape={A.shape}")
    return A


def _working_copy(A: np.ndarray) -> np.ndarray:
    """Bản sao kiểu float64 (complex128 nếu A phức) để biến đổi hàng mà không sửa A."""
    return np.array(A, dtype=np.result_type(A.dtype, np.float64), copy=True)


def _threshold(A: np.ndarray, tol: float) -> float:
    """Ngưỡng tương đối tol·max|a_ij|: pivot có |pivot| ≤ ngưỡng được coi là 0."""
    return tol * float(np.max(np.abs(A))) if A.size else 0.0


def _pivot_row(M: np.ndarray, col: int, start: int) -> int:
    """Chọn pivot từng phần: chỉ số hàng p ≥ start có |M[p, col]| lớn nhất."""
    return start + int(np.argmax(np.abs(M[start:, col])))


def inverse_gj(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    r"""Ma trận nghịch đảo bằng Gauss–Jordan trên ma trận ghép (A | I), có chọn pivot từng phần.

    Công thức: biến đổi sơ cấp hàng (A | I) → (I | A⁻¹). Tại cột k:
    p = argmax_{i ≥ k} |m_ik|; đổi hàng k ↔ p; R_k ← R_k / m_kk; R_i ← R_i − m_ik·R_k với mọi i ≠ k.

    Parameters
    ----------
    A : array-like, shape (n, n), n ≥ 1
    tol : float, mặc định 1e-12. Pivot có |pivot| ≤ tol·max|a_ij| được coi là 0 (ngưỡng tương đối).

    Returns
    -------
    A_inv : np.ndarray, shape (n, n), dtype float64 (complex128 nếu A phức)

    Raises
    ------
    ValueError
        Nếu A không phải ma trận vuông n×n (n ≥ 1), hoặc A suy biến (một cột không còn pivot khác 0).

    Notes
    -----
    Độ phức tạp O(n³). Chọn |pivot| lớn nhất giữ hệ số nhân |m_ik / m_kk| ≤ 1, hạn chế khuếch đại sai số làm tròn.

    Examples
    --------
    >>> inverse_gj([[4, 7], [2, 6]])
    array([[ 0.6, -0.7],
           [-0.2,  0.4]])
    """
    A = _as_square(A, "A")
    n = A.shape[0]
    thr = _threshold(A, tol)
    W = _working_copy(A)
    M = np.hstack([W, np.eye(n, dtype=W.dtype)])        # (A | I), shape (n, 2n)
    for k in range(n):
        p = _pivot_row(M, k, k)                          # pivot lớn nhất trong cột k, từ hàng k trở xuống
        if abs(M[p, k]) <= thr:
            raise ValueError(f"A suy biến (không khả nghịch): cột {k} không còn pivot khác 0")
        if p != k:
            M[[k, p]] = M[[p, k]]                        # đổi hàng k ↔ p
        M[k] = M[k] / M[k, k]                            # pivot thành 1
        for i in range(n):
            if i != k:
                M[i] = M[i] - M[i, k] * M[k]             # khử cột k ở mọi hàng khác (trên và dưới)
    return M[:, n:]


def det_triangular(A: ArrayLike, tol: float = 1e-12) -> float | complex:
    r"""Định thức bằng khử Gauss về ma trận tam giác trên, theo dõi dấu khi đổi hàng.

    Công thức: chỉ dùng đổi hàng (det đổi dấu) và cộng bội hàng (det không đổi), đưa A về U tam giác trên:

        det A = (−1)^s · u_11 · u_22 ⋯ u_nn,   s = số lần đổi hàng

    Parameters
    ----------
    A : array-like, shape (n, n), n ≥ 1
    tol : float, mặc định 1e-12. Cột có mọi |u_ik| ≤ tol·max|a_ij| (i ≥ k) thì A suy biến.

    Returns
    -------
    det : np.float64 (np.complex128 nếu A phức). A suy biến thì trả về 0, **không** báo lỗi.

    Raises
    ------
    ValueError
        Nếu A không phải ma trận vuông n×n (n ≥ 1).

    Notes
    -----
    Độ phức tạp O(n³), so với O(n!) của khai triển Laplace.

    Examples
    --------
    >>> float(det_triangular([[1, 2, -1], [1, 2, 1], [2, 3, 0]]))
    2.0
    """
    A = _as_square(A, "A")
    U = _working_copy(A)
    n = U.shape[0]
    thr = _threshold(A, tol)
    sign = 1.0
    for k in range(n):
        p = _pivot_row(U, k, k)
        if abs(U[p, k]) <= thr:
            return U.dtype.type(0)                       # không còn pivot: A suy biến, det = 0
        if p != k:
            U[[k, p]] = U[[p, k]]
            sign = -sign                                 # đổi hàng: det đổi dấu
        for i in range(k + 1, n):
            U[i] = U[i] - (U[i, k] / U[k, k]) * U[k]     # cộng bội hàng: det không đổi
    det = U.dtype.type(sign)
    for k in range(n):
        det = det * U[k, k]                              # tích đường chéo của U
    return det


def rank(A: ArrayLike, tol: float = 1e-10) -> int:
    r"""Hạng của ma trận bằng khử Gauss về dạng bậc thang (đếm số pivot).

    Công thức: rank A = số hàng khác 0 của dạng bậc thang = số pivot. Duyệt từng cột c; nếu cột c không còn pivot
    khác 0 (từ hàng hiện tại trở xuống) thì bỏ qua cột c và **giữ nguyên hàng**.

    Parameters
    ----------
    A : array-like, shape (m, n), m, n bất kỳ (kể cả 0)
    tol : float, mặc định 1e-10. Phần tử có |x| ≤ tol·max|a_ij| được coi là 0. Kết quả của ma trận gần suy biến
        phụ thuộc vào ngưỡng này.

    Returns
    -------
    r : int, 0 ≤ r ≤ min(m, n)

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(m·n·min(m, n)).

    Examples
    --------
    >>> rank([[1, 2, 0, 1, 3], [2, 4, 1, 3, 7], [3, 6, 1, 4, 10]])
    2
    """
    A = _as_matrix(A, "A")
    if A.size == 0:
        return 0
    R = _working_copy(A)
    m, n = R.shape
    thr = _threshold(A, tol)
    r = 0                                                # số pivot đã tìm = hàng đang xét
    for c in range(n):
        if r == m:
            break                                        # đã hết hàng
        p = _pivot_row(R, c, r)
        if abs(R[p, c]) <= thr:
            continue                                     # cột c không có pivot: sang cột kế, giữ hàng r
        if p != r:
            R[[r, p]] = R[[p, r]]
        for i in range(r + 1, m):
            R[i] = R[i] - (R[i, c] / R[r, c]) * R[r]
        r += 1
    return r
