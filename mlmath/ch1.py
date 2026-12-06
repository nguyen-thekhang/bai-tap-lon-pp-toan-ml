"""Chương 1 – Ma trận, định thức.

Cần cài đặt (xem chapters/ch1_linear_algebra/spec.md):
    matmul, transpose, conj_transpose, add, matrix_power,
    is_row_echelon, is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric, is_hermitian,
    det_laplace, det_triangular, rank, inverse_gj, inverse_adjugate, classify_system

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


# ======================================================================================
# Phép toán cơ bản: chuyển vị, chuyển vị liên hợp, cộng, lũy thừa (hồ sơ bai/phep_toan_ma_tran.md)
# ======================================================================================

def transpose(A: ArrayLike) -> np.ndarray:
    r"""Ma trận chuyển vị Aᵀ.

    Công thức: A shape (m, n) → B = Aᵀ shape (n, m), ``b_ji = a_ij``.

    Parameters
    ----------
    A : array-like, shape (m, n)

    Returns
    -------
    B : np.ndarray, shape (n, m), cùng dtype với A (mảng mới, không dùng chung bộ nhớ với A)

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(m·n). Không dùng ``.T`` / ``np.transpose`` (mục đích học tập).

    Examples
    --------
    >>> transpose([[1, 2, 3], [4, 5, 6]])
    array([[1, 4],
           [2, 5],
           [3, 6]])
    """
    A = _as_matrix(A, "A")
    m, n = A.shape
    B = np.empty((n, m), dtype=A.dtype)
    for i in range(m):
        for j in range(n):
            B[j, i] = A[i, j]                            # phần tử hàng i cột j sang hàng j cột i
    return B


def conj_transpose(A: ArrayLike) -> np.ndarray:
    r"""Ma trận chuyển vị liên hợp Aᴴ = conj(Aᵀ).

    Công thức: ``b_ji = conj(a_ij)``. Với A thực, Aᴴ = Aᵀ.

    Parameters
    ----------
    A : array-like, shape (m, n), số thực hoặc phức

    Returns
    -------
    B : np.ndarray, shape (n, m), cùng dtype với A

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(m·n). Liên hợp từng phần tử bằng ``np.conj`` (phép toán phần tử, được phép).

    Examples
    --------
    >>> conj_transpose([[1 + 2j, 3], [4j, 5 - 1j]])
    array([[1.-2.j, 0.-4.j],
           [3.-0.j, 5.+1.j]])
    """
    return np.conj(transpose(A))


def add(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    r"""Cộng hai ma trận cùng cỡ, **không broadcasting**.

    Công thức: C = A + B, ``c_ij = a_ij + b_ij``; chỉ xác định khi A, B cùng shape (m, n).

    Parameters
    ----------
    A, B : array-like, cùng shape (m, n)

    Returns
    -------
    C : np.ndarray, shape (m, n), dtype = np.result_type(A, B)

    Raises
    ------
    ValueError
        Nếu A hoặc B không 2 chiều, hoặc khác shape. NumPy sẽ tự broadcasting (2, 3) + (1, 3), nhưng về toán học
        phép cộng đó không xác định (rủi ro R2), nên hàm báo lỗi.

    Notes
    -----
    Độ phức tạp O(m·n).

    Examples
    --------
    >>> add([[1, 2], [3, 4]], [[10, 20], [30, 40]])
    array([[11, 22],
           [33, 44]])
    """
    A = _as_matrix(A, "A")
    B = _as_matrix(B, "B")
    if A.shape != B.shape:
        raise ValueError(f"Không cộng được: A có shape {A.shape}, B có shape {B.shape} (phải cùng cỡ)")
    m, n = A.shape
    C = np.empty((m, n), dtype=np.result_type(A, B))
    for i in range(m):
        for j in range(n):
            C[i, j] = A[i, j] + B[i, j]
    return C


def matrix_power(A: ArrayLike, k: int) -> np.ndarray:
    r"""Lũy thừa Aᵏ của ma trận vuông bằng bình phương liên tiếp.

    Công thức: A⁰ = I; k chẵn thì Aᵏ = (A^{k/2})², k lẻ thì Aᵏ = A·A^{k−1}. Cài đặt theo biểu diễn nhị phân của k:
    duyệt từng bit, bit bằng 1 thì nhân kết quả với lũy thừa hiện tại, sau đó bình phương lũy thừa hiện tại.

    Parameters
    ----------
    A : array-like, shape (n, n), n ≥ 1
    k : int, k ≥ 0 (``int`` hoặc ``np.integer``; không nhận ``bool``, không nhận số thực)

    Returns
    -------
    P : np.ndarray, shape (n, n), cùng dtype với A (ma trận nguyên cho kết quả chính xác, có thể tràn số int64)

    Raises
    ------
    ValueError
        Nếu A không vuông, k không phải số nguyên, hoặc k < 0.

    Notes
    -----
    Độ phức tạp O(n³·log k) (khoảng 2·log₂k lần gọi ``matmul``), so với O(n³·k) nếu nhân lần lượt.

    Examples
    --------
    >>> matrix_power([[1, 1], [1, 0]], 10)
    array([[89, 55],
           [55, 34]])
    """
    A = _as_square(A, "A")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k phải là số nguyên, nhận {type(k).__name__}")
    if k < 0:
        raise ValueError(f"k phải ≥ 0 (k âm cần ma trận nghịch đảo), nhận k={k}")
    R = np.eye(A.shape[0], dtype=A.dtype)               # A⁰ = I
    P = np.array(A, copy=True)                           # P = A^(2^t) sau t lần bình phương
    e = int(k)
    while e > 0:
        if e % 2 == 1:
            R = matmul(R, P)                             # bit hiện tại bằng 1: nhân vào kết quả
        e //= 2
        if e > 0:
            P = matmul(P, P)                             # chỉ bình phương khi còn bit (tránh tràn số vô ích)
    return R


# ======================================================================================
# Nhận dạng dạng ma trận (hồ sơ bai/nhan_dang_ma_tran.md)
# ======================================================================================

def _is_square(A: np.ndarray) -> bool:
    """A (đã là mảng 2 chiều) có vuông không."""
    return A.shape[0] == A.shape[1]


def _leading_index(row: np.ndarray, thr: float) -> int | None:
    """Chỉ số cột của phần tử đầu tiên có |x| > thr; hàng “bằng 0” thì trả None."""
    for j, x in enumerate(row):
        if abs(x) > thr:
            return j
    return None


def is_row_echelon(A: ArrayLike, tol: float = 1e-12) -> bool:
    r"""Kiểm tra A có ở dạng bậc thang (theo hàng) không.

    Định nghĩa: (i) mọi hàng 0 nằm dưới mọi hàng khác 0; (ii) chỉ số cột của phần tử khác 0 đầu tiên (pivot) tăng ngặt
    từ hàng trên xuống hàng dưới. Không đòi hỏi pivot bằng 1 (đó là bậc thang rút gọn).

    Parameters
    ----------
    A : array-like, shape (m, n), m, n bất kỳ
    tol : float, mặc định 1e-12. |a_ij| ≤ tol·max|a_ij| được coi là 0.

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(m·n).

    Examples
    --------
    >>> is_row_echelon([[1, 2, 0], [0, 0, 3], [0, 0, 0]])
    True
    """
    A = _as_matrix(A, "A")
    thr = _threshold(A, tol)
    prev = -1                                            # chỉ số pivot của hàng khác 0 gần nhất phía trên
    seen_zero_row = False
    for i in range(A.shape[0]):
        lead = _leading_index(A[i], thr)
        if lead is None:
            seen_zero_row = True
            continue
        if seen_zero_row or lead <= prev:                # hàng khác 0 nằm dưới hàng 0, hoặc pivot không lệch phải
            return False
        prev = lead
    return True


def is_upper_triangular(A: ArrayLike, tol: float = 1e-12) -> bool:
    r"""Kiểm tra A có là ma trận tam giác trên không: A vuông và a_ij = 0 với mọi i > j.

    Parameters
    ----------
    A : array-like, shape (m, n)
    tol : float, mặc định 1e-12 (ngưỡng tương đối tol·max|a_ij|)

    Returns
    -------
    bool. Ma trận không vuông trả về False.

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(n²).

    Examples
    --------
    >>> is_upper_triangular([[1, 2], [0, 3]])
    True
    """
    A = _as_matrix(A, "A")
    if not _is_square(A):
        return False
    thr = _threshold(A, tol)
    for i in range(A.shape[0]):
        for j in range(i):                               # j < i: phần dưới đường chéo
            if abs(A[i, j]) > thr:
                return False
    return True


def is_lower_triangular(A: ArrayLike, tol: float = 1e-12) -> bool:
    r"""Kiểm tra A có là ma trận tam giác dưới không: A vuông và a_ij = 0 với mọi i < j.

    Parameters
    ----------
    A : array-like, shape (m, n)
    tol : float, mặc định 1e-12 (ngưỡng tương đối tol·max|a_ij|)

    Returns
    -------
    bool. Ma trận không vuông trả về False.

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(n²).

    Examples
    --------
    >>> is_lower_triangular([[1, 0], [2, 3]])
    True
    """
    A = _as_matrix(A, "A")
    if not _is_square(A):
        return False
    thr = _threshold(A, tol)
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):                        # j > i: phần trên đường chéo
            if abs(A[i, j]) > thr:
                return False
    return True


def is_diagonal(A: ArrayLike, tol: float = 1e-12) -> bool:
    r"""Kiểm tra A có là ma trận chéo không: vừa tam giác trên vừa tam giác dưới (a_ij = 0 với mọi i ≠ j).

    Parameters
    ----------
    A : array-like, shape (m, n)
    tol : float, mặc định 1e-12

    Returns
    -------
    bool. Ma trận không vuông trả về False.

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(n²).

    Examples
    --------
    >>> is_diagonal([[2, 0], [0, 3]])
    True
    """
    return is_upper_triangular(A, tol) and is_lower_triangular(A, tol)


def is_symmetric(A: ArrayLike, tol: float = 1e-12) -> bool:
    r"""Kiểm tra A có đối xứng không: A vuông và a_ij = a_ji (A = Aᵀ).

    Parameters
    ----------
    A : array-like, shape (m, n), thực hoặc phức (với số phức, đối xứng khác Hermitian)
    tol : float, mặc định 1e-12. |a_ij − a_ji| ≤ tol·max|a_ij| được coi là bằng nhau.

    Returns
    -------
    bool. Ma trận không vuông trả về False.

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(n²).

    Examples
    --------
    >>> is_symmetric([[1, 2j], [2j, 1]])
    True
    """
    A = _as_matrix(A, "A")
    if not _is_square(A):
        return False
    thr = _threshold(A, tol)
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A[i, j] - A[j, i]) > thr:
                return False
    return True


def is_hermitian(A: ArrayLike, tol: float = 1e-12) -> bool:
    r"""Kiểm tra A có là ma trận Hermitian không: A vuông và a_ij = conj(a_ji) (A = Aᴴ).

    Hệ quả: đường chéo phải là số thực. Ma trận thực đối xứng là Hermitian.

    Parameters
    ----------
    A : array-like, shape (m, n)
    tol : float, mặc định 1e-12. |a_ij − conj(a_ji)| ≤ tol·max|a_ij| được coi là bằng nhau.

    Returns
    -------
    bool. Ma trận không vuông trả về False.

    Raises
    ------
    ValueError
        Nếu A không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(n²).

    Examples
    --------
    >>> is_hermitian([[2, 1 - 1j], [1 + 1j, 3]])
    True
    """
    A = _as_matrix(A, "A")
    if not _is_square(A):
        return False
    thr = _threshold(A, tol)
    n = A.shape[0]
    for i in range(n):
        for j in range(i, n):                            # j = i: kiểm tra phần ảo của đường chéo
            if abs(A[i, j] - np.conj(A[j, i])) > thr:
                return False
    return True


# ======================================================================================
# Định thức Laplace, nghịch đảo phụ hợp (hồ sơ bai/dinh_thuc_laplace.md, bai/nghich_dao_phu_hop.md)
# ======================================================================================

def _minor(A: np.ndarray, i: int, j: int) -> np.ndarray:
    """Ma trận con M_ij: bỏ hàng i và cột j của A vuông n×n (kết quả shape (n−1, n−1), là bản sao)."""
    n = A.shape[0]
    rows = [r for r in range(n) if r != i]
    cols = [c for c in range(n) if c != j]
    return A[np.ix_(rows, cols)]


def _det_laplace_rec(A: np.ndarray):
    """Phần đệ quy của det_laplace (A đã được kiểm tra là vuông, n ≥ 1)."""
    n = A.shape[0]
    if n == 1:
        return A[0, 0]                                   # điểm dừng: det [a] = a
    s = A.dtype.type(0)
    for j in range(n):
        sign = 1 if j % 2 == 0 else -1                   # (−1)^(0 + j)
        s = s + sign * A[0, j] * _det_laplace_rec(_minor(A, 0, j))
    return s


def det_laplace(A: ArrayLike):
    r"""Định thức bằng khai triển Laplace đệ quy theo hàng đầu.

    Công thức: det [a] = a; với n ≥ 2: det A = Σⱼ (−1)ʲ · a₀ⱼ · det M₀ⱼ, M₀ⱼ bỏ hàng 0 và cột j.

    Parameters
    ----------
    A : array-like, shape (n, n), n ≥ 1, số nguyên / thực / phức

    Returns
    -------
    det : số cùng kiểu với phần tử của A. Ma trận nguyên cho kết quả nguyên **chính xác** (chỉ cộng, trừ, nhân,
        không chia), trong giới hạn int64.

    Raises
    ------
    ValueError
        Nếu A không phải ma trận vuông n×n (n ≥ 1).

    Notes
    -----
    Độ phức tạp O(n!) vì T(n) = n·T(n−1) + O(n²). Chỉ dùng cho n nhỏ (≤ 9); n lớn dùng ``det_triangular`` (O(n³)).

    Examples
    --------
    >>> int(det_laplace([[1, 2, -1], [1, 2, 1], [2, 3, 0]]))
    2
    """
    A = _as_square(A, "A")
    return _det_laplace_rec(A)


def inverse_adjugate(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    r"""Ma trận nghịch đảo bằng ma trận phụ hợp: A⁻¹ = adj(A) / det(A).

    Công thức: phần phụ đại số Cᵢⱼ = (−1)^{i+j}·det Mᵢⱼ; adj(A) = Cᵀ (adj[j, i] = Cᵢⱼ); với n = 1 thì adj = [[1]].
    Kiểm tra khả nghịch bằng rank A = n với cùng ``tol`` như ``inverse_gj`` (không so det với một ngưỡng cố định,
    vì det có thang đo max|aᵢⱼ|ⁿ).

    Parameters
    ----------
    A : array-like, shape (n, n), n ≥ 1
    tol : float, mặc định 1e-12 (ngưỡng tương đối, như ``inverse_gj``)

    Returns
    -------
    A_inv : np.ndarray, shape (n, n), dtype float64 (complex128 nếu A phức)

    Raises
    ------
    ValueError
        Nếu A không vuông n×n (n ≥ 1), hoặc A không khả nghịch.

    Notes
    -----
    Độ phức tạp O(n⁵): n² định thức con, mỗi cái O(n³) bằng ``det_triangular``. Chỉ để học; thực tế dùng Gauss–Jordan.

    Examples
    --------
    >>> inverse_adjugate([[4, 7], [2, 6]])
    array([[ 0.6, -0.7],
           [-0.2,  0.4]])
    """
    A = _as_square(A, "A")
    n = A.shape[0]
    if rank(A, tol) < n:
        raise ValueError("A không khả nghịch (rank A < n, tức det A = 0)")
    W = _working_copy(A)
    d = det_triangular(W, tol)
    adj = np.ones((n, n), dtype=W.dtype)                 # n = 1: adj = [[1]]
    if n > 1:
        for i in range(n):
            for j in range(n):
                sign = 1 if (i + j) % 2 == 0 else -1
                adj[j, i] = sign * det_triangular(_minor(W, i, j), tol)   # chuyển vị ngay khi gán: adj = Cᵀ
    return adj / d


# ======================================================================================
# Phân loại hệ phương trình (hồ sơ bai/tu_dat_he_phuong_trinh.md)
# ======================================================================================

def classify_system(A: ArrayLike, b: ArrayLike, tol: float = 1e-10) -> str:
    r"""Phân loại hệ Ax = b theo định lý Kronecker–Capelli (chỉ phân loại, không giải).

    Công thức: r = rank A, r̄ = rank (A | b), n = số ẩn.
    r < r̄ → ``"vo_nghiem"``; r = r̄ = n → ``"duy_nhat"``; r = r̄ < n → ``"vo_so_nghiem"``.

    Parameters
    ----------
    A : array-like, shape (m, n), n ≥ 1
    b : array-like, shape (m,) hoặc (m, 1)
    tol : float, mặc định 1e-10 (như ``rank``)

    Returns
    -------
    str : ``"vo_nghiem"``, ``"duy_nhat"`` hoặc ``"vo_so_nghiem"``

    Raises
    ------
    ValueError
        Nếu A không 2 chiều, A không có cột nào, hoặc b không khớp số hàng của A.

    Notes
    -----
    Độ phức tạp O(m·n·min(m, n)) (hai lần ``rank``).

    Examples
    --------
    >>> classify_system([[1, 1], [2, 2]], [1, 3])
    'vo_nghiem'
    """
    A = _as_matrix(A, "A")
    m, n = A.shape
    if n == 0:
        raise ValueError("A phải có ít nhất 1 cột (1 ẩn)")
    b = np.asarray(b)
    if b.ndim == 2 and b.shape[1] == 1:
        b = b[:, 0]
    if b.ndim != 1 or b.shape[0] != m:
        raise ValueError(f"b phải có shape ({m},) hoặc ({m}, 1), nhận {np.shape(b)}")
    Ab = np.hstack([A, b.reshape(m, 1)])                 # ma trận mở rộng (A | b)
    r, r_ab = rank(A, tol), rank(Ab, tol)
    if r < r_ab:
        return "vo_nghiem"
    return "duy_nhat" if r == n else "vo_so_nghiem"
