"""Chương 2 – Không gian vector, ánh xạ tuyến tính.

Quy ước (chi tiết ở chapters/ch2_vector_spaces/spec.md §0):
    * Hệ vector = ma trận V shape (n, k), MỖI CỘT là một vector.
    * change_of_basis_matrix(B, S) = P(B→S) = B*⁻¹·S*, cột j là tọa độ của s_j trong cơ sở B, [u]_B = P·[u]_S.
    * char_poly(A) = hệ số của det(λI − A) (monic), từ bậc cao xuống thấp.
    * orthogonal_diagonalize(A) = (w, P) với A = P·diag(w)·Pᵀ, w tăng dần.

Hàm: is_linearly_independent, rank_of_vectors, extract_basis, norm_2, norm_inf, norm_p, norm_frobenius,
change_of_basis_matrix, coordinates, gram_schmidt, kernel_basis, image_basis, linear_map_matrix, is_linear_map,
similar_matrix, char_poly, poly_roots, eigenvalues, eigenspace, orthogonal_diagonalize, matrix_power_diag,
leading_principal_minors, sylvester_positive_definite, cholesky, pca (+ unit_ball_points, plot_unit_balls).

Bị cấm: np.linalg.*, scipy.*, @, np.dot/matmul/einsum/... (flow/RULES.md §4). Được dùng lại ch1.matmul.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from mlmath.ch1 import matmul
<<<<<<< HEAD
=======
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure
>>>>>>> origin/main

DEFAULT_TOL = 1e-10


# ======================================================================================
# Hàm phụ private
# ======================================================================================

def _as_matrix(X: ArrayLike, name: str) -> np.ndarray:
<<<<<<< HEAD
=======
    """Chuyển đầu vào thành mảng và kiểm tra là ma trận 2 chiều."""
>>>>>>> origin/main
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"{name} phải là ma trận 2 chiều, nhận ndim={X.ndim}")
    return X


def _as_vector(x: ArrayLike, name: str) -> np.ndarray:
<<<<<<< HEAD
=======
    """Chuyển đầu vào thành mảng và kiểm tra là vector 1 chiều."""
>>>>>>> origin/main
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError(f"{name} phải là vector 1 chiều, nhận ndim={x.ndim}")
    return x


def _as_square(A: ArrayLike, name: str) -> np.ndarray:
<<<<<<< HEAD
=======
    """Chuyển đầu vào thành ma trận và kiểm tra là ma trận vuông."""
>>>>>>> origin/main
    A = _as_matrix(A, name)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"{name} phải là ma trận vuông, nhận shape={A.shape}")
    return A


def _work(X: ArrayLike) -> np.ndarray:
    """Bản sao float (hoặc complex nếu X phức) để biến đổi mà không sửa đầu vào."""
    X = np.asarray(X)
    return np.array(X, dtype=complex if np.iscomplexobj(X) else float, copy=True)


def _scale(X: np.ndarray) -> float:
    """max|x_ij| (0 nếu rỗng): thước đo để đổi ngưỡng tuyệt đối thành tương đối."""
    return float(np.max(np.abs(X))) if X.size else 0.0


<<<<<<< HEAD
def _inner(a: np.ndarray, b: np.ndarray):
=======
def _inner(a: np.ndarray, b: np.ndarray) -> complex:
>>>>>>> origin/main
    """⟨a, b⟩ = Σ conj(a_i)·b_i (không dùng np.vdot/np.dot)."""
    return np.sum(np.conj(a) * b)


def _rref(A: ArrayLike, tol: float = DEFAULT_TOL) -> tuple[np.ndarray, list[int]]:
    """Dạng bậc thang rút gọn (Gauss–Jordan, chọn pivot lớn nhất theo cột). Trả (R, danh sách cột pivot)."""
    R = _work(_as_matrix(A, "A"))
    m, n = R.shape
    thr = tol * _scale(R)
    pivots: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        p = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[p, c]) <= thr:
            R[r:, c] = 0.0                       # cột không có pivot: coi các số rất nhỏ là 0
            continue
        R[[r, p]] = R[[p, r]]
        R[r] = R[r] / R[r, c]
        for i in range(m):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def _solve(A: ArrayLike, Bm: ArrayLike, tol: float = DEFAULT_TOL) -> np.ndarray:
    """Giải A·X = Bm bằng Gauss–Jordan trên (A | Bm) → (I | X). Raise ValueError nếu A suy biến.

    Tạm thời thay cho ch1.inverse_gj (chưa merge); khi Khang merge thì thay bằng hàm đó.
    """
    A = _as_square(A, "A")
    Bm = _as_matrix(Bm, "B")
    n = A.shape[0]
    if Bm.shape[0] != n:
        raise ValueError(f"A có {n} hàng nhưng vế phải có {Bm.shape[0]} hàng")
    dtype = complex if (np.iscomplexobj(A) or np.iscomplexobj(Bm)) else float
    M = np.hstack([np.asarray(A, dtype=dtype), np.asarray(Bm, dtype=dtype)])
    thr = tol * _scale(M[:, :n])
    for c in range(n):
        p = c + int(np.argmax(np.abs(M[c:, c])))
        if abs(M[p, c]) <= thr:
            raise ValueError("Ma trận suy biến (các cột phụ thuộc tuyến tính): không giải được")
        M[[c, p]] = M[[p, c]]
        M[c] = M[c] / M[c, c]
        for i in range(n):
            if i != c:
                M[i] = M[i] - M[i, c] * M[c]
    return M[:, n:]


def _det(A: np.ndarray) -> float:
    """Định thức bằng khử Gauss có đổi hàng (dùng cho Sylvester). Trả phần thực."""
    W = _work(A)
    n = W.shape[0]
    det = 1.0
    for c in range(n):
        p = c + int(np.argmax(np.abs(W[c:, c])))
        if abs(W[p, c]) < 1e-300:
            return 0.0
        if p != c:
            W[[c, p]] = W[[p, c]]
            det = -det
        det = det * W[c, c]
        for i in range(c + 1, n):
            W[i, c:] = W[i, c:] - (W[i, c] / W[c, c]) * W[c, c:]
    return float(np.real(det))


def _check_hermitian(W: np.ndarray, name: str = "A") -> None:
<<<<<<< HEAD
=======
    """Báo ValueError nếu W không đối xứng (Hermite) theo ngưỡng tương đối."""
>>>>>>> origin/main
    if np.max(np.abs(W - np.conj(W.T)), initial=0.0) > 1e-10 * max(1.0, _scale(W)):
        raise ValueError(f"{name} không đối xứng (Hermite)")


# ======================================================================================
# 1. Hệ vector: hạng, độc lập tuyến tính, cơ sở
# ======================================================================================

def rank_of_vectors(V: ArrayLike, tol: float = DEFAULT_TOL) -> int:
    r"""Hạng của hệ vector (= số chiều của không gian sinh) = số cột pivot của dạng bậc thang rút gọn.

    Parameters
    ----------
    V : array-like, shape (n, k), mỗi CỘT là một vector.
    tol : ngưỡng tương đối so với max|V|.

    Raises
    ------
    ValueError nếu V không phải mảng 2 chiều.

    Notes
    -----
    Độ phức tạp O(n·k·min(n, k)).

    Examples
    --------
    >>> rank_of_vectors([[1, 2, 0], [2, 4, 1]])
    2
    """
    return len(_rref(V, tol)[1])


def is_linearly_independent(V: ArrayLike, tol: float = DEFAULT_TOL) -> bool:
    """True nếu các cột của V độc lập tuyến tính (hạng = số cột). Hệ rỗng (k = 0) độc lập."""
    V = _as_matrix(V, "V")
    return rank_of_vectors(V, tol) == V.shape[1]


def extract_basis(V: ArrayLike, tol: float = DEFAULT_TOL) -> tuple[np.ndarray, list[int]]:
    """Trích cơ sở của span(cột V): các cột GỐC của V tại vị trí pivot.

    Returns
    -------
    (B, idx): B shape (n, r) gồm các cột gốc, idx là chỉ số cột (tăng dần).
    """
    idx = _rref(V, tol)[1]
    return _work(V)[:, idx], idx


# ======================================================================================
# 2. Chuẩn
# ======================================================================================

def norm_inf(x: ArrayLike) -> float:
    """‖x‖∞ = max|x_i| (vector rỗng → 0.0)."""
    x = _as_vector(x, "x")
    return float(np.max(np.abs(x))) if x.size else 0.0


def norm_p(x: ArrayLike, p: float) -> float:
    r"""Chuẩn p: ‖x‖ₚ = (Σ|x_i|ᵖ)^{1/p}, p ≥ 1 (p = inf → norm_inf).

    Tính theo m·(Σ|x_i/m|ᵖ)^{1/p} với m = max|x_i| để không tràn/underflow.

    Raises
    ------
    ValueError nếu x không 1 chiều, p < 1 hoặc p là NaN.
    """
    x = _as_vector(x, "x")
    if p != p or p < 1:
        raise ValueError(f"p phải ≥ 1, nhận p={p}")
    if p == math.inf:
        return norm_inf(x)
    a = np.abs(x)
    m = float(np.max(a)) if a.size else 0.0
    if m == 0.0:
        return 0.0
    return m * float(np.sum((a / m) ** p)) ** (1.0 / p)


def norm_2(x: ArrayLike) -> float:
    """‖x‖₂ = (Σ|x_i|²)^{1/2} (hỗ trợ số phức, chống tràn số)."""
    x = _as_vector(x, "x")
    return norm_p(x, 2)


def norm_frobenius(A: ArrayLike) -> float:
    """‖A‖_F = (Σ_ij |a_ij|²)^{1/2}."""
    A = _as_matrix(A, "A")
    return norm_p(A.reshape(-1), 2)


def unit_ball_points(p: float, n: int = 720) -> np.ndarray:
    """n điểm trên hình cầu đơn vị ‖x‖ₚ = 1 trong ℝ²: x = d/‖d‖ₚ với d = (cos θ, sin θ). Shape (n, 2)."""
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = np.zeros((n, 2))
    for i, t in enumerate(theta):
        d = np.array([math.cos(t), math.sin(t)])
        pts[i] = d / norm_p(d, p)
    return pts


<<<<<<< HEAD
def plot_unit_balls(ps=(1, 1.5, 2, 4, math.inf), path: str | None = None, n: int = 720):
=======
def plot_unit_balls(ps=(1, 1.5, 2, 4, math.inf), path: str | None = None, n: int = 720) -> "Figure":
>>>>>>> origin/main
    """Vẽ hình cầu đơn vị trong ℝ² cho nhiều chuẩn; lưu ra `path` nếu có. Trả về figure matplotlib."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    for p in ps:
        pts = unit_ball_points(p, n)
        closed = np.vstack([pts, pts[:1]])
        ax.plot(closed[:, 0], closed[:, 1], label="p = ∞" if p == math.inf else f"p = {p:g}")
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_title("Hình cầu đơn vị ‖x‖ₚ = 1 trong ℝ²")
    ax.legend(loc="upper right", fontsize=8)
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


# ======================================================================================
# 3. Đổi cơ sở
# ======================================================================================

def coordinates(B: ArrayLike, u: ArrayLike) -> np.ndarray:
    """Tọa độ [u]_B của u trong cơ sở B (cột của B): giải B·c = u. Raises ValueError nếu B suy biến."""
    B = _as_square(B, "B")
    u = _as_vector(u, "u")
    if u.shape[0] != B.shape[0]:
        raise ValueError(f"u có {u.shape[0]} phần tử nhưng B có {B.shape[0]} hàng")
    return _solve(B, u.reshape(-1, 1))[:, 0]


def change_of_basis_matrix(B: ArrayLike, S: ArrayLike) -> np.ndarray:
    r"""Ma trận chuyển P(B→S) = B*⁻¹·S* bằng khử Gauss–Jordan (B* | S*) → (I | P).

    Quy ước: cột j của P là tọa độ của s_j trong cơ sở B; [u]_B = P·[u]_S.

    Parameters
    ----------
    B, S : array-like, shape (n, n); các cột là hai cơ sở (độc lập tuyến tính).

    Raises
    ------
    ValueError nếu shape không khớp, hoặc B / S không phải cơ sở.
    """
    B = _as_square(B, "B")
    S = _as_square(S, "S")
    if B.shape != S.shape:
        raise ValueError(f"B và S phải cùng shape, nhận {B.shape} và {S.shape}")
    if not is_linearly_independent(S):
        raise ValueError("S không phải cơ sở (các cột phụ thuộc tuyến tính)")
    return _solve(B, S)


# ======================================================================================
# 4. Gram–Schmidt
# ======================================================================================

def gram_schmidt(V: ArrayLike, tol: float = DEFAULT_TOL, modified: bool = False) -> np.ndarray:
    r"""Trực chuẩn hóa Gram–Schmidt các cột của V.

        q̃_j = v_j − Σ_{i<j} ⟨q_i, v_j⟩ q_i ,   q_j = q̃_j / ‖q̃_j‖

    modified=False: cổ điển (dùng v_j gốc trong ⟨q_i, v_j⟩); True: modified GS (dùng vector đã bị trừ dần),
    ổn định số học hơn.

    Returns
    -------
    Q : shape (n, k), QᴴQ = I, span(Q[:, :j]) = span(V[:, :j]).

    Raises
    ------
    ValueError nếu V không 2 chiều, k > n, hoặc có cột phụ thuộc (‖q̃_j‖ ≤ tol·max|V|).

    Notes
    -----
    Độ phức tạp O(n·k²).
    """
    V = _as_matrix(V, "V")
    n, k = V.shape
    if k > n:
        raise ValueError(f"Có {k} vector trong không gian {n} chiều: chắc chắn phụ thuộc tuyến tính")
    W = _work(V)
    thr = tol * _scale(W)
    Q = np.zeros((n, k), dtype=W.dtype)
    for j in range(k):
        v = W[:, j].copy()
        for i in range(j):
            coef = _inner(Q[:, i], v if modified else W[:, j])
            v = v - coef * Q[:, i]
        nv = norm_2(v)
        if nv <= thr:
            raise ValueError(f"Cột {j} phụ thuộc tuyến tính vào các cột trước (‖q̃‖ = {nv:.3g})")
        Q[:, j] = v / nv
    return Q


# ======================================================================================
# 5. Ánh xạ tuyến tính: Ker, Im, ma trận, đổi cơ sở
# ======================================================================================

def kernel_basis(A: ArrayLike, tol: float = DEFAULT_TOL) -> np.ndarray:
    r"""Cơ sở của Ker A = {x : A x = 0}, shape (n, d), d = n − rank A (d = 0 → shape (n, 0)).

    Từ dạng bậc thang rút gọn R: mỗi cột tự do j cho một vector có x_j = 1, x_{cột pivot i} = −R[i, j].
    """
    R, piv = _rref(A, tol)
    n = R.shape[1]
    free = [j for j in range(n) if j not in piv]
    K = np.zeros((n, len(free)), dtype=R.dtype)
    for t, j in enumerate(free):
        K[j, t] = 1.0
        for i, pc in enumerate(piv):
            K[pc, t] = -R[i, j]
    return K


def image_basis(A: ArrayLike, tol: float = DEFAULT_TOL) -> np.ndarray:
    """Cơ sở của Im A: các cột pivot GỐC của A, shape (m, rank A)."""
    return extract_basis(A, tol)[0]


def linear_map_matrix(f: Callable[[np.ndarray], ArrayLike], n: int) -> np.ndarray:
    """Ma trận của f: ℝⁿ → ℝᵐ trong cơ sở chính tắc: cột j là f(e_j). Shape (m, n).

    Raises
    ------
    ValueError nếu n < 1 hoặc f không trả vector 1 chiều cùng độ dài.
    """
    if n < 1:
        raise ValueError("n phải ≥ 1")
    cols = []
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        col = np.asarray(f(e))
        if col.ndim != 1 or (cols and col.shape != cols[0].shape):
            raise ValueError("f phải trả vector 1 chiều có độ dài cố định")
        cols.append(col)
    return np.column_stack(cols).astype(complex if any(np.iscomplexobj(c) for c in cols) else float)


def is_linear_map(f: Callable[[np.ndarray], ArrayLike], n: int, trials: int = 20, seed: int = 0,
                  atol: float = 1e-9) -> bool:
    """Kiểm tra ngẫu nhiên f(αx + βy) = α f(x) + β f(y) trên `trials` bộ (x, y, α, β) (seed cố định).

    Chỉ là kiểm chứng số, không phải chứng minh; bắt được hàm có hằng số (affine) và phi tuyến thông thường.
    """
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        x, y = rng.normal(size=n), rng.normal(size=n)
        a, b = rng.normal(size=2)
        lhs, rhs = np.asarray(f(a * x + b * y)), a * np.asarray(f(x)) + b * np.asarray(f(y))
        if lhs.shape != rhs.shape or not np.allclose(lhs, rhs, atol=atol, rtol=1e-9):
            return False
    return True


def similar_matrix(A: ArrayLike, P: ArrayLike) -> np.ndarray:
    """Ma trận của toán tử trong cơ sở mới: A′ = P⁻¹·A·P (cột của P là cơ sở mới viết trong cơ sở cũ).

    Raises
    ------
    ValueError nếu A, P không vuông cùng cỡ hoặc P suy biến.
    """
    A = _as_square(A, "A")
    P = _as_square(P, "P")
    if A.shape != P.shape:
        raise ValueError(f"A và P phải cùng shape, nhận {A.shape} và {P.shape}")
    P_inv = _solve(P, np.eye(P.shape[0]))
    return matmul(P_inv, matmul(A, P))


# ======================================================================================
# 6. Trị riêng, vector riêng
# ======================================================================================

def char_poly(A: ArrayLike) -> np.ndarray:
    r"""Hệ số của det(λI − A) = λⁿ + c₁λⁿ⁻¹ + … + cₙ bằng thuật toán Faddeev–LeVerrier (không cần định thức).

        M_0 = 0, c_0 = 1;  M_k = A·M_{k−1} + c_{k−1}·I,  c_k = −tr(A·M_k)/k   (k = 1..n)

    Returns
    -------
    c : shape (n+1,), c[0] = 1, thứ tự từ bậc cao xuống thấp (giống np.poly).

    Notes
    -----
    O(n⁴) với matmul 3 vòng lặp. Khác det(A − λI) trong bài giảng một hệ số (−1)ⁿ.

    Examples
    --------
    >>> char_poly([[1, 2], [3, 4]])
    array([ 1., -5., -2.])
    """
    A = _work(_as_square(A, "A"))
    n = A.shape[0]
    if n < 1:
        raise ValueError("A phải có ít nhất 1 hàng")
    I = np.eye(n)
    c = np.zeros(n + 1, dtype=A.dtype)
    c[0] = 1.0
    M = np.zeros((n, n), dtype=A.dtype)
    for k in range(1, n + 1):
        M = matmul(A, M) + c[k - 1] * I
        c[k] = -np.sum(np.diag(matmul(A, M))) / k
    return c


def poly_roots(coeffs: ArrayLike, max_iter: int = 500, tol: float = 1e-14) -> np.ndarray:
    r"""Nghiệm phức của đa thức a₀zⁿ + … + aₙ bằng Durand–Kerner:

        z_i ← z_i − p(z_i) / Π_{j≠i}(z_i − z_j)    (a₀ ≠ 0 đã chuẩn hóa về 1)

    Returns
    -------
    ndarray complex shape (n,), sắp theo (Re, Im).

    Raises
    ------
    ValueError nếu coeffs không 1 chiều hoặc hệ số đầu bằng 0.

    Notes
    -----
    Nghiệm đơn: sai số ~1e-15. Nghiệm bội m: hội tụ tuyến tính, sai số ~ε^{1/m} (bội 2 → ~1e-8).
    Không báo lỗi khi chưa hội tụ trong max_iter vòng.
    """
    a = _as_vector(coeffs, "coeffs").astype(complex)
    if a.size == 0 or abs(a[0]) < 1e-300:
        raise ValueError("Hệ số bậc cao nhất phải khác 0")
    a = a / a[0]
    n = a.size - 1
    if n == 0:
        return np.zeros(0, dtype=complex)
    radius = 1.0 + float(np.max(np.abs(a[1:])))
    z = 0.5 * radius * np.exp(1j * (2.0 * math.pi * np.arange(n) / n + 0.4))
    for _ in range(max_iter):
        biggest = 0.0
        for i in range(n):
            p = a[0]
            for coef in a[1:]:                       # Horner
                p = p * z[i] + coef
            denom = 1.0 + 0.0j
            for j in range(n):
                if j != i:
                    denom = denom * (z[i] - z[j])
            if abs(denom) < 1e-300:
                z[i] = z[i] + 1e-8                   # hai ước lượng trùng nhau: dịch nhẹ
                continue
            dz = p / denom
            z[i] = z[i] - dz
            biggest = max(biggest, abs(dz))
        if biggest <= tol * (1.0 + float(np.max(np.abs(z)))):
            break
    return z[np.lexsort((z.imag, z.real))]


def eigenvalues(A: ArrayLike) -> np.ndarray:
    """Trị riêng (phức) của ma trận vuông A = nghiệm của char_poly(A). Ma trận đối xứng: nên dùng Jacobi."""
    return poly_roots(char_poly(A))


def eigenspace(A: ArrayLike, lam: complex, tol: float = 1e-6) -> np.ndarray:
    """Không gian riêng N_λ = Ker(A − λI): cơ sở shape (n, d). d = 0 (shape (n, 0)) nếu λ không là trị riêng.

    `tol` mặc định 1e-6 vì λ thường là nghiệm xấp xỉ (nghiệm bội sai số ~1e-8).
    """
    A = _as_square(A, "A")
    M = _work(A) - lam * np.eye(A.shape[0])
    return kernel_basis(M, tol)


def orthogonal_diagonalize(A: ArrayLike, tol: float = 1e-12, max_sweeps: int = 100) -> tuple[np.ndarray, np.ndarray]:
    r"""Chéo hóa trực giao ma trận đối xứng thực bằng Jacobi cyclic: A = P·diag(w)·Pᵀ.

    Với mỗi cặp (p, q), phép quay Givens J (c, s trên mặt phẳng p–q) triệt tiêu a_pq:
        θ = (a_qq − a_pp)/(2 a_pq),  t = sgn θ/(|θ| + √(θ²+1)),  c = 1/√(t²+1),  s = t·c
        A ← JᵀAJ,  V ← VJ.   Lặp các sweep đến khi ‖off(A)‖_F ≤ tol·‖A‖_F.

    Returns
    -------
    (w, P): w shape (n,) tăng dần; P shape (n, n) trực giao, cột j là vector riêng đơn vị của w[j]
    (dấu: thành phần khác 0 đầu tiên của mỗi cột dương).

    Raises
    ------
    ValueError nếu A không vuông, không đối xứng thực, hoặc không hội tụ sau max_sweeps.

    Notes
    -----
    O(n³) mỗi sweep, thường 5–10 sweep. Phép quay trực giao nên P giữ trực giao, JᵀAJ giữ đối xứng.
    """
    A = _as_square(A, "A")
    if np.iscomplexobj(A):
        raise ValueError("Chỉ hỗ trợ ma trận đối xứng thực")
    W = _work(A)
    n = W.shape[0]
    if np.max(np.abs(W - W.T), initial=0.0) > 1e-10 * max(1.0, _scale(W)):
        raise ValueError("A không đối xứng")
    V = np.eye(n)
    fro = norm_frobenius(W)
    if n > 0 and fro > 0.0:
        skip = 0.1 * tol * fro / n                   # bỏ qua phần tử ngoài đường chéo quá nhỏ
        for _ in range(max_sweeps):
            if math.sqrt(2.0) * norm_frobenius(np.triu(W, 1)) <= tol * fro:
                break
            for p in range(n - 1):
                for q in range(p + 1, n):
                    apq = W[p, q]
                    if abs(apq) <= skip:
                        continue
                    theta = (W[q, q] - W[p, p]) / (2.0 * apq)
                    t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                    c = 1.0 / math.sqrt(t * t + 1.0)
                    s = t * c
                    for M, axis in ((W, 1), (W, 0), (V, 1)):     # W ← W·J, W ← Jᵀ·W, V ← V·J
                        if axis == 1:
                            xp, xq = M[:, p].copy(), M[:, q].copy()
                            M[:, p], M[:, q] = c * xp - s * xq, s * xp + c * xq
                        else:
                            xp, xq = M[p, :].copy(), M[q, :].copy()
                            M[p, :], M[q, :] = c * xp - s * xq, s * xp + c * xq
        else:
            raise ValueError(f"Jacobi không hội tụ sau {max_sweeps} sweep")
    w = np.array(np.diag(W))
    order = np.argsort(w)
    w, V = w[order], V[:, order]
    for j in range(n):                               # chuẩn hóa dấu
        nz = np.nonzero(np.abs(V[:, j]) > 1e-10)[0]
        if nz.size and V[nz[0], j] < 0:
            V[:, j] = -V[:, j]
    return w, V


def matrix_power_diag(A: ArrayLike, k: int) -> np.ndarray:
    """Aᵏ = P·Dᵏ·Pᵀ cho A đối xứng thực (k nguyên; k < 0 cần A khả nghịch).

    Raises
    ------
    ValueError nếu k không nguyên, hoặc k < 0 mà A có trị riêng ≈ 0.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k phải là số nguyên, nhận {k!r}")
    w, P = orthogonal_diagonalize(A)
    if k < 0 and np.min(np.abs(w), initial=math.inf) <= 1e-10 * max(1.0, float(np.max(np.abs(w), initial=0.0))):
        raise ValueError("A suy biến (có trị riêng ≈ 0): không có lũy thừa âm")
    return matmul(P * (w.astype(float) ** int(k)), P.T)


# ======================================================================================
# 7. Xác định dương: Sylvester, Cholesky
# ======================================================================================

def leading_principal_minors(A: ArrayLike) -> np.ndarray:
    """Các định thức con chính cấp 1..n: Δ_k = det(A[:k, :k]). Shape (n,).

    Raises ValueError nếu A không vuông.
    """
    A = _as_square(A, "A")
    return np.array([_det(A[:k, :k]) for k in range(1, A.shape[0] + 1)])


def sylvester_positive_definite(A: ArrayLike, tol: float = 1e-12) -> bool:
    """Tiêu chuẩn Sylvester: A đối xứng xác định dương ⇔ Δ_k > 0 với mọi k = 1..n.

    Ngưỡng tương đối: Δ_k > tol·max|A|ᵏ (bán xác định dương, Δ = 0, cho False).

    Raises
    ------
    ValueError nếu A không vuông hoặc không đối xứng.
    """
    A = _as_square(A, "A")
    W = _work(A)
    _check_hermitian(W)
    s = _scale(W)
    minors = leading_principal_minors(W)
    return bool(all(m > tol * s ** (k + 1) for k, m in enumerate(minors)))


def cholesky(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    r"""Phân rã Cholesky A = L·Lᴴ, L tam giác dưới, đường chéo dương thực.

        L_jj = √(A_jj − Σ_{k<j}|L_jk|²),   L_ij = (A_ij − Σ_{k<j} L_ik·conj(L_jk)) / L_jj   (i > j)

    Parameters
    ----------
    A : array-like (n, n), đối xứng thực hoặc Hermite, xác định dương.
    tol : pivot phải > tol·max|A|.

    Raises
    ------
    ValueError nếu A không vuông / không đối xứng (Hermite) / không xác định dương (nêu chỉ số pivot).

    Notes
    -----
    O(n³/3). Không cần chọn pivot vì A xác định dương.
    """
    A = _as_square(A, "A")
    W = _work(A)
    _check_hermitian(W)
    n = W.shape[0]
    thr = tol * _scale(W)
    L = np.zeros((n, n), dtype=W.dtype)
    for j in range(n):
        s = float(np.real(W[j, j])) - float(np.sum(np.abs(L[j, :j]) ** 2))
        if s <= thr:
            raise ValueError(f"A không xác định dương: pivot thứ {j} = {s:.3g} ≤ ngưỡng")
        L[j, j] = math.sqrt(s)
        for i in range(j + 1, n):
            L[i, j] = (W[i, j] - np.sum(L[i, :j] * np.conj(L[j, :j]))) / L[j, j]
    return L


# ======================================================================================
# 8. Ứng dụng ML: PCA từ đầu
# ======================================================================================

def pca(X: ArrayLike, k: int) -> dict:
    r"""PCA từ đầu: ma trận hiệp phương sai → chéo hóa trực giao → chiếu lên k thành phần.

        Xc = X − mean,  C = XcᵀXc/(N−1),  C = P·diag(λ)·Pᵀ,  Z = Xc·P_k  (k trị riêng lớn nhất)

    Parameters
    ----------
    X : array-like (N, d), mỗi hàng là một mẫu (N ≥ 2); k : 1 ≤ k ≤ d.

    Returns
    -------
    dict(mean (d,), components (d, k), scores (N, k), explained_variance (k,), explained_ratio (k,))
    với explained_ratio = λ_i / Σλ (tỷ lệ phương sai giữ lại của từng thành phần).

    Raises
    ------
    ValueError nếu X không 2 chiều, N < 2, hoặc k ngoài [1, d].
    """
    X = _work(_as_matrix(X, "X"))
    N, d = X.shape
    if N < 2:
        raise ValueError("Cần ít nhất 2 mẫu")
    if not 1 <= k <= d:
        raise ValueError(f"k phải trong [1, {d}], nhận k={k}")
    mean = np.mean(X, axis=0)
    Xc = X - mean
    C = matmul(Xc.T, Xc) / (N - 1)
    C = (C + C.T) / 2.0                              # loại sai số làm tròn bất đối xứng
    w, P = orthogonal_diagonalize(C)
    idx = np.argsort(-w)[:k]
    comps = P[:, idx]
    return {
        "mean": mean,
        "components": comps,
        "scores": matmul(Xc, comps),
        "explained_variance": w[idx],
        "explained_ratio": w[idx] / float(np.sum(w)),
    }
