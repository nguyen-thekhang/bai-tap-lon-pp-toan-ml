"""Bài: tìm m để A(m) = [[m + 1, 1, 3], [2, m + 2, 0], [2m, 1, 3]] khả nghịch (slide Chương 1, tr. 12, Vd 6).

Cách làm: mỗi phần tử của A(m) có bậc ≤ 1 theo m nên det A(m) là đa thức bậc ≤ 3. Tính det tại 4 giá trị m (Laplace,
chính xác với số nguyên), giải hệ Vandermonde bằng inverse_gj để lấy hệ số, tìm nghiệm nguyên bằng định lý nghiệm
hữu tỉ, rồi kiểm tra tổng bội bằng bậc (nếu thiếu thì còn nghiệm không nguyên, phải báo).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.tim_m_kha_nghich
"""
from collections.abc import Callable

import numpy as np

from mlmath.ch1 import det_laplace, det_triangular, inverse_gj, matmul, rank


def A_of(m: float) -> np.ndarray:
    """Ma trận đề bài A(m) của slide Chương 1, tr. 12, Vd 6."""
    return np.array([[m + 1, 1, 3], [2, m + 2, 0], [2 * m, 1, 3]])


def det_poly_coeffs(A_of: Callable[[int], np.ndarray], degree: int, tol: float = 1e-9) -> np.ndarray:
    """Hệ số nguyên c₀…c_degree của det A(m) = Σ cⱼ mʲ, bằng nội suy tại m = 0, 1, …, degree.

    Raises ValueError nếu hệ số nội suy không gần số nguyên (sai bậc hoặc A(m) không có hệ số nguyên).
    """
    ms = list(range(degree + 1))
    d = np.array([[float(det_laplace(A_of(m)))] for m in ms])           # (degree+1, 1)
    V = np.array([[float(m) ** j for j in range(degree + 1)] for m in ms])  # Vandermonde
    c = matmul(inverse_gj(V), d)[:, 0]
    c_int = np.rint(c)
    if np.max(np.abs(c - c_int)) > tol:
        raise ValueError(f"Hệ số nội suy không nguyên: {c}")
    return c_int.astype(int)


def poly_eval(c: np.ndarray, x: int) -> int:
    """p(x) = Σ cⱼ xʲ với hệ số và x nguyên (tính chính xác)."""
    return sum(int(cj) * x ** j for j, cj in enumerate(c))


def poly_deriv(c: np.ndarray) -> np.ndarray:
    """Hệ số của p′(x)."""
    return np.array([j * int(c[j]) for j in range(1, len(c))], dtype=int)


def poly_degree(c: np.ndarray) -> int:
    """Bậc thật của p (bỏ các hệ số 0 ở bậc cao). Raises ValueError nếu p ≡ 0."""
    nonzero = [j for j, cj in enumerate(c) if cj != 0]
    if not nonzero:
        raise ValueError("Đa thức đồng nhất 0: det A(m) = 0 với mọi m")
    return nonzero[-1]


def integer_roots(c: np.ndarray) -> list[tuple[int, int]]:
    """Các nghiệm nguyên của p kèm bội: thử mọi ước ± của hệ số khác 0 thấp nhất (định lý nghiệm hữu tỉ)."""
    k0 = next(j for j, cj in enumerate(c) if cj != 0)                   # p(x) = x^k0 · q(x)
    roots = [(0, k0)] if k0 > 0 else []
    c0 = abs(int(c[k0]))
    for r in sorted({s * q for q in range(1, c0 + 1) if c0 % q == 0 for s in (1, -1)}):
        if poly_eval(c, r) == 0:
            mult, cc = 0, np.array(c)
            while len(cc) > 0 and poly_eval(cc, r) == 0:
                mult, cc = mult + 1, poly_deriv(cc)
            roots.append((r, mult))
    return roots


def main() -> None:
    for m in (0, 1, 2, 3):
        print(f"det A({m}) = {det_laplace(A_of(m))}")
    c = det_poly_coeffs(A_of, 3)
    print("He so c0..c3 =", c.tolist(), "=> det A(m) = -3m^2 - 3m + 6 = -3(m - 1)(m + 2)")
    roots = integer_roots(c)
    deg = poly_degree(c)
    print("Nghiem (gia tri, boi):", roots)
    found = sum(mult for _, mult in roots)
    print(f"Tong boi = {found}, bac = {deg}:", "du nghiem" if found == deg else "CON NGHIEM KHONG NGUYEN, chua ket luan")
    if found == deg:
        print("=> A(m) kha nghich khi m khong thuoc", [r for r, _ in roots])
    for m in (1, -2, 0):
        print(f"rank A({m}) = {rank(A_of(m))}")
    for m in (1, -2):
        try:
            inverse_gj(A_of(m))
        except ValueError:
            print(f"inverse_gj(A({m})) bao suy bien (dung)")
    e = 1e-9
    print("m = 1 + 1e-9: det_triangular =", float(det_triangular(A_of(1 + e))), "(ly thuyet -9.000000003e-09)")


if __name__ == "__main__":
    main()
