"""Bài: phương trình ma trận (X − A)·Aᵀ = B và lũy thừa ma trận đường chéo (slide Chương 1, tr. 12, Vd 2 và Vd 4).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.phuong_trinh_ma_tran
"""
import numpy as np
from numpy.typing import ArrayLike

from mlmath.ch1 import add, det_triangular, inverse_gj, matmul, matrix_power, transpose

np.set_printoptions(precision=4, suppress=True)

# Slide Chương 1, tr. 12, Vd 1 (Vd 2 dùng lại A, B này)
A_SLIDE = [[-1, 0, 1, -1], [2, 1, -3, 4], [1, 2, -2, 8], [-2, 0, 2, 1]]
B_SLIDE = [[1, 1, 1, 1], [2, 2, 3, 5], [3, 3, 4, 5], [1, 1, 1, 2]]


def solve_X(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    """Nghiệm X = A + B·(Aᵀ)⁻¹ của (X − A)·Aᵀ = B.

    A, B shape (n, n); A khả nghịch. Raises ValueError nếu shape sai hoặc A suy biến (từ inverse_gj).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A phải vuông, nhận shape {A.shape}")
    if B.shape != A.shape:
        raise ValueError(f"B phải cùng shape {A.shape} với A (vì X − A phải cùng cỡ A), nhận {B.shape}")
    At_inv = inverse_gj(transpose(A))                   # (Aᵀ)⁻¹, báo lỗi nếu A suy biến
    return add(A, matmul(B, At_inv))                    # nhân (Aᵀ)⁻¹ bên PHẢI


def residual(X: np.ndarray, A: ArrayLike, B: ArrayLike) -> float:
    """max |(X − A)·Aᵀ − B| để kiểm tra nghiệm."""
    A = np.asarray(A, dtype=float)
    lhs = matmul(add(X, -A), transpose(A))
    return float(np.max(np.abs(lhs - np.asarray(B, dtype=float))))


def main() -> None:
    print("(s) Slide Vd 2: det A =", round(float(det_triangular(A_SLIDE)), 12),
          "| det B =", round(float(det_triangular(B_SLIDE)), 12), "(B suy bien van giai duoc, chi can A kha nghich)")
    Xs = solve_X(A_SLIDE, B_SLIDE)
    print("    X =\n", Xs, "\n    3X =\n", np.round(3 * Xs, 10), "\n    sai so the lai =", residual(Xs, A_SLIDE, B_SLIDE))

    A = [[1, 2], [3, 5]]
    B = [[1, 0], [2, 1]]
    X = solve_X(A, B)
    print("(a) X =\n", X, "\n    sai so the lai =", residual(X, A, B))

    A3 = [[1, 2, -1], [1, 2, 1], [2, 3, 0]]
    X3 = solve_X(A3, np.eye(3))
    print("(b) X =\n", X3, "\n    sai so the lai =", residual(X3, A3, np.eye(3)))

    D = np.diag([2, -1, 3])
    print("(c) D^5 =\n", matrix_power(D, 5), "\n    diag(2^5, (-1)^5, 3^5) = diag(32, -1, 243)")

    try:
        solve_X([[1, 2], [2, 4]], np.eye(2))
    except ValueError as e:
        print("A suy bien:", e)


if __name__ == "__main__":
    main()
