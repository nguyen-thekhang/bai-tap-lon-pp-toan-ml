"""Bài: ma trận nghịch đảo bằng Gauss–Jordan (Chương 1, đề mẫu bài giảng và slide tr. 12, Vd 1).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.nghich_dao_gj
"""
import numpy as np

from mlmath.ch1 import det_triangular, inverse_gj, matmul

A = np.array([[1.0, 2.0, -1.0],
              [1.0, 2.0, 1.0],
              [2.0, 3.0, 0.0]])

# Slide Chương 1, tr. 12, Vd 1
A1 = np.array([[-1, 0, 1, -1], [2, 1, -3, 4], [1, 2, -2, 8], [-2, 0, 2, 1]])
B1 = np.array([[1, 1, 1, 1], [2, 2, 3, 5], [3, 3, 4, 5], [1, 1, 1, 2]])


def main() -> None:
    print("A =")
    print(A)
    print("det A =", round(float(det_triangular(A)), 12), "(khac 0 nen A kha nghich)")

    A_inv = inverse_gj(A)
    print("A^-1 =")
    print(A_inv)
    print("2 * A^-1 (de so voi adj A) =")
    print(np.round(2 * A_inv, 12))
    print("Kiem tra A * A^-1 (lam tron 12 chu so):")
    print(np.round(matmul(A, A_inv), 12))

    try:
        inverse_gj([[1.0, 2.0], [2.0, 4.0]])
    except ValueError as e:
        print("Ma tran suy bien [[1, 2], [2, 4]] ->", type(e).__name__)

    print("\nSlide Vd 1: det A1 =", round(float(det_triangular(A1)), 12))
    print("3 * A1^-1 (de so voi dap an huu ti) =")
    print(np.round(3 * inverse_gj(A1), 10))
    try:
        inverse_gj(B1)
    except ValueError as e:
        print("B1 (cot 1 = cot 2) ->", type(e).__name__, ":", e)


if __name__ == "__main__":
    main()
