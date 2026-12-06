"""Bài: ma trận nghịch đảo bằng ma trận phụ hợp, so sánh với Gauss–Jordan (Chương 1, cài đặt bắt buộc + đề mẫu).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.nghich_dao_phu_hop
"""
import numpy as np

from mlmath.ch1 import det_laplace, inverse_adjugate, inverse_gj, matmul

np.set_printoptions(precision=4, suppress=True)


def main() -> None:
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]])
    A_inv = inverse_adjugate(A)
    print("De mau A =\n", A)
    print("det A (Laplace, chinh xac) =", det_laplace(A))
    print("2 * A^-1 (= adj A) =\n", 2 * A_inv)
    print("A * A^-1 =\n", matmul(A, A_inv))
    print("max |adjugate - Gauss-Jordan| =", float(np.max(np.abs(A_inv - inverse_gj(A)))))

    for M in ([[1, 2], [2, 4]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 1], [1, 1 + 1e-14]]):
        try:
            inverse_adjugate(M)
            print(M, "-> kha nghich")
        except ValueError as e:
            print(M, "-> adjugate:", e)
        try:
            inverse_gj(M)
        except ValueError:
            print("   Gauss-Jordan cung bao suy bien (nhat quan)")


if __name__ == "__main__":
    main()
