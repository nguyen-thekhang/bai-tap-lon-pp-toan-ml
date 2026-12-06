"""Bài: hạng của ma trận bằng biến đổi về dạng bậc thang (Chương 1, đề mẫu bài giảng).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.hang_ma_tran
"""
import numpy as np

from mlmath.ch1 import rank

A = np.array([[1, 2, 0, 1, 3],
              [2, 4, 1, 3, 7],
              [3, 6, 1, 4, 10]])
print("A (3x5) =")
print(A)
print("rank A =", rank(A))
print("rank A^T =", rank(A.T), "(phai bang rank A)")

B = [[1.0, 1.0], [1.0, 1.0 + 1e-14]]
print("Gan suy bien [[1, 1], [1, 1 + 1e-14]]:")
print("  tol mac dinh (1e-10) -> rank =", rank(B))
print("  tol = 1e-16          -> rank =", rank(B, tol=1e-16))
