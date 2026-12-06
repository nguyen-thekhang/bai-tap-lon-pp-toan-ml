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

VD1_SLIDE = [[1, 2, 3, 3], [5, 6, 7, 8], [4, 4, 4, 5]]                                   # slide tr. 10
VD2_SLIDE = [[1, 2, 3, 1, 2], [2, 3, 1, 2, 3], [3, 1, 2, 3, 1], [3, 5, 4, 3, 5]]         # slide tr. 11
print("Slide Vd 1 (3x4): rank =", rank(VD1_SLIDE), "(tinh tay: 2)")
print("Slide Vd 2 (4x5): rank =", rank(VD2_SLIDE), "(slide: 3)")

B = [[1.0, 1.0], [1.0, 1.0 + 1e-14]]
print("Gan suy bien [[1, 1], [1, 1 + 1e-14]]:")
print("  tol mac dinh (1e-10) -> rank =", rank(B))
print("  tol = 1e-16          -> rank =", rank(B, tol=1e-16))
