"""Bài: ma trận nghịch đảo bằng Gauss–Jordan (Chương 1, đề mẫu bài giảng).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.nghich_dao_gj
"""
import numpy as np

from mlmath.ch1 import det_triangular, inverse_gj, matmul

A = np.array([[1.0, 2.0, -1.0],
              [1.0, 2.0, 1.0],
              [2.0, 3.0, 0.0]])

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
