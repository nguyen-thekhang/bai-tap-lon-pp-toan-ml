"""Bài: định thức bằng biến đổi sơ cấp về dạng tam giác (Chương 1, đề mẫu bài giảng).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.dinh_thuc_tam_giac
"""
from mlmath.ch1 import det_triangular

cases = {
    "de mau [[1, 2, -1], [1, 2, 1], [2, 3, 0]]": [[1, 2, -1], [1, 2, 1], [2, 3, 0]],
    "2x2 [[4, 7], [2, 6]]": [[4, 7], [2, 6]],
    "doi hang [[0, 1], [1, 0]]": [[0, 1], [1, 0]],
    "suy bien [[1, 2], [2, 4]]": [[1, 2], [2, 4]],
}
for name, A in cases.items():
    print(f"det {name} = {round(float(det_triangular(A)), 12)}")
