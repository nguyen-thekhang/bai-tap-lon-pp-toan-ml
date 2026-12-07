"""Bài: nhận dạng các dạng ma trận đặc biệt (Chương 1, cài đặt bắt buộc).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.nhan_dang_ma_tran
"""
import numpy as np

from mlmath.ch1 import (is_diagonal, is_hermitian, is_lower_triangular, is_row_echelon, is_symmetric,
                        is_upper_triangular)

MATRICES = [
    ("I3", np.eye(3)),
    ("tam giac tren", [[1, 2, 3], [0, 4, 5], [0, 0, 6]]),
    ("tam giac duoi", [[1, 0, 0], [2, 3, 0], [4, 5, 6]]),
    ("bac thang 3x5", [[1, 2, 0, 1, 3], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0]]),
    ("[[0,1],[1,0]]", [[0, 1], [1, 0]]),
    ("Hermitian", [[2, 1 - 1j], [1 + 1j, 3]]),
    ("doi xung phuc", [[1, 2j], [2j, 1]]),
    ("cheo phuc", [[1j, 0], [0, 2]]),
    ("0 (3x3)", np.zeros((3, 3))),
    ("hang 0 o giua", [[1, 2], [0, 0], [0, 3]]),
    ("0 (2x3)", np.zeros((2, 3))),
    ("slide VD2 A", [[1, 2, 3, 0], [0, 3, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]),
    ("slide VD2 B", [[1, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]]),
    ("slide VD2 C", [[2, 0, 1], [0, -1, 9], [0, 0, 4], [0, 0, 0]]),
    ("slide VD2 D", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 5]]),
]
CHECKS = [("BT", is_row_echelon), ("TGT", is_upper_triangular), ("TGD", is_lower_triangular),
          ("Cheo", is_diagonal), ("DX", is_symmetric), ("Herm", is_hermitian)]


def main() -> None:
    print(f"{'Ma tran':<16}" + "".join(f"{name:>6}" for name, _ in CHECKS))
    for label, M in MATRICES:
        row = "".join(f"{('D' if f(M) else 'S'):>6}" for _, f in CHECKS)
        print(f"{label:<16}{row}")
    near = [[1, 1e-15], [0, 1]]
    print("[[1, 1e-15], [0, 1]] tam giac duoi: tol mac dinh ->", is_lower_triangular(near),
          "| tol=0 ->", is_lower_triangular(near, tol=0.0))


if __name__ == "__main__":
    main()
