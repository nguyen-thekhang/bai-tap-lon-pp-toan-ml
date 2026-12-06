"""Bài tự đặt (cơ bản): biện luận hệ A(m)x = (1, 1, 1)ᵀ theo m, với A(m) = [[m, 1, 1], [1, m, 1], [1, 1, m]].

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.tu_dat_he_phuong_trinh
"""
import numpy as np

from mlmath.ch1 import classify_system, inverse_gj, matmul

from chapters.ch1_linear_algebra.bai.tim_m_kha_nghich import A_of


def main() -> None:
    b = np.ones(3)
    print(f"{'m':>4}  {'loai':<14} nghiem / doi chieu 1/(m+2)")
    for m in (-3, -2, 0, 1, 2, 5):
        A = A_of(m)
        kind = classify_system(A, b)
        if kind == "duy_nhat":
            x = matmul(inverse_gj(A), b.reshape(3, 1))[:, 0]
            print(f"{m:>4}  {kind:<14} x = {np.round(x, 6).tolist()}  | 1/(m+2) = {1 / (m + 2):.6f}")
        else:
            print(f"{m:>4}  {kind:<14}")

    A4 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    print("4 PT 3 an, b = (1,2,3,6):", classify_system(A4, [1, 2, 3, 6]))
    print("4 PT 3 an, b = (1,2,3,7):", classify_system(A4, [1, 2, 3, 7]))
    print("2 PT 3 an, b = (3,3)    :", classify_system([[1, 1, 1], [0, 1, 2]], [3, 3]))


if __name__ == "__main__":
    main()
