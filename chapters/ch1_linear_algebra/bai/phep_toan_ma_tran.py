"""Bài: phép toán ma trận tự viết – chuyển vị, chuyển vị liên hợp, cộng, lũy thừa (Chương 1, cài đặt bắt buộc).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.phep_toan_ma_tran
"""
import numpy as np

from mlmath.ch1 import add, conj_transpose, matmul, matrix_power, transpose


def main() -> None:
    A = np.array([[1, 2, 3], [4, 5, 6]])
    print("A =\n", A)
    print("A^T =\n", transpose(A))

    Z = np.array([[1 + 2j, 3], [4j, 5 - 1j]])
    print("Z^H =\n", conj_transpose(Z))

    print("[[1, 2], [3, 4]] + [[10, 20], [30, 40]] =\n", add([[1, 2], [3, 4]], [[10, 20], [30, 40]]))

    S = np.array([[-1, 0], [3, -6], [4, 9]])                                  # slide tr. 3, vd 1
    T = np.array([[-1 + 2j, 0], [3, 6 - 3j], [4 + 1j, 9 - 4j]])
    print("Slide vd 1: A^T =\n", transpose(S), "\n  B^H =\n", conj_transpose(T))
    P = np.array([[1, 0, -2], [2, 3, -1]])                                    # slide tr. 5, VD 3
    Q = np.array([[3, -4, 2], [-5, 1, 5]])
    print("Slide VD 3: 3P - 2Q =\n", add(3 * P, -2 * Q))

    F = np.array([[1, 1], [1, 0]])
    print("[[1, 1], [1, 0]]^10 =\n", matrix_power(F, 10), "(F11, F10, F9 = 89, 55, 34)")
    print("[[2]]^40 =", matrix_power([[2]], 40)[0, 0], "(2^40 = 1099511627776)")

    B = np.array([[1, 0, 2], [0, 1, 1], [3, 0, 1]])
    C = np.array([[2, 1, 0], [1, 0, 1], [0, 2, 1]])
    lhs, rhs = transpose(matmul(B, C)), matmul(transpose(C), transpose(B))
    print("(BC)^T == C^T B^T:", np.array_equal(lhs, rhs))

    print("NumPy tu broadcasting (2,3) + (1,3):", (np.ones((2, 3)) + np.ones((1, 3))).shape)
    try:
        add(np.ones((2, 3)), np.ones((1, 3)))
    except ValueError as e:
        print("add bao loi:", e)


if __name__ == "__main__":
    main()
