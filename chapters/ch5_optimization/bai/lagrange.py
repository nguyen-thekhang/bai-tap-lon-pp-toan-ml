"""Nhân tử Lagrange: cực tiểu x^2 + y^2 với ràng buộc x + y = 1.

Nghiệm giải tích: điểm gần gốc toạ độ nhất trên đường thẳng x + y = 1 là
(0.5, 0.5), giá trị 0.5, nhân tử lambda = -1 theo quy ước KKT trong
mlmath.ch5.lagrange_equality.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import lagrange_equality


def main():
    result = lagrange_equality(2 * np.eye(2), [0, 0], [[1, 1]], [1])
    print("x =", result["x"])
    print("lambda =", result["lambda"])
    print(f"f* = {result['objective']}")
    print("Kiểm tra ràng buộc x + y =", result["x"].sum())


if __name__ == "__main__":
    main()
