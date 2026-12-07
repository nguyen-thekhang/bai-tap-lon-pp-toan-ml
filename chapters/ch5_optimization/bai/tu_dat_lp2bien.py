"""Bài tự đặt cơ bản: LP 2 biến kèm vùng chấp nhận.

Cực tiểu -3x - 2y với x + y <= 4, x <= 2, y <= 3, x, y >= 0. Đáp án tính
tay tại đỉnh (2, 2) với giá trị -10: các đỉnh còn lại cho -6, -6, -9, 0.
Script giải bằng linprog, liệt kê đỉnh và vẽ vùng chấp nhận.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

C = np.array([-3.0, -2.0])
A_UB = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
B_UB = np.array([4.0, 2.0, 3.0])
VERTICES = [(0, 0), (2, 0), (2, 2), (1, 3), (0, 3)]


def main():
    result = linprog(C, A_ub=A_UB, b_ub=B_UB, bounds=(0, None), method="highs")
    print("Nghiệm linprog:", result.x, " giá trị:", result.fun)
    for vertex in VERTICES:
        print(f"  đỉnh {vertex}: f = {C @ np.array(vertex):.0f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    polygon = np.array(VERTICES + [VERTICES[0]])
    plt.figure(figsize=(5, 5))
    plt.fill(polygon[:, 0], polygon[:, 1], alpha=0.3)
    plt.plot(polygon[:, 0], polygon[:, 1], marker="o")
    plt.plot(result.x[0], result.x[1], marker="*", markersize=16)
    plt.xlabel("x")
    plt.ylabel("y")
    out = Path(__file__).with_name("lp_vung_chap_nhan.png")
    plt.savefig(out, dpi=150)
    print(f"Đã lưu đồ thị vùng chấp nhận: {out.name}")


if __name__ == "__main__":
    main()
