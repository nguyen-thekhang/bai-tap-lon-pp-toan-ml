"""VD1: bài toán vận tải nhà xuất bản (S > R), pilot lần 2.

Giải cả mô hình mở 4 biến và mô hình đóng 6 biến, đối chiếu với đáp án
tính tay f* = 64 000 nghìn đồng và kiểm tối ưu bằng thế vị.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import (basis_from_solution, solve_transportation,
                        transportation_potentials)

# Kho C, D gửi sách tới tỉnh A, B. Cước: nghìn đồng/cuốn.
COST = np.array([[50.0, 80.0],
                 [100.0, 40.0]])
SUPPLY = np.array([1000.0, 800.0])
DEMAND = np.array([800.0, 600.0])


def solve_open_model(cost, supply, demand):
    """Mô hình 4 biến: hàng <= cung, cột = cầu."""
    m, n = cost.shape
    a_ub = np.zeros((m, m * n))
    for i in range(m):
        a_ub[i, i * n:(i + 1) * n] = 1.0
    a_eq = np.zeros((n, m * n))
    for j in range(n):
        a_eq[j, j::n] = 1.0
    result = linprog(cost.ravel(), A_ub=a_ub, b_ub=supply,
                     A_eq=a_eq, b_eq=demand, bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(f"linprog failed: {result.message}")
    x = result.x.reshape(m, n)
    x[np.abs(x) < 1e-9] = 0.0
    return x, float(np.sum(cost * x))


def main():
    x_open, f_open = solve_open_model(COST, SUPPLY, DEMAND)
    print("Mô hình mở 4 biến:")
    print(x_open)
    print(f"f* = {f_open:,.0f} nghìn đồng")

    closed = solve_transportation(COST, SUPPLY, DEMAND)
    print("\nMô hình đóng 6 biến (thêm điểm thu giả):")
    print(closed["x"])
    print(f"f* = {closed['objective']:,.0f} nghìn đồng, dummy = {closed['dummy']}")

    basis = basis_from_solution(closed["x"])
    u, v, delta = transportation_potentials(closed["cost"], basis)
    print("\nThế vị: u =", u, " v =", v)
    print("Δ =\n", delta)
    print("Mọi Δ >= 0:", bool(np.all(delta >= -1e-9)))


if __name__ == "__main__":
    main()
