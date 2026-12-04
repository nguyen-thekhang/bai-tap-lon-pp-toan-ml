"""VD2: vận tải xi măng (S < R). Đáp án đối chiếu f* = 700 nghìn đồng."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import (basis_from_solution, solve_transportation,
                        transportation_potentials)

COST = np.array([[8.0, 5.0, 6.0],
                 [4.0, 7.0, 5.0],
                 [6.0, 4.0, 9.0]])
SUPPLY = np.array([60.0, 50.0, 40.0])
DEMAND = np.array([70.0, 60.0, 50.0])


def main():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    print("Nghiệm đóng 4x3 (hàng cuối là điểm phát giả A4):")
    print(result["x"])
    print(f"f* = {result['objective']:,.0f} nghìn đồng, dummy = {result['dummy']}")
    print("B1 thiếu 20 tấn, B3 thiếu 10 tấn, B2 nhận đủ.")
    basis = basis_from_solution(result["x"])
    u, v, delta = transportation_potentials(result["cost"], basis)
    print("Thế vị: u =", u, " v =", v)
    print("Δ =\n", delta)
    print("Mọi Δ >= 0:", bool(np.all(delta >= -1e-9)))


if __name__ == "__main__":
    main()
