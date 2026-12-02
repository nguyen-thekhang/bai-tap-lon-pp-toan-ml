"""Kiểm tra tính lồi của 6 hàm bằng định nghĩa (lấy mẫu) và Hessian."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import is_convex_hessian, is_convex_sampling

GRID = np.array([[x, y] for x in (-1.5, -0.5, 0.5, 1.5)
                 for y in (-1.5, -0.5, 0.5, 1.5)])

CASES = [
    ("x^2 + y^2 (lồi chặt)", lambda p: p[0] ** 2 + p[1] ** 2,
     lambda p: 2 * np.eye(2)),
    ("x^2 (lồi, không chặt)", lambda p: p[0] ** 2,
     lambda p: np.diag([2.0, 0.0])),
    ("exp(x) + exp(y) (lồi chặt)", lambda p: np.exp(p[0]) + np.exp(p[1]),
     lambda p: np.diag([np.exp(p[0]), np.exp(p[1])])),
    ("-x^2 - y^2 (lõm)", lambda p: -p[0] ** 2 - p[1] ** 2,
     lambda p: -2 * np.eye(2)),
    ("x^2 - y^2 (yên ngựa)", lambda p: p[0] ** 2 - p[1] ** 2,
     lambda p: np.diag([2.0, -2.0])),
    ("x^3 (không lồi toàn cục)", lambda p: p[0] ** 3,
     lambda p: np.diag([6 * p[0], 0.0])),
]


def main():
    for name, f, hess in CASES:
        by_definition = is_convex_sampling(f, GRID, seed=1)
        by_hessian = is_convex_hessian(hess, GRID)
        print(f"{name:28s} lấy mẫu = {by_definition}  Hessian = {by_hessian}")


if __name__ == "__main__":
    main()
