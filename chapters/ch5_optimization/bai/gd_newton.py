"""So sánh GD (fixed/decay/backtracking/momentum) và Newton trên hàm bậc hai.

Hàm f(x, y) = x^2 + 10y^2 có cực tiểu giải tích tại (0, 0). Script in số
vòng lặp từng phương pháp và vẽ đường đồng mức kèm quỹ đạo GD/Newton.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import gradient_descent, newton


def f(p):
    return p[0] ** 2 + 10 * p[1] ** 2


def grad(p):
    return np.array([2 * p[0], 20 * p[1]])


def hess(p):
    return np.diag([2.0, 20.0])


def main():
    x0 = [1.0, 1.0]
    runs = {}
    for method in ("fixed", "decay", "backtracking"):
        runs[method] = gradient_descent(f, grad, x0, step=0.05, method=method,
                                        decay=0.999, max_iter=5000, tol=1e-8)
    runs["momentum"] = gradient_descent(f, grad, x0, step=0.05, momentum=0.8,
                                        max_iter=5000, tol=1e-8)
    runs["newton"] = newton(f, grad, hess, x0)
    for name, result in runs.items():
        print(f"{name:12s} vòng lặp = {result['n_iter']:4d}  "
              f"||grad|| cuối = {result['grad_norm']:.2e}  "
              f"f = {result['fun']:.2e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = np.linspace(-1.2, 1.2, 200)
    ys = np.linspace(-1.2, 1.2, 200)
    X, Y = np.meshgrid(xs, ys)
    plt.figure(figsize=(6, 5))
    plt.contour(X, Y, X ** 2 + 10 * Y ** 2, levels=12)
    for name in ("fixed", "backtracking", "newton"):
        path = np.array(runs[name]["history"])
        plt.plot(path[:, 0], path[:, 1], marker="o", markersize=2, label=name)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    out = Path(__file__).with_name("gd_quy_dao.png")
    plt.savefig(out, dpi=150)
    print(f"Đã lưu đồ thị quỹ đạo: {out.name}")


if __name__ == "__main__":
    main()
