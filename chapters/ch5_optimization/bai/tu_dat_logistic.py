"""Bài tự đặt ứng dụng ML: hồi quy logistic có L2 bằng GD và Newton.

Dữ liệu tổng hợp seed cố định, trọng số thật (1.5, -2.0). Đối chiếu với
scipy.optimize.minimize làm oracle (chỉ trong script này, không trong
mlmath/ch5.py).
"""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import gradient_descent, newton

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 2))
TRUE_W = np.array([1.5, -2.0])
P = 1 / (1 + np.exp(-(X @ TRUE_W)))
Y = (RNG.uniform(size=60) < P).astype(float)
LAM = 0.1


def loss(w):
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - Y * z) + 0.5 * LAM * (w @ w))


def grad(w):
    p = 1 / (1 + np.exp(-(X @ w)))
    return X.T @ (p - Y) / len(Y) + LAM * w


def hess(w):
    p = 1 / (1 + np.exp(-(X @ w)))
    s = p * (1 - p)
    return (X * s[:, None]).T @ X / len(Y) + LAM * np.eye(len(w))


def main():
    gd = gradient_descent(loss, grad, [0.0, 0.0], step=1.0,
                          method="backtracking", max_iter=500, tol=1e-8)
    nt = newton(loss, grad, hess, [0.0, 0.0], max_iter=50, tol=1e-10)
    oracle = minimize(loss, [0.0, 0.0], jac=grad, method="BFGS")
    for name, w, n_iter in (("GD", gd["x"], gd["n_iter"]),
                            ("Newton", nt["x"], nt["n_iter"]),
                            ("scipy oracle", oracle.x, oracle.nit)):
        print(f"{name:12s} w = {np.round(w, 4)}  loss = {loss(w):.6f}  "
              f"vòng lặp = {n_iter}  ||grad|| = {np.linalg.norm(grad(w)):.2e}")


if __name__ == "__main__":
    main()
