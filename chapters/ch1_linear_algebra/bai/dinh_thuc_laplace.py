"""Bài: định thức bằng khai triển Laplace và so sánh thời gian với khử Gauss (Chương 1, cài đặt bắt buộc).

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.dinh_thuc_laplace
Lưu hình: chapters/ch1_linear_algebra/bai/do_thoi_gian_dinh_thuc.png (chạy khoảng 30 giây).
"""
import math
import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mlmath.ch1 import det_laplace, det_triangular

OUT = pathlib.Path(__file__).with_name("do_thoi_gian_dinh_thuc.png")


def best_time(f, A, repeat: int) -> float:
    """Thời gian nhỏ nhất (giây) của `repeat` lần chạy f(A)."""
    best = math.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        f(A)
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    A = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]])
    print("De mau: det_laplace =", det_laplace(A), "| det_triangular =", float(det_triangular(A)))
    print("[[1,2,3],[4,5,6],[7,8,10]]: det_laplace =", det_laplace([[1, 2, 3], [4, 5, 6], [7, 8, 10]]),
          "(kieu int, chinh xac)")

    rng = np.random.default_rng(0)
    n_lap, t_lap = list(range(1, 10)), []
    for n in n_lap:
        t_lap.append(best_time(det_laplace, rng.normal(size=(n, n)), repeat=3 if n < 8 else 1))
    n_tri = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200]
    t_tri = [best_time(det_triangular, rng.normal(size=(n, n)), repeat=5) for n in n_tri]

    print(f"{'n':>4} {'Laplace (s)':>13} {'tam giac (s)':>13} {'ti le':>8}")
    for n, tl in zip(n_lap, t_lap):
        tt = t_tri[n_tri.index(n)]
        print(f"{n:>4} {tl:>13.2e} {tt:>13.2e} {tl / tt:>8.1f}")
    for n, tt in zip(n_tri[9:], t_tri[9:]):
        print(f"{n:>4} {'-':>13} {tt:>13.2e}")
    print("Uoc luong Laplace n = 20:", f"{t_lap[-1] * math.factorial(20) / math.factorial(9) / 3.15e7:.1e}", "nam")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.semilogy(n_lap, t_lap, "o-", label="Khai triển Laplace")
    ax.semilogy(n_tri[:10], t_tri[:10], "s-", label="Khử Gauss về tam giác")
    ref = [t_lap[4] * math.factorial(n) / math.factorial(5) for n in n_lap]
    ax.semilogy(n_lap, ref, "k--", lw=0.8, label="tỷ lệ với n!")
    ax.set_xlabel("n (cỡ ma trận n×n)")
    ax.set_ylabel("thời gian (giây, thang log)")
    ax.set_title("Thời gian tính định thức")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("Da luu hinh:", OUT.name)


if __name__ == "__main__":
    main()
