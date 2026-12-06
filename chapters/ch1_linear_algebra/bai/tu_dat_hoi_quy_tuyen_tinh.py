"""Bài tự đặt (ứng dụng ML): hồi quy tuyến tính bằng hệ phương trình chuẩn (XᵀX)w = Xᵀy và Gauss–Jordan tự cài.

Đối chiếu np.linalg.lstsq (chỉ để đối chiếu). Khảo sát sai số theo số điều kiện khi thêm đặc trưng gần cộng tuyến.

Chạy từ thư mục gốc repo:  python -m chapters.ch1_linear_algebra.bai.tu_dat_hoi_quy_tuyen_tinh
Lưu hình: chapters/ch1_linear_algebra/bai/hoi_quy_dieu_kien.png
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from mlmath.ch1 import inverse_gj, matmul, transpose

OUT = pathlib.Path(__file__).with_name("hoi_quy_dieu_kien.png")
W_TRUE = np.array([3.0, 2.0, -1.5])


def fit_normal_equation(X: ArrayLike, y: ArrayLike) -> np.ndarray:
    """w = (XᵀX)⁻¹Xᵀy bằng transpose, matmul, inverse_gj. X (n, p), y (n,) → w (p,).

    Raises ValueError nếu XᵀX suy biến (cột của X phụ thuộc tuyến tính, hoặc n < p).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X phải 2 chiều với số hàng bằng len(y), nhận X {X.shape}, y {y.shape}")
    Xt = transpose(X)
    G = matmul(Xt, X)                                   # XᵀX, (p, p)
    h = matmul(Xt, y)                                   # Xᵀy, (p, 1)
    return matmul(inverse_gj(G), h)[:, 0]


def make_data(n: int = 50, noise: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    """X = [1, x1, x2], y = X·W_TRUE + nhiễu chuẩn độ lệch `noise`."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.uniform(0, 10, n), rng.uniform(0, 5, n)
    X = np.column_stack([np.ones(n), x1, x2])
    y = X[:, 0] * W_TRUE[0] + x1 * W_TRUE[1] + x2 * W_TRUE[2] + rng.normal(0, noise, n)
    return X, y, rng


def collinearity_study(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> list[tuple[float, float, float | None]]:
    """Thêm x3 = x1 + δ·ε; trả về (δ, κ(XᵀX), sai số tương đối so với lstsq hoặc None nếu inverse_gj báo suy biến)."""
    eps = rng.normal(size=X.shape[0])
    rows = []
    for k in range(1, 9):
        delta = 10.0 ** (-k)
        X3 = np.column_stack([X, X[:, 1] + delta * eps])
        cond = float(np.linalg.cond(X3.T @ X3))          # chỉ để phân tích
        w_ls = np.linalg.lstsq(X3, y, rcond=None)[0]     # chỉ để đối chiếu
        try:
            w = fit_normal_equation(X3, y)
            rows.append((delta, cond, float(np.linalg.norm(w - w_ls) / np.linalg.norm(w_ls))))
        except ValueError:
            rows.append((delta, cond, None))
    return rows


def main() -> None:
    X, y, rng = make_data()
    w = fit_normal_equation(X, y)
    w_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    print("w (he chuan + Gauss-Jordan tu cai) =", np.round(w, 6).tolist())
    print("w (np.linalg.lstsq, doi chieu)     =", np.round(w_ls, 6).tolist())
    print("max |w - w_lstsq| =", f"{np.max(np.abs(w - w_ls)):.2e}")
    print("w that =", W_TRUE.tolist(), "| max |w - w_that| =", f"{np.max(np.abs(w - W_TRUE)):.3f}")
    r = y - X @ w
    print("max |X^T (y - Xw)| =", f"{np.max(np.abs(X.T @ r)):.2e}", "(phan du truc giao voi cac cot)")
    print("Khong nhieu:", np.round(fit_normal_equation(X, X @ W_TRUE), 10).tolist())

    rows = collinearity_study(X, y, rng)
    print(f"\n{'delta':>8} {'cond(XtX)':>11} {'sai so tuong doi':>17}")
    for delta, cond, err in rows:
        print(f"{delta:>8.0e} {cond:>11.2e} {('suy bien' if err is None else f'{err:.2e}'):>17}")

    ok = [(c, e) for _, c, e in rows if e is not None]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog([c for c, _ in ok], [e for _, e in ok], "o-", label="hệ phương trình chuẩn + Gauss–Jordan")
    cs = np.array([c for c, _ in ok])
    ax.loglog(cs, cs * 1e-16, "k--", lw=0.8, label="κ(XᵀX)·10⁻¹⁶")
    ax.set_xlabel("số điều kiện κ(XᵀX)")
    ax.set_ylabel("sai số tương đối so với lstsq")
    ax.set_title("Sai số theo số điều kiện (đặc trưng gần cộng tuyến)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("Da luu hinh:", OUT.name)


if __name__ == "__main__":
    main()
