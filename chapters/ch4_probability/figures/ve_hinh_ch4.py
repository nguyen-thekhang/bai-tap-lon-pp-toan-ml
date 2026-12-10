"""Hình Chương 4: histogram bộ sinh mẫu so với mật độ, luật số lớn và xấp xỉ chuẩn.

Khang bổ sung ngày 11/12/2026 cùng Claude Code (PROMPT_LOG [C1-04]) cho hai việc còn thiếu trong
`phan-cong/Thái Tuấn.md`: "vẽ histogram" cho bộ sinh mẫu và "mô phỏng luật số lớn, xấp xỉ chuẩn N(μ, σ²/n)".
Chỉ dùng hàm của `mlmath.ch4`; scipy không dùng ở đây.

Chạy từ thư mục gốc repo:  python chapters/ch4_probability/figures/ve_hinh_ch4.py
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
from mlmath import ch4  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent


def hinh_bo_sinh_mau(rng: np.random.Generator) -> pathlib.Path:
    """Histogram 100 000 mẫu từ ba bộ sinh (biến đổi ngược, Box–Muller) so với mật độ lý thuyết."""
    n = 100_000
    cases = [
        ("Đều U(2, 5), biến đổi ngược", ch4.sample_uniform(2.0, 5.0, n, rng), np.linspace(1.5, 5.5, 400),
         lambda x: ch4.uniform_pdf(x, 2.0, 5.0)),
        ("Mũ Exp(λ = 1,5), biến đổi ngược", ch4.sample_exponential(1.5, n, rng), np.linspace(0, 5, 400),
         lambda x: ch4.exponential_pdf(x, 1.5)),
        ("Chuẩn N(1, 2²), Box–Muller", ch4.sample_normal(1.0, 2.0, n, rng), np.linspace(-7, 9, 400),
         lambda x: ch4.normal_pdf(x, 1.0, 2.0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (title, x, grid, pdf) in zip(axes, cases):
        ax.hist(x, bins=60, density=True, alpha=0.5, label="mẫu")
        ax.plot(grid, pdf(grid), "r", lw=1.5, label="mật độ")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = OUT / "histogram_bo_sinh_mau.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def hinh_luat_so_lon(rng: np.random.Generator) -> tuple[pathlib.Path, list[tuple[int, float]]]:
    """Trái: sai số |X̄ₙ − μ| giảm theo 1/√n (log-log). Phải: histogram X̄ₙ (n = 30) so với N(μ, σ²/n).

    X ~ Exp(λ = 2): μ = 0,5, σ = 0,5. Trả về đường dẫn hình và bảng (n, sai số trung bình) để đối chiếu.
    """
    lam, mu, sigma, trials = 2.0, 0.5, 0.5, 2000
    ns = [10, 30, 100, 300, 1000, 3000]
    err = []
    for n in ns:
        means = ch4.sample_exponential(lam, (trials, n), rng).mean(axis=1)
        err.append((n, float(np.mean(np.abs(means - mu)))))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.loglog([e[0] for e in err], [e[1] for e in err], "o-", label="sai số trung bình (2000 lần lặp)")
    a1.loglog(ns, [sigma * np.sqrt(2 / np.pi) / np.sqrt(n) for n in ns], "r--", label="σ·√(2/π)/√n")
    a1.set_xlabel("n")
    a1.set_title("Luật số lớn: |X̄ₙ − μ| giảm theo 1/√n", fontsize=10)
    a1.legend(fontsize=8)
    n = 30
    means = ch4.sample_exponential(lam, (20_000, n), rng).mean(axis=1)
    grid = np.linspace(mu - 4 * sigma / np.sqrt(n), mu + 4 * sigma / np.sqrt(n), 400)
    a2.hist(means, bins=60, density=True, alpha=0.5, label="X̄₃₀ (20 000 lần)")
    a2.plot(grid, ch4.normal_pdf(grid, mu, sigma / np.sqrt(n)), "r", lw=1.5, label="N(μ, σ²/n)")
    a2.set_title("Xấp xỉ chuẩn của trung bình mẫu, X ~ Exp(2), n = 30", fontsize=10)
    a2.legend(fontsize=8)
    fig.tight_layout()
    path = OUT / "luat_so_lon_xap_xi_chuan.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path, err


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    print("Đã lưu", hinh_bo_sinh_mau(rng).name)
    path, err = hinh_luat_so_lon(rng)
    print("Đã lưu", path.name)
    for n, e in err:
        print(f"n = {n:5d}: sai số trung bình {e:.5f}; lý thuyết σ·√(2/π)/√n = {0.5 * np.sqrt(2 / np.pi) / np.sqrt(n):.5f}")
