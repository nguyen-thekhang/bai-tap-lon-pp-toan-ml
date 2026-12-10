"""Phần C1 – Mini-pipeline tích hợp: chuẩn hóa → PCA (Ch2) → hồi quy logistic bằng GD (Ch3 + Ch5) → MLE và CI.

Chỉ dùng hàm trong mlmath/ cho phần tính toán. scikit-learn chỉ xuất hiện trong `sklearn_reference` (đối chiếu)
và trong test. Hồ sơ đầy đủ: integration/README.md.

Chạy từ thư mục gốc repo:  python -m integration.pipeline
Lưu hình: integration/pipeline_pca.png
"""
from __future__ import annotations

import pathlib

import numpy as np
from numpy.typing import ArrayLike

from mlmath.ch1 import inverse_gj, matmul
from mlmath.ch2 import pca
from mlmath.ch3 import grad_logistic, hess_logistic, loss_logistic, sigmoid
from mlmath.ch4 import normal_ppf
from mlmath.ch5 import gradient_descent, newton

# Phân vị 0,975 của N(0, 1), tính bằng normal_ppf tự cài ở Chương 4 (chia đôi trên hàm phân phối Φ).
# Trước đây ghi tay hằng số 1.959963984540054; Chương 6 chỉ có khoảng tin cậy cho trung bình, tỷ lệ, phương sai
# nên ma trận hiệp phương sai của ŵ vẫn tính từ ma trận thông tin Fisher trong wald_ci.
Z_975 = normal_ppf(0.975)
OUT = pathlib.Path(__file__).with_name("pipeline_pca.png")


def make_dataset(n: int = 300, d: int = 6, noise: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Dữ liệu tổng hợp: z ~ N(0, I₂), X = z·M + noise·ε (n, d), y ~ Bernoulli(σ(2,5·z₁ − 1,5·z₂)) (n,)."""
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(2, d))
    z = rng.normal(size=(n, 2))
    X = matmul(z, M) + noise * rng.normal(size=(n, d))
    y = (rng.uniform(size=n) < sigmoid(2.5 * z[:, 0] - 1.5 * z[:, 1])).astype(float)
    return X, y


def train_test_split(X: ArrayLike, y: ArrayLike, test_ratio: float = 0.3,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chia ngẫu nhiên (hoán vị chỉ số) thành X_tr, X_te, y_tr, y_te. Raises ValueError nếu shape sai."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (X.shape[0],):
        raise ValueError(f"cần X (n, d) và y (n,), nhận {X.shape}, {y.shape}")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio phải trong (0, 1)")
    idx = np.random.default_rng(seed).permutation(X.shape[0])
    n_te = int(round(test_ratio * X.shape[0]))
    te, tr = idx[:n_te], idx[n_te:]
    return X[tr], X[te], y[tr], y[te]


def standardize_fit(X: ArrayLike, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """μ = (1/n)Σxᵢ, s = √((1/n)Σ(xᵢ − μ)²) theo từng cột (ddof = 0). Raises ValueError nếu có cột gần hằng."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    mu = np.sum(X, axis=0) / n
    s = np.sqrt(np.sum((X - mu) ** 2, axis=0) / n)
    if np.any(s <= tol * max(1.0, float(np.max(np.abs(X))))):
        raise ValueError("có cột (gần) hằng số, không chuẩn hóa được")
    return mu, s


def standardize_apply(X: ArrayLike, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
    """x̃ = (x − μ) / s, dùng μ, s đã fit (trên tập train)."""
    return (np.asarray(X, dtype=float) - mu) / s


def add_bias(Z: np.ndarray) -> np.ndarray:
    """Φ = [1, Z]: thêm cột hệ số chặn."""
    return np.column_stack([np.ones(Z.shape[0]), Z])


def fit_logistic(Phi: np.ndarray, y: np.ndarray, *, tol: float = 1e-8, max_iter: int = 5000) -> dict:
    """MLE của hồi quy logistic bằng gradient descent có backtracking (Ch5), gradient giải tích (Ch3)."""
    return gradient_descent(lambda w: loss_logistic(w, Phi, y), lambda w: grad_logistic(w, Phi, y),
                            np.zeros(Phi.shape[1]), step=1.0, method="backtracking", tol=tol, max_iter=max_iter)


def fit_logistic_newton(Phi: np.ndarray, y: np.ndarray) -> dict:
    """MLE bằng phương pháp Newton (Ch5) với Hessian giải tích (Ch3); dùng để đối chiếu gradient descent."""
    return newton(lambda w: loss_logistic(w, Phi, y), lambda w: grad_logistic(w, Phi, y),
                  lambda w: hess_logistic(w, Phi, y), np.zeros(Phi.shape[1]))


def wald_ci(Phi: np.ndarray, y: np.ndarray, w: np.ndarray, z: float = Z_975) -> dict:
    """Khoảng tin cậy Wald: Cov(ŵ) ≈ (n·∇²L(ŵ))⁻¹ (nghịch đảo ma trận thông tin Fisher), CI = ŵ ± z·se.

    ∇²L là Hessian của hàm mất mát trung bình nên phải nhân n. Nghịch đảo bằng inverse_gj (Ch1).
    """
    n = Phi.shape[0]
    cov = inverse_gj(n * hess_logistic(w, Phi, y))
    se = np.sqrt(np.diag(cov))
    return {"se": se, "lower": w - z * se, "upper": w + z * se, "cov": cov}


def predict_proba(Phi: np.ndarray, w: np.ndarray) -> np.ndarray:
    """P(y = 1 | φ) = σ(φᵀw), shape (n,)."""
    return sigmoid(matmul(Phi, w.reshape(-1, 1))[:, 0])


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Tỷ lệ dự đoán đúng với ngưỡng 0,5."""
    return float(np.mean((p >= 0.5) == (y >= 0.5)))


def run_pipeline(X: ArrayLike, y: ArrayLike, *, k: int = 2, test_ratio: float = 0.3, seed: int = 0,
                 fit_on_all: bool = False) -> dict:
    """Chạy cả pipeline. fit_on_all=True cố tình fit chuẩn hóa + PCA trên toàn bộ dữ liệu (rò rỉ, R6) để so sánh."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_ratio, seed)
    X_fit = np.asarray(X, dtype=float) if fit_on_all else X_tr
    mu, s = standardize_fit(X_fit)
    P = pca(standardize_apply(X_fit, mu, s), k)

    def project(A: np.ndarray) -> np.ndarray:
        return matmul(standardize_apply(A, mu, s) - P["mean"], P["components"])

    Phi_tr, Phi_te = add_bias(project(X_tr)), add_bias(project(X_te))
    gd = fit_logistic(Phi_tr, y_tr)
    p_te = predict_proba(Phi_te, gd["x"])
    return {"split": (X_tr, X_te, y_tr, y_te), "scaler": (mu, s), "pca": P, "Phi_tr": Phi_tr, "Phi_te": Phi_te,
            "gd": gd, "w": gd["x"], "ci": wald_ci(Phi_tr, y_tr, gd["x"]), "p_te": p_te,
            "acc_te": accuracy(y_te, p_te), "acc_tr": accuracy(y_tr, predict_proba(Phi_tr, gd["x"]))}


def sklearn_reference(X: np.ndarray, y: np.ndarray, *, k: int = 2, test_ratio: float = 0.3, seed: int = 0) -> dict:
    """ĐỐI CHIẾU (oracle): cùng phép chia, StandardScaler + PCA + LogisticRegression(C rất lớn ≈ không chính quy hóa)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_ratio, seed)
    sc = StandardScaler().fit(X_tr)
    pc = PCA(n_components=k).fit(sc.transform(X_tr))
    Z_tr, Z_te = pc.transform(sc.transform(X_tr)), pc.transform(sc.transform(X_te))
    lr = LogisticRegression(C=1e10, tol=1e-12, max_iter=100_000).fit(Z_tr, y_tr)
    p_te = lr.predict_proba(Z_te)[:, 1]
    return {"scaler": sc, "pca": pc, "p_te": p_te, "acc_te": accuracy(y_te, p_te),
            "explained_ratio": pc.explained_variance_ratio_}


def plot_scores(res: dict) -> None:
    """Điểm PCA của tập train theo nhãn và đường biên quyết định w₀ + w₁z₁ + w₂z₂ = 0."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z, y, w = res["Phi_tr"][:, 1:], res["split"][2], res["w"]
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    for lab, mk in ((0.0, "o"), (1.0, "^")):
        sel = y == lab
        ax.scatter(Z[sel, 0], Z[sel, 1], s=14, marker=mk, alpha=0.7, label=f"y = {int(lab)}")
    t = np.linspace(Z[:, 0].min(), Z[:, 0].max(), 50)
    ax.plot(t, -(w[0] + w[1] * t) / w[2], "k-", lw=1.2, label="biên quyết định σ(φᵀw) = 0,5")
    ax.set_xlabel("thành phần chính 1")
    ax.set_ylabel("thành phần chính 2")
    ax.set_title("Dữ liệu train sau chuẩn hóa + PCA (k = 2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)


def main() -> None:
    X, y = make_dataset()
    res = run_pipeline(X, y)
    ref = sklearn_reference(X, y)
    leak = run_pipeline(X, y, fit_on_all=True)
    nt = fit_logistic_newton(res["Phi_tr"], res["split"][2])
    print("Ty le phuong sai giu lai (k = 2):", np.round(res["pca"]["explained_ratio"], 4).tolist(),
          "| tong =", round(float(np.sum(res["pca"]["explained_ratio"])), 4))
    print(f"GD: {res['gd']['n_iter']} vong lap, |grad| = {res['gd']['grad_norm']:.1e}, hoi tu = {res['gd']['converged']}")
    print(f"Newton: {nt['n_iter']} vong lap, max |w_GD - w_Newton| = {np.max(np.abs(res['w'] - nt['x'])):.1e}")
    print(f"{'he so':>6} {'w':>9} {'se':>8} {'CI 95%':>22}")
    for j, name in enumerate(["w0", "w1", "w2"]):
        lo, hi = res["ci"]["lower"][j], res["ci"]["upper"][j]
        print(f"{name:>6} {res['w'][j]:>9.4f} {res['ci']['se'][j]:>8.4f}   [{lo:>8.4f}, {hi:>8.4f}]")
    print(f"Do chinh xac: train {res['acc_tr']:.4f} | test {res['acc_te']:.4f} | sklearn test {ref['acc_te']:.4f}")
    print(f"max |p_test - p_test(sklearn)| = {np.max(np.abs(res['p_te'] - ref['p_te'])):.1e}")
    print("Ty le phuong sai sklearn:", np.round(ref["explained_ratio"], 4).tolist())
    print(f"Ro ri (fit chuan hoa + PCA tren toan bo du lieu): test {leak['acc_te']:.4f}")
    plot_scores(res)
    print("Da luu hinh:", OUT.name)


if __name__ == "__main__":
    main()
