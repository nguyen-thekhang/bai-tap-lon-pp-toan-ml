"""Test tích hợp cho Phần C1 (integration/pipeline.py).

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của integration/README.md).
scikit-learn, scipy.stats và np.linalg chỉ dùng ở đây để làm oracle.
"""
import numpy as np
import pytest
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from integration.pipeline import (Z_975, accuracy, add_bias, fit_logistic, fit_logistic_newton, make_dataset,
                                  run_pipeline, standardize_apply, standardize_fit, train_test_split, wald_ci)
from mlmath.ch3 import hess_logistic, loss_logistic, numerical_hessian, sigmoid


@pytest.fixture(scope="module")
def data():
    return make_dataset()


@pytest.fixture(scope="module")
def res(data):
    return run_pipeline(*data)


# ---------- Đáp án 1: chia train/test ----------
def test_split_sizes_disjoint_reproducible(data):
    X, y = data
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, 0.3, seed=0)
    assert X_tr.shape == (210, 6) and X_te.shape == (90, 6) and y_tr.shape == (210,)
    rows = {tuple(r) for r in X_tr} | {tuple(r) for r in X_te}
    assert len(rows) == 300                              # không giao nhau, hợp lại đủ
    again = train_test_split(X, y, 0.3, seed=0)
    assert np.array_equal(again[0], X_tr) and np.array_equal(again[3], y_te)


def test_split_rejects_bad_input(data):
    X, y = data
    with pytest.raises(ValueError):
        train_test_split(X, y, test_ratio=1.0)
    with pytest.raises(ValueError):
        train_test_split(X, y[:-1])


# ---------- Đáp án 2: chuẩn hóa fit trên train, không rò rỉ ----------
def test_standardize_matches_sklearn_and_no_leak(res):
    X_tr, X_te, _, _ = res["split"]
    mu, s = res["scaler"]
    sc = StandardScaler().fit(X_tr)
    assert np.allclose(mu, sc.mean_, atol=1e-12) and np.allclose(s, sc.scale_, atol=1e-12)
    Xs_tr, Xs_te = standardize_apply(X_tr, mu, s), standardize_apply(X_te, mu, s)
    assert np.allclose(Xs_tr.mean(axis=0), 0, atol=1e-12) and np.allclose(Xs_tr.std(axis=0), 1, atol=1e-12)
    assert np.max(np.abs(Xs_te.mean(axis=0))) > 1e-3     # tập test KHÔNG có trung bình đúng bằng 0


def test_fit_on_all_changes_scaler(data, res):
    leak = run_pipeline(*data, fit_on_all=True)
    assert np.max(np.abs(leak["scaler"][0] - res["scaler"][0])) > 1e-3   # rò rỉ làm đổi tham số chuẩn hóa


def test_standardize_rejects_constant_column():
    with pytest.raises(ValueError):
        standardize_fit(np.column_stack([np.arange(5.0), np.ones(5)]))


# ---------- Đáp án 3: PCA ----------
def test_pca_matches_sklearn(res):
    X_tr = res["split"][0]
    mu, s = res["scaler"]
    pc = PCA(n_components=2).fit(standardize_apply(X_tr, mu, s))
    assert np.allclose(res["pca"]["explained_ratio"], pc.explained_variance_ratio_, rtol=1e-8)
    cos = np.abs(np.sum(res["pca"]["components"] * pc.components_.T, axis=0))
    assert np.allclose(cos, 1.0, atol=1e-8)              # cùng không gian con, chỉ có thể khác dấu


# ---------- Đáp án 4–5: gradient descent và Newton ----------
def test_gradient_descent_converges_monotonically(res):
    gd = res["gd"]
    assert gd["converged"] and gd["grad_norm"] < 1e-6
    Phi, y = res["Phi_tr"], res["split"][2]
    losses = [loss_logistic(w, Phi, y) for w in gd["history"]]
    assert all(b <= a + 1e-12 for a, b in zip(losses, losses[1:]))


def test_newton_agrees_with_gradient_descent(res):
    nt = fit_logistic_newton(res["Phi_tr"], res["split"][2])
    assert np.allclose(nt["x"], res["w"], atol=1e-5)


# ---------- Đáp án 6: so với LogisticRegression trên cùng đặc trưng ----------
def test_probabilities_match_sklearn(res):
    Phi_tr, Phi_te = res["Phi_tr"], res["Phi_te"]
    y_tr, y_te = res["split"][2], res["split"][3]
    lr = LogisticRegression(C=1e10, tol=1e-12, max_iter=100_000).fit(Phi_tr[:, 1:], y_tr)
    p_ref = lr.predict_proba(Phi_te[:, 1:])[:, 1]
    assert np.allclose(res["p_te"], p_ref, atol=1e-4)
    assert res["acc_te"] == accuracy(y_te, p_ref)


# ---------- Đáp án 7: sai số chuẩn, Hessian ----------
def test_standard_errors_match_numpy_inverse(res):
    Phi, y, w = res["Phi_tr"], res["split"][2], res["w"]
    cov_ref = np.linalg.inv(Phi.shape[0] * hess_logistic(w, Phi, y))
    assert np.allclose(res["ci"]["cov"], cov_ref, atol=1e-10)
    assert np.allclose(res["ci"]["se"], np.sqrt(np.diag(cov_ref)), atol=1e-10)


def test_z975_from_ch4_matches_scipy(res):
    """Z_975 lấy từ normal_ppf (Ch4), đối chiếu scipy.stats.norm.ppf; nửa độ rộng CI phải bằng z·se."""
    assert Z_975 == pytest.approx(norm.ppf(0.975), abs=1e-12)
    ci = res["ci"]
    assert np.allclose((ci["upper"] - ci["lower"]) / 2, norm.ppf(0.975) * ci["se"], atol=1e-10)


def test_analytic_hessian_matches_numerical(res):
    Phi, y, w = res["Phi_tr"], res["split"][2], res["w"]
    H_num = numerical_hessian(lambda v: loss_logistic(v, Phi, y), w)
    assert np.allclose(hess_logistic(w, Phi, y), H_num, atol=1e-6)


# ---------- Đáp án 8: độ phủ của khoảng tin cậy (mô phỏng) ----------
@pytest.mark.slow
def test_wald_ci_coverage():
    w_true = np.array([-0.5, 1.0, -2.0])
    covered = total = 0
    for r in range(200):
        rng = np.random.default_rng(1000 + r)
        Phi = add_bias(rng.normal(size=(300, 2)))
        y = (rng.uniform(size=300) < sigmoid(Phi @ w_true)).astype(float)
        w = fit_logistic_newton(Phi, y)["x"]
        ci = wald_ci(Phi, y, w)
        covered += int(np.sum((ci["lower"] <= w_true) & (w_true <= ci["upper"])))
        total += 3
    assert 0.90 <= covered / total <= 0.99


# ---------- Đáp án 9 (đã sửa, xem mục 8 của README): độ chính xác so với giới hạn Bayes ----------
def bayes_accuracy(n_mc: int = 1_000_000) -> float:
    """E[max(σ(L), 1 − σ(L))], L = 2,5z₁ − 1,5z₂, z ~ N(0, I): độ chính xác tốt nhất khi biết z (Monte Carlo)."""
    z = np.random.default_rng(123).normal(size=(n_mc, 2))
    p = sigmoid(2.5 * z[:, 0] - 1.5 * z[:, 1])
    return float(np.mean(np.maximum(p, 1 - p)))


def test_accuracy_within_bayes_band(res):
    b = bayes_accuracy()
    se = np.sqrt(b * (1 - b) / 90)
    assert b - 3 * se <= res["acc_te"] <= b + 3 * se


@pytest.mark.slow
def test_mean_accuracy_over_seeds():
    accs = [run_pipeline(*make_dataset(seed=s), seed=s)["acc_te"] for s in range(10)]
    assert 0.75 <= np.mean(accs) <= bayes_accuracy()
