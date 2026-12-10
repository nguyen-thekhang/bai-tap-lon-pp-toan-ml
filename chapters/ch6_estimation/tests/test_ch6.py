"""Test Chương 6 – Đặc trưng mẫu và ước lượng (mlmath/ch6.py).

Oracle: tính tay, bảng t và chi bình phương, numpy (np.var, np.cov, np.polyfit, np.linalg.lstsq),
scipy.stats, sklearn (chỉ dùng trong test, RULES §4), mô phỏng độ phủ.
"""
import ast
import pathlib

import numpy as np
import pytest
from scipy import stats

from mlmath import ch6

SRC = pathlib.Path(__file__).resolve().parents[3] / "mlmath" / "ch6.py"
X10 = np.array([4.2, 5.1, 3.9, 6.0, 5.5, 4.8, 5.2, 4.4, 5.9, 5.0])


# ---------------------------------------------------------------- đặc trưng mẫu
def test_mean_variance_vs_numpy():
    assert ch6.sample_mean(X10) == pytest.approx(np.mean(X10))
    assert ch6.sample_variance(X10, corrected=False) == pytest.approx(np.var(X10, ddof=0))
    assert ch6.sample_variance(X10, corrected=True) == pytest.approx(np.var(X10, ddof=1))
    assert ch6.sample_std(X10) == pytest.approx(np.std(X10, ddof=1))


def test_variance_stable_with_large_offset():
    x = X10 + 1e9  # dạng tâm hoá không mất chính xác
    assert ch6.sample_variance(x, corrected=True) == pytest.approx(np.var(X10, ddof=1), rel=1e-6)


def test_variance_n1_corrected_raises():
    with pytest.raises(ValueError):
        ch6.sample_variance([3.0], corrected=True)


def test_freq_table_hand():
    # giá trị 1, 2, 3 với tần số 1, 2, 1: n = 4, x̄ = 2, S² = 0.5, S′² = 2/3
    n, m, s2, s2c = ch6.stats_from_freq_table([1, 2, 3], [1, 2, 1])
    assert (n, m) == (4, 2.0)
    assert s2 == pytest.approx(0.5) and s2c == pytest.approx(2 / 3)


def test_intervals_use_midpoints():
    n, m, s2, s2c = ch6.stats_from_intervals([0, 2, 4, 6], [1, 2, 1])
    assert n == 4 and m == pytest.approx(3.0) and s2 == pytest.approx(2.0)
    with pytest.raises(ValueError):
        ch6.stats_from_intervals([0, 2, 1], [1, 1])


def test_mean_vector_and_cov_vs_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    mu, cov = ch6.sample_mean_vector_and_cov(X)
    assert np.allclose(mu, X.mean(axis=0))
    assert np.allclose(cov, np.cov(X, rowvar=False))


def test_variance_bias_simulation():
    biased, unbiased = ch6.variance_bias_simulation(0.0, 2.0, 5, 40_000, seed=0)
    assert biased == pytest.approx(4.0 * 4 / 5, rel=0.03)
    assert unbiased == pytest.approx(4.0, rel=0.03)


# ---------------------------------------------------------------- phân vị (đối chiếu bảng)
def test_quantiles_vs_tables():
    assert ch6.t_ppf(0.975, 9) == pytest.approx(2.262, abs=5e-4)
    assert ch6.chi2_ppf(0.95, 10) == pytest.approx(18.307, abs=5e-4)
    assert ch6.t_ppf(0.975, 30) == pytest.approx(stats.t.ppf(0.975, 30), abs=1e-9)
    assert ch6.chi2_ppf(0.025, 9) == pytest.approx(stats.chi2.ppf(0.025, 9), abs=1e-9)


# ---------------------------------------------------------------- khoảng tin cậy
def test_ci_mean_known_sigma_vs_scipy():
    lo, hi = ch6.ci_mean_known_sigma(X10, 0.6, 0.95)
    elo, ehi = stats.norm.interval(0.95, loc=X10.mean(), scale=0.6 / np.sqrt(10))
    assert (lo, hi) == pytest.approx((elo, ehi), abs=1e-8)


def test_ci_mean_unknown_sigma_vs_scipy():
    lo, hi = ch6.ci_mean_unknown_sigma(X10, 0.95)
    elo, ehi = stats.t.interval(0.95, 9, loc=X10.mean(), scale=stats.sem(X10))
    assert (lo, hi) == pytest.approx((elo, ehi), abs=1e-8)


def test_ci_one_sided():
    lo, hi = ch6.ci_mean_known_sigma(X10, 0.6, 0.95, side="lower")
    assert hi == np.inf and lo == pytest.approx(X10.mean() - stats.norm.ppf(0.95) * 0.6 / np.sqrt(10))
    with pytest.raises(ValueError):
        ch6.ci_mean_known_sigma(X10, 0.6, 0.95, side="left")


def test_ci_variance_vs_formula():
    lo, hi = ch6.ci_variance(X10, 0.95)
    s2 = np.var(X10, ddof=1)
    assert lo == pytest.approx(9 * s2 / stats.chi2.ppf(0.975, 9), rel=1e-9)
    assert hi == pytest.approx(9 * s2 / stats.chi2.ppf(0.025, 9), rel=1e-9)


def test_ci_proportion_wald_and_clipping():
    lo, hi = ch6.ci_proportion(40, 100, 0.95)
    h = stats.norm.ppf(0.975) * np.sqrt(0.4 * 0.6 / 100)
    assert (lo, hi) == pytest.approx((0.4 - h, 0.4 + h), abs=1e-9)
    lo0, hi0 = ch6.ci_proportion(0, 10, 0.95)
    assert lo0 >= 0.0 and hi0 <= 1.0


@pytest.mark.slow
@pytest.mark.parametrize("kind,param", [("mean_known", 0.0), ("mean_unknown", 0.0), ("variance", 1.0)])
def test_coverage_close_to_nominal(kind, param):
    cov = ch6.coverage_simulation(kind, param, 0.95, n=20, trials=10_000, seed=0)
    assert abs(cov - 0.95) < 3 * np.sqrt(0.95 * 0.05 / 10_000) + 0.005


# ---------------------------------------------------------------- OLS, ridge
def test_fit_line_hand():
    a, b = ch6.fit_line([1, 2, 3], [2, 4, 5])
    assert b == pytest.approx(1.5) and a == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        ch6.fit_line([2, 2, 2], [1, 2, 3])


def test_ols_vs_polyfit_and_lstsq():
    rng = np.random.default_rng(2)
    x = np.linspace(-1, 1, 30)
    y = 1 - 2 * x + 0.5 * x**2 + 0.05 * rng.normal(size=30)
    X = ch6.design_matrix_poly(x, 2)
    w = ch6.ols_normal_equations(X, y)
    assert np.allclose(w, np.polyfit(x, y, 2)[::-1], atol=1e-8)
    assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-8)


def test_ols_singular_and_underdetermined():
    X = np.column_stack([np.ones(5), np.arange(5), 2 * np.arange(5)])
    with pytest.raises(np.linalg.LinAlgError):
        ch6.ols_normal_equations(X, np.arange(5.0))
    with pytest.raises(ValueError):
        ch6.ols_normal_equations(np.ones((2, 3)), np.ones(2))


def test_ridge_vs_closed_form_and_lam0():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 3))
    y = rng.normal(size=40)
    w = ch6.ridge_map(X, y, 2.0)
    assert np.allclose(w, np.linalg.solve(X.T @ X + 2.0 * np.eye(3), X.T @ y))
    assert np.allclose(ch6.ridge_map(X, y, 0.0), ch6.ols_normal_equations(X, y))
    with pytest.raises(ValueError):
        ch6.ridge_map(X, y, -1.0)


# ---------------------------------------------------------------- MLE, MAP
def test_mle_normal_vs_scipy_fit():
    mu, var = ch6.mle_normal(X10)
    m_s, s_s = stats.norm.fit(X10)
    assert mu == pytest.approx(m_s) and var == pytest.approx(s_s**2)


def test_mle_normal_maximizes_loglik():
    mu, var = ch6.mle_normal(X10)
    best = ch6.loglik_normal(X10, mu, var)
    for dm, dv in [(0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05)]:
        assert ch6.loglik_normal(X10, mu + dm, var + dv) < best


def test_loglik_mvn_vs_scipy():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(30, 2))
    mu, cov = ch6.mle_mvn(X)
    assert ch6.loglik_mvn(X, mu, cov) == pytest.approx(stats.multivariate_normal(mu, cov).logpdf(X).sum(), rel=1e-10)
    assert ch6.loglik_mvn(X, mu, np.array([[1.0, 2.0], [2.0, 1.0]])) == -np.inf


def test_mle_discrete_families():
    assert np.allclose(ch6.mle_categorical([2, 3, 5]), [0.2, 0.3, 0.5])
    assert ch6.mle_poisson([1, 2, 3, 6]) == pytest.approx(3.0)
    assert ch6.mle_exponential([0.5, 1.5, 1.0]) == pytest.approx(1.0)
    _, scale = stats.expon.fit([0.5, 1.5, 1.0], floc=0)
    assert ch6.mle_exponential([0.5, 1.5, 1.0]) == pytest.approx(1 / scale)
    assert ch6.mle_binomial_p([3, 5, 4], 10) == pytest.approx(0.4)


def test_map_beta_bernoulli_hand():
    # Beta(2, 2), 7 thành công / 10 lần: (7 + 1)/(10 + 2) = 8/12
    assert ch6.map_bernoulli(7, 10, 2, 2) == pytest.approx(8 / 12)
    assert ch6.mle_bernoulli(7, 10) == pytest.approx(0.7)
    assert ch6.map_bernoulli(7, 10, 1, 1) == pytest.approx(0.7)  # tiên nghiệm đều trùng MLE


# ---------------------------------------------------------------- bộ phân loại Gauss sinh
def test_gaussian_classifier_vs_sklearn_qda():
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal([0, 0], 1.0, (60, 2)), rng.normal([3, 2], 0.7, (60, 2))])
    y = np.array([0] * 60 + [1] * 60)
    clf = ch6.GaussianGenerativeClassifier().fit(X, y)
    # QDA của sklearn ước lượng hiệp phương sai chia n-1, của nhóm chia n (MLE) nên chỉ so nhãn dự đoán
    qda = QuadraticDiscriminantAnalysis(store_covariance=True).fit(X, y)
    assert np.mean(clf.predict(X) == qda.predict(X)) > 0.97
    p = clf.predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_gaussian_classifier_singular_cov_needs_ridge():
    X = np.array([[0, 0], [1, 1], [2, 2], [5, 0], [6, 1], [7, 3]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(np.linalg.LinAlgError):
        ch6.GaussianGenerativeClassifier().fit(X, y)
    clf = ch6.GaussianGenerativeClassifier(ridge=1e-2).fit(X, y)
    assert list(clf.predict(np.array([[1.0, 1.0], [6.0, 1.0]]))) == [0, 1]


# ---------------------------------------------------------------- test tĩnh (RULES §4, Chương 6)
# Phân vị t, chi2 lấy từ scipy.special theo quyết định ghi trong spec ("như tra bảng"); các hàm khác bị cấm.
FORBIDDEN_CALLS = {"var", "std", "cov", "polyfit", "lstsq", "solve", "inv", "slogdet", "det", "matrix_rank", "fit"}


def _forbidden_uses(src: str):
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("scipy.stats"):
            bad.append(node.module)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in FORBIDDEN_CALLS and ast.unparse(node.func.value) in {"np", "np.linalg", "stats"}:
                bad.append(ast.unparse(node.func))
    return bad


def test_no_forbidden_in_ch6_source():
    assert _forbidden_uses(SRC.read_text(encoding="utf-8")) == []


def test_static_checker_catches_forbidden():
    assert _forbidden_uses("import numpy as np\nv = np.var(x)") != []
    assert _forbidden_uses("import numpy as np\nw = np.linalg.solve(A, b)") != []
