"""Test bổ sung Chương 6 cho đủ RULES §5 (mỗi hàm ≥ 5 test, ≥ 2 trường hợp biên).

Khang bổ sung cùng Claude Code ngày 11/12/2026, ghi ở PROMPT_LOG [C1-04]. Mã `mlmath/ch6.py` không đổi.
Đáp án lấy từ nguồn độc lập: tính tay, numpy (np.var, np.cov, np.polyfit, np.linalg.lstsq/solve), scipy.stats,
và cực đại hóa log-hợp lý bằng số với `gradient_descent` của Chương 5 (yêu cầu trong phan-cong/Thái Tuấn.md).
"""
import math

import numpy as np
import pytest
from scipy import stats

from mlmath import ch6
from mlmath.ch5 import gradient_descent

RNG = np.random.default_rng(2026)
X_SMALL = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])       # x̄ = 5, Σ(x − x̄)² = 32


# ---------------------------------------------------------------- trung bình, phương sai, độ lệch chuẩn
@pytest.mark.parametrize("x", [[3.0], [-1.0, 1.0], [1e9, 1e9 + 1, 1e9 + 2], list(range(100)), X_SMALL])
def test_sample_mean_vs_numpy(x):
    assert ch6.sample_mean(x) == pytest.approx(np.mean(x), rel=1e-15, abs=1e-12)


def test_sample_variance_hand():
    assert ch6.sample_variance(X_SMALL) == pytest.approx(32 / 8)
    assert ch6.sample_variance(X_SMALL, corrected=True) == pytest.approx(32 / 7)


def test_sample_variance_single_value_and_constant():
    assert ch6.sample_variance([5.0]) == 0.0
    assert ch6.sample_variance([3.0, 3.0, 3.0], corrected=True) == 0.0
    with pytest.raises(ValueError):
        ch6.sample_variance([5.0], corrected=True)


@pytest.mark.parametrize("corrected,ddof", [(False, 0), (True, 1)])
def test_sample_std_vs_numpy(corrected, ddof):
    x = RNG.normal(3.0, 2.0, 50)
    assert ch6.sample_std(x, corrected) == pytest.approx(np.std(x, ddof=ddof))


def test_sample_std_hand_and_edges():
    assert ch6.sample_std(X_SMALL, corrected=False) == pytest.approx(2.0)
    assert ch6.sample_std([4.0, 4.0]) == 0.0
    with pytest.raises(ValueError):
        ch6.sample_std([1.0])                                         # mặc định corrected=True cần n ≥ 2


@pytest.mark.parametrize("x,pred,expected", [
    ([1, 2, 3, 4], lambda v: v > 2, 0.5),
    ([1, 2, 3, 4], lambda v: v > 10, 0.0),
    ([1, 2, 3, 4], lambda v: v > 0, 1.0),
    ([0, 1, 1, 0, 1], lambda v: v == 1, 0.6),
    (["a", "b", "a"], lambda v: v == "a", 2 / 3),
])
def test_sample_proportion_hand(x, pred, expected):
    assert ch6.sample_proportion(x, pred) == pytest.approx(expected)


# ---------------------------------------------------------------- bảng tần số, bảng khoảng
def test_stats_from_freq_table_vs_expanded_numpy():
    v, f = [1.0, 2.0, 5.0], [3, 4, 1]
    raw = np.repeat(v, f)
    n, m, s2, s2c = ch6.stats_from_freq_table(v, f)
    assert (n, m) == (8.0, pytest.approx(raw.mean()))
    assert s2 == pytest.approx(np.var(raw, ddof=0)) and s2c == pytest.approx(np.var(raw, ddof=1))


def test_stats_from_freq_table_single_value():
    n, m, s2, s2c = ch6.stats_from_freq_table([7.0], [5])
    assert (n, m, s2, s2c) == (5.0, 7.0, 0.0, 0.0)


@pytest.mark.parametrize("v,f", [([1, 2], [1]), ([1, 2], [3, -1])])
def test_stats_from_freq_table_rejects_invalid(v, f):
    with pytest.raises(ValueError):
        ch6.stats_from_freq_table(v, f)


def test_stats_from_intervals_hand_midpoints():
    # trung điểm 5, 15, 25 với tần số 2, 5, 3: x̄ = (10 + 75 + 75)/10 = 16
    n, m, s2, _ = ch6.stats_from_intervals([0, 10, 20, 30], [2, 5, 3])
    assert n == 10 and m == pytest.approx(16.0)
    assert s2 == pytest.approx((2 * 121 + 5 * 1 + 3 * 81) / 10)


@pytest.mark.parametrize("edges,freqs", [([0, 10, 10, 30], [1, 2, 3]), ([0, 10, 20], [1, 2, 3]), ([30, 20, 10], [1, 2])])
def test_stats_from_intervals_rejects_bad_edges(edges, freqs):
    with pytest.raises(ValueError):
        ch6.stats_from_intervals(edges, freqs)


# ---------------------------------------------------------------- vector trung bình, hiệp phương sai mẫu
@pytest.mark.parametrize("corrected,ddof", [(True, 1), (False, 0)])
def test_sample_mean_vector_and_cov_vs_numpy(corrected, ddof):
    X = RNG.normal(size=(25, 3))
    mu, S = ch6.sample_mean_vector_and_cov(X, corrected)
    assert np.allclose(mu, X.mean(axis=0)) and np.allclose(S, np.cov(X, rowvar=False, ddof=ddof))


def test_sample_mean_vector_and_cov_one_dimension_and_symmetry():
    X = RNG.normal(size=(40, 1))
    _, S = ch6.sample_mean_vector_and_cov(X)
    assert S.shape == (1, 1) and S[0, 0] == pytest.approx(np.var(X, ddof=1))
    _, S3 = ch6.sample_mean_vector_and_cov(RNG.normal(size=(10, 3)))
    assert np.allclose(S3, S3.T)


# ---------------------------------------------------------------- mô phỏng độ chệch của S²
@pytest.mark.parametrize("n,sigma", [(2, 1.0), (5, 2.0), (30, 0.5)])
def test_variance_bias_simulation_expectations(n, sigma):
    biased, unbiased = ch6.variance_bias_simulation(0.0, sigma, n, trials=40_000, seed=1)
    assert biased == pytest.approx((n - 1) / n * sigma**2, rel=0.03)
    assert unbiased == pytest.approx(sigma**2, rel=0.03)


def test_variance_bias_simulation_reproducible():
    assert ch6.variance_bias_simulation(1.0, 1.0, 4, 1000, seed=3) == ch6.variance_bias_simulation(1.0, 1.0, 4, 1000, seed=3)


# ---------------------------------------------------------------- phân vị t, χ²
@pytest.mark.parametrize("q,df", [(0.975, 1), (0.975, 9), (0.95, 30), (0.5, 4), (0.005, 2)])
def test_t_ppf_vs_scipy(q, df):
    assert ch6.t_ppf(q, df) == pytest.approx(stats.t.ppf(q, df), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("q,df", [(0.975, 1), (0.025, 9), (0.95, 30), (0.5, 4), (0.001, 2)])
def test_chi2_ppf_vs_scipy(q, df):
    assert ch6.chi2_ppf(q, df) == pytest.approx(stats.chi2.ppf(q, df), rel=1e-9)


def test_t_ppf_table_value():
    assert ch6.t_ppf(0.975, 9) == pytest.approx(2.2622, abs=1e-4)    # bảng Student


# ---------------------------------------------------------------- khoảng tin cậy
def test_ci_mean_known_sigma_hand():
    lo, hi = ch6.ci_mean_known_sigma(X_SMALL, sigma=2.0, gamma=0.95)
    h = 1.959963984540054 * 2.0 / math.sqrt(8)
    assert (lo, hi) == (pytest.approx(5 - h), pytest.approx(5 + h))


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_ci_mean_known_sigma_one_sided(side):
    lo, hi = ch6.ci_mean_known_sigma(X_SMALL, sigma=2.0, gamma=0.95, side=side)
    h = stats.norm.ppf(0.95) * 2.0 / math.sqrt(8)
    assert (lo, hi) == ((pytest.approx(5 - h), np.inf) if side == "lower" else (-np.inf, pytest.approx(5 + h)))


@pytest.mark.parametrize("gamma,side", [(1.0, "two"), (0.0, "two"), (0.95, "both")])
def test_ci_mean_known_sigma_rejects_invalid(gamma, side):
    with pytest.raises(ValueError):
        ch6.ci_mean_known_sigma(X_SMALL, 1.0, gamma, side)


@pytest.mark.parametrize("x", [X_SMALL, np.array([1.0, 3.0]), RNG.normal(10, 3, 40)])
def test_ci_mean_unknown_sigma_vs_scipy(x):
    ref = stats.t.interval(0.95, x.size - 1, loc=x.mean(), scale=stats.sem(x))
    assert np.allclose(ch6.ci_mean_unknown_sigma(x, 0.95), ref)


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_ci_mean_unknown_sigma_one_sided(side):
    h = stats.t.ppf(0.95, 7) * stats.sem(X_SMALL)
    lo, hi = ch6.ci_mean_unknown_sigma(X_SMALL, 0.95, side)
    assert (lo == pytest.approx(5 - h) and hi == np.inf) if side == "lower" else (lo == -np.inf and hi == pytest.approx(5 + h))


def test_ci_proportion_hand_and_one_sided():
    f, z = 0.4, 1.959963984540054
    h = z * math.sqrt(f * (1 - f) / 100)
    assert np.allclose(ch6.ci_proportion(40, 100), (f - h, f + h))
    lo, hi = ch6.ci_proportion(40, 100, side="lower")
    assert lo == pytest.approx(f - stats.norm.ppf(0.95) * math.sqrt(f * (1 - f) / 100)) and hi == 1.0


@pytest.mark.parametrize("s,n,expected", [(0, 50, (0.0, 0.0)), (50, 50, (1.0, 1.0))])
def test_ci_proportion_edges_collapse(s, n, expected):
    assert ch6.ci_proportion(s, n) == expected                        # f(1 − f) = 0 nên khoảng Wald suy biến


@pytest.mark.parametrize("s,n", [(-1, 10), (11, 10), (0, 0)])
def test_ci_proportion_rejects_invalid(s, n):
    with pytest.raises(ValueError):
        ch6.ci_proportion(s, n)


@pytest.mark.parametrize("x", [X_SMALL, RNG.normal(0, 2, 30)])
def test_ci_variance_vs_scipy_chi2(x):
    n, s2 = x.size, np.var(x, ddof=1)
    ref = ((n - 1) * s2 / stats.chi2.ppf(0.975, n - 1), (n - 1) * s2 / stats.chi2.ppf(0.025, n - 1))
    assert np.allclose(ch6.ci_variance(x, 0.95), ref)


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_ci_variance_one_sided(side):
    n, s2 = X_SMALL.size, np.var(X_SMALL, ddof=1)
    lo, hi = ch6.ci_variance(X_SMALL, 0.9, side)
    if side == "lower":
        assert lo == pytest.approx((n - 1) * s2 / stats.chi2.ppf(0.9, n - 1)) and hi == np.inf
    else:
        assert lo == 0.0 and hi == pytest.approx((n - 1) * s2 / stats.chi2.ppf(0.1, n - 1))


def test_coverage_simulation_rejects_unknown_kind():
    with pytest.raises(ValueError):
        ch6.coverage_simulation("median", 0.0, trials=5)


# ---------------------------------------------------------------- OLS, ridge
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fit_line_vs_polyfit(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, 30)
    y = 1.5 - 0.7 * x + rng.normal(0, 0.5, 30)
    b, a = np.polyfit(x, y, 1)
    assert np.allclose(ch6.fit_line(x, y), (a, b))


def test_fit_line_two_points_exact():
    assert np.allclose(ch6.fit_line([1.0, 3.0], [2.0, 8.0]), (-1.0, 3.0))


@pytest.mark.parametrize("x,y", [([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]), ([1.0], [2.0]), ([1.0, 2.0], [1.0, 2.0, 3.0])])
def test_fit_line_rejects_degenerate(x, y):
    with pytest.raises(ValueError):
        ch6.fit_line(x, y)


@pytest.mark.parametrize("degree", [0, 1, 3])
def test_design_matrix_poly_hand(degree):
    x = np.array([-1.0, 0.0, 2.0])
    expected = np.array([[xi**j for j in range(degree + 1)] for xi in x])
    assert np.array_equal(ch6.design_matrix_poly(x, degree), expected)


def test_design_matrix_poly_single_point_and_ols_poly_vs_polyfit():
    assert np.array_equal(ch6.design_matrix_poly([2.0], 2), [[1.0, 2.0, 4.0]])
    x = np.linspace(-2, 2, 15)
    y = 1 - x + 0.5 * x**2 + np.random.default_rng(3).normal(0, 0.1, 15)
    w = ch6.ols_normal_equations(ch6.design_matrix_poly(x, 2), y)
    assert np.allclose(w, np.polyfit(x, y, 2)[::-1], atol=1e-8)


def test_ols_normal_equations_exact_fit_and_rejects_rank_deficient():
    X = np.column_stack([np.ones(4), [0.0, 1.0, 2.0, 3.0]])
    assert np.allclose(ch6.ols_normal_equations(X, 2 + 3 * X[:, 1]), [2.0, 3.0])
    Xd = np.column_stack([X, 2 * X[:, 1]])                           # cột 3 = 2·cột 2
    with pytest.raises(np.linalg.LinAlgError):
        ch6.ols_normal_equations(Xd, np.arange(4.0))


def test_ols_normal_equations_rejects_fewer_samples_than_parameters():
    with pytest.raises(ValueError):
        ch6.ols_normal_equations(np.ones((2, 3)), np.ones(2))


@pytest.mark.parametrize("lam", [0.0, 0.5, 10.0])
def test_ridge_map_vs_numpy_solve(lam):
    X = RNG.normal(size=(20, 3))
    y = RNG.normal(size=20)
    ref = np.linalg.solve(X.T @ X + lam * np.eye(3), X.T @ y)
    assert np.allclose(ch6.ridge_map(X, y, lam), ref, atol=1e-10)


def test_ridge_map_zero_equals_lstsq_and_shrinks_with_lambda():
    X = RNG.normal(size=(30, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + RNG.normal(0, 0.1, 30)
    assert np.allclose(ch6.ridge_map(X, y, 0.0), np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)
    norms = [np.linalg.norm(ch6.ridge_map(X, y, lam)) for lam in (0.0, 1.0, 10.0, 1000.0)]
    assert all(a > b for a, b in zip(norms, norms[1:]))


def test_ridge_map_rejects_negative_lambda():
    with pytest.raises(ValueError):
        ch6.ridge_map(np.eye(2), np.ones(2), -0.1)


# ---------------------------------------------------------------- MLE và log-hợp lý
def _argmax_numeric(neg_loglik, neg_grad, theta0, n):
    """Cực tiểu −log L / n bằng gradient descent của Chương 5 (backtracking).

    Chia cho n để hàm mục tiêu cỡ 1: nếu không, gần nghiệm mức giảm Armijo nhỏ hơn sai số làm tròn của f và
    vòng backtracking không tiến được. Dừng khi ‖∇‖ < 1e-7, nên sai số của θ cỡ 1e-7.
    """
    res = gradient_descent(lambda t: neg_loglik(t) / n, lambda t: neg_grad(t) / n,
                           np.atleast_1d(np.asarray(theta0, dtype=float)),
                           step=1.0, max_iter=5000, tol=1e-7, method="backtracking")
    assert res["converged"]
    return res["x"]


def test_mle_normal_vs_scipy_fit_and_numeric_maximum():
    x = RNG.normal(3.0, 1.5, 200)
    mu, var = ch6.mle_normal(x)
    loc, scale = stats.norm.fit(x)
    assert (mu, var) == (pytest.approx(loc), pytest.approx(scale**2))
    # θ = (μ, log σ²); log L viết lại trực tiếp (bỏ hằng số), không gọi hàm đang test
    n = x.size
    f = lambda t: 0.5 * n * t[1] + np.sum((x - t[0]) ** 2) / (2 * np.exp(min(t[1], 700.0)))
    g = lambda t: np.array([-np.sum(x - t[0]) / np.exp(t[1]),
                            0.5 * n - np.sum((x - t[0]) ** 2) / (2 * np.exp(t[1]))])
    t = _argmax_numeric(f, g, [float(np.median(x)), 0.0], n)
    assert t[0] == pytest.approx(mu, abs=1e-5) and math.exp(t[1]) == pytest.approx(var, rel=1e-5)


def test_mle_normal_single_and_constant_sample():
    assert ch6.mle_normal([4.0]) == (4.0, 0.0)
    assert ch6.mle_normal([2.0, 2.0, 2.0]) == (2.0, 0.0)


@pytest.mark.parametrize("mu,var", [(0.0, 1.0), (5.0, 0.3), (-2.0, 4.0)])
def test_loglik_normal_vs_scipy(mu, var):
    assert ch6.loglik_normal(X_SMALL, mu, var) == pytest.approx(stats.norm(mu, math.sqrt(var)).logpdf(X_SMALL).sum())


def test_loglik_normal_maximized_at_mle():
    mu, var = ch6.mle_normal(X_SMALL)
    best = ch6.loglik_normal(X_SMALL, mu, var)
    for dm, dv in [(0.1, 0), (-0.1, 0), (0, 0.2), (0, -0.2)]:
        assert ch6.loglik_normal(X_SMALL, mu + dm, var + dv) < best


@pytest.mark.parametrize("d", [1, 3])
def test_mle_mvn_vs_numpy_biased_cov(d):
    X = RNG.normal(size=(50, d))
    mu, S = ch6.mle_mvn(X)
    assert np.allclose(mu, X.mean(axis=0)) and np.allclose(S, np.cov(X, rowvar=False, ddof=0).reshape(d, d))


def test_mle_mvn_two_points_hand():
    mu, S = ch6.mle_mvn([[0.0, 0.0], [2.0, 4.0]])
    assert np.allclose(mu, [1.0, 2.0]) and np.allclose(S, [[1.0, 2.0], [2.0, 4.0]])


@pytest.mark.parametrize("d", [1, 2, 4])
def test_loglik_mvn_vs_scipy(d):
    X = RNG.normal(size=(30, d))
    A = RNG.normal(size=(d, d))
    cov = A @ A.T + d * np.eye(d)
    mu = RNG.normal(size=d)
    ref = stats.multivariate_normal(mu, cov).logpdf(X).sum()
    assert ch6.loglik_mvn(X, mu, cov) == pytest.approx(ref, rel=1e-10)


def test_loglik_mvn_not_positive_definite_is_minus_inf():
    assert ch6.loglik_mvn(np.zeros((3, 2)), np.zeros(2), [[1.0, 2.0], [2.0, 1.0]]) == -np.inf


def test_loglik_mvn_one_dimension_equals_loglik_normal_formula():
    x = RNG.normal(size=(20, 1))
    assert ch6.loglik_mvn(x, np.array([0.5]), [[2.0]]) == pytest.approx(stats.norm(0.5, math.sqrt(2)).logpdf(x).sum())


@pytest.mark.parametrize("counts,expected", [([2, 3, 5], [0.2, 0.3, 0.5]), ([0, 4], [0.0, 1.0]), ([7], [1.0])])
def test_mle_categorical_hand(counts, expected):
    assert np.allclose(ch6.mle_categorical(counts), expected)


@pytest.mark.parametrize("counts", [[0, 0, 0], [3, -1]])
def test_mle_categorical_rejects_invalid(counts):
    with pytest.raises(ValueError):
        ch6.mle_categorical(counts)


@pytest.mark.parametrize("counts,lam,expected", [
    ([2, 1], [0.5, 0.5], 3 * math.log(0.5)),
    ([0, 3], [0.0, 1.0], 0.0),                                        # 0·log 0 quy ước bằng 0
    ([1, 1, 2], [0.25, 0.25, 0.5], 2 * math.log(0.25) + 2 * math.log(0.5)),
])
def test_loglik_categorical_hand(counts, lam, expected):
    assert ch6.loglik_categorical(counts, lam) == pytest.approx(expected)


def test_loglik_categorical_maximized_at_mle():
    c = np.array([3, 5, 2])
    best = ch6.loglik_categorical(c, ch6.mle_categorical(c))
    for lam in ([0.3, 0.4, 0.3], [0.2, 0.6, 0.2], [1 / 3, 1 / 3, 1 / 3]):
        assert ch6.loglik_categorical(c, lam) < best


def test_mle_poisson_numeric_maximum_and_all_zero():
    x = RNG.poisson(3.2, 300).astype(float)
    lam = ch6.mle_poisson(x)
    # θ = log λ; −log L = nλ − Σx·θ + hằng số
    t = _argmax_numeric(lambda t: x.size * np.exp(min(t[0], 700.0)) - x.sum() * t[0],
                        lambda t: np.array([x.size * np.exp(t[0]) - x.sum()]), [0.0], x.size)
    assert math.exp(t[0]) == pytest.approx(lam, rel=1e-5)
    assert ch6.mle_poisson([0, 0, 0]) == 0.0


@pytest.mark.parametrize("lam", [0.5, 3.0, 20.0])
def test_loglik_poisson_vs_scipy(lam):
    x = np.array([0, 1, 4, 2, 7, 0, 3])
    assert ch6.loglik_poisson(x, lam) == pytest.approx(stats.poisson(lam).logpmf(x).sum())


def test_loglik_poisson_maximized_at_sample_mean():
    x = np.array([0, 1, 4, 2, 7, 0, 3])
    best = ch6.loglik_poisson(x, x.mean())
    assert ch6.loglik_poisson(x, x.mean() * 1.05) < best and ch6.loglik_poisson(x, x.mean() * 0.95) < best


def test_mle_exponential_vs_scipy_fit_and_numeric_maximum():
    x = RNG.exponential(1 / 2.5, 400)
    lam = ch6.mle_exponential(x)
    _, scale = stats.expon.fit(x, floc=0)
    assert lam == pytest.approx(1 / scale)
    # θ = log λ; −log L = λ·Σx − n·θ
    t = _argmax_numeric(lambda t: np.exp(min(t[0], 700.0)) * x.sum() - x.size * t[0],
                        lambda t: np.array([np.exp(t[0]) * x.sum() - x.size]), [0.0], x.size)
    assert math.exp(t[0]) == pytest.approx(lam, rel=1e-5)


@pytest.mark.parametrize("x", [[0.0, 0.0], [1.0, -0.5]])
def test_mle_exponential_rejects_invalid(x):
    with pytest.raises(ValueError):
        ch6.mle_exponential(x)


@pytest.mark.parametrize("lam", [0.2, 1.0, 4.0])
def test_loglik_exponential_vs_scipy(lam):
    x = np.array([0.1, 0.0, 2.3, 0.7, 1.1])
    assert ch6.loglik_exponential(x, lam) == pytest.approx(stats.expon(scale=1 / lam).logpdf(x).sum())


def test_loglik_exponential_maximized_at_mle():
    x = np.array([0.1, 0.4, 2.3, 0.7, 1.1])
    lam = ch6.mle_exponential(x)
    assert ch6.loglik_exponential(x, lam * 1.1) < ch6.loglik_exponential(x, lam) > ch6.loglik_exponential(x, lam * 0.9)


def test_mle_binomial_p_hand_and_numeric_maximum():
    s, m = np.array([3, 5, 4, 2]), 10
    p = ch6.mle_binomial_p(s, m)
    assert p == pytest.approx(14 / 40)
    # θ = logit p; −log L = −Σs·θ + k·m·log(1 + e^θ) + hằng số
    t = _argmax_numeric(lambda t: -s.sum() * t[0] + s.size * m * np.logaddexp(0.0, t[0]),
                        lambda t: np.array([s.size * m / (1 + np.exp(-t[0])) - s.sum()]), [0.0], s.size * m)
    assert 1 / (1 + math.exp(-t[0])) == pytest.approx(p, rel=1e-5)


@pytest.mark.parametrize("s,m,expected", [([0, 0, 0], 5, 0.0), ([5, 5], 5, 1.0), ([1], 1, 1.0)])
def test_mle_binomial_p_edges(s, m, expected):
    assert ch6.mle_binomial_p(s, m) == expected


# ---------------------------------------------------------------- Bernoulli: MLE và MAP Beta
@pytest.mark.parametrize("m,n,expected", [(3, 10, 0.3), (0, 7, 0.0), (7, 7, 1.0)])
def test_mle_bernoulli_hand(m, n, expected):
    assert ch6.mle_bernoulli(m, n) == expected


@pytest.mark.parametrize("m,n", [(1, 0), (-1, 5), (6, 5)])
def test_mle_bernoulli_rejects_invalid(m, n):
    with pytest.raises(ValueError):
        ch6.mle_bernoulli(m, n)


@pytest.mark.parametrize("m,n,a,b", [(3, 10, 2.0, 2.0), (0, 5, 3.0, 1.5), (9, 10, 1.0, 1.0), (4, 4, 2.0, 5.0)])
def test_map_bernoulli_is_mode_of_beta_posterior(m, n, a, b):
    grid = np.linspace(0, 1, 200_001)
    mode = grid[np.argmax(stats.beta(m + a, n - m + b).pdf(grid))]
    assert ch6.map_bernoulli(m, n, a, b) == pytest.approx(mode, abs=1e-5)


def test_map_bernoulli_uniform_prior_equals_mle_and_boundary():
    assert ch6.map_bernoulli(3, 10, 1.0, 1.0) == pytest.approx(ch6.mle_bernoulli(3, 10))
    assert ch6.map_bernoulli(0, 7, 1.0, 1.0) == 0.0                   # [Ch6] lỗi AI cũ chặn nhầm ca này


@pytest.mark.parametrize("m,n,a,b", [(0, 5, 0.5, 2.0), (3, 10, 0.0, 1.0), (3, 0, 1.0, 1.0)])
def test_map_bernoulli_rejects_invalid(m, n, a, b):
    with pytest.raises(ValueError):
        ch6.map_bernoulli(m, n, a, b)


# ---------------------------------------------------------------- bộ phân loại sinh Gaussian
def _two_classes(seed=0):
    rng = np.random.default_rng(seed)
    X0 = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], 60)
    X1 = rng.multivariate_normal([2, 1], [[0.5, 0], [0, 2]], 40)
    return np.vstack([X0, X1]), np.array([0] * 60 + [1] * 40)


def test_gaussian_classifier_log_joint_vs_scipy():
    X, y = _two_classes()
    clf = ch6.GaussianGenerativeClassifier().fit(X, y)
    ref = np.column_stack([np.log((y == k).mean()) + stats.multivariate_normal(
        X[y == k].mean(axis=0), np.cov(X[y == k], rowvar=False, ddof=0)).logpdf(X) for k in (0, 1)])
    assert np.allclose(clf.log_joint(X), ref, atol=1e-9)


def test_gaussian_classifier_probabilities_and_priors():
    X, y = _two_classes(1)
    clf = ch6.GaussianGenerativeClassifier().fit(X, y)
    assert np.allclose(clf.predict_proba(X).sum(axis=1), 1.0)
    assert np.allclose(np.exp(clf.log_prior_), [0.6, 0.4])


def test_gaussian_classifier_singular_class_needs_ridge():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [5.0, 1.0], [6.0, 3.0], [7.0, 2.0]])
    y = np.array([0, 0, 0, 1, 1, 1])                                  # lớp 0 nằm trên một đường thẳng
    with pytest.raises(np.linalg.LinAlgError):
        ch6.GaussianGenerativeClassifier().fit(X, y)
    clf = ch6.GaussianGenerativeClassifier(ridge=0.1).fit(X, y)
    assert np.array_equal(clf.predict(X), y)


# ---------------------------------------------------------------- bổ sung cho đủ 5 test mỗi hàm
@pytest.mark.parametrize("x,expected", [([1, 2, 3], 2.0), ([4], 4.0)])
def test_mle_poisson_hand(x, expected):
    assert ch6.mle_poisson(x) == expected


def test_sample_std_hand_corrected():
    assert ch6.sample_std(X_SMALL) == pytest.approx(math.sqrt(32 / 7))


def test_loglik_poisson_large_counts_vs_scipy():
    x = np.array([150, 170, 210])
    assert ch6.loglik_poisson(x, 180.0) == pytest.approx(stats.poisson(180.0).logpmf(x).sum(), rel=1e-12)


def test_loglik_exponential_all_zero_observations():
    assert ch6.loglik_exponential(np.zeros(4), 2.0) == pytest.approx(4 * math.log(2.0))
