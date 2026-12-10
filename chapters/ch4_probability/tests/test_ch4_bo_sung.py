"""Test bổ sung Chương 4 cho đủ RULES §5 (mỗi hàm ≥ 5 test, ≥ 2 trường hợp biên).

Khang bổ sung cùng Claude Code ngày 11/12/2026, ghi ở PROMPT_LOG [C1-04]. Mã `mlmath/ch4.py` không đổi.
Đáp án lấy từ nguồn độc lập: tính tay, math.comb, scipy.stats (chỉ dùng trong test, RULES §4), tính chất xác suất.
"""
import math

import numpy as np
import pytest
from scipy import stats

from mlmath import ch4


# ---------------------------------------------------------------- log_combinations
@pytest.mark.parametrize("n,k", [(0, 0), (10, 0), (10, 10), (30, 12), (1000, 500)])
def test_log_combinations_vs_math_comb(n, k):
    assert ch4.log_combinations(n, k) == pytest.approx(math.log(math.comb(n, k)), rel=1e-10, abs=1e-12)


def test_log_combinations_k_greater_than_n_is_minus_inf():
    assert ch4.log_combinations(3, 5) == float("-inf")


def test_log_combinations_rejects_bad_input():
    with pytest.raises(ValueError):
        ch4.log_combinations(-1, 0)
    with pytest.raises(TypeError):
        ch4.log_combinations(5.0, 2)


# ---------------------------------------------------------------- phân phối đều
@pytest.mark.parametrize("a,b,x", [(0.0, 1.0, 0.3), (2.0, 5.0, 2.0), (2.0, 5.0, 5.0), (2.0, 5.0, 1.99), (-1.0, 1.0, 7.0)])
def test_uniform_pdf_cdf_vs_scipy(a, b, x):
    ref = stats.uniform(loc=a, scale=b - a)
    assert float(ch4.uniform_pdf(x, a, b)) == pytest.approx(ref.pdf(x), abs=1e-12)
    assert float(ch4.uniform_cdf(x, a, b)) == pytest.approx(ref.cdf(x), abs=1e-12)


@pytest.mark.parametrize("f", [ch4.uniform_pdf, ch4.uniform_cdf])
def test_uniform_rejects_b_not_greater_than_a(f):
    with pytest.raises(ValueError):
        f(0.5, 1.0, 1.0)


def test_uniform_pdf_integrates_to_one_and_cdf_monotone():
    x = np.linspace(-1.0, 4.0, 50_001)
    assert np.trapezoid(ch4.uniform_pdf(x, 0.5, 3.0), x) == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.diff(ch4.uniform_cdf(x, 0.5, 3.0)) >= 0)


# ---------------------------------------------------------------- phân phối mũ
@pytest.mark.parametrize("x", [-1.0, 0.0, 0.5, 3.0, 50.0])
@pytest.mark.parametrize("lam", [0.5, 2.0])
def test_exponential_pdf_cdf_vs_scipy(x, lam):
    ref = stats.expon(scale=1.0 / lam)
    assert float(ch4.exponential_pdf(x, lam)) == pytest.approx(ref.pdf(x), rel=1e-12, abs=1e-300)
    assert float(ch4.exponential_cdf(x, lam)) == pytest.approx(ref.cdf(x), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("f", [ch4.exponential_pdf, ch4.exponential_cdf])
@pytest.mark.parametrize("lam", [0.0, -1.0])
def test_exponential_rejects_nonpositive_lambda(f, lam):
    with pytest.raises(ValueError):
        f(1.0, lam)


# ---------------------------------------------------------------- bộ sinh mẫu (biến đổi ngược, Box–Muller)
def test_sample_uniform_range_shape_and_moments():
    x = ch4.sample_uniform(2.0, 5.0, (400, 500), np.random.default_rng(1))
    assert x.shape == (400, 500)
    assert x.min() >= 2.0 and x.max() < 5.0
    n = x.size
    assert abs(x.mean() - 3.5) < 4 * math.sqrt(9 / 12 / n)        # EX = (a+b)/2, SE = σ/√n
    assert x.var() == pytest.approx(9 / 12, rel=0.02)               # DX = (b−a)²/12


def test_sample_uniform_reproducible_and_ks():
    a = ch4.sample_uniform(-1.0, 1.0, 5000, np.random.default_rng(7))
    b = ch4.sample_uniform(-1.0, 1.0, 5000, np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert stats.kstest(a, stats.uniform(loc=-1.0, scale=2.0).cdf).pvalue > 0.001


def test_sample_uniform_empty_size():
    assert ch4.sample_uniform(0.0, 1.0, 0, np.random.default_rng(0)).shape == (0,)


def test_sample_exponential_nonnegative_mean_and_ks():
    lam = 2.5
    x = ch4.sample_exponential(lam, 200_000, np.random.default_rng(3))
    assert x.min() >= 0.0
    assert abs(x.mean() - 1 / lam) < 4 * (1 / lam) / math.sqrt(x.size)  # σ = 1/λ
    assert stats.kstest(x[:5000], stats.expon(scale=1 / lam).cdf).pvalue > 0.001


def test_sample_exponential_memoryless():
    x = ch4.sample_exponential(1.0, 400_000, np.random.default_rng(4))
    s, t = 0.7, 0.5
    cond = np.mean(x[x > s] > s + t)
    assert cond == pytest.approx(math.exp(-t), abs=0.01)              # P(X > s+t | X > s) = P(X > t)


@pytest.mark.parametrize("lam", [0.0, -2.0])
def test_sample_exponential_rejects_nonpositive_lambda(lam):
    with pytest.raises(ValueError):
        ch4.sample_exponential(lam, 10, np.random.default_rng(0))


@pytest.mark.parametrize("size", [1, 7, (2, 3)])
def test_sample_normal_odd_and_tuple_sizes(size):
    x = ch4.sample_normal(0.0, 1.0, size, np.random.default_rng(5))
    assert x.shape == (np.empty(size).shape)


def test_sample_normal_moments_and_ks():
    x = ch4.sample_normal(1.0, 3.0, 200_001, np.random.default_rng(6))
    assert abs(x.mean() - 1.0) < 4 * 3.0 / math.sqrt(x.size)
    assert x.std() == pytest.approx(3.0, rel=0.01)
    assert stats.kstest(x[:5000], stats.norm(1.0, 3.0).cdf).pvalue > 0.001


# ---------------------------------------------------------------- Markov, Chebyshev, tần suất thực nghiệm
@pytest.mark.parametrize("mean,a,expected", [(400, 600, 2 / 3), (1, 4, 0.25), (5, 2, 1.0), (0, 3, 0.0)])
def test_markov_bound_hand(mean, a, expected):
    assert ch4.markov_bound(mean, a) == pytest.approx(expected)


@pytest.mark.parametrize("a", [0.0, -1.0])
def test_markov_bound_rejects_nonpositive_a(a):
    with pytest.raises(ValueError):
        ch4.markov_bound(1.0, a)


@pytest.mark.parametrize("var,eps,expected", [(64, 20, 0.16), (1, 2, 0.25), (10, 1, 1.0), (0, 1, 0.0)])
def test_chebyshev_bound_hand(var, eps, expected):
    assert ch4.chebyshev_bound(var, eps) == pytest.approx(expected)


@pytest.mark.parametrize("eps", [0.0, -0.5])
def test_chebyshev_bound_rejects_nonpositive_eps(eps):
    with pytest.raises(ValueError):
        ch4.chebyshev_bound(1.0, eps)


@pytest.mark.parametrize("k", [1.0, 1.5, 2.0, 3.0])
def test_chebyshev_holds_for_normal_exact_tail(k):
    exact = 2 * stats.norm.sf(k)                                     # P(|Z| ≥ k)
    assert exact <= ch4.chebyshev_bound(1.0, k) + 1e-15


@pytest.mark.parametrize("a,expected", [(3, 0.5), (1, 1.0), (4, 0.25), (5, 0.0), (2.5, 0.5)])
def test_empirical_tail_hand(a, expected):
    assert ch4.empirical_tail([1, 2, 3, 4], a) == pytest.approx(expected)       # đếm X ≥ a


@pytest.mark.parametrize("mean,eps,expected", [(2.5, 1.5, 0.5), (2.5, 0.5, 1.0), (2.5, 2.0, 0.0), (1.0, 2.0, 0.5),
                                               (2.5, 1.0, 0.5)])
def test_empirical_deviation_hand(mean, eps, expected):
    assert ch4.empirical_deviation([1, 2, 3, 4], mean, eps) == pytest.approx(expected)


# ---------------------------------------------------------------- xác suất đầy đủ, Bayes
def test_total_probability_hand_three_workshops():
    assert ch4.total_probability([0.5, 0.3, 0.2], [0.01, 0.02, 0.04]) == pytest.approx(0.019)


def test_total_probability_single_hypothesis_and_zero_likelihood():
    assert ch4.total_probability([1.0], [0.37]) == pytest.approx(0.37)
    assert ch4.total_probability([0.4, 0.6], [0.0, 0.0]) == 0.0


@pytest.mark.parametrize("priors,lik", [([0.5, 0.5], [0.1]), ([0.6, 0.6], [0.1, 0.1]), ([1.2, -0.2], [0.1, 0.1]),
                                        ([0.5, 0.5], [0.1, 1.5])])
def test_total_probability_rejects_invalid(priors, lik):
    with pytest.raises(ValueError):
        ch4.total_probability(priors, lik)


def test_simulate_bayes_matches_hand_posterior():
    hand = np.array([0.005, 0.006, 0.008]) / 0.019
    sim = ch4.simulate_bayes([0.5, 0.3, 0.2], [0.01, 0.02, 0.04], n=400_000, seed=11)
    assert np.allclose(sim, hand, atol=0.02)                         # khoảng 7600 lần B xảy ra, SE ≈ 0,005
    assert sim.sum() == pytest.approx(1.0)


def test_simulate_bayes_likelihood_one_returns_priors():
    sim = ch4.simulate_bayes([0.2, 0.8], [1.0, 1.0], n=100_000, seed=2)
    assert np.allclose(sim, [0.2, 0.8], atol=0.01)


def test_simulate_bayes_reproducible_with_seed():
    a = ch4.simulate_bayes([0.3, 0.7], [0.5, 0.1], n=10_000, seed=9)
    b = ch4.simulate_bayes([0.3, 0.7], [0.5, 0.1], n=10_000, seed=9)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------- số lần thành công có khả năng nhất
@pytest.mark.parametrize("n,p", [(10, 0.3), (9, 0.3), (20, 0.5), (5, 0.0), (5, 1.0), (40, 0.37)])
def test_most_likely_successes_vs_scipy_argmax(n, p):
    pmf = stats.binom.pmf(np.arange(n + 1), n, p)
    expected = np.flatnonzero(np.isclose(pmf, pmf.max(), rtol=1e-12)).tolist()
    assert ch4.most_likely_successes(n, p) == expected


# ---------------------------------------------------------------- nhị thức, Poisson, siêu bội: biên
def test_binomial_cdf_edges():
    assert ch4.binomial_cdf(-1, 10, 0.3) == 0.0
    assert ch4.binomial_cdf(10, 10, 0.3) == 1.0
    assert ch4.binomial_cdf(0, 10, 0.0) == pytest.approx(1.0)


def test_binomial_cdf_vs_scipy_larger_n():
    assert ch4.binomial_cdf(20, 50, 0.37) == pytest.approx(stats.binom.cdf(20, 50, 0.37), rel=1e-10)


def test_poisson_cdf_edges():
    assert ch4.poisson_cdf(-1, 3.0) == 0.0
    assert ch4.poisson_cdf(0, 0.0) == pytest.approx(1.0)


def test_poisson_cdf_vs_scipy_large_lambda():
    assert ch4.poisson_cdf(210, 200.0) == pytest.approx(stats.poisson.cdf(210, 200.0), rel=1e-9)


def test_hypergeometric_out_of_support_and_invalid():
    assert ch4.hypergeometric_pmf(5, 10, 3, 4) == 0.0                 # k > K
    assert ch4.hypergeometric_pmf(0, 10, 8, 4) == 0.0                 # k < n − (N − K)
    with pytest.raises(ValueError):
        ch4.hypergeometric_pmf(1, 10, 11, 4)


def test_hypergeometric_sums_to_one():
    total = sum(ch4.hypergeometric_pmf(k, 50, 12, 10) for k in range(11))
    assert total == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- đại lượng ngẫu nhiên rời rạc
@pytest.mark.parametrize("values,probs", [([1, 2, 3], [0.2, 0.5, 0.3]), ([-5, 0, 10, 20], [0.1, 0.4, 0.3, 0.2]),
                                          ([7], [1.0]), ([3, 1, 2], [0.3, 0.2, 0.5])])
def test_discrete_rv_mean_var_vs_scipy(values, probs):
    rv = ch4.DiscreteRV(values, probs)
    ref = stats.rv_discrete(values=(np.array(values) - min(values), probs))   # rv_discrete cần giá trị nguyên ≥ 0
    assert rv.mean() == pytest.approx(ref.mean() + min(values))
    assert rv.var() == pytest.approx(ref.var(), abs=1e-12)


def test_discrete_rv_hand_mode_median_tail():
    rv = ch4.DiscreteRV([1, 2, 3], [0.2, 0.5, 0.3])
    assert rv.mode() == [2.0]
    assert rv.median() == 2.0                                         # F = 0,2; 0,7; 1
    assert rv.prob_less_than(2) == pytest.approx(0.2)


def test_discrete_rv_two_modes_and_lower_median():
    rv = ch4.DiscreteRV([0, 1], [0.5, 0.5])
    assert rv.mode() == [0.0, 1.0]
    assert rv.median() == 0.0                                         # F(0) = 0,5 ≥ 0,5: trung vị dưới


@pytest.mark.parametrize("values,probs", [([1, 2], [0.5, 0.6]), ([1, 2], [1.2, -0.2]), ([1, 2, 3], [0.5, 0.5])])
def test_discrete_rv_rejects_invalid(values, probs):
    with pytest.raises(ValueError):
        ch4.DiscreteRV(values, probs)


# ---------------------------------------------------------------- vector ngẫu nhiên rời rạc 2 chiều
def _jd():
    return ch4.JointDiscrete([0, 1], [0, 1], [[0.4, 0.1], [0.1, 0.4]])


def test_joint_discrete_hand_moments():
    jd = _jd()
    assert jd.EX() == pytest.approx(0.5) and jd.EY() == pytest.approx(0.5)
    assert jd.VarX() == pytest.approx(0.25) and jd.VarY() == pytest.approx(0.25)
    assert jd.cov() == pytest.approx(0.15)                            # E[XY] = 0,4
    assert jd.corr() == pytest.approx(0.6)


def test_joint_discrete_conditional_expectation_hand():
    jd = _jd()
    assert jd.cond_expectation_y_given_x(0) == pytest.approx(0.2)
    assert jd.cond_expectation_y_given_x(1) == pytest.approx(0.8)


def test_joint_discrete_var_mix_and_min_variance_ratio_hand():
    jd = _jd()
    assert jd.var_mix(0.5) == pytest.approx(0.2)                      # 0,0625 + 0,0625 + 2·0,25·0,15
    assert jd.min_variance_ratio() == pytest.approx(0.5)              # (0,25 − 0,15)/(0,5 − 0,3)
    assert jd.mean_mix(0.3) == pytest.approx(0.5)


def test_joint_discrete_matches_sample_statistics():
    jd = ch4.JointDiscrete([1, 2, 4], [-1, 3], [[0.1, 0.2], [0.25, 0.05], [0.3, 0.1]])
    rng = np.random.default_rng(12)
    idx = rng.choice(6, size=400_000, p=jd.P.ravel())
    xs, ys = jd.x[idx // 2], jd.y[idx % 2]
    assert jd.cov() == pytest.approx(np.cov(xs, ys)[0, 1], abs=0.01)
    assert jd.corr() == pytest.approx(np.corrcoef(xs, ys)[0, 1], abs=0.01)


def test_joint_discrete_zero_row_and_degenerate_mix_raise():
    jd = ch4.JointDiscrete([0, 1, 2], [0, 1], [[0.5, 0.0], [0.0, 0.0], [0.0, 0.5]])
    with pytest.raises(ZeroDivisionError):
        jd.cond_expectation_y_given_x(1)
    same = ch4.JointDiscrete([0, 1], [0, 1], [[0.5, 0.0], [0.0, 0.5]])   # X = Y
    with pytest.raises(ZeroDivisionError):
        same.min_variance_ratio()


@pytest.mark.parametrize("xs,ys,table", [([0, 1], [0, 1], [[0.5, 0.5], [0.5, 0.5]]), ([0, 1], [0], [[0.5, 0.5]]),
                                         ([0, 1], [0, 1], [[1.1, -0.1], [0.0, 0.0]])])
def test_joint_discrete_rejects_invalid(xs, ys, table):
    with pytest.raises(ValueError):
        ch4.JointDiscrete(xs, ys, table)


# ---------------------------------------------------------------- chuẩn nhiều chiều
def test_sample_mvn_one_dimension():
    x = ch4.sample_mvn([2.0], [[4.0]], 200_000, np.random.default_rng(13))
    assert x.shape == (200_000, 1)
    assert x.mean() == pytest.approx(2.0, abs=4 * 2 / math.sqrt(200_000))
    assert x.var() == pytest.approx(4.0, rel=0.02)


@pytest.mark.parametrize("mu,cov", [([0, 0], [[1, 0.5], [0.4, 1]]), ([0, 0], [[1, 0], [0, 1], [0, 0]]),
                                    ([0, 0, 0], [[1, 0], [0, 1]])])
def test_sample_mvn_rejects_bad_cov(mu, cov):
    with pytest.raises(ValueError):
        ch4.sample_mvn(mu, cov, 10, np.random.default_rng(0))


def test_sample_mvn_rejects_not_positive_definite():
    with pytest.raises(ValueError):
        ch4.sample_mvn([0, 0], [[1, 2], [2, 1]], 10, np.random.default_rng(0))   # trị riêng −1


def test_sample_mvn_right_multiplication_by_L_transpose():
    """z·Lᵀ cho Cov = L·Lᵀ = Σ; nếu viết nhầm z·L thì Cov = Lᵀ·L ≠ Σ với Σ này."""
    cov = np.array([[4.0, 1.2, 0.0], [1.2, 1.0, 0.3], [0.0, 0.3, 2.0]])
    x = ch4.sample_mvn([0, 0, 0], cov, 300_000, np.random.default_rng(14))
    assert np.allclose(np.cov(x, rowvar=False), cov, atol=0.04)
    L = np.linalg.cholesky(cov)
    assert not np.allclose(L.T @ L, cov, atol=0.04)


@pytest.mark.parametrize("seed", [0, 1])
def test_estimate_mvn_vs_numpy(seed):
    X = np.random.default_rng(seed).normal(size=(30, 4))
    mu, S = ch4.estimate_mvn(X)
    assert np.allclose(mu, X.mean(axis=0), atol=1e-12)
    assert np.allclose(S, np.cov(X, rowvar=False, ddof=1), atol=1e-12)


def test_estimate_mvn_two_samples_and_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    mu, S = ch4.estimate_mvn(X)
    assert np.allclose(mu, [2.0, 5.0])
    assert np.allclose(S, [[2.0, 0.0], [0.0, 0.0]])                   # (1−2)² + (3−2)² chia n − 1 = 1


def test_estimate_mvn_one_dimension_matches_corrected_variance():
    x = np.array([[2.0], [4.0], [4.0], [5.0]])
    _, S = ch4.estimate_mvn(x)
    assert S[0, 0] == pytest.approx(np.var(x, ddof=1))


# ---------------------------------------------------------------- Naive Bayes categorical
def test_naive_bayes_hand_laplace():
    X = np.array([[0], [0], [1], [1], [1]])
    y = np.array([0, 0, 0, 1, 1])
    nb = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X, y)
    # P(x=0|y=0) = (2+1)/(3+2) = 0,6; P(x=0|y=1) = (0+1)/(2+2) = 0,25; tiên nghiệm 0,6 và 0,4
    j0, j1 = 0.6 * 0.6, 0.4 * 0.25
    assert np.allclose(nb.predict_proba([[0]]), [[j0 / (j0 + j1), j1 / (j0 + j1)]])


def test_naive_bayes_vs_sklearn_categorical_nb():
    from sklearn.naive_bayes import CategoricalNB

    rng = np.random.default_rng(15)
    X = rng.integers(0, 3, size=(200, 4))
    y = (X[:, 0] + rng.integers(0, 2, 200) > 1).astype(int)
    ours = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X, y, n_categories=[3, 3, 3, 3])
    ref = CategoricalNB(alpha=1.0, min_categories=3).fit(X, y)
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-10)
    assert np.array_equal(ours.predict(X), ref.predict(X))


def test_naive_bayes_probabilities_sum_to_one():
    X = np.array([[0, 1], [1, 1], [2, 0], [0, 0], [1, 0]])
    y = np.array([0, 1, 1, 0, 1])
    p = ch4.CategoricalNaiveBayes(alpha=0.5).fit(X, y).predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_naive_bayes_alpha_zero_unseen_category_gets_zero_probability():
    X = np.array([[0], [0], [1]])
    y = np.array([0, 0, 1])
    nb = ch4.CategoricalNaiveBayes(alpha=0.0).fit(X, y)
    assert nb.predict_proba([[1]])[0, 0] == 0.0                      # lớp 0 chưa từng thấy x = 1
    assert nb.predict([[1]])[0] == 1


def test_naive_bayes_rejects_negative_alpha():
    with pytest.raises(ValueError):
        ch4.CategoricalNaiveBayes(alpha=-0.1)


def test_sample_uniform_negative_interval():
    x = ch4.sample_uniform(-3.0, -1.0, 10_000, np.random.default_rng(16))
    assert x.min() >= -3.0 and x.max() < -1.0
    assert x.mean() == pytest.approx(-2.0, abs=4 * math.sqrt(4 / 12 / 10_000))


def test_law_of_large_numbers_error_decreases_like_one_over_sqrt_n():
    """|X̄ₙ − μ| trung bình bằng σ·√(2/π)/√n (X̄ₙ xấp xỉ chuẩn); tăng n 100 lần thì sai số giảm khoảng 10 lần."""
    rng = np.random.default_rng(17)
    err = {n: np.mean(np.abs(ch4.sample_exponential(2.0, (2000, n), rng).mean(axis=1) - 0.5)) for n in (30, 3000)}
    assert err[30] / err[3000] == pytest.approx(10.0, rel=0.1)
    assert err[3000] == pytest.approx(0.5 * math.sqrt(2 / math.pi) / math.sqrt(3000), rel=0.1)
