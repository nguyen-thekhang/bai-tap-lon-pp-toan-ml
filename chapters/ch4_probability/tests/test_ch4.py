"""Test Chương 4 – Tổ hợp và xác suất (mlmath/ch4.py).

Oracle: tính tay, math.comb / math.perm, scipy.stats (chỉ dùng trong test, RULES §4), tính chất xác suất.
"""
import ast
import math
import pathlib

import numpy as np
import pytest
from scipy import stats

from mlmath import ch4

SRC = pathlib.Path(__file__).resolve().parents[3] / "mlmath" / "ch4.py"


# ---------------------------------------------------------------- tổ hợp
@pytest.mark.parametrize("n", [0, 1, 5, 12, 25])
def test_permutations_vs_math(n):
    assert ch4.permutations(n) == math.factorial(n)


@pytest.mark.parametrize("n,k", [(5, 0), (5, 2), (10, 10), (20, 7), (3, 5)])
def test_arrangements_vs_math_perm(n, k):
    assert ch4.arrangements(n, k) == math.perm(n, k)


@pytest.mark.parametrize("n,k", [(5, 2), (10, 0), (10, 10), (52, 5), (100, 37), (4, 6)])
def test_combinations_vs_math_comb(n, k):
    assert ch4.combinations(n, k) == math.comb(n, k)


def test_log_combinations_large_n():
    # C(2000, 1000) vượt float; so log với tổng lgamma tính độc lập
    expect = math.lgamma(2001) - 2 * math.lgamma(1001)
    assert ch4.log_combinations(2000, 1000) == pytest.approx(expect, rel=1e-12)


def test_combinations_invalid():
    with pytest.raises((ValueError, TypeError)):
        ch4.combinations(-1, 2)


# ---------------------------------------------------------------- xác suất toàn phần, Bayes
def test_total_probability_and_bayes_hand():
    # Ví dụ tính tay: P(A) = (0.5, 0.3, 0.2), P(B|A) = (0.01, 0.02, 0.03)
    priors, lik = [0.5, 0.3, 0.2], [0.01, 0.02, 0.03]
    pb = 0.5 * 0.01 + 0.3 * 0.02 + 0.2 * 0.03
    assert ch4.total_probability(priors, lik) == pytest.approx(pb)
    post = ch4.bayes_posterior(priors, lik)
    assert np.allclose(post, np.array([0.005, 0.006, 0.006]) / pb)
    assert np.sum(post) == pytest.approx(1.0)


def test_bayes_simulation_close():
    priors, lik = [0.5, 0.3, 0.2], [0.01, 0.02, 0.03]
    sim = ch4.simulate_bayes(priors, lik, n=200_000, seed=1)
    assert np.allclose(sim, ch4.bayes_posterior(priors, lik), atol=0.03)


def test_bayes_invalid_priors():
    with pytest.raises(ValueError):
        ch4.bayes_posterior([0.5, 0.6], [0.1, 0.2])


# ---------------------------------------------------------------- phân phối rời rạc
@pytest.mark.parametrize("k,n,p", [(0, 10, 0.3), (3, 10, 0.3), (10, 10, 0.3), (500, 1000, 0.5), (7, 20, 0.05)])
def test_binomial_pmf_vs_scipy(k, n, p):
    assert ch4.binomial_pmf(k, n, p) == pytest.approx(stats.binom.pmf(k, n, p), rel=1e-9, abs=1e-300)


@pytest.mark.parametrize("k,n,p", [(-1, 10, 0.3), (3, 10, 0.3), (10, 10, 0.3), (40, 100, 0.45)])
def test_binomial_cdf_vs_scipy(k, n, p):
    assert ch4.binomial_cdf(k, n, p) == pytest.approx(stats.binom.cdf(k, n, p), rel=1e-9, abs=1e-12)


def test_most_likely_successes():
    # mốt của B(n,p) là floor((n+1)p); khi (n+1)p nguyên có hai mốt
    assert list(ch4.most_likely_successes(10, 0.3)) == [3]
    assert sorted(ch4.most_likely_successes(9, 0.5)) == [4, 5]


@pytest.mark.parametrize("k,N,K,n", [(2, 20, 7, 5), (0, 10, 3, 4), (3, 10, 3, 4)])
def test_hypergeometric_vs_scipy(k, N, K, n):
    assert ch4.hypergeometric_pmf(k, N, K, n) == pytest.approx(stats.hypergeom.pmf(k, N, K, n), rel=1e-9)


@pytest.mark.parametrize("k,lam", [(0, 2.0), (3, 2.0), (50, 40.0), (200, 180.0)])
def test_poisson_vs_scipy(k, lam):
    assert ch4.poisson_pmf(k, lam) == pytest.approx(stats.poisson.pmf(k, lam), rel=1e-9)
    assert ch4.poisson_cdf(k, lam) == pytest.approx(stats.poisson.cdf(k, lam), rel=1e-9)


# ---------------------------------------------------------------- phân phối liên tục
@pytest.mark.parametrize("x", [-8.0, -1.96, 0.0, 0.5, 3.0])
def test_normal_pdf_cdf_vs_scipy(x):
    assert ch4.normal_pdf(x, 1.0, 2.0) == pytest.approx(stats.norm.pdf(x, 1.0, 2.0), rel=1e-12)
    assert ch4.normal_cdf(x, 1.0, 2.0) == pytest.approx(stats.norm.cdf(x, 1.0, 2.0), rel=1e-10)


def test_normal_cdf_left_tail_precision():
    # đuôi trái: 1 - Phi(10) bị mất chính xác, erfc thì không
    assert ch4.normal_cdf(-10.0) == pytest.approx(stats.norm.cdf(-10.0), rel=1e-10)


@pytest.mark.parametrize("q", [0.001, 0.025, 0.5, 0.975, 0.999])
def test_normal_ppf_vs_scipy(q):
    assert ch4.normal_ppf(q) == pytest.approx(stats.norm.ppf(q), abs=1e-9)


def test_uniform_exponential_pdf_cdf():
    assert ch4.uniform_cdf(0.25, 0.0, 2.0) == pytest.approx(0.125)
    assert ch4.uniform_pdf(3.0, 0.0, 2.0) == pytest.approx(0.0)
    assert ch4.exponential_cdf(1.0, 2.0) == pytest.approx(1 - math.exp(-2.0))
    assert ch4.exponential_pdf(1.0, 2.0) == pytest.approx(stats.expon.pdf(1.0, scale=0.5))
    with pytest.raises(ValueError):
        ch4.uniform_pdf(0.5, 1.0, 1.0)


# ---------------------------------------------------------------- sinh mẫu (biến đổi ngược, Box–Muller)
def test_samplers_moments_and_ks():
    rng = np.random.default_rng(0)
    u = ch4.sample_uniform(2.0, 5.0, 20_000, rng)
    e = ch4.sample_exponential(2.0, 20_000, rng)
    z = ch4.sample_normal(1.0, 3.0, 20_000, rng)
    assert stats.kstest(u, stats.uniform(2.0, 3.0).cdf).pvalue > 0.001
    assert stats.kstest(e, stats.expon(0, 0.5).cdf).pvalue > 0.001
    assert stats.kstest(z, stats.norm(1.0, 3.0).cdf).pvalue > 0.001
    assert np.all(e >= 0) and np.all((u >= 2.0) & (u <= 5.0))


def test_sample_mvn_uses_cholesky_and_matches_cov():
    rng = np.random.default_rng(3)
    mu = np.array([1.0, -2.0])
    cov = np.array([[2.0, 0.6], [0.6, 1.0]])
    X = ch4.sample_mvn(mu, cov, 50_000, rng)
    assert X.shape == (50_000, 2)
    m_hat, c_hat = ch4.estimate_mvn(X)
    assert np.allclose(m_hat, mu, atol=0.03)
    assert np.allclose(c_hat, cov, atol=0.05)
    assert np.allclose(c_hat, np.cov(X, rowvar=False), atol=1e-10)  # oracle chia n-1


# ---------------------------------------------------------------- biến ngẫu nhiên rời rạc, bảng đồng thời
def test_discrete_rv_hand():
    X = ch4.DiscreteRV([0, 1, 2, 3], [0.1, 0.3, 0.4, 0.2])
    assert X.mean() == pytest.approx(1.7)
    assert X.var() == pytest.approx(0.81)
    assert list(np.atleast_1d(X.mode())) == [2.0]
    with pytest.raises(ValueError):
        ch4.DiscreteRV([0, 1], [0.5, 0.6])


def test_joint_discrete_marginals():
    J = ch4.JointDiscrete([0, 1], [0, 1, 2], [[0.1, 0.2, 0.1], [0.2, 0.3, 0.1]])
    assert np.allclose(J.marginal_x(), [0.4, 0.6])
    assert np.allclose(J.marginal_y(), [0.3, 0.5, 0.2])
    assert J.EX() == pytest.approx(0.6)


# ---------------------------------------------------------------- bất đẳng thức Markov, Chebyshev
def test_markov_chebyshev_bounds_hold():
    rng = np.random.default_rng(5)
    x = rng.exponential(2.0, 50_000)
    assert ch4.empirical_tail(x, 6.0) <= ch4.markov_bound(2.0, 6.0)
    assert ch4.empirical_deviation(x, 2.0, 4.0) <= ch4.chebyshev_bound(4.0, 4.0)
    assert ch4.markov_bound(2.0, 1.0) == 1.0  # cắt về 1


# ---------------------------------------------------------------- Naive Bayes phân loại
def test_categorical_naive_bayes_separable():
    X = np.array([[0, 0], [0, 1], [0, 0], [1, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1, 1, 1])
    clf = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X, y)
    assert list(clf.predict(np.array([[0, 0], [1, 1]]))) == [0, 1]


# ---------------------------------------------------------------- test tĩnh (RULES §4, Chương 4)
FORBIDDEN_CH4 = {"comb", "perm", "linalg"}


def _forbidden_uses(src: str):
    tree = ast.parse(src)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            if mod.startswith("scipy") or any(n.startswith("scipy") for n in names):
                bad.append("scipy")
            if mod == "math" and set(names) & {"comb", "perm"}:
                bad.append("math.comb/perm")
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_CH4:
            bad.append(ast.unparse(node))
    return bad


def test_no_forbidden_in_ch4_source():
    assert _forbidden_uses(SRC.read_text(encoding="utf-8")) == []


def test_static_checker_catches_forbidden():
    assert _forbidden_uses("import math\nx = math.comb(5, 2)") != []
    assert _forbidden_uses("from scipy.stats import binom") != []


def test_bayes_not_confused_with_likelihood():
    # Bệnh hiếm: P(bệnh) = 0,01, P(+|bệnh) = 0,99, P(+|không bệnh) = 0,05.
    post = ch4.bayes_posterior([0.01, 0.99], [0.99, 0.05])
    assert post[0] == pytest.approx(0.0099 / 0.0594)      # = 1/6, khác xa P(+|bệnh) = 0,99
    assert post[0] < 0.2


def test_zero_covariance_does_not_imply_independence():
    # X đều trên {−1, 0, 1}, Y = X²: Cov = 0 nhưng P(X=0, Y=0) ≠ P(X=0)P(Y=0).
    J = ch4.JointDiscrete([-1, 0, 1], [0, 1], [[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]])
    exy = float(np.sum(J.P * np.outer(J.x, J.y)))
    assert exy - J.EX() * J.EY() == pytest.approx(0.0, abs=1e-15)
    assert J.P[1, 0] != pytest.approx(J.marginal_x()[1] * J.marginal_y()[0])
