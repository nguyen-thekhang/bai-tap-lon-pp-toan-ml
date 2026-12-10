"""Test các hồ sơ bài Chương 4: đáp án lấy từ lời giải trên slide (Math_for_ML_chapter3_4.pdf) hoặc tính tay."""
import math

import numpy as np
import pytest
from scipy import stats

from mlmath import ch4


def test_bayes_phan_xuong():
    pri, lik = np.array([4, 5, 4]) / 13, np.array([0.4, 0.3, 0.25])
    assert ch4.total_probability(pri, lik) == pytest.approx(4.1 / 13)
    post = ch4.bayes_posterior(pri, lik)
    assert np.allclose(post, np.array([1.6, 1.5, 1.0]) / 4.1)
    assert int(np.argmax(post)) == 0
    assert np.allclose(ch4.simulate_bayes(pri, lik, n=200_000, seed=0), post, atol=0.03)


def test_bernoulli_trac_nghiem():
    ks = list(ch4.most_likely_successes(10, 0.2))
    assert ks == [2]
    assert [12 * k - 20 for k in ks] == [4]


def test_bang_phan_phoi_lai_du_an():
    X = ch4.DiscreteRV([-15, -10, 0, 10, 20, 30], [0.05, 0.05, 0.1, 0.25, 0.45, 0.1])
    assert X.mean() == pytest.approx(13.25)
    assert X.var() == pytest.approx(311.25 - 13.25**2)
    assert [float(v) for v in np.atleast_1d(X.mode())] == [20.0]
    assert float(np.sum(X.p[X.v >= 20])) == pytest.approx(0.55)


def test_nhi_thuc_sieu_boi():
    p = ch4.binomial_pmf(4, 5, 0.6) + ch4.binomial_pmf(5, 5, 0.6)
    assert p == pytest.approx(5 * 0.6**4 * 0.4 + 0.6**5)
    pk = [ch4.hypergeometric_pmf(k, 10, 7, 4) for k in range(1, 5)]
    assert np.allclose(pk, np.array([7, 63, 105, 35]) / 210)
    assert sum(pk[2:]) == pytest.approx(2 / 3)


def test_poisson_khach_hang():
    pa = sum(ch4.poisson_pmf(k, 30) for k in range(28, 33))
    assert pa == pytest.approx(stats.poisson.cdf(32, 30) - stats.poisson.cdf(27, 30), rel=1e-9)
    assert list(ch4.most_likely_successes(25, 0.2)) == [5]
    assert ch4.binomial_pmf(25, 30, 0.2) == pytest.approx(math.comb(30, 25) * 0.2**25 * 0.8**5, rel=1e-9)
    f = math.factorial
    p15 = (f(3) / (f(0) * f(1) * f(2))) * 0.3 * 0.04 + (f(3) / (f(1) * f(0) * f(2))) * 0.5 * 0.04 + 0.008
    assert p15 == pytest.approx(0.104)          # lời giải trên slide tr. 43
    assert ch4.binomial_pmf(2, 3, 0.2) + ch4.binomial_pmf(3, 3, 0.2) == pytest.approx(0.104)


def test_chuan_mu_bao_hanh():
    assert ch4.normal_cdf(18, 18, 4) - ch4.normal_cdf(12, 18, 4) == pytest.approx(stats.norm.cdf(0) - stats.norm.cdf(-1.5))
    assert ch4.normal_cdf(8, 18, 4) == pytest.approx(stats.norm.cdf(-2.5))
    assert 1 - ch4.normal_cdf(30, 18, 4) == pytest.approx(stats.norm.sf(3.0), rel=1e-6)
    assert 180 - 300 * ch4.exponential_cdf(1.0, 0.25) == pytest.approx(180 - 300 * (1 - math.exp(-0.25)))
    t = -4 * math.log(0.8)
    assert 180 - 300 * ch4.exponential_cdf(t, 0.25) == pytest.approx(120.0)


def test_bat_dang_thuc():
    assert ch4.markov_bound(400, 600) == pytest.approx(2 / 3)
    assert 1 - ch4.chebyshev_bound(64, 20) == pytest.approx(0.84)
    y = np.random.default_rng(0).normal(100, 8, 50_000)
    assert ch4.empirical_deviation(y, 100, 20) <= ch4.chebyshev_bound(64, 20)


def test_vector_ngau_nhien_dau_tu():
    J = ch4.JointDiscrete([-10, 0, 10, 20], [6, 8, 10],
                          [[0, 0, 0.1], [0, 0.1, 0.1], [0.1, 0.3, 0], [0.1, 0.2, 0]])
    EX, EY = J.EX(), J.EY()
    VX = float(np.sum(J.marginal_x() * (J.x - EX) ** 2))
    VY = float(np.sum(J.marginal_y() * (J.y - EY) ** 2))
    EXY = float(np.sum(J.P * np.outer(J.x, J.y)))
    assert (EX, EY, EXY) == pytest.approx((9.0, 8.0, 64.0))
    assert math.sqrt(VX) == pytest.approx(9.434, abs=1e-3)
    assert VY == pytest.approx(65.6 - 64)            # slide tr. 47 ghi se(Y) = 24,3311, tính lại được √1,6 ≈ 1,2649
    assert math.sqrt(VY) == pytest.approx(1.2649, abs=1e-4)
    cov = EXY - EX * EY
    a, b = VX + VY - 2 * cov, 2 * cov - 2 * VY
    assert (a, b) == pytest.approx((106.6, -19.2))
    assert -b / (2 * a) == pytest.approx(48 / 533)


def test_tu_dat_sinh_mau():
    S = np.array([[2.0, 0.6, 0.3], [0.6, 1.0, -0.2], [0.3, -0.2, 0.5]])
    X = ch4.sample_mvn(np.zeros(3), S, 100_000, np.random.default_rng(42))
    assert np.allclose(ch4.estimate_mvn(X)[1], S, atol=0.03)


def test_tu_dat_naive_bayes():
    rng = np.random.default_rng(7)
    y = (rng.random(2000) < 0.4).astype(int)
    p_x = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    X = np.column_stack([np.array([rng.choice(3, p=p_x[k]) for k in y]) for _ in range(2)])
    clf = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X[:1500], y[:1500], n_categories=[3, 3])
    lp = np.log([0.6, 0.4])[None, :] + np.log(p_x.T[X[1500:, 0]]) + np.log(p_x.T[X[1500:, 1]])
    acc_bayes = np.mean(np.argmax(lp, axis=1) == y[1500:])
    assert np.mean(clf.predict(X[1500:]) == y[1500:]) >= acc_bayes - 0.03
