"""Test các hồ sơ bài Chương 6: đáp án lấy từ lời giải trên slide (Math_for_ML_chapter5_6.pdf), tính tay,
hoặc đối chiếu với scipy/numpy (chỉ dùng làm oracle trong test, theo RULES §4)."""
import numpy as np
import pytest
from scipy import stats

from mlmath import ch6


def test_dac_trung_mau_thu_nhap():
    edges = [4.8, 5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4]
    freqs = [5, 20, 65, 105, 100, 50, 15, 5]
    n, m, s2, s2c = ch6.stats_from_intervals(edges, freqs)
    assert n == 365
    assert m == pytest.approx(2036.5 / 365)
    raw = np.repeat([4.9, 5.1, 5.3, 5.5, 5.7, 5.9, 6.1, 6.3], freqs)
    assert s2 == pytest.approx(np.var(raw))
    assert s2c == pytest.approx(np.var(raw, ddof=1))


def test_ols_duong_thang():
    a, b = ch6.fit_line([1, 2, 3], [2, 4, 5])
    assert a == pytest.approx(2 / 3)
    assert b == pytest.approx(1.5)
    r = stats.linregress([1, 2, 3], [2, 4, 5])
    assert (a, b) == pytest.approx((r.intercept, r.slope))
    assert (b, a) == pytest.approx(tuple(np.polyfit([1, 2, 3], [2, 4, 5], 1)))


def test_mle_chuan():
    x = np.random.default_rng(1).normal(5.0, 2.0, 200)
    mu, var = ch6.mle_normal(x)
    loc, scale = stats.norm.fit(x)
    assert mu == pytest.approx(loc)
    assert var == pytest.approx(scale**2)
    best = ch6.loglik_normal(x, mu, var)
    for dm, dv in [(0.1, 0), (-0.1, 0), (0, 0.2), (0, -0.2)]:
        assert ch6.loglik_normal(x, mu + dm, var + dv) < best


def test_mle_chuan_nhieu_chieu():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 3)) @ np.array([[1.0, 0, 0], [0.5, 1.2, 0], [-0.3, 0.4, 0.8]]).T
    m, C = ch6.mle_mvn(X)
    assert np.allclose(m, X.mean(axis=0))
    assert np.allclose(C, np.cov(X.T, bias=True))
    assert np.allclose(C, ch6.sample_mean_vector_and_cov(X)[1] * (len(X) - 1) / len(X))


def test_mle_phan_loai():
    counts = np.array([12, 30, 18, 40])
    lam = ch6.mle_categorical(counts)
    assert np.allclose(lam, [0.12, 0.30, 0.18, 0.40])
    best = ch6.loglik_categorical(counts, lam)
    for alt in ([0.25] * 4, [0.1, 0.3, 0.2, 0.4]):
        assert ch6.loglik_categorical(counts, alt) < best


def test_mle_nhi_thuc_poisson_mu():
    assert ch6.mle_binomial_p(np.array([3, 5, 4]), 10) == pytest.approx(0.4)
    assert ch6.mle_poisson(np.array([1, 2, 3, 6])) == pytest.approx(3.0)
    assert ch6.mle_exponential(np.array([0.5, 1.5, 1.0])) == pytest.approx(1.0)
    xe = np.random.default_rng(5).exponential(1 / 2.5, 500)
    _, scale = stats.expon.fit(xe, floc=0)
    assert ch6.mle_exponential(xe) == pytest.approx(1 / scale)


def test_map_beta_bernoulli():
    assert ch6.map_bernoulli(7, 10, 2, 2) == pytest.approx(8 / 12)
    assert ch6.map_bernoulli(7, 10, 1, 1) == pytest.approx(ch6.mle_bernoulli(7, 10))   # slide tr. 28: α = β = 1 → MLE
    assert ch6.map_bernoulli(0, 3, 2, 2) == pytest.approx(0.2)


def test_tu_dat_khoang_tin_cay():
    x = np.array([4.2, 5.1, 3.9, 6.0, 5.5, 4.8, 5.2, 4.4, 5.9, 5.0])
    n, xb, s = len(x), x.mean(), x.std(ddof=1)
    assert ch6.t_ppf(0.975, 9) == pytest.approx(2.262, abs=1e-3)
    lo, hi = ch6.ci_mean_unknown_sigma(x, 0.95)
    assert (lo, hi) == pytest.approx(stats.t.interval(0.95, n - 1, loc=xb, scale=s / np.sqrt(n)))
    lo, hi = ch6.ci_mean_known_sigma(x, 0.6, 0.95)
    assert (lo, hi) == pytest.approx(stats.norm.interval(0.95, loc=xb, scale=0.6 / np.sqrt(n)))
    lo, hi = ch6.ci_variance(x, 0.95)
    assert lo == pytest.approx((n - 1) * s**2 / stats.chi2.ppf(0.975, n - 1))
    assert hi == pytest.approx((n - 1) * s**2 / stats.chi2.ppf(0.025, n - 1))
    assert ch6.ci_proportion(40, 100, 0.95) == pytest.approx((0.4 - 1.959964 * 0.04898979, 0.4 + 1.959964 * 0.04898979), rel=1e-5)
    for kind, th in [("mean_known", 0.0), ("mean_unknown", 0.0), ("variance", 1.0)]:
        assert abs(ch6.coverage_simulation(kind, th, 0.95, n=20, trials=4000, seed=0) - 0.95) < 0.015


def test_tu_dat_phan_loai_gauss():
    rng = np.random.default_rng(11)
    A = rng.normal([0, 0], [1.0, 0.6], (300, 2))
    B = rng.multivariate_normal([2.0, 1.5], [[0.6, 0.3], [0.3, 0.8]], 300)
    X = np.vstack([A, B]); y = np.array([0] * 300 + [1] * 300)
    clf = ch6.GaussianGenerativeClassifier().fit(X, y)
    P = clf.predict_proba(X)
    assert np.allclose(P.sum(axis=1), 1)
    assert np.mean(clf.predict(X) == y) > 0.85
    assert np.allclose(clf.mu_[0], A.mean(axis=0)) and np.allclose(clf.mu_[1], B.mean(axis=0))
