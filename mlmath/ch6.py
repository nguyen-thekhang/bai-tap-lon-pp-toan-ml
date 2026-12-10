"""Chương 6 – Đặc trưng mẫu và phương pháp ước lượng.

Cần cài đặt (xem chapters/ch6_estimation/spec.md):
    sample_mean, sample_var (S², S′²), grouped_stats, sample_cov, ci_mean (z, t), ci_proportion, ci_variance, coverage_simulation, ols_simple, ols_normal_equation, mle_normal, mle_mvn, mle_categorical, mle_poisson/exp/binom, map_beta_bernoulli

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
"""Chương 6 – Đặc trưng mẫu và các phương pháp ước lượng (Thái Tuấn). Spec: chapters/ch6_estimation/spec.md"""
from math import lgamma

import numpy as np
from scipy.special import gammaincinv, stdtrit  # chỉ để lấy phân vị t, chi2 (như tra bảng)

from mlmath.ch1 import inverse_gj, rank
from mlmath.ch2 import cholesky  # Ch1 (Khang); bản tạm NumPy nếu chưa merge
from mlmath.ch4 import normal_ppf  # Ch4 (cùng người làm)


# ======================================================================
# Đặc trưng mẫu
# ======================================================================

def sample_mean(x):
    x = np.asarray(x, dtype=float)
    return float(x.sum() / x.size)


def sample_variance(x, corrected=False):
    """corrected=False: S^2 = (1/n) sum (x-xbar)^2 (chệch).
    corrected=True : S'^2 = (1/(n-1)) sum (x-xbar)^2 (không chệch)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if corrected and n < 2:
        raise ValueError("cần n >= 2 để tính phương sai hiệu chỉnh")
    ss = np.sum((x - sample_mean(x)) ** 2)
    return float(ss / (n - 1 if corrected else n))


def sample_std(x, corrected=True):
    return float(np.sqrt(sample_variance(x, corrected)))


def sample_proportion(x, predicate):
    x = np.asarray(x)
    return float(np.mean(predicate(x)))


def stats_from_freq_table(values, freqs):
    """Bảng tần số (x_i, n_i): trả về (n, mean, S^2, S'^2)."""
    v = np.asarray(values, dtype=float)
    f = np.asarray(freqs, dtype=float)
    if v.shape != f.shape or np.any(f < 0):
        raise ValueError("bảng tần số không hợp lệ")
    n = f.sum()
    m = np.sum(f * v) / n
    ss = np.sum(f * (v - m) ** 2)
    return float(n), float(m), float(ss / n), float(ss / (n - 1))


def stats_from_intervals(edges, freqs):
    """Bảng theo khoảng [e_i, e_{i+1}) với giá trị đại diện = trung điểm."""
    e = np.asarray(edges, dtype=float)
    if e.size != len(freqs) + 1 or np.any(np.diff(e) <= 0):
        raise ValueError("edges phải tăng chặt và có len(freqs)+1 phần tử")
    mids = (e[:-1] + e[1:]) / 2
    return stats_from_freq_table(mids, freqs)


def sample_mean_vector_and_cov(X, corrected=True):
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    mu = X.mean(axis=0)
    D = X - mu
    return mu, D.T @ D / (n - 1 if corrected else n)


def variance_bias_simulation(mu, sigma, n, trials, seed=0):
    """Trung bình của S^2 và S'^2 qua `trials` mẫu cỡ n. Kỳ vọng lý thuyết: (n-1)/n sigma^2 và sigma^2."""
    rng = np.random.default_rng(seed)
    X = rng.normal(mu, sigma, size=(trials, n))
    m = X.mean(axis=1, keepdims=True)
    ss = ((X - m) ** 2).sum(axis=1)
    return float((ss / n).mean()), float((ss / (n - 1)).mean())


# ======================================================================
# Khoảng tin cậy
# ======================================================================

def t_ppf(q, df):
    return float(stdtrit(df, q))


def chi2_ppf(q, df):
    return float(2.0 * gammaincinv(df / 2.0, q))


def _alpha_split(gamma, side):
    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma phải thuộc (0,1)")
    if side not in ("two", "lower", "upper"):
        raise ValueError("side phải là 'two', 'lower' hoặc 'upper'")
    a = 1.0 - gamma
    return a / 2.0 if side == "two" else a


def ci_mean_known_sigma(x, sigma, gamma=0.95, side="two"):
    """Xbar ± z sigma/sqrt(n). 'lower' -> (xbar - z..., +inf); 'upper' -> (-inf, xbar + z...)."""
    x = np.asarray(x, dtype=float)
    q = normal_ppf(1.0 - _alpha_split(gamma, side))
    m, h = sample_mean(x), q * sigma / np.sqrt(x.size)
    return _wrap(m, h, side)


def ci_mean_unknown_sigma(x, gamma=0.95, side="two"):
    """Xbar ± t_{n-1} S'/sqrt(n) với S' là độ lệch chuẩn hiệu chỉnh."""
    x = np.asarray(x, dtype=float)
    n = x.size
    q = t_ppf(1.0 - _alpha_split(gamma, side), n - 1)
    h = q * np.sqrt(sample_variance(x, corrected=True) / n)
    return _wrap(sample_mean(x), h, side)


def _wrap(m, h, side):
    if side == "two":
        return (m - h, m + h)
    if side == "lower":  # chỉ chặn dưới
        return (m - h, np.inf)
    return (-np.inf, m + h)


def ci_proportion(successes, n, gamma=0.95, side="two"):
    """Xấp xỉ chuẩn (Wald): f ± z sqrt(f(1-f)/n). Cần n f và n(1-f) đủ lớn."""
    if not 0 <= successes <= n or n <= 0:
        raise ValueError("số thành công phải thuộc [0, n]")
    f = successes / n
    q = normal_ppf(1.0 - _alpha_split(gamma, side))
    h = q * np.sqrt(f * (1 - f) / n)
    lo, hi = _wrap(f, h, side)
    return (max(0.0, lo), min(1.0, hi))


def ci_variance(x, gamma=0.95, side="two"):
    """(n-1)S'^2 / chi2_{1-a/2}  ,  (n-1)S'^2 / chi2_{a/2}  (giả thiết X chuẩn)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    ss = (n - 1) * sample_variance(x, corrected=True)
    a = _alpha_split(gamma, side)
    if side == "two":
        return (ss / chi2_ppf(1 - a, n - 1), ss / chi2_ppf(a, n - 1))
    if side == "lower":
        return (ss / chi2_ppf(1 - a, n - 1), np.inf)
    return (0.0, ss / chi2_ppf(a, n - 1))


def coverage_simulation(kind, true_param, gamma=0.95, n=20, trials=10_000, seed=0, sigma=1.0):
    """Lặp `trials` mẫu, đếm tỷ lệ khoảng chứa tham số thật.
    kind: 'mean_known' | 'mean_unknown' | 'variance' | 'proportion' (true_param = p)."""
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(trials):
        if kind == "proportion":
            lo, hi = ci_proportion(int(rng.binomial(n, true_param)), n, gamma)
        else:
            x = rng.normal(0.0, sigma, n)
            if kind == "mean_known":
                lo, hi = ci_mean_known_sigma(x, sigma, gamma)
            elif kind == "mean_unknown":
                lo, hi = ci_mean_unknown_sigma(x, gamma)
            elif kind == "variance":
                lo, hi = ci_variance(x, gamma)
            else:
                raise ValueError("kind không hợp lệ")
        hit += lo <= true_param <= hi
    return hit / trials


# ======================================================================
# OLS và ridge
# ======================================================================

def fit_line(x, y):
    """f(x)=a+bx: b = Cov(x,y)/Var(x) (dạng tâm hoá), a = ybar - b xbar."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 2:
        raise ValueError("cần >= 2 điểm cùng số lượng")
    xc, yc = x - x.mean(), y - y.mean()
    sxx = float(xc @ xc)
    if sxx == 0.0:
        raise ValueError("mọi x bằng nhau: không xác định được đường thẳng")
    b = float(xc @ yc) / sxx
    return float(y.mean() - b * x.mean()), b


def design_matrix_poly(x, degree):
    """Ma trận Vandermonde [1, x, x^2, ..., x^degree]."""
    x = np.asarray(x, dtype=float)
    return np.vander(x, degree + 1, increasing=True)


def ols_normal_equations(X, y):
    """w = (X^T X)^{-1} X^T y bằng nghịch đảo Gauss–Jordan của Ch1."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.shape[0] < X.shape[1]:
        raise ValueError("cần số mẫu >= số tham số")
    G = X.T @ X
    if rank(G) < G.shape[0]:  # hạng tự cài (Ch1), chỉ để báo lỗi
        raise np.linalg.LinAlgError("X^T X suy biến (cột phụ thuộc tuyến tính)")
    return inverse_gj(G) @ (X.T @ y)


def ridge_map(X, y, lam):
    """MAP với tiên nghiệm w ~ N(0, tau^2 I), nhiễu N(0, sigma^2): lam = sigma^2/tau^2.
    w = (X^T X + lam I)^{-1} X^T y. lam=0 trùng OLS/MLE."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if lam < 0:
        raise ValueError("lam phải >= 0")
    G = X.T @ X + lam * np.eye(X.shape[1])
    return inverse_gj(G) @ (X.T @ y)


# ======================================================================
# MLE
# ======================================================================

def mle_normal(x):
    """mu = xbar, sigma^2 = S^2 (chia n, KHÔNG chia n-1)."""
    x = np.asarray(x, dtype=float)
    m = x.mean()
    return float(m), float(np.mean((x - m) ** 2))


def loglik_normal(x, mu, var):
    x = np.asarray(x, dtype=float)
    n = x.size
    return float(-0.5 * n * np.log(2 * np.pi * var) - np.sum((x - mu) ** 2) / (2 * var))


def mle_mvn(X):
    """mu = xbar, Lambda = (1/n) sum (x-mu)(x-mu)^T."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    D = X - mu
    return mu, D.T @ D / X.shape[0]


def loglik_mvn(X, mu, cov):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    D = X - mu
    try:
        L = cholesky(cov)  # cov = L L^T bằng Cholesky tự cài (Ch2)
    except ValueError:
        return -np.inf  # cov không xác định dương
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    sol = inverse_gj(cov) @ D.T
    return float(-0.5 * (n * d * np.log(2 * np.pi) + n * logdet + np.sum(D.T * sol)))


def mle_categorical(counts):
    """lambda_i = X_i / n."""
    c = np.asarray(counts, dtype=float)
    if np.any(c < 0) or c.sum() == 0:
        raise ValueError("counts phải >= 0 và có tổng > 0")
    return c / c.sum()


def loglik_categorical(counts, lam):
    c = np.asarray(counts, dtype=float)
    lam = np.asarray(lam, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(c > 0, c * np.log(lam), 0.0)
    return float(t.sum())


def mle_poisson(x):
    """lambda = xbar."""
    return float(np.mean(np.asarray(x, dtype=float)))


def loglik_poisson(x, lam):
    x = np.asarray(x, dtype=float)
    return float(np.sum(x * np.log(lam) - lam - np.array([lgamma(k + 1) for k in x])))


def mle_exponential(x):
    """lambda = 1/xbar."""
    x = np.asarray(x, dtype=float)
    if np.any(x < 0) or x.mean() == 0:
        raise ValueError("mẫu mũ phải >= 0 và không đồng nhất bằng 0")
    return float(1.0 / x.mean())


def loglik_exponential(x, lam):
    x = np.asarray(x, dtype=float)
    return float(x.size * np.log(lam) - lam * x.sum())


def mle_binomial_p(successes, n_trials_each):
    """x_i ~ B(m, p) độc lập: p = sum x_i / (k m)."""
    s = np.asarray(successes, dtype=float)
    return float(s.sum() / (s.size * n_trials_each))


# ======================================================================
# MAP Beta–Bernoulli
# ======================================================================

def mle_bernoulli(m: int, n: int) -> float:
    if n <= 0 or not 0 <= m <= n:
        raise ValueError("cần 0 <= m <= n, n > 0")
    return m / n


def map_bernoulli(m: int, n: int, alpha: float, beta: float) -> float:
    """theta = (m + alpha - 1)/(n + alpha + beta - 2) (mode của Beta(m+alpha, n-m+beta)).
    Mode hợp lệ khi m+alpha >= 1 và n-m+beta >= 1 (bằng 1 thì mode nằm ở biên 0 hoặc 1, vd Beta(1,1) -> MLE).
    Nếu một tham số < 1, mật độ vô hạn ở biên: không có mode hữu hạn nên ném lỗi thay vì trả số vô nghĩa."""
    if n <= 0 or not 0 <= m <= n:
        raise ValueError("cần 0 <= m <= n, n > 0")
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha, beta phải > 0")
    if m + alpha < 1 or n - m + beta < 1:
        raise ValueError("hậu nghiệm Beta không có mode nội điểm (một tham số < 1)")
    return (m + alpha - 1) / (n + alpha + beta - 2)


# ======================================================================
# Bộ phân loại sinh Gaussian
# ======================================================================

class GaussianGenerativeClassifier:
    def __init__(self, ridge=0.0):
        self.ridge = ridge  # cộng ridge*I vào hiệp phương sai khi suy biến

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.log_prior_, self.mu_, self.cov_, self.logdet_, self.prec_ = [], [], [], [], []
        for k in self.classes_:
            Xk = X[y == k]
            mu, cov = mle_mvn(Xk)
            cov = cov + self.ridge * np.eye(cov.shape[0])
            try:
                L = cholesky(cov)  # Ch2
            except ValueError:
                raise np.linalg.LinAlgError(f"Lambda của lớp {k} suy biến; đặt ridge > 0")
            ld = 2.0 * float(np.sum(np.log(np.diag(L))))
            self.log_prior_.append(np.log(len(Xk) / len(X)))
            self.mu_.append(mu)
            self.cov_.append(cov)
            self.logdet_.append(ld)
            self.prec_.append(inverse_gj(cov))  # Ch1
        return self

    def log_joint(self, X):
        X = np.asarray(X, dtype=float)
        d = X.shape[1]
        out = []
        for lp, mu, ld, P in zip(self.log_prior_, self.mu_, self.logdet_, self.prec_):
            D = X - mu
            maha = np.einsum("ij,jk,ik->i", D, P, D)
            out.append(lp - 0.5 * (d * np.log(2 * np.pi) + ld + maha))
        return np.stack(out, axis=1)

    def predict_proba(self, X):
        lj = self.log_joint(X)
        lj -= lj.max(axis=1, keepdims=True)
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.log_joint(X), axis=1)]