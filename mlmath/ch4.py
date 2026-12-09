"""Chương 4 – Tổ hợp và xác suất (tự học).

Cần cài đặt (xem chapters/ch4_probability/spec.md):
    perm, arrange, comb (log-gamma), total_probability, bayes, binom_pmf, poisson_pmf, normal_pdf/cdf, uniform/exp sampler (biến đổi ngược), discrete_stats (EX, DX, Mod, Med), joint_table_stats, sample_mvn (dùng cholesky Ch2)

Danh sách hàm bị cấm: flow/RULES.md §4. Được import hàm tự cài của chương trước.
"""
"""Chương 4 – Tổ hợp và xác suất (Thái Tuấn). Spec: chapters/ch4_probability/spec.md"""
from functools import lru_cache
from math import erfc, exp, lgamma, log, pi, sqrt

import numpy as np

from mlmath._compat import cholesky  # Ch2 (Anh Hoàng); bản tạm NumPy nếu chưa merge


# ======================================================================
# Đếm: hoán vị, chỉnh hợp, tổ hợp; nhị thức, siêu bội
# ======================================================================

def _check(n, k):
    if not (isinstance(n, int) and isinstance(k, int)):
        raise TypeError("n, k phải là số nguyên")
    if n < 0 or k < 0:
        raise ValueError("n, k phải >= 0")


def permutations(n: int) -> int:
    """n! chính xác (số nguyên Python, không tràn)."""
    _check(n, 0)
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def arrangements(n: int, k: int) -> int:
    """Chỉnh hợp A(n,k) = n!/(n-k)! = n(n-1)...(n-k+1). Bằng 0 nếu k > n."""
    _check(n, k)
    if k > n:
        return 0
    r = 1
    for i in range(n - k + 1, n + 1):
        r *= i
    return r


def combinations(n: int, k: int) -> int:
    """Tổ hợp C(n,k) bằng truy hồi C(n,j)=C(n,j-1)(n-j+1)/j, chia hết đúng ở mỗi bước."""
    _check(n, k)
    if k > n:
        return 0
    k = min(k, n - k)
    r = 1
    for j in range(1, k + 1):
        r = r * (n - j + 1) // j
    return r


def log_combinations(n: int, k: int) -> float:
    """log C(n,k) bằng log-gamma; dùng khi n lớn (C(n,k) vượt float)."""
    _check(n, k)
    if k > n:
        return float("-inf")
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def binomial_pmf(k: int, n: int, p: float) -> float:
    """P(X=k), X~B(n,p), tính trong miền log để không tràn với n lớn."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p phải thuộc [0,1]")
    if k < 0 or k > n:
        return 0.0
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    return exp(log_combinations(n, k) + k * log(p) + (n - k) * log(1 - p))


def hypergeometric_pmf(k: int, N: int, K: int, n: int) -> float:
    """P(X=k): lấy n phần tử từ N phần tử có K phần tử 'tốt'. = C(K,k)C(N-K,n-k)/C(N,n)."""
    if not (0 <= K <= N and 0 <= n <= N):
        raise ValueError("tham số không hợp lệ")
    if k < max(0, n - (N - K)) or k > min(n, K):
        return 0.0
    return exp(log_combinations(K, k) + log_combinations(N - K, n - k) - log_combinations(N, n))


# ======================================================================
# Xác suất đầy đủ, Bayes, Bernoulli, Monte Carlo
# ======================================================================

def _as_prob_vec(v, name):
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or np.any(v < 0) or np.any(v > 1):
        raise ValueError(f"{name} phải là vector xác suất trong [0,1]")
    return v


def total_probability(priors, likelihoods) -> float:
    """P(B) = sum_i P(A_i) P(B|A_i). priors là hệ đầy đủ (tổng = 1)."""
    pr = _as_prob_vec(priors, "priors")
    li = _as_prob_vec(likelihoods, "likelihoods")
    if pr.shape != li.shape:
        raise ValueError("priors và likelihoods phải cùng kích thước")
    if not np.isclose(pr.sum(), 1.0):
        raise ValueError("priors phải có tổng bằng 1")
    return float(np.sum(pr * li))


def bayes_posterior(priors, likelihoods) -> np.ndarray:
    """P(A_i | B) = P(A_i)P(B|A_i) / P(B). Chú ý: KHÔNG nhầm với P(B|A_i)."""
    pb = total_probability(priors, likelihoods)
    if pb == 0.0:
        raise ZeroDivisionError("P(B) = 0, hậu nghiệm không xác định")
    return np.asarray(priors, dtype=float) * np.asarray(likelihoods, dtype=float) / pb


def simulate_bayes(priors, likelihoods, n=200_000, seed=0) -> np.ndarray:
    """Mô phỏng: chọn A_i theo priors, sinh B theo likelihood, đếm tần suất P(A_i | B xảy ra)."""
    rng = np.random.default_rng(seed)
    pr = np.asarray(priors, dtype=float)
    li = np.asarray(likelihoods, dtype=float)
    a = rng.choice(len(pr), size=n, p=pr)
    b = rng.random(n) < li[a]
    return np.bincount(a[b], minlength=len(pr)) / b.sum()


def most_likely_successes(n: int, p: float):
    """Số lần thành công có khả năng nhất trong B(n,p): các k với P(k) lớn nhất.

    Nếu (n+1)p nguyên thì có hai giá trị (np-q+... = (n+1)p-1 và (n+1)p),
    ngược lại là floor((n+1)p).
    """
    t = (n + 1) * p
    if np.isclose(t, round(t)) and 0 < round(t) <= n:
        k = int(round(t))
        return [k - 1, k]
    return [min(int(np.floor(t)), n)]


# ======================================================================
# pmf/pdf/cdf và bộ sinh mẫu
# ======================================================================

# ---------------- Nhị thức ----------------
def binomial_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(min(1.0, sum(binomial_pmf(i, n, p) for i in range(k + 1))))


# ---------------- Poisson ----------------
def poisson_pmf(k: int, lam: float) -> float:
    """P(X=k) = e^-lam lam^k / k!, tính bằng log để an toàn khi k, lam lớn."""
    if lam < 0:
        raise ValueError("lam phải >= 0")
    if k < 0:
        return 0.0
    if lam == 0:
        return 1.0 if k == 0 else 0.0
    return exp(-lam + k * log(lam) - lgamma(k + 1))


def poisson_cdf(k: int, lam: float) -> float:
    if k < 0:
        return 0.0
    return float(min(1.0, sum(poisson_pmf(i, lam) for i in range(k + 1))))


# ---------------- Chuẩn ----------------
def normal_pdf(x, mu=0.0, sigma=1.0):
    if sigma <= 0:
        raise ValueError("sigma phải > 0")
    x = np.asarray(x, dtype=float)
    z = (x - mu) / sigma
    return np.exp(-0.5 * z * z) / (sigma * sqrt(2 * pi))


def normal_cdf(x, mu=0.0, sigma=1.0):
    """Phi((x-mu)/sigma) = 0.5 erfc(-z/sqrt2). Dùng erfc để đuôi trái không mất chính xác."""
    if sigma <= 0:
        raise ValueError("sigma phải > 0")
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return 0.5 * np.vectorize(erfc)(-z / sqrt(2))


@lru_cache(maxsize=4096)
def _std_normal_ppf(q: float) -> float:
    # chia đôi 100 lần (độ rộng 80 -> ~1e-29, tới giới hạn double); erfc scalar nên nhanh
    lo, hi = -40.0, 40.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * erfc(-mid / sqrt(2)) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def normal_ppf(q: float, mu=0.0, sigma=1.0) -> float:
    """Phân vị chuẩn: giải Phi(z)=q bằng chia đôi. 0<q<1."""
    if not 0.0 < q < 1.0:
        raise ValueError("q phải thuộc (0,1)")
    return mu + sigma * _std_normal_ppf(float(q))


# ---------------- Đều ----------------
def uniform_pdf(x, a=0.0, b=1.0):
    if b <= a:
        raise ValueError("b phải > a")
    x = np.asarray(x, dtype=float)
    return np.where((x >= a) & (x <= b), 1.0 / (b - a), 0.0)


def uniform_cdf(x, a=0.0, b=1.0):
    if b <= a:
        raise ValueError("b phải > a")
    return np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)


# ---------------- Mũ ----------------
def exponential_pdf(x, lam):
    if lam <= 0:
        raise ValueError("lam phải > 0")
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, lam * np.exp(-lam * np.maximum(x, 0)), 0.0)


def exponential_cdf(x, lam):
    if lam <= 0:
        raise ValueError("lam phải > 0")
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 1.0 - np.exp(-lam * np.maximum(x, 0)), 0.0)


# ---------------- Bộ sinh mẫu: biến đổi ngược F^{-1}(U) ----------------
def sample_uniform(a, b, size, rng):
    """F^{-1}(u) = a + (b-a)u."""
    return a + (b - a) * rng.random(size)


def sample_exponential(lam, size, rng):
    """F^{-1}(u) = -ln(1-u)/lam. Dùng 1-u để tránh log(0) vì rng.random() thuộc [0,1)."""
    if lam <= 0:
        raise ValueError("lam phải > 0")
    return -np.log1p(-rng.random(size)) / lam


def sample_normal(mu, sigma, size, rng):
    """Box–Muller từ hai biến đều."""
    n = int(np.prod(size))
    m = (n + 1) // 2
    u1 = 1.0 - rng.random(m)  # (0,1]
    u2 = rng.random(m)
    r = np.sqrt(-2.0 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * pi * u2), r * np.sin(2 * pi * u2)])[:n]
    return (mu + sigma * z).reshape(size)


# ======================================================================
# Đại lượng ngẫu nhiên rời rạc, vector 2 chiều
# ======================================================================

class DiscreteRV:
    def __init__(self, values, probs):
        v = np.asarray(values, dtype=float)
        p = np.asarray(probs, dtype=float)
        if v.shape != p.shape or v.ndim != 1:
            raise ValueError("values và probs phải là vector cùng kích thước")
        if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
            raise ValueError("probs phải >= 0 và tổng bằng 1")
        order = np.argsort(v)
        self.v, self.p = v[order], p[order]

    def mean(self) -> float:
        return float(np.sum(self.v * self.p))

    def var(self) -> float:
        """DX = E[X^2] - (EX)^2, tính theo dạng tâm hoá để tránh trừ hai số gần nhau."""
        m = self.mean()
        return float(np.sum(self.p * (self.v - m) ** 2))

    def mode(self):
        """Mọi giá trị có xác suất lớn nhất (có thể nhiều mốt)."""
        mx = self.p.max()
        return self.v[np.isclose(self.p, mx)].tolist()

    def median(self) -> float:
        """Giá trị nhỏ nhất x có F(x) >= 0.5 (quy ước trung vị dưới)."""
        cdf = np.cumsum(self.p)
        return float(self.v[np.searchsorted(cdf, 0.5 - 1e-12)])

    def prob_less_than(self, c: float) -> float:
        return float(self.p[self.v < c].sum())


class JointDiscrete:
    """Bảng đồng thời P(X=x_i, Y=y_j): hàng ứng với x, cột ứng với y."""

    def __init__(self, xs, ys, table):
        self.x = np.asarray(xs, dtype=float)
        self.y = np.asarray(ys, dtype=float)
        self.P = np.asarray(table, dtype=float)
        if self.P.shape != (len(self.x), len(self.y)):
            raise ValueError("kích thước bảng không khớp xs, ys")
        if np.any(self.P < 0) or not np.isclose(self.P.sum(), 1.0):
            raise ValueError("bảng phải >= 0 và tổng bằng 1")

    def marginal_x(self):
        return self.P.sum(axis=1)

    def marginal_y(self):
        return self.P.sum(axis=0)

    def EX(self):
        return float(self.x @ self.marginal_x())

    def EY(self):
        return float(self.y @ self.marginal_y())

    def VarX(self):
        return float(self.marginal_x() @ (self.x - self.EX()) ** 2)

    def VarY(self):
        return float(self.marginal_y() @ (self.y - self.EY()) ** 2)

    def cov(self):
        """Cov = E[XY] - EX EY (E[XY] lấy trên bảng đồng thời)."""
        exy = float(self.x @ self.P @ self.y)
        return exy - self.EX() * self.EY()

    def corr(self):
        return self.cov() / np.sqrt(self.VarX() * self.VarY())

    def cond_expectation_y_given_x(self, i: int) -> float:
        """E(Y | X = x_i) = sum_j y_j P(i,j) / P(X=x_i)."""
        px = self.marginal_x()[i]
        if px == 0:
            raise ZeroDivisionError("P(X=x_i)=0")
        return float(self.y @ self.P[i] / px)

    def var_mix(self, s: float) -> float:
        """Var(sX+(1-s)Y) = s^2 VarX + (1-s)^2 VarY + 2 s (1-s) Cov."""
        return s * s * self.VarX() + (1 - s) ** 2 * self.VarY() + 2 * s * (1 - s) * self.cov()

    def mean_mix(self, s: float) -> float:
        return s * self.EX() + (1 - s) * self.EY()

    def min_variance_ratio(self) -> float:
        """s* = (VarY - Cov)/(VarX + VarY - 2Cov). Không ép vào [0,1]; người dùng tự cắt nếu cấm bán khống."""
        a, b, c = self.VarX(), self.VarY(), self.cov()
        den = a + b - 2 * c
        if np.isclose(den, 0.0):
            raise ZeroDivisionError("VarX+VarY-2Cov = 0 (X-Y gần hằng số), s* không duy nhất")
        return (b - c) / den


# ======================================================================
# Markov, Chebyshev
# ======================================================================

def markov_bound(mean: float, a: float) -> float:
    """X >= 0: P(X >= a) <= EX / a (cắt về 1)."""
    if a <= 0:
        raise ValueError("a phải > 0")
    return min(1.0, mean / a)


def chebyshev_bound(var: float, eps: float) -> float:
    """P(|X - EX| >= eps) <= DX / eps^2 (cắt về 1)."""
    if eps <= 0:
        raise ValueError("eps phải > 0")
    return min(1.0, var / eps**2)


def empirical_tail(samples, a):
    return float(np.mean(np.asarray(samples) >= a))


def empirical_deviation(samples, mean, eps):
    return float(np.mean(np.abs(np.asarray(samples) - mean) >= eps))


# ======================================================================
# Chuẩn nhiều chiều
# ======================================================================

def sample_mvn(mu, cov, n, rng):
    """x = mu + L z, với cov = L L^T, z ~ N(0, I). Mỗi hàng của kết quả là một mẫu."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    d = mu.size
    if cov.shape != (d, d):
        raise ValueError("cov phải là ma trận d x d")
    if not np.allclose(cov, cov.T):
        raise ValueError("cov phải đối xứng")
    L = cholesky(cov)  # lỗi nếu cov không xác định dương
    z = rng.standard_normal((n, d))
    return mu + z @ np.asarray(L).T  # (L z)^T = z L^T


def estimate_mvn(X):
    """Ước lượng mu_hat = trung bình, cov_hat = (1/(n-1)) sum (x-mu)(x-mu)^T."""
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    D = X - mu
    return mu, D.T @ D / (X.shape[0] - 1)


# ======================================================================
# Naive Bayes categorical
# ======================================================================

class CategoricalNaiveBayes:
    """P(y|x) ∝ P(y) prod_j P(x_j | y), với
    P(x_j=c | y=k) = (N_kjc + alpha) / (N_k + alpha * n_categories_j).
    Mọi phép tính trong miền log để không underflow."""

    def __init__(self, alpha: float = 1.0):
        if alpha < 0:
            raise ValueError("alpha phải >= 0")
        self.alpha = alpha

    def fit(self, X, y, n_categories=None):
        X = np.asarray(X, dtype=int)
        y = np.asarray(y, dtype=int)
        n, d = X.shape
        self.classes_ = np.unique(y)
        self.n_cat_ = (X.max(axis=0) + 1) if n_categories is None else np.asarray(n_categories)
        self.log_prior_ = np.log(np.array([(y == k).mean() for k in self.classes_]))
        self.log_lik_ = []  # theo đặc trưng j: mảng (K, C_j)
        for j in range(d):
            C = int(self.n_cat_[j])
            tab = np.zeros((len(self.classes_), C))
            for a, k in enumerate(self.classes_):
                tab[a] = np.bincount(X[y == k, j], minlength=C)
            with np.errstate(divide="ignore"):
                self.log_lik_.append(
                    np.log(tab + self.alpha) - np.log(tab.sum(1, keepdims=True) + self.alpha * C)
                )
        return self

    def predict_log_joint(self, X):
        X = np.asarray(X, dtype=int)
        out = np.tile(self.log_prior_, (X.shape[0], 1))
        for j, ll in enumerate(self.log_lik_):
            out += ll[:, X[:, j]].T
        return out

    def predict_proba(self, X):
        lj = self.predict_log_joint(X)
        lj -= lj.max(axis=1, keepdims=True)  # log-sum-exp
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_joint(X), axis=1)]