"""Test bổ sung Chương 3 cho đủ RULES §5 (mỗi hàm ≥ 5 test, ≥ 2 trường hợp biên).

Khang bổ sung cùng Claude Code ngày 11/12/2026, ghi ở PROMPT_LOG [C1-04]. Mã `mlmath/ch3.py` không đổi.
Đáp án lấy từ nguồn độc lập: tính tay, sai phân trung tâm viết riêng trong file này (không dùng
`ch3.numerical_*`), scipy.special.expit và scikit-learn (chỉ dùng trong test).
"""
import numpy as np
import pytest
from scipy.special import expit

from mlmath import ch3

RNG = np.random.default_rng(33)


def _fd(f, X, h=1e-6):
    """Gradient số bằng sai phân trung tâm theo từng phần tử, cho X dạng vector hoặc ma trận."""
    X = np.array(X, dtype=float)
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        E = np.zeros_like(X)
        E[idx] = h
        G[idx] = (f(X + E) - f(X - E)) / (2 * h)
    return G


def _rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(b), 1e-300)


# ---------------------------------------------------------------- sigmoid
@pytest.mark.parametrize("z", [0.0, 1.0, -3.5, 40.0, -40.0])
def test_sigmoid_vs_scipy_expit(z):
    assert float(ch3.sigmoid(z)) == pytest.approx(expit(z), rel=1e-15, abs=1e-300)


def test_sigmoid_extreme_values_no_overflow():
    with np.errstate(over="raise", invalid="raise"):                  # không tràn số, không NaN (underflow về 0 là đúng)
        out = ch3.sigmoid(np.array([-1000.0, 1000.0]))
    assert out[0] == pytest.approx(0.0, abs=1e-300) and out[1] == 1.0


def test_sigmoid_symmetry_and_shape():
    z = RNG.normal(0, 5, size=(3, 4))
    s = ch3.sigmoid(z)
    assert s.shape == (3, 4)
    assert np.allclose(ch3.sigmoid(-z), 1 - s, atol=1e-15)


def test_sigmoid_derivative_is_s_times_one_minus_s():
    z = np.linspace(-6, 6, 13)
    h = 1e-6
    d = (ch3.sigmoid(z + h) - ch3.sigmoid(z - h)) / (2 * h)
    s = expit(z)
    assert np.allclose(d, s * (1 - s), atol=1e-9)


# ---------------------------------------------------------------- Jacobian của x ↦ Ax
@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (4, 2)])
def test_jac_linear_map_equals_A_and_fd(shape):
    A = RNG.normal(size=shape)
    x = RNG.normal(size=shape[1])
    J = ch3.jac_linear_map(A, x)
    assert np.array_equal(J, A)
    fd = np.column_stack([_fd(lambda v: (A @ v)[i], x) for i in range(shape[0])]).T
    assert np.allclose(J, fd, atol=1e-8)


def test_jac_linear_map_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        ch3.jac_linear_map(np.ones((2, 3)), np.ones(2))


# ---------------------------------------------------------------- gradient theo ma trận
def test_grad_trace_AX_hand_and_rectangular():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])                 # (2, 3), X phải (3, 2)
    X = RNG.normal(size=(3, 2))
    G = ch3.grad_trace_AX(A, X)
    assert np.array_equal(G, A.T)
    assert _rel(G, _fd(lambda M: np.trace(A @ M), X)) < 1e-8


def test_grad_trace_AX_rejects_mismatch():
    with pytest.raises(ValueError):
        ch3.grad_trace_AX(np.ones((2, 3)), np.ones((2, 3)))


@pytest.mark.parametrize("k", [1, 3])
def test_grad_trace_XtAX_nonsymmetric_vs_fd(k):
    A = RNG.normal(size=(4, 4))                                       # không đối xứng
    X = RNG.normal(size=(4, k))
    assert _rel(ch3.grad_trace_XtAX(A, X), _fd(lambda M: np.trace(M.T @ A @ M), X)) < 1e-7


def test_grad_trace_XtAX_symmetric_is_2AX_and_rejects_mismatch():
    S = np.array([[2.0, 1.0], [1.0, 3.0]])
    X = np.array([[1.0], [-1.0]])
    assert np.allclose(ch3.grad_trace_XtAX(S, X), 2 * S @ X)          # (2·[[1],[−2]])
    with pytest.raises(ValueError):
        ch3.grad_trace_XtAX(np.eye(3), np.ones((2, 2)))


def test_grad_aXb_hand_and_fd():
    a, b = np.array([1.0, 2.0]), np.array([3.0, -1.0, 0.5])
    X = RNG.normal(size=(2, 3))
    G = ch3.grad_aXb(a, b, X)
    assert np.allclose(G, [[3.0, -1.0, 0.5], [6.0, -2.0, 1.0]])
    assert _rel(G, _fd(lambda M: a @ M @ b, X)) < 1e-8


def test_grad_aXb_rejects_mismatch():
    with pytest.raises(ValueError):
        ch3.grad_aXb(np.ones(2), np.ones(3), np.ones((3, 2)))


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (3, 3)])
def test_grad_frobenius_sq_hand_and_fd(shape):
    X = RNG.normal(size=shape)
    G = ch3.grad_frobenius_sq(X)
    assert np.allclose(G, 2 * X)
    assert _rel(G, _fd(lambda M: np.sum(M * M), X)) < 1e-8


def test_grad_frobenius_sq_rejects_vector_and_does_not_modify_input():
    with pytest.raises(ValueError):
        ch3.grad_frobenius_sq(np.ones(3))
    X = np.ones((2, 2))
    ch3.grad_frobenius_sq(X)
    assert np.array_equal(X, np.ones((2, 2)))


# ---------------------------------------------------------------- hồi quy tuyến tính
X_LR = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
Y_LR = np.array([1.0, 3.0, 2.0, 5.0])


def test_loss_linreg_hand():
    w = np.array([1.0, 1.0])                                          # Xw = 1, 2, 3, 4; r = 0, −1, 1, −1
    assert ch3.loss_linreg(w, X_LR, Y_LR) == pytest.approx(3.0)
    assert ch3.loss_linreg(w, X_LR, Y_LR, lam=0.5) == pytest.approx(3.0 + 0.5 * 2)


def test_loss_linreg_zero_at_exact_fit():
    w = np.array([2.0, -1.0])
    assert ch3.loss_linreg(w, X_LR, X_LR @ w) == 0.0


def test_loss_linreg_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        ch3.loss_linreg(np.ones(3), X_LR, Y_LR)


@pytest.mark.parametrize("lam", [0.0, 0.7])
def test_grad_linreg_vs_fd(lam):
    w = RNG.normal(size=2)
    f = lambda v: np.sum((X_LR @ v - Y_LR) ** 2) + lam * v @ v
    assert _rel(ch3.grad_linreg(w, X_LR, Y_LR, lam), _fd(f, w)) < 1e-7


def test_grad_linreg_zero_at_least_squares_and_ridge_solution():
    w_ols = np.linalg.lstsq(X_LR, Y_LR, rcond=None)[0]
    assert np.allclose(ch3.grad_linreg(w_ols, X_LR, Y_LR), 0, atol=1e-10)
    lam = 2.0
    w_r = np.linalg.solve(X_LR.T @ X_LR + lam * np.eye(2), X_LR.T @ Y_LR)
    assert np.allclose(ch3.grad_linreg(w_r, X_LR, Y_LR, lam), 0, atol=1e-10)


def test_grad_linreg_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        ch3.grad_linreg(np.ones(2), X_LR, np.ones(3))


def test_hess_linreg_hand_and_independent_of_w():
    H = ch3.hess_linreg(np.zeros(2), X_LR, Y_LR)
    assert np.allclose(H, [[8.0, 12.0], [12.0, 28.0]])                # 2·XᵀX, XᵀX = [[4, 6], [6, 14]]
    assert np.allclose(H, ch3.hess_linreg(RNG.normal(size=2), X_LR, Y_LR))


def test_hess_linreg_lambda_and_positive_definite():
    Xs = np.array([[1.0, 2.0], [2.0, 4.0]])                           # hạng 1: XᵀX suy biến
    H0 = ch3.hess_linreg(np.zeros(2), Xs, np.zeros(2))
    H1 = ch3.hess_linreg(np.zeros(2), Xs, np.zeros(2), lam=0.5)
    assert np.allclose(H1 - H0, np.eye(2))                           # cộng 2λI
    assert np.linalg.eigvalsh(H0).min() == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.eigvalsh(H1).min() > 0


# ---------------------------------------------------------------- hồi quy logistic
X_LG = np.column_stack([np.ones(40), RNG.normal(size=(40, 2))])
Y_LG = (RNG.uniform(size=40) < expit(X_LG @ np.array([-0.3, 1.5, -1.0]))).astype(float)


def _loss_ref(w):
    z = X_LG @ w
    return np.mean(np.logaddexp(0.0, z) - Y_LG * z)


@pytest.mark.parametrize("seed", [0, 1])
def test_grad_logistic_vs_fd(seed):
    w = np.random.default_rng(seed).normal(size=3)
    assert _rel(ch3.grad_logistic(w, X_LG, Y_LG), _fd(_loss_ref, w)) < 1e-7


def test_grad_logistic_at_zero_hand():
    assert np.allclose(ch3.grad_logistic(np.zeros(3), X_LG, Y_LG), X_LG.T @ (0.5 - Y_LG) / 40)


def test_grad_logistic_zero_at_sklearn_optimum():
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e10, fit_intercept=False, tol=1e-12, max_iter=10_000).fit(X_LG, Y_LG)
    assert np.allclose(ch3.grad_logistic(m.coef_[0], X_LG, Y_LG), 0, atol=1e-6)


def test_hess_logistic_vs_fd_of_gradient():
    w = RNG.normal(size=3)
    H = ch3.hess_logistic(w, X_LG, Y_LG)
    fd = np.column_stack([_fd(lambda v: (X_LG.T @ (expit(X_LG @ v) - Y_LG) / 40)[i], w) for i in range(3)]).T
    assert _rel(H, fd) < 1e-6


def test_hess_logistic_at_zero_is_quarter_gram_and_psd():
    H = ch3.hess_logistic(np.zeros(3), X_LG, Y_LG)
    assert np.allclose(H, X_LG.T @ X_LG / (4 * 40))                  # σ(0)(1 − σ(0)) = 1/4
    assert np.allclose(H, H.T) and np.linalg.eigvalsh(H).min() > 0


def test_hess_logistic_does_not_depend_on_labels():
    w = RNG.normal(size=3)
    assert np.allclose(ch3.hess_logistic(w, X_LG, Y_LG), ch3.hess_logistic(w, X_LG, 1 - Y_LG))


# ---------------------------------------------------------------- Taylor bậc 2
def _quad():
    Q = np.array([[3.0, 1.0], [1.0, 2.0]])
    c = np.array([1.0, -1.0])
    return (lambda v: 0.5 * v @ Q @ v + c @ v + 4.0), (lambda v: Q @ v + c), (lambda v: Q)


def test_taylor_2_exact_for_quadratic():
    f, g, H = _quad()
    x0, x = np.array([0.3, -0.2]), np.array([2.0, 1.5])
    assert ch3.taylor_2(f, g, H, x0, x) == pytest.approx(f(x), rel=1e-14)


def test_taylor_2_at_expansion_point_equals_f():
    f = lambda v: np.exp(v[0]) * np.sin(v[1])
    g = lambda v: np.array([np.exp(v[0]) * np.sin(v[1]), np.exp(v[0]) * np.cos(v[1])])
    H = lambda v: np.array([[np.exp(v[0]) * np.sin(v[1]), np.exp(v[0]) * np.cos(v[1])],
                            [np.exp(v[0]) * np.cos(v[1]), -np.exp(v[0]) * np.sin(v[1])]])
    x0 = np.array([0.2, 0.7])
    assert ch3.taylor_2(f, g, H, x0, x0.copy()) == pytest.approx(f(x0))


def test_taylor_2_error_is_third_order():
    f = lambda v: np.exp(v[0] + 2 * v[1])
    g = lambda v: f(v) * np.array([1.0, 2.0])
    H = lambda v: f(v) * np.array([[1.0, 2.0], [2.0, 4.0]])
    x0, d = np.zeros(2), np.array([1.0, 0.5])
    e1 = abs(f(x0 + 0.1 * d) - ch3.taylor_2(f, g, H, x0, x0 + 0.1 * d))
    e2 = abs(f(x0 + 0.05 * d) - ch3.taylor_2(f, g, H, x0, x0 + 0.05 * d))
    assert e1 / e2 == pytest.approx(8.0, rel=0.1)                     # giảm bước 2 lần thì sai số giảm 2³ lần


def test_taylor_2_rejects_shape_mismatch():
    f, g, H = _quad()
    with pytest.raises(ValueError):
        ch3.taylor_2(f, g, H, np.zeros(2), np.zeros(3))


# ---------------------------------------------------------------- bổ sung cho đủ 5 test mỗi hàm
def test_grad_trace_AX_scalar_case():
    assert np.allclose(ch3.grad_trace_AX([[3.0]], [[7.0]]), [[3.0]])     # d(3x)/dx = 3


def test_grad_aXb_zero_vector_gives_zero_gradient():
    assert np.array_equal(ch3.grad_aXb(np.zeros(2), np.array([1.0, 2.0]), np.ones((2, 2))), np.zeros((2, 2)))


def test_loss_linreg_matches_numpy_sum_of_squares():
    w = RNG.normal(size=2)
    assert ch3.loss_linreg(w, X_LR, Y_LR, lam=3.0) == pytest.approx(np.sum((X_LR @ w - Y_LR) ** 2) + 3.0 * np.sum(w**2))


def test_hess_linreg_vs_fd_of_gradient():
    w = RNG.normal(size=2)
    g = lambda v: 2 * X_LR.T @ (X_LR @ v - Y_LR) + 2 * 0.3 * v
    fd = np.column_stack([_fd(lambda v: g(v)[i], w) for i in range(2)]).T
    assert _rel(ch3.hess_linreg(w, X_LR, Y_LR, 0.3), fd) < 1e-7
