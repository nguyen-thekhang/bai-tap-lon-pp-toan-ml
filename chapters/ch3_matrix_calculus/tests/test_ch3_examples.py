"""4 đề mẫu bài giảng + 3 bài tự đặt. Đáp án tính tay."""
import numpy as np
from mlmath import ch3

rng = np.random.default_rng(2)

# ---- Đề mẫu 1: f = x1² − 2x1x2 + 2x2²
def test_sample1_grad_hessian():
    f = lambda v: v[0]**2 - 2*v[0]*v[1] + 2*v[1]**2
    x = np.array([1.5, -0.5])
    grad_hand = np.array([2*x[0] - 2*x[1], -2*x[0] + 4*x[1]])
    assert np.allclose(ch3.numerical_gradient(f, x), grad_hand, atol=1e-6)
    assert np.allclose(ch3.numerical_hessian(f, x), [[2, -2], [-2, 4]], atol=1e-5)

# ---- Đề mẫu 2: quy tắc chuỗi, J(g∘f) = Jg(f(x))·Jf(x)
f_vec = lambda v: np.array([v[1], v[2], v[0]])
g_vec = lambda u: np.array([u[0] + u[2], u[1] - u[2]])

def test_sample2_chain_rule():
    x = rng.normal(size=3)
    Jf = ch3.numerical_jacobian(f_vec, x)
    Jg = ch3.numerical_jacobian(g_vec, f_vec(x))
    J_direct = ch3.numerical_jacobian(lambda v: g_vec(f_vec(v)), x)
    hand = np.array([[1, 1, 0], [-1, 0, 1]], dtype=float)   # tính tay
    assert np.allclose(Jg @ Jf, hand, atol=1e-7)
    assert np.allclose(J_direct, hand, atol=1e-7)

def test_sample2_order_matters():
    """Thứ tự nhân quan trọng: Jf (3x3) @ Jg (2x3) không hợp lệ."""
    x = rng.normal(size=3)
    Jf = ch3.numerical_jacobian(f_vec, x)
    Jg = ch3.numerical_jacobian(g_vec, f_vec(x))
    assert (Jg @ Jf).shape == (2, 3)
    assert Jf.shape == (3, 3) and Jg.shape == (2, 3)

# ---- Đề mẫu 3: quy tắc tích ∇(f(x)ᵀ g(x)) = Jfᵀ g + Jgᵀ f
def test_sample3_product_rule():
    M, N = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    f = lambda v: np.sin(M @ v)
    g = lambda v: N @ v + v**2
    x = rng.normal(size=3)
    Jf, Jg = ch3.numerical_jacobian(f, x), ch3.numerical_jacobian(g, x)
    rule = Jf.T @ g(x) + Jg.T @ f(x)
    direct = ch3.numerical_gradient(lambda v: f(v) @ g(v), x)
    assert np.allclose(rule, direct, atol=1e-6)

# ---- Đề mẫu 4: ∇‖Ax−b‖² và ∇‖X‖_F²
def test_sample4_norm_gradients():
    A = rng.normal(size=(5, 3)); b = rng.normal(size=5); x = rng.normal(size=3)
    g = ch3.numerical_gradient(lambda v: np.sum((A @ v - b)**2), x)
    assert np.allclose(g, 2 * A.T @ (A @ x - b), atol=1e-6)
    X = rng.normal(size=(3, 3))
    gX = ch3.numerical_matrix_gradient(lambda M: np.sum(M**2), X)
    assert np.allclose(gX, 2 * X, atol=1e-6)

# ---- Tự đặt (ứng dụng ML 1): hồi quy tuyến tính L(w)=‖Xw−y‖² + λ‖w‖²
def test_custom_ml_linear_regression_hessian_pd():
    X = rng.normal(size=(30, 4)); y = rng.normal(size=30); w = rng.normal(size=4)
    lam = 0.5
    L = lambda v: ch3.loss_linreg(v, X, y, lam)
    assert np.allclose(ch3.grad_linreg(w, X, y, lam), ch3.numerical_gradient(L, w), atol=1e-5)
    H = ch3.hess_linreg(w, X, y, lam)
    assert np.allclose(H, ch3.numerical_hessian(L, w), atol=1e-4)
    # Sylvester: mọi định thức con chính > 0 (thay bằng sylvester_positive_definite của Ch2 khi có)
    assert all(np.linalg.det(H[:k, :k]) > 0 for k in range(1, 5))

# ---- Tự đặt (ứng dụng ML 2): hồi quy logistic
def test_custom_ml_logistic():
    X = rng.normal(size=(50, 3)); y = (rng.random(50) < 0.5).astype(float); w = rng.normal(size=3)
    L = lambda v: ch3.loss_logistic(v, X, y)
    assert np.allclose(ch3.grad_logistic(w, X, y), ch3.numerical_gradient(L, w), atol=1e-7)
    H = ch3.hess_logistic(w, X, y)
    assert np.allclose(H, ch3.numerical_hessian(L, w), atol=1e-5)
    assert np.all(np.linalg.eigvalsh(H) > 0)

def test_logistic_stable_for_large_scores():
    X = np.array([[1000.0]]); y = np.array([1.0]); w = np.array([1.0])
    assert np.isfinite(ch3.loss_logistic(w, X, y))
    assert np.all(np.isfinite(ch3.grad_logistic(w, X, y)))

# ---- Tự đặt (cơ bản): hàm hợp ‖AXB−C‖²_F của ma trận 3×3
def test_custom_basic_composite_matrix():
    A, B, C, X = (rng.normal(size=(3, 3)) for _ in range(4))
    g = ch3.numerical_matrix_gradient(lambda M: np.sum((A @ M @ B - C)**2), X)
    assert np.allclose(ch3.grad_composite(A, B, C, X), g, atol=1e-5)
