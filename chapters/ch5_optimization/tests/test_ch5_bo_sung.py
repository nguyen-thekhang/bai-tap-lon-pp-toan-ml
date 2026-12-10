"""Test bổ sung Chương 5 cho đủ RULES §5 (mỗi hàm ≥ 5 test, ≥ 2 trường hợp biên).

Khang bổ sung cùng Claude Code ngày 11/12/2026, ghi ở PROMPT_LOG [C1-04]. Mã `mlmath/ch5.py` không đổi.
Đáp án lấy từ nguồn độc lập: tính tay, công thức đóng (nghiệm Q⁻¹b, chiếu lên hộp, chiếu lên nửa không gian),
numpy.linalg và scipy.optimize (chỉ dùng trong test, RULES §4), duyệt hết khả năng với bài nhỏ.
"""
import itertools
import math

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

from mlmath.ch5 import (basis_from_solution, frank_wolfe, gradient_descent, is_convex_hessian, is_convex_sampling,
                        lagrange_equality, nearest_point_polyhedron, newton, projected_gradient, solve_cutting_stock,
                        transportation_potentials)

Q = np.array([[3.0, 1.0], [1.0, 2.0]])
B = np.array([1.0, -1.0])
X_STAR = np.linalg.solve(Q, B)                                       # cực tiểu của ½xᵀQx − bᵀx


def f_q(x):
    return 0.5 * x @ Q @ x - B @ x


def g_q(x):
    return Q @ x - B


PTS = np.random.default_rng(5).uniform(-3, 3, size=(40, 2))


# ---------------------------------------------------------------- kiểm tra lồi
@pytest.mark.parametrize("f,expected", [
    (lambda p: p @ p, True),                                         # ‖x‖² lồi
    (lambda p: abs(p[0]) + abs(p[1]), True),                         # chuẩn 1 lồi, không khả vi
    (lambda p: 2 * p[0] - p[1] + 3, True),                           # tuyến tính: vừa lồi vừa lõm
    (lambda p: -(p @ p), False),                                     # lõm
    (lambda p: np.sin(p[0]) + p[1], False),                          # sin trên [−3, 3] không lồi
])
def test_is_convex_sampling_hand(f, expected):
    assert is_convex_sampling(f, PTS, n_pairs=400) is expected


@pytest.mark.parametrize("pts", [np.zeros((1, 2)), np.zeros(5)])
def test_is_convex_sampling_rejects_bad_points(pts):
    with pytest.raises(ValueError):
        is_convex_sampling(lambda p: 0.0, pts)


@pytest.mark.parametrize("H,expected", [
    (np.array([[2.0, 0.0], [0.0, 1.0]]), True),                      # xác định dương
    (np.array([[1.0, 0.0], [0.0, 0.0]]), True),                      # nửa xác định dương (trị riêng 0)
    (np.array([[1.0, 2.0], [2.0, 1.0]]), False),                     # trị riêng 3 và −1
    (np.array([[-1.0, 0.0], [0.0, -2.0]]), False),
    (np.array([[1.0, 1.0], [1.0, 1.0]]), True),                      # trị riêng 2 và 0
])
def test_is_convex_hessian_constant_hessians(H, expected):
    assert is_convex_hessian(lambda p: H, PTS) is expected


def test_is_convex_hessian_point_dependent():
    # f = x⁴ + y²: Hessian diag(12x², 2) nửa xác định dương mọi nơi; f = x³: 6x âm khi x < 0
    assert is_convex_hessian(lambda p: np.diag([12 * p[0] ** 2, 2.0]), PTS)
    assert not is_convex_hessian(lambda p: np.array([[6 * p[0]]]), PTS[:, :1])


def test_is_convex_hessian_rejects_bad_input():
    with pytest.raises(ValueError):
        is_convex_hessian(lambda p: np.eye(2), np.zeros((0, 2)))
    with pytest.raises(ValueError):
        is_convex_hessian(lambda p: np.eye(3), PTS)                  # Hessian sai cỡ


# ---------------------------------------------------------------- gradient descent
@pytest.mark.parametrize("method,kw", [("fixed", {"step": 0.2}), ("backtracking", {"step": 1.0}),
                                       ("decay", {"step": 0.3, "decay": 0.999}),
                                       ("fixed", {"step": 0.1, "momentum": 0.5})])
def test_gradient_descent_reaches_closed_form(method, kw):
    res = gradient_descent(f_q, g_q, [4.0, -4.0], method=method, max_iter=20_000, tol=1e-9, **kw)
    assert res["converged"] and np.allclose(res["x"], X_STAR, atol=1e-7)


def test_gradient_descent_start_at_optimum_zero_iterations():
    res = gradient_descent(f_q, g_q, X_STAR, tol=1e-8)
    assert res["n_iter"] == 0 and res["converged"]


def test_gradient_descent_reports_not_converged_when_max_iter_too_small():
    res = gradient_descent(f_q, g_q, [4.0, -4.0], step=0.01, max_iter=3)
    assert res["n_iter"] == 3 and not res["converged"]


def test_gradient_descent_does_not_modify_x0():
    x0 = np.array([4.0, -4.0])
    gradient_descent(f_q, g_q, x0, max_iter=10)
    assert np.array_equal(x0, [4.0, -4.0])


# ---------------------------------------------------------------- Newton
def test_newton_rosenbrock_vs_known_minimum():
    f = lambda p: (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2
    g = lambda p: np.array([-2 * (1 - p[0]) - 400 * p[0] * (p[1] - p[0] ** 2), 200 * (p[1] - p[0] ** 2)])
    H = lambda p: np.array([[2 - 400 * p[1] + 1200 * p[0] ** 2, -400 * p[0]], [-400 * p[0], 200.0]])
    res = newton(f, g, H, [-1.2, 1.0], max_iter=100)
    assert np.allclose(res["x"], [1.0, 1.0], atol=1e-8)


def test_newton_one_dimension_vs_scipy():
    f = lambda p: math.exp(p[0]) - 2 * p[0]
    res = newton(f, lambda p: np.array([math.exp(p[0]) - 2]), lambda p: np.array([[math.exp(p[0])]]), [3.0])
    assert res["x"][0] == pytest.approx(minimize_scalar(lambda t: math.exp(t) - 2 * t).x, abs=1e-6)
    assert res["x"][0] == pytest.approx(math.log(2), abs=1e-12)


def test_newton_start_at_optimum():
    res = newton(f_q, g_q, lambda p: Q, X_STAR)
    assert res["n_iter"] == 0 and np.allclose(res["x"], X_STAR)


def test_newton_singular_hessian_raises():
    with pytest.raises(ValueError):
        newton(lambda p: p[0] ** 2, lambda p: np.array([2 * p[0], 1.0]), lambda p: np.array([[2.0, 0.0], [0.0, 0.0]]),
               [1.0, 1.0])


# ---------------------------------------------------------------- Lagrange (ràng buộc đẳng thức)
def test_lagrange_equality_hand():
    res = lagrange_equality(np.eye(2), [0.0, 0.0], [[1.0, 1.0]], [1.0])   # min ½‖x‖², x + y = 1
    assert np.allclose(res["x"], [0.5, 0.5])
    assert np.allclose(res["lambda"], [-0.5])                        # x + Aᵀλ = 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lagrange_equality_vs_scipy_slsqp(seed):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(3, 3))
    Qr, c = M @ M.T + np.eye(3), rng.normal(size=3)
    A, b = rng.normal(size=(1, 3)), rng.normal(size=1)
    ref = minimize(lambda x: 0.5 * x @ Qr @ x + c @ x, np.zeros(3), method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda x: A @ x - b}], options={"ftol": 1e-12})
    assert np.allclose(lagrange_equality(Qr, c, A, b)["x"], ref.x, atol=1e-5)


def test_lagrange_equality_singular_kkt_raises():
    with pytest.raises(ValueError):
        lagrange_equality(np.eye(2), [0.0, 0.0], [[1.0, 1.0], [2.0, 2.0]], [1.0, 2.0])   # hai ràng buộc trùng


# ---------------------------------------------------------------- điểm gần nhất trong đa diện
G_BOX = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
H_BOX = np.array([1.0, 1.0, 1.0, 1.0])                               # hộp [−1, 1]²


@pytest.mark.parametrize("p", [[3.0, 0.5], [-2.0, -5.0], [0.2, 4.0]])
def test_nearest_point_box_equals_clip(p):
    res = nearest_point_polyhedron(p, G_BOX, H_BOX)
    assert np.allclose(res["x"], np.clip(p, -1, 1), atol=1e-6)
    assert res["distance"] == pytest.approx(np.linalg.norm(np.array(p) - np.clip(p, -1, 1)), abs=1e-6)


def test_nearest_point_halfspace_projection_formula():
    a, h, p = np.array([1.0, 2.0]), 2.0, np.array([3.0, 3.0])
    expected = p - (a @ p - h) / (a @ a) * a                         # chiếu lên aᵀx = h
    assert np.allclose(nearest_point_polyhedron(p, a[None, :], [h])["x"], expected, atol=1e-6)


def test_nearest_point_on_boundary_has_near_zero_distance():
    """Điểm ở góc hộp: đáp án đúng là khoảng cách 0. CVXOPT dừng khi sai số hàm mục tiêu ½‖x − p‖² cỡ 1e-7,
    nên khoảng cách chỉ chính xác cỡ √1e-7 ≈ 3e-4 (đo được 6,9e-4). Đây là hạn chế của bộ giải, ghi ở [C1-04]."""
    assert nearest_point_polyhedron([1.0, -1.0], G_BOX, H_BOX)["distance"] < 1e-3


def test_nearest_point_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        nearest_point_polyhedron([0.0, 0.0], G_BOX, [1.0, 1.0])


# ---------------------------------------------------------------- cắt thanh
def _brute_min_bars(L, lengths, demands):
    """Duyệt mọi mẫu cắt và mọi số thanh nhỏ dần: số thanh ít nhất đáp ứng đúng nhu cầu."""
    pats = [p for p in itertools.product(*[range(L // l + 1) for l in lengths]) if 0 < np.dot(p, lengths) <= L]
    for nb in range(1, sum(demands) + 1):
        for combo in itertools.combinations_with_replacement(pats, nb):
            if np.array_equal(np.sum(combo, axis=0), demands):
                return nb
    return None


@pytest.mark.parametrize("L,lengths,demands", [(10, [6, 4], [2, 3]), (9, [4, 3, 2], [1, 2, 3]), (7, [7], [3]),
                                               (12, [5, 4], [3, 2])])
def test_cutting_stock_vs_brute_force(L, lengths, demands):
    res = solve_cutting_stock(L, lengths, demands)
    assert res["n_bars"] == _brute_min_bars(L, lengths, demands)
    assert res["waste"] == pytest.approx(res["n_bars"] * L - np.dot(lengths, demands))


@pytest.mark.parametrize("L,lengths,demands", [(10, [0, 4], [1, 1]), (10, [4, 3], [1]), (10, [4], [-1])])
def test_cutting_stock_rejects_invalid(L, lengths, demands):
    with pytest.raises(ValueError):
        solve_cutting_stock(L, lengths, demands)


# ---------------------------------------------------------------- gradient chiếu, Frank–Wolfe
def test_projected_gradient_interior_minimum_equals_unconstrained():
    res = projected_gradient(f_q, g_q, [0.0, 0.0], [-5.0, -5.0], [5.0, 5.0], step=0.2, max_iter=5000, tol=1e-12)
    assert np.allclose(res["x"], X_STAR, atol=1e-8)


def test_projected_gradient_minimum_on_boundary_vs_scipy_bounds():
    lo, hi = [0.5, -0.2], [2.0, 2.0]
    res = projected_gradient(f_q, g_q, [1.0, 1.0], lo, hi, step=0.2, max_iter=5000, tol=1e-12)
    ref = minimize(f_q, [1.0, 1.0], jac=g_q, bounds=list(zip(lo, hi)), method="L-BFGS-B", tol=1e-14)
    assert np.allclose(res["x"], ref.x, atol=1e-6)


def test_projected_gradient_degenerate_box_and_start_outside():
    res = projected_gradient(f_q, g_q, [9.0, 9.0], [1.0, 1.0], [1.0, 1.0])
    assert np.array_equal(res["x"], [1.0, 1.0])                       # hộp một điểm
    res2 = projected_gradient(lambda p: p @ p, lambda p: 2 * p, [10.0], [2.0], [3.0], step=0.1)
    assert res2["x"][0] == pytest.approx(2.0)                         # điểm đầu bị kẹp về hộp


def _simplex_oracle(g):
    s = np.zeros_like(g)
    s[np.argmin(g)] = 1.0
    return s


def test_frank_wolfe_on_simplex_vs_scipy():
    target = np.array([0.6, 0.5, -0.3])
    f = lambda x: np.sum((x - target) ** 2)
    g = lambda x: 2 * (x - target)
    res = frank_wolfe(f, g, [1.0, 0.0, 0.0], _simplex_oracle, max_iter=5000, tol=1e-9)
    ref = minimize(f, np.ones(3) / 3, method="SLSQP", bounds=[(0, 1)] * 3,
                   constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], options={"ftol": 1e-14})
    assert np.allclose(res["x"], ref.x, atol=2e-3)                    # FW hội tụ chậm, O(1/k)


def test_frank_wolfe_linear_objective_reaches_vertex():
    c = np.array([3.0, -1.0, 2.0])
    res = frank_wolfe(lambda x: c @ x, lambda x: c, [1 / 3, 1 / 3, 1 / 3], _simplex_oracle, max_iter=2000)
    assert res["fun"] == pytest.approx(-1.0, abs=2e-3)                # đỉnh e₂


def test_frank_wolfe_stops_immediately_when_gap_zero():
    res = frank_wolfe(lambda x: x @ x, lambda x: 2 * x, [0.0, 0.0], lambda g: np.zeros(2))
    assert res["n_iter"] == 0 and res["gap"] == 0.0


# ---------------------------------------------------------------- bài toán vận tải: cơ sở và thế vị
def test_basis_from_solution_hand_and_tolerance():
    x = np.array([[5.0, 0.0, 1e-9], [0.0, 3.0, 2.0]])
    assert basis_from_solution(x) == [(0, 0), (1, 1), (1, 2)]
    assert basis_from_solution(x, tol=2.5) == [(0, 0), (1, 1)]
    assert basis_from_solution(np.zeros((2, 2))) == []


def test_transportation_potentials_hand():
    cost = np.array([[4.0, 6.0, 9.0], [5.0, 3.0, 8.0]])
    basis = [(0, 0), (0, 2), (1, 1), (1, 2)]                         # 4 = m + n − 1 ô, liên thông
    u, v, d = transportation_potentials(cost, basis)
    # u₀ = 0 → v₀ = 4, v₂ = 9 → u₁ = −1 → v₁ = 4
    assert np.allclose(u, [0.0, -1.0]) and np.allclose(v, [4.0, 4.0, 9.0])
    assert np.allclose(d, [[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])


def test_transportation_potentials_zero_on_basis_property():
    rng = np.random.default_rng(8)
    cost = rng.uniform(1, 10, size=(3, 4))
    basis = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]
    u, v, d = transportation_potentials(cost, basis)
    for i, j in basis:
        assert u[i] + v[j] == pytest.approx(cost[i, j]) and d[i, j] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("cost,basis", [
    (np.ones((2, 2)), [(0, 0), (1, 1)]),                             # không liên thông
    (np.ones((2, 2)), [(0, 0), (0, 5)]),                             # ô ngoài bảng
    (np.ones(4), [(0, 0)]),                                          # cost không phải ma trận
])
def test_transportation_potentials_rejects_invalid(cost, basis):
    with pytest.raises(ValueError):
        transportation_potentials(cost, basis)


# ---------------------------------------------------------------- bổ sung cho đủ 5 test mỗi hàm
def test_basis_from_solution_counts_cells_of_nondegenerate_solution():
    x = np.array([[0.0, 20.0, 10.0], [15.0, 0.0, 5.0]])               # m + n − 1 = 4 ô dương
    cells = basis_from_solution(x)
    assert len(cells) == 4 and all(x[i, j] > 0 for i, j in cells)


def test_basis_from_solution_negative_values_are_not_basis():
    assert basis_from_solution(np.array([[-1.0, 2.0]])) == [(0, 1)]


def test_projected_gradient_one_dimension_equals_clip_of_unconstrained():
    # min (x − 5)² trên [0, 2]: nghiệm là clip(5, 0, 2) = 2
    res = projected_gradient(lambda p: (p[0] - 5) ** 2, lambda p: np.array([2 * (p[0] - 5)]), [0.0], [0.0], [2.0])
    assert res["x"][0] == pytest.approx(2.0)


def test_frank_wolfe_objective_decreases_overall():
    target = np.array([0.2, 0.3, 0.5])
    f = lambda x: np.sum((x - target) ** 2)
    res = frank_wolfe(f, lambda x: 2 * (x - target), [1.0, 0.0, 0.0], _simplex_oracle, max_iter=300)
    vals = [f(h) for h in res["history"]]
    assert vals[-1] < vals[0] and res["fun"] < 1e-3


def test_frank_wolfe_first_step_jumps_to_vertex():
    """Bước k = 0 có hệ số 2/(0 + 2) = 1 nên x₁ đúng bằng đỉnh s₀ (tính tay: ∇f(x₀) = 2·(0,8; −0,3; −0,5),
    nhỏ nhất ở tọa độ 3 nên s₀ = e₃). Test này bắt lỗi viết nhầm hệ số bước thành 1/(k + 2)."""
    target = np.array([0.2, 0.3, 0.5])
    res = frank_wolfe(lambda x: np.sum((x - target) ** 2), lambda x: 2 * (x - target), [1.0, 0.0, 0.0],
                      _simplex_oracle, max_iter=1)
    assert np.allclose(res["x"], [0.0, 0.0, 1.0])


# ---------------------------------------------------------------- test tĩnh: không dùng np.linalg trong phần tự cài
def _linalg_uses(src: str) -> list[str]:
    """Liệt kê mọi chỗ gọi np.linalg / numpy.linalg (thuộc tính hoặc import) trong mã nguồn."""
    import ast

    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Attribute) and node.attr == "linalg":
            bad.append(ast.unparse(node))
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("numpy.linalg"):
            bad.append("from " + node.module)
        if isinstance(node, ast.Import) and any(a.name.startswith("numpy.linalg") for a in node.names):
            bad.append("import numpy.linalg")
    return bad


def test_no_numpy_linalg_in_ch5_source():
    """RULES §4: np.linalg chỉ là oracle trong test. Ch5 giải hệ bằng inverse_gj (Ch1), trị riêng bằng
    orthogonal_diagonalize và chuẩn bằng norm_2 (Ch2); thay đổi ngày 11/12/2026, [C1-05]."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[3] / "mlmath" / "ch5.py").read_text(encoding="utf-8")
    assert _linalg_uses(src) == []


def test_linalg_checker_catches_forbidden():
    assert _linalg_uses("import numpy as np\nx = np.linalg.solve(A, b)") != []
    assert _linalg_uses("from numpy.linalg import eigvalsh") != []
    assert _linalg_uses("y = norm_2(g)") == []


def test_newton_and_lagrange_still_match_numpy_after_replacing_linalg():
    rng = np.random.default_rng(21)
    M = rng.normal(size=(4, 4))
    Qr, c = M @ M.T + np.eye(4), rng.normal(size=4)
    res = newton(lambda x: 0.5 * x @ Qr @ x + c @ x, lambda x: Qr @ x + c, lambda x: Qr, np.zeros(4))
    assert np.allclose(res["x"], np.linalg.solve(Qr, -c), atol=1e-10)   # một bước Newton cho hàm bậc hai
    A, b = rng.normal(size=(2, 4)), rng.normal(size=2)
    K = np.block([[Qr, A.T], [A, np.zeros((2, 2))]])
    ref = np.linalg.solve(K, np.concatenate([-c, b]))
    out = lagrange_equality(Qr, c, A, b)
    assert np.allclose(out["x"], ref[:4], atol=1e-10) and np.allclose(out["lambda"], ref[4:], atol=1e-10)


def test_is_convex_hessian_eigenvalues_vs_numpy():
    """Jacobi (Ch2) phải cho cùng kết luận với np.linalg.eigvalsh trên ma trận đối xứng ngẫu nhiên."""
    rng = np.random.default_rng(22)
    for _ in range(20):
        S = rng.normal(size=(3, 3))
        S = (S + S.T) / 2
        expected = np.linalg.eigvalsh(S).min() >= -1e-9
        assert is_convex_hessian(lambda p, S=S: S, np.zeros((1, 3))) is bool(expected)
