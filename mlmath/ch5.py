"""Chapter 5: optimization helpers.

Currently implements the transportation problem (open and closed) with
``scipy.optimize.linprog`` and the potentials (thế vị) check used to verify
optimality by hand.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import linprog

# Hàm tự cài của chương trước (RULES §4: np.linalg chỉ dùng làm oracle trong test).
from mlmath.ch1 import inverse_gj            # giải hệ tuyến tính: Newton, KKT
from mlmath.ch2 import norm_2, orthogonal_diagonalize   # chuẩn 2; trị riêng ma trận đối xứng (Jacobi)

__all__ = [
    "solve_transportation", "transportation_potentials", "basis_from_solution",
    "is_convex_sampling", "is_convex_hessian", "gradient_descent", "newton",
    "lagrange_equality", "nearest_point_polyhedron", "solve_cutting_stock",
    "projected_gradient", "frank_wolfe",
]


def _validated(cost, supply, demand):
    """Convert inputs to float arrays and reject malformed data."""
    cost = np.asarray(cost, dtype=float)
    supply = np.asarray(supply, dtype=float)
    demand = np.asarray(demand, dtype=float)

    if cost.ndim != 2:
        raise ValueError("cost must be a 2-D matrix")
    m, n = cost.shape
    if supply.shape != (m,) or demand.shape != (n,):
        raise ValueError("supply/demand shapes must match cost")
    if not (np.all(np.isfinite(cost)) and np.all(np.isfinite(supply))
            and np.all(np.isfinite(demand))):
        raise ValueError("inputs must be finite")
    if np.any(supply < 0) or np.any(demand < 0):
        raise ValueError("supply and demand must be nonnegative")
    return cost, supply, demand


def _close_problem(cost, supply, demand):
    """Pad an open problem to a closed one with a zero-cost dummy.

    Returns (cost_closed, supply_closed, demand_closed, dummy) where dummy
    is ("demand", amount) when supply exceeds demand, ("supply", amount)
    when demand exceeds supply, and (None, 0.0) when already balanced.
    """
    total_supply = float(supply.sum())
    total_demand = float(demand.sum())
    if total_supply > total_demand:
        amount = total_supply - total_demand
        cost_closed = np.hstack([cost, np.zeros((cost.shape[0], 1))])
        demand_closed = np.append(demand, amount)
        return cost_closed, supply.copy(), demand_closed, ("demand", amount)
    if total_demand > total_supply:
        amount = total_demand - total_supply
        cost_closed = np.vstack([cost, np.zeros((1, cost.shape[1]))])
        supply_closed = np.append(supply, amount)
        return cost_closed, supply_closed, demand.copy(), ("supply", amount)
    return cost.copy(), supply.copy(), demand.copy(), (None, 0.0)


def solve_transportation(cost, supply, demand):
    """Solve a transportation problem, open or closed.

    Parameters
    ----------
    cost : (m, n) array_like
        Unit shipping cost from each supply point to each demand point.
    supply : (m,) array_like
        Amount available at each supply point.
    demand : (n,) array_like
        Amount required at each demand point.

    Returns
    -------
    dict with keys ``x`` (closed shipment matrix), ``x_original`` (the part
    on the original points), ``objective``, the closed ``cost``/``supply``/
    ``demand`` actually solved, and ``dummy`` describing the padded point.
    """
    cost, supply, demand = _validated(cost, supply, demand)
    m, n = cost.shape
    cost_c, supply_c, demand_c, dummy = _close_problem(cost, supply, demand)
    mc, nc = cost_c.shape

    # Equality constraints: every row sums to its supply, every column to
    # its demand. Variables are flattened row-major.
    a_eq = np.zeros((mc + nc, mc * nc))
    for i in range(mc):
        a_eq[i, i * nc:(i + 1) * nc] = 1.0
    for j in range(nc):
        a_eq[mc + j, j::nc] = 1.0
    b_eq = np.concatenate([supply_c, demand_c])

    result = linprog(cost_c.ravel(), A_eq=a_eq, b_eq=b_eq,
                     bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(f"linprog failed: {result.message}")

    x = result.x.reshape(mc, nc)
    x[np.abs(x) < 1e-9] = 0.0
    x_original = x[:m, :n]
    return {
        "x": x,
        "x_original": x_original,
        "objective": float(np.sum(cost * x_original)),
        "cost": cost_c,
        "supply": supply_c,
        "demand": demand_c,
        "dummy": dummy,
    }


def basis_from_solution(x, tol=1e-7):
    """Return the positive cells of a shipment matrix as basis candidates."""
    x = np.asarray(x, dtype=float)
    return [(i, j) for i in range(x.shape[0]) for j in range(x.shape[1])
            if x[i, j] > tol]


def transportation_potentials(cost, basis_cells):
    """Compute potentials u, v and reduced costs Δ for a basis.

    Solves u_i + v_j = cost_ij on the basis cells with u_0 = 0 by walking
    the bipartite row/column graph. Raises ValueError if the basis does not
    connect every row and column (e.g. a degenerate solution whose positive
    cells are too few). Δ_ij = cost_ij - (u_i + v_j); a feasible solution is
    optimal when every Δ_ij >= 0.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2-D matrix")
    m, n = cost.shape

    adjacency = [[] for _ in range(m + n)]
    for i, j in basis_cells:
        if not (0 <= i < m and 0 <= j < n):
            raise ValueError(f"basis cell {(i, j)} out of range")
        adjacency[i].append(m + j)
        adjacency[m + j].append(i)

    values = np.full(m + n, np.nan)
    values[0] = 0.0
    queue = deque([0])
    while queue:
        node = queue.popleft()
        for neighbour in adjacency[node]:
            if np.isnan(values[neighbour]):
                i, j = (node, neighbour - m) if node < m else (neighbour, node - m)
                values[neighbour] = cost[i, j] - values[node]
                queue.append(neighbour)
    if np.any(np.isnan(values)):
        raise ValueError("basis does not connect all rows and columns")

    u, v = values[:m], values[m:]
    delta = cost - (u[:, None] + v[None, :])
    return u, v, delta


def is_convex_sampling(f, points, *, n_pairs=200, seed=0, tol=1e-9):
    """Check convexity by the definition on random point pairs.

    Tests f(tx + (1-t)y) <= t f(x) + (1-t) f(y) + tol for random pairs
    from ``points`` (shape (N, d)) and random t in (0, 1). Sampling can
    refute convexity but never proves it; it complements the Hessian test.
    Returns True when no violation is found.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2:
        raise ValueError("points must have shape (N, d) with N >= 2")
    rng = np.random.default_rng(seed)
    values = np.array([float(f(p)) for p in points])
    for _ in range(n_pairs):
        i, j = rng.integers(0, len(points), size=2)
        if i == j:
            continue
        t = float(rng.uniform(0.0, 1.0))
        mid = t * points[i] + (1 - t) * points[j]
        if float(f(mid)) > t * values[i] + (1 - t) * values[j] + tol:
            return False
    return True


def is_convex_hessian(hessian, points, *, tol=1e-9):
    """Check convexity via positive semidefinite Hessians.

    ``hessian`` maps a point to its Hessian matrix. A twice-differentiable
    function is convex on a convex domain when its Hessian is positive
    semidefinite everywhere; here that is checked at the given points by
    requiring every eigenvalue >= -tol. Returns True when all pass.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 1:
        raise ValueError("points must have shape (N, d) with N >= 1")
    for p in points:
        h = np.asarray(hessian(p), dtype=float)
        if h.shape != (len(p), len(p)):
            raise ValueError("hessian must return a (d, d) matrix")
        eigvals, _ = orthogonal_diagonalize((h + h.T) / 2)   # Jacobi tự cài (Ch2)
        if np.min(eigvals) < -tol:
            return False
    return True


def gradient_descent(f, grad, x0, *, step=0.1, max_iter=1000, tol=1e-8,
                     method="fixed", momentum=0.0, decay=0.99):
    """Minimize f by gradient descent, self-implemented.

    method: "fixed" (constant step), "decay" (step * decay**k), or
    "backtracking" (Armijo line search from ``step``). ``momentum`` adds a
    heavy-ball term. Returns a dict with x, fun, grad_norm, n_iter,
    converged and the iterate history. For maximization (e.g. MLE),
    minimize the negative objective.
    """
    if method not in ("fixed", "decay", "backtracking"):
        raise ValueError(f"unknown method: {method}")
    x = np.array(x0, dtype=float)
    velocity = np.zeros_like(x)
    history = [x.copy()]
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if norm_2(g) < tol:
            break
        if method == "backtracking":
            alpha = step
            fx = float(f(x))
            while float(f(x - alpha * g)) > fx - 1e-4 * alpha * float(g @ g):
                alpha *= 0.5
                if alpha < 1e-14:
                    break
        elif method == "decay":
            alpha = step * decay ** k
        else:
            alpha = step
        velocity = momentum * velocity - alpha * g
        x = x + velocity
        history.append(x.copy())
    g = np.asarray(grad(x), dtype=float)
    return {"x": x, "fun": float(f(x)), "grad_norm": float(norm_2(g)),
            "n_iter": len(history) - 1,
            "converged": bool(norm_2(g) < tol), "history": history}


def newton(f, grad, hess, x0, *, max_iter=100, tol=1e-10):
    """Minimize f by Newton's method: solve H p = -g at each step.

    Returns the same dict shape as gradient_descent. Raises ValueError if
    a Hessian is singular and the step cannot be determined.
    """
    x = np.array(x0, dtype=float)
    history = [x.copy()]
    for _ in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if norm_2(g) < tol:
            break
        h = np.asarray(hess(x), dtype=float)
        try:
            step_vec = inverse_gj(h) @ (-g)                  # H p = −g, Gauss–Jordan tự cài (Ch1)
        except ValueError as exc:
            raise ValueError("singular Hessian in Newton step") from exc
        x = x + step_vec
        history.append(x.copy())
    g = np.asarray(grad(x), dtype=float)
    return {"x": x, "fun": float(f(x)), "grad_norm": float(norm_2(g)),
            "n_iter": len(history) - 1,
            "converged": bool(norm_2(g) < tol), "history": history}


def lagrange_equality(Q, c, A, b):
    """Minimize 1/2 x^T Q x + c^T x subject to A x = b (KKT system).

    Solves [[Q, A^T], [A, 0]] [x; lambda] = [-c; b]. Returns a dict with
    x, multipliers lambda and the objective value. Raises ValueError on
    shape mismatch or a singular KKT system.
    """
    Q = np.asarray(Q, dtype=float)
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(c)
    if Q.shape != (n, n) or A.ndim != 2 or A.shape[1] != n or b.shape != (A.shape[0],):
        raise ValueError("shape mismatch in lagrange_equality inputs")
    m = A.shape[0]
    kkt = np.zeros((n + m, n + m))
    kkt[:n, :n] = Q
    kkt[:n, n:] = A.T
    kkt[n:, :n] = A
    rhs = np.concatenate([-c, b])
    try:
        sol = inverse_gj(kkt) @ rhs                          # Gauss–Jordan tự cài (Ch1)
    except ValueError as exc:
        raise ValueError("singular KKT system") from exc
    x, lam = sol[:n], sol[n:]
    return {"x": x, "lambda": lam,
            "objective": float(0.5 * x @ Q @ x + c @ x)}


def nearest_point_polyhedron(point, G, h):
    """Nearest point in {x : G x <= h} to ``point``, solved as a QP.

    Minimizes 1/2 ||x - point||^2 subject to G x <= h with CVXOPT.
    Returns a dict with x, distance and objective. Raises ValueError on
    shape mismatch and RuntimeError when CVXOPT reports no optimum.
    """
    from cvxopt import matrix, solvers

    point = np.asarray(point, dtype=float)
    G = np.asarray(G, dtype=float)
    h = np.asarray(h, dtype=float)
    n = len(point)
    if G.ndim != 2 or G.shape[1] != n or h.shape != (G.shape[0],):
        raise ValueError("shape mismatch in nearest_point_polyhedron inputs")
    solvers.options["show_progress"] = False
    result = solvers.qp(matrix(np.eye(n)), matrix(-point),
                        matrix(G), matrix(h))
    if result["status"] != "optimal":
        raise RuntimeError(f"cvxopt qp status: {result['status']}")
    x = np.array(result["x"]).ravel()
    return {"x": x, "distance": float(norm_2(x - point)),
            "objective": float(0.5 * np.sum((x - point) ** 2))}


def _cutting_patterns(stock_length, lengths):
    """Enumerate every feasible cutting pattern of one stock bar."""
    patterns = []

    def extend(start, remaining, current):
        patterns.append(tuple(current))
        for idx in range(start, len(lengths)):
            if lengths[idx] <= remaining:
                current[idx] += 1
                extend(idx, remaining - lengths[idx], current)
                current[idx] -= 1

    extend(0, stock_length, [0] * len(lengths))
    return patterns


def solve_cutting_stock(stock_length, lengths, demands):
    """Cut bars of ``stock_length`` to meet demands with minimum waste.

    Enumerates cutting patterns and chooses integer pattern counts with
    scipy.optimize.milp so every demand is met exactly while the number
    of bars (hence total waste) is minimized. Returns patterns, counts,
    n_bars and total waste.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    lengths = np.asarray(lengths, dtype=float)
    demands = np.asarray(demands, dtype=float)
    if stock_length <= 0 or np.any(lengths <= 0) or np.any(lengths > stock_length):
        raise ValueError("lengths must be positive and fit the stock bar")
    if np.any(demands < 0) or lengths.shape != demands.shape:
        raise ValueError("demands must be nonnegative and match lengths")
    patterns = _cutting_patterns(stock_length, lengths)
    matrix_patterns = np.array(patterns, dtype=float).T  # (sizes, patterns)
    result = milp(c=np.ones(len(patterns)),
                  constraints=LinearConstraint(matrix_patterns, demands, demands),
                  bounds=Bounds(0, np.inf),
                  integrality=np.ones(len(patterns)))
    if not result.success:
        raise RuntimeError(f"milp failed: {result.message}")
    counts = np.round(result.x).astype(int)
    used = [(patterns[i], int(counts[i])) for i in range(len(patterns))
            if counts[i] > 0]
    n_bars = int(counts.sum())
    waste = float(n_bars * stock_length - float(lengths @ demands))
    return {"patterns": used, "n_bars": n_bars, "waste": waste}


def projected_gradient(f, grad, x0, lower, upper, *, step=0.1,
                       max_iter=1000, tol=1e-8):
    """Gradient descent with projection onto the box [lower, upper]."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    x = np.clip(np.array(x0, dtype=float), lower, upper)
    history = [x.copy()]
    for _ in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        x_new = np.clip(x - step * g, lower, upper)
        history.append(x_new.copy())
        if norm_2(x_new - x) < tol:
            x = x_new
            break
        x = x_new
    g = np.asarray(grad(x), dtype=float)
    return {"x": x, "fun": float(f(x)), "grad_norm": float(norm_2(g)),
            "n_iter": len(history) - 1, "history": history}


def frank_wolfe(f, grad, x0, linear_oracle, *, max_iter=200, tol=1e-8):
    """Frank-Wolfe: move toward the linear-oracle vertex each step.

    ``linear_oracle(g)`` returns argmin of g^T s over the feasible set.
    Uses step 2/(k+2). Returns x, fun, gap estimate and history.
    """
    x = np.array(x0, dtype=float)
    history = [x.copy()]
    gap = np.inf
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        s = np.asarray(linear_oracle(g), dtype=float)
        gap = float(g @ (x - s))
        if gap < tol:
            break
        x = x + (2.0 / (k + 2)) * (s - x)
        history.append(x.copy())
    return {"x": x, "fun": float(f(x)), "gap": gap,
            "n_iter": len(history) - 1, "history": history}
