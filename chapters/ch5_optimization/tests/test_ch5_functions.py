"""Tests cho các hàm Chương 5 ngoài vận tải.

Đáp án kỳ vọng lấy từ nghiệm giải tích tính tay; scipy.optimize.minimize
chỉ xuất hiện trong test với vai trò oracle, không nằm trong mlmath/ch5.py.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from mlmath.ch5 import (frank_wolfe, gradient_descent, is_convex_hessian,
                        is_convex_sampling, lagrange_equality,
                        nearest_point_polyhedron, newton, projected_gradient,
                        solve_cutting_stock)

GRID = np.array([[x, y] for x in (-1.5, -0.5, 0.5, 1.5)
                 for y in (-1.5, -0.5, 0.5, 1.5)])


def test_convexity_six_functions():
    cases = [
        (lambda p: p[0] ** 2 + p[1] ** 2, lambda p: 2 * np.eye(2), True),
        (lambda p: p[0] ** 2, lambda p: np.diag([2.0, 0.0]), True),
        (lambda p: np.exp(p[0]) + np.exp(p[1]),
         lambda p: np.diag([np.exp(p[0]), np.exp(p[1])]), True),
        (lambda p: -p[0] ** 2 - p[1] ** 2, lambda p: -2 * np.eye(2), False),
        (lambda p: p[0] ** 2 - p[1] ** 2,
         lambda p: np.diag([2.0, -2.0]), False),
        (lambda p: p[0] ** 3, lambda p: np.diag([6 * p[0], 0.0]), False),
    ]
    for f, hess, expected in cases:
        assert is_convex_sampling(f, GRID, seed=1) is expected
        assert is_convex_hessian(hess, GRID) is expected


def _quadratic():
    f = lambda p: p[0] ** 2 + 10 * p[1] ** 2
    grad = lambda p: np.array([2 * p[0], 20 * p[1]])
    hess = lambda p: np.diag([2.0, 20.0])
    return f, grad, hess


def test_gradient_descent_variants_converge():
    f, grad, _ = _quadratic()
    for method in ("fixed", "decay", "backtracking"):
        result = gradient_descent(f, grad, [1.0, 1.0], step=0.05,
                                  method=method, decay=0.999,
                                  max_iter=5000, tol=1e-8)
        assert result["converged"]
        np.testing.assert_allclose(result["x"], [0, 0], atol=1e-3)
        assert result["grad_norm"] < 1e-8
    momentum = gradient_descent(f, grad, [1.0, 1.0], step=0.05,
                                momentum=0.8, max_iter=2000, tol=1e-8)
    assert momentum["converged"]


def test_newton_quadratic_one_step():
    f, grad, hess = _quadratic()
    result = newton(f, grad, hess, [1.0, 1.0])
    assert result["n_iter"] == 1
    np.testing.assert_allclose(result["x"], [0, 0], atol=1e-12)


def test_lagrange_equality_known_solution():
    result = lagrange_equality(2 * np.eye(2), [0, 0], [[1, 1]], [1])
    np.testing.assert_allclose(result["x"], [0.5, 0.5], atol=1e-12)
    np.testing.assert_allclose(result["lambda"], [-1.0], atol=1e-12)
    assert result["objective"] == pytest.approx(0.5, abs=1e-12)
    np.testing.assert_allclose([result["x"].sum()], [1], atol=1e-12)


def test_nearest_point_polyhedron():
    G = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    h = [2, 0, 2, 0]
    result = nearest_point_polyhedron([3, 1], G, h)
    np.testing.assert_allclose(result["x"], [2, 1], atol=1e-6)
    assert result["distance"] == pytest.approx(1.0, abs=1e-6)
    inside = nearest_point_polyhedron([1, 1], G, h)
    np.testing.assert_allclose(inside["x"], [1, 1], atol=1e-6)


def test_cutting_stock_minimum_waste():
    result = solve_cutting_stock(10, [6, 4], [2, 3])
    assert result["n_bars"] == 3
    assert result["waste"] == pytest.approx(6.0, abs=1e-9)
    produced = np.zeros(2)
    for pattern, count in result["patterns"]:
        produced += np.array(pattern) * count
    np.testing.assert_array_equal(produced, [2, 3])


def test_projected_gradient_and_frank_wolfe():
    f, grad, _ = _quadratic()
    projected = projected_gradient(f, grad, [1.0, 1.0], [-0.5, -0.5],
                                   [0.5, 0.5], step=0.05, max_iter=2000)
    np.testing.assert_allclose(projected["x"], [0, 0], atol=1e-3)

    def oracle(g):
        return np.array([-np.sign(g[0]), -np.sign(g[1])])

    fw = frank_wolfe(f, grad, [1.0, 1.0], oracle, max_iter=500)
    assert fw["fun"] < 0.05


def test_no_banned_minimize_in_ch5():
    source = (Path(__file__).resolve().parents[3] / "mlmath" / "ch5.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported = [alias.name for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names]
    assert "minimize" not in imported


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        gradient_descent(lambda p: 0.0, lambda p: p, [0.0], method="sai")
    with pytest.raises(ValueError):
        lagrange_equality(np.eye(2), [0, 0], [[1, 1]], [1, 2])
    with pytest.raises(ValueError):
        solve_cutting_stock(5, [6], [1])
