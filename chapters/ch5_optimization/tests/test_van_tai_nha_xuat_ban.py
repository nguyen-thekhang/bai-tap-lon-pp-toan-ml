"""Tests cho VD1 vận tải nhà xuất bản và các biên của solve_transportation.

Đáp án kỳ vọng lấy từ tính tay bằng thế vị trong spec.md, không sinh từ
chính hàm đang kiểm tra.
"""

import numpy as np
import pytest

from mlmath.ch5 import (basis_from_solution, solve_transportation,
                        transportation_potentials)

COST = np.array([[50.0, 80.0],
                 [100.0, 40.0]])
SUPPLY = np.array([1000.0, 800.0])
DEMAND = np.array([800.0, 600.0])


def test_vd1_objective_and_solution():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    assert result["objective"] == pytest.approx(64_000, abs=1e-6)
    np.testing.assert_allclose(result["x_original"],
                               [[800, 0], [0, 600]], atol=1e-6)


def test_vd1_dummy_and_constraints():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    assert result["dummy"] == ("demand", 400.0)
    np.testing.assert_allclose(result["x"],
                               [[800, 0, 200], [0, 600, 200]], atol=1e-6)
    np.testing.assert_allclose(result["x"].sum(axis=1), result["supply"],
                               atol=1e-6)
    np.testing.assert_allclose(result["x"].sum(axis=0), result["demand"],
                               atol=1e-6)
    assert np.all(result["x"] >= -1e-9)


def test_vd1_potentials_prove_optimality():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    basis = basis_from_solution(result["x"])
    u, v, delta = transportation_potentials(result["cost"], basis)
    np.testing.assert_allclose(u, [0, 0], atol=1e-9)
    np.testing.assert_allclose(v, [50, 40, 0], atol=1e-9)
    assert np.all(delta >= -1e-9)
    for i, j in basis:
        assert delta[i, j] == pytest.approx(0, abs=1e-9)
    assert delta[0, 1] == pytest.approx(40, abs=1e-9)
    assert delta[1, 0] == pytest.approx(50, abs=1e-9)


def test_balanced_problem_adds_no_dummy():
    result = solve_transportation([[1, 2], [3, 4]], [10, 10], [10, 10])
    assert result["dummy"] == (None, 0.0)
    assert result["objective"] == pytest.approx(50, abs=1e-6)
    # Bài này có hai nghiệm tối ưu (chéo chính và chéo phụ cùng cho 50),
    # nên chỉ kiểm ràng buộc, không chốt một nghiệm duy nhất.
    np.testing.assert_allclose(result["x"].sum(axis=1), [10, 10], atol=1e-6)
    np.testing.assert_allclose(result["x"].sum(axis=0), [10, 10], atol=1e-6)


def test_shortage_adds_dummy_supply():
    result = solve_transportation([[5, 1]], [10], [6, 8])
    assert result["dummy"] == ("supply", 4.0)
    assert result["objective"] == pytest.approx(18, abs=1e-6)
    np.testing.assert_allclose(result["x"], [[2, 8], [4, 0]], atol=1e-6)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        solve_transportation(COST, [-1, 800], DEMAND)
    with pytest.raises(ValueError):
        solve_transportation(COST, [1000], DEMAND)
