"""Tests cho VD2 vận tải xi măng (S < R), đáp án tính tay trong spec.md."""

import numpy as np
import pytest

from mlmath.ch5 import (basis_from_solution, solve_transportation,
                        transportation_potentials)

COST = np.array([[8.0, 5.0, 6.0],
                 [4.0, 7.0, 5.0],
                 [6.0, 4.0, 9.0]])
SUPPLY = np.array([60.0, 50.0, 40.0])
DEMAND = np.array([70.0, 60.0, 50.0])


def test_vd2_objective_and_solution():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    assert result["objective"] == pytest.approx(700, abs=1e-6)
    np.testing.assert_allclose(
        result["x"],
        [[0, 20, 40], [50, 0, 0], [0, 40, 0], [20, 0, 10]], atol=1e-6)


def test_vd2_dummy_supply_and_shortages():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    assert result["dummy"] == ("supply", 30.0)
    np.testing.assert_allclose(result["x"].sum(axis=1), result["supply"],
                               atol=1e-6)
    np.testing.assert_allclose(result["x"].sum(axis=0), result["demand"],
                               atol=1e-6)
    assert np.all(result["x"] >= -1e-9)
    # Hàng cuối là điểm phát giả: B1 thiếu 20, B3 thiếu 10, B2 đủ.
    np.testing.assert_allclose(result["x"][-1], [20, 0, 10], atol=1e-6)


def test_vd2_potentials_prove_optimality():
    result = solve_transportation(COST, SUPPLY, DEMAND)
    basis = basis_from_solution(result["x"])
    u, v, delta = transportation_potentials(result["cost"], basis)
    np.testing.assert_allclose(u, [0, -2, -1, -6], atol=1e-9)
    np.testing.assert_allclose(v, [6, 5, 6], atol=1e-9)
    assert np.all(delta >= -1e-9)
    for i, j in basis:
        assert delta[i, j] == pytest.approx(0, abs=1e-9)
