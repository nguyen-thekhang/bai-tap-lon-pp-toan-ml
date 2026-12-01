"""Test Ch2 – hệ vector (hạng, độc lập, cơ sở), chuẩn, đổi cơ sở.

Oracle: tính tay, np.linalg.matrix_rank/norm/solve (chỉ dùng ở file test), tính chất toán học.
Quy ước: mỗi CỘT của V là một vector (xem spec.md §0).
"""
import numpy as np
import pytest

from mlmath.ch2 import (
    change_of_basis_matrix, coordinates, extract_basis, is_linearly_independent,
    norm_2, norm_frobenius, norm_inf, norm_p, rank_of_vectors, unit_ball_points,
)

SEED = 0


# ---------- Hạng / độc lập / cơ sở ----------

def test_hand_independent_lecture_example():
    # các cột: (1,1,1), (1,1,0), (0,1,1)
    V = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]])
    assert is_linearly_independent(V)
    assert rank_of_vectors(V) == 3


def test_hand_dependent_and_basis_indices():
    # cột: (1,2), (2,4), (0,1): cột 1 = 2*cột 0
    V = np.array([[1, 2, 0], [2, 4, 1]])
    assert rank_of_vectors(V) == 2
    assert not is_linearly_independent(V)
    B, idx = extract_basis(V)
    assert idx == [0, 2]
    assert np.array_equal(B, V[:, [0, 2]])


@pytest.mark.parametrize("n,k,r", [(4, 6, 2), (5, 3, 3), (6, 6, 4), (3, 8, 3)])
def test_rank_vs_numpy_low_rank(n, k, r):
    rng = np.random.default_rng(SEED)
    V = rng.normal(size=(n, r)) @ rng.normal(size=(r, k))   # hạng ≤ r
    assert rank_of_vectors(V) == np.linalg.matrix_rank(V)


def test_extract_basis_is_independent_and_spans():
    rng = np.random.default_rng(SEED)
    V = rng.normal(size=(5, 3)) @ rng.normal(size=(3, 7))
    B, idx = extract_basis(V)
    assert B.shape == (5, 3)
    assert np.linalg.matrix_rank(B) == 3
    assert np.linalg.matrix_rank(np.hstack([B, V])) == 3      # span không đổi
    assert np.array_equal(B, V[:, idx])                       # cột GỐC của V


def test_empty_system():
    V = np.empty((3, 0))
    assert rank_of_vectors(V) == 0
    assert is_linearly_independent(V)
    B, idx = extract_basis(V)
    assert B.shape == (3, 0) and idx == []


def test_zero_vector_and_duplicate_are_dependent():
    assert not is_linearly_independent(np.array([[1.0, 0.0], [2.0, 0.0]]))
    assert not is_linearly_independent(np.array([[1.0, 1.0], [2.0, 2.0]]))


def test_more_vectors_than_dimension_is_dependent():
    assert not is_linearly_independent(np.eye(2)[:, [0, 1, 0]])


def test_nearly_singular_treated_as_dependent():
    V = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-13]])
    assert rank_of_vectors(V) == 1


def test_rank_inputs_not_mutated_and_ndim_checked():
    V = np.array([[1.0, 2.0], [3.0, 4.0]])
    V0 = V.copy()
    rank_of_vectors(V)
    assert np.array_equal(V, V0)
    with pytest.raises(ValueError):
        rank_of_vectors(np.ones(3))


# ---------- Chuẩn ----------

def test_norm_hand():
    assert norm_2([3, -4]) == pytest.approx(5.0, rel=1e-14)
    assert norm_p([1, -2, 3], 1) == pytest.approx(6.0, rel=1e-14)
    assert norm_inf([1, -2, 3]) == 3.0
    assert norm_frobenius([[1, 2], [3, 4]]) == pytest.approx(np.sqrt(30), rel=1e-14)


@pytest.mark.parametrize("p", [1, 1.5, 2, 3, 7.0])
def test_norm_p_vs_numpy(p):
    x = np.random.default_rng(SEED).normal(size=9)
    assert norm_p(x, p) == pytest.approx(np.linalg.norm(x, p), rel=1e-12)


def test_norm_vs_numpy_misc():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=20)
    A = rng.normal(size=(4, 6))
    assert norm_2(x) == pytest.approx(np.linalg.norm(x), rel=1e-12)
    assert norm_inf(x) == pytest.approx(np.linalg.norm(x, np.inf), rel=1e-12)
    assert norm_p(x, np.inf) == norm_inf(x)
    assert norm_frobenius(A) == pytest.approx(np.linalg.norm(A, "fro"), rel=1e-12)


def test_norm_properties():
    rng = np.random.default_rng(SEED)
    x, y = rng.normal(size=6), rng.normal(size=6)
    for f in (norm_2, norm_inf, lambda v: norm_p(v, 3)):
        assert f(-2.5 * x) == pytest.approx(2.5 * f(x), rel=1e-12)       # thuần nhất
        assert f(x + y) <= f(x) + f(y) + 1e-12                           # tam giác
    assert norm_inf(x) <= norm_2(x) + 1e-15 <= norm_p(x, 1) + 1e-12      # thứ tự chuẩn


def test_norm_edge_cases():
    assert norm_2([]) == 0.0
    assert norm_2([0.0, 0.0]) == 0.0
    assert norm_2([1e200, 1e200]) == pytest.approx(np.sqrt(2) * 1e200, rel=1e-12)   # không tràn
    assert norm_2([3 + 4j]) == pytest.approx(5.0, rel=1e-14)
    assert np.isfinite(norm_2([1e-200, 1e-200])) and norm_2([1e-200, 1e-200]) > 0   # không underflow


def test_norm_raises():
    with pytest.raises(ValueError):
        norm_2([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        norm_p([1, 2], 0.5)
    with pytest.raises(ValueError):
        norm_p([1, 2], float("nan"))
    with pytest.raises(ValueError):
        norm_frobenius([1, 2, 3])


@pytest.mark.parametrize("p", [1, 1.5, 2, 4, np.inf])
def test_unit_ball_points_have_unit_norm(p):
    pts = unit_ball_points(p, n=200)
    assert pts.shape == (200, 2)
    for pt in pts:
        assert norm_p(pt, p) == pytest.approx(1.0, rel=1e-12)


def test_unit_ball_hand_extremes():
    pts1 = unit_ball_points(1, n=720)      # hình thoi: |x| + |y| = 1, đỉnh (±1, 0)
    assert np.max(np.abs(pts1[:, 0])) == pytest.approx(1.0, abs=1e-12)
    pts_inf = unit_ball_points(np.inf, n=720)   # hình vuông: góc (±1, ±1)
    assert np.max(np.abs(pts_inf)) == pytest.approx(1.0, abs=1e-12)
    assert np.any(np.isclose(np.abs(pts_inf[:, 0]), 1) & np.isclose(np.abs(pts_inf[:, 1]), 1))


# ---------- Đổi cơ sở ----------

def test_change_of_basis_hand_r2():
    B = np.array([[1, 1], [0, 1]])          # cột: (1,0), (1,1)
    S = np.eye(2)
    P = change_of_basis_matrix(B, S)
    assert np.allclose(P, [[1, -1], [0, 1]], atol=1e-12)
    # u = (3,2) trong cơ sở chính tắc → trong B: 1*(1,0) + 2*(1,1)
    assert np.allclose(coordinates(B, [3, 2]), [1, 2], atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_change_of_basis_properties_and_solve(n):
    rng = np.random.default_rng(SEED)
    B = rng.normal(size=(n, n)) + n * np.eye(n)
    S = rng.normal(size=(n, n)) + n * np.eye(n)
    u = rng.normal(size=n)
    P_BS = change_of_basis_matrix(B, S)
    P_SB = change_of_basis_matrix(S, B)
    assert np.allclose(P_BS, np.linalg.solve(B, S), atol=1e-10)
    assert np.allclose(P_BS @ P_SB, np.eye(n), atol=1e-10)
    uB, uS = coordinates(B, u), coordinates(S, u)
    assert np.allclose(uB, P_BS @ uS, atol=1e-10)         # [u]_B = P(B→S) [u]_S
    assert np.allclose(B @ uB, u, atol=1e-10)


def test_change_of_basis_identity_cases():
    rng = np.random.default_rng(SEED)
    B = rng.normal(size=(3, 3)) + 3 * np.eye(3)
    assert np.allclose(change_of_basis_matrix(B, B), np.eye(3), atol=1e-12)
    assert np.allclose(change_of_basis_matrix(np.eye(3), B), B, atol=1e-12)


def test_change_of_basis_raises():
    with pytest.raises(ValueError):
        change_of_basis_matrix(np.array([[1.0, 2.0], [2.0, 4.0]]), np.eye(2))   # B suy biến
    with pytest.raises(ValueError):
        change_of_basis_matrix(np.eye(2), np.eye(3))
    with pytest.raises(ValueError):
        coordinates(np.eye(3), [1, 2])
