"""Test Ch2 – Gram–Schmidt, ánh xạ tuyến tính (Ker, Im, đổi cơ sở).

Oracle: tính tay, np.linalg.qr, scipy.linalg.null_space (chỉ trong test), tính chất QᵀQ = I, rank–nullity.
"""
import numpy as np
import pytest

from mlmath.ch2 import (
    gram_schmidt, image_basis, is_linear_map, kernel_basis, linear_map_matrix, similar_matrix,
)

SEED = 0


def same_subspace(M1, M2, atol=1e-8):
    """Hai ma trận (cột sinh) có cùng không gian cột? So ma trận chiếu (oracle dùng np.linalg.qr)."""
    def proj(M):
        if M.shape[1] == 0:
            return np.zeros((M.shape[0], M.shape[0]))
        Q, _ = np.linalg.qr(M)
        return Q @ Q.T
    return M1.shape[0] == M2.shape[0] and np.allclose(proj(M1), proj(M2), atol=atol)


# ---------- Gram–Schmidt ----------

def test_gs_lecture_example_by_hand():
    # cột: (1,1,1), (1,1,0), (0,1,1)
    V = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=float)
    Q = gram_schmidt(V)
    s3, s6, s2 = np.sqrt(3), np.sqrt(6), np.sqrt(2)
    q1 = np.array([1, 1, 1]) / s3
    q2 = np.array([1, 1, -2]) / s6          # (1,1,0) - (2/3)(1,1,1) = (1/3,1/3,-2/3)
    q3 = np.array([-1, 1, 0]) / s2          # (0,1,1) trừ hai hình chiếu = (-1/2, 1/2, 0)
    assert np.allclose(Q, np.column_stack([q1, q2, q3]), atol=1e-12)


@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("n,k", [(3, 3), (5, 2), (6, 6), (4, 1)])
def test_gs_orthonormal_and_same_span(n, k, modified):
    rng = np.random.default_rng(SEED)
    V = rng.normal(size=(n, k))
    Q = gram_schmidt(V, modified=modified)
    assert Q.shape == (n, k)
    assert np.allclose(Q.T @ Q, np.eye(k), atol=1e-12)
    for j in range(1, k + 1):                                  # span các j cột đầu không đổi
        assert same_subspace(Q[:, :j], V[:, :j])


def test_gs_vs_numpy_qr_up_to_sign():
    rng = np.random.default_rng(SEED)
    V = rng.normal(size=(6, 4))
    Q = gram_schmidt(V)
    Qn, Rn = np.linalg.qr(V)
    assert np.allclose(np.abs(Q), np.abs(Qn), atol=1e-10)
    R = Q.T @ V                                                # V = QR, R tam giác trên, đường chéo > 0
    assert np.allclose(np.tril(R, -1), 0, atol=1e-10) and np.all(np.diag(R) > 0)
    assert np.allclose(Q @ R, V, atol=1e-10)


def test_gs_complex():
    rng = np.random.default_rng(SEED)
    V = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    Q = gram_schmidt(V)
    assert np.allclose(Q.conj().T @ Q, np.eye(3), atol=1e-12)


def test_gs_already_orthogonal_and_single():
    Q = gram_schmidt(np.array([[2.0, 0.0], [0.0, 3.0]]))
    assert np.allclose(Q, np.eye(2), atol=1e-14)
    assert np.allclose(gram_schmidt(np.array([[3.0], [4.0]])), [[0.6], [0.8]], atol=1e-14)


def test_gs_dependent_or_bad_shape_raises():
    with pytest.raises(ValueError):
        gram_schmidt(np.array([[1.0, 2.0], [2.0, 4.0]]))      # cột 2 = 2 * cột 1
    with pytest.raises(ValueError):
        gram_schmidt(np.ones((2, 3)))                          # k > n
    with pytest.raises(ValueError):
        gram_schmidt(np.ones(3))


def test_gs_classical_loses_orthogonality_more_than_modified():
    """Ma trận Hilbert 8x8: CGS mất trực giao nhiều hơn MGS (câu phản biện 1 trong analysis.md)."""
    n = 8
    H = 1.0 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1.0)
    err = lambda Q: np.max(np.abs(Q.T @ Q - np.eye(n)))
    e_cgs = err(gram_schmidt(H, modified=False))
    e_mgs = err(gram_schmidt(H, modified=True))
    assert e_mgs < e_cgs
    assert e_cgs > 1e-10          # CGS mất trực giao rõ rệt (thực tế ~1e-4 trở lên)


def test_gs_not_mutating_input():
    V = np.array([[1.0, 1.0], [0.0, 1.0]])
    V0 = V.copy()
    gram_schmidt(V)
    assert np.array_equal(V, V0)


# ---------- Ker / Im / ma trận ánh xạ ----------

def f_lecture(v):
    x, y, z = v
    return np.array([2 * x, x + y, x - y, x + z], dtype=float)


def test_linear_map_matrix_lecture_by_hand():
    A = linear_map_matrix(f_lecture, 3)
    expected = np.array([[2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 1]], dtype=float)
    assert np.array_equal(A, expected)
    assert is_linear_map(f_lecture, 3)
    assert kernel_basis(A).shape == (3, 0)          # Ker f = {0}
    assert image_basis(A).shape == (4, 3)           # dim Im f = 3


def test_is_linear_map_rejects_affine_and_nonlinear():
    assert not is_linear_map(lambda v: np.array([v[0] + 1.0, v[1]]), 2)        # có hằng số
    assert not is_linear_map(lambda v: np.array([v[0] ** 2, v[1]]), 2)


@pytest.mark.parametrize("m,n,r", [(3, 5, 2), (5, 3, 3), (4, 4, 1), (4, 4, 4), (2, 6, 2)])
def test_kernel_image_vs_scipy_and_rank_nullity(m, n, r):
    scipy_linalg = pytest.importorskip("scipy.linalg")
    rng = np.random.default_rng(SEED)
    A = rng.normal(size=(m, r)) @ rng.normal(size=(r, n))
    K, Im = kernel_basis(A), image_basis(A)
    assert np.allclose(A @ K, 0, atol=1e-10)
    assert same_subspace(K, scipy_linalg.null_space(A))
    assert K.shape[1] + Im.shape[1] == n                           # dim Ker + dim Im = n
    assert np.linalg.matrix_rank(np.hstack([Im, A])) == Im.shape[1]  # Im sinh ra cột của A


def test_rank_nullity_50_random_matrices():
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        m, n = rng.integers(1, 7, size=2)
        r = rng.integers(0, min(m, n) + 1)
        A = rng.normal(size=(m, r)) @ rng.normal(size=(r, n)) if r else np.zeros((m, n))
        K = kernel_basis(A)
        assert K.shape[1] + image_basis(A).shape[1] == n
        assert np.allclose(A @ K, 0, atol=1e-10)


def test_kernel_zero_matrix_and_full_row_rank():
    K0 = kernel_basis(np.zeros((2, 3)))                              # A = 0 → Ker = ℝ³
    assert K0.shape == (3, 3) and same_subspace(K0, np.eye(3))
    assert image_basis(np.zeros((2, 3))).shape == (2, 0)
    A = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])                # hạng hàng đầy đủ
    K = kernel_basis(A)
    assert K.shape == (3, 1) and np.allclose(A @ K, 0, atol=1e-12)


def test_similar_matrix_hand_and_trace():
    A = np.array([[2.0, 0.0], [0.0, 3.0]])
    P = np.array([[1.0, 1.0], [0.0, 1.0]])                          # cơ sở mới: (1,0), (1,1)
    assert np.allclose(similar_matrix(A, P), [[2, -1], [0, 3]], atol=1e-12)  # P⁻¹AP tính tay: A·(1,1) = (2,3) = -1·(1,0) + 3·(1,1)
    rng = np.random.default_rng(SEED)
    M = rng.normal(size=(4, 4))
    Q = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    assert np.trace(similar_matrix(M, Q)) == pytest.approx(np.trace(M), abs=1e-10)
    assert np.allclose(similar_matrix(M, np.eye(4)), M, atol=1e-12)


def test_maps_raise():
    with pytest.raises(ValueError):
        kernel_basis(np.ones(3))
    with pytest.raises(ValueError):
        similar_matrix(np.eye(2), np.array([[1.0, 2.0], [2.0, 4.0]]))      # P suy biến
    with pytest.raises(ValueError):
        similar_matrix(np.eye(2), np.eye(3))
    with pytest.raises(ValueError):
        linear_map_matrix(lambda v: np.ones((2, 2)), 3)                    # f phải trả vector 1 chiều
