"""Test Ch2 – đa thức đặc trưng, trị riêng, chéo hóa trực giao, Sylvester, Cholesky.

Oracle: tính tay (ma trận B của đề mẫu), np.poly, np.linalg.eigvals/eigh/cholesky (chỉ trong test), tính chất
A·v = λ·v, Σλ = trace, Πλ = det, L·Lᴴ = A.
"""
import numpy as np
import pytest

from mlmath.ch2 import (
    char_poly, cholesky, eigenspace, eigenvalues, leading_principal_minors, matrix_power_diag,
    orthogonal_diagonalize, poly_roots, sylvester_positive_definite,
)

SEED = 0
B_LECTURE = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])


def random_symmetric(n, seed=SEED):
    M = np.random.default_rng(seed).normal(size=(n, n))
    return (M + M.T) / 2


def random_spd(n, seed=SEED):
    M = np.random.default_rng(seed).normal(size=(n, n))
    return M @ M.T + n * np.eye(n)


def same_subspace(M1, M2, atol=1e-6):
    def proj(M):
        Q, _ = np.linalg.qr(M)
        return Q @ Q.T
    return np.allclose(proj(M1), proj(M2), atol=atol)


# ---------- char_poly ----------

def test_char_poly_hand():
    # det(λI − B) = (λ−1)(λ−5)² = λ³ − 11λ² + 35λ − 25
    assert np.allclose(char_poly(B_LECTURE), [1, -11, 35, -25], atol=1e-10)
    assert np.allclose(char_poly([[1, 2], [3, 4]]), [1, -5, -2], atol=1e-12)    # λ² − tr·λ + det


@pytest.mark.parametrize("n", [1, 2, 3, 5, 6])
def test_char_poly_vs_numpy_poly(n):
    A = np.random.default_rng(SEED).normal(size=(n, n))
    assert np.allclose(char_poly(A), np.poly(A), atol=1e-9)


def test_char_poly_edge_cases():
    assert np.allclose(char_poly([[7.0]]), [1, -7])
    assert np.allclose(char_poly(np.zeros((3, 3))), [1, 0, 0, 0])
    with pytest.raises(ValueError):
        char_poly(np.ones((2, 3)))


# ---------- poly_roots / eigenvalues ----------

def test_poly_roots_simple_and_complex():
    r = poly_roots([1, -6, 11, -6])                          # (λ−1)(λ−2)(λ−3)
    assert np.allclose(np.sort(r.real), [1, 2, 3], atol=1e-9) and np.allclose(r.imag, 0, atol=1e-9)
    r2 = poly_roots([1, 0, 1])                               # λ² + 1
    assert np.allclose(sorted(r2.imag), [-1, 1], atol=1e-9) and np.allclose(r2.real, 0, atol=1e-9)


def test_poly_roots_multiple_root():
    r = poly_roots([1, -11, 35, -25])                        # nghiệm 1, 5, 5 (bội 2 → sai số ~1e-8)
    assert np.allclose(np.sort(r.real), [1, 5, 5], atol=1e-5)


def test_poly_roots_raises():
    with pytest.raises(ValueError):
        poly_roots([0, 1, 2])                                # hệ số đầu = 0
    with pytest.raises(ValueError):
        poly_roots([[1, 2], [3, 4]])


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_eigenvalues_vs_numpy_and_trace_det(n):
    A = np.random.default_rng(SEED).normal(size=(n, n))
    lam = eigenvalues(A)
    ref = np.linalg.eigvals(A)
    key = lambda z: (round(z.real, 6), round(z.imag, 6))
    assert np.allclose(sorted(lam, key=key), sorted(ref, key=key), atol=1e-7)
    assert np.sum(lam) == pytest.approx(np.trace(A), abs=1e-7)       # Σλ = vết
    assert np.prod(lam) == pytest.approx(np.linalg.det(A), abs=1e-6)  # Πλ = det


def test_eigenvalues_rotation_complex():
    lam = eigenvalues([[0.0, -1.0], [1.0, 0.0]])
    assert np.allclose(sorted(lam.imag), [-1, 1], atol=1e-9)


# ---------- eigenspace ----------

def test_eigenspace_lecture_hand():
    N1 = eigenspace(B_LECTURE, 1.0)
    N5 = eigenspace(B_LECTURE, 5.0)
    assert N1.shape == (3, 1) and N5.shape == (3, 2)
    assert same_subspace(N1, np.array([[1.0], [1.0], [0.0]]))
    assert same_subspace(N5, np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]))


def test_eigenspace_av_equals_lam_v_and_non_eigenvalue():
    A = np.array([[2.0, 1.0], [0.0, 3.0]])
    v = eigenspace(A, 3.0)
    assert np.allclose(A @ v, 3.0 * v, atol=1e-10)
    assert eigenspace(A, 7.0).shape == (2, 0)               # 7 không là trị riêng → {0}
    assert eigenspace(np.eye(3), 1.0).shape == (3, 3)       # I: trị riêng 1 bội 3


def test_eigenspace_jordan_block_geometric_lt_algebraic():
    J = np.array([[2.0, 1.0], [0.0, 2.0]])                  # bội đại số 2, bội hình học 1
    assert eigenspace(J, 2.0).shape == (2, 1)


# ---------- orthogonal_diagonalize ----------

def test_od_lecture_hand():
    w, P = orthogonal_diagonalize(B_LECTURE)
    assert np.allclose(w, [1, 5, 5], atol=1e-10)
    assert np.allclose(P.T @ P, np.eye(3), atol=1e-12)
    assert np.allclose(P.T @ B_LECTURE @ P, np.diag([1, 5, 5]), atol=1e-10)
    s = 1 / np.sqrt(2)
    assert np.allclose(P[:, 0], [s, s, 0], atol=1e-10)      # vector riêng của λ = 1 (dấu chuẩn hóa: thành phần đầu > 0)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_od_vs_eigh_and_properties(n):
    A = random_symmetric(n)
    w, P = orthogonal_diagonalize(A)
    wn, _ = np.linalg.eigh(A)
    assert np.allclose(w, wn, atol=1e-10)                              # tăng dần, khớp eigh
    assert np.allclose(P.T @ P, np.eye(n), atol=1e-10)
    assert np.allclose(P @ np.diag(w) @ P.T, A, atol=1e-10)
    for j in range(n):
        assert np.allclose(A @ P[:, j], w[j] * P[:, j], atol=1e-9)      # A·v = λ·v
    assert np.sum(w) == pytest.approx(np.trace(A), abs=1e-10)
    assert np.prod(w) == pytest.approx(np.linalg.det(A), rel=1e-8, abs=1e-10)


def test_od_edge_cases():
    w, P = orthogonal_diagonalize(np.diag([3.0, 1.0, 2.0]))             # đã chéo → chỉ sắp xếp
    assert np.allclose(w, [1, 2, 3]) and np.allclose(P.T @ P, np.eye(3))
    w1, P1 = orthogonal_diagonalize([[4.0]])
    assert w1.tolist() == [4.0] and np.allclose(P1, [[1.0]])
    w3, P3 = orthogonal_diagonalize(np.eye(3))                          # trị riêng bội 3
    assert np.allclose(w3, 1) and np.allclose(P3.T @ P3, np.eye(3))
    wr, Pr = orthogonal_diagonalize(np.ones((3, 3)))                    # hạng 1: trị riêng 0, 0, 3
    assert np.allclose(wr, [0, 0, 3], atol=1e-10)


def test_od_raises_and_no_mutation():
    with pytest.raises(ValueError):
        orthogonal_diagonalize([[1.0, 2.0], [0.0, 1.0]])                # không đối xứng
    with pytest.raises(ValueError):
        orthogonal_diagonalize(np.ones((2, 3)))
    A = random_symmetric(4)
    A0 = A.copy()
    orthogonal_diagonalize(A)
    assert np.array_equal(A, A0)


def test_matrix_power_diag():
    A = random_symmetric(3) + 4 * np.eye(3)
    assert np.allclose(matrix_power_diag(A, 5), np.linalg.matrix_power(A, 5), atol=1e-8)
    assert np.allclose(matrix_power_diag(A, 0), np.eye(3), atol=1e-10)
    assert np.allclose(matrix_power_diag(A, -2), np.linalg.matrix_power(np.linalg.inv(A), 2), atol=1e-8)
    assert np.allclose(matrix_power_diag(B_LECTURE, 2), B_LECTURE @ B_LECTURE, atol=1e-10)
    with pytest.raises(ValueError):
        matrix_power_diag(np.ones((2, 2)), -1)                           # suy biến
    with pytest.raises(ValueError):
        matrix_power_diag(A, 1.5)


# ---------- Sylvester ----------

def test_sylvester_hand():
    assert np.allclose(leading_principal_minors([[2, -1], [-1, 2]]), [2, 3], atol=1e-12)
    assert sylvester_positive_definite([[2, -1], [-1, 2]])
    assert not sylvester_positive_definite([[1, 2], [2, 1]])            # det = −3
    assert not sylvester_positive_definite([[1, 1], [1, 1]])            # bán xác định dương: det = 0
    assert sylvester_positive_definite([[5.0]]) and not sylvester_positive_definite([[-5.0]])
    assert not sylvester_positive_definite([[0.0]])


def test_sylvester_minor1_positive_minor2_negative():
    A = np.array([[1.0, 3.0, 0.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    m = leading_principal_minors(A)
    assert m[0] > 0 and m[1] < 0
    assert not sylvester_positive_definite(A)


def test_sylvester_3x3_hand():
    A = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]]                           # minor 2, 3, 4
    assert np.allclose(leading_principal_minors(A), [2, 3, 4], atol=1e-12)
    assert sylvester_positive_definite(A)


def test_sylvester_agrees_with_eigvalsh_100_random():
    rng = np.random.default_rng(SEED)
    for _ in range(100):
        n = int(rng.integers(1, 6))
        M = rng.normal(size=(n, n))
        A = (M + M.T) / 2 + rng.uniform(-1, 3) * np.eye(n)
        expected = bool(np.all(np.linalg.eigvalsh(A) > 1e-8))
        assert sylvester_positive_definite(A) == expected


def test_sylvester_raises():
    with pytest.raises(ValueError):
        sylvester_positive_definite([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        leading_principal_minors(np.ones((2, 3)))


# ---------- Cholesky ----------

def test_cholesky_hand():
    L = cholesky([[2.0, -1.0], [-1.0, 2.0]])
    assert np.allclose(L, [[np.sqrt(2), 0], [-1 / np.sqrt(2), np.sqrt(1.5)]], atol=1e-12)
    assert np.allclose(cholesky([[4.0, 2.0], [2.0, 5.0]]), [[2, 0], [1, 2]], atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 6, 10])
def test_cholesky_vs_numpy(n):
    A = random_spd(n)
    L = cholesky(A)
    assert np.allclose(L, np.linalg.cholesky(A), atol=1e-10)
    assert np.allclose(L @ L.T, A, atol=1e-12)
    assert np.allclose(np.triu(L, 1), 0) and np.all(np.diag(L) > 0)


def test_cholesky_complex_hermitian():
    rng = np.random.default_rng(SEED)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    A = M @ M.conj().T + 4 * np.eye(4)
    L = cholesky(A)
    assert np.allclose(L @ L.conj().T, A, atol=1e-10)
    assert np.allclose(L, np.linalg.cholesky(A), atol=1e-10)


def test_cholesky_hilbert_5():
    n = 5
    H = 1.0 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1.0)
    L = cholesky(H)
    assert np.allclose(L @ L.T, H, atol=1e-12)


def test_cholesky_raises():
    with pytest.raises(ValueError):
        cholesky([[1.0, 2.0], [2.0, 1.0]])                              # không xác định dương
    with pytest.raises(ValueError):
        cholesky([[1.0, 1.0], [1.0, 1.0]])                              # bán xác định dương
    with pytest.raises(ValueError):
        cholesky([[1.0, 2.0], [0.0, 1.0]])                              # không đối xứng
    with pytest.raises(ValueError):
        cholesky(np.ones((2, 3)))
    with pytest.raises(ValueError):
        cholesky([[-4.0]])


def test_sylvester_iff_cholesky_runs():
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        n = int(rng.integers(1, 5))
        M = rng.normal(size=(n, n))
        A = (M + M.T) / 2 + rng.uniform(-0.5, 3) * np.eye(n)
        try:
            cholesky(A)
            ok = True
        except ValueError:
            ok = False
        assert ok == sylvester_positive_definite(A)
