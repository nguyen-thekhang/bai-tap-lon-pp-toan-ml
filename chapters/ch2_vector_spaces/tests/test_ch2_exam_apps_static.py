"""Test Ch2 – đề mẫu bài giảng, bài tự đặt (PCA), kiểm tra tĩnh cấm hàm bị cấm (rủi ro R8)."""
import ast
import inspect

import numpy as np
import pytest

from mlmath import ch2
from mlmath.ch2 import (
    change_of_basis_matrix, coordinates, gram_schmidt, kernel_basis, image_basis, linear_map_matrix,
    orthogonal_diagonalize, pca, rank_of_vectors,
)

SEED = 0


# ---------- Đề mẫu: R⁴, cơ sở & tọa độ ----------

def test_exam_change_of_basis_r4():
    B = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 0]], dtype=float)   # cột là cơ sở
    S = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=float)
    assert rank_of_vectors(B) == 4 and rank_of_vectors(S) == 4
    u = np.array([1.0, 2.0, 3.0, 4.0])
    uB, uS = coordinates(B, u), coordinates(S, u)
    P = change_of_basis_matrix(B, S)
    assert np.allclose(uB, P @ uS, atol=1e-10)
    assert np.allclose(B @ uB, u, atol=1e-10) and np.allclose(S @ uS, u, atol=1e-10)
    assert np.allclose(uB, np.linalg.solve(B, u), atol=1e-10)


# ---------- Bài tự đặt 1 (cơ bản): P₂[x] ≅ ℝ³ ----------

def test_self_made_polynomials_p2():
    """Đạo hàm D: P₂[x] → P₂[x] trong cơ sở {1, x, x²}; Ker D = hằng số, Im D = P₁[x]."""
    # D(a + bx + cx²) = b + 2c·x   (cột = ảnh của 1, x, x²)
    D = linear_map_matrix(lambda v: np.array([v[1], 2 * v[2], 0.0]), 3)
    assert np.array_equal(D, [[0, 1, 0], [0, 0, 2], [0, 0, 0]])
    K, Im = kernel_basis(D), image_basis(D)
    assert K.shape == (3, 1) and np.allclose(np.abs(K[:, 0]) / np.max(np.abs(K[:, 0])), [1, 0, 0])
    assert Im.shape == (3, 2)
    assert np.allclose(Im[2], 0)                       # ảnh nằm trong span{1, x}


# ---------- Bài tự đặt 2 (ứng dụng ML): PCA ----------

def make_data(N=200, seed=SEED):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(N, 2)) * np.array([3.0, 1.0])
    mix = np.array([[1.0, 0.5, 0.2, 0.0], [0.0, 1.0, -0.3, 0.4]])
    return latent @ mix + 0.05 * rng.normal(size=(N, 4)) + np.array([5.0, -2.0, 1.0, 0.0])


def test_pca_vs_sklearn():
    sk = pytest.importorskip("sklearn.decomposition")
    X = make_data()
    res = pca(X, 2)
    ref = sk.PCA(n_components=2).fit(X)
    assert np.allclose(res["explained_variance"], ref.explained_variance_, rtol=1e-8)
    assert np.allclose(res["explained_ratio"], ref.explained_variance_ratio_, atol=1e-10)
    Pm = res["components"] @ res["components"].T                    # so ma trận chiếu (không phụ thuộc dấu)
    Pr = ref.components_.T @ ref.components_
    assert np.allclose(Pm, Pr, atol=1e-8)
    assert np.allclose(np.abs(res["scores"]), np.abs(ref.transform(X)), atol=1e-8)


def test_pca_properties():
    X = make_data()
    res = pca(X, 3)
    assert np.allclose(res["mean"], X.mean(axis=0), atol=1e-12)
    assert np.allclose(res["components"].T @ res["components"], np.eye(3), atol=1e-10)
    assert np.allclose(res["scores"].mean(axis=0), 0, atol=1e-10)   # điểm chiếu có trung bình 0
    ev = res["explained_variance"]
    assert np.all(np.diff(ev) <= 1e-12)                              # giảm dần
    C = np.cov(X, rowvar=False)                                      # oracle (test cho phép np.cov)
    assert np.sum(np.linalg.eigvalsh(C)) == pytest.approx(np.trace(C), rel=1e-10)
    assert np.var(res["scores"], axis=0, ddof=1) == pytest.approx(ev, rel=1e-8)
    full = pca(X, 4)
    assert np.sum(full["explained_ratio"]) == pytest.approx(1.0, abs=1e-12)


def test_pca_two_clusters_rank_one_data():
    t = np.linspace(-1, 1, 11)
    X = np.column_stack([t, 2 * t, -t])                              # nằm trên một đường thẳng
    res = pca(X, 1)
    assert res["explained_ratio"][0] == pytest.approx(1.0, abs=1e-12)
    d = np.array([1.0, 2.0, -1.0]) / np.sqrt(6)
    assert abs(float(res["components"][:, 0] @ d)) == pytest.approx(1.0, abs=1e-10)


def test_pca_raises():
    X = make_data(N=10)
    for bad_k in (0, 5):
        with pytest.raises(ValueError):
            pca(X, bad_k)
    with pytest.raises(ValueError):
        pca(X[:1], 1)                                                # N < 2
    with pytest.raises(ValueError):
        pca(X[:, 0], 1)


# ---------- Kiểm tra tĩnh toàn module ch2 ----------

FORBIDDEN_ATTRS = {
    "linalg", "dot", "matmul", "einsum", "tensordot", "inner", "vdot", "norm", "qr", "eig", "eigh",
    "eigvals", "eigvalsh", "cholesky", "svd", "inv", "det", "solve", "matrix_rank", "lstsq", "roots",
    "cov", "var", "std", "polyfit",
}
FORBIDDEN_MODULES = ("scipy", "sympy", "sklearn", "torch", "jax")


def test_no_forbidden_operations_in_ch2_source():
    tree = ast.parse(inspect.getsource(ch2))
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)), "ch2 dùng toán tử @"
        if isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_ATTRS, f"ch2 dùng thuộc tính/hàm bị cấm: .{node.attr}"
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith(FORBIDDEN_MODULES), f"import bị cấm: {a.name}"
        if isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith(FORBIDDEN_MODULES), f"import bị cấm: {node.module}"
