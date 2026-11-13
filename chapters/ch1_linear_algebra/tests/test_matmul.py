"""Test cho mlmath.ch1.matmul (pilot Phần A7).

Oracle: tính tay, np.matmul (chỉ dùng ở đây để đối chiếu), tính chất đại số, kiểm tra tĩnh mã nguồn.
"""
import ast
import inspect
import textwrap

import numpy as np
import pytest

from mlmath import ch1
from mlmath.ch1 import matmul

RNG_SEED = 0


# ---------- 1. Tính tay ----------

def test_hand_2x2():
    A = [[1, 2], [3, 4]]
    B = [[5, 6], [7, 8]]
    assert np.array_equal(matmul(A, B), np.array([[19, 22], [43, 50]]))


def test_hand_non_square():
    A = [[1, 0, 2], [-1, 3, 1]]          # 2x3
    B = [[3, 1], [2, 1], [1, 0]]         # 3x2
    assert np.array_equal(matmul(A, B), np.array([[5, 1], [4, 2]]))


# ---------- 2. Đối chiếu thư viện ----------

@pytest.mark.parametrize("m,n,p", [(1, 1, 1), (2, 3, 4), (5, 5, 5), (7, 2, 3), (1, 6, 1)])
def test_random_real_vs_numpy(m, n, p):
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(m, n))
    B = rng.normal(size=(n, p))
    assert np.allclose(matmul(A, B), np.matmul(A, B), atol=1e-12)


def test_random_complex_vs_numpy():
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    C = matmul(A, B)
    assert np.iscomplexobj(C)
    assert np.allclose(C, np.matmul(A, B), atol=1e-12)


# ---------- 3. Tính chất đại số ----------

def test_identity():
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(3, 4))
    assert np.allclose(matmul(A, np.eye(4)), A)
    assert np.allclose(matmul(np.eye(3), A), A)


def test_transpose_of_product():
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2))
    assert np.allclose(matmul(A, B).T, matmul(B.T, A.T), atol=1e-12)


def test_associative_and_distributive():
    rng = np.random.default_rng(RNG_SEED)
    A = rng.normal(size=(2, 3))
    B = rng.normal(size=(3, 4))
    C = rng.normal(size=(4, 2))
    D = rng.normal(size=(3, 4))
    assert np.allclose(matmul(matmul(A, B), C), matmul(A, matmul(B, C)), atol=1e-12)
    assert np.allclose(matmul(A, B + D), matmul(A, B) + matmul(A, D), atol=1e-12)


# ---------- 4. Trường hợp biên ----------

def test_inner_dimension_zero_gives_zero_matrix():
    A = np.empty((2, 0))
    B = np.empty((0, 3))
    C = matmul(A, B)
    assert C.shape == (2, 3)
    assert np.array_equal(C, np.zeros((2, 3)))


def test_large_ints_stay_exact():
    big = 10**15 + 1                      # vượt độ chính xác float64 (2^53 ≈ 9e15 khi nhân)
    A = np.array([[big, 1]], dtype=np.int64)
    B = np.array([[3], [1]], dtype=np.int64)
    C = matmul(A, B)
    assert C.dtype == np.int64
    assert C[0, 0] == 3 * big + 1


def test_inputs_not_mutated():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[0.5, -1.0], [2.0, 0.0]])
    A0, B0 = A.copy(), B.copy()
    matmul(A, B)
    assert np.array_equal(A, A0) and np.array_equal(B, B0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        matmul(np.ones((2, 3)), np.ones((2, 3)))


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((2, 2, 2)), 5.0])
def test_non_2d_raises(bad):
    with pytest.raises(ValueError):
        matmul(bad, np.ones((3, 3)))
    with pytest.raises(ValueError):
        matmul(np.ones((3, 3)), bad)


# ---------- 5. Kiểm tra tĩnh: không lén dùng hàm bị cấm (rủi ro R8) ----------

FORBIDDEN_CALLS = {"dot", "matmul", "einsum", "tensordot", "inner", "vdot"}


def test_no_forbidden_operations_in_source():
    tree = ast.parse(textwrap.dedent(inspect.getsource(ch1.matmul)))
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult)), \
            "matmul dùng toán tử @"
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            assert name not in FORBIDDEN_CALLS, f"matmul gọi hàm bị cấm: {name}"
