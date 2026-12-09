"""Test cho transpose, conj_transpose, add, matrix_power.

Mỗi test ứng với một dòng trong bảng đáp án đối chiếu (mục 3 của chapters/ch1_linear_algebra/bai/phep_toan_ma_tran.md).
"""
import ast
import inspect
import textwrap
import warnings

import numpy as np
import pytest

from chapters.ch1_linear_algebra.tests._static import forbidden_uses
from mlmath.ch1 import add, conj_transpose, matmul, matrix_power, transpose


# ---------- Đáp án 1–4: tính tay ----------
def test_transpose_hand():
    assert np.array_equal(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])


def test_conj_transpose_hand():
    assert np.array_equal(conj_transpose([[1 + 2j, 3], [4j, 5 - 1j]]), [[1 - 2j, -4j], [3, 5 + 1j]])


def test_add_hand():
    assert np.array_equal(add([[1, 2], [3, 4]], [[10, 20], [30, 40]]), [[11, 22], [33, 44]])


# ---------- Đáp án 13–15: ví dụ của slide (thêm sau GATE 1) ----------
def test_slide_vd1_transpose_and_conj_transpose():
    # Slide tr. 3, vd 1: đáp án in sẵn trong slide
    assert np.array_equal(transpose([[-1, 0], [3, -6], [4, 9]]), [[-1, 3, 4], [0, -6, 9]])
    B = [[-1 + 2j, 0], [3, 6 - 3j], [4 + 1j, 9 - 4j]]
    assert np.array_equal(conj_transpose(B), [[-1 - 2j, 3, 4 - 1j], [0, 6 + 3j, 9 + 4j]])


def test_slide_vd3_linear_combination():
    # Slide tr. 5, VD 3, tính tay: [[3, 0, −6], [6, 9, −3]] + [[−6, 8, −4], [10, −2, −10]]
    P = np.array([[1, 0, -2], [2, 3, -1]])
    Q = np.array([[3, -4, 2], [-5, 1, 5]])
    assert np.array_equal(add(3 * P, -2 * Q), [[-3, 8, -10], [16, 7, -13]])


def test_matrix_power_fibonacci():
    R = matrix_power([[1, 1], [1, 0]], 10)
    assert np.array_equal(R, [[89, 55], [55, 34]])     # F11, F10, F9
    assert R.dtype.kind == "i"                          # số nguyên giữ kiểu nguyên


# ---------- Đáp án 5: oracle thư viện (chỉ trong test) ----------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_transpose_conj_add_match_numpy(seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    B = rng.normal(size=(3, 5))
    assert np.array_equal(transpose(Z), Z.T)
    assert np.array_equal(conj_transpose(Z), Z.conj().T)
    assert np.array_equal(add(Z, B), Z + B)


@pytest.mark.parametrize("k", range(8))
def test_matrix_power_matches_numpy(k):
    A = np.random.default_rng(10 + k).normal(size=(4, 4))
    assert np.allclose(matrix_power(A, k), np.linalg.matrix_power(A, k), rtol=1e-10, atol=1e-10)


# ---------- Đáp án 6: tính chất ----------
def test_transpose_properties():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    Z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    assert np.array_equal(transpose(transpose(A)), A)
    assert np.allclose(transpose(matmul(A, B)), matmul(transpose(B), transpose(A)), atol=1e-12)
    assert np.array_equal(conj_transpose(conj_transpose(Z)), Z)
    C = rng.normal(size=(3, 4))
    assert np.array_equal(add(A, C), add(C, A))


def test_power_exponent_rule():
    A = np.random.default_rng(4).normal(size=(3, 3))
    assert np.allclose(matrix_power(A, 5), matmul(matrix_power(A, 2), matrix_power(A, 3)), rtol=1e-10, atol=1e-10)


# ---------- Đáp án 7–9: trường hợp biên ----------
def test_power_zero_and_one():
    A = np.array([[2, 1], [0, 3]])
    assert np.array_equal(matrix_power(A, 0), np.eye(2))
    assert np.array_equal(matrix_power(A, 1), A)
    assert np.array_equal(matrix_power(A, np.int64(3)), [[8, 19], [0, 27]])   # nhận np.integer


def test_transpose_empty():
    assert transpose(np.zeros((0, 3))).shape == (3, 0)


def test_power_large_int_exact_without_overflow():
    # Không bình phương thừa ở bước cuối: P không được vượt 2^63 dù kết quả 2^62 còn nằm trong int64.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert matrix_power([[2]], 40)[0, 0] == 2 ** 40
        assert matrix_power([[2]], 62)[0, 0] == 2 ** 62


# ---------- Đáp án 10–11: lỗi ----------
@pytest.mark.parametrize("sa, sb", [((2, 3), (3, 2)), ((2, 3), (1, 3))])
def test_add_rejects_shape_mismatch_and_broadcasting(sa, sb):
    with pytest.raises(ValueError):
        add(np.ones(sa), np.ones(sb))


@pytest.mark.parametrize("k", [-1, 2.5, True])
def test_matrix_power_rejects_bad_k(k):
    with pytest.raises(ValueError):
        matrix_power(np.eye(2), k)


def test_shape_errors():
    with pytest.raises(ValueError):
        matrix_power(np.ones((2, 3)), 2)
    with pytest.raises(ValueError):
        transpose([1, 2, 3])
    with pytest.raises(ValueError):
        conj_transpose(np.ones((2, 2, 2)))


# ---------- Đáp án 12: không sửa input ----------
def test_inputs_not_modified():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0, 6.0], [7.0, 8.0]])
    A0, B0 = A.copy(), B.copy()
    transpose(A)
    conj_transpose(A)
    add(A, B)
    matrix_power(A, 3)
    assert np.array_equal(A, A0) and np.array_equal(B, B0)
    assert not np.shares_memory(transpose(A), A)


# ---------- Kiểm tra tĩnh (quy tắc [Pilot-01]) ----------
def test_no_forbidden_operations_in_source():
    funcs = (transpose, conj_transpose, add, matrix_power)
    assert forbidden_uses(*funcs) == []
    for f in funcs:   # thêm: không dùng .T, .H, .transpose(), np.transpose
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        bad = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in {"T", "H", "transpose"}]
        assert bad == [], f"{f.__name__} dùng {bad}"


# ---------- Bản thân bộ kiểm tra tĩnh vẫn bắt được vi phạm sau khi cho phép gọi hàm tự cài ----------
def _uses_np_matmul(A, B):
    return np.matmul(A, B)


def _uses_dot_method(A, B):
    return A.dot(B)


def _uses_operator(A, B):
    return A @ B


def _uses_linalg(A):
    return np.linalg.inv(A)


def _uses_own_matmul(A, B):
    return matmul(A, B)


def test_static_checker_still_catches_violations():
    assert forbidden_uses(_uses_np_matmul) and forbidden_uses(_uses_dot_method)
    assert forbidden_uses(_uses_operator) and forbidden_uses(_uses_linalg)
    assert forbidden_uses(_uses_own_matmul) == []       # gọi matmul tự cài của nhóm thì được phép
