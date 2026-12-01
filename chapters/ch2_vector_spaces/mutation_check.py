"""Kiểm tra sức mạnh bộ test Chương 2 bằng lỗi giả (mutation testing thủ công), theo mẫu flow/pilot_mutation_check.py.

Mỗi "mutant" là một phiên bản SAI của mlmath/ch2.py. Bộ test tốt phải FAIL với mọi mutant.
Script luôn khôi phục ch2.py nguyên trạng (kể cả khi bị ngắt).

Chạy từ thư mục gốc repo:
    python chapters/ch2_vector_spaces/mutation_check.py
"""
import os
import pathlib
import shlex
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")

SRC = pathlib.Path("mlmath/ch2.py")
TESTS = "chapters/ch2_vector_spaces/tests"
_env = os.environ.get("CH2_TEST_CMD")
CMD = (shlex.split(_env) if _env else [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]) + [TESTS]

MUTANTS = {
    "M01 hạng: bỏ ngưỡng tol": ("if abs(R[p, c]) <= thr:\n            R[r:, c]", "if abs(R[p, c]) <= 0.0:\n            R[r:, c]"),
    "M02 extract_basis lấy cột của R thay vì cột gốc": ("return _work(V)[:, idx], idx", "return _rref(V, tol)[0][:, idx], idx"),
    "M03 norm_p bỏ chia m (tràn số)": ("return m * float(np.sum((a / m) ** p)) ** (1.0 / p)", "return float(np.sum(a ** p)) ** (1.0 / p)"),
    "M04 norm_p chấp nhận p < 1": ("if p != p or p < 1:", "if p != p:"),
    "M05 norm_frobenius dùng p = 1": ("return norm_p(A.reshape(-1), 2)", "return norm_p(A.reshape(-1), 1)"),
    "M06 unit_ball không chuẩn hóa": ("pts[i] = d / norm_p(d, p)", "pts[i] = d"),
    "M07 P(B→S) nhầm chiều (S⁻¹B)": ("return _solve(B, S)", "return _solve(S, B)"),
    "M08 coordinates dùng Bᵀ": ("return _solve(B, u.reshape(-1, 1))[:, 0]", "return _solve(B.T, u.reshape(-1, 1))[:, 0]"),
    "M09 Gram–Schmidt bỏ chuẩn hóa": ("Q[:, j] = v / nv", "Q[:, j] = v"),
    "M10 Gram–Schmidt 'cổ điển' thực ra là modified": ("v if modified else W[:, j]", "v"),
    "M11 Gram–Schmidt quên liên hợp phức": ("return np.sum(np.conj(a) * b)", "return np.sum(a * b)"),
    "M12 Gram–Schmidt không báo cột phụ thuộc": ("if nv <= thr:", "if False:"),
    "M13 kernel sai dấu": ("K[pc, t] = -R[i, j]", "K[pc, t] = R[i, j]"),
    "M14 image_basis lấy cột của R": ("return extract_basis(A, tol)[0]", "return _rref(A, tol)[0][:, extract_basis(A, tol)[1]]"),
    "M15 linear_map_matrix nhầm hàng/cột": ("np.column_stack(cols)", "np.vstack(cols)"),
    "M16 is_linear_map luôn True": ("if lhs.shape != rhs.shape or not np.allclose(lhs, rhs, atol=atol, rtol=1e-9):", "if False:"),
    "M17 similar_matrix = P·A·P⁻¹": ("return matmul(P_inv, matmul(A, P))", "return matmul(P, matmul(A, P_inv))"),
    "M18 char_poly sai dấu": ("c[k] = -np.sum(np.diag(matmul(A, M))) / k", "c[k] = np.sum(np.diag(matmul(A, M))) / k"),
    "M19 char_poly quên chia k": ("c[k] = -np.sum(np.diag(matmul(A, M))) / k", "c[k] = -np.sum(np.diag(matmul(A, M)))"),
    "M20 Jacobi sai dấu θ": ("theta = (W[q, q] - W[p, p]) / (2.0 * apq)", "theta = (W[p, p] - W[q, q]) / (2.0 * apq)"),
    "M21 Jacobi không sắp xếp trị riêng": ("order = np.argsort(w)", "order = np.arange(n)"),
    "M22 Jacobi không cập nhật V": ("for M, axis in ((W, 1), (W, 0), (V, 1)):", "for M, axis in ((W, 1), (W, 0)):"),
    "M23 lũy thừa sai bậc": ("w.astype(float) ** int(k)", "w.astype(float) ** (int(k) + 1)"),
    "M24 Cholesky quên liên hợp phức": ("np.sum(L[i, :j] * np.conj(L[j, :j]))", "np.sum(L[i, :j] * L[j, :j])"),
    "M25 Cholesky không kiểm tra xác định dương": ("if s <= thr:", "if False:"),
    "M26 Sylvester chỉ xét định thức cuối": ("return bool(all(m > tol * s ** (k + 1) for k, m in enumerate(minors)))", "return bool(minors[-1] > tol * s ** len(minors))"),
    "M27 Sylvester bỏ kiểm tra đối xứng": ("    _check_hermitian(W)\n    s = _scale(W)", "    s = _scale(W)"),
    "M28 PCA chia N thay vì N−1": ("C = matmul(Xc.T, Xc) / (N - 1)", "C = matmul(Xc.T, Xc) / N"),
    "M29 PCA không trừ trung bình": ("Xc = X - mean", "Xc = X"),
    "M30 PCA lấy trị riêng nhỏ nhất": ("idx = np.argsort(-w)[:k]", "idx = np.argsort(w)[:k]"),
    "M31 sửa input tại chỗ (bỏ copy)": ("return np.array(X, dtype=complex if np.iscomplexobj(X) else float, copy=True)", "return np.asarray(X, dtype=complex if np.iscomplexobj(X) else float)"),
    "M32 lén dùng np.linalg.norm": ("    return norm_p(x, 2)\n", "    return float(np.linalg.norm(x))\n"),
}


def main() -> int:
    orig = SRC.read_bytes()
    text = orig.decode("utf-8")
    survived = 0
    try:
        for name, (old, new) in MUTANTS.items():
            if old not in text:
                print(f"BỎ QUA   | {name} | không tìm thấy đoạn mã gốc (mã đã đổi?)")
                continue
            SRC.write_bytes(text.replace(old, new, 1).encode("utf-8"))
            r = subprocess.run(CMD, capture_output=True, text=True, encoding="utf-8")
            n_failed = r.stdout.count("FAILED ") + r.stdout.count("FAIL ")
            caught = r.returncode != 0
            survived += not caught
            print(f"{'BẮT ĐƯỢC' if caught else 'LỌT !!! '} | {name} | {n_failed} test fail")
    finally:
        SRC.write_bytes(orig)
    print(f"\nMutant sống sót: {survived}/{len(MUTANTS)}")
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
