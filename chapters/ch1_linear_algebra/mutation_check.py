"""Thử phá code Ch1 (toàn bộ hàm trừ matmul đã kiểm ở pilot): mỗi lỗi giả phải làm ít nhất 1 test đỏ.

Chạy từ thư mục gốc repo:  python chapters/ch1_linear_algebra/mutation_check.py
Script sửa tạm mlmath/ch1.py rồi khôi phục bằng read_bytes/write_bytes (giữ nguyên kiểu xuống dòng, xem flow/pilot.md E2).
Văn bản được chuẩn hóa về LF trước khi tìm đoạn cần sửa, để chạy đúng cả khi máy checkout ra CRLF.
"""
import pathlib
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
SRC = pathlib.Path("mlmath/ch1.py")
ORIG = SRC.read_bytes()
TESTS = ["chapters/ch1_linear_algebra/tests"]

MUTANTS = [
    # ---- inverse_gj, det_triangular, rank (lần chạy đầu, [Ch1-04]) ----
    ("M1 inverse: bỏ đổi hàng", "            M[[k, p]] = M[[p, k]]                        # đổi hàng k ↔ p",
     "            pass"),
    ("M2 inverse: chỉ khử phía dưới (Gauss thường)", "            if i != k:\n                M[i] = M[i] - M[i, k] * M[k]",
     "            if i > k:\n                M[i] = M[i] - M[i, k] * M[k]"),
    ("M3 inverse: không phát hiện suy biến", "        if abs(M[p, k]) <= thr:\n            raise ValueError",
     "        if abs(M[p, k]) < 0:\n            raise ValueError"),
    ("M4 det: quên đổi dấu khi đổi hàng", "            sign = -sign                                 # đổi hàng: det đổi dấu",
     "            pass"),
    ("M5 det: suy biến trả 1 thay vì 0", "            return U.dtype.type(0)                       # không còn pivot: A suy biến, det = 0",
     "            return U.dtype.type(1)"),
    ("M6 rank: cột không có pivot vẫn tăng r", "            continue                                     # cột c không có pivot: sang cột kế, giữ hàng r",
     "            r += 1\n            continue"),
    ("M7 rank: tìm pivot từ hàng c thay vì hàng r", "        p = _pivot_row(R, c, r)", "        p = _pivot_row(R, c, min(c, m - 1))"),
    ("M8 chung: ngưỡng tuyệt đối thay vì tương đối", "    return tol * float(np.max(np.abs(A))) if A.size else 0.0",
     "    return tol"),
    ("M9 chung: không sao chép input", "    return np.array(A, dtype=np.result_type(A.dtype, np.float64), copy=True)",
     "    return np.asarray(A, dtype=np.result_type(A.dtype, np.float64))"),
    ("M10 inverse: lén dùng np.linalg.inv", "    A = _as_square(A, \"A\")\n    n = A.shape[0]\n    thr = _threshold(A, tol)\n    W = _working_copy(A)",
     "    A = _as_square(A, \"A\")\n    return np.linalg.inv(A)\n    n = A.shape[0]\n    thr = _threshold(A, tol)\n    W = _working_copy(A)"),
    # ---- 13 hàm còn lại ([Ch1-08]) ----
    ("M11 conj_transpose: quên liên hợp", "    return np.conj(transpose(A))", "    return transpose(A)"),
    ("M12 add: bỏ kiểm tra cùng shape", "    if A.shape != B.shape:\n        raise ValueError(f\"Không cộng được",
     "    if False:\n        raise ValueError(f\"Không cộng được"),
    ("M13 matrix_power: xét sai bit", "        if e % 2 == 1:", "        if e % 2 == 0:"),
    ("M14 matrix_power: bình phương thừa ở bước cuối", "        if e > 0:\n            P = matmul(P, P)",
     "        if True:\n            P = matmul(P, P)"),
    ("M15 is_upper: tính cả đường chéo", "        for j in range(i):                               # j < i",
     "        for j in range(i + 1):                           # j < i"),
    ("M16 is_hermitian: quên liên hợp", "            if abs(A[i, j] - np.conj(A[j, i])) > thr:",
     "            if abs(A[i, j] - A[j, i]) > thr:"),
    ("M17 is_row_echelon: cho phép pivot cùng cột", "        if seen_zero_row or lead <= prev:",
     "        if seen_zero_row or lead < prev:"),
    ("M18 is_row_echelon: bỏ điều kiện hàng 0 nằm giữa", "        if seen_zero_row or lead <= prev:",
     "        if lead <= prev:"),
    ("M19 det_laplace: quên dấu (−1)^j", "        sign = 1 if j % 2 == 0 else -1                   # (−1)^(0 + j)",
     "        sign = 1"),
    ("M20 det_laplace: bỏ nhầm hàng", "_det_laplace_rec(_minor(A, 0, j))", "_det_laplace_rec(_minor(A, 1, j))"),
    ("M21 inverse_adjugate: quên chuyển vị (dùng C thay Cᵀ)", "                adj[j, i] = sign * det_triangular(",
     "                adj[i, j] = sign * det_triangular("),
    ("M22 inverse_adjugate: bỏ kiểm tra khả nghịch", "    if rank(A, tol) < n:\n        raise ValueError(\"A không khả nghịch",
     "    if False:\n        raise ValueError(\"A không khả nghịch"),
    ("M23 classify_system: xét duy nhất trước vô nghiệm",
     "    if r < r_ab:\n        return \"vo_nghiem\"\n    return \"duy_nhat\" if r == n else \"vo_so_nghiem\"",
     "    if r == n:\n        return \"duy_nhat\"\n    if r < r_ab:\n        return \"vo_nghiem\"\n    return \"vo_so_nghiem\""),
    ("M24 classify_system: dùng rank(A) cho cả (A | b)", "    r, r_ab = rank(A, tol), rank(Ab, tol)",
     "    r, r_ab = rank(A, tol), rank(A, tol)"),
    ("M25 matrix_power: lén dùng np.matmul", "            R = matmul(R, P)", "            R = np.matmul(R, P)"),
]

survivors = 0
try:
    base = ORIG.decode("utf-8").replace("\r\n", "\n")
    for name, old, new in MUTANTS:
        assert base.count(old) == 1, f"không tìm thấy đúng 1 chỗ cho {name}"
        SRC.write_bytes(base.replace(old, new).encode("utf-8"))
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        n_fail = sum(1 for line in out.splitlines() if line.startswith("FAILED "))
        caught = n_fail > 0
        survivors += not caught
        print(f"{'BẮT ĐƯỢC' if caught else 'SỐNG SÓT'} | {name} | {n_fail} test fail")
finally:
    SRC.write_bytes(ORIG)
print(f"\nMutant sống sót: {survivors}/{len(MUTANTS)}")
