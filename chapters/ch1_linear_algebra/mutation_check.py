"""Thử phá code Ch1 (inverse_gj, det_triangular, rank): mỗi lỗi giả phải làm ít nhất 1 test đỏ.

Chạy từ thư mục gốc repo:  python chapters/ch1_linear_algebra/mutation_check.py
Script sửa tạm mlmath/ch1.py rồi khôi phục bằng read_bytes/write_bytes (giữ nguyên kiểu xuống dòng, xem flow/pilot.md E2).
"""
import pathlib
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
SRC = pathlib.Path("mlmath/ch1.py")
ORIG = SRC.read_bytes()
TESTS = ["chapters/ch1_linear_algebra/tests/test_inverse_gj.py",
         "chapters/ch1_linear_algebra/tests/test_det_triangular.py",
         "chapters/ch1_linear_algebra/tests/test_rank.py"]

MUTANTS = [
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
]

survivors = 0
try:
    for name, old, new in MUTANTS:
        text = ORIG.decode("utf-8")
        assert text.count(old) == 1, f"không tìm thấy đúng 1 chỗ cho {name}"
        SRC.write_bytes(text.replace(old, new).encode("utf-8"))
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *TESTS],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        n_fail = sum(1 for line in out.splitlines() if line.startswith("FAILED "))
        caught = n_fail > 0
        survivors += not caught
        print(f"{'BẮT ĐƯỢC' if caught else 'SỐNG SÓT'} | {name} | {n_fail} test fail")
finally:
    SRC.write_bytes(ORIG)
print(f"\nMutant sống sót: {survivors}/{len(MUTANTS)}")
