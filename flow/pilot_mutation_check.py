"""Kiểm tra sức mạnh bộ test của matmul bằng cách cố tình cài lỗi (mutation testing thủ công).

Mỗi "mutant" là một phiên bản SAI của mlmath/ch1.py. Bộ test tốt phải FAIL với mọi mutant.
Script luôn khôi phục ch1.py nguyên trạng (kể cả khi bị ngắt).

Chạy từ thư mục gốc repo:
    python flow/pilot_mutation_check.py
"""
import pathlib
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")

SRC = pathlib.Path("mlmath/ch1.py")

MUTANTS = {
    "M1 dùng a_ki thay a_ik (nhầm chỉ số)": (
        "s += A[i, k] * B[k, j]", "s += A[k % m, i % n] * B[k, j]"),
    "M2 bỏ sót số hạng cuối (range(n-1))": (
        "for k in range(n):", "for k in range(max(n - 1, 0)):"),
    "M3 ép kiểu float": (
        "dtype=np.result_type(A, B)", "dtype=float"),
    "M4 bỏ kiểm tra shape": (
        "if n != n_b:", "if False:"),
    "M5 lén dùng toán tử @": (
        "    C = np.zeros((m, p), dtype=np.result_type(A, B))",
        "    return A @ B\n    C = np.zeros((m, p), dtype=np.result_type(A, B))"),
    "M6 sửa input tại chỗ": (
        "    m, n = A.shape\n",
        "    m, n = A.shape\n    if A.size and A.dtype.kind == 'f': A[0, 0] += 1e-3\n"),
}


def main() -> int:
    orig = SRC.read_bytes()            # giữ nguyên byte, tránh đổi kiểu xuống dòng trên Windows
    text = orig.decode("utf-8")
    survived = 0
    try:
        for name, (old, new) in MUTANTS.items():
            if old not in text:
                print(f"BỎ QUA   | {name} | không tìm thấy đoạn mã gốc (mã đã đổi?)")
                continue
            SRC.write_bytes(text.replace(old, new, 1).encode("utf-8"))
            r = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                 "chapters/ch1_linear_algebra/tests/test_matmul.py"],
                capture_output=True, text=True, encoding="utf-8")
            n_failed = r.stdout.count("FAILED ")
            caught = r.returncode != 0
            survived += not caught
            print(f"{'BẮT ĐƯỢC' if caught else 'LỌT !!! '} | {name} | {n_failed} test fail")
    finally:
        SRC.write_bytes(orig)
    print(f"\nMutant sống sót: {survived}/{len(MUTANTS)}")
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
