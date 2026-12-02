"""Bài cắt thanh vật liệu: tổng phần dư nhỏ nhất.

Repo không ghi số liệu cho bài này, nên số liệu dưới đây do nhóm tự chọn
để minh hoạ: thanh dài 10, cần 2 đoạn dài 6 và 3 đoạn dài 4. Đáp án tính
tay: 2 thanh cắt (6+4), 1 thanh cắt (4) bỏ dư 6; tổng 3 thanh, dư 6.
Không thể dùng 2 thanh vì tổng độ dài cần là 24 > 20.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import solve_cutting_stock


def main():
    result = solve_cutting_stock(10, [6, 4], [2, 3])
    print(f"Số thanh: {result['n_bars']}, tổng phần dư: {result['waste']}")
    for pattern, count in result["patterns"]:
        print(f"  mẫu {pattern} x {count}")


if __name__ == "__main__":
    main()
