"""Bài thuyền tới đảo (QP): điểm trong đa giác lồi gần đảo nhất.

Repo không ghi số liệu, nên tình huống dưới đây do nhóm tự chọn: vùng
nước an toàn là hình vuông [0, 2] x [0, 2], đảo ở (3, 1) ngoài vùng.
Thuyền phải tới điểm trong vùng gần đảo nhất; đáp án tính tay là (2, 1),
khoảng cách 1. Bài toán là QP: cực tiểu 1/2||x - (3,1)||^2 với Gx <= h.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mlmath.ch5 import nearest_point_polyhedron

G = [[1, 0], [-1, 0], [0, 1], [0, -1]]
H = [2, 0, 2, 0]
ISLAND = [3, 1]


def main():
    result = nearest_point_polyhedron(ISLAND, G, H)
    print("Điểm gần đảo nhất trong vùng:", result["x"])
    print(f"Khoảng cách tới đảo: {result['distance']}")


if __name__ == "__main__":
    main()
