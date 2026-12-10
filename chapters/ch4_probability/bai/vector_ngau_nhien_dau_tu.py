"""Vd16 (slide Ch3-4, tr. 46–47): lãi suất cổ phiếu X và trái phiếu Y có bảng đồng thời."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

J = ch4.JointDiscrete([-10, 0, 10, 20], [6, 8, 10],
                      [[0, 0, 0.1], [0, 0.1, 0.1], [0.1, 0.3, 0], [0.1, 0.2, 0]])
EX, EY = J.EX(), J.EY()
VX = float(np.sum(J.marginal_x() * (J.x - EX) ** 2))
VY = float(np.sum(J.marginal_y() * (J.y - EY) ** 2))
EXY = float(np.sum(J.P * np.outer(J.x, J.y)))
cov = EXY - EX * EY
print(f"a) EX = {EX:.4f}%, se(X) = {np.sqrt(VX):.4f}%")
print(f"b) EY = {EY:.4f}%, se(Y) = {np.sqrt(VY):.4f}%")
print(f"c) E[sX + (1−s)Y] = {EX - EY:.0f}·s + {EY:.0f} lớn nhất khi s = 1")
a, b, c = VX + VY - 2 * cov, 2 * cov - 2 * VY, VY
print(f"d) Var = {a:.1f}s² + ({b:.1f})s + {c:.1f}; E(XY) = {EXY:.1f}; nhỏ nhất tại s = {-b / (2 * a):.6f} (48/533 = {48 / 533:.6f})")
