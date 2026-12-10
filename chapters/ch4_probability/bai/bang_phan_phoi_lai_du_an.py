"""VD5 (slide Ch3-4, tr. 28): mức lãi X (triệu đồng) khi đầu tư 300 triệu vào dự án A."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

X = ch4.DiscreteRV([-15, -10, 0, 10, 20, 30], [0.05, 0.05, 0.1, 0.25, 0.45, 0.1])
print("EX =", round(X.mean(), 6))
print("DX =", round(X.var(), 6), "| độ lệch chuẩn =", round(float(np.sqrt(X.var())), 6))
print("ModX =", [float(v) for v in np.atleast_1d(X.mode())])
p20 = float(np.sum(X.p[X.v >= 20]))
print("P(X ≥ 20) =", round(p20, 6))
print("d) cùng EX, DY < DX thì chọn dự án B vì rủi ro (phương sai) nhỏ hơn")
