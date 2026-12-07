import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Đề mẫu 2: f(x,y,z) = (y,z,x), g(x,y,z) = (x+z, y−z); J(g∘f) = Jg(f(x))·Jf(x)."""
f = lambda v: np.array([v[1], v[2], v[0]])
g = lambda u: np.array([u[0] + u[2], u[1] - u[2]])
x = np.array([0.4, -1.1, 0.7])
Jf = ch3.numerical_jacobian(f, x); Jg = ch3.numerical_jacobian(g, f(x))
chain = Jg @ Jf
direct = ch3.numerical_jacobian(lambda v: g(f(v)), x)
hand = np.array([[1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])    # tính tay: Jg=[[1,0,1],[0,1,-1]], Jf=[[0,1,0],[0,0,1],[1,0,0]]
print("Jf shape", Jf.shape, "| Jg shape", Jg.shape, "| Jg·Jf shape", chain.shape)
print("Jg·Jf =\n", chain.round(6))
print("sai số tương đối: quy tắc chuỗi vs tính tay %.1e | trực tiếp vs tính tay %.1e" % (rel_err(chain, hand), rel_err(direct, hand)))
print("Jf·Jg không nhân được:", Jf.shape, "×", Jg.shape)
