import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Đề mẫu 3: ∇(f(x)ᵀg(x)) = Jfᵀ g + Jgᵀ f, với f(x)=Mx, g(x)=x∘x (bình phương từng phần tử)."""
M = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [4.0, 0.0, 1.0]])
f = lambda v: M @ v
g = lambda v: v * v
x = np.array([1.0, 2.0, -1.0])
Jf, Jg = ch3.numerical_jacobian(f, x), ch3.numerical_jacobian(g, x)
rule = Jf.T @ g(x) + Jg.T @ f(x)
direct = ch3.numerical_gradient(lambda v: f(v) @ g(v), x)
hand = np.array([15.0, 2.0, 7.0])    # tính tay: Mᵀ(x²) + 2x∘(Mx) = (5,6,13) + (10,−4,−6)
print("quy tắc tích :", rule.round(5), "\ntrực tiếp    :", direct.round(5), "\ntính tay     :", hand)
print("sai số tương đối: quy tắc vs tay %.1e | trực tiếp vs tay %.1e" % (rel_err(rule, hand), rel_err(direct, hand)))
print("đổi thứ tự (g·Jfᵀ) sai shape/giá trị:", (Jf @ g(x)).round(3), "≠", hand)
