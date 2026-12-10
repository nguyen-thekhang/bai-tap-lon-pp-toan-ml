"""VD1 (slide Ch5-6, tr. 22–23): OLS cho f(x) = a + bx. Slide chỉ cho công thức; số liệu tự chọn
(1, 2), (2, 4), (3, 5) để tính tay: b = 1,5; a = 2/3."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch6

a, b = ch6.fit_line([1, 2, 3], [2, 4, 5])
print(f"a = {a:.6f} (2/3 = {2/3:.6f}), b = {b:.6f}")
X = ch6.design_matrix_poly(np.array([1.0, 2.0, 3.0]), 1)
print("phương trình chuẩn (XᵀX)w = Xᵀy, w =", np.round(ch6.ols_normal_equations(X, np.array([2.0, 4.0, 5.0])), 6))
F = lambda a_, b_: float(np.sum((a_ + b_ * np.array([1, 2, 3]) - np.array([2, 4, 5])) ** 2))
print(f"F(a, b) = {F(a, b):.6f};  F(a + 0,1, b) = {F(a + 0.1, b):.6f};  F(a, b + 0,1) = {F(a, b + 0.1):.6f}")
