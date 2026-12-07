"""Chương 2 – chạy các đề mẫu bài giảng và bài tự đặt; in kết quả kèm sai số so với oracle.

Chạy từ thư mục gốc repo:   python notebooks/ch2_demo.py
Sinh hình docs/ch2_unit_balls.png.  (np.linalg.* chỉ dùng làm ORACLE để in sai số.)
"""
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from mlmath import ch2  # noqa: E402

np.set_printoptions(precision=6, suppress=True)
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs"
OUT.mkdir(exist_ok=True)


def title(s):
    print("\n" + "=" * 8, s)


title("1. Hình cầu đơn vị trong R²")
ch2.plot_unit_balls(path=str(OUT / "ch2_unit_balls.png"))
print("đã lưu docs/ch2_unit_balls.png")

title("2. Gram–Schmidt {(1,1,1),(1,1,0),(0,1,1)}")
V = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=float)     # mỗi cột là một vector
Q = ch2.gram_schmidt(V)
print(Q)
print("max|QᵀQ − I| =", np.max(np.abs(Q.T @ Q - np.eye(3))))
print("max||Q| − |Q_numpy|| =", np.max(np.abs(np.abs(Q) - np.abs(np.linalg.qr(V)[0]))))

title("3. Ma trận chuyển cơ sở trong R³")
# Mỗi CỘT của B là một vector cơ sở, theo đúng thứ tự trong đề: (1,1,0), (0,1,1), (1,0,1)
B = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float).T
S = np.eye(3)
u = np.array([2.0, 3.0, 5.0])
P = ch2.change_of_basis_matrix(B, S)
print("P(B→S) =\n", P)
print("[u]_B =", ch2.coordinates(B, u), " ; kiểm tra B·[u]_B − u =", np.max(np.abs(B @ ch2.coordinates(B, u) - u)))

title("4. f(x,y,z) = (2x, x+y, x−y, x+z)")
f = lambda v: np.array([2 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]])
A = ch2.linear_map_matrix(f, 3)
print(A, "\nlà ánh xạ tuyến tính:", ch2.is_linear_map(f, 3))
print("dim Ker =", ch2.kernel_basis(A).shape[1], " dim Im =", ch2.image_basis(A).shape[1], " (tổng = 3)")

title("5. Chéo hóa trực giao B = [[3,−2,0],[−2,3,0],[0,0,5]]")
Bm = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
w, Pm = ch2.orthogonal_diagonalize(Bm)
print("char_poly =", ch2.char_poly(Bm), " (λ³ − 11λ² + 35λ − 25)")
print("trị riêng =", w, "\nP =\n", Pm)
print("max|PᵀBP − D| =", np.max(np.abs(Pm.T @ Bm @ Pm - np.diag(w))))
print("max|B⁵ − PD⁵Pᵀ| =", np.max(np.abs(ch2.matrix_power_diag(Bm, 5) - np.linalg.matrix_power(Bm, 5))))
print("N_5 có", ch2.eigenspace(Bm, 5.0).shape[1], "chiều;  N_1 có", ch2.eigenspace(Bm, 1.0).shape[1], "chiều")

title("6. Xác định dương (Sylvester) và Cholesky")
for M in ([[2, -1], [-1, 2]], [[1, 2], [2, 1]], [[2, -1, 0], [-1, 2, -1], [0, -1, 2]], [[1, 1, 1], [1, 1, 1], [1, 1, 2]]):
    M = np.array(M, dtype=float)
    print(M.tolist(), "minors", ch2.leading_principal_minors(M), "→ xác định dương:", ch2.sylvester_positive_definite(M))
M = np.array([[4.0, 2.0, 0.6], [2.0, 5.0, 1.0], [0.6, 1.0, 3.0]])
L = ch2.cholesky(M)
print("L =\n", L, "\nmax|LLᵀ − M| =", np.max(np.abs(L @ L.T - M)), " ; so np.linalg.cholesky:", np.max(np.abs(L - np.linalg.cholesky(M))))

title("7. Tự đặt (cơ bản): đạo hàm D trên P₂[x], cơ sở {1, x, x²}")
D = ch2.linear_map_matrix(lambda v: np.array([v[1], 2 * v[2], 0.0]), 3)
print("D =\n", D, "\nKer D =", ch2.kernel_basis(D).T.tolist(), "(hằng số);  dim Im D =", ch2.image_basis(D).shape[1])

title("8. Tự đặt (ứng dụng ML): PCA trên dữ liệu tổng hợp 4 chiều, 2 nhân tố ẩn")
rng = np.random.default_rng(0)
latent = rng.normal(size=(200, 2)) * np.array([3.0, 1.0])
mix = np.array([[1.0, 0.5, 0.2, 0.0], [0.0, 1.0, -0.3, 0.4]])
X = latent @ mix + 0.05 * rng.normal(size=(200, 4)) + np.array([5.0, -2.0, 1.0, 0.0])
res = ch2.pca(X, 2)
print("phương sai giải thích:", res["explained_variance"], "\ntỷ lệ:", res["explained_ratio"], "tổng =", res["explained_ratio"].sum())
from sklearn.decomposition import PCA  # oracle
ref = PCA(2).fit(X)
print("max|ma trận chiếu − sklearn| =", np.max(np.abs(res["components"] @ res["components"].T - ref.components_.T @ ref.components_)))
print("max|tỷ lệ − sklearn| =", np.max(np.abs(res["explained_ratio"] - ref.explained_variance_ratio_)))

title("9. Gram–Schmidt cổ điển vs modified trên ma trận Hilbert 8×8")
n = 8
H = 1.0 / (np.arange(n)[:, None] + np.arange(n)[None, :] + 1.0)
for mod in (False, True):
    Qh = ch2.gram_schmidt(H, modified=mod)
    print("modified =", mod, " max|QᵀQ − I| =", f"{np.max(np.abs(Qh.T @ Qh - np.eye(n))):.3e}")
