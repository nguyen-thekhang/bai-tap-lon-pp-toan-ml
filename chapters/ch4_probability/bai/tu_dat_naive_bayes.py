"""Tự đặt (ứng dụng ML): phân loại Naive Bayes rời rạc (Bayes + làm trơn Laplace) trên dữ liệu sinh từ mô hình biết trước."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

rng = np.random.default_rng(7)
n = 2000
y = (rng.random(n) < 0.4).astype(int)
p_x = np.array([[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])      # P(x_j = c | y), 3 giá trị, giống nhau cho 2 đặc trưng
X = np.column_stack([np.array([rng.choice(3, p=p_x[k]) for k in y]) for _ in range(2)])
tr, te = slice(0, 1500), slice(1500, n)
clf = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X[tr], y[tr], n_categories=[3, 3])
acc = float(np.mean(clf.predict(X[te]) == y[te]))
# đối chiếu: phân loại Bayes tối ưu bằng đúng tham số sinh dữ liệu
lp = np.log([0.6, 0.4])[None, :] + np.log(p_x.T[X[te, 0]]) + np.log(p_x.T[X[te, 1]])
acc_bayes = float(np.mean(np.argmax(lp, axis=1) == y[te]))
print(f"độ chính xác Naive Bayes (500 mẫu test) = {acc:.3f}; bộ phân loại Bayes với tham số thật = {acc_bayes:.3f}")
