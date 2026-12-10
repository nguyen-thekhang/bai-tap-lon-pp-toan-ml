"""VD2 (slide Ch3-4, tr. 22): 3 phân xưởng sản lượng 4:5:4, tỷ lệ loại 1 là 0,6; 0,7; 0,75.
Chọn 1 sản phẩm thì gặp sản phẩm không đạt loại 1: nhiều khả năng nhất thuộc phân xưởng nào?"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
import numpy as np
from mlmath import ch4

priors = np.array([4, 5, 4]) / 13
lik = 1 - np.array([0.6, 0.7, 0.75])          # P(không đạt loại 1 | phân xưởng i)
pb = ch4.total_probability(priors, lik)
post = ch4.bayes_posterior(priors, lik)
print(f"P(không đạt loại 1) = {pb:.6f} (tính tay 4,1/13 = {4.1/13:.6f})")
for i, p in enumerate(post, 1):
    print(f"P(phân xưởng {i} | không đạt) = {p:.6f}")
print("nhiều khả năng nhất: phân xưởng", int(np.argmax(post)) + 1)
print("mô phỏng 200 000 lần:", np.round(ch4.simulate_bayes(priors, lik, n=200_000, seed=0), 4))
