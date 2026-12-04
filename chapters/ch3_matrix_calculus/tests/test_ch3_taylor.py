import numpy as np
from mlmath import ch3

f = lambda v: np.exp(v[0]) * np.sin(v[1])
grad = lambda v: np.array([np.exp(v[0]) * np.sin(v[1]), np.exp(v[0]) * np.cos(v[1])])
hess = lambda v: np.exp(v[0]) * np.array([[np.sin(v[1]), np.cos(v[1])],
                                          [np.cos(v[1]), -np.sin(v[1])]])
x0 = np.array([0.5, 0.8])

def test_taylor_orders():
    d = np.array([1.0, -0.6]) / np.sqrt(1.36)
    errs1, errs2 = [], []
    for t in (1e-1, 1e-2):
        x = x0 + t * d
        errs1.append(abs(f(x) - ch3.taylor_1(f, grad, x0, x)))
        errs2.append(abs(f(x) - ch3.taylor_2(f, grad, hess, x0, x)))
    # t giảm 10 lần: sai số bậc 1 giảm ~100 lần (t²), bậc 2 giảm ~1000 lần (t³)
    assert 50 < errs1[0] / errs1[1] < 200
    assert 500 < errs2[0] / errs2[1] < 2000

def test_taylor_exact_at_center():
    assert np.isclose(ch3.taylor_2(f, grad, hess, x0, x0), f(x0))
