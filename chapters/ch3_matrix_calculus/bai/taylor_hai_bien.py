import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Taylor bậc 1 và 2 của f(x,y) = eˣ sin y quanh x0 = (0.5, 0.8)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = lambda v: float(np.exp(v[0]) * np.sin(v[1]))
grad = lambda v: np.array([np.exp(v[0]) * np.sin(v[1]), np.exp(v[0]) * np.cos(v[1])])
hess = lambda v: np.exp(v[0]) * np.array([[np.sin(v[1]), np.cos(v[1])], [np.cos(v[1]), -np.sin(v[1])]])
x0 = np.array([0.5, 0.8]); d = np.array([1.0, -0.6]) / np.sqrt(1.36)
t = np.logspace(-3, 0, 30)
e1 = np.array([abs(f(x0 + s * d) - ch3.taylor_1(f, grad, x0, x0 + s * d)) for s in t])
e2 = np.array([abs(f(x0 + s * d) - ch3.taylor_2(f, grad, hess, x0, x0 + s * d)) for s in t])
print("t        sai số bậc 1   sai số bậc 2")
for k in (0, 10, 20, 29):
    print(f"{t[k]:.1e}  {e1[k]:.2e}      {e2[k]:.2e}")
s1 = np.polyfit(np.log(t[:15]), np.log(e1[:15]), 1)[0]; s2 = np.polyfit(np.log(t[:15]), np.log(e2[:15]), 1)[0]
print("độ dốc log-log (t nhỏ): bậc 1 ≈ %.2f, bậc 2 ≈ %.2f" % (s1, s2))
plt.figure(figsize=(7, 4.5))
plt.loglog(t, e1, "o-", ms=3, label="bậc 1 (∝ t²)"); plt.loglog(t, e2, "s-", ms=3, label="bậc 2 (∝ t³)")
plt.loglog(t, t ** 2, "k:", lw=1); plt.loglog(t, t ** 3, "k--", lw=1)
plt.xlabel("t = ‖x − x₀‖"); plt.ylabel("|f − Taylor|"); plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.title("Sai số Taylor khi x → x₀")
out = Path(__file__).resolve().parents[1] / "figures" / "taylor_error.png"
plt.tight_layout(); plt.savefig(out, dpi=150); print("đã lưu", out.name)
