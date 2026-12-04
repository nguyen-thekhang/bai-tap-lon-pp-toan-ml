import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # gốc repo, để import mlmath
import numpy as np
from mlmath import ch3

def rel_err(a, b):
    """Sai số tương đối ‖a−b‖/‖b‖ (chỉ dùng np.sqrt, np.sum)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))

"""Sai số gradient số theo δ: sai phân tiến O(δ) và trung tâm O(δ²), hình chữ V."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = lambda v: float(np.sum(np.sin(v)))
x = np.array([0.3, -1.2, 2.0])
exact = np.cos(x)
deltas = np.logspace(-14, 0, 57)
err = {m: [rel_err(ch3.numerical_gradient(f, x, d, m), exact) for d in deltas]
       for m in ("forward", "central")}

print("δ          forward      central")
for d in (1e-1, 1e-3, 1e-5, 1e-8, 1e-12):
    print(f"{d:<8.0e}  {rel_err(ch3.numerical_gradient(f, x, d, 'forward'), exact):.2e}   "
          f"{rel_err(ch3.numerical_gradient(f, x, d, 'central'), exact):.2e}")
for m in err:
    i = int(np.argmin(err[m]))
    print(f"{m}: δ tối ưu ≈ {deltas[i]:.1e}, sai số nhỏ nhất {err[m][i]:.1e}")

plt.figure(figsize=(7, 4.5))
plt.loglog(deltas, err["forward"], "o-", ms=3, label="sai phân tiến O(δ)")
plt.loglog(deltas, err["central"], "s-", ms=3, label="sai phân trung tâm O(δ²)")
plt.loglog(deltas, deltas, "k:", lw=1, label="∝ δ")
plt.loglog(deltas, deltas ** 2, "k--", lw=1, label="∝ δ²")
plt.ylim(1e-13, 10); plt.xlabel("δ"); plt.ylabel("sai số tương đối")
plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.title("Sai số gradient số theo δ (f = Σ sin xᵢ)")
out = Path(__file__).resolve().parents[1] / "figures" / "delta_error.png"
plt.tight_layout(); plt.savefig(out, dpi=150); print("đã lưu", out.name)
