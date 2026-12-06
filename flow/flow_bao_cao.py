"""Vẽ sơ đồ flow cho báo cáo Word theo bố cục ziczac 3 hàng (vừa chiều ngang trang A4, chữ đọc được khi in).

Nội dung giống flow/flow.mmd (9 bước, 5 cổng, các vòng quay lại); nhãn rút gọn, điều kiện từng cổng xem flow/flow.md.
Chạy từ thư mục gốc repo:  python flow/flow_bao_cao.py  → flow/flow_bao_cao.png
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

OUT = pathlib.Path(__file__).with_name("flow_bao_cao.png")
X = {1: 9, 2: 28, 3: 46, 4: 66, 5: 85}          # cột
Y = {1: 56, 2: 33, 3: 10}                        # hàng
BOX_H, DIA_W, DIA_H = 9.0, 6.0, 5.2
STYLE = {"ai": ("#dbeafe", "#1d4ed8"), "gate": ("#fde68a", "#b45309"), "step": ("#ede9fe", "#7c6fcf")}

# (khóa, cột, hàng, nhãn, loại, nửa bề rộng)
NODES = [
    ("n1", 1, 1, "1. Đề bài", "step", 7.0), ("n2", 2, 1, "2. AI phân tích\nbài toán (T0)", "ai", 7.5),
    ("g1", 3, 1, "GATE 1", "gate", 0), ("n3", 4, 1, "3. AI hướng giải +\nđáp án (T0b)", "ai", 8.6),
    ("g2", 5, 1, "GATE 2", "gate", 0),
    ("n4", 5, 2, "4. AI viết code\n(T1)", "ai", 7.5), ("n5", 4, 2, "5. Hiểu code\n(T2)", "step", 7.0),
    ("g3", 3, 2, "GATE 3", "gate", 0), ("n6", 2, 2, "6. Chạy ra\nkết quả", "step", 7.0),
    ("n7", 1, 2, "7. Test\nkết quả", "step", 7.0),
    ("g4", 1, 3, "GATE 4", "gate", 0), ("n9", 2, 3, "9. Phản tư", "step", 7.0), ("g5", 3, 3, "GATE 5", "gate", 0),
    ("n8", 5, 3, "8. Gỡ lỗi\n(T3)", "step", 7.5),
]
POS = {k: (X[c], Y[r]) for k, c, r, *_ in NODES}
HALF_W = {k: (DIA_W if t == "gate" else w) for k, _, _, _, t, w in NODES}
HALF_H = {k: (DIA_H if t == "gate" else BOX_H / 2) for k, _, _, _, t, _ in NODES}


def side(k: str, where: str) -> tuple[float, float]:
    """Tọa độ điểm giữa cạnh trái/phải/trên/dưới của nút k."""
    x, y = POS[k]
    return {"l": (x - HALF_W[k], y), "r": (x + HALF_W[k], y), "t": (x, y + HALF_H[k]), "b": (x, y - HALF_H[k])}[where]


def draw_nodes(ax) -> None:
    for k, _, _, label, kind, _ in NODES:
        x, y = POS[k]
        fill, edge = STYLE[kind]
        if kind == "gate":
            ax.add_patch(Polygon([(x - DIA_W, y), (x, y + DIA_H), (x + DIA_W, y), (x, y - DIA_H)],
                                 closed=True, fc=fill, ec=edge, lw=1.0))
        else:
            w = HALF_W[k]
            ax.add_patch(FancyBboxPatch((x - w, y - BOX_H / 2), 2 * w, BOX_H, boxstyle="round,pad=0.3,rounding_size=1.2",
                                        fc=fill, ec=edge, lw=1.0))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.2, linespacing=1.15)


def arrow(ax, pts, label=None, lpos=None, dashed=False, rad=0.0) -> None:
    """Mũi tên theo đường gấp khúc qua các điểm pts; nhãn đặt tại lpos."""
    ls = (0, (3, 2)) if dashed else "-"
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#333", lw=0.9, ls=ls)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color="#333", lw=0.9, ls=ls, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}", mutation_scale=9))
    if label:
        ax.text(*lpos, label, fontsize=7.4, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))


def draw_edges(ax) -> None:
    # luồng chính
    arrow(ax, [side("n1", "r"), side("n2", "l")])
    arrow(ax, [side("n2", "r"), side("g1", "l")])
    arrow(ax, [side("g1", "r"), side("n3", "l")], "đúng", (X[3] + 9.0, Y[1] + 6.8))
    arrow(ax, [side("n3", "r"), side("g2", "l")])
    arrow(ax, [side("g2", "b"), side("n4", "t")], "đủ", (X[5] + 3, Y[1] - 11))
    arrow(ax, [side("n4", "l"), side("n5", "r")])
    arrow(ax, [side("n5", "l"), side("g3", "r")])
    arrow(ax, [side("g3", "l"), side("n6", "r")], "được", (X[3] - 8.6, Y[2] + 6.8))
    arrow(ax, [side("n6", "l"), side("n7", "r")])
    arrow(ax, [side("n7", "b"), side("g4", "t")])
    arrow(ax, [side("g4", "r"), side("n9", "l")], "pass", (X[1] + 8.8, Y[3] + 6.8))
    arrow(ax, [side("n9", "r"), side("g5", "l")])
    # vòng quay lại tại các cổng
    arrow(ax, [side("g1", "b"), side("n2", "b")], "sai", (X[3] - 8, Y[1] - 9.5), rad=-0.55)
    arrow(ax, [side("g2", "b"), side("n3", "b")], "chưa", (X[5] - 9, Y[1] - 10), rad=-0.55)
    arrow(ax, [side("g3", "b"), side("n4", "b")], "không", (X[4], Y[2] - 11.5), rad=0.45)
    arrow(ax, [side("g5", "t"), side("n9", "t")], "thiếu", (X[3] - 9, Y[3] + 10), rad=0.6)
    # GATE 4 fail → gỡ lỗi (đi dưới hàng 3)
    g4b, n8b = side("g4", "b"), side("n8", "b")
    arrow(ax, [g4b, (g4b[0], 3.0), (n8b[0], 3.0), n8b], "fail", (X[4], 3.0))
    # gỡ lỗi quay về đúng bước gây lỗi (đi theo mép phải và mép trên)
    n8r = side("n8", "r")
    arrow(ax, [n8r, (97, n8r[1]), (97, Y[2]), side("n4", "r")], "lỗi code", (97, (Y[2] + Y[3]) / 2))
    arrow(ax, [(97, Y[2]), (97, 64), (X[4], 64), side("n3", "t")], "lỗi hướng giải", (X[4] + 15, 64))
    arrow(ax, [(97, 64), (97, 67), (X[2], 67), side("n2", "t")], "lỗi phân tích", (X[2] + 15, 67))
    # cải tiến flow (nét đứt, đi theo mép dưới và mép trái)
    g5b, n1l = side("g5", "b"), side("n1", "l")
    arrow(ax, [g5b, (g5b[0], 0.6), (0.8, 0.6), (0.8, n1l[1]), n1l], "cải tiến flow / RULES", (X[2] + 6, 0.6),
          dashed=True)


def main() -> None:
    fig, ax = plt.subplots(figsize=(6.3, 4.45))
    ax.set_xlim(-1, 100)
    ax.set_ylim(-1.5, 69.5)
    ax.axis("off")
    draw_edges(ax)
    draw_nodes(ax)
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT, dpi=300)
    print("Da luu hinh:", OUT.name)


if __name__ == "__main__":
    main()
