#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""方案 C 画图：w x wi 细网格 (0-0.12 x 0-0.08, 步长 0.01) 的 4 张热图 + 对角路径。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
csvp = os.path.join(M, "output/ext_cal/planC_grid.csv")
raw = np.genfromtxt(csvp, delimiter=",", names=True)
w = np.unique(raw["w"])
wi = np.unique(raw["wi"])
NW, NWI = len(w), len(wi)

def grid(col):
    Z = np.full((NW, NWI), np.nan)
    for r in raw:
        i = int(np.argmin(abs(w - r["w"])))
        j = int(np.argmin(abs(wi - r["wi"])))
        Z[i, j] = r[col]
    return Z

panels = [
    ("A  V1 rate (Hz)", grid("V1_rate"), "{:.2f}"),
    ("B  V1 CV (100 ms bins)", grid("V1_cv"), "{:.3f}"),
    ("C  V1 E-layer weighted rate (Hz)", grid("V1_E6_w"), "{:.2f}"),
    ("D  V1 E6 rate (Hz)", grid("V1_E6"), "{:.1f}"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (title, Z, fmt) in zip(axes.ravel(), panels):
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                   extent=[wi.min() - 0.005, wi.max() + 0.005, w.min() - 0.005, w.max() + 0.005])
    ax.set_xticks(np.arange(0, 0.09, 0.01))
    ax.set_yticks(np.arange(0, 0.13, 0.01))
    ax.set_xlabel("wi  (cortico-cortical -> inhibitory targets)")
    ax.set_ylabel("w  (cortico-cortical -> excitatory targets)")
    ax.set_title(title, fontsize=10)
    # 标注对角基线路径 (w=0.1t, wi=0.05t)
    ax.plot(0.05 * np.array([0, 1]), 0.1 * np.array([0, 1]), "w--", lw=1.2)
    ax.plot(0.05, 0.10, marker="*", ms=12, color="red", mec="white")
    # 只擦亮的格子标数值
    for i in range(NW):
        for j in range(NWI):
            if np.isnan(Z[i, j]):
                continue
            ax.text(wi[j], w[i], fmt.format(Z[i, j]), ha="center", va="center", fontsize=4.6,
                    color="white" if Z[i, j] < np.nanpercentile(Z, 50) else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.suptitle("w x wi fine grid, 8-area probe, 1.5 s, g=-16, cc-gain=1\n"
             "red star = baseline (w=0.1, wi=0.05); dashed = scaling path (w=0.1t, wi=0.05t)", fontsize=11)
fig.tight_layout()
out = os.path.join(M, "output/ext_cal/planC_wxwi.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)

# 对角路径的剖面
print("\nDiagonal path: t, w=0.1t, wi=0.05t")
print(f"{'t':>5s} {'w':>6s} {'wi':>6s} {'V1':>7s} {'CV':>7s} {'E_w':>7s} {'E6':>7s}")
for r in sorted(raw, key=lambda x: x["w"]):
    if abs(r["wi"] - r["w"] / 2.0) < 1e-6:
        t = r["w"] / 0.1
        print(f"{t:5.2f} {r['w']:6.2f} {r['wi']:6.2f} {r['V1_rate']:7.2f} {r['V1_cv']:7.3f} "
              f"{r['V1_E6_w']:7.2f} {r['V1_E6']:7.2f}")
