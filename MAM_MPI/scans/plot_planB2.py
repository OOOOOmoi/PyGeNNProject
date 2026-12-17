#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""方案 B2 汇总图：w x wi 网格上的 V1 率、V1 CV、E 层合计率、E23/E6 率。"""
import os
import re
import json
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
OUT = os.path.join(M, "output/ext_cal")
d = json.load(open("/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/"
                   "default_Data_Model__balanced_1.0mm2_ccfix.json"))
nn = d["neuron_numbers"]
pops = d["population_list"]
DUR, BURN = 1.5, 0.5
EP = ["E23", "E4", "E5", "E6"]
WS = [0.1, 0.2, 0.3, 0.5]
WIS = [0.05, 0.10, 0.15, 0.25]
AREA = "V1"


def stats(s, area):
    N = sum(nn[area][p] for p in pops)
    h = np.zeros(int(DUR * 1000))
    tot = 0
    pr = {}
    for p in pops:
        f = os.path.join(s, area, f"{area}_{p}_spikes.csv")
        if not os.path.exists(f) or nn[area][p] == 0:
            pr[p] = 0.0
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            pr[p] = 0.0
            continue
        t = arr[:, 0]
        n = int(np.count_nonzero(t >= BURN * 1000))
        tot += n
        pr[p] = n / nn[area][p] / (DUR - BURN)
        np.add.at(h, np.clip(np.floor(t).astype(int), 0, h.size - 1), 1.0)
    c = h[int(BURN * 1000):]
    c = c[: (c.size // 100) * 100].reshape(-1, 100).sum(1) / N / 0.1
    cv = c.std() / c.mean() if c.mean() > 0 else float("nan")
    return tot / N / (DUR - BURN), cv, pr


rate = np.full((len(WS), len(WIS)), np.nan)
cv = np.full_like(rate, np.nan)
erate = np.full_like(rate, np.nan)   # E 层加权率
e23 = np.full_like(rate, np.nan)
e6 = np.full_like(rate, np.nan)

for s in glob.glob(os.path.join(M, "output/spike/spike_1.5s_AreaNum8_*cgb2_w*_wi*")):
    m = re.search(r"cgb2_w([\d.]+)_wi([\d.]+)_", os.path.basename(s))
    if not m:
        continue
    w, wi = float(m.group(1)), float(m.group(2))
    if w not in WS or wi not in WIS:
        continue
    i, j = WS.index(w), WIS.index(wi)
    r, c, pr = stats(s, AREA)
    rate[i, j], cv[i, j] = r, c
    e23[i, j], e6[i, j] = pr["E23"], pr["E6"]
    erate[i, j] = sum(nn[AREA][p] * pr[p] for p in EP) / sum(nn[AREA][p] for p in EP)

panels = [
    ("V1 rate (Hz, log)", np.log10(np.maximum(rate, 0.1)), rate, "{:.2f}"),
    ("V1 rate CV (100 ms bins)", np.log10(np.maximum(cv, 1e-3)), cv, "{:.3f}"),
    ("V1 E-layer weighted rate (Hz, log)", np.log10(np.maximum(erate, 0.1)), erate, "{:.2f}"),
    ("V1 E23 rate (Hz)", e23, e23, "{:.2f}"),
]

fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
for ax, (title, Z, V, fmt) in zip(axes.ravel(), panels):
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(WIS)))
    ax.set_xticklabels([f"{x:g}" for x in WIS])
    ax.set_yticks(range(len(WS)))
    ax.set_yticklabels([f"{x:g}" for x in WS])
    ax.set_xlabel("wi (cortico-cortical -> inhibitory targets)")
    ax.set_ylabel("w (cortico-cortical -> excitatory targets)")
    ax.set_title(title, fontsize=10)
    for i in range(len(WS)):
        for j in range(len(WIS)):
            v = V[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center",
                    color="white" if Z[i, j] < np.nanpercentile(Z, 55) else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.suptitle("w x wi 2D scan (8-area probe, g=-16, cc-gain=1, 1.5 s, burn 0.5 s)", fontsize=11)
fig.tight_layout()
p = os.path.join(OUT, "planB2_wxwi.png")
fig.savefig(p, dpi=150, bbox_inches="tight")
print("saved", p)
