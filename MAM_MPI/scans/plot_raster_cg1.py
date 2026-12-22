#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量纲修复后 32 区模型的放电散点图（raster）+ 群体率曲线。

用法: python scans/plot_raster_cg1.py <spike_dir> [--areas V1 V2 V4 MT] [--frac 0.02]
"""
import os
import sys
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--areas", nargs="*", default=["V1", "V2", "V4", "MT"])
ap.add_argument("--frac", type=float, default=0.02, help="每个群体抽取的神经元比例")
ap.add_argument("--burn", type=float, default=0.0)
ap.add_argument("--out", type=str, default=None)
a = ap.parse_args()

d = json.load(open(os.path.join(PARENT, DATA)))
nn = d["neuron_numbers"]
pops = d["population_list"]
sdir = a.dir if os.path.isabs(a.dir) else os.path.join(M, a.dir)
dur = float(os.path.basename(sdir).split("s_")[0].replace("spike_", ""))
rng = np.random.default_rng(7)

EXC = [p for p in pops if p[0] == "E"]
INH = [p for p in pops if p[0] in ("P", "S", "V", "H")]

area_data = {}
for area in a.areas:
    blocks, y0, labels, yticks = [], 0, [], []
    for p in pops:
        n = int(nn[area][p])
        if n == 0:
            continue
        f = os.path.join(sdir, area, area + "_" + p + "_spikes.csv")
        if not os.path.exists(f):
            y0 += n
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            y0 += n
            continue
        t, ids = arr[:, 0], arr[:, 1].astype(int)
        m = t >= a.burn * 1000
        t, ids = t[m], ids[m]
        k = max(1, int(n * a.frac))
        sel = rng.choice(n, k, replace=False)
        mask = np.isin(ids, sel)
        # 映射到抽样后的连续坐标
        order = np.searchsorted(np.sort(sel), ids[mask])
        blocks.append((t[mask] / 1000.0, order + y0))
        labels.append((p, y0, y0 + k))
        yticks.append(y0 + k / 2)
        y0 += k
    area_data[area] = (blocks, labels, yticks)

fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(3, len(a.areas), height_ratios=[2.2, 2.2, 1.15], hspace=0.32, wspace=0.18)

for j, area in enumerate(a.areas):
    blocks, labels, yticks = area_data[area]
    ax = fig.add_subplot(gs[0:2, j])
    for (p, lo, hi), (t, y) in zip(labels, blocks):
        c = "tab:blue" if p[0] == "E" else ("tab:red" if p[0] == "P" else
                                           "tab:green" if p[0] == "S" else "tab:purple")
        ax.scatter(t, y, s=0.35, c=c, marker=".", linewidths=0)
    ax.set_title(f"{area}   ({a.frac*100:.0f}% sampled)", fontsize=10)
    ax.set_xlabel("time (s)", fontsize=9)
    ax.set_xlim(0, dur)
    ax.set_yticks(yticks)
    ax.set_yticklabels([p for p, _, _ in labels], fontsize=6)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(alpha=0.15, axis="x")

    # 群体率曲线（100 ms）
    ax2 = fig.add_subplot(gs[2, j])
    tot_n = sum(nn[area][p] for p in pops)
    h = np.zeros(int(dur * 1000))
    for p in pops:
        if nn[area][p] == 0:
            continue
        f = os.path.join(sdir, area, area + "_" + p + "_spikes.csv")
        if not os.path.exists(f):
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            continue
        np.add.at(h, np.clip(np.floor(arr[:, 0]).astype(int), 0, h.size - 1), 1.0)
    h = h[int(a.burn * 1000):]
    c = h[: (h.size // 100) * 100].reshape(-1, 100).sum(1) / tot_n / 0.1
    tt = a.burn + np.arange(len(c)) * 0.1
    ax2.plot(tt, c, color="k", lw=1.2)
    ax2.set_xlim(0, dur)
    ax2.set_ylabel("rate (Hz)", fontsize=8)
    ax2.set_xlabel("time (s)", fontsize=9)
    ax2.set_title(f"mean {c.mean():.2f} Hz, CV {c.std()/c.mean():.3f}", fontsize=9)
    ax2.grid(alpha=0.25)
    ax2.tick_params(labelsize=8)

import re as _re
_b = os.path.basename(sdir)
_m = _re.search(r"AreaNum(\d+)", _b)
_n = _m.group(1) if _m else "?"
_mw = _re.search(r"_w([\d.]+)_wi([\d.]+)", _b)
_w = _mw.group(1) if _mw else "?"
_wi = _mw.group(2) if _mw else "?"
fig.suptitle(f"Dimension-fixed (cc-gain=1), AreaNum={_n}, w={_w}, wi={_wi}, {dur:g} s\n"
             "blue = excitatory, red = PV, green = SST, purple = VIP/H", fontsize=10)
out = a.out or os.path.join(M, "output/ext_cal", "raster_cg1_32area.png")
fig.savefig(out, dpi=160, bbox_inches="tight")
print("saved", out)
