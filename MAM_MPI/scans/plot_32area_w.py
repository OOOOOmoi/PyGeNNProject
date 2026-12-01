#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""32 区 w=1.0 vs w=1.9 对比：脑区率、V1 时间曲线、PSD、CV。

用法: python scans/plot_32area_w.py <dir_w1.0> <dir_w1.9>
"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

ROOT = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
OUT = os.path.join(ROOT, "output/ext_cal")

with open(os.path.join(PARENT, DATA)) as f:
    d = json.load(f)
nn = d["neuron_numbers"]
areas = d["area_list"]
pops = d["population_list"]

V1_POPS = ["E23", "E4", "E5", "E6"]


def read_area(a_dir, area, burn_s, dur_s):
    """返回 (area 总体率, {pop: 率}, V1 100ms 曲线)。"""
    tot_n = sum(nn[area][p] for p in pops)
    win = dur_s - burn_s
    sp, rates, hist = 0, {}, None
    for p in pops:
        f = os.path.join(a_dir, area, f"{area}_{p}_spikes.csv")
        if not os.path.exists(f) or nn[area][p] == 0:
            rates[p] = 0.0
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        t = arr[:, 0] if arr.size else np.array([])
        n = int(np.count_nonzero(t >= burn_s * 1000)) if t.size else 0
        sp += n
        rates[p] = n / nn[area][p] / win
    return sp / tot_n / win, rates


def v1_curve(a_dir, burn_s, dur_s):
    n = int(dur_s * 1000)
    h = np.zeros(n)
    N = sum(nn["V1"][p] for p in pops)
    for p in pops:
        f = os.path.join(a_dir, "V1", f"V1_{p}_spikes.csv")
        if not os.path.exists(f):
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            continue
        t = arr[:, 0] if arr.ndim > 1 else arr
        np.add.at(h, np.clip(np.floor(t).astype(int), 0, n - 1), 1.0)
    # 丢弃前 burn_s，而不是置零（置零会把 5% 的零值计入方差）
    h = h[int(burn_s * 1000):]
    return h.reshape(-1, 100).sum(1) / N / 0.1


dirs = sys.argv[1:]
labels = ["w=1.0", "w=1.9"][: len(dirs)]
dirs = [x.rstrip("/") for x in dirs]
dur_s = float(os.path.basename(dirs[0]).split("s_")[0].replace("spike_", ""))
burn = 0.5

res = []
for x in dirs:
    ar, pr = {}, {}
    for a in areas:
        r, rp = read_area(x, a, burn, dur_s)
        ar[a] = r
        pr[a] = rp
    res.append((ar, pr))

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# A: 逐脑区率
ax = axes[0, 0]
order = sorted(areas, key=lambda a: -res[-1][0][a])
xs = np.arange(len(order))
for k, (ar, _) in enumerate(res):
    ax.plot(xs, [ar[a] for a in order], "o-", ms=4, label=labels[k])
ax.set_xticks(xs)
ax.set_xticklabels(order, rotation=90, fontsize=7)
ax.set_ylabel("area mean rate (Hz)")
ax.set_title("A  per-area rate (32 areas, sorted by w=1.9)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# B: V1 逐群体
ax = axes[0, 1]
show = ["E23", "E4", "E5", "E6", "P23", "P4", "P5", "P6", "S4", "S5", "V4", "V5"]
w = 0.38
for k in range(len(res)):
    ax.bar(np.arange(len(show)) + (k - 0.5) * w, [res[k][1]["V1"][p] for p in show],
           w, label=labels[k])
ax.set_xticks(np.arange(len(show)))
ax.set_xticklabels(show, rotation=45, fontsize=8)
ax.set_ylabel("rate (Hz)")
ax.set_title("B  V1 population rates")
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=8)

# C: V1 时间曲线
ax = axes[1, 0]
for k, x in enumerate(dirs):
    c = v1_curve(x, burn, dur_s)
    tt = np.arange(len(c)) * 0.1
    ax.plot(tt, c, lw=0.9, label=f"{labels[k]}  CV={c.std()/c.mean():.3f}")
ax.set_xlabel("time (s)")
ax.set_ylabel("V1 population rate (Hz)")
ax.set_title("C  V1 100-ms population rate")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# D: PSD
ax = axes[1, 1]
for k, x in enumerate(dirs):
    c = v1_curve(x, burn, dur_s)
    f, P = welch(c, fs=10, nperseg=min(256, len(c)), noverlap=None, window="hann",
                 scaling="density")
    ax.loglog(f[1:], P[1:], lw=1.2, label=labels[k])
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("PSD (Hz²/Hz)")
ax.set_title("D  V1 population-rate PSD")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)

fig.tight_layout()
p = os.path.join(OUT, "compare_32area_w.png")
fig.savefig(p, dpi=170, bbox_inches="tight")
print("saved", p)

print(f"\n{'area':6s} " + " ".join(f"{l:>9s}" for l in labels))
for a in sorted(areas, key=lambda a: -res[-1][0][a]):
    print(f"{a:6s} " + " ".join(f"{res[k][0][a]:9.2f}" for k in range(len(res))))

N_all = sum(nn[a][p] for a in areas for p in pops)
for k in range(len(res)):
    wm = sum(nn[a][p] * res[k][1][a].get(p, 0) for a in areas for p in pops) / N_all
    print(f"{labels[k]}: 全局加权均值 {wm:.2f} Hz")
