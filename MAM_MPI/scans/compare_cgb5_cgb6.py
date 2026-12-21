#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比两个 32 区 5 s 运行：w=0.11/wi=0.04 (cgb5) vs w=0/wi=0 (cgb6)。"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
d = json.load(open("/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/"
                   "default_Data_Model__balanced_1.0mm2_ccfix.json"))
nn = d["neuron_numbers"]
pops = d["population_list"]
areas = d["area_list"]

BASE = os.path.join(M, "output/spike")
DIRS = {
    "w011": "spike_5.0s_AreaNum32_ext0.02_balancedjson_cgb5_w0.11_wi0.04_extcal_GPU10",
    "vac":  "spike_5.0s_AreaNum32_ext0.02_balancedjson_cgb6_w0_wi0_extcal_GPU10",
}


def load_spikes(sdir, area):
    """返回 {pop: (t, ids)}"""
    out = {}
    for p in pops:
        f = os.path.join(sdir, area, f"{area}_{p}_spikes.csv")
        if not os.path.exists(f) or nn[area][p] == 0:
            out[p] = None
            continue
        a = np.loadtxt(f, delimiter=",", skiprows=1)
        out[p] = a if a.size else None
    return out


def area_series(sp, area, t0=0.0, t1=5.0):
    N = sum(nn[area][p] for p in pops)
    h = np.zeros(5000)
    for p, a in sp.items():
        if a is None:
            continue
        np.add.at(h, np.clip(np.floor(a[:, 0]).astype(int), 0, 4999), 1.0)
    i0, i1 = int(t0 * 1000), int(t1 * 1000)
    seg = h[i0:i1]
    return seg.sum() / N / (t1 - t0), h


def pop_rates(sp, area, t0=1.5, t1=5.0):
    out = {}
    for p, a in sp.items():
        if a is None:
            out[p] = 0.0
            continue
        n = int(np.count_nonzero((a[:, 0] >= t0 * 1000) & (a[:, 0] < t1 * 1000)))
        out[p] = n / nn[area][p] / (t1 - t0)
    return out


res = {}
for k, sd in DIRS.items():
    sdir = os.path.join(BASE, sd)
    sp_v1 = load_spikes(sdir, "V1")
    r_area = {}
    for a in areas:
        sp = load_spikes(sdir, a)
        r, _ = area_series(sp, a, 0.5, 5.0)
        r_area[a] = r
    pr = pop_rates(sp_v1, "V1")
    _, h = area_series(sp_v1, "V1")
    c = h.reshape(-1, 100).sum(1) / sum(nn["V1"][p] for p in pops) / 0.1
    res[k] = dict(area=r_area, v1_pop=pr, v1_curve=c.tolist())

# 稳态 CV（1.5 s 之后）
cv = {}
for k in DIRS:
    c = np.array(res[k]["v1_curve"])[15:]
    cv[k] = float(c.std() / c.mean())
res["cv"] = cv
json.dump(res, open(os.path.join(M, "output/ext_cal/compare_32area_vac_vs_w011.json"), "w"), indent=1)

# ---- 画图 ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# A: 32 区率散点
ax = axes[0, 0]
xa = np.array([res["vac"]["area"][a] for a in areas])
ya = np.array([res["w011"]["area"][a] for a in areas])
ax.scatter(xa, ya, s=18, c="tab:blue")
lim = max(xa.max(), ya.max()) * 1.15
ax.plot([0, lim], [0, lim], "k--", lw=1)
for a in ["MDP", "46", "CITv", "V1", "V2", "MT", "V4"]:
    ax.annotate(a, (res["vac"]["area"][a], res["w011"]["area"][a]), fontsize=8,
                xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("w=0, wi=0  (Hz)")
ax.set_ylabel("w=0.11, wi=0.04  (Hz)")
ax.set_title("A  32-area rate: vacuum vs baseline")
ax.grid(alpha=0.3)

# B: V1 逐群体
ax = axes[0, 1]
pv = np.array([res["vac"]["v1_pop"][p] for p in pops])
pw = np.array([res["w011"]["v1_pop"][p] for p in pops])
x = np.arange(len(pops))
ax.bar(x - 0.2, pv, 0.4, label="w=0, wi=0", color="tab:gray")
ax.bar(x + 0.2, pw, 0.4, label="w=0.11, wi=0.04", color="tab:orange")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(pops, rotation=60, ha="right", fontsize=8)
ax.set_ylabel("rate (Hz, steady 1.5-5 s)")
ax.set_title("B  V1 per-population rate")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

# C: V1 时间曲线
ax = axes[1, 0]
t = np.arange(50) * 0.1
ax.plot(t, res["w011"]["v1_curve"], label="w=0.11, wi=0.04", color="tab:orange")
ax.plot(t, res["vac"]["v1_curve"], label="w=0, wi=0", color="tab:gray")
ax.set_xlabel("time (s)")
ax.set_ylabel("V1 rate (Hz, 100 ms bins)")
ax.set_title("C  V1 rate time course (5 s)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# D: 32 区柱状（按 w011 排序）
ax = axes[1, 1]
order = sorted(areas, key=lambda a: res["w011"]["area"][a])
x = np.arange(len(order))
ax.barh(x - 0.2, [res["vac"]["area"][a] for a in order], 0.4, label="w=0, wi=0", color="tab:gray")
ax.barh(x + 0.2, [res["w011"]["area"][a] for a in order], 0.4, label="w=0.11, wi=0.04", color="tab:orange")
ax.set_yticks(x)
ax.set_yticklabels(order, fontsize=6)
ax.set_xscale("log")
ax.set_xlabel("rate (Hz, 0.5-5 s, log)")
ax.set_title("D  32 areas")
ax.legend(fontsize=8)

fig.suptitle("32-area 5 s: vacuum (w=0, wi=0) vs w=0.11/wi=0.04", fontsize=12)
fig.tight_layout()
out = os.path.join(M, "output/ext_cal/compare_32area_vac_vs_w011.png")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
print("V1 steady CV:", cv)
