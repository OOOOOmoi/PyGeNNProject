#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 3396 基线（未平衡）与 balance 数据在 sst=0.30/0.35 行的 vip 曲线。

3396 的历史扫描为 vip 0.01 步长（0.20~0.50），balance 本次为 0.02 步长。
"""
import os, json, glob, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
OUT = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/g2d_scan"
DATA_B = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
DATA_3 = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/custom_Data_Model_3396.json"
DUR_S = 0.5
POPS = ["V4", "S4", "E4", "P4"]


def wc_rates(sdir):
    files = glob.glob(os.path.join(sdir, "V1", "V1_*_spikes.csv"))
    if not files:
        return {}
    out = subprocess.check_output(["wc", "-l"] + files).decode()
    res = {}
    for line in out.strip().split("\n"):
        n, path = line.strip().split(None, 1)
        pop = os.path.basename(path).replace("V1_", "").replace("_spikes.csv", "")
        res[pop] = max(int(n) - 1, 0)
    return res


def scan_3396(sst):
    nn = json.load(open(DATA_3))["neuron_numbers"]["V1"]
    vs, rr = [], {p: [] for p in POPS}
    for d in glob.glob(os.path.join(BASE, f"spike_0.5s_AreaNum1_ext0.02_vipext*_sstext{sst}_GPU1")):
        if "balancedjson" in d:
            continue
        v = float(os.path.basename(d).split("vipext")[1].split("_sstext")[0])
        if not (0.19 <= v <= 0.51):
            continue
        c = wc_rates(d)
        if not c:
            continue
        vs.append(v)
        for p in POPS:
            rr[p].append(c.get(p, 0) / nn[p] / DUR_S)
    order = np.argsort(vs)
    return np.array(vs)[order], {p: np.array(rr[p])[order] for p in POPS}


def scan_balance(g, sst):
    nn = json.load(open(DATA_B))["neuron_numbers"]["V1"]
    vs = [round(0.20 + 0.02 * i, 2) for i in range(16)]
    rr = {p: [] for p in POPS}
    for v in vs:
        gs = "" if g == -16 else f"_g{g:g}"
        d = os.path.join(BASE, f"spike_0.5s_AreaNum1_ext0.02_vipext{v:g}_sstext{sst:g}_balancedjson{gs}_GPU1")
        c = wc_rates(d) if os.path.isdir(d) else {}
        for p in POPS:
            rr[p].append(c.get(p, 0) / nn[p] / DUR_S if c else np.nan)
    return np.array(vs), {p: np.array(rr[p]) for p in POPS}


fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for col, sst in enumerate([0.3, 0.34]):
    v3, r3 = scan_3396(sst)
    for row, p in enumerate(["V4", "S4"]):
        ax = axes[row, col]
        ax.plot(v3, r3[p], "o-", ms=3, color="tab:red", label="3396 (unbalanced)")
        for g, ls in [(-16, "-"), (-8, "--"), (-4, ":")]:
            vb, rb = scan_balance(g, sst)
            ax.plot(vb, rb[p], marker="s", ms=3, ls=ls, color="tab:blue" if g == -16 else ("tab:green" if g == -8 else "tab:purple"),
                    label=f"balance g={g}")
        ax.set_yscale("log")
        ax.set_title(f"{p}   sst-ext={sst}")
        ax.set_ylabel("rate (Hz)")
        ax.grid(alpha=0.3)
        if row == 0 and col == 0:
            ax.legend(fontsize=7)
        if row == 1:
            ax.set_xlabel("vip-ext-scale")
fig.suptitle("phase transition: 3396 (sharp) vs balanced data (smooth)", y=1.0)
fig.tight_layout()
out = os.path.join(OUT, "compare_3396_vs_balance.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("saved", out)

# 数值：最大相邻跳变倍数
print("\n=== max adjacent ratio (vip 0.2-0.5) ===")
for sst in [0.3, 0.34]:
    v3, r3 = scan_3396(sst)
    for p in ["V4", "S4"]:
        a = np.maximum(r3[p][1:], 0.02); b = np.maximum(r3[p][:-1], 0.02)
        ratio3 = np.nanmax(np.maximum(a / b, b / a))
        print(f"sst={sst} {p} 3396: {ratio3:.1f}x", end="   ")
    for g in [-16, -8, -4]:
        vb, rb = scan_balance(g, sst)
        for p in ["V4", "S4"]:
            a = np.maximum(rb[p][1:], 0.02); b = np.maximum(rb[p][:-1], 0.02)
            ratio = np.nanmax(np.maximum(a / b, b / a))
            print(f"bal g={g} {p}: {ratio:.2f}x", end="  ")
        print()
