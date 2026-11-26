#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""复核标定结果：读取 10 s 仿真输出，与目标率、pvc5 统计对比并作图。

用法: python scans/verify_extcal.py <spike_dir> [<spike_dir> ...]
"""
import os
import sys
import json
import glob
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
OUT = os.path.join(ROOT, "output/ext_cal")
DUR = 10.0
BURN = 0.5
EXP = dict(mean=4.72, median=3.23, p90=10.9)

with open(os.path.join(PARENT, DATA)) as f:
    d = json.load(f)
nn = d["neuron_numbers"]["V1"]
pops = d["population_list"]
N = sum(nn[p] for p in pops)

TARGET = {
    "E23": 2.2, "E4": 6.0, "E5": 4.5, "E6": 3.5,
    "P23": 12.0, "P4": 14.0, "P5": 12.0, "P6": 10.0,
    "S23": 3.0, "S4": 4.0, "S5": 3.5, "S6": 3.5,
    "V23": 6.0, "V4": 6.0, "V5": 6.0, "V6": 6.0,
    "H1": 3.0,
}


def rates(sdir):
    res = {}
    for p in pops:
        f = os.path.join(sdir, "V1", f"V1_{p}_spikes.csv")
        if not os.path.exists(f):
            res[p] = 0.0
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            res[p] = 0.0
            continue
        t = arr[:, 0] if arr.ndim > 1 else arr
        res[p] = int(np.count_nonzero(t >= BURN * 1000.0)) / nn[p] / (DUR - BURN)
    return res


dirs = sys.argv[1:]
if not dirs:
    dirs = sorted(glob.glob(os.path.join(ROOT, "output/spike/spike_10.0s_*extcal*")),
                  key=os.path.getmtime)[-1:]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
x = np.arange(len(pops))
w = 0.38

for k, sdir in enumerate(dirs):
    r = rates(sdir)
    wm = sum(nn[p] * r[p] for p in pops) / N
    print(f"\n=== {os.path.basename(sdir)}")
    print(f"加权均值 {wm:.2f} Hz（实验 {EXP['mean']}）")
    print(f"{'pop':5s} {'obs':>8s} {'target':>8s} {'ratio':>7s}")
    for p in pops:
        print(f"{p:5s} {r[p]:8.2f} {TARGET[p]:8.1f} {r[p]/TARGET[p]:7.2f}")
    print(f"目标加权均值 {sum(nn[p]*TARGET[p] for p in pops)/N:.2f} Hz")

    ax = axes[0]
    ax.bar(x - w / 2, [r[p] for p in pops], w, label="simulated", color="tab:blue")
    ax.bar(x + w / 2, [TARGET[p] for p in pops], w, label="target", color="tab:orange", alpha=0.85)
    ax.axhline(EXP["mean"], color="black", ls="--", lw=1.2, label=f"pvc5 mean {EXP['mean']}")
    ax.axhline(EXP["p90"], color="gray", ls=":", lw=1.2, label=f"pvc5 p90 {EXP['p90']}")
    ax.set_xticks(x)
    ax.set_xticklabels(pops, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("rate (Hz)")
    ax.set_title("A  simulated vs target", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)

    ax2 = axes[1]
    ratio = [r[p] / TARGET[p] for p in pops]
    cols = ["tab:red" if p[0] == "E" else "tab:blue" if p[0] == "P"
            else "tab:green" if p[0] == "S" else "tab:purple" for p in pops]
    ax2.bar(x, ratio, color=cols)
    ax2.axhline(1.0, color="black", lw=1.2)
    ax2.axhspan(0.7, 1.3, color="gray", alpha=0.15, label="target band 0.7-1.3")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pops, rotation=60, ha="right", fontsize=8)
    ax2.set_ylabel("simulated / target")
    ax2.set_title(f"B  deviation  (mean={wm:.2f} Hz vs pvc5 {EXP['mean']})", fontsize=9)
    ax2.grid(alpha=0.3, axis="y", which="both")
    ax2.legend(fontsize=7)

fig.tight_layout()
p = os.path.join(OUT, "verify_extcal.png")
fig.savefig(p, dpi=170, bbox_inches="tight")
print("\nsaved", p)
