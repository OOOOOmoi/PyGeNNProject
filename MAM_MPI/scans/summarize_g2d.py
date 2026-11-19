#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总：工作点统计 + 3396 与 balance 在同一 0.02 网格上的跳变对比。"""
import os, json, glob, subprocess
import numpy as np

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
OUT = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/g2d_scan"
DATA_B = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
DATA_3 = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/custom_Data_Model_3396.json"
DUR_S = 0.5
GRID = [round(0.20 + 0.02 * i, 2) for i in range(16)]
POPS = ["V4", "S4", "E4", "P4"]
nnB = json.load(open(DATA_B))["neuron_numbers"]["V1"]
pops17 = json.load(open(DATA_B))["population_list"]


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


print("=== 工作点（[0.2,0.5] 网格平均，Hz）===")
print(f"{'g':>5s} {'V4':>8s} {'S4':>8s} {'E4':>8s} {'P4':>8s} {'加权均值':>10s}")
for g in ["-16", "-8", "-4"]:
    z = np.load(os.path.join(OUT, f"rates_g{g}.npz"))
    row = []
    for p in POPS:
        row.append(float(np.nanmean(z[p])))
    wsum = sum(nnB[p] * np.nanmean(z[p]) for p in pops17)
    wmean = wsum / sum(nnB[p] for p in pops17)
    print(f"{g:>5s} " + "".join(f"{v:8.2f}" for v in row) + f" {wmean:10.2f}")

print("\n=== 同网格（0.02 步长）最大相邻跳变倍数 ===")
print(f"{'sst':>5s} {'pop':>4s} {'3396':>8s} {'bal g=-16':>10s} {'bal g=-8':>9s} {'bal g=-4':>9s}")
nn3 = json.load(open(DATA_3))["neuron_numbers"]["V1"]


def curve3396(sst):
    out = {p: [] for p in POPS}
    for v in GRID:
        d = os.path.join(BASE, f"spike_0.5s_AreaNum1_ext0.02_vipext{v:g}_sstext{sst:g}_GPU1")
        c = wc_rates(d) if os.path.isdir(d) else {}
        for p in POPS:
            out[p].append(c.get(p, 0) / nn3[p] / DUR_S if c else np.nan)
    return {p: np.array(out[p]) for p in POPS}


def ratio_curve(r, eps=0.02):
    a = np.maximum(r[1:], eps); b = np.maximum(r[:-1], eps)
    return float(np.nanmax(np.maximum(a / b, b / a)))


for sst in [0.3, 0.34]:
    c3 = curve3396(sst)
    for p in ["V4", "S4"]:
        line = f"{sst:5.2f} {p:>4s} {ratio_curve(c3[p]):8.1f}"
        for g in ["-16", "-8", "-4"]:
            z = np.load(os.path.join(OUT, f"rates_g{g}.npz"))
            j = GRID.index(round(sst, 2))
            line += f" {ratio_curve(z[p][:, j]):9.2f}"
        print(line)
