#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""32 区输出汇总：逐脑区/逐群体放电率、面积平均、异常标记。

用法: python scans/analyze_32area.py <spike_dir>
"""
import os
import sys
import json
import glob

import numpy as np

ROOT = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"

with open(os.path.join(PARENT, DATA)) as f:
    d = json.load(f)
nn = d["neuron_numbers"]
areas = d["area_list"]
pops = d["population_list"]

sdir = sys.argv[1] if len(sys.argv) > 1 else max(
    glob.glob(os.path.join(ROOT, "output/spike/spike_*AreaNum32*")), key=os.path.getmtime)
dur_s = float(os.path.basename(sdir).split("s_")[0].replace("spike_", ""))
burn = min(0.5, dur_s * 0.25)
win = dur_s - burn

print(f"目录 {os.path.basename(sdir)}  时长 {dur_s}s  统计窗 [{burn}, {dur_s}] s")

area_rate, area_spikes, pop_rates = {}, {}, {p: [] for p in pops}
missing = []
for a in areas:
    tot_n = sum(nn[a][p] for p in pops)
    sp = 0
    for p in pops:
        f = os.path.join(sdir, a, f"{a}_{p}_spikes.csv")
        n_sp = 0
        if os.path.exists(f):
            arr = np.loadtxt(f, delimiter=",", skiprows=1)
            if arr.size:
                t = arr[:, 0] if arr.ndim > 1 else arr
                n_sp = int(np.count_nonzero(t >= burn * 1000.0))
        elif nn[a][p] > 0:
            missing.append(f"{a}/{p}")
        r = n_sp / nn[a][p] / win if nn[a][p] > 0 else 0.0
        pop_rates[p].append((a, r))
        sp += n_sp
    area_rate[a] = sp / tot_n / win
    area_spikes[a] = sp

N_all = sum(nn[a][p] for a in areas for p in pops)
wmean = sum(nn[a][p] * r for p in pops for a, r in pop_rates[p]) / N_all

print(f"\n总神经元 {N_all:,} | 总 spike {sum(area_spikes.values()):,} | 全局加权均值 {wmean:.2f} Hz")
if missing:
    print(f"缺失文件 {len(missing)} 个（多为该区无此群体）: {missing[:5]} ...")

print("\n=== 逐脑区（按率排序）===")
print(f"{'area':6s} {'N':>7s} {'rate':>8s} {'spikes':>10s}")
for a, r in sorted(area_rate.items(), key=lambda x: -x[1]):
    print(f"{a:6s} {int(sum(nn[a][p] for p in pops)):7d} {r:8.2f} {area_spikes[a]:10d}")

print("\n=== 逐群体（跨区中位数 / 范围）===")
print(f"{'pop':5s} {'median':>8s} {'min':>8s} {'max':>8s} {'V1':>8s}")
for p in pops:
    v = np.array([r for _, r in pop_rates[p]])
    v1 = dict(pop_rates[p]).get("V1", float("nan"))
    print(f"{p:5s} {np.median(v):8.2f} {v.min():8.2f} {v.max():8.2f} {v1:8.2f}")

out = os.path.join(ROOT, "output", "ext_cal", "summary32.json")
json.dump(dict(dir=os.path.basename(sdir), dur_s=dur_s, weighted_mean=wmean,
               area_rate=area_rate, area_spikes=area_spikes,
               pop_rate={p: dict(pop_rates[p]) for p in pops}),
          open(out, "w"), indent=1)
print("\nsaved", out)
