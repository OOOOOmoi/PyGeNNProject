#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""方案 B2 汇总：二维扫描 w x wi 下各探针区率与 CV，以及 V1 的 E 层与最高 I 群体。"""
import os
import re
import json
import glob

import numpy as np

M = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
d = json.load(open("/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/"
                   "default_Data_Model__balanced_1.0mm2_ccfix.json"))
nn = d["neuron_numbers"]
pops = d["population_list"]
AREAS = d["area_list"][:8]
KEY = ["V1", "V2", "MT", "V4"]
DUR, BURN = 1.5, 0.5
EP = ["E23", "E4", "E5", "E6"]
WPAT = ["0.1", "0.2", "0.3", "0.5"]
WIPAT = ["0.05", "0.1", "0.15", "0.25"]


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


rows = {}
for s in sorted(glob.glob(os.path.join(M, "output/spike/spike_1.5s_AreaNum8_*cgb2_w*_wi*"))):
    b = os.path.basename(s)
    mw = re.search(r"cgb2_w([\d.]+)_wi([\d.]+)_", b)
    if not mw:
        continue
    w, wi = float(mw.group(1)), float(mw.group(2))
    r, cv, pr = {}, {}, {}
    for a in AREAS:
        r[a], cv[a], pr[a] = stats(s, a)
    rows[(w, wi)] = (r, cv, pr)

print(f"已找到 {len(rows)}/16 组\n")
hdr = (f"{'w':>5s} {'wi':>5s} " + " ".join(f"{k:>7s}{k+'_CV':>8s}" for k in KEY)
       + "   | V1_E: " + " ".join(f"{p:>6s}" for p in EP) + "   maxI@V1")
print(hdr)
print("-" * len(hdr))
for w in [float(x) for x in WPAT]:
    for wi in [float(x) for x in WIPAT]:
        if (w, wi) not in rows:
            print(f"{w:5.2f} {wi:5.2f}   <缺失>")
            continue
        r, cv, pr = rows[(w, wi)]
        v = pr["V1"]
        inh = {p: v[p] for p in pops if p[0] in ("P", "S", "V", "H")}
        mx = max(inh, key=inh.get)
        print(f"{w:5.2f} {wi:5.2f} " + " ".join(f"{r[k]:7.2f}{cv[k]:8.3f}" for k in KEY)
              + "   |       " + " ".join(f"{v[p]:6.2f}" for p in EP)
              + f"   {mx}={inh[mx]:.1f}")
    print()

# 候选点：V1 在 3-7 Hz 且四层 E 都存活（>0.5 Hz）
print("候选点 (V1 3-7 Hz 且 E23/E4/E5/E6 全部 >0.5 Hz):")
found = False
for (w, wi), (r, cv, pr) in sorted(rows.items()):
    v = pr["V1"]
    if 3.0 <= r["V1"] <= 7.0 and all(v[p] > 0.5 for p in EP):
        found = True
        print(f"  w={w:g} wi={wi:g}  V1={r['V1']:.2f} Hz CV={cv['V1']:.3f}  "
              + " ".join(f"{p}={v[p]:.2f}" for p in EP))
if not found:
    print("  无")
