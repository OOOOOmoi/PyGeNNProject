#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 wi 扫描（AreaNum=8 探针：V1,V2,VP,V3,V3A,MT,V4t,V4）。

输出 V1 / V2 / MT / V4 的放电率，按 (w, wi) 排列。
用法: python scans/summarize_wiscan.py [--csv out.csv]
"""
import os
import re
import sys
import json
import glob

import numpy as np

M = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

d = json.load(open(os.path.join(PARENT, DATA)))
nn = d["neuron_numbers"]
pops = d["population_list"]
AREAS = d["area_list"][:8]          # AreaNum=8
KEY = ["V1", "V2", "MT", "V4"]
DUR = 1.5
BURN = 0.5

rows = []
for s in sorted(glob.glob(os.path.join(M, "output/spike/spike_1.5s_AreaNum8_*"))):
    b = os.path.basename(s)
    m = re.search(r"_s_w([\d.]+)_wi([\d.]+)_", b)
    if not m:
        continue
    w, wi = float(m.group(1)), float(m.group(2))
    rates = {}
    for a in AREAS:
        N = sum(nn[a][p] for p in pops)
        tot = 0
        for p in pops:
            f = os.path.join(s, a, a + "_" + p + "_spikes.csv")
            if not os.path.exists(f) or nn[a][p] == 0:
                continue
            arr = np.loadtxt(f, delimiter=",", skiprows=1)
            if arr.size:
                t = arr[:, 0] if arr.ndim > 1 else arr
                tot += int(np.count_nonzero(t >= BURN * 1000))
        rates[a] = tot / N / (DUR - BURN)
    rows.append((w, wi, rates))

rows.sort(key=lambda r: (r[0], r[1]))

print(f"探针区: {', '.join(AREAS)}   统计窗 {BURN}-{DUR}s")
print(f"{'w':>6s} {'wi':>6s} " + " ".join(f"{k:>8s}" for k in KEY)
      + f" {'V1/V1(wi=0)':>12s}")
base = {}
for w, wi, r in rows:
    if abs(wi) < 1e-9:
        base[w] = r
for w, wi, r in rows:
    ref = base.get(w, {}).get("V1", float("nan"))
    rel = r["V1"] / ref if ref and ref == ref else float("nan")
    print(f"{w:6.2f} {wi:6.2f} " + " ".join(f"{r[k]:8.2f}" for k in KEY)
          + f" {rel:12.2f}")

if "--csv" in sys.argv:
    out = sys.argv[sys.argv.index("--csv") + 1]
    with open(out, "w") as f:
        f.write("w,wi," + ",".join(AREAS) + "\n")
        for w, wi, r in rows:
            f.write(f"{w},{wi}," + ",".join(f"{r[a]:.4f}" for a in AREAS) + "\n")
    print("\nsaved", out)
