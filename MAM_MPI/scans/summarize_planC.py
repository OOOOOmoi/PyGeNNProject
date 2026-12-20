#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""方案 C 汇总：w x wi 细网格 (w 0-0.12 步长 0.01, wi 0-0.08 步长 0.01) 的率与 CV。"""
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
KEY = ["V1", "V2", "MT", "V4"]
DUR, BURN = 1.5, 0.5
EP = ["E23", "E4", "E5", "E6"]
WS = [round(0.01 * i, 2) for i in range(0, 13)]   # 0.00 .. 0.12
WIS = [round(0.01 * i, 2) for i in range(0, 9)]    # 0.00 .. 0.08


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
for s in sorted(glob.glob(os.path.join(M, "output/spike/spike_1.5s_AreaNum8_*cgb4_w*_wi*"))):
    b = os.path.basename(s)
    m = re.search(r"cgb4_w([\d.]+)_wi([\d.]+)_", b)
    if not m:
        continue
    w, wi = round(float(m.group(1)), 2), round(float(m.group(2)), 2)
    r, cv, pr = {}, {}, {}
    for a in KEY:
        r[a], cv[a], pr[a] = stats(s, a)
    rows[(w, wi)] = (r, cv, pr)

print(f"已找到 {len(rows)}/{len(WS)*len(WIS)} 组\n")

print("=== V1 rate (Hz) : 行 w, 列 wi ===")
print("  w \\ wi " + "".join(f"{wi:8.2f}" for wi in WIS))
for w in WS:
    line = f"{w:7.2f} "
    for wi in WIS:
        if (w, wi) in rows:
            line += f"{rows[(w, wi)][0]['V1']:8.2f}"
        else:
            line += "       -"
    print(line)

print("\n=== V1 CV (100 个 100 ms 箱中的前 10 个) ===")
print("  w \\ wi " + "".join(f"{wi:8.3f}" for wi in WIS))
for w in WS:
    line = f"{w:7.2f} "
    for wi in WIS:
        if (w, wi) in rows:
            line += f"{rows[(w, wi)][1]['V1']:8.3f}"
        else:
            line += "       -"
    print(line)

print("\n=== V1 E 层加权率 (Hz) ===")
print("  w \\ wi " + "".join(f"{wi:8.2f}" for wi in WIS))
for w in WS:
    line = f"{w:7.2f} "
    for wi in WIS:
        if (w, wi) in rows:
            pr = rows[(w, wi)][2]["V1"]
            val = sum(nn["V1"][p] * pr[p] for p in EP) / sum(nn["V1"][p] for p in EP)
            line += f"{val:8.2f}"
        else:
            line += "       -"
    print(line)

print("\n=== 低 CV 且 E 层存活 的点 (CV_V1 < 0.05 且 E23>0.5) ===")
any_found = False
for w in WS:
    for wi in WIS:
        if (w, wi) not in rows:
            continue
        r, cv, pr = rows[(w, wi)]
        v = pr["V1"]
        if cv["V1"] < 0.05 and v["E23"] > 0.5:
            any_found = True
            print(f"  w={w:.2f} wi={wi:.2f}  V1={r['V1']:.2f} CV={cv['V1']:.4f}  "
                  + " ".join(f"{p}={v[p]:.2f}" for p in EP))
if not any_found:
    print("  无")

# 存 CSV 供画图
out_csv = os.path.join(M, "output/ext_cal/planC_grid.csv")
with open(out_csv, "w") as f:
    f.write("w,wi," + ",".join(f"V1_{k}" for k in ["rate", "cv", "E23", "E4", "E5", "E6", "E6_w"])
            + ",V2_rate,V2_cv,MT_rate,MT_cv,V4_rate,V4_cv\n")
    for (w, wi), (r, cv, pr) in sorted(rows.items()):
        v = pr["V1"]
        e6w = sum(nn["V1"][p] * v[p] for p in EP) / sum(nn["V1"][p] for p in EP)
        f.write(f"{w},{wi},{r['V1']:.4f},{cv['V1']:.5f},{v['E23']:.4f},{v['E4']:.4f},"
                f"{v['E5']:.4f},{v['E6']:.4f},{e6w:.4f},{r['V2']:.4f},{cv['V2']:.5f},"
                f"{r['MT']:.4f},{cv['MT']:.5f},{r['V4']:.4f},{cv['V4']:.5f}\n")
print("\nsaved", out_csv)
