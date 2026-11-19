#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""补充线扫描分析：sst-ext=0.35 固定，vip-ext 0.20→1.60，g ∈ {-16,-8,-4}。"""
import os, json, glob, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
OUT = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/g2d_scan"
DATA = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
DUR_S = 0.5
POPS = ["V4", "S4", "E4", "P4", "V23", "S23"]
nn = json.load(open(DATA))["neuron_numbers"]["V1"]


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


def collect(g):
    vs, rr = [], {p: [] for p in POPS}
    pat = os.path.join(BASE, "spike_0.5s_AreaNum1_ext0.02_vipext*_sstext0.35_balancedjson*_GPU1")
    for d in glob.glob(pat):
        b = os.path.basename(d)
        gs = "_g-8" if "_g-8" in b else ("_g-4" if "_g-4" in b else "")
        want = "" if g == -16 else f"_g{g:g}"
        if gs != want:
            continue
        v = float(b.split("vipext")[1].split("_sstext")[0])
        c = wc_rates(d)
        if not c:
            continue
        vs.append(v)
        for p in POPS:
            rr[p].append(c.get(p, 0) / nn[p] / DUR_S)
    o = np.argsort(vs)
    return np.array(vs)[o], {p: np.array(rr[p])[o] for p in POPS}


fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for g, color in [(-16, "tab:blue"), (-8, "tab:green"), (-4, "tab:purple")]:
    v, r = collect(g)
    print(f"g={g}: {len(v)} points, vip {v.min():.2f}-{v.max():.2f}")
    for ax, p in zip(axes, ["V4", "S4", "E4"]):
        ax.plot(v, r[p], "o-", ms=3, color=color, label=f"g={g}")
        for i in range(len(v) - 1):
            a, b = max(r[p][i], 0.02), max(r[p][i + 1], 0.02)
            q = max(a / b, b / a)
            if q > 2.0:
                print(f"   {p} jump {q:.1f}x at vip {v[i]:.2f}->{v[i+1]:.2f} ({r[p][i]:.2f}->{r[p][i+1]:.2f} Hz)")
for ax, p in zip(axes, ["V4", "S4", "E4"]):
    ax.set_yscale("log"); ax.set_xlabel("vip-ext-scale"); ax.set_ylabel("rate (Hz)")
    ax.set_title(f"{p}  (sst-ext=0.35)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.suptitle("supplementary vip line scan (balance data, ext=0.02)", y=1.02)
fig.tight_layout()
p = os.path.join(OUT, "vip_line_g.png")
fig.savefig(p, dpi=170, bbox_inches="tight")
print("saved", p)

# 数值表
print("\nvip   " + "".join(f"{('g'+str(g)+'_'+pp):>12s}" for g in [-16, -8, -4] for pp in ["V4", "S4"]))
data = {g: collect(g) for g in [-16, -8, -4]}
vref = data[-16][0]
for i, v in enumerate(vref):
    row = f"{v:4.2f}  "
    for g in [-16, -8, -4]:
        vg, rg = data[g]
        j = int(np.argmin(np.abs(vg - v)))
        row += f"{rg['V4'][j]:12.2f}{rg['S4'][j]:12.2f}"
    print(row)
