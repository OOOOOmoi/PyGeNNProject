#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 E23 分层放大扫描：g=-10, vip/sst=1, e23ee ∈ {1,2,4,8}，10 s。"""
import os, glob, json, subprocess, sys
import numpy as np

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
DATA = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
DUR = 10.0
d = json.load(open(DATA))
nn = d["neuron_numbers"]["V1"]
pops = d["population_list"]


def rates(sdir):
    files = glob.glob(os.path.join(sdir, "V1", "V1_*_spikes.csv"))
    if not files:
        return {}
    out = subprocess.check_output(["wc", "-l"] + files).decode()
    res = {}
    for line in out.strip().split("\n"):
        n, path = line.strip().split(None, 1)
        p = os.path.basename(path).replace("V1_", "").replace("_spikes.csv", "")
        res[p] = (max(int(n) - 1, 0)) / nn[p] / DUR
    return res


flt = sys.argv[1] if len(sys.argv) > 1 else ""
PAT = (sys.argv[2] if len(sys.argv) > 2
       else "spike_10.0s_AreaNum1_ext0.02_balancedjson_g-10*_GPU1")
dirs = sorted(glob.glob(os.path.join(BASE, PAT)))
if flt:
    dirs = [x for x in dirs if flt in os.path.basename(x)]
if not dirs:
    raise SystemExit("没有找到匹配的 g=-10 输出")

def label_of(path):
    b = os.path.basename(path)
    parts = []
    if "vipext" in b:
        parts.append("v" + b.split("vipext")[1].split("_")[0])
    if "_e23ext" in b:
        parts.append("e" + b.split("_e23ext")[1].split("_")[0])
    return "/".join(parts) if parts else "base"

labels, data = [], []
for x in dirs:
    labels.append(label_of(x)); data.append(rates(x))

print("config   " + "".join(f"{l:>12s}" for l in labels))
rows = ["E23", "E4", "E5", "E6", "P23", "P4", "P5", "P6", "S23", "S4", "S5", "S6",
        "V23", "V4", "V5", "V6", "H1"]
for p in rows:
    print(f"{p:8s} " + "".join(f"{d.get(p, float('nan')):12.2f}" for d in data))

N = sum(nn[p] for p in pops)
print("\n加权均值 " + "".join(
    f"{sum(nn[p]*d.get(p,0) for p in pops)/N:12.2f}" for d in data))
print("E 合计   " + "".join(
    f"{sum(nn[p]*d.get(p,0) for p in ['E23','E4','E5','E6'])/sum(nn[p] for p in ['E23','E4','E5','E6']):10.2f}"
    for d in data))
print("总 spike " + "".join(
    f"{sum(d.get(p,0)*nn[p]*DUR for p in pops):12.0f}" for d in data))
