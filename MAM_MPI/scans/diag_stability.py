#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对指定输出目录做稳定性诊断：17 群体放电率、加权均值、100 ms 时间曲线的 CV。

用法: python diag_stability.py <dir1> [dir2 ...]
"""
import os, sys, json, glob
import numpy as np

DATA = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
DUR, BIN = 10.0, 0.1
d = json.load(open(DATA))
nn = d["neuron_numbers"]["V1"]
pops = d["population_list"]
N = sum(nn[p] for p in pops)


def load(sdir):
    out = {}
    for p in pops:
        f = os.path.join(sdir, "V1", f"V1_{p}_spikes.csv")
        if not os.path.exists(f):
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            out[p] = np.array([])
        else:
            out[p] = arr[:, 0] if arr.ndim > 1 else arr
    return out


def report(sdir):
    sp = load(sdir)
    if not sp:
        print("  (无数据)")
        return
    rates = {p: len(t) / nn[p] / DUR for p, t in sp.items()}
    wmean = sum(nn[p] * rates.get(p, 0) for p in pops) / N
    edges = np.arange(0, DUR * 1000 + BIN * 500, BIN * 1000)  # ms
    allt = np.concatenate([t for t in sp.values() if len(t)])
    h, _ = np.histogram(allt, bins=edges)
    curve = h / N / BIN
    print(f"  加权均值 {wmean:6.2f} Hz | 全局 100ms 曲线 mean {curve.mean():6.2f} "
          f"std {curve.std():5.2f} CV {curve.std()/curve.mean():5.3f} "
          f"min {curve.min():5.2f} max {curve.max():5.2f}")
    print(f"  总 spike {allt.size:,} | 首 0.5 s 均值 {curve[:5].mean():6.2f} "
          f"| 后 9.5 s 均值 {curve[5:].mean():6.2f} (瞬态比 {curve[:5].mean()/max(curve[5:].mean(),1e-9):.2f})")
    key = ["E23", "E4", "E5", "E6", "P23", "P4", "S4", "S5", "S6", "V4", "V5", "V6", "H1"]
    print("  " + "  ".join(f"{p}={rates.get(p,float('nan')):.2f}" for p in key))


for s in sys.argv[1:]:
    print(os.path.basename(s.rstrip("/")))
    report(s)
