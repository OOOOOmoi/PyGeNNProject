import os
import sys
import json
import glob

import numpy as np

PARENT = "/home/yangjinhao/PyGeNNProject"
ROOT = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"

d = json.load(open(os.path.join(PARENT, DATA)))
pops = d["population_list"]
nn = d["neuron_numbers"]["V1"]
N = sum(nn[p] for p in pops)


def cv_of(sdir):
    dur = float(os.path.basename(sdir).split("s_")[0].replace("spike_", ""))
    burn = 0.5
    n = int(dur * 1000)
    h = np.zeros(n)
    for p in pops:
        f = os.path.join(sdir, "V1", f"V1_{p}_spikes.csv")
        if not os.path.exists(f):
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            continue
        t = arr[:, 0] if arr.ndim > 1 else arr
        np.add.at(h, np.clip(np.floor(t).astype(int), 0, n - 1), 1.0)
    h = h[int(burn * 1000):]
    c = h.reshape(-1, 100).sum(1) / N / 0.1
    return c.mean(), c.std(), c.std() / c.mean()


def cv49(sdir, ndraw=10, nsel=49, seed=1):
    """按群体规模抽 49 个神经元，重复 ndraw 次取平均曲线，再算 CV（与 pvc5 同口径）。"""
    dur = float(os.path.basename(sdir).split("s_")[0].replace("spike_", ""))
    n = int(dur * 1000)
    rng = np.random.default_rng(seed)
    # 一次性读入并按神经元 ID 建立稀疏列表
    spikes = {}
    for p in pops:
        f = os.path.join(sdir, "V1", f"V1_{p}_spikes.csv")
        if not os.path.exists(f) or nn[p] == 0:
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            spikes[p] = (np.array([]), np.array([], dtype=int))
            continue
        t = arr[:, 0] if arr.ndim > 1 else arr
        ids = arr[:, 1].astype(int) if arr.ndim > 1 else np.zeros(t.size, dtype=int)
        spikes[p] = (t, ids)
    alloc, rem = {}, []
    for p in pops:
        q = nsel * nn[p] / N
        alloc[p] = int(q)
        rem.append((q - int(q), p))
    for _, p in sorted(rem, reverse=True)[: nsel - sum(alloc.values())]:
        alloc[p] += 1
    curves = []
    for _ in range(ndraw):
        h = np.zeros(n)
        for p, (t, ids) in spikes.items():
            if alloc.get(p, 0) <= 0 or t.size == 0:
                continue
            sel = rng.choice(nn[p], alloc[p], replace=False)
            m = np.isin(ids, sel)
            np.add.at(h, np.clip(np.floor(t[m]).astype(int), 0, n - 1), 1.0)
        h = h[int(0.5 * 1000):]
        curves.append(h.reshape(-1, 100).sum(1) / nsel / 0.1)
    c = np.mean(curves, axis=0)
    return c.mean(), c.std(), c.std() / c.mean()


for s in sys.argv[1:]:
    m, sd, cv = cv_of(s)
    m49, sd49, cv49v = cv49(s)
    b = os.path.basename(s.rstrip("/"))
    tag = b.replace("spike_", "")[:52]
    print(f"{tag:54s} pop: {m:6.2f} Hz CV={cv:.3f} | 49-sample: {m49:6.2f} Hz CV={cv49v:.3f}")
