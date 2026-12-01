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


for s in sys.argv[1:]:
    m, sd, cv = cv_of(s)
    b = os.path.basename(s.rstrip("/"))
    tag = b.split("g-20_")[1].replace("_extcal_GPU10", "") if "g-20_" in b else b
    print(f"{tag:28s} mean={m:6.2f} Hz  std={sd:5.2f}  CV={cv:.3f}")
