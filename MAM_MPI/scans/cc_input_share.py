#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""拆解 V1 各群体的兴奋性输入来源（区内 / 跨区），用于解释 w 的有效性。"""
import json
import os

PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2_ccfix.json"
SUM = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/ext_cal/summary32.json"

d = json.load(open(os.path.join(PARENT, DATA)))
pops, areas = d["population_list"], d["area_list"]
nn, sn = d["neuron_numbers"], d["synapses"]
rates = json.load(open(SUM))["pop_rate"]        # {pop: {area: rate}}

import sys
A = sys.argv[1] if len(sys.argv) > 1 else "V1"
print(f"{'target':6s} {'intra_exc':>10s} {'cc_exc':>10s} {'cc%':>6s} "
      f"{'intra_inh':>10s} {'cc_inh':>10s} {'cc%':>6s}")
for tp in pops:
    ie = ce = ii = ci = 0.0
    for sa in areas:
        for sp in pops:
            try:
                indeg = sn[A][tp][sa][sp] / nn[A][tp]
            except KeyError:
                continue
            if indeg == 0:
                continue
            r = rates[sp].get(sa, 0.0)
            ev = indeg * r
            if sp[0] == "E":
                if sa == A:
                    ie += ev
                else:
                    ce += ev
            else:
                if sa == A:
                    ii += ev
                else:
                    ci += ev
    print(f"{tp:6s} {ie:10.0f} {ce:10.0f} {100*ce/max(ie+ce,1e-9):5.1f}% "
          f"{ii:10.0f} {ci:10.0f} {100*ci/max(ii+ci,1e-9):5.1f}%")
