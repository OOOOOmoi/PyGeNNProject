#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对照：3396 / 1mm2 / balance 在 sst 固定时的 vip 曲线。

检验两个假设：
  H1 相变位置由绝对 VIP 外部驱动决定 -> 三条曲线在"绝对驱动"横轴上应重合；
  H2 相变消失由 balance 的 I->I 增强造成 -> 1mm2（无 I->I 增强）仍应保留陡跳。
1mm2 用 --surface 1 运行，模型名带 _surface1。
"""
import os, json, glob, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
OUT = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/g2d_scan"
PROJ = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s"
DUR_S = 0.5
POPS = ["V4", "S4", "E4"]
FILES = {
    "3396": "custom_Data_Model_3396.json",
    "1mm2": "default_Data_Model__1mm2.json",
    "balance": "default_Data_Model__balanced_1.0mm2.json",
}

NN, EXT_BASE = {}, {}
for k, f in FILES.items():
    d = json.load(open(os.path.join(PROJ, f)))
    nn, sn, pops = d["neuron_numbers"]["V1"], d["synapses"]["V1"], d["population_list"]
    NN[k] = nn
    EXT_BASE[k] = float(np.mean([sn[p]["external"]["external"] / nn[p] for p in pops]))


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


def collect(ver, sst, vmax=1.7):
    vs, rr = [], {p: [] for p in POPS}
    for d in glob.glob(os.path.join(BASE, "spike_0.5s_AreaNum1_*ext0.02_vipext*_sstext*_GPU1")):
        b = os.path.basename(d)
        # 排除 g / vipgl / 突触缩放等其它实验后缀，只保留纯 g=-16 基线
        # 注意不要用 "_ss"（会匹配 "_sstext"）
        if any(t in b for t in ["_g-", "_vipgl", "_s2v", "_v2s", "_syn", "_inh", "_pv", "_scale"]):
            continue
        if abs(float(b.split("_sstext")[1].split("_")[0]) - sst) > 1e-9:
            continue
        is_bal, is_1mm2 = "balancedjson" in b, "surface1" in b
        if ver == "balance" and not is_bal:
            continue
        if ver == "1mm2" and not is_1mm2:
            continue
        if ver == "3396" and (is_bal or is_1mm2):
            continue
        v = float(b.split("vipext")[1].split("_")[0])
        if v > vmax:
            continue
        c = wc_rates(d)
        if not c:
            continue
        vs.append(v)
        for p in POPS:
            rr[p].append(c.get(p, 0) / NN[ver][p] / DUR_S)
    if not vs:
        return np.array([]), {p: np.array([]) for p in POPS}
    o = np.argsort(vs)
    return np.array(vs)[o], {p: np.array(rr[p])[o] for p in POPS}


def maxratio(v, r, step=0.05, vlo=0.2, vhi=1.0, tol=0.03):
    grid = np.arange(vlo, vhi + 1e-9, step)
    y = np.array([r[np.argmin(np.abs(v - x))] if abs(v[np.argmin(np.abs(v - x))] - x) < tol else np.nan
                  for x in grid], dtype=float)
    a, b = np.maximum(y[1:], 0.02), np.maximum(y[:-1], 0.02)
    return float(np.nanmax(np.maximum(a / b, b / a)))


print("外部输入基数（每神经元均值）:", {k: round(v, 1) for k, v in EXT_BASE.items()})

SST = 0.34
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
colors = {"3396": "tab:red", "1mm2": "tab:blue", "balance": "tab:green"}
for ver in ["3396", "1mm2", "balance"]:
    v, r = collect(ver, SST)
    if len(v) == 0:
        print(f"{ver}: 无数据"); continue
    print(f"\n{ver:8s} sst={SST}: {len(v)} 点, vip {v.min():.2f}~{v.max():.2f}")
    for ax, p in zip(axes[:2], ["V4", "S4"]):
        ax.plot(v, r[p], "o-", ms=3, color=colors[ver], label=ver)
    for p in ["V4", "S4"]:
        print(f"   {p}: 0.05 网格 [0.2,1.0] 最大相邻倍数 = {maxratio(v, r[p]):.1f}×")

# 绝对 VIP 外部驱动横轴（仅 V4）
for ver in ["3396", "1mm2", "balance"]:
    v, r = collect(ver, SST)
    if len(v):
        axes[2].plot(v * EXT_BASE[ver], r["V4"], "o-", ms=3, color=colors[ver], label=ver)

axes[0].axvline(0.255, ls=":", c="k", lw=1); axes[0].text(0.26, 1.2, "3396 jump", fontsize=8)
axes[2].axvline(1558, ls=":", c="k", lw=1)
axes[2].text(1580, 1.2, "matched drive\n1558 Hz", fontsize=8)
for ax, t in zip(axes, ["V4 vs vip-ext", "S4 vs vip-ext", "V4 vs absolute VIP drive"]):
    ax.set_yscale("log"); ax.set_title(t); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_ylabel("rate (Hz)")
axes[0].set_xlabel("vip-ext-scale"); axes[1].set_xlabel("vip-ext-scale")
axes[2].set_xlabel("VIP external drive [Hz]  (vip-ext x 2036 or 6109)")
fig.suptitle(f"3396 vs 1mm2 vs balance (g=-16, ext=0.02, sst-ext={SST})", y=1.02)
fig.tight_layout()
p = os.path.join(OUT, "compare_1mm2_control.png")
fig.savefig(p, dpi=170, bbox_inches="tight")
print("\nsaved", p)
