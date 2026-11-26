#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 vip/sst=0.35 下 g x e23ext 扫描，输出三面板图。

面板 A: 加权均值 vs g（e23ext=1.8），叠加实验 4.72 Hz
面板 B: E23 vs e23ext，每个 g 一条线（显示双稳跳变）
面板 C: 候选工作点的逐群体放电率 vs 实验区间
"""
import os, glob, json, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
DATA = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
OUT = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/g2d_scan"
DUR = 10.0
EXP_MEAN, EXP_MED, EXP_P90 = 4.72, 3.23, 10.9

d = json.load(open(DATA))
nn = d["neuron_numbers"]["V1"]
pops = d["population_list"]
N = sum(nn[p] for p in pops)
os.makedirs(OUT, exist_ok=True)


def rates(sdir):
    files = glob.glob(os.path.join(sdir, "V1", "V1_*_spikes.csv"))
    if not files:
        return None
    out = subprocess.check_output(["wc", "-l"] + files).decode()
    res = {}
    for line in out.strip().split("\n"):
        n, path = line.strip().split(None, 1)
        p = os.path.basename(path).replace("V1_", "").replace("_spikes.csv", "")
        res[p] = max(int(n) - 1, 0) / nn[p] / DUR
    return res


def parse(b):
    """从目录名解析 (g, e23ext)。"""
    g = -16.0
    if "_g-" in b:
        g = float(b.split("_g-")[1].split("_")[0]) * -1
    k = 1.0
    if "_e23ext" in b:
        k = float(b.split("_e23ext")[1].split("_")[0])
    return g, k


rows = []
for x in sorted(glob.glob(os.path.join(BASE, "spike_10.0s_AreaNum1_ext0.02_vipext0.35_sstext0.35_balancedjson*_GPU1"))):
    b = os.path.basename(x)
    # 只保留 g=-10/-20/-24 带 e23ext 的，以及 g=-16 的 e23ext 组
    if "e23ext" not in b:
        continue
    r = rates(x)
    if r is None:
        continue
    g, k = parse(b)
    w = sum(nn[p] * r.get(p, 0) for p in pops) / N
    rows.append(dict(g=g, k=k, w=w, r=r, dir=b))

print(f"共 {len(rows)} 个配置")
print(f"{'g':>6s} {'e23ext':>7s} {'加权均值':>9s} {'E23':>8s} {'E6':>7s} {'P6':>7s}")

gs = sorted(set(r["g"] for r in rows))
colors = {g: c for g, c in zip(gs, plt.cm.viridis(np.linspace(0, 0.88, len(gs))))}

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# ---- A: 加权均值 vs g (e23ext=1.8) ----
ax = axes[0]
sel = sorted([r for r in rows if abs(r["k"] - 1.8) < 1e-6], key=lambda r: r["g"])
xs = [r["g"] for r in sel]
ys = [r["w"] for r in sel]
ax.plot(xs, ys, "o-", color="tab:blue", ms=7, lw=2)
for r in sel:
    ax.annotate(f'{r["w"]:.1f}', (r["g"], r["w"]), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=8)
ax.axhline(EXP_MEAN, color="tab:red", ls="--", lw=1.5, label=f"pvc5 mean {EXP_MEAN} Hz")
ax.set_xlabel("g (inhibitory weight scale)")
ax.set_ylabel("population-weighted mean rate (Hz)")
ax.set_title("A  weighted mean vs g  (vip/sst=0.35, e23ext=1.8, ext=0.02)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

# ---- B: E23 vs e23ext, 每个 g 一条 ----
ax = axes[1]
for g in gs:
    sel = sorted([r for r in rows if r["g"] == g], key=lambda r: r["k"])
    if len(sel) < 2:
        continue
    ax.plot([r["k"] for r in sel], [r["r"].get("E23", np.nan) for r in sel],
            "o-", color=colors[g], ms=4, label=f"g={g:g}")
ax.axhspan(1, 3, color="tab:red", alpha=0.12, label="target 1-3 Hz")
ax.set_yscale("log")
ax.set_xlabel("e23-ext-scale")
ax.set_ylabel("E23 rate (Hz)")
ax.set_title("B  E23 vs e23ext (continuous, exponential gain)")
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8, ncol=2)

# ---- C: 候选点逐群体 ----
ax = axes[2]
cand = [r for r in rows if abs(r["g"] + 20) < 1e-6 and abs(r["k"] - 2.2) < 1e-6]
if not cand:
    cand = sorted(rows, key=lambda r: abs(r["w"] - EXP_MEAN))[:1]
c = cand[0]
order = ["E23", "E4", "E5", "E6", "P23", "P4", "P5", "P6",
         "S23", "S4", "S5", "S6", "V23", "V4", "V5", "V6", "H1"]
vals = [c["r"].get(p, np.nan) for p in order]
col = ["tab:red" if p[0] == "E" else "tab:blue" if p[0] == "P"
       else "tab:green" if p[0] == "S" else "tab:purple" for p in order]
ax.bar(range(len(order)), vals, color=col)
ax.axhline(EXP_P90, color="gray", ls=":", lw=1.4, label=f"pvc5 p90 {EXP_P90} Hz")
ax.axhline(EXP_MEAN, color="black", ls="--", lw=1.2, label=f"pvc5 mean {EXP_MEAN} Hz")
ax.axhline(EXP_MED, color="gray", ls="-.", lw=1.0, label=f"pvc5 median {EXP_MED} Hz")
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
ax.set_ylabel("rate (Hz)")
ax.set_title(f'C  candidate  g={c["g"]:g}, e23ext={c["k"]:g}, E23={c["r"].get("E23",0):.2f} Hz, mean={c["w"]:.1f} Hz')
ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)

fig.tight_layout()
p = os.path.join(OUT, "g_x_e23ext_vip035.png")
fig.savefig(p, dpi=170, bbox_inches="tight")
print("saved", p)

# ---- 表 ----
print()
print(f"{'g':>6s} {'e23':>6s} {'mean':>7s} {'E23':>7s} {'E4':>7s} {'E5':>7s} {'E6':>7s} "
      f"{'P4':>7s} {'P6':>7s} {'S4':>7s} {'V5':>7s} {'H1':>7s}")
for r in sorted(rows, key=lambda r: (r["g"], r["k"])):
    print(f'{r["g"]:6.0f} {r["k"]:6.2f} {r["w"]:7.2f} ' +
          " ".join(f'{r["r"].get(p, float("nan")):7.2f}' for p in ["E23", "E4", "E5", "E6", "P4", "P6", "S4", "V5", "H1"]))

dump = []
for r in rows:
    e = {k: v for k, v in r.items() if k != "r"}
    e["rates"] = r["r"]
    dump.append(e)
json.dump(dump, open(os.path.join(OUT, "g_x_e23ext_vip035.json"), "w"), indent=1)
print("saved json")
