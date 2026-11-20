#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 3396 / 1mm2 / balance 三个版本 V1 的神经元与突触数量。

流程
----
1. 对齐检查：三份数据的 population_list 是否一致、每个群体的神经元数是否逐一相同
   （只有完全相同，才能把 "突触数 / 目标神经元数" 作为逐神经元入度直接比较）。
2. 突触总量：区内 E->E / E->I / I->E / I->I 四类 + 外部输入，逐版本统计。
3. 逐神经元入度矩阵 M[target, source] = 突触数 / 目标群体神经元数，17x17。
4. 差异：balance-3396、balance-1mm2、1mm2-3396（区内），以及外部输入逐群体差异。
5. 输出热力图、逐群体堆叠柱状图、变化最大的连接条形图，以及 CSV。

运行（服务器）:
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate pygenn52
    python MAM_MPI/scans/compare_versions_synapses.py
"""
import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # MAM_MPI/
PROJ = os.path.dirname(ROOT)
DATA_DIR = os.path.join(PROJ, "model_info_schmidt_motif_diff_s")

FILES = {
    "3396":    os.path.join(DATA_DIR, "custom_Data_Model_3396.json"),
    "1mm2":    os.path.join(DATA_DIR, "default_Data_Model__1mm2.json"),
    "balance": os.path.join(DATA_DIR, "default_Data_Model__balanced_1.0mm2.json"),
}
ORDER = ["3396", "1mm2", "balance"]


def load_all():
    D = {}
    for k, p in FILES.items():
        with open(p) as f:
            D[k] = json.load(f)
        print(f"loaded {k:8s} {os.path.basename(p)}  ({os.path.getsize(p)/1e6:.1f} MB)")
    return D


def check_alignment(D):
    """返回 (pops, N 字典, 是否完全一致)。"""
    pops = D["3396"]["population_list"]
    ok = True
    print("\n=== 1. 神经元数量对齐检查 (V1) ===")
    for k in ORDER:
        if D[k]["population_list"] != pops:
            print(f"  [{k}] population_list 不一致！")
            ok = False
    print(f"  population_list 完全一致: {D['1mm2']['population_list'] == pops == D['balance']['population_list']}")

    Ns = {k: D[k]["neuron_numbers"]["V1"] for k in ORDER}
    print(f"  {'pop':6s}" + "".join(f"{k:>12s}" for k in ORDER) + "   same")
    for p in pops:
        vals = [Ns[k][p] for k in ORDER]
        same = max(vals) - min(vals) < 1e-9
        ok &= same
        print(f"  {p:6s}" + "".join(f"{v:12.0f}" for v in vals) + f"   {'OK' if same else 'DIFF'}")
    tot = [sum(Ns[k][p] for p in pops) for k in ORDER]
    print(f"  {'total':6s}" + "".join(f"{v:12.0f}" for v in tot) +
          f"   {'OK' if max(tot) - min(tot) < 1e-9 else 'DIFF'}")
    ok &= (max(tot) - min(tot) < 1e-9)
    print(f"  结论: {'神经元数量三版本完全一致，可按神经元对齐' if ok else '存在差异，禁止直接按神经元对齐'}")
    return pops, Ns, ok


def matrices(D, pops):
    """返回 intra[ver][tar, src]（每目标神经元的突触数）与 ext[ver][pop]。"""
    intra, ext, tot = {}, {}, {}
    for k in ORDER:
        nn = D[k]["neuron_numbers"]["V1"]
        sn = D[k]["synapses"]["V1"]
        M = np.zeros((len(pops), len(pops)))
        for i, t in enumerate(pops):
            for j, s in enumerate(pops):
                M[i, j] = sn[t]["V1"][s] / nn[t]
        intra[k] = M
        ext[k] = np.array([sn[p]["external"]["external"] / nn[p] for p in pops])
        tot[k] = np.array([sum(sn[t]["V1"][s] for s in pops) for t in pops])
    return intra, ext, tot


def totals(D, pops):
    print("\n=== 2. 突触总量（V1 区内 + 外部）===")
    rows = []
    for k in ORDER:
        sn = D[k]["synapses"]["V1"]
        nn = D[k]["neuron_numbers"]["V1"]
        s = {"ver": k}
        for cls, cond in [("E->E", lambda t, s_: t[0] == "E" and s_[0] == "E"),
                          ("E->I", lambda t, s_: t[0] != "E" and s_[0] == "E"),
                          ("I->E", lambda t, s_: t[0] == "E" and s_[0] != "E"),
                          ("I->I", lambda t, s_: t[0] != "E" and s_[0] != "E")]:
            s[cls] = sum(sn[t]["V1"][src] for t in pops for src in pops if cond(t, src))
        s["intra"] = s["E->E"] + s["E->I"] + s["I->E"] + s["I->I"]
        s["ext"] = sum(sn[p]["external"]["external"] for p in pops)
        s["N"] = sum(nn[p] for p in pops)
        s["intra_per_neuron"] = s["intra"] / s["N"]
        s["ext_per_neuron"] = s["ext"] / s["N"]
        rows.append(s)

    print(f"  {'ver':8s}{'E->E':>14s}{'E->I':>13s}{'I->E':>13s}{'I->I':>13s}"
          f"{'intra':>15s}{'external':>15s}{'intra/neu':>11s}{'ext/neu':>10s}")
    for s in rows:
        print(f"  {s['ver']:8s}{s['E->E']:14.4e}{s['E->I']:13.4e}{s['I->E']:13.4e}{s['I->I']:13.4e}"
              f"{s['intra']:15.4e}{s['ext']:15.4e}{s['intra_per_neuron']:11.1f}{s['ext_per_neuron']:10.1f}")

    base = rows[0]
    print("\n  相对 3396 的变化：")
    for s in rows[1:]:
        parts = []
        for cls in ["E->E", "E->I", "I->E", "I->I", "intra", "ext"]:
            d = s[cls] - base[cls]
            pct = d / base[cls] * 100 if base[cls] else 0.0
            parts.append(f"{cls} {d:+.3e} ({pct:+.1f}%)")
        print(f"    {s['ver']:8s}" + "; ".join(parts))
    return rows


def diff_report(intra, ext, pops, topn=10):
    print("\n=== 3. 逐神经元入度差异（突触数 / 目标神经元）===")
    diffs = {
        "balance-3396": intra["balance"] - intra["3396"],
        "balance-1mm2": intra["balance"] - intra["1mm2"],
        "1mm2-3396": intra["1mm2"] - intra["3396"],
    }
    for name, Dm in diffs.items():
        nz = np.abs(Dm) > 1e-9
        print(f"  {name:14s} 非零元素 {nz.sum():3d}/289, max|d|={np.abs(Dm).max():.1f}, "
              f"sum(d)={Dm.sum():+.3e}")
        if nz.sum() == 0:
            print("      -> 区内连接完全相同")
            continue
        flat = [(abs(Dm[i, j]), Dm[i, j], pops[i], pops[j]) for i in range(len(pops))
                for j in range(len(pops)) if nz[i, j]]
        flat.sort(reverse=True)
        inc = sorted([x for x in flat if x[1] > 0], key=lambda x: -x[1])[:topn]
        dec = sorted([x for x in flat if x[1] < 0], key=lambda x: x[1])[:topn]
        print("      增加最多（目标<-源, 每神经元）:")
        for a, d, t, s in inc:
            base = intra["3396" if name == "balance-3396" else "1mm2"][pops.index(t), pops.index(s)]
            print(f"        {t:5s} <- {s:5s}  {base:9.1f} -> {base + d:9.1f}  ({d:+.1f}, {d/base*100 if base else 0:+.0f}%)")
        print("      减少最多（目标<-源, 每神经元）:")
        for a, d, t, s in dec:
            base = intra["3396" if name == "balance-3396" else "1mm2"][pops.index(t), pops.index(s)]
            print(f"        {t:5s} <- {s:5s}  {base:9.1f} -> {base + d:9.1f}  ({d:+.1f}, {d/base*100 if base else 0:+.0f}%)")

    print("\n  外部输入（每神经元）:")
    print(f"    {'pop':6s}{'3396':>10s}{'1mm2':>10s}{'balance':>10s}{'bal/3396':>10s}")
    for i, p in enumerate(pops):
        print(f"    {p:6s}{ext['3396'][i]:10.1f}{ext['1mm2'][i]:10.1f}{ext['balance'][i]:10.1f}"
              f"{ext['balance'][i]/ext['3396'][i]:10.2f}")
    return diffs


def save_csv(pops, intra, ext, tot, outdir):
    import csv
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "per_neuron_indegree.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "source", "3396", "1mm2", "balance", "bal_minus_3396", "bal_minus_1mm2"])
        for i, t in enumerate(pops):
            for j, s in enumerate(pops):
                w.writerow([t, s, f"{intra['3396'][i,j]:.2f}", f"{intra['1mm2'][i,j]:.2f}",
                            f"{intra['balance'][i,j]:.2f}",
                            f"{intra['balance'][i,j]-intra['3396'][i,j]:.2f}",
                            f"{intra['balance'][i,j]-intra['1mm2'][i,j]:.2f}"])
    with open(os.path.join(outdir, "per_population_totals.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pop", "intra_3396", "intra_1mm2", "intra_balance",
                    "ext_3396", "ext_1mm2", "ext_balance"])
        for i, p in enumerate(pops):
            w.writerow([p, f"{tot['3396'][i]:.0f}", f"{tot['1mm2'][i]:.0f}", f"{tot['balance'][i]:.0f}",
                        f"{ext['3396'][i]:.1f}", f"{ext['1mm2'][i]:.1f}", f"{ext['balance'][i]:.1f}"])


def plot(pops, intra, ext, outdir):
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    n = len(pops)
    vmax = max(intra[k].max() for k in ORDER)

    # --- 图1：三版本逐神经元入度热图 ---
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.4))
    for ax, k in zip(axes, ORDER):
        im = ax.imshow(np.clip(intra[k], 1, None), cmap="viridis",
                       norm=LogNorm(vmin=1, vmax=vmax), aspect="equal")
        ax.set_title(f"{k}: intra-area synapses per neuron")
        ax.set_xticks(range(n)); ax.set_xticklabels(pops, rotation=90, fontsize=7)
        ax.set_yticks(range(n)); ax.set_yticklabels(pops, fontsize=7)
        ax.set_xlabel("source (presynaptic)"); ax.set_ylabel("target (postsynaptic)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="synapses / neuron")
    fig.suptitle("V1 per-neuron in-degree, 17 populations (target x source)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "heatmap_indegree_3versions.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- 图2：差异热图 ---
    pairs = [("balance - 3396", intra["balance"] - intra["3396"]),
             ("balance - 1mm2", intra["balance"] - intra["1mm2"]),
             ("1mm2 - 3396", intra["1mm2"] - intra["3396"])]
    vlim = max(1.0, max(np.abs(d).max() for _, d in pairs) * 0.9)
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.4))
    for ax, (name, Dm) in zip(axes, pairs):
        im = ax.imshow(Dm, cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="equal")
        ax.set_title(f"{name}   (max |d| = {np.abs(Dm).max():.1f})")
        ax.set_xticks(range(n)); ax.set_xticklabels(pops, rotation=90, fontsize=7)
        ax.set_yticks(range(n)); ax.set_yticklabels(pops, fontsize=7)
        ax.set_xlabel("source"); ax.set_ylabel("target")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Δ synapses / neuron")
    fig.suptitle("V1 in-degree difference (red = increase, blue = decrease)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "heatmap_indegree_diff.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- 图3：逐群体堆叠柱状（区内 E / 区内 I / 外部）---
    fig, axes = plt.subplots(1, 3, figsize=(19, 5), sharey=True)
    x = np.arange(n)
    for ax, k in zip(axes, ORDER):
        ie = np.array([sum(intra[k][i, j] for j, s in enumerate(pops) if s[0] == "E") for i in range(n)])
        ii = np.array([sum(intra[k][i, j] for j, s in enumerate(pops) if s[0] != "E") for i in range(n)])
        ax.bar(x, ie, label="intra E", color="tab:red")
        ax.bar(x, ii, bottom=ie, label="intra I", color="tab:blue")
        ax.bar(x, ext[k], bottom=ie + ii, label="external", color="tab:gray", alpha=0.7)
        ax.set_xticks(x); ax.set_xticklabels(pops, rotation=90, fontsize=7)
        ax.set_title(k); ax.grid(axis="y", alpha=0.3)
        if k == ORDER[0]:
            ax.set_ylabel("synapses / neuron"); ax.legend(fontsize=8)
    fig.suptitle("V1 per-neuron in-degree budget: intra excitatory + intra inhibitory + external", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "per_neuron_budget.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # --- 图4：balance-3396 变化最大的 15 条连接 ---
    Dm = intra["balance"] - intra["3396"]
    flat = sorted([(abs(Dm[i, j]), Dm[i, j], pops[i], pops[j]) for i in range(n) for j in range(n)],
                  reverse=True)[:15]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"{t} <- {s}" for _, _, t, s in flat][::-1]
    vals = [d for _, d, _, _ in flat][::-1]
    ax.barh(range(len(vals)), vals, color=["tab:red" if v > 0 else "tab:blue" for v in vals])
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Δ synapses / neuron (balance - 3396)")
    ax.set_title("top-15 changed connections")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "top_changed_connections.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已写入 {outdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "version_compare"))
    args = ap.parse_args()

    D = load_all()
    pops, Ns, ok = check_alignment(D)
    if not ok:
        raise SystemExit("神经元数量不一致，停止（不能按神经元对齐）")

    rows = totals(D, pops)
    intra, ext, tot = matrices(D, pops)
    diff_report(intra, ext, pops)
    save_csv(pops, intra, ext, tot, args.out)
    plot(pops, intra, ext, args.out)
    print(f"\nCSV/图输出目录: {args.out}")


if __name__ == "__main__":
    main()
