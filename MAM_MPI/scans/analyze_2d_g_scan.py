#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分析 vip-ext × sst-ext 二维扫描（balance 数据，g ∈ {-16,-8,-4}）。

用 `wc -l` 批量统计 spike 数，避免 np.loadtxt 在 1.3 万个 CSV 上过慢。
"""
import os, json, glob, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

BASE = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/spike"
DATA = "/home/yangjinhao/PyGeNNProject/model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
OUT = "/home/yangjinhao/PyGeNNProject/MAM_MPI/output/g2d_scan"
DUR_S = 0.5
EXT_SCALE = "0.02"

VALS = [round(0.20 + 0.02 * i, 2) for i in range(16)]
GS = [-16.0, -8.0, -4.0]


def fmt(x):
    return f"{x:g}"


def dirname(g, v, s):
    name = f"spike_0.5s_AreaNum1_ext{EXT_SCALE}_vipext{fmt(v)}_sstext{fmt(s)}_balancedjson"
    if abs(g + 16.0) > 1e-9:
        name += f"_g{fmt(g)}"
    return os.path.join(BASE, name + "_GPU1")


def all_rates(sdir):
    """返回 {pop: spikes}，用 wc -l 一次统计该目录全部 CSV。"""
    files = glob.glob(os.path.join(sdir, "V1", "V1_*_spikes.csv"))
    if not files:
        return {}
    out = subprocess.check_output(["wc", "-l"] + files).decode()
    res = {}
    for line in out.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        n, path = line.split(None, 1)
        pop = os.path.basename(path).replace("V1_", "").replace("_spikes.csv", "")
        res[pop] = max(int(n) - 1, 0)   # 减去 header
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    d = json.load(open(DATA))
    nn = d["neuron_numbers"]["V1"]
    pops = d["population_list"]

    missing, rates = [], {}
    for g in GS:
        rates[g] = {p: np.full((len(VALS), len(VALS)), np.nan) for p in pops}
        for i, v in enumerate(VALS):
            for j, s in enumerate(VALS):
                dd = dirname(g, v, s)
                if not os.path.isdir(dd):
                    missing.append((g, v, s)); continue
                cnt = all_rates(dd)
                for p in pops:
                    if p in cnt:
                        rates[g][p][i, j] = cnt[p] / nn[p] / DUR_S

    print(f"缺失组合: {len(missing)} / {len(GS)*len(VALS)*len(VALS)}")
    for m in missing[:10]:
        print("  missing", m)

    np.savez(os.path.join(OUT, "meta.npz"), vals=np.array(VALS), gs=np.array(GS), pops=np.array(pops))
    for g in GS:
        np.savez(os.path.join(OUT, f"rates_g{fmt(g)}.npz"), **{p: rates[g][p] for p in pops})

    # ---------------- 指标 ----------------
    eps = 0.02
    summary = {"vals": VALS, "gs": GS, "dirs": {fmt(g): [dirname(g, VALS[0], VALS[0]), dirname(g, VALS[-1], VALS[-1])] for g in GS}, "metrics": {}}
    for g in GS:
        m = {}
        for p in pops:
            r = rates[g][p]
            jump_v = np.abs(np.diff(np.log10(r + eps), axis=0)) / 0.02
            a = np.maximum(r[1:, :], eps); b = np.maximum(r[:-1, :], eps)
            adj_ratio = np.maximum(a / b, b / a)   # 双向，捕捉骤降
            m[p] = {
                "max_adjacent_jump_decade": float(np.nanmax(jump_v)),
                "max_adjacent_ratio": float(np.nanmax(adj_ratio)),
                "ratio_high_low_vip": float(np.nanmax(r[-1, :] / np.maximum(r[0, :], 1e-3))),
                "mean_low_vip": float(np.nanmean(r[0, :])),
                "mean_high_vip": float(np.nanmean(r[-1, :])),
                "mean_all": float(np.nanmean(r)),
                "min": float(np.nanmin(r)), "max": float(np.nanmax(r)),
            }
        summary["metrics"][fmt(g)] = m
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== 相邻 vip 步长的最大跳变（decade，log10）===")
    show = ["V4", "S4", "E4", "P4", "V23", "S23", "E23", "H1"]
    print(f"{'g':>5s} " + "".join(f"{p:>9s}" for p in show))
    for g in GS:
        m = summary["metrics"][fmt(g)]
        print(f"{fmt(g):>5s} " + "".join(f"{m[p]['max_adjacent_jump_decade']:9.3f}" for p in show))
    print("\n=== 相邻步最大倍数 ===")
    for g in GS:
        m = summary["metrics"][fmt(g)]
        print(f"{fmt(g):>5s} " + "".join(f"{m[p]['max_adjacent_ratio']:9.2f}" for p in show))
    print("\n=== vip=0.2 → 0.5 的均值 ===")
    for g in GS:
        m = summary["metrics"][fmt(g)]
        print(f"g={fmt(g):>4s}  " + "  ".join(
            f"{p}: {m[p]['mean_low_vip']:.2f} -> {m[p]['mean_high_vip']:.2f} Hz" for p in ["V4", "S4", "E4", "P4"]))

    # ---------------- 绘图 ----------------
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    show = ["V4", "S4", "E4", "P4"]
    vmax = max(50.0, max(np.nanmax(rates[g][p]) for g in GS for p in show))
    vmin = 0.05

    for g in GS:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.0))
        for ax, p in zip(axes, show):
            r = rates[g][p]
            im = ax.imshow(np.clip(r, vmin, None), origin="lower", aspect="auto",
                           extent=[VALS[0], VALS[-1], VALS[0], VALS[-1]],
                           cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax))
            ax.set_title(f"{p}  (g={fmt(g)})")
            ax.set_xlabel("sst-ext-scale")
            if p == show[0]:
                ax.set_ylabel("vip-ext-scale")
            if len(VALS) <= 10:
                for i in range(len(VALS)):
                    for j in range(len(VALS)):
                        ax.text(VALS[j], VALS[i], f"{r[i,j]:.1f}", ha="center", va="center",
                                fontsize=6)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Hz")
        fig.suptitle(f"balance data, ext-scale={EXT_SCALE}, g={fmt(g)}", y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"heatmap_g{fmt(g)}.png"), dpi=170, bbox_inches="tight")
        plt.close(fig)

    rows = [0, 8, 15]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for k, g in enumerate(GS):
        for m, p in enumerate(["V4", "S4"]):
            ax = axes[m, k]
            for j in rows:
                ax.plot(VALS, rates[g][p][:, j], marker="o", ms=3, label=f"sst={VALS[j]:.2f}")
            ax.set_yscale("log"); ax.set_title(f"{p}  g={fmt(g)}")
            ax.set_xlabel("vip-ext-scale"); ax.set_ylabel("rate (Hz)")
            ax.grid(alpha=0.3)
            if m == 0 and k == 0:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "profiles.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.35; xs = np.arange(len(GS))
    for k, p in enumerate(["V4", "S4"]):
        vals = [summary["metrics"][fmt(g)][p]["max_adjacent_jump_decade"] for g in GS]
        ax.bar(xs + (k - 0.5) * width, vals, width, label=p)
    ax.set_xticks(xs); ax.set_xticklabels([f"g={fmt(g)}" for g in GS])
    ax.set_ylabel("max |d log10(rate) / d vip|  (decade)")
    ax.set_title("phase-transition sharpness (balance data)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sharpness.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)

    print(f"\n结果已写入 {OUT}")


if __name__ == "__main__":
    main()
