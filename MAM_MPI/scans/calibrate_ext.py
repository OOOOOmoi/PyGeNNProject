#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐群体 external 闭环标定。

思路：模型把 K_ext 当 Poisson 频率用（rate = K_ext*N^-1 * ext_scale），
因此每个群体的外部驱动是一个可乘的标量 m_pop。给定目标放电率 T_pop，
用带阻尼的比例控制迭代修正 m_pop：
    m <- m * clip((T/obs)^alpha, 0.5, 2.0)
在 2 s 短仿真上迭代到收敛，再用 10 s 复核。

用法（在 MAM_MPI 下、pygenn52 环境中）：
    python scans/calibrate_ext.py --g -16 --iters 10
"""
import argparse
import json
import os
import glob
import subprocess
import sys

import numpy as np

ROOT = "/home/yangjinhao/PyGeNNProject/MAM_MPI"
PARENT = "/home/yangjinhao/PyGeNNProject"   # --data-json 相对此目录解析
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
CALDIR = "output/ext_cal"
CALJSON = os.path.join(CALDIR, "ext_cal.json")

# 目标放电率（Hz）。E 层锚定 pvc5 的均值/中位数，抑制性群体按清醒 V1 常见水平。
# 加权均值 4.79 Hz，与 pvc5 的 4.72 基本一致。
TARGET = {
    "E23": 2.2, "E4": 6.0, "E5": 4.5, "E6": 3.5,
    "P23": 12.0, "P4": 14.0, "P5": 12.0, "P6": 10.0,
    "S23": 3.0, "S4": 4.0, "S5": 3.5, "S6": 3.5,
    "V23": 6.0, "V4": 6.0, "V5": 6.0, "V6": 6.0,
    "H1": 3.0,
}


# 分组模式：E 层逐群体，抑制性按层共享一个乘子（层内 P/S/V 存在 winner-take-all，
# 独立目标不可同时满足，见 iter3->4 的 P23 14.5->1.8 / S23 0.94->32.1 翻转）
GROUPS = {
    "E23": ["E23"], "E4": ["E4"], "E5": ["E5"], "E6": ["E6"], "H1": ["H1"],
    "I23": ["P23", "S23", "V23"],
    "I4":  ["P4", "S4", "V4"],
    "I5":  ["P5", "S5", "V5"],
    "I6":  ["P6", "S6", "V6"],
}


def load_nn(data=DATA):
    with open(os.path.join(PARENT, data)) as f:
        d = json.load(f)
    return d["neuron_numbers"]["V1"], d["population_list"]


def read_rates(sdir, nn, pops, dur_s, burn_s):
    """按 [burn, dur] 窗口统计每群体放电率。"""
    win = max(dur_s - burn_s, 1e-9)
    out = {}
    for p in pops:
        f = os.path.join(sdir, "V1", f"V1_{p}_spikes.csv")
        if not os.path.exists(f):
            continue
        arr = np.loadtxt(f, delimiter=",", skiprows=1)
        if arr.size == 0:
            out[p] = 0.0
            continue
        t = arr[:, 0] if arr.ndim > 1 else arr
        n = int(np.count_nonzero(t >= burn_s * 1000.0))
        out[p] = n / nn[p] / win
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g", type=float, default=-16.0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--duration", type=int, default=2000, help="ms")
    ap.add_argument("--burn", type=float, default=0.5, help="s，统计时丢弃的初始段")
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--tol", type=float, default=0.22, help="|log(obs/target)| 阈值")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--init", type=str, default=None, help="初始乘子 JSON（可选）")
    ap.add_argument("--data", type=str, default=DATA, help="相对项目根目录的数据文件")
    ap.add_argument("--tag", type=str, default=None, help="输出目录后缀（区分不同数据）")
    ap.add_argument("--group", action="store_true",
                    help="分组模式：抑制性群体按层共享乘子（9 个自由参数）")
    args = ap.parse_args()

    os.chdir(ROOT)
    os.makedirs(CALDIR, exist_ok=True)
    nn, pops = load_nn(args.data)
    N = sum(nn[p] for p in pops)
    dur_s = args.duration / 1000.0

    m = {p: 1.0 for p in pops}
    if args.init and os.path.exists(args.init):
        with open(args.init) as f:
            m.update({k: float(v) for k, v in json.load(f).items()})
        print(f"[init] 从 {args.init} 载入初始乘子")
        if args.group:
            for gname, members in GROUPS.items():
                avg = float(np.mean([m[p] for p in members]))
                for p in members:
                    m[p] = avg

    print(f"目标加权均值 {sum(nn[p]*TARGET[p] for p in pops)/N:.2f} Hz | "
          f"g={args.g} | duration={args.duration} ms | burn={args.burn}s")
    print("pop    " + "".join(f"{p:>7s}" for p in pops))

    hist = []
    best = (1e9, dict(m), 0)   # (max|log err|, 乘子, 轮次)
    converged = False
    for it in range(1, args.iters + 1):
        with open(CALJSON, "w") as f:
            json.dump({p: round(m[p], 4) for p in pops}, f, indent=1)

        cmd = [sys.executable, "CustomModel_MPI.py",
               "--duration", str(args.duration), "--AreaNum", "1", "--save-spike",
               "--gpu-ids", str(args.gpu), "--compile-slot", str(args.slot),
               "--g", f"{args.g:g}", "--ext-scale", "0.02",
               "--data-json", args.data, "--ext-json", CALJSON]
        if args.tag:
            cmd += ["--tag", args.tag]
        logf = os.path.join(CALDIR, f"iter{it:02d}.out")
        with open(logf, "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if rc != 0:
            print(f"[iter {it}] 运行失败 rc={rc}，见 {logf}")
            return 1

        # 目录名规则：g=-16 为默认值，不加后缀（与 build_model_name 一致）
        gsuf = "" if abs(args.g + 16.0) < 1e-9 else f"_g{args.g:g}"
        tag = f"_{args.tag}" if args.tag else ""
        sdir = (f"output/spike/spike_{dur_s:.1f}s_AreaNum1_ext0.02_balancedjson"
                f"{gsuf}{tag}_extcal_GPU1")
        if not os.path.isdir(sdir):
            cand = sorted(glob.glob(f"output/spike/spike_{dur_s:.1f}s_*extcal*"),
                          key=os.path.getmtime)
            if not cand:
                print(f"[iter {it}] 找不到输出目录（期望 {sdir}）")
                return 1
            sdir = cand[-1]
        obs = read_rates(sdir, nn, pops, dur_s, args.burn)

        err = {p: np.log(TARGET[p] / max(obs.get(p, 0.0), 0.02)) for p in pops}
        maxerr = max(abs(v) for v in err.values())
        wmean = sum(nn[p] * obs.get(p, 0.0) for p in pops) / N

        print(f"\n[iter {it}] {os.path.basename(sdir)}  weighted={wmean:.2f}  max|log err|={maxerr:.2f}",
              flush=True)
        print("obs    " + "".join(f"{obs.get(p,0):7.2f}" for p in pops), flush=True)
        print("t/obs  " + "".join(f"{np.exp(err[p]):7.2f}" for p in pops), flush=True)
        print("mult   " + "".join(f"{m[p]:7.3f}" for p in pops), flush=True)

        # 分组模式的组内误差（按神经元数加权）
        if args.group:
            line = []
            for gname, members in GROUPS.items():
                wsum = sum(nn[p] for p in members)
                ge = sum(nn[p] * float(np.clip(err[p], -1.2, 1.2))
                         for p in members) / wsum
                line.append(f"{gname}:{np.exp(ge):.2f}")
            print("group  " + "  ".join(line), flush=True)

        hist.append(dict(iter=it, weighted=wmean, maxerr=maxerr,
                         obs=obs, mult=dict(m)))
        with open(os.path.join(CALDIR, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)

        if args.group:
            # 组内聚合前先截断单个群体的 log 误差，避免已静默的群体（如 S23）
            # 以 +5 的极端误差主导整组，把该层的驱动推向错误方向
            perr = {}
            for gname, members in GROUPS.items():
                wsum = sum(nn[p] for p in members)
                perr[gname] = sum(nn[p] * float(np.clip(err[p], -1.2, 1.2))
                                  for p in members) / wsum
            crit = max(abs(v) for v in perr.values())
        else:
            perr, crit = err, maxerr

        if crit < args.tol:
            print(f"\n收敛：最大偏差 {crit:.2f} < {args.tol}")
            converged = True
            break

        if crit < best[0]:
            best = (crit, dict(m), it)
        if args.group:
            for gname, members in GROUPS.items():
                step = float(np.clip(np.exp(args.alpha * perr[gname]), 0.70, 1.45))
                for p in members:
                    m[p] = float(np.clip(m[p] * step, 0.01, 100.0))
        else:
            for p in pops:
                step = float(np.clip(np.exp(args.alpha * err[p]), 0.70, 1.45))
                m[p] = float(np.clip(m[p] * step, 0.01, 100.0))

    # 保存最优轮次（收敛判据不满足时用它而不是最后一轮）
    if (not converged) and best[2] < it:
        print(f"\n最后一轮不是最优，回退到 iter {best[2]}（max|log err|={best[0]:.2f}）")
        m = best[1]
    out = {p: round(m[p], 4) for p in pops}
    with open(CALJSON, "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(CALDIR, "history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    print("\n最终乘子 ->", CALJSON)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
