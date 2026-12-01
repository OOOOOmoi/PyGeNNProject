#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断并修正 1mm2 数据里被 external 吞掉的跨区（CC）突触。

背景：
  Model.py 的写法是 ext = N_syn_tot*(1-intrinsic) - CC。
  但生成时 CC 实际接近 0（V1 仅 0.4 个/神经元），于是 (1-intrinsic) 这一整块
  都被记成了 external，导致：
    - 跨区突触只占总突触 1.00%（V1 0.02%），w 旋钮完全失效；
    - external 占到 51.6%，等价于 32 个互相独立的脑区加了一半的非结构噪声。

本脚本按数据自带的 intrinsic 比例重新分配 intra / CC / subcortical 三块，
并按各 area 现有的 CC 相对模式（FLN/SLN 生成的结构）等比放大，
因此不改变层间/群体间的相对投射模式，只改总量。

用法：
  python scans/fix_cc_counts.py                 # 只打印，不写文件
  python scans/fix_cc_counts.py --write out.json
"""
import argparse
import json
import os

PARENT = "/home/yangjinhao/PyGeNNProject"
DATA = "model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json"
# viscortex_raw_data.json 的 Intrinsic_FLN_Data 只有 3 个脑区有专属值，其余用全局均值
INTRINSIC = {"V1": 0.85, "V2": 0.75, "V4": 0.90}

SUBCORTICAL = 0.013   # Markov 2011，皮层总突触中皮层下来源的占比


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", type=str, default=None)
    args = ap.parse_args()

    with open(os.path.join(PARENT, DATA)) as f:
        d = json.load(f)
    pops, areas = d["population_list"], d["area_list"]
    nn, sn = d["neuron_numbers"], d["synapses"]

    f_intra = dict(INTRINSIC)
    glob = 0.79
    print(f"intrinsic: 专属值 {INTRINSIC}，其余用全局 {glob}")

    print(f"\n{'area':6s} {'当前 intra':>10s} {'当前 CC':>9s} {'当前 ext':>9s} "
          f"{'f_intra':>8s} {'目标 CC':>9s} {'目标 ext':>9s} {'CC倍数':>8s}")
    plan, tot_cc_now, tot_cc_new = [], 0.0, 0.0
    for a in areas:
        N = sum(nn[a][p] for p in pops)
        if N == 0:
            continue
        intra = sum(sn[a][tp][a][sp] for tp in pops for sp in pops)
        cc = sum(sn[a][tp][sa][sp] for tp in pops for sa in areas if sa != a for sp in pops)
        ext = sum(sn[a][tp]["external"]["external"] for tp in pops)
        tot = intra + cc + ext
        fi = f_intra.get(a, glob)
        tgt_cc = max(1.0 - fi - SUBCORTICAL, 0.0) * tot
        tgt_ext = SUBCORTICAL * tot
        ratio = (tgt_cc / cc) if cc > 0 else float("inf")
        plan.append((a, cc, tgt_cc, ratio, ext, tgt_ext))
        tot_cc_now += cc
        tot_cc_new += tgt_cc
        if cc > 0:
            print(f"{a:6s} {intra/N:10.0f} {cc/N:9.2f} {ext/N:9.0f} {fi:8.3f} "
                  f"{tgt_cc/N:9.0f} {tgt_ext/N:9.0f} {ratio:8.0f}×")
        else:
            print(f"{a:6s} {intra/N:10.0f} {cc/N:9.2f} {ext/N:9.0f} {fi:8.3f} "
                  f"{tgt_cc/N:9.0f} {tgt_ext/N:9.0f} {'—':>8s}  (CC 为 0，无法等比放大)")

    print(f"\n跨区突触总量: 当前 {tot_cc_now:.3e} -> 目标 {tot_cc_new:.3e}"
          f"（×{tot_cc_new/tot_cc_now:.0f}）")
    print(f"跨区占比: {100*tot_cc_now/2.201e10:.2f}% -> {100*tot_cc_new/2.201e10:.1f}%（估算）")

    if not args.write:
        print("\n[dry-run] 未写文件。加 --write <path> 生成修正后的数据。")
        return

    # 供体区：为 CC=0 的 area 借用结构最相近（区内入度最接近）的区的归一化 CC 模式
    intra_pn = {}
    for a in areas:
        N = sum(nn[a][p] for p in pops)
        if N:
            intra_pn[a] = sum(sn[a][tp][a][sp] for tp in pops for sp in pops) / N
    donors = [x[0] for x in plan if x[1] > 0]   # 只取当前 CC>0 的区

    for a, cc, tgt_cc, ratio, ext, tgt_ext in plan:
        ke = tgt_ext / ext if ext > 0 else 1.0
        for tp in pops:
            try:
                sn[a][tp]["external"]["external"] *= ke
            except KeyError:
                pass
        if cc > 0:
            kc = tgt_cc / cc
            for tp in pops:
                for sa in areas:
                    if sa == a:
                        continue
                    for sp in pops:
                        try:
                            sn[a][tp][sa][sp] *= kc
                        except KeyError:
                            pass
        else:
            # 借供体模式：按结构相似度选供体，再按目标总量重新归一
            cands = [x for x in donors if x != a]
            donor = min(cands, key=lambda x: abs(intra_pn.get(x, 0) - intra_pn.get(a, 0)))
            pat = {}
            tot = 0.0
            for tp in pops:
                for sa in areas:
                    if sa == a:
                        continue
                    for sp in pops:
                        try:
                            v = sn[donor][tp][sa][sp]
                        except KeyError:
                            v = 0.0
                        pat[(tp, sa, sp)] = v
                        tot += v
            if tot > 0:
                for (tp, sa, sp), v in pat.items():
                    try:
                        sn[a][tp][sa][sp] = v / tot * tgt_cc
                    except KeyError:
                        pass
                print(f"  {a}: CC=0，借用 {donor} 的归一化模式，总量 {tgt_cc:.3e}")
    with open(args.write, "w") as f:
        json.dump(d, f)
    print(f"\n已写入 {args.write}")


if __name__ == "__main__":
    main()
