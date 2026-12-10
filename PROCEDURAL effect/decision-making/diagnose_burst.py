# -*- coding: utf-8 -*-
"""决策模型 单GPU vs MPI 爬升动力学对比 (修正版, 在 A30 pygenn52 环境运行)
文件格式注意 (两文件列序相反!):
  单GPU spikesE.txt                              : (neuron_id, time_s)
  MPI output/spikesE_wang2002_mpi_*_seed4.txt   : (time_ms, neuron_id)  <- header 误写
输出: output/diagnose_burst.png + output/ppt_dm_compare.png (修正版) + 打印指标
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = "/home/yangjinhao/PyGeNNProject/PROCEDURAL effect/decision-making"
N0, N1, N2, NI = 1120, 240, 240, 400

# ---- 正确解析两种格式 ----
se = np.loadtxt(base + "/spikesE.txt")
si = np.loadtxt(base + "/spikesI.txt")
me = np.loadtxt(base + "/output/spikesE_wang2002_mpi_coh51.2_seed4.txt")
mi = np.loadtxt(base + "/output/spikesI_wang2002_mpi_coh51.2_seed4.txt")

t_sE, id_sE = se[:, 1], se[:, 0].astype(int)          # (id, t_s)
t_sI = si[:, 1]
t_mE, id_mE = me[:, 0] * 0.001, me[:, 1].astype(int)  # (t_ms, id) -> s
t_mI = mi[:, 0] * 0.001

BIN = 0.01
bins = np.arange(0, 2.0 + BIN, BIN)
tc = (bins[:-1] + bins[1:]) / 2

def rate(t, ids, lo, hi):
    m = (ids >= lo) & (ids < hi)
    h, _ = np.histogram(t[m], bins)
    return h / (hi - lo) / BIN

def rateI(t):
    h, _ = np.histogram(t, bins)
    return h / NI / BIN

def ramp(t, ids, lo, hi, label):
    r = rate(t, ids, lo, hi)
    stim = (tc >= 0.5) & (tc < 1.6)
    r_s, tc_s = r[stim], tc[stim]
    base_r = r[(tc >= 0.1) & (tc < 0.5)].mean()
    peak = r_s.max()
    th = base_r + 0.1 * (peak - base_r), base_r + 0.9 * (peak - base_r)
    i10 = np.argmax(r_s > th[0]); i90 = np.argmax(r_s > th[1])
    t10, t90 = tc_s[i10], tc_s[i90]
    print(f"{label:<28} 基线={base_r:5.1f} Hz  峰值={peak:5.1f} Hz  "
          f"10%@{t10:.2f}s  90%@{t90:.2f}s  上升时间={1000*(t90-t10):5.0f} ms")

print("=" * 78)
print("刺激窗内 (0.5-1.5s) 分群体平均放电率 (Hz, spike 文件与 SpikeCount 一致):")
print(f"{'群体':<24}{'单GPU':>10}{'MPI':>10}")
for name, lo, hi in [("E0 lower (0-569)", 0, 570), ("E0 upper (570-1119)", 570, N0),
                     ("E1 sel", N0, N0 + N1), ("E2 sel", N0 + N1, N0 + N1 + N2)]:
    cs = ((id_sE >= lo) & (id_sE < hi) & (t_sE >= 0.5) & (t_sE < 1.5)).sum()
    cm = ((id_mE >= lo) & (id_mE < hi) & (t_mE >= 0.5) & (t_mE < 1.5)).sum()
    print(f"{name:<24}{cs/(hi-lo):>10.1f}{cm/(hi-lo):>10.1f}")
cnt_sI = ((t_sI >= 0.5) & (t_sI < 1.5)).sum()
cnt_mI = ((t_mI >= 0.5) & (t_mI < 1.5)).sum()
print(f"{'I':<24}{cnt_sI/NI:>10.1f}{cnt_mI/NI:>10.1f}")

print("-" * 78)
print("胜者 E1 爬升动力学 (10ms bin):")
ramp(t_sE, id_sE, N0, N0 + N1, "单GPU E1")
ramp(t_mE, id_mE, N0, N0 + N1, "MPI E1")
print("E0 upper (570-1119) 是否被裹挟:")
ramp(t_sE, id_sE, 570, N0, "单GPU E0upper")
ramp(t_mE, id_mE, 570, N0, "MPI E0upper")

# ---- master.log: 0.4ms 分辨率的批量计数时间序列 (SpikeCount 基准) ----
ml = np.loadtxt(base + "/log/log_wang2002_mpi_coh51.2_seed4/master.log",
                delimiter=",", comments="#")
b, e1c = ml[:, 0], ml[:, 2]
tb = b * 0.0004  # s
w = 25  # 10ms 滑动窗
e1_rate = np.convolve(e1c, np.ones(w) / w, mode="same") / N1 / 0.0004
stim = (tb >= 0.5) & (tb < 1.6)
base_r = e1_rate[(tb >= 0.1) & (tb < 0.5)].mean()
peak = e1_rate[stim].max()
r_s, tc_s = e1_rate[stim], tb[stim]
i10 = np.argmax(r_s > base_r + 0.1 * (peak - base_r))
i90 = np.argmax(r_s > base_r + 0.9 * (peak - base_r))
print(f"{'MPI E1 (master.log 基准)':<28} 基线={base_r:5.1f} Hz  峰值={peak:5.1f} Hz  "
      f"10%@{tc_s[i10]:.2f}s  90%@{tc_s[i90]:.2f}s  上升时间={1000*(tc_s[i90]-tc_s[i10]):5.0f} ms")

# ---------- 图 1: 诊断对比 (raster 放大 + 10ms rates) ----------
groups = [("E0 (0-570)", 0, 570, "0.6"), ("E0 (570-1120)", 570, N0, "0.25"),
          ("E1 sel", N0, N0 + N1, "tab:blue"), ("E2 sel", N0 + N1, N0 + N1 + N2, "tab:red")]
fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.28, wspace=0.16)
for j, (t, ids, ttl) in enumerate([(t_sE, id_sE, "Single-GPU PyGeNN"),
                                    (t_mE, id_mE, "GeNN+MPI (2 workers)")]):
    ax = fig.add_subplot(gs[0, j])
    ax.scatter(t, ids, s=0.4, c="k", marker=".", rasterized=True)
    for y in (N0, N0 + N1):
        ax.axhline(y, color="r", ls="--", lw=0.7, alpha=0.5)
    ax.set_xlim(0.4, 1.7); ax.set_ylim(0, 1600)
    ax.axvspan(0.5, 1.5, color="0.92", zorder=0)
    ax.set_title(f"{ttl} — raster (zoom)", fontsize=11)
    ax.set_ylabel("Neuron # (E)")
    ax = fig.add_subplot(gs[1, j])
    for name, lo, hi, c in groups:
        ax.plot(tc, rate(t, ids, lo, hi), color=c, lw=0.9, label=name)
    ax.plot(tc, rateI(t_sI if j == 0 else t_mI), color="green", lw=0.8, alpha=0.7, label="I")
    ax.axvspan(0.5, 1.5, color="0.92", zorder=0)
    ax.set_xlim(0.4, 1.7); ax.set_ylim(0, 60)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Rate (Hz, 10ms bin)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.grid(alpha=0.3)
fig.suptitle("Decision dynamics: single-GPU vs GeNN+MPI (coh=51.2%, seed=4) — CORRECTED")
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(base + "/output/diagnose_burst.png", dpi=140)
print("图已保存: output/diagnose_burst.png")

# ---------- 图 2: PPT 用对比图 (修正版, 替换 ppt_dm_compare.png) ----------
fig = plt.figure(figsize=(12.6, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.30, wspace=0.18)
ax = fig.add_subplot(gs[0, 0])
ax.axvspan(0.5, 1.5, color="0.92", zorder=0)
ax.scatter(t_sE, id_sE, s=0.4, c="k", marker=".", rasterized=True)
for y in (N0, N0 + N1):
    ax.axhline(y, color="r", ls="--", lw=0.7, alpha=0.5)
ax.set_title("Single-GPU PyGeNN", fontsize=12)
ax.set_ylabel("Neuron # (E)"); ax.set_xlim(0, 2); ax.set_ylim(0, 1600)
ax = fig.add_subplot(gs[0, 1])
ax.axvspan(0.5, 1.5, color="0.92", zorder=0)
ax.scatter(t_mE, id_mE, s=0.4, c="k", marker=".", rasterized=True)
for y in (N0, N0 + N1):
    ax.axhline(y, color="r", ls="--", lw=0.7, alpha=0.5)
ax.set_title("GeNN+MPI (2 workers x 2 GPUs)", fontsize=12)
ax.set_xlim(0, 2); ax.set_ylim(0, 1600)
ax = fig.add_subplot(gs[1, :])
ax.axvspan(0.5, 1.5, color="0.92", zorder=0)
rE1s, rE1m = rate(t_sE, id_sE, N0, N0+N1), rate(t_mE, id_mE, N0, N0+N1)
rE2s, rE2m = rate(t_sE, id_sE, N0+N1, N0+N1+N2), rate(t_mE, id_mE, N0+N1, N0+N1+N2)
ax.plot(tc, rE1s, color="tab:blue", lw=1.6, label="Sel-1 winner, single-GPU")
ax.plot(tc, rE1m, color="tab:blue", lw=1.3, ls="--", label="Sel-1 winner, MPI")
ax.plot(tc, rE2s, color="tab:red", lw=1.6, label="Sel-2 loser, single-GPU")
ax.plot(tc, rE2m, color="tab:red", lw=1.3, ls="--", label="Sel-2 loser, MPI")
ax.set_xlim(0, 2); ax.set_xlabel("Time (s)"); ax.set_ylabel("Rate (Hz)")
ax.legend(fontsize=9, ncol=2, loc="upper right")
fig.savefig(base + "/output/ppt_dm_compare.png", dpi=150, bbox_inches="tight")
print("图已保存: output/ppt_dm_compare.png (修正版)")
