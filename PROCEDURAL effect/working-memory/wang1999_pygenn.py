#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wang X-J (1999) "Synaptic Basis of Cortical Persistent Activity" 的 PyGeNN 5.2 复现
==================================================================================
论文: J. Neurosci. 19(21):9587-9603 (PMC6782911)

模型 (单记忆项集群, 全连接, 无选择性结构 —— Hebb 学习仅作辩护性引用):
  - 单房室 LIF; E 含钙激活 AHP 适应电流; I 无适应、无 I-I 互连
  - 突触双一阶级联: dx/dt=-x/tauX+a*delta, ds/dt=-s/tauS+x
    AMPA: tauX=0.05ms, tauS=2ms (不饱和); NMDA: tauX=2ms, tauS=80ms (50Hz 上饱和)
    GABAA 分流抑制: ds/dt=-s/tauI+aI(1-s)*delta, aI=0.9, tauI=10ms, VI=VL=-70mV
  - NMDA 镁阻断 (Jahr-Stevens): /(1+[Mg]exp(-0.062V)/3.57), [Mg]=1mM
  - 可选 STD (除性负反馈): 每脉冲 D*=(1-pU), dD/dt=(1-D)/tauD, tauD=500ms
  - 背景噪声: Poisson AMPA 样电流 (E: 0.06nA@2.5kHz, I: 0.04nA@2.0kHz)
  - 刺激: 去极化脉冲点火 -> 持续态; 超极化脉冲测试关闭

实验条件 (--cond):
  fig2      纯E AMPA+NMDA gAMPA=0.2 gNMDA=0.04, 持续态 ~40Hz + 关闭测试 (Fig.2)
  fig4      E-I AMPA+NMDA+GABA (0.7/0.07/0.2/0.02/0.1), 部分同步 ~8Hz (Fig.4)
  fig5_ampa 纯E 仅AMPA gAMPA=1.05 -> 持续态 >110Hz (Fig.5A)
  fig5_nmda 纯E 仅NMDA gNMDA=0.006 -> 低放电率持续态 (Fig.5C)
  fig8_tau80/tau18/tau17  E-I 反馈抑制 gGABA=0.03, tauE 扫描 (Fig.8, 稳态不变补偿)

GeNN 实现要点 (沿用 WB1996 已验证模式):
  - WUM: pre_spike_syn_code 脉冲跳变 + synapse_dynamics_code 每步积分 + addToPost(w*s)
  - PSM: injectCurrent(G*(V-E)), 末尾 inSyn=0 (连续动力学不清零会跨步累积)
  - NMDA 镁阻断写在 PSM (postsynaptic V 依赖)
  - DENSE 全连接 (Ne=1000 -> EE 10^6 突触, 含自连接占 0.1% 可忽略)
  - 漏电导 gL 高斯异质性 (Fig.2: mean 0.025, sd 0.003 uS) 用 READ_ONLY var 实现
"""
import argparse
import os
from time import perf_counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pygenn
from pygenn import GeNNModel, VarAccess, VarLocation, init_postsynaptic, init_var, \
    init_weight_update, create_var_ref
from pygenn.cuda_backend import DeviceSelect

# ----------------------------------------------------------------------------
# 神经元模型: 单房室 LIF + AHP(Ca) + Poisson 背景噪声电流
# 注: gL 用 READ_ONLY var (支持 Fig.2 的高斯异质性), VL 用 param (E/I 不同)
# ----------------------------------------------------------------------------
WANG1999_NEURON = pygenn.create_neuron_model(
    "Wang1999_LIF",
    params=["C", "gL0", "VL", "Vth", "Vreset", "tauRef",
            "gAHP", "VK", "tauCa", "alphaCa",
            "tauNoise", "iNoise", "rateNoise"],
    vars=[("V", "scalar", VarAccess.READ_WRITE),
          ("RefracTime", "scalar", VarAccess.READ_WRITE),
          ("Ca", "scalar", VarAccess.READ_WRITE),
          ("Inoise", "scalar", VarAccess.READ_WRITE),
          ("gL", "scalar", VarAccess.READ_ONLY),
          ("Iext", "scalar", VarAccess.READ_ONLY)],
    sim_code="""
        // gL0 为占位 (实际用 per-neuron var gL, 支持高斯异质性)
        if (gennrand_uniform() < rateNoise * dt) { Inoise += iNoise; }
        if (RefracTime <= 0.0) {
            const scalar Ileak = gL * (V - VL);
            const scalar Iahp  = gAHP * Ca * (V - VK);
            V += (-Ileak - Iahp - Isyn + Iext + Inoise) / C * dt;
        } else {
            RefracTime -= dt;
        }
        Ca -= Ca / tauCa * dt;
        Inoise -= Inoise / tauNoise * dt;
    """,
    threshold_condition_code="(RefracTime <= 0.0) && (V >= Vth)",
    reset_code="""
        V = Vreset;
        RefracTime = tauRef;
        Ca += alphaCa;
    """,
)

# ----------------------------------------------------------------------------
# 突触 WUM: AMPA/NMDA 双一阶级联 + 可选 STD; GABA 单级饱和 (分流)
# ----------------------------------------------------------------------------
WU_EXC = pygenn.create_weight_update_model(
    "Wang1999_Exc",
    params=["tauX", "tauS", "tauD", "pU"],
    vars=[("w", "scalar", VarAccess.READ_ONLY),
          ("x", "scalar", VarAccess.READ_WRITE),
          ("s", "scalar", VarAccess.READ_WRITE),
          ("D", "scalar", VarAccess.READ_WRITE)],
    pre_spike_syn_code="""
        x += D;
        D *= (1.0 - pU);
    """,
    synapse_dynamics_code="""
        x -= x / tauX * dt;
        s += (-s / tauS + x) * dt;
        D += (1.0 - D) / tauD * dt;
        addToPost(w * s);
    """,
)

WU_GABA = pygenn.create_weight_update_model(
    "Wang1999_GABA",
    params=["tauS", "alphaI"],
    vars=[("w", "scalar", VarAccess.READ_ONLY),
          ("s", "scalar", VarAccess.READ_WRITE)],
    pre_spike_syn_code="s += alphaI * (1.0 - s);",
    synapse_dynamics_code="""
        s -= s / tauS * dt;
        addToPost(w * s);
    """,
)

# ----------------------------------------------------------------------------
# PSM: 电导电流 (AMPA/GABA  plain; NMDA 含镁阻断); inSyn 手动清零
# ----------------------------------------------------------------------------
PSM_PLAIN = pygenn.create_postsynaptic_model(
    "Wang1999_plain",
    params=[("E_syn", "scalar")],
    vars=[("G_syn", "scalar", VarAccess.READ_WRITE)],
    neuron_var_refs=[("V", "scalar")],
    sim_code="""
        G_syn = inSyn;
        injectCurrent(G_syn * (V - E_syn));
        inSyn = 0.0;
    """,
)
PSM_NMDA = pygenn.create_postsynaptic_model(
    "Wang1999_NMDA",
    params=[("E_syn", "scalar"), ("Mg", "scalar")],
    vars=[("G_syn", "scalar", VarAccess.READ_WRITE)],
    neuron_var_refs=[("V", "scalar")],
    sim_code="""
        G_syn = inSyn;
        injectCurrent(G_syn * (V - E_syn) / (1.0 + Mg * exp(-0.062 * V) / 3.57));
        inSyn = 0.0;
    """,
)

# ----------------------------------------------------------------------------
# 实验条件预设 (电导为群体归一化有效值, 单位 uS; 每突触 w = g/N_pre)
# ----------------------------------------------------------------------------
CONDS = {
    # Fig.2: 纯 E 网络, AMPA+NMDA, gL 高斯异质, 点火+关闭测试
    "fig2": dict(Ni=0, gAMPA_EE=0.2, gNMDA_EE=0.04, gAMPA_EI=0.0, gNMDA_EI=0.0,
                 gGABA=0.0, gAHP=0.0, gl_het=0.003, I0=0.0, kill=True),
    # Fig.4: E-I 网络, 部分同步 ~8Hz
    "fig4": dict(Ni=200, gAMPA_EE=0.7, gNMDA_EE=0.07, gAMPA_EI=0.2, gNMDA_EI=0.02,
                 gGABA=0.1, gAHP=0.0, gl_het=0.0, I0=0.0, kill=False),
    # Fig.5A: 纯 E 仅 AMPA
    "fig5_ampa": dict(Ni=0, gAMPA_EE=1.05, gNMDA_EE=0.0, gAMPA_EI=0.0, gNMDA_EI=0.0,
                      gGABA=0.0, gAHP=0.0, gl_het=0.0, I0=0.0, kill=True),
    # Fig.5C: 纯 E 仅 NMDA
    "fig5_nmda": dict(Ni=0, gAMPA_EE=0.0, gNMDA_EE=0.006, gAMPA_EI=0.0, gNMDA_EI=0.0,
                      gGABA=0.0, gAHP=0.0, gl_het=0.0, I0=0.0, kill=True),
    # Fig.8: E-I 反馈抑制, tauE 扫描 (兴奋通道按 NMDA 参考稳态做幅度补偿)
    "fig8_tau80": dict(Ni=200, gAMPA_EE=0.0, gNMDA_EE=1.2, gAMPA_EI=0.0, gNMDA_EI=0.4,
                       gGABA=0.03, gAHP=0.0, gl_het=0.0, I0=0.04, kill=True, tauE=80.0),
    "fig8_tau18": dict(Ni=200, gAMPA_EE=0.0, gNMDA_EE=1.2, gAMPA_EI=0.0, gNMDA_EI=0.4,
                       gGABA=0.03, gAHP=0.0, gl_het=0.0, I0=0.04, kill=True, tauE=18.0),
    "fig8_tau17": dict(Ni=200, gAMPA_EE=0.0, gNMDA_EE=1.2, gAMPA_EI=0.0, gNMDA_EI=0.4,
                       gGABA=0.03, gAHP=0.0, gl_het=0.0, I0=0.04, kill=True, tauE=17.0),
}


def main():
    ap = argparse.ArgumentParser(description="Wang 1999 persistent activity — PyGeNN")
    ap.add_argument("--cond", type=str, default="fig2", choices=list(CONDS.keys()))
    ap.add_argument("--Ne", type=int, default=1000)
    ap.add_argument("--duration", type=float, default=3500.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1999)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--stim-amp", type=float, default=0.5, help="点火脉冲幅度 nA")
    ap.add_argument("--stim-on", type=float, default=500.0)
    ap.add_argument("--stim-off", type=float, default=800.0)
    ap.add_argument("--kill-amp", type=float, default=-0.5, help="关闭脉冲幅度 nA")
    ap.add_argument("--kill-on", type=float, default=2500.0)
    ap.add_argument("--kill-off", type=float, default=2700.0)
    ap.add_argument("--pU", type=float, default=0.0, help="STD 强度 (0=无)")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    cfg = dict(CONDS[args.cond])
    Ne, Ni = args.Ne, cfg["Ni"]
    tauE = cfg.get("tauE", 80.0)
    # Fig.8 tauE 扫描: 兴奋通道时间常数按 tauE 缩放 (两级同比), 权重补偿保持
    # 稳态驱动不变 (参考 NMDA: tauX*tauS = 2*80 = 160)
    taux_E, taus_E = 2.0 * tauE / 80.0, tauE
    w_comp = 160.0 / (taux_E * taus_E)

    # ---- 仿真窗口参数 ----
    T, dt = args.duration, args.dt
    n_steps = int(round(T / dt))
    tag = args.tag if args.tag else args.cond
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(outdir, exist_ok=True)

    print("=" * 70)
    print(f"Wang 1999 PyGeNN 复现 — 条件 {args.cond}")
    print(f"Ne={Ne}, Ni={Ni}, T={T} ms, dt={dt}, seed={args.seed}")
    print(f"gEE: AMPA={cfg['gAMPA_EE']}, NMDA={cfg['gNMDA_EE']}; "
          f"gEI: AMPA={cfg['gAMPA_EI']}, NMDA={cfg['gNMDA_EI']}; GABA={cfg['gGABA']}")
    if "tauE" in cfg:
        print(f"tauE={tauE} ms (taux={taux_E:.3f}, taus={taus_E:.1f}, w_comp={w_comp:.4f})")
    print("=" * 70)

    rng = np.random.default_rng(args.seed)
    model = GeNNModel("float", f"wang1999_{tag}",
                      device_select_method=DeviceSelect.MANUAL,
                      manual_device_id=args.gpu)
    model.dt = dt
    model.timing_enabled = True
    model.default_var_location = VarLocation.HOST_DEVICE

    # ---- 神经元参数 ----
    e_params = {"C": 0.5, "gL0": 0.025, "VL": -70.0, "Vth": -52.0, "Vreset": -59.0,
                "tauRef": 2.0, "gAHP": cfg["gAHP"], "VK": -85.0, "tauCa": 80.0,
                "alphaCa": 0.2, "tauNoise": 2.0, "iNoise": 0.06, "rateNoise": 2.5}
    i_params = {"C": 0.2, "gL0": 0.02, "VL": -65.0, "Vth": -52.0, "Vreset": -60.0,
                "tauRef": 1.0, "gAHP": 0.0, "VK": -85.0, "tauCa": 80.0,
                "alphaCa": 0.0, "tauNoise": 2.0, "iNoise": 0.04, "rateNoise": 2.0}

    gL_E = np.clip(0.025 + cfg["gl_het"] * rng.standard_normal(Ne), 0.005, None)
    V0_E = -70.0 + 3.0 * rng.standard_normal(Ne)
    e_init = {"V": V0_E, "RefracTime": 0.0, "Ca": 0.0, "Inoise": 0.0,
              "gL": gL_E, "Iext": cfg["I0"]}
    pop_E = model.add_neuron_population("E", Ne, WANG1999_NEURON, e_params, e_init)
    pop_E.spike_recording_enabled = True

    pop_I = None
    if Ni > 0:
        V0_I = -65.0 + 3.0 * rng.standard_normal(Ni)
        i_init = {"V": V0_I, "RefracTime": 0.0, "Ca": 0.0, "Inoise": 0.0,
                  "gL": np.full(Ni, 0.02), "Iext": cfg["I0"]}
        pop_I = model.add_neuron_population("I", Ni, WANG1999_NEURON, i_params, i_init)
        pop_I.spike_recording_enabled = True

    # ---- 突触群体 ----
    def add_exc(pre, post, g_eff, tauX, tauS, nmda, n_pre, wcomp=1.0):
        """g_eff 为群体归一化电导 (uS), 每突触 w = g_eff*wcomp/n_pre"""
        if g_eff <= 0:
            return
        w = g_eff * wcomp / n_pre
        wu = init_weight_update(
            WU_EXC, {"tauX": tauX, "tauS": tauS, "tauD": 500.0, "pU": args.pU},
            {"w": w, "x": 0.0, "s": 0.0, "D": 1.0})
        if nmda:
            psm = init_postsynaptic(PSM_NMDA, {"E_syn": 0.0, "Mg": 1.0}, {"G_syn": 0.0},
                                    var_refs={"V": create_var_ref(post, "V")})
        else:
            psm = init_postsynaptic(PSM_PLAIN, {"E_syn": 0.0}, {"G_syn": 0.0},
                                    var_refs={"V": create_var_ref(post, "V")})
        model.add_synapse_population(
            f"syn_{pre.name}_{post.name}_{'NMDA' if nmda else 'AMPA'}", "DENSE",
            pre, post, wu, psm)

    # E->E (fig8 条件用缩放后的 tauE 通道, 其余用真实 AMPA/NMDA 通道)
    if "tauE" in cfg:
        add_exc(pop_E, pop_E, cfg["gNMDA_EE"], taux_E, taus_E, True, Ne, wcomp=w_comp)
    else:
        add_exc(pop_E, pop_E, cfg["gAMPA_EE"], 0.05, 2.0, False, Ne)
        add_exc(pop_E, pop_E, cfg["gNMDA_EE"], 2.0, 80.0, True, Ne)
    if pop_I is not None:
        if "tauE" in cfg:
            add_exc(pop_E, pop_I, cfg["gNMDA_EI"], taux_E, taus_E, True, Ne, wcomp=w_comp)
        else:
            add_exc(pop_E, pop_I, cfg["gAMPA_EI"], 0.05, 2.0, False, Ne)
            add_exc(pop_E, pop_I, cfg["gNMDA_EI"], 2.0, 80.0, True, Ne)
        # I->E 分流 GABA (VI = VL = -70)
        if cfg["gGABA"] > 0:
            w = cfg["gGABA"] / Ni
            model.add_synapse_population(
                "syn_I_E_GABA", "DENSE", pop_I, pop_E,
                init_weight_update(WU_GABA, {"tauS": 10.0, "alphaI": 0.9},
                                   {"w": w, "s": 0.0}),
                init_postsynaptic(PSM_PLAIN, {"E_syn": -70.0}, {"G_syn": 0.0},
                                  var_refs={"V": create_var_ref(pop_E, "V")}))

    t0 = perf_counter()
    model.build()
    model.load(num_recording_timesteps=n_steps)
    print(f"构建+加载完成 ({perf_counter()-t0:.1f}s), 开始仿真 {n_steps} 步...")

    # ---- 刺激调度 (Iext 推送到 E; 点火 + 可选关闭) ----
    V_rec, t_rec = [], []
    rec_every = 20  # 0.4 ms
    stim_state, kill_state = False, False

    t_start = perf_counter()
    for step in range(1, n_steps + 1):
        t = step * dt
        in_stim = args.stim_on <= t < args.stim_off
        if in_stim and not stim_state:
            stim_state = True
            pop_E.vars["Iext"].view[:] = cfg["I0"] + args.stim_amp
            pop_E.vars["Iext"].push_to_device()
            print(f"  点火脉冲 ON  t={t:.0f} ms (+{args.stim_amp} nA)")
        elif not in_stim and stim_state:
            stim_state = False
            pop_E.vars["Iext"].view[:] = cfg["I0"]
            pop_E.vars["Iext"].push_to_device()
            print(f"  点火脉冲 OFF t={t:.0f} ms")
        in_kill = cfg["kill"] and (args.kill_on <= t < args.kill_off)
        if in_kill and not kill_state:
            kill_state = True
            pop_E.vars["Iext"].view[:] = cfg["I0"] + args.kill_amp
            pop_E.vars["Iext"].push_to_device()
            print(f"  关闭脉冲 ON  t={t:.0f} ms ({args.kill_amp} nA)")
        elif not in_kill and kill_state:
            kill_state = False
            pop_E.vars["Iext"].view[:] = cfg["I0"]
            pop_E.vars["Iext"].push_to_device()
            print(f"  关闭脉冲 OFF t={t:.0f} ms")

        model.step_time()
        if step % rec_every == 0:
            pop_E.vars["V"].pull_from_device()
            V_rec.append(pop_E.vars["V"].view[:4].copy())
            t_rec.append(t)
    wall = perf_counter() - t_start
    print(f"仿真完成: {wall:.1f}s 墙钟 ({T/wall:.0f} ms/s)")

    model.pull_recording_buffers_from_device()
    spk_tE, spk_idE = pop_E.spike_recording_data[0]
    spk_tE = np.asarray(spk_tE, dtype=float)
    spk_idE = np.asarray(spk_idE, dtype=int)
    if pop_I is not None:
        spk_tI, spk_idI = pop_I.spike_recording_data[0]
        spk_tI, spk_idI = np.asarray(spk_tI, float), np.asarray(spk_idI, int)
    else:
        spk_tI = np.empty(0); spk_idI = np.empty(0, dtype=int)

    # ---- 分析 ----
    def wrate(t_, ids, lo, hi, t0, t1):
        m = (ids >= lo) & (ids < hi) & (t_ >= t0) & (t_ < t1)
        return m.sum() / max(hi - lo, 1) / ((t1 - t0) / 1000.0)

    r_rest = wrate(spk_tE, spk_idE, 0, Ne, 100.0, args.stim_on)
    r_pers = wrate(spk_tE, spk_idE, 0, Ne, 1000.0, min(2400.0, args.kill_on))
    r_post = wrate(spk_tE, spk_idE, 0, Ne, args.kill_off + 200.0, T - 100.0) \
        if cfg["kill"] else float("nan")
    r_I = wrate(spk_tI, spk_idI, 0, max(Ni, 1), 1000.0, 2400.0) if Ni else float("nan")

    # PSTH (1ms) 与振荡峰
    edges = np.arange(0, T + 1.0, 1.0)
    psth, _ = np.histogram(spk_tE, bins=edges)
    pop_rate = psth / 1e-3 / Ne
    t_psth = edges[:-1] + 0.5
    seg = (t_psth >= 1000.0) & (t_psth <= min(2400.0, args.kill_on))
    x = pop_rate[seg] - pop_rate[seg].mean()
    if len(x) > 16:
        P = np.abs(np.fft.rfft(x)) ** 2
        f_ax = np.fft.rfftfreq(len(x), d=1e-3)
        m5 = f_ax >= 5.0
        peak_freq = float(f_ax[m5][np.argmax(P[m5])])
        osc_power = float(P[m5].max() / (np.sum(P[m5]) + 1e-12))
    else:
        peak_freq, osc_power = 0.0, 0.0

    print("-" * 70)
    print(f"E 静息放电率 (100-{args.stim_on:.0f}ms):      {r_rest:.1f} Hz")
    print(f"E 持续态放电率 (1000-{min(2400.0, args.kill_on):.0f}ms): {r_pers:.1f} Hz")
    if cfg["kill"]:
        print(f"E 关闭脉冲后放电率 ({args.kill_off+200:.0f}-{T-100:.0f}ms): {r_post:.1f} Hz "
              f"({'已关闭' if r_post < r_rest + 2 else '未关闭/恢复'})")
    if Ni:
        print(f"I 持续态放电率: {r_I:.1f} Hz")
    print(f"持续态 PSTH 振荡峰: {peak_freq:.1f} Hz (相对功率 {osc_power:.2f})")
    print("-" * 70)

    # ---- 绘图 ----
    V_rec = np.array(V_rec); t_rec = np.array(t_rec)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    ax = axes[0, 0]
    if len(spk_tE):
        ax.plot(spk_tE, spk_idE, '.', ms=0.5, c='k', rasterized=True)
    if Ni and len(spk_tI):
        ax.plot(spk_tI, spk_idI + Ne, '.', ms=0.7, c='r', rasterized=True)
    ax.axvspan(args.stim_on, args.stim_off, color='orange', alpha=0.12)
    if cfg["kill"]:
        ax.axvspan(args.kill_on, args.kill_off, color='b', alpha=0.10)
    ax.set_xlim(0, T); ax.set_ylim(0, Ne + Ni + 1)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron # (E black / I red)")
    ax.set_title(f"Raster — {args.cond}")

    ax = axes[0, 1]
    ax.plot(t_psth, pop_rate, c='k', lw=0.7)
    ax.axvspan(args.stim_on, args.stim_off, color='orange', alpha=0.12)
    if cfg["kill"]:
        ax.axvspan(args.kill_on, args.kill_off, color='b', alpha=0.10)
    ax.axhline(50, color='r', ls='--', lw=0.8, alpha=0.6)
    ax.text(T * 0.98, 52, "50 Hz (生理上限)", color='r', fontsize=8, ha='right')
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("E pop. rate (Hz)")
    ax.set_title(f"Population rate (persistent {r_pers:.1f} Hz)")

    ax = axes[1, 0]
    for k in range(min(3, V_rec.shape[1])):
        ax.plot(t_rec, V_rec[:, k] + k * 80, lw=0.6)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("V (mV, offset)")
    ax.set_title("Sample E membrane potentials")

    ax = axes[1, 1]
    if len(x) > 16:
        Pn = 10 * np.log10(P / max(P.max(), 1e-12) + 1e-12)
        ax.plot(f_ax[m5], Pn[m5], c='b', lw=1.0)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Power (dB)")
        ax.set_title(f"PSTH spectrum (peak {peak_freq:.1f} Hz)")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Wang 1999 [{args.cond}]  Ne={Ne} Ni={Ni}  "
                 f"persist={r_pers:.1f} Hz, peak={peak_freq:.1f} Hz", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png_path = os.path.join(outdir, f"wang1999_{tag}.png")
    fig.savefig(png_path, dpi=130)
    print(f"图已保存: {png_path}")

    npz_path = os.path.join(outdir, f"wang1999_{tag}.npz")
    np.savez_compressed(npz_path, spk_tE=spk_tE, spk_idE=spk_idE,
                        spk_tI=spk_tI, spk_idI=spk_idI,
                        V_rec=V_rec, t_rec=t_rec, pop_rate=pop_rate, t_psth=t_psth,
                        metrics=dict(r_rest=r_rest, r_pers=r_pers, r_post=r_post,
                                     r_I=r_I, peak_freq=peak_freq, wall_s=wall),
                        params=dict(cond=args.cond, Ne=Ne, Ni=Ni, T=T, dt=dt,
                                    seed=args.seed, **{k: v for k, v in cfg.items()}))
    print(f"数据已保存: {npz_path}")


if __name__ == "__main__":
    main()
