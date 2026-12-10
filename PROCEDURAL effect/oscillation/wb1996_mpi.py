#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wang & Buzsaki (1996) ING 模型的 GeNN+MPI (MAM_MPI 框架) 迁移版
==================================================================================
论文: "Gamma Oscillation by Synaptic Inhibition in a Hippocampal Interneuronal
      Network Model", J. Neurosci. 16(20):6402-6413

与单 GPU 版 wb1996_genn.py 的关系 —— 框架迁移验证 (PROCEDURAL effect 系列):
  单 GPU 版: 门控变量 s 是 per-synapse 状态, 在 WUM 内由 V_pre 驱动,
             addToPost(w*s) 每 dt 聚合, 全程 GPU 自治。
  本版:      利用 s_ij 只依赖突触前神经元 i (同一 ODE/同一初值) 的事实,
             把 s 精确降为 per-neuron 变量 s_i, 留在 worker 的 GPU 上
             由本地 V 驱动 (动力学零近似);
             跨神经元耦合 G_j = sum_i W[i,j]*s_i 移到 host 主进程,
             按 batch (默认 20 步 = 0.4 ms) 批量更新并推回各 worker。
             ==> 唯一近似: 批次内 G_in 冻结 (分段常数),
                 这正是待验证的 "GeNN-MPI 框架效应"。

MAM_MPI 架构对应:
  - N=100 个中间神经元按连续编号切分为 num_workers 个 "area",
    每个 area 一个 worker 进程 + 一块 GPU (对应 MAM_MPI 每脑区一进程)
  - 连接 (固定出度, 无放回, 排除自连, w=0.1/Msyn) 由主进程 host 侧持有;
    与单 GPU 版同种子 -> 连接矩阵逐元素一致, 消除对比混淆因素
  - 通信协议与 wang2002_mpi.py / MAM_MPI 一致:
    每 batch: worker 拉取 s 与 SpikeCount -> 发主进程 ->
    主进程聚合计算 G = W^T.s -> 广播对应切片 -> worker 推回 GPU
  - SpikeCount 批量脉冲计数; recording buffer 全程记录, 结束一次性拉回绘图

用法:
  python wb1996_mpi.py                        # 默认: Msyn=100, 2 workers, GPU 0 1
  python wb1996_mpi.py --Msyn 60              # 稀疏连接 (论文 Fig.8 条件)
  python wb1996_mpi.py --Msyn 30 --tag desync # 论文 Fig.9 条件
  python wb1996_mpi.py --batch-steps 1        # 每步更新耦合 (近似下限, 对照用)
  python wb1996_mpi.py --num-workers 4 --gpu-ids 0 0 1 1
"""
import argparse
import os
import time
from multiprocessing import Process, Queue
from time import perf_counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pygenn
from pygenn import GeNNModel, VarAccess, VarLocation
from pygenn.cuda_backend import DeviceSelect

REC_EVERY = 5                     # V 轨迹记录间隔 (步), 与单 GPU 版一致 (0.1 ms)

# ----------------------------------------------------------------------------
# 神经元模型: WB1996 HH 中间神经元 + per-neuron 门控变量 s + host 推送 G_in
#   s 由本地 V 精确驱动 (与单 GPU 版 per-synapse s 数学等价);
#   G_in 为本神经元接收的总抑制电导, 由主进程每 batch 推送, 批内冻结
# ----------------------------------------------------------------------------
WB_HH_MPI = pygenn.create_neuron_model(
    "WB1996_HH_MPI",
    params=["gL", "EL", "gNa", "ENa", "gK", "EK", "phi", "C", "Vthresh",
            "alpha_syn", "beta_syn", "theta_syn", "E_syn"],
    vars=[("V", "scalar", VarAccess.READ_WRITE),
          ("h", "scalar", VarAccess.READ_WRITE),
          ("n", "scalar", VarAccess.READ_WRITE),
          ("spiked", "scalar", VarAccess.READ_WRITE),
          ("s", "scalar", VarAccess.READ_WRITE),
          ("SpikeCount", "scalar", VarAccess.READ_WRITE),
          ("Iapp", "scalar", VarAccess.READ_ONLY),
          ("G_in", "scalar", VarAccess.READ_ONLY)],
    sim_code="""
        // alpha_m 奇异点 V=-35 极限为 1
        const scalar u_m = -0.1 * (V + 35.0);
        scalar a_m;
        if (u_m > -1.0e-6 && u_m < 1.0e-6) { a_m = 1.0; }
        else { a_m = u_m / (exp(u_m) - 1.0); }
        const scalar b_m = 4.0 * exp(-(V + 60.0) / 18.0);
        const scalar m_inf = a_m / (a_m + b_m);

        const scalar a_h = 0.07 * exp(-(V + 58.0) / 20.0);
        const scalar b_h = 1.0 / (exp(-0.1 * (V + 28.0)) + 1.0);

        // alpha_n 奇异点极限 0.1
        const scalar u_n = -0.1 * (V + 34.0);
        scalar a_n;
        if (u_n > -1.0e-6 && u_n < 1.0e-6) { a_n = 0.1; }
        else { a_n = 0.1 * u_n / (exp(u_n) - 1.0); }
        const scalar b_n = 0.125 * exp(-(V + 44.0) / 80.0);

        const scalar I_Na = gNa * m_inf * m_inf * m_inf * h * (V - ENa);
        const scalar I_K  = gK * n * n * n * n * (V - EK);
        const scalar I_L  = gL * (V - EL);
        // 抑制性突触电流: G_in 由主进程按 batch 推送 (批内分段常数)
        const scalar I_syn = G_in * (V - E_syn);
        V += ((-I_Na - I_K - I_L - I_syn + Iapp) / C) * dt;

        h += phi * (a_h * (1.0 - h) - b_h * h) * dt;
        n += phi * (a_n * (1.0 - n) - b_n * n) * dt;
        h = fmin(1.0, fmax(0.0, h));
        n = fmin(1.0, fmax(0.0, n));

        // GABAA 分级释放: ds/dt = alpha*F(V)*(1-s) - beta*s (本地精确积分)
        const scalar F = 1.0 / (1.0 + exp(-(V - theta_syn) / 2.0));
        s += (alpha_syn * F * (1.0 - s) - beta_syn * s) * dt;

        // 尖峰结束后解除状态位, 允许下一次上穿触发
        if (V < Vthresh - 5.0) { spiked = 0.0; }
    """,
    threshold_condition_code="(V >= Vthresh) && (spiked == 0.0)",
    reset_code="""
        spiked = 1.0;
        SpikeCount += 1.0f;
    """,
)


# ----------------------------------------------------------------------------
# 连接生成 —— 与 wb1996_genn.py 逐行一致: 同种子 -> 同矩阵, 消除对比混淆
# ----------------------------------------------------------------------------
def build_connectivity(N, Msyn, seed, w_per_syn):
    """每个突触前神经元无放回抽取 Msyn 个突触后目标, 排除自连接
    (固定出度, 入度 ~ Poisson 涨落; 入度涨落是 M 小同步差的关键)。
    返回稠密权重矩阵 W (行=突触前, 列=突触后)。"""
    rng = np.random.default_rng(seed)
    M = min(Msyn, N - 1)
    W = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        pool = np.delete(np.arange(N), i)
        tgts = rng.choice(pool, size=M, replace=False)
        W[i, tgts] = w_per_syn
    return W


# ----------------------------------------------------------------------------
# 相干性度量 —— 与 wb1996_genn.py 逐行一致
# ----------------------------------------------------------------------------
def compute_kappa(spk_t, spk_id, N, t0, t1, bin_ms=5.0):
    """论文相干性度量: 稳态段 spike count (bin_ms 时间窗) 的神经元对 Pearson 相关平均"""
    n_bins = int((t1 - t0) / bin_ms)
    counts = np.zeros((N, n_bins))
    sel = (spk_t >= t0) & (spk_t < t1)
    idx = ((spk_t[sel] - t0) / bin_ms).astype(int)
    idx = np.clip(idx, 0, n_bins - 1)
    np.add.at(counts, (spk_id[sel].astype(int), idx), 1)
    active = np.where(counts.sum(axis=1) > 0)[0]
    if len(active) < 2:
        return 0.0
    v = counts[active].var(axis=1)
    good = active[v > 0]
    if len(good) < 2:
        return 0.0
    C = np.corrcoef(counts[good])
    ll = np.tril(np.ones((len(good), len(good)), bool), -1)
    kk = float(np.mean(C[ll]))
    return 0.0 if np.isnan(kk) else kk


# ----------------------------------------------------------------------------
# 神经元切分 —— 类似 MAM_MPI 的 split_indices: 连续编号均匀切块
# ----------------------------------------------------------------------------
def split_neurons(N, num_workers):
    """N 个神经元连续切分为 num_workers 个 area, 返回 [(start, end), ...]"""
    chunk = (N + num_workers - 1) // num_workers
    return [(i * chunk, min((i + 1) * chunk, N))
            for i in range(num_workers) if i * chunk < N]


# ----------------------------------------------------------------------------
# Worker 进程函数 —— 类似 MAM_MPI 的 Part()
# ----------------------------------------------------------------------------
def Part(worker_id, gpu_id, start, end, init_pack, model_name, args,
         to_master, from_master, done_queue, final_queue):
    """
    每个 worker 负责 [start, end) 的神经元, 在指定 GPU 上运行。

    通信协议 (与 wang2002_mpi.py / MAM_MPI 一致):
      1. 运行 batch_steps 步 (GPU 自治, s 由本地 V 精确驱动, G_in 用上一批值)
      2. 拉取 s 与 SpikeCount (delta) -> 发送到主进程
      3. done_queue.put(worker_id) 通知主进程
      4. from_master.get() 等待主进程聚合后的 G_in 切片
      5. 推送 G_in 到 GPU -> 下一批
    """
    n_local = end - start
    batch_steps = args.batch_steps
    dt = args.dt
    print(f"[Worker {worker_id}] 启动, GPU={gpu_id}, "
          f"神经元 [{start},{end}) 共 {n_local} 个, batch_steps={batch_steps}", flush=True)

    # ---- 创建 GeNN 模型 (无突触群体: 耦合全部经 host 推送) ----
    model = GeNNModel("float",
                      f"GenCODE/wb1996_mpi_w{worker_id}_dev{gpu_id}_nw{args.num_workers}",
                      device_select_method=DeviceSelect.MANUAL,
                      manual_device_id=gpu_id)
    model.dt = dt
    model.timing_enabled = True
    model.default_var_location = VarLocation.HOST_DEVICE

    nparams = {"gL": 0.1, "EL": -65.0, "gNa": 35.0, "ENa": 55.0, "gK": 9.0,
               "EK": -90.0, "phi": 5.0, "C": 1.0, "Vthresh": -20.0,
               "alpha_syn": 2.0, "beta_syn": 0.1, "theta_syn": 0.0,
               "E_syn": -75.0}
    ninit = {"V": init_pack["V0"], "h": 0.6, "n": 0.3, "spiked": 0.0,
             "s": 0.0, "SpikeCount": 0.0, "Iapp": init_pack["Iapp"], "G_in": 0.0}
    pop = model.add_neuron_population("inh", n_local, WB_HH_MPI, nparams, ninit)
    pop.spike_recording_enabled = True

    # ---- 编译和加载: recording buffer 覆盖整个仿真, 结束时一次性拉回 ----
    t0 = perf_counter()
    model.build()
    build_time = perf_counter() - t0
    duration_steps = int(round(args.duration / dt))
    t0 = perf_counter()
    model.load(num_recording_timesteps=duration_steps)
    load_time = perf_counter() - t0
    print(f"[Worker {worker_id}] build={build_time:.2f}s, load={load_time:.2f}s", flush=True)

    # ---- 日志 (MAM_MPI 风格) ----
    os.makedirs(f"log/log_{model_name}", exist_ok=True)
    log_path = f"log/log_{model_name}/worker_{worker_id}.log"
    open(log_path, "w").close()
    with open(log_path, "a") as f:
        f.write(f"{n_local},1,0,0,"
                f"{build_time*1000:.2f},{load_time*1000:.2f}\n")

    # ---- V 轨迹记录缓冲 ----
    n_rec = duration_steps // REC_EVERY
    V_rec = np.zeros((n_rec, n_local), dtype=np.float32)
    ir = 0

    prev_spike_count = 0.0
    local_step = 0
    log_buffer = []
    log_flush_interval = 200
    t_start = perf_counter()

    while model.t < args.duration:
        # ============================================================
        # 1) 运行 batch_steps 步 (GPU 自治, G_in 冻结为上一批的值)
        # ============================================================
        t_batch0 = perf_counter()
        for _ in range(batch_steps):
            if model.t >= args.duration:
                break
            model.step_time()
            local_step += 1
            if local_step % REC_EVERY == 0 and ir < n_rec:
                pop.vars["V"].pull_from_device()
                V_rec[ir] = pop.vars["V"].view[:]
                ir += 1
        t_batch1 = perf_counter()

        # ============================================================
        # 2) 拉取 s 与 SpikeCount (delta), 发送主进程
        # ============================================================
        t_pull0 = perf_counter()
        pop.vars["s"].pull_from_device()
        s_local = pop.vars["s"].view[:].copy()
        pop.vars["SpikeCount"].pull_from_device()
        cur_count = float(np.sum(pop.vars["SpikeCount"].view[:]))
        spike_count = int(cur_count - prev_spike_count)
        prev_spike_count = cur_count
        t_pull1 = perf_counter()

        to_master.put({"worker_id": worker_id,
                       "s": s_local,
                       "spike_count": spike_count,
                       "timestamp": time.perf_counter()})
        done_queue.put(worker_id)

        # ============================================================
        # 3) 等待主进程回复 G_in 切片
        # ============================================================
        reply = from_master.get()
        if reply["type"] == "stop":
            break

        # ============================================================
        # 4) 推送 G_in 到 GPU, 进入下一批
        # ============================================================
        t_push0 = perf_counter()
        pop.vars["G_in"].view[:] = reply["G_in"]
        pop.vars["G_in"].push_to_device()
        t_push1 = perf_counter()

        # ============================================================
        # 5) 日志 (MAM_MPI 风格: 步, GPU步时, 拉取, 推送, 批总时)
        # ============================================================
        log_buffer.append(
            f"{model.timestep},"
            f"{(t_batch1 - t_batch0) * 1000:.3f},"
            f"{(t_pull1 - t_pull0) * 1000:.3f},"
            f"{(t_push1 - t_push0) * 1000:.3f},"
            f"{(t_push1 - t_batch0) * 1000:.3f}"
        )
        if len(log_buffer) >= log_flush_interval:
            with open(log_path, "a") as f:
                f.write("\n".join(log_buffer) + "\n")
            log_buffer.clear()

        if (local_step // batch_steps) % 200 == 0 and local_step % (batch_steps * 200) < batch_steps:
            elapsed = perf_counter() - t_start
            pct = 100.0 * model.t / args.duration
            print(f"[Worker {worker_id}] {pct:.1f}% "
                  f"({model.t:.0f}/{args.duration:.0f} ms) elapsed {elapsed:.1f}s", flush=True)

    # ---- 写入总时间 ----
    total_time = perf_counter() - t_start
    with open(log_path, "a") as f:
        if log_buffer:
            f.write("\n".join(log_buffer) + "\n")
        f.write(f"total_simulation_time,{total_time * 1000:.2f}\n")
    print(f"[Worker {worker_id}] 仿真完成, 耗时 {total_time:.2f}s", flush=True)

    # ---- 最终拉取 recording buffer, 发送主进程 ----
    model.pull_recording_buffers_from_device()
    spk_t, spk_id = pop.spike_recording_data[0]
    final_queue.put({
        "worker_id": worker_id,
        "start": start, "end": end,
        "spk_t": np.asarray(spk_t, dtype=float),
        "spk_id": np.asarray(spk_id, dtype=int),
        "V_rec": V_rec[:ir],
    })


# ----------------------------------------------------------------------------
# 主进程
# ----------------------------------------------------------------------------
def main():
    args = parse_args()

    # ---- 网络参数 (论文标定, 与单 GPU 版一致) ----
    N = 100
    Msyn = min(args.Msyn, N)
    gsyn_total = 0.1                  # mS/cm^2, 论文归一化: 总电导恒定
    w_per_syn = gsyn_total / Msyn
    dt = args.dt
    duration_steps = int(round(args.duration / dt))
    batch_steps = args.batch_steps
    batch_dt = batch_steps * dt
    t_transient = 100.0
    gamma_lo, gamma_hi = 20.0, 80.0

    tag = args.tag if args.tag else (
        f"M{Msyn}" if (args.num_workers == 2 and batch_steps == 20)
        else f"M{Msyn}nw{args.num_workers}b{batch_steps}")
    model_name = f"wb1996_mpi_{tag}"

    print("=" * 64)
    print("Wang & Buzsaki (1996) ING - GeNN+MPI (MAM_MPI) 迁移版")
    print(f"N={N}, Msyn={Msyn}, w={w_per_syn:.5f} mS/cm^2/突触 (总电导 {gsyn_total})")
    print(f"Iapp={args.iapp} + N(0,{args.iapp_std}), T={args.duration} ms, dt={dt} ms")
    print(f"workers={args.num_workers}, GPUs={args.gpu_ids}, "
          f"batch_steps={batch_steps} (耦合更新间隔 {batch_dt:.2f} ms)")
    print("=" * 64)

    # ---- 连接与初始条件: 与单 GPU 版同种子逐元素一致 ----
    W = build_connectivity(N, Msyn, args.seed, w_per_syn)
    rng = np.random.default_rng(args.seed)
    V0 = np.clip(-65.0 + 2.0 * rng.standard_normal(N), -75.0, -50.0)
    Iapp_arr = args.iapp + (args.iapp_std * rng.standard_normal(N)
                            if args.iapp_std > 0 else np.zeros(N))
    W64 = W.astype(np.float64)
    n_syns = int((W > 0).sum())
    print(f"连接: {n_syns} 个有效突触 ({Msyn}/细胞), 主进程 host 侧持有稠密矩阵")

    # ---- 切分神经元并启动 worker ----
    slices = split_neurons(N, args.num_workers)
    num_workers = len(slices)
    to_master_queues, from_master_queues, processes = [], [], []
    done_queue = Queue()
    final_queue = Queue()

    for i, (st, en) in enumerate(slices):
        to_master = Queue()
        from_master = Queue()
        to_master_queues.append(to_master)
        from_master_queues.append(from_master)
        gpu_id = args.gpu_ids[i % len(args.gpu_ids)]
        init_pack = {"V0": V0[st:en], "Iapp": Iapp_arr[st:en]}
        p = Process(target=Part,
                    args=(i, gpu_id, st, en, init_pack, model_name, args,
                          to_master, from_master, done_queue, final_queue))
        p.start()
        processes.append(p)

    # ---- 主循环: 聚合 s, 计算 G = W^T.s, 广播切片 ----
    max_batches = (duration_steps + batch_steps - 1) // batch_steps
    os.makedirs(f"log/log_{model_name}", exist_ok=True)
    print(f"主循环开始: {max_batches} batches, batch_dt={batch_dt:.3f} ms")
    master_log = []
    batch_num = 0
    t_master0 = perf_counter()

    while batch_num < max_batches:
        per_worker_s = {}
        per_worker_cnt = {}
        for _ in range(num_workers):
            try:
                wid = done_queue.get(timeout=300)   # 5分钟无消息视为异常
                msg = to_master_queues[wid].get(timeout=60)
            except Exception as e:
                alive = [i for i, p in enumerate(processes) if p.is_alive()]
                raise RuntimeError(
                    f"master 在 batch {batch_num} 等待 worker 消息超时: {e}; "
                    f"存活 worker: {alive}") from e
            per_worker_s[msg["worker_id"]] = msg["s"]
            per_worker_cnt[msg["worker_id"]] = msg["spike_count"]

        # 按神经元顺序拼接 (worker i 持有 slices[i])
        s_full = np.concatenate([per_worker_s[i] for i in range(num_workers)]
                                ).astype(np.float64)
        # G_j = sum_i W[i,j] * s_i
        G_full = W64.T @ s_full

        for i, q in enumerate(from_master_queues):
            st, en = slices[i]
            q.put({"type": "continue", "G_in": G_full[st:en].astype(np.float32)})

        master_log.append(
            f"{batch_num}," + ",".join(str(per_worker_cnt[i]) for i in range(num_workers)))
        if len(master_log) >= 500:
            with open(f"log/log_{model_name}/master.log", "a") as f:
                f.write("\n".join(master_log) + "\n")
            master_log.clear()

        batch_num += 1
        if batch_num % 500 == 0:
            print(f"[主进程] batch {batch_num}/{max_batches}, "
                  f"counts={[per_worker_cnt[i] for i in range(num_workers)]}")

    total_wall = perf_counter() - t_master0
    print(f"[主进程] 仿真主循环结束, 墙钟 {total_wall:.1f}s "
          f"({args.duration / total_wall:.1f} ms/s)")

    # ---- 发送停止信号 (worker 已退出循环, 该消息仅作占位对齐) ----
    for q in from_master_queues:
        q.put({"type": "stop"})

    # ---- 收集最终脉冲与 V 轨迹 ----
    final_data = {}
    for _ in range(num_workers):
        msg = final_queue.get()
        print(f"主进程收到 worker {msg['worker_id']} 的最终数据 "
              f"({len(msg['spk_t'])} spikes, V_rec {msg['V_rec'].shape})")
        final_data[msg["worker_id"]] = msg

    for p in processes:
        p.join()
    if master_log:
        with open(f"log/log_{model_name}/master.log", "a") as f:
            f.write("\n".join(master_log) + "\n")
    print("所有子进程已结束。")

    # ---- 汇总 spike 与 V (恢复全局神经元编号) ----
    spk_t_all, spk_id_all = [], []
    n_rec_max = 0
    for i in range(num_workers):
        d = final_data[i]
        spk_t_all.append(d["spk_t"])
        spk_id_all.append(d["spk_id"] + d["start"])
        n_rec_max = max(n_rec_max, d["V_rec"].shape[0])
    spk_t = np.concatenate(spk_t_all) if spk_t_all else np.empty(0)
    spk_id = np.concatenate(spk_id_all) if spk_id_all else np.empty(0, dtype=int)
    if len(spk_t) > 0:
        order = np.argsort(spk_t)
        spk_t, spk_id = spk_t[order], spk_id[order]

    V_rec = np.zeros((n_rec_max, N), dtype=np.float32)
    for i, (st, en) in enumerate(slices):
        v = final_data[i]["V_rec"]
        V_rec[:v.shape[0], st:en] = v
    t_rec = np.arange(1, n_rec_max + 1) * REC_EVERY * dt

    # ---- 分析 (与单 GPU 版一致) ----
    sel = spk_t >= t_transient
    rates = np.bincount(spk_id[sel], minlength=N) / ((args.duration - t_transient) / 1000.0)
    mean_rate, std_rate = float(rates.mean()), float(rates.std())

    bin_ms = 1.0
    edges = np.arange(t_transient, args.duration + bin_ms, bin_ms)
    psth, _ = np.histogram(spk_t[sel], bins=edges)
    pop_rate = psth / (bin_ms * 1e-3) / N
    t_psth = edges[:-1] + bin_ms / 2

    x = pop_rate - pop_rate.mean()
    n_fft = len(x)
    fs = 1000.0 / bin_ms
    P = np.abs(np.fft.rfft(x)) ** 2
    f_ax = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    search = f_ax >= 5.0
    pk = np.argmax(P[search])
    pk_idx = np.where(search)[0][0] + pk
    peak_freq = float(f_ax[pk_idx])
    gmask = (f_ax >= gamma_lo) & (f_ax <= gamma_hi)
    g_idx = np.where(gmask)[0][0] + int(np.argmax(P[gmask]))
    gamma_peak_freq = float(f_ax[g_idx])
    pmask = f_ax >= 5.0
    gamma_ratio = 100.0 * P[gmask].sum() / max(P[pmask].sum(), 1e-12)

    kappa = compute_kappa(spk_t, spk_id, N, t_transient, args.duration, bin_ms=5.0)

    in_gamma = gamma_lo <= peak_freq <= gamma_hi
    print("-" * 64)
    print(f"平均放电率: {mean_rate:.1f} ± {std_rate:.1f} Hz")
    print(f"PSTH 全局峰值频率: {peak_freq:.1f} Hz  "
          f"({'在' if in_gamma else '不在'} Gamma 频段)")
    print(f"PSTH Gamma 带内峰值: {gamma_peak_freq:.1f} Hz")
    print(f"Gamma 频段功率占比: {gamma_ratio:.1f}%")
    print(f"相干性 kappa(5ms): {kappa:.3f}")
    print("-" * 64)

    # ---- 绘图 (2x2, 与单 GPU 版同布局, raster 标注 worker 分界) ----
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    ax = axes[0, 0]
    ax.plot(spk_t[sel], spk_id[sel], '.', ms=1.5, color='k')
    ax.set_xlim(t_transient, args.duration)
    ax.set_ylim(0, N + 1)
    for st, en in slices[1:]:
        ax.axhline(st - 0.5, color='r', ls='--', lw=0.8, alpha=0.6)
    for i, (st, en) in enumerate(slices):
        ax.text(t_transient + 5, (st + en) / 2, f"w{i}", color='r',
                fontsize=8, va='center')
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron #")
    ax.set_title(f"Raster (Msyn={Msyn}, {num_workers} workers)")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_psth, pop_rate, color='0.7', lw=0.6, label="1 ms bin")
    sig = 5.0
    kg = np.arange(-15, 16)
    kern = np.exp(-0.5 * (kg / sig) ** 2)
    kern /= kern.sum()
    sm = np.convolve(pop_rate, kern, mode="same")
    ax.plot(t_psth, sm, color='r', lw=1.2, label="Gaussian $\\sigma$=5 ms")
    ax.set_xlim(t_transient, args.duration)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Pop. rate (Hz/neuron)")
    ax.set_title("Population firing rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    Pn = 10 * np.log10(P / max(P.max(), 1e-12) + 1e-12)
    ax.plot(f_ax, Pn, color='b', lw=1.0)
    ax.axvspan(gamma_lo, gamma_hi, color='r', alpha=0.12)
    ax.axvline(gamma_lo, color='r', ls='--', lw=0.8)
    ax.axvline(gamma_hi, color='r', ls='--', lw=0.8)
    ax.plot(peak_freq, Pn[pk_idx], 'ro')
    ax.annotate(f"global {peak_freq:.1f} Hz", (peak_freq, Pn[pk_idx]),
                textcoords="offset points", xytext=(8, -2), color='r',
                fontweight='bold')
    ax.plot(gamma_peak_freq, Pn[g_idx], 'rs', mfc='none')
    ax.annotate(f"gamma {gamma_peak_freq:.1f} Hz", (gamma_peak_freq, Pn[g_idx]),
                textcoords="offset points", xytext=(8, -12), color='r')
    ax.set_xlim(0, 150)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB, norm)")
    ax.set_title(f"PSTH spectrum  (gamma peak {gamma_peak_freq:.1f} Hz, "
                 f"Gamma power {gamma_ratio:.0f}%)")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    twin = (t_rec >= t_transient) & (t_rec <= t_transient + 300.0)
    for k in range(min(4, N)):
        ax.plot(t_rec[twin], V_rec[twin, k] + k * 100, lw=0.7)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("V (mV, offset)")
    ax.set_title("Sample membrane potentials (4 neurons)")
    ax.grid(alpha=0.3)

    fig.suptitle(f"WB1996 ING @ GeNN+MPI  |  N={N}, Msyn={Msyn}, "
                 f"workers={num_workers}, batch={batch_steps}x{dt}ms={batch_dt:.2f}ms  |  "
                 f"rate={mean_rate:.1f} Hz, kappa={kappa:.2f}, "
                 f"gamma peak={gamma_peak_freq:.1f} Hz",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png_path = os.path.join(outdir, f"{model_name}.png")
    fig.savefig(png_path, dpi=130)
    print(f"图已保存: {png_path}")

    # ---- 保存数据 (在单 GPU 版字段基础上附加 MPI 参数) ----
    npz_path = os.path.join(outdir, f"{model_name}.npz")
    np.savez_compressed(npz_path, spk_t=spk_t, spk_id=spk_id,
                        V_rec=V_rec, t_rec=t_rec,
                        pop_rate=pop_rate, t_psth=t_psth,
                        f_ax=f_ax, P=P,
                        params=dict(N=N, Msyn=Msyn, w_per_syn=w_per_syn,
                                    alpha_syn=2.0, beta_syn=0.1,
                                    E_syn=-75.0, iapp=args.iapp,
                                    iapp_std=args.iapp_std, dt=dt,
                                    T=args.duration, seed=args.seed,
                                    num_workers=num_workers,
                                    batch_steps=batch_steps,
                                    batch_dt=batch_dt,
                                    slices=slices),
                        metrics=dict(mean_rate=mean_rate, std_rate=std_rate,
                                     peak_freq=peak_freq,
                                     gamma_peak_freq=gamma_peak_freq,
                                     gamma_ratio=gamma_ratio, kappa=kappa,
                                     sim_wall_s=total_wall))
    print(f"数据已保存: {npz_path}")

    # ---- 保存最终 s 用于调试 (对应 wang2002_mpi 的 traces_final) ----
    with open(f"log/log_{model_name}/s_final.txt", "w") as f:
        f.write(f"s_final: {s_full}\n")
        f.write(f"G_final: {G_full}\n")


def parse_args():
    ap = argparse.ArgumentParser(
        description="Wang-Buzsaki 1996 ING — GeNN+MPI (MAM_MPI) 迁移版")
    ap.add_argument("--Msyn", type=int, default=100, help="每细胞突触输入数 (100=全连接)")
    ap.add_argument("--duration", "--T", dest="duration", type=float, default=1000.0,
                    help="仿真时长 ms")
    ap.add_argument("--dt", type=float, default=0.02, help="积分步长 ms")
    ap.add_argument("--iapp", type=float, default=1.0, help="平均驱动电流 uA/cm^2")
    ap.add_argument("--iapp-std", type=float, default=0.0, help="Iapp 异质性 (正态 std)")
    ap.add_argument("--seed", type=int, default=1996, help="随机种子 (与单 GPU 版一致)")
    ap.add_argument("--num-workers", type=int, default=2, help="worker 进程数 (area 数)")
    ap.add_argument("--gpu-ids", type=int, nargs="*", default=[0, 1],
                    help="GPU IDs (按 worker 轮询分配)")
    ap.add_argument("--batch-steps", type=int, default=20,
                    help="每批步数 (耦合更新间隔 = batch_steps * dt, 默认 20 -> 0.4 ms)")
    ap.add_argument("--tag", type=str, default="", help="输出文件名后缀 (默认 M{Msyn})")
    return ap.parse_args()


if __name__ == "__main__":
    main()
