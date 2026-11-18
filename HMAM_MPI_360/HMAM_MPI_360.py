# -*- coding: utf-8 -*-
"""
HMAM_MPI_360.py — 基于 PyGeNN + 多进程 (类 MPI 主从结构) 的 360 脑区全脑皮层模型
=====================================================================================
仿照 HMAM_MPI/HMAM_MPI.py (FV/DK68 脑区版本), 数据层由 config_360 从
model_info_0.1%_CY001.json (HCP-MMP 360 脑区, 8 群体/脑区, 固定入度 1000) 构建。

与旧版的主要差异:
  1. 数据源: JSON (config_360) 替代 out_1mm2/*.pkl + net.yaml;
     权重/延迟/外部输入使用 config_360 中的可配置默认值 (JSON 未提供)。
  2. 去掉了 cupy 依赖 (远程 pygenn52 环境无 cupy; cupy 路径原本也全部被注释),
     保留 numba.cuda 的 inSyn 更新与 decay 核函数。
  3. 旧版调试残留修正: 缓冲区的源脑区集合改为"本次实际模拟的脑区列表"
     (旧版硬编码 all_area[0:num_workers] 与 area_list[j-1+60], 源/目标不匹配,
     区间输入实际为 0); 每 worker 固定 1 脑区, 避免"同进程内区间连接"被
     GeNN 突触 + spike buffer 重复计算。
  4. 运行参数改为命令行: --areas / --duration / --gpus / --rate-scale / --data-json。

进程模型 (与旧版一致):
  主进程: 聚合各 worker 每步的 spike_count 并广播;
  worker 进程: 各持有一块 GPU 上的 GeNN 模型 (区内连接走 GeNN PROCEDURAL 突触,
  区间连接走主进程转发的 spike count -> 延迟线 buffer -> binomial 采样注入 inSyn)。
"""
import os
import sys
import time
import pickle
import numpy as np
import pandas as pd
from argparse import ArgumentParser
from collections import defaultdict
from multiprocessing import Process, Queue
from time import perf_counter

from scipy.stats import norm
from numba import njit, prange, cuda, int32, float32
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32
import math

import pygenn
from pygenn import (GeNNModel, VarLocation, init_postsynaptic,
                    init_sparse_connectivity, init_weight_update, init_var)
from pygenn.cuda_backend import DeviceSelect

import config_360
from config_360 import layer_map, net, \
    get_NN, get_SN, get_weight, get_weight_ext, get_ext_rate, get_cc_delay, \
    remove_dash_from_index_columns
from visual_360 import visualize
from record_360 import record_spike, save_spike

NUM_THREADS_PER_SPIKE = 1
DT_MS = 0.1


# ===============================================================
# 将 num_areas 个脑区均匀划分为 num_workers 份 (本版每 worker 1 个脑区)
# ===============================================================
def split_indices(num_areas, num_workers):
    indices = list(range(1, num_areas + 1))
    chunk_size = (num_areas + num_workers - 1) // num_workers
    return [indices[i*chunk_size:(i+1)*chunk_size] for i in range(num_workers) if indices[i*chunk_size:(i+1)*chunk_size]]


# ===============================================================
# 生成区间连接 spike 缓冲区 (延迟线)
# buffer: {(tar_area, tar_pop), (src_area, src_pop)} -> np.ndarray(delay_steps,)
# weight_array / prob_array: 每个源突触群的权重均值 / 连接概率
# src_pop_num_array / tar_neu_num_array: 每个目标群体的源群数 / 神经元数
# R_array: 每个目标神经元的膜阻 (E: 45.4, I: 100 MΩ, 与 tau_m/C_m 一致)
#   src_area_list: 本次模拟的全部脑区 (跨进程连接的源)
# ===============================================================
def build_spike_buffer(src_area_list, NN, SN, delay_cc, weight, dt, tar_area_list, net):
    buffer = {}
    weight_array = []
    prob_array = []
    src_pop_num_array = []
    tar_neu_num_array = []
    R_array = []
    layer_list = net["layer_list"]
    pop_list = net["population_list"]
    for tar_area in tar_area_list:
        for tar_layer in layer_list:
            for tar_pop in pop_list:
                tar = (tar_area, tar_layer, tar_pop)
                n_neu = int(NN.loc[tar])
                Rm = 45.4 if tar_pop == "E" else 100
                src_pop_num = 0
                for src_area in src_area_list:
                    if src_area == tar_area:
                        continue  # 区内连接由 GeNN 突触直接处理, 跳过
                    for src_layer in layer_list:
                        for src_pop in pop_list:
                            src = (src_area, src_layer, src_pop)
                            conn_num = SN.loc[tar, src]
                            w = weight.loc[tar, src] / 1000
                            if conn_num == 0 or NN.loc[tar] == 0 or NN.loc[src] == 0:
                                continue
                            prob = min(conn_num / NN.loc[src] / NN.loc[tar], 1.0)
                            prob_array.append(prob)
                            delay_ms = delay_cc.loc[(src_area, tar_area)]
                            delay_step = int(np.ceil(delay_ms / dt))
                            buffer[((tar_area, tar_pop+layer_map[tar_layer]),
                                    (src_area, src_pop+layer_map[src_layer]))] = \
                                np.zeros(delay_step, dtype=np.float32)
                            src_pop_num += 1
                            weight_array.append(w)
                if src_pop_num:
                    src_pop_num_array.append(src_pop_num)
                    tar_neu_num_array.append(n_neu)
                    R_array.extend([Rm] * n_neu)
    weight_array = np.array(weight_array, dtype=np.float32)
    prob_array = np.array(prob_array, dtype=np.float32)
    src_pop_num_array = np.array(src_pop_num_array, dtype=np.int32)
    tar_neu_num_array = np.array(tar_neu_num_array, dtype=np.int32)
    R_array = np.array(R_array, dtype=np.float32)
    return buffer, weight_array, prob_array, src_pop_num_array, tar_neu_num_array, R_array


# ===============================================================
# inSyn 更新 (CPU numba 版, 作为 GPU 版的参照/ fallback)
# ===============================================================
@njit(parallel=True)
def fast_update_inSyn(spike_array, cum_src, tar_neu_num_array, prob_array, weight_array, inSyn_buffer):
    n_src = len(spike_array)
    for sc_idx in prange(n_src):
        sc = spike_array[sc_idx]
        if sc <= 0:
            continue
        group_idx = np.searchsorted(cum_src, sc_idx + 1)
        if group_idx >= len(tar_neu_num_array):
            continue
        group_neu_count = tar_neu_num_array[group_idx]
        if group_neu_count <= 0:
            continue
        start_id = np.sum(tar_neu_num_array[:group_idx]) if group_idx > 0 else 0
        prob = prob_array[sc_idx]
        weight = weight_array[sc_idx]
        n_trials = sc * group_neu_count
        k_total = np.random.binomial(n_trials, prob)
        if k_total <= 0:
            continue
        if k_total >= group_neu_count:
            q = k_total // group_neu_count
            r = k_total - q * group_neu_count
            if q > 0:
                add = q * weight
                for post in range(group_neu_count):
                    inSyn_buffer[start_id + post] += add
            if r > 0:
                idxs = np.arange(group_neu_count)
                for j in range(r):
                    rpos = j + np.random.randint(0, group_neu_count - j)
                    tmp = idxs[j]; idxs[j] = idxs[rpos]; idxs[rpos] = tmp
                    inSyn_buffer[start_id + idxs[j]] += weight
        else:
            idxs = np.arange(group_neu_count)
            for j in range(k_total):
                rpos = j + np.random.randint(0, group_neu_count - j)
                tmp = idxs[j]; idxs[j] = idxs[rpos]; idxs[rpos] = tmp
                inSyn_buffer[start_id + idxs[j]] += weight


# ===============================================================
# inSyn 更新 (numba.cuda GPU 版: 每 block 处理一个源突触群,
# n_trials<2048 用精确 Bernoulli 累加, 否则 Poisson 近似)
# ===============================================================
@cuda.jit
def fast_update_inSyn_gpu(
    spike_array, cum_src, tar_neu_num_array, prob_array, weight_array,
    inSyn_buffer, rng_states
):
    sc_idx = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n_threads = cuda.blockDim.x
    if sc_idx >= spike_array.size:
        return
    sc = int32(spike_array[sc_idx])
    if sc <= 0:
        return
    # 二分查找目标群体
    target = sc_idx + 1
    left = 0
    right = cum_src.size - 1
    group_idx = 0
    while left <= right:
        mid = (left + right) >> 1
        if target <= cum_src[mid]:
            group_idx = mid
            right = mid - 1
        else:
            left = mid + 1
    start_id = int32(0)
    for i in range(group_idx):
        start_id += int32(tar_neu_num_array[i])
    group_neu_count = int32(tar_neu_num_array[group_idx])
    prob = float32(prob_array[sc_idx])
    weight = float32(weight_array[sc_idx])
    if group_neu_count <= 0:
        return
    n_trials = sc * group_neu_count
    # 注意: 以下分支对 block 内所有线程一致 (sc/group 由 blockIdx 唯一确定), 无分叉死锁风险
    shared_hits = cuda.shared.array(shape=1024, dtype=int32)
    if n_trials < 2048:
        # 精确 Bernoulli 累加 + block 归约
        trials_per_thread = (n_trials + n_threads - 1) // n_threads
        base = tid * trials_per_thread
        local_hits = int32(0)
        rng_base = sc_idx * n_threads
        for i in range(trials_per_thread):
            t = base + i
            if t < n_trials:
                u = xoroshiro128p_uniform_float32(rng_states, rng_base + (t % n_threads))
                if u < prob:
                    local_hits += 1
        shared_hits[tid] = local_hits
        cuda.syncthreads()
        stride = n_threads // 2
        while stride > 0:
            if tid < stride:
                shared_hits[tid] += shared_hits[tid + stride]
            cuda.syncthreads()
            stride //= 2
        total_hits = shared_hits[0]
    else:
        # Poisson 近似 (修正旧版 gid==0 导致仅 block0 生效的问题: 改为每 block 的 tid==0)
        if tid == 0:
            lam = float32(sc * group_neu_count) * prob
            L = math.exp(-lam)
            k = int32(0)
            p_acc = float32(1.0)
            rng_base = sc_idx * n_threads
            while p_acc > L:
                k += 1
                u = xoroshiro128p_uniform_float32(rng_states, rng_base)
                p_acc *= u
            shared_hits[0] = k - 1
        cuda.syncthreads()
        total_hits = shared_hits[0]
    if total_hits <= 0:
        return
    # 将 total_hits 次命中随机分配到目标群体神经元 (全局原子加)
    hits_per_thread = (total_hits + n_threads - 1) // n_threads
    base = tid * hits_per_thread
    rng_base = sc_idx * n_threads
    for i in range(hits_per_thread):
        h = base + i
        if h < total_hits:
            u = xoroshiro128p_uniform_float32(rng_states, rng_base + (i % n_threads))
            post = int32(u * group_neu_count)
            if post >= group_neu_count:
                post = group_neu_count - 1
            cuda.atomic.add(inSyn_buffer, start_id + post, weight)


# ===============================================================
# decay + IR 计算 (numba.cuda): inSyn 分两步衰减, 中间取 IR = inSyn * R
# ===============================================================
@cuda.jit
def decay_gpu(inSyn, R, IR, dt):
    i = cuda.grid(1)
    if i < inSyn.size:
        inSyn[i] *= math.exp(-dt / 4)
        IR[i] = inSyn[i] * R[i]
        inSyn[i] *= math.exp(-dt / 2)


# ===============================================================
# worker 进程: 每进程负责 1 个脑区, 独占 1 块 GPU
# ===============================================================
def Part(worker_id, gpu_id, area_list, sim_areas, NN, rate_ext, SN, weight, delay_cc,
         weight_ext, duration, buffer_size, rate_scale,
         to_master: Queue, from_master: Queue, done_queue: Queue, final_queue: Queue):
    print(f"start proccess {worker_id} on GPU {gpu_id}", flush=True)
    # GeNN 不会自动创建多级父目录, 需预建 (MAM_MPI 的 GenCODE/ 同理)
    os.makedirs("HMAM_MPI_360_CODE", exist_ok=True)
    model = GeNNModel("float", f"HMAM_MPI_360_CODE/worker{worker_id}_on_device{gpu_id}",
                      device_select_method=DeviceSelect.MANUAL, manual_device_id=gpu_id)
    if isinstance(area_list, str):
        area_list = [area_list]
    model.dt = DT_MS
    model.fuse_postsynaptic_models = True
    model.default_narrow_sparse_ind_enabled = True
    model.timing_enabled = True
    model.default_var_location = VarLocation.HOST_DEVICE
    model.default_sparse_connectivity_location = VarLocation.HOST_DEVICE
    layer_list = net["layer_list"]
    pop_list = net["population_list"]
    lif_init = {"V": init_var("Uniform", {"max": -50.0, "min": -200.0}), "RefracTime": 0.0}
    poisson_init = {"current": 0.0}
    total_neurons = 0
    NeuronNumber = defaultdict(dict)
    neuron_populations = defaultdict(dict)
    # ---------- 创建神经元群体 (含外部 Poisson 输入) ----------
    for area in area_list:
        for layer in layer_list:
            for pop in pop_list:
                if (area, layer, pop) in NN.index:
                    popName = area + pop + layer_map[layer]
                    popNum = NN.loc[(area, layer, pop)]
                    NeuronNumber[area][pop+layer_map[layer]] = popNum
                    if popNum != 0:
                        if pop == "E":
                            neuronParam = net['neuron_params_E']
                        else:
                            neuronParam = net['neuron_params_I']
                        params = {"C": neuronParam['C_m']/1000, "TauM": neuronParam['tau_m'],
                                  "Vrest": neuronParam['E_L'], "Vreset": neuronParam['V_reset'],
                                  "Vthresh": neuronParam['V_th'], "Ioffset": 0,
                                  "TauRefrac": neuronParam['t_ref']}
                        neuron_pop = model.add_neuron_population(popName, popNum, "LIF", params, lif_init)
                        ext_weight = weight_ext.loc[(area, layer, pop)]
                        rate = rate_ext.loc[(area, layer, pop)] * rate_scale
                        poisson_params = {"weight": ext_weight, "tauSyn": 0.5, "rate": rate}
                        model.add_current_source(popName + "_poisson", "PoissonExp", neuron_pop,
                                                 poisson_params, poisson_init)
                        neuron_pop.spike_recording_enabled = True
                        total_neurons += popNum
                        neuron_populations[area][pop+layer_map[layer]] = neuron_pop

    exp_curr_init = init_postsynaptic("ExpCurr", {"tau": 2})
    inh_curr_init = init_postsynaptic("ExpCurr", {"tau": 5})
    total_synapses = 0
    syn_group_num = 0
    # ---------- 创建突触群体 (仅本 worker 脑区内部; 跨进程连接走 spike buffer) ----------
    for tar_area in area_list:
        for src_area in area_list:
            for tar_layer in layer_list:
                for src_layer in layer_list:
                    for tar_pop in pop_list:
                        for src_pop in pop_list:
                            tar = (tar_area, tar_layer, tar_pop)
                            src = (src_area, src_layer, src_pop)
                            if tar not in SN.index or src not in SN.columns:
                                continue
                            tarName = tar_area + tar_pop + layer_map[tar_layer]
                            srcName = src_area + src_pop + layer_map[src_layer]
                            synName = srcName + "_to_" + tarName
                            synNum = SN.loc[tar, src]
                            if synNum <= 0:
                                continue
                            # 源/目标神经元群体不存在 (该层群体大小为 0) 时跳过
                            if src_pop + layer_map[src_layer] not in neuron_populations[src_area] or \
                               tar_pop + layer_map[tar_layer] not in neuron_populations[tar_area]:
                                continue
                            wAve = weight.loc[tar, src] / 1000
                            wSd = wAve / 10 / 1000
                            # 本版 tar_area == src_area 恒成立 (每 worker 1 脑区), 用区内延迟
                            if src_pop == 'E':
                                meanDelay = net['delay_e']
                                delay_sd = net['delay_e_sd']
                            else:
                                meanDelay = net['delay_i']
                                delay_sd = net['delay_i_sd']
                            tarPop = neuron_populations[tar_area][tar_pop+layer_map[tar_layer]]
                            srcPop = neuron_populations[src_area][src_pop+layer_map[src_layer]]
                            quantile = 0.9999
                            normal_quantile_cdf = norm.ppf(quantile)
                            max_delay = meanDelay + (delay_sd * normal_quantile_cdf)
                            connect_params = {"num": int(synNum)}
                            d_dist = {"mean": meanDelay, "sd": delay_sd, "min": 0.0, "max": max_delay}
                            total_synapses += synNum
                            syn_group_num += 1
                            matrix_type = "PROCEDURAL"
                            if src_pop == 'E':
                                curr_init = exp_curr_init
                                w_dist = {"mean": wAve, "sd": wSd, "min": 0.0,
                                          "max": float(np.finfo(np.float32).max)}
                            else:
                                curr_init = inh_curr_init
                                w_dist = {"mean": wAve, "sd": wSd,
                                          "min": float(-np.finfo(np.float32).max), "max": 0.0}
                            static_synapse_init = init_weight_update(
                                "StaticPulseDendriticDelay", {},
                                {"g": init_var("NormalClipped", w_dist),
                                 "d": init_var("NormalClippedDelay", d_dist)})
                            syn_pop = model.add_synapse_population(
                                synName, matrix_type, srcPop, tarPop,
                                static_synapse_init, curr_init,
                                init_sparse_connectivity("FixedNumberTotalWithReplacement", connect_params))
                            syn_pop.max_dendritic_delay_timesteps = int(round(max_delay / model.dt))
                            syn_pop.num_threads_per_spike = NUM_THREADS_PER_SPIKE
    print(f"Building worker {worker_id} of {total_neurons} neurons and "
          f"{total_synapses} synapses of {syn_group_num} groups on device {gpu_id}", flush=True)
    model.build()
    print(f"Loading worker {worker_id} on device {gpu_id}", flush=True)
    model.load(num_recording_timesteps=buffer_size)
    print(f"Simulating worker {worker_id} on device {gpu_id}", flush=True)

    # ---------- 构建跨进程 spike buffer ----------
    spike_count_buffer, weight_array, prob_array, src_pop_num_array, tar_neu_num_array, R_array = \
        build_spike_buffer(sim_areas, NN, SN, delay_cc, weight, dt=model.dt,
                           tar_area_list=area_list, net=net)
    cum_src = np.cumsum(src_pop_num_array)
    inSyn_buffer = np.zeros(len(R_array), dtype=np.float32)

    # ---------- numba.cuda 准备 ----------
    cuda.select_device(gpu_id)
    d_cum_src = cuda.to_device(cum_src.astype(np.int32))
    d_tar_num = cuda.to_device(tar_neu_num_array.astype(np.int32))
    d_prob = cuda.to_device(prob_array.astype(np.float32))
    d_weight = cuda.to_device(weight_array.astype(np.float32))
    d_inSyn = cuda.to_device(inSyn_buffer.astype(np.float32))
    d_R = cuda.to_device(R_array.astype(np.float32))
    d_IR = cuda.device_array_like(d_inSyn)

    n_src = len(spike_count_buffer)
    d_spike_array = cuda.device_array(max(n_src, 1), dtype=np.int32)
    threads = 128
    blocks = n_src
    rng_states = create_xoroshiro128p_states(max(blocks, 1) * threads, seed=1234)

    N_inSyn = len(inSyn_buffer)
    IR = np.empty_like(inSyn_buffer, dtype=np.float32)
    threads_per_block = 128
    blocks_per_grid = max((N_inSyn + threads_per_block - 1) // threads_per_block, 1)

    current_step = 0
    local_spike_history = []
    buffer_keys = list(spike_count_buffer.keys())
    tar_key_set = set(k[0] for k in buffer_keys)

    # ---------- 仿真主循环 ----------
    while model.t < duration:
        if spike_count_buffer:
            t0 = perf_counter()
            # 1) 清读 (current_step-1)%L 槽位 (防累积), 记录 read_indices 供写回
            read_indices = []
            for k in buffer_keys:
                buf = spike_count_buffer[k]
                L = len(buf)
                read_idx = (current_step - 1) % L
                buf[read_idx] = 0
                read_indices.append((k, read_idx))
            # 2) 读取本步到达的 spike 数: 槽位 current_step % L
            spike_array = np.array([buf[current_step % len(buf)]
                                    for buf in spike_count_buffer.values()], dtype=np.int32)
            t2 = perf_counter()
            # 3) GPU 上更新 inSyn (binomial/Poisson 采样注入)
            t3 = perf_counter()
            d_spike_array.copy_to_device(spike_array)
            fast_update_inSyn_gpu[blocks, threads](
                d_spike_array, d_cum_src, d_tar_num, d_prob, d_weight, d_inSyn, rng_states)
            cuda.synchronize()
            t4 = perf_counter()
            # 4) GeNN 推进一步
            t10 = perf_counter()
            model.step_time()
            t11 = perf_counter()
            # 5) decay + IR
            t5 = perf_counter()
            decay_gpu[blocks_per_grid, threads_per_block](d_inSyn, d_R, d_IR, model.dt)
            cuda.synchronize()
            d_IR.copy_to_host(IR)
            d_inSyn.copy_to_host(inSyn_buffer)
            t6 = perf_counter()
            # 6) IR -> 膜电位增量 (与 build_spike_buffer 的群体顺序一致)
            offset = 0
            for area in neuron_populations.keys():
                for pop in neuron_populations[area].keys():
                    if (area, pop) in tar_key_set:
                        neu_pop = neuron_populations[area][pop]
                        neu_pop.vars["V"].pull_from_device()
                        neu_pop.vars["RefracTime"].pull_from_device()
                        pop_size = neu_pop.num_neurons
                        array_V_tmp = neu_pop.vars["V"].current_view.copy()
                        array_tref_tmp = neu_pop.vars["RefracTime"].current_view.copy()
                        dv = IR[offset: offset + pop_size] * model.dt / neu_pop.params["TauM"].value
                        dv[array_tref_tmp <= 0] = 0.0
                        array_V_tmp += dv
                        neu_pop.vars["V"].current_view[:] = array_V_tmp
                        neu_pop.vars["V"].push_to_device()
                        offset += pop_size
            t9 = perf_counter()
            print(f"[Worker {worker_id}] timestep={model.timestep} step_time={(t11-t10)*1000:.3f} ms "
                  f"update_V={(t9-t6)*1000:.3f} ms update_inSyn={(t4-t3)*1000:.3f} ms "
                  f"update_decay={(t6-t5)*1000:.3f} ms update_spike={(t2-t0)*1000:.3f} ms "
                  f"total_update={(t9-t0)*1000:.3f} ms", flush=True)
        else:
            t10 = perf_counter()
            model.step_time()
            t11 = perf_counter()
            print(f"[Worker {worker_id}] timestep={model.timestep} step_time={(t11-t10)*1000:.3f} ms ",
                  flush=True)

        # 7) 记录本步 spike, 精简计数发给主进程
        spike_data_temp = {area: {pop: [] for pop in neuron_populations[area].keys()}
                           for area in neuron_populations.keys()}
        model.pull_recording_buffers_from_device()
        record_spike(neuron_populations, spike_data_temp)
        local_spike_history.append(spike_data_temp)

        processed = {"spike_count": {}}
        for area, pop_dict in spike_data_temp.items():
            processed["spike_count"][area] = {}
            for pop, data_chunks in pop_dict.items():
                if not data_chunks:
                    processed["spike_count"][area][pop] = 0
                    continue
                all_spikes = np.vstack(data_chunks)
                processed["spike_count"][area][pop] = int(all_spikes.shape[0])

        msg = {"worker_id": worker_id, "processed": processed, "timestamp": time.perf_counter()}
        to_master.put(msg)
        done_queue.put(worker_id)
        # 8) 等主进程广播聚合 spike_count, 写回 (current_step-1)%L 槽 (t+delay 后到达)
        msg = from_master.get()
        if msg["type"] == "continue":
            if spike_count_buffer:
                updates = msg.get("updates", None)
                if updates:
                    count_info = updates["spike_count"]
                    for (k, idx) in read_indices:
                        (tar, src) = k
                        src_area, src_pop = src
                        spike_count = count_info.get(src_area, {}).get(src_pop, 0)
                        spike_count_buffer[k][idx] = spike_count
        elif msg["type"] == "stop":
            break
        current_step += 1

    final_msg = {"worker_id": worker_id, "final_spike_data": local_spike_history}
    final_queue.put(final_msg)


# ===============================================================
# 合并多个 worker 的 spike data
# ===============================================================
def merge_spike_data(spike_data_blocks):
    merged = {}
    for block in spike_data_blocks:
        if block is None:
            continue
        for area, pop_dict in block.items():
            if area not in merged:
                merged[area] = {}
            for pop, spikes in pop_dict.items():
                if pop not in merged[area]:
                    merged[area][pop] = []
                merged[area][pop].extend(spikes)
    return merged


# ===============================================================
# 主程序入口
# ===============================================================
if __name__ == '__main__':
    parser = ArgumentParser(description="HMAM_MPI 360-area (HCP-MMP) whole-cortex simulation")
    parser.add_argument("--areas", type=str,
                        default="R_023_MT,R_002_MST,R_152_V6A,R_019_V3B",
                        help="逗号分隔的脑区列表 (默认: 4 个互连的右半球小脑区)")
    parser.add_argument("--duration", type=float, default=500.0, help="仿真时长 ms")
    parser.add_argument("--gpus", type=str, default="0,1,2,3", help="逗号分隔的 GPU id 列表")
    parser.add_argument("--rate-scale", type=float, default=5.0,
                        help="外部 Poisson 速率乘数 (旧版硬编码 5)")
    parser.add_argument("--buffer-size", type=int, default=1, help="recording buffer 步数")
    parser.add_argument("--data-json", type=str, default=None,
                        help="model_info JSON 路径 (默认 config_360.JSON_PATH)")
    args = parser.parse_args()

    if args.data_json:
        from pathlib import Path
        config_360.JSON_PATH = Path(args.data_json)

    duration = args.duration
    buffer_size = args.buffer_size
    duration_timesteps = int(round(duration / DT_MS))

    # 脑区选择
    all_areas_full = config_360.get_area_list()
    sim_areas = [a.strip() for a in args.areas.split(",") if a.strip()]
    for a in sim_areas:
        if a not in all_areas_full:
            raise ValueError(f"area {a} not in JSON arealist")
    num_workers = len(sim_areas)          # 每 worker 1 个脑区
    gpu_list = [int(g) for g in args.gpus.split(",")]
    assert len(gpu_list) >= num_workers, "GPU 数量必须 >= worker 数量"
    print(f"[Main] simulating {num_workers} areas: {sim_areas} on GPUs {gpu_list[:num_workers]}")

    # 读取数据 (与旧版接口一致; 360 脑区名无连字符, remove_dash 为恒等操作)
    NN = get_NN()
    SN, SN_ext = get_SN()
    rate_ext = get_ext_rate()
    weight, weight_sd = get_weight()
    delay_cc, delay_cc_sd = get_cc_delay()
    weight_ext, weight_ext_sd = get_weight_ext()
    print(f"[Main] data loaded: NN total={int(NN.sum())}, SN total={int(SN.values.sum())}")

    NeuronNumber = defaultdict(dict)
    for area in sim_areas:
        for layer in net["layer_list"]:
            for pop in net["population_list"]:
                if (area, layer, pop) in NN.index:
                    NeuronNumber[area][pop+layer_map[layer]] = NN.loc[(area, layer, pop)]

    # 启动 worker 进程
    to_master_queues, from_master_queues, processes = [], [], []
    done_queue = Queue()
    final_queue = Queue()
    for i in range(num_workers):
        to_master = Queue()
        from_master = Queue()
        to_master_queues.append(to_master)
        from_master_queues.append(from_master)
        gpu_id = gpu_list[i]
        assigned_areas = [sim_areas[i]]     # 每 worker 1 个脑区
        p = Process(target=Part,
                    args=(i, gpu_id, assigned_areas, sim_areas,
                          NN, rate_ext, SN, weight, delay_cc, weight_ext,
                          duration, buffer_size, args.rate_scale,
                          to_master, from_master, done_queue, final_queue))
        p.start()
        processes.append(p)

    # 主循环: 聚合-广播
    step = 0
    max_steps = duration_timesteps // buffer_size
    while step < max_steps:
        per_worker_processed = []
        for i in range(num_workers):
            wid = done_queue.get()
            msg = to_master_queues[wid].get()
            recv_time = time.perf_counter()
            latency = recv_time - msg["timestamp"]
            data_size = len(pickle.dumps(msg))
            speed_MBps = data_size / (latency * 1024 * 1024) if latency > 0 else 0.0
            print(f"[Round {step}] Worker {msg['worker_id']} -> 主进程: "
                  f"延迟 {latency*1000:.3f} ms, 速度 {speed_MBps:.2f} MB/s, "
                  f"大小 {data_size/1024:.1f} KB", flush=True)
            per_worker_processed.append(msg["processed"]["spike_count"])

        agg_counts = {}
        for block in per_worker_processed:
            for area, pops in block.items():
                agg_counts.setdefault(area, {})
                for pop, cnt in pops.items():
                    agg_counts[area][pop] = agg_counts[area].get(pop, 0) + int(cnt)

        processed_data = {"spike_count": {}}
        for area, pops in agg_counts.items():
            processed_data["spike_count"][area] = {}
            for pop, cnt in pops.items():
                processed_data["spike_count"][area][pop] = int(cnt)

        for q in from_master_queues:
            q.put({"type": "continue", "updates": processed_data})
        step += 1

    for q in from_master_queues:
        q.put({"type": "stop"})

    final_blocks = []
    for _ in range(num_workers):
        final_msg = final_queue.get()
        print(f"主进程收到 worker {final_msg['worker_id']} 的 final_spike_data "
              f"({len(final_msg['final_spike_data'])} timesteps).", flush=True)
        final_blocks.append(final_msg["final_spike_data"])

    for p in processes:
        p.join()

    final_spike_data = {}
    for b in final_blocks:
        merged = merge_spike_data(b)
        for area, pop_dict in merged.items():
            final_spike_data.setdefault(area, {})
            for pop, spikes in pop_dict.items():
                final_spike_data[area].setdefault(pop, [])
                final_spike_data[area][pop].extend(spikes)

    print("所有子进程已结束，主进程退出。")
    model_name = f"360_{len(sim_areas)}areas_{duration/1000:.1f}s"
    for area, area_dict in final_spike_data.items():
        spike_data_temp = {area: area_dict}
        save_spike(spike_data_temp)
    visualize(suffix=model_name, spike_data=final_spike_data, duration=duration,
              model_name=model_name, NeuronNumber=NeuronNumber, drop=0)
