import numpy as np
from argparse import ArgumentParser, Namespace
import pygenn
from pygenn import (GeNNModel, VarLocation, init_postsynaptic,
                    init_sparse_connectivity, init_weight_update, init_var)
from pygenn.cuda_backend import DeviceSelect
from time import perf_counter
from itertools import product
import os
import json
import random
import string
import time
import pickle
import matplotlib.pyplot as plt
from collections import defaultdict
from nested_dict import nested_dict
from config import collection_params, vis_content
from getStruct import getDelayMap, get_struct, has_key_path, getWeightMap_full_type, getInd
from visual import visualize
from record import record_spike, save_spike, record_inSyn, save_inSyn, save_volt, save_cc_inSyn, archive_and_clear
from multiprocessing import Process, Queue, Pipe
from numba import njit, prange, cuda, int32, float32
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32, xoroshiro128p_normal_float32
import math
DT_MS=0.1
NUM_THREADS_PER_SPIKE = 1
MAX_SHARED_BINS = 1024
current_dir = os.path.dirname(__file__)
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
buffer_size = 1
# ===============================================================
# 进程区域索引生成函数，生成 1 ~ num_areas 的列表，然后均匀划分为 num_workers 份
# ===============================================================
def split_indices(num_areas, num_workkers):
    indices = list(range(1, num_areas + 1))   # 生成 1 ~ num_areas
    chunk_size = (num_areas + num_workkers - 1) // num_workkers  # 向上取整
    return [indices[i*chunk_size:(i+1)*chunk_size] for i in range(num_workkers) if indices[i*chunk_size:(i+1)*chunk_size]]

# ===============================================================
# 生成缓冲区
# 返回值：
# buffer: dict of ((tar_area, tar_pop), (src_area, src_pop)) -> np.ndarray of shape (delay_steps,)，用于存储延迟突触输入，缓冲区的主体
# weight_array: np.ndarray of shape (n_src,), 存储每个突触群的权重均值，n_src 为所有源突触群的总数
# prob_array: np.ndarray of shape (n_src,), 存储每个突触群的连接概率
# src_pop_num_array: np.ndarray of shape (n_groups,), 存储每个目标群接收的源突触群数量
# tar_neu_num_array: np.ndarray of shape (n_groups,), 存储每个目标群的神经元数量
# R_array: np.ndarray of shape (total_target_neurons,), 存储每个目标神经元的膜阻值 Rm，用于后续的 IR 计算
# 所用参数：
# area_num: 当前进程负责的区域数量
# NN: 神经元数量表
# SN: 突触连接数表
# delay_cc: 区域间延迟表
# weight: 突触权重表
# dt: 仿真时间步长
# tar_area_list: 当前进程负责的区域列表
# net: 网络配置字典
# ===============================================================
def build_spike_buffer(area_num, NN, SN, delay_cc, weight, dt, tar_area_list, all_area, pop_list, gL, scale_):
    buffer = {}
    weight_array = []
    prob_array = []
    src_pop_num_array = []
    tar_neu_num_array = []
    R_array = []
    for tar_area in tar_area_list:
        for tar_pop in pop_list:
            n_neu = int(NN[tar_area][tar_pop])
            Rm = 1 / gL[tar_pop] * 1000
            src_pop_num = 0
            for src_area in all_area[0:area_num]:
                for src_pop in pop_list:
                    conn_num = SN[tar_area][tar_pop][src_area][src_pop]
                    # 注意：不要在这里除以 1000。Rm = 1/gL*1000 已经把 GΩ→MΩ 换算做完，
                    # dv = w*Rm*dt/TauM 与 GeNN 的 dV = w*dt/C 等价（二者都等于 0.2*w）。
                    # 旧实现多除 1000，导致跨区电流弱 1000 倍；用 --cc-gain 0.001 可复现旧结果。
                    w = weight[tar_area][tar_pop][src_area][src_pop] * scale_

                    if conn_num == 0 or NN[tar_area][tar_pop] == 0 or NN[src_area][src_pop] == 0 or src_area == tar_area:
                        continue  # 无连接则跳过
                    prob = conn_num / NN[src_area][src_pop] / NN[tar_area][tar_pop]
                    prob_array.append(prob)
                    # 延迟步长
                    delay_ms = delay_cc[tar_area][tar_pop][src_area][src_pop]['ave']
                    delay_step = int(np.ceil(delay_ms / dt))
                    # 初始化 buffer
                    buffer[((tar_area, tar_pop), ((src_area, src_pop)))] = np.zeros(delay_step, dtype=np.float32)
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
# 快速更新 inSyn 缓冲区函数（GPU 版，使用 numba cuda）
# 输入参数（注意这里所用参数均在设备端）：
# spike_array: np.ndarray of shape (n_src,), 存储每个源突触群在当前时间步的 spike count
# cum_src: np.ndarray of shape (n_groups,), 存储源突触群数量的累积和，用于定位源突触群所属的目标群体
# tar_neu_num_array: np.ndarray of shape (n_groups,), 存储每个目标群的神经元数量
# prob_array: np.ndarray of shape (n_src,), 存储每个源突触群的连接概率
# weight_array: np.ndarray of shape (n_src,), 存储每个源突触群的权重均值
# inSyn_buffer: np.ndarray of shape (total_target_neurons,), 存储所有目标神经元的 inSyn 缓冲区，将被更新
# rng_states: 预先初始化的 XOROSHIRO128+ 随机数生成器状态数组
# 核函数说明：
# 该核函数每个 block 处理一个源突触群（sc_idx），每个（或者多个）线程负责生成部分随机数并更新 inSyn_buffer
# ===============================================================
@cuda.jit
def fast_update_inSyn_gpu(
    spike_array,           # int32[n_src]
    cum_src,               # int32[n_group]
    tar_neu_num_array,     # int32[n_group]
    prob_array,            # float32[n_src]
    weight_array,          # float32[n_src]
    inSyn_buffer,          # float32[sum_tar_neu]
    rng_states             # xoroshiro states
):
    # blockIdx.x 对应 sc_idx（一个 block 处理一个 sc）
    # tid 对应线程块内线程索引
    # n_threads 对应线程块大小
    # gid 对应全局线程索引
    sc_idx = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    n_threads = cuda.blockDim.x
    gid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    shared_total_hits = cuda.shared.array(1, dtype=int32)
    if sc_idx >= spike_array.size:
        return
    # debug 用：让第一个 block 的第一个线程在 inSyn_buffer[0] 写入一个特殊值，验证核函数是否被正确调用和执行
    # if tid == 0:
    #     inSyn_buffer[0] = 123.0

    sc = int32(spike_array[sc_idx])
    if sc <= 0:
        return

    # 二分查找：找到 group_idx 使得 cum_src[group_idx] >= sc_idx + 1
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

    # 计算start_id
    start_id = int32(0)
    for i in range(group_idx):
        start_id += int32(tar_neu_num_array[i])

    group_neu_count = int32(tar_neu_num_array[group_idx])
    prob = float32(prob_array[sc_idx])
    weight = float32(weight_array[sc_idx])

    if group_neu_count <= 0:
        return
    # 合并sc次binomial，相当于做sc * group_neu_count次二项分布实验，每次命中概率为 prob
    # 在这里有个额外的含义，也就是一个block内所有线程共同完成 sc * group_neu_count 次实验
    n_trials = sc * group_neu_count

    # 这里采用两种路径：
    # 1. 如果 n_trials 较小（<2048），则用 严谨的 Bernoulli 累加（每个线程负责部分实验，最后 block 内归约）
    # 2. 如果 n_trials 较大，则用 Poisson 近似（每个 block 只需一个线程生成总命中数）
    shared_total_hits = cuda.shared.array(1, dtype=int32)

    if n_trials < 2048:
        trials_per_thread = (n_trials + n_threads - 1) // n_threads
        base = tid * trials_per_thread

        local_hits = int32(0)

        rng_idx = sc_idx * n_threads + tid  # ✅ 每线程独立 RNG

        for i in range(trials_per_thread):
            t = base + i
            if t < n_trials:
                u = xoroshiro128p_uniform_float32(rng_states, rng_idx)
                if u < prob:
                    local_hits += 1

        shared_hits = cuda.shared.array(shape=1024, dtype=int32)
        shared_hits[tid] = local_hits
        cuda.syncthreads()

        stride = n_threads // 2
        while stride > 0:
            if tid < stride:
                shared_hits[tid] += shared_hits[tid + stride]
            cuda.syncthreads()
            stride //= 2

        if tid == 0:
            shared_total_hits[0] = shared_hits[0]

    else:
        # ✅ 改成 tid == 0（不是 gid）
        if tid == 0:
            lam = float32(sc * group_neu_count) * prob

            L = math.exp(-lam)
            k = int32(0)
            p_acc = float32(1.0)

            rng_idx = sc_idx * n_threads + tid

            while p_acc > L:
                k += 1
                u = xoroshiro128p_uniform_float32(rng_states, rng_idx)
                p_acc *= u

            shared_total_hits[0] = k - 1

    cuda.syncthreads()
    total_hits = shared_total_hits[0]
    if total_hits <= 0:
        return
    # 获取了总命中数量 total_hits 后，开始分配到各个 neuron 上
    # 如果 group_neu_count 很小（<= MAX_SHARED_BINS），使用共享内存加速，最后一次性写回全局
    # 不过一般用不上这个功能，这是为了后续扩展准备的
    if group_neu_count <= MAX_SHARED_BINS:
        # 定义 shared bins（静态大小）
        shared_bins = cuda.shared.array(shape=MAX_SHARED_BINS, dtype=float32)
        # 每个线程清零分块（因为 MAX_SHARED_BINS 可能大于 blockDim）
        # 每个线程负责清理若干个槽
        stride = n_threads
        for i in range(tid, group_neu_count, stride):
            shared_bins[i] = 0.0
        cuda.syncthreads()

        # 为了分散 RNG 消耗，每个线程生成 hits_per_thread 个 hits
        hits_per_thread = (total_hits + n_threads - 1) // n_threads
        base = tid * hits_per_thread
        rng_base = sc_idx * n_threads + tid  # 区分每个 block 的 rng 段
        for i in range(hits_per_thread):
            h = base + i
            if h < total_hits:
                # 生成随机索引
                u = xoroshiro128p_uniform_float32(rng_states, rng_base)
                post = int32(u * group_neu_count)
                # 这里使用 shared 的 atomic（在 CUDA 中是快速的）
                normal = xoroshiro128p_normal_float32(rng_states, rng_base)
                rand_weight = weight + (0.1 * weight) * normal
                # 保持符号：兴奋性权重截到 >=0，抑制性权重截到 <=0。
                # 原实现统一 max(rand_weight, 0.0) 会把所有跨区抑制权重清零。
                if weight >= 0.0:
                    rand_weight = max(rand_weight, 0.0)
                else:
                    rand_weight = min(rand_weight, 0.0)
                cuda.atomic.add(shared_bins, post, rand_weight)

        cuda.syncthreads()
        # block 内一个线程把 shared_bins 写回全局（按段写回以降低全局冲突）
        # 我们分散写回：每个线程写回一段槽
        for i in range(tid, group_neu_count, stride):
            val = shared_bins[i]
            if val != 0.0:
                cuda.atomic.add(inSyn_buffer, start_id + i, val)

    else:
        # 直接全局原子操作版本
        hits_per_thread = (total_hits + n_threads - 1) // n_threads
        base = tid * hits_per_thread
        rng_base = sc_idx * n_threads + tid
        for i in range(hits_per_thread):
            h = base + i
            if h < total_hits:
                u = xoroshiro128p_uniform_float32(rng_states, rng_base)
                post = int32(u * group_neu_count)
                normal = xoroshiro128p_normal_float32(rng_states, rng_base)
                rand_weight = weight + (0.1 * weight) * normal
                if weight >= 0.0:
                    rand_weight = max(rand_weight, 0.0)
                else:
                    rand_weight = min(rand_weight, 0.0)
                cuda.atomic.add(inSyn_buffer, start_id + post, rand_weight)

# ===============================================================
# 衰减 inSyn 并计算 IR 的函数（Numba CUDA 版）
# 输入参数：
# inSyn: numba.cuda.device_array of shape (n_neurons,), 存储每个神经元的 inSyn 缓冲区
# R: numba.cuda.device_array of shape (n_neurons,), 存储每个神经元的膜阻值 Rm
# dt: 时间步长
# 返回值：
# IR: numba.cuda.device_array of shape (n_neurons,), 存储每个神经元的 IR 值，用于后续的膜电位更新
# ===============================================================
@cuda.jit
def decay_gpu(inSyn, dt):
    i = cuda.grid(1)
    if i < inSyn.size:
        inSyn[i] *= math.exp(-dt / 0.5)

# ===============================================================
# 获取神经元变量数组函数，主要是当前时刻的膜电位和不应期
# 输入参数：
# neuron_populations: dict of area -> population -> neuron_population 对象
# spike_count_buffer: dict of ((tar_area, tar_pop), (src_area, src_pop)) -> np.ndarray of shape (delay_steps,)
# merge: bool, 是否将各群体的数组合并为一个大数组返回
# 返回值：
# array_V: np.ndarray or list of np.ndarray, 存储膜电位 V 的数组
# array_tref: np.ndarray or list of np.ndarray, 存储不应期 RefracTime 的数组
# ===============================================================
def get_neu_vars_array(neuron_populations, spike_count_buffer, merge=True):
    array_V = []
    array_tref = []
    for area in neuron_populations.keys():
        for pop in neuron_populations[area].keys():
            tar_key = (area, pop)
            if any(tar_key == k[0] for k in spike_count_buffer.keys()):
                neu_pop = neuron_populations[area][pop]
                neu_pop.vars["V"].pull_from_device()
                neu_pop.vars["RefracTime"].pull_from_device()
                array_V.append(neu_pop.vars["V"].current_view.copy())
                array_tref.append(neu_pop.vars["RefracTime"].current_view.copy())
    if merge:
        array_V = np.concatenate(array_V) if array_V else np.array([])
        array_tref = np.concatenate(array_tref) if array_tref else np.array([])
    return array_V, array_tref

# ===============================================================
# 准备函数，加载参数文件并生成所需的各种映射
# ===============================================================
def prepare(args):
    # 抑制相对强度 g 的运行时覆盖（只改权重数值，不改变网络结构/编译产物）。
    # getWeightMap_full_type 只读取 connection_params['g']，这里同步覆盖 g_H/g_V/g_P/g_S 保持一致。
    g_override = getattr(args, "g", None)
    if g_override is not None:
        for key in ("g", "g_H", "g_V", "g_P", "g_S"):
            collection_params['connection_params'][key] = float(g_override)
    # 跨区（cortico-cortical）权重缩放：w 作用于兴奋性目标，wI·w 作用于抑制性目标。
    # 对应 Schmidt 2018 的 w 与 wI（w>1 时 wI=2，即 w=1.9 -> 抑制性 3.8）。
    if getattr(args, "w_cc", None) is not None:
        collection_params['connection_params']['cc_weights_factor'] = float(args.w_cc)
    if getattr(args, "w_cc_i", None) is not None:
        collection_params['connection_params']['cc_weights_I_factor'] = float(args.w_cc_i)
    if getattr(args, "data_json", None):
        DataPath = os.path.join(parent_dir, args.data_json)
    elif "surface" in args:
        DataPath=os.path.join(parent_dir, f"model_info_schmidt_motif_diff_s/default_Data_Model__{int(args.surface)}mm2.json")
    else:
        DataPath=os.path.join(parent_dir, f"model_info_schmidt_motif_diff_s/custom_Data_Model_3396.json")
    with open(DataPath, 'r') as f:
        ParamOfAll = json.load(f)
    SynapsesNumber=ParamOfAll["synapses"]
    NeuronNumber=ParamOfAll["neuron_numbers"]
    Dist=ParamOfAll["distances"]
    area_list=ParamOfAll["area_list"]
    pop_list=ParamOfAll["population_list"]
    model_structure = get_struct()
    # SynapsesWeightMean, SynapsesWeightSd = getWeightMap(model_structure, args)
    SynapsesWeightMean, SynapsesWeightSd = getWeightMap_full_type(model_structure)
    delayMap = getDelayMap(model_structure, Dist)
    Ind = getInd(SynapsesNumber, NeuronNumber)
    return NeuronNumber, SynapsesNumber, SynapsesWeightMean, SynapsesWeightSd, delayMap, area_list, pop_list, Ind


def get_parser():
    parser = ArgumentParser()
    parser.add_argument("--duration", type=float, default=500.0, nargs="?", help="Duration to simulate (ms)")
    parser.add_argument("--stim", action="store_true", help="Whether to apply a stimulus")
    parser.add_argument("--stim-start", type=float, default=300, help="start time of stim")
    parser.add_argument("--stim-end", type=float, default=800, help="end time of stim")
    parser.add_argument("--buffer", action="store_true", help="Whether use buffer store spike")
    parser.add_argument("--buffer-size", type=int, default=100, nargs="?", help="Size of recording buffer")
    parser.add_argument("--save-spike", action="store_true", help="whether store spike")
    parser.add_argument("--gpu-ids", type=int, nargs="*", default=list(range(8)),
                        help="GPU IDs to use, e.g. --gpu-ids 0 2 3 4 5 6 7 (default: 0..7)")
    parser.add_argument("--data-json", type=str, default=None,
                        help="Explicit path to a Data_Model json (relative to project root), overrides --surface")
    parser.add_argument("--ext-scale", type=float, default=1.0,
                        help="Global multiplier for external Poisson input rate (default 1.0)")
    parser.add_argument("--vip-ext-scale", type=float, default=1.0,
                        help="Multiplier for external Poisson input rate of VIP (V-type) populations only (default 1.0)")
    parser.add_argument("--sst-ext-scale", type=float, default=1.0,
                        help="Multiplier for external Poisson input rate of SST (S-type) populations only (default 1.0)")
    parser.add_argument("--syn-scale", type=float, default=1.0,
                        help="Global multiplier for intra/inter-area synaptic weights (default 1.0)")
    parser.add_argument("--inh-scale", type=float, default=1.0,
                        help="Multiplier for inhibitory (negative) synaptic weights only (default 1.0)")
    parser.add_argument("--pv-scale", type=float, default=1.0,
                        help="Multiplier for PV (P-type) inhibitory synapses only (default 1.0)")
    parser.add_argument("--ss-scale", type=float, default=1.0,
                        help="Multiplier for SST (S-type) self-connections S->S (default 1.0)")
    parser.add_argument("--vip-gl-scale", type=float, default=1.0,
                        help="Multiplier for leak conductance gL of VIP (V-type) populations only, to flatten f-I gain (default 1.0)")
    parser.add_argument("--sst2vip-scale", type=float, default=1.0,
                        help="Multiplier for SST->VIP inhibitory synapses in layer 4 only (S4->V4, default 1.0)")
    parser.add_argument("--vip2sst-scale", type=float, default=1.0,
                        help="Multiplier for VIP->SST inhibitory synapses in layer 4 only (V4->S4, default 1.0)")
    parser.add_argument("--e23-ee-scale", type=float, default=1.0,
                        help="Multiplier for E->E synaptic weights targeting E23 only (default 1.0). "
                             "Layer-specific knob to lift L2/3 out of its DOWN state.")
    parser.add_argument("--e23-ext-scale", type=float, default=1.0,
                        help="Multiplier for the external Poisson input rate of E23 only (default 1.0). "
                             "Graded alternative to --e23-ee-scale.")
    parser.add_argument("--ext-json", type=str, default=None,
                        help="JSON file {pop: multiplier} applied to the external Poisson rate of each "
                             "population (17 entries). Supersedes --vip-ext-scale/--sst-ext-scale/--e23-ext-scale. "
                             "Used by calibrate_ext.py for per-population external recalibration.")
    parser.add_argument("--cc-gain", type=float, default=1.0,
                        help="Extra multiplier on cortico-cortical weights. 1.0 = correct units "
                             "(same scale as intra-area weights). Use 0.001 to reproduce the "
                             "legacy behaviour that divided cross-area weights by 1000.")
    parser.add_argument("--tag", type=str, default=None,
                        help="Extra suffix appended to the output directory name, "
                             "for runs that share parameters but use a different data file.")
    parser.add_argument("--w-cc", type=float, default=None,
                        help="Scale of cortico-cortical weights onto EXCITATORY targets "
                             "(Schmidt's w; default from config.py = 1.0).")
    parser.add_argument("--w-cc-i", type=float, default=None,
                        help="Scale of cortico-cortical weights onto INHIBITORY targets. "
                             "Schmidt uses wI*w with wI=2, i.e. 3.8 for w=1.9 "
                             "(default from config.py = 0.8).")
    parser.add_argument("--g", type=float, default=None,
                        help="Override relative inhibitory strength g (default: value in config.py, -16). "
                             "Only changes weights, not network structure, so the compiled code is reused.")
    parser.add_argument("--compile-slot", type=int, default=0,
                        help="Slot id appended to the GeNN code-generation directory name. Allows several "
                             "processes to share one GPU without racing on the same generated-code folder.")
    return parser

def parse_all_args():
    parser = get_parser()
    args, unknown = parser.parse_known_args()

    # 手动解析未知参数（--key val 或 --flag）
    extra_args = {}
    key = None
    for item in unknown:
        if item.startswith('--'):
            key = item.lstrip('--').replace('-', '_')
            extra_args[key] = True  # 默认是布尔开关
        elif key is not None:
            extra_args[key] = item  # 赋值
            key = None

    # 合并已知参数与未知参数
    args_dict = vars(args)
    args_dict.update(extra_args)
    return Namespace(**args_dict)

def getCompileName(args):
    # 编译目录名只依赖真正影响 CUDA 代码结构（拓扑/模型）的参数，
    # 运行时缩放参数(ext/vipext/sstext/syn/inh/pv/ss/vipgl)只改 var 数值，不改变结构，
    # 不应进入编译目录名，否则参数扫描会重复编译相同模型。
    name = f"{args.duration/1000.0:.1f}s"
    if ("AreaNum" in args):
        name += f"_AreaNum{args.AreaNum}"
    if ("surface" in args):
        name += f"_surface{args.surface}"
    if (getattr(args, "data_json", None)):
        name += "_balancedjson"
    # 同卡多进程时用 slot 区分代码生成目录，避免并发读写同一个 GenCODE 子目录
    slot = int(getattr(args, "compile_slot", 0) or 0)
    if slot:
        name += f"_slot{slot}"
    return name


def getModelName(args):
    model_name = f"{args.duration/1000.0:.1f}s"
    if ("AreaNum" in args):
        model_name += f"_AreaNum{args.AreaNum}"
    if ("surface" in args):
        model_name += f"_surface{args.surface}"
    if ("scale" in args):
        model_name += f"_scale{args.scale}"
    if ("ext_scale" in args and float(args.ext_scale) != 1.0):
        model_name += f"_ext{args.ext_scale}"
    if ("vip_ext_scale" in args and float(args.vip_ext_scale) != 1.0):
        model_name += f"_vipext{args.vip_ext_scale}"
    if ("sst_ext_scale" in args and float(args.sst_ext_scale) != 1.0):
        model_name += f"_sstext{args.sst_ext_scale}"
    if ("syn_scale" in args and float(args.syn_scale) != 1.0):
        model_name += f"_syn{args.syn_scale}"
    if ("inh_scale" in args and float(args.inh_scale) != 1.0):
        model_name += f"_inh{args.inh_scale}"
    if ("pv_scale" in args and float(args.pv_scale) != 1.0):
        model_name += f"_pv{args.pv_scale}"
    if ("ss_scale" in args and float(args.ss_scale) != 1.0):
        model_name += f"_ss{args.ss_scale}"
    if ("vip_gl_scale" in args and float(args.vip_gl_scale) != 1.0):
        model_name += f"_vipgl{args.vip_gl_scale}"
    if ("sst2vip_scale" in args and float(args.sst2vip_scale) != 1.0):
        model_name += f"_s2v{args.sst2vip_scale}"
    if ("vip2sst_scale" in args and float(args.vip2sst_scale) != 1.0):
        model_name += f"_v2s{args.vip2sst_scale}"
    if (getattr(args, "data_json", None)):
        model_name += "_balancedjson"
    # g 覆盖值进入输出目录名，避免不同 g 的结果互相覆盖（默认 -16 不加后缀）
    if (getattr(args, "g", None) is not None and float(args.g) != -16.0):
        model_name += f"_g{args.g:g}"
    if ("e23_ee_scale" in args and float(args.e23_ee_scale) != 1.0):
        model_name += f"_e23ee{args.e23_ee_scale:g}"
    if ("e23_ext_scale" in args and float(args.e23_ext_scale) != 1.0):
        model_name += f"_e23ext{args.e23_ext_scale:g}"
    if (getattr(args, "tag", None)):
        model_name += f"_{args.tag}"
    if (getattr(args, "w_cc", None) is not None and float(args.w_cc) != 1.0):
        model_name += f"_w{args.w_cc:g}"
    if (getattr(args, "w_cc_i", None) is not None and float(args.w_cc_i) != 1.0):
        model_name += f"_wi{args.w_cc_i:g}"
    if (getattr(args, "ext_json", None)):
        model_name += "_extcal"
    if ("gpu_ids" in args):
        model_name += f"_GPU{len(args.gpu_ids)}"
    return model_name

# ===============================================================
# 子进程函数 Part，用于每个工作进程创建和运行神经网络模型
# 输入参数：
# worker_id: 工作进程 ID
# gpu_id: 分配给该进程的 GPU ID
# area_list: 该进程负责的脑区列表
# NN: 神经元数量 DataFrame
# rate_ext: 外部输入噪声强度 DataFrame
# SN: 突触数量 DataFrame
# weight: 突触权重 DataFrame
# delay_cc: 皮层间延迟 DataFrame
# weight_ext: 外部输入权重 DataFrame
# area_num: 脑区数量
# to_master: 进程间通信队列，发送数据到主进程
# from_master: 进程间通信队列，从主进程接收数据
# done_queue: 进程间通信队列，通知主进程任务完成
# final_queue: 进程间通信队列，发送最终结果到主进程
# ===============================================================
def Part(worker_id, gpu_id,  area_list, all_area, pop_list, NN, SN, weight, delay_cc, area_num, Ind, model_name, args,
         to_master: Queue, from_master: Queue, done_queue: Queue, final_queue: Queue):
    print(f"start proccess {worker_id} on GPU {gpu_id}")
    # 编译目录只依赖结构参数(getCompileName)，运行时缩放参数(ext/vipext/sstext/vipgl等)复用同一编译结果，
    # 避免参数扫描时对相同模型重复编译。worker_id 后缀用于区分同卡多进程(不同 worker)。
    compile_name = getCompileName(args)
    model = GeNNModel("float", f"GenCODE/worker{worker_id}_on_device{gpu_id}_{compile_name}", device_select_method=DeviceSelect.MANUAL, manual_device_id=gpu_id)
    if isinstance(area_list, str):
        area_list = [area_list]
    model.dt = 0.1                                                        # 设置时间步长为 0.1 ms
    if "inSyn" in args:
        model.fuse_postsynaptic_models = False
    else:
        model.fuse_postsynaptic_models = True                             # 开启后突触模型融合以提升性能
    model.default_narrow_sparse_ind_enabled = True                        # 开启窄稀疏连接以节省内存
    model.timing_enabled = True                                           # 开启时间测量以便性能分析
    model.default_var_location = VarLocation.HOST_DEVICE                  # 设置变量默认位置为主机和设备双端
    model.default_sparse_connectivity_location = VarLocation.HOST_DEVICE  # 设置稀疏连接默认位置为主机和设备双端
    # 设置额外的刺激，为了后续分析模型所设计，目前没用到
    trigger_pulse_model = pygenn.create_current_source_model(
        "trigger_pulse",
        params=["start_time","end_time","magnitude"],  # 参数：噪声强度
        injection_code=
        """
        if (t >= start_time && t < end_time) {
            injectCurrent(magnitude);
        }
        """
    )
    neuronParam=collection_params['single_neuron_dict']
    params = {"C": neuronParam['C_m']/1000, "TauM": neuronParam['tau_m'],
                "Vrest": neuronParam['E_L'], "Vreset": neuronParam['V_reset'],
                "Vthresh" : neuronParam['V_th'], "Ioffset": 0,
                "TauRefrac": neuronParam['t_ref']}
    exc_exp_curr_init = init_postsynaptic("ExpCurr", {"tau": 0.5})
    inh_exp_curr_init = init_postsynaptic("ExpCurr", {"tau": 0.5})
    lif_init = {"V": init_var("Normal", {"mean": -150.0, "sd": 50.0}), "RefracTime": params['TauRefrac']}
    input=collection_params['connection_params']['input']
    stim_info=collection_params['stim']
    # print("Creating neuron populations:")
    total_neurons = 0
    neuron_populations = defaultdict(dict)
    poisson_init = {"current": 0.0}
    # 预热策略：初始膜电位 V 设为 Normal(mean=-150, sd=50)，远低于阈值(Vth≈-37~-56mV)。
    # 目的是让神经元在外部输入驱动下从超极化缓慢爬升到静息态附近，跳过开头的爆发式瞬态，
    # 使后续统计的放电率直接落在稳态，无需再手动删除模拟初期数据。
    lif_init = {"V": init_var("Normal", {"mean": -150.0, "sd": 50.0}), "RefracTime": params['TauRefrac']}
    Cm = collection_params['single_neuron_dict']['Cm']
    gL = collection_params['single_neuron_dict']['gL']
    tref = collection_params['single_neuron_dict']['tref']
    Vrest = collection_params['single_neuron_dict']['Vrest']
    Vth = collection_params['single_neuron_dict']['Vth']
    rate_ext = collection_params['single_neuron_dict']['rate_ext']
    Ind_V1 = Ind['V1']
    neuron_group = 0
    # 创建神经元群体
    vip_gl_scale = float(args.vip_gl_scale) if "vip_gl_scale" in args else 1.0
    # 逐群体外部驱动标定表（覆盖类型乘子）
    ext_cal = {}
    if getattr(args, "ext_json", None):
        with open(args.ext_json, "r", encoding="utf-8") as f:
            ext_cal = {k: float(v) for k, v in json.load(f).items() if not k.startswith("#")}
        print(f"[ext-json] {args.ext_json} -> " +
              " ".join(f"{k}:{v:g}" for k, v in sorted(ext_cal.items())), flush=True)
    for area in area_list:
        for pop in pop_list:
            popName = area+pop
            params["C"] = Cm[pop] / 1000.0
            # 对 VIP (V 型) 群体放大 gL，降低膜电阻 R_m 与 f-I 增益，用于检验高增益是否放大双稳态
            eff_gL = gL[pop] * (vip_gl_scale if pop.startswith('V') else 1.0)
            params["TauM"] = Cm[pop] / eff_gL
            params["Vrest"] = Vrest[pop]
            # 复位回到静息电位（对齐 Schmidt 2018 / Potjans-Diesmann 2014）。
            # LIF 中 Vrest 是唯一平衡点，Vreset 不应是比静息更负的恒定值；
            # 真实 AHP 是输入依赖的动态过程，不应靠压低 Vreset 近似。
            params["Vreset"] = Vrest[pop]
            params["Vthresh"] = Vth[pop]
            params["TauRefrac"] = tref[pop]
            pop_size = NeuronNumber[area][pop]
            if pop_size > 0:
                neuron_group += 1
                neuron_pop = model.add_neuron_population(popName, pop_size, "LIF", params, lif_init)
                if area == 'V1' and pop == 'E23' and 'stim_start' in args and 'stim_end' in args:
                    s=stim_info[area][pop]
                    model.add_current_source(area + pop + '_pulse',
                        trigger_pulse_model, neuron_pop,
                        {   "start_time":args.stim_start,
                            "end_time":args.stim_end,
                            "magnitude": s/1000.0},
                )

                ext_weight = weight[area][pop]['external']['external']
                ext_scale = float(args.ext_scale) if "ext_scale" in args else 1.0
                # 对 VIP (V 型, 前缀 'V') / SST (S 型, 前缀 'S') 群体额外应用对应缩放
                vip_ext_scale = float(args.vip_ext_scale) if "vip_ext_scale" in args else 1.0
                sst_ext_scale = float(args.sst_ext_scale) if "sst_ext_scale" in args else 1.0
                type_scale = 1.0
                if pop.startswith('V'):
                    type_scale = vip_ext_scale
                elif pop.startswith('S'):
                    type_scale = sst_ext_scale
                # 分层参数：只放大 E23 的外部 Poisson 输入（分级调节 L2/3 的工作点）
                e23_ext_scale = float(args.e23_ext_scale) if "e23_ext_scale" in args else 1.0
                if pop == 'E23':
                    type_scale *= e23_ext_scale
                # 逐群体标定：优先于类型乘子（表中未列出的群体取 1.0）
                pop_ext_scale = ext_cal.get(pop, 1.0) if ext_cal else 1.0
                eff_scale = ext_scale * type_scale * pop_ext_scale
                rate = SN[area][pop]["external"]["external"] / NN[area][pop] * eff_scale
                # rate = rate_ext[pop]/1000
                poisson_params = {"weight": ext_weight, "tauSyn": 0.5, "rate": rate}
                model.add_current_source(area + pop + "_poisson", "PoissonExp", neuron_pop, poisson_params, poisson_init)
                neuron_pop.spike_recording_enabled = True

                # print("\tPopulation %s: num neurons:%u, external DC offset:%f" % (popName, pop_size, input[pop]/1000.0))
                total_neurons += pop_size
                neuron_populations[area][pop] = neuron_pop
    total_synapses = 0
    synapse_populations = nested_dict()
    syn_group = 0
    # 创建突触群体
    for areaTar, areaSrc in product(area_list, area_list):
        Ind_ = Ind[areaTar]
        for popTar, popSrc in product(pop_list, pop_list):
            if areaTar == areaSrc:
                # factor = Ind_V1[popTar][popSrc] / Ind_[popTar][popSrc] if Ind_[popTar][popSrc] > 0 else 1
                factor = 1.0
            else:
                factor = float(args.scale) if "scale" in args else 1.0
            wAve = weight[areaTar][popTar][areaSrc][popSrc] / 1000.0 * factor
            syn_scale = float(args.syn_scale) if "syn_scale" in args else 1.0
            wAve = wAve * syn_scale
            # 分层参数：只放大 E23 群体接收的 E->E 权重（修复 L2/3 掉入 DOWN 态的问题）
            e23_ee_scale = float(args.e23_ee_scale) if "e23_ee_scale" in args else 1.0
            e23_ee_apply = (e23_ee_scale != 1.0 and popTar == 'E23' and popSrc[0] == 'E')
            if e23_ee_apply:
                wAve = wAve * e23_ee_scale
            # 仅对抑制性(负)权重做额外缩放，用于调 E/I 平衡
            inh_scale = float(args.inh_scale) if "inh_scale" in args else 1.0
            if wAve < 0:
                wAve = wAve * inh_scale
            # 针对性缩放：PV(P类型)抑制权重
            pv_scale = float(args.pv_scale) if "pv_scale" in args else 1.0
            if wAve < 0 and popSrc[0] == 'P':
                wAve = wAve * pv_scale
            # 针对性缩放：SST(S类型)自连接 S->S
            ss_scale = float(args.ss_scale) if "ss_scale" in args else 1.0
            if wAve < 0 and popSrc[0] == 'S' and popTar[0] == 'S':
                wAve = wAve * ss_scale
            # 针对性缩放：第四层 SST<->VIP 互抑（仅 layer 4，即 S4/V4 后缀 '4'）
            # 用于二维联合扫描 SST->VIP 与 VIP->SST 权重，定位 winner-take-all 相变来源
            sst2vip_scale = float(args.sst2vip_scale) if "sst2vip_scale" in args else 1.0
            vip2sst_scale = float(args.vip2sst_scale) if "vip2sst_scale" in args else 1.0
            if wAve < 0 and popSrc.endswith('4') and popTar.endswith('4'):
                if popSrc[0] == 'S' and popTar[0] == 'V':
                    wAve = wAve * sst2vip_scale
                elif popSrc[0] == 'V' and popTar[0] == 'S':
                    wAve = wAve * vip2sst_scale
            wSd = weight[areaTar][popTar][areaSrc][popSrc] / 1000.0 / 10 * factor * syn_scale
            # E23 的 E->E 放大同样作用于方差，保持 PSC_rel_sd_normal = 0.1 的相对离散度
            if e23_ee_apply:
                wSd = wSd * e23_ee_scale
            synNum = SN[areaTar][popTar][areaSrc][popSrc]
            tarName = areaTar+popTar
            srcName = areaSrc+popSrc
            synName = srcName+"2"+tarName
            meanDelay=delayMap[areaTar][popTar][areaSrc][popSrc]['ave']
            delay_sd=delayMap[areaTar][popTar][areaSrc][popSrc]['sd']
            max_d=delayMap[areaTar][popTar][areaSrc][popSrc]['max']
            if(synNum>0):
                syn_group += 1
                connect_params = {"num": synNum}
                d_dist = {"mean": meanDelay, "sd": delay_sd, "min": model.dt, "max": max_d}
                total_synapses += synNum
                matrix_type = "PROCEDURAL"
                if popSrc.startswith("E"):
                    w_dist = {"mean": wAve, "sd": wSd, "min": 0.0, "max": float(np.finfo(np.float32).max)}
                else:
                    w_dist = {"mean": wAve, "sd": wSd, "min": float(-np.finfo(np.float32).max), "max": 0.0}
                
                static_synapse_init = init_weight_update("StaticPulseDendriticDelay", {},
                                                    {"g": init_var("NormalClipped", w_dist),
                                                    "d": init_var("NormalClippedDelay", d_dist)})
                if popSrc[0] == 'E':
                    syn_pop = model.add_synapse_population(synName, matrix_type,
                                neuron_populations[areaSrc][popSrc], neuron_populations[areaTar][popTar],
                                static_synapse_init, exc_exp_curr_init,
                                init_sparse_connectivity("FixedNumberTotalWithReplacement", connect_params))
                else:
                    syn_pop = model.add_synapse_population(synName, matrix_type,
                                neuron_populations[areaSrc][popSrc], neuron_populations[areaTar][popTar],
                                static_synapse_init, inh_exp_curr_init,
                                init_sparse_connectivity("FixedNumberTotalWithReplacement", connect_params))
                # Set max dendritic delay and span type
                syn_pop.max_dendritic_delay_timesteps = int(round(max_d / DT_MS))
                if matrix_type=="PROCEDURAL":
                    syn_pop.num_threads_per_spike = NUM_THREADS_PER_SPIKE
                synapse_populations[areaTar][popTar][areaSrc][popSrc] = syn_pop
            # else:
                # synapse_populations[areaTar][popTar][areaSrc][popSrc] = None
        print("Total neurons=%u, total synapses=%u" % (total_neurons, total_synapses))
    # 代码生成阶段
    time_start = perf_counter()
    model.build()
    time_end = perf_counter()
    build_time = time_end - time_start
    # 分配显存阶段
    time_start = perf_counter()
    model.load(num_recording_timesteps=buffer_size)
    time_end = perf_counter()
    ld_time = time_end - time_start
    print(f"{worker_id} build over")
    # 确保 log 目录存在并清空当前 worker 的 log 文件（truncate）
    os.makedirs(f"log/log_{model_name}", exist_ok=True)
    log_path = f"log/log_{model_name}/worker_{worker_id}.log"
    open(log_path, "w").close()  # 以写模式打开并立即关闭以清空文件内容
    with open(f"log/log_{model_name}/worker_{worker_id}.log", "a") as f:
        f.write(f"{total_neurons},"
                f"{neuron_group},"
                f"{total_synapses},"
                f"{syn_group},"
                f"{build_time*1000:.2f},"
                f"{ld_time*1000:.2f}\n")
    # 构建 spike_count_buffer 和 inSyn_buffer
    spike_count_buffer, weight_array, prob_array, src_pop_num_array, tar_neu_num_array, R_array  = \
        build_spike_buffer(area_num, NN, SN, delay_cc, weight, dt=model.dt, tar_area_list=area_list,
                           all_area=all_area, pop_list=pop_list, gL=gL,
                           scale_=(float(args.scale) if "scale" in args else 1.0)
                                  * (float(args.syn_scale) if "syn_scale" in args else 1.0)
                                  * float(getattr(args, "cc_gain", 1.0)))

    cum_src = np.cumsum(src_pop_num_array)  # cumulative counts
    inSyn_buffer = np.zeros(len(R_array), dtype=np.float32)
    inSyn_buffer_temp = np.zeros_like(inSyn_buffer)  # 用于从 GPU 拷贝回来的临时缓冲区
    cuda.select_device(gpu_id)

    # numba.cuda 相关准备——————————————————————————————————————————————————————————————————————————————————————
    d_cum_src   = cuda.to_device(cum_src.astype(np.int32))
    d_tar_num   = cuda.to_device(tar_neu_num_array.astype(np.int32))
    d_prob      = cuda.to_device(prob_array.astype(np.float32))
    d_weight    = cuda.to_device(weight_array.astype(np.float32))
    d_inSyn     = cuda.to_device(inSyn_buffer.astype(np.float32))
    d_R         = cuda.to_device(R_array.astype(np.float32))
    d_IR = cuda.device_array_like(d_inSyn)  # 用作中间 IR 存储
    N_inSyn = len(inSyn_buffer)  # 先前已知
    IR = np.empty_like(inSyn_buffer, dtype=np.float32)
    threads_per_block = 128
    blocks_per_grid = (N_inSyn + threads_per_block - 1) // threads_per_block

    # 获得 GPU 上的 spike_array 存储，以及更新inSyn的 kernel 配置
    d_spike_array = cuda.device_array(len(spike_count_buffer), dtype=np.int32)
    threads = 128  # 或 256，视 GPU 而定；128 是比较保守的起点
    blocks = len(spike_count_buffer)  # 一个 block per sc
    rng_states = create_xoroshiro128p_states(blocks * threads, seed=1234)
    # numba.cuda 相关准备——————————————————————————————————————————————————————————————————————————————————————

    current_step = 0
    local_spike_history = []  # 每步 append 完整 spike_data_temp，用于仿真结束后一次性发回主进程
    buffer_keys = list(spike_count_buffer.keys())  # 固定顺序（非常重要）
    tar_key_set = set(k[0] for k in spike_count_buffer.keys())

    pop_offsets = {}
    offset = 0
    for area in sorted(neuron_populations.keys()):   # 保持确定性顺序
        for pop in sorted(neuron_populations[area].keys()):
            if (area, pop) in tar_key_set:
                size = neuron_populations[area][pop].num_neurons
                pop_offsets[(area, pop)] = (offset, size)
                offset += size

    log_buffer = []
    log_flush_interval = 500  # 每 100 步写一次
    time_start = perf_counter()
    out_post_history = nested_dict()
    VV_history = nested_dict()
    cc_inSyn = nested_dict()
    while model.t < duration:
        if model.t >= 20:
            xxx = 1
        if spike_count_buffer:
            t0 = perf_counter()
            # 1) 读取：取 "当前步后 delay 步到达" 的槽
            #    read_idx = (current_step - 1) % L  (t=0 -> last slot)
            spike_list = []
            read_indices = []   # 保存对应的 read_idx，后面写回时复用
            for k in buffer_keys:
                buf = spike_count_buffer[k]
                L = len(buf)
                read_idx = (current_step - 1) % L
                v = int(buf[read_idx])
                # 立即清零，防止累积 / 下次重复读取
                buf[read_idx] = 0
                spike_list.append(v)
                read_indices.append((k, read_idx))  # 记录以便后面写回同一槽
            spike_array = np.array([ buf[current_step % len(buf)] 
                            for buf in spike_count_buffer.values() ], dtype=np.int32)
            t2 = perf_counter()
            # 2) 更新 inSyn（numba jitted）
            # t3 = perf_counter()
            # fast_update_inSyn(spike_array, cum_src, tar_neu_num_array, prob_array, weight_array, inSyn_buffer)
            # t4 = perf_counter()

            # 2) 更新 inSyn (numba.cuda加速)
            t3 = perf_counter()
            d_spike_array.copy_to_device(spike_array)
            fast_update_inSyn_gpu[blocks, threads](
                d_spike_array,
                d_cum_src,
                d_tar_num,
                d_prob,
                d_weight,
                d_inSyn,
                rng_states
            )
            cuda.synchronize()
            d_inSyn.copy_to_host(inSyn_buffer_temp)
            inSyn_buffer += inSyn_buffer_temp * math.exp(-model.dt/1)  # 累加到主机端的 inSyn_buffer
            t4 = perf_counter()

            # 3) 拉取神经元变量并更新膜电位（尽量减少拷贝）
            t10 = perf_counter()
            # array_V, _ = get_neu_vars_array(neuron_populations, spike_count_buffer)
            model.step_time()
            t11 = perf_counter()

            if "inSyn" in args and model.t > 700.0:
                record_inSyn(out_post_history, area_list, synapse_populations, pop_list)


            # 4) 将 IR 应用到各 population（注意 slice 的 offset 必须与 build_spike_buffer 中的 group 划分一致）
            offset = 0
            for area in neuron_populations.keys():
                for pop in neuron_populations[area].keys():
                    # 如果当前 (area, pop) 是某些目标键的 tar，则把本步的 spike_count 累加到对应的 buffer 槽中
                    if (area, pop) in tar_key_set:
                        neu_pop = neuron_populations[area][pop]
                        neu_pop.vars["V"].pull_from_device()
                        neu_pop.vars["RefracTime"].pull_from_device()
                        pop_size = neu_pop.num_neurons
                        array_V_tmp = neu_pop.vars["V"].current_view.copy()
                        array_tref_tmp = neu_pop.vars["RefracTime"].current_view.copy()
                        dv = inSyn_buffer[offset : offset + pop_size] * R_array[offset : offset + pop_size] * model.dt / neu_pop.params["TauM"].value
                        dv[array_tref_tmp > 0] = 0.0
                        array_V_tmp += dv
                        neu_pop.vars["V"].current_view[:] = array_V_tmp
                        if "inSyn" in args and model.t > 700.0:
                            VV = array_V_tmp
                            if isinstance(VV_history[area][pop], dict):
                                VV_history[area][pop] = []
                            VV_history[area][pop].append(VV)
                            if isinstance(cc_inSyn[area][pop], dict):
                                cc_inSyn[area][pop] = []
                            cc_inSyn_temp = inSyn_buffer[offset : offset + pop_size]
                            cc_inSyn[area][pop].append(cc_inSyn_temp)
                        neu_pop.vars["V"].push_to_device()
                        offset += pop_size
            t9 = perf_counter()

            # 5) 衰减
            t5 = perf_counter()
            # d_inSyn.copy_to_device(inSyn_buffer)  # 把更新后的 inSyn_buffer 传回 GPU
            # decay_gpu[blocks_per_grid, threads_per_block](d_inSyn, model.dt)
            # d_inSyn.copy_to_host(inSyn_buffer)  # 把衰减后的 inSyn_buffer 拷贝回主机
            inSyn_buffer = inSyn_buffer * math.exp(-model.dt/0.5)  # CPU 端衰减
            d_inSyn.copy_to_device(np.zeros_like(inSyn_buffer_temp))  # GPU 端清零以准备下一步更新
            cuda.synchronize()
            t6 = perf_counter()

            if model.timestep % 100 == 0 and "inSyn" in args and model.t > 700.0:
                if out_post_history:
                    try:
                        save_inSyn(out_post_history)
                    except Exception as e:
                        print(f"[Worker {worker_id}] save_inSyn error: {e}")
                    out_post_history = nested_dict()

                if VV_history:
                    try:
                        save_volt(VV_history)
                    except Exception as e:
                        print(f"[Worker {worker_id}] save_inSyn error: {e}")
                    VV_history = nested_dict()

                if cc_inSyn:
                    try:
                        save_cc_inSyn(cc_inSyn)
                    except Exception as e:
                        print(f"[Worker {worker_id}] save_inSyn error: {e}")
                    cc_inSyn = nested_dict()


            # 子进程本地打印自己想要的时间统计（主进程不再收到这些字段）
            # print(f"[Worker {worker_id}] timestep={model.timestep} step_time={(t11-t10)*1000:.3f} ms "
            #       f"update_V={(t9-t6)*1000:.3f} ms update_inSyn={(t4-t3)*1000:.3f} ms "
            #       f"update_decay={(t6-t5)*1000:.3f} ms update_spike={(t2 -t0)*1000:.3f} ms "
            #       f"total_update={(t9-t0)*1000:.3f} ms")
            log_buffer.append(
                f"{model.timestep},"
                f"{(t11-t10)*1000:.3f},"
                f"{(t9-t11)*1000:.3f},"
                f"{(t4-t3)*1000:.3f},"
                f"{(t6-t5)*1000:.3f},"
                f"{(t2-t0)*1000:.3f},"
                f"{(t9-t0)*1000:.3f}"
            )
            if len(log_buffer) >= log_flush_interval:
                with open(f"log/log_{model_name}/worker_{worker_id}.log", "a") as f:
                    f.write("\n".join(log_buffer) + "\n")
                log_buffer.clear()
        else:
            t10 = perf_counter()
            model.step_time()
            t11 = perf_counter()
            offset = 0
            if "inSyn" in args and model.t > 700.0:
                for area in neuron_populations.keys():
                    for pop in neuron_populations[area].keys():
                        if (area, pop) in tar_key_set:
                            neu_pop = neuron_populations[area][pop]
                            neu_pop.vars["V"].pull_from_device()
                            pop_size = neu_pop.num_neurons
                            array_V_tmp = neu_pop.vars["V"].current_view.copy()
                            if "inSyn" in args and model.t > 700.0:
                                VV = array_V_tmp
                                if isinstance(VV_history[area][pop], dict):
                                    VV_history[area][pop] = []
                                VV_history[area][pop].append(VV)
                            offset += pop_size

            if model.timestep % 100 == 0 and "inSyn" in args and model.t > 700.0:
                if out_post_history:
                    try:
                        save_inSyn(out_post_history)
                    except Exception as e:
                        print(f"[Worker {worker_id}] save_inSyn error: {e}")
                    out_post_history = nested_dict()

                if VV_history:
                    try:
                        save_volt(VV_history)
                    except Exception as e:
                        print(f"[Worker {worker_id}] save_inSyn error: {e}")
                    VV_history = nested_dict()

                if cc_inSyn:
                    try:
                        save_cc_inSyn(cc_inSyn)
                    except Exception as e:
                        print(f"[Worker {worker_id}] save_inSyn error: {e}")
                    cc_inSyn = nested_dict()

            # 子进程本地打印自己想要的时间统计（主进程不再收到这些字段）
            # print(f"[Worker {worker_id}] timestep={model.timestep} step_time={(t11-t10)*1000:.3f} ms ")
            log_buffer.append(
                f"{model.timestep},"
                f"{(t11-t10)*1000:.3f},"
            )
            if len(log_buffer) >= log_flush_interval:
                with open(f"log/log_{model_name}/worker_{worker_id}.log", "a") as f:
                    f.write("\n".join(log_buffer) + "\n")
                log_buffer.clear()

        # 6) 记录 spikes -> 本地保存 -> 生成 processed 发给主进程
        spike_data_temp = { area: {pop: [] for pop in neuron_populations[area].keys()} for area in neuron_populations.keys() }
        model.pull_recording_buffers_from_device()
        record_spike(neuron_populations, spike_data_temp)

        # ---- 本地累积完整 spike 数据（不发送） ----
        local_spike_history.append(spike_data_temp)

        # ---- 构建精简的 processed（仅 spike_count），发送给主进程 ----
        processed = {"spike_count": {}}
        for area, pop_dict in spike_data_temp.items():
            processed["spike_count"][area] = {}
            for pop, data_chunks in pop_dict.items():
                if not data_chunks:
                    processed["spike_count"][area][pop] = 0
                    continue
                all_spikes = np.vstack(data_chunks)
                spike_count = all_spikes.shape[0]
                processed["spike_count"][area][pop] = int(spike_count)

        # 把当前进程的数据发给主进程
        # 仅发送精简消息到主进程（主进程用 timestamp 计算 latency）
        msg = {
            "worker_id": worker_id,
            "processed": processed,
            "timestamp": time.perf_counter()
        }
        to_master.put(msg)

        # signal 主进程该 worker 本步完成
        done_queue.put(worker_id)
        # 7) 等主进程回复并写回到 same read slot（表示这些 spikes 会在 t + delay 到达）
        msg = from_master.get()
        if msg["type"] == "continue":
            if spike_count_buffer:
                # 可以更新模型参数，例如 rate 或 weight
                updates = msg.get("updates", None)
                if updates:
                    count_info = updates["spike_count"]
                    for (k, idx) in read_indices:
                        # k 是 (tar, src)
                        (tar, src) = k
                        src_area, src_pop = src
                        # 从主进程聚合数据中取出对应 source 的 spike_count（若没有则 0）
                        spike_count = count_info.get(src_area, {}).get(src_pop, 0)
                        spike_count_buffer[k][idx] = spike_count
        elif msg["type"] == "stop":
            break
        current_step += 1
    time_end = perf_counter()
    with open(f"log/log_{model_name}/worker_{worker_id}.log", "a") as f:
        f.write(f"total_simulation_time,{(time_end - time_start)*1000:.2f} ms\n")
    # 仿真循环结束：一次性把 local_spike_history 发回主进程用于绘图（可能很大）
    final_msg = {"worker_id": worker_id, "final_spike_data": local_spike_history}
    final_queue.put(final_msg)

# ===============================================================
# 合并多个 worker 的 spike data 函数
# 输入参数：
# spike_data_blocks: list of spike_data dicts from multiple workers
# 返回值：
# merged spike_data dict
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
                merged[area][pop].extend(spikes)   # 把多个 worker 的数据拼接到一起
    return merged

# ===============================================================
# 主程序入口
# ===============================================================
if __name__ == "__main__":
    args = parse_all_args()
    duration = int(args.duration)
    duration_timesteps = duration / DT_MS
    model_name = getModelName(args)
    num_workers = int(args.AreaNum)   # 总进程数
    scale_ = float(args.scale) if "scale" in args else 1.0
    split_idx = split_indices(num_workers,num_workers)
    NN, SN, weight, _, delayMap, area_list, pop_list, Ind = prepare(args)
    NeuronNumber = defaultdict(dict)
    for area in area_list:
        area_num = 0
        for pop in pop_list:
            if has_key_path(NN, area, pop):
                popNum = NN[area][pop]
                area_num += popNum
                NeuronNumber[area][pop] = popNum
        NeuronNumber[area]['total'] = area_num

    to_master_queues = []
    from_master_queues = []
    processes = []
    # 在主进程创建时，新增一个 done_queue 用于异步通知谁完成了
    done_queue = Queue()
    final_queue = Queue()
    # 创建双向队列
    for i in range(num_workers):
        to_master = Queue()
        from_master = Queue()
        to_master_queues.append(to_master)
        from_master_queues.append(from_master)
        gpu_id = args.gpu_ids[i % len(args.gpu_ids)]
        assigned_areas = [area_list[j-1] for j in split_idx[i]]
        p = Process(target=Part,
                    args=(i,
                          gpu_id,
                          assigned_areas, area_list, pop_list,
                          NN, SN, weight, delayMap, num_workers, Ind, model_name, args,
                          to_master, from_master, done_queue, final_queue))
        p.start()
        processes.append(p)


    # 主循环
    step = 0
    max_steps = duration_timesteps // buffer_size
    master_log_buffer = []
    log_flush_interval = 100 * num_workers  # 每 100 步写一次
    while step < max_steps:
        per_worker_processed = []
        # ---- 等待所有子进程提交数据 ----
        for i in range(num_workers):
            wid = done_queue.get()       # 谁先完成谁的 id 先到
            msg = to_master_queues[wid].get()
            recv_time = time.perf_counter()

            latency = recv_time - msg["timestamp"]
            data_size = len(pickle.dumps(msg))
            speed_MBps = data_size / (latency * 1024 * 1024)

            # print(f"[Round {step}] Worker {msg['worker_id']} -> 主进程: "
            #     f"延迟 {latency*1000:.3f} ms, "
            #     f"速度 {speed_MBps:.2f} MB/s, "
            #     f"大小 {data_size/1024:.1f} KB")
            master_log_buffer.append(
                f"{step},"
                f"{msg['worker_id']},"
                f"{latency*1000:.3f},"
                f"{speed_MBps:.2f},"
                f"{data_size/1024:.1f}"
            )
            if len(master_log_buffer) >= log_flush_interval:
                with open(f"log/log_{model_name}/master.log", "a") as f:
                    f.write("\n".join(master_log_buffer) + "\n")
                master_log_buffer.clear()
            per_worker_processed.append(msg["processed"]["spike_count"])

        # 聚合 spike_count（把所有 worker 的计数相加），并重算 rate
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


        # ---- 广播给子进程继续跑 ----
        for q in from_master_queues:
            q.put({"type": "continue", "updates": processed_data})

        step += 1

        if step % 100 == 0 and "inSyn" in args and step > 7000:
            archive_and_clear(step / 10)

    # ---- 仿真完成，发送 stop ----
    for q in from_master_queues:
        q.put({"type": "stop"})

     # 等待并收集子进程把 final spike history 放到 final_queue（每个 worker 一个大消息）
    final_blocks = []
    for _ in range(num_workers):
        final_msg = final_queue.get()  # blocks until next final arrives
        print(f"主进程收到 worker {final_msg['worker_id']} 的 final_spike_data ({len(final_msg['final_spike_data'])} timesteps).")
        final_blocks.append(final_msg["final_spike_data"])

    # ---- 等待所有子进程退出 ----
    for p in processes:
        p.join()

    # 合并并绘图（使用你原来的 merge_spike_data + visualize 流程）
    final_spike_data = {}
    for b in final_blocks:
        merged = merge_spike_data(b)  # 注意：merge_spike_data 需要接受 list-of-blocks 风格，这里 b 是列表
        # merge 到 final_spike_data
        for area, pop_dict in merged.items():
            final_spike_data.setdefault(area, {})
            for pop, spikes in pop_dict.items():
                final_spike_data[area].setdefault(pop, [])
                final_spike_data[area][pop].extend(spikes)

    print("所有子进程已结束，主进程退出。")
    for area, area_dict in final_spike_data.items():
        spike_data_temp = {}
        spike_data_temp[area] = area_dict
        save_spike(spike_data_temp, model_name)
        visualize("Test", spike_data_temp, duration=duration, drop=0, neurons_per_group=200,
                group_spacing=20, NeuronNumber=NeuronNumber, vis_content=vis_content)
