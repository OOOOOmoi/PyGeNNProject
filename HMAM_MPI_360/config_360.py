# -*- coding: utf-8 -*-
"""
config_360.py — 360 脑区 (HCP-MMP) 数据适配层

仿照 HMAM_MPI/config.py 的接口，但从 model_info_0.1%_CY001.json 直接构建
pandas 对象，与旧版 out_1mm2 pkl 数据格式完全对齐：
  NN        : Series[(area, layer, pop)]            神经元数量
  SN        : DataFrame[(tar), (src)]               突触数量 (含区内+区间)
  SN_ext    : Series[(area, layer, pop)]            外部突触数量 (占位, 主流程未使用)
  weight    : DataFrame[(tar), (src)]               权重均值 (pA, 主程序 /1000 转 nA)
  weight_sd : DataFrame                             权重标准差 (主流程未使用, 占位)
  rate_ext  : Series[(area, layer, pop)]            外部 Poisson 速率 (Hz, 主程序再乘 rate_scale)
  weight_ext: Series[(area, layer, pop)]            外部输入权重 (按 HMAM_MPI 约定原样使用)
  delay_cc  : DataFrame[src_area, tar_area]         区间传导延迟 (ms)
  delay_cc_sd: DataFrame                            延迟标准差 (占位, 主程序用 mean/10)

JSON 中没有权重/延迟/外部输入数据, 采用以下默认假设 (均为 net 字典中可配置的参数):
  * 权重按源群体类型取常数: E 源 = W_E, I 源 = W_I (数值取自旧 out_1mm2 的均值)
  * 区间延迟取常数 DELAY_INTER_MS (旧模型 delay_cc 为 3.3~39.6 ms, 均基于纤维长度, 新数据无此信息)
  * 外部输入: 所有群体统一 RATE_EXT_HZ (旧模型 rate_ext 均值 3.59 Hz) 与 WEIGHT_EXT (旧均值 12.37)
    —— 以上 4 个默认值都是扩展到全脑前需要与用户确认的关键假设
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

# ----------------------------- 路径 -----------------------------
DATA_DIR = Path(__file__).parent / 'data'
JSON_PATH = DATA_DIR / 'model_info_0.1%_CY001.json'

# ----------------------------- 群体/层命名约定 -----------------------------
# JSON 8 群体 -> (旧模型 layer, 旧模型 population)
POP2LAYER = {
    'e2/3': ('II/III', 'E'), 'i2/3': ('II/III', 'I'),
    'e4':   ('IV',     'E'), 'i4':   ('IV',     'I'),
    'e5':   ('V',      'E'), 'i5':   ('V',      'I'),
    'e6':   ('VI',     'E'), 'i6':   ('VI',     'I'),
}
layer_map = {'II/III': '23', 'IV': '4', 'V': '5', 'VI': '6'}
LAYER_LIST = ['II/III', 'IV', 'V', 'VI']
POP_LIST = ['E', 'I']

# ----------------------------- 默认模型参数 -----------------------------
# 数值取自旧版 HMAM/out_1mm2 数据集的统计均值, 神经元参数与旧 net.yaml 完全一致
W_E = 15.65            # pA, E 源突触权重 (旧 E-source 均值 15.6537)
W_I = -59.81           # pA, I 源突触权重 (旧 I-source 均值 -59.8140)
DELAY_INTER_MS = 3.0   # ms, 区间传导延迟常数 (旧 delay_cc 非零范围 3.26~39.56, 均值 29.0; 无距离数据时的占位值)
WEIGHT_EXT = 12.37     # 外部输入权重, 按 HMAM_MPI 约定直接使用 (旧 weights_ext 均值)
RATE_EXT_HZ = 3.6      # Hz, 外部 Poisson 速率基数 (旧 rate_ext 均值 3.59; 主程序默认再乘 rate_scale=5)
K_EXT = 1600           # 外部突触数占位 (Potjans 风格, 仅用于填充 SN_ext, 主流程不读取)

# 与旧 net.yaml 完全一致的 LIF 神经元参数
net = {
    'layer_list': LAYER_LIST,
    'population_list': POP_LIST,
    'delay_e': 1.5,  'delay_e_sd': 0.75,    # ms, 区内 E 源延迟
    'delay_i': 0.75, 'delay_i_sd': 0.375,   # ms, 区内 I 源延迟
    'eta_ext': 1.1,
    'p_transmit': 1.0,
    'neuron_model_E': 'iaf_psc_exp', 'neuron_model_I': 'iaf_psc_exp',
    'neuron_params_E': {'C_m': 220.0, 'E_L': -70.0, 'V_reset': -70.0, 'V_th': -45.0,
                        't_ref': 2.0, 'tau_m': 10.0, 'tau_syn_ex': 2.0, 'tau_syn_in': 2.0},
    'neuron_params_I': {'C_m': 100.0, 'E_L': -70.0, 'V_reset': -70.0, 'V_th': -45.0,
                        't_ref': 2.0, 'tau_m': 10.0, 'tau_syn_ex': 2.0, 'tau_syn_in': 2.0},
}

# ----------------------------- JSON 加载 (模块级缓存) -----------------------------
_cache = {}


def _load_json():
    if 'data' not in _cache:
        with open(JSON_PATH, 'r', encoding='utf-8') as f:
            _cache['data'] = json.load(f)
    return _cache['data']


def get_area_list():
    """360 脑区名列表 (R_*/L_* 前缀, 不含连字符, 无需 remove_dash 处理)"""
    return list(_load_json()['arealist'])


net['area_list'] = None  # 惰性; 第一次调用 get_area_list 后由 _ensure_net_areas 填充


def _ensure_net_areas():
    if net['area_list'] is None:
        net['area_list'] = get_area_list()
    return net['area_list']


def _build_indices():
    """构建 (area, layer, pop) MultiIndex 与位置映射"""
    areas = _ensure_net_areas()
    tuples = [(a, l, p) for a in areas for l in LAYER_LIST for p in POP_LIST]
    index = pd.MultiIndex.from_tuples(tuples, names=['area', 'layer', 'population'])
    pos = {t: i for i, t in enumerate(tuples)}
    return areas, tuples, index, pos


def get_NN():
    """神经元数量 Series[(area, layer, pop)]"""
    if 'NN' in _cache:
        return _cache['NN']
    data = _load_json()
    areas, _, index, _ = _build_indices()
    nn_json = data['neuron_number']
    vals = np.zeros(len(index), dtype=np.int64)
    layer_pos = {l: i for i, l in enumerate(LAYER_LIST)}
    for ai, area in enumerate(areas):
        d = nn_json[area]
        for jpop, (layer, ptype) in POP2LAYER.items():
            vals[ai * 8 + layer_pos[layer] * 2 + (0 if ptype == 'E' else 1)] = d[jpop]
    NN = pd.Series(vals, index=index)
    _cache['NN'] = NN
    return NN


def get_SN():
    """突触数量 DataFrame[(tar), (src)] + 外部突触占位 Series"""
    if 'SN' in _cache:
        return _cache['SN'], _cache['SN_ext']
    data = _load_json()
    areas, _, index, pos = _build_indices()
    n = len(index)
    arr = np.zeros((n, n), dtype=np.int64)
    sn_json = data['synapse_number']
    for tar_area, popdict in sn_json.items():
        for jpop, srcdict in popdict.items():
            tl, tp = POP2LAYER[jpop]
            ti = pos[(tar_area, tl, tp)]
            for src_area, spopdict in srcdict.items():
                for spop, val in spopdict.items():
                    sl, sp = POP2LAYER[spop]
                    si = pos[(src_area, sl, sp)]
                    arr[ti, si] += val
    SN = pd.DataFrame(arr, index=index, columns=index)
    # 外部突触占位: 常数 K_EXT (主流程未使用)
    SN_ext = pd.Series(np.full(n, K_EXT, dtype=np.int64), index=index)
    _cache['SN'] = SN
    _cache['SN_ext'] = SN_ext
    return SN, SN_ext


def get_weight():
    """权重均值/标准差 DataFrame (pA): E 源 = W_E, I 源 = W_I, 无连接处为 0"""
    if 'weight' in _cache:
        return _cache['weight'], _cache['weight_sd']
    SN, _ = get_SN()
    _, _, index, _ = _build_indices()
    is_E_src = np.array([p == 'E' for (_, _, p) in index])
    w = np.where(is_E_src[None, :], W_E, W_I).astype(np.float64)
    w = np.where(SN.values > 0, w, 0.0)
    weight = pd.DataFrame(w, index=index, columns=index)
    weight_sd = pd.DataFrame(np.abs(w) / 10.0, index=index, columns=index)
    _cache['weight'] = weight
    _cache['weight_sd'] = weight_sd
    return weight, weight_sd


def get_weight_ext():
    """外部输入权重 Series (按 HMAM_MPI 约定原样使用, 不除 1000)"""
    if 'weight_ext' in _cache:
        return _cache['weight_ext'], _cache['weight_ext_sd']
    _, _, index, _ = _build_indices()
    weight_ext = pd.Series(np.full(len(index), WEIGHT_EXT), index=index)
    weight_ext_sd = pd.Series(np.full(len(index), WEIGHT_EXT / 10.0), index=index)
    _cache['weight_ext'] = weight_ext
    _cache['weight_ext_sd'] = weight_ext_sd
    return weight_ext, weight_ext_sd


def get_ext_rate():
    """外部 Poisson 速率基数 Series (Hz), 所有群体统一 RATE_EXT_HZ"""
    if 'rate_ext' in _cache:
        return _cache['rate_ext']
    _, _, index, _ = _build_indices()
    rate_ext = pd.Series(np.full(len(index), RATE_EXT_HZ), index=index)
    _cache['rate_ext'] = rate_ext
    return rate_ext


def get_cc_delay():
    """区间延迟矩阵 DataFrame[src_area, tar_area] (ms), 常数 DELAY_INTER_MS"""
    if 'delay_cc' in _cache:
        return _cache['delay_cc'], _cache['delay_cc_sd']
    areas = _ensure_net_areas()
    d = np.full((len(areas), len(areas)), DELAY_INTER_MS)
    np.fill_diagonal(d, 0.0)   # 区内不用此矩阵 (区内用 net['delay_e'/'delay_i'])
    delay_cc = pd.DataFrame(d, index=areas, columns=areas)
    delay_cc_sd = pd.DataFrame(d / 10.0, index=areas, columns=areas)
    _cache['delay_cc'] = delay_cc
    _cache['delay_cc_sd'] = delay_cc_sd
    return delay_cc, delay_cc_sd


def has_key_path(d, *keys):
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return False
    return True


def remove_dash_from_index_columns(df):
    """与旧版接口保持一致 (360 脑区名无连字符, 实际为恒等操作)"""
    if hasattr(df, "index"):
        if isinstance(df.index, pd.MultiIndex):
            df.index = df.index.map(lambda x: tuple(s.replace("-", "") for s in x))
        else:
            df.index = df.index.str.replace("-", "")
    if hasattr(df, "columns"):
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.map(lambda x: tuple(s.replace("-", "") for s in x))
        else:
            df.columns = df.columns.str.replace("-", "")
    return df
