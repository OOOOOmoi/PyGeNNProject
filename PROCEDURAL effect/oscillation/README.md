# Wang-Buzsaki (1996) ING 模型 — PyGeNN 5.2 实现

论文: Wang X-J & Buzsaki G, "Gamma Oscillation by Synaptic Inhibition in a
Hippocampal Interneuronal Network Model", *J. Neurosci.* 16(20):6402-6413.

与 MATLAB 复现版 (`wb1996_*.m`) 严格对齐的 GPU 实现。

## 文件

| 文件 | 说明 |
|------|------|
| `wb1996_genn.py` | 模型 + 仿真 + 分析 + 绘图, 单文件 |
| `run.sh` | 运行入口 (设置 CUDA 环境变量) |
| `output/` | 仿真输出 (PNG 图 + NPZ 数据) |

## 运行

```bash
./run.sh                        # 默认: N=100, Msyn=100 全连接, T=1000 ms
./run.sh --Msyn 60              # 稀疏连接, 论文 Fig.8 部分同步
./run.sh --Msyn 30 --tag desync # 论文 Fig.9 去同步
./run.sh --Msyn 60 --iapp-std 0.05   # Iapp 异质性
./run.sh --Msyn 40 --gpu 1      # 指定 GPU 1
```

参数: `--Msyn --T --dt --iapp --iapp-std --seed --gpu --tag`, 详见
`python wb1996_genn.py --help`。

## 模型要点

- **神经元**: 单室 HH (`m=m_inf` 瞬态), `phi=5`; 无硬重置, 用 spiked 状态位
  实现"上穿 -20 mV 触发一次尖峰"。
- **突触**: GABAA 分级释放 `F(V_pre)=1/(1+exp(-V_pre/2))`,
  `ds/dt = alpha*F*(1-s) - beta*s` (alpha=2.0/ms, beta=0.1/ms)。
- **电导归一化** (论文 p3): 每突触 `w = 0.1/Msyn` mS/cm^2, 总电导恒 0.1。
- **连接**: 每个突触前神经元无放回抽取 Msyn 个突触后目标, 排除自连接
  (与 `wb1996_run_network.m` 一致: 固定出度, 入度 ~ Poisson 涨落)。
  入度涨落提供的结构异质性是 M 越小同步越差的关键;
  若误用固定入度, 各神经元总输入电导完全相同, 任意 M 下都近乎完美同步。
- **矩阵**: DENSE 稠密矩阵 (N=100 仅 10^4 权重), 宿主机侧 numpy 生成。

## GeNN 实现要点 (移植时踩过的坑)

1. `synapse_dynamics_code` 里 `addToPost` 的 inSyn **不会**被自动清零
   (连续动力学 WUM)。必须在 PSM `sim_code` 末尾手动 `inSyn = 0.0`
   (DeltaCurr 模式), 否则电导跨步累积、抑制爆炸。
2. WUM 访问突触前膜电位: `pre_neuron_var_refs` + `pre_var_refs` 绑定;
   PSM 访问突触后 V: `neuron_var_refs` + `var_refs` 绑定。
3. SPARSE + `set_sparse_connections` 有 bug: 该方法存紧凑 ind, 但生成的
   内核按 num_post 填充步长寻址, 行号 ≥ 紧凑长度/步长 后读到未初始化内存
   → cuda error 700。自定义连接片段转译器又不支持运行时长度数组。
   故 N=100 直接用 DENSE 稠密矩阵; 更大 N 需换 FixedNumberPostWithReplacement
   或修复稀疏路径。
4. `.bashrc` 中 CUDA export 行粘连, 非交互 shell 下 CUDA_PATH 未设置,
   `run.sh` 中显式 export。
5. 远程无中文字体, 图内文字一律英文。
6. 同步脉冲状 PSTH 的 FFT 全局峰值常落在 2/3 次谐波 (88/132 Hz),
   分析时必须单独报告 Gamma 带内峰值。

## 输出

- `output/wb1996_genn_<tag>.png`: 2x2 面板 (raster / 群体放电率 /
  PSTH 功率谱+Gamma 带标注 / 示例膜电位)
- `output/wb1996_genn_<tag>.npz`: spike 时间、V 轨迹、PSTH、频谱、
  参数与指标 (mean_rate, peak_freq, gamma_peak_freq, gamma_ratio, kappa)

## 实测结果 (A30, dt=0.02 ms, T=1000 ms, seed=1996)

| Msyn | 状态 | kappa(5ms) | Gamma 带内峰值 | MATLAB 对照 kappa |
|------|------|-----------|---------------|------------------|
| 100 (全连接) | 完美零相位同步 | 0.988 | 44.4 Hz | 1.000 |
| 60 | 部分同步 (Fig.8) | 0.691 | 44.4 Hz | 0.726 |
| 30 | 去同步 (Fig.9) | 0.061 | 43.3 Hz | 0.024 |

平均放电率 ~44 Hz (MATLAB 42.5 Hz), 仿真速度 ~660 ms/s 墙钟。

---

# GeNN+MPI (MAM_MPI) 迁移版 — `wb1996_mpi.py`

框架迁移验证 (PROCEDURAL effect 系列第二部分), 与 `decision-making/wang2002_mpi.py`
同范式: N=100 按连续编号切分为 num_workers 个 area, 每 worker 一进程一 GPU。

## 迁移要点

- **s 降维**: 门控变量 s_ij 只依赖突触前神经元 i (同 ODE 同初值), 精确降为
  per-neuron s_i, 留在 worker GPU 上由本地 V 驱动 (动力学零近似);
- **耦合上移**: G_j = sum_i W[i,j]*s_i 移到主进程, 连接矩阵 host 侧持有,
  同种子与单 GPU 版逐元素一致; 每 batch (默认 20 步 = 0.4 ms) 聚合推回;
- **唯一近似**: 批内 G_in 冻结 (分段常数) —— 即待验证的框架效应;
- 通信/日志协议与 wang2002_mpi.py 一致 (Queue + done/final 队列, MAM_MPI 风格 log)。

## 运行

```bash
./run_mpi.sh                    # 默认: Msyn=100, 2 workers, GPU 0+1
./run_mpi.sh --Msyn 60          # 稀疏连接
./run_mpi.sh --Msyn 60 --batch-steps 1    # 每步更新耦合 (近似精确对照)
```

参数: `--Msyn --duration --dt --iapp --iapp-std --seed --num-workers
--gpu-ids --batch-steps --tag`, 详见 `python wb1996_mpi.py --help`。

## 框架效应实测 (A30, nw=2/GPU 0+1, dt=0.02, T=1000, seed=1996, 同连接同初值)

**三档主条件 (batch=0.4 ms) vs 单 GPU 版:**

| Msyn | kappa 单GPU | kappa MPI | Gamma峰 单GPU | Gamma峰 MPI | 放电率 单GPU | 放电率 MPI |
|------|------------|-----------|--------------|------------|-------------|-----------|
| 100 | 0.988 | 0.989 | 44.4 Hz | 43.3 Hz | ~44 Hz | 44.4 Hz |
| 60  | 0.691 | 0.701 | 44.4 Hz | 43.3 Hz | ~44 Hz | 44.3 Hz |
| 30  | 0.061 | 0.074 | 43.3 Hz | 43.3 Hz | ~44 Hz | 41.8 Hz |

**batch 敏感性 (Msyn=60, 部分同步最敏感条件):**

| batch_steps (耦合间隔) | kappa | Gamma 带内峰 | 放电率 |
|----------------------|-------|-------------|--------|
| 1 (0.02 ms, 逐步)    | 0.691 | 44.4 Hz | 44.3 Hz |
| 20 (0.4 ms, 默认)    | 0.701 | 43.3 Hz | 44.3 Hz |
| 100 (2 ms)           | 0.716 | 43.3 Hz | 43.3 Hz |

结论:
1. b=1 时 MPI 版与单 GPU 版**指标完全一致** (kappa=0.691, 44.4 Hz),
   证明迁移实现 (s 降维 + host 耦合) 数值上等价;
2. 批内冻结效应极小: 耦合间隔跨两个数量级 (0.02→2 ms), kappa 仅漂移
   0.691→0.716, Gamma 峰最多偏 1 个 FFT bin (1.1 Hz)。tau_GABA=10 ms
   远大于批间隔, 慢门控变量对耦合延迟天然鲁棒;
3. 定性状态全部保持: 完美同步 / 部分同步 (Fig.8) / 去同步 (Fig.9) 三态不变。

性能: 1000 ms 仿真墙钟 ~90 s (11 ms/s), 单 GPU 版 ~1.5 s (660 ms/s);
小模型下 batch 同步开销主导 (与 wang2002_mpi 结论一致)。

输出: `output/wb1996_mpi_<tag>.{png,npz}` (同单 GPU 版字段 + num_workers/
batch_steps/slices), `log/log_wb1996_mpi_<tag>/` (worker/master 日志 + s_final)。
