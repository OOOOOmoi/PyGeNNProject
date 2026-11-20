# V1 单脑区抑制微环路调参 — 改动与结论总结

> 更新时间：2026-11-11
> 范围：MAM_MPI 32 区猕猴视觉皮层 SNN（Schmidt 2018）中 V1 单脑区的抑制性中间神经元（PV/SST/VIP）微环路调参
> 目标：定位并修复 Allen 小鼠数据驱动的皮层微环路中，抑制性群体（尤其 VIP/SST）放电失衡的问题

---

## 一、核心代码改动

### 1. 突触权重体系对齐原版 Schmidt（`MAM_MPI/getStruct.py`）

`getWeightMap_full_type` 加入生理权重因子，替换原来的简化写法：

```python
PSP_e   = connection_params['PSP_e']    # 兴奋性皮层内突触 PSP (mV)
PSP_ext = connection_params['PSP_ext']  # 外部输入突触权重 (mV)
g       = connection_params['g']        # 抑制相对兴奋强度 (负值, 默认 -16)

# 兴奋 (srcPop[0]=='E'):  PSC_over_PSP * PSP_e
# 抑制 (H/P/S/V):          PSC_over_PSP * g * PSP_e
# 外部输入:                PSC_over_PSP * PSP_ext
```

同时**删除了原代码中硬编码的 S 层自连接放大因子**（S23×10、S4×7、S5×12），使权重体系回归到由 `g=-16` 统一决定的干净形式。

### 2. 外部输入按群体类型缩放（`MAM_MPI/CustomModel_MPI.py`）

新增三个命令行参数，用于细粒度调节外部 Poisson 输入：

| 参数 | 作用 |
|---|---|
| `--ext-scale` | 全局外部输入速率缩放 |
| `--vip-ext-scale` | 仅 VIP（V 型，前缀 'V'）群体的外部输入缩放 |
| `--sst-ext-scale` | 仅 SST（S 型，前缀 'S'）群体的外部输入缩放 |

外部输入速率计算：

```python
type_scale = 1.0
if pop.startswith('V'):  type_scale = vip_ext_scale
elif pop.startswith('S'): type_scale = sst_ext_scale
eff_scale = ext_scale * type_scale
rate = SN[area][pop]["external"]["external"] / NN[area][pop] * eff_scale
```

### 3. 去掉外部输入的 `/3000` 缩放

原代码 `rate = SN/NN/3000*ext_scale` 中 `/3000` 掩盖了爆发放电，已去除。

### 4. 新增 `--data-json` 参数

支持显式指定 Data_Model json 路径（用于加载 balanced 连接数据），model_name 加 `_balancedjson` 标识。

---

## 二、数据侧改动：I→I 连接平衡化

- 脚本：`不需要文件/model-lgq/mam-allen/multiarea_model/data_multiarea/balance_inhibitory.py`（本地）
- 生成：`model_info_schmidt_motif_diff_s/default_Data_Model__balanced_1.0mm2.json`
- 原则：**只放大不缩小**抑制性连接概率，对齐 Potjans E/I 入度比 3.6~5.1，0 概率格子补 0.05，保留原始概率以便切回。

---

## 三、关键实验发现

### 发现 1：各群体外部输入速率严重不均（VIP 偏高）

每神经元外部输入速率 `ext_syn / N`（单位 Hz）：

| 群体类型 | 速率 | 备注 |
|---|---|---|
| E4/E23 | 4072.6 | 兴奋 |
| E5 | 2443.6 | 兴奋 |
| H1/P 系列 | 2036.3 | — |
| **V4/V5/V6** | **6108.9** | **VIP，最高** |
| S 系列 | 610.9 | SST，最低 |

**VIP 外部驱动是 E 层的 1.5~3 倍、SST 的 10 倍**，是 V 层爆发的直接原因。

### 发现 2：VIP 外部刺激存在陡峭相变点（vipext ≈ 0.31）

细粒度扫描（vipext = 0.26~0.55，步长 0.025）：

- **V4 在 vipext 0.30→0.325 之间瞬间跳变 18 倍**（1.52 → 28.27 Hz）
- **S4 同步反向暴跌 5 倍**（63.29 → 12.37 Hz）
- V4 与 S4 呈完美镜像"跷跷板"，无平滑过渡 → 典型的 **E-I 双稳态 / 迟滞（hysteresis）**

### 发现 3：VIP↔SST 竞争性互抑（winner-take-all）

二维联合扫描（vipext × sstext）揭示：VIP 和 SST 之间存在**双向抑制**（不只 VIP→SST，还有 SST→VIP）：

- 压 VIP → SST 去抑制释放 → **S4 爆发**（60~73 Hz）
- 压 SST → VIP 去抑制释放 → **V4 高位**（30~48 Hz）
- 两个抑制性群体**无法同时处于中等活动水平**，总有一个被推高、一个被压低

### 结论

这个网络的核心问题是 **VIP 与 SST 之间的互抑太强、太对称**，形成 winner-take-all 竞争。单边调外部输入只在两个"赢家"间切换，无法实现平衡共存。

**可能的修复方向**：
1. 同时降低 VIP + SST 外部输入（双降），让二者回到网络内部连接决定的平衡态
2. 调整 VIP↔SST 之间的突触权重（互抑强度），破坏对称竞争

---

## 四、并行扫描基础设施

- 单区 V1 仿真：213481 神经元、4.08 亿突触，1 个 worker 进程
- 编译目录 `worker0_on_device{gpu}` 固定 → 同卡不能并发多参数组合
- 分批并行：每批 N 个组合分配到不同 GPU，`wait` 后下一批
- 扫描脚本（`MAM_MPI/` 下）：
  - `runner_v1_ext_scan.sh` — ext-scale 扫描
  - `runner_v1_inh_scan.sh` — inh-scale 扫描
  - `runner_v1_vipext_scan.sh` / `runner_v1_vipext_fine.sh` — vip-ext-scale 扫描
  - `runner_v1_2d_scan.sh` — vipext × sstext 二维扫描
- 分析脚本：`analyze_*.py`（群体放电率统计）、`plot_raster_scan.py`（raster plot 生成，输出 `output/raster_scan/`）

### 命名约定注意

- `model_name` 由 `getModelName` 用 float 直接格式化，`0.010` → `ext0.01`、`0.30` → `vipext0.3`
- 参数值为默认值（如 `ext_scale=1.0`、`sst_ext_scale=1.0`）时不加后缀
- 分析脚本解析目录名时需注意去尾零

---

## 五、相变来源定位实验（2026-10-28 ~ 2026-11-11）

> 目标：回答"vipext 相变点（发现 2）到底由什么机制驱动"。此前假设是 VIP↔SST 对称互抑构成的 winner-take-all 双稳态，后续实验逐步证伪并改写结论。

### 实验 A：gL 放大（VIP f-I 增益）→ 平移而非软化

- 新增 `--vip-gl-scale` 参数，仅缩放 VIP（V 型）群体的漏电导 gL，降低膜电阻与 f-I 增益。
- 结果：gL×2 只是**平移**相变边界，不软化。0.01 步长细扫精确定量：gL=2.0 使 V4/S4 相变边界整体下移 **-0.0525±0.0144**（vipext 单位），V4/S4 完全同步。
- **结论**：单神经元 f-I 增益不是相变来源（若是"放大器/开关"，调增益应软化斜率）。相变来自网络层面。

### 实验 B：第四层 SST↔VIP 互抑权重二维联合扫描（证伪对称双稳态）

- 新增 `--sst2vip-scale`（S4→V4）与 `--vip2sst-scale`（V4→S4），仅缩放第四层互抑权重，二维扫描 21×21=441 组合（0~1 步长 0.05）。
- 四个对照点结果：

| 群体 | 全关断(0,0) | 只关S2V(0,1) | 只关V2S(1,0) | 基线(1,1) |
|---|---|---|---|---|
| S4 (SST) | **12.01** | 0.24 | **12.44** | 0.29 Hz |
| V4 (VIP) | 97.01 | 93.73 | 79.91 | 93.38 Hz |
| E4 | 5.18 | 4.38 | 6.97 | 4.43 Hz |
| P4 | 14.26 | 22.12 | 14.50 | 22.12 Hz |

- **三个关键发现**：
  1. 只有 S4 有相变，V4/E4/P4 几乎不动（V4 全程 80~97 Hz）。
  2. S4 的相变**完全由 VIP→SST 单向通路决定，且是连续渐变不是陡跳**（12→9.3→6.9→4.9→2.8→0.9→0.24 Hz 平滑下降）。
  3. SST→VIP 通路在当前网络里几乎没有功能作用（调 s2v 从 0→1，S4 不变、V4 只微降 13%）。
- **结论（推翻旧假设）**：不是对称 winner-take-all 双稳态，而是 **VIP→SST 单向单调抑制**。之前 vipext 相变的"陡峭"来自 VIP 的兴奋输入侧（外部 + E→VIP），不是 SST↔VIP 之间的对称反馈。

### 实验 C：全局外部输入 ext-scale 精细扫描（0~0.1 步长 0.001）

- 纯扫 `--ext-scale`（全局外部输入乘子，所有群体同乘），其它参数默认 1.0，101 组合。
- 五种类型分化（ext=0.1 时放电率）：**V(VIP) ~260 Hz > P(PV) ~60-158 > H ~48 > E ~13-50 > S(SST) ~0.4-8**。
- **SST 是唯一"先升后降"的类型**：S4 在 ext≈0.005 处峰值 2.6 Hz 后被压到 0.43 Hz；S23/S5 在 ext=0 时反而最高（9~10 Hz），输入一进来就暴跌。
- **衔接**：VIP 是外部输入的高增益放大器 → 经 VIP→SST 单向压制 → SST 随输入单调/非单调下降。进一步确认相变源头在 VIP 兴奋输入侧。

### 修正后的核心结论（取代旧"发现 3"）

网络的关键问题**不是** VIP↔SST 互抑太强太对称的 winner-take-all 竞争，而是：

1. **VIP 外部驱动过高**（6108.9 Hz，是 E 层 1.5~3 倍、SST 的 10 倍）+ VIP 本身高 f-I 增益 → VIP 易爆发。
2. **VIP→SST 单向强抑制** → VIP 一旦被推高，SST 就被单调压制，二者无法共存。
3. 相变的"陡峭跳变"来自 VIP 兴奋输入侧的放大（外部 + E→VIP 通路），而非 SST↔VIP 的对称反馈双稳态。

**下一步方向**（未做）：
- 扫 E→VIP 兴奋权重，看是否与 ext-scale 一样能复现 V4 陡升 + S4 跌落。
- 检查 VIP 高放电率(260 Hz)是否生理合理，是否需引入 VIP 的强自抑制或其它去放大机制。

---

## 六、脚本目录整理（2026-11-11）

- 扫描/分析脚本已从 `MAM_MPI/` 根目录归纳到 `MAM_MPI/scans/` 子目录：
  - `runner_v1_*.sh`（19 个，含 runner_verify_*.sh、test_compile_reuse.sh）
  - `analyze_*.py`（18 个）
  - `plot_*.py`（8 个）
- 根目录仅保留核心程序与配置：`CustomModel_MPI.py`、`config.py`、`getStruct.py`、`connectom.py`、`runner.sh`、`runner_multi.sh` 等。
- 移动后路径修复：
  - runner 脚本 `cd "$(dirname "$0")"` → `cd "$(dirname "$0")/.."`（回到 MAM_MPI 根目录调用 CustomModel_MPI.py）。
  - `analyze_connect.py`、`analyze_rate.py` 的 `../model_info_...` → `../../model_info_...`。
- 其余 analyze/plot 脚本用绝对路径 `/home/yangjinhao/PyGeNNProject/...`，移动后无需改动。

---

## 七、balance 数据下的 g 扫描：相变是否软化（2026-11-19）

### 实验配置

| 项 | 设置 |
|---|---|
| 数据 | `default_Data_Model__balanced_1.0mm2.json`（I→I 放大版；V1 外部输入对 17 群体均匀 = 2036.8 Hz） |
| ext-scale | 0.02（与第五、六节的所有相变扫描一致，保证可比） |
| 扫描 | vip-ext × sst-ext ∈ [0.20, 0.50]，步长 0.02（16×16 = 256/组） |
| g | -16（原始）、-8、-4，共 768 组合 |
| 时长 | 500 ms，V1 单区（213,481 神经元 / 4.083 亿突触） |
| 并行 | 10 GPU × 2 slot = 20 lane；`--compile-slot` 使同卡两进程各用独立 GenCODE 目录 |
| 耗时 | 14:20 启动 → 15:04 结束（45 min），768/768 成功，0 失败 |
| 补充 | sst-ext=0.35 固定，vip 0.50→1.60 步长 0.05，3 个 g，共 69 组合 |

> 预检发现：ext-scale=1.0 时网络整体饱和（E4 131 Hz、P4 375 Hz、E6 254 Hz），不存在相变，故沿用 ext=0.02。

### 结果 1：同网格（0.02 步长）相邻 vip 步的最大跳变倍数

| sst | 群体 | 3396（g=-16） | balance g=-16 | balance g=-8 | balance g=-4 |
|---|---|---|---|---|---|
| 0.30 | V4 | **36.5×** | 1.39× | 1.28× | 1.27× |
| 0.30 | S4 | **15.7×** | 1.13× | 1.09× | 1.02× |
| 0.34 | V4 | **21.2×** | 1.34× | 1.21× | 1.22× |
| 0.34 | S4 | **13.4×** | 1.18× | 1.10× | 1.02× |

### 结果 2：[0.2,0.5] 网格平均工作点（Hz）

| g | V4 | S4 | E4 | P4 | 17 群体加权均值 |
|---|---|---|---|---|---|
| -16 | 0.38 | 1.07 | 5.14 | 21.67 | 8.51 |
| -8 | 2.15 | 9.12 | 12.57 | 36.81 | 16.20 |
| -4 | 4.28 | 86.94 | 30.12 | 38.59 | 27.30 |

### 结果 3：补充线扫描（sst=0.35）定位相变

- g=-16：vip 0.35→1.60，V4 0.31→11.3 Hz、S4 0.99→0.10 Hz，全程平滑，无 >3× 跳变。
- g=-8：V4 1.87→29.2 Hz、S4 9.30→0.38 Hz，同样平滑。
- g=-4：vip 0.80→0.85 处 **V4 30.6→105.8 Hz（3.5×）、S4 64.5→14.1 Hz（0.22×）**，之后 V4 锁在 106 Hz 平台。

### 结论

1. **balance 数据本身已让相变消失**：同网格跳变从 36.5×/15.7× 降到 1.4×/1.1×。原因是外部输入不再按类型放大（VIP 6109→2036 Hz），VIP 退出饱和，SST 不再被单向压死。**（成因细分见第九节：主因是 external 的类型结构而非 I→I；但也不能简化为"VIP 驱动降低"，单对齐 VIP/VIP+SST 均不复现跳变。）**
2. **降低 |g| 不软化相变，而是整体抬高工作点**：S4 1.07→9.12→86.9 Hz，E4 5.1→12.6→30.1 Hz。g=-4 时 S4≈87 Hz 已明显超生理。
3. **g=-4 在 vip≈0.83 重新出现陡跳**。机理：g=-16 时 SST 本身已接近静默（~1 Hz），VIP→SST 通路没有"可压制的余量"，正反馈环处于开路；g=-4 时 SST 高活动（65~90 Hz），VIP 一旦升高即可把 SST 压下 → 环路闭合 → 鞍结跳变。**相变是否存在取决于 SST 是否可被招募，而非 g 的大小。**
4. **生理合理性**：g=-16 最接近（E4 5.1、P4 21.7、S4 1.1、V4 0.4 Hz；加权均值 8.5 Hz，参考实验 mean 4.72）。g 再降低都会让网络偏离生理。
5. 因此"降 g 软化相变"的假设不成立；真正的杠杆是外部输入的类型结构（第七节结果与第一节的 ext 表结论一致）。

### 产物路径（服务器）

- 扫描脚本：`MAM_MPI/scans/runner_v1_2d_g_scan.sh`、`runner_v1_vip_line_g.sh`
- 分析脚本：`analyze_2d_g_scan.py`、`compare_3396_vs_balance.py`、`analyze_vip_line.py`、`summarize_g2d.py`
- 结果：`MAM_MPI/output/g2d_scan/`（`rates_g*.npz`、`summary.json`、`heatmap_g*.png`、`profiles.png`、`sharpness.png`、`compare_3396_vs_balance.png`、`vip_line_g.png`）
- 日志：`MAM_MPI/log/v1g2d_1119_1420_{tasks.txt,progress.log}`、`log/run_v1g2d_*.out`；补充扫描 `log/v1vline_1119_1506_*`
- spike：`MAM_MPI/output/spike/spike_0.5s_AreaNum1_ext0.02_vipext*_sstext*_balancedjson[_g-8|_g-4]_GPU1`（843 个目录，约 25 GB）

---

## 八、三版本 V1 数据对比：3396 / 1mm2 / balance（2026-11-20）

脚本：`MAM_MPI/scans/compare_versions_synapses.py`（输出 `MAM_MPI/output/version_compare/`）

### 对齐检查

17 个群体逐一相同，总数均为 **213,481**；`population_list` 完全一致 → 可按神经元对齐，`突触数 / 目标神经元数` 可直接跨版本比较。

### 突触总量

| 版本 | E→E | E→I | I→E | I→I | 区内合计 | 外部 | 区内/神经元 | 外部/神经元 |
|---|---|---|---|---|---|---|---|---|
| 3396 | 2.2808e8 | 6.8144e7 | 9.2674e7 | 1.9553e7 | 4.0845e8 | **7.0160e8** | 1913.3 | **3286.5** |
| 1mm2 | 2.2808e8 | 6.8144e7 | 9.2674e7 | 1.9553e7 | 4.0845e8 | 4.3471e8 | 1913.3 | 2036.3 |
| balance | 2.2521e8 | 6.7287e7 | 9.1508e7 | **2.4341e7** | 4.0835e8 | 4.3482e8 | 1912.8 | 2036.8 |

- **1mm2 vs 3396：区内 289 个连接逐一相同（0 个差异），唯一区别是外部输入**（总量 −38.0%）。3396 的差异全部来自分类型倍率表（VIP ×3、SST ×0.3 等）。
- **balance vs 1mm2：外部输入几乎相同（2036.8 vs 2036.3，+0.02%），区内把 I→I 提高 24.5%（+4.79e6），E→E/E→I/I→E 各降 1.3%**，区内总量只降 0.025% → 本质是"从兴奋类连接挪到抑制→抑制"。
- I→I 占比：3396/1mm2 4.79% → balance 5.96%。

### 逐神经元变化最大的连接（balance − 3396）

| 连接 | 变化 | 相对 |
|---|---|---|
| V4 ← P4 | 101.1 → 190.3 (+89.1) | +88% |
| S4 ← S6 | 0 → 84.0 | 新增 |
| S4 ← P6 | 0 → 83.4 | 新增 |
| V4 ← S4 | 226.3 → 305.5 (+79.2) | +35% |
| P23 ← P23 | 143.8 → 219.9 (+76.1) | +53% |
| S4 ← V4 | 87.0 → 149.2 (+62.2) | +71% |
| S4 ← V23 | 25.7 → 87.8 (+62.1) | +242% |
| S4 ← S4 | 21.1 → 73.3 (+52.1) | +247% |

减少侧全部是 E→X 的均匀 −1.3%（如 S4←E4 2986→2948.5、P23←E23 2470→2439），属于整体再归一化，不是定向削弱。

### 结论

1. 三版本神经元完全相同，突触差异可完全归因：**3396→1mm2 只改外部输入；1mm2→balance 只改区内 I→I（外加 1.3% 全局再归一化）**。
2. 3396 的"VIP 外部驱动 6109 Hz"与 balance 的"VIP 2036 Hz"是同一批数据的两种外部输入方案；balance 的 I→I 增强（尤其 V4←P4 +88%、S4←S6/P6 从零新增）是它抑制 SST/VIP 回路、消除相变的另一只手。
3. 若要做单因素归因，建议：1mm2（仅均匀外部）与 balance（均匀外部 + I→I 增强）构成一组干净对照；3396 与 1mm2 构成另一组（仅外部）。

### 产物

- `output/version_compare/heatmap_indegree_3versions.png`（三版本 17×17 每神经元入度）
- `output/version_compare/heatmap_indegree_diff.png`（balance−3396、balance−1mm2、1mm2−3396）
- `output/version_compare/per_neuron_budget.png`（E / I / 外部 堆叠）
- `output/version_compare/top_changed_connections.png`
- `output/version_compare/per_neuron_indegree.csv`、`per_population_totals.csv`

---

## 九、相变成因再评估：是 external 还是 balance 的 I→I？（2026-11-20）

### 动机

第七节的结论把相变消失归因于"外部输入不再按类型放大"，但 3396→balance 同时改了两件事（external 类型表、I→I +24.5%），当时没有单独验证。用 1mm2（均匀 external、**无** I→I 增强）作为单因素对照。

### 三版本对照（g=-16, ext=0.02, sst-ext=0.34, 0.05 网格上的最大相邻跳变）

| 版本 | vip 覆盖 | V4 | S4 | 备注 |
|---|---|---|---|---|
| 3396 | 0.20–0.50 | **30.5×** | **15.2×** | 跳变在 vip≈0.255 |
| 1mm2 | 0.20–0.80 | 1.5× | 1.0× | 光滑 |
| balance | 0.20–0.50 | 1.5× | 1.2× | 光滑 |

**1mm2 没有 I→I 增强，相变同样消失** → I→I 不是必要条件，主因在 external。第一节的归因方向正确。

### 但"external 减少"不足以解释

- 绝对 VIP 驱动对齐：3396 跳变点 vip=0.255 × 6109 ≈ **1558 Hz**；1mm2 到 vip=0.765 才达到同一驱动。此时 1mm2 的 V4 ≈ 7 Hz、仍光滑；3396 已跳到 28 Hz。
- 再把 SST 驱动也对齐（1mm2, vip=0.765, sst-ext=0.10 → SST 驱动 ≈ 204 Hz，接近 3396 的 208 Hz）：V4 13.0→17.9 Hz（vip 0.70→0.85），**仍无跳变**。
- 因此既不是"总量减少"，也不是"VIP 绝对值"或"VIP:SST 比例"单独决定。剩余差异在其它群体的外部驱动（E23/E4 4073→2036、S23 1018→2036 等）。

### 3396 的跳变是双稳而非单调分岔

sst=0.34、vip 0.26/0.27/0.28 三点的 V4 = 28.4 / 1.09 / 30.7 Hz，S4 = 4.9 / 66.3 / 4.5 Hz —— 同一参数序列在高低两态间交替，是**双稳态/迟滞**的直接证据，不是单一阈值穿越。

### 修正后的表述

1. 相变消失的主因是 **external 的类型结构**（3396 的 VIP 独大 + SST 极低），不是 balance 的 I→I 增强；I→I 只是冗余的稳定器。
2. 不能简化为"external 总量减少"或"VIP 驱动降低"：对齐 VIP（甚至 VIP+SST）的绝对驱动并不复现跳变。
3. 观测量上更准确的描述：3396 被 external 配比推到"SST 高态（~67 Hz）/ VIP 静默"的双稳区，VIP 一旦跨阈即整体翻转；1mm2/balance 的 SST 工作点只有 ~13 Hz，没有可翻转的高态。

### 待验证

- 增加 `--e-ext-scale`（仅 E23/E4 外部输入），在 1mm2 + sst=0.10 + vip=0.765 上测试 E 驱动是否是缺失变量。
- 对 3396 做 vip 上扫/下扫，确认迟滞环宽度。

### 产物

- 脚本：`MAM_MPI/scans/runner_v1_1mm2_check.sh`、`analyze_1mm2_control.py`
- 图：`output/g2d_scan/compare_1mm2_control.png`
- 数据：`output/spike/spike_0.5s_AreaNum1_surface1_ext0.02_*`（`--surface 1` 加载 1mm2，34 组中 26 组完成，8 组高 vip 因 worker 死锁未跑完）
