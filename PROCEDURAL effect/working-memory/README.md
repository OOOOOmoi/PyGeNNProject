# Wang (1999) 工作记忆持续放电模型 — 结构化总结与 PyGeNN 复现

## 0. 指代澄清

"Wang 1999" 存在歧义，X-J Wang 当年至少有两篇相关论文：

| 候选 | 出处 | 主题 |
|---|---|---|
| **Wang X-J (1999) Synaptic Basis of Cortical Persistent Activity: the Importance of NMDA Receptors to Working Memory** | J. Neurosci. 19(21):9587-9603 | PFC 持续放电、NMDA 慢回响、工作记忆 |
| Wang X-J (1999) Fast burst firing and short-term synaptic plasticity: a model of neocortical chattering neurons | Neuroscience 89(2):347-362 | 新皮层 chattering 细胞、快放电 |

**采用假设**：取前者（J. Neurosci.）。理由：(a) 它在本项目 WM 建模推荐清单内（#3）；(b) 它是 Wang 2002（决策，已复现）与 Compte 2000（bump WM）的直接前身；(c) 其"慢突触维持持续态"主题与本项目"耦合间隔 vs 突触 τ"框架效应问题直接相关。

## 1. 研究背景

- 现象：猴 PFC 神经元在延迟期表现出刺激选择性的持续放电（Funahashi et al. 1989 等），是工作记忆的神经标志。
- 既往模型（Amit 1995 等）只强调循环突触的"高效力"，未考察**突触时间动力学**的作用；且持续态放电率往往远超生理范围。
- 生理事实：延迟期放电率仅 10–50 Hz；PFC 富含 NMDAR；NMDAR 拮抗剂损害工作记忆。

## 2. 核心问题

> 循环兴奋网络的持续态要同时满足 (a) 双稳鲁棒（噪声/干扰下可开关）、(b) 放电率落在 10–50 Hz 生理范围，需要什么样的突触动力学？快 AMPA 与慢 NMDA 谁更合适，为什么？

## 3. 模型细节

### 3.1 假设

- 网络视为**存储单个记忆项**的细胞集群：内部兴奋连接均匀强（假定已由 Hebb 学习形成，**本文不模拟学习**），集群间互作与 memory field 形成留待后文。
- 单房室 LIF（无 Na/K 动作电位动力学）；中间神经元为快放电 GABA 能细胞，无适应、无 I-I 互连。
- 连接以全连接为主；稀疏随机连接在 Msyn ≥ 100 时与全连接等价（关键在每细胞绝对连接数而非概率）。

### 3.2 结构与方程

**锥体细胞（E）**：`Cm dV/dt = -IL - IAHP - Isyn,ee - Isyn,ie + Iapp`
- IL = gL(V−VL)；IAHP = gAHP·[Ca]·(V−VK)；[Ca] 每次放电 +αCa，τCa 指数衰减
- 阈值 Vth 发放，重置 Vreset，不应期 τref

**突触门控（AMPA/NMDA，双一阶级联）**：
- dx/dt = −x/τx + αx Σδ(t−tj)；ds/dt = −s/τs + φ·x（φ 为速度缩放，保稳态）
- AMPA：τx=0.05 ms，τs=2 ms，VE=0；生理频率下不饱和（s≈νR）
- NMDA：τx=2 ms，τs=80 ms，镁阻断 /(1+[Mg]exp(−0.062V)/3.57)，[Mg]=1 mM；~50 Hz 以上饱和
- GABAA（分流抑制，VI=VL=−70 mV）：ds/dt = −s/τI + αI(1−s)Σδ，αI=0.9，τI=10 ms

**负反馈**：
- AHP（减性）：IAHP 如上，gAHP 0–0.01 μS
- 短时程压抑 STD（除性）：dD/dt = (1−D)/τD − 每脉冲 D←(1−pυ)D；τD=500 ms，pυ=0–0.35；稳态 sE = νR/(1+pυτD·R)

**背景噪声**：Poisson AMPA 样电流脉冲（E：iλ=0.06 nA @ 2500 Hz；I：0.04 nA @ 2000 Hz），均值 μ=iλ·λ·τλ=0.3 nA，τλ=2 ms。

### 3.3 参数表

| 参数 | E | I |
|---|---|---|
| Cm (nF) | 0.5 | 0.2 |
| gL (μS) | 0.025（Fig.2 中高斯分布：σ=0.003） | 0.02 |
| τm (ms) | 20 | 10 |
| VL (mV) | −70 | −65 |
| Vth / Vreset (mV) | −52 / −59 | −52 / −60 |
| τref (ms) | 2 | 1 |
| VK / αCa / τCa | −85 mV / 0.2 μM / 80 ms | — |

规模：Ne=1000，Ni=200（部分验证 Ne=5000，Ni/Ne=20%）。积分 dt=0.02–0.05 ms（原文 RK2+脉冲插值）。

## 4. 主要结果

| 结论 | 定量指标 | 对比 |
|---|---|---|
| NMDA 持续态在生理范围 | ~40 Hz（Fig.2）；稀疏网络分布 20–60 Hz | PFC 延迟期 10–50 Hz ✓ |
| 仅 AMPA 的失败 | 双稳范围 0.1–0.3 nA 时放电率 **>100–200 Hz**（Fig.5B） | 生理上限 50 Hz ✗ |
| 仅 NMDA | 双稳范围随 gNMDA 线性增宽，最低放电率**始终 <40 Hz**（Fig.5D） | ✓ |
| 减性 vs 除性负反馈 | AHP/分流抑制压率的同时**消除双稳**（gAHP≥0.005 双稳消失）；STD pυ=0.35 把 ~200→40 Hz 且**保留双稳** | STD 胜出 |
| 稳定性临界（核心） | 抑制反馈下 τE 临界 ≈ **18 ms**（17 崩溃/18 临界/80 稳定，Fig.8）；含 STD 时 R=35 Hz 需 τE ≥ ~50 ms | AMPA τ=2 ms 远不够 |
| 双稳是网络现象 | 单细胞胞内超极化脉冲无法关闭持续活动（扰动后自动恢复，Fig.2B） | 可检验预测 |
| 稀疏性 | Msyn ≥ 100 时稀疏≈全连接 | 与 Ne 无关 |

**局限**：
1. 只存单个记忆项，无选择性结构（memory field 留给后续——即 Compte 2000）；
2. 电导为群体归一化有效值，非逐突触标定；
3. LIF 无房室形态，树突效应仅以 Abbott (1991) 衰减因子修正；
4. 双稳分析部分依赖平均场近似（异步态设 [Mg]=0）；
5. 无学习过程——连接结构预设（Hebbian 仅为辩护性引用）。

## 5. PyGeNN 复现说明

- `wang1999_pygenn.py`：单文件实现（模型+刺激协议+分析+绘图），`--cond` 选择实验条件：
  - `fig2`：纯 E（Ne=1000），AMPA+NMDA，点火脉冲→持续态~40 Hz→超极化关闭测试
  - `fig4`：E-I（1000/200），AMPA+NMDA+GABA，部分同步 ~8 Hz 群体振荡
  - `fig5_ampa` / `fig5_nmda`：仅 AMPA（g=1.05）vs 仅 NMDA（g=0.006）放电率对比
  - `fig8_tau80/tau18/tau17`：E-I 反馈抑制 + τE 扫描（稳态不变的幅度补偿）
- 实现要点：突触用 WB1996 已验证的 WUM（synapse_dynamics_code 积分 + addToPost）+ PSM（V 依赖电流，NMDA 含镁阻断）模式；spike 触发跳变用 pre_spike_syn_code；AHP 用 Ca 变量；背景噪声用 gennrand_uniform Poisson；连接 DENSE（Ne=1000 时 EE 为 10^6 突触，可承受）。
- 运行：`./run.sh --cond fig2`（其余见 README 末尾示例）。
- 验证指标：持续态放电率、点火/关闭成功率、群体率振荡频率（fig4）、失稳判据（fig8）。

## 6. 与 PROCEDURAL effect 主线的衔接

- 本文是全连接"单记忆项"基线；**Msyn 扫描（连接度）与连接生成规则（全连接/固定出度稀疏/学习生成）正是"过程性连接对 WM 的影响"的直接旋钮**，论文已给出 Msyn≥100 的对照结论可供复现检验。
- τE 扫描（Fig.8）与决策/振荡两侧的"耦合间隔 vs 突触 τ"框架效应分析互补：前者是生物物理需求，后者是分布式框架代价，两者共用同一稳定性不等式直觉。
