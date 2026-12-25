# Batch-2 全赛道批处理调研与 0-GPU 预检裁决：`20261226_0450_batch2_wm_solver_rl`

- **提交时间**：`2026-12-26 04:50`
- **目标会议**：`ICML 2027`（常规实证研究主会轨）
- **覆盖赛道**：`非-JEPA 轻量 WM × 跨学科理论迁移`、`Solver × DiffPhys × MPC`、`大规模并行 RL × 实证诊断修复`
- **严守边界**：已避开全仓全部 16 条现役活题（含昨日已移交立项的 `NV501-14 PhysCompile-JWM` 与 `NV502-08 SplitGrad-BMPC`）、全部 195 条历史墓碑、全部硬禁区，严格跳过所有 `arXiv:2612.*` 同期工作。

---

## 一、Batch-2 Top-5 0-GPU 立项前源码核查与 6 维数学红队总裁决

> 全部 5 项均经过官方 5.7 万篇 `P-Accept` 查重复核 + GitHub 一手开源源码逐行核验 + 独立 0-GPU Python 数值/BPTT/闭环仿真红队验算。**5 进 1 严选过关，0 GPUh 斩杀 4 道纸面优雅但实藏致命数学/源码漏洞的伪强题。**

| 批次序号 | 候选简称（修订定名） | 查重评级 & `peer_mean_sim` | 最终裁决 | 0-GPU 源码与数学红队核心实证发现 | 处置动作 |
|---|---|---|---|---|---|
| **#1（过关首选）** | **`PG-InfoCatWM`**<br>（原 `Synoptic-CatWM` · 可预测性门控互信息 + 归一化总相关离散潜世界模型） | `YELLOW`<br>修正关键词 ICML Top-10 `0.1980`（与 `NV505-06/NV504-10` 完全正交） | **`REVISE → 自动投递立项`** | 一手源码确证 `NM512/r2dreamer`（`rssm.py#L223-235`）与 `danijar/dreamerv3`（`rssm.py#L121-125,L161-164`）均先沿 `stoch=32` 槽求和再全局 `clip(min=1.0)`，死槽与确定性黄金槽同拿精确 `KL=0.00000`。0-GPU 三场景循环 RSSM 实测抓出原版“Uniform-Soup Zero-MI Trap”并验证修复版在低维物理受强干扰淹没场景（`S2`）中把物理探针从 **`82.2% (Vanilla)` / `87.9% (LFQ-MI)` 暴拉至 `97.3%–97.4%`**、10 步开环 MSE 骤降 **`35%–42%`**。 | **已通过 `ar_mail` 自动投递 `im-jepawm`（对口 `NV505`）**，先跑 `0.7 GPUh` 单臂现象确诊门 + `2.2 GPUh` `Atari-100k` 4 臂对决 |
| **#2** | `LevArea-SSM-WM` | `YELLOW-HIGH`（Top-10 `0.2171`；套壳 `EWS` 撞 `LogSig-SSM`） | **`STOP`（0-GPU 止损）** | 原双时钟改良陈氏合并不满足结合律（并扫 vs 串行误差 **`87.25%`**）；修正为 `EWS` 公式后退回原文且锁死 $\alpha^{2L}$ 双倍遗忘诅咒（$L=128$ 仅剩 `0.57%`）；真实选择性 `Mamba-2`（`99.2%`）与 `Gated DeltaNet`（`100.0%`）端到端碾压 `LevArea`（`82.8%`）；且在真实短切片 $L=64/128$ 下并扫显存反超 `STORM` Attention `1.8×–12.9×`。 | 淘汰归档，防后续重踩 |
| **#3** | `ReSweep-DiffMPC` | `YELLOW-HIGH`（Top-10 `0.1848`；逼近 `SmoothedTurboMPC`/`TQPNet`/墓碑 `NV4-11`） | **`STOP`（0-GPU 止损）** | 200 次对抗热启实测标准 `Exact_Unroll` 因 ADMM 对偶互补路径死梯度为 **`0/200`**（`cos=1.0000`），原平滑切算子存在严格内部点萎缩 Bug 致 **`0/200`** 胜出且步长梯度 `44%–49%` 反号；自由共训 250 epoch 触发 `cos(q,-Hz0)=+0.929` 架空求解器捷径坍缩；一手核查 `turbompc` 用 `log_barrier_kappa=0.0001` 且强制 FP64 不支持展开逆扫 VJP。 | 淘汰归档，防后续重踩 |
| **#4** | `AdvDebias-MPPI` | `YELLOW`（ICML Top-10 `0.1341 < 0.15`） | **`STOP`（0-GPU 止损）** | $N=10^5$ 极限实证致命“条件边缘化测度篡改谬误”：Softmax 内减 $V(s_t)$ 将到达状态测度从 $q^\star(s_t)$ 篡改回盲采先验 $p(s_t)$，给 Oracle 精确自由能也令计划代价暴涨 **`146×–543×`**；$t=0$ 处 $\lambda_{\text{gae}}=1$ 严格恒等原版 MPPI（差 `2.06e-18`），$\lambda_{\text{gae}}<1$ 经 Jensen 杀窄通道；`Hydrax`/`DIAL-MPC` 原生 4–5 样条节点无逐仿真步独立动作变量。 | 淘汰归档，防后续重踩 |
| **#5** | `ProgStrat-SAC` | `YELLOW-HIGH`（Top-10 `0.2202`） | **`STOP`（0-GPU 止损）** | 一手核实 `2605.10236 (TGR)` 主力正是带跌倒早停的 29 项 `HumanoidBench` + `Isaac Lab` + `Atari` 且全面大涨 `+14.1%–18.9%`；`Brax` 为逐环境异步 auto-reset；0-GPU 4096 并发仿真直接证伪“年龄-阶段倒挂”（策略进步期 `TGR` 反将长轨迹富集 **`2.35×–2.83×`**），且 `ProgStrat(V)` 闭环输原生 `TGR` 与 1 行 `t_ep`、顶层被高估劫持 `99.78%`、重排慢 `3032×`。 | 淘汰归档，防后续重踩 |

---

## 二、唯一过关强题 `PG-InfoCatWM` 完整落地修补蓝图（给立项与 Codex 实施的硬约束）

- **去借壳命名与定位**：彻底废弃 `Synoptic` 借名，定名 **`PG-InfoCatWM`（Predictability-Gated Info-Capacity & Decorrelated Categorical World Model）**，聚焦非-JEPA 离散分类潜世界模型（`R2-Dreamer` `size12M` 源码真实维度 **`stoch=32, discrete=16`**，原生 KL 权重 **`1.0 / 0.1`**，跨骨干可扩展至 `DreamerV3`）。
- **必须严格落实的 4 项数学与工程修补（严禁使用原详卡无条件熵的初版公式）**：
  1. **封死 Uniform-Soup Zero-MI Trap**：将单边边缘熵升级为完整槽级互信息下界 $I_g = H(\bar{q}_g) - \mathbb{E}[H(q_g)]$，并附加轻量条件熵锐化以防后验退化为均匀分布；
  2. **可预测性门控防噪声垃圾码注入**：按每槽在线动力学可预测度施门控权重 $w_g = \exp(-\gamma\,\text{sg}(\bar{d}_g))$，实施可预测性门控容量项 $w_g [I_{\text{target}} - I_g]_+$，防止在简单/含无关噪声环境下把垃圾噪声硬塞进空槽（0-GPU 实测在强干扰场景 `S2` 将物理探针拉至 `97.3%–97.4%`、10 步开环 MSE 降 `35%–42%`）；
  3. **修正 TC 尺度塌缩与计算复杂度**：将未归一化 $\|\text{Cov}\|_F^2$ 升级为对角块 `stop_grad` 归一化相关阵 $\mathcal{L}_{\text{TC-norm}}$，消除随 $K$ 的 `(K-1)/K^2` 量级塌缩，并精确记入 $O(BT\cdot G^2 K^2)$ 开销；
  4. **保留轻量逐槽 `free_bits = 1/G` + 升格头号真钢人**：保留轻量逐槽保底替代全局求和 `free_bits=1.0`，并将 5 行 **`LFQ-MI-Only`**（$\mathbb{E}[H(q_g)] - H(\bar{q}_g)$ + 原生 `free_bits`）升格为头号 `Veto-1` 必打平凡基线（连同 `Vanilla` 与 3 行 `Per-Slot Free-Bits`）。
- **纠偏后的两段式极速 Stage-0a 显微镜探针（严禁在 Stage-0a 跑 `Crafter` 1M 步！）**：
  - 源码核实 `Atari-100k`（`train_ratio=128, repeat=4`）全程仅 `12,812` 次更新（严格 FP32 单卡约 `0.55–0.95 GPUh/seed`），而 `Crafter` 1M 步需 `505,000` 次更新（`39.4× Atari`）。
  - **Stage-0a.1 现象确诊门（`~0.7 GPUh`）**：先单跑 1 臂原生 `R2-Dreamer (Alien)` 实时统计 32 槽活跃有效比例与归一化总相关 `TC_norm`；**若活跃有效槽 `>85%` 且 `TC_norm < 0.08`，立即 0.7 GPUh 止损不浪费后续算力**；
  - **Stage-0a.2 四臂正面生死决（`~2.2 GPUh`）**：现象确诊后，同卡同 seed 正面对决 `Vanilla R2-Dreamer` / `Per-Slot Free-Bits (3行)` / `LFQ-MI-Only (5行头号钢人)` / `PG-InfoCatWM`（若 `LFQ-MI-Only` 直接打平即止损）。

---

## 三、Batch-2b 候补 3 强接力队列（自动进入下一批 0-GPU 预检）

Batch-2 挖掘出的其余 3 项高质量正交候选已进入 Batch-2b 自动预检流水线：
1. **`NullGraft-WM`**（高 UTD 无解码器 WM 休眠神经元正交补 SVD 零断崖嫁接 + Halpern 软锚定）
2. **`Stein-JVP DMO`**（硬接触解耦一阶 RL 伴随子空间无偏 Stein-JVP 平滑方向导数蒸馏）
3. **`QCV-MPPI`**（接触丰富采样 MPC 残差方差自监督对角+低秩 SPD 神经二次控制变量 + Woodbury 无偏重加权）
