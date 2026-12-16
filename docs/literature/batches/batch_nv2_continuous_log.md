# NV2 赛道持续挖掘与储备增量日志（`batch_nv2_continuous_log.md`）

> **赛道代号**：`TRACK_ID = NV2`（严守五不铁律：零 VLA / 零 BC / 零 Diffusion-Flow / 零 LLM 口算 3D / 零 2D 裁剪 / 禁 RoboDojo；仅用 `l40s-1` 严格 FP32）

---

## Round 1 排队期增量预研（2026-12-13 17:52 CST）

### 1. 当前在队主力（`Max-1` 排队令牌已占用）
- **编号与目录**：`NV2-01` (`CQ-Regret`) → `experiments/nv2_cq_regret/run_tier1.py`
- **队列顺位**：`l40s-1` `p118_nv2_cq_regret_tier1`（`--priority 118`，FIFO 排在 `P114 [running] / P115 [NV1] / P116 [NV4] / P117 [NV3]` 之后，预计 ~90–130 min 启动、运行 ~25–32 min）。

### 2. Phase 3 储备下一棒候选（`Reserve-Next` 排序）

| 顺位 | 储备代号 | 方案名称与核心数学机制 | `P-Accept` 6 会最高相似度 & 查重状态 | `< 5s` CPU 验算与红队前置警戒 |
|---|---|---|---|---|
| **Reserve #1** | `NV2-R2` (`BS-OI`) | **Belief-Surprise Option Interruption**：半马尔可夫期权按信念后验 KL 跃变 $D_{\text{KL}}(q_t \| q_{t_0}) > \tau$ 触发提前中断与重规划，兼得时间抽象探索效率与接触突发反转响应。 | **极干净（0 直接撞车）**：`ICML'26 0.1935`（*When Replanning Becomes the Bottleneck*）、`ICLR'26 0.2212`（*SPIKE-RL*）、`NeurIPS'25 0.1900`（*ESCORT*）、`RSS'26 0.2693`（*QOED*）、`IROS'25 0.1115`。 | **0.776s CPU 验算通过**：POMDP `Ret +0.739` 胜 `Fixed-K4 (+0.466)` / `K1 (+0.670)` / `Random (+0.567)`；`G27` 全可观测 `Int=0.00`、`Ret +0.940` 逐位零开销退化。<br>**⚠️ 红队警戒（FALS-25）**：若上 3D，必须正面对比 ICML'26 *Budgeted Replanning* 与高频 `K=1/2`，严禁靠人造切换惩罚造假胜，须证明真实 3D 接触时间抽象探索增益。 |
| **Reserve #2** | `NV2-R1` (`VS-AMR`) | **Value-Surprise Antisymmetric Memory Routing**：针对单回合滑脱故障，用“价值负跌 $\max(0,-\delta_t)\times$ 动力学惊奇”门控反对称路由——重置瞬态轨迹记忆 $h_{\text{trans}}$ 同时放大写入不变物理信念 $b_{\text{inv}}$。 | `GREEN-YELLOW`（`P-Accept` 机器人三会最高 `0.3016`，需正面界定 `DynaMITE-RL / FFM / Titans / ALER / 2609.18950`）。 | 简单 2 阶段玩具与单通道 `GRU` 打平（`100% vs 100%`）；待下一空窗期用 `l40s-1` 纯 CPU PyTorch 跑多阶段长程神经循环诊断，若普通 GRU 未出现陈旧记忆毒化则果断 0-GPU 淘汰。 |

### 3. 本轮增量捕获的 2025–2026 真录用文献补充
- **ICML 2026**: *When Replanning Becomes the Bottleneck: Budgeted Replanning for Embodied Agents*（与 `NV2-R2` 强互补，重规划预算视角）
- **NeurIPS 2025**: *ESCORT: Efficient Stein-variational and Sliced Consistency-Optimized Temporal Belief Representation for POMDPs*（连续 POMDP 信念表征前沿，可作 `NV2-01` Tier-2 信念编码器对照与 Related Work）
- **ICLR 2026**: *SPIKE-RL: Video-LLMs meet Bayesian Surprise*（验证贝叶斯惊奇度在 RL 中的最新进展，明确区别于我们零 LLM / 零 VLA 的纯物理控制路线）

---

## Round 1.5 定时巡检与 0-GPU 储备排雷（2026-12-13 18:25 CST）

### 1. 算力巡检实况
- `l40s-1` 队列：`P114 (W2-07)` 仍在运行中，`P115 (NV1) / P116 (NV4) / P117 (NV3)` → **`P118 (p118_nv2_cq_regret_tier1)`** 顺位不变（严格 FIFO）。
- 全池空卡复查：`find_idle_gpu.py` 返回 `idle_hosts = []`（无可用空闲直派卡），继续稳守 `l40s-1` `P118`。

### 2. 0-GPU 真神经网络证伪淘汰 `NV2-R1 (VS-AMR)`（省 ~40m GPU 烧卡）
- **实测配置**：在 `l40s-1` 上纯 CPU（`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, 0 GPU 干扰，耗时 `35.93s`）使用真实 PyTorch `GRUCell` 梯度训练 3 seeds × 256 eval 局（含正常接触高跃变 + 60% 突发滑脱 + 1 步力脉冲揭示隐极性）。
- **实测数据**：
  - `slip_60`：`stateless 67.4% ± 18.5%` ｜ `bocpd_allreset 61.6% ± 14.0%` ｜ **`gru_vanilla 100.0% ± 0.0%`** ｜ `vs_amr 100.0% ± 0.0%`（**净增益 `0.0 pp`**）；
  - `g27_zero_slip`：`stateless 78.6%` ｜ `bocpd_allreset 70.6%` ｜ `gru_vanilla 100.0%` ｜ `vs_amr 100.0%`。
- **裁决**：**❌ 0-GPU 永久淘汰 `NV2-R1 (VS-AMR)`**。证实标准 `GRU` 自身门控经端到端梯度反传即可原生学会“滑脱清空瞬态、保留不变隐极性”，印证 Agent B 质疑 #3，绝不浪费 GPU 队列。

### 3. 更新后储备梯队（`Reserve-Next`）
1. **Reserve #1 — `NV2-R4` (`CVaR-CQ-Regret`)**：面向不可逆接触悬崖（碎裂/倾覆/卡死）的尾部风险敏感反事实 QMDP 信息增益，用下分位 $\text{CVaR}_\alpha$ 驱动安全低风险轻推试探；`P-Accept` 机器人三会最高 `0.2210`（`RSS'26 0.1734`, `CoRL'25 0.2000`, `IROS'25 0.2210`），0 直接撞车。
2. **Reserve #2 — `NV2-R2` (`BS-OI`)**：信念 KL 跃变触发的半马尔可夫期权中断（0.776s CPU 通过，`P-Accept` 六会 `< 0.27`；须严防 `FALS-25`）。
3. **观察淘汰 — `NV2-R3` (`BC-HER-POMDP`)**：Q1 查重发现 Hindsight Bias in HER 已有 Bai et al. 等经典修正且 `P-Accept` `ICML'26 / ICLR'26` 经验回放类相似度达 `0.46`，优先级降为备查。

---

## Round 1.6 定时巡检与 Reserve #1 适用域验算（2026-12-13 18:57 CST）

### 1. 队列重大跃升
- `l40s-1`：`P115 / P116 / P117` 均已取消迁走，**`P118 (p118_nv2_cq_regret_tier1)` 已升至 `l40s-1` 排队第 1 顺位**（`P114` 一完赛即刻独占 48GB L40S + 224 核启动；后方新排 `P119`）。
- 全池空卡复查：`find_idle_gpu.py` 返回 `idle_hosts = []`（`4090-C` 在跑 `nv3_01`、`4090-D` 在跑 `nv1_omif`、双 5090 满载），继续稳守 `l40s-1` 第一顺位。

### 2. `NV2-R4 (CVaR-CQ-Regret)` 3.613s CPU 诚实适用域边界记录
- 在高发毁坏设定（50% 碎裂，期望回报已低于温和试探）下，风险中性基线与 `CVaR-CQ` 均原生收敛至 `100.0% / Break=0.0%`；同时实测 `G27` 全可观测下 `max|Phi_CVaR| = 0.0e+00` 精确归零。
- **严谨边界结论**：`CVaR-CQ-Regret` 仅在**“低频重尾不可逆悬崖（期望回报仍偏爱激进探测、但下分位 $\alpha$-尾部风险灾难性恶化）”**区域才具备相对风险中性 `CQ-Regret` 的非平凡优势，高发常见毁坏区风险中性已足够（如实记录防过度宣称）。

---

## Round 1.7：`NV2-01` v1 诚实法医复盘与 v2 修复入队（2026-12-13 22:36 CST）

### 1. `NV2-01` v1（Colab L4, `6,076.77s`, 10/10 臂）实测与根因定位
- **实测结果**：`experiments/nv2_cq_regret/results/nv2_01_cq_regret_tier1.json` 全 8 臂 POMDP 与 2 臂 Full-Obs `G27` 均为 **`SR = 0.0%`、`timeout_rate = 100.0%`**（`arm7_ours Touch=59.4%, Ret=7.43, max|Phi_CQ|=0.0022`；`g27_max_abs_cq_potential=0.0` 零效应退化验证成立）。
- **精确物理根因（悬停刷分 Shaping Bug）**：`v1` 的通用对称引导 `r_sym = 0.25*(1-tanh(4*d)) + 0.15*min(1,move/0.015) - 0.01` 每步重复发正奖，导致靠近方块原地悬停 80 步可躺赚 `+7~+8` 分且免受终局早停/错罚风险，**连全可观测 `g27_gru_ppo` 都被锁死在 100% 超时地板区**。

### 2. `NV2-01` v2（`run_tier1_v2.py` → `l40s-1` `P122`）三项精准修复
1. **彻底消灭悬停刷分**：改为严格势能差分 + 单调径向里程碑 `r_sym = 2.0*(d_{t-1}-d_t) + 12.0*max(0, disp_t - max_disp) - 0.02`（原地悬停每步净亏 `-0.02`，0-bit 隐变量泄漏）；
2. **真实 3D 平面接触推挤 3-Mode 隐物理任务**：7-DoF Franka Panda 刚性推杆在 MuJoCo 真实质量/摩擦下（`0.04kg/0.12` 左推、`3.50kg/1.60` 右推、`0.45kg/0.55` 前推，`±6.5cm` 结算，免去 200k 步难学的复杂夹起动作）；
3. **前置 2 分钟 `Calib-Gate` 熔断门**：先跑 `g27_gru_ppo`（全可观测），若 `SR < 35%` 立即中止退出，绝不浪费后续 8 臂 GPU 卡时；通过后跑完 8 臂 POMDP + `G27` 对照（`l40s-1` 224 核约 `~22–28 min`）。

---

## 增量记录（2026-12-13 23:26 CST）

### 1. `NV2-01 (CQ-Regret)` Tier-1 v4 物理标定与入队状态
- **0-GPU 纯 CPU 物理探针核实**（`l40s-1`, `robosuite 1.4.1 Lift Panda`）：
  - 根因发现：MuJoCo 中若 `cube` 与桌面 `table_collision`（`fric=1.0`）同为 `geom_priority=0`，接触摩擦默认取两者较大值导致低摩擦设定被桌面覆盖；将 `cube` 设为 `geom_priority=1` 后，8 步相同水平轻推+4 步撤回滑行呈现 **`30×` 真实刚体接触动力学分离**：`light_slip (0.02kg/0.02): +6.07cm`、`medium (0.55kg/0.55): +1.91cm`、`heavy_high (4.50kg/1.80): +0.20cm`。
  - 消除 `v3` 绕背非完整悬崖：改用 3 个距起点 `(-0.075, 0, 0.840)` 精确等距 `13.0 cm` 的对称工具/路由位（Left / Right / Top，9–11 步直达），零人工 `touch_bonus`、纯稀疏终局奖 `+10/-4/-2` 与 `-0.03/step`，并引入 `PrivReplayFIFO` 稳定 `Q_priv` 反事实矩阵及真正的零先验 `Random-Probe (Veto-1)`。
- **队列与防伪状态**：`audit_preflight.py` **0 ERROR**；已入队 `l40s-1` **`P125`**（`p125_nv2_cq_regret_tier1_v4`，排在 `P121` 之后，严格 FP32），已简讯通报算力调度中枢 `a67b6682` 可按需分流 Colab L4，并挂载双通道 0-Token 完赛监听器（免疫 `cancelled`）。

### 2. Phase 3 排队空窗期新候选去壳查重淘汰
- **候选 `NV2-R5`（Belief-CBF 安全主动探测 / Safe Dual Control under Unknown Failure Threshold）**：
  - 本地 `P-Accept` 三会（ICML/RSS/IROS）相似度虽 `< 0.30`，但去壳 `arXiv/OpenReview` 检索立即命中 2 篇强撞车新文：
    - Vahs et al. (`arXiv:2603.10572`, 2026): *Safety-critical Control Under Partial Observability: Reach-Avoid POMDP meets Belief Space Control*（BCLF 信息收集 + BCBF 信念安全障碍）；
    - Naveed et al. (`arXiv:2510.06351`, 2025/2026): *Trajectory Planning for Safe Dual Control with Active Exploration*。
  - **裁决**：🔴 **`RED` 当场 0-GPU 淘汰**，避免撞车烧卡。
- **当前有效储备梯队**：
  1. **Reserve #1 (`NV2-R4 CVaR-CQ-Regret`)**：尾部不可逆悬崖风险敏感反事实后悔（`P-Accept ≤ 0.221`，`G27 = 0.0e+00`，若 `NV2-01` 过关可直接作为 Tier-2 扩展消融）；
  2. **Reserve #2 (`NV2-R2 BS-OI`)**：信念惊喜驱动半马尔可夫期权中断（`P-Accept < 0.27`，CPU 验算通过，若 `NV2-01` 证伪止损可进一步改造为真实 3D 连续操控无人工切换惩罚版作为 `NV2-02`）。

### 3. `NV2-01` v4 → v5 快速根因闭环与 0-GPU CPU 冒烟铁证（2026-12-14 00:30 CST）
- **`v4` Calib-Gate 熔断根因**：3D 半径 `3.8 cm` 虚空小球导致随机游走 `0%` 命中（`100%` 超时，`Touch=93.8%`），`Calib-Gate` 在 `384.3s` 精准止损。
- **`v5` 外科修复**：
  1. 将 3 个工具路由终局改为距起点 `(-0.075, 0, 0.840)` 精确等距 `9.0 cm` 的对称正交开放半平面（`y < -0.090` / `y > +0.090` / `z > +0.930`），对称后向 `x < -0.140` 设 2-bit 高熵干扰诱饵；
  2. 超时回报设为 `-6.0`（严格差于选错 `-2.0`），彻底根治“摆烂超时优于试错”的回报倒挂；
  3. 对未裁剪高斯动作采样求精确 `log_prob` + 线性 LR 衰减 + `KL <= 0.025` 早停。
- **0-GPU 纯 CPU 55-update `smoke_g27` 实测（`32.3s`）**：**`SR = 100.00%`**（`Modes = {'0': 1.0, '1': 1.0, '2': 1.0}`，`Steps = 10.0`，`Timeout = 0.0%`，`Touch = 0.0%`，`Nuis = 0.0%`，`Ret = +9.70`），彻底通过校准门验证！随即设 `n_updates = 140` 顺延入队 `l40s-1` **`P128`**。

---

## 第二轮新课题启动：`NV2-02 (R2-BIG)`（2026-12-14 12:40 CST）

- **前序归档**：`NV2-01 (CQ-Regret)` 已于严格 `0.000e+00` 零侧信道净室 3 臂实测中因连续空间在轨 MC 拟合 `Q_priv` 冷启动死锁（`33.33%` vs `Entropy-Bonus 62.50%`, `-29.17 pp`）诚实证伪止损并原子更新四表至 `L0_FALSIFIED`。
- **新课题核心算子**：**`R2-BIG`**（Out-of-Fold 闭式 2-Fold 岭回归 Partial-$R_k^2$ 条件回报方差归因加权因子化信念信息增益 + 终止残余熵守恒）。
- **四路去壳查重**：`GREEN` 零撞车（`ICML'26 0.2001` / `ICLR'26 0.1650` / `RSS'26 0.1634` / `IROS'25 0.2994`），与 `RSS'26 QOED (p137)`（仅压制弱可辨识方向，无法过滤高可辨识高熵外生干扰物）形成正交理论边界。
- **纯 CPU 多步预算多干扰 POMDP 验算（3 seeds × 200 CRN）**：
  - `Stateless 32.3%` / `History-Vanilla 32.3%` / `Asymmetric-AC 33.5%` / `Random-Probe 34.2%` / `Entropy-Bonus 34.3% (ProbeNuis=3.00)` / `R2-BIG-NoConserv 34.5%` / **`Ours R2-BIG 75.5% (w=[1.00, 0.00, 0.00, 0.00], ProbeNuis=0.00)`**（精确追平 `Oracle-Key-Entropy 75.5%`）；`G27 Full-Obs = 100.0%, max|Phi_R2| = 0.0e+00`。
- **当前状态**：已完成 `experiments/nv2_r2_big` 注册、四表原子同步（`LINT_PASS v4`, 79 IDs）与 `audit_preflight.py` **0 ERROR**，正在 `l40s-1` 纯 CPU（0 GPU）跑 4 臂零侧信道 3D Franka Panda 决断快测（预计 4–5 分钟）。


---

## 增量记录（2026-12-14 · 第 3 轮闭环）

### 1. `NV2-02` (`R2-BIG`) 0-GPU 诚实证伪止损
- 在 `l40s-1` 纯 CPU（0 GPU）真实 3D MuJoCo 7-DoF Franka Panda 零侧信道（`0.000e+00`）多干扰净室实测中，修正折扣拖延漏洞（$\gamma_{\text{ig}}=1.0$）后，满配 `GRU-PPO` 自主收敛至 `66.67%` 追平 `Oracle-Key-Entropy (66.67%)`，`Ours R2-BIG` 仅 `62.50% (-4.17 pp)`。已落盘 `experiments/nv2_r2_big/STOP_NOTE.md` 并通过 `ledger_cli.py stop` 止损。

### 2. 正式立项并入队 `NV2-03` (`SLBF-RL` — 自监督空假设混合动力学贝叶斯实体滤波 + 对数后验偏置对称破缺注意力)
- **核心理论突破（0-GPU 四代消融实证）**：
  1. 多数派 Huber 锚定 + 含空假设 $H_0$ 的 $(M+1)$-元轨迹边际似然 EM，零特权自动分离前景/背景物理动力学且免疫未接触轨迹污染与标签翻转；
  2. 分歧门控精确加法对数似然比滤波，未接触/零隐变量下零漂移，支持 Zero-Shot $M \to M+k$ 扩展；
  3. 对数后验偏置对称破缺等变注意力 $\alpha_i = \operatorname{softmax}_i(\log b_t^{(i)} + s_\phi)$，直接根除均匀信念线性池化的**几何抵消灾难（Geometric Cancellation）**。
- **四路去壳查重全绿**：`P-Accept` 57,750 篇真录用库 `ICML 2026 (0.2940)` / `ICLR 2026 (0.2708)` / `RSS 2026 (0.3219)` / `IROS 2025 (0.2029)`；arXiv API 验真近邻 `arXiv:2107.08577` (SWB)、`arXiv:2511.11478` (Embodied-SlotSSM)、`arXiv:1910.08348` (VariBAD)。
- **0-GPU PyTorch 实测（3 Seeds × 256 CRN）**：
  - Task A（隐摩擦排除）：`Ours 62.4% / 49.7% / 49.9%` vs `Slot-GRU 45.4% / 31.1% / 32.6%`（**`+17.0 / +18.6 / +17.3 pp`**），去偏置线性池化消融暴跌至 `28.1% / 16.4% / 12.6%`；
  - Task B（反启发式双运动动力学）：`Ours 67.8% / 49.6% / 46.6%` vs `Slot-GRU 52.6% / 42.6% / 36.7%`（**`+15.2 / +7.0 / +9.9 pp`**）；
  - `G27 Full-Obs`：`Ours 90.0% / 86.1%` vs `Slot-GRU 55.9% / 50.2%`。
- **3D MuJoCo 7-DoF Franka Panda 物理与入队状态**：
  - 严格 `G0 = 0.000e+00` 零侧信道（`M=3/4/5`），真实库仑推滑分离 `5.6×`（`+24.15cm` vs `+4.32cm`，背景非零运动天然反启发式）；
  - 通过 `py_compile`、`audit_preflight.py`（`0 ERROR`）、`ledger_cli.py register`（`LINT_PASS v4`, 82 IDs）及 1-to-1 Pipe 版 3D `--fast_smoke` 验通；
  - 已顺延入队 `l40s-1` 队列 **`P135` (`p135_nv2_slbf_rl_tier1`)**，预计运行 `30–40 min`（严格 FP32 `allow_tf32=False`，10 臂 + `n=64` 配对 CRN）。

### 3. Phase 3 下一棒储备：`NV2-04` 候选 (`ACOR-POMDP` — 信念条件反死循环期权自恢复)
- **痛点与差异化**：针对 `SCaR (NeurIPS 2024)`、`RecoveryChaining (IROS 2025)`、`Backtrack (OpenReview 2026)`、`ReSYNC (CoRL 2026)` 及 `RSS 2026 p180` 在隐物理故障下盲目倒车重试陷入 100% 死循环的共同盲区，引入半马尔可夫期权恢复可达性与在线贝叶斯失败模式排斥后验。
- **初轮 `P-Accept` 扫描全绿**：`ICML 2026` Top-1 `0.2883`、`RSS 2026` Top-1 `0.2632`；同时收录 `ICML 2026 Spotlight` (*Why Linear Recurrent Memory Works in Partially Observable RL*) 作为记忆结构对照标杆。

---

### 第 4 轮排队空窗期储备筛题（`2026-12-14 17:50–18:15` · 0-GPU 四路去壳查重 + 严格否决门淘汰）

本轮围绕与 `NV2-03`（离散 1-of-$M$ 物体物理排除）完全正交的连续空间主动探测与长程故障自救方向，连续筛选并 0-GPU 证伪/查重淘汰 3 个候选（全部零注册、零 GPU 浪费）：

| 候选代号 | 核心算子构想 | 四路去壳查重结果 | 0-GPU 纯 CPU 真 PyTorch 实测（3 seeds × 256 CRN） | 裁决与根因教训 |
|---|---|---|---|---|
| **`KER-POMDP`** | 连续空间 $\mathbb{R}^d$ 不可见接触障碍 RBF 核排斥信念场 + 解析逃逸梯度 | 全绿（`ICML'26 0.2765 / RSS'26 0.2031`） | `Stateless-MLP`：`ID-1Wall 100.0% / OOD-2Wall 98.7% / OOD-UTrap 69.5%`；`Ours`：`100.0% / 97.9% / 69.0%` | **0-GPU 淘汰**：2D 障碍存在无记忆局部沿边滑行捷径（Bug2），不构成真 POMDP 缺口 |
| **`CPR-POMDP`** | 因子化贝叶斯在线变点检测（BOCPD）物理信念重置 + 任务记忆锁存 | **RED 撞车**：直连 arXiv 命中 `arXiv:2605.16170v3 (2026-05)` *BAPR: Bayesian amnesic piecewise-robust RL for non-stationary continuous control*（BOCD + 非平稳连续控制 + Lean 4 证明） | 免跑直砍（0 算力浪费） | **查重秒杀**：核心算子 BOCD + 非平稳重置高度重合，严格执行 0-GPU 止损 |
| **`ACIG-RL`** | 零特权在线贝叶斯因果互锁图 $P_t \in [0,1]^{K\times K}$ + 传递闭包选择性回滚 | 全绿（`ICML'26 0.2523 / ICLR'26 0.2243 / RSS'26 0.2525 / IROS'25 0.1329`；核验 `MSGI/PSGI`、`WhatIf 2611.33745`、`2607.14826`、`2609.18016` 精确边界） | `Slot-GRU (LR=1e-3)`：**`ID-K5L2 100.0% / OOD-K7L2 100.0% / OOD-K9L3 100.0% / G27 100.0% (2.0st)`**；`Stateless-MLP`：`89.1%/87.1%/85.4%`；`Ours`：`94.7%/90.9%/72.1%` | **0-GPU 淘汰**：无惩罚离散推滑下存在“顺序全扫闭合滑块”捷径，置换等变 `Slot-GRU` 直接满分；后续新题必须严格遵循 `v4.2` Gate-0 现象先行原则，直接在真实 3D MuJoCo 7-DoF Panda 测出满配强基线真实硬缺口（`≥ +15 pp`）后再立项 |

#### 2025–2026 顶会文献驱动缺口扫描记录（待 `NV2-03` 完赛后按 Gate-0 3D 探针立项备选）
- **锚定近邻**：`RecoveryChaining`（`IROS 2025`, `arXiv:2410.13979`，混合标称期权局部恢复策略，但假设状态复原后重跑同一标称控制器即可成功，在**隐物理故障模式 POMDP** 下会陷入“拉回前提态 → 重试同一失败原语 → 再次滑脱”的 **Recovery Livelock 死循环**）；`AAWR`（Real-World RL of Active Perception，依赖训练期特权额外传感器）；`CURA-PPO`（`ICRA 2026`）；`WhatIf`（`arXiv:2611.33745`）。
- **下阶段准则**：严守 `Auto-Research v4.2` Gate-0 铁律——绝不以 2D/离散玩具胜绩作为放行依据，待 `NV2-03` (`P135`) 完赛并完成冷水四问与初审官分流后，若需开启 `NV2-04`，直接围绕 **3D MuJoCo 7-DoF Panda 长程隐故障恢复死循环（Anti-Livelock Belief-Conditioned Recovery Options）** 用独立 `probe_seed` 实测 `tier1_harness.evaluate_gate0_probe` 确认真实 3D 硬缺口后再立项。

