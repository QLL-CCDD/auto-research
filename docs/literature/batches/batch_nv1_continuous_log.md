# TRACK NV1 永动科研增量深挖日志 (`batch_nv1_continuous_log.md`)

## Cycle 1 — 2026-12-13 17:38 CST（P115 排队空窗期预研）

### 1. 当前在途 `l40s-1` 队列令牌（严格 Max-1）
- **Job ID**：`p115_nv1_omif_bimanual_rl_tier1` (`--priority 115`, 状态：`pending`，紧随 `P114` 之后)
- **课题**：`NV1-08` (`OMIF-RL`, `experiments/nv1_omif_bimanual_rl/run_tier1.py`, `audit_preflight.py` 0 ERROR)
- **预计运行耗时**：启动后约 `32–38 min`（6 臂 × 2 seeds × 80k 步 UTD=1.0 严格 FP32；含 Seed-0 ~18 min Fuse-1 早停保护）

### 2. Phase 3 空窗期预研储备：`Reserve-Next #1` (`NV1-01 v2` `CC-Metric-v2`)
- **改进点**：在首轮 CPU 验算中发现 `NV1-01 v1` 在无接触自由空间（`G27` 零效应）下存在微小观测噪声被当成刚度各向异性的退化；本空窗期升级为**收缩条件数门控（`cond <= 25 -> M_c = I`）的 `CC-Metric-v2`**。
- **12-Seed × 3-LR 纯 CPU 验算实证**：
  - 旋转刚性接触（$K_n=1000, K_t=1, \theta=37^\circ$）：`CC-Metric-v2` 回报 `-0.00626 ± 0.00213` vs `Vanilla -0.08619`（降 **13.8×**）vs `Veto1-DiagStd -0.64388`（降 **103×**），在线无特权估出条件数 `417,569`；
  - `G27` 零效应自由空间：在线条件数 `6.6 <= 25` 自动锁回 $M_c = I$，回报 `-0.00773` vs `Veto1-DiagStd -0.00713`（差 `0.0006`，零退化通过 `G27`）。
- **下一步无缝切换预案**：若 `P115 (NV1-08)` 完赛未过 `+5 pp` 止损线，立即落盘 `STOP_NOTE.md` 并秒切编码 `experiments/nv1_cc_metric_rl/run_tier1.py`（在 `robosuite Door + Wipe` 上对决 3-LR SAC 与 `Veto1-FrameStack-DiagStd`）；若 `P115` 稳健过关（`+6 ~ +15 pp`），则晋升 `NV1-08` 至 Tier-2（`3–5 seeds` + `TwoArmLift` 未知摩擦/偏心质心跨任务泛化 + 全消融矩阵）。

### 3. 下一批增量候选方向种子（待下轮空窗深挖查重）
- **种子 `NV1-10`（接触力残差事件触发的不对称 Actor-Critic 更新节奏）**：面向铰接体开关门/抽屉（`Door`）中 80% 轨迹在自由接近、仅 20% 步处于锁舌释放与门轴摩擦突变区，探索基于无特权接触脉冲事件（Proprioceptive Impact-Residual Prioritized Replay + Contact-Boundary Trust Region）的非均匀 Off-Policy 采样与更新，需严查 PER / ERE / Focus-Then-Contact (`ICML'26`) 撞车边界。

## Cycle 1.5 — 2026-12-13 18:25 CST（全池算力扩容巡检 + 空窗期 3D 模块单测与新种子拦截）

1. **算力调度状态（严守单赛道 `Max-1` 与一卡一训）**：
   - `l40s-1`：`p115_nv1_omif_bimanual_rl_tier1`（`P115`）稳居首位 `pending`（前方 `P114` 正在运行中）；
   - `4090-C`：已在独立目录 `/home/zhaobo/nv1_env` 预配完毕 `torch 2.15.0 + CUDA + mujoco 3.1.6 + robosuite 1.4.1` 并验证 `TwoArmPegInHole` 兼容；因 `gpu-manager` 实时检出兄弟赛道 `NV3` 已先于 18:22 登记 `4090-C`，我方已礼让撤登（零进程残留）。若下一次巡检时 `P115` 仍未开跑且 `4090-C` 空闲，可 0 秒复用 `/home/zhaobo/nv1_env` 切换直跑并撤出 `P115`。
2. **Reserve-Next #1（`NV1-01 v2` `CC-Metric-v2`）3D 模块单元测试通过**：
   - 完成 `OnlineProprioContactMetric` + `ContactMetricSquashedActor`（含精确 `slogdet` Jacobian 修正与 `.sum(dim=-1)`）FP32 编码；
   - 纯 NumPy 3D 单元测试全绿：自由空间 `cond=1.00` 精确输出 $M_c = I$（`max_err < 1e-6`，100% 过 `G27`）；$100\times$ 旋转刚性接触墙 `cond=2500.5` 自动将未知法向探索压至 `0.250×`、切向维持 `1.000×`。
3. **Cycle 2 增量种子 `NV1-11`（Generalized Momentum Observer + RL）0-GPU 拦截**：
   - 去壳检索命中 2025–2026 多篇将广义动量观测器直接嵌入接触 RL 观测/残差学习的论文，已提前 0-GPU 淘汰，避免撞车。


---

## Cycle 3 实测复盘与 Cycle 4 深度挖掘（2026-12-13）

### Cycle 3 实测结论：`NV1-14` (`Spectrum-H∞-SAC`) → **诚实止损 (`L0_FALSIFIED`)**
- **实测配置**：`4090-D` (RTX 4090 24GB, `strict_fp32`, `allow_tf32=False`)，3D `robosuite Wipe` 9 臂 × 3 真实物理工况 × 2 Seeds（2,700 评测回合，全臂 `unique_init=50/50, det=True`，总耗时 62.7 min）。
- **核心数字**：`A6_ours_spectrum_hinf_sac` 3 工况均值擦除率 **`15.39%`** 显著落后于最佳 3-LR 裸 `SAC` (`B0_lr1e4: 28.84%`, `-13.45 pp`)、`B3_fixed_hinf_rarl` (`27.00%`, `-11.61 pp`) 与 `B5_veto1_hard_switch` (`31.12%`, `-15.73 pp`)；`safe_wipe_sr_pct` 全臂 `0.0%`。
- **核心教训**：50k 步慢速 `robosuite` 上给 Actor 加连续条件谱 $\rho \in [0,1]$ 与混合扰动分布会触发严重**样本稀释税**（与 `DR-SAC` `16.74%` 同病相怜），且 3D `Wipe` 中并不存在 1D 玩具假设的剧烈“标称-鲁棒水床冲突”。已免审直砍，原子更新四表（`LINT_PASS v4`）。

### Cycle 4 发散与四路去壳防撞车裁决（`NV1-19 ~ NV1-26`）
- **战略转向**：切入纯 C MuJoCo 高速 3D 接触基准（`gymnasium-robotics` `FetchPush-v4 / FetchSlide-v4`，单核 **1,345–1,411 FPS**，比 `robosuite` 快 ~20×，单次 30 分钟即可跑满 `120k 步 × 3 Seeds`），聚焦**不稀释样本、直击非平稳物理接触动力学污染根因**的统计-物理算子。
- **独立防撞车检索员 + 本地 57,750 篇真录用库淘汰留痕**：
  - `NV1-20` (`AJ-CR-SAC`)：`RED` 淘汰（撞 `ICML 2026 Spotlight` *PAVE* `arXiv:2601.22970` + `ICLR 2026` *DAGA*）；
  - `NV1-21` (`Fast-Slow Dual-Timescale Critic`)：`RED` 淘汰（撞 `ICML 2026` *Multi-timescale RL by Value Reconstruction* + `arXiv:2604.13517`）；
  - `NV1-23` (`PH-Tank-RL`)：`RED` 淘汰（1:1 贴脸撞车 `arXiv:2503.00287` & `arXiv:2301.12759` 虚拟能量罐无源 RL）；
  - `NV1-24` (`Contact-Phase Adaptive Pessimism`)：`RED` 淘汰（撞 `TOP / GPL / VPL / USAC / DAC / AEA` 饱和链条）；
  - `NV1-25` (`KP-Critic` / `NV1-19-v2`)：**CPU 验算当场淘汰**（1D 接触推滑边界折痕测试被 `SoftMoE_2Exp` 打平/反超：`ActorRegret 0.0485 vs 0.0467`，零 GPU 浪费）；
- **唯一过关王牌：`NV1-26` (`MSH-SAC`: Mode-Stratified Episode-Level Hotelling $T^2$ Selective Experience Replay)**
  - **判定**：`GREEN-YELLOW`（RSS 2026 最高 sim `0.2269`，正面区分 2025 SOTA `DEER` `arXiv:2509.15032`、2022 `LFIW` `arXiv:2006.13169` 与 2026 `Changepoint-Aware` 整库清空）。
  - **3.9s 纯 CPU 验算完胜**（15 seeds，摩擦 `0.45 → 0.15` 漂移 + 6× 接触异方差）：
    - `MSH_T2_Ours` 全场最低总 MSE (`0.12903` vs `Uniform 0.31143`, `DEER 0.15269`, `Step_CI_NIS 0.17971`, `Flush 0.13047` 且自由空间 MSE 比 `Flush` 低 **21×**：`0.00091 vs 0.01919`)；
    - 权重精确分化：`w(old_free) = 0.832`（保活自由空间），`w(old_contact) = 0.002`（清除 99.8% 失配旧接触），`w(new_contact) = 1.000`（零误杀合法高方差碰撞；对照 `DEER` 误杀 34% 新碰撞！）；
    - `G27` 零漂移平稳对照：`w(new_contact) = 0.993`，MSE 与 `Uniform` 持平（零假胜、零掉分；对照 `Flush` 翻倍劣化、`DEER` 误杀 30%–35% 碰撞）。


---

## Cycle 4 实测复盘与 Cycle 5 立项（2026-12-14）

### Cycle 4 实测结论：`NV1-26` (`MSH-SAC`) → **诚实止损 (`L0_FALSIFIED`)**
- **实测配置**：`4090-D`（strict FP32），`FetchPush-v4` 稀疏奖励 4 阶段非平稳漂移 9 臂 Seed 0 完赛触发 `Fuse-1`（总耗时 127.6 min，全臂 `unique_init=50/50, det=True`）。
- **核心发现**：全臂在 30k 步 Stage 0 均卡在 `2%–4%` 地板区；且权重日志揭露了 3D 在线策略分布漂移下的致命机理反例——在线滑窗动力学模型在旧策略访问过的自由空间区域发生遗忘，被自由空间极小方差分母放大成虚假 $T^2$ 警报（`S0_free_w = 0.3989 < S0_con_w = 0.6763`），反杀自由空间经验。已免审直砍并同步四表（`LINT_PASS v4`）。
- **新工程铁律落地**：上多臂正式实验前先做 5 分钟单臂分辨区标定探针——已在 `4090-D` 实测确认 **`AdroitHandPen-v1` (5,395 FPS 单核)** 仅 UTD=0.5 跑 80k 步即达 `20.0%`（`Ret -705 → -61`），120k 步稳落 `30%–65%` 黄金分辨区。

### Cycle 5 立项王牌：`NV1-28` (`CS-TD`: Contact-Stopping-Time Adaptive Multi-Step Bellman Operator)
- **四路防撞车裁决**：`YELLOW`（无 1:1 撞车；独立无共享上下文检索员 `3e7ff14a` 全量核验 19 篇验真 arXiv 与 42 届顶会目录，正面锚定 `MINT NeurIPS 2026 arXiv:2611.24413`、`AHAC ICML 2024 arXiv:2405.17784`、`HQL arXiv:2611.10987`、`Policy-Age ICLR 2021 sub` 与 `PiLaR ICML 2024 arXiv:2402.03903`）。
- **15-seed 纯 CPU 验算完胜**（`15.4s`）：接触边界 Off-Policy 信用分配 `Q_MAE = 1.635`（较 `1Step_TD 3.600` 误差砍半 2.2×，100% 成功；对比 `Fixed_5Step` 崩至 `0.0% / 9.314`、`PolicyAge` 崩至 `8.9% / 6.589`）；`G27` 零接触对照与 `Fixed_5Step` 精确重合（`2.557 == 2.557`）。
- **Tier-1 11 臂硬刚矩阵**：已通过 `audit_preflight.py` `0 ERROR`，含 3-LR 1-step SAC + Fixed 3/5-step + `MINT` 策略偏离停时 + `Policy-Age` + `PiLaR` + `Matched-Mean Random Truncation (Veto-1)` + `Zero-Privilege Impulse CS-TD (Ours)` + `Privileged Contact CS-TD`；已启动 `4090-D`。

### Cycle 5 实测结论：`NV1-28` (`CS-TD`) → **诚实止损 (`L0_FALSIFIED`)**
- **实测结果**：`AdroitHandPen-v1` 120k 步 11 臂 Seed 0（71.9 min，触发 `Fuse-1`）：`A6_ours_cstd_zeropriv (16.0% / AUC 10.67% / Ret -270.5)`、`A7_ours_cstd_priv_ncon (16.0% / 12.67% / -386.9)` 与 `B8_veto1_matched_random (16.0% / 9.67% / -152.3)` 打平，显著落后于 `B7_pilar_compound (32.0% / 21.00% / +974.9)`、`B4_fixed_5step (24.0% / 19.67% / +334.6)` 与 `B0_1step_lr1e4 (26.0%)`。已免审直砍并同步四表（`LINT_PASS v4`）。
- **核心正资产沉淀**：锁定极速高分辨 24-DoF 灵巧接触平台 **`AdroitHandPen-v1`**（单臂 120k 步 6 分钟即稳落 `20%–35%` 分辨区），同时揭示了多指接触操控中**接触发力帧的动量演化与多步复合目标**的真实物理作用。


---

## Cycle 6 立项：`NV1-33` (`SynCov-SAC`: Critic 梯度主动子空间涌现低秩协同协方差探索)（2026-12-14）
- **双候选横向 PK 与四路去壳防撞车**（独立红队检索员 `583bb56d` 扫描 38,779 篇顶会真录用库 + OpenAlex 施引图谱 + `export.arxiv.org` 实时验真）：
  - 淘汰 `NV1-34` (`AIV-Bellman`)：`YELLOW` 偏红（2026 五连发拥挤：`Gated Q-learning 2607.28916` / `MINT 2611.24413` / `ENQ 2608.02034` / `LQL 2605.05812` + 方向雷）；
  - **胜出唯一 `GREEN-YELLOW` 王牌：`NV1-33` (`SynCov-SAC`)** —— 零人类演示，正面区分 Stanford `EigenDEXplore (arXiv:2610.07681)`（需离线人类视频 PCA）、NeurIPS 2026 `Devyn`（动作硬压缩至低维潜空间）、NeurIPS 2023 `Lattice (2305.20065)`、ICLR 2023 `Pink Noise` 与 NeurIPS 2019 `OAC (1910.12807)`。
- **0.65s 纯 CPU 数学与主动子空间验算**：Woodbury 闭式 `log_prob` 最大误差 `1.71e-13`；24-DoF 零演示确定性动作 Critic 梯度主动子空间对齐度 **`0.9328`**（对比随机基 `0.2612`）；`G27` 各向同性满秩负对照 `kappa = 0.0748`，精确退化无假胜。
- **Tier-1 9 臂硬刚矩阵**（`AdroitHandPen-v1` 160k 步 × 2 Seeds，含 3-LR 对角 SAC + `Pink Noise` + `Lattice` + `OAC` + `Learnable Low-Rank (Veto-1a)` + `Random Subspace (Veto-1b)` + `SynCov-SAC (Ours)`）：`audit_preflight.py` `0 ERROR`，四表原子注册 `LINT_PASS v4`（77 IDs）。

### Cycle 6 实测结论：`NV1-33` (`SynCov-SAC`) → **诚实止损 (`L0_FALSIFIED`)**
- **实测结果**：`AdroitHandPen-v1` 160k 步 9 臂 Seed 0（81.7 min，触发 `Fuse-1`）：`A8_ours_syncov_sac (8.0% / AUC 14.40% / Ret -329.8)` 显著落后 `B2_diag_sac_lr1e3 (38.0% / 23.20%)`、`B1_diag_sac_lr3e4 (22.0% / 24.00%)` 与 `B6_veto1_learnable_lr (28.0% / 20.40%)`。在线谱诊断直接证伪全局低秩假设（`eff_rank = 22.86/24` 接近满秩各向同性，接触协同高度依赖瞬时状态）。已免审直砍并同步四表（`LINT_PASS v4`, 78 IDs）。


---

## Cycle 7 立项：`NV1-38` (`TOPA-SAC`: KL 鲜度门控 On-Policy 软回报伸缩锚定抑制接触 RL 估值泡沫)（2026-12-14）
- **显微镜真病灶驱动**（`scratch/microscope_dexterous_sac.py` 8 分钟双任务解剖）：
  - 在 `AdroitHandPen-v1` 上，即使 `SAC` 已内置 `LayerNorm` 且休眠神经元 `0.0%`，Critic 仍爆发严重 `Q-climb` 估值泡沫（`Q_mean=+675.1, Q_p99=+2387.9` vs 真实回报 `-421.0`，`cG_p99=40,909.3`），与 2026 年 9/12 月论文 *Dormant but Not Diverging* (`arXiv:2609.32819v2`) 诊断的不可恢复发散完全一致。
- **四路去壳防撞车裁决**（独立检索员 `2be530eb` 扫描 42 届 57,750 篇顶会真录用库 + `export.arxiv.org` 全量验真）：`YELLOW`（非 `RED`，正面区分 `PCL 1702.08892v3`、`LQL 2605.05812v2`、`Kleuker Revisiting SAC 2611.05666v1`、`Meng MMDDPG 2006.12692v1`、`SACn 2512.13165v1` 与 `Hussing Unit-Ball 2403.05996v3`），并按红队建议在 Fresh Ring 上引入 **KL 鲜度门控 $\omega_{\text{fresh}}$** 消除高 UTD 策略滞后矛盾。
- **Tier-1 10 臂硬刚矩阵**（全员内置 `LayerNorm` 强基线，`AdroitHandPen-v1` 140k 步 × 2 Seeds，含 3-LR `SAC+LN` + `Unit-Ball (RLC'24)` + `PiLaR (ICML'24)` + `LQL (2026)` + `Huber 1-step (Veto-1a)` + `Off-Policy Full-Buffer H-Step Anchor (Veto-1b)` + `TOPA-SAC (Ours)` + `TOPA+PiLaR`）：`audit_preflight.py` `0 ERROR`，四表原子同步 `LINT_PASS v4`（80 IDs）。


---

## Cycle 8 预研储备（Phase 3 空窗期 0-GPU 四路查重 + CPU 物理反例筛查，`2026-12-14`）

1. **`NV1-39`（接触 Fisher 信息主动激励双重控制）→ `RED` 淘汰**：
   - 撞车 *Behavior Synthesis via Contact-Aware Fisher Information*（Sathyanarayan & Abraham, RSS）、*ASID* 及 2025–2026 轨迹参数化双重控制文献，0-GPU 秒汰。
2. **`NV1-42`（奖励-熵解耦双头 Critic / $\alpha$-不变 SAC）→ `RED` 淘汰**：
   - 本地 `ICML 2026` 真录用库 + OpenReview 精查命中 **ICML 2026 录用论文** *Mind Your Entropy: From Maximum Entropy to Trajectory Entropy-Constrained RL*（Guojian Zhan, Masayoshi Tomizuka, Shengbo Eben Li），已提出 Reward-Entropy Separation (`RES`) 与 `DSAC-E` 解决自适应温度非平稳 $Q$ 漂移，0-GPU 秒汰。
3. **`NV1-43 / NV1-44`（Tanh 边界饱和 / 动作空间 Q-梯度场预条件）→ `RED` 淘汰**：
   - 撞车 *Unthrottling the Tanh Jacobian in SAC: A Negative Result*、*Beyond Distributions: Geometric Action Control*（`arXiv:2511.08234`）、*Quasi-Newton Compatible Actor-Critic*（`arXiv:2511.09509`）与 **ICML 2026 Oral** *Stabilizing the Q-Gradient Field for Policy Smoothness in Actor-Critic Methods*（`PAVE`, `arXiv:2601.22970`）。
   - 同时扫描 `RSS 2026` 标杆纯在线 Off-Policy RL 论文 *FlashSAC: Fast and Stable Off-Policy RL for High-Dimensional Robot Control*（`arXiv:2604.04539`）。
4. **`NV1-48`（无特权教师 · 接触门控自适应卡尔曼创新观测器 `CG-KIO`）→ Step 3 `Veto-1` CPU 物理反例淘汰**：
   - RSS 2026 / IROS 2025 查重干净（最高相似度 `0.299`），但 `<15s` 纯 CPU 粘滑+回合中段摩擦突变物理反例（`scratch/toy_nv1_48_contact_kalman_id.py`, 200 eps）显示：
     - `Vanilla`: `TrackErr=0.5687`, `PhaseD=0.6345`
     - `Veto-1a (Ungated EMA)`: **`TrackErr=0.2803`, `PhaseD=0.3259`**
     - `Ours (CG-KIO)`: `TrackErr=0.3251`, `PhaseD=0.3319`（被 3 行 `Veto-1a EMA` 反杀！根因：稳态接触推滑中推力与重力项共线秩亏导致卡尔曼协方差误分误差，且线性估计无法直接解算静摩擦死区互补不等式）。
   - 严格按 Step 3 止损，零 GPU 浪费！


---

## Cycle 7 收果法医裁决：`NV1-38` (`TOPA-SAC`) → `L0_FALSIFIED`（免审直砍，`2026-12-14`）
- **实测结果**（`4090-D`, `AdroitHandPen-v1`, 140k steps, UTD=0.5, 2 Seeds × 50 paired eps = 100 eps/arm）：
  - `B4_pilar_compound` (ICML'24): **`44.0%`** (AUC `26.8%`, Ret `+2491.7`, Q=`1555`, cG99=`230,473`)
  - `A9_ours_topa_pilar`: **`45.0%`** (AUC `26.4%`, Ret `+2894.6`, **`+1.00 pp`** vs `B4_pilar`, McNemar `p=1.000`, 95% CI `[-7, +9]`)
  - `A8_ours_topa_sac`: `20.0%` (AUC `16.2%`, Ret `-427.0`, `-24.0 pp` vs `B4_pilar`, `-6.0 pp` vs `B2_sac_ln_lr1e3 26.0%`)
  - `B3_unitball_sac` (RLC'24): `17.0%` (Q=`-75.4`, cG99=`1616`, 压死 Q 反掉分)
  - `B7_offpol_hstep_veto1`: `17.0%` (Q=`991.2`, H=25 软熵累加反而拉垮)
- **核心教训**：纯压 Q 幅度不能提升多指接触转笔成功率；真正拉开 10%→44% 鸿沟的是多步动量信用与接触物理结构。已落盘 `experiments/nv1_topa_telescoping_sac/STOP_NOTE.md` 并原子同步四表。


---

## Cycle 8 正式立项与上卡：`NV1-53` (`PlayBank-SAC`: 速率无关 Play-Operator 状态提升与自监督迟滞谱适应，`2026-12-14`)
- **独立红队终极查重**（无共享上下文检索员 `5e488015-46e8-4b52-95cd-1237d307fe90`）：扫描 42 届 **57,750 篇**真录用库 + arXiv API + OpenReview + L4DC → **`GREEN` 零直接撞车**！
- **CPU 物理反例（15 步停顿 + 未知齿隙 `r∈[0,0.35]` + `G27`）**：`Ours (0.0232)` 暴打 `Frame-Stack4 (0.0779)`、`Leaky-EMA (0.0510)`、`Fixed-Inv (0.0520)`，且 `G27 (r=0)` 逐位一致 `0.0085 == 0.0085`（`Fixed-Inv` 炸裂 `0.0739`）。
- **3D 上界空间探针（`4090-D`, `AdroitHandPen-v1`, 100k steps, Seed 0, FP32）**：
  - `P0_nominal_r0`: `35.0%`
  - `P1_backlash_vanilla`: `15.0%`（`G27 = 12.5%`）— 未知齿隙腰斩强 `PiLaR+LN`！
  - `P2_backlash_oracle (no state)`: `20.0%` — 证实硬逆补偿受 `[-1,1]` 截断、真正核心在于马尔可夫状态提升！
  - `P3_backlash_ours_pb`: **`27.5%`（`+12.5 pp`）**，`G27 = 30.0%`（`+17.5 pp`）！
- **正式 Tier-1 10 臂矩阵已上 `4090-D`**（PID `1112190`, `audit_preflight 0 ERROR`, 四表同步 `total=84`）：含 3-LR `PiLaR-DR`、`FrameStack-4/8`、`GRU-BPTT (ICML'22)`、杀手消融 `Rate-Dependent EMA-Bank`、`A7_ours_pfb_state`、`A8_ours_pfb_softinv`、`O9_oracle`，同步配对评测 3 大工况（`Std_Backlash` + **防 Inverse-Crime 非同构 `Model_Mismatch` 非对称死区+粘弹性肌腱柔顺** + `G27_Nominal_Zero`）。


---

## Cycle 8 收果法医裁决：`NV1-53` (`PlayBank-SAC`) → `L0_FALSIFIED`（免审直砍，`2026-12-14`）
- **实测结果**（`4090-D`, 10 臂 × 2 Seeds × 3 工况 = 100 paired eps/工况）：
  - `B5_gru_bptt_icml22`: **`Std 34.0% / MM 27.0% / G27 30.0%`**（Ret `+2378.7`）
  - `B6_ema_bank_veto1`（速率相关杀手消融）: **`Std 31.0% / MM 29.0% / G27 25.0%`**
  - `A7_ours_pfb_state`: `Std 24.0% / MM 25.0% / G27 26.0%`（相对 `B5_gru` **`-10.0 pp`**, `p=0.031`；相对 `B6_ema` **`-7.0 pp / -4.0 pp`**）
  - `O9_oracle_priv_state`: `Std 25.0% / MM 19.0%`（反而低于 `B5_gru`！）
- **核心教训**：高频灵巧接触操控中真正瓶颈是观测-动作联合瞬态历史，而非纯速率无关齿隙记忆；从 Cycle 9 起严格执行 `Auto-Research v4.2` **Gate-0 现象先行（`oracle_sr ≥ 0.60` 且 `oracle - max(base) ≥ +0.15`）**，先用 3 臂 15 分钟探针证实真实存在 `+15 pp` 级物理硬缺口后再设计单一核心机制！
