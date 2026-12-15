# 远程独立法医红队核验提示词（RSS 2027 / ICML 2027 / IROS 2027 上卡前终审）

请你扮演 **RSS 2027 / ICML 2027 资深领域主席（Area Chair）兼铁面代码法医审稿人（Hostile-but-Fair Forensic Reviewer）**。
请**严禁客套、讨好或顺着作者叙事背书**。我附上了候选课题 `SA-DSAL`（*SE(3) Second-Order Critically-Damped Zero-Drift State-Action Contractive Supervision for 1-Step Continuous Dynamical Action Generation*）的完整实验源码、原始结果数据、24 篇最新近邻查重日志（含 2025–2026 预印本、RSS 2026 录用文与 ICLR 2027 OpenReview 投稿）以及拟上卡扩跑的 Tier-2 代码 `run_tier2_state_unet_suite.py`。

在正式投入更多 GPU 算力扩跑 Tier-2（双基准 + 真双相机 RGB + 满血 1D-CNN UNet Flow）与撰写正式论文前，请你直接读源码与原始数据，按以下 **5 个致命审查维度** 逐刀解剖并给出硬核结论：

---

### 审查维度 1：源码与评测协议法医排雷（是否存在任何隐藏不公平或伪涨点？）
请逐行审查 `killtest_clean_v9.py`、`stage0_sa_dsal_duel.py` 及拟跑的 `run_tier2_state_unet_suite.py`：
1. **基线公平性与对称性**：在 `killtest_clean_v9.py` 中，所有 1-step 连续头（`dsal_clean_gated`、`c3_1st_k3_clean`、`c3_1st_k6_clean`、`ours_sa_dsal_2nd`）是否真正做到了 100% 架构对称（`use_as_anchor=False`）、推理与后处理对称（`use_hermite=False`）、门控对称（`40%` 未扰动专家样本 `gate==0` 时 `da_err * gate == 0` 完全不污染原标签）、评估种子与初始状态 CRN 配对零泄漏（`t=0` 观测完全一致）？
2. **物理外力与异步延迟实现**：`R1_xfrc_d2` 中的 `sim.data.xfrc_applied[bid, :]`（`100N` 力 + `8Nm` 力矩持续 2 步，在 `t in {20, 55, 90}` 施加于 `robot0_link7`）以及 `action_stride=4` + `delay_steps in {1, 2}` 的异步切片 `new_ch[delay_steps:]` 是否符合真实机器人异步推理延迟与物理抗扰评测标准？是否存在隐性偏向某类方法的漏洞？
3. **拟跑 Tier-2 中的 `ConditionalUnet1DFlowHead` + `WarmupEMA`（`run_tier2_state_unet_suite.py`）**：该 1D-CNN UNet + FiLM + EMA (`decay=0.995`) 多步 Flow 基线与 `A2A` (`RSS'26`)、`ESP` (`2610.07696`)、`PARS` (`2609.33049`) 的代码实现是否地道、公平、满血？有没有任何实现 Bug、超参亏待（如 LR、epoch、卷积核/通道设计、归一化）会让审稿人质疑“打弱基线”？

---

### 审查维度 2：数学推导、`SE(3)/SO(3)` 几何与离散控制严谨性（重中之重！）
请严格检查 `stage0_sa_dsal_duel.py` 中的 `calibrate_offline_se3_gains`、`perturb_single_frame_obs_se3`、`perturb_obs_window_se3` 与二阶恢复管公式：
$$a_p^*(\tau) = a_{\text{demo}}(\tau) + e^{-\omega \tau}\left[ -\frac{\omega^2 \tau \Delta t}{g_p}\delta p + (1 - \omega \tau)\delta a_{\text{err},p} \right]$$
1. **`SO(3)` 坐标系左右乘一致性核查**：在 `calibrate_offline_se3_gains` 中旋转增量用了 `(r1 * r0.inv()).as_rotvec()`（世界系旋转向量），`perturb_single_frame_obs_se3` 用了 `new_eef_q = quat_mul_xyzw(dq, eef_q)`（世界系左乘扰动）并重算了 `new_rel_p = R(new_eef_q)^T (obj_p - new_eef_p)` 与 `new_rel_q = new_eef_q^{-1} * obj_q`。请核查这与 `robosuite` 默认 `OSC_POSE` 控制器中 `action[3:6]`（轴角增量指令）的坐标系定义是否 100% 物理一致？在小角度与中等角度扰动（`rot_sigma=0.12 rad`）下是否有坐标系错位或二阶李代数误差？
2. **连续积分 vs 离散求和（`taus_grid = (arange(H) + 0.5) * dt`, `H=16, dt=0.05s, omega=6.0`）**：
   - 在有限视界 $H\Delta t = 0.8\text{ s}$（$\omega T = 4.8$）且每隔 `action_stride=4`（$0.2\text{ s}$）滚动重规划时，离散中点采样下的累计位移修正量是否会有系统性欠补偿/过补偿，还是恰好在滚动视界内构成收缩李雅普诺夫下降？
   - 对角矩阵近似 $(g_p \in \mathbb{R}^3, g_R \in \mathbb{R}^3)$ 在自由空间 vs 紧配合接触（如 `Square` 方螺母套柱接触阶段雅可比突变）时的理论适用边界该如何诚实表述才能让控制背景审稿人（RSS/IROS）满意？

---

### 审查维度 3：新颖性定位与高危近邻防撞车评估（是否会被判 Incremental Repackaging？）
请对照包内 `novelty_audit_log.json` 中的 12 篇高重叠文献，特别是：
- **`DSAL` (`arXiv:2612.14443`, 2026-12)**：一阶动作空间 ODE 闭式监督一步连续动作学习（仅扰动 $a_s$，状态留在专家流形上，一阶衰减 $\int e^{-k\tau}\delta a_s d\tau \neq 0$ 有位姿静差）；
- **`PARS` (`arXiv:2609.33049`, ICLR'27 Withdrawn)**：离线本体状态扰动 + 屏蔽前缀损失释放早期自由度、仅锚定后缀；
- **`RRTC` (`OpenReview:ovv7oYCkNk`, ICLR'27 Sub #1087)**：沿专家轨迹做 1D 切向时间偏移离线合成伪跟踪误差；
- **`MSFM` (`arXiv:2609.35454`)**、**`A2A` (`arXiv:2602.07322`, RSS 2026)**、**`ESP` (`arXiv:2610.07696`)**、**`CCIL` (`arXiv:2310.12972`)**。

请尖锐评估：
1. 在这批密集近邻面前，`SA-DSAL` 的核心抓手（1 行离线 OLS 物理增益标定 + 双帧速度一致刚体 `SE(3)` 扰动 + 二阶临界阻尼零静差管专门赋能 `<1 ms` 一步连续解映射头，同时降边界急动度 `bJerk95` 并抗 100N 外力与异步延迟）**是否足够硬核、足以冲过 RSS 2027 或 ICML 2027 的创新性门槛**？
2. 审稿人最可能用哪一句负面评语攻击我们的 Novelty（例如“这只是把 DSAL 的一阶动作弹簧换成了带状态偏移的二阶 PD 弹簧”）？我们必须在理论分析或实验现象上补哪一个**非平凡洞察（non-trivial insight / theorem / counter-intuitive phenomenon）**才能彻底击碎“微增量 PD 换皮”质疑？（例如：`flow16_plus_sa_tube` 在多步随机流上反而掉点 `-12 pp` 而在一步解映射头上涨 `+16~+25 pp` 的机理定理？或者一阶指数管在速度+位置联合冲击下必然存在“零静差 vs 零急动度不可能三角”，唯有二阶临界阻尼核能同时闭合？）

---

### 审查维度 4：真双相机 RGB 闭环中的“视觉-本体模态不一致”隐患
在真双相机 RGB（`agentview` + `robot0_eye_in_hand` `84x84`）+ 双帧本体位姿（18D）闭环策略中，离线训练对 `60%` 样本扰动了本体 `SE(3)` 位姿 $(\delta p, \delta \theta)$，但**无法离线重渲染对应的 RGB 图像**（图像仍为原演示帧，另有 `40%` 样本图像与本体 100% 干净对齐）。
1. 这种“图像未变、本体微扰（`pos_sigma=2.5cm`）”在独立双相机 SpatialSoftmax 编码器下，审稿人会不会攻击“腕部相机图像里的物体相对位置没变，本体却变了，存在模态冲突（modality mismatch）”？
2. 为什么实测中它依然有效，或者在什么情况下会失效？我们在 Tier-2 RGB 实验中是否应该补一个极简消融或解释（例如对比“仅第三人称相机 + 本体” vs “双相机 + 本体”，或定量测量网络对本体扰动 vs 图像扰动的雅可比灵敏度分工：视觉提供物体全局位姿 $p_o$，本体提供高频末端位姿 $p_e$）？

---

### 审查维度 5：Tier-2 扩跑方案查漏补缺与最优目标顶会拍板
我们计划接下来用 `~4–6 GPUh`（单卡严格 FP32）跑完以下 Tier-2 组合：
1. **Suite A (`run_tier2_state_unet_suite.py`)**：`RoboMimic` (`Square-PH + Can-PH`, 200 demos, 3 holdout seeds, `n=300`/工况) 9 臂 × 3 工况（`R0` 50ms 延迟、`R1` 100N+8Nm 外力+100ms 延迟、`R2` `kp=80` 软阻抗失配+100ms 延迟）+ `0..250ms` 延迟相界 & `0..260N` 外力相界；
2. **Suite B**：真双相机 `84x84` RGB 闭环（独立 `agentview/wrist` SpatialSoftmax 编码器，去掉已证伪的 Visual Stop-Shortcut，含 `1D-CNN UNet+EMA Flow`、`ESP`、`DSAL`、`1st-order k=6`、`Ours`）× 3 holdout seeds (`n=300`/工况)；
3. **Suite C**：跨控制参数化（`Absolute SE(3) Pose Control` 绝对位姿控制模式，在 `PARS` 主场正面对比 `PARS`）+ 第 2 套公开 3D 跨套件基准（`Meta-World` Sawyer 紧配合套件 `assembly-v2, peg-insert-side-v2, pick-place-v2` 等，锁定完全相同的 `omega=6.0, p=0.60` 零调参）。

请你明确裁决：
1. **目标顶会最优排序**：该课题最适合主投 **`RSS 2027`**、**`ICML 2027 (Main)`** 还是 **`IROS 2027`**？为什么？
2. **启动 GPU 前必改清单**：在正式上卡运行 `run_tier2_state_unet_suite.py` 及后续 Suite B/C 之前，有哪些代码细节、基线设置、评估指标或数学修正**必须现在先改好再跑**（避免跑完返工）？
3. **最终裁决标签**：请明确给出 `[GO_BURN_GPU]`、`[REVISE_CODE_THEN_GO]` 或 `[STOP_FATAL_FLAW]`，并按 `P0（致命必改） / P1（显著提分） / P2（锦上添花）` 列出具体可执行修改项。
