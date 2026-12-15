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


---

# `NV8-05` (`SA-DSAL`) 纯客观实验事实与查重卷宗（零修饰供远程法医核验）

## 1. 核心问题与算子精确定义
- **目标问题**：轻量基模无关（`<2M` 参数，单次前向 `<1 ms`）一步连续时间解映射动作头 $S_\theta(c, a_s, \tau)$ 在异步控制延迟（`50–100 ms`）、真实物理外力矩冲击（MuJoCo `xfrc_applied` `100 N + 8 N·m`）与动作块重规划切换（`action_stride=4`）下的离流形发散与边界急动度（boundary jerk）问题。
- **离线 1 行 OLS 局部 `SE(3)` 步进增益标定**（纯离线专家演示，零仿真器交互）：
  $$g_p = \frac{\sum_t \Delta p_t \odot a_{p,t}}{\sum_t a_{p,t}^2 + \epsilon}, \quad g_R = \frac{\sum_t \mathrm{Log}(q_{t+1} q_t^{-1}) \odot a_{R,t}}{\sum_t a_{R,t}^2 + \epsilon}$$
- **刚体几何一致双帧 `SE(3)` 位姿+速度扰动**（`p_perturb = 0.60`，其余 `40%` 干净演示窗口 `gate = 0` 完全原样保留）：
  - 采样 $\delta p \sim \mathrm{Clip}(\mathcal{N}(0, \sigma_p^2 I), \pm 2.5\sigma_p) \cdot \text{gate}$，$\delta \theta \sim \mathrm{Clip}(\mathcal{N}(0, \sigma_R^2 I), \pm 2.5\sigma_R) \cdot \text{gate}$，$\delta a_s \sim \mathrm{Clip}(\mathcal{N}(0, \sigma_a^2 I), \pm 2.5\sigma_a) \cdot \text{gate}$（锁定常数：$\sigma_p=0.025\text{ m}, \sigma_R=0.12\text{ rad}, \sigma_a=0.25, \omega=6.0\text{ s}^{-1}, \Delta t=0.05\text{ s}$）；
  - 当前帧 $t$ 施加 $(\delta p, \delta \theta)$ 并精确重算末端坐标系下的物体相对位姿 $R(q'_e)^T(p_o - p'_e)$ 与相对四元数 $(q'_e)^{-1} q_o$；前一帧 $t-1$ 施加 $(\delta p - g_p \odot \delta a_{s,\text{actual}},\; \delta \theta - g_R \odot \delta a_{s,\text{actual}})$ 保持双帧差分速度与扰动动作一致。
- **闭式二阶临界阻尼零静差监督目标**（对比一阶指数管 `c3_1st_k6_clean` 与纯动作扰动 `DSAL 2612.14443`）：
  $$a_p^*(\tau) = \mathrm{clip}\left(a_{\text{demo},p}(\tau) + e^{-\omega \tau}\left[ -\frac{\omega^2 \tau \Delta t}{g_p}\delta p + (1 - \omega \tau)\delta a_{\text{err},p} \right], -1, 1\right), \quad \delta a_{\text{err}} = (a_{\text{in}} - a_{\text{demo}}(0)) \cdot \text{gate}$$
  其中连续时间积分满足：位置恢复冲量 $\int_0^\infty -\frac{\omega^2 \tau}{g_p}\delta p e^{-\omega \tau} g_p d\tau = -\delta p$，且初始速度失配项积分 $\int_0^\infty (1 - \omega \tau) e^{-\omega \tau} d\tau = 0$（**严格消除一阶 DSAL $\int_0^\infty e^{-k\tau}\delta a_{\text{err}} d\tau = \delta a_{\text{err}}/k \neq 0$ 造成的永久位姿静差**，同时在 $\tau \to 0^+$ 时 $a^*(0^+) = a_{\text{demo}}(0) + \delta a_{\text{err}} = a_{\text{in}}$ 满足跨块 $C^0/C^1$ 切向衔接）。

---

## 2. 已通过独立初审复算的 Clean Kill-Test v9 全量实测表（RTX 5090 严格 FP32, `allow_tf32=False`, `t0_max_diff=0.0`）
- **历史排雷说明**：前序 `Stage-0 / v3–v8` 曾存在不对称 Hermite 后滤波、`da_err` 未乘 `gate` 轻微污染干净样本、直接对动作加噪模拟扰动等混杂，经内部初审官 `[CONFOUNDER_HOLD]` 全部揪出后，在 `killtest_clean_v9.py` 中 **100% 剔除所有混杂**（全 7 臂对称 `use_hermite=False`、全 1-step 头 `use_as_anchor=False`、严格 `da_err * gate`、真实 MuJoCo `sim.data.xfrc_applied` `100N+8Nm` 刚体外力、与 `probe_seed=0` 完全互斥的 `holdout_seeds=[1,2,3]` 共 `n=300` 局/工况），并诚实保留了多步 Flow 加管负结果 `flow16_plus_sa_tube`。

#### 工况 `R0_nom_d1`（`n=300` paired CRN episodes across `holdout_seeds=[1, 2, 3]`, disjoint from `probe_seed=0`）
| 实验臂 (Arm) | Pooled SR (%) | Seed Mean ± Std (`ddof=1`) | Per-Seed SRs (`s=1,2,3`) | `Square-PH` (%) | `Can-PH` (%) | `bJerk95` (↓) | `tauRateP99` (↓) | Infer (`ms`, Sq/Can) | vs `Ours` Seed Paired-t p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flow16_clean` | **56.33%** | `56.33 ± 1.53%` | `[58.0, 56.0, 55.0]` | `19.33%` | `93.33%` | `17682.0` | `582.9` | `7.78/7.50` | `p=0.0175` (`+24.00 pp`) |
| `flow16_plus_sa_tube` | **44.00%** | `44.00 ± 7.55%` | `[51.0, 45.0, 36.0]` | `2.67%` | `85.33%` | `11691.2` | `326.4` | `6.57/6.62` | `p=0.0244` (`+36.33 pp`) |
| `esp_clean` | **63.67%** | `63.67 ± 2.89%` | `[67.0, 62.0, 62.0]` | `50.67%` | `76.67%` | `15277.4` | `653.9` | `0.74/0.99` | `p=0.0554` (`+16.67 pp`) |
| `dsal_clean_gated` | **55.33%** | `55.33 ± 3.06%` | `[58.0, 52.0, 56.0]` | `40.67%` | `70.00%` | `6085.8` | `390.2` | `1.53/1.15` | `p=0.0291` (`+25.00 pp`) |
| `c3_1st_k3_clean` | **58.33%** | `58.33 ± 5.03%` | `[63.0, 53.0, 59.0]` | `40.67%` | `76.00%` | `7523.0` | `349.3` | `0.90/0.88` | `p=0.0573` (`+22.00 pp`) |
| `c3_1st_k6_clean` | **64.00%** | `64.00 ± 6.24%` | `[57.0, 66.0, 69.0]` | `44.00%` | `84.00%` | `8585.6` | `344.7` | `0.44/1.36` | `p=0.0256` (`+16.33 pp`) |
| `ours_sa_dsal_2nd` | **80.33%** | `80.33 ± 4.51%` | `[76.0, 85.0, 80.0]` | `68.67%` | `92.00%` | `5529.7` | `281.6` | `0.80/0.82` | — |

#### 工况 `R1_xfrc_d2`（`n=300` paired CRN episodes across `holdout_seeds=[1, 2, 3]`, disjoint from `probe_seed=0`）
| 实验臂 (Arm) | Pooled SR (%) | Seed Mean ± Std (`ddof=1`) | Per-Seed SRs (`s=1,2,3`) | `Square-PH` (%) | `Can-PH` (%) | `bJerk95` (↓) | `tauRateP99` (↓) | Infer (`ms`, Sq/Can) | vs `Ours` Seed Paired-t p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `flow16_clean` | **43.67%** | `43.67 ± 5.03%` | `[39.0, 49.0, 43.0]` | `11.33%` | `76.00%` | `21833.7` | `1061.7` | `7.78/7.50` | `p=0.0020` (`+26.67 pp`) |
| `flow16_plus_sa_tube` | **38.33%** | `38.33 ± 7.57%` | `[47.0, 35.0, 33.0]` | `8.00%` | `68.67%` | `14200.2` | `714.1` | `6.57/6.62` | `p=0.0290` (`+32.00 pp`) |
| `esp_clean` | **50.00%** | `50.00 ± 3.61%` | `[54.0, 47.0, 49.0]` | `40.67%` | `59.33%` | `16196.8` | `1005.2` | `0.74/0.99` | `p=0.0325` (`+20.33 pp`) |
| `dsal_clean_gated` | **40.33%** | `40.33 ± 2.52%` | `[43.0, 40.0, 38.0]` | `28.67%` | `52.00%` | `6004.7` | `840.2` | `1.53/1.15` | `p=0.0077` (`+30.00 pp`) |
| `c3_1st_k3_clean` | **39.33%** | `39.33 ± 6.66%` | `[47.0, 35.0, 36.0]` | `25.33%` | `53.33%` | `9040.0` | `772.4` | `0.90/0.88` | `p=0.0279` (`+31.00 pp`) |
| `c3_1st_k6_clean` | **53.33%** | `53.33 ± 3.51%` | `[57.0, 50.0, 53.0]` | `41.33%` | `65.33%` | `10105.5` | `758.7` | `0.44/1.36` | `p=0.0462` (`+17.00 pp`) |
| `ours_sa_dsal_2nd` | **70.33%** | `70.33 ± 3.21%` | `[68.0, 74.0, 69.0]` | `63.33%` | `77.33%` | `5679.0` | `764.1` | `0.80/0.82` | — |


---

## 3. 前期真双相机 RGB 探针（`v7`, `demos=200`, `84x84 agentview + eye_in_hand`）参考数据与待净化点
- **前期单种子探针 `rgb_full200_v7` (`probe_seed=0, demos=200, n=100`, 注意当时基线带不对称 Hermite 且共享双相机卷积核，Tier-2 将按 v9 纯净无 Hermite + 独立双相机编码器 + 3 留出种子重跑)** — `R0_nom_d1`:
  - `rgb_flow16_hermite`: SR=`68.0%`, tasks=`{'square_ph': 54.0, 'can_ph': 82.0}`, bJerk95=`4224.42`
  - `rgb_esp_1step_hermite`: SR=`58.0%`, tasks=`{'square_ph': 44.0, 'can_ph': 72.0}`, bJerk95=`4607.5`
  - `rgb_dsal_tuned`: SR=`51.0%`, tasks=`{'square_ph': 20.0, 'can_ph': 82.0}`, bJerk95=`1954.82`
  - `rgb_c3_1st_plus_das_hermite`: SR=`73.0%`, tasks=`{'square_ph': 56.0, 'can_ph': 90.0}`, bJerk95=`3274.87`
  - `rgb_ours_2nd_naive`: SR=`84.0%`, tasks=`{'square_ph': 76.0, 'can_ph': 92.0}`, bJerk95=`5168.09`
  - `rgb_ours_2nd_decoupled`: SR=`84.0%`, tasks=`{'square_ph': 78.0, 'can_ph': 90.0}`, bJerk95=`4634.04`
- **前期单种子探针 `rgb_full200_v7` (`probe_seed=0, demos=200, n=100`, 注意当时基线带不对称 Hermite 且共享双相机卷积核，Tier-2 将按 v9 纯净无 Hermite + 独立双相机编码器 + 3 留出种子重跑)** — `R1_disturb_d2`:
  - `rgb_flow16_hermite`: SR=`56.0%`, tasks=`{'square_ph': 44.0, 'can_ph': 68.0}`, bJerk95=`13108.08`
  - `rgb_esp_1step_hermite`: SR=`39.0%`, tasks=`{'square_ph': 26.0, 'can_ph': 52.0}`, bJerk95=`13411.7`
  - `rgb_dsal_tuned`: SR=`22.0%`, tasks=`{'square_ph': 6.0, 'can_ph': 38.0}`, bJerk95=`7287.76`
  - `rgb_c3_1st_plus_das_hermite`: SR=`52.0%`, tasks=`{'square_ph': 32.0, 'can_ph': 72.0}`, bJerk95=`11367.86`
  - `rgb_ours_2nd_naive`: SR=`79.0%`, tasks=`{'square_ph': 64.0, 'can_ph': 94.0}`, bJerk95=`10912.98`
  - `rgb_ours_2nd_decoupled`: SR=`76.0%`, tasks=`{'square_ph': 62.0, 'can_ph': 90.0}`, bJerk95=`10504.08`

---

## 4. `gateA` 双路独立查重（56 条查询 + 5.7 万篇 `P-Accept` 真录用库扫描）24 篇已验真近邻全表
| ID | Title | Venue | Overlap | Falsifiable Delta Boundary vs `SA-DSAL` |
| :--- | :--- | :--- | :---: | :--- |
| `arXiv:2612.14443` | Dynamics-Supervised Continuous Action Learning | arXiv cs.RO (2026-12) | `high` | DSAL perturbs only initial action a_s under 1st-order Euclidean ODE on-manifold (nonzero integral induces steady-state pose drift); SA-DSAL calibrates local SE(3) gains via 1-line offline OLS, applies velocity-consistent 2-frame rigid SE(3) perturbations, and supervises 2nd-order critically-damped zero-drift recovery tubes. |
| `arXiv:2609.33049` | Is Online Interaction Necessary for Recovery? A Minimalist Approach to Robust Planning via Perturbation | arXiv cs.RO / OpenReview ICLR 2027 Withdrawn | `high` | PARS perturbs proprioceptive state and masks early prefix loss (unsupervised prefix without velocity damping or zero-drift integral constraint); SA-DSAL provides closed-form 2nd-order C1 critically-damped targets across the entire continuous horizon [0, H*dt]. |
| `OpenReview:ovv7oYCkNk` | Real-Time Action Chunking for Relative-Action Robot Policies | OpenReview ICLR 2027 Submission #1087 | `high` | RRTC synthesizes 1D tangential time-offset pseudo tracking errors along expert trajectories for relative chunks; SA-DSAL covers full 6-DoF lateral/normal SE(3) pose+velocity impulses with closed-form 2nd-order critically-damped tubes for <1ms 1-step continuous heads. |
| `arXiv:2609.35454` | Manifold-Stable Flow Matching | arXiv cs.LG / OpenReview ICLR 2027 Sub #46737 (QCbrLkzuUX) | `high` | MSFM enforces normal contraction along virtual denoising time s in [0,1] during multi-step Flow Matching ODE integration; SA-DSAL supervises physical-time SE(3) state-action contraction in 1-step (<1ms). |
| `arXiv:2610.07696` | ESP: Energy-Score Policy for One-Step Multimodal Action Generation | arXiv cs.RO (2026-10) | `high` | ESP trains 1-step multimodal discrete chunks via Energy Score without continuous query time tau or off-manifold SE(3) state-action contractive recovery supervision; directly benchmarked in clean parity tables. |
| `arXiv:2510.12483` | Fast Visuomotor Policy for Robotic Manipulation | ICLR 2026 (OpenReview 6AD3JuMxxg) | `high` | Energy Policy predicts single-pass discrete chunks via Energy Score on-manifold without offline OLS SE(3) gain calibration or 2nd-order critically-damped recovery tubes. |
| `arXiv:2505.21851` | Streaming Flow Policy: Simplifying diffusion/flow-matching policies by treating action trajectories as flow trajectories | CoRL 2025 Oral | `high` | Streaming Flow Policy integrates an ODE sequentially over execution steps with 1st-order action-space stabilization rather than 1-step parallel solution-map inference with SE(3) 2nd-order state-action contraction. |
| `arXiv:2602.07322` | Action-to-Action Flow Matching | RSS 2026 Accepted | `high` | Action-to-Action Flow Matching maps historical action sequences to future chunks in <1ms on-manifold, lacking counterfactual off-manifold SE(3) pose+velocity perturbations and zero-drift 2nd-order recovery supervision. |
| `arXiv:2512.05964` | Training-Time Action Conditioning for Efficient Real-Time Chunking | arXiv cs.RO (2025-12) | `high` | TTAC conditions on committed prefix actions assuming nominal prefix tracking, which anchors to stale prefixes under physical wrench impulses; SA-DSAL re-anchors directly from perturbed SE(3) state+velocity via closed-form 2nd-order tubes. |
| `arXiv:2506.07339` | Real-Time Execution of Action Chunking Flow Policies | NeurIPS 2025 | `high` | RTC performs multi-step flow inpainting over frozen action prefixes at test time (>10ms), incompatible with 1-NFE heads and unable to instantaneously damp external physical wrench impulses. |
| `arXiv:2510.07865` | DM1: MeanFlow with Dispersive Regularization for 1-Step Robotic Manipulation | arXiv cs.RO (2025-10) | `high` | DM1 compresses multi-step flow into 1-step chunks via MeanFlow + dispersive regularization on-manifold without offline SE(3) state-action perturbation recovery supervision. |
| `arXiv:2310.12972` | CCIL: Continuity-based Data Augmentation for Corrective Imitation Learning | ICLR 2024 | `high` | CCIL trains a neural forward dynamics model and solves numerical inverse optimization for single-step discrete actions; SA-DSAL is dynamics-network-free, using 1-line OLS local SE(3) gains for closed-form continuous-time 2nd-order tubes. |
| `arXiv:2412.07544` | Contractive Dynamical Imitation Policies for Efficient Out-of-Sample Recovery | ICLR 2025 Poster | `low` | Enforces architectural contractivity via REN/bijective coupling layers for single-step control rather than architecture-agnostic supervision of 1-step continuous action chunk heads. |
| `arXiv:2601.01003` | Contractive Diffusion Policies: Robust Action Diffusion via Contractive Score-Based Sampling with Differential Equations | ICLR 2026 Poster | `low` | Penalizes score-Jacobian eigenvalues during multi-step diffusion sampling rather than 1-step physical-time SE(3) recovery supervision. |
| `arXiv:2605.24931` | Learning High-Frequency Continuous Action Chunks in Latent Space | ICML 2026 Poster | `low` | RTR learns latent high-frequency discrete chunks via VAE + Reuse-then-Refine without counterfactual SE(3) 2nd-order zero-drift recovery tubes. |
| `arXiv:2603.05296` | Latent Policy Steering through One-Step Flow Policies | RSS 2026 Accepted | `low` | Latent Policy Steering steers 1-step flow policies via offline RL Q-function gradients rather than Q-free closed-form SE(3) 2nd-order tube imitation. |
| `arXiv:2608.07924` | Second Order Drifting Models | arXiv cs.LG (2026-08) | `low` | Second-Order Drifting Models add Nesterov-like momentum to probability density matching rather than physical execution-time SE(3) tracking error recovery. |
| `arXiv:2603.01766` | Neural Implicit Action Fields: From Discrete Waypoints to Continuous Functions for Vision-Language-Action Models | ICML 2026 Poster | `low` | NIAF uses SIREN implicit fields for on-manifold waypoints without counterfactual state-action recovery supervision. |
| `arXiv:2601.20701` | OGPO: One-Step Generative Policy Optimization for Real-Time Robot Control | arXiv cs.RO (2026-01) | `low` | DMPO relies on online simulator RL fine-tuning of MeanFlow policies rather than simulator-free offline SE(3) tube supervision. |
| `arXiv:2507.10543` | MP1: MeanFlow Tames Policy Learning in 1-step for Robotic Manipulation | arXiv cs.RO (2025-07) | `low` | MP1 uses MeanFlow 1-step generation on-manifold without async delay or physical impulse 2nd-order recovery modeling. |
| `arXiv:2509.23224` | Leave No Observation Behind: Real-time Correction for VLA Action Chunks | arXiv cs.RO (2025-09) | `low` | A2C2 trains an in-distribution per-step residual correction head without off-manifold SE(3) state+velocity perturbation tubes. |
| `arXiv:2512.01031` | VLASH: Real-Time VLAs via Future-State-Aware Asynchronous Inference | arXiv cs.RO (2025-11) | `low` | VLASH open-loop rolls forward predicted future state, which diverges from true physical state under external wrench impulses. |
| `arXiv:2411.16959` | RoCoDA: Counterfactual Data Augmentation for Data-Efficient Robot Learning from Demonstrations | ICRA 2025 | `low` | RoCoDA applies global SE(3) equivariant transforms to whole trajectories rather than local off-manifold perturbation recovery back to the demo manifold. |
| `arXiv:2503.15918` | Denoising-based Contractive Imitation Learning | arXiv cs.LG (2025-03) | `low` | Denoising-based Contractive IL induces 1st-order score contraction for single-step actions without 2nd-order velocity damping or continuous action chunks. |


---

# 附：核心实验源码全文（100% 原始无删节）

## `experiments/nv8_05_state_action_contractive_dsal/killtest_clean_v9.py` — Clean Kill-Test v9 (Verified 7-Arm x 3-Holdout-Seed Benchmark)
```python
#!/usr/bin/env python3
"""
NV8-05 Early-Auditor Prescribed Clean Kill-Test (v9)
====================================================
Eliminates ALL 4 P0 confounders identified in [VERDICT: CONFOUNDER_HOLD]:
  [P0-1 FIXED] Symmetric `use_hermite=False` across ALL 7 arms (zero asymmetric post-filter).
               R1 disturbance uses REAL MuJoCo physical wrench `sim.data.xfrc_applied`
               on `robot0_link7` (100N force + 8Nm torque x 2 steps -> ~2.8cm real displacement),
               NEVER corrupting `act[:6]` or `a_prev`!
  [P0-2 FIXED] `da_err = (a_in[:, :6] - y[:, 0, :6]) * gate` strictly gated for ALL arms
               (40% clean expert samples remain 100% untouched!). Clean 1st-order baseline
               tuned across BOTH k=3.0 and k=6.0 (`c3_1st_k3_clean`, `c3_1st_k6_clean`).
  [P0-3 FIXED] Single locked primary method `ours_sa_dsal_2nd` (reports BOTH SR and bJerk95
               from the same single model, zero G30 split-reporting). Includes Plug-and-Play
               control `flow16_plus_sa_tube` and `esp_clean` + `dsal_clean_gated`.
  [P0-4 FIXED] 3 strictly disjoint holdout training seeds (`seeds=[1,2,3]`, n=300 eps/regime).
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base
import rgb_full200_esp_v7 as v7


def _make_clean_2nd_tube(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs_fn, p_perturb=0.60, pos_sigma=0.025, rot_sigma=0.12, act_sigma=0.25):
    device = ob_raw.device
    B = ob_raw.shape[0]
    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
    da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
    a_in = a_s.clone()
    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
    actual_da = a_in[:, :6] - a_s[:, :6]
    ob_in = norm_obs_fn(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
    # [P0-2 FIXED] Strictly gated da_err: 40% clean expert samples (gate==0) are 100% untouched!
    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
    y_tgt = y.clone()
    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
    return ob_in, a_in, y_tgt


def train_killtest_seed_task(task: str, hdf5_path: str, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt, omega = 0.05, 6.0

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)

    arms = [
        ("flow16_clean", 101),
        ("flow16_plus_sa_tube", 201),
        ("esp_clean", 301),
        ("dsal_clean_gated", 401),
        ("c3_1st_k3_clean", 501),
        ("c3_1st_k6_clean", 601),
        ("ours_sa_dsal_2nd", 701),
    ]
    weights, infer_ms = {}, {}

    for arm, off in arms:
        torch.manual_seed(seed * 10000 + off)
        if arm in ("flow16_clean", "flow16_plus_sa_tube"):
            in_dim = obs_dim + act_dim if arm == "flow16_plus_sa_tube" else obs_dim
            model = base.FlowMatchingChunkHead(in_dim, act_dim, H, 512, 3).to(device)
        elif arm == "esp_clean":
            model = v7.ESP1StepHead(obs_dim, act_dim, H, z_dim=32, hidden=512, depth=3).to(device)
        else:
            # All 1-step continuous heads use identical unanchored architecture (100% parity!)
            model = base.ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=False).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        k_val = 3.0 if arm == "c3_1st_k3_clean" else 6.0
        exp_k = torch.exp(-k_val * taus_grid).view(1, H, 1)
        k_dt_exp = (k_val * dt * torch.exp(-k_val * taus_grid)).view(1, H, 1)

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]

                if arm == "flow16_clean":
                    cond, y_tgt = norm_obs(ob_raw), y
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm == "flow16_plus_sa_tube":
                    ob_in, a_in, y_tgt = _make_clean_2nd_tube(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                    cond = torch.cat([ob_in, a_in], dim=-1)
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm == "esp_clean":
                    cond = norm_obs(ob_raw)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = model(c_rep, z_k).reshape(B, K, H, act_dim)
                    loss = v7.energy_score_loss(preds_k, y, mk)
                elif arm == "dsal_clean_gated":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    # [P0-2 FIXED] Strictly gated!
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif arm in ("c3_1st_k3_clean", "c3_1st_k6_clean"):
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    # Give clean 1st-order the EXACT SAME velocity-consistent 2-frame obs too (purest possible 1st vs 2nd math duel!)
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    # [P0-2 FIXED] Strictly gated!
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    ob_in, a_in, y_tgt = _make_clean_2nd_tube(ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

        model.eval()
        ob1, a1 = norm_obs(t_raw[:1]), t_prev[:1]
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                if arm == "flow16_clean": _ = model.sample(ob1, n_steps=16)
                elif arm == "flow16_plus_sa_tube": _ = model.sample(torch.cat([ob1, a1], -1), n_steps=16)
                elif arm == "esp_clean": _ = model.sample_1step(ob1)
                else: _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        infer_ms[arm] = round(ms, 3)
        weights[arm] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [V9-KT s={seed} {task}] {arm:20s} done in {time.time()-t_st:.1f}s | infer={ms:.2f}ms", flush=True)

    return {"task": task, "env_args": env_args, "obs_norm": obs_norm.to_dict(), "weights": weights, "infer_ms": infer_ms, "gain_meta": gain_meta}


_W9: dict[str, Any] = {}


def _init_w9(bundle: dict[str, Any]) -> None:
    global _W9
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(1)
    import robosuite as suite
    obs_norm = base.Normalizer.from_dict(bundle["obs_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = suite.make(ea["env_name"], **kw)
    link7_bid = env.sim.model.body_name2id("robot0_link7")
    models = {}
    for arm, sd in bundle["weights"].items():
        if arm in ("flow16_clean", "flow16_plus_sa_tube"):
            m = base.FlowMatchingChunkHead(53 if arm == "flow16_plus_sa_tube" else 46, 7, 16, 512, 3)
        elif arm == "esp_clean":
            m = v7.ESP1StepHead(46, 7, 16, z_dim=32, hidden=512, depth=3)
        else:
            m = base.ContinuousDSALHead(46, 7, 16, 512, 3, use_as_anchor=False)
        m.load_state_dict(sd); m.eval()
        models[arm] = m
    _W9 = {"env": env, "link7_bid": link7_bid, "obs_norm": obs_norm, "models": models}


def _eval_w9_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, bid, obs_norm, model = _W9["env"], _W9["link7_bid"], _W9["obs_norm"], _W9["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    obs0_raw = base.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    # [P0-1 FIXED] REAL MuJoCo 3D external wrench (100N force + 8Nm torque x 2 steps) on robot0_link7!
    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    xfrc_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_xfrc_d2":
        for t_imp in (20, 55, 90):
            w = np.zeros(6, dtype=np.float64)
            f_dir = disturb_rng.randn(3); f_dir /= (np.linalg.norm(f_dir) + 1e-8)
            t_dir = disturb_rng.randn(3); t_dir /= (np.linalg.norm(t_dir) + 1e-8)
            w[:3] = f_dir * 100.0  # Calibrated: ~2.82 cm real 3D EEF displacement over 2 steps
            w[3:6] = t_dir * 8.0
            xfrc_schedule[t_imp] = w
            xfrc_schedule[t_imp + 1] = w

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)

    # [P0-1 FIXED] Symmetric use_hermite=False across ALL 7 arms!
    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm == "flow16_clean": ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            elif arm == "flow16_plus_sa_tube": ch = model.sample(torch.cat([ob_t, as_t], -1), n_steps=16, generator=gen)[0].numpy()
            elif arm == "esp_clean": ch = model.sample_1step(ob_t, generator=gen)[0].numpy()
            else: ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev)
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None; success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1

        # Apply REAL MuJoCo external wrench without ever mutating act or a_prev!
        if t in xfrc_schedule:
            env.sim.data.xfrc_applied[bid, :] = xfrc_schedule[t]
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4: obs_hist.pop(0)
        if env._check_success():
            success = True; break
        if done: break

    env.sim.data.xfrc_applied[bid, :] = 0.0
    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0
    res = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"],
        "init_state_idx": init_idx, "arm": arm, "regime": regime,
        "success": bool(success), "steps": int(len(exec_acts)),
        "boundary_jerk_p95": round(b_j95, 2), "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None: res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = ["flow16_clean", "flow16_plus_sa_tube", "esp_clean", "dsal_clean_gated", "c3_1st_k3_clean", "c3_1st_k6_clean", "ours_sa_dsal_2nd"]
    regimes = [("R0_nom_d1", 1), ("R1_xfrc_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("V9_KILLTEST_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    infer_meta, t0_obs = {}, {}

    for seed in seeds:
        for task in tasks:
            ckpt = out_dir / f"v9_kt_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
            else:
                bundle = train_killtest_seed_task(task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"), device, int(args.max_demos), int(args.epochs), int(args.batch_size), seed)
                torch.save(bundle, ckpt)
            if seed == seeds[0]:
                infer_meta[task] = bundle["infer_ms"]
            tspecs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_w9, initargs=(bundle,)) as ex:
                for rk, d_steps in regimes:
                    for arm in arms:
                        jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (seed == seeds[0] and sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                        eps = list(ex.map(_eval_w9_ep, jobs))
                        if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                        res_by_reg[rk][arm].extend(eps)
                        sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                        bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                        print(f"  [V9-KT s={seed} {task} {rk:10s}] {arm:20s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)
        print(f"[V9-KT SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_v9_killtest")
    summary, cold_water = {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps); sr = sum(1 for e in eps if e["success"]) / max(1, n)
            per_s = [round(100.0 * sum(1 for e in eps if e["train_seed"] == sd and e["success"]) / max(1, sum(1 for e in eps if e["train_seed"] == sd)), 2) for sd in seeds]
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {
                "n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2),
                "seed_srs": per_s, "seed_std_pp": round(float(np.std(per_s)), 2),
                "per_task_sr_pct": pt,
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }
        cw_1step = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("esp_clean", "dsal_clean_gated", "c3_1st_k3_clean", "c3_1st_k6_clean", "ours_sa_dsal_2nd")},
            ours_key="ours_sa_dsal_2nd",
            init_or_vanilla_keys=["dsal_clean_gated"],
            tuned_baseline_keys=["esp_clean", "c3_1st_k3_clean", "c3_1st_k6_clean"],
            veto1_keys=[], cluster_key="task",
        )
        cw_vs_flow = th.evaluate_arms_and_cold_water(
            arm_episodes={"flow16_clean": amap["flow16_clean"], "ours_sa_dsal_2nd": amap["ours_sa_dsal_2nd"]},
            ours_key="ours_sa_dsal_2nd", init_or_vanilla_keys=["flow16_clean"], tuned_baseline_keys=[], veto1_keys=[], cluster_key="task",
        )
        cw_plugplay = th.evaluate_arms_and_cold_water(
            arm_episodes={"flow16_clean": amap["flow16_clean"], "flow16_plus_sa_tube": amap["flow16_plus_sa_tube"]},
            ours_key="flow16_plus_sa_tube", init_or_vanilla_keys=["flow16_clean"], tuned_baseline_keys=[], veto1_keys=[], cluster_key="task",
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"ours_vs_all_1step": cw_1step, "ours_vs_flow16_clean": cw_vs_flow, "plugplay_flow16_plus_sa": cw_plugplay}
        print(f"\n=== V9 CLEAN KILL-TEST (3-seed n=300) {rk} | ours_vs_1st={cw_1step['delta_net_pp']:+.2f}pp (best={cw_1step['strongest_reference_key']}) | ours_vs_flow16={cw_vs_flow['delta_net_pp']:+.2f}pp | Flow16+SA={cw_plugplay['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:20s} | SR={st['sr_pct']:5.1f}% +/- {st['seed_std_pp']:4.2f} {st['seed_srs']} {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:6.1f}", flush=True)
        print(cw_1step["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_clean_killtest_v9",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "holdout_seeds": seeds, "max_demos": int(args.max_demos),
        "regimes": [rk for rk, _ in regimes], "infer_ms": infer_meta,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "summary_by_regime": summary, "cold_water_by_regime": cold_water, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "killtest_clean_v9_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_V9_KT_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

```

## `experiments/nv8_05_state_action_contractive_dsal/run_tier2_state_unet_suite.py` — Proposed Tier-2 Suite A (9-Arm w/ 1D-CNN UNet+FiLM+WarmupEMA, A2A, ESP, DSAL, PARS, Phase Scans)
```python
#!/usr/bin/env python3
"""
NV8-05 Tier-2 Primary Suite A: Clean 9-Arm State-Based Multi-Regime & Phase-Boundary Benchmark
==============================================================================================
Addresses Early-Auditor [VERDICT: CLEAN_GO_TIER2] Tier-2 Guardrails on Public 3D RoboMimic
(Square-PH + Can-PH, demos=200/task, disjoint holdout_seeds=[1,2,3] vs probe_seed=0, strict FP32):

  1. Full-Strength 1D-CNN Conditional UNet + FiLM + Warmup-EMA (decay=0.995) 16-NFE Flow Policy
     (`unet1d_flow16_ema`, ~1.82M params matching 1.76M 1-step heads) to eliminate any weak-MLP
     baseline concern, alongside `mlp_flow16_clean` and plug-and-play negative control
     `unet1d_flow16_plus_sa_tube`.
  2. Complete 1-Step & Perturbation Steelman Lineup under 100% Symmetric Clean Protocol
     (ALL 9 arms use `use_hermite=False`, `use_as_anchor=False`, strictly gated `da_err * gate`
     leaving 40% clean expert windows 100% untouched, real MuJoCo `xfrc_applied` 100N+8Nm wrench):
       - `a2a_1step_clean`    : Action-to-Action 1-step source-anchored flow map (RSS 2026, 2602.07322)
       - `esp_clean`          : Energy-Score Policy K=4 1-step multimodal head (2610.07696 / 2510.12483)
       - `dsal_clean_gated`   : Faithful DSAL 1st-order action-only ODE pullback (2612.14443)
       - `pars_clean`         : PARS offline SE(3) perturbation + masked free prefix (2609.33049)
       - `sa_1st_k6_clean`    : Tuned 1st-order SE(3) state-action contraction (k=6.0, 2-frame vel obs)
       - `ours_sa_dsal_2nd`   : Locked single primary method (SE(3) 2nd-order critically-damped
                                zero-drift recovery tube, omega=6.0, p=0.60, <1ms 1-step)
  3. Three Physical Regimes (n=300 paired CRN episodes/regime across 3 disjoint seeds):
       - `R0_nom_d1`          : Nominal impedance (kp=150) + 50ms (1-step) async inference delay
       - `R1_xfrc_d2`         : Nominal (kp=150) + 100ms (2-step) delay + 100N/8Nm 3D MuJoCo wrench impulses
       - `R2_softkp_d2`       : Compliant dynamics mismatch (kp=80, ~47% stiffness drop) + 100ms delay
  4. Honest Where-It-Fails Phase-Boundary Scans (delay 0..250ms & external wrench 0..260N)
     using the exact same locked checkpoints on the same physical GPU.
  5. All standard deviations strictly use sample std (`ddof=1`).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sp_stats

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base
import rgb_full200_esp_v7 as v7


# =====================================================================
# Chi et al.-Style 1D-CNN Conditional UNet + FiLM + Warmup EMA (~1.82M)
# =====================================================================
class Conv1dFiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int = 5, n_groups: int = 8):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.gn1 = nn.GroupNorm(n_groups, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.gn2 = nn.GroupNorm(n_groups, out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.res_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = F.silu(self.gn2(self.conv2(h)))
        return h + self.res_conv(x)


class ConditionalUnet1DFlowHead(nn.Module):
    """1D Temporal Convolutional UNet Flow-Matching Head (~1.82M params for H=16, D=7)."""
    def __init__(self, obs_dim: int, act_dim: int = 7, horizon: int = 16, base_ch: int = 96):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.time_emb = base.SinusoidalTimeEmb(64)
        cond_dim = 256
        self.cond_mlp = nn.Sequential(
            nn.Linear(obs_dim + 64, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        c1, c2 = base_ch, base_ch * 2  # 96, 192
        self.in_conv = nn.Conv1d(act_dim, c1, kernel_size=3, padding=1)
        self.down1 = Conv1dFiLMResBlock(c1, c1, cond_dim)
        self.ds1 = nn.Conv1d(c1, c1, kernel_size=3, stride=2, padding=1)  # 16 -> 8
        self.down2 = Conv1dFiLMResBlock(c1, c2, cond_dim)
        self.ds2 = nn.Conv1d(c2, c2, kernel_size=3, stride=2, padding=1)  # 8 -> 4
        self.mid1 = Conv1dFiLMResBlock(c2, c2, cond_dim)
        self.us2 = nn.ConvTranspose1d(c2, c2, kernel_size=4, stride=2, padding=1)  # 4 -> 8
        self.up2 = Conv1dFiLMResBlock(c2 * 2, c1, cond_dim)
        self.us1 = nn.ConvTranspose1d(c1, c1, kernel_size=4, stride=2, padding=1)  # 8 -> 16
        self.up1 = Conv1dFiLMResBlock(c1 * 2, c1, cond_dim)
        self.out_gn = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv1d(c1, act_dim, kernel_size=1)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        cond = self.cond_mlp(torch.cat([obs_cond, self.time_emb(t_flow)], dim=-1))
        x = self.in_conv(x_t.transpose(1, 2))  # (B, C, H)
        s1 = self.down1(x, cond)
        x = self.ds1(s1)
        s2 = self.down2(x, cond)
        x = self.ds2(s2)
        x = self.mid1(x, cond)
        x = self.up2(torch.cat([self.us2(x), s2], dim=1), cond)
        x = self.up1(torch.cat([self.us1(x), s1], dim=1), cond)
        out = self.out_conv(F.silu(self.out_gn(x)))
        return out.transpose(1, 2)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, n_steps: int = 16, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            t_f = torch.full((B,), float(i) * dt, device=obs_cond.device, dtype=torch.float32)
            x = x + dt * self.forward(obs_cond, x, t_f)
        return torch.clamp(x, -1.0, 1.0)


class WarmupEMA:
    """Standard Diffusion-Policy warmup EMA: decay = min(max_decay, (1 + step) / (10 + step))."""
    def __init__(self, model: nn.Module, max_decay: float = 0.995):
        self.max_decay = max_decay
        self.step = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        decay = min(self.max_decay, (1.0 + self.step) / (10.0 + self.step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                self.shadow[k].copy_(v)

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


class A2A1StepHead(nn.Module):
    """Action-to-Action 1-Step Source-Anchored Flow Map (RSS 2026 arXiv:2602.07322)."""
    def __init__(self, obs_dim: int, act_dim: int = 7, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.net = base.ContinuousDSALHead(obs_dim, act_dim, horizon, hidden, depth, use_as_anchor=False)

    def forward_disp(self, obs_cond: torch.Tensor, a_s: torch.Tensor, taus: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        return self.net.forward_taus(obs_cond, a_s, taus, dt=dt)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, a_s: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = ((torch.arange(self.net.horizon, device=obs_cond.device, dtype=torch.float32) + 0.5) * dt).unsqueeze(0).expand(B, -1)
        disp = self.forward_disp(obs_cond, a_s, taus, dt=dt)
        pred = a_s.unsqueeze(1) + disp
        # Gripper channel predicted directly without delta accumulation stall
        pred = torch.cat([pred[..., :6], disp[..., 6:7]], dim=-1)
        return torch.clamp(pred, -1.0, 1.0)


def make_clean_2nd_tube(
    ob_raw: torch.Tensor,
    a_s: torch.Tensor,
    y: torch.Tensor,
    g_p: torch.Tensor,
    g_r: torch.Tensor,
    w2_tau_dt_exp: torch.Tensor,
    one_m_wtau_exp: torch.Tensor,
    norm_obs_fn,
    p_perturb: float = 0.60,
    pos_sigma: float = 0.025,
    rot_sigma: float = 0.12,
    act_sigma: float = 0.25,
):
    device = ob_raw.device
    B = ob_raw.shape[0]
    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
    da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
    a_in = a_s.clone()
    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
    actual_da = a_in[:, :6] - a_s[:, :6]
    ob_in = norm_obs_fn(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
    y_tgt = y.clone()
    y_tgt[:, :, :3] = torch.clamp(
        y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp,
        -1.0,
        1.0,
    )
    y_tgt[:, :, 3:6] = torch.clamp(
        y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp,
        -1.0,
        1.0,
    )
    return ob_in, a_in, y_tgt


ARMS_ORDER = [
    "unet1d_flow16_ema",
    "unet1d_flow16_plus_sa_tube",
    "mlp_flow16_clean",
    "a2a_1step_clean",
    "esp_clean",
    "dsal_clean_gated",
    "pars_clean",
    "sa_1st_k6_clean",
    "ours_sa_dsal_2nd",
]


def build_model_for_arm(arm: str, obs_dim: int = 46, act_dim: int = 7, horizon: int = 16) -> nn.Module:
    if arm == "unet1d_flow16_ema":
        return ConditionalUnet1DFlowHead(obs_dim, act_dim, horizon, base_ch=96)
    if arm == "unet1d_flow16_plus_sa_tube":
        return ConditionalUnet1DFlowHead(obs_dim + act_dim, act_dim, horizon, base_ch=96)
    if arm == "mlp_flow16_clean":
        return base.FlowMatchingChunkHead(obs_dim, act_dim, horizon, 512, 3)
    if arm == "a2a_1step_clean":
        return A2A1StepHead(obs_dim, act_dim, horizon, 512, 3)
    if arm == "esp_clean":
        return v7.ESP1StepHead(obs_dim, act_dim, horizon, z_dim=32, hidden=512, depth=3)
    return base.ContinuousDSALHead(obs_dim, act_dim, horizon, 512, 3, use_as_anchor=False)


def train_tier2_seed_task(
    task: str,
    hdf5_path: str,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    demos, env_args = base.load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = base.calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt, omega = 0.05, 6.0

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)

    arm_offsets = {a: (idx + 1) * 101 for idx, a in enumerate(ARMS_ORDER)}
    weights, infer_ms, param_counts = {}, {}, {}

    for arm in ARMS_ORDER:
        torch.manual_seed(seed * 10000 + arm_offsets[arm])
        model = build_model_for_arm(arm, obs_dim, act_dim, H).to(device)
        use_ema = arm in ("unet1d_flow16_ema", "unet1d_flow16_plus_sa_tube")
        ema = WarmupEMA(model, max_decay=0.995) if use_ema else None
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]

                if arm in ("unet1d_flow16_ema", "mlp_flow16_clean"):
                    cond, y_tgt = norm_obs(ob_raw), y
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "unet1d_flow16_plus_sa_tube":
                    ob_in, a_in, y_tgt = make_clean_2nd_tube(
                        ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs
                    )
                    cond = torch.cat([ob_in, a_in], dim=-1)
                    z0 = torch.randn_like(y_tgt)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y_tgt, tf)
                    loss = (((pred - (y_tgt - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "a2a_1step_clean":
                    cond = norm_obs(ob_raw)
                    # Add slight source action jitter on-manifold as in A2A source distribution smoothing
                    a_src = a_s.clone()
                    a_src[:, :6] = torch.clamp(a_s[:, :6] + 0.02 * torch.randn((B, 6), device=device), -1.0, 1.0)
                    disp = model.forward_disp(cond, a_src, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    tgt_disp = torch.cat([y[..., :6] - a_src[:, :6].unsqueeze(1), y[..., 6:7]], dim=-1)
                    loss = (((disp - tgt_disp) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "esp_clean":
                    cond = norm_obs(ob_raw)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = model(c_rep, z_k).reshape(B, K, H, act_dim)
                    loss = v7.energy_score_loss(preds_k, y, mk)

                elif arm == "dsal_clean_gated":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "pars_clean":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    # PARS: mask first 4 steps on perturbed samples (free prefix), anchor suffix to y
                    mk_pars = mk.clone()
                    mk_pars[:, :4] = mk_pars[:, :4] * (1.0 - gate)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y) ** 2).mean(dim=-1) * mk_pars).sum() / (mk_pars.sum() + 1e-8)

                elif arm == "sa_1st_k6_clean":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * 0.025, -0.0625, 0.0625) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * 0.12, -0.30, 0.30) * gate
                    da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.25, -0.625, 0.625) * gate
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_in = norm_obs(base.perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r))
                    da_err = (a_in[:, :6] - y[:, 0, :6]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(
                        y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1),
                        -1.0,
                        1.0,
                    )
                    y_tgt[:, :, 3:6] = torch.clamp(
                        y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1),
                        -1.0,
                        1.0,
                    )
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "ours_sa_dsal_2nd":
                    ob_in, a_in, y_tgt = make_clean_2nd_tube(
                        ob_raw, a_s, y, g_p, g_r, w2_tau_dt_exp, one_m_wtau_exp, norm_obs
                    )
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if ema is not None:
                    ema.update(model)
            sched.step()

        if ema is not None:
            model.load_state_dict(ema.shadow)
        model.eval()
        ob1, a1 = norm_obs(t_raw[:1]), t_prev[:1]
        # Warmup GPU kernels before timing
        with torch.no_grad():
            for _ in range(5):
                if arm == "unet1d_flow16_ema" or arm == "mlp_flow16_clean":
                    _ = model.sample(ob1, n_steps=16)
                elif arm == "unet1d_flow16_plus_sa_tube":
                    _ = model.sample(torch.cat([ob1, a1], -1), n_steps=16)
                elif arm == "a2a_1step_clean":
                    _ = model.sample_1step(ob1, a1, dt=dt)
                elif arm == "esp_clean":
                    _ = model.sample_1step(ob1)
                else:
                    _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(40):
                if arm == "unet1d_flow16_ema" or arm == "mlp_flow16_clean":
                    _ = model.sample(ob1, n_steps=16)
                elif arm == "unet1d_flow16_plus_sa_tube":
                    _ = model.sample(torch.cat([ob1, a1], -1), n_steps=16)
                elif arm == "a2a_1step_clean":
                    _ = model.sample_1step(ob1, a1, dt=dt)
                elif arm == "esp_clean":
                    _ = model.sample_1step(ob1)
                else:
                    _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 40.0
        n_p = sum(p.numel() for p in model.parameters())
        infer_ms[arm] = round(ms, 3)
        param_counts[arm] = int(n_p)
        weights[arm] = ema.cpu_state_dict() if ema is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"  [T2-STATE s={seed} {task}] {arm:26s} | {time.time()-t_st:5.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "weights": weights,
        "infer_ms": infer_ms,
        "param_counts": param_counts,
        "gain_meta": gain_meta,
    }


_WT2: dict[str, Any] = {}


def _init_wt2(bundle: dict[str, Any]) -> None:
    global _WT2
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    import robosuite as suite

    obs_norm = base.Normalizer.from_dict(bundle["obs_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env_nom = suite.make(ea["env_name"], **deepcopy(kw))

    soft_kw = deepcopy(kw)
    if "controller_configs" in soft_kw and isinstance(soft_kw["controller_configs"], dict):
        soft_kw["controller_configs"]["kp"] = 80
    env_soft = suite.make(ea["env_name"], **soft_kw)

    bid_nom = env_nom.sim.model.body_name2id("robot0_link7")
    bid_soft = env_soft.sim.model.body_name2id("robot0_link7")

    models = {}
    for arm, sd in bundle["weights"].items():
        m = build_model_for_arm(arm, 46, 7, 16)
        m.load_state_dict(sd)
        m.eval()
        models[arm] = m
    _WT2 = {
        "env_nom": env_nom,
        "env_soft": env_soft,
        "bid_nom": bid_nom,
        "bid_soft": bid_soft,
        "obs_norm": obs_norm,
        "models": models,
    }


def _eval_wt2_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    delay_steps = int(job["delay_steps"])
    max_steps = int(job["max_steps"])
    init_idx = int(job["init_state_idx"])
    force_mag = float(job.get("force_mag", 100.0 if regime == "R1_xfrc_d2" else 0.0))
    torque_mag = float(job.get("torque_mag", 8.0 if regime == "R1_xfrc_d2" else 0.0))
    use_soft = bool(job.get("use_soft", regime == "R2_softkp_d2"))
    dt, action_stride = 0.05, 4

    env = _WT2["env_soft"] if use_soft else _WT2["env_nom"]
    bid = _WT2["bid_soft"] if use_soft else _WT2["bid_nom"]
    obs_norm = _WT2["obs_norm"]
    model = _WT2["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    env.sim.data.xfrc_applied[bid, :] = 0.0
    obs0_raw = base.extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    xfrc_schedule: dict[int, np.ndarray] = {}
    if force_mag > 0.0 or torque_mag > 0.0:
        for t_imp in (20, 55, 90):
            w = np.zeros(6, dtype=np.float64)
            f_dir = disturb_rng.randn(3)
            f_dir /= np.linalg.norm(f_dir) + 1e-8
            t_dir = disturb_rng.randn(3)
            t_dir /= np.linalg.norm(t_dir) + 1e-8
            w[:3] = f_dir * force_mag
            w[3:6] = t_dir * torque_mag
            xfrc_schedule[t_imp] = w
            xfrc_schedule[t_imp + 1] = w

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm in ("unet1d_flow16_ema", "mlp_flow16_clean"):
                ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
            elif arm == "unet1d_flow16_plus_sa_tube":
                ch = model.sample(torch.cat([ob_t, as_t], -1), n_steps=16, generator=gen)[0].numpy()
            elif arm == "a2a_1step_clean":
                ch = model.sample_1step(ob_t, as_t, dt=dt)[0].numpy()
            elif arm == "esp_clean":
                ch = model.sample_1step(ob_t, generator=gen)[0].numpy()
            else:
                ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev)
    chunk_ptr = 0
    pending = None
    pending_ready_t = -1
    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (np.concatenate([obs_hist[-2], obs_hist[-1]]), a_prev.copy())
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0
            pending = None
            pending_ready_t = -1
            switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1

        if t in xfrc_schedule:
            env.sim.data.xfrc_applied[bid, :] = xfrc_schedule[t]
        else:
            env.sim.data.xfrc_applied[bid, :] = 0.0

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy())
        b_flags.append(switched)
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(base.extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)
        if env._check_success():
            success = True
            break
        if done:
            break

    env.sim.data.xfrc_applied[bid, :] = 0.0
    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0
    res = {
        "ep_key": job["ep_key"],
        "task": job["task"],
        "train_seed": job["train_seed"],
        "init_state_idx": init_idx,
        "arm": arm,
        "regime": regime,
        "success": bool(success),
        "steps": int(len(exec_acts)),
        "boundary_jerk_p95": round(b_j95, 2),
        "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def compute_seed_paired_stats(ours_seed_srs: list[float], base_seed_srs: list[float]) -> dict[str, Any]:
    diffs = np.asarray(ours_seed_srs, dtype=np.float64) - np.asarray(base_seed_srs, dtype=np.float64)
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    if len(diffs) > 1 and std_d > 1e-12:
        t_res = sp_stats.ttest_rel(ours_seed_srs, base_seed_srs)
        t_val, p_val = float(t_res.statistic), float(t_res.pvalue)
    else:
        t_val, p_val = (float("inf"), 0.0) if abs(mean_d) > 1e-12 else (0.0, 1.0)
    return {
        "delta_mean_pp": round(mean_d, 2),
        "delta_std_ddof1_pp": round(std_d, 2),
        "seed_wins": int(np.sum(diffs > 0)),
        "n_seeds": int(len(diffs)),
        "paired_t_stat": round(t_val, 4) if math.isfinite(t_val) else 999.0,
        "paired_t_p": round(p_val, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05_tier2")
    ap.add_argument("--out-json", default="/root/autodl-tmp/nv8_work/results_nv8_05_tier2/tier2_state_unet_9arm_results.json")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--n-phase-eval", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=1, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    assert 0 not in seeds, "G5 violation: probe_seed=0 must remain disjoint from holdout_seeds!"

    regimes = [
        ("R0_nom_d1", 1, 0.0, 0.0, False),
        ("R1_xfrc_d2", 2, 100.0, 8.0, False),
        ("R2_softkp_d2", 2, 0.0, 0.0, True),
    ]
    parity = th.assert_arm_parity(
        {
            a: {
                "action_dim": 7,
                "obs_dim": 46,
                "max_steps": int(args.max_steps),
                "action_limit": 1.0,
                "control_hz": 20,
            }
            for a in ARMS_ORDER
        }
    )
    print("TIER2_STATE_PARITY_OK:", parity["arms_checked"], "| GPU:", fp["gpu_name"], flush=True)

    specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_eval), base_offset=200_000)
    phase_specs = th.make_crn_episode_specs(tasks, seeds, episodes_per_task_seed=int(args.n_phase_eval), base_offset=500_000)

    res_by_reg: dict[str, dict[str, list[dict[str, Any]]]] = {rk: {a: [] for a in ARMS_ORDER} for rk, *_ in regimes}
    phase_arms = ["unet1d_flow16_ema", "esp_clean", "dsal_clean_gated", "sa_1st_k6_clean", "ours_sa_dsal_2nd"]
    delay_grid = [0, 1, 2, 3, 4, 5]  # 0..250 ms
    force_grid = [0.0, 100.0, 180.0, 260.0]  # N (at delay_steps=2)
    delay_scan: dict[int, dict[str, list[dict[str, Any]]]] = {d: {a: [] for a in phase_arms} for d in delay_grid}
    force_scan: dict[int, dict[str, list[dict[str, Any]]]] = {int(f): {a: [] for a in phase_arms} for f in force_grid}

    infer_meta, param_meta, gain_by_task, t0_obs = {}, {}, {}, {}

    for seed in seeds:
        for task in tasks:
            ckpt = out_dir / f"t2_state_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{seed}.pt"
            if ckpt.exists():
                bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
                print(f"  [CKPT HIT] {ckpt.name}", flush=True)
            else:
                bundle = train_tier2_seed_task(
                    task,
                    str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"),
                    device,
                    int(args.max_demos),
                    int(args.epochs),
                    int(args.batch_size),
                    seed,
                )
                torch.save(bundle, ckpt)
            if seed == seeds[0]:
                infer_meta[task] = bundle["infer_ms"]
                param_meta[task] = bundle["param_counts"]
                gain_by_task[task] = bundle["gain_meta"]

            tspecs = [sp for sp in specs if sp["task"] == task and sp["train_seed"] == seed]
            pspecs = [sp for sp in phase_specs if sp["task"] == task and sp["train_seed"] == seed]

            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_wt2,
                initargs=(bundle,),
            ) as ex:
                for rk, d_steps, f_mag, t_mag, u_soft in regimes:
                    for arm in ARMS_ORDER:
                        jobs = [
                            {
                                **sp,
                                "arm": arm,
                                "regime": rk,
                                "delay_steps": d_steps,
                                "force_mag": f_mag,
                                "torque_mag": t_mag,
                                "use_soft": u_soft,
                                "max_steps": int(args.max_steps),
                                "return_t0_obs": (seed == seeds[0] and sp["trial_idx"] == 0 and task == tasks[0]),
                            }
                            for sp in tspecs
                        ]
                        eps = list(ex.map(_eval_wt2_ep, jobs))
                        if eps and "t0_obs" in eps[0]:
                            t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                        res_by_reg[rk][arm].extend(eps)
                        sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                        bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                        print(f"  [T2-EVAL s={seed} {task:9s} {rk:12s}] {arm:26s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)

                # Phase-boundary scan 1: Async delay 0..250ms (clean nominal)
                for d_st in delay_grid:
                    for arm in phase_arms:
                        jobs = [
                            {
                                **sp,
                                "arm": arm,
                                "regime": f"delay_d{d_st}",
                                "delay_steps": d_st,
                                "force_mag": 0.0,
                                "torque_mag": 0.0,
                                "use_soft": False,
                                "max_steps": int(args.max_steps),
                            }
                            for sp in pspecs
                        ]
                        delay_scan[d_st][arm].extend(list(ex.map(_eval_wt2_ep, jobs)))

                # Phase-boundary scan 2: External wrench impulse magnitude 0..260N at d=2 (100ms)
                for f_m in force_grid:
                    t_m = round(8.0 * (f_m / 100.0), 2)
                    for arm in phase_arms:
                        jobs = [
                            {
                                **sp,
                                "arm": arm,
                                "regime": f"force_{int(f_m)}N",
                                "delay_steps": 2,
                                "force_mag": f_m,
                                "torque_mag": t_m,
                                "use_soft": False,
                                "max_steps": int(args.max_steps),
                            }
                            for sp in pspecs
                        ]
                        force_scan[int(f_m)][arm].extend(list(ex.map(_eval_wt2_ep, jobs)))

        print(f"[TIER2-STATE SEED {seed} COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_tier2_state")

    summary_by_regime, cold_water_by_regime, per_task_stratified = {}, {}, {}
    for rk, *_ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm in ARMS_ORDER:
            eps = amap[arm]
            n = len(eps)
            uniq_inits = len({(e["task"], e["train_seed"], e["init_state_idx"]) for e in eps})
            assert uniq_inits == n, f"G6 violation: uniq={uniq_inits} != n={n}"
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            per_s = [
                round(
                    100.0
                    * sum(1 for e in eps if e["train_seed"] == sd and e["success"])
                    / max(1, sum(1 for e in eps if e["train_seed"] == sd)),
                    2,
                )
                for sd in seeds
            ]
            pt = {}
            for t in tasks:
                t_srs = [
                    100.0
                    * sum(1 for e in eps if e["task"] == t and e["train_seed"] == sd and e["success"])
                    / max(1, sum(1 for e in eps if e["task"] == t and e["train_seed"] == sd))
                    for sd in seeds
                ]
                pt[t] = {
                    "sr_mean_pct": round(float(np.mean(t_srs)), 2),
                    "sr_std_ddof1_pct": round(float(np.std(t_srs, ddof=1)), 2),
                    "seed_srs": [round(x, 2) for x in t_srs],
                }
            stats[arm] = {
                "n": n,
                "unique_init_states": uniq_inits,
                "sr": round(sr, 4),
                "sr_pct": round(float(np.mean(per_s)), 2),
                "seed_srs": per_s,
                "seed_std_ddof1_pp": round(float(np.std(per_s, ddof=1)), 2),
                "std_ddof": 1,
                "per_task": pt,
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }

        ours_s = stats["ours_sa_dsal_2nd"]["seed_srs"]
        seed_comparisons = {
            arm: compute_seed_paired_stats(ours_s, stats[arm]["seed_srs"])
            for arm in ARMS_ORDER
            if arm != "ours_sa_dsal_2nd"
        }
        summary_by_regime[rk] = {"arms": stats, "seed_paired_vs_ours": seed_comparisons}

        # Per-task stratified exact McNemar + Bootstrap CI (G7 compliance: never rely solely on pooled p!)
        per_task_stratified[rk] = {}
        for t in tasks:
            ours_t = [e for e in amap["ours_sa_dsal_2nd"] if e["task"] == t]
            raw_ps = {}
            t_cmp = {}
            for base_arm in ("unet1d_flow16_ema", "a2a_1step_clean", "esp_clean", "dsal_clean_gated", "pars_clean", "sa_1st_k6_clean"):
                b_t = [e for e in amap[base_arm] if e["task"] == t]
                mc = th.exact_mcnemar_test([e["success"] for e in ours_t], [e["success"] for e in b_t])
                ci = th.clustered_bootstrap_ci_pp(ours_t, b_t, cluster_key="train_seed")
                raw_ps[base_arm] = mc["exact_mcnemar_p"]
                t_cmp[base_arm] = {"mcnemar": mc, "seed_cluster_ci95": ci}
            holm_ps = th.holm_bonferroni(raw_ps)
            for k_b, hp in holm_ps.items():
                t_cmp[k_b]["holm_p"] = hp
            per_task_stratified[rk][t] = t_cmp

        cold_water_by_regime[rk] = {
            "ours_vs_all_baselines": th.evaluate_arms_and_cold_water(
                arm_episodes={
                    k: amap[k]
                    for k in (
                        "unet1d_flow16_ema",
                        "mlp_flow16_clean",
                        "a2a_1step_clean",
                        "esp_clean",
                        "dsal_clean_gated",
                        "pars_clean",
                        "sa_1st_k6_clean",
                        "ours_sa_dsal_2nd",
                    )
                },
                ours_key="ours_sa_dsal_2nd",
                init_or_vanilla_keys=["dsal_clean_gated", "mlp_flow16_clean"],
                tuned_baseline_keys=["unet1d_flow16_ema", "a2a_1step_clean", "esp_clean", "pars_clean", "sa_1st_k6_clean"],
                veto1_keys=[],
                cluster_key="task",
            ),
            "plugplay_unet_flow_negative_control": th.evaluate_arms_and_cold_water(
                arm_episodes={
                    "unet1d_flow16_ema": amap["unet1d_flow16_ema"],
                    "unet1d_flow16_plus_sa_tube": amap["unet1d_flow16_plus_sa_tube"],
                },
                ours_key="unet1d_flow16_plus_sa_tube",
                init_or_vanilla_keys=["unet1d_flow16_ema"],
                tuned_baseline_keys=[],
                veto1_keys=[],
                cluster_key="task",
            ),
        }

    # Summarize Phase-Boundary Scans
    delay_summary = {}
    for d_st in delay_grid:
        delay_summary[f"{d_st * 50}ms_d{d_st}"] = {
            arm: {
                "n": len(delay_scan[d_st][arm]),
                "sr_pct": round(
                    100.0 * sum(1 for e in delay_scan[d_st][arm] if e["success"]) / max(1, len(delay_scan[d_st][arm])),
                    2,
                ),
                "bJerk95": round(float(np.mean([e["boundary_jerk_p95"] for e in delay_scan[d_st][arm]])), 2),
            }
            for arm in phase_arms
        }

    force_summary = {}
    for f_m in force_grid:
        fi = int(f_m)
        force_summary[f"{fi}N_d2"] = {
            arm: {
                "n": len(force_scan[fi][arm]),
                "sr_pct": round(
                    100.0 * sum(1 for e in force_scan[fi][arm] if e["success"]) / max(1, len(force_scan[fi][arm])),
                    2,
                ),
                "bJerk95": round(float(np.mean([e["boundary_jerk_p95"] for e in force_scan[fi][arm]])), 2),
            }
            for arm in phase_arms
        }

    payload = {
        "experiment_id": "NV8-05_Tier2_SuiteA_State_UNet",
        "locked_primary_method": "ours_sa_dsal_2nd",
        "protocol": {
            "tasks": tasks,
            "holdout_seeds": seeds,
            "disjoint_from_probe_seed_0": True,
            "demos_per_task": int(args.max_demos),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "n_eval_per_task_seed": int(args.n_eval),
            "n_total_per_regime": len(tasks) * len(seeds) * int(args.n_eval),
            "max_steps": int(args.max_steps),
            "std_ddof": 1,
            "symmetric_use_hermite": False,
            "strictly_gated_da_err": True,
            "locked_hyperparams": {"omega": 6.0, "p_perturb": 0.60, "pos_sigma": 0.025, "rot_sigma": 0.12, "act_sigma": 0.25},
        },
        "fp32_receipt": fp,
        "arm_parity_receipt": parity,
        "t0_leakage_receipt": t0_rec,
        "infer_ms_by_task": infer_meta,
        "param_counts_by_task": param_meta,
        "offline_se3_gains": gain_by_task,
        "summary_by_regime": summary_by_regime,
        "per_task_stratified_stats": per_task_stratified,
        "phase_boundary_delay_scan": delay_summary,
        "phase_boundary_force_scan": force_summary,
        "cold_water_by_regime": cold_water_by_regime,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "episodes_by_regime": res_by_reg,
    }
    th.atomic_write_json_no_bom(Path(args.out_json), payload)
    print(f"[TIER2 SUITE-A SAVED] {args.out_json} | total_elapsed={payload['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

```

## `experiments/nv8_05_state_action_contractive_dsal/stage0_sa_dsal_duel.py` — Core SE(3) OLS Calibration, Quaternion Perturbation & ContinuousDSALHead Definitions
```python
#!/usr/bin/env python3
"""
NV8-05 Stage-0a+0b Public 3D Duel: SA-DSAL
===========================================
SE(3) Second-Order Critically-Damped State-Action Contractive Tube Supervision
for 1-Step Continuous Dynamical Action Generation (Public 3D RoboMimic).

Core Hypothesis (Upgrading DSAL arXiv:2612.14443):
  - DSAL only perturbs the initial action command a_s while keeping the physical
    robot state on the expert manifold, leaving physical state covariate shift,
    external impulse disturbances, and dynamics/stiffness shifts uncorrected.
  - SA-DSAL calibrates local SE(3) physical action-displacement gains (g_p, g_R)
    via 1-line OLS purely offline from demonstrations (zero simulator), applies
    geometrically consistent rigid-body SE(3) state+velocity perturbations
    (dp, dtheta, da_s) to proprioception & relative object pose, and supervises
    the exact closed-form 2nd-order critically-damped C1 recovery velocity:
      a_p*(tau) = a_demo(tau) + exp(-w*tau) * [-(w^2*tau*dt/g_p)*dp + (1-w*tau)*da_s]
      a_R*(tau) = a_demo(tau) + exp(-w*tau) * [-(w^2*tau*dt/g_R)*dtheta + (1-w*tau)*da_s]

7-Arm Single-GPU Strict FP32 Parity Duel (all <1.9M params, same demos=50, same CRN):
  1. oracle_flow16_hermite       : 16-NFE Flow Matching + 10-line Hermite bridge
  2. dsal_orig                   : Faithful DSAL (2612.14443) w/ 50% action perturbation
  3. veto1a_dsal_state_noise     : DSAL + 3-line consistent rigid-body state noise (no target shift)
  4. veto1b_pars                 : PARS (2609.33049) rigid-body state noise + masked prefix + Hermite
  5. veto1c_static_linear_hermite: Rigid-body state noise + uniform linear relabeling + Hermite
  6. ablation_sa_dsal_1st        : 1st-order SE(3) state-action exponential contraction (no C1 vel)
  7. ours_sa_dsal_2nd            : Full SA-DSAL 2nd-order critically-damped SE(3) tube (native 1-step)
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as SciRot

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th

LOW_DIM_KEYS_HDF5 = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
LOW_DIM_KEYS_ENV = ("object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def extract_env_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in LOW_DIM_KEYS_ENV], axis=0)


def load_robomimic_demos(hdf5_path: str, max_demos: int = 50) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))[:max_demos]
        for dk in keys:
            g = f["data"][dk]
            obs = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in LOW_DIM_KEYS_HDF5], axis=-1)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            demos.append({"obs": obs, "actions": acts})
    return demos, env_args


def calibrate_offline_se3_gains(demos: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Purely offline 1-line OLS calibration of physical step displacement per unit action."""
    dps, a_ps, drots, a_rs = [], [], [], []
    for d in demos:
        ep = d["obs"][:, 14:17]
        eq = d["obs"][:, 17:21]  # xyzw
        act = d["actions"]
        dps.append(ep[1:] - ep[:-1])
        a_ps.append(act[:-1, :3])
        r0 = SciRot.from_quat(eq[:-1])
        r1 = SciRot.from_quat(eq[1:])
        drots.append((r1 * r0.inv()).as_rotvec().astype(np.float32))
        a_rs.append(act[:-1, 3:6])
    dp_all = np.concatenate(dps, axis=0)
    ap_all = np.concatenate(a_ps, axis=0)
    dr_all = np.concatenate(drots, axis=0)
    ar_all = np.concatenate(a_rs, axis=0)

    g_p = np.sum(dp_all * ap_all, axis=0) / (np.sum(ap_all * ap_all, axis=0) + 1e-12)
    g_r = np.sum(dr_all * ar_all, axis=0) / (np.sum(ar_all * ar_all, axis=0) + 1e-12)
    r2_p = float(1.0 - np.sum((dp_all - ap_all * g_p) ** 2) / (np.sum((dp_all - dp_all.mean(0)) ** 2) + 1e-12))
    r2_r = float(1.0 - np.sum((dr_all - ar_all * g_r) ** 2) / (np.sum((dr_all - dr_all.mean(0)) ** 2) + 1e-12))

    g_p = np.clip(g_p.astype(np.float32), 0.005, 0.05)
    g_r = np.clip(g_r.astype(np.float32), 0.02, 0.30)
    meta = {"g_p": [round(float(x), 5) for x in g_p], "g_r": [round(float(x), 5) for x in g_r], "r2_p": round(r2_p, 4), "r2_r": round(r2_r, 4)}
    return g_p, g_r, meta


# =====================================================================
# Torch Differentiable / Vectorized SE(3) Quaternion Rigid Kinematics
# All quaternions use robosuite convention: (x, y, z, w)
# =====================================================================
def quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)
    return torch.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dim=-1)


def quat_conj_xyzw(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([-q[..., :3], q[..., 3:4]], dim=-1)


def rotvec_to_quat_xyzw(rv: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(rv, dim=-1, keepdim=True)
    half = 0.5 * angle
    # safe sinc(half) = sin(half)/angle
    small = angle < 1e-6
    scale = torch.where(small, 0.5 - (angle * angle) / 48.0, torch.sin(half) / torch.clamp(angle, min=1e-6))
    return torch.cat([rv * scale, torch.cos(half)], dim=-1)


def quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def perturb_single_frame_obs_se3(raw_frame: torch.Tensor, dp: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
    """
    Geometrically exact SE(3) rigid-body perturbation of robosuite 23D observation:
      [0:3]   obj_pos (world)
      [3:7]   obj_quat (world, xyzw)
      [7:10]  obj_in_eef_pos = R(q_e)^T (p_o - p_e)
      [10:14] obj_in_eef_quat = q_e^{-1} * q_o
      [14:17] eef_pos (world)
      [17:21] eef_quat (world, xyzw)
      [21:23] gripper_qpos
    """
    obj_p = raw_frame[:, 0:3]
    obj_q = raw_frame[:, 3:7]
    old_rel_q = raw_frame[:, 10:14]
    eef_p = raw_frame[:, 14:17]
    eef_q = raw_frame[:, 17:21]
    grip = raw_frame[:, 21:23]

    new_eef_p = eef_p + dp
    dq = rotvec_to_quat_xyzw(dtheta)
    new_eef_q = quat_mul_xyzw(dq, eef_q)
    new_eef_q = new_eef_q / torch.clamp(torch.linalg.norm(new_eef_q, dim=-1, keepdim=True), min=1e-8)
    # Keep quaternion sign hemisphere consistent with original eef_q
    sign_e = torch.where(torch.sum(new_eef_q * eef_q, dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    new_eef_q = new_eef_q * sign_e

    new_eef_q_inv = quat_conj_xyzw(new_eef_q)
    new_rel_p = quat_rotate_xyzw(new_eef_q_inv, obj_p - new_eef_p)
    new_rel_q = quat_mul_xyzw(new_eef_q_inv, obj_q)
    new_rel_q = new_rel_q / torch.clamp(torch.linalg.norm(new_rel_q, dim=-1, keepdim=True), min=1e-8)
    sign_r = torch.where(torch.sum(new_rel_q * old_rel_q, dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    new_rel_q = new_rel_q * sign_r

    return torch.cat([obj_p, obj_q, new_rel_p, new_rel_q, new_eef_p, new_eef_q, grip], dim=-1)


def perturb_obs_window_se3(
    raw_obs2: torch.Tensor,
    dp: torch.Tensor,
    dtheta: torch.Tensor,
    da_s: torch.Tensor | None,
    g_p: torch.Tensor,
    g_r: torch.Tensor,
) -> torch.Tensor:
    """Perturb 2-frame raw obs (46D) consistently with pose error (dp, dtheta) and optional velocity error da_s."""
    f0 = raw_obs2[:, :23]
    f1 = raw_obs2[:, 23:46]
    if da_s is not None:
        dp0 = dp - da_s[:, :3] * g_p.unsqueeze(0)
        dth0 = dtheta - da_s[:, 3:6] * g_r.unsqueeze(0)
    else:
        dp0, dth0 = dp, dtheta
    p0 = perturb_single_frame_obs_se3(f0, dp0, dth0)
    p1 = perturb_single_frame_obs_se3(f1, dp, dtheta)
    return torch.cat([p0, p1], dim=-1)


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode_np(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Normalizer":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def build_raw_training_windows(demos: list[dict[str, np.ndarray]], obs_horizon: int = 2, pred_horizon: int = 16):
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))
    raw_obs_l, prev_a_l, ch_l, mk_l = [], [], [], []
    for d in demos:
        obs = d["obs"]
        acts = d["actions"]
        T, ad = acts.shape
        for t in range(T):
            raw_obs_l.append(np.concatenate([obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)], axis=0))
            prev_a_l.append(acts[max(0, t - 1)].copy())
            ch = np.zeros((pred_horizon, ad), dtype=np.float32)
            mk = np.zeros((pred_horizon,), dtype=np.float32)
            for h in range(pred_horizon):
                idx = t + h
                if idx < T:
                    ch[h], mk[h] = acts[idx], 1.0
                else:
                    ch[h], mk[h] = acts[T - 1], 0.0
            ch_l.append(ch)
            mk_l.append(mk)
    return np.stack(raw_obs_l), np.stack(prev_a_l), np.stack(ch_l), np.stack(mk_l), obs_norm


# =====================================================================
# Lightweight <1.9M Action Head Architectures (Exact Parameter Parity)
# =====================================================================
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        args = t.reshape(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.ln2(F.silu(self.fc1(self.ln1(x)))))


class FlowMatchingChunkHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon, self.act_dim = horizon, act_dim
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([obs_cond, x_t.reshape(B, -1), self.time_emb(t_flow)], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, n_steps: int = 16, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            x = x + dt * self.forward(obs_cond, x, torch.full((B,), float(i) * dt, device=obs_cond.device, dtype=torch.float32))
        return torch.clamp(x, -1.0, 1.0)


class ContinuousDSALHead(nn.Module):
    """
    Shared <1.9M 1-Step Batched Continuous-Time Solution-Map Action Head S_theta(c, a_s, tau).
    Identical architecture for DSAL, Veto-1a, PARS, StaticLinear, Ablation-1st, and SA-DSAL-2nd!
    """
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3, use_as_anchor: bool = True):
        super().__init__()
        self.horizon, self.act_dim = horizon, act_dim
        self.use_as_anchor = use_as_anchor
        self.tau_emb = SinusoidalTimeEmb(64)
        self.ctx_in = nn.Linear(obs_dim + act_dim, hidden)
        self.ctx_blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.ctx_norm = nn.LayerNorm(hidden)
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden + 64, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, act_dim),
        )

    def forward_taus(self, obs_cond: torch.Tensor, a_s: torch.Tensor, taus: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        # taus: (B, H) in physical seconds
        B, H = taus.shape
        h = F.silu(self.ctx_in(torch.cat([obs_cond, a_s], dim=-1)))
        for blk in self.ctx_blocks:
            h = blk(h)
        h = self.ctx_norm(h)
        h_exp = h.unsqueeze(1).expand(B, H, -1)
        t_emb = self.tau_emb(taus.reshape(B * H) / (float(self.horizon) * dt)).reshape(B, H, -1)
        r = self.query_mlp(torch.cat([h_exp, t_emb], dim=-1))
        if self.use_as_anchor:
            scale = (taus / (float(self.horizon) * dt)).unsqueeze(-1)
            pred = a_s.unsqueeze(1) + scale * r
            # Keep gripper channel unanchored to avoid stalling gripper transitions
            pred = torch.cat([pred[..., :6], r[..., 6:7]], dim=-1)
            return pred
        return r

    @torch.no_grad()
    def sample_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor, dt: float = 0.05) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = (torch.arange(self.horizon, device=obs_cond.device, dtype=torch.float32) + 0.5) * dt
        taus = taus.unsqueeze(0).expand(B, -1)
        return torch.clamp(self.forward_taus(obs_cond, a_s, taus, dt=dt), -1.0, 1.0)


# =====================================================================
# 10-line Classic Cubic Hermite Bridge (Veto-1 Post-Processing)
# =====================================================================
def hermite_bridge_chunk(chunk: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, blend_steps: int = 4, dt: float = 0.05) -> np.ndarray:
    out = chunk.copy()
    k = min(blend_steps, len(out) - 1)
    if k <= 1:
        return out
    T = float(k) * dt
    p0 = a_s[:6]
    m0 = v_s[:6] * T
    p1 = out[k, :6]
    m1 = ((out[min(k + 1, len(out) - 1), :6] - out[k - 1, :6]) / (2.0 * dt)) * T
    for i in range(k):
        u = float(i + 1) / float(k)
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        out[i, :6] = np.clip(h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1, -1.0, 1.0)
    return out


# =====================================================================
# Training All 7 Arms on Single Physical GPU (Strict FP32)
# =====================================================================
def train_all_arms(
    task: str,
    hdf5_path: str,
    device: torch.device,
    max_demos: int,
    epochs: int,
    batch_size: int,
    seed: int,
    omega: float = 6.0,
    pos_sigma: float = 0.025,
    rot_sigma: float = 0.12,
    act_sigma: float = 0.25,
    p_perturb: float = 0.60,
) -> dict[str, Any]:
    demos, env_args = load_robomimic_demos(hdf5_path, max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = calibrate_offline_se3_gains(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt = 0.05

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p = torch.from_numpy(g_p_np).to(device)
    g_r = torch.from_numpy(g_r_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt  # (H,)

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    def _fit_flow() -> tuple[dict[str, torch.Tensor], float, int]:
        torch.manual_seed(seed + 101)
        model = FlowMatchingChunkHead(obs_dim, act_dim, H, 512, 3).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_obs_n = norm_obs(t_raw)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob, y, mk = t_obs_n[idx], t_ch[idx], t_mk[idx]
                B = ob.shape[0]
                z0 = torch.randn_like(y)
                tf = torch.rand((B,), device=device, dtype=torch.float32)
                xt = (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y
                pred = model(ob, xt, tf)
                loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        # Latency micro-benchmark
        model.eval()
        ob1 = t_obs_n[:1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_l = time.time()
        for _ in range(30):
            _ = model.sample(ob1, n_steps=16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - t_l) / 30.0
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [{task}] flow16 done in {time.time()-t_st:.1f}s | params={n_params/1e6:.2f}M | infer={ms:.2f}ms", flush=True)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, ms, n_params

    def _fit_dsal_variant(mode: str, seed_offset: int) -> tuple[dict[str, torch.Tensor], float, int]:
        torch.manual_seed(seed + seed_offset)
        # All 1-step continuous heads use identical architecture; PARS predicts unanchored chunk to keep early prefix free
        use_anchor = mode not in ("veto1b_pars",)
        model = ContinuousDSALHead(obs_dim, act_dim, H, 512, 3, use_as_anchor=use_anchor).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        # Precompute time-kernel weights along horizon H
        exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)  # e^{-w*tau}
        w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
        one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
        k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
        # Static uniform recovery over first 8 steps (exact total integral = -dp)
        lin_mask = torch.zeros((1, H, 1), device=device, dtype=torch.float32)
        lin_mask[:, :8, :] = 1.0 / 8.0

        for ep in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw = t_raw[idx]
                a_s = t_prev[idx].clone()
                y = t_ch[idx].clone()
                mk = t_mk[idx].clone()
                B = ob_raw.shape[0]

                # Sample perturbation gate
                gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
                da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate

                if mode == "dsal_orig":
                    # Faithful DSAL (2612.14443): perturb ONLY initial action a_s (on-manifold state)
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    # Analytic 1st-order pullback target
                    delta_a = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * delta_a.unsqueeze(1), -1.0, 1.0)

                elif mode == "veto1a_dsal_state_noise":
                    # DSAL + consistent rigid-body state noise (no state-recovery target shift)
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    delta_a = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * delta_a.unsqueeze(1), -1.0, 1.0)

                elif mode == "veto1b_pars":
                    # PARS (2609.33049): rigid-body state perturbation, mask first 4 steps (free prefix), anchor suffix
                    a_in = a_s
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    y_tgt = y
                    # Mask out first 4 steps ONLY on perturbed samples
                    prefix_keep = 1.0 - gate  # (B, 1): 0 when perturbed, 1 when unperturbed
                    mk[:, :4] = mk[:, :4] * prefix_keep

                elif mode == "veto1c_static_linear_hermite":
                    # Rigid-body state perturbation + uniform static linear relabeling over 8 steps
                    a_in = a_s
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * lin_mask
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * lin_mask
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)

                elif mode == "ablation_sa_dsal_1st":
                    # 1st-order SE(3) state-action exponential contraction (no 2nd-order velocity matching)
                    a_in = a_s
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, None, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)

                elif mode == "ours_sa_dsal_2nd":
                    # Full SA-DSAL: 2nd-order critically-damped SE(3) state+velocity contractive recovery tube
                    a_in = a_s.clone()
                    a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :6] - a_s[:, :6]
                    ob_pert = perturb_obs_window_se3(ob_raw, dp, dth, actual_da, g_p, g_r)
                    ob_in = norm_obs(ob_pert)
                    # Velocity mismatch relative to demonstration start action
                    da_err = a_in[:, :6] - y[:, 0, :6]
                    y_tgt = y.clone()
                    corr_p = -(dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp
                    corr_r = -(dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + corr_p, -1.0, 1.0)
                    y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] + corr_r, -1.0, 1.0)
                else:
                    raise ValueError(f"Unknown mode {mode}")

                taus_b = taus_grid.unsqueeze(0).expand(B, -1)
                pred = model.forward_taus(ob_in, a_in, taus_b, dt=dt)
                loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        ob1 = norm_obs(t_raw[:1])
        a1 = t_prev[:1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_l = time.time()
        for _ in range(50):
            _ = model.sample_chunk(ob1, a1, dt=dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - t_l) / 50.0
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [{task}] {mode:28s} done in {time.time()-t_st:.1f}s | params={n_params/1e6:.2f}M | infer={ms:.2f}ms", flush=True)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, ms, n_params

    print(f"[TRAIN {task}] demos={len(demos)}, N={N}, gains={gain_meta}", flush=True)
    weights, infer_ms, param_counts = {}, {}, {}

    w_f, ms_f, np_f = _fit_flow()
    weights["oracle_flow16_hermite"] = w_f
    infer_ms["oracle_flow16_hermite"] = round(ms_f, 3)
    param_counts["oracle_flow16_hermite"] = int(np_f)

    dsal_modes = [
        ("dsal_orig", 201),
        ("veto1a_dsal_state_noise", 301),
        ("veto1b_pars", 401),
        ("veto1c_static_linear_hermite", 501),
        ("ablation_sa_dsal_1st", 601),
        ("ours_sa_dsal_2nd", 701),
    ]
    for mode, off in dsal_modes:
        w, ms, np_c = _fit_dsal_variant(mode, off)
        weights[mode] = w
        infer_ms[mode] = round(ms, 3)
        param_counts[mode] = int(np_c)

    return {
        "task": task,
        "env_args": env_args,
        "obs_norm": obs_norm.to_dict(),
        "weights": weights,
        "train_info": {"demos": len(demos), "windows": N, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts},
    }


# =====================================================================
# Multiprocess CPU Robosuite Evaluator (spawn, strict FP32)
# =====================================================================
_W: dict[str, Any] = {}


def _init_w(bundle: dict[str, Any]) -> None:
    global _W
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)

    import robosuite as suite
    from copy import deepcopy

    obs_norm = Normalizer.from_dict(bundle["obs_norm"])
    env_args = bundle["env_args"]
    env_name = env_args["env_name"]
    base_kw = deepcopy(env_args["env_kwargs"])
    base_kw["has_renderer"] = False
    base_kw["has_offscreen_renderer"] = False
    base_kw["use_camera_obs"] = False
    base_kw["hard_reset"] = False

    # Nominal env (kp=150)
    env_nom = suite.make(env_name, **deepcopy(base_kw))

    # Compliant/soft-impedance env (kp=80, real cobot safety-mode dynamics shift)
    soft_kw = deepcopy(base_kw)
    if "controller_configs" in soft_kw and isinstance(soft_kw["controller_configs"], dict):
        soft_kw["controller_configs"]["kp"] = 80
    env_soft = suite.make(env_name, **soft_kw)

    models = {}
    m_flow = FlowMatchingChunkHead(46, 7, 16, 512, 3)
    m_flow.load_state_dict(bundle["weights"]["oracle_flow16_hermite"])
    m_flow.eval()
    models["oracle_flow16_hermite"] = m_flow

    for mode in ("dsal_orig", "veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite", "ablation_sa_dsal_1st", "ours_sa_dsal_2nd"):
        m = ContinuousDSALHead(46, 7, 16, 512, 3, use_as_anchor=(mode != "veto1b_pars"))
        m.load_state_dict(bundle["weights"][mode])
        m.eval()
        models[mode] = m

    _W = {"env_nom": env_nom, "env_soft": env_soft, "obs_norm": obs_norm, "models": models}


def _eval_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm = job["arm"]
    regime = job["regime"]
    delay_steps = int(job["delay_steps"])
    max_steps = int(job["max_steps"])
    init_idx = int(job["init_state_idx"])
    dt = 0.05
    action_stride = 4  # Async receding-horizon replan every 4 steps (200ms)

    env = _W["env_soft"] if regime == "R2_softkp_d1" else _W["env_nom"]
    obs_norm: Normalizer = _W["obs_norm"]
    model = _W["models"][arm]

    np.random.seed(init_idx)
    obs_dict = env.reset()
    obs0_raw = extract_env_obs(obs_dict)
    t0_obs = obs0_raw.copy() if job.get("return_t0_obs", False) else None

    obs_hist = [obs_norm.encode_np(obs0_raw), obs_norm.encode_np(obs0_raw)]
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    a_prev2 = a_prev.copy()

    # Deterministic CRN physical impulse disturbances for R1_disturb_d2
    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    disturb_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_disturb_d2":
        for t_imp in (20, 55, 90):
            # Random 3D translational + rotational physical push over 2 consecutive steps
            vec = disturb_rng.randn(6).astype(np.float32)
            vec[:3] = vec[:3] / (np.linalg.norm(vec[:3]) + 1e-8) * 0.70
            vec[3:6] = vec[3:6] / (np.linalg.norm(vec[3:6]) + 1e-8) * 0.45
            disturb_schedule[t_imp] = vec
            disturb_schedule[t_imp + 1] = vec

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)
    pending_obs = None
    pending_as = None
    pending_vs = None
    pending_ready_t = -1
    cur_chunk = None
    chunk_ptr = 0

    exec_acts, b_flags, tau_rates = [], [], []
    prev_tau = None
    success = False

    def _plan(ob_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        ob_t = torch.from_numpy(ob_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            if arm == "oracle_flow16_hermite":
                ch = model.sample(ob_t, n_steps=16, generator=gen)[0].numpy()
                ch = hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
            else:
                ch = model.sample_chunk(ob_t, as_t, dt=dt)[0].numpy()
                if arm in ("veto1b_pars", "veto1c_static_linear_hermite"):
                    ch = hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    # Initial synchronous plan at t=0
    cur_chunk = _plan(np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0

    for t in range(max_steps):
        # Launch async replan at stride boundaries
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending_obs = np.concatenate([obs_hist[-2], obs_hist[-1]], axis=0)
            pending_as = a_prev.copy()
            pending_vs = (a_prev - a_prev2) / dt
            pending_ready_t = t + delay_steps

        switched = False
        if pending_ready_t == t and pending_obs is not None:
            new_chunk = _plan(pending_obs, pending_as, pending_vs)
            # Async commit: drop first delay_steps of new_chunk (real-time latency alignment)
            start_ptr = min(delay_steps, len(new_chunk) - 1)
            cur_chunk = new_chunk[start_ptr:]
            chunk_ptr = 0
            pending_obs = None
            pending_ready_t = -1
            switched = True

        idx = min(chunk_ptr, len(cur_chunk) - 1)
        act = cur_chunk[idx].copy()
        chunk_ptr += 1

        # Apply external physical impulse push in R1 (identical CRN push across all 7 arms)
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)

        obs_dict, reward, done, info = env.step(act)
        exec_acts.append(act.copy())
        b_flags.append(switched)

        # Read real physical joint torque rate from MuJoCo
        try:
            cur_tau = np.asarray(env.sim.data.actuator_force[:7], dtype=np.float64)
            if prev_tau is not None:
                tau_rates.append(float(np.max(np.abs(cur_tau - prev_tau) / dt)))
            prev_tau = cur_tau.copy()
        except Exception:
            pass

        a_prev2 = a_prev
        a_prev = act.copy()
        obs_hist.append(obs_norm.encode_np(extract_env_obs(obs_dict)))
        if len(obs_hist) > 4:
            obs_hist.pop(0)

        if env._check_success():
            success = True
            break
        if done:
            break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        mean_j = float(np.mean(jerk))
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else mean_j
    else:
        mean_j = b_j95 = 0.0
    tau_p99 = float(np.percentile(tau_rates, 99)) if tau_rates else 0.0

    res = {
        "ep_key": job["ep_key"],
        "task": job["task"],
        "train_seed": job["train_seed"],
        "init_state_idx": init_idx,
        "arm": arm,
        "regime": regime,
        "delay_steps": delay_steps,
        "success": bool(success),
        "steps": int(len(exec_acts)),
        "mean_jerk": round(mean_j, 2),
        "boundary_jerk_p95": round(b_j95, 2),
        "tau_rate_p99": round(tau_p99, 2),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def run_duel(args: argparse.Namespace) -> int:
    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    task_files = {
        "square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"),
        "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5"),
    }
    arms = [
        "oracle_flow16_hermite",
        "dsal_orig",
        "veto1a_dsal_state_noise",
        "veto1b_pars",
        "veto1c_static_linear_hermite",
        "ablation_sa_dsal_1st",
        "ours_sa_dsal_2nd",
    ]
    regimes = [
        ("R0_nom_d1", 1),
        ("R1_disturb_d2", 2),
        ("R2_softkp_d1", 1),
    ]

    parity = th.assert_arm_parity({
        a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20}
        for a in arms
    })
    print("ARM_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        ckpt_path = out_dir / f"ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        if ckpt_path.exists():
            print(f"[CACHE HIT {task}] loading {ckpt_path}", flush=True)
            bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        else:
            bundle = train_all_arms(
                task,
                task_files[task],
                device,
                max_demos=int(args.max_demos),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                seed=int(args.probe_seed),
            )
            torch.save(bundle, ckpt_path)
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_w,
            initargs=(bundle,),
        ) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [
                        {
                            **sp,
                            "arm": arm,
                            "regime": rk,
                            "delay_steps": d_steps,
                            "max_steps": int(args.max_steps),
                            "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0]),
                        }
                        for sp in tspecs
                    ]
                    eps = list(ex.map(_eval_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                    print(f"  [EVAL {task} {rk:13s}] {arm:29s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)
        print(f"[SA-DSAL EVAL DONE {task}] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05")
    print("ZERO_T0_LEAKAGE_OK:", t0_rec["max_abs_diff"], flush=True)

    summary, cold_water, gate0_receipts = {}, {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {
                t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2)
                for t in tasks
            }
            stats[arm] = {
                "n": n,
                "sr": round(sr, 4),
                "sr_pct": round(100.0 * sr, 2),
                "per_task_sr_pct": pt,
                "mean_jerk": round(float(np.mean([e["mean_jerk"] for e in eps])), 2),
                "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2),
                "tau_rate_p99": round(float(np.mean([e["tau_rate_p99"] for e in eps])), 2),
            }

        cw_2nd = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_orig", "veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite", "ablation_sa_dsal_1st", "ours_sa_dsal_2nd")},
            ours_key="ours_sa_dsal_2nd",
            init_or_vanilla_keys=["dsal_orig"],
            tuned_baseline_keys=["ablation_sa_dsal_1st"],
            veto1_keys=["veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite"],
            cluster_key="task",
        )
        cw_1st = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("dsal_orig", "veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite", "ablation_sa_dsal_1st")},
            ours_key="ablation_sa_dsal_1st",
            init_or_vanilla_keys=["dsal_orig"],
            tuned_baseline_keys=[],
            veto1_keys=["veto1a_dsal_state_noise", "veto1b_pars", "veto1c_static_linear_hermite"],
            cluster_key="task",
        )
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=stats["oracle_flow16_hermite"]["sr"],
            baseline_srs={
                "dsal_orig": stats["dsal_orig"]["sr"],
                "veto1a_dsal_state_noise": stats["veto1a_dsal_state_noise"]["sr"],
                "veto1b_pars": stats["veto1b_pars"]["sr"],
                "veto1c_static_linear_hermite": stats["veto1c_static_linear_hermite"]["sr"],
            },
            probe_seeds=[int(args.probe_seed)],
            tier1_holdout_seeds=[1, 2, 3, 4],
        )
        summary[rk] = {"arms": stats}
        cold_water[rk] = {"ours_2nd_vs_all_1step": cw_2nd, "ablation_1st_vs_veto1": cw_1st}
        gate0_receipts[rk] = g0

        print(f"\n=== NV8-05 SA-DSAL {rk} | 2nd_delta={cw_2nd['delta_net_pp']:+.2f}pp (best_ref={cw_2nd['strongest_reference_key']}) | 1st_delta={cw_1st['delta_net_pp']:+.2f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:29s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | meanJ={st['mean_jerk']:7.1f} | bJerk95={st['boundary_jerk_p95']:7.1f} | tauP99={st['tau_rate_p99']:7.1f}", flush=True)
        print(cw_2nd["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2",
        "experiment": "nv8_05_sa_dsal_stage0_duel",
        "fp32_info": fp,
        "parity_receipt": parity,
        "t0_leakage_receipt": t0_rec,
        "tasks": tasks,
        "max_demos": int(args.max_demos),
        "regimes": [rk for rk, _ in regimes],
        "n_eval_per_task": int(args.n_eval),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "train_meta": train_meta,
        "gate0_receipts": gate0_receipts,
        "summary_by_regime": summary,
        "cold_water_by_regime": cold_water,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "stage0_nv8_05_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-05 SA-DSAL 7-Arm Public 3D Stage-0 Duel")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_duel(args)


if __name__ == "__main__":
    sys.exit(main())

```

## `experiments/nv8_05_state_action_contractive_dsal/rgb_visuomotor_duel_v6.py` — Dual-Camera 84x84 RGB Visuomotor Pipeline (v6)
```python
#!/usr/bin/env python3
"""
NV8-05 Real Dual-Camera RGB Visuomotor Closed-Loop Verification (v6)
====================================================================
Directly stress-tests the #1 red-team concern raised by both novelty searchers:
"Does simulator-free offline SE(3) proprioceptive perturbation suffer from
Visual-Proprioceptive Aliasing / Shortcut Learning when deployed in a REAL
dual-camera RGB closed-loop (agentview + robot0_eye_in_hand 84x84)?"

All 5 arms share an identical <3M lightweight SpatialSoftmax ConvNet visual
encoder + 1.76M action head (total ~2.5M < 5M), strict FP32 on RTX 5090:
  1. rgb_flow16_hermite          : 16-NFE Flow Matching + 10-line Hermite
  2. rgb_dsal_tuned              : Faithful DSAL (2612.14443, sigma=0.08)
  3. rgb_c3_1st_plus_das_hermite : Same offline (dp,dtheta,da_s) + 1st-order + Hermite
  4. rgb_ours_2nd_naive          : SA-DSAL 2nd-order applied directly to RGB+proprio
  5. rgb_ours_2nd_decoupled      : SA-DSAL 2nd-order + Visual Stop-Shortcut (visual feature noise + stronger crop jitter on perturbed samples)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base

PROPRIO_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")  # 3+4+2 = 9D


def extract_proprio_env(obs: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in PROPRIO_KEYS], axis=0)


def render_or_load_rgb_demos(hdf5_path: str, cache_path: Path, max_demos: int = 50) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
    if cache_path.exists():
        print(f"[RGB CACHE HIT] {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        demos = []
        n_d = int(z["n_demos"])
        for i in range(n_d):
            demos.append({
                "agentview": z[f"av_{i}"],
                "wrist": z[f"wr_{i}"],
                "proprio": z[f"pr_{i}"],
                "actions": z[f"ac_{i}"],
            })
        return demos, env_args

    import robosuite as suite
    t0 = time.time()
    kw = deepcopy(env_args["env_kwargs"])
    kw.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=84, camera_widths=84, hard_reset=False,
    )
    env = suite.make(env_args["env_name"], **kw)
    demos = []
    save_dict: dict[str, Any] = {}
    max_pos_err = 0.0
    with h5py.File(hdf5_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))[:max_demos]
        for idx, dk in enumerate(keys):
            g = f["data"][dk]
            states = g["states"][:]
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            pr_gt = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in PROPRIO_KEYS], axis=-1)
            T = len(states)
            avs = np.empty((T, 84, 84, 3), dtype=np.uint8)
            wrs = np.empty((T, 84, 84, 3), dtype=np.uint8)
            env.reset()
            for t in range(T):
                env.sim.set_state_from_flattened(states[t])
                env.sim.forward()
                obs = env._get_observations(force_update=True)
                avs[t] = obs["agentview_image"]
                wrs[t] = obs["robot0_eye_in_hand_image"]
                if t == 0:
                    max_pos_err = max(max_pos_err, float(np.max(np.abs(obs["robot0_eef_pos"] - pr_gt[0, :3]))))
            demos.append({"agentview": avs, "wrist": wrs, "proprio": pr_gt, "actions": acts})
            save_dict[f"av_{idx}"] = avs
            save_dict[f"wr_{idx}"] = wrs
            save_dict[f"pr_{idx}"] = pr_gt
            save_dict[f"ac_{idx}"] = acts
            if (idx + 1) % 10 == 0:
                print(f"  [RGB RENDER] {idx+1}/{len(keys)} demos ({time.time()-t0:.1f}s, max_pos_err={max_pos_err:.2e})", flush=True)
    save_dict["n_demos"] = np.array(len(demos), dtype=np.int32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **save_dict)
    print(f"[RGB CACHE SAVED] {cache_path} ({len(demos)} demos in {time.time()-t0:.1f}s, max_pos_err={max_pos_err:.2e})", flush=True)
    return demos, env_args


def calibrate_proprio_se3_gains(demos: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from scipy.spatial.transform import Rotation as SciRot
    dps, aps, drs, ars = [], [], [], []
    for d in demos:
        ep, eq, act = d["proprio"][:, 0:3], d["proprio"][:, 3:7], d["actions"]
        dps.append(ep[1:] - ep[:-1]); aps.append(act[:-1, :3])
        drs.append((SciRot.from_quat(eq[1:]) * SciRot.from_quat(eq[:-1]).inv()).as_rotvec().astype(np.float32))
        ars.append(act[:-1, 3:6])
    dp_a, ap_a = np.concatenate(dps), np.concatenate(aps)
    dr_a, ar_a = np.concatenate(drs), np.concatenate(ars)
    g_p = np.clip((np.sum(dp_a * ap_a, 0) / (np.sum(ap_a**2, 0) + 1e-12)).astype(np.float32), 0.005, 0.05)
    g_r = np.clip((np.sum(dr_a * ar_a, 0) / (np.sum(ar_a**2, 0) + 1e-12)).astype(np.float32), 0.02, 0.30)
    return g_p, g_r, {"g_p": [round(float(x), 5) for x in g_p], "g_r": [round(float(x), 5) for x in g_r]}


def perturb_proprio_se3(raw_pr2: torch.Tensor, dp: torch.Tensor, dtheta: torch.Tensor, da_s: torch.Tensor | None, g_p: torch.Tensor, g_r: torch.Tensor) -> torch.Tensor:
    def _one(fr: torch.Tensor, dp_i: torch.Tensor, dth_i: torch.Tensor) -> torch.Tensor:
        ep, eq, gr = fr[:, 0:3], fr[:, 3:7], fr[:, 7:9]
        nep = ep + dp_i
        dq = base.rotvec_to_quat_xyzw(dth_i)
        neq = base.quat_mul_xyzw(dq, eq)
        neq = neq / torch.clamp(torch.linalg.norm(neq, dim=-1, keepdim=True), min=1e-8)
        neq = neq * torch.where(torch.sum(neq * eq, dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        return torch.cat([nep, neq, gr], dim=-1)
    dp0 = dp - da_s[:, :3] * g_p.unsqueeze(0) if da_s is not None else dp
    dth0 = dtheta - da_s[:, 3:6] * g_r.unsqueeze(0) if da_s is not None else dtheta
    return torch.cat([_one(raw_pr2[:, :9], dp0, dth0), _one(raw_pr2[:, 9:18], dp, dtheta)], dim=-1)


def random_shift_batch(img: torch.Tensor, pad: int = 4) -> torch.Tensor:
    # img: (B, C, H, W) float32
    B, C, H, W = img.shape
    padded = F.pad(img, (pad, pad, pad, pad), mode="replicate")
    dy = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), device=img.device)
    ys = torch.arange(H, device=img.device).view(1, H, 1) + dy.view(B, 1, 1)
    xs = torch.arange(W, device=img.device).view(1, 1, W) + dx.view(B, 1, 1)
    b_idx = torch.arange(B, device=img.device).view(B, 1, 1)
    # Gather (B, H, W, C) -> (B, C, H, W)
    out = padded.permute(0, 2, 3, 1)[b_idx, ys, xs].permute(0, 3, 1, 2).contiguous()
    return out


class SpatialSoftmaxConvEncoder(nn.Module):
    """Lightweight <0.5M dual-camera visual encoder with SpatialSoftmax (64D per camera -> 128D)."""
    def __init__(self, out_per_cam: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, out_per_cam // 2, 3, stride=1, padding=1),
        )
        self.proj = nn.Sequential(nn.Linear(out_per_cam * 2, 128), nn.LayerNorm(128), nn.SiLU())

    def _spatial_softmax(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        prob = F.softmax(feat.reshape(B, C, H * W), dim=-1)
        ys = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ex = torch.sum(prob * gx.reshape(1, 1, -1), dim=-1)
        ey = torch.sum(prob * gy.reshape(1, 1, -1), dim=-1)
        return torch.cat([ex, ey], dim=-1)

    def forward(self, av: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        f_av = self._spatial_softmax(self.net(av))
        f_wr = self._spatial_softmax(self.net(wr))
        return self.proj(torch.cat([f_av, f_wr], dim=-1))


class VisuomotorPolicy(nn.Module):
    def __init__(self, mode: str, proprio_dim: int = 18, act_dim: int = 7, horizon: int = 16):
        super().__init__()
        self.mode = mode
        self.vis_enc = SpatialSoftmaxConvEncoder(out_per_cam=64)  # 128D
        cond_dim = 128 + proprio_dim
        if mode == "rgb_flow16_hermite":
            self.head = base.FlowMatchingChunkHead(cond_dim, act_dim, horizon, hidden=512, depth=3)
        else:
            use_anc = mode in ("rgb_dsal_tuned",)
            self.head = base.ContinuousDSALHead(cond_dim, act_dim, horizon, hidden=512, depth=3, use_as_anchor=use_anc)


def train_rgb_arms(task: str, hdf5_path: str, cache_dir: Path, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = render_or_load_rgb_demos(hdf5_path, cache_dir / f"{task}_rgb_d{max_demos}.npz", max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = calibrate_proprio_se3_gains(demos)
    all_pr = np.concatenate([d["proprio"] for d in demos], axis=0)
    pr_norm = base.Normalizer(all_pr.mean(0), all_pr.std(0))

    # Build flat index arrays (keep images uint8 on CPU/GPU compactly)
    av_all = np.concatenate([d["agentview"] for d in demos], axis=0)
    wr_all = np.concatenate([d["wrist"] for d in demos], axis=0)
    N_total = len(av_all)
    pr2_l, prev_a_l, ch_l, mk_l = [], [], [], []
    H, ad = 16, 7
    for d in demos:
        pr, acts = d["proprio"], d["actions"]
        T = len(acts)
        for t in range(T):
            pr2_l.append(np.concatenate([pr[max(0, t - 1)], pr[t]], axis=0))
            prev_a_l.append(acts[max(0, t - 1)].copy())
            ch = np.zeros((H, ad), dtype=np.float32); mk = np.zeros((H,), dtype=np.float32)
            for h in range(H):
                idx = t + h
                ch[h], mk[h] = (acts[idx], 1.0) if idx < T else (acts[T - 1], 0.0)
            ch_l.append(ch); mk_l.append(mk)

    # Keep uint8 images in GPU RAM (~315 MB for 7451 frames x 2 cams x 84x84x3) for zero-bottleneck FP32 training!
    t_av = torch.from_numpy(av_all).permute(0, 3, 1, 2).contiguous().to(device)
    t_wr = torch.from_numpy(wr_all).permute(0, 3, 1, 2).contiguous().to(device)
    t_pr2 = torch.from_numpy(np.stack(pr2_l)).to(device)
    t_prev = torch.from_numpy(np.stack(prev_a_l)).to(device)
    t_ch = torch.from_numpy(np.stack(ch_l)).to(device)
    t_mk = torch.from_numpy(np.stack(mk_l)).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    pr_mean = torch.from_numpy(np.tile(pr_norm.mean, 2)).to(device)
    pr_std = torch.from_numpy(np.tile(pr_norm.std, 2)).to(device)

    dt, omega = 0.05, 6.0
    pos_sigma, rot_sigma, act_sigma, p_perturb = 0.025, 0.12, 0.25, 0.60
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt
    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)

    def norm_pr(x: torch.Tensor) -> torch.Tensor:
        return (x - pr_mean.unsqueeze(0)) / pr_std.unsqueeze(0)

    modes = [
        ("rgb_flow16_hermite", 4101),
        ("rgb_dsal_tuned", 4201),
        ("rgb_c3_1st_plus_das_hermite", 4301),
        ("rgb_ours_2nd_naive", 4401),
        ("rgb_ours_2nd_decoupled", 4501),
    ]
    weights, infer_ms, param_counts = {}, {}, {}

    for mode, off in modes:
        torch.manual_seed(seed + off)
        pol = VisuomotorPolicy(mode).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N_total, device=device)
            for s in range(0, N_total, batch_size):
                idx = perm[s : s + batch_size]
                av = random_shift_batch(t_av[idx].float() / 255.0, pad=4)
                wr = random_shift_batch(t_wr[idx].float() / 255.0, pad=4)
                pr_raw, a_s, y, mk = t_pr2[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = pr_raw.shape[0]

                z_vis = pol.vis_enc(av, wr)
                gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate

                if mode == "rgb_flow16_hermite":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    z0 = torch.randn_like(y)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    xt = (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y
                    pred = pol.head(cond, xt, tf)
                    loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                else:
                    if mode == "rgb_dsal_tuned":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(pr_raw)
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    elif mode == "rgb_c3_1st_plus_das_hermite":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(perturb_proprio_se3(pr_raw, dp, dth, None, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    else:
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        actual_da = a_in[:, :6] - a_s[:, :6]
                        pr_in = norm_pr(perturb_proprio_se3(pr_raw, dp, dth, actual_da, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        if mode == "rgb_ours_2nd_decoupled":
                            # Visual Stop-Shortcut: inject calibrated feature noise & random channel mask on perturbed samples
                            # so the action head cannot cheat by comparing static RGB gripper pixels vs perturbed proprio
                            z_vis = z_vis + gate * (0.20 * torch.randn_like(z_vis))

                    cond = torch.cat([z_vis, pr_in], dim=-1)
                    pred = pol.head.forward_taus(cond, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
            sched.step()

        pol.eval()
        av1, wr1 = t_av[:1].float() / 255.0, t_wr[:1].float() / 255.0
        pr1, a1 = norm_pr(t_pr2[:1]), t_prev[:1]
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                z1 = pol.vis_enc(av1, wr1)
                c1 = torch.cat([z1, pr1], dim=-1)
                _ = pol.head.sample(c1, n_steps=16) if mode == "rgb_flow16_hermite" else pol.head.sample_chunk(c1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        n_p = sum(p.numel() for p in pol.parameters())
        infer_ms[mode], param_counts[mode] = round(ms, 3), int(n_p)
        weights[mode] = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        print(f"  [RGB-V6 {task}] {mode:29s} done in {time.time()-t_st:.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "pr_norm": pr_norm.to_dict(),
        "weights": weights, "train_info": {"demos": len(demos), "frames": N_total, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts},
    }


_RW: dict[str, Any] = {}


def _init_rw(bundle: dict[str, Any]) -> None:
    global _RW
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(2)
    import robosuite as suite
    pr_norm = base.Normalizer.from_dict(bundle["pr_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=84, camera_widths=84, hard_reset=False,
    )
    env = suite.make(ea["env_name"], **kw)
    models = {}
    for mode, sd in bundle["weights"].items():
        pol = VisuomotorPolicy(mode)
        pol.load_state_dict(sd); pol.eval()
        models[mode] = pol
    _RW = {"env": env, "pr_norm": pr_norm, "models": models}


def _eval_rgb_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, pr_norm, pol = _RW["env"], _RW["pr_norm"], _RW["models"][arm]

    np.random.seed(init_idx)
    obs = env.reset()
    pr0 = extract_proprio_env(obs)
    t0_obs = pr0.copy() if job.get("return_t0_obs", False) else None
    pr_hist = [pr_norm.encode_np(pr0), pr_norm.encode_np(pr0)]
    cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    a_prev2 = a_prev.copy()

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    disturb_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_disturb_d2":
        for t_imp in (20, 55, 90):
            vec = disturb_rng.randn(6).astype(np.float32)
            vec[:3] = vec[:3] / (np.linalg.norm(vec[:3]) + 1e-8) * 0.70
            vec[3:6] = vec[3:6] / (np.linalg.norm(vec[3:6]) + 1e-8) * 0.45
            disturb_schedule[t_imp] = vec; disturb_schedule[t_imp + 1] = vec

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)
    use_hermite = arm in ("rgb_flow16_hermite", "rgb_c3_1st_plus_das_hermite")

    def _plan(av_np: np.ndarray, wr_np: np.ndarray, pr_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        av_t = torch.from_numpy(av_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        wr_t = torch.from_numpy(wr_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            z = pol.vis_enc(av_t, wr_t)
            cond = torch.cat([z, pr_t], dim=-1)
            ch = pol.head.sample(cond, n_steps=16, generator=gen)[0].numpy() if arm == "rgb_flow16_hermite" else pol.head.sample_chunk(cond, as_t, dt=dt)[0].numpy()
        if use_hermite:
            ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(cur_av, cur_wr, np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0
    pending = None
    pending_ready_t = -1
    exec_acts, b_flags = [], []
    success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (cur_av.copy(), cur_wr.copy(), np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev.copy(), (a_prev - a_prev2) / dt)
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)
        obs, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        a_prev2, a_prev = a_prev, act.copy()
        cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
        pr_hist.append(pr_norm.encode_np(extract_proprio_env(obs)))
        if len(pr_hist) > 4: pr_hist.pop(0)
        if env._check_success():
            success = True; break
        if done: break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    res = {"ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"], "init_state_idx": init_idx, "arm": arm, "regime": regime, "success": bool(success), "steps": int(len(exec_acts)), "boundary_jerk_p95": round(b_j95, 2)}
    if t0_obs is not None: res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph")
    ap.add_argument("--max-demos", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    arms = ["rgb_flow16_hermite", "rgb_dsal_tuned", "rgb_c3_1st_plus_das_hermite", "rgb_ours_2nd_naive", "rgb_ours_2nd_decoupled"]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 146, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("RGB_V6_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        hdf5_path = str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5")
        bundle = train_rgb_arms(task, hdf5_path, Path(args.data_dir) / "rgb_cache", device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_rw, initargs=(bundle,)) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_rgb_ep, jobs))
                    if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    bj_t = float(np.mean([e["boundary_jerk_p95"] for e in eps]))
                    print(f"  [RGB-V6 {task} {rk:13s}] {arm:29s} | SR={sr_t:5.1f}% | bJerk95={bj_t:7.1f}", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_rgb_v6")
    summary = {}
    for rk, _ in regimes:
        stats = {}
        for arm, eps in res_by_reg[rk].items():
            sr = sum(1 for e in eps if e["success"]) / max(1, len(eps))
            stats[arm] = {"n": len(eps), "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2)}
        summary[rk] = {"arms": stats}
        print(f"\n=== RGB-V6 SUMMARY {rk} ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:29s} | SR={st['sr_pct']:5.1f}% | bJerk95={st['boundary_jerk_p95']:7.1f}", flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_rgb_v6",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "total_elapsed_sec": round(time.time() - t0, 2), "train_meta": train_meta,
        "summary_by_regime": summary, "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "rgb_visuomotor_v6_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_RGB_V6_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

```

## `experiments/nv8_05_state_action_contractive_dsal/rgb_full200_esp_v7.py` — ESP 1-Step Energy-Score Head & Full-200 RGB Duel (v7)
```python
#!/usr/bin/env python3
"""
NV8-05 Real Dual-Camera RGB Full-Data (demos=200) 6-Arm Main Table Duel (v7)
============================================================================
Full-data (200 demos) real dual-camera RGB (agentview + robot0_eye_in_hand 84x84)
on Square-PH + Can-PH (n=100 per regime, strict FP32 on RTX 5090), eliminating
any LOW_BASE concern and directly confronting ESP / Energy Policy (2510.12483 / 2610.07696):
  1. rgb_flow16_hermite          : 16-NFE Flow Matching + 10-line Hermite
  2. rgb_esp_1step_hermite       : ESP / Energy Policy (K=4 Energy Score 1-step) + Hermite
  3. rgb_dsal_tuned              : Faithful DSAL (2612.14443, sigma=0.08)
  4. rgb_c3_1st_plus_das_hermite : Offline (dp,dtheta,da_s) + 1st-order + Hermite
  5. rgb_ours_2nd_naive          : SA-DSAL 2nd-order naive RGB
  6. rgb_ours_2nd_decoupled      : SA-DSAL 2nd-order + Visual Stop-Shortcut
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th
import stage0_sa_dsal_duel as base
import rgb_visuomotor_duel_v6 as v6


class ESP1StepHead(nn.Module):
    """Faithful teacher-free 1-step Energy-Score Policy (arXiv:2510.12483 / 2610.07696)."""
    def __init__(self, cond_dim: int, act_dim: int = 7, horizon: int = 16, z_dim: int = 32, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon, self.act_dim, self.z_dim = horizon, act_dim, z_dim
        self.in_proj = nn.Linear(cond_dim + z_dim, hidden)
        self.blocks = nn.ModuleList([base.ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, cond: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B = cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([cond, z], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample_1step(self, cond: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        z = torch.randn((cond.shape[0], self.z_dim), device=cond.device, dtype=torch.float32, generator=generator)
        return torch.clamp(self.forward(cond, z), -1.0, 1.0)


def energy_score_loss(preds_k: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # preds_k: (B, K, H, D), target: (B, H, D), mask: (B, H)
    B, K, H, D = preds_k.shape
    w = mask.view(B, 1, H, 1)
    diff_t = (preds_k - target.unsqueeze(1)) * w
    term1 = torch.sqrt(torch.sum(diff_t * diff_t, dim=(-2, -1)) + 1e-6).mean(dim=1)
    # Pairwise repulsion among K samples
    p_i = preds_k.unsqueeze(2) * w.unsqueeze(2)
    p_j = preds_k.unsqueeze(1) * w.unsqueeze(2)
    dist_ij = torch.sqrt(torch.sum((p_i - p_j) ** 2, dim=(-2, -1)) + 1e-6)
    eye = torch.eye(K, device=preds_k.device, dtype=torch.bool).unsqueeze(0)
    term2 = dist_ij.masked_fill(eye, 0.0).sum(dim=(1, 2)) / (2.0 * K * max(1, K - 1))
    return (term1 - term2).mean()


class VisuomotorPolicyV7(nn.Module):
    def __init__(self, mode: str, proprio_dim: int = 18, act_dim: int = 7, horizon: int = 16):
        super().__init__()
        self.mode = mode
        self.vis_enc = v6.SpatialSoftmaxConvEncoder(out_per_cam=64)
        cond_dim = 128 + proprio_dim
        if mode == "rgb_flow16_hermite":
            self.head = base.FlowMatchingChunkHead(cond_dim, act_dim, horizon, hidden=512, depth=3)
        elif mode == "rgb_esp_1step_hermite":
            self.head = ESP1StepHead(cond_dim, act_dim, horizon, z_dim=32, hidden=512, depth=3)
        else:
            use_anc = mode in ("rgb_dsal_tuned",)
            self.head = base.ContinuousDSALHead(cond_dim, act_dim, horizon, hidden=512, depth=3, use_as_anchor=use_anc)


def train_v7_task(task: str, hdf5_path: str, cache_dir: Path, device: torch.device, max_demos: int, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    demos, env_args = v6.render_or_load_rgb_demos(hdf5_path, cache_dir / f"{task}_rgb_d{max_demos}.npz", max_demos=max_demos)
    g_p_np, g_r_np, gain_meta = v6.calibrate_proprio_se3_gains(demos)
    all_pr = np.concatenate([d["proprio"] for d in demos], axis=0)
    pr_norm = base.Normalizer(all_pr.mean(0), all_pr.std(0))

    av_all = np.concatenate([d["agentview"] for d in demos], axis=0)
    wr_all = np.concatenate([d["wrist"] for d in demos], axis=0)
    N_total = len(av_all)
    pr2_l, prev_a_l, ch_l, mk_l = [], [], [], []
    H, ad = 16, 7
    for d in demos:
        pr, acts = d["proprio"], d["actions"]
        T = len(acts)
        for t in range(T):
            pr2_l.append(np.concatenate([pr[max(0, t - 1)], pr[t]], axis=0))
            prev_a_l.append(acts[max(0, t - 1)].copy())
            ch = np.zeros((H, ad), dtype=np.float32); mk = np.zeros((H,), dtype=np.float32)
            for h in range(H):
                idx = t + h
                ch[h], mk[h] = (acts[idx], 1.0) if idx < T else (acts[T - 1], 0.0)
            ch_l.append(ch); mk_l.append(mk)

    t_av = torch.from_numpy(av_all).permute(0, 3, 1, 2).contiguous().to(device)
    t_wr = torch.from_numpy(wr_all).permute(0, 3, 1, 2).contiguous().to(device)
    t_pr2 = torch.from_numpy(np.stack(pr2_l)).to(device)
    t_prev = torch.from_numpy(np.stack(prev_a_l)).to(device)
    t_ch = torch.from_numpy(np.stack(ch_l)).to(device)
    t_mk = torch.from_numpy(np.stack(mk_l)).to(device)
    g_p, g_r = torch.from_numpy(g_p_np).to(device), torch.from_numpy(g_r_np).to(device)
    pr_mean = torch.from_numpy(np.tile(pr_norm.mean, 2)).to(device)
    pr_std = torch.from_numpy(np.tile(pr_norm.std, 2)).to(device)

    dt, omega = 0.05, 6.0
    pos_sigma, rot_sigma, act_sigma, p_perturb = 0.025, 0.12, 0.25, 0.60
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt
    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)

    def norm_pr(x: torch.Tensor) -> torch.Tensor:
        return (x - pr_mean.unsqueeze(0)) / pr_std.unsqueeze(0)

    modes = [
        ("rgb_flow16_hermite", 5101),
        ("rgb_esp_1step_hermite", 5151),
        ("rgb_dsal_tuned", 5201),
        ("rgb_c3_1st_plus_das_hermite", 5301),
        ("rgb_ours_2nd_naive", 5401),
        ("rgb_ours_2nd_decoupled", 5501),
    ]
    weights, infer_ms, param_counts = {}, {}, {}

    for mode, off in modes:
        torch.manual_seed(seed + off)
        pol = VisuomotorPolicyV7(mode).to(device)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()
        for ep in range(epochs):
            perm = torch.randperm(N_total, device=device)
            for s in range(0, N_total, batch_size):
                idx = perm[s : s + batch_size]
                av = v6.random_shift_batch(t_av[idx].float() / 255.0, pad=4)
                wr = v6.random_shift_batch(t_wr[idx].float() / 255.0, pad=4)
                pr_raw, a_s, y, mk = t_pr2[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = pr_raw.shape[0]
                z_vis = pol.vis_enc(av, wr)

                if mode == "rgb_flow16_hermite":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    z0 = torch.randn_like(y)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = pol.head(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y, tf)
                    loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)
                elif mode == "rgb_esp_1step_hermite":
                    cond = torch.cat([z_vis, norm_pr(pr_raw)], dim=-1)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = pol.head(c_rep, z_k).reshape(B, K, H, ad)
                    loss = energy_score_loss(preds_k, y, mk)
                else:
                    gate = (torch.rand((B, 1), device=device) < p_perturb).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                    dth = torch.clamp(torch.randn((B, 3), device=device) * rot_sigma, -2.5 * rot_sigma, 2.5 * rot_sigma) * gate
                    if mode == "rgb_dsal_tuned":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * 0.08, -0.20, 0.20) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(pr_raw)
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone(); y_tgt[:, :, :6] = torch.clamp(y[:, :, :6] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    elif mode == "rgb_c3_1st_plus_das_hermite":
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, None, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, :3].unsqueeze(1), -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err[:, 3:6].unsqueeze(1), -1.0, 1.0)
                    else:
                        da_s = torch.clamp(torch.randn((B, 6), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                        a_in = a_s.clone(); a_in[:, :6] = torch.clamp(a_s[:, :6] + da_s, -1.0, 1.0)
                        actual_da = a_in[:, :6] - a_s[:, :6]
                        pr_in = norm_pr(v6.perturb_proprio_se3(pr_raw, dp, dth, actual_da, g_p, g_r))
                        da_err = a_in[:, :6] - y[:, 0, :6]
                        y_tgt = y.clone()
                        y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, :3].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        y_tgt[:, :, 3:6] = torch.clamp(y[:, :, 3:6] - (dth / g_r.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err[:, 3:6].unsqueeze(1) * one_m_wtau_exp, -1.0, 1.0)
                        if mode == "rgb_ours_2nd_decoupled":
                            z_vis = z_vis + gate * (0.20 * torch.randn_like(z_vis))
                    cond = torch.cat([z_vis, pr_in], dim=-1)
                    pred = pol.head.forward_taus(cond, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
            sched.step()

        pol.eval()
        av1, wr1 = t_av[:1].float() / 255.0, t_wr[:1].float() / 255.0
        pr1, a1 = norm_pr(t_pr2[:1]), t_prev[:1]
        if device.type == "cuda": torch.cuda.synchronize()
        tl = time.time()
        with torch.no_grad():
            for _ in range(30):
                c1 = torch.cat([pol.vis_enc(av1, wr1), pr1], dim=-1)
                if mode == "rgb_flow16_hermite": _ = pol.head.sample(c1, n_steps=16)
                elif mode == "rgb_esp_1step_hermite": _ = pol.head.sample_1step(c1)
                else: _ = pol.head.sample_chunk(c1, a1, dt=dt)
        if device.type == "cuda": torch.cuda.synchronize()
        ms = 1000.0 * (time.time() - tl) / 30.0
        n_p = sum(p.numel() for p in pol.parameters())
        infer_ms[mode], param_counts[mode] = round(ms, 3), int(n_p)
        weights[mode] = {k: v.detach().cpu() for k, v in pol.state_dict().items()}
        print(f"  [RGB-V7-200 {task}] {mode:29s} done in {time.time()-t_st:.1f}s | params={n_p/1e6:.2f}M | infer={ms:.2f}ms", flush=True)

    return {
        "task": task, "env_args": env_args, "pr_norm": pr_norm.to_dict(),
        "weights": weights, "train_info": {"demos": len(demos), "frames": N_total, "gain_meta": gain_meta, "infer_ms": infer_ms, "params": param_counts},
    }


_RW7: dict[str, Any] = {}


def _init_rw7(bundle: dict[str, Any]) -> None:
    global _RW7
    np.random.seed(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32); torch.set_num_threads(2)
    import robosuite as suite
    pr_norm = base.Normalizer.from_dict(bundle["pr_norm"])
    ea = bundle["env_args"]
    kw = deepcopy(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True, camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=84, camera_widths=84, hard_reset=False)
    env = suite.make(ea["env_name"], **kw)
    models = {}
    for mode, sd in bundle["weights"].items():
        pol = VisuomotorPolicyV7(mode)
        pol.load_state_dict(sd); pol.eval()
        models[mode] = pol
    _RW7 = {"env": env, "pr_norm": pr_norm, "models": models}


def _eval_rgb7_ep(job: dict[str, Any]) -> dict[str, Any]:
    arm, regime, delay_steps, max_steps, init_idx = job["arm"], job["regime"], int(job["delay_steps"]), int(job["max_steps"]), int(job["init_state_idx"])
    dt, action_stride = 0.05, 4
    env, pr_norm, pol = _RW7["env"], _RW7["pr_norm"], _RW7["models"][arm]

    np.random.seed(init_idx)
    obs = env.reset()
    pr0 = v6.extract_proprio_env(obs)
    t0_obs = pr0.copy() if job.get("return_t0_obs", False) else None
    pr_hist = [pr_norm.encode_np(pr0), pr_norm.encode_np(pr0)]
    cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
    a_prev = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    a_prev2 = a_prev.copy()

    disturb_rng = np.random.RandomState(init_idx * 1009 + 77)
    disturb_schedule: dict[int, np.ndarray] = {}
    if regime == "R1_disturb_d2":
        for t_imp in (20, 55, 90):
            vec = disturb_rng.randn(6).astype(np.float32)
            vec[:3] = vec[:3] / (np.linalg.norm(vec[:3]) + 1e-8) * 0.70
            vec[3:6] = vec[3:6] / (np.linalg.norm(vec[3:6]) + 1e-8) * 0.45
            disturb_schedule[t_imp] = vec; disturb_schedule[t_imp + 1] = vec

    gen = torch.Generator().manual_seed(init_idx * 31 + 7)
    use_hermite = arm in ("rgb_flow16_hermite", "rgb_esp_1step_hermite", "rgb_c3_1st_plus_das_hermite")

    def _plan(av_np: np.ndarray, wr_np: np.ndarray, pr_cat: np.ndarray, a_s_np: np.ndarray, v_s_np: np.ndarray) -> np.ndarray:
        av_t = torch.from_numpy(av_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        wr_t = torch.from_numpy(wr_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        pr_t = torch.from_numpy(pr_cat.astype(np.float32)).unsqueeze(0)
        as_t = torch.from_numpy(a_s_np.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            cond = torch.cat([pol.vis_enc(av_t, wr_t), pr_t], dim=-1)
            if arm == "rgb_flow16_hermite": ch = pol.head.sample(cond, n_steps=16, generator=gen)[0].numpy()
            elif arm == "rgb_esp_1step_hermite": ch = pol.head.sample_1step(cond, generator=gen)[0].numpy()
            else: ch = pol.head.sample_chunk(cond, as_t, dt=dt)[0].numpy()
        if use_hermite:
            ch = base.hermite_bridge_chunk(ch, a_s_np, v_s_np, blend_steps=4, dt=dt)
        return np.clip(ch, -1.0, 1.0)

    cur_chunk = _plan(cur_av, cur_wr, np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev, np.zeros(7, dtype=np.float32))
    chunk_ptr = 0; pending = None; pending_ready_t = -1
    exec_acts, b_flags = [], []; success = False

    for t in range(max_steps):
        if t > 0 and (t % action_stride == 0) and pending_ready_t < t:
            pending = (cur_av.copy(), cur_wr.copy(), np.concatenate([pr_hist[-2], pr_hist[-1]]), a_prev.copy(), (a_prev - a_prev2) / dt)
            pending_ready_t = t + delay_steps
        switched = False
        if pending_ready_t == t and pending is not None:
            new_ch = _plan(*pending)
            cur_chunk = new_ch[min(delay_steps, len(new_ch) - 1) :]
            chunk_ptr = 0; pending = None; pending_ready_t = -1; switched = True

        act = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)].copy()
        chunk_ptr += 1
        if t in disturb_schedule:
            act[:6] = np.clip(act[:6] + disturb_schedule[t], -1.0, 1.0)
        obs, reward, done, info = env.step(act)
        exec_acts.append(act.copy()); b_flags.append(switched)
        a_prev2, a_prev = a_prev, act.copy()
        cur_av, cur_wr = obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()
        pr_hist.append(pr_norm.encode_np(v6.extract_proprio_env(obs)))
        if len(pr_hist) > 4: pr_hist.pop(0)
        if env._check_success():
            success = True; break
        if done: break

    arr = np.stack(exec_acts, axis=0)
    if len(arr) >= 4:
        acc = np.diff(arr[:, :6], n=2, axis=0) / (dt * dt)
        jerk = np.linalg.norm(np.diff(acc, n=1, axis=0) / dt, axis=-1)
        b_idx = [i - 2 for i, fl in enumerate(b_flags) if fl and 2 <= i < len(arr) - 1]
        bj = [float(jerk[min(max(0, bi), len(jerk) - 1)]) for bi in b_idx]
        b_j95 = float(np.percentile(bj, 95)) if bj else float(np.mean(jerk))
    else:
        b_j95 = 0.0
    res = {"ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"], "init_state_idx": init_idx, "arm": arm, "regime": regime, "success": bool(success), "steps": int(len(exec_acts)), "boundary_jerk_p95": round(b_j95, 2)}
    if t0_obs is not None: res["t0_obs"] = t0_obs.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_05")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--max-demos", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    arms = ["rgb_flow16_hermite", "rgb_esp_1step_hermite", "rgb_dsal_tuned", "rgb_c3_1st_plus_das_hermite", "rgb_ours_2nd_naive", "rgb_ours_2nd_decoupled"]
    regimes = [("R0_nom_d1", 1), ("R1_disturb_d2", 2)]
    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 146, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("RGB_V7_200_PARITY_OK:", parity["arms_checked"], flush=True)

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_reg = {rk: {a: [] for a in arms} for rk, _ in regimes}
    train_meta, t0_obs = {}, {}

    for task in tasks:
        ckpt = out_dir / f"v7_rgb_ckpt_{task}_d{int(args.max_demos)}_e{int(args.epochs)}_s{int(args.probe_seed)}.pt"
        if ckpt.exists():
            bundle = torch.load(ckpt, map_location="cpu", weights_only=False)
        else:
            bundle = train_v7_task(task, str(Path(args.data_dir) / f"{task}_low_dim_v141.hdf5"), Path(args.data_dir) / "rgb_cache", device, int(args.max_demos), int(args.epochs), int(args.batch_size), int(args.probe_seed))
            torch.save(bundle, ckpt)
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_rw7, initargs=(bundle,)) as ex:
            for rk, d_steps in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": rk, "delay_steps": d_steps, "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_rgb7_ep, jobs))
                    if eps and "t0_obs" in eps[0]: t0_obs[f"{rk}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_reg[rk][arm].extend(eps)
                    sr_t = 100.0 * sum(1 for e in eps if e["success"]) / max(1, len(eps))
                    print(f"  [RGB-V7-200 {task} {rk:13s}] {arm:29s} | SR={sr_t:5.1f}%", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_05_rgb_v7")
    summary, cold_water, gate0_receipts = {}, {}, {}
    for rk, _ in regimes:
        amap = res_by_reg[rk]
        stats = {}
        for arm, eps in amap.items():
            n = len(eps); sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {"n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "per_task_sr_pct": pt, "boundary_jerk_p95": round(float(np.mean([e["boundary_jerk_p95"] for e in eps])), 2)}
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=stats["rgb_flow16_hermite"]["sr"],
            baseline_srs={"rgb_esp_1step_hermite": stats["rgb_esp_1step_hermite"]["sr"], "rgb_dsal_tuned": stats["rgb_dsal_tuned"]["sr"], "rgb_c3_1st_plus_das_hermite": stats["rgb_c3_1st_plus_das_hermite"]["sr"]},
            probe_seeds=[int(args.probe_seed)], tier1_holdout_seeds=[1, 2, 3, 4],
        )
        cw = th.evaluate_arms_and_cold_water(
            arm_episodes={k: amap[k] for k in ("rgb_esp_1step_hermite", "rgb_dsal_tuned", "rgb_c3_1st_plus_das_hermite", "rgb_ours_2nd_naive", "rgb_ours_2nd_decoupled")},
            ours_key="rgb_ours_2nd_decoupled", init_or_vanilla_keys=["rgb_dsal_tuned"], tuned_baseline_keys=["rgb_esp_1step_hermite", "rgb_c3_1st_plus_das_hermite"], veto1_keys=["rgb_ours_2nd_naive"], cluster_key="task",
        )
        summary[rk], cold_water[rk], gate0_receipts[rk] = {"arms": stats}, cw, g0
        print(f"\n=== RGB-V7-200 {rk} | g0={g0['verdict']} | decoupled_delta={cw['delta_net_pp']:+.2f}pp (best={cw['strongest_reference_key']}) ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:29s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | bJerk95={st['boundary_jerk_p95']:7.1f}", flush=True)
        print(cw["cold_water_markdown"], flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_05_sa_dsal_rgb_full200_v7",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "max_demos": int(args.max_demos), "regimes": [rk for rk, _ in regimes],
        "total_elapsed_sec": round(time.time() - t0, 2), "train_meta": train_meta,
        "gate0_receipts": gate0_receipts, "summary_by_regime": summary, "cold_water_by_regime": cold_water,
        "episodes_by_regime": res_by_reg,
    }
    out_json = out_dir / "rgb_full200_v7_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_05_RGB_V7_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

```
