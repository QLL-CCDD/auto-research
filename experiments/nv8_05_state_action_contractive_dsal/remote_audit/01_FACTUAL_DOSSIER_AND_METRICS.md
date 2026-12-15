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
