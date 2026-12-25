# AR108-02 (`MarkovFlow-WM`) Stage-0a / Stage-0b 实证报告与诚实止损提案（PROPOSE STOP）

- **课题编号与分支**：`AR108-02` | `remote-exp/AR108-02` | `experiments/remote_20261225_AR108_02_markovflow_wm`
- **执行裁定提案**：**`STOP`（Stage-0a 全面通过；Stage-0b 触发全部 4 项核心止损红线，其中核心机制对比出现符号反转）**
- **硬件与精度合同（G12）**：全 22 组实测均在**同一张物理 GPU** `NVIDIA RTX PRO 6000 Blackwell Server Edition`（`GPU-33ec6d84-3d81-c163-475a-b898e6a9f29f`）上严格 `torch.float32` + `allow_tf32=False` + `cudnn.deterministic=True` 完跑，每臂训练 30 epochs × 220 steps = 6,600 梯度步充分收敛（`seed=101`，严格未触碰 `holdout_seeds=[303..707]`）。
- **基准与零导航红线**：严格 `OGBench Visual Manipulation ONLY`（`visual-cube-single-play-v0`, `64×64` RGB, Clean + Textured-Table 零物理改动对比），**零导航/零迷宫**；`action_repeat=3`（`control_hz=16.67 Hz`），全部 5 自由度无锁轴。
- **上卡前硬断言**：
  - `assert_zero_t0_leakage(atol=1e-6)`：**`True`**（Clean vs Textured-Table 物理状态 `max_abs_diff = 0.0`，像素均差 `65.01 / 255`）；
  - `assert_arm_parity`（5 键 `action_dim=5, obs_dim=12288, max_steps=5, action_limit=1.0, control_hz=16.67`）：**`True`**；
  - 评测集标定：`n_eval = 36` 个唯一跨接触桌面推块子目标（`unique_eval_seeds=36` 零取模复用，`mean_disp = 9.74 cm`, `min_disp = 5.52 cm >= 5.5 cm`，MuJoCo 真值 Oracle CEM `SR@4cm = 100.0%`，原轨迹回放 `86.1%`，随机动作 `11.1%`）。

---

## 冷水四问（Cold-Water Summary）

- **Q1（$\Delta_{\text{net}}$ 净增益）**：
  - `Ours_MarkovFlow_Strict`（$\lambda_{\mathrm{inv}}=0$）相对平铺纯似然 `NFWM_PureNLL`：Clean 为 **`-27.8 pp`**（`36.1%` vs `63.9%`），Textured-Table 为 **`+27.7 pp`**（`33.3%` vs `5.6%`）；
  - **致命一击**：相对同架构静态先验对照 `Veto1_StaticPrior_SplitFlow`（$z^n \sim \mathcal{N}(0, I)$ 静态 i.i.d. 先验），`Ours_MarkovFlow_Strict` **双双大幅倒挂**：Clean **`-16.7 pp`**（`36.1%` vs `52.8%`）、Textured-Table **`-19.5 pp`**（`33.3%` vs `52.8%`），直接击穿 `>= +8.0 pp` 硬门槛；
  - 相对 `NFWM_Full_InvDyn`（`λ=5`）：Clean **`-30.6 pp`**（`36.1%` vs `66.7%`，击穿 `-2.0 pp` 硬门槛），Textured-Table 持平（`33.3%` vs `33.3%`）；
  - 相对 64D 非可逆强基线（同 `~6 ms` 延迟）：Clean 上落后 `Veto1e_LeWM_PixRecon` **`-11.1 pp`**（`36.1%` vs `47.2%`），Textured-Table 上落后 `LeWM_SIGReg` **`-25.0 pp`**（`33.3%` vs `58.3%`）及 `Veto1e_LeWM_PixRecon` **`-22.3 pp`**（`33.3%` vs `55.6%`）；
  - 仅**同卡壁钟提速**（**`15.2×`**：`5.99 ms` vs `91.30 ms`）与**精确像素可逆性**（`recon_l2 = 1.69e-5 ~ 2.98e-5 < 1e-4`）达标。
- **Q2（主证区 vs 护栏区）**：Clean 与 Textured-Table 均严格独立分列，无混池。主证区（Textured-Table）确实复现了平铺 `NFWM_PureNLL` 的 `-27.7 pp` 规划崩溃且零重训 `Veto1d` 救不回，但引入自治时序先验 $p_\psi(z_{t+1}^n \mid z_t^n)$ 并未将方块状态驱入 $z^d$，反而不如去掉 $p_\psi$ 的静态先验 `Veto1_StaticPrior_SplitFlow`。
- **Q3（Where It Fails / 根因剖析）**：
  - 训练日志（`G20` 核验无 bug，全臂平滑收敛）揭示了**精确的负单调机理反转**（Textured-Table 三组同骨干拆分流）：
    - `Veto1_StaticPrior_SplitFlow`（无时序 $p_\psi$）：`val NLL = -4.144` → `nll_zd = 1.100` → `R²_cube_gap = +0.191` → **`SR@4cm = 52.8%`**；
    - `Ours_MarkovFlow_Strict`（自治时序 $p_\psi$）：`val NLL = -4.228`（密度似然更好！）→ `nll_zd = 1.198` → `R²_cube_gap = +0.065` → **`SR@4cm = 33.3%`**；
    - `Abl_WeakCoupled_p_psi`（低秩单向弱耦合 $p_\psi$）：`val NLL = -4.232`（密度似然最好！）→ `nll_zd = 1.218` → `R²_cube_gap = -0.022` → **`SR@4cm = 25.0%`**。
  - **科学机理**：在时间平滑的视觉操作轨迹中（且方块在 `~53.5%` 步中静止或小幅滑移），拥有 `12,224` 维高容量的时序持久化模型 $p_\psi(z_{t+1}^n \mid z_t^n) \approx \mathcal{N}(z_t^n, \sigma^2)$ 即使**不看动作 $a_t$**，也能极低成本预测平滑演化的前景方块与机械臂状态，从而**大幅削弱定理 1 期望的信息论驱逐压力**——给 $p_\psi$ 越强的时序/弱耦合表达力，整体视频密度 NLL 越低，反而越多物理状态滞留在 $z^n$ 中，导致紧凑 $z^d$ 的 `R²_cube_gap` 与 CEM 规划 SR 同步单调恶化！相反，静态 i.i.d. 先验 `Veto1_StaticPrior_SplitFlow` 剥夺了 $z^n$ 的一切时序记忆，才迫使所有跨帧连续信息向 $z^d$ 聚集（但即便如此其 `R²_cube_gap = +0.150 / +0.191` 仍未达 `0.30`，且未能打赢 `NFWM_Full_InvDyn` Clean 或 `LeWM_SIGReg`/`Veto1e_LeWM_PixRecon` Textured）。
- **Q4（实测独立样本量）**：`seed=101` × `n_eval=36` 唯一跨接触推块子目标 × 2 纹理档位（Clean + Textured-Table）× 11 组评测项 = 22 组完整同卡评测（792 次闭环视觉 MPC 回合）。因在充分收敛的 `seed=101` 上已同时击穿 4 项硬止损门槛且核心对比方向完全反转，遵循外审修补第 3 条与防盲目烧卡原则，未继续空耗 `seed=202` 算力。

---

## 一、Stage-0a + Stage-0b 完整实测数值表（`results/results.json`，同卡严格 FP32）

### 1.1 Clean 桌面（`seed=101`, `n_eval=36`, `mean_init_err=9.74 cm`）

| 阶段 | 实验臂（共享 `SharedConvFlowEncoder` 消除骨干混杂） | `SR@3.5cm` | `SR@4cm` | `SR@5cm` | 终态误差 (cm) | 进展 `prog` | 同卡壁钟 `H=5` (ms) | `val NLL / loss` | `R²_cube` (`z^d / z^n / gap`) | `R²_arm` (`z^d / z^n / gap`) | 可逆/重构 `L2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| 0a | `NFWM_PureNLL` (12,288D, $\lambda_{\mathrm{inv}}=0$) | 61.1% | **63.9%** | 72.2% | 3.73 | 0.612 | 91.47 | -4.608 | 0.3736 (full) | 0.4171 (full) | `1.52e-5` |
| 0a | `Veto1d_PureNLL_CondNLL` (0重训, 尺度不变) | 66.7% | **66.7%** | 77.8% | 3.72 | 0.620 | 92.24 | — | 0.3736 (full) | 0.4171 (full) | `1.52e-5` |
| 0a | `Veto1d_PureNLL_VarWeightedL2` (0重训, 方差加权) | 52.8% | **58.3%** | 75.0% | 3.86 | 0.595 | 91.98 | — | 0.3736 (full) | 0.4171 (full) | `1.52e-5` |
| 0a | `NFWM_Full_InvDyn` (12,288D, $\lambda_{\mathrm{inv}}=5$) | 52.8% | **66.7%** | 77.8% | 3.98 | 0.588 | 91.30 | -4.150 | 0.3277 (full) | 0.4978 (full) | `1.16e-5` |
| 0a | `Veto1_NFWM_Anchored_NoSplit` (12,288D+$t=0$锚) | 5.6% | **8.3%** | 11.1% | 8.42 | 0.132 | 91.77 | -4.616 | 0.3262 (full) | 0.3250 (full) | `1.49e-5` |
| 0a | `LeWM_SIGReg` (64D 非可逆 JEPA) | 16.7% | **25.0%** | 44.4% | 6.41 | 0.346 | 5.96 | 0.082 | 0.3673 (64D) | 0.4177 (64D) | N/A |
| 0a | `Veto1e_LeWM_PixRecon` (64D LeWM+重构) | 41.7% | **47.2%** | 66.7% | 4.74 | 0.534 | 6.06 | 0.103 | 0.5042 (64D) | 0.3820 (64D) | `5.7037` |
| 0a | `Veto1_AE_Flow` (64D AE-WM, $\lambda_{\mathrm{inv}}=0$) | 22.2% | **33.3%** | 52.8% | 5.61 | 0.428 | 5.91 | -0.304 | 0.3438 (64D) | 0.3883 (64D) | `7.0108` |
| **0b** | **`Ours_MarkovFlow_Strict`** (64D+$p_\psi$自治) | 33.3% | **36.1%** | 47.2% | 5.43 | 0.433 | **5.99** | -4.483 | `0.298 / 0.302 / -0.004` | `0.377 / 0.339 / +0.038` | `1.69e-5` |
| **0b** | **`Veto1_StaticPrior_SplitFlow`** (64D+静态先验) | 50.0% | **52.8%** | 75.0% | 4.25 | 0.567 | **5.88** | -4.519 | `0.441 / 0.291 / +0.150` | `0.432 / 0.311 / +0.121` | `1.59e-5` |
| **0b** | **`Abl_WeakCoupled_p_psi`** (64D+VideoFlow弱耦合) | 38.9% | **41.7%** | 55.6% | 4.94 | 0.479 | **5.95** | -4.480 | `0.324 / 0.304 / +0.020` | `0.413 / 0.346 / +0.068` | `1.80e-5` |

### 1.2 Textured-Table 强静态纹理桌面（`seed=101`, `n_eval=36`, `mean_init_err=9.74 cm`）

| 阶段 | 实验臂 | `SR@3.5cm` | `SR@4cm` | `SR@5cm` | 终态误差 (cm) | 进展 `prog` | 同卡壁钟 `H=5` (ms) | `val NLL / loss` | `R²_cube` (`z^d / z^n / gap`) | `R²_arm` (`z^d / z^n / gap`) | 可逆/重构 `L2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| 0a | `NFWM_PureNLL` (12,288D, $\lambda_{\mathrm{inv}}=0$) | 5.6% | **5.6%** | 13.9% | 8.51 | 0.121 | 91.21 | -4.347 | 0.2625 (full) | 0.3792 (full) | `2.28e-5` |
| 0a | `Veto1d_PureNLL_CondNLL` (0重训, 尺度不变) | 5.6% | **8.3%** | 11.1% | 8.50 | 0.120 | 91.90 | — | 0.2625 (full) | 0.3792 (full) | `2.28e-5` |
| 0a | `Veto1d_PureNLL_VarWeightedL2` (0重训, 方差加权) | 2.8% | **2.8%** | 5.6% | 8.90 | 0.081 | 91.73 | — | 0.2625 (full) | 0.3792 (full) | `2.28e-5` |
| 0a | `NFWM_Full_InvDyn` (12,288D, $\lambda_{\mathrm{inv}}=5$) | 22.2% | **33.3%** | 36.1% | 6.37 | 0.342 | 91.29 | -3.793 | 0.2607 (full) | 0.3898 (full) | `2.05e-5` |
| 0a | `Veto1_NFWM_Anchored_NoSplit` (12,288D+$t=0$锚) | 25.0% | **27.8%** | 52.8% | 5.91 | 0.397 | 91.81 | -4.307 | 0.3015 (full) | 0.3409 (full) | `2.84e-5` |
| 0a | `LeWM_SIGReg` (64D 非可逆 JEPA) | 47.2% | **58.3%** | 66.7% | 4.49 | 0.542 | 5.99 | 0.077 | 0.4351 (64D) | 0.3329 (64D) | N/A |
| 0a | `Veto1e_LeWM_PixRecon` (64D LeWM+重构) | 47.2% | **55.6%** | 69.4% | 4.36 | 0.552 | 5.96 | 0.081 | 0.3796 (64D) | 0.3868 (64D) | `6.8696` |
| 0a | `Veto1_AE_Flow` (64D AE-WM, $\lambda_{\mathrm{inv}}=0$) | 33.3% | **36.1%** | 52.8% | 5.75 | 0.417 | 5.96 | -0.299 | 0.3500 (64D) | 0.4079 (64D) | `9.9943` |
| **0b** | **`Ours_MarkovFlow_Strict`** (64D+$p_\psi$自治) | 22.2% | **33.3%** | 44.4% | 5.91 | 0.378 | **6.19** | -4.228 | `0.348 / 0.284 / +0.065` | `0.357 / 0.348 / +0.009` | `2.98e-5` |
| **0b** | **`Veto1_StaticPrior_SplitFlow`** (64D+静态先验) | 44.4% | **52.8%** | 61.1% | 4.39 | 0.545 | **5.91** | -4.144 | `0.404 / 0.213 / +0.191` | `0.307 / 0.279 / +0.028` | `2.62e-5` |
| **0b** | **`Abl_WeakCoupled_p_psi`** (64D+VideoFlow弱耦合) | 22.2% | **25.0%** | 30.6% | 6.54 | 0.326 | **5.93** | -4.232 | `0.261 / 0.282 / -0.022` | `0.335 / 0.350 / -0.015` | `3.07e-5` |

---

## 二、逐项对照预注册门禁与止损裁定

| 门禁条目 | 预注册门槛 | 实测值（Clean / Textured） | 判定 |
|---|---|---|---|
| Stage-0a 健康带 | 基线 SR $\in [30\%, 85\%]$ | `NFWM_Full_InvDyn` `66.7% / 33.3%`；`LeWM+PixRecon` `47.2% / 55.6%` | **PASS** |
| Stage-0a 纯 NLL 掉点 | `NFWM_PureNLL` 跌 $\ge 15\text{ pp}$ | Textured 暴跌 **`-27.7 pp`**（`5.6%` vs `33.3%`），且 `Veto1d` 救不回（`8.3% / 2.8%`） | **PASS** |
| Stage-0a 延迟墙 | `NFWM` 慢于 64D $\ge 5\times$ | **`15.2×`**（`91.3 ms` vs `6.0 ms`，同骨干同卡严密 FP32） | **PASS** |
| Stage-0b vs `NFWM_PureNLL` | $\ge +15.0\text{ pp}$ | Clean `-27.8 pp` / Textured `+27.7 pp` | **FAIL (Clean)** |
| Stage-0b vs `Veto1_StaticPrior_SplitFlow` | $\ge +8.0\text{ pp}$ | Clean **`-16.7 pp`** / Textured **`-19.5 pp`**（**方向完全反转**） | **HARD FAIL** |
| Stage-0b vs `NFWM_Full_InvDyn` | $\ge \text{Full} - 2.0\text{ pp}$ | Clean **`-30.6 pp`** / Textured `0.0 pp` | **HARD FAIL (Clean)** |
| Stage-0b 壁钟提速 | $\ge 10\times$ | **`15.2×`**（`5.99 ms` vs `91.30 ms`） | **PASS** |
| Stage-0b 方块探针分化 | $R^2_{\text{cube}}(z^d) - R^2_{\text{cube}}(z^n) \ge 0.30$ | `Ours_Strict`: **`-0.004` / `+0.065`**；`WeakCoupled`: **`+0.020` / `-0.022`** | **HARD FAIL** |
| Stage-0b 精确像素可逆 | $\|x - f^{-1}(f(x))\|_2 < 10^{-4}$ | `1.69e-5 ~ 3.07e-5`（全流臂达标） | **PASS** |
| 外审 `Veto1e` 竞争门槛 | 打赢 64D `LeWM+PixRecon` / `LeWM` | Clean `-11.1 pp` / Textured `-22.3 ~ -25.0 pp` | **HARD FAIL** |

---

## 三、可供后续研究复用的新线索（Leads）

1. **意外正发现（反向机制）**：在纯似然可逆拆分流中，**静态 i.i.d. 噪声先验 `Veto1_StaticPrior_SplitFlow`**（而非自治马尔可夫先验 $p_\psi(z_{t+1}^n \mid z_t^n)$）在 Clean (`52.8%`) 与 Textured-Table (`52.8%`) 上保持了零掉点的纹理不变性（而平铺 `NFWM_Full_InvDyn` 从 `66.7%` 掉至 `33.3%`，平铺 `NFWM_PureNLL` 崩至 `5.6%`），且推理加速 `15.4×`；原因在于剥夺 $z^n$ 的时间记忆后，唯有进入 $z^d$ 的信息能享受跨帧预测似然增益。
2. **明确墓碑教训（供台账 `lessons` 复用）**：在连续平滑控制轨迹中，给高维干扰补空间 $z^n$ 配置自治时序持久化先验 $p_\psi(z_{t+1}^n \mid z_t^n)$ 会适得其反——它为静止或慢变小物体提供了“免动作搭便车”的时序似然通道，反而降低了 $z^d$ 的可控物理状态富集度与下游规划性能。
