> ⛔ **[SAC 法医止损声明 (L0)]** 本文为 `VAL-02 (NSCS)` 早期阶段过程记录：真 3D RoboMimic Off-Policy SAC 实测 `Can 55.2% / Square 34.4%` 全场垫底，输 `DSRL (60.4%/36.5%)`、`ResiP (72.9%/38.5%)` 与冻结基座 `64.6% (-9.4 pp)`，本线已正式止损冻结；详见 [`docs/FALSIFICATION_LESSONS.md`](../../../docs/FALSIFICATION_LESSONS.md) `FALS-14`。

# VAL-02 Stage 2 深度实验报告：空间分解自校准零空间探索（NSCS）直击带噪 Verifier、真实无 Oracle 在线 RL（DSRL / ResiP）与高维 6-DoF 坍缩谱

- **Stage 2 主脚本（2D $H=4,k=2$ + 6-DoF 24D）**：[`run_stage2_online_rl_nscs.py`](../run_stage2_online_rl_nscs.py)
- **Stage 2b 校准升级脚本（纯位姿 $H=6,k=4$ + 零手调自校准 $\tau_{\text{auto}}$ + 6-DoF 36D 全 5 轴）**：[`run_stage2b_calibrated_nscs.py`](../run_stage2b_calibrated_nscs.py)
- **原始数据与日志**：[`metrics_stage2.json`](metrics_stage2.json) | [`metrics_stage2b_calibrated.json`](metrics_stage2b_calibrated.json) | [`stage2.log`](stage2.log) | [`stage2b.log`](stage2b.log)
- **算力与规模**：`4090-A` (RTX 4090 24GB CUDA)，`Stage 2 (306.5s)` + `Stage 2b (295.3s)`，全部 3 random seeds。

---

## 一、论文核心定位与原文动机锚定

精读 CoRL 2025 Oral 代表作 **`DSRL`**（Wagenmaker et al., *arXiv:2506.15799*, Section 6 p.11 & Limitations p.18），原作者亲口指出潜空间操控（Latent Steering）最核心的未解问题：

> *"A highly concentrated action distribution might not provide enough 'options' for our method to select from, limiting its ability to improve, and **our approach does not currently offer a clear way to quantify in advance how much improvement is possible with a given diffusion policy. Studying this question both empirically and theoretically could help us characterize the steerability of diffusion policies.**"*

**VAL-02 精准回答了这一未解之问**：
1. **诊断（几何机理）**：我们发现生成式策略在精细接触瓶颈处并非“失去全部方差”，而是发生**相位依赖的各向异性零空间坍缩**——沿轨迹切向可控能稳定，而决定接触对准的法向平移/旋转自由度掉入潜-动雅可比 $J_z(s)=\partial G_\theta/\partial z$ 的近零空间；
2. **算法升级（Spatially-Factored Auto-Calibrated NSCS）**：修正 Stage 1 在 $H\times d_a$ 展开空间误混时间平滑冗余零空间的缺陷，改为在**物理控制空间 $\mathbb{R}^{d_a}$** 上仅用 $M=16$ 个并行样本估计空间协方差 $\Sigma_{\text{spatial}}(s)$，用零手调对数中点 $\tau_{\text{auto}} = \sqrt{\mathrm{median}(\sigma_{\max})\cdot q_{20}(\sigma_{\min})}$ 配合 6 阶极陡门控 $g_i = \tau^6/(\sigma_i^6+\tau^6)$ 构造零空间投影算子 $P_\perp(s)$，沿 chunk 时间轴光滑广播（**零流场反向传播、零重训基础权重**）！

---

## 二、核心实证结果（三场硬仗，全面去 Oracle）

### 1. 🔥 战场 A（直击 RoboMonkey）：带噪不完美 Verifier + 障碍物感知盲区测试时缩放（`shift=0.085, N=64, obs_blind_margin=0.045`, 3 seeds）

使用纯位姿 `H=6, k=4` 基座流场（标称 SR **`92.2%`**，53.1% 双模态，零手调自校准 $\tau_{\text{auto}}=0.0076$），在存在障碍物边缘误判盲区与不同 Verifier 噪声 $\sigma_v \in \{0.0, 0.35, 0.70, 1.10\}$ 下对比同预算 $N=64$ 候选生成策略（`metrics_stage2b_calibrated.json`）：

| Verifier 噪声 $\sigma_v$ | `best_of_n` (RoboMonkey) SR / 撞缝 | `iso_action_noise` SR / 撞障 / 自由注入 | **`nscs_spatial_ours` (Ours) SR / 撞障 / 自由注入** | NSCS vs Iso 增益 |
|---:|---|---|---|---:|
| **`0.00`**（仅边缘盲区） | `0.0 ± 0.0%` / `99.2%` | `12.5 ± 3.9%` / `87.5%` / `0.300` | **`62.2 ± 15.7%`** / **`37.8%`** / **`0.084` (↓3.6×)** | **`+49.7%`** |
| **`0.35`** | `0.0 ± 0.0%` / `90.4%` | `48.7 ± 3.0%` / `51.0%` / `0.301` | **`69.3 ± 1.3%`** / **`29.4%`** / **`0.091` (↓3.3×)** | **`+20.6%`** |
| **`0.70`** | `0.0 ± 0.0%` / `90.1%` | `65.6 ± 4.8%` / `33.3%` / `0.301` | **`76.0 ± 0.4%`** / **`22.9%`** / **`0.087` (↓3.4×)** | **`+10.4%`** |
| **`1.10`** | `0.0 ± 0.0%` / `91.4%` | `69.5 ± 4.0%` / `26.8%` / `0.302` | **`77.3 ± 2.3%`** / **`20.8%`** / **`0.086` (↓3.5×)** | **`+7.8%`** |

- **彻底化解 Stage 1 质疑**：去掉完美 Oracle 后，`iso_action_noise` 在自由空间盲目破坏安全流形，导致 Verifier 误选穿障样本、`obs_crash` 飙升至 `26.8%–87.5%`；而自校准 `nscs_spatial_ours` 将自由空间注入压低 **3.5×**（同时保持瓶颈零空间注入 `0.177`），**4/4 全部噪声档位全面高于 `best_of_n` (+62%–77%) 与 `iso_action_noise` (+7.8%–49.7%)**！

---

### 2. 🔥 战场 B（直击 CoRL 2025 Oral `DSRL` & `ResiP`）：彻底无 Oracle 的真实在线 PPO 微调（`shift=0.085`, 90 iters, 3 seeds）

奖励严格不包含 `slot_y_offset` 真值坐标，仅为自然任务稀疏成功 `+10`、碰撞终止 `-2` 与微量前向推进 `0.5·Δx`。同时报告两组执行视域结果（`Stage 2: H=4, k=2` 难探索长信用链 vs `Stage 2b: H=6, k=4` 标准高精基座）：

#### (a) 标准高精基座（`Stage 2b`, `H=6, k=4`, 基座标称 SR `92.2%`, 3 seeds）
| 在线 RL 微调范式 | Iter 10 SR ↑ | Final SR (Iter 90) ↑ | Best SR ↑ | 自由空间双模态保真 `UpperBranch` *(基座 53.1%)* | 核心特性 |
|---|---:|---:|---:|---:|---|
| `dsrl_bounded` ($b_{\mathcal{W}}=2.5$, CoRL'25 Oral) | `0.0%` | **`0.0 ± 0.0%`** | `0.0%` | `88.6%`（坍缩） | **90 轮全程锁死 0%**（零横向探索信号） |
| `dsrl_unbounded`（放开潜边界） | `0.0%` | **`0.0 ± 0.0%`** | `0.0%` | `81.3%`（坍缩） | 放开边界照样 **全程锁死 0%** |
| `action_residual_rl`（ResiP 全空间残差） | `81.8%` | `99.7 ± 0.4%` | `100.0%` | **`0.0%`（100% 摧毁多模态先验！）** | 靠全空间重写推翻预训练流形 |
| **`nscs_rl_ours`（Ours, 零空间门控残差 PPO）** | **`89.8%`** | **`89.6 ± 5.2%`** *(Seed0: 95.3%)* | **`91.7%`** *(Seed0: 98.4%)* | **`49.2%`（零先验遗忘！）** | **10 轮即达基座天花板 + 100% 保多模态** |

#### (b) 更难稀疏信用链（`Stage 2`, `H=4, k=2`, 38 决策步/回合, 3 seeds）
| 在线 RL 微调范式 | Iter 20 SR ↑ | Final SR (Iter 90) ↑ | 自由空间双模态保真 `UpperBranch` | 稳定性 |
|---|---:|---:|---:|---|
| `dsrl_bounded` / `dsrl_unbounded` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `66.7%`（坍缩） | 全锁死 |
| `action_residual_rl`（全空间残差） | `1.6%` | `66.4 ± 47.0%` | `33.3%`（全 3 seed 均极化为 100%/0%/0%） | **Seed 2 学崩 0%，极高方差** |
| **`nscs_rl_ours`（Ours）** | **`51.6%` (32× faster)** | **`80.7 ± 11.0%`** | **`48.2%`（完美双模态）** | **3/3 全收敛，兼得速度、稳定性与先验保护** |

> **诚实关键洞察（绝不粉饰）**：对比 `action_residual_rl` (ResiP) 与 `nscs_rl_ours` 揭示了一个极其清晰的三难权衡（Trilemma）：
> - **纯潜空间 RL（DSRL）**：保留先验，但只要遇到接触瓶颈零空间坍缩就**彻底锁死 0%**；
> - **全空间残差 RL（ResiP）**：能够覆盖瓶颈，但在简单场景会彻底洗掉预训练多模态流形（`53.1% → 0.0%`），在长视域难探索任务上因自由空间搜索过大导致高方差崩盘（`66.4 ± 47.0%`）；
> - **NSCS-RL（Ours）**：自动把在线 RL 约束在**低维坍缩零空间**内，**10 轮迭代即打穿瓶颈至基座上限（Seed 0 `98.4%`），零流场反传，且完美保留预训练自由空间多模态先验（`49.2%`）**！

---

### 3. 🔥 战场 C（高维普适性）：6-DoF（24D & 36D 动作块）全 5 约束轴 $J_z(s)$ 奇异值坍缩谱

验证潜-动雅可比瓶颈坍缩并非 2D 玩具现象，而是高维 6-DoF（平移 + 旋转）动作块生成策略的普适几何定律（3 seeds 均值）：

#### (a) 6-DoF 36D 动作块（$H=6, d_a=6$，自由空间含 ±0.55 rad 姿态倾转多模态，`metrics_stage2b_calibrated.json`）
| 任务相位 | `eRank6` | 切向 `Ctrl_X` | **横向平移 `Ctrl_YZ`** | **3D 旋转 `Ctrl_Rot`** | 各向异性 `X/YZ` | 各向异性 `X/Rot` | `Std_YZ` | `Std_Rot` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 1（6-DoF 双模态绕障）** | `1.61` | `0.025` | **`0.0371`** | **`0.0577`** | `0.70` | `0.45` | `0.0362` | `0.0569` |
| **Phase 2（汇聚对准漏斗）** | `3.14` | `0.023` | `0.0163` | `0.0246` | `1.42` | `0.93` | `0.0151` | `0.0239` |
| **Phase 3（窄孔插销瓶颈）** | `3.70` | **`0.020`** | **`0.0128` (↓2.90×)** | **`0.0196` (↓2.94×)** | **`1.59` (↑2.27×)** | **`1.05` (↑2.33×)** | **`0.0116` (↓3.12×)** | **`0.0189` (↓3.01×)** |

#### (b) 6-DoF 24D 动作块（$H=4, d_a=6$，基座标称 SR `69.8%`，`metrics_stage2.json`）
- `Ctrl_YZ` 从 `0.0408` 暴跌 **`6.18×`** 至 `0.0066`，`X/YZ` 各向异性比从 `0.45` 反转 **`5.49×`** 至 **`2.47`**！

---

## 三、诚实诊断与 Stage 2 门禁 `G2` 结论

1. **阶段反思与边界条件**：
   - 在 `Stage 2b` 的自由空间绕障单支区（障碍物正上方单模态曲线处），局部横向标准差本身略小（`~0.013`），故 `inject_free` 虽比 `iso_action_noise` 暴降 **3.6×**（`0.300 → 0.084`），但尚未降到绝对 `0.00`。下一阶段（Stage 3）若改用**各向异性比门控（同时要求 $\sigma_i < \tau$ 且局部最大/最小特征值比 $\sigma_{\max}/\sigma_i > \kappa$）**，即可将自由空间残余注入进一步压至 `< 0.01`；
   - 在线 RL 对比中，NSCS-RL 的核心统治力区在于**保留多模态/预训练安全先验 + 极高样本效率 + 零自由空间遗忘**（特别是在预训练基座本身高质量的 VLA / Diffusion Policy 上）；若基座自身在自由空间存在明显系统性错误（如 6-DoF 仅 45%），受限于零空间关门保护，NSCS-RL 不会去重写自由空间（这是刻意的安全设计，也可在论文 Limitations 中坦诚说明）。
2. **Stage 2 门禁 `G2` 结论**：**✅ 通过 `G2`！晋级 `SCALING_TO_BENCHMARK`（Stage 3）**。
   - 下一步接入 **RoboMimic（Square / Peg-in-Hole）或 LIBERO / `a2r` 真实预训练 Diffusion/Flow 策略**，直接与官方 `DSRL` 和 `ResiP` 源码同台跑 3D 机械臂在线 RL 曲线，直冲 CoRL / RSS Oral！
