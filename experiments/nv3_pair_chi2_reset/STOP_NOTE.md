> **[SAC 审计状态声明]** `NV3-01 (PAIR-CHI2-RESET)` 经 `4090-C` 严格 FP32 真实 3D 闭环 Tier-1 实测（`1135.05s`，`Fuse-1` 自动早停）已诚实证伪止损（`L0_FALSIFIED` / `VETO1_TRIVIAL_BEATEN`）。净增益 `-28.13 pp < +5.0 pp`，按客观分流门禁免审直砍、零留恋结案。

# `NV3-01 (PAIR-CHI2-RESET)` 诚实证伪止损报告（STOP_NOTE）

### 🧊 冷水四问硬核披露表（v4.0 强制置顶）

| 冷水四问 | 硬核实测披露（来源：`results/nv3_01_pair_chi2_reset_tier1.json`，严格 FP32 `allow_tf32=False`） |
|---|---|
| **Q1. 满配真基线净增益是多少？** | 在 `Step 0` 独立 3-LR 扫描 `{1e-4 (0.0%), 3e-4 (62.5%), 5e-4 (82.81%)}` 锁定最优 `lr = 5e-4` 后，`contact_stochastic_3d`（`button-press-topdown-v3`, `n=128` 唯一态, 2 Seeds）实测：**`Ours (PAIR-CHI2-RESET) = 15.62%`**（Seed0 `31.25%` / Seed1 `0.0%`），显著落后于 **`SFL p(1-p) = 43.75%`**（Seed0 `87.5%` / Seed1 `0.0%`）与 **`Uniform (OmniReset) = 32.03%`**（Seed0 `64.06%` / Seed1 `0.0%`）；相对 $\max(\text{Uniform}, \text{SFL}) = 43.75\%$ 净增益 **$\Delta_{\text{net}} = -28.13\text{ pp}$**（相对 `Uniform` 为 **`-16.41 pp`**），触发预设 `EARLY_STOP_FUSE1_OURS_TRAILS_BASE_BY_8PP` 自动早停省卡。 |
| **Q2. 榜单余量与单骨干拆解在哪？** | `Uniform-PPO` 处于 `32.03%` 黄金分辨区（`clean_zone = 35.41%`, `noisy_zone = 21.88%`），非饱和、非致残；5 臂全量无隐藏：`SFL 43.75%` > `Uniform 32.03%` > `Ours 15.62%` > `PLR-GAE 0.0%` = `SFL+RevChi2 0.0%`。 |
| **Q3. 在哪里不成立 / 证伪根因？** | **全线证伪两大物理/统计根因**：① **同态成对采样的批多样性腰斩税（Paired Diversity Tax）**：同 16 轨迹/轮预算下，成对分叉把每轮 On-Policy PPO 批中的唯一初始状态覆盖数从 16 腰斩为 8，显著抬高策略梯度方差、拖慢收敛；② **在线未收敛期信噪比湮没**：实际 3D 策略早期自身探索方差压过滑脱区信号，`Ours` 滑脱区采样占比 `23.24%` 几乎与 `SFL (23.82%)` 无异，白交 50% 状态多样性税而未换来足够去噪收益。 |
| **Q4. 最小切片样本量够不够？** | 每 seed 严格覆盖全部 `M = 64` 唯一初始状态（`unique_init_states == 64` 断言通过），2 seeds 共 `n = 128` 评估轨迹/臂（Seed 0 确定性复测 `deterministic_invariance_verified == true`），`Fuse-1` 提前止损避免无效烧卡。 |

---

## 核心教训沉淀（回写 NV3 后续选型铁律）
- **严禁牺牲 On-Policy 同轮状态多样性换取成对去噪**：在有限并行环境数（$N=16$）的 On-Policy PPO 中，把单轮批拆成 `N/2` 对同态复制会直接削减 50% 的批内状态多样性，负效应远大于理论上的方差解耦收益；
- **下一步切换**：立即释放令牌，切入不牺牲任何采样多样性、仅改造分布式 Critic 投影算子的 **`NV3-02 (CLIFF-MIX-HL)`**（接触悬崖反均值坍缩双动作混合 HL-Gauss 贝尔曼备份）。
