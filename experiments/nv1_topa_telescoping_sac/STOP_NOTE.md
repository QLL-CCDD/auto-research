# STOP_NOTE — NV1-38 (`TOPA-SAC`: KL-Gated On-Policy Soft-Return Telescoping Anchor)

**[SAC 审计状态声明]**：本轮 Tier-1 实测结果触及 Phase 4 **免审直砍线**（相对最强对照基线 `B4_pilar_compound` 的净增益仅 **`+1.00 pp`**，`< +5.0 pp`，McNemar `p=1.0000`），未打扰冷水初审官，直接按红队纪律诚实止损为 `L0_FALSIFIED`（`FALSIFIED_STOPPED`）。

---

## 一、《冷水四问披露表》

| 问题 | 实测回答（`AdroitHandPen-v1`, 140k steps, UTD=0.5, 2 Seeds × 50 paired eps = 100 eps/arm, 严格 FP32 `tf32=False`） |
|---|---|
| **Q1. 相对最强对照净增益 $\Delta_{\text{net}}$** | 最强单臂基线为 **`B4_pilar_compound` (ICML'24)**：`Final_SR = 44.0%` (`AUC_SR = 26.8%`, `Final_Ret = +2491.7`)。<br>- `A8_ours_topa_sac`：`20.0%` (`AUC 16.2%`, `Ret -427.0`) → 相对 `B4_pilar` **`-24.00 pp`**（相对 3-LR 最佳 `B2_sac_ln_lr1e3` `26.0%` 亦为 **`-6.00 pp`**）；<br>- `A9_ours_topa_pilar`：`45.0%` (`AUC 26.4%`, `Ret +2894.6`) → 相对 `B4_pilar` **`+1.00 pp`**（`AUC -0.40 pp`），本质完全打平。 |
| **Q2. 分辨区、配对检验与 95% CI** | 环境处于健康高分辨区（`B0..B2` 3-LR `SAC+LN` 覆盖 `10%–26%`，`B4_pilar` 达 `44%`）。<br>- `A8_ours_topa_sac` vs `B4_pilar_compound`：`dSR = -24.00 pp`, `W-L = 2-26`, exact McNemar `p < 0.0001`, 95% CI `[-33.00, -15.00]`；<br>- `A9_ours_topa_pilar` vs `B4_pilar_compound`：`dSR = +1.00 pp`, `W-L = 9-8`, exact McNemar `p = 1.0000`, 95% CI `[-7.00, +9.00]`；<br>- 全部 20 次运行均满足 `unique_init_states = 50/50` 与 `determinism_verified = true`。 |
| **Q3. 失效边界（Where It Fails）** | ① 24-DoF 灵巧手持续夹紧导致大量关节动作贴近 `tanh` 饱和边界（`|a| → 1`），`atanh` 截断与策略漂移使 `mean_kl_lag` 高达 `97–127`，`exp(-kl/6.0)` 将门控权重 `omega_fresh` 压至 `0.016–0.031`（锚定项被关闭约 98%）；<br>② 即使取消 KL 门控（`B7_offpol_hstep_veto1`, `omega=1.00`），`H=25` 步累积软熵积分反而把 `Q_mean` 推高至 `991.2` 且拉低 `Final_SR` 至 `17.0%`；<br>③ 强行压死 `Q_mean` 的 `B3_unitball_sac`（`Q=-75.4`, `cG_p99=1616`）成功率反跌至 `17.0%`，直接证伪“单靠压低 `Q_mean/cG_p99` 即可提升多指转笔成功率”的假说。 |
| **Q4. 最小切片样本量与跨 Seed 波动** | 2 Seeds × 50 eps = 100 paired eps（每 seed 50 个唯一初始态）。`A8` 两 seed `28% / 12%`；`B4_pilar` `34% / 54%`；`A9_topa_pilar` `36% / 54%`。 |

---

## 二、全 10 臂完整实测对账表

| Arm | 2-Seed Final SR% | 2-Seed AUC SR% | 2-Seed Final Ret | Q_mean | Q_p99 | cG_p99 | Seed 0 / Seed 1 SR |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0_sac_ln_lr1e4` | 21.0% | 18.0% | +5.9 | 295.4 | 1397.0 | 32,115 | 20% / 22% |
| `B1_sac_ln_lr3e4` | 10.0% | 11.4% | -607.8 | 648.2 | 2255.2 | 38,775 | 10% / 10% |
| `B2_sac_ln_lr1e3` | 26.0% | 21.2% | +137.2 | 1652.3 | 4450.8 | 37,832 | 34% / 18% |
| `B3_unitball_sac` (RLC'24) | 17.0% | 12.0% | -398.5 | -75.4 | 133.1 | 1,616 | 14% / 20% |
| **`B4_pilar_compound` (ICML'24)** | **44.0%** | **26.8%** | **+2491.7** | **1555.0** | **5057.2** | **230,473** | **34% / 54%** |
| `B5_lql_hinge_2026` (2026) | 26.0% | 17.2% | +106.3 | 1383.7 | 3730.4 | 67,964 | 32% / 20% |
| `B6_huber_1step_veto1` | 20.0% | 18.2% | +5.9 | 832.9 | 3166.2 | 13,731 | 22% / 18% |
| `B7_offpol_hstep_veto1` | 17.0% | 18.4% | -430.3 | 991.2 | 2611.9 | 44,219 | 14% / 20% |
| `A8_ours_topa_sac` | 20.0% | 16.2% | -427.0 | 825.4 | 2612.5 | 44,745 | 28% / 12% |
| `A9_ours_topa_pilar` | 45.0% | 26.4% | +2894.6 | 1452.0 | 4837.9 | 199,031 | 36% / 54% |

---

## 三、核心教训与战略转向

1. **证伪假说**：在 `AdroitHandPen-v1` 上，`B3_unitball` 将 `Q_mean` 压至 `-75.4` 反而掉到 `17%`，而 `B4_pilar` (`0.5*G_1 + 0.5*G_5`) 即使 `Q_mean = 1555` 也把成功率从 `10%–26%` 飙升到 `44%`（`Ret +2492`）。真正主导 24-DoF 接触转笔成败的是**多步动量信用传播与接触策略学习能力**，而非单纯把标量 `Q` 幅度强压为零。
2. **战略转向**：停止在“固定标称物理下的纯通用 SAC Critic Loss 微调”这一超级红海中继续打转，Cycle 8 转向真正属于接触丰富物理控制的无人区。

结果 JSON：`experiments/nv1_topa_telescoping_sac/results/nv1_topa_tier1_results.json`
脚本：`experiments/nv1_topa_telescoping_sac/run_tier1.py`
