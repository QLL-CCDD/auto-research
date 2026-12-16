# STOP_NOTE — NV1-53 (`PlayBank-SAC`: Rate-Independent Play-Operator State Lifting)

**[SAC 审计状态声明]**：本轮 Tier-1 10 臂 × 2 Seeds 全工况实测明确被强对手 `B5_gru_bptt_icml22`（`34.0%`）与同构杀手消融 `B6_ema_bank_veto1`（`31.0% / 29.0%`）全面反超（净增益为负 **`-10.00 pp`** Std / **`-4.00 pp`** Model-Mismatch），触及 Phase 4 **免审直砍线**，未打扰冷水初审官，直接按红队纪律诚实止损为 `L0_FALSIFIED`。

---

## 一、《冷水四问披露表》

| 问题 | 实测回答（`AdroitHandPen-v1` + 未知异构齿隙 / 未见非同构 Model-Mismatch / `G27` 零失配，140k steps, UTD=0.5, 2 Seeds × 50 paired eps = 100 eps/arm, 严格 FP32） |
|---|---|
| **Q1. 相对最强对照净增益 $\Delta_{\text{net}}$** | 最强无特权对照为 **`B5_gru_bptt_icml22`**（`Std 34.0%`, `MM 27.0%`, `G27 30.0%`, `StdRet +2378.7`）与杀手消融 **`B6_ema_bank_veto1`**（`Std 31.0%`, `MM 29.0%`, `G27 25.0%`）。<br>- `A7_ours_pfb_state`：`Std 24.0%`, `MM 25.0%`, `G27 26.0%` → 相对 `max(B0..B6)` 净增益 **`-10.00 pp`**（Std） / **`-4.00 pp`**（Mismatch）；<br>- `A8_ours_pfb_softinv`：`Std 24.0%`, `MM 20.0%`, `G27 20.0%` → 相对 `max(B0..B6)` **`-10.00 pp`**（Std） / **`-9.00 pp`**（Mismatch）。 |
| **Q2. 分辨区、配对检验与 95% CI** | 处于健康分辨区（`18%–34%`），全 20 次运行均通过 `unique_init_states=50/50/50` 与 `determinism_verified=True`。<br>- `A7` vs `B5_gru_bptt` (`Std`): `dSR = -10.00 pp`, `W-L = 4-14`, McNemar `p = 0.0309`, 95% CI `[-18.00, -2.00]`；<br>- `A7` vs `B6_ema_bank` (`Std`): `dSR = -7.00 pp`, `W-L = 4-11`, McNemar `p = 0.1185`, 95% CI `[-14.00, +0.00]`；<br>- `A7` vs `B6_ema_bank` (`Mismatch`): `dSR = -4.00 pp`, `W-L = 8-12`, McNemar `p = 0.5034`, 95% CI `[-13.00, +5.00]`。 |
| **Q3. 失效边界（Where It Fails）** | ① 在高频连续 24-DoF 灵巧手转笔中不存在长时静止停顿，限制成功率的主要瓶颈是**手-笔接触瞬态惯性与多步观测历史**（`B5_gru_bptt` 凭借 `obs+act` 序列记忆取得 `34%`，甚至超过仅提供特权齿隙的 `O9_oracle 25%` 整整 `+9 pp`！）；<br>② 同维度同编码器下，速率相关指数平滑 `B6_ema_bank`（`31% / 29%`）在 `Std` 与 `Mismatch` 上均优于速率无关硬死区 `Play-Operator`（`24% / 25%`），直接证伪速率无关 Play 算子在该任务上的结构优势。 |
| **Q4. 最小切片样本量与跨 Seed 波动** | 2 Seeds × 50 eps = 100 paired eps/工况。`A7` 两 seed：`Std 32%/16%`, `MM 34%/16%`；`B5_gru`：`40%/28%`；`B6_ema`：`40%/22%`。 |

---

## 二、全 10 臂完整实测对账表

| Arm | Std SR% (AUC) | Mismatch SR% (AUC) | G27 SR% | Std Ret | MM Ret | Wall(s) |
|---|---:|---:|---:|---:|---:|---:|
| `B0_pilar_dr_lr1e4` | 18.0% (18.5%) | 20.0% (19.5%) | 24.0% | +1113.8 | +1104.9 | 565.8 |
| `B1_pilar_dr_lr3e4` | 18.0% (15.3%) | 18.0% (15.5%) | 16.0% | +442.0 | +293.2 | 543.5 |
| `B2_pilar_dr_lr1e3` | 23.0% (21.3%) | 24.0% (20.8%) | 23.0% | +1046.1 | +978.3 | 514.7 |
| `B3_framestack4_veto1` | 21.0% (16.8%) | 20.0% (16.5%) | 24.0% | +1513.2 | +1468.9 | 510.0 |
| `B4_framestack8_veto1` | 19.0% (17.0%) | 18.0% (16.3%) | 18.0% | +752.4 | +690.5 | 567.9 |
| **`B5_gru_bptt_icml22`** | **34.0% (24.3%)** | **27.0% (23.5%)** | **30.0%** | **+2378.7** | **+1924.2** | **923.0** |
| **`B6_ema_bank_veto1`** | **31.0% (22.0%)** | **29.0% (19.3%)** | **25.0%** | **+1347.9** | **+1449.5** | **775.4** |
| `A7_ours_pfb_state` | 24.0% (21.0%) | 25.0% (19.0%) | 26.0% | +1035.7 | +1062.8 | 740.0 |
| `A8_ours_pfb_softinv` | 24.0% (19.0%) | 20.0% (18.0%) | 20.0% | +561.5 | +626.0 | 757.1 |
| `O9_oracle_priv_state` | 25.0% (18.0%) | 19.0% (16.3%) | 24.0% | +645.8 | +528.5 | 508.4 |

---

## 三、核心教训（严格落地 v4.2 Gate-0 铁律）
1. **假缺口教训**：`O9_oracle_priv_state (25%)` 反不如 `B5_gru_bptt (34%)`，说明仅靠特权齿隙信息不足以解释主要性能瓶颈；
2. **后续硬性执行 v4.2 Gate-0 两段式 3D 探针**：任何新课题写多臂 `run_tier1.py` 前，必须先用互斥 `probe_seed` 仅跑 **`Oracle/标称 + 2 最强钢人基线`（含 `GRU-SAC / 3-LR SAC / Blind-DR`）**，通过 `tier1_harness.evaluate_gate0_probe` 确认 **`oracle_sr ≥ 0.60` 且 `oracle_sr - max(base_srs) ≥ +0.15`** 才准动笔写 `Ours` 与多臂！

结果 JSON：`experiments/nv1_playbank_backlash_rl/results/nv1_playbank_tier1_results.json`
脚本：`experiments/nv1_playbank_backlash_rl/run_tier1.py`
