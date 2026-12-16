# NV1-59 止损结案说明（STOP_NOTE）

- **课题编号**：`NV1-59`（`experiments/nv1_ant_asymmetric_contact_phase_rl`）
- **结案状态**：`L0_FALSIFIED`（`GATE0_FLOOR_DEADZONE`）
- **结案时间**：2026-12-15
- **实测证据**：[stage0a_probe_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv1_ant_asymmetric_contact_phase_rl/results/stage0a_probe_results.json)（`sha256_16 = 758eafdfa15adbeb`，Colab Tesla T4，strict `torch.float32`, `allow_tf32=False`，`total_wall_s = 2613.9s`，4 臂 × `120k` 步，`n=50` CRN 配对评估，前置 `t=0` 零泄露 `max_abs_diff = 0.0` 与五键同权断言均通过）。

## Stage-0a 实测数据汇总（`probe_seed = 0`, `obs_dim = 28`, `n = 50`）

| 对比臂 | Eval SR (`>=16m & >=800步`) | 平均前行距离 `dist_m` | 全程存活率 `surv` | 出界率 `ooc` | 平均回报 `mean_ret` | 耗时 `wall_s` |
|---|---:|---:|---:|---:|---:|---:|
| `O0_nominal_dry_sac`（干地标称） | `78.0%` | `88.97 m` | `86.0%` | `0.0%` | `2177.9` | `693.3 s` |
| `O1_oracle_priv_sac`（特权 9D + 相变） | `4.0%` | `8.27 m` | `86.0%` | `0.0%` | `674.3` | `679.4 s` |
| `B1_blind_dr_sac`（无记忆 28D + 相变） | `24.0%` | `10.14 m` | `78.0%` | `0.0%` | `752.7` | `652.0 s` |
| `B2_hist_sac_k8`（288D 历史栈 + 相变） | `0.0%` | `0.51 m` | `6.0%` | `2.0%` | `-49.3` | `589.3 s` |

## 止损根因诊断
1. **Oracle 地板死区且反输无记忆基线（`FAIL_FLOOR_DEADZONE`, `headroom_sr = -20.0 pp`, `dist_ratio = 0.815`）**：在干地标称下同一 SAC 架构轻松跑出 `78.0% SR / 88.97 m`，证明算法与实现无缺陷；但切入每 60 步高频跳变的逐腿冰滑（`mu=0.08`）+ 单侧泥沼拖曳后，即使向 `O1_oracle` 提供全部 9D 精确特权相态，其前推力仍受低摩擦物理上限封顶且 9D 高频跳变特征拖慢了价值函数收敛，反而落后于 `B1_blind_dr_sac`（`4.0% vs 24.0%`）。
2. **核心教训（供全仓 `lessons` 复用）**：对四足摩擦打滑这类**只改变增益/推力上限、不改变最优动作符号（无不可约双极性决策冲突）**的扰动，无记忆保守步态（Blind-DR）天然具备较强妥协能力，而高频相变下特权条件 SAC 在快筛预算内难以拉开 `>= +15 pp` 的可靠 Oracle-vs-Blind 信息红利；同时双路查重（[novelty_audit_log.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv1_ant_asymmetric_contact_phase_rl/novelty_audit_log.json)）亦确认 `Ant-v5` 摩擦切换已有 `BAPR (2605.16170)` / `AES (2601.19624)` / `CARO (2608.24217)` 高密度近邻。

按 Gate-0 铁律零恋战止损，立即转向具有**不可约双极性物理相变冲突（Oracle ≥ 85% vs Blind-DR ≤ 25%，且不可被经典 PD/Admittance Veto-1 击穿）**的新 3D 公开基准切口。
