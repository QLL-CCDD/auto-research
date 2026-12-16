# STOP_NOTE — NV4-11 (`TC-BP`) Gate-0 3D 诚实止损记录

- **日期**：2026-12-14
- **终局状态**：`L0_FALSIFIED`（`FALSIFIED_STOPPED`，Gate-0 阶段直砍，未扩多 seed、未打扰独立冷水初审官）
- **实机算力与合规**：`l40s-1` (`P141`), `4767.71s`, 严格 `torch.float32` (`allow_tf32=False`), 独立互斥 `probe_seed=0` (`HalfCheetah-v4` & `Walker2d-v4` 双环境 × 7 钢人臂 × `45,000` 步 SAC, 12 局 CRN 确定性盲测)。数学单元自检与 `assert_arm_parity` 100% 通过。
- **结果文件**：`experiments/nv4_tangent_cone_safelayer/results/nv4_11_gate0_probe_results.json`

---

## 一、Gate-0 3D 实测结果总览（`probe_seed=0`）

| 实验臂（100% 同 SAC、同安全滤波器前向） | `HalfCheetah-v4` EvalRet | `HalfCheetah` ProjAct / Dist | `Walker2d-v4` EvalRet | `Walker2d` Len |
|---|---|---|---|---|
| `arm0_se_rl_dpre` (Kasaura RA-L 2023) | `2559.1 ± 1290.4` | `72.8% / 0.416` | `336.7 ± 126.7` | `202.8` |
| **`arm1_sp_exact_kkt` (OptLayer / BarrierNet)** | **`3334.3 ± 134.3`** | **`55.0% / 0.099`** | `354.3 ± 146.8` | `224.8` |
| `arm2_sp_penalty_c01` (Markgraf TMLR 2026) | `2467.7 ± 169.2` | `61.0% / 0.140` | `315.9 ± 102.3` | `171.5` |
| `arm3_sp_penalty_c10` (Markgraf TMLR 2026) | `2608.8 ± 101.4` | `45.8% / 0.097` | `349.2 ± 76.9` | `189.9` |
| `arm5_sp_ste_identity` (Walter OJCS 2025) | `2093.2 ± 485.9` | `74.9% / 0.502` | `385.6 ± 115.0` | `256.5` |
| `arm6_ablation_tc_axis` (去对偶锥耦合消融) | `3024.9 ± 103.2` | `93.1% / 0.395` | **`424.1 ± 107.5`** | `243.5` |
| **`arm7_ours_tc_bp` (Moreau 切锥, $\lambda=0$)** | **`2323.3 ± 120.4`** | `58.6% / 0.154` | **`352.6 ± 28.6`** | `184.1` |

## 二、证伪根因与核心教训
1. **假痛点被 Gate-0 直接击碎**：在 6D 真实 MuJoCo 状态依赖多面体约束下，切空间仍有足够自由度（$d - |\mathcal{A}| \ge 3$），并不存在 2D 双约束玩具中的全零墙角死锁；经典精确 KKT 隐式微分（`arm1_sp_exact_kkt`）反而拿到 `HalfCheetah-v4` 全场最高分 **`3334.3`**（`Ours` 反输 **`-1011.0`, `0W/12L`**，且低于消融 `arm6` `-701.6`）。
2. **向内法向噪声放大副作用**：在离策略 SAC 训练中，Critic 在约束边界附近存在估计噪声，无条件透传向内法向分量（$\langle g_Q, \hat{n}\rangle < 0$）反而把原本贴功率上限高效奔跑的策略频繁拉离边界，导致双环境均未过关（`Walker2d` `352.6` 同样弱于 `STE 385.6` 与 `AxisAbl 424.1`）。
3. **严格止损**：Gate-0 成功拦截低价值路线，避免浪费 5-Seed Tier-1 大算力，立即 `L0_FALSIFIED` 止损并转向真正“现象先行”的 Round 7 延迟耦合刚体接触瞬态安全控制。
