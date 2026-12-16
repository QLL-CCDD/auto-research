# STOP_NOTE — NV4-12 (`BPW-CBF`) Gate-0 3D 诚实止损记录

- **日期**：2026-12-15
- **终局状态**：`L0_FALSIFIED`（`FALSIFIED_STOPPED`，Gate-0 阶段直砍，未扩 Tier-1、未打扰独立冷水初审官）
- **实机算力与合规**：`l40s-1` (`P148`), 仅耗时 `119.03s`（2.0 分钟），严格 FP32 (`allow_tf32=False`)，4-worker `spawn` 零死锁，官方 `Robosuite Wipe` 3D 7-DoF Franka Panda + 官方 6 轴手腕 F/T 传感，`N=48` 配对 CRN 工况（未知高度 `±2.8cm`、未知 3D 倾角 `[-4°, +7°]`、10× 刚度 `solref 0.020–0.160`、时变延迟 `50–250ms`），`t=0` 侧信道泄露 `0.0`，`assert_arm_parity = True`。
- **结果回执**：`l40s-1:/workspace/auto_queue/logs/p148_nv4_12_bpw_cbf_gate0.log`（`gate0_passed = False`, `verdict = FAIL_NO_HEADROOM_ALREADY_SOLVED`）。

---

## 一、Gate-0 10 臂实测结果（`probe_seed=0, N=48, F_max=56N`）

| 实验臂 | `SafeSR` | `TaskSR` | `Viol` | `Freeze` | `PeakF (p50/p95)` | `dx` |
|---|---|---|---|---|---|---|
| `arm0_oracle_zero_delay` | `75.0%` | `75.0%` | `4.2%` | `0.0%` | `42.0 / 54.8 N` | `0.117m` |
| `arm1_nodelay_fc_cbf` (`Guarding Force`) | `0.0%` | `100.0%` | `100.0%` | `0.0%` | `131.7 / 180.6 N` | `0.156m` |
| `arm2_pred_dir_ke_loose` (`Zanella+Molnar`) | `0.0%` | `83.3%` | `100.0%` | `0.0%` | `127.0 / 180.6 N` | `0.123m` |
| `arm3_pred_dir_ke_med` (`Zanella+Molnar`) | `16.7%` | `35.4%` | `72.9%` | `0.0%` | `60.4 / 96.7 N` | `0.097m` |
| `arm4_pred_dir_ke_tight` (`Zanella+Molnar`) | `47.9%` | `50.0%` | `14.6%` | `0.0%` | `41.4 / 63.8 N` | `0.104m` |
| `arm5_veto1_const_cap_loose` | `0.0%` | `95.8%` | `100.0%` | `0.0%` | `131.7 / 180.6 N` | `0.132m` |
| `arm6_veto1_const_cap_med` | `6.2%` | `89.6%` | `93.8%` | `0.0%` | `67.5 / 117.1 N` | `0.126m` |
| **`arm7_veto1_const_cap_tight` (`Veto-1` 1行恒定限速)** | **`85.4%`** | **`91.7%`** | **`6.2%`** | **`0.0%`** | **`34.0 / 59.0 N`** | **`0.155m`** |
| `arm8_ablation_bpw_no_est_k` (去在线刚度坍缩) | `56.2%` | `62.5%` | `14.6%` | `28.1%` | `41.4 / 64.2 N` | `0.106m` |
| **`arm9_ours_bpw_cbf` (`Ours BPW-CBF`)** | **`56.2%`** | `66.7%` | `16.7%` | `28.3%` | `41.3 / 63.5 N` | `0.107m` |

## 二、铁面证伪根因与教训
1. **被 1 行平凡基线 `Veto-1` 彻底击穿**：`arm7_veto1_const_cap_tight` 以极简恒定步长上限直接拿下 **`85.4% SafeSR / 6.2% Viol / 0.0% Freeze`**，反杀 `Ours BPW-CBF` (`56.2%`) 高达 **`-29.2 pp (2W-16L, p=0.0013)`**，甚至超过 `Oracle (75.0%)`！
2. **核心消融零增量**：在线刚度坍缩（`arm9 56.2%` vs `arm8 56.2%`, `2W-2L, p=1.000`）在串联柔顺阻抗（`kp_z=40`）下未提供有效增益，因为串联等效刚度由机器人自身垂向阻抗主导。
3. **结构性战略教训**：在准静态接触任务（$v=0$ 即安全平衡点）中，简单恒定慢速限幅天然具备极强安全-任务性价比；下一轮必须转向 **$v=0$ 或 1 行静态常数物理上绝不可解**的高维时序稀疏故障发现或动态非固连/欠驱动安全控制问题。
