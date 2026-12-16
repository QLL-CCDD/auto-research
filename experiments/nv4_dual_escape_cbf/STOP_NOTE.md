# STOP_NOTE — NV4-08 (`DUAL-ESCAPE-CBF`, 经独立冷水初审官裁决 `MIRAGE_DETECTED` 诚实止损)

- **课题编号**：`NV4-08`（目录 `experiments/nv4_dual_escape_cbf/`）
- **裁决状态**：`L0_FALSIFIED`（独立冷水初审官 `00773743-61af-49e6-9369-02d3f1c9f587` 书面裁决 `[VERDICT: MIRAGE_DETECTED]`；本人复核后确认核心疑点成立，果断止损，绝不强行排入 Tier-2 浪费算力）
- **止损原因码**：`MIRAGE_DETECTED` + `VETO1_TRIVIAL_BEATEN` + `G5_LOCAL_SLICE_DOMINANCE`
- **实测环境与耗时**：Colab NVIDIA L4 22.5GB，严格 `torch.float32`（`allow_tf32=False`），总计 `2,590.22s`。
- **结果文件**：`experiments/nv4_dual_escape_cbf/results/nv4_dual_escape_cbf_tier1_results.json`

## 一、独立冷水初审官实锤五项硬伤与自我复核结论

1. **基线致残 1（`arm3_single_tangent_veto1` 硬锁 2D `z=0`）**：`run_tier1.py:719-720` 将切向硬编码为 `z=0`，导致其在唯一贡献增益的 `mixed_over_gate`（需沿 `+Z` 越过 `3.3cm` 矮障碍）上被人为卡死在 `0.0%`。
2. **基线致残 2（`arm5_mppi_cbf` 非标准 Receding-Horizon 温启动 MPPI）**：`L737-770` 仅在死锁当步采样单步常值动作且离死锁即被低飞 `u_nom` 拽回，缺乏 `(M, H, 3)` 动作序列温启动及对称 `clear_bonus / ceil_pen` 目标函数；同时 `arm1_bd03` 使用合成高斯 `q_conformal` 并硬置零动作，偏稻草人化。
3. **Part B 严重双标与过拟合错配**：`arm9_neural_dual_escape` 带 12 步滞回锁定并屏蔽 `u_nom`，对照 `arm10_safe_residual_mlp` 未给 12 步锁定（仅死锁当步叠加残差），导致 `+18.89 pp` 混杂了锁定机制而非离散头优势；且 `1.81M` 参数拟合 `200` 条训练样本（参数/样本比 `9,070:1`）。
4. **单切片悬崖主导 + 缺 3 行 `Veto-1` 平凡基线 + 虚拟障碍**：
   - `asymmetric_corridor` 饱和（`MPPI 94%`, `arm6 96%`, `arm7 100%`）；
   - 真正考验 3D 非凸多障碍绕行的 `tall_u_pocket` 几乎全灭（`arm7 8.0%, arm8 4.0%`）；
   - 全集 `+28–29 pp` 几乎 100% 来自 `mixed_over_gate`（`arm7 74%` vs `MPPI 4%`），会被 3 行 `veto1_persistent_z_lift`（死锁时屏蔽 `u_nom` 上抬 12 步）直接追平；
   - `K=3` 障碍仅为数学坐标元组而非 MuJoCo 实体碰撞体。
5. **`arm8` Tabu 推力负优化**：相对 `arm7_no_tabu` 仅 `+1.33 pp (p=0.373 n.s.)`，却将接触力违约从 `0.0%` 恶化至 `4.7%`（`mixed_over_gate` 达 `12.0%`）。

## 二、战略止损与转战决定
不投入额外算力硬磨易被 3 行 `+Z` 锁定与温启动 MPPI 追平的局部几何启发式，零留恋立即止损，全面切换至 **Round 5：`NV4-09 (PHASE-CERT)`**——在 100% 真实 MuJoCo 多通道物理仿真（滑脱、真实 `mj_contactForce`、整臂多连杆避障）上开展高维崩溃相界主动测绘与各向异性共形安全包络认证，并严格前置满配 `Multi-Channel CMA-ES`、`Multi-Channel GP-LSE`、`SPSA-Bisect`、`Random-Ray Bisect` 与 `Isotropic Safe Ball` 等强基线公平单挑。
