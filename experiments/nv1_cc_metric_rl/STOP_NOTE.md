> **[SAC 审计状态声明]** 本课题 `NV1-01`（`CC-Metric-v2`）于 `2026-12-13` 在 `4090-D` 真实 3D `robosuite Door`（6 臂 × 2 seeds，严格 `torch.float32`, `allow_tf32=False`）Tier-1 实测中，虽相对默认 `lr=3e-4` 裸 SAC 与 `FrameStack-4` 领先 `+23 ~ +50 pp`，但**相对 3 档独立 LR 调优后的最强满配基线 `B0_indep_sac_lr1e4`（`50.0% / 50.0%`）净增益精确为 `+0.00 pp`（`0W/0L, p=1.000`）**，严格触发 Phase 4 免审直砍（`< +5.0 pp`），正式标记为 **`L0_FALSIFIED` (`FALSIFIED_STOPPED`)**。

# STOP_NOTE — NV1-01 (`CC-Metric-v2`) 诚实证伪止损报告

## 《冷水四问披露表》

| 问题 | 实测诚实披露（`results/nv1_cc_metric_tier1_results.json`, RTX 4090 严格 FP32） |
|---|---|
| **Q1. 满配真基线净增益** | 2-Seed 合并（`n=100` 唯一初始态/套件）：`A5_ours_cc_metric_sac` **`50.00% ± 70.71%`** (`ret=133.05`) / Stiff-HF **`50.00% ± 70.71%`** (`ret=129.65`)；但独立 3-LR 调优基线 **`B0_indep_sac_lr1e4`** 同样取得 **`50.00% ± 70.71%`** (`ret=130.20`) / Stiff-HF **`50.00% ± 70.71%`** (`ret=127.46`)，头对头 **`+0.00 pp (0W/0L, exact McNemar p=1.000)`**。虽胜同 LR `B1 (0.0%)`、`Veto1-FrameStack4 (27.0%)` 与无收缩消融 `B4 (0.0%)`，但按铁律净增益相对 $\max(\text{3-LR 满配基线}, \text{Veto-1})$ 计算为 `0.00 pp < +5.0 pp`，直接止损。 |
| **Q2. 榜单余量与套件拆解** | `robosuite Door` 呈现极端 `0% / 100%` 双峰（Seed 0 全 6 臂均 0%，Seed 1 破开把手即达 100% 且 2.5× 阻尼摩擦零掉点），缺乏 `25%–75%` 平滑分辨梯度。 |
| **Q3. 失效边界（Where It Fails）** | ① 在标称单一物理参数的 `Door` 上，仅将标准 LN-SAC 学习率降至 `1e-4` 即可稳定拿到与 `CC-Metric-v2` 完全一致的成功率；② 值得注意的是消融 `B4_no_shrinkage`（`0.0%`）印证了无收缩门控在自由空间引入噪声确实致命（`m_act=95.3%` vs `A5 30.9%`），但收缩版增益被小 LR 裸 SAC 完全追平。 |
| **Q4. 最小切片样本量与一致性** | 全部 12 组均验证 `unique_init_states = 50/50`、`determinism_verified = True`、零文件描述符泄漏（单常驻 `PersistentVecEnv` 运行 4150s 零报错）。 |

## 沉淀教训（直接指导 Cycle 3）
1. **彻底印证 3-LR 独立扫优铁律的救命价值**：若只比默认 `lr=3e-4` 会错判 `+50 pp` 假大胜；3-LR 扫优当场揭露 `lr=1e-4` 裸 SAC 打平的真相。
2. **Cycle 3 必须转向「真正无法被调 LR 静态策略打平」的强接触非平稳物理偏移任务**（如跨回合剧烈变化或回合内突变的未知摩擦/接触刚度/负载质量/执行器增益与偏置下的在线测试时自适应控制 + 连续接触力约束 `Wipe / Lift / Multi-Physics Contact`）。
