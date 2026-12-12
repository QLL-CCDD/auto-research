> 📌 **[历史过程文档声明 (2026-12-12)]**：本文件为早期探索/规划过程稿；全仓所有 35 题实时权威结论请一律以唯一事实源 [`docs/ideas/master_idea_ledger.json`](../ideas/master_idea_ledger.json) 与 [`docs/MASTER_IDEA_LEDGER.md`](../MASTER_IDEA_LEDGER.md) 为准。

# 验证问题池（Validation & Active Idea Pool）

> **定位**：从 [参考问题池 (reference_problem_pool.md)](file:///C:/Users/33539/Desktop/auto/auto-research/docs/pools/reference_problem_pool.md) 中通过门禁 `G0` 晋级而来的活跃 Idea 推进看板。
>
> **状态机约定**：`PILOT_QUEUED` → `PILOT_RUNNING` → `PHENOMENON_VERIFIED (G1)` → `INTERVENTION_VERIFIED (G2)` → `SCALING_TO_BENCHMARK (Stage 3)` → `PAPER_READY (G3)` | `STOPPED_FALSIFIED`

---

## 活跃推进看板（更新：2026-12-09 Stage 3 首轮真实 3D RoboMimic 7-DoF 基准打穿！）

| 验证ID | 来源 | 课题名称 | 当前状态 | Stage 3 真实 3D RoboMimic 7-DoF 核心实测亮点 | 完整报告与论文骨架 | 下一步冲刺 |
|---|---|---|---|---|---|---|
| **VAL-01** | `REF-01` | **流形法向恢复力盲区**：零仿真有向恢复审计 (`TRS / DRG`) + 5 行跨架构速度场正则 (`CTRC / v-CTRC`) | **`SCALING_TO_BENCHMARK`（🔥 3D 真实基准首轮全面打穿 + 论文骨架就绪！）** | **100% 原版真实 3D RoboMimic（4,992 回合, 零人造捷径）**：`Square` 5 行 `v-CTRC (sep)` 将 Flow 从 `62.5%/33.3%` 推至 **`77.1% (+14.6%) / 39.6% (+6.3%, 全场第一)`**（$\lambda=0.4/0.8$ 稳健一致）；`Can` 5 行 `CTRC` 将 MLP 扰动闭环从 `66.7% → 91.7% (+25.0%)`、`Flow x1` 至 `97.9%/77.1%`；发现真实含噪人类数据“收缩偏置”（`Exact RACE` 同架构倒挂至 `-0.76/-0.95`），`trs_cos / DRG` 在 `Square` 全 26 跨架构拿 **`ρ=+0.54/+0.51`**（vs RACE `+0.34/+0.23`），MLP 池直接翻转至 **`+0.95/+0.81`**（Top1 `12%→92%`）！ | [Stage 2](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp01_restoring_field_blindspot/results_stage2/summary_stage2.md) \| [**Stage 3 (3D)**](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3.md) \| [**论文骨架+审稿自检**](file:///C:/Users/33539/Desktop/auto/auto-research/docs/manuscripts/val01_paper_blueprint.md) | **🥇 第一冲刺定稿**：统一各架构离线评测口径，补齐 `Lift/Can/Square` 3 seeds（0,1,2）+ 1 项视觉特征扩展，直冲投稿！ |
| **VAL-02** | `REF-02` | **潜噪声雅可比的瓶颈零空间坍缩**：揭穿 `Best-of-N` / `DSRL` 接触瓶颈天花板 + 空间自校准 `NSCS` 破局 | **`SCALING_TO_BENCHMARK`（✅ 3D 全相位 $J_z(s)$ 坍缩谱实测证实；3D 在线 RL 需切 Off-Policy SAC）** | **真实 3D 7-DoF Franka Panda 全相位 $J_z(s)$ 谱（5,426 步真实成功轨迹）**：`Can` 窄抓取瓶颈 `Ctrl_XY` 暴跌 `1.76×`、`Ctrl_R` 暴跌 `1.70×`、`Z/XY` 反转至 `1.37`；`Square` 窄方柱插入瓶颈 `eRank` 跌至 `2.82`、6D 条件数 **`svMax/svMin` 飙升 +51% 至 `21.69`**！真实 3D `Square` 2.5cm 外参偏移（`12.5%`）下 `DSRL` 25 轮卡死 `9.4%`（诚实诊断：小预算 on-policy PPO 对所有 3D 稀疏 RL 方法均不足，下一步升级 Off-Policy SAC + UTD=10–20）。 | [Stage 2](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp02_latent_bottleneck_collapse/results_stage2/summary_stage2.md) \| [**Stage 3 (3D)**](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp02_latent_bottleneck_collapse/results_stage3/summary_stage3.md) | **🥈 第二双轨**：将 3D `Square` 在线 RL 切换为对标官方 DSRL 的 Off-Policy SAC（50k–100k 步）+ 各向异性比联合门控 |

---

## VAL-01 Stage 3 推进卡片（🥇 主攻成稿，瞄准 RSS / CoRL / ICLR 高分目标(待审)+）

- **已打穿证据链（Stage 1 + 2 + 3）**：
  1. **受控 2D + 6-DoF（3 seeds, 324 ckpts）**：5 行离线正则全面救活 MLP (`54.9→100%`) / Chunk (`9.1→97.4%`) / Flow `v-CTRC` (`24.2→90.6%`, 比 ODE 快 2.2×)；`TRS` 选模 Top-1 SR `99.3%` vs Exact RACE `82.7%`（nRegret ↓112×）；证实 Proposition 1 三阶消融。
  2. **100% 原版真实 3D MuJoCo Franka Panda RoboMimic（`Can` & `Square`, 52 ckpts, 4,992 回合）**：
     - `NutAssemblySquare`：`flow_std 62.5%/33.3%` → **`flow_vctrc_sep 77.1% (+14.6%) / 39.6% (+6.3%, 全场冠军)`**（$\lambda=0.4$ 与 $0.8$ 完全一致！），并完整复现 Proposition 1 三阶消融；`chunk_ctrc_ours` 扰动 `+10.4%`、`mlp_ctrc_ours` 标称 `+6.2%`；
     - `PickPlaceCan`：`mlp_ctrc_ours` 物理扰动 **`66.7% → 91.7% (+25.0%)`**，`flow_vctrc_x1` 达 **`97.9%/77.1%`**；
     - **Proposition 2（含噪人类遥操作数据“收缩偏置”）实证打穿**：`mlp_iso_jac` 双双骗过 `Val MSE`（全场最低）与 `Exact RACE`（2.7–3.4×）却真实 3D 崩毁至 `12.5% / 0.0%`；抗噪声无偏指标 `trs_cos / DRG` 在 `Square` 全 26 跨架构获 `ρ = +0.54 / +0.51`（vs RACE `+0.34 / +0.23`），在 MLP 池内直接将相关性从 `-0.76/-0.95` 翻转至 **`+0.95/+0.81`**！
- **Stage 3b 投稿定稿冲刺清单**（详见 [val01_paper_blueprint.md](file:///C:/Users/33539/Desktop/auto/auto-research/docs/manuscripts/val01_paper_blueprint.md)）：
  1. 统一所有架构的离线评测口径（消除 Flow EMA + M=6 均值带来的跨架构尺度漂移），跑齐 **`Lift + Can + Square` × 3 seeds** 完整主表；
  2. 补加 1 个视觉操作基准（冻结视觉表征 + 本体做汇聚对挖掘），彻底消除“仅低维状态”质疑后即可动笔完稿！

---

## VAL-02 Stage 3 推进卡片（🥈 第二篇独立顶会论文，瞄准 CoRL / RSS Oral）

- **已打穿证据链（Stage 1 + 2 + 3 Part A）**：
  1. **受控 2D + 6-DoF（3 seeds）**：2D 瓶颈横向可控能暴跌 `15.5×`，6-DoF 全 5 约束轴同步坍缩；去 Oracle 带噪 Verifier TTS 全 4 档噪声 `NSCS` 高于 `Iso-Noise` (+7.8%–49.7%) 与 `Best-of-64` (0%)；真实无 Oracle 在线 PPO `DSRL` 全锁死 `0%`，`NSCS-RL` 10 轮冲至 `89.8%` (Seed0 `98.4%`) 且 100% 保护 `49.2%` 双模态先验（`ResiP` 坍缩至 `0%`）。
  2. **真实 3D MuJoCo Franka Panda RoboMimic（`Can` 87.5% & `Square` 83.3%, 5,426 步真实成功轨迹）**：首次实测真实 3D 7-DoF 机械臂全相位 $J_z(s)$ 坍缩谱——`Can` 窄抓取瓶颈 `Ctrl_XY ↓1.76×`、`Ctrl_R ↓1.70×`、`Z/XY → 1.37`；`Square` 窄方柱插入瓶颈 `eRank 3.17 → 2.82`、6D 条件数 **`svMax/svMin 14.4 → 21.69 (+51%)`**！真实 3D 外参偏移下 `DSRL` 25 轮卡死 `9.4%`。
- **Stage 3b 攻坚清单**：将真实 3D 在线 RL 升级为对标官方 `DSRL` 的 **Off-Policy SAC（高 UTD=10–20 + 回放池）** + 全轨迹校准各向异性比联合门控，打穿真实 3D 7-DoF 在线适应曲线。
