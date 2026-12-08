# 验证问题池（Validation & Active Idea Pool）

> **定位**：从 [参考问题池 (reference_problem_pool.md)](file:///C:/Users/33539/Desktop/auto/auto-research/docs/pools/reference_problem_pool.md) 中通过门禁 `G0`（查新排雷 + 清晰假说 + 可快速先导验证）晋级而来的活跃 Idea 推进看板。
>
> **状态机约定**：
> - `PILOT_QUEUED`：已定义假说与判据，准备上算力跑小实验
> - `PILOT_RUNNING`：正在 GPU 上运行先导现象实验
> - `PHENOMENON_VERIFIED`：门禁 `G1` 通过（核心反直觉现象强、稳、多 seed 复现）
> - `INTERVENTION_VERIFIED`：门禁 `G2` 通过（极简干预稳定击败强基线）
> - `SCALING_TO_BENCHMARK`：正在向标准 3D 具身基准（LIBERO / ManiSkill3 / RoboMimic / `a2r` / 真实数据）扩展并准备写作
> - `STOPPED_FALSIFIED`：先导实验证伪或效应量过弱，已止损归档经验

---

## 活跃推进看板（更新：2026-12-08）

| 验证ID | 来源 | 课题名称 | 当前状态 | 核心实测亮点 | 实验报告 | 下一步推进 |
|---|---|---|---|---|---|---|
| **VAL-01** | `REF-01` | **流形法向恢复力盲区**：零仿真跨轨迹恢复审计 (TRS) + 5 行差分恢复正则 (CTRC) | **`INTERVENTION_VERIFIED` (`G1+G2` 首轮通过，待扩 Flow 速度场级 & Horizon-TRS)** | Shortcut 下 5 行 CTRC 把扰动闭环 SR 从 **`21.6% → 99.2%` (+77.6%)**；证实压小 $\|\nabla_s\pi\|_F$ 与闭环成 **`-0.89`** 强负相关；TRS Top-3 选模均值 **`95.3%` vs MSE/RACE `69.8%` (+25.5%)** | [summary.md](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp01_restoring_field_blindspot/results/summary.md) | Stage 2：Flow 速度场级 CTRC + Horizon-Aware TRS + 迁移至 RoboMimic/PushT/`a2r` |
| **VAL-02** | `REF-02` | **潜噪声雅可比的瓶颈零空间坍缩**：揭穿 Best-of-N / DSRL 接触瓶颈天花板 + NSCS 破局 | **`PHENOMENON_VERIFIED` (`G1` 强通过，`G2` 待在真实 Online RL / 带噪 Verifier 下收口)** | 窄缝瓶颈处横向可控能 `Ctrl_Y` 骤降 **`15.5×`**、各向异性比 `X/Y` 反转 **`12.3×`**；偏移下 Oracle Best-of-512 与 DSRL 上界全为 **`0.0%`**；NSCS 破局至 **`88.3%`** | [summary.md](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp02_latent_bottleneck_collapse/results/summary.md) | Stage 2：校准自适应零空间门控 $\tau$ + 真实在线 RL（DSRL vs 全空间残差 vs NSCS-RL）+ 真实 6-DoF 轨迹 SVD 复现 |

---

## VAL-01 详细推进卡片（来源：`REF-01`）

- **目标会议 / 定位**：CoRL / RSS / ICLR（实证发现 + 控制论离线诊断指标 + 极简离线正则化）
- **Stage 1 Pilot 实测核验结果（`4090-A`, 3 seeds, 192 checkpoints）**：
  - ✅ **H2（强证伪传统平滑假设 + 捷径崩盘）**：`mlp_standard` 和 `chunk_h6_k4` 在 Shortcut 设定下验证集 MSE 仅 `0.0006` 且标称闭环 `100%`，但扰动闭环暴跌至 **`21.6%` / `8.6%`**；施加传统各向同性 Jacobian 惩罚 $\|\nabla_s\pi\|_F$ 反而直接把闭环干崩到 **`0.0%`**，`-JacNorm` 与闭环 SR 呈 **`-0.891`（Clean）/ `-0.696`（Shortcut）强负相关**！
  - ✅ **H3（5 行离线干预炸裂见效）**：`mlp_ctrc_ours` 仅加 5 行离线跨轨迹差分恢复损失（零仿真、零新数据），扰动闭环 SR 从 **`21.6 ± 25.2%` 飙升至 `99.2 ± 1.1%`（+77.6%）**！
  - ✅/⚠️ **H1（离线选模明显领先，跨 Chunk 需升级）**：Shortcut 扰动场景下 `TRS` 的 Top-3 选模均值高达 **`95.3%`**（碾压 `Val MSE` 与 `RACE-Proxy` 的 `69.8%`，+25.5%）；但跨架构 `chunk_h6_k4` 因开环 $k=4$ 步误差放大，单步 `TRS` 高估了它，且 `flow_ctrc_ours` 加在 4-step ODE 终态上仅涨 +3.1%。
- **Stage 2 精准攻关清单**：
  1. 将 CTRC 从 ODE 终态前移到 **OT 速度场层** $\Delta v_\theta(x_t, t; s_j, s_i) \approx \Delta a^*$，验证 Flow Matching 也能从 ~24% 拉升至 90%+；
  2. 将 `TRS` 升级为 **Horizon-Aware TRS**（按策略真实开环执行步长 $k$ 计算多步恢复对齐），并完整实现 `RACE (2611.05838)` 原始状态近邻分母公式作公平强基线；
  3. 迁移到标准 3D/高维具身操作基准（PushT / RoboMimic / `a2r` 真实接触操作数据集）验证跨平台普适性。

---

## VAL-02 详细推进卡片（来源：`REF-02`）

- **目标会议 / 定位**：CoRL / RSS / ICLR（直击 CoRL 2025 Oral `DSRL` 与 `RoboMonkey` 隐性天花板的几何发现 + 零重训破局算法）
- **Stage 1 Pilot 实测核验结果（`4090-A`, 3 seeds, 48s）**：
  - ✅ **H1（极其震撼的 15.5× 坍缩与 12.3× 反转）**：高精度 Flow Matching 基座策略（标称 SR **`82.8%`**，完美 50%-50% 多模态绕障）从自由多模态区进入狭窄插槽瓶颈时，切向可控能 `Ctrl_X` 微升（`0.017 → 0.021`），但横向纠偏可控能 `Ctrl_Y` 断崖式暴跌 **`15.5×`（`0.0603 → 0.0039`）**，各向异性比 `X/Y` 从 `0.45` 反转至 `5.55`（**`12.3×`**），动作横向标准差跌至 **`0.0035`**！
  - ✅ **H2（Best-of-512 与 DSRL 天花板彻底坐实）**：施加微小标定偏移（`shift = 0.075–0.095`）后，即使配备 **完美 Oracle Verifier**，Best-of-N 从 $N=1$ 扩到 **$N=512$** 成功率全程 **`0.0%`**（98%+ 撞死狭缝）；Bounded Latent Steering (`DSRL` 上界) 同样 **`0.0%`** 且潜范数撞墙（`‖z‖/√d = 1.98, max 2.45`）；Unbounded 放开范数立刻引发 OOD 速度场崩坏（83%–98% 在障碍区飞出撞毁）。
  - ⚠️ **H3（破局 0% → 88.3%，但揭示出重要对照设计缺陷）**：初版 NSCS 虽一举打破 0% 天花板至 **`88.3%`**，但在完美 Oracle 下略低于粗暴的 `iso_action_noise`（`91.4%`），根因是 $\tau^2=0.008$ 设过大未在自由空间关门，且完美 Oracle 帮各向同性噪声兜底筛掉了所有撞障坏样本。
- **Stage 2 精准攻关清单**：
  1. 将 NSCS 的零空间门控阈值 $\tau$ 改为**匹配特征值谱尺度的相对/自适应门控**，确认自由空间 `inject_free ≈ 0`、仅在瓶颈零空间精准开启；
  2. **去掉上帝视角 Oracle**，改为真实场景对比：（a）**带噪/不完美 Verifier** 下的 Best-of-N 有效安全采样率与成功率；（b）**真实在线 RL 微调（SAC/PPO）** 对比 `DSRL (纯潜空间)` vs `Action-Residual RL (全动作空间)` vs **`NSCS-RL (潜空间 + 仅瓶颈零空间残差)`** 的样本效率与最终成功率；
  3. 用 `4090-A` 已缓存的真实 6-DoF/7-DoF 机械臂演示数据（`a2r-e10-demos`）或标准 RoboMimic 接触任务，画出真实机械臂全相位 $J_z(s)$ 奇异值坍缩谱！
