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

## 活跃推进看板

| 验证ID | 来源 | 课题名称 | 当前状态 | 实验目录 | 下一步门禁 |
|---|---|---|---|---|---|
| **VAL-01** | `REF-01` | **流形法向恢复力盲区**：零仿真跨轨迹恢复审计 (TRS) 与 5 行差分恢复正则 (CTRC) | `PILOT_RUNNING` | [exp01_restoring_field_blindspot](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp01_restoring_field_blindspot) | `G1 + G2`（4090-A 多架构 × 多 seed 先导实测） |
| **VAL-02** | `REF-02` | **潜噪声雅可比的瓶颈零空间坍缩**：揭穿 Best-of-N 与 DSRL 接触瓶颈天花板及 NSCS 破局 | `PILOT_RUNNING` | [exp02_latent_bottleneck_collapse](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp02_latent_bottleneck_collapse) | `G1 + G2`（4090-A Flow Policy 全相位 SVD 谱 + 偏移瓶颈实验） |

---

## VAL-01 详细推进卡片（来源：`REF-01`）

- **目标会议 / 定位**：CoRL / RSS / ICLR（实证发现 + 控制论离线诊断指标 + 极简离线正则化）
- **核心假说与事前通过判据（防 HARKing）**：
  - **H1（离线选模碾压）**：在跨训练周期、跨正则化、跨架构（MLP-BC / Action-Chunking / Flow Matching / Isotropic-Jacobian-Reg / Shortcut-Prone）组成的完整 checkpoint 池中，纯离线 **TRS（Transverse Restoring Score）** 与真实闭环成功率的 Spearman $\rho$ 显著高于 `Val MSE`、`RACE-Proxy` 和 `Jacobian Norm`（判据：$\rho_{\text{TRS}} \ge 0.75$ 且优于 `Val MSE` 至少 $+0.25$）。
  - **H2（反直觉相变）**：复现“验证 MSE 持续降低甚至更低，但闭环成功率崩盘”的典型现象（过拟合 / 捷径特征 / 各向同性压平梯度），并证实 **TRS 提前下降 / 暴跌** 精准捕获该失效。
  - **H3（极简干预见效）**：仅加 5 行离线 **CTRC（跨轨迹差分恢复一致性）** 正则（不增加数据、不碰仿真器），在带扰动闭环评测中相对标准 BC / Flow Matching 及普通 Jacobian 范数正则显著提升成功率（判据：扰动条件下绝对成功率提升 $\ge +15\%$，跨 3 seeds 稳定）。
- **实验记录**：待 `4090-A` Pilot 跑完后回填实测数据与结论。

---

## VAL-02 详细推进卡片（来源：`REF-02`）

- **目标会议 / 定位**：CoRL / RSS / ICLR（直击 CoRL 2025 Oral `DSRL` 与 `RoboMonkey` 隐性天花板的几何发现 + 零重训破局算法）
- **核心假说与事前通过判据（防 HARKing）**：
  - **H1（相位依赖各向异性坍缩）**：在“多模态绕障 + 狭窄对接插槽”连续控制任务上训练高精度标准 Flow Matching Policy（标称成功率 $\ge 85\%$），精确计算全相位 $J_z(s) = \partial G_\theta(z;s)/\partial z$ 奇异值谱：瓶颈相位相比自由空间多模态相位，最小/横向奇异值骤降 $\ge 5\times$，且切向可控能远大于横向纠偏可控能（显著各向异性错位）。
  - **H2（Best-of-N 与 Latent Steering 天花板）**：施加微小瓶颈偏移（模拟标定/sim-to-real 偏差）后，即使配备 **Oracle Verifier**，Vanilla Best-of-N（$N=1\to 512$）与有界潜空间 Steering（DSRL 上界）在瓶颈处陷入明显成功率天花板；若强行放开潜噪声范数 $\|z\|$，则触发范数爆炸与 OOD 动作畸变。
  - **H3（NSCS 极简破局）**：仅靠在线少量样本协方差识别近零空间方向并注入小幅互补残差（**Null-Space Complementary Steering**），在同等总扰动预算下相对 Vanilla Best-of-N 与 Bounded Latent Steering 绝对提升成功率 $\ge +25\%$，且在自由空间保持多模态先验。
- **实验记录**：待 `4090-A` Pilot 跑完后回填实测数据与结论。
