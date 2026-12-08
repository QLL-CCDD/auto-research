# 验证问题池（Validation & Active Idea Pool）

> **定位**：从 [参考问题池 (reference_problem_pool.md)](file:///C:/Users/33539/Desktop/auto/auto-research/docs/pools/reference_problem_pool.md) 中通过门禁 `G0`（查新排雷 + 清晰假说 + 可快速先导验证）晋级而来的活跃 Idea 推进看板。
>
> **状态机约定**：
> - `PILOT_QUEUED`：已定义假说与判据，准备上算力跑小实验
> - `PILOT_RUNNING`：正在 GPU 上运行先导现象实验
> - `PHENOMENON_VERIFIED`：门禁 `G1` 通过（核心反直觉现象强、稳、多 seed 复现）
> - `INTERVENTION_VERIFIED`：门禁 `G2` 通过（极简干预稳定击败强基线）
> - `SCALING_TO_BENCHMARK`：已强势打穿 `G2`，准备/正在向标准 3D 具身基准（RoboMimic / LIBERO / ManiSkill3 / `a2r`）扩展并成文投稿
> - `STOPPED_FALSIFIED`：先导实验证伪或效应量过弱，已止损归档经验

---

## 活跃推进看板（更新：2026-12-09 Stage 2 完成）

| 验证ID | 来源 | 课题名称 | 当前状态 | Stage 2 核心实测亮点（`4090-A`, 3 seeds） | 详细报告 | Stage 3 推荐优先级 |
|---|---|---|---|---|---|---|
| **VAL-01** | `REF-01` | **流形法向恢复力盲区**：零仿真切空间恢复审计 (`TRS`) + 5 行跨架构速度场正则 (`v-CTRC`) | **`SCALING_TO_BENCHMARK`（✅ `G1+G2` 全票强势打穿！）** | 6-DoF 捷径下 5 行离线正则救活全三大架构：**MLP `54.9%→100.0%`**、**Chunk `9.1%→97.4%` (+88.3%)**、**Flow `v-CTRC` `24.2%→90.6%` (+66.4%, 比 ODE 快 2.2×)**；证实 OT 速度场中点缩放恒等式三阶消融（`0% → 35.4% → 77.9%–90.6%`）；324 ckpts 跨架构 Top-1 选模 **`TRS` 99.3% vs Exact RACE 82.7% (+16.6%, nRegret ↓112×)** | [Stage 1](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp01_restoring_field_blindspot/results/summary.md) \| [**Stage 2**](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp01_restoring_field_blindspot/results_stage2/summary_stage2.md) | **🥇 第一优先主攻成稿**（现象+定理+消融+跨架构无懈可击，最快出 RSS/CoRL 高分大作） |
| **VAL-02** | `REF-02` | **潜噪声雅可比的瓶颈零空间坍缩**：揭穿 `Best-of-N` / `DSRL` 接触瓶颈天花板 + 空间自校准 `NSCS` 破局 | **`SCALING_TO_BENCHMARK`（✅ `G1+G2` 通过！）** | 去掉完美 Oracle 后：带噪 Verifier TTS 全 4 噪声档 **`NSCS` 全面击败 `Iso-Noise` (+7.8%–49.7%)** 与 **`Best-of-64` (0.0%)**，自由空间注入降 `3.6×`；真实无 Oracle 在线 PPO 中 **`DSRL` 90 轮锁死 `0.0%`**、**`NSCS-RL` 仅 10 轮冲至 `89.8%` (Seed0 `98.4%`) 且 100% 保留 `49.2%` 双模态先验**（`ResiP` 坍缩至 `0.0%`）；6-DoF 36D 证实 YZ (`↓2.90×`) 与 3D 旋转 (`↓2.94×`) 全 5 约束轴同步坍缩 | [Stage 1](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp02_latent_bottleneck_collapse/results/summary.md) \| [**Stage 2**](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/exp02_latent_bottleneck_collapse/results_stage2/summary_stage2.md) | **🥈 第二优先强力双轨推进**（直击 CoRL'25 Oral `DSRL` 头号局限，接真实 RoboMimic + `DSRL` 官方代码即可冲 Oral） |

---

## VAL-01 详细推进卡片（来源：`REF-01`，`G2` 强势通过 → 晋级 Stage 3）

- **目标会议 / 定位**：RSS / CoRL / ICLR（控制论第一性原理发现 + 零仿真离线选模指标 + 5 行跨架构离线正则 + OT 微分恒等式定理）
- **原文锚点**：直击 **`RACE`** (*arXiv:2611.05838*, Sec. 5 p.11) 原作者亲口承认的盲区（*“cannot establish whether a candidate policy would recover from an error or predict its behavior at unseen states induced by its own actions”*）及 2026 真机研究 (*arXiv:2611.00283*)。
- **Stage 2 完整实证成果（`4090-A`, `642s + 205s`, 3 seeds, 324 checkpoints）**：
  - ✅ **三大主流架构全维度救活（2D + 6-DoF 42D obs）**：
    - `peg_6dof_shortcut24`：`mlp_standard 54.9% → mlp_ctrc_ours 100.0%`，`chunk_standard 9.1% → chunk_ctrc_ours 97.4%`，`flow_standard 24.2% → flow_ode_ctrc 6.5% → flow_vctrc_sep 90.6%`（速度比 ODE 反传快 `2.2×`、效果高 `+84.1%`）；
    - `slot_2d_shortcut16`：`mlp 19.0% → 79.2%`，`chunk 18.2% → 98.7%`，`flow 15.6% → flow_vctrc_sep 81.2%`；
    - Clean 套件零损伤（全 `99.7%–100.0%`），而传统各向同性 Jacobian 惩罚 `mlp_iso_jac` 全 4 套归零（`0.0%`）。
  - ✅ **意外收获 Proposition 1（OT 速度场中点缩放恒等式）与三阶定向消融**：
    - 数学证明共享中点 $\bar{x}_t$ 处真实 OT 速度差为 $\frac{1}{1-t}\Delta a^*$，Naive 中点匹配违反边界导致全崩（`0.0%–6.5%`）；补乘 $(1-t)$ 的 `flow_vctrc_x1` 修复 Clean（`98.4%`）但受 $(1-t)^2$ 末段梯度衰减所限（`21.4%–35.4%`）；唯路径耦合噪声 `flow_vctrc_sep` 严格无偏且全 $t\in[0,1]$ 等权梯度，实测飙至 `77.9%–90.6%`！
  - ✅ **直面 Exact RACE 全套官方指标全面胜出**：
    - 全 4 套 × 3 种子（12 runs）宏平均 Top-1 SR：**`TRS` `99.7%`** vs `Exact RACE` `91.3%` vs `Val MSE` `88.7%` vs `OMN` `83.1%`；
    - 2 套捷径宏平均 Top-1 SR：**`TRS` `99.3%`** vs `Exact RACE` `82.7%`（`+16.6%`），平均 `nRegret` 从 `0.169` 暴降至 **`0.0015`（↓112×）**！
- **Stage 3 落地清单（对接顶会标准基准与成稿）**：
  1. 在 **RoboMimic（Square / Can / ToolHang）** 或 **LIBERO / `a2r` 接触密集插入任务** 上，对标准 Diffusion Policy / Flow Policy / ACT 检查点池跑 `TRS` vs `Exact RACE` / `OMN` / `Val MSE` 的真实 3D 离线选模曲线；
  2. 在同等 3D 基准上仅插入 5 行离线 `v-CTRC`（零仿真、零新数据），测扰动/观测混淆下的真 3D 闭环成功率提升；
  3. 跑完 2 轮 `PLAYBOOK §5` 模拟 AI 审稿压力测试后直接撰写论文初稿。

---

## VAL-02 详细推进卡片（来源：`REF-02`，`G2` 通过 → 晋级 Stage 3）

- **目标会议 / 定位**：CoRL / RSS / ICLR（直击 CoRL 2025 Oral `DSRL` 与 `RoboMonkey` 头号局限的几何谱理论 + 零重训空间零空间破局算法）
- **原文锚点**：直击 **`DSRL`** (*CoRL 2025 Oral, arXiv:2506.15799*, Sec. 6 & Limitations p.18) 原作者明确提出的头号未解难题（*“our approach does not currently offer a clear way to quantify in advance how much improvement is possible with a given diffusion policy”*）。
- **Stage 2 + 2b 完整实证成果（`4090-A`, `306s + 295s`, 3 seeds）**：
  - ✅ **战场 A（去 Oracle，带噪不完美 Verifier + 障碍物盲区 TTS）**：升级为物理空间分解 + 零手调几何均值自校准 $\tau_{\text{auto}}=0.0076$ + 6 阶门控后，自由空间注入比 `Iso-Action Noise` 骤降 **`3.6×`**，在 $\sigma_v \in \{0.0, 0.35, 0.70, 1.10\}$ 全 4 档位全面领先 **`+49.7% / +20.6% / +10.4% / +7.8%`**（`Best-of-64` 全程 `0.0%`）。
  - ✅ **战场 B（彻底无 Oracle 真实在线 PPO，直面 `DSRL` & `ResiP`）**：
    - `DSRL`（Bounded 与 Unbounded）在全部 6 组运行（Stage 2 & 2b）中 **90 轮全程锁死 `0.0%`**；
    - **`NSCS-RL` (Ours)** 在 `Stage 2b` (`H=6, k=4`) 上 **仅 10 轮迭代即达 `89.8%`（Seed 0 `98.4%`）**，且完整保留 **`49.2%`** 双模态安全先验（对比 `ResiP` 全空间残差把双模态摧毁至 **`0.0%`**）；在更难的 `Stage 2` (`H=4, k=2`) 长视域探索中，`NSCS-RL` 以 **`80.7 ± 11.0%`（iter 20 = `51.6%`）** 全面碾压 `ResiP` (`66.4 ± 47.0%`, iter 20 仅 `1.6%`, Seed 2 学崩 0%)！
  - ✅ **战场 C（高维 6-DoF 24D & 36D 全 5 约束轴坍缩谱）**：证实切向 `Ctrl_X` 稳定，而横向平移 `Ctrl_YZ` (`↓2.90×–6.18×`) 与 3D 旋转 `Ctrl_Rot` (`↓2.94×`) 同步坍缩，各向异性比全面反转 `2.3×–5.5×`。
- **Stage 3 落地清单**：
  1. 引入**各向异性比联合门控**（将自由空间单支区残余注入从 `0.084` 进一步压至 `<0.01`）；
  2. 直接对接 **RoboMimic（Square / Transport）或 `a2r` 真实接触插入任务的预训练 Diffusion/Flow 策略**，实测全相位 $J_z(s)$ 坍缩谱，并与官方 `DSRL` + `ResiP` 同台跑 3D 在线 RL 微调曲线（同时检验微调后在自由空间动态新障碍/多模态保持上的压倒性优势）。
