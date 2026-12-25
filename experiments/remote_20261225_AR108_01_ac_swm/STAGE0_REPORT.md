# AR108-01 (`AC-SWM`) Stage-0a + Stage-0b 实证与证伪结案报告

- **Idea ID**: `AR108-01` (`AC-SWM`: Action-Closure Spectral World Models via Multi-Horizon Contingent Information)
- **最终结论**: **STOP（在 Stage-0b 严谨证伪，不进 Tier-1，不烧无效算力）**
- **算力与契约合规**:
  - 全部 121 组对比实验均在同一张物理 GPU（`NVIDIA GeForce RTX 5090`, `autodl-5090-hsy`, 经 `a2r.pipelines.task_factory launch` 每卡队列登记，`a11: pass`）上以严格 **`torch.float32`（`allow_tf32=False`）** 完成；
  - 已彻底删除一切 `pointmaze` / 导航 / 迷宫任务与悬空静态障碍物主张；仅使用两套纯控制/纯操作视觉基准（`dmc_reacher_hard` + `ogbench_cube_single`）；
  - 使用官方 `DAVIS-2017-trainval-480p` 真实视频（36 train / 18 eval 严格互斥序列）；
  - 全臂通过 `tier1_harness.assert_arm_parity`（5 键严格一致）与 `assert_zero_t0_leakage(atol=1e-6)`，`probe_seeds=[101, 202]` 与 `holdout_seeds=[303, 404, 505, 606, 707]` 严格互斥，`batch_size=256`（$B/d=4.0$）。

---

## 一、实测结果总表

### 1. 套件 1：`Distracting Control Suite` — `dmc_reacher_hard`（9 臂 × 4 档 × 2 seeds `[101, 202]`，`horizons=(1,4,8)`，前景 63 px = 1.5%）
数据来源：`results/stage0a_dmc_reacher.json` + `results/stage0b_dmc_reacher.json`

| Arm | Clean SR | `static_bg` SR | `slow_davis` SR | `stochastic_jitter` SR | **3 档干扰均值 SR** | **均值 Hijack** (`static / slow / jitter`) | Clean `R2_arm` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CTWM` | 29.2% | 22.9% | 31.2% | **37.5%** | **30.6%** | 65.5× (`158.1 / 38.1 / 0.37`) | -1.000 |
| `AD_JEPA_Hstep` | 37.5% | **25.0%** | **33.3%** | 31.2% | **29.9%** | 64.5× (`72.8 / 17.3 / 103.4`) | -1.000 |
| `Veto1_Hstep_IDM_Slow` | 45.8% | 22.9% | 18.8% | 31.2% | 24.3% | 12.9× (`17.4 / 20.5 / 1.00`) | +0.184 |
| `Veto1_TrajCentered_CTWM` | 8.3% | 20.8% | 18.8% | 29.2% | 22.9% | **2.9×** (`0.98 / 3.74 / 4.11`) | +0.217 |
| `Veto1_CSP_CosAnneal` | 22.9% | 14.6% | 25.0% | 10.4% | 16.7% | 3.9× (`5.43 / 3.21 / 3.17`) | +0.472 |
| `Veto1_Hstep_ActInfoNCE_Slow` | 47.9% | **25.0%** | 18.8% | 6.2% | 16.7% | 41.7× (`74.5 / 49.7 / 0.90`) | +0.552 |
| `Abl_SingleStep_InnovCov` | 8.3% | 4.2% | 8.3% | 8.3% | 6.9% | 44.9× (`76.6 / 29.1 / 29.1`) | +0.521 |
| **`Ours_AC_SWM_InnovCov`** | **58.3%** | 8.3% | 16.7% | 12.5% | **12.5%**（**-18.1 pp**） | **115.0×** (`85.7 / 221.1 / 38.3`) | +0.433 |
| **`Ours_AC_SWM_CMIRatio`** | **66.7%** | 18.8% | 16.7% | **37.5%** | **24.3%**（**-6.3 pp**） | **325.8×** (`865.5 / 82.5 / 29.5`) | **+0.661** |

### 2. 套件 2：`OGBench Visual Manipulation` — `ogbench_cube_single`（5 决定性臂 × 4 档 × 2 seeds `[101, 202]`，`horizons=(1,6,12)`，前景 479 px = 12%，休眠帧占比 71.2%）
数据来源：`results/stage0_ogbench_cube_single.json`

| Arm | Clean SR | `static_bg` SR | `slow_davis` SR | `stochastic_jitter` SR | **3 档干扰均值 SR** | Clean `R2_arm` | **Clean `R2_dorm_cube`** | **Clean `Var(z_arm)/Var(z_cube)`** | Clean `SigErr/eps` | 均值 Hijack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CTWM` | 2.1% | 4.2% | 0.0% | **10.4%** | **4.9%** | -0.524 | +0.628 | 1.22× | 43.66 | 11.79× |
| **`Veto1_Hstep_IDM_Slow`** | **14.6%** | 2.1% | **6.2%** | 0.0% | **2.8%** | +0.697 | **+0.790** | **1.48×** | 1.76 | 3.45× |
| `Veto1_Hstep_ActInfoNCE_Slow` | 2.1% | **6.2%** | 0.0% | 0.0% | 2.1% | +0.851 | +0.301 | 15.19× | 1.83 | 25.22× |
| **`Ours_AC_SWM_InnovCov`** | 10.4% | 2.1% | 0.0% | 2.1% | **1.4%**（**-3.5 pp**） | +0.794 | **+0.198** | **2.44×** | 3.19 | **2.23×** (`0.66 / 4.73 / 1.31`) |
| **`Ours_AC_SWM_CMIRatio`** | 6.2% | 0.0% | 2.1% | 0.0% | **0.7%**（**-4.2 pp**） | **+0.899** | **+0.279** | **4.48×** | **0.01** | **2.06×** (`2.10 / 1.18 / 2.92`) |

---

## 二、预注册三大证伪门禁逐项核验

1. **Stage-0b 干扰净胜门禁（要求相对最强基线 `>= +8.0 pp`）—— 全面未达标**：
   - `dmc_reacher_hard`：尽管双版 `Ours_AC_SWM` 在 Clean 上包揽全场前二（`CMIRatio` **66.7%**、`InnovCov` **58.3%**，远超 `CTWM` 29.2% 与全部 `Veto-1`，证实代码无 bug 且 Clean 几何极佳），但在三档真实 DAVIS 干扰下反落后于最强基线 `CTWM`（30.6%）达 **-6.3 pp（`CMIRatio`）** 与 **-18.1 pp（`InnovCov`）**，距 `+8.0 pp` 门槛相差 14.3–26.1 pp。
   - `ogbench_cube_single`：Clean 档落后 3 行极简基线 `Veto1_Hstep_IDM_Slow`（14.6% vs 10.4% / 6.2%），三档干扰均值亦落后 `CTWM`（4.9%）与 `Veto1_Hstep_IDM_Slow`（2.8%）至 **1.4% / 0.7%**。
2. **高外生占比下的前景饥饿与零创新鞍点（`dmc_reacher_hard`, 1.5% 前景像素）**：
   - 在 `dmc_reacher_hard` 上，98.5% 画面为高方差 DAVIS 背景，动作可控机械臂仅占 63 像素。当冷启动 `var_floor` 退火归零后，卷积编码器在无重建/无 IDM 锚点下无法仅靠 `logdet(Cov(u_h) + eps*I)` 从 98.5% 背景中拉起微弱的动作创新，导致 $u_h \to 0$ 塌缩（`z_std = 0.001–0.04`），背景残差以 **82×–866×** 方差劫持潜空间。
   - 反观 `ogbench_cube_single`（前景 479 像素 = 12%，增大 7.6 倍），`Ours_AC_SWM_InnovCov` 确实在 `static_bg` 下把干扰劫持压至 **`0.66×`**（比 `CTWM` 28.08× 降低 **42 倍**），证明代数去干扰原理在前景足够大时确实生效；但在 `static_bg` / `slow_davis` / `stochastic_jitter` 上依然无法转化为 CEM 规划胜势（SR 仅 1.4%），原因正是第 3 条结构性死穴。
3. **外审 $O(1/\sqrt{\epsilon})$ 本体垄断定理与 Action-Echoing 休眠方块塌缩实锤（`ogbench_cube_single`, 71.2% 休眠帧）**：
   - 即使将视野拉长至 `horizons=(1,6,12)` 以覆盖接触前后窗口，`Ours_AC_SWM_CMIRatio` 在 Clean 上仍精确命中外审数学反证：`R2_arm = +0.899`（`s=101` 达 `+0.921 > 0.90`），而休眠方块 **`R2_dorm_cube = +0.279`（`<< 0.70`）**，本体/方块方差比高达 **`4.48×`**，`SigErr/eps(med) = 0.01`（说明确定性机械臂吃干方差、带接触误差的方块被 $\Sigma_{\text{err}}^{-1}$ 压缩）。
   - 外审 3 行保命替代公式 `Ours_AC_SWM_InnovCov` 精确兑现了其代数预测：把 `Var(z_arm)/Var(z_cube)` 从 `4.48×` 压半至 `2.44×`，并将 `SigErr/eps` 从 `0.01` 恢复至 `3.19`；但由于接触前 71.2% 帧里休眠方块本身的动作创新恒近零，**`R2_dorm_cube` 仍塌缩至 `+0.198`（Clean）/ `-0.021`（干扰均值）**，同时缺乏 $-\log\det\Sigma_{\text{err}}$ 刹车导致高干扰下预测精度退化（`static_bg predR2=+0.274`, `jitter predR2=-2.450`）。
   - 与之形成鲜明对比的是 3 行零 `logdet`、零 $G_\psi$ 毒基线 **`Veto1_Hstep_IDM_Slow`**：在 Clean 上同时保住机械臂（`R2_arm=+0.697`）与休眠方块（**`R2_dorm_cube=+0.790`**）、方差比最均衡（`1.48×`）、并在 Clean（**14.6%**）与 `slow_davis`（**6.2%**）均击败两版 `AC-SWM`。

---

## 三、《冷水四问》诚实自检

1. **是否真的修掉了外部审稿指出的所有 P0 问题，还是死在实现 bug 上？**
   - 全部 P0 均已按公式严格落地：`Ours_AC_SWM_CMIRatio` 与 `Ours_AC_SWM_InnovCov` 在 `dmc_reacher_hard` Clean 上分别拿到 **66.7%** 与 **58.3%**（全场前二，远超所有基线），`InnovCov` 在 `ogbench_cube_single` `static_bg` 上把 hijack 从 28.1× 压到 0.66×、把 `Var(z_arm)/Var(z_cube)` 从 4.48× 压到 2.44×——这证明实现完全忠实于数学定义，失败是理论目标本身的根本性结构缺陷。
2. **有没有靠打草人基线或调参偏向来掩盖失败？**
   - 没有。我们修复了早期塌缩的 `Veto1_Hstep_ActInfoNCE_Slow`（重构为 cosine `tau=0.15, K_neg=15` 钢人，Clean 拿到 47.9%），并完整保留了极简 3 行 `Veto1_Hstep_IDM_Slow`；最终两版 `Ours_AC_SWM` 均实打实输给了未调优的 `CTWM`、`AD_JEPA_Hstep` 和 `Veto1_Hstep_IDM_Slow`。
3. **有没有可能再加一个补丁救活 `AC-SWM`？**
   - 不可行且违背核心立意：要避免 1.5% 前景饥饿和 71.2% 休眠方块塌缩，就必须引入无条件方差/重建或 H-step IDM 锚点——但只要引入无条件锚点就会重新放进外生干扰，而直接用 H-step IDM 锚点就退化成了已有的 3 行 `Veto1_Hstep_IDM_Slow`，`logdet` CMI 闭环光谱核心不再成立。
4. **本次证伪沉淀了什么可复用科学教训？**
   - 纯动作条件互信息 / 动作创新协方差（无论是双 `logdet` 还是单 Cholesky `InnovCov`）在无干扰单物体短视距控制上几何优良，但在真实高外生占比像素干扰与接触前休眠物体操作中存在“前景冷启动饥饿 + 休眠态 Action-Echoing 遗忘”双瓶颈，不适合直接作为通用视觉世界模型正则项；建议总管直接归档 `AR108-01` 为 `STOP (Falsified at Stage-0b)`，勿投入 Tier-1 算力。
