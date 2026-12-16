> **[SAC 审计状态声明]** 本实验止损报告基于 `NV2-01 (CQ-Regret)` 在真实 3D MuJoCo 7-DoF Franka Panda（`robosuite 1.4.1 Lift`）上的 Tier-1 v1–v7 迭代实测与严格 `0.000e+00` 零侧信道净室对照。因在真实 3D 连续控制中出现严重冷启动鸡生蛋坍缩、净胜负远低于 `+5.0 pp` 门槛（`-29.17 pp` 落后于 `Entropy-Bonus`），严格按客观分流触发器**免送初审官直接止损**，并诚实记录发现的 MuJoCo 亚毫米重力沉降侧信道教训。

# STOP NOTE — `NV2-01` (`CQ-Regret`: 反事实 $M\times M$ QMDP 后悔势能塑形)

- **课题编号**：`NV2-01`
- **最终状态**：`FALSIFIED_STOPPED`（2026-12-14）
- **目标赛道**：`NV2`（部分可观测主动探测 POMDP、长程物理记忆与闭环故障自恢复）
- **核心结论**：在纯 CPU 离散表格 POMDP 玩具中有效（`93.4%` vs `73.4%`），但迁移至真实 3D 连续控制（Franka Panda `OSC_POSITION`）并在严格 `0.000e+00` 零初始侧信道净室测试时发生**结构性冷启动鸡生蛋死锁**：`Ours (CQ-Regret)` `SR = 33.33%`（`Touch = 0.0%`），显著落后于简单监督信念熵减基线 `Entropy-Bonus` `62.50%`（`Touch = 100.0%`），净差 **`-29.17 pp`**，立即证伪止损。

---

## 一、《冷水四问》实测披露表

| 维度 | `v6`（Colab L4 全 10 臂，后查出重力沉降侧信道污染，作废） | `v7`（`l40s-1` 纯 CPU 严格 `0.000e+00` 零侧信道净室 3 臂决断） |
|---|---|---|
| **Q1 净增益 $\Delta_{\text{net}}$** | `Ours 62.50%` vs `Entropy-Bonus 59.38%` → **`+3.12 pp`**（`< +5.0 pp`） | `Ours 33.33%` vs `Entropy-Bonus 62.50%` → **`-29.17 pp`**（被基线完胜） |
| **Q2 统计与零效应** | `n=64, W/L=5/3, McNemar p=0.7266, CI95=[-6.25, +12.50]`；`G27 Full-Obs = 100.0%, max\|Phi_CQ\| = 0.0` | `n=48`, 严格 `G0` 零泄漏断言 `max\|obs_t0(m_i)-obs_t0(m_j)\| = 0.000e+00`；`GRU-PPO = 33.33% (Touch=0%)`, `Entropy-Bonus = 62.50% (Touch=100%)`, `Ours = 33.33% (Touch=0%)` |
| **Q3 失效边界（Where It Fails）** | 全场 3 个高分臂 `touch_rate = 0.0%`，策略未碰方块即靠读取 MuJoCo 软接触亚毫米重力沉降 `cube_pos[2]` 区分 `0.02kg` vs `4.50kg`，属物理侧信道假信号 | 连续动作空间下，基于在轨 MC 回报拟合的 `DecoupledPrivilegedQMDP` 在策略未学会分流前无法拉大 $G_{i,j}$ 对角/非对角差（`max\|Phi_CQ\| = 0.2678`），导致势能塑形幅度不足以克服盲猜局部最优，形成冷启动鸡生蛋死锁 |
| **Q4 切片与稳定性** | `Mode 1 (medium)` 全臂 `0.0%`；单 seed `v5` 曾暴露小 batch 单模坍缩（`v6` 通过 $O(1)$ 归一化 + 48-ep Minibatch 修复） | 纯库仑滑动摩擦 3 档（同质量 `0.25kg`，`mu=0.015/0.35/2.50`）实测 31× 位移分离（`+4.68/+2.36/+0.15 cm`）；`Entropy-Bonus` 成功自主学出 `100%` 轻推并分辨轻/重（`93.8% / 93.8%`），直接证明环境可解，失败归因完全在于 `CQ-Regret` 算子自身 |

---

## 二、迭代轨迹与可复用工程/科学遗产

1. **MuJoCo 软接触重力沉降侧信道教训（重要防伪经验）**：在 MuJoCo 3.x 中直接修改物体质量（如 `0.02 kg` vs `4.50 kg`）并暴露原始 `cube_pos[2]` 时，哪怕策略完全不触碰物体（`touch_rate = 0.0%`），桌面软接触求解器（`solref`）产生的亚毫米级静态压缩深度差就足以让神经网络精准读取质量！后续所有 3D 隐物理 POMDP 基准**必须**在启动期强制跑 `assert_zero_t0_leakage()`（要求跨模式同姿态 `max |obs_t0(m_i) - obs_t0(m_j)| < 1e-6`），或采用同质量纯库仑摩擦（`geom_priority=1`）/ 接触激活观测。
2. **反事实 QMDP 在连续 RL 中的冷启动死锁诊断**：`CQ-Regret` 依赖准确的 $Q_\psi^{\text{priv}}(o, z, a^*(o, z))$ 来驱动早期探测，但 $Q_\psi^{\text{priv}}$ 又依赖探索轨迹去覆盖分流后动作；一旦盲猜成为高吸引局部最优，在轨数据缺乏各模式最优动作样本，$\widehat{\mathcal{R}}$ 塌缩至 `~0.27`，主动探测信号彻底熄火。相比之下，纯监督信念头驱动的 `Entropy-Bonus` 在早期无需依赖价值估计就能立即给出 `O(log M)` 熵减梯度，把策略拉向真实物理接触（`Touch = 100.0%`）。
3. **可直接复用的纯净 0-bit 3D 物理 POMDP 评测底座**：[run_tier1_v7.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv2_cq_regret/run_tier1_v7.py) 已打通 `0.000e+00` 零侧信道纯摩擦 3D Franka Panda 基准、`G27 Full-Obs = 100.0%` 无坍缩 48-ep Minibatch PPO 与 31× 真实滑行物理分离度，可供后续新机制（如真正解决「`Entropy-Bonus` 遇高熵干扰物分心 / 多阶段长程故障自恢复」的非冷启动算子）直接复用或扩展。

---

## 三、关联证据文件
- [run_tier1_v6.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv2_cq_regret/run_tier1_v6.py) / [nv2_01_cq_regret_tier1_v6.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv2_cq_regret/results/nv2_01_cq_regret_tier1_v6.json)（Colab L4 全 10 臂实测 + 侧信道暴露）
- [run_tier1_v7.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv2_cq_regret/run_tier1_v7.py)（`l40s-1` 纯 CPU `0.000e+00` 零侧信道 3 臂决断实测）
- [novelty_audit_log.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv2_cq_regret/novelty_audit_log.json)
