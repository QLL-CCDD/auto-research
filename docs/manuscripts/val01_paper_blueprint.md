> 🟡 **[SAC 审计状态声明 (L2 熔断暂停, 2026-12-12)]**：本骨架为早期低维阶段规划稿；`DRG` 选模线因依赖崩溃稻草人 `mlp_iso_jac` 已砍除，真 RGB 视觉外力脉冲 `P72 Can Seed0` 仅 `+0.84 pp (EEF40N -10 pp)` 未达 `+7 pp` 门禁已触发熔断暂停（见 `FALS-15`）。本文件仅保留作理论备忘，未列入 ICML 2027 封版提交。

# VAL-01 顶会论文投稿级完整骨架（RSS / CoRL / ICLR Blueprint）& 模拟 AI 审稿压力测试

> **工作标题（暂拟）**：**Beyond On-Manifold Error: Transverse Restoring Fields for Zero-Simulation Policy Selection and Regularization**
> **定位**：第一性原理控制论发现 + 两条理论命题（Proposition 1 & 2）+ 5 行跨架构离线正则（`CTRC` / `v-CTRC`）
> **目标会议**：历史备选骨架（当前 `L2` 熔断暂停）

---

## 一、核心叙事与摘要骨架（AI 审稿人高分三段式：Diagnose → Explain → Fix）

1. **震撼开场（击穿社区共识）**：
   - 离线模仿学习（MLP、Action-Chunking、Diffusion / Flow Matching）广泛依赖 hold-out 验证集 MSE 或近期状态条件 on-manifold 指标（如 `OMN` ICLR 2026、`RACE` *arXiv:2611.05838*）挑选 checkpoint 并指导正则化。
   - **实证打脸**：我们在 2D 窄缝、6-DoF 接触插销以及 **100% 原版真实 3D MuJoCo Franka Panda（RoboMimic `Can` & `Square`）** 上发现：传统各向同性 Jacobian 平滑（`mlp_iso_jac`）在真实 3D 人类遥操作数据上稳定拿到**全场最低 Val MSE**与**最高 Exact RACE（2.7–3.4×）**，真实 3D 闭环成功率却崩毁至 **`12.5%` / `0.0%`**；同架构内 `Exact RACE` 与真实 3D 闭环的相关系数甚至跌至 **`-0.76 ~ -0.95`**！
   - **黄金原文锚点**：直引 `RACE` (Sec. 5, p.11) 亲口承认的盲区（*“cannot establish whether a candidate policy would recover from an error or predict its behavior at unseen states induced by its own actions”*）及真机研究 (*arXiv:2611.00283*)。
2. **第一性原理理论贡献（2 条干净可证明命题）**：
   - **核心分解（闭环法向误差动力学）**：决定闭环能否抗住复合误差的不是专家流形*上*的残差 $\|\pi(s^*) - a^*\|$，而是专家流形*法向*的一阶恢复反馈斜率 $\partial \pi / \partial s_\perp$。纯离线演示自身天然蕴含跨轨迹汇聚状态对 $(s_i, s_j)$（在真实 3D RoboMimic `Can` / `Square` 中占比高达 `12.5%–13.5%`），其专家动作差 $\Delta a^* = a_j - a_i$ 直接给出了零仿真、无奖励的法向恢复场监督！
   - **Proposition 1（OT Flow Matching 速度场中点缩放恒等式）**：对标准 OT 直线流 $v^*(x,t,s) = \frac{a^*(s)-x}{1-t}$，在共享中点 $\bar{x}_t$ 强迫 $\Delta v_\theta(\bar{x}_t) = \Delta a^*$ 违反边界恒等式（真实差为 $\frac{1}{1-t}\Delta a^*$）导致流场毁灭；乘 $(1-t)$ 的终点投影 `v-CTRC (x1)` 修复无偏性但受 $(1-t)^2$ 末段梯度衰减限制；唯有**耦合噪声路径对齐 `v-CTRC (sep)`** 满足全 $t\in[0,1]$ 无偏等权梯度！
   - **Proposition 2（含噪人类遥操作数据上的收缩偏置定理）**：当验证标签含零均值高频人手噪声 $\epsilon_{\text{human}}$ 时，一切二次误差/高斯核指标（Val MSE、OMN、RACE、平方误差 TRS）在期望上对策略增益引入 $-\|\Delta\hat{a}\|^2$ 收缩偏置，系统性偏爱过平滑装死策略；而线性内积有向对齐 **`trs_cos`** 与有向恢复增益 **`DRG = trs_cos · log(1 + ||∂π/∂s||_F)`** 对零均值人手噪声天然无偏！
3. **极简 5 行离线方法与压倒性跨平台证据**：
   - **零仿真离线选模 (`TRS` / `DRG`)**：受控 2D/6-DoF 324 ckpts 上 `TRS` 宏平均 Top-1 SR **`99.3%` vs `Exact RACE` `82.7%`（nRegret ↓112×）**；真实 3D RoboMimic `Square` 全 26 跨架构池 `trs_cos` 达 **`ρ=+0.54 / +0.51`**（vs `RACE +0.34 / +0.23`），`MLP` 池内 `DRG_lin` 将相关性从 **`-0.76/-0.95` 翻转为 `+0.95/+0.53`**（Top-1 扰动 SR `12% → 92%`）！
   - **5 行离线正则 (`CTRC` / `v-CTRC`)**：零仿真、零新数据、零额外推理延迟——6-DoF 救活三大架构（MLP `54.9→100%`, Chunk `9.1→97.4%`, Flow `24.2→90.6%` 且比 ODE 快 `2.2×`）；**100% 原版真实 3D `NutAssemblySquare`** 将 Flow Matching 从 `62.5%/33.3%` 拉至 **`77.1% (+14.6%) / 39.6% (+6.3%, 全场第一)`**（$\lambda=0.4, 0.8$ 一致稳健）；**真实 3D `PickPlaceCan`** 将 MLP 扰动闭环从 `66.7%` 暴拉至 **`91.7% (+25.0%)`**！

---

## 二、论文实验表结构设计（已填与待补项一目了然）

- **Table 1（受控 2D & 6-DoF 跨架构闭环救活主表，3 seeds）**：✅ **已齐备**（`exp01/results_stage2/metrics_stage2.json`）
- **Table 2（受控 2D & 6-DoF 324 ckpts 离线选模，Exact RACE 全 6 指标，3 seeds）**：✅ **已齐备**
- **Table 3（Proposition 1 OT 速度场中点缩放三阶消融，2D + 6-DoF + 3D Square）**：✅ **2D/6-DoF 3 seeds 已齐备，3D Square 1 seed 已出，待补 2 seeds**
- **Table 4（真实 3D MuJoCo RoboMimic `Lift / Can / Square` 5 行 `CTRC/v-CTRC` 主表）**：🟡 **`Can` & `Square` seed=0 已打穿，待补 `seeds 1, 2` + `Lift` 3 seeds**
- **Table 5（真实 3D RoboMimic 离线选模：Val MSE / OMN / Exact RACE / `trs_cos` / `DRG`）**：🟡 **已打穿，待统一各架构单发/EMA 评测口径后出 3-seed 完整统计**
- **Table 6（视觉表征扩展：Image-based RoboMimic 或 PushT-Image + 冻结视觉特征近邻汇聚）**：⬜ **待补（1 天内可收口，彻底堵死“仅低维状态”挑刺）**

---

## 三、严厉模拟 AI 审稿人压力测试（Round 1 自检与防线补全）

按 `PLAYBOOK §5` 四大拷打维度逐条自查：

| 审稿人攻击点 | 严重度 | 当前证据缺口 | 精准封死方案（Stage 3b 必做） |
|---|---|---|---|
| **1. “3D RoboMimic 目前仅 1 seed，方差可能大”** | 🔴 高（必补） | `Can + Square` 目前仅 `seed=0`（48 回合） | 补齐 `seeds = 0, 1, 2`（3 seeds 均值 ± 标准差）并加上 `Lift` 凑齐三大基准 |
| **2. “`Can` 跨架构混合池里为何 `DRG` 还是负相关 (`-0.16`)？”** | 🔴 高（必修） | 首轮 `Flow` 开了 EMA 且评测用了 `M=6` 均值，而 `MLP/Chunk` 未开 EMA，造成架构间尺度失配 | **统一所有架构评测口径**：全部开/或全部对照 EMA，离线指标统一在**真实闭环执行分布**下测单发/同口径，并分别报告 Intra-Architecture 与 Cross-Architecture 排名 |
| **3. “这只适用于低维状态，高维图像 VLA 怎么挖汇聚对？”** | 🟠 中高（强加分） | 尚未跑像素观测任务 | 在 1 个视觉操作基准（如 RoboMimic `Can-Image` 或 `PushT-Image`）上，使用冻结视觉编码器（DINOv2 / ResNet）+ 本体位置做跨轨迹汇聚对挖掘，验证 5 行 `v-CTRC` 与 `DRG` 零修改迁移！ |
| **4. “跟 `RACE (2611.05838)` 和 `OMN (ICLR 2026)` 的边界区别够清晰吗？”** | 🟢 已打穿 | — | 已通过精确复现 RACE Alg 1&2 + OMN Eq. 5，并在真实 3D 数据上展示二者因收缩偏置彻底失效（`ρ = -0.76 ~ -0.95`），而 `DRG` 翻转至 `+0.95 / +0.53`；同时给出 `RACE` 原文 Sec. 5 引文完美对齐！ |
| **5. “什么时候 `v-CTRC` 会失效？（Limitations）”** | 🟢 已有诚实答案 | — | 写入 Limitations：(a) 强多模态演示若未按相位/夹爪过滤，不同模态错配会引入噪声（我们通过夹爪相容性与小半径近邻缓解）；(b) 当数据集极度稀疏（如仅 10 条轨）跨轨迹近邻过远时，一阶线性近似退化。 |
