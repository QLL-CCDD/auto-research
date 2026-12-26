Subject-SHA256: 07120ea12919b6a34ca50cda75b729c1fc8e3262e85dfbe916c4c008c36430af

# NV501-14（FiberLAWM-JEPA）独立空白六维外审意见

> **审查范围与核验边界**：仅基于获准材料包（[NV501-14.json](file:///C:/Users/33539/Desktop/auto/offline-queue/general_authorizations/NV501-14.json)、[scope.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/scope.json)、[novelty_audit_log.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/novelty_audit_log.json)、[verify_0gpu_fiber_anova.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/verify_0gpu_fiber_anova.py)、[verify_0gpu_fiber_anova.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/verify_0gpu_fiber_anova.json)、[idea_card.md](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/idea_card.md)、[brief.md](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/brief.md)、[fiberlawm_seed_partition.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/fiberlawm_seed_partition.json)）与公开文献检索完成独立审查；全程零文件修改、零实验运行、零 `arXiv:2612.*` 同期预印本引用。

---

## 一、最近直接近邻（Nearest Direct Neighbors）

**核心判断（可直接引用）**：NV501-14 切中的「少动作接地（1%–5%）在状态-动作强相关数据下引发状态捷径泄露与闭环视觉 MPC 反事实失明」具有真实研究缺口，尚未被现有潜动作世界模型（LAWM）论文以 Functional-ANOVA 零状态捷径控制纤维解决；但材料包存在**一处重大文献事实偏差**（将最核心近邻 `LAWM in the Wild (2601.05230)` 误归类为仅做静态映射 $\phi(a_t)$，而其原文实际已实现基于 $s_{t-1}$ 的交叉注意力状态条件控制器）与**一处组件重叠**（同态反事实动作边际损失与 `ACA (2610.04539)` 高度重合），必须立即修正边界表述并将论文壁垒严格锚定在「零捷径控制纤维 + 依赖分布可辨识性诊断」上，而非静态 vs 状态条件化的二元对立。

- **一手公开来源与边界核对**：
  1. **LAWM in the Wild**（Garrido et al., 2026, ICML 2026）：[https://arxiv.org/abs/2601.05230](https://arxiv.org/abs/2601.05230)
     - **已有公开结果**：在冻结视频编码器（如 V-JEPA）上学习连续受约束潜动作与特征空间世界模型，并以轻量控制器经 $L_2$ 回归将已知动作映射至潜动作空间后在 DROID / RECON 上执行 CEM 规划；**原文实现细节（Supplementary / Section A）明确区分两种控制器**：仅输入动作时用轻量 MLP，**同时输入上一帧表征 $s_{t-1}$ 与动作时采用 Self-Attention($s_{t-1}$) + Cross-Attention(action, visual) 控制器**。
     - **适用边界与差异**：`2601.05230` 面向跨具身海量互联网视频，未分析单具身强状态-动作相关（$R^2=0.77$）下状态条件控制器发生 $f_S(s)$ 捷径泄露或离支持折叠的机理，也未在无约束 $L_2$ 回归中施加零状态捷径结构约束。材料包将其归为纯静态 $\phi(a_t)$ 属**事实误判**，投 ICML 必遭审稿人直接质疑。
  2. **LAOM**（Nikulin et al., 2025, ICML 2025）：[https://arxiv.org/abs/2502.00379](https://arxiv.org/abs/2502.00379)
     - **已有公开结果**：证明存在视觉干扰物时纯无监督 LAM 会坍塌，提出共享编码器 + 连续潜动作 + 多步 IDM + 潜空间时序一致性损失，在预训练期混入 `2.5%–5%` 真动作监督可使下游 BC 性能大幅提升（平均 >4×）。
     - **适用边界**：面向 Distracting Control Suite 下游策略学习（线性探测 / BC），未研究闭环视觉 MPC 轨迹优化及状态条件动作适配器的反事实排序失效。
  3. **DiLA**（Zhang et al., 2026, ICML 2026）：[https://arxiv.org/abs/2605.15725](https://arxiv.org/abs/2605.15725) 与 **CoLA-World**（Wang et al., 2025/ICML 2026）：[https://arxiv.org/abs/2510.26433](https://arxiv.org/abs/2510.26433)
     - **已有公开结果**：两者均构建在重型视觉/视频生成模型上，下游真实动作适配采用轻量 2 层静态 MLP 映射并在 VP² RoboDesk（含 Upright Block / Flat Block 等接触任务）测试视觉规划。注：材料包所引 DiLA Table 4 `3.33%` / Eq. 4 反对称公式及 CoLA-World Table 3–4 FVD `120.26→169.70` / VQ 利用率 `<10%` 属**材料包转述的细粒度表格数值（本轮公开检索已核验任务名、2 层 MLP 适配器与核心机制，具体表格精确小数点未逐行调取原文 PDF 核验，标为部分未核项）**。
  4. **RELACT**（Zhang et al., 2026-11）：[https://arxiv.org/abs/2611.32226](https://arxiv.org/abs/2611.32226)
     - **已有公开结果**：显式分离视觉转移关系建模 $R$ 与**状态条件随机潜动作推断 $U$**，并通过**状态条件接地接口（state-conditioned grounding interface）**支撑基于模型的规划。
     - **未核项**：`2611.32226` 接地接口的具体数学形式与是否涉及状态捷径抑制，需核对原文公式；它构成除 `2601.05230` 外的第二大直接近邻。
  5. **Action-Consequence Alignment (ACA)**（2026-10）：[https://arxiv.org/abs/2610.04539](https://arxiv.org/abs/2610.04539) 与 **A Control Theory of Predictability**（2026-07）：[https://arxiv.org/abs/2607.10362](https://arxiv.org/abs/2607.10362)
     - **已有公开结果**：`ACA` 针对潜世界模型的「预测—规划失配」，直接惩罚反事实动作相对真实动作的预测误差优势；`2607.10362` 指出数据平均单步误差与控制成功率解耦，并从非正规算子伪谱与离流形发散分析规划失败。
     - **适用边界与警示**：NV501-14 的组件 (3)（同态反事实动作边际损失）与 `ACA` 在机制上高度同源，**不能作为本课题的核心原创点**，且必须在消融中剥离其独立贡献。
  6. **其他已验真相关近邻**：**LeWorldModel (LeWM)**（Maes et al., 2026）：[https://arxiv.org/abs/2603.19312](https://arxiv.org/abs/2603.19312)（~15M 端到端像素 JEPA + SIGReg，Push-T `96.0 ± 2.83%`，OGBench-Cube 上显著优于 PLDM 但略逊 DINO-WM）；**Olaf-World**（2026）：[https://arxiv.org/abs/2602.10104](https://arxiv.org/abs/2602.10104)；**OneLA**（2026）：[https://arxiv.org/abs/2610.20160](https://arxiv.org/abs/2610.20160)；**AdaWorld**（2025）：[https://arxiv.org/abs/2503.18938](https://arxiv.org/abs/2503.18938)；**ReLAP**（2026）：[https://arxiv.org/abs/2611.22077](https://arxiv.org/abs/2611.22077)；**MVP-LAM / MuCoLA / FLAM**（ICML 2026，分别侧重多视角一致与多实体因子分解，与本课题单视角少动作接地互补）。

---

## 二、最强对照基线与 0-GPU 显微镜法医核查（Strongest Comparators）

**核心判断（可直接引用）**：现有 0-GPU 显微镜实验（[verify_0gpu_fiber_anova.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/verify_0gpu_fiber_anova.py)）虽直观展示了 `Naive Concat` 的离线 MSE 与反事实 MPC 倒挂现象，但源码存在**三项严重混杂偏差**（正则强度对 `Affine+Drift` 存在 200× 不对称、`Static/Concat` 未给线性动作残差跳连、合成真值刻意令无动作漂移恒为零），因此当前 0-GPU 结果**不足以作为“消除 $f_S(s)$ 带来净增益”的实证铁证**；后续 GPU 对照必须补齐公平调优的状态条件强基线（含 `LAWM-Wild` 交叉注意力控制器与等正则 `Affine+Drift`）及最简平凡基线。

- **当前实测法医核查（来自 [verify_0gpu_fiber_anova.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/verify_0gpu_fiber_anova.py#L46-L148) 与 [verify_0gpu_fiber_anova.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/verify_0gpu_fiber_anova.json)）**：
  1. **真实 OGBench 相关性实测（可信）**：在 `visual-cube-single-play-v0-val.npz`（20k 步）上，状态 `[qpos, qvel]` 线性岭回归预测 5 维动作的 $R^2$ 均值确为 `0.7714`（各维 `[0.6026, 0.7863, 0.9271, 0.7396, 0.8017]`），动作 lag-1 自相关 `0.8674–0.9572`，第 5 维（夹爪）均值 `+0.1731` 非零。这一动机观测扎实可信。
  2. **0-GPU 显微镜三项混杂漏洞（实测推翻“铁证”表述）**：
     - **正则化严重不对等**：源码 L142 中 `affine_with_drift_bs` 全块统一使用 `lam = 0.1`，而 L146–147 中 `res_fiber` 给全局线性项 `[1, a]` 仅设 `1e-3`、却给状态交互块 `inter` 设高达 `lam_g = 20.0`（200× 强差异收缩）。当 `lam_g = 1.0` 时，`res_fiber` 的 `mpc_err_all = 0.07777` 仅比 `static_phi_a (0.07807)` 优 `0.0003`；直到 `lam_g = 20.0` 才降至 `0.07160`。**因此 `0.09213 → 0.07160` 混杂了 200× 正则增益，未隔离“去掉 $b(s)$”的净效应！**
     - **特征基不对等**：`true_delta(phys, act)` 严格为 `act` 的齐次线性函数，而 `Phi_res_fiber` 与 `Phi_affine_drift` 被直接赋予精确线性基 `a`，`Phi_static` 与 `Phi_concat` 却仅用纯非线性随机傅里叶特征 `cos(...)` 且**无线性 `a` 跳连**。
     - **零自主漂移假设过强**：`true_delta(phys, 0) === 0`（无重力、无动量/速度惯性、无无监督 IDM 的状态残差泄露），恰好掩盖了真实物理与无监督 IDM 中最致命的 $\Delta G(s)\mu_\beta(s)$ 后门（详见第四节）。
- **必须补齐的最强对照基线清单**：
  - **最强调优学习基线**：
    1. **LAWM-Wild 式状态条件交叉注意力控制器**（参考 [arXiv:2601.05230](https://arxiv.org/abs/2601.05230) Sec. A，`Self-Attn(s) + Cross-Attn(a, s)` + 调优 dropout/weight-decay）；
    2. **等差异收缩 `Affine + Drift b(s)`**（对 `b(s)` 与 $\Delta G(s)$ 施加与 `FiberLAWM` 完全一致的差异权重衰减与谱范数约束，单变量剥离 $f_S(s)\equiv 0$）；
    3. **带线性动作跳连的 `Naive Concat([s,a]) + Co-train + CF Margin`**（剥离 `ACA` [arXiv:2610.04539](https://arxiv.org/abs/2610.04539) 同态反事实边际损失的独立贡献）；
    4. **LAOM 式预训练期联合监督**（[arXiv:2502.00379](https://arxiv.org/abs/2502.00379)，1%–5% 真动作直接参与无动作预训练正则）。
  - **最简平凡基线**：
    1. **1% / 2% / 5% Scratch Action-Only LeWM**（注意：OGBench `cube-single` 全量 1000 轨 = 100 万步，**5% 即 50,000 步，已与整个 Push-T 训练集规模相当**，`5% Scratch` 极可能并不弱，必须同测 `1%` = 10k 步与 `2%` = 20k 步）；
    2. **静态纯线性映射 `b_0 + G_0 a` + 静态 2 层 MLP `phi(a)`**（带线性跳连）。

---

## 三、跨范式替代（Cross-Paradigm Alternatives）

**核心判断（可直接引用）**：在单具身视觉操控基准（`OGBench`、`Push-T`）上，所有无标注视频与标注轨迹共享**完全相同的机器人具身与动作空间**，这使得两种更简单、无需学习潜动作瓶颈 $u_t$ 或接地适配器 $\phi(s,a)$ 的跨范式路线极具杀伤力——**`V-JEPA 2-AC` 式“无动作预训练编码器 + 少动作直接训预测器”**与**`VPT` 式“少动作 IDM 伪标签 + 标准动作条件 LeWM”**。若 NV501-14 未在实验矩阵中正面对标这两类跨范式替代，ICML 2027 审稿人几乎必然以「为什么不直接预训练编码器或用 IDM 标伪标签」直接拒稿。

- **一手公开来源与适用边界**：
  1. **跨范式替代 A：无动作视频表征预训练 + 少样本直接动作条件预测器（V-JEPA 2-AC 范式）**（Assran et al., 2025）：[https://arxiv.org/abs/2506.09985](https://arxiv.org/abs/2506.09985)
     - **已有公开结果**：Stage 1 在海量无动作视频上以 JEPA 预训练视频编码器；Stage 2 冻结（或微调）编码器，仅用少量机器人轨迹（<62 小时 DROID）直接后训练动作条件预测器 $P_\psi(s_t, a_t)$ 并执行零样本 CEM MPC 规划，**全程不需要潜动作空间 $u_t$ 与接地适配器**。
     - **对本课题的直接威胁（推论）**：`5% Scratch LeWM` 若落后于 `100% Oracle`，很大一部分差距可能仅源于 `ViT-Tiny` 视觉编码器欠训练。如果用 100% 无动作视频预训练编码器 $E_\theta$ 后，直接在 1%–5% 标注轨上微调动作条件 `ARPredictor` $P_\psi(s_t, a_t)$ 就追平甚至反超 `FiberLAWM`，那么整个「无动作潜动力学预训练 + 控制纤维接地」的必要性将被直接动摇。
  2. **跨范式替代 B：VPT 式逆动力学模型（IDM）伪标签重训标准动作条件世界模型**（Baker et al., 2022）：[https://arxiv.org/abs/2206.11795](https://arxiv.org/abs/2206.11795)
     - **已有公开结果**：仅用少量带真实动作标注的轨迹训练非因果逆动力学模型 $g_\omega(s_t, s_{t+1}) \to \hat{a}_t$，对海量无动作视频批量生成伪动作标签后直接训练下游标准动作模型（VPT 原文用于 BC，在单具身世界模型中可直接喂给标准 `LeWM`）。
     - **适用边界与攻防点（推论）**：在固定相机、单机械臂的 `OGBench`（1% 也有 10,000 步、5% 有 50,000 步）上，结合预训练编码器的真实动作 IDM 可能达到极高伪标签精度，使标准 `LeWM` 逼近 `100% Oracle`；其潜在弱点在于强状态-动作相关下 IDM 本身也可能受 $s_t$ 捷径污染，且无法推广至跨具身无动作视频。因此，**将 `VPT-IDM -> LeWM` 纳入对照既能检验单具身真净增益，也能逼出 `FiberLAWM` 的真实优势边界**。
  3. **其他跨范式参考**：**DINO-WM**（Zhou et al., 2024/2025，[https://arxiv.org/abs/2411.04983](https://arxiv.org/abs/2411.04983)，冻结 DINOv2 特征上做动作世界模型，Push-T `92.0 ± 1.63%` 且 3D OGBench-Cube 强于从头训练的 LeWM，但规划慢 ~48×）；**E2C**（Watter et al., 2015，[https://arxiv.org/abs/1506.07365](https://arxiv.org/abs/1506.07365)，局部线性/控制仿射潜动力学鼻祖）；**WhatIf**（Yang et al., 2026-11，因果图反事实操作世界模型，非无动作预训练范式）。

---

## 四、数学可辨识性与敏感性（正面回应总管指定核查项）

**核心判断（可直接引用）**：针对总管指定的 $\tilde{a}(a)$ 零均值中心化与 $\Delta G_\eta(s)\mu_a$ 状态捷径回流问题，严格数学推导给出**否定性警示与明确修补路径**：均匀动作网格中心化 $\mathbb{E}_{a\sim\mathcal{U}}[\tilde{a}(a)]=0$ **仅保证测试期独立均匀测度下**的 Sobol 纯状态主效应 $f_S^{\mathcal{U}}(s)\equiv 0$，**但在行为策略强状态相关（$\mu_\beta(s):=\mathbb{E}_{\pi_\beta}[\tilde{a}(a)\mid s]\neq 0$）的训练分布下，只要无监督 IDM 目标 $u_t$ 存在非零自主状态漂移 $d_{\text{auto}}(s)$，或 $\psi_a(a)$ 使用非线性 MLP，状态捷径就会通过 $\Delta G_\eta(s)\mu_\beta(s)$ 后门隐蔽回流**——甚至令 Sobol 诊断指标虚假归零而测试期反事实 MPC 发生符号翻转！同时，`OGBench` 高达 `0.87–0.96` 的动作 lag-1 自相关会在 `T=3` 无动作预训练期诱发更隐蔽的「时序历史捷径」，必须同步检测。

### 1. 严格数学推导：为何 $f_S^{\mathcal{U}}(s)\equiv 0$ 不能自动阻断训练期 $\Delta G_\eta(s)\mu_\beta(s)$ 回流？

记控制纤维为 $\phi_\eta(s, a) = b_0 + \big(G_0 + \Delta G_\eta(s)\big)\tilde{a}(a)$，其中 $\tilde{a}(a) = \psi_a(a) - \mathbb{E}_{a'\sim\mathcal{U}}[\psi_a(a')]$。

- **测试期均匀/独立测度（Sobol 1993 经典分解）**：在乘积测度 $p(s)\mathcal{U}(a)$ 下，
  $$\mathbb{E}_{a\sim\mathcal{U}}[\phi_\eta(s,a)] = b_0 + \big(G_0 + \Delta G_\eta(s)\big)\underbrace{\mathbb{E}_{a\sim\mathcal{U}}[\tilde{a}(a)]}_{=\,0} \equiv b_0 \implies f_S^{\mathcal{U}}(s) \equiv 0.$$
  因此，**只要测试期 MPC 采样先验与中心化参考测度一致（如对称框均匀分布或零均值各向同性截断高斯），控制纤维在函数空间上严格不含独立纯状态偏置项**（且 $b_0$ 吸收动作空间非对称中点偏移，兼容夹爪均值 `+0.1731`）。
- **训练期强相关分布 $\pi_\beta(a\mid s)$（Hooker 2007 广义相关变量 Functional-ANOVA 陷阱）**：
  - 一手理论来源：Giles Hooker (2007), *Generalized Functional ANOVA Diagnostics for High-Dimensional Functions of Dependent Variables*, *JCGS* 16(3):709–732，[https://doi.org/10.1198/106186007X237892](https://doi.org/10.1198/106186007X237892)（核心结论：当输入变量 $(S, A)$ 强相关时，乘积测度正交性**不等价于**联合观测分布 $L^2(p(S)\pi_\beta(A\mid S))$ 下的正交性与可辨识性）。
  - 将训练样本中的 $\tilde{a}(a)$ 按条件期望正交分解为 $\tilde{a}(a) = \mu_\beta(s) + \varepsilon$，其中 $\mu_\beta(s) := \mathbb{E}_{a\sim\pi_\beta(\cdot\mid s)}[\tilde{a}(a)]$，$\mathbb{E}[\varepsilon\mid s]=0$。代入控制纤维得：
    $$\phi_\eta(s, a) = b_0 + G_0\tilde{a}(a) + \underbrace{\Delta G_\eta(s)\,\mu_\beta(s)}_{\text{隐性状态捷径回流项}} + \Delta G_\eta(s)\,\varepsilon.$$
  - **关键反例（推论，代数严格成立）**：在真实 3D 操控中，重力下落、物体惯性滑移或无监督 IDM $q_\phi(s_t, s_{t+1})$ 未能完全剥离的视觉状态变化，会使目标潜动作带有状态依赖自主漂移 $u_t = d_{\text{auto}}(s_t) + B(s_t)\tilde{a}(a_t)$。由于在真实 OGBench 上 $R^2(s\to a)=0.7714$（Z 轴 `0.9271`），$\|\mu_\beta(s)\| \gg \|\varepsilon\|$，回归损失会迫使 $\Delta G_\eta(s)$ 沿 $\mu_\beta(s)$ 方向学习一个**伪秩-1 增益**：
    $$\Delta G_\eta^{\text{leak}}(s) \approx \frac{d_{\text{auto}}(s)\,\mu_\beta(s)^\top}{\|\mu_\beta(s)\|^2}.$$
    此时：
    1. 训练流形上 $\Delta G_\eta^{\text{leak}}(s)\tilde{a}(a) \approx d_{\text{auto}}(s)$，**成功拟合了状态捷径**；
    2. 均匀测试测度下 Sobol 指标 $f_S^{\mathcal{U}}(s)$ **仍精确等于 `0.00000`（造成诊断盲区！）**；
    3. 闭环 MPC 一旦探索反向反事实动作 $a_{\text{cf}} = -\mu_\beta(s)$，模型输出变为 $-d_{\text{auto}}(s)$，**使自主物理漂移发生灾难性符号翻转，同时扭曲动作雅可比 $\partial_a\phi$！**

### 2. 非线性 $\psi_a(a)$ vs 纯控制仿射线性 $a - \bar{a}_{\mathcal{U}}$

- **非线性 MLP $\psi_a(a)$ 的作弊机制**：若允许 $\psi_a(a)$ 为高维可学习 MLP（或 RFF），它可以在 $\pi_\beta(a\mid s)$ 的窄支撑锥上近似输出常数向量 $+c$，同时在广阔的未观测离支持动作区域输出负值以严格满足 $\mathbb{E}_{a\sim\mathcal{U}}[\tilde{a}(a)] = 0$。如此一来，$\Delta G_\eta(s)\tilde{a}(a)$ 在训练分布上就等价于任意状态偏置 $c\,\Delta G_\eta(s)$，**在满足形式约束的同时彻底复活 $f_S(s)$ 并在离支持方向剧烈过拟合**！这也正是材料包提及 0-GPU 实验中非线性 RFF $\psi_a$ 远劣于线性 `a` 的根本数学原因。
- **局部可辨识条件与锁定建议**：
  - 在条件分布 $\pi_\beta(\cdot\mid s)$ 下，$\Delta G(s)$ 可辨识的充要条件是局部二阶矩矩阵 $M_\beta(s) = \mathbb{E}_{\pi_\beta}[\tilde{a}\tilde{a}^\top\mid s] = \Sigma_\beta(s) + \mu_\beta(s)\mu_\beta(s)^\top$ 良态满秩。当 $R^2(s\to a)\to 0.93$（如 Z 轴）时，$\Sigma_\beta(s)$ 沿未激励正交方向近奇异，**对 $\Delta G_\eta(s)$ 施加显著强于 $G_0$ 的差异权重衰减与谱范数约束具有扎实统计学依据**（使不可辨识方向自动收缩回全局底座 $G_0$）。
  - **硬性架构建议**：**锁死纯控制仿射线性基 $\tilde{a}(a) = a - \bar{a}_{\mathcal{U}}$**（不引入非线性 MLP $\psi_a(a)$；如确需处理夹爪开关非线性，仅允许最多 1 维显式固定基并单独消融），且**不可用经验条件均值 $\mu_\beta(s)$ 中心化**（否则测试期动作语义变成“相对行为策略的偏差”，破坏物理可解释性与 MPC 优化）。
  - **堵死 $d_{\text{auto}}(s)$ 后门的唯一路径**：在预训练期检验无监督潜动作 $u_t = q_\phi(s_t, s_{t+1})$ 被当前状态 $s_t$ 单独预测的 $R^2(s_t \to u_t)$——只有当 `ARPredictor` $P_\psi$ 经由自身状态输入吸收掉自主物理漂移、使 $u_t$ 的纯状态可预测残留极低时，$\Delta G(s)\mu_\beta(s)$ 才无漂移可吃！

### 3. 预训练期隐蔽风险：`T=3` 时序历史捷径与小物体接触淹没

- **时序历史捷径（推论，高风险）**：`verify_0gpu_fiber_anova.json` 实测 `OGBench` 动作 lag-1 自相关高达 `0.8674–0.9572`。`LeWM` 的 `ARPredictor` 默认输入 `T=3` 历史帧 $(s_{t-2}, s_{t-1}, s_t)$。在无动作预训练期，若同时对连续 IDM $u_t = q_\phi(s_t, s_{t+1})$ 施加范数惩罚，预测器极易直接从 $(s_{t-1}, s_t)$ 外推速度/动作（相当于隐式读取 $a_{t-1}$），从而将 $u_t$ 压塌或迫使 $u_t$ **只编码动作差分 $\Delta a_t = a_t - a_{t-1}$ 而非 $a_t$**！一旦 $u_t$ 编码的是 $\Delta a_t$，马尔可夫接地适配器 $\phi(s_t, a_t) \to u_t$ 将**结构性失配**。
- **小方块接触信号瓶颈（未核项）**：在 `64×64` 像素空间中，方块仅占极少像素而机械臂占据大幅画面；`SIGReg` 强制 192 维潜空间全局各向同性高斯分布，无对象中心先验。连续 IDM（$d_u \in \{8, 16\}$）是否会耗尽容量拟合机械臂大位移而丢弃夹爪/方块微位移，必须在预训练探针中用线性探针实测 $u_t$ 对真动作 $a_t$、$\Delta a_t$ 与方块位移 $\Delta p_{\text{cube}}$ 的可解码 $R^2$。

---

## 五、真实成本与端到端账本（True Cost & End-to-End Ledger）

**核心判断（可直接引用）**：按 2026-12-24 统一面向 ICML 2027 的证据驱动算力口径，单卡 L40S/4090 strict FP32 端到端训练 ~16M `LeWM` 架构完全合理（Stage-0 首批 `6.0 GPUh` 账本在单次完训 ~1.8–2.2 GPUh 的假设下基本自洽）；但当前处于 **0.00 GPUh 零实测状态**，且面向 ICML 2027 完整证据链（双套件 + 跨范式基线 + 关键消融 + 3 种子）的真实总算力预计在 **30–48 GPUh** 左右，关键风险不在算力贵，而在**载体余量与标定比例（5% = 50,000 步可能过宽）尚未经哪怕 1 次 GPU 探针确认**。

| 阶段 | 拟测内容（含本审建议补齐的关键项） | 估算 GPUh（单卡 FP32） | 当前状态 | 关键风险 |
| :--- | :--- | :---: | :---: | :--- |
| **有限预探针（推荐先行）** | `OGBench cube-single (offset=25–40)`：`100% Oracle` + `5%/1% Scratch` + 1 次无动作预训练健康探针（测 `T=1` vs `T=3` 时序捷径、$u_t$ 对 $a_t/\Delta a_t/\Delta p_{\text{cube}}$ 与 $R^2(s_t\to u_t)$ 诊断）+ `Pretrained Encoder + 1%/5% Direct Predictor (V-JEPA 2-AC式)` | `~3.0–3.5 GPUh` | **未测（0.00 GPUh）** | `Oracle < 50%`、`5% Scratch` 接近 Oracle、或 `V-JEPA 2-AC` 式直接追平 |
| **Stage-0b（过预探针后）** | 共享无动作骨干对决：`Static`、`Naive Concat+LinearSkip`、`LAWM-Wild Cross-Attn`、`Affine+Drift(等差异收缩)`、`FiberLAWM(纯线性 a-a_U)`（含/不含 CF margin 剥离 `ACA`） | `~3.5–4.5 GPUh` | **待前置过关** | 若 `ACA` margin 贡献占主导或等正则 `Affine+Drift` 打平，主主张失效 |
| **Tier-1/2 完整 ICML 证据** | 补 `LAOM-style` 与 `VPT-IDM` 跨范式基线、`1%/2%/5%/10%` 缩放曲线、`OGBench visual-scene` + `Push-T (d=50–75)`、3 `train_seeds` + 60 `holdout_seeds`（CEM & GBP） | `~25–40 GPUh` | **远期按证据追加** | 需确保每套载体非饱和且 `VPT-IDM` 不在单具身场景全面碾压 |

- **现有证据链缺件与未核项明确清单**：
  1. **缺件 1（核心阻断）**：`OGBench visual-cube-single (offset=25–40, d_0 > 0.04m)` 的 `100% Oracle LeWM` 实测成功率与 `5% / 1% Scratch` 实测成功率均为空白（0.00 GPUh），半监督余量完全属**推论**。
  2. **缺件 2（方法验证空白）**：无动作预训练 `LeWM + IDM` 在 `T=3`（vs `T=1`）下的潜动作可解码性（$a_t$ vs $\Delta a_t$ vs 方块接触）与自主状态残留 $R^2(s_t\to u_t)$ 均为空白。
  3. **缺件 3（0-GPU 显微镜不公平对照）**：[verify_0gpu_fiber_anova.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv501_14_fiberlawm_jepa/verify_0gpu_fiber_anova.py) 缺少「存在非零自主漂移 $d_{\text{auto}}(s)\neq 0$ 时的反例检验」以及「`Affine+Drift` 与 `ResFiber` 等正则（同为 `lam_g=20`）的公平消融」。
  4. **未核项 4（文献细节）**：`DiLA (2605.15725)` Table 4 / Eq. 4、`CoLA-World (2510.26433)` Table 3–4 的具体小数点数字，以及 `RELACT (2611.32226)` 状态条件接地接口的具体公式尚未直接调取原始 PDF 逐字核验；`Push-T (d=50–75)` 的非饱和 Oracle 区间亦属未核项。

---

## 六、ICML 2027 顶会贡献评估（ICML 2027 Contribution）

**核心判断（可直接引用）**：若预探针证实单具身少动作（如 1%–2%）存在显著半监督余量、且纯控制仿射零捷径纤维在剔除 `ACA` 边际损失后仍能同时打赢 `LAWM-Wild` 交叉注意力控制器、等正则 `Affine+Drift`、`V-JEPA 2-AC` 式直接预测器与 `VPT-IDM` 伪标签，NV501-14 具备**清晰的 ICML 2027 主会录用潜力**（“离线 MSE 最低而闭环 MPC 崩塌”的反直觉悖论 + Hooker 依赖分布 Functional-ANOVA 理论诊断 + 极简优雅控制纤维架构，非常契合 ICML 审美）；反之，若仅靠对抗一个被误读的“静态 MLP”与未调优的 `Naive Concat`，则极易以“边际工程技巧 / 遗漏显而易见的 V-JEPA 2-AC 与 VPT-IDM 基线”被拒。

- **正面加分项**：
  1. 问题锚定精准（P-Accept Top-10 均相似度 `0.392`，直击 ICML 2026 LAWM 赛道核心痛点），非灌水、非 3B+ 算力军备竞赛；
  2. 将「离线拟合 MSE 与闭环反事实 MPC 排序脱钩」归因于强状态-动作相关下的依赖分布 Functional-ANOVA 捷径泄露，若配齐 $\Delta G(s)\mu_\beta(s)$ 后门分析与实测诊断，将形成高度锋利的理论—实证双支柱；
  3. 预冻结互斥种子（32 probe / 60 holdout）与嵌套切分协议规范。
- **三大致命拒稿隐患**：
  1. **文献稻草人风险**：把 `LAWM in the Wild (2601.05230)` 误写成静态映射会立刻损害论文公信力；
  2. **跨范式存在性质疑**：单具身数据上不对比 `V-JEPA 2-AC`（预训练编码器 + 少动作直接预测器）与 `VPT-IDM` 伪标签，无法证明“潜动作动力学接地”本身的不可替代性；
  3. **归因混杂风险**：若未把组件 (3) 同态反事实边际损失（`ACA` 近亲）和差异收缩正则从 $f_S(s)\equiv 0$ 中干净剥离，审稿人会质疑增益并非来自控制纤维本体。

---

## 七、最可能否定路线的证据、最强未测方法与改变决定的最小条件

1. **最可能否定当前路线的证据（按致命度排序）**：
   - **载体余量坍塌**：在 `OGBench visual-cube-single (offset=25–40)` 上，`100% Oracle LeWM` 低于 `50%`，或 `1%–5% Scratch` / `Pretrained Encoder + 1%–5% Direct Predictor` 与 `100% Oracle` 差距 `< 15–20 pp`（无需 LAWM 接地）；
   - **预训练 `T=3` 时序捷径塌缩**：由于动作 lag-1 自相关 `0.87–0.96`，无动作预训练得到的 $u_t$ 无法线性解码 $a_t$ 与方块位移，而是退化为 $\Delta a_t$ 或残留大量状态自主漂移 $R^2(s_t\to u_t) > 0.3$，导致 $\Delta G(s)\mu_\beta(s)$ 捷径回流；
   - **公平基线反杀**：在同等差异正则与相同 `CF Margin` 条件下，`Affine+Drift b(s)` 或 `LAWM-Wild Cross-Attention` 控制器在闭环 MPC 上追平或反超 `FiberLAWM`（差距 `< +5 pp`）。
2. **最强未测方法**：
   - **`Action-Free Pretrained Encoder + 1%–5% Direct Action Predictor`（`V-JEPA 2-AC` 范式，[arXiv:2506.09985](https://arxiv.org/abs/2506.09985)）**；
   - **`1%–5% VPT-IDM` 伪标签重训标准 `LeWM`（[arXiv:2206.11795](https://arxiv.org/abs/2206.11795)）**；
   - **`LAWM in the Wild` 式状态条件交叉注意力控制器（[arXiv:2601.05230](https://arxiv.org/abs/2601.05230) Sec. A）**；
   - **等差异正则 `Affine + Drift b(s)` + `ACA` 边际损失单变量对照**。
3. **能改变决定的最小条件（`baseline_once` → `continue` / `pivot` / `stop`）**：
   - **升级为 `continue`（开启完整 Stage-0b 及后续多套件）的最小通过条件**：
     1. 先执行**一次有限学习预探针（约 `3.0–3.5 GPUh`，在既有授权内）**，在 `OGBench visual-cube-single (offset=25–40, d_0 > 0.04m)` 上同时实测：`100% Oracle LeWM >= 50%`，且在选定标注率（`1%` 或 `2%` 或 `5%`）下相对 **`Scratch` 与 `Pretrained Encoder + Direct Predictor` 均保留 `>= 15–20 pp` 清晰余量**；
     2. 同轮在 1 次无动作预训练骨干上确认：**对比 `T=1` 与 `T=3` 后所选无动作 IDM 的潜动作 $u_t$ 既能高保真线性解码真实动作 $a_t$ 与方块接触位移（而非塌缩到 $\Delta a_t$），又具有低自主状态残留 $R^2(s_t \to u_t)$**；
     3. 同步修订设计书：锁定纯控制仿射线性基 $\tilde{a}(a) = a - \bar{a}_{\mathcal{U}}$（禁用非线性 MLP $\psi_a$）、修正 `2601.05230` 文献表述、在 0-GPU 与 Stage-0b 中采用等正则 `Affine+Drift`、加入 `LAWM-Wild Cross-Attention` 并单变量剥离 `ACA` 反事实边际损失。
   - **触发 `pivot` 或 `stop` 的条件**：
     - 若 `100% Oracle < 50%` 或 `Pretrained Encoder + Direct Predictor` / `VPT-IDM` 在单具身 `1%` 下已直接逼近 Oracle（余量 `< 10 pp`），则应 **`stop` 单具身设定**或 **`pivot` 至跨具身/动作空间漂移或强接触视觉遮挡（如 `visual-scene` + 冻结外部表征）场景**；
     - 若无动作 IDM 在 `T=3` 与 `T=1` 下均无法保留 `64×64` 方块接触信号，应立即 **`stop`**，避免在失真潜动作空间上空耗接地算力。

Decision: baseline_once
