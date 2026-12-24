# NV502-04 · Fisher-RLS：面向冻结 SimNorm 隐空间世界模型的 Fisher-Rao 预激活在线递归物理辨识

- **课题编号**：`NV502-04`（承接 0-GPU 规范收束的 `NV502-03`，针对性修补全部 4 项数学与载体缺陷）
- **所属方向与总管**：`NV502` / `im-jepawm`
- **目标出口**：`RSS 2027` / `IROS 2027` / `ICML 2027`（机器人物理控制与隐空间世界模型在线适配）
- **算力与基准口径**：单卡 FP32（`allow_tf32=False`，L40S 48G / 4090 24G），0 GPUh 预训练（直接加载官方现成冻结权重 `nicklashansen/tdmpc2` `mt80`/`mt30` 检查点，先 1 分钟实测核验 `model_size`/`latent_dim`/`simnorm_dim`/`horizon`）；默认 $\le 2$ 套公开 3D MuJoCo 基准——**首套主力为力矩控制 DMControl**（`walker-run` / `cheetah-run` / `quadruped-walk`，每步持续受质量/惯量/阻尼/摩擦物理激励，无接触前静默陷阱），严格满足 `AGENTS.md §2.2`（Stage-0a 通过后再启第二套跨套件 Meta-World）；Stage-0 $\le 0.75\text{ GPUh}$（CPU $\le 3600\text{ s}$），全篇 $\le 16\text{ GPUh}$（封顶 `24 GPUh`）。

## 1. 核心科学问题与升级动机（直面 NV502-03 全部 4 项结构缺陷）
官方冻结的 SimNorm 隐空间世界模型（`TD-MPC2`）将潜状态约束在分组概率单纯形乘积流形 $\Delta^{G \times V}$ 上（$z_g = \operatorname{softmax}(l_g)$）。在未知非执行器物理偏移（强质量/惯量增大、高阻尼、高滑移摩擦、外力偏置）下，现有极少步（5–30 步）测试时适配方法面临三重障碍：
1. 纯动作空间仿射校准（如 `ALRA` / `ACTUS`）在强惯量/自主漂移偏移（如 $3\times\text{--}10\times$ 质量增大）下存在结构性投影盲区；
2. 欧氏潜空间残差打出单纯形流形，而无加权 CLR 最小二乘（原 `NV502-03` 缺陷）因 SimNorm 输出高度稀疏会触发 $1/z_{g,i}$ 级逆 Fisher 尾噪爆炸，且 $\operatorname{clr}$ 输出协方差阵严格奇异；
3. 5–30 步在线反向传播微调（如 `JEPA-TTT`）高维参数过拟合且引入反向传播延迟。

**核心升级（一次性修补全部 4 项数学缺陷）**：
- **修补 ①（Fisher-Rao KL 二次代理取代无加权 CLR）**：对冻结动力学预激活 logits $l_{t+1}^{\text{nom}}$ 上的扰动 $\Delta l_{t+1} = \Phi(z_t, a_t)\theta$，直接最小化一步观测分布与预测分布的局部 KL 散度二阶展开 $\operatorname{KL}(z_{t+1}^{\text{obs}} \,\|\, \operatorname{softmax}(l_{t+1}^{\text{nom}} + \Delta l_{t+1}))$。其一阶驻点（Gauss-Newton / Fisher-Rao 自然梯度切空间投影）直接给出**无需 $\log(z+\epsilon)$** 的加权正规方程：
  $$G_\tau = \operatorname{blockdiag}\!\big(\operatorname{diag}(z_{\tau+1,g}^{\text{nom}}) - z_{\tau+1,g}^{\text{nom}}(z_{\tau+1,g}^{\text{nom}})^\top\big), \quad \text{广义残差 } e_\tau = z_{\tau+1}^{\text{obs}} - z_{\tau+1}^{\text{nom}}$$
  当尾部近零槽位 $z_{g,i} \to 0$ 时，$G_\tau$ 对角元 $z_{g,i}(1-z_{g,i}) \to 0$ 且残差自然受概率有界性约束，彻底消除 $1/z_{g,i}$ 逆 Fisher 尾噪爆炸与 $\epsilon$ 截断偏差。
- **修补 ②（稳态非衰减先验锚定）**：显式分离遗忘数据精度阵与恒定先验，
  $$S_t = \rho S_{t-1} + \Phi_t^\top G_t \Phi_t,\quad b_t = \rho b_{t-1} + \Phi_t^\top (z_{t+1}^{\text{obs}} - z_{t+1}^{\text{nom}}),\quad H_t = \lambda I + S_t \succeq \lambda I,\quad \theta_t = H_t^{-1} b_t$$
  任意时刻 $t \ge 0$ 与任意 $\rho \in (0.9, 1.0]$ 均严格满足 $H_t \succeq \lambda I \succ 0$（绝无 $\rho^t \lambda I \to 0$ 先验衰减漏洞），$p \le 32$ 维 Cholesky 求解耗时 $< 0.05\text{ ms}$；无偏移时 $b_t \approx 0 \implies \theta_t \approx 0$ 自动锚定零退化。
- **修补 ③（零数据泄露输出投影基 $U_k$ 与显式特征基 $\Phi$）**：直接对官方冻结动力学网络末层线性头权重矩阵 $W_{\text{dyn}}^{\text{out}}$（零环境轨迹数据、100% 来自公开冻结权重）做离线 SVD，取前 $k \in \{8, 16\}$ 个左奇异向量构造无泄露预激活子空间 $U_k \in \mathbb{R}^{D \times k}$。特征基 $\Phi(z_t, a_t) \in \mathbb{R}^{D \times p}$（$p \le 32$）由三部分组成：(a) 预激活自主漂移演化基 $\phi_{\text{drift}} = l_{t+1}^{\text{nom}} - l_t$（捕获阻尼/惯量速率缩放）；(b) $U_k$ 上的常量外力/重力偏置基；(c) 压缩低秩动作交互基（$U_{k_a}$ 与动作 $a_t$ 耦合），单步提供 $\text{dim}(s)$ 维真实物理自由度，15–30 步交互即可良定辨识 $p \le 32$ 维参数。
- **修补 ④（DMControl 力矩控制首套 + 冻结 $R,Q,\pi$ Oracle 上界诊断）**：首套主力选用 **DMControl 力矩控制**（`walker-run` / `cheetah-run` / `quadruped-walk`），每步持续受质量/阻尼/摩擦激励，避免 Meta-World 4D `mocap` 接触前不可辨识陷阱；并在 Stage-0a 首轮强制实测 **`True-Physics Dynamics Oracle + Frozen (R, Q, π)`** 以量化“仅修复动力学”的理论天花板。

## 2. 强无学习 Veto-1 对照与 Stage-0a 余量止损门槛
- **理论上限参照（仅诊断，非可部署基线）**：`True-Physics Dynamics Oracle`（冻结 $R,Q,\pi$ + 真实偏移 MuJoCo 一步步进后经冻结 `enc` 重编码）。
- **必配 Veto-1 强基线**：
  1. 原版冻结 `TD-MPC2`（无适配，测偏移掉点与 ID 护栏）；
  2. 无学习规划器鲁棒化（关闭过时冻结策略先验 `num_pi_trajs=0` / 调 MPPI 方差与视野）；
  3. 动作空间闭式仿射缩放+偏置在线校准（ALRA 风格零反传版，含强阻尼/质量校验）；
  4. 物理观测状态空间 10 行线性残差 RLS + 冻结 `enc` 重编码（状态可观低维强基线）；
  5. 3 行预激活 logit EMA 偏置与欧氏潜空间岭回归 RLS（直接检验 Fisher-Rao 加权与自主漂移基净增量）；
  6. （Stage-0b/Tier-1 对照）5 步 L2-SP 在线梯度微调末层（类 `JEPA-TTT`）与无加权 CLR-RLS 消融。
- **硬止损标准**：Stage-0a 先在 DMControl 独立 `probe_seeds`（与 `holdout_seeds` 互斥，零 $t=0$ 泄密，五键一致）实测：若（a）冻结基线在强非执行器偏移下掉点 $< 15\%$ 或 `True-Physics Dynamics Oracle` 相对无适配提升 $< 12\%$（证明瓶颈在冻结 $Q/\pi$）；或（b）任一极简无学习基线距 `Dynamics Oracle` 缺口 $< 5\%$；或（c）无偏移 ID 掉点 $> 2\%$ 且无法自锚定，则立即止损。
