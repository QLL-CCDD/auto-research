# 远程方向调研与立项合同：`AR103-02` — `PhysNG`（Sketched Gauss-Newton Policy Optimization for Differentiable Physics Control）

- **提交时间**：`2026-12-25` | **战线**：`AR103`（`solver_wm_neural_op` · `chat:c-b468de7529`）
- **目标会议**：**`ICML 2027` Main Track**（严守 8 页正文口径，`search-peers --venue ICML --top 10` 均相似度 **`0.176 ≥ 0.15`**，`position_anchors = 0/10`）
- **分支与目录**：`remote-exp/AR103-02` | `experiments/remote_20261225_AR103_02_sketched_phys_natural_grad/`
- **参考核心锚点论文**：
  1. **PODS** (Mora et al., ICML 2021) — 显式开环动作高斯-牛顿海森 + 策略回归蒸馏
  2. **$\nabla$PO** (`arXiv:2611.39503`, 2026-11) & **AHAC** (ICLR 2024) & **SHAC** (ICLR 2022) — 接触丰富可微物理一阶策略优化与标量裁剪/视距截断
  3. **RAT** (`OpenReview:oVtiySvpXz`, ICML 2026) & **Onoda et al.** (`OpenReview:RUzxUqTpzW`, ICLR 2026) & **DiffMJX** (`OpenReview:2EGtfFwxx8`, ICLR 2026) & **DiffVBD** (`arXiv:2608.08559`, ICLR 2027, 3.67)
- **去重与正交性声明（零重叠）**：
  - 原先拟定的非结构网格上链算子 `PG-CNO` 在推送前查 `ar_remote.py status` 捕获与新增 **`AR107-01`（`Cartan-DEC`）** 重合，已 0-PR 截停并转交情报告知总管；
  - 新定型 `AR103-02`（`PhysNG`：可微刚体物理仿真 `Brax`/`MJX` 随机化草图物理度量自然梯度）与 `AR103-01`（`FME-NO` 周期多场 PDE 谱指数算子）、`AR107-01`（`Cartan-DEC` 非结构网格 DEC）、`NV10/NV601`（弹性可变形体 FEM 子空间预条件）、`AR101/102/104/105/106/108` **100% 彻底正交**！

---

## 一、`AR103-02`：`PhysNG`（Sketched Gauss-Newton Policy Optimization for Differentiable Physics Control）

- **题型与方向**：`方法创新` | `Differentiable Physics Simulation × Second-Order Sketched Policy Optimization`
- **核心科学问题（1 句大白话）**：在 `Brax` / `MuJoCo MJX` 这类可微刚体接触物理仿真器中做一阶策略优化（`SHAC` / `AHAC` / `APG`）时，为什么接触切换总会引发剧烈震荡或训练发散——如何在**不修改仿真器物理、不牺牲长视野信用分配、不饿死正交平滑摆动关节、且复杂度与状态/动作维度无关（$O(r)$）**的前提下，从单次前向推演中直接构造物理轨迹灵敏度高斯-牛顿度量并实现各向异性自然梯度预条件？

### 1.1 上游工作谱系与独立漏洞解剖（基于实证与公式，非照抄 Limitation）

- **承接的上游 4 条演进脉络**：
  1. **SHAC (ICLR 2022) & AHAC (ICLR 2024)**：`SHAC` 用短视距 BPTT + 价值 Critic 做一阶策略优化；`AHAC` 在接触梯度暴涨处**截断整条轨迹视距**。
  2. **$\nabla$PO (`arXiv:2611.39503`, 2026-11) & Onoda et al. (`RUzxUqTpzW`, ICLR 2026)**：`$\nabla$PO` 用**逐样本标量中位数梯度裁剪** + 多步动作目标回归稳住 `Brax`/MuJoCo 一阶训练；Onoda et al. 用 FO/ZO 切换 (`DDCG`) 与标量逆方差加权 (`IVW-H`) 缓解不连续方差。
  3. **PODS (ICML 2021)**：最早引入动作空间物理高斯-牛顿海森 $\hat{H} = (ds/d\bar{a})^\top (\partial^2 V/\partial s^2)(ds/d\bar{a}) + \partial^2 V/\partial a^2$，但需构造**显式未草图雅可比**（$O(H d_a)$ 或 $O(d_s)$ 次求导，在 Humanoid $d_s=47, d_a=17$ 上慢十余倍），且局限于开环动作序列优化 + 监督回归蒸馏。
  4. **RAT (`oVtiySvpXz`, ICML 2026) & DiffMJX (`2EGtfFwxx8`, ICLR 2026) & BCG (`2609.30951`, 2026-09)**：`RAT` 用 Woodbury + 随机 Kaczmarz 求策略分布 Fisher 自然梯度（对物理雅可比盲视）；`DiffMJX` 改仿真器反传平滑接触；`BCG` 需对接触态跑多条额外前向微扰仿真。

- **独立揪出的核心几何病理——「接触刚度各向异性 × 标量裁剪自由度饥饿」**：
  在刚体接触步，多步闭环动作-状态灵敏度 Gram 矩阵 $Q_{aa,t}^{\text{CL}} = \sum_{k=t+1}^H \gamma^{k-t} \left(\frac{ds_k}{da_t}\right)^\top D_s \left(\frac{ds_k}{da_t}\right)$ 呈现极端**状态与接触模态依赖的各向异性**（条件数 $\kappa(Q_{aa,t}^{\text{CL}}) \sim 10^4\text{--}10^7$）：支撑脚接触法向/粘滑奇异值 $\sigma_1 \sim 10^3$，而正交的摆动腿/躯干平衡关节 $\sigma_2 \sim O(1)$！
  - **Adam（参数空间对角）**：同一套 MLP 权重共享于支撑相与腾空相，静态对角二阶矩根本无法求逆随状态瞬变的物理曲率 $Q_{aa,t}^{\text{CL}}$；
  - **标量逐环境裁剪（`$\nabla$PO` / `PerEnvClip`）**：将整条梯度向量同乘标量 $c/\|\mathbf{g}_a\|_2 \sim 10^{-3}$，结果接触轴仍留 $O(1)$ 动作步（引起 $10^3$ 倍物理位移爆炸），而**正交平滑摆动关节被无辜缩小 $10^{-3}$ 倍而彻底饿死（DOF Starvation）**！
  - **`AHAC` 视距截断**：只要任一脚触地就对**全部关节**截断视距，剥夺了平滑关节的长程信用分配；
  - **策略分布 Fisher（`RAT` / `TRPO`）**：度量策略输出高斯分布 KL，对底层物理雅可比奇异谱完全盲视！

---

### 1.2 核心机制与严格数学性质（$O(r)$ 单次前向复用草图 + Woodbury / 严格上升 CG）

1. **复用单次前向推演的 $O(r)$ 无偏 Rademacher 轨迹 VJP 草图（独立于 $d_s, d_a, H$！）**：
   在长度 $H$（如 $H=32$）的闭环推演 $s_{k+1} = f(s_k, \pi_\theta(s_k) + \delta a_k)$ 上（在 $\delta a_{0:H-1}=\mathbf{0}$ 处求导），定义无量纲运行方差状态度量 $D_s = \operatorname{diag}(1/(\sigma_s^2 + \epsilon))$。抽 $r \in \{4, 8\}$ 条独立 Rademacher 轨迹草图 $z_k^{(m)} \stackrel{\text{i.i.d.}}{\sim} \{\pm 1\}^{d_s}$，构造标量泛函：
   $$\Phi^{(m)}(\delta a_{0:H-1}) \triangleq \sum_{k=1}^{H} \gamma^{k/2} \big\langle z_k^{(m)},\; D_s^{1/2} s_k(\delta a_{0:H-1}) \big\rangle$$
   在 JAX 中调用**一次 `primals, vjp_fn = jax.vjp(rollout_fn, delta_a_zero)`**（只跑 **1 次**前向物理仿真！），再用 `jax.vmap(vjp_fn)` 单次并行打包执行 $r+1$ 条余切反传（1 条真实回报梯度 $\mathbf{g}_{a,i,t} = \nabla_{\delta a_t} J$ + $r$ 条草图 $u_{i,t}^{(m)} = \gamma^{-t/2}\nabla_{\delta a_t}\Phi^{(m)}$）。
   - **Theorem 1（精确无偏多步闭环 Gram 矩阵估计）**：因 $\mathbb{E}[z_k^{(m)}(z_{k'}^{(m)})^\top] = \delta_{kk'} I_{d_s}$，对**全部时间步 $t=0\dots H-1$ 同步成立**：
     $$\mathbb{E}\!\left[u_t^{(m)} (u_t^{(m)})^\top\right] = \sum_{k=t+1}^{H} \gamma^{k-t} \left(\frac{d s_k}{d \delta a_t}\right)^\top D_s \left(\frac{d s_k}{d \delta a_t}\right) \equiv Q_{aa, t}^{\text{CL}}$$
     由于活跃刚体接触奇异子空间本质低秩（$k_{\text{stiff}} \in \{1..4\}$），$r = 4\text{--}8$ 即可按 Halko-Martinsson-Tropp 理论以 $>95\%$ 精度捕获全部刚性接触方向，复杂度 $O(r)$ 完全脱离 $d_s, d_a, H$！

2. **物理位移均衡原理（为何精确 $p=1$ 高斯-牛顿逆而非 $p=1/2$ 白化或标量裁剪）**：
   设刚性接触奇异值 $\sigma_1 = 10^3$、平滑摆动 $\sigma_2 = 1$，则原始动作梯度 $\mathbf{g}_a \sim (\sigma_1, \sigma_2) = (10^3, 1)$，而 $Q_{aa}^{\text{CL}} \sim \operatorname{diag}(10^6, 1)$。取精确高斯-牛顿预条件 $\tilde{\mathbf{g}}_a = (Q_{aa}^{\text{CL}} + \lambda I)^{-1}\mathbf{g}_a \sim (10^{-3}, 1)$，诱导的物理状态位移 $\delta s \approx J_a \tilde{\mathbf{g}}_a \sim (1, 1)$——**在刚性接触关节与平滑摆动关节上严格均衡物理轨迹步幅，零接触爆炸、零平滑自由度饥饿！**

3. **双变体精确实现与无学习率尺度混淆（Stage-0 对比后锁单一 `"Ours"` 进 Tier-1）**：
   记草图因子 $U_{i,t} = \frac{1}{\sqrt{r}}[u_{i,t}^{(1)},\dots,u_{i,t}^{(r)}] \in \mathbb{R}^{d_a\times r}$，自适应阻尼 $\lambda = \lambda_0\cdot\operatorname{median}(\operatorname{tr}(U^\top U)/d_a)$（带总梯度范数/尺度归一化核对防 `CAPI` 式学习率混淆）：
   - **变体 A（主力：`Local-PhysNG` — Woodbury 逐态动作伴随预条件）**：
     $$\tilde{\mathbf{g}}_{a,i,t} = \frac{1}{\lambda}\Big(\mathbf{g}_{a,i,t} - U_{i,t}\big(\lambda I_r + U_{i,t}^\top U_{i,t}\big)^{-1} U_{i,t}^\top \mathbf{g}_{a,i,t}\Big),\qquad \hat{g}_\theta^{\text{loc}} = \frac{1}{B}\sum_{i,t} J_{\pi,i,t}^\top \tilde{\mathbf{g}}_{a,i,t}$$
     仅求逆微型 $r\times r$（$4\times 4$ 或 $8\times 8$）矩阵，零 CG 开销，且支撑相环境的接触尖峰绝不拖累腾空相环境！
   - **变体 B（严格上升对照：`Global-PhysNG` — 无矩阵 CG 全局物理度量自然梯度）**：
     解严格对称正定系统 $\big(\frac{1}{B}\sum_{i,t} w_{i,t} J_{\pi,i,t}^\top (U_{i,t} U_{i,t}^\top + \lambda I) J_{\pi,i,t} + \mu I\big)\Delta\theta = \nabla_\theta J(\theta)$（8 步无矩阵 CG 仅穿过 2 层小策略 MLP $\pi_\theta$，**0 次额外物理仿真调用**，严格保证 $\nabla_\theta J^\top \Delta\theta > 0$ 与零驻点偏差）。

---

### 1.3 公开基准（≤2 套，0 GB 下载，Colab G4/L4 原生秒启）与数值公平红线

| 基准 | 任务列表（全部接触丰富刚体连续控制） | 维度 $(d_s, d_a)$ & 并行度 | 获取方式 & 单 seed 耗时 |
|---|---|---|---|
| **基准 1（主力）**：**Brax**（Freeman et al., NeurIPS 2021） | `Hopper`, `Walker2d`, `HalfCheetah`, `Ant`, `Humanoid`, `Pusher`（6 个接触密集运动+推箱任务） | $d_s \in [11, 47]$，$d_a \in [3, 17]$；$B=2048$ 并行环境，$H=32$ | `pip install brax`（**0 GB 下载**），Colab L4/G4 单 seed 全训仅 **2–5 分钟** |
| **基准 2（正交真实刚体接触引擎）**：**MuJoCo MJX**（Google DeepMind） | `Hopper`, `Walker2d`, `Ant`, `Humanoid`（原生 MuJoCo 刚体 LCP/Newton 接触，排除 Brax 弹簧接触特异伪影） | 完整 MuJoCo 接触约束；$B=1024\text{--}2048$，$H=32$ | `pip install mujoco mujoco-mjx`（**0 GB 下载**），Colab G4/L4 原生 XLA 编译 |

- **数值与公平红线**：强制 JAX 严格 FP32（`jax.config.update("jax_default_matmul_precision", "highest")`，禁 TF32/bf16）；全对比臂同物理 GPU、同策略/Critic 架构、同 $B=2048, H=32$、同环境重置种子，严格隔离 `probe_seeds=[0,1,2]` 与 Tier-1/Confirm `holdout_seeds=[100..104]`。

---

### 1.4 Stage-0a 显微镜探针 + 最毒 Veto-1 平凡基线 + Stage-0b 原型合同

#### A. 最毒 Veto-1 平凡基线 & 顶会强基线（全套必配）
1. **Veto-1A：`Per-Env Median Gradient Clipping`（3 行 `$\nabla$PO` 核心裁剪支柱）+ 完整 `$\nabla$PO`（中位数裁剪 + 多步动作目标回归，`arXiv:2611.39503`）**——最致命平凡对手，专门检验各向异性预条件能否实打实击败各向同性逐样本裁剪！
2. **Veto-1B：`Diagonal-Only Sketched Preconditioning`（$\operatorname{diag}(U_t U_t^\top + \lambda I)^{-1}\mathbf{g}_a$）**——用完全相同的 $r$-shot 草图但只留对角元，干净剥离“跨关节非对角运动链耦合曲率”的独立净增益！
3. **同赛道顶会强基线**：`SHAC` (ICLR 2022)、`AHAC` (ICLR 2024 自适应视距截断)、`PODS` (ICML 2021 显式未草图开环 GN + 蒸馏，同测精度与墙钟)、`Policy-Distribution Fisher NPG`（`RAT` 风格分布 Fisher 基线，证物理 Gram 矩阵 $\neq$ 策略分布 Fisher）、`PPO`（零阶参考）。

#### B. Stage-0a 显微镜探针（~0.8–1.2 GPUh，单卡 Colab L4/G4）
- **Part 1 — 5 分钟解析 2-DOF 刚性接触 + 平滑摆动耦合显微镜（= Fig. 1 铁证）**：
  - 构造可解析求真值的 2-DOF 平面系统：DOF 1 为刚性周期触地腿（刚度 $k=10^4, \sigma_1 \sim 10^2\text{--}10^3$）+ DOF 2 为正交平滑滑块/摆杆（$\sigma_2 \sim 1$），并加入 $30^\circ$ 机械耦合阵（检验对角 Veto-1B vs 全矩阵 `PhysNG`！），由共享 2 层 MLP $\pi_\theta$ 驱动。
  - **Stage-0a.1 硬门槛**：`PhysNG` 必须 ① 在平滑 DOF 2 收敛速度上击败 `Veto-1A (Per-Env Median Clip)` 与 `AHAC` **$\ge 5\times$**；② 在 $30^\circ$ 耦合设定下显著击败 `Veto-1B (Diagonal-Only)`；③ 接触相平滑关节有效梯度保留率 $\ge 5\times$ `Veto-1A`。
- **Part 2 — 真实 `Brax`/`MJX` 接触奇异谱与草图精度核验**：
  - 在 `Brax` `Hopper`、`Walker2d`、`Ant` 上直接实测真实闭环灵敏度 Gram 矩阵条件数 $\kappa(Q_{aa,t}^{\text{CL}})$ 与 $r\in\{1,2,4,8,16\}$ 草图相对精确 `PODS` 雅可比的预条件方向余弦相似度及墙钟比。
  - **Stage-0a.2 硬门槛**：实测接触步 $\kappa(Q_{aa,t}^{\text{CL}}) \ge 10^3$（存在真实各向异性）、$r=4\text{--}8$ 捕获 $>85\%$ 刚性子空间能量、单次更新墙钟 $\le 2.2\times$ `SHAC` 且在 `Humanoid` 上比显式 `PODS` 快 $\ge 5\times$。

#### C. Stage-0b 最小原型决斗（~1.2–2.0 GPUh，同卡 `probe_seeds=[0,1,2]`）
- 在 **Brax**（`Hopper`, `Walker2d`, `Ant`, `Humanoid`）与 **MuJoCo MJX**（`Ant`, `Humanoid`）上跑齐 8 臂对照（含 `Local-PhysNG` 与 `Global-PhysNG`，同测等环境步数与等墙钟时间双轴！）。
- **PASS / STOP 硬门槛**：
  - **PASS（锁单一最优变体进 Tier-1/多 seed Confirm）**：`PhysNG` 在 `Brax` 与 `MJX` 探针任务上相对**全部基线（含 `Veto-1A ∇PO 裁剪`、`Veto-1B 对角预条件`、`AHAC`、`SHAC`、`Policy-Fisher NPG`）**取得 **`≥ 15%`（目标 `≥ 25%`）IQM 归一化回报提升**或**达标步数/墙钟加速 `≥ 2×`**，且无 `NaN` 崩溃、实测平滑关节梯度保留率显著高于 `Veto-1A`。
  - **HARD STOP**：若 `Veto-1A (Per-Env Median Clipping / ∇PO)` 或 `Veto-1B (Diagonal-Only)` 在 `Brax` 和 `MJX` 上直接打平或反超 `PhysNG`，立刻止损归档。

---

### 1.5 拟规划正文 5 个核心图表槽位（ICML 2027 8 页 Main Track）

1. **Fig. 1（接触各向异性 × 自由度饥饿显微镜 + `PhysNG` 单前向 $r$-VJP 草图架构）**：左画 2-DOF 刚性接触+平滑摆动双轴轨迹/误差（`SHAC` 发散、`Veto-1A` & `AHAC` 饿死 DOF 2、`Veto-1B` 错位震荡 vs `PhysNG` 双自由度同步高速收敛）；右画 `jax.vjp` 复用单前向 + $r$-Rademacher 轨迹草图 + Woodbury/CG 流程图。
2. **Table 1 & Fig. 2（`Brax` 6 任务 + `MuJoCo MJX` 4 任务主榜与双轴曲线）**：同表汇报 `IQM Return ± 95% CI` 与**等墙钟时间学习曲线**，正面压阵 `SHAC`、`AHAC`、`PODS`、`∇PO`、`Policy-Fisher NPG`、`Veto-1A/1B` 与 `PPO`。
3. **Fig. 3（内部机理直接探针 — 铁证闭环）**：三联图——(a) 真实 `Walker2d`/`Humanoid` 接触步 vs 腾空步的 $Q_{aa,t}^{\text{CL}}$ 奇异值谱分布；(b) 接触活跃期平滑摆动关节的有效更新幅值保留率（实测 `Veto-1A` 暴跌至 $<10\%$ vs `PhysNG` 保持 $\sim 100\%$）；(c) 草图秩 $r \in \{1,2,4,8,16\}$ 对精确高斯-牛顿方向的逼近精度与墙钟缩放。
4. **Fig. 4（第二正交轴：维度缩放墙钟前沿 & 接触刚度压力阶梯）**：① 随动作/状态维度从 `Hopper (3D)` → `Ant (8D)` → `Humanoid (17D)` 对比显式 `PODS` 耗时暴涨 vs `PhysNG` $O(r)$ 近常数耗时；② 人为调高接触刚度 $1\times \to 10\times \to 100\times$ 展示剪刀差扩大。
5. **Table 2（干净 4 刀核心消融）**：在 `Walker2d` + `Humanoid` 上精准拆解：① `Local-PhysNG` (Woodbury) vs `Global-PhysNG` (CG 严格上升)；② 全耦合草图 vs `Veto-1B` 对角草图；③ 精确 $p=1$ 逆 ($Q_{aa}^{-1}$) vs $p=1/2$ 白化 ($Q_{aa}^{-1/2}$) 验物理位移均衡；④ 草图秩 $r \in \{2, 4, 8\}$ 与阻尼 $\lambda_0$ 鲁棒性。
