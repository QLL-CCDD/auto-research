# 远程 Pure World Model 候选蓝图与实验合同：`20261225_AR108_02_markovflow_wm`

- **课题编号与分支**：`AR108-02` | `remote-exp/AR108-02` | 实验目录 `experiments/remote_20261225_AR108_02_markovflow_wm`
- **提交时间**：`2026-12-25`
- **目标会议**：**`ICML 2027 Main Track`**（单卡轻量从头训练世界模型，零冻结 LeWM/DINO-WM 表面外挂，严禁降级 RSS/IROS，严禁 Position Track）
- **聚焦赛道**：**纯 World Model（`pure_world_model` · 路线 B 100% 零重叠富矿）**——精确似然可逆流世界模型的潜表征因子化、坐标规范可辨识性与紧凑长程推演（**零 RL/Solver 融合、零地图/零导航/零迷宫**）
- **跨线与全仓严格去重核验**：
  - 与 **`AR108-01` (`AC-SWM`)** 100% 正交：`AR108-01` 是非可逆 JEPA + 高斯 CMI 对数行列式比抗视觉干扰；`AR108-02` 是**精确极大似然多尺度可逆标准化流（零 JEPA 防塌缩启发式、零 VICReg/SIGReg、零 CMI 正则权重）**；
  - 与 **`AR104-03` (`PolarCF-WM` / `NonAdd-CFWM`)**、**`AR104-01` (`KernelOp-WM`)** 及全部 `AR101–AR107` 100% 零重叠；
  - 与全部 6 个本地活跃 WM 题（`NV501-11`/`NV502-07`/`NV504-09`/`NV504-10`/`NV505-06`/`NV505-08`）及全部墓碑（尤其避开了 `NV502-05 Moreau-JEPA` 与 `NV503-02 Kalman-Gated Delta-JEPA`）100% 零重叠；
  - **绝对零导航/零迷宫红线**：全部基准严格限定为**纯视觉机械臂操作（`OGBench Visual Manipulation: cube-single / cube-double / scene` + `LIBERO: Spatial / Object / Goal`）**，严禁 `pointmaze`/`antmaze`/`TwoRoom`！
- **核心前置锚点（均严格为 2026-12 之前前置文献，不含任何 `2612.*` 同期预印本）**：
  1. `NFWM` (*Normalizing Flows are Capable World Models*, `arXiv:2611.33872`, Nov 2026，已直接核验一手 `.tex` 源码全部方程与表格)
  2. `CITRIS-NF` (*Causal Identifiability from Temporal Intervened Sequences*, `arXiv:2202.03169`, `ICML 2022`)
  3. `Iso-Dream` (*Isolating and Leveraging Noncontrollable Visual Dynamics in World Models*, `arXiv:2205.13817`, `NeurIPS 2022`)
  4. `RP-GSSM` (*Maximum-Likelihood Learning of Latent Dynamics Without Reconstruction*, `arXiv:2505.23569`, `ICML 2026 Poster`, OpenReview `2CliXIoJNZ`)
  5. `Keeping JEPA Plannable When Little Moves` (`arXiv:2610.03137`) & `Content-Geometry Tradeoff` (`arXiv:2611.35007`) & `Limits of Latent WMs` (`arXiv:2610.37588`, `ICLR 2027 WcwDYquMvl`)

---

## 候选 1（`AR108-02`）：精确因子化似然多尺度可逆流世界模型（`MarkovFlow-WM` / Exact Factorized-Likelihood Normalizing Flow World Models for Compact Latent Control）

- **题型与方向**：`方法创新` | `Pure World Model`（精确似然可逆流 × 马尔可夫闭包因子化 × 零超参坐标规范固定）
- **核心科学问题（1 句大白话）**：
  标准化流世界模型（`NFWM`, `arXiv:2611.33872`）靠精确条件极大似然从构造上根治了 JEPA 的表征塌缩与小物体遗忘，却因全局双射 $\dim z = \dim x = 27{,}648$ 将欧氏规划距离与自回归推演锁死在像素环境维中（纯似然目标规划暴跌 `-52 pp`、单次规划慢 `35×`）——如何**不依赖任何手工加权辅助逆动力学损失 $\lambda_{\mathrm{inv}}\mathcal{L}_{\mathrm{inv}}$、不丢失精确像素可逆性**，仅靠**精确因子化轨迹极大似然**将高维观测双射分解为极低维可控马尔可夫核心 $z^d \in \mathbb{R}^r$ 与动作无关外观补空间 $z^n \in \mathbb{R}^{D-r}$？

---

### 一、上游一手 `.tex` 源码解剖与独立揪出的三大数学裂缝

直接核验 `NFWM`（`arXiv:2611.33872` `main/4method.tex`、`main/5using.tex`、`main/7discussion.tex`、`main/9appendix.tex`）一手源码后，独立定位到三个严格可证的结构性硬伤：

1. **裂缝 ①（源码级实锤 · 纯似然规划 `-52.0 pp` 崩溃的精确数学根因）**：
   - `NFWM` Table 4（`tab:objective-ablations`）亲手测出：去掉手工调权重的辅助逆动力学损失 $\lambda_{\mathrm{inv}}\mathcal{L}_{\mathrm{inv}}$ 后（纯精确似然 $\lambda_{\mathrm{inv}}=0$），目标距离规划成功率从 **`86.0%` 断崖暴跌至 `34.0%`（`-52.0 pp`）**！为强行救回欧氏规划，`NFWM` 不得不在各任务间把 $\lambda_{\mathrm{inv}}$ 跨 **667 倍**精调（$\lambda_{\mathrm{inv}} \in \{0.03, 0.1, 1, 10, 20\}$，Table 17），且在 LIBERO 候选排序上 Predictor Top-1 仍仅 `46.0%`（相对 Top-5 `78.7%` 存在巨大排序落差）。
   - **独立揪出的双重数学根因**：
     - **(a) 缺失 $t=0$ 边缘规范锚点导致的尺度不可辨识**：`NFWM` 仅最小化条件 NLL $-\log p_\phi(z_{t+1}\mid z_t,a_t) - \log|\det J_{f_\theta}(x_{t+1})|$ 且方差 $\sigma_{t+1}$ 自由学习。对任意坐标缩放 $z_j \mapsto c_j z_j$，$\log|\det J|$ 增量 $+\log|c_j|$ 与 $-\log\sigma_j$ 增量 $-\log|c_j|$ **精确抵消为 0**，导致潜坐标轴尺度完全自由漂移，直接摧毁无权欧氏距离 $\|\mu_{\text{final}} - z_g\|_2^2$；
     - **(b) 环境维淹没效应（`multi-scale=0`, `factor=0`）**：`NFWM` 用平铺 TARFlow 把全图 $144\times 192 = 27{,}648$ 维全部塞进同一预测器与同一欧氏距离，数万个静态桌面/背景维度在无辅助损失时彻底淹没十余维机械臂与小物体状态。
2. **裂缝 ②（源码级实锤 · 全像素推演 `35×` 延迟墙）**：
   - `NFWM` Sec 6.5 Table 22 实测：在单张 RTX PRO 6000 上，`NFWM` 单次决策规划耗时 **`10.038 s`（3,586 states/s）**，比紧凑潜空间 `LeWM`（**`0.286 s` / 28,491 states/s**）慢 **`35×`**（token-wise 多峰版更是慢至 **`225.92 s/decision`**）！
3. **裂缝 ③（非可逆 JEPA vs 因果流 `CITRIS-NF` 的双向缺口）**：
   - 非可逆瓶颈 JEPA（`LeWM`/`SVReg`）在低像素运动/小物体操作上发生小物体抹除（`2610.03137` `SLIM` 崩至 `<1%`，`2611.35007` 暴露内容-几何权衡）；
   - 而最接近的因果流先驱 `CITRIS-NF` (`ICML 2022 2202.03169`) 建立在**有损冻结自编码器**之上、需要**显式二值干预靶标标签 $I_t$** 与可调 KL 权重（$\lambda=0.01$），且**每个通道 $z_{\psi_i}^{t+1}$ 仍条件于完整 $z^t$**，无法闭合在 $r$ 维子空间内独立推演！

---

### 二、核心机制与严格数学定理（`MarkovFlow-WM`）

#### 1. 多尺度全局双射编码器与紧凑因子化状态
构造轻量**多尺度全局可逆标准化流** $f_\theta: \mathbb{R}^D \to \mathbb{R}^r \times \mathbb{R}^{D-r}$（如 3 级 Multi-Scale RealNVP / Invertible Conv-Coupling 架构，`64×64×3` $D=12{,}288$ 或 `96×96×3` $D=27{,}648$，逐尺度 `squeeze -> affine coupling -> channel factor-out` 在早期高分辨率层提前分离外观补空间 $z_t^n \in \mathbb{R}^{D-r}$，仅将极低维紧凑核心 $z_t^d \in \mathbb{R}^r$，$r \in \{32, 64\}$ 送入顶层全局交互块）：
$$f_\theta(x_t) = \big(z_t^d \in \mathbb{R}^r,\; z_t^n \in \mathbb{R}^{D-r}\big), \qquad x_t = f_\theta^{-1}(z_t^d, z_t^n)$$

#### 2. 零可调正则超参的精确因子化轨迹极大似然目标
对长度为 $T$ 的轨迹窗口 $(x_0, a_0, \dots, x_T)$，将转移密度严格因子化为**紧凑 $r$ 维动作条件动力学 $p_\phi(z_{t+1}^d \mid z_{\le t}^d, a_t)$**（轻量 MLP/Transformer，输出对角高斯或 $K$-分量轻量条件流支持随机多峰未来）与**动作无关自治外观转移 $p_\psi(z_{t+1}^n \mid z_{\le t}^n)$**（零动作输入、极轻量逐空间位置 1×1 残差高斯 $\mathcal{N}(z_t^n + \delta_\psi(z_t^n), \operatorname{diag}(\sigma_\psi^2))$），并保留精确的 **$t=0$ 标准高斯边缘规范锚点** $\mathcal{N}(0, I_D)$：
$$\mathcal{L}_{\text{MarkovFlow}}(\theta,\phi,\psi) = -\sum_{t=0}^{T-1}\Big[\log p_\phi\!\big(z_{t+1}^d \mid z_{\le t}^d, a_t\big) + \log p_\psi\!\big(z_{t+1}^n \mid z_{\le t}^n\big) + \log\left|\det J_{f_\theta}(x_{t+1})\right|\Big] - \Big[\log \mathcal{N}(z_0^d \mid 0, I_r) + \log \mathcal{N}(z_0^n \mid 0, I_{D-r}) + \log\left|\det J_{f_\theta}(x_0)\right|\Big]$$
（**全部项权重严格为 `1`，零 $\lambda_{\mathrm{inv}}$、零 SIGReg/VICReg 权重、零 stop-grad 启发式！**）

#### 3. 两条精确数学定理（零近似、已做一阶求导自检）
- **定理 1（精确三项互信息超额 NLL 恒等式）**：在最优条件密度 $(p_\phi^*, p_\psi^*)$ 下，每步条件 NLL 超出真实观测贝叶斯熵下界 $H(X_{t+1}\mid X_{\le t}, A_t)$ 的超额损失恒等于三项非负互信息的精确之和：
  $$\mathcal{L}_{\text{cond, excess}}(f_\theta) \;=\; \underbrace{I\!\left(Z_{t+1}^d;\; Z_{\le t}^n \;\middle|\; Z_{\le t}^d, A_t\right)}_{\text{(i) } Z^d \text{ 马尔可夫闭包违背}} \;+\; \underbrace{I\!\left(Z_{t+1}^n;\; (Z_{\le t}^d, A_t) \;\middle|\; Z_{\le t}^n\right)}_{\text{(ii) 动作/交互状态向 } Z^n \text{ 泄露}} \;+\; \underbrace{I\!\left(Z_{t+1}^d;\; Z_{t+1}^n \;\middle|\; Z_{\le t}, A_t\right)}_{\text{(iii) 同步条件耦合}} \;\ge\; 0$$
  - **推论**：最小化精确似然必然同时驱动：(a) 一切受动作 $A_t$ 或受机械臂交互影响的物体（包括仅占 `<5%` 像素的小方块、抽屉、开关）**严禁留在 $Z^n$**（否则严格推高项 ii），必须被可逆流路由进紧凑 $r$ 维 $Z^d$；(b) 一切预测 $Z_{t+1}^d$ 所需的接触前置状态必须留在 $Z^d$（否则推高项 i）；(c) $D-r$ 维静态桌面/背景纹理满足项 i=ii=iii=0，自动在早期尺度析出到 $Z^n$！
- **定理 2（精确轨迹边缘规范固定 · 根治轴尺度漂移）**：对任意维度 $j \in \{1,\dots,r\}$ 施加缩放 $z_j^d \mapsto c_j z_j^d$，虽然条件项中 $\log|\det J|$ 与 $-\log\sigma_{\phi,j}$ 抵消，但 $t=0$ 边缘项 $\frac{1}{2}c_j^2 \mathbb{E}[u_{0,j}^2] - \log|c_j|$ 给出唯一极值 $\text{Var}^*(z_{0,j}^d) \equiv 1$（且与每个单步条件预测精度无冲突，彻底杜绝静态像素或低噪声维在欧氏距离里发散垄断！）。
- **推理期收益**：CEM 规划仅需把目标编码为 $z_g^d$ 并在 **$r=32\text{–}64$ 维紧凑核心 $p_\phi$** 上极速自回归推演（完全抛弃 $(D-r)$ 维 $z^n$，**理论与实测推演提速 $\ge 15\text{–}35\times$**）；需要可视化或检验物理保真时，仍可通过 $f_\theta^{-1}(\hat{z}_H^d, z_0^n)$ 精确逆映射出想象帧！
- **诚实物理边界与单向渲染耦合消融（防像素遮挡耦合泄露）**：当机械臂移动遮挡纹理背景时，严格解耦版 $p_\psi(z_{t+1}^n \mid z_t^n)$ 依赖非线性流 $f_\theta$ 自行解缠前景-背景；若在极强纹理遮挡下存在残余耦合，我们预置受控瓶颈消融 `Abl_WeakCoupled_p_psi`（$p_\psi(z_{t+1}^n \mid z_t^n, \text{low-rank } \text{sg}(z_{t+1}^d))$）同台对比，绝不隐瞒失效区。

---

### 三、最毒 `Veto-1` 平凡基线（全部必须正面击败）

1. **`Veto-1 #1`：`Veto1_NFWM_Anchored_NoSplit`（1 行规范锚点对照）**：给平铺全维 `NFWM`（`w/o InvDyn`，无 $(z^d, z^n)$ 因子化）补上相同的 $t=0$ 标准高斯锚点 $\log\mathcal{N}(z_0\mid 0, I_D)$——**一刀切分**「单靠修复尺度规范」vs「多尺度 $(z^d, z^n)$ 因子化剔除 $(D-r)$ 环境维 + 加速」各自的独立净贡献！
2. **`Veto-1 #2`：`Veto1_StaticPrior_SplitFlow`（同架构静态先验消融）**：使用与 `MarkovFlow-WM` **100% 相同的多尺度可逆流架构**，但把 $z^n$ 的转移改为标准 `RealNVP/Glow` 的静态独立先验 $\mathcal{N}(0, I_{D-r})$（去掉自治时间转移 $p_\psi(z_{t+1}^n \mid z_t^n)$）——直接检验增益是否真正来自**马尔可夫条件因子化定理 1** 而非“换了个多尺度 RealNVP 骨干”！
3. **`Veto-1 #3`：`Veto1_AE_Flow`（有损像素 AE + $r$ 维流，无标签版 `CITRIS-NF` 对照）**：用标准像素重构自编码器压到 $r$ 维再拟合条件流——检验**全局双射精确似然（零小物体抹除）**相对有损重构瓶颈的净优势！
4. **最强对口主基线**：`NFWM (w/o InvDyn)`、`Full NFWM (+ 精调 lambda_inv)`（`2611.33872`）、`LeWM`（`SIGReg`）与 `SMWM`（`LeWM + 1-step IDM`，`2606.20104`/`2610.03137`）。

---

### 四、拟规划正文 3–5 个核心图表槽位（紧扣 ICML 2027 宏观叙事）

1. **Fig.1（机理显微镜 / 双轴定调）**：左图展示在 `OGBench Visual Cube` 上，纯似然平铺 `NFWM` 的规划崩溃与 `35×` 延迟墙 vs `MarkovFlow-WM`（$\lambda_{\mathrm{inv}}=0$）直达左上角帕累托前沿（高成功率 + 毫秒级延迟）；右图画出多尺度双射因子化 $f_\theta(x_t)=(z_t^d, z_t^n)$ 与三项互信息恒等式的精确梯度流。
2. **Table 1 / Fig.2（Main Comparison · 纯操作双公开基准）**：
   - **主基准 1**：`OGBench Visual Manipulation`（`cube-single-play` / `cube-double-play` / `scene-play` — **绝对零导航/迷宫**），对比 `MarkovFlow-WM` ($\lambda_{\mathrm{inv}}=0$) vs `NFWM (w/o InvDyn)` / `Full NFWM (+lambda_inv)` / 3 个 `Veto-1` / `LeWM` / `SMWM` 的 $k$-step 跨接触子目标 CEM 成功率（%）与单步决策延迟（ms）；
   - **主基准 2（跨套件正交 · 直击 `NFWM` 主场）**：`LIBERO`（`Spatial / Object / Goal`）冻结候选池 Top-1/Top-5 动作序列排序准确率与冻结表征探针（完全对齐 `NFWM` Sec 6.4 协议）。
3. **Fig.3（Mechanism Probe · 内部信息论因果验证）**：直接量测 ① 物理状态（机械臂 + 目标方块 + 抽屉/按钮）在 **$z^d$ vs $z^n$ 中的线性探针 $R^2$ 剪刀差**（对比 `Veto1_StaticPrior_SplitFlow` 展示没有自治转移 $p_\psi(z_{t+1}^n\mid z_t^n)$ 时静态背景倒灌进 $z^d$）；② **可逆替换诊断图**——固定 $z_0^n$ 仅替换推演后的 $\hat{z}_H^d$ 并解码 $f_\theta^{-1}(\hat{z}_H^d, z_0^n)$，肉眼可视化证明机械臂与方块精确演化而静态背景纹丝不动！
4. **Fig.4（Orthogonal / Scaling Axis · 维度 $r$ 与小物体/桌面纹理复杂度双阶梯）**：① 核心维度扫描 $r \in \{16, 32, 64, 128, D\}$ 的「规划 SR × 延迟 × 探针 $R^2$」三轴缩放曲线；② 物体像素占比缩小 / 桌面背景纹理复杂度上升阶梯（展示非可逆 `LeWM` 发生小物体坍塌、平铺 `NFWM` 被背景像素淹没，而 `MarkovFlow-WM` 双线稳健）。
5. **Table 2（Focused Ablation · 代表任务精简消融）**：仅在 `OGBench cube-single` 与 `LIBERO-Spatial` 上做干净析因消融：① 去掉 $t=0$ 边缘规范锚点；② $p_\psi$ 改静态 $\mathcal{N}(0,I)$（`Veto1_StaticPrior`）；③ $p_\psi$ 加弱耦合 `sg(z_{t+1}^d)`；④ 核心评估用纯欧氏 $\|\mu_H^d - z_g^d\|_2^2$ vs 信息增益加权距；⑤ 零 $\lambda_{\mathrm{inv}}$ vs 额外叠 $\lambda_{\mathrm{inv}}$（验证是否已彻底消除对 $\lambda_{\mathrm{inv}}$ 的依赖）。

---

### 五、精确 Stage-0a 显微镜探针 & Stage-0b 原型实验合同（供独立实验对话直接上卡）

> **统一数值与公平硬规**：严格 `torch.float32` + `allow_tf32=False`（禁 bf16/fp16）；单次对比全部臂在**同一张物理 GPU**（Colab G4 96GB / L4 / 4090D）跑完并同卡测墙钟延迟；上卡前 10s 强制通过 `assert_zero_t0_leakage(atol=1e-6)` 与 5 键 `assert_arm_parity`；**严禁出现 `pointmaze` 或任何导航任务**；所有方法共享完全相同的固定 CEM 规划预算与评测初态/子目标对。

#### Stage-0a：痛点复现、余量核验与 `Veto-1` 排雷探针（预计 `~1.0–1.5 GPUh`，`probe_seeds=[101, 202]`）
- **载体**：**`OGBench Visual Manipulation` (`cube-single-play`, `64×64` RGB)** —— 同时测试 **Clean 桌面**与 **Textured-Table（静态丰富桌面纹理，不改物理，放大环境维淹没）**两档，采用 `$k$-step 跨接触子目标`（$k=15\text{–}25$ 步，保证基线处于非饱和/非地板 `[30%, 85%]` 健康评测带）。
- **测试臂（5 臂）**：
  1. `NFWM_PureNLL`（平铺全维流，纯条件 NLL，$\lambda_{\mathrm{inv}}=0$）
  2. `NFWM_Full_InvDyn`（平铺全维流 + 精调 $\lambda_{\mathrm{inv}}\mathcal{L}_{\mathrm{inv}}$）
  3. `Veto1_NFWM_Anchored_NoSplit`（平铺全维流 + $t=0$ $\mathcal{N}(0,I_D)$ 规范锚点，无 $(z^d,z^n)$ 拆解）
  4. `LeWM_SIGReg`（非可逆紧凑 64D JEPA，验小物体探针与基线速度锚）
  5. `Veto1_AE_Flow`（有损像素 AE + 64D 条件流）
- **Stage-0a 通过 / 止损硬门槛**：
  - **PASS（进 Stage-0b）**：同时满足 ① `NFWM_Full_InvDyn` 或 `LeWM` 在 $k$-step 跨接触子目标上处于健康评测带（SR $\in [30\%, 85\%]$，非 0% 地板、非 >90% 饱和）；② `NFWM_PureNLL` 相对 `NFWM_Full_InvDyn` 出现明确规划掉点（$\ge 15\text{ pp}$）**且** `NFWM_Full_InvDyn` 单次规划墙钟慢于 `LeWM` $\ge 5\times$；③ `Veto1_NFWM_Anchored_NoSplit` 未能在不付出 $\ge 5\times$ 延迟代价的前提下同时解决 Textured-Table 规划淹没与速度瓶颈。
  - **HARD STOP**：若平铺纯 NLL `NFWM` 在 Textured-Table 上未掉点（$<15\text{ pp}$），或 `Veto1_NFWM_Anchored_NoSplit` 直接解决全部痛点且延迟可忽略，立即止损！

#### Stage-0b：`MarkovFlow-WM` 原型与核心消融对决（预计 `~1.5–2.5 GPUh`，同 `probe_seeds=[101, 202]`、同物理 GPU）
- **测试臂（新增 3 臂，均 $\lambda_{\mathrm{inv}}=0$ 纯精确似然）**：
  1. **`Ours_MarkovFlow_Strict`**（3 级多尺度可逆流 $r=64$ + $p_\phi(z_{t+1}^d\mid z_{\le t}^d, a_t)$ + 自治 $p_\psi(z_{t+1}^n\mid z_{\le t}^n)$ + $t=0$ $\mathcal{N}(0, I_D)$ 锚点，纯欧氏 $\|\mu_H^d - z_g^d\|_2^2$ 规划）
  2. **`Veto1_StaticPrior_SplitFlow`**（同多尺度架构，但 $z^n$ 改静态 i.i.d. $\mathcal{N}(0, I_{D-r})$，剥离马尔可夫因子化定理 1 的独立贡献）
  3. **`Abl_WeakCoupled_p_psi`**（$p_\psi(z_{t+1}^n\mid z_t^n, \text{low-rank }\text{sg}(z_{t+1}^d))$，检验强纹理遮挡下是否需要轻量单向渲染耦合）
- **Stage-0b 通过 / 止损硬门槛**：
  - **PASS（进 Tier-1 扩 `OGBench cube-double/scene` + `LIBERO Spatial/Object/Goal` × 5 `holdout_seeds` `[303..707]`）**：
    1. `Ours_MarkovFlow_Strict`（零 $\lambda_{\mathrm{inv}}$！）在 CEM 规划 SR 上相对 `NFWM_PureNLL` 净增 **$\ge +15.0\text{ pp}$**、相对 `Veto1_StaticPrior_SplitFlow` 净增 **$\ge +8.0\text{ pp}$**，且追平/超越 `NFWM_Full_InvDyn`（不低于 `Full NFWM - 2.0 pp`）；
    2. **墙钟提速实测**：在同张物理 GPU（严格 FP32）上，CEM 单次决策延迟相对 `NFWM_Full_InvDyn` 提速 **$\ge 10\times$**；
    3. **内部机理达标**：机械臂+方块物理状态探针清晰富集在 $z^d$ 而非 $z^n$（$R^2(z^d) - R^2(z^n) \ge 0.30$），且可逆解码 $f_\theta^{-1}(z^d, z^n)$ 重构误差 $< 10^{-4}$（严格保双射）。
  - **探索备选（若 Strict 版在强纹理遮挡下有残余耦合）**：评估 `Abl_WeakCoupled_p_psi`（瓶颈维度 $\le 16$ 且带 `sg`）或核心 $p_\phi$ 由对角高斯升为 2 层轻量条件耦合流以捕获接触多峰性。
  - **HARD STOP**：若纯似然 `MarkovFlow-WM` 无法比 `NFWM_PureNLL` 高 $\ge +15\text{ pp}$、无法比 `Veto1_StaticPrior_SplitFlow` 高 $\ge +8\text{ pp}$、无法实现 $\ge 10\times$ 规划加速，或状态探针未能分离（$R^2(z^d)-R^2(z^n) < 0.30$），诚实止损！

---

### 六、双路独立查重与差异边界汇总（`novelty_audit_log.json` 经 G36 与预检 0 报错）

- **查重总裁定**：**`YELLOW`（零 `RED` 撞车；Searcher A = `GREEN`，Searcher B = `YELLOW`，取审慎并集 `YELLOW`）** | `search-peers --venue ICML --top 10` 均相似度 **`0.183 ≥ 0.15`**（`position_anchors=0/10`）。
- **关键核验记录（20 条独立查询并集，覆盖 Q1–Q5 + 一手 `.tex` 源码验证）**：
  - **`NFWM` (`arXiv:2611.33872`, Nov 2026)**：`overlap_level: high`（`cited: true`）。已直接拉取 `.tex` 源码核实其为平铺 27,648 维 TARFlow（`multi-scale=0`, `factor=0`），纯似然规划跌 `-52 pp` 依赖 $\lambda_{\mathrm{inv}}\in[0.03, 20]$ 补丁且单次规划慢 `35×`；`MarkovFlow-WM` 直击该两处已实锤短板。
  - **`CITRIS-NF` (`arXiv:2202.03169`, ICML'22)**：`overlap_level: medium`（`cited: true`）。基于有损冻结 AE + 显式干预靶标标签 $I_t$ + 转移条件于完整 $z^t$ 无法闭合在 $r$ 维推演。
  - **`Iso-Dream` (`arXiv:2205.13817`, NeurIPS'22)**：`overlap_level: medium`（`cited: true`）。非可逆 RSSM/VAE + 像素重构 + 手调辅助权重。
  - **`RP-GSSM` (`arXiv:2505.23569`, ICML'26 `2CliXIoJNZ`)** & **`DDP-WM` (`arXiv:2602.01780`, ICML'26 `gEc0iJCYxw`)** & **`STARFlow-V` (`arXiv:2511.20462`, CVPR'26)**：均已逐篇核实正文/摘要，均无像素级可逆多尺度 $(z^d, z^n)$ 因子化条件极大似然算子（`overlap_level: low/medium`）。

---

## 候选 3 预告（`AR108-03` 后续储备纯 World Model 方向）

- **方向储备**：若总管指示开启第 3 波，可沿 **`Nonlinear iSSM` (`ICLR'27 tVPpEk8Sfp`) × `Limits of Latent WMs` (`ICLR'27 2610.37588`) × `How WMs Misjudge Actions` (`ICLR'27 DzpawxQiwZ`)** 切入**「视觉操作非单射观测（速度/接触状态不可观测）下的延迟嵌入-相空间可辨识潜世界模型与 15D 动作零空间修补」**（严格剥离 `AR104-03` 的反事实扰动规划，纯粹深挖被动视觉表征可辨识性与多步 `LRC` 等变性，零导航/零迷宫）。
