# C-A1 理论框架与形式化证明：具身测试时缩放的 Best-of-$N$ 海市蜃楼（Continuation-Noise Inflation）

> **课题编号**：`C-A1`（源自 `BATCH-A`：ICLR 2027 `Sub #51955` Reviewer `3bcr` 质疑 ＋ `ACRO 2610.19677` ＋ `CoMP 2611.26855` ＋ NeurIPS 2026 Position `2606.30686`）  
> **方法范式**：`T3_FORENSIC_POSITION` ＋ `T1_THEORY_ZERO_TRAIN` 因果诊断协议  
> **与封版 `BENCH-01` 的正交边界**：`BENCH-01` 审计的是静态基准代码缺陷与榜单排序反转；本文审计的是 2025–2026 具身测试时缩放（TTS / Best-of-$N$ / World-Model Verifier）的核心上限指标「Oracle Headroom」在闭环随机续演下的**因果不可开采性**，二者对象、定理与实验体系 100% 正交。

---

## 1. 形式化设定（Closed-Loop Decision-Point Branching Process）

考虑一个在离散时间 $t = 0, 1, \dots, T-1$ 上闭环执行的随机动作块策略（如 Flow-Matching VLA $\pi_\theta$，每 $K$ 步重规划一次）。在决策点 $t^*$（如 $t^*=0$ 或回合中段接触前 $t^* = mK$），策略处于观测-状态历史 $\mathcal{F}_{t^*}$，通过注入潜噪声 $z_{t^*} \sim \mathcal{N}(0, I)$ 生成候选动作块：
$$a_{t^*} = G_\theta(z_{t^*}; o_{t^*}).$$
执行该动作块 $K$ 步之后，策略进入闭环续演阶段 $t > t^*$，其后续全部随机性（包括后续所有重规划步的流采样噪声 $\{z_{t^*+K}, z_{t^*+2K}, \dots\}$ 以及物理/传感器扰动）统一记为与 $\mathcal{F}_{t^*}$ 及 $z_{t^*}$ 独立的随机变量 $\xi \in \Xi$。

定义二值闭环任务成功指示变量：
$$Y(s_{t^*}, a_{t^*}, \xi) \in \{0, 1\},$$
以及在给定决策点状态与候选动作时的**真实条件成功概率（期望价值）**：
$$q(s_{t^*}, a) \triangleq \mathbb{E}_{\xi}\!\left[Y(s_{t^*}, a, \xi) \mid s_{t^*}, a\right] \in [0, 1].$$
单次标准闭环执行（`Vanilla-Single`, $N=1$）的期望成功率为：
$$\mathrm{SR}_1 \triangleq \mathbb{E}_{s_{t^*}, a, \xi}\!\left[Y(s_{t^*}, a, \xi)\right] = \mathbb{E}_{s_{t^*}, a}\!\left[q(s_{t^*}, a)\right].$$

---

## 2. 社区通行「Oracle Headroom」的四种因果口径

在决策点 $t^*$ 独立采样 $N$ 个候选动作块 $\{a^{(1)}, \dots, a^{(N)}\}$（对应独立噪声 $z_{t^*}^{(1)}, \dots, z_{t^*}^{(N)} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I)$）：

1. **社区通行独立续演 Oracle（`Naive-Oracle-BoN`）**：对每个候选动作 $a^{(i)}$ 分别配发**独立**下游随机续演 $\xi^{(i)} \stackrel{\text{i.i.d.}}{\sim} P_\xi$，取 $\max$：
   $$O_{\text{naive}}(N) \triangleq \mathbb{E}_{s_{t^*}, a^{(1:N)}, \xi^{(1:N)}}\!\left[\max_{i \in [N]} Y(s_{t^*}, a^{(i)}, \xi^{(i)})\right], \qquad \Delta_{\text{obs}}(N) \triangleq O_{\text{naive}}(N) - \mathrm{SR}_1.$$
2. **全同克隆海市蜃楼基线（`Identical-Clone-BoN`）**：令 $N$ 个候选动作**严格相同**（$a^{(1)} = \dots = a^{(N)} \equiv a^{(1)}$，步 $t^*$ 动作多样性严格为 $0$），仅独立采样下游续演 $\xi^{(1:N)}$：
   $$M_{\text{clone}}(N) \triangleq \mathbb{E}_{s_{t^*}, a^{(1)}, \xi^{(1:N)}}\!\left[\max_{i \in [N]} Y(s_{t^*}, a^{(1)}, \xi^{(i)})\right], \qquad \Delta_{\text{clone}}(N) \triangleq M_{\text{clone}}(N) - \mathrm{SR}_1.$$
3. **CRN 锁续演 Oracle（`CRN-Locked-Oracle`）**：在 $N$ 个不同候选动作上**严格共享同一份下游随机序列** $\xi^*$：
   $$O_{\text{CRN}}(N) \triangleq \mathbb{E}_{s_{t^*}, a^{(1:N)}, \xi^*}\!\left[\max_{i \in [N]} Y(s_{t^*}, a^{(i)}, \xi^*)\right], \qquad \Delta_{\text{CRN}}(N) \triangleq O_{\text{CRN}}(N) - \mathrm{SR}_1.$$
4. **零噪确定性续演 Oracle（`ZeroNoise-Cont-Oracle`）**：在步 $t^*$ 保留 $N$ 个随机候选动作 $a^{(1:N)}$，下游 $t > t^*$ 全部改用确定性 ODE（$z_{>t^*} \equiv 0$，消除策略侧续演随机性）：
   $$O_{\text{det}}(N) \triangleq \mathbb{E}_{s_{t^*}, a^{(1:N)}}\!\left[\max_{i \in [N]} Y(s_{t^*}, a^{(i)}, \xi_{\text{det}})\right], \qquad \Delta_{\text{det}}(N) \triangleq O_{\text{det}}(N) - \mathrm{SR}_{\text{det},1}.$$
5. **理想因果步-$t^*$ 校验器上限（Bayes-Optimal Causal Verifier Ceiling）**：任何仅观测 $\mathcal{F}_{t^*}$ 与 $\{a^{(1:N)}\}$、不知道未来 $\xi$ 的最优校验器必选 $i^* = \arg\max_i q(s_{t^*}, a^{(i)})$，其期望成功率为：
   $$V^*(N) \triangleq \mathbb{E}_{s_{t^*}, a^{(1:N)}}\!\left[\max_{i \in [N]} q(s_{t^*}, a^{(i)})\right], \qquad \Delta_{\text{causal}}^*(N) \triangleq V^*(N) - \mathrm{SR}_1.$$

---

## 3. 四条核心定理与证明

### 定理 1（配对 CRN 续演噪声精确分解定理）
对任意 $N \ge 1$，社区通行的独立续演 Oracle Headroom 恒满足精确加性分解：
$$\Delta_{\text{obs}}(N) = \underbrace{\Delta_{\text{CRN}}(N)}_{\text{锁续演动作余量}} + \underbrace{\Delta_{\text{CNI}}(N)}_{\text{独立续演噪声膨胀 (CNI)}}, \qquad \Delta_{\text{CNI}}(N) \triangleq O_{\text{naive}}(N) - O_{\text{CRN}}(N).$$
进一步地，对固定 $(s_{t^*}, a^{(1:N)})$，条件于候选集合有：
$$\mathbb{E}_{\xi^{(1:N)}}\!\left[\max_i Y(a^{(i)}, \xi^{(i)})\right] = 1 - \prod_{i=1}^{N}\left(1 - q(s_{t^*}, a^{(i)})\right),$$
而锁续演 Oracle 为 $1 - \mathbb{P}_{\xi^*}\!\left(\forall i,\; Y(a^{(i)}, \xi^*) = 0\right)$。当且仅当共享续演噪声 $\xi^*$ 在候选分支间诱导非负相关失败事件（正关联条件：$\mathbb{P}_{\xi^*}(\forall i, Y_i=0) \ge \prod_i \mathbb{P}_{\xi^*}(Y_i=0)$）时，恒有：
$$O_{\text{naive}}(N) \ge O_{\text{CRN}}(N), \qquad \Delta_{\text{CNI}}(N) \ge 0.$$

**证明**：第一式为逐点期望的代数分解。对独立续演 $\xi^{(1:N)}$，因 $Y_i \in \{0,1\}$ 相互条件独立，
$$\mathbb{P}\!\left(\max_{i\in[N]} Y_i = 1 \mid s_{t^*}, a^{(1:N)}\right) = 1 - \mathbb{P}\!\left(\forall i, Y_i = 0 \mid s_{t^*}, a^{(1:N)}\right) = 1 - \prod_{i=1}^N (1 - q_i).$$
在共享 $\xi^*$ 下，$\mathbb{P}_{\xi^*}(\max_i Y_i = 1 \mid s_{t^*}, a^{(1:N)}) = 1 - \mathbb{P}_{\xi^*}(\forall i, Y_i = 0 \mid s_{t^*}, a^{(1:N)})$。两式相减即得 $\Delta_{\text{CNI}}(N) = \mathbb{E}\!\left[\mathbb{P}_{\xi^*}(\forall i, Y_i = 0) - \prod_i (1 - q_i)\right]$，在正关联条件下严格非负。$\square$

---

### 定理 2（全同克隆 Pass@$N$ 精确解析律与 Veto-7 决定性分叉）
在全同克隆基线（步 $t^*$ 零动作多样性，$a^{(1)} = \dots = a^{(N)} \equiv a^{(1)}$）下，独立续演凭空制造的假余量精确满足：
$$\Delta_{\text{clone}}(N) = \mathbb{E}_{s_{t^*}, a^{(1)}}\!\left[1 - (1 - q)^N - q\right], \qquad q \triangleq q(s_{t^*}, a^{(1)}).$$
由此直接推得以下两项非平凡推论（**Veto-7 防代数恒等核心界线**）：
1. **决定性分叉界**：若闭环成败完全由初始布局与步 $t^*$ 动作决定（即 $q(s_{t^*}, a^{(1)}) \in \{0, 1\}$ a.s.，无续演随机性），则由于 $1 - (1-0)^N - 0 = 0$ 且 $1 - (1-1)^N - 1 = 0$，**恒有 $\Delta_{\text{clone}}(N) \equiv 0$**！因此，$\Delta_{\text{clone}}(N) > 0$ **绝非无条件代数恒等式**，而是对「真实 3D 闭环中由后续随机性主导的中间概率态质量」的严格物理测量！
2. **极值上界（Jensen 凹性界）**：令 $f_N(q) = 1 - (1-q)^N - q$。因其二阶导 $f_N''(q) = -N(N-1)(1-q)^{N-2} < 0$ 在 $[0,1]$ 严格凹，故对任意给定单次平均成功率 $\bar{p} = \mathbb{E}[q]$：
   $$0 \le \Delta_{\text{clone}}(N) \le f_N(\bar{p}) = 1 - (1-\bar{p})^N - \bar{p},$$
   且全局最大值取在 $q^* = 1 - N^{-1/(N-1)}$（当 $N=8$ 时 $q^* \approx 0.257$，单点假余量高达 **$+64.9\text{ pp}$**；当 $\bar{p}=0.43$（如 `π0.5` MT50）且全部任务同质时上界为 **$+55.9\text{ pp}$**，而真实实测值取决于 $q$ 在 $(0,1)$ 与 $\{0,1\}$ 间的实际经验分布！）。

**证明**：当 $a^{(i)} \equiv a^{(1)}$，各分支条件成功概率均为 $q$，由条件独立性得 $\mathbb{E}[\max_i Y_i \mid s_{t^*}, a^{(1)}] = 1 - (1-q)^N$，减去 $\mathbb{E}[Y_1 \mid s_{t^*}, a^{(1)}] = q$ 并取外期望即得 $\Delta_{\text{clone}}(N) = \mathbb{E}[f_N(q)]$。凹性直接由 $f_N''(q) < 0$ 与 Jensen 不等式 $\mathbb{E}[f_N(q)] \le f_N(\mathbb{E}[q])$ 得证，一阶条件 $f_N'(q^*) = N(1-q^*)^{N-1}-1 = 0$ 给出唯一极大点 $q^* = 1 - N^{-1/(N-1)}$。$\square$

---

### 定理 3（因果步-$t^*$ 校验器信息论上限与归一化效率系统失真）
对任意仅依赖历史信息 $\mathcal{F}_{t^*}$ 与候选动作集 $a^{(1:N)}$（即 $\mathcal{F}_{t^*} \cup \{a^{(1:N)}\}$-可测、与未来续演噪声 $\xi$ 独立）的实用选择器 $\hat{i} = \mathcal{S}(o_{t^*}, a^{(1:N)})$，其闭环净增益 $\Delta_{\text{sel}}(N) \triangleq \mathbb{E}[Y(a^{(\hat{i})}, \xi)] - \mathrm{SR}_1$ 严格受制于**三层因果夹逼不等式**：
$$\Delta_{\text{sel}}(N) \;\le\; \underbrace{\Delta_{\text{causal}}^*(N)}_{\text{理想因果校验器上限 } V^*(N)-\mathrm{SR}_1} \;\le\; \underbrace{\Delta_{\text{CRN}}(N)}_{\text{CRN 锁续演 Oracle 增益}} \;\stackrel{\text{正关联}}{\le}\; \underbrace{\Delta_{\text{obs}}(N)}_{\text{社区惯报独立 Oracle 增益}}.$$
**推论（效率评估系统性向下偏置）**：定义海市蜃楼占比 $\rho_{\text{mirage}}(N) \triangleq 1 - \frac{\Delta_{\text{CRN}}(N)}{\Delta_{\text{obs}}(N)}$（及更严格的因果不可开采占比 $\rho_{\text{causal}}(N) \triangleq 1 - \frac{\Delta_{\text{causal}}^*(N)}{\Delta_{\text{obs}}(N)} \ge \rho_{\text{mirage}}(N)$）。则社区惯用的归一化选择效率 $\eta_{\text{obs}} \triangleq \Delta_{\text{sel}} / \Delta_{\text{obs}}$ 相对真实去偏效率 $\eta_{\text{true}} \triangleq \Delta_{\text{sel}} / \Delta_{\text{CRN}}$ 被系统性地压低了一个因子 $(1 - \rho_{\text{mirage}})$：
$$\eta_{\text{obs}} = (1 - \rho_{\text{mirage}}) \cdot \eta_{\text{true}}.$$
即使一个**理论上完美的无穷算力 Bayes 最优校验器**（$\Delta_{\text{sel}} = \Delta_{\text{causal}}^*$），在社区惯用分母 $\Delta_{\text{obs}}$ 下的得分上限也被锁死在 $1 - \rho_{\text{causal}} \ll 1$，从而制造“实用世界模型/VLM 校验器全部失灵”的统计幻觉！

**证明**：因 $\hat{i}$ 与 $\xi$ 条件独立，$\mathbb{E}[Y(a^{(\hat{i})}, \xi) \mid s_{t^*}, a^{(1:N)}] = q(s_{t^*}, a^{(\hat{i})}) \le \max_{i\in[N]} q(s_{t^*}, a^{(i)})$，取外期望得第一不等式。因 $\max$ 为凸函数，由 Jensen 不等式：
$$\max_{i\in[N]} \mathbb{E}_{\xi^*}[Y(a^{(i)}, \xi^*) \mid s_{t^*}, a^{(1:N)}] \le \mathbb{E}_{\xi^*}\!\left[\max_{i\in[N]} Y(a^{(i)}, \xi^*) \mid s_{t^*}, a^{(1:N)}\right],$$
取外期望得 $\Delta_{\text{causal}}^*(N) \le \Delta_{\text{CRN}}(N)$。结合定理 1 即完成全部证明。$\square$

---

### 定理 4（两态相图：动作选择受限态 vs 续演方差受限态）
引入无量纲续演噪声比 $\rho_{\text{mirage}}(N)$ 与克隆解释率 $\gamma_{\text{clone}}(N) \triangleq \Delta_{\text{clone}}(N) / \Delta_{\text{obs}}(N)$，可将具身操作任务的测试时缩放潜力划分为两个正交物理机制：
1. **动作选择受限态（Action-Selection-Limited，$\rho_{\text{mirage}} \ll 0.3$ 且 $\Delta_{\text{CRN}}$ 显著）**：闭环成败主要由步 $t^*$ 的关键动作选择决定，提升步 $t^*$ 校验器（VLM / World Model / 动作共识）具备真实高上限；
2. **续演方差受限态（Continuation-Variance-Limited，$\rho_{\text{mirage}} \ge 0.4$ 且 $\gamma_{\text{clone}} \ge 0.5$）**：表观 Oracle Headroom 主要源于下游随机重规划噪声，**无论投入多少算力升级步 $t^*$ 校验器都触碰信息论死顶**；此时真正有效的测试时干预必须是**跨步物理重入/续演重采样**（直接解释 ICLR 2027 高分 `ACRO 2610.19677` 为何在 $\pi_{0.5}$ 真机涨 `+21.7 pp`）或**消除下游流采样方差**（对接确定性/低方差流续演）。
