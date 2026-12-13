# 红队法医审计报告：[Main #4 · CA-01 Best-of-N Mirage]

---

### 一句话核心机制（通用 ML 语言）
在序列随机控制（receding-horizon MDP）中，对某决策点 $t^*$ 采样的 $N$ 个候选动作分别配发**独立**的下游随机续演流 $\xi^{(i)}$ 并取二值结果 $\max$，会将后续阶段固有的伯努利结果方差直接转化为与步 $t^*$ 动作质量无关的虚高 $\text{Pass@}N$ 增益 $\mathbb{E}[1-(1-q)^N-q]$；采用公共随机数（Common Random Numbers, CRN）锁定下游随机流 $\xi^*$ 与零多样性克隆对照（Identical-Clone）可将动作可开采余量与续演噪声膨胀分离。

---

### 预测 ICML 2027 分数与分级
- **预测分数**：**3 / 10**（Weak Reject / Reject；若补齐 LIBERO 并重改叙事与引用后仍偏弱，上限约 4–5 分）
- **分级**：**高危，建议撤稿或大改（不要按现状投出）**
- **最致命判词**：**本文核心洞察（独立续演 $\mathbb{E}[1-(1-\bar{p})^N]$ 混淆）直接脱胎于尚未公开的 ICLR 2027 匿名投稿 #51955 的审稿人 `3bcr` 意见却在正式投稿版中抹去了审稿人归属，且完全撞车已公开发表的 2026 年 10 月论文 `arXiv:2610.37196`（CRN + 可复现分支 + 多续演去噪反事实协议测量 Best-of-N 真实可选择余量）；同时“8 篇文献审计”将仅测动作误差或实用规划器的论文强行归类为 5/8 报错独立续演 Oracle，正文还残留未完成 LIBERO 占位符与 `verify_ca01_numbers.py` 文件名。**

---

### 真实亮点（≤2 条）
1. **工程防线与单源可复算性扎实（MetaWorld 部分）**：`run_p99_ca01_bon_mirage_pilot.py` 在严格 `torch.float32` 下实施了四项硬断言（参数/buffer dtype、prefix KV 复用 bit-exact 误差 `0.0`、前缀重放 `max|\Delta obs|=0.0`、克隆动作差 `0.0`），`verify_ca01_numbers.py` 驱动 `tables_generated.tex`，MetaWorld 两架构 96 个状态（2,880 局 rollout）的原始 JSON 与表 2/表 3/表 4 几乎全部可精确复算。
2. **Identical-Clone 零多样性对照在 $\pi_{0.5}$ 上的实证冲击力强**：在 MetaWorld-MT50 $t^*=0$ 上，$\pi_{0.5}$（3.6B，$n=32$）重复执行完全相同的动作 8 次（`Clone`）即从 `43.8%` 跳至 `81.3%`（`+37.5 pp`, `12W/0L`, $p=4.88\times 10^{-4}$），与 8 个不同候选的 `Naive`（`84.4%`）无显著差异（$p=1.000$），直观展示了后续随机性对 $\max$ Oracle 的巨大伪增益。

---

### Top 3 致命攻击点（按严重度排序）

#### 致命攻击点 1：核心方法被已发论文 `arXiv:2610.37196` 直接撞车，且思想源头涉嫌未恰当致谢 ICLR 2027 审稿人 `3bcr`
- **证据 1（已公开同题撞车且未引用）**：`arXiv:2610.37196`（Haojia Gao et al., Oct 2026, *"How Much Can Best-of-N Help a World Action Model? Measuring Selectable Headroom and Realizing It in Closed Loop"*）已先于本文提出完全同构的问题诊断与去噪协议——指出标准 Best-of-$N$“selectable headroom”混淆了候选动作质量与后续环境随机性，采用**位级可复现分支（bitwise-reproducible branching）、Common Random Numbers（CRN）、每个候选 17 次重复续演（repeated continuations）与 held-out oracle**量化真实可选择比例（实测为 24%–66%），并进一步给出了真正能提分的 fail-gated selector（实测从 76.9%→81.6% / 62.6%→69.8%）。该文在 `manuscript_icml2027/references.bib` 中**完全未引用**。且 `arXiv:2610.37196` 使用 17 次重复续演直接逼近因果上限 $V^*(N)$，比本文仅用 1 条 $\xi^*$ 的 `CRN-Locked` 更严格。
- **证据 2（匿名审稿人贡献剥离）**：仓库自述 `theory_proofs.md:L3` 明确写明课题源自 *“ICLR 2027 Sub #51955 Reviewer 3bcr 质疑”*，实验目录 `experiments/ca01_bon_mirage/references.bib:L9` 亦明记 *“Reviewer 3bcr explicitly raised Bernoulli continuation-noise confounding in Oracle Headroom”*（OpenReview 记录可查 Reviewer `3bcr` 已明确写出 $O_N = \mathbb{E}[1-(1-\bar{p})^N]$ 在独立续演下即使候选分布无差异也会给出相同虚高 headroom）。但到投稿手稿 `manuscript_icml2027/references.bib:L6` 时，该说明被删去改为 `note = {Under review}`，`main.tex` 全文只字未提 Reviewer `3bcr`，反而将 `Sub #51955`（一份尚未发表的匿名在审稿）列为 Table 1 批判靶心（`Critical`）。这对审稿人与 AC 来说构成极严重的学术归属与伦理风险。
- **证据 3（与 LLM 2024–2026 BoN/Pass@k 文献严重脱节）**：`references.bib` 仅引了 `brown2024large`、`snell2025scaling`、`chen2021evaluating` 和机器人侧的 `khattar2026rewardhacking`（`arXiv:2611.33398`），遗漏了多篇关键文献：`arXiv:2411.17501`（*Inference Scaling Flaws*）、`arXiv:2503.21878`（*Is Best-of-N the Best of Them?*）、`arXiv:2510.03199`（*Best-of-Majority*）、`arXiv:2506.04210`（甚至同用 *Mirage of Test-Time Scaling* 标题）、`arXiv:2504.20879`（*The Leaderboard Illusion*）、`arXiv:2508.21188`（*Mirage or Method?*）以及 `arXiv:2610.31544`（*Same Luck, Different Choice: Twin-World Credit Assignment*，在序贯智能体 RL 分叉点用 CRN 隔离选择与后续随机性）。

#### 致命攻击点 2：“理论定理”本质为初等伯努利/Jensen 恒等式套壳，且“8 篇协议审计”与多项核心实证存在严重失实与选择性偏倚
1. **数学理论平凡化 + 编号错乱 + Proposition 无证明**：
   - `main.tex:L145–193` 的三个定理均是大学一年级概率/微积分恒等式：Theorem 2.2（`thm:crn_decomp`）只是 $\mathbb{P}(\max_i Y_i=1)=1-\mathbb{P}(\forall i, Y_i=0)$ 减去 CRN；Theorem 2.3（`thm:clone_law`）只是标准 $\text{Pass@}N(q) - q = 1-(1-q)^N-q$ 对 $q$ 求导与 Jensen 凹不等式；Theorem 2.4（`thm:efficiency_distortion`）的 Eq. (6) 是对凸函数 $\max$ 套 1 行 Jensen（经典 EVPI 上界），而 Eq. (7) $\eta_{\text{obs}}=(1-\rho_{\text{mirage}})\eta_{\text{true}}$ 只是把分数拆成 $\frac{a}{b}=\frac{c}{b}\cdot\frac{a}{c}$ 的代数恒等式。
   - **自相矛盾与编号错位**：`main.tex:L72` 声称 *“We prove four theorems”*，但正文实际只有 3 个 Theorem（因 `Definition 2.1` 共用计数器，编号为 **2.2, 2.3, 2.4**）和 1 个**毫无证明**的 heuristic 阈值定义 **Proposition 2.5**（`prop:phase`, `L195–202`）。同时 `make_figures_ca01_icml.py:L99, L357` 生成的 `fig1(a)` 标题仍写 `Theorem 2`、`fig3(b)` 标题仍写 `(Theorem 4)`，与正文编号（2.3 与 Proposition 2.5）完全对不上！
   - **正关联假设无证明且被自身数据反例打破**：Theorem 2.2 与 2.4 均依赖“共享 $\xi^*$ 诱导非负失败关联”条件（`main.tex:L158, L183`），但本文既未证明闭环 VLA+MuJoCo 满足该条件，且在 $\pi_{0.5}$ $t^*=20$（`main.tex:L260`）实测出 $\Delta_{\text{CNI}} = -6.25\text{ pp} < 0$（`CRN-Locked` 75.0% > `Naive` 68.8%, $\rho=-50.0\%$），直接违背“非负膨胀”预期。
2. **“8 篇文献协议审计（5/8 Yes）”存在严重归类失真**：
   - 核查后 8 篇文献均真实存在，但 Table 1（`tables_generated.tex:L15–24`）声称 *“5/8 report independent-continuation Oracle or sampling ceilings”* 是把无关协议混为一谈：
     - `Evaluating TTS (Sub #51955)`：确实报告闭环独立续演 Oracle，但属**未发表在审匿名稿**，且审稿人已点出问题。
     - `RoboMonkey (2506.17811)`：其 Oracle 幂律缩放曲线测的是**离线动作预测与真值动作之间的 RMSE/L1 误差**，并非闭环多步独立续演成功率；其闭环实验只跑了实用 VLM verifier，并未宣称闭环独立续演 Oracle Ceiling。
     - `DSRL (2506.15799)`：核心是潜空间 RL 策略微调（training-time RL adaptation），并非以独立续演 Best-of-N Oracle Headroom 为结论的论文；`ca01_0gpu_protocol_audit.json:L58` 将其诊断对照记为 `Yes` 属强行凑数。
     - `GPC (2510.01068)`：做的是测试时多策略分数凸组合（score composition）而非 Best-of-N Oracle Headroom 基准。
     - `AFFECT (2611.25980)`：训练动力学忠实世界模型，测规划成功率 `+8.3%` 与 Pearson $r$（$0.47\to 0.79$），根本未报告任何 Oracle Headroom；连 `ca01_0gpu_protocol_audit.json:L97` 自己都写明它没有报告 ceiling，Table 1 却仍标 `Indep. Cont. = Yes`！
   - 换言之，真正以“闭环独立续演 Oracle Headroom 虚高”为靶点的文献在 Table 1 实为 **1/8**（且还是在审匿名稿），却被包装成 **5/8 系统性缺陷**（同时漏掉真正测闭环 BoN headroom 并已用 CRN 修复的 `arXiv:2610.37196`）。
3. **“非樱桃采摘（Non-cherry-picked）16 任务面板”实为按 P90 噪声翻转率排序硬选**：
   - `main.tex:L216, L404` 反复强调 16 个 MetaWorld 任务是 *“pre-registered ... To prevent post-hoc task cherry-picking”*。
   - **源码实锤**（`run_0gpu_tts_protocol_audit.py:L230–239`）：选任务时直接读取先验运行 `p90_mw_rl_anatomy_full.json`（$\pi_{0.5}$ 在 MT50 上的结果），在每个难度层内部按 **`-(1 if mixed_sft else 0)` 和 `-per_task[t]["flips"]`（随机 vs 零噪声翻转次数）降序挑取前 4 个任务**！
   - 我们对 `p90_mw_rl_anatomy_full.json` 全 50 任务的复算表明：Easy 28 任务仅 9 个有混合结果，选中 4 任务独占 4/4（且占 Easy 全部 10 次噪声翻转中的 6 次）；Medium 11 任务仅 2 个混合/翻转，2/2 全被选中；Hard 6 任务仅 2 个混合/翻转，2/2 全被选中；Very Hard 5 任务仅 4 次翻转，4/4 全被选中。**全 50 任务（32% 任务被选）中 75%（12/16）的先验噪声翻转被集中打包进了这个“未 cherry-pick 的 16 任务面板”**！这直接解释了为何 $\pi_{0.5}$（筛选基准模型）在该面板上测出 $\rho=61.5\%$、$\Delta_{\text{clone}}=+37.5\text{ pp}$（$p=4.88\times 10^{-4}$），而未作为排序依据的 $\pi_0$ 在同一面板上 $\Delta_{\text{clone}}=+15.6\text{ pp}$（$p=0.0625$，**单模型未达显著**）。

#### 致命攻击点 3：全稿未完赛强行拼装（LIBERO 缺失与残留脚本占位符）、`T=100` 参数造假式笔误、以及 Finding 2/Remedy 1 统计虚弱
1. **LIBERO-10 实验完全缺失且正文残留内部脚本名占位符**：
   - `experiments/ca01_bon_mirage/results/` 下**没有任何 LIBERO JSON**（`verified_ca01_stats.json` 中 `"libero": {"present": false}`）。
   - 但 `main.tex:L54`（Abstract）、`L75`（Intro）、`L216, L227`（Protocol）、`L283–288`（Section 4.2）及 `tables_generated.tex:L53, L92–97` 均按已有 LIBERO 与 `PureZ0` 实验的口吻撰写；**`main.pdf` 第 6 页（`main.tex:L288`）更是直接印出了未删的内部占位符**：`[Cross-benchmark completion note: Final LIBERO-10 n=20 ... auto-populated directly into Tables 2 and 4 and Figure 3b via verify_ca01_numbers.py upon completion of the ongoing strict-float32 run.]`；Table 2 打印 `Pending final LIBERO-10 run completion`，Table 4 整列 `PureZ0 (1×)` 全为 `--`。这属于**直接 Desk-Reject / 必然拒稿级别缺陷**。
2. **源码与正文超参矛盾（$T=100$ vs `max_steps=200`）**：
   - `main.tex:L211–212` 写明 MetaWorld-MT50 的 $\pi_{0.5}$ 与 $\pi_0$ 均为 `$T=100$`。
   - 但 `run_l40s_p99_ca01.sh:L31`、`run_p99_ca01_bon_mirage_pilot.py:L977` 以及原始 JSON `config.max_steps` 均实际运行在 **`max_steps=200`**。复算原始 JSON 发现 **5/96 条 `Vanilla` 成功局发生在第 100 步之后**（含 $\pi_{0.5}$ $t^*=0$ 的 `drawer-open-v3` 101 步、`plate-slide-side-v3` 115 步、`pick-place-v3` 149 步，以及 $\pi_0$ 的 102、105 步），这也是为何 P90（$T=100$）中选中的 4 个 Easy 任务 $\pi_{0.5}$ 基线只有 `50.0%`，到了 P99（$T=200$）却变为 `100.0%` 的部分原因。
3. **核心结论统计虚弱与伪精确叙事**：
   - **Finding 2（“$t^*=20$ 处 $\rho_{\text{mirage}}$ 从 68.4% 骤降至 0.0% 证实尖锐相变”）**：实为两个小样本反向噪声相互抵消！在 $t^*=20$（每模型仅 $n=16$），$\pi_{0.5}$ 是 `Naive=68.8%` vs `CRN=75.0%`（`0W/1L`, $p=1.000$, $\rho=-50.0\%$），$\pi_0$ 是 `Naive=81.3%` vs `CRN=75.0%`（`1W/0L`, $p=1.000$, $\rho=+50.0\%$, $\gamma_{\text{clone}}=100.0\%$）。一正一负恰巧平均成 `0.0%`（汇总 `1W/1L`, $p=1.000$），且汇总 `Clone` 仍有 `+9.4 pp`（`71.9%` vs `62.5%`, $\gamma=75.0\%$），$\pi_0$ 在 $t^*=20$ 仍落在论文自己定义的 Continuation-Variance-Limited 区（$\rho \ge 40\%, \gamma \ge 50\%$）。据此宣称“empirically proves Proposition 2.5”完全站不住脚。
   - **Remedy 1（`Det-1` 提升 `+9.4 pp`）在所有切片上均不显著**：复算 $\pi_{0.5}$ $t^*=0$（$n=32$）`Det-1` vs `Vanilla` 为 `5W/2L`, $p=0.453$；$\pi_0$ $t^*=0$ 为 `2W/1L`, $p=1.000$；汇总 $n=64$ 为 `7W/3L`, $p=0.344$（95% CI `[-3.12, +17.19] pp` 跨越零点）；且在 `ca01_0gpu_protocol_audit.json:L252–253` 记录的 $\pi_0$ MT50 全 50 任务先验测试上，零噪声 $z\equiv 0$ 反而从 `66.0%` **掉至 `62.0%`（`-4.0 pp`）**。
   - **单架构 $\pi_0$ 未过 0.05**：$\pi_0$ $t^*=0$（$n=32$）的 `Clone vs Van` 与 `Naive vs CRN` 均为 `5W/0L`, **$p=0.0625$**；汇总 `n=64` 把同一套 32 个 MetaWorld 初始状态跨两模型拼起来当 64 个独立样本（未做 task/initial-state 聚类校正）。

---

### 关于“Oracle/仿真器回滚选样是否构成特权信息”的专项判断
- **对于诊断基线（`Naive`, `CRN-Locked`, `Det-Cont`）**：它们本质上是测试时选择的**Oracle 上界估计量**，用确定性前缀重放（MetaWorld 查 `obs` 差异 `0.0`；LIBERO `run_p103_ca01_bon_mirage_libero.py:L277` 仅断言 `robot0_eef_pos <= 1e-12` 未全量断言 `qpos/qvel`）做反事实对比，本身不声称可部署，也不存在“把 Oracle 伪装成实用算法”的违规；真正部署对比的 `L2-Medoid` 和 `Det-1` 未使用未来信息。
- **但 `CRN-Locked` 本身仍残余“事后实现特权信息（Jensen 间隙）”**：`CRN-Locked`（$\mathbb{E}_{\xi^*}[\max_i Y(s, a^{(i)}, \xi^*)]$）仍然偷看了**单一未来噪声实现 $\xi^*$ 下的二值成败**，而不是因果校验器上限 $V^*(N) = \mathbb{E}[\max_i \mathbb{E}_{\xi}[Y(s, a^{(i)}, \xi)]]$。如 `main.tex:L328` 自陈但未解决的：当不同步 $t^*$ 动作 $a^{(i)}$ 经过非线性接触后使状态分叉，同一 RNG 种子序列 $\xi^*$ 会与不同状态发生混沌解相关。实证证据就在本文表 3 **`Very Hard` 层（$n=16$）**：当彻底关掉下游策略噪声（`Det-Cont`）时，**8 个候选动作的 `Det-Oracle` (`25.00%`) 与单样本 `Det-1` (`25.00%`) 完全打平（`0W/0L`, $\Delta_{\text{det}}=0.00\text{ pp}$）**；但同一组状态在 `CRN-Locked`（有下游噪声 $\xi^*$）下却给出了 `+31.25 pp`（`31.25%` vs `Vanilla 0.0%`）。说明若不跑 $M$ 次内层蒙特卡洛续演估计 $q(s,a^{(i)})$，**$\Delta_{\text{CRN}}$ 本身仍混合着部分单次实现运气与非线性混沌敏化，并非纯净的 $\Delta_{\text{causal}}^*$**。

---

### 与 `ideas/idea06_flow_tts` 同投 ICML 2027 是否相互拆台？
**结论：高度撞车且在两个关键科学结论上正面互掐（严重相互拆台风险）。**
1. **双盲与重叠风险**：两篇同投 ICML 2027 均以 $\pi_{0.5}$ (3.3B) + LIBERO + strict `torch.float32` + NVIDIA L40S 48GB + 成对 CRN + 精确 McNemar + 无偏 `Pass@k` 为实验语言与基础设施模板，且均测 `L2-Medoid` (`medoid_bon` vs `L2-Medoid`) 与 $z=\mathbf{0}$ 确定性 ODE，极易被同领域审稿人/AC 识别为同一课题组拆分或重叠投稿。
2. **正面科学矛盾 1——`L2-Medoid` 在 $\pi_{0.5}$ 上到底行不行？**
   - **`CA-01`（`main.tex:L54, L298`）**：宣称无校验器几何共识因多模态模式平均（mode averaging）而系统性失败，核心证据是 **`L2-Medoid` 在 $\pi_{0.5}$ 上掉 `-6.2 pp`**。
   - **`idea06`（`main.tex:L303`, Table 3）**：在 $\pi_{0.5}$ LIBERO（$n=120$）上评估 8 种 TTS 方法，**`medoid_bon` 高居第一（`98.33%` vs `vanilla 94.17%`, `+4.16 pp`）**，全双基座汇总也显著优于 `vanilla`（`83.21%` vs `77.50%`, `33W/17L`, $p=0.0328$）；`idea06` 只是说它不如 1 步 `euler_1step` 性价比高。两篇同用 $\pi_{0.5}$ 对 `L2-Medoid` 给出完全相反的物理定论。
3. **正面科学矛盾 2——$z=\mathbf{0}$ 原点推理（`Det-Cont` / `PureZ0`）是解药还是 OOD 陷阱？**
   - **`idea06`（Proposition 1, `L143–160`）**：证明在 $D=1{,}600$ 高维高斯球壳下，设初始噪声 $z=\mathbf{0}$（$r=0$）落入概率 $<10^{-194}$ 的**原点 OOD 空洞**，产生显著偏差 $\mathbf{e}_0$（必须靠 `K2_zero` 二步收缩或 `K1_mean8` 在球壳平均解决）；且 `idea06` 证明 $K=10$ 步采样本身就是往动作里重注遥操作抖动噪声 $\sigma^2$ 的罪魁祸首（改用 $K=1/2$ 即可直接消除政策侧连续噪声并追平 80-pass `mean_bon`）。
   - **`CA-01`（`L300–301`）**：把在完整 $K=5/10$ 步下强制下游 $z_{>t^*}\equiv \mathbf{0}$（`Det-Cont`，并在 LIBERO 设为 `PureZ0`）作为 **Operational Remedy 1** 推销（甚至未提 `r=0` 原点 OOD 陷阱），也完全未检验一旦采用 `idea06` 的 $K=1$ 确定性/低方差步数，原本的“政策侧续演噪声 $\xi_{\text{policy}}$”本就会消失、残余噪声究竟有多大。此外，`CA-01` 在 MetaWorld 依靠 $z_{t^*}\sim\mathcal{N}(0,I)$ 驱动 `+21.9 pp` 的 `Det-Oracle` 动作多样性，而 `idea06` 断言操作轨迹局部单峰、$z$ 采样只是加抖动噪声。

---

### 其余次要问题清单
- **四舍五入口径文本与自动表格不一致**：`tables_generated.tex:L75, L94, L96` 用 `ROUND_HALF_UP` 输出 `Very Hard Δ_CRN = +31.3`、`Medoid Δ = -6.3`，但 `main.tex:L54, L270, L298` 与表 3/表 4 caption 手写为 `+31.2 pp` 与 `-6.2 pp`；`fig2(c)` 柱顶 `Vanilla t*=20` 标 `62`（`62.5` 偶舍入），`fig3(a)` 标 `69`（`68.75`）。
- **Appendix B 显存与时间数字不符**：`main.tex:L411` 写 $\pi_0$ `peak 14.8 GiB VRAM`，但 `p99_ca01_bon_mirage_pi0.json` 原始值为 `peak_vram_mib: 15628.2`（即 **15.26 GiB**）；$\pi_{0.5}$ 原始 `peak_vram_mib: 16112.9`（即 **15.74 GiB**，非 `16.1 GiB`）。
- **工程代号残留**：正文中出现 `L40S`（第 12 页 L620）、`Sub.#51955`（第 3 页表 1）、`verify_ca01_numbers.py`（第 6 页）。
- **图表轻微重叠**：`fig2_closed_loop_passk.pdf` 子图 (a) 的右下角图例框遮盖了 `CRN-Locked` 曲线与红色阴影带；`fig3_tier_and_phase.pdf` 子图 (b) 中 `π_0 MT50 t*=0` 标注引导线直接穿过 `Med` 菱形标记。

---

### 数字核对表（核心指标全量复算 vs 原始 JSON）

| 论文/表格数字 | 位置 | JSON 来源键 | 复算值 | 一致? |
|---|---|---|---|---|
| $\pi_{0.5}$ $t^*=0$ Van/Nai/Cln/CRN/Det (`43.8/84.4/81.3/59.4/75.0`) | Table 2 (`tables_generated.tex:L43`) | `p99_ca01_bon_mirage_pi05.json`: `records_by_fork["0"]` ($n=32$) | `43.75 / 84.38 / 81.25 / 59.38 / 75.00` | 一致 |
| $\pi_{0.5}$ $t^*=0$ $\rho_{\text{mir}} = 61.5\%$, $\gamma_{\text{cl}} = 92.3\%$, CvsV `12/0 (0.0005)`, NvsR `10/2 (0.039)` | Table 2 (`L43`) & `main.tex:L248` | 同上 | `61.54%`, `92.31%`, `12/0 (p=0.000488)`, `10/2 (p=0.03857)` | 一致 |
| $\pi_0$ $t^*=0$ Van/Nai/Cln/CRN/Det (`53.1/71.9/68.8/56.3/62.5`), $\rho=83.3\%$, CvsV `5/0 (0.062)` | Table 2 (`L44`) & `main.tex:L248` | `p99_ca01_bon_mirage_pi0.json`: `records_by_fork["0"]` ($n=32$) | `53.12 / 71.88 / 68.75 / 56.25 / 62.50`, `83.33%`, `5/0 (p=0.0625)` | 一致（均不显著） |
| Pooled $t^*=0$ (`48.4/78.1/75.0/57.8/68.8`), $\Delta_{\text{cl}}=+26.6$, $\rho=68.4\%$, CvsV `17/0 (1.53e-5)`, NvsR `15/2 (0.0023)`, NvsC `0.688` | Abstract (`L54`), Table 2 (`L46`) | `pi05+pi0 records_by_fork["0"]` ($n=64$) | `48.44/78.12/75.00/57.81/68.75`, `+26.56`, `68.42%`, `17/0 (1.526e-5)`, `15/2 (0.00235)`, `4/2 (0.6875)` | 一致 |
| Pooled $t^*=20$ (`62.5/75.0/71.9/75.0/68.8`), $\rho=0.0\%$ | Table 2 (`L51`) & `main.tex:L260` | `pi05+pi0 records_by_fork["4"]` ($n=32$) | `62.50/75.00/71.88/75.00/68.75`, `0.00%`（由 $\pi_{0.5}$ `-50%` 与 $\pi_0$ `+50%` 抵消） | 数值一致，解释过度 |
| Very Hard $\Delta_{\text{CRN}}$ (`+31.2 pp` 正文 vs `+31.3` 表 3) | `main.tex:L270` vs `tables_generated.tex:L75` | `pi05+pi0 f=0` Very Hard ($n=16$) | `+31.25 pp`（四舍五入差异） | 口径轻微不一致 |
| $\pi_{0.5}$ `Medoid-CRN` $\Delta$ (`-6.2 pp` 正文 vs `-6.3` 表 4) | `main.tex:L54,L298` vs `tables_generated.tex:L94,L96` | `p99_ca01_bon_mirage_pi05.json`: `centroid_crn_outcome` vs `vanilla_n1` | `-6.25 pp` (`0W/2L`, $p=0.500$) | 口径轻微不一致 |
| $\pi_{0.5}$ `Det-1` `+9.4 pp` (`43.8% -> 53.1%`, Pass@1 `53.5%`) | `main.tex:L301`, Table 4 (`L94`) | `det_cont_outcomes[0]` & Pass@1 | `+9.375 pp` (`5W/2L`, $p=0.453$, n.s.), Pass@1 `53.52%` | 数值一致，隐去 n.s. |
| LIBERO-10 $n=20$ ($t^*=0$) / $n=10$ ($t^*=40$) & `PureZ0` | Abstract (`L54`), Table 2 (`L53`), Table 4 (`L92-97`) | `results/` 无任何 LIBERO JSON | **缺失（`present: false`）** | **未完成占位** |
| MetaWorld 训练/评测步数上限 `T=100` | `main.tex:L211-212` | `p99_ca01_bon_mirage_*.json`: `config.max_steps` | **`200`**（5 局 `Vanilla` 在 $>100$ 步成功） | **不一致** |
| 峰值显存 $\pi_{0.5}$ `16.1 GiB` / $\pi_0$ `14.8 GiB` | `main.tex:L411` | `preflight.peak_vram_mib`: `16112.9` / `15628.2` | **`15.74 GiB` / `15.26 GiB`** | **不一致** |
| Theorem 2.3 最大点 ($N=8$) $q^* \approx 0.257$, $f_8(q^*) = +65.0\text{ pp}$ | `main.tex:L177, L373` | 解析式 $1-8^{-1/7}, 7\cdot 8^{-8/7}$ | `0.257003`, `+65.0123 pp` | 一致 |
| 8 篇协议审计“5/8 Indep. Cont. Oracle” | `main.tex:L68`, Table 1 | `ca01_0gpu_protocol_audit.json` | 仅 1/8 明确报闭环独立续演 Oracle（#51955 在审稿） | **分类严重失实** |

---

### 排版结论
- **总页数**：12 页（`pdfinfo` 确认）。
- **正文页数**：8 页（正文 Section 1–6 恰好止于第 8 页右栏 `Limitations and Scope`，`Impact Statement` 从第 8 页右栏末尾开始并溢出 7 行到第 9 页左上角；未超 ICML 8 页正文上限）。
- **匿名与残留问题**：作者栏已匿名；但使用了 `icml2026.sty`（页眉/元数据印 `ICML 2026`），正文第 6 页残存内部脚本文件名 `verify_ca01_numbers.py` 与 `"upon completion of the ongoing strict-float32 run"`，Table 2 打印 `"Pending final LIBERO-10 run completion"`，Table 4 的 `PureZ0` 整列为空，Appendix B 残存硬件代号 `NVIDIA L40S 48GB`。
- **交叉引用与图表**：未见 `??` 或 `TODO`，但 `Theorem 2` / `Theorem 4` 图标号与正文 `Theorem 2.3` / `Proposition 2.5` 错位；`fig2(a)` 图例遮挡曲线，`fig3(b)` 标注线穿过数据点。

---

### 撞车文献列表

| arXiv / 编号 | 标题 | 是否已引用 | 撞车程度 |
|---|---|---|---|
| **`arXiv:2610.37196`** | *How Much Can Best-of-N Help a World Action Model? Measuring Selectable Headroom and Realizing It in Closed Loop* (Gao et al., Oct 2026) | **否** | **致命直接撞车**：同为机器人闭环 Best-of-$N$，同用 CRN + 位级可复现分支 + 多续演剥离环境随机性、揭示标准上限高估，且比本文更进一步（17 次重复续演界定因果上限 + 提出有效 fail-gated selector） |
| **ICLR 2027 Sub #51955 Reviewer `3bcr`** | OpenReview Peer Review on *Evaluating Test-Time Scaling in Robot Policies and World Models* | **仅引论文，删去了审稿人归属** | **致命伦理/原创性撞车**：Reviewer `3bcr` 已直接写出 $O_N = \mathbb{E}[1-(1-\bar{p})^N]$ 在独立续演下无视动作差异制造相同 headroom 的核心批判 |
| **`arXiv:2610.31544`** | *Same Luck, Different Choice: Twin-World Credit Assignment for Agentic Reinforcement Learning* (Surio et al., Oct 2026) | **否** | **高**：在多步分叉点使用孪生 CRN 剥离下游随机运气与单步决策因果贡献 |
| **`arXiv:2411.17501`** | *Inference Scaling Flaws: The Limits of LLM Resampling with Imperfect Verifiers* (Ströbl et al., 2024) | **否** | **中高**：系统性论证重采样/BoN 上限被评价器误差/噪声封顶、产生虚假缩放收益 |
| **`arXiv:2503.21878`** | *Is Best-of-N the Best of Them? Coverage, Scaling, and Optimality in Inference-Time Alignment* (Huang et al., ICML 2025) | **否** | **中**：BoN 随 $N$ 增大下的次优性与退化机制 |
| **`arXiv:2510.03199`** | *Best-of-Majority: Minimax-Optimal Strategy for Pass@$k$ Inference Scaling* (Di et al., ICLR 2026) | **否** | **中**：Pass@$k$ 与 BoN 方差/选择次优性的严格理论界 |
| **`arXiv:2506.04210`** | *Does Thinking More Always Help? Mirage of Test-Time Scaling in Reasoning Models* (Ghosal et al., 2025) | **否** | **中（叙事/标题撞车）**：同样揭示“输出方差膨胀制造 Test-Time Scaling Mirage” |
| **`arXiv:2504.20879`** | *The Leaderboard Illusion* (Singh et al., 2025) | **否** | **中**：揭示 Best-of-$N$ 多重抽样选择偏差对评估榜单能力的虚高膨胀 |
| **`arXiv:2508.21188`** | *Mirage or Method? How Model–Task Alignment Induces Divergent RL Conclusions* (Wu et al., ICLR 2026) | **否** | **中**：用 Pass@$k$ 与基线随机覆盖揭示测试时/RL 收益归因假象 |
| **`arXiv:2611.33398`** | *Best-of-N Test-Time Steering Can Lead to Reward Hacking in Vision-Language-Action Models* (Khattar et al., Nov 2026) | **是** | **低–中（可区分正交）**：聚焦不完美 verifier 下的 reward hacking |

---

### 若有 1 台 L40S 48GB + 2–10 小时：决定性补救实验与最小修稿处方
1. **客观建议**：因 **`arXiv:2610.37196`**（2026 年 10 月已公开 CRN + 多续演解耦 Best-of-N 真实可选择比例 + 实用选择器）与 **Reviewer `3bcr`** 撞车过于正面，**若不根本重写定位，不建议按现状硬投**；即使补完实验，也必须先正面引用并对比 `arXiv:2610.37196`（如定位为：将去噪反事实审计系统扩展到无世界模型的纯流 VLA `Pi0/Pi0.5` 与全 $K=5/10$ 流采样噪声 vs `Det-Cont` 的解耦，或聚焦“真多续演 $V^*(N)$ vs 单条 $\xi^*$ `CRN-Locked` 的 Jensen 间隙”）。
2. **若仍决定用 1 台 L40S（2–10h）抢救，最决定性的 1 组实验**：
   - **脚本与设置**：不要再只跑单条 $\xi^*$ 的 `CRN-Locked`，而应在 `run_p99_ca01_bon_mirage_pilot.py` / `run_p103_ca01_bon_mirage_libero.py` 上改用 **随机无偏抽样（去掉按 P90 `flips` 排序！）的 25–50 个 MetaWorld 任务（每任务 1–2 trial, $n=50$）+ 已在跑的 LIBERO-10 ($n=30$)**，并对每个候选 $a^{(i)}$ 增加 **`M=8` 次独立内层续演**以直接实测因果 Bayes 上限 $\hat{V}^*(N) = \mathbb{E}[\max_i \hat{q}_M(s, a^{(i)})]$（而非仅用 1 条 $\xi^*$ 的 `CRN-Locked`），同时加入一个**实际可用的对比基线（如 `idea06` 的 `K2_zero` 或 `arXiv:2610.37196` 式 fail-gated 选择器，并避开与 `idea06` 矛盾的 `L2-Medoid` 泛化断言）**。
   - **预期判据**：① 随机无偏抽样的 50 任务面板上 $\rho_{\text{mirage}}$ 仍 $>40\%$ 且 $p<0.01$；② 实测 $\hat{\Delta}_{\text{causal}}^* < \Delta_{\text{CRN}} < \Delta_{\text{obs}}$ 严格成立，且解释 `Very Hard` 层为何 `Det-Oracle == Det-1`；③ LIBERO-10 与 `PureZ0` 全量完赛落盘并替换全部占位符。
3. **最小修稿处方（若推进修改）**：
   - 删除 `main.tex:L288`、`tables_generated.tex:L53` 等所有占位符；修 `T=100 -> T=200`；修 Appendix B VRAM（`15.7/15.3 GiB`）；统一保留一位小数口径；改图 `fig1(a)`/`fig3(b)` 标题与正文编号匹配，删去“prove four theorems”；诚实披露 16 任务选择方法或重跑无偏全集；降调 Finding 2（承认 $t^*=20$ $n=32$ 无统计效力且 $\pi_0$ 仍在 50%）与 Remedy 1（标注 `Det-1` $p=0.453$ n.s.）；重写 Table 1（不要把 RoboMonkey/DSRL/GPC/AFFECT 硬算进 5/8），并完整引用 `arXiv:2610.37196` 与 LLM BoN/Pass@k 撞车文献，说明与 Reviewer `3bcr` / `2610.37196` 的精确边界（或干脆合并/转投 Workshop）。

---

### 给审计管线的教训（一般化可自动检查规则）
1. **文献/思想溯源红线检查（Origin & Competitor Gate）**：任何从审稿意见（OpenReview Reviewer ID）或内部笔记衍生的课题，**自动禁止**只引在审匿名号而不引用审稿人思路或遗漏近 6 个月内同关键词（如 `"Best-of-N" + "common random numbers" + "headroom"`）的 arXiv 预印本；需强制检索近 12 个月多模态/LLM 同机制文献并写入 `references.bib` 对比矩阵。
2. **表格标签与原型文献核实规则（Protocol Audit Claim Verification）**：在构造对比矩阵（如 Table 1 `Indep. Cont. = Yes`）时，每条 `Yes` 必须附**原文精确章节/表格/公式证据**，禁止把“用了闭环评估”或“用离线动作 MSE 算 Oracle”混同为“闭环独立续演 Oracle Headroom”。
3. **非 cherry-pick 面板反查规则（Sampling Bias Gate）**：凡正文出现 `stratified / non-cherry-picked / pre-registered` 的子集，脚本静态检查**选集脚本的排序 `key=`**——若 `key` 引用了任何下游敏感指标（如 `flips`、先验差值），立即标红拦截为“有偏富集采样”，禁止宣称无偏。
4. **占位符与空列强制编译拦截（Build-Time Placeholder Gate）**：编译 PDF 前正则扫描 `.tex` 与生成的 `.tex` 表格：禁止出现 `Pending`、`ongoing`、`_` 脚本名（`.py`）、方括号编者注 `[...]`、或整列全为 `--` 的列；同时交叉比对正文写死的超参（如 `T=100`、`VRAM`）与结果 JSON `config`/`preflight` 字段。
5. **同批投稿交叉一致性和去重规则（Portfolio Mutual-Conflict Check）**：同一账号/项目组并行投递同一会议的多个稿件，自动抽提共用基准（如 $\pi_{0.5}$ LIBERO）、共用基线方法（如 `L2-Medoid`、`z=0` 确定性推理）的结论方向，拦截两稿在同一模型上得出相反方向结论或重复使用未互引协议的情况。
