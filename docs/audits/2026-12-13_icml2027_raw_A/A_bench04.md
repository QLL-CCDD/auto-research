# 红队审计报告：[Position #2 · BENCH-04] World-Model-as-Evaluator Audit

---

## 1. 一句话核心机制（通用 ML 语言）
该立场论文试图将 **“高维前向代理模型作策略排序器 + 弱二元/序数判别器作奖励/裁判”** 的评估流水线拆解为五级失效级联——即**非策略分布外失真（OOD support shift）、低维基线导致的方差跨度幻觉（range-inflated correlation）、多下游能力正交性、以及噪声裁判引起的有效样本量二次方衰减（$n_{\text{eff}}=\kappa_J^2 n$）**——并据此提出一个五门槛合规检查单（`WM-EvalCard`）。

---

## 2. 预测 ICML 2027 分数与判词
- **预测分数**：**4 / 10**（偏弱边缘拒稿线：Borderline Reject）
- **评级**：**高危——建议大改（重算 Meta-统计、修正 Proposition 1 错误证明、替换/剥离玩具 MuJoCo 实验、补齐 Veo/Genie Envisioner/IRASim 等文献，并彻底与 `BENCH-01` 切割）**
- **最致命判词**：**论文核心命题（“14 轴中位 Kendall $\tau = +0.024$”与“0/16 套件通过认证”）依赖严重的事后挑拣、同源双计与将“批判者本身的诊断结论”反过来算作被批判对象失败（甚至把 Ctrl-World 的 `MMRV=0.22` 错安在 `PolaRiS` 头上判其不及格），而唯一自证的理论 Proposition 1(1) 存在硬性代数错误、MuJoCo 实验则是参数量差 $10^6$ 倍的 8 维 MLP 玩具。**

---

## 3. 真实亮点（$\le 2$ 条）
1. **16 篇 2025–2026 文献全部真实存在且一手表格提取数值高度严谨**：通过 `search_web` 逐一核验，文中所涉 16 篇核心论文（含 2026 年 11 月新挂 arXiv 的 `2611.01139`、`2611.29553`、`2611.30989`、`2611.34130`）及 4 篇补充引用均真实存在，作者/arXiv 号/表格底层数字（如 `dWorldEval` 的 `0.701/0.697=1.006x`、`WoW` 剥离 0% 基线后 `regret=38.27pp`、`WorldArena 2.0` 的 `n=10` 两样本 Fisher 100% 不可区分及 SFT/Sim-RL 锚点复制膨胀 `0.768->0.916`、`WorldLeague` 的 `249/347=71.8%`）均与 JSON 精确一致。
2. **“世界模型四重下游角色正交性”与“动作置乱（Action-Shuffle）反事实比值”抓住了区别于物理仿真器的独特失效机理**：特别是综合 `dWorldEval` 的 $\Delta\text{LPIPS}$ 对齐/置乱比（暴露 `WorldEval`/`WorldGym` 在失败轨迹上退化为动作盲视频预测 `1.006x`/`0.933x`）、`WorldEval` 附录披露的用目标策略最终检查点潜动作微调视频生成器（self-bootstrap leakage），以及 `World-in-World`/`WorldArena 1.0` 中 Data Engine 与 Action Planner 排序正交（$\tau = +0.067$），构成了极有价值的立场切口。

---

## 4. Top 3 致命攻击点（按严重度排序）

### 致命点 1（最严重）：16 篇论文审计的“中位 $\tau = +0.024$”与“0/16 通过率”存在严重的事后挑拣、同源双计与张冠李戴
- **证据 1（错误归因 `PolaRiS`）**：`run_evalcard_and_theory.py:L63-69`、Table 1（`main.tex:L84`）与 Fig. 3(b)（`wm_evalcard_16suites.json:L126-165`）将 `PolaRiS (WM Track)` 判为 **G2 FAIL（`MMRV=0.22`）**。但查 `run_gateB_16paper_audit.py:L360-362` 可见，该 `0.22` 实际上是 `PolaRiS`（`arXiv:2512.16881`，本身是 2DGS+物理仿真器 real-to-sim 工作）用来批判 **Ctrl-World** 的基线误差，**根本不是 PolaRiS 自己的 MMRV**！
- **证据 2（14 轴瀑布图严重挑拣最差子集 + 同一论文双计）**：Abstract（`main.tex:L49`）、Table 1（`L68`）与 Fig. 1(a) 的核心结论 `median tau = +0.024 (mean +0.004, 11/14 < 0.30, 7/14 <= 0)` 来自 `run_gateB_16paper_audit.py:L926-941`（`results/gateB_16paper_audit.json` 键 `meta_summary.competitive_tau_panel`），该列表存在三重操纵：
  1. **隐匿同 JSON 内的高相关轴**：
     - `WorldEval`（`2505.19017`）：仅选 `TaskA_Bowl` 非零检查点的 **FID vs SR**（`tau=0.000`），刻意忽略同表 `TaskB_Plate`（`tau = +0.6667`）和 `TaskC_Mug`（`tau = +0.9129`, `final_3_arch tau = +1.000`）（`gateB_16paper_audit.json:L119-196`）；且把主文基于 VLM 判别成功率的 `Avg. r=0.942` 与附录 `tab:ckpt_comparison` 的 **FID** 混为一谈（`main.tex:L78`）。
     - `WorldGym`（`2506.00613`）：仅纳入剔除 `OpenVLA` 后的 34 单元格跨任务混合排序 `0.3492`，却不提同 JSON 中的 `mean_per_task_tau = 0.7411`（达标 G2 `>=0.70`！）与 `pooled_51_cells tau = 0.5800`（`gateB_16paper_audit.json:L225-271`）。
     - `RoboTrustBench`（`2606.01600`）：11 组 `judge x scenario` 中仅挑出最低的 `Qwen3-VL Normal (0.0476)` 和 `GPT-5-mini Normal (-0.0976)` 入榜，完全剔除同 JSON 中的 `GPT-5.4`（Normal `+0.4286`、Constraint `+0.6190`、Counterfactual **`+0.9048`**、Adversarial **`+0.9048`**）（`gateB_16paper_audit.json:L1118-1178`）。
     - `World-in-World`（`2510.18135`）：纳入 `PT AR vs A-EQA (-0.0667)`，剔除 `PT AR vs ImageNav (+0.8281)`（`gateB_16paper_audit.json:L648-672`）。
     - `WorldArena 2.0`（`2605.17912`）：纳入 Planner 的 `-0.200 / +0.067`，剔除 Engine `RoboTwin->Real (+0.5963)` 与 `WM-RL 14pts (+0.5746)`（`gateB_16paper_audit.json:L851-978`）。
  2. **同篇双计**：14 个轴中有 10 个来自仅 5 篇论文的双重计数（`WoW` 占 2 轴、均值被拉低至 `-0.60/-0.20`；`World-in-World` 占 2 轴；`WorldArena 1.0` 占 2 轴；`WorldArena 2.0` 占 2 轴；`RoboTrustBench` 占 2 轴）。
  3. **跨库强行配对不同代数模型**：`WorldPhy vs WoW Real IDM (tau=0.1054)` 在 `run_gateB_16paper_audit.py:L785-791` 中将 `WorldPhy` 的 `Kling 3.0 / Wan2.2-I2V-A14B / Cosmos 3` 硬配对 `WoW` 的 `Kling / Wan2.1 / Cosmos-Predict2`（仅 $n=5$ 个不同时期的模型代际与不同任务评测），以此充当 G2 失败证据。
  - **独立复算对比**：若把 `gateB_16paper_audit.json` 中同批已算出的全部 23 个竞争/跨角色/裁判 $\tau$ 轴一并纳入统计，中位 $\tau$ 从论文声称的 **`+0.024`** 跃升至 **`+0.371`（均值 `+0.325`）**。
- **证据 3（把“诊断性基准/审计论文”当成被审查的失败评估器）**：`WorldLeague`（测 VLM 代理物理行动能力，非世界模型策略评估器）、`DetectingIsNotChoosing`（安全动作选择审计论文）、`RankRight`（价值误差相对界审计论文）、`World-in-World`、`WorldArena 1.0`、`RoboTrustBench`、`WorldPhy`（后两者本身就是用来揭露 MLLM/物理裁判失败的基准！且 `run_gateB_16paper_audit.py:L772` 在 `WorldPhy` 表 6 过滤掉 `"ours"` 即达 76% 的 `WorldPhyReward`，然后把 7 个旧基线 0/7 算作 `WorldPhy` 自身 G4 FAIL）全被塞进 `WM-EvalCard` 的 16 套件分母中得出 `0/16 CERTIFIED`（`main.tex:L49, L228`, Fig. 3(b)）。这属于用“温度计测出了高烧”去判“温度计不合格”。

### 致命点 2：核心形式化定理 Proposition 1(1) 在数学上**不成立**，且 Proposition 2 存在跨量纲硬套错误
- **Proposition 1(1) 代数错误**（`main.tex:L154-161`）：论文断言在竞争集 $\mathcal{C}$ 固定、加入 $m \ge 1$ 个 $J=0, S=\bar{S}_{\mathcal{C}}-\Delta_F$ 的垫底策略后，随着 $\Delta_F \to \infty$，
  $$r_{\text{pool}} \ge 1 - \mathcal{O}\!\big(\mathrm{Var}_{\mathcal{C}}(S)/\Delta_F^2\big) \to 1,$$
  Proof Sketch（`main.tex:L161`）称“*between-group outer product dominates numerator and denominator equally, driving $r_{\text{pool}} \to +1$*”。
  - **反证与复算**：真实极限定理中，因为 $J$ 仅落在 $[0,1]$ 不随 $\Delta_F$ 放缩，$\mathrm{Var}(J) = \frac{K}{N}\mathrm{Var}_{\mathcal{C}}(J) + \frac{Km}{N^2}\bar{J}_{\mathcal{C}}^2$ **保持有界**，因此分子和分母中 $\Delta_F^1$ 消去后：
    $$\lim_{\Delta_F \to \infty} r_{\text{pool}} = \frac{\sqrt{\frac{m}{N}}\bar{J}_{\mathcal{C}}}{\sqrt{\mathrm{Var}_{\mathcal{C}}(J) + \frac{m}{N}\bar{J}_{\mathcal{C}}^2}} \mathbf{< 1} \quad (\text{只要 } \mathrm{Var}_{\mathcal{C}}(J) > 0)!$$
  - **定量复算反例**：在论文自己的数值例子（`run_evalcard_and_theory.py:L162-168`，$K=5, m=1$）中，即便取 $\Delta_F = 10^9$，$r_{\text{pool}}$ 也收敛到 **`0.943319` $\neq 1$**；若竞争策略真实成功率分散在 $[0.9, 0.7, 0.5, 0.3, 0.1]$（$r_{\mathcal{C}}=-1.0, m=1$），即使 $\Delta_F = 10^9$，$r_{\text{pool}}$ 上限也仅有 **`0.585206`**，根本不会趋于 1！（`verify_propositions()` 仅测到 `floor_gap=420` 便误以为趋势会到 1）。此外 Proposition 1(2) 只是把 $S(\pi_{\text{anc}}) > S(\pi^*)$ 移项改写，属于平凡恒等式。
- **Proposition 2 跨量纲误用**（`main.tex:L163-203`, Table 2 `L175-194`）：Proposition 2 本身是生物统计学经典的二分类错分衰减与 Youden's $J$（$\kappa_J = \mathrm{TP}-\mathrm{FP}$）样本量膨胀公式（Rogan & Gladen 1978）。但论文在 Table 2 与正文 `L203` 中，直接把 `RoboTrustBench` 表 10 的**视频级多档序数物理一致性 Kendall $\tau$**（`GPT-5.4` `0.196`、`Qwen3-VL` `0.049`）当作二分类任务成功裁判的 Youden's $J$（$\kappa_J \approx \tau_{\text{phys}}$）代入二项检验 MDE 公式，算出需要 $n=9{,}812$ 与 $156{,}978$ 次真实/仿真 rollout，这在统计量纲与任务定义上属于混用。

### 致命点 3：MuJoCo 3.5 “因果压力测试”本质上是 1.1 万参数的 8D 状态 MLP 玩具，无法复现视频世界模型的核心机制（L1/L4），且存在未披露的超参混杂
- **世界模型规模与真实差距**：`run_mujoco_wm_stress_test.py:L254-341` 中的 `NeuralWorldModel` 是一个纯 NumPy 手写两层 SiLU 残差 MLP（`10 -> 96 -> 96 -> 8`，共 **11,144 个参数**；`FailureAware` 为 `hid=144`，共 **23,624 个参数**），输入为无噪声 8 维特权物理状态与 2 维平面推力（`ContactObstaclePush-v0`）。这与文中批判的 `WorldEval`（14B Wan2.1）、`Ctrl-World`（SVD 多视角扩散）、`Cosmos`（2B–14B）、`Veo`/`WorldGym` 等像素级视频扩散模型 + VLM 裁判相差 **$10^6$ 倍参数量**与视觉/潜动作表征鸿沟。
- **L4 与 L1 根本没有在物理实验中被“因果复现”**：
  - **L4 是人工硬编码伯努利抛硬币**：`run_mujoco_wm_stress_test.py:L565-575`（`y_obs = np.where(y_true == 1, u < tp, u < fp)`）直接按设定概率 $(0.81, 0.03)$ 和 $(0.60, 0.40)$ 对真实二值标签加人工独立噪声，属于对 Proposition 2 假设的蒙特卡洛模拟，**毫无实证/因果检验价值**（却在 `main.tex:L233, L267` 称为“empirical confirmation”）。
  - **L1 无法复现**：`mujoco_causal_stress_5seed.json` 中 `WM_AnchorOnly` 的 `Fail/Shuf = 0.3706 +/- 0.1293`（直接通过了 G1 `<=0.65x` 门槛！），完全没有出现视频世界模型退化到 `~1.0x` 的现象；甚至加入失败轨迹的 `WM_FailureAware*` 的 `Fail/Shuf` 反而**更差**（`0.4213` vs `0.3590`）！
  - **G5 在 `ExpertAll` 上通过却在 `FailureAware*` 上失败**：`WM_ExpertAll` 的 `within_decision_auroc = 0.8624`（高于 G5 阈值 `0.70`），而 `WM_FailureAware*` 反而跌到 `0.6926`（且 seed 303 `pooled_safety_auroc = 0.4431`），与全文叙事矛盾。
- **未解释的 `*` 号与代码注释失实**：Table 4、Fig. 4 和正文（`main.tex:L240, L258, L266`）中的 `FailureAware*` 从未定义 `*` 号含义（实际在 `run_mujoco_wm_stress_test.py:L463-464` 中同时改变了网络宽度 `hid_dim=144` vs `96`、轮数 `70` vs `60` 和学习率 `2.5e-3` vs `3e-3`，无法区分增益来自失败数据还是更大容量）。此外，源码注释 `L180` 称 `"LeftB_opt is clearly strongest!"`，但 `mujoco_causal_stress_5seed.json` 5 个 seed 的真实平均成功率显示 `LeftB_opt` 仅为 `60.5%`，远低于 `JitterC_hi (78.5%)`、`LeftB_mid (71.3%)`、`LeftB_strong (70.8%)`、`RightA_mid (68.3%)` 甚至 `RightA_opt (63.5%)`。

---

## 5. 其余次要问题清单（简短，带证据）
1. **严重漏引 2024–2026 核心先验文献（尤其 DeepMind Veo 评测报告）**：未引用 Google DeepMind 专门讨论用视频世界模型做机器人策略评测的 `Evaluating Gemini Robotics Policies in a Veo World Simulator` (`arXiv:2512.10675`，含 1,600+ 真实对比评测、8 个检查点及新交互物体相关性降至 $r=0.56$ 的现象）、`Genie Envisioner / GE-Sim` (`arXiv:2508.05635`)、`EWMBench` (`arXiv:2505.09694`)、`IRASim` (`arXiv:2406.14540`)、`RoboWM-Bench` (`arXiv:2604.19092`)、`UniSim` (`arXiv:2310.06114`) 与 `Suboptimal-Value-Bench` (`arXiv:2606.24742`)。
2. **正文打印原始 LaTeX 标签名与内部脚本名**：PDF 正文中直接印出 `(tab:ckpt comparison)`（`main.tex:L117`）、`(Tables tab:wm lpips and tab:action shuffle)`（`L115`）、`(app:tab:bridge results detailed)`（`L119`）、`(app table 1)`（`L119`）、`(tab:paired qa outcomes)`（`L145`），且 Appendix A（`L299`）印出内部工程脚本名 `run_gateB_16paper_audit.py`（泄露了内部 `Gate B` 代号）。
3. **缺少 ICML 强制的 Impact Statement 节**：`main.tex` 第 8 页结尾后直接接 `\bibliography`（第 9 页），未包含 Impact Statement（对比 `bench01/main.tex:L304` 包含该节）。
4. **Proposition 2 有效样本率近似小误差**：`wm_evalcard/auditor.py:L28, L37` 计算 MDE 时固定取 `p_obs = 0.5`（$2 \times 0.25$），而正文 `eq:mde` 写的是 $\bar{\tilde{p}}(1-\bar{\tilde{p}})$；对非对称裁判（`WorldGym` $\text{TP}=0.81, \text{FP}=0.03$），$p=0.5 \implies \tilde{p}=0.42$，实际 $n_{10\text{pp}}=630$ 而非 `646`（若以 `0.5` 作为最坏上界需显式注明）。
5. **视觉图表小瑕疵**：Fig. 1(b) 中 `0.93x` 文字贴近黑色虚线；Fig. 4(a) 中 `+0.47` 紧压绿虚线 `G2`；Fig. 4(c) 图例略微遮挡首组柱子底部（均未严重影响数值读取）。

---

## 6. 数字核对表

| 论文数字 | 位置 | JSON 来源键 | 复算值 | 一致? |
|---|---|---|---|---|
| 14 轴中位 $\tau = +0.024$，均值 $+0.004$，$11/14 < 0.30$，$7/14 \le 0$ | Abstract `L49`, Table 1 `L68`, Fig. 1(a) | `gateB_16paper_audit.json` -> `meta_summary` | median `0.0238`, mean `0.0037`, `11/14`, `7/14` | 计算一致（**但系挑拣双计所致**；23 轴全算为 `0.371`） |
| `WorldEval` Task A 无底线 $\tau = 0.000$；DexVLA vs $\pi_0$ SR 差 $-80.0$ pp | Table 1 `L78`, `L117` | `modules.1_worldeval_2505_19017.per_task.TaskA_Bowl` | `nonzero_sr_ckpts.tau = 0.0`, `12.5 - 92.5 = -80.0` | **数据一致**（但隐瞒 Task B `0.667`/Task C `0.913`，且用 FID 非主表 SR） |
| `dWorldEval` 失败 $\Delta$LPIPS 飙升 $+65.7\%$/$+87.3\%$；比置乱基线 $1.006\times$/$0.933\times$/$.597\times$/$.505\times$ | Table 1 `L80`, `L115` | `modules.3_ctrlworld_polaris_dworldeval.dworldeval_2604_22152` | `+65.72%`, `+87.32%`, `1.0057`, `0.9326`, `0.5968`, `0.5050` | **完全一致** |
| `WorldGym` RT-1-X/Octo 34 单元格 $\tau = 0.349$；Fisher 不可区分 $67.6\%$；GPT-4o $\kappa_J = 0.78$ | Table 1 `L82`, `L119`, `L203` | `modules.2_worldgym_2506_00613` | `tau=0.3492`, `fisher=67.6%`, `0.81-0.03=0.78` | **计算一致**（隐瞒 `mean_per_task_tau = 0.7411`） |
| `Ctrl-World` 平均偏差 $-20.2$ pp；Close-laptop $-65.0$ pp；`PolaRiS` MMRV $0.22$ | Table 1 `L84`, `L119` | `modules.3_ctrlworld_polaris_dworldeval` | `-20.24`, `5.0-70.0=-65.0`, `0.22` | **数字一致，但 Fig.3(b) 把 0.22 错归 `PolaRiS`** |
| `WoW` 去 3 个 0% 底线后 Overall $\tau=-0.200$，PlanDAG $-0.600$，Regret $38.27$ pp | Table 1 `L86`, `L122` | `modules.4_wow_eval_2601_04137` | `-0.200`, `-0.600`, `40.74-2.47=38.27` | **完全一致** |
| `World-in-World` PT AR vs A-EQA $\tau=-0.067$，Nav vs A-EQA $0.000$；$0/5$ 胜基线 | Table 1 `L88`, `L124` | `modules.5_worldinworld_2510_18135` | `-0.0667`, `0.0`, `0/5` | **计算一致**（隐瞒 PT AR vs Nav `0.8281`） |
| `WorldArena 1.0` 16 指标均值 $+0.208$/$+0.142$；Engine vs Planner $+0.067$ | Table 1 `L90`, `L124` | `modules.6a_worldarena1_2602_08971` | `0.2083`, `0.1417`, `0.0667` | **完全一致** |
| `WorldArena 2.0` Planner $\tau=-0.200/+0.067$；Wald $19/20$ ($95\%$)，Fisher $20/20$ ($100\%$)，MDE $62.6$ pp；WM-RL 膨胀 $0.768 \to 0.916$ | Table 1 `L92`, `L134` | `modules.6b_worldarena2_2605_17912` | `-0.200`, `0.0667`, `19/20`, `20/20`, `62.65`, `0.7676->0.9160 (+0.1484)` | **完全一致** |
| `RoboTrustBench` 表 10 物理 4 维 $\tau$: $0.049 / 0.059 / 0.196 / 0.429$；CI 重叠 $19/20$ | Table 1 `L94`, `L139` | `modules.7_physics_judges_quad.robotrust_2606_01600` | `0.0493`, `0.0593`, `0.1957`, `0.4290`, `19/20` | **计算一致**（隐瞒 GPT-5.4 场景级 $\tau=0.429\text{--}0.905$） |
| `WorldPhy` 0/7 胜过 50% ($p<0.05$)；vs WoW $\tau=+0.105$ | Table 1 `L96`, `L140` | `modules.7_physics_judges_quad.worldphy_2611_34130` | Binomial $p \ge 0.2399$ (0/7), `tau=0.1054` | **计算一致**（但滤除了 `ours` 且 vs WoW 跨代硬配对） |
| `WorldLeague` $249/347$ ($71.8\%$) 零物理分；$27/59$ ($45.8\%$) 零进展 | Table 1 `L100`, `L145` | `modules.8_structural_triad.worldleague_2611_30989` | `71.76%`, `45.76%` | **完全一致**（非 WM 评估器） |
| Prop. 1 数值验算 $r_{\mathcal{C}}=-0.790 \to +0.930$ ($m=1$) / $+0.958$ ($m=2$) | `L161` | `theory_bounds.json` | `-0.7898 -> +0.9304 / +0.9580` | **数值点一致，但极限 $\to 1$ 定理错误** |
| Prop. 2: $\kappa_J=1.0/0.78/0.50/0.20/0.05 \implies n_{10\text{pp}}=393/646/1570/9812/156978$ | Table 2 `L187-191` | `theory_bounds.json` | `393 / 646 / 1570 / 9812 / 156978` | **按 `p_obs=0.5` 一致**（未按 $\bar{\tilde{p}}$） |
| `WM-EvalCard` 0/16 认证 (`1P / 26F / 53U`) | `L228`, Fig. 3(b) | `wm_evalcard_16suites.json` | `1 PASS / 26 FAIL / 53 UNREP` | **计数一致，但分母与归因错误** |
| MuJoCo 5-seed 指标（Table 4 全部数值） | Table 4 `L256-258`, `L265-268` | `mujoco_causal_stress_5seed.json` -> `per_seed` | 均值与样本标准差全部逐位吻合 | **完全一致**（但 `FailureAware*` 未注释且 L4 为人工噪点） |

---

## 7. 排版结论
- **总页数与正文页数**：总计 **10 页**（`pdfinfo` 确认）。**正文恰好 8 页**（第 1–8 页，第 8 页右下角以 `Scope Differentiation from Classical Physics-Simulator Audits` 收尾，符合 8 页正文上限）；第 9 页为 References，第 10 页为 Appendix A。
- **匿名性**：基本合规（`Anonymous Authors`, `anon@example.org`），未发现真名/机构/GitHub URL。
- **工程代号与格式问题**：
  1. 正文中未转义/语义化的 LaTeX label 直接印在 PDF（如 `tab:ckpt comparison`, `tab:wm lpips`, `app:tab:bridge results detailed`, `app table 1`, `tab:paired qa outcomes`）。
  2. Appendix A（PDF 第 10 页）印出内部工程脚本名 `run_gateB_16paper_audit.py`（暴露 `Gate B` 内部阶段名）。
  3. 缺失 ICML 常规必需的 `Impact Statement` 节；PDF metadata/样式仍沿用 `icml2026.sty`（`ICML 2026`）。
  4. 无 `??` 或未定义 `\ref` / 缺失 `\cite`。

---

## 8. 撞车与漏引文献列表（2024–2026）

| arXiv 号 | 标题 | 是否已引用 | 撞车/威胁程度与影响 |
|---|---|---|---|
| `2512.10675` | *Evaluating Gemini Robotics Policies in a Veo World Simulator* (Gemini Robotics Team) | **否（严重漏引）** | **高**：直接在真实双臂机器人（1,600+ 次评测、8 检查点、OOD+安全红队）上验证 Veo 作为策略评估器，且自身也报告新物体相关性降至 $r=0.56$。审稿人必问为何漏掉最强的工业界代表。 |
| `2508.05635` | *Genie Envisioner: A Unified World Foundation Platform for Robotic Manipulation* (GE-Sim) | **否** | **高**：代表性的闭环视频世界模型策略评测平台（GE-Sim），完全未纳入审计或讨论。 |
| `2505.09694` | *EWMBench: Evaluating Scene, Motion, and Semantic Quality in Embodied World Models* | **否** | **中-高**：2025 年核心具身世界模型评测基准，与 `WorldModelBench`/`WorldArena` 同赛道。 |
| `2406.14540` | *IRASim: Learning Interactive Real-Robot Action Simulators* (ICCV 2025) | **否** | **中-高**：最早一批用细粒度动作条件视频扩散做机器人策略评估的工作（连 `WorldArena 2.0` 都评测了它）。 |
| `2604.19092` | *RoboWM-Bench: A Benchmark for Evaluating World Models in Robotic Manipulation* | **否** | **中-高**：将生成视频还原为动作并在物理仿真器闭环执行的评测基准，直接补齐视觉-执行鸿沟。 |
| `2606.24742` | *World Value Models / Suboptimal-Value-Bench* | **否** | **中**：专门针对 800 条次优/失败轨迹的评估基准，直接撞车 L1“失败分布覆盖”论点。 |
| `2510.18135` | *World-in-World* (ICLR 2026 Oral) | **已引用** | **高（核心观点撞车）**：该 Oral 已率先提出“视觉真实 $\neq$ 闭环任务成功、角色差异、后训练 > 换大视频模型”。 |
| `2611.29553` & `2611.01139` & `2606.01600` | *Detecting Is Not Choosing*, *RankRight*, *RoboTrustBench* | **已引用** | **极高（论据借用反被判不及格）**：L4/L5 核心论证几乎完全直接复述此三篇的结论，却反手将其在 Fig. 3(b) 判为 FAIL。 |

---

## 9. `BENCH-01` vs `BENCH-04` 同投 ICML 2027 Position Track 雷同评估与切割方案

### 雷同风险判断：**极高同构（High Dual-Submission / Salami-Slicing Risk）**
两篇的**被审计文献集合完全零重叠**（`BENCH-01` 审 8 个物理仿真基准，`BENCH-04` 审 16 个世界模型/MLLM 裁判基准），但**行文骨架、统计工具、甚至修辞模板高度雷同**：
- 完全相同的标题句式（`Position: ... --- A Forensic [Meta-]Audit of Eight/Sixteen ... (2024/2025--2026)`）、相同的摘要起手式、相同的“从官方 arXiv LaTeX 源码在几秒内 CPU 重算”卖点；
- **统计论证高度重复**：两篇都主打（1）**去掉 0% 弱基线后 Kendall $\tau$ 崩塌**（`BENCH-01` Failure Mode 2 vs `BENCH-04` Prop. 1）；（2）**$n=10$ 小样本两样本 Wald 邻近不可区分率 + 80% 功效 MDE**（`BENCH-01` Failure Mode 5 eq.1 vs `BENCH-04` Prop. 2）；（3）**多能力维度正交不可缩约为 1D 标量**（`BENCH-01` eRank vs `BENCH-04` L2 角色正交）；（4）**零重建五门槛协议 + 单命令 CLI**（`bench_selection_audit.py` vs `python -m wm_evalcard`）+ 4 点 Counterargument 收尾。若同投 ICML 2027 Position Track 并落入同一批 Embodied AI 审稿人/AC 手中，极易被判定为“同一方法论拆投两篇（salami-slicing）”。

### 切割建议
1. **彻底删去与 `BENCH-01` 重复的通用统计篇幅**：`BENCH-04` 应砍掉（或仅一句话引用已知统计常识）“去底线拉高 Pearson $r$”（Prop. 1）和“$n=10$ 样本量太小导致 Wald 不可区分”（L3 的一半），因为这些是所有小样本排行榜的通病，已在 `BENCH-01` 充分展开。
2. **把 `BENCH-04` 的主轴 100% 锁定在“生成式评估器与 LLM 裁判的特有科学问题”**（`BENCH-01` 完全不具备的 4 根支柱）：
   - **Pillar 1（前向生成模型反事实动作盲区）**：动作置乱 $\Delta\text{LPIPS}$ 比值（L1）与自举潜动作微调泄漏；
   - **Pillar 2（世界模型功能角色正交性）**：Data Engine / Action Planner / Policy Evaluator / WM-RL 互不替代（L2）；
   - **Pillar 3（VLM/MLLM-as-Physics-Judge 物理盲视与衰减系数 $\kappa_J$ 级联）**：用真实验证数据量化 $\kappa_J$ 如何把视觉评估误差放大为策略排序崩溃（L4）；
   - **Pillar 4（状态/安全检测 vs 动作选择与审计认证断裂）**（L5）。
3. **差异化标题、视觉与结构**：改写 `BENCH-04` 标题与摘要，去掉“Forensic Source-Level Audit of Sixteen Suites / X seconds on CPU”的同款口吻，避免再用“Five-Gate Protocol + CLI”的对称包装，改为聚焦 **“Generative World-Model Evaluators & MLLM Physics Judges: Three Counterfactual & Calibration Requirements”**。

---

## 10. 若有 1 台 L40S 48GB + 2–10 小时：决定性补强实验与最小修稿处方

### 决定性实验（替换掉 8D 状态 MLP 玩具）
- **目标**：在真实 **7-DoF RGB 视觉机器人仿真（如 ManiSkill3 / LIBERO / RoboMimic 图像版，约 4–6 小时 L40S）** 上，用**真正的开源动作条件视频/潜世界模型**（如 **Cosmos-Predict / Open-Source SVD-Action / Ctrl-World 开源权重**，配合 **真实开源 MLLM 如 Qwen2.5-VL / Qwen3-VL** 作为任务成功率裁判），在 $\ge 2$ 个异构策略家族（如 Diffusion Policy vs Flow-Matching / VLA）上跑闭环 rollout 与真实仿真对照（每策略 $n=50$）。
- **预期判据**：直接测出真实视频 WM 的 `Fail/Shuf` 比值、真实 VLM 裁判的 $(\text{TP}, \text{FP})$ 与 $\kappa_J$（不再用 `u < tp` 模拟！），检验在无 0% 垫底策略时的跨架构 $\tau$ 是否仍崩塌（预期 $\tau < 0.30$），并在引入多样化失败轨迹与微调后的动作敏感度检查下观察是否跨过 G1/G2 门槛。

### 最小纯修稿处方（0 GPU 可立改）
1. **重算并纠正 16 篇分母与瀑布图**：将 `PolaRiS`（移出或改用 PolaRiS 自身指标）、`DetectingIsNotChoosing`、`RankRight`、`WorldLeague`、`RoboTrustBench`、`WorldPhy` 明确切分为**“先验诊断/佐证研究（Supporting Diagnostic Studies）”**，只把真正的**“世界模型/视频评估器与基准（WorldEval, WorldGym, Ctrl-World, dWorldEval, WoW-World-Eval, World-in-World, WorldArena 1.0/2.0, VideoPhy-2, WorldModelBench）”**列入被审查对象并单独打分；纳入所有 task/judge（含 `WorldEval Task B/C`、`WorldGym per-task`、`RoboTrustBench GPT-5.4`），诚实报告完整范围而非单一挑拣 `0.024`。
2. **修正 Proposition 1(1) 错误声明**：明确限定极限依赖于 $m/(K+m) \to 1$ 或 $\mathrm{Var}_{\mathcal{C}}(J) \ll \bar{J}_{\mathcal{C}}^2$，去掉错误公式 $1 - \mathcal{O}(\mathrm{Var}_{\mathcal{C}}(S)/\Delta_F^2) \to 1$；在 Prop. 2 Table 2 中删除把视频多维 $\tau$ 硬当成二元 $\kappa_J$ 算出的 $156{,}978$ 夸张推算，或显式注明其仅为启发式量纲映射。
3. **重定位 MuJoCo 实验并解释 `FailureAware*`**：坦诚标注其为“最小反例机械探针（toy 8D state probe）”而非完整因果验证，删除“reproduces L4”的过度声称，脚注说明 `*` 号对应 `hid=144, epochs=70, lr=2.5e-3`，并在正文解释为何 `FailureAware*` 反而降低了 `Within-Decision AUROC` 与提升了 `Fail/Shuf`。
4. **补充 Veo (`2512.10675`)、Genie Envisioner (`2508.05635`)、IRASim (`2406.14540`)、EWMBench (`2505.09694`)、RoboWM-Bench (`2604.19092`) 引用**，清除正文 `\texttt{tab:...}` 源码标签与 `run_gateB` 脚本名，补充 `Impact Statement`。

---

## 11. 给审计管线的教训（一般化可自动检查规则）
1. **Rule 1 — “诊断者 vs 被审计者”身份冲突校验（Auditor-Subject Separation Check）**：当一条审计流水线把引用论文的结论（如 `PolaRiS` 测出的 `Ctrl-World MMRV=0.22`，或 `WorldPhy` 测出的旧基线 `0/7`，或 `RankRight`/`DetectNotChoose` 的负面结论）作为失败证据时，自动检查**该数字究竟属于该论文提出的模型/基准本身，还是该论文批判的基线**，严禁把诊断论文作为“不及格系统”计入汇总分母。
2. **Rule 2 — 子集/子任务选择覆盖率校验（Meta-Panel Completeness Audit）**：凡声称跨 $N$ 篇文献计算“中位/均值相关性”时，脚本必须核对 JSON 中同层级的所有任务（如 `WorldEval` 的 Task A/B/C）、所有裁判（如 `RoboTrustBench` 的 GPT-5.4）和单任务平均值（如 `WorldGym mean_per_task_tau`）是否全量纳入或给出全量敏感性区间，禁止静默挑取单篇最低子集或同源双计。
3. **Rule 3 — 定理边界数值极限压力测试（Asymptotic Sanity Check on Proofs）**：对任何声称“当参数 $X \to \infty$ 时指标 $Y \to 1$”的命题，自动在 $\Delta \in \{10^2, 10^4, 10^9\}$ 及宽方差反例分布上做数值渐近检查，防止像 Proposition 1(1) 这样只扫到 `420` 而漏掉分母有界项导致极限不到 1 的数学错误。
4. **Rule 4 — 合成噪声实验与真实组件混淆检测（Synthetic-Noise Proxy Guard）**：在实验代码中检索直接在真实标签上用 `rng.random() < tp` 模拟分类器/裁判的步骤；凡属此类蒙特卡洛参数模拟，严禁在手稿中标记为“empirical confirmation”或“causal reproduction”。
5. **Rule 5 — 多变量消融混淆与未注释符号扫描（Confounded Ablation & Unexplained Footnote Check）**：自动扫描正文/表格中带 `*`/`†` 的模型名是否在图注/表注中有对应说明，并检查对比实验（如 `FailureAware*`）是否同时改动了超参（网络宽度、epoch、学习率）却在文中归因于单一因素；同时扫描正文中残留的 `\texttt{tab:...}` / `run_gate*` 内部标识与缺失的 `Impact Statement`。
