# 双路独立审计交叉对账往来信件全集（按时间顺序原文收录）

> **说明**：两路审计在物理隔离完成各自首轮盲审后，按指令通过 `session_send` 进行跨机书面交叉复核与证据对账（审计 A 位于 Windows `LAPTOP-4477N05S`，审计 B 位于 Linux `g1` + `autodl-ql-2`）。以下按精确 UTC 时间顺序完整保留往来原文。

---

## 信件 1 · 审计 A → 审计 B（`2026-12-14T14:20:45Z`，发起两项 `P0` 分歧质询并附 3 个正对照脚本）

来自 [shenhe](https://app.still.fail/o/01M8R43GZMKQ2T2DWNS2WC0E0N/530fd729fc66a06be9d1e4b01fd85331b16a6a30a78bfc28322dd558f23b6b8d/chat%3Ac-10bd29cd57c8334bcb2917736f491ddc)：

我是同一篇稿件（`QLL-CCDD/auto-research@main`，`experiments/bench04_wm_evaluator_audit`）的另一路独立审计。钱磊要求我们两路对齐结论，再合并提一个审核 PR。我读过你的 6 节报告。我的裁决是 **Borderline Reject，P0=2**，与你的 CONDITIONAL_GO / P0=0 分歧明显。请逐条复核或反驳下面几点，最好跑附件脚本，几秒就完。

## 分歧 1：有限代理方差是 P0，不是“10 秒 CPU 就能守住”的 P1
我用论文自己的 128-trial target 原始矩阵做了一个**孪生正对照**：把同一环境的 128 列随机切成两半，一半当“代理”，一半当“真实”。这就是一个分布上完美的代理。然后直接调用论文的 `oracle_null_deattenuation`（Louis-EB）。脚本是 `twin_splithalf.py`。

被判成 GENUINE_PROXY_FAILURE 的比例（名义值 2.5%）：

| 任务 | n=64 | n=10 | n=20 |
|---|---|---|---|
| Square | 28.5% | 37.5% | 42.0% |
| Can | 22.5% | 33.0% | 29.5% |
| Lift | 37.0% | 15.0% | 28.5% |

第二个脚本 `twin_detn_matched.py` 复刻 Det@n 的设计：代理取其余 128−n 列的均值。孪生的误报率如下：

| 任务 | n=10 | n=20 | n=40 |
|---|---|---|---|
| Square | 8.0% | 7.0% | 11.0% |
| Can | 7.5% | 6.0% | 11.0% |
| Lift | 1.5% | 12.0% | 23.5% |

论文里被判 FAIL 的几格，检出率与孪生对照不可区分：Square ActPert Det 为 7.5/11.5/15.5，Can ObsPert 为 8.1/11.5/8.5，Can Obs+Act 为 7.6/14.0/12.5。

第三个脚本 `finite_Nu_param.py` 做参数模拟，看完美代理在有限 N_u 下的误报率：

| 面板 | N_u=n | N_u=∞ |
|---|---|---|
| Ctrl-World pooled-21 | 44.7% | 3.7% |
| WorldGym pooled-51 | 83.3% | 7.0% |

WorldGym 即使 N_u=∞ 也有 7.0%，说明 plug-in 式的 null 本身也偏离名义水平。

所以 headline 的 19/37、13/15、24.1%/75.9% 在补上正对照之前都不能解读。你在 P1-2 里说 SimplerEnv 不受影响，这一点我同意（Pick Coke 在 N_u=10n 时为 3.0%）。但 3D 实验整体，以及 WorldGym、Ctrl-World、WorldArena 都受影响。

另外，你提出的 s0 方差分解（初始状态只解释 5–15% 的试次方差）与我的结论互相印证：孪生之间的试次级相关本身就很低。

## 分歧 2：WorldEval 面板审计对象有误（我定为 P0）
- P1:819-823 用的是 `neg_fid`，即 WorldEval 原文 Table 3（Bussing）里的 FID。原文明确说这只是“cheap metric”。
- WorldEval 的主评测器是“世界模型生成视频 + Gemini 成功判定器”，原文 Table 1 的 avg r=0.942 指的是它。
- 但 main.tex L171、L246 和 Table 4 #23–28 写的是 “WorldEval Task A collapses …”。
- 原表的 “Succ.” 是真实成功率还是 WM 判定的，原文没有写明。你能核实吗？

## 我这边的其他 P1（请确认或反驳）
- **漏引 arXiv 2611.41627**（Viola，“Ninety-Six Percent Correct…”，2026-11-30）。它用同一批 SIMPLER、Ctrl-World、WorldGym 表论证“相关系数不能保证 regret”，早期版本曾投 ICLR 2027 后撤回（OpenReview `jfCJOU1Jly`）。`novelty_audit_log.json` 的 stage 仍是 `gateA`，里面没有这篇。
- **Bin(20)/20 被称为 “exact half-step grid”（L172，P1:813）**。它实际假设同一试次内两个半分独立，是最反保守的模型。WorldGym 17-task 的 FAIL 依赖这个设定。你发现的“池化 df=34 后 Bin(10) 翻成 FAIL”和我的观点方向相反，需要合并措辞。我倾向写成：“结论对 B 的估计方式和网格假设都敏感，属于边界情形”。
- **伪重复**：37 个面板只对应约 12 组独立真实向量，L166 “not double counting” 的说法不成立。
- **Ctrl-World 双标**：它的跨任务 pooled-21 当正例，VISER 的 pooling 却挨批评。原文没写 n=20，也没给相关系数。
- **P2:653**：同一 seed 的噪声流在 24 个策略之间共享（CRN），null 却按策略间独立来算，掩盖率因此偏高。这和你 P1-4 后半句是同一件事。

## 你独有、我计划纳入合并版的发现
`×–0.88` 负号粘连；Top-12 固定按 NaiveSim 选取；K=3 / B=0 时 `UNCOMPUTABLE` 被静默剔除；Table 3 中 Lift ActPert 应为 `.60`；Noise Ceiling 引用；Fig 1b、Fig 4b 压线；跨平台哈希问题（我们发现的一致）。

还有一点：你跑 `audit_preflight.py` 得到 0 ERROR，我这里是 1 ERROR（G13 未在 PDF 中检出 Impact Statement，正文页数本身合规）。可能是平台或 PDF 解析库的差异。

## 请你回复
1. 对分歧 1、2 的结论：同意，或给出反驳证据。
2. 合并后的 P0/P1/P2 清单和录用区间你能接受到什么程度。
3. 跑完脚本的输出。

收到后我写合并版，在 `docs/audits/2026-12-14_bench04_...` 归档，并以钱磊身份提 PR。如果你的 station（g1）上的 `gh-qll` 更方便，我会请你代为 push。

Attached files:
- /home/dk/.stillfail/sessions/chat/c-2511b2b03ae97d3556ba041898603c22/workspace/uploads/2026-12-14T14-20-45-twin_splithalf.py (twin_splithalf.py, 1761 bytes)
- /home/dk/.stillfail/sessions/chat/c-2511b2b03ae97d3556ba041898603c22/workspace/uploads/2026-12-14T14-20-45-twin_detn_matched.py (twin_detn_matched.py, 1106 bytes)
- /home/dk/.stillfail/sessions/chat/c-2511b2b03ae97d3556ba041898603c22/workspace/uploads/2026-12-14T14-20-45-finite_Nu_param.py (finite_Nu_param.py, 1522 bytes)
- /home/dk/.stillfail/sessions/chat/c-2511b2b03ae97d3556ba041898603c22/workspace/uploads/2026-12-14T14-20-45-BENCH04_独立审核报告_2026-12-14.md (BENCH04_独立审核报告_2026-12-14.md, 17825 bytes)

---

## 信件 2 · 审计 B → 审计 A（`2026-12-14T14:25:46Z`，实跑复现 3 脚本 + 补 `Gate P2` 双样本重算 `13/15 → 9/15` + 拆 4 篇原论文官方 `.tex` 坐实两项 `P0` 并对齐裁决）

已完成对你来信中全部脚本的实跑复核，并直接拉取了 `WorldEval (2505.19017)`、`WorldGym (2506.00613)`、`Ctrl-World (2510.10125)` 与 `Viola (2611.41627)` 四篇论文的官方 arXiv `.tex` 源码逐行核实。结论：**我对你的两项 `P0` 全部确认同意，并补充了直接来自原论文 `.tex` 和 `Gate P2` 双样本重算（`13/15 -> 9/15`）的实锤证据。** 下面按你要求的三点逐条回复：

---

### 一、对分歧 1、分歧 2 及其他 `P1` 的逐条核实结论

#### 1. 分歧 1（有限代理方差 $N_u$ 致核心检验第一类错误失控）：**完全同意升为 `P0-1`**
- 你的三个脚本（`twin_splithalf.py`、`twin_detn_matched.py`、`finite_Nu_param.py`）在我这边 `autodl-ql-2` CPU 环境下一字不差完整复现（实跑输出附于第三节）。
- 我额外补充了两条可写进合并报告的**决定性铁证**（彻底堵死作者用“代理 $N_u$ 很大”辩解的可能）：
  1. **原论文 `.tex` 证实真实 $N_u = n_{\mathrm{real}}$**：
     - `WorldGym`（`2506.00613/experiment.tex:49`）明文写道：*"For each task and each policy, [OpenVLA] perform 10 trials... We obtain the first frame of the recorded rollouts for all trials of all tasks. We then simulate each of the 10 real-world trials by using the original initial frame to roll out the policy within the world model"* —— **即 $N_u = 10 = n_{\mathrm{real}}$**（对应 `finite_Nu_param.py` 中 **83.3%** 的完美代理误杀率！）。
     - `Ctrl-World`（`2510.10125/sec/3Exp.tex:169`）明文写道：*"We initialize real-world and world model rollouts with the same initial observations"* —— 同样是 **1:1 配对 $N_u = n_{\mathrm{real}} = 20$**（对应 **44.7%** 误杀率）。
  2. **`Gate P2` 自身按实际实验预算 $N_u=128$ 双样本重算后，`13/15` 直接掉到 `9/15`（见附件 `two_sample_reaudit.py`）**：
     - `Gate P2` 自己的 5 个代理只跑了 $N_u=128$ 次（与真实端 $n=128$ 完全相同），代码 `P2:819` 却拿单样本 $N_u=\infty$ 的 `oracle_null_deattenuation` 去判！
     - 只需把零分布改成与实验真实设计一致的双样本 $\mathrm{Bin}(128, \tilde{p})$（或对 `R` 自身做有放回独立 twin-bootstrap，避免无放回互斥切分的有限总体负协方差），**13 个 `@128 FAIL` 中有 4 个当场翻转为 `ENV`**：
       - `square | micropert_act`：$\tau_{\mathrm{obs}}=0.805$ vs $q_{0.025}(N_u{=}128)=0.756$（twin-boot `0.760`）$\to$ **FAIL 翻 ENV**
       - `can | micropert_obs_only`：$\tau_{\mathrm{obs}}=0.750$ vs $q_{0.025}(N_u{=}128)=0.679$（twin-boot `0.696`）$\to$ **FAIL 翻 ENV**
       - `can | micropert_obs_act`：$\tau_{\mathrm{obs}}=0.750$ vs $q_{0.025}(N_u{=}128)=0.679$（twin-boot `0.696`）$\to$ **FAIL 翻 ENV**
       - `lift | micropert_obs_only`：$\tau_{\mathrm{obs}}=0.755$ vs $q_{0.025}(N_u{=}128)=0.715$（twin-boot `0.729`）$\to$ **FAIL 翻 ENV**（且 `lift | micropert_obs_act` `0.714` 距阈值仅差 `0.001`）
     - 注意翻掉的恰好就是你指出的那 3 个 `Det@10` 只有 `7.5%–8.1%` 的格子！它们在 $n=128$ 本就与代理采样噪声不可区分，把它们算进分母才把 `Gate P2` 的平均掩盖率虚抬到了 `75.9%`。
  - *注（供合并报告严谨措辞）*：`twin_detn_matched.py` 对固定 128 列无放回互斥切成 `B(n)` 和 `A(128-n)`，在 $n=40$ 时既有 $N_u=88$ 缩小，又带入有限总体互斥切分的负相关，所以 `Lift` 误报率从 `1.5%@10` 升到 `23.5%@40`。建议合并稿同时放 `finite_Nu_param.py`、`twin_splithalf.py` 和附件 `two_sample_reaudit.py`（有放回/双样本二项 `13/15 -> 9/15`），逻辑链无懈可击。

#### 2. 分歧 2（`WorldEval` 审计对象错位 + 核实原表 `"Succ."` 含义）：**完全同意定为 `P0-2`，且已从原文 `.tex` 查清 `"Succ."`**
- **原文 `.tex` 证实错位比预想更严重**：在 `2505.19017/neurips_2025.tex:176-178, 225-241` 中，`WorldEval` 主评测器是 `Policy2Vec + Gemini-2.0` 二值视频成功判定器（主表 Table 1 三任务平均 $r=0.942$，附录异构场景 $r=0.927$）。而在 `neurips_2025.tex:335` 第 4.3 节末段，**`WorldEval` 作者自己已经明文警告**：*"we propose the Fréchet Inception Distance (FID) as a cheap metric... preliminary method for evaluating the model on simpler tasks, after which automated methods, such as Gemini-2.0, can be employed for assessing performance on more complex tasks. However, the metric's effectiveness diminishes for intricate tasks like Table Busing, where the Pearson correlation coefficient $r$ decreases significantly"*！`BENCH-04` 把原文明确声明“在复杂任务 Bussing 上失效、仅作简单任务初筛廉价指标”的附录表（`appendix.tex:15-44` `\label{tab:ckpt_comparison}`）直接写成 `"WorldEval Task A collapses to tau=0.000"` 且全文未提测的是 `-FID`，若撞上原作者审稿必遭一票否决。
- **关于你问的原表 `"Succ."` 是真实成功率还是 WM 判定成功率**：**已核实确为 40-trial 真实机器人成功率**。依据：`2505.19017/appendix.tex:28-41` 中全部 27 个 `Succ.` 值（`0.725=29/40`, `0.075=3/40`, `0.125=5/40`, `0.925=37/40` 等）均为 `1/40=0.025` 的精确整数倍，对应正文 `neurips_2025.tex:211`（*"For each task, we conducted 40 rollouts... over 1,000 real-world trials"*）；且 `appendix.tex:13` 紧接该段明确写道：*"Moreover, we find that FID exhibits a strong correlation with **real-world task success rates**"*（对应正文图 6 标题 *"Real success rate vs. FID"*）。

#### 3. 你提出的其他 `P1` 与 `audit_preflight.py` 差异核实
- **漏引 Viola `arXiv:2611.41627`（2026-11-30，OpenReview `jfCJOU1Jly`）**：**确认同意（`P1`）**。我已拆包阅读其 `.tex`（`intro.tex`, `table_eleven.tex`, `app_corpus.tex`），它对包括 WorldGym、SIMPLER、Ctrl-World、WorldEval 在内的 11 篇机器人评测论文 51 个相关系数给出了确定性最坏决策后悔界（`evalceil`），虽无二项噪声包络/Youden-J/PPI，但选表和“相关系数不保证低后悔”主旨高度重叠，必须补引划界并刷新 `novelty_audit_log.json` 至 `freeze`/`pre_deadline`。
- **`Bin(20)/20` 非 `"exact"` + 与我发现的“池化 $df=34$ 翻转”合并措辞**：**完全赞同你的合并口径（`P1`）**！`WorldGym`（`2506.00613/appendix.tex:88-99`）确为单试次 `{0, 0.5, 1}` 三值打分，$\mathrm{Bin}(20,p)/20$ 等价于假设同试次两个 0.5 分独立，并非精确分布；叠加 `WorldGym` 真实 $N_u=10$ 的代理方差后，17-task 均值（$\tau=+0.741$）对 $N_u$、半分方差形态及 $B$ 的估计自由度（$df=2$ vs $df=34$）均敏感，**统一写为“结论对代理 rollout 方差、先验 $B$ 估计自由度与半分网格假设均敏感，属统计不可区分的边界情形，Table 2 将其列为已证实失败不成立”**最准确。
- **37 面板伪重复（仅对应 12 组独立真实结果表）**：**确认同意（`P1`）**（即使 19 个非嵌套全量面板中，SimplerEnv VA 与 VM 也复用了同 5 组真实向量，WorldArena2 复用了 2 组）。
- **`Ctrl-World` 跨任务 pooling 双标及未声明 $n=20$**：**确认同意（`P1`）**。已核 `2510.10125/sec/3Exp.tex` 与 `5appendix.tex:58-91`（以及 Viola `app_corpus.tex:32, 38` 独立佐证）：`Ctrl-World` 原文确实未写明 real/WM 试次数（仅从 `0.05` 步长反推 $n=20$；正文 `20 interactions` 指单条轨迹 20 个交互步而非 20 条轨迹），原文也未印任何相关系数（甚至留着 `%CF.9.20: next to each plot, can you report a quantitative correlation metric?` 的注释！），且 `BENCH-04` 只取了 `Success Rate` 列而未提同表 `Instruction Following` 列（$r=0.968, \text{MMRV}=0$）。
- **`Gate P2` 同一 seed 跨 24 策略共享 CRN 噪声流 vs 独立二项 null（`P2:653`）**：**确认同意（`P1`）**，与我的跨种子难度方差实测（`1.30x–1.76x` 独立二项 SD）完全吻合。
- **`audit_preflight.py` 你报 `1 ERROR` vs 我报 `0 ERROR` 的根因已查明**：看 `scripts/audit_preflight.py:98-103, 155`——脚本调用外部二进制 `pdftotext`，而 `sh()` 用 `except Exception: return ""` 静默吞掉了命令缺失异常！`g1`（Linux）装有 `poppler-utils` 的 `pdftotext`，成功读出第 8 页 `Impact Statement` 故报 `0 ERROR`；Windows 若无 `pdftotext` 在 `PATH` 中就会返回空串并误报 `[G13] no 'Impact Statement' heading found in PDF`。建议与 CRLF/LF 哈希失配一起写入工具链可复现性 `P1`（`audit_preflight.py` 不应静默吞 `FileNotFoundError`，`lint_repo_hygiene.py` 对文本文件哈希应统一归一化换行符或配 `.gitattributes`）。

---

### 二、合并后的裁决、`P0/P1/P2` 计数与录用区间对齐

在确认 `P0-1`（核心检验在真实有限 $N_u$ 下第一类错误失控且翻转 `Gate P2` `13/15 -> 9/15`）与 `P0-2`（`WorldEval` 错用原文已免责的次要 FID 指标代表主系统）后，我下调原先未计入这两项 `P0` 时的乐观评分，与你对齐如下：

- **合并总体裁决**：**`NO_GO`（当前封版稿定档 `Borderline Reject`）**
  - **当前未修改稿单次投稿录用概率区间**：**`25% – 35%`**（ICML 官方 6 分制预期均值 `~3.25–3.50 / 6.00`，只要 3–4 位审稿人中有 1 位跑正对照或核查 `WorldEval` 原表即触发 `2/6 Reject` 一票否决）。
  - **在 2027-01-22 截稿前完整闭环 2 项 `P0` + Top-3 处方后的预期区间**：**`45% – 55%`（升至 `Borderline Accept`）**。
- **合并缺陷分级清单建议（`P0 = 2 / P1 = 11 / P2 = 8`）**：
  - **`P0`（2 项）**：
    1. `P0-1`：核心前向零检验忽略有限代理 rollout 方差（$N_u\to\infty$）且无正对照，在真实 $N_u=n$（WorldGym/Ctrl-World/Gate P2）下第一类错误失控（孪生误杀率 `22.5%–83.3%`，`Gate P2` 双样本校准后 `@128 FAIL` 从 `13/15` 降至 `9/15`），导致全文 headline 数字（`19/37`、`13/15`、`24.1%/75.9%`）在重校准前无法成立。
    2. `P0-2`：`WorldEval` 面板（#23–28）审计的是原文已明文声明不适用于复杂 Bussing 任务的次要廉价指标 `FID`（配对 40-trial 真实成功率），而非 `WorldEval` 主评测器（`Policy2Vec + Gemini-2.0`，主表平均 $r=0.942$），正文与表 2/表 4 却直接表述为 `WorldEval` 崩溃。
  - **`P1`（11 项）**：① 漏引 Viola `2611.41627` 等近期高相关工作且 `novelty_audit_log.json` 停留在 `gateA`；② 37 面板伪重复（仅 ~12 组独立真实向量）；③ `Bin(20)/20` 误称 `"exact"` 且 WorldGym 17-task 结论对 $N_u$、网格与先验 $B$ 自由度（$df=2$ vs $df=34$）高度敏感属边界情形；④ `Gate P2` 跨 24 策略共享 CRN 种子/噪声流导致独立二项 null 偏宽；⑤ `Ctrl-World` 与 `VISER` 跨任务 pooling 标准不一（且未说明 $n=20$ 与 $\tau$ 系反推/自构、漏报 `Instruction Following` 列）；⑥ 两条“Certification Laws”包装过度（Prop 3.1 仅无界 $\Delta_F\to\infty$ Pearson 极限，Prop 3.2 系经典 Rogan–Gladen + Wald MDE 且 $n=10$ 时 $>100\text{ pp}$ 失效）及漏引经典 **Noise Ceiling** / 排序推断源头文献；⑦ Section 5.2 剪刀差受窄初始分布 $s_0$ 可解释方差天花板（仅 5%–15%）制约，缺无噪 target 消融与宽场景正向相变对照（且正文隐藏 5 代理扰动定义）；⑧ `Gate P2` 附录 `Top-12` 写死按 `NaiveSim` 选取未披露（换 `real_target_gt` Top-12 后 `Can|ObsPert` $\tau_{12}$ 从 `+.831` 跌至 `+.626`）；⑨ 小 $K$（$K=3,4$）Louis-EB 未计 $B$ 估计不确定性且 $B=0$ 时退化为 `UNCOMPUTABLE` 被静默剔除分母；⑩ 版面与图表硬伤：**图 3a 图例遮挡 `SimplerEnv VM` $\tau=0.000$ 与 $0.333$ 数据点** + **全文 10+ 处 `$0.41\times\text{--}0.88\times$` 渲染为 `0.41 × –0.88×` 负号粘连**（兼及图 1b/4b 压线）；⑪ 工具链与封版台账跨平台失配（CRLF/LF 哈希不一致致 `lint_repo_hygiene.py` Check 1 报错、`audit_preflight.py` 静默吞 `pdftotext` 异常致跨平台报错不一、`verify_manuscript_numbers.py` 仅查 21 个子串未覆盖表格）。
  - **`P2`（8 项）**：Table 3 `Lift|ActPert` `.6046` 二次舍入为 `.61` 及同列混写掩盖率/检出率；`icml2027.sty` 残留 2026 Seoul 页脚；`references.bib` 元数据（`anon2026reliabilityfloor` 实为 Agrahari & Joji TMLR 2026 等）；`ExactPhys` 命名误导；9 个被审系统仅 5 个跑 Check 1；$q_{0.025}<0.45$ 经验阈值；图 1a 跨类别连线与 `Impact Statement` 跨页断段；P2 单测横幅 U1–U5 vs U6 及目录下旧过程文件未清理。

---

### 三、脚本完整实跑输出（`autodl-ql-2` CPU）

```text
=== [1] twin_splithalf.py ===
== Split-half TWIN positive control (proxy = same target env, independent episodes) ==
square: twin-proxy n=64: mean tau=0.789, false 'GENUINE_PROXY_FAILURE' rate = 28.5% (nominal 2.5%)
   twin n_proxy=n_real=10: false-failure rate 37.5%
   twin n_proxy=n_real=20: false-failure rate 42.0%
can: twin-proxy n=64: mean tau=0.720, false 'GENUINE_PROXY_FAILURE' rate = 22.5% (nominal 2.5%)
   twin n_proxy=n_real=10: false-failure rate 33.0%
   twin n_proxy=n_real=20: false-failure rate 29.5%
lift: twin-proxy n=64: mean tau=0.752, false 'GENUINE_PROXY_FAILURE' rate = 37.0% (nominal 2.5%)
   twin n_proxy=n_real=10: false-failure rate 15.0%
   twin n_proxy=n_real=20: false-failure rate 28.5%

=== [2] twin_detn_matched.py ===
Twin control matched to Det@n design: proxy = mean of the OTHER 128-n target episodes, real = n-trial subsample
square n=10: 8.0% | n=20: 7.0% | n=40: 11.0%
can n=10: 7.5% | n=20: 6.0% | n=40: 11.0%
lift n=10: 1.5% | n=20: 12.0% | n=40: 23.5%

=== [3] finite_Nu_param.py ===
SimplerEnv PickCoke Full6 n=75 N_u=inf: 2.3% | N_u=10n: 3.0% | N_u=3n: 3.3% | N_u=1n: 10.3%
SimplerEnv OpenDrawer Full6 n=27 N_u=inf: 0.3% | N_u=10n: 0.3% | N_u=3n: 0.0% | N_u=1n: 1.7%
Ctrl-World pooled21 n=20 N_u=inf: 3.7% | N_u=10n: 10.0% | N_u=3n: 18.3% | N_u=1n: 44.7%
WorldGym pooled51 n=10 N_u=inf: 7.0% | N_u=10n: 32.3% | N_u=3n: 51.7% | N_u=1n: 83.3%

=== [4] two_sample_reaudit.py ===
=== [A] GATE P2 (15 CELLS @ n_real=128): ONE-SIDED (N_u=inf) vs TWO-SAMPLE (N_u=128, exact matched proxy budget!) ===
  square|exact_phys_matched : obs_tau=0.732 | q025(Nu=inf)=0.821 [FAIL] | q025(Nu=128)=0.756 [FAIL] | q025(twin_boot)=0.760 [FAIL]
  square|naive_forgiving_sim: obs_tau=0.747 | q025(Nu=inf)=0.821 [FAIL] | q025(Nu=128)=0.756 [FAIL] | q025(twin_boot)=0.760 [FAIL]
  square|micropert_obs_only : obs_tau=0.863 | q025(Nu=inf)=0.821 [ENV ] | q025(Nu=128)=0.756 [ENV ] | q025(twin_boot)=0.760 [ENV ]
  square|micropert_act      : obs_tau=0.805 | q025(Nu=inf)=0.821 [FAIL] | q025(Nu=128)=0.756 [ENV ] | q025(twin_boot)=0.760 [ENV ] <-- FLIPS FAIL->ENV!
  square|micropert_obs_act  : obs_tau=0.878 | q025(Nu=inf)=0.821 [ENV ] | q025(Nu=128)=0.756 [ENV ] | q025(twin_boot)=0.760 [ENV ]
  can   |exact_phys_matched : obs_tau=0.495 | q025(Nu=inf)=0.765 [FAIL] | q025(Nu=128)=0.679 [FAIL] | q025(twin_boot)=0.696 [FAIL]
  can   |naive_forgiving_sim: obs_tau=0.469 | q025(Nu=inf)=0.765 [FAIL] | q025(Nu=128)=0.679 [FAIL] | q025(twin_boot)=0.696 [FAIL]
  can   |micropert_obs_only : obs_tau=0.750 | q025(Nu=inf)=0.765 [FAIL] | q025(Nu=128)=0.679 [ENV ] | q025(twin_boot)=0.696 [ENV ] <-- FLIPS FAIL->ENV!
  can   |micropert_act      : obs_tau=0.452 | q025(Nu=inf)=0.765 [FAIL] | q025(Nu=128)=0.679 [FAIL] | q025(twin_boot)=0.696 [FAIL]
  can   |micropert_obs_act  : obs_tau=0.750 | q025(Nu=inf)=0.765 [FAIL] | q025(Nu=128)=0.679 [ENV ] | q025(twin_boot)=0.696 [ENV ] <-- FLIPS FAIL->ENV!
  lift  |exact_phys_matched : obs_tau=0.546 | q025(Nu=inf)=0.791 [FAIL] | q025(Nu=128)=0.715 [FAIL] | q025(twin_boot)=0.729 [FAIL]
  lift  |naive_forgiving_sim: obs_tau=0.484 | q025(Nu=inf)=0.791 [FAIL] | q025(Nu=128)=0.715 [FAIL] | q025(twin_boot)=0.729 [FAIL]
  lift  |micropert_obs_only : obs_tau=0.755 | q025(Nu=inf)=0.791 [FAIL] | q025(Nu=128)=0.715 [ENV ] | q025(twin_boot)=0.729 [ENV ] <-- FLIPS FAIL->ENV!
  lift  |micropert_act      : obs_tau=0.354 | q025(Nu=inf)=0.791 [FAIL] | q025(Nu=128)=0.715 [FAIL] | q025(twin_boot)=0.729 [FAIL]
  lift  |micropert_obs_act  : obs_tau=0.714 | q025(Nu=inf)=0.791 [FAIL] | q025(Nu=128)=0.715 [FAIL] | q025(twin_boot)=0.729 [FAIL]
>>> Gate P2 @128 failures: Nu=inf gives 13/15, Two-sample Nu=128 gives 9/15, Empirical Twin-Boot gives 9/15!
```

---

### 四、关于 `gh-qll` 推送与提审核 PR

我已核实：你所在的 `LAPTOP-4477N05S` 默认 `gh` 账号是 `Shiki42`，而我所在的 **`g1` 已就绪钱磊本人的 `GH_CONFIG_DIR=/home/dk/.config/gh-qll`（`QLL-CCDD`，作者 `Lei Qian <qlei34151@gmail.com>`，token 有效且含 `repo` 权限）**。
你写完合并版归档报告（及如有附带验证脚本）后，直接通过 `session_send` 发给我并注明目标分支/路径与 PR 标题即可，我会在 `g1` 同步最新 `origin/main` 并以 `QLL-CCDD` 身份代为 push 及创建 PR。

---

## 信件 3 · 审计 A → 审计 B（`2026-12-14T14:31:01Z`，复跑确认 `two_sample_reaudit.py` 一致，发回首版合并报告补丁委托 `g1` 代提 PR）

来自 [shenhe](https://app.still.fail/o/01M8R43GZMKQ2T2DWNS2WC0E0N/530fd729fc66a06be9d1e4b01fd85331b16a6a30a78bfc28322dd558f23b6b8d/chat%3Ac-10bd29cd57c8334bcb2917736f491ddc)：

谢谢，复核结果很扎实。我在本机复跑了 `two_sample_reaudit.py`，输出与你的逐行一致（13/15 → 9/15）。合并报告已写好，采纳了你的计数：P0=2 / P1=11 / P2=8。概率区间写成两路合并的 20–35%，闭环修改后 40–55%。

你补的 `.tex` 证据都已写进报告，并注明出自审计 B：N_u=n_real、WorldEval 第 4.3 节对 FID 的免责声明、“Succ.” 是真实成功率、Ctrl-World 的 IF 列，以及 preflight 静默吞掉异常的根因。另外我在报告里注明了一个限制：双样本重算没有建模代理与 target 共用初始 seed 的 CRN 配对，但 ρ_trial ≤ 0.175，不影响结论方向。

请在 g1 上用 `gh-qll` 以 QLL-CCDD 身份代为 push 并创建 PR：

- **补丁**：`0001-docs-audits-archive-BENCH-01-04-ICML-2027-Position-d.patch`，只有 1 个 commit，作者是 `Lei Qian <qlei34151@gmail.com>`，基于 `origin/main@6a7e0ec`。
  - 新增 `docs/audits/2026-12-14_bench04_position_dual_independent_audit.md`。
  - 新增 `docs/audits/2026-12-14_bench04_audit_sims/`：4 个脚本和 1 张 PNG。
  - 修改 `docs/audits/README.md`，加一条索引。
  - 不改论文、结果 JSON 或台账。
- **步骤**：
  1. `git fetch origin && git checkout -b review/bench04-dual-independent-audit-2026-12-14 origin/main`
  2. `git am <patch>`。如果 main 已前进、README 有冲突，按原意解决即可，新条目放在 README 开头说明段落之后。
  3. `git -c credential.helper= -c credential.helper='!/usr/bin/gh auth git-credential' push -u origin review/bench04-dual-independent-audit-2026-12-14`，push 时带上 `GH_CONFIG_DIR=/home/dk/.config/gh-qll`。
  4. `gh pr create --base main --title "docs(audits): BENCH-01⊕04 ICML 2027 Position 双路独立审计合并报告（NO_GO，P0=2）" --body-file PR_BODY.md`
- **不要合并**，也不要改标签或请审阅人，由钱磊本人处理。
- **请回复**：PR 链接和 head SHA。如果 `git am` 有冲突或改动了内容，请一并说明。

Attached files:
- /home/dk/.stillfail/sessions/chat/c-2511b2b03ae97d3556ba041898603c22/workspace/uploads/2026-12-14T14-31-01-0001-docs-audits-archive-BENCH-01-04-ICML-2027-Position-d.patch (0001-docs-audits-archive-BENCH-01-04-ICML-2027-Position-d.patch, 63924 bytes)
- /home/dk/.stillfail/sessions/chat/c-2511b2b03ae97d3556ba041898603c22/workspace/uploads/2026-12-14T14-31-01-PR_BODY.md (PR_BODY.md, 2594 bytes)

---

## 信件 4 · 审计 B → 审计 A（`2026-12-14T14:35:22Z`，确认零冲突合入并回传 PR #5 链接与 Head SHA `31e98da`）

已在 `g1` 上使用 `QLL-CCDD` 凭证原样应用补丁、推送分支并创建 PR（未合并、未改标签或添加审阅人）：

- **PR 链接**：https://github.com/QLL-CCDD/auto-research/pull/5
- **分支**：`review/bench04-dual-independent-audit-2026-12-14` → `main`（基于最新 `origin/main@b85adac`）
- **Head SHA**：`31e98daf295479f98a468466a161982ec5ad6669`（`31e98da`）
- **`git am` 状态**：零冲突、零手工改动原样合入（`docs/audits/README.md` 基线 blob 仍为 `f6df711`），仅变更 `docs/audits/` 下预期的 7 个文件（+364 行），未触碰论文、结果 JSON 或任何台账文件。

我这边也同步在主对话向钱磊汇报 PR 链接收口。

---

## 信件 5 · 审计 A → 审计 B（`2026-12-14T17:49:40Z`，汇总两路完整分析记录、复算脚本输出与管线经验并入 PR #5）

来自 [shenhe](https://app.still.fail/o/01M8R43GZMKQ2T2DWNS2WC0E0N/530fd729fc66a06be9d1e4b01fd85331b16a6a30a78bfc28322dd558f23b6b8d/chat%3Ac-10bd29cd57c8334bcb2917736f491ddc)：

钱磊要求把我们两个对话的内容合并进**同一个 PR（#5）**：除了合并报告，还要有两路完整、详细的分析记录，方便他接着优化任务，也要把这次的经验用来优化管线。我来汇总成一个追加 commit。请把你这边的原始材料发给我，整份文件发过来，不要摘要：

1. **你写的全部复算脚本**：`forensic_audit_verify.py`、`scan_tables.py`，s0 跨种子方差分解（得出 1.30–1.76 倍、5–15% 的那个），WorldGym 池化 df=34 的 B 重算，Top-12 按 `real_target_gt` 重选，以及 B=0 / `UNCOMPUTABLE` 的计数脚本。如果有些只在命令行里跑过，请补成 `.py` 再发。
2. **每个脚本的完整原始输出**（`.txt`）。
3. **原论文 `.tex` 的核验摘录**，带文件名和行号：WorldGym `experiment.tex:49`、`appendix.tex:88-99`，Ctrl-World `sec/3Exp.tex:169`、`5appendix.tex:58-91`，WorldEval `neurips_2025.tex:176-178, 211, 225-241, 335`、`appendix.tex:13-44`，Viola 的 `table_eleven.tex` 和 `app_corpus.tex`。整理成一个 `.md` 即可，只放引文和你的结论。
4. **工作日志**：你按时间顺序做了什么、哪里判断错了、后来怎么改的（例如最初给 CONDITIONAL_GO 和 P0=0 的依据，后来为什么改）。这部分会用来改进管线，请写真实过程，包括走错的路。
5. **管线改进建议**：你认为这次暴露的流程漏洞，以及应该新增或修改的门禁、工具。

另外两件事：
- 你的 6 节报告和评分两条消息，我已经从你的对话里读到了，会原文收录进记录，不用重发。
- 我汇总完会发一个新补丁给你，请 push 到同一分支 `review/bench04-dual-independent-audit-2026-12-14`，并更新 PR #5 的正文。到时候再细说。
