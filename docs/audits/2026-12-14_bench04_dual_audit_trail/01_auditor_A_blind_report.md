# BENCH-01 ⊕ BENCH-04 ICML 2027 Position 稿独立审核报告

审核对象：`QLL-CCDD/auto-research@26b100d`（封版提交 `65bb5f2`/`fed3078` 均在内），目录 `experiments/bench04_wm_evaluator_audit/`。审核日期 2026-12-14。
第 1–4 步写完之前，我没有打开 `redteam_audit_signoff.md` 和 `p_accept_review/`。

## 总体裁决

**Borderline Reject**（当前版本）。我独立估计的录用概率约 **20–30%**。如果把下面两条 P0 和 Top-3 修改做完，可以升到 Borderline Accept，约 40–45%。

- **最大拒稿风险**：论文的核心工具（forward oracle null）在现实条件下，即代理本身也是有限次 rollout 估计时，第一类错误率失控。全文的 headline 数字（19/37、13/15、n=10 时 75.9% 被掩盖）都建立在这个工具上。我用论文自己的 128-trial 原始矩阵做了一个“完美孪生代理”正对照：它有 15–42% 的概率被判成 genuine proxy failure，名义值是 2.5%。
- **次大风险**：WorldEval 面板审计的是 FID（原文的次要指标），不是 WorldEval 的主评测器，正文却把结果写成 WorldEval 的失败。另外，与本文最接近的 2611.41627（Viola）没有引用。
- **优点**：可复现性好，数字一致性高。我抽查了 37 行 Table 4、15 行 Table 5 和 Table 6 的全部区间，与 JSON 零偏差。署名边界写得诚实，正面反例也保留了。

## Step 1：真值与复现

**SHA-256**
- `main.pdf` 完全一致：`191c5089…`。
- `main.tex`（`b0b9740b…`）和 P1 JSON（`775cbd9b…`）只在 Windows CRLF 检出下一致。git blob 的真值是 `19ed0035…` 和 `a2d5a203…`，所以在 Linux 上（例如 g1）会对不上。
- P2 JSON 的声明值 `fbdddcc8…` 只和 git blob（LF）一致。我这台 CRLF 检出的机器上，`lint_repo_hygiene.py` 因此报 Check 1 错。
- 结论：三个哈希的口径不统一。建议用 `.gitattributes` 把结果文件设为 `-text`，或者统一按 git blob 记哈希。

**四条命令实跑结果**
| 命令 | 结果 |
|---|---|
| P1 `--unit_test` | 7/7 PASS，4.6 s |
| P2 `--unit_test` | 6/6 PASS（横幅写的是 U1–U5，实际跑了 U6） |
| `verify_manuscript_numbers.py` | 21/21 PASS |
| `audit_preflight.py` | **FAIL：1 ERROR / 2 WARN** |

- preflight 的 ERROR 是 G13“PDF 里找不到 Impact Statement”。用 PyMuPDF 看，Impact Statement 其实在第 8 页右栏 y=639 处，References 从第 9 页开始，所以正文 ≤ 8 页是合规的，这个 ERROR 大概率是解析器误报。但这与签字记录里“preflight 0 ERROR”不符，需要修工具或者修 PDF。
- 另一个 WARN 是 G3：`gateA_wm_audit.json` 里有 False 校验位。
- `verify_manuscript_numbers.py` 只做子串匹配，一共 21 个数，没有覆盖任何一张表。

**表格抽查**：我逐行比对了 37 行 Table 4，15 行 Table 5 里的 τ/r/MMRV/Top-1/τ12/r12/verdict/Det/ρ/PPI 共 10 列，Table 6 的全部区间，以及 Table 1 的计数（26/22/19/14、Holm 16/8/7/5、单侧 23/37），全部与 JSON 一致。n=10 平均检出 24.1%、n=20 为 47.6% 也复算一致。

**P2 代码核查**
- `make_env_episode_rng` 用 `default_rng([seed, sha256(tag)])`，target 与代理之间的噪声流确实是独立的。
- 子抽样是对真实 128-trial 矩阵做无放回、匹配 n 的抽取，不存在 τ@128 对 null@10 的错配。
- 严格 FP32：`allow_tf32=False`（P2:540-542）。代码中没有使用 RoboDojo。
- **新发现**：同一 seed 的 `ep_rngs` 被 24 个策略共用（P2:653），也就是策略之间的噪声是 CRN 共享的。这样真实端的排名噪声比 null 所假设的“策略间独立二项”小，null 偏宽、偏保守，掩盖率会被高估。这一点论文没有披露。

## 我的独立实证（脚本附后）

**A. 正对照：孪生代理**

做法：把 target 自己的 128 列随机切成两半，一半当“代理”，另一半当“真实”，直接调用论文的 `oracle_null_deattenuation`（Louis-EB）。

| 任务 | n=64 | n=10 | n=20 |
|---|---|---|---|
| Square | 28.5% | 37.5% | 42.0% |
| Can | 22.5% | 33.0% | 29.5% |
| Lift | 37.0% | 15.0% | 28.5% |

表中是被误判为 GENUINE_PROXY_FAILURE 的比例，名义值 2.5%。

**B. 与 Det@n 同设计的孪生对照**

做法：代理取其余 128−n 列的均值，模拟论文中“代理是大样本均值、真实端是 n 次子抽样”的设计。

| 任务 | n=10 | n=20 | n=40 |
|---|---|---|---|
| Square | 8.0% | 7.0% | 11.0% |
| Can | 7.5% | 6.0% | 11.0% |
| Lift | 1.5% | 12.0% | 23.5% |

和论文里被判 FAIL 的几个格子对比：

| 格子 | 论文 Det@10/20/40 | 同任务孪生对照 |
|---|---|---|
| Square ActPert | 7.5 / 11.5 / 15.5 | 8.0 / 7.0 / 11.0 |
| Can ObsPert | 8.1 / 11.5 / 8.5 | 7.5 / 6.0 / 11.0 |
| Can Obs+Act | 7.6 / 14.0 / 12.5 | 7.5 / 6.0 / 11.0 |

这三格的检出率与“完美代理”没有区别。

**C. 参数模拟：完美代理加有限的 N_u**

| 面板 | N_u=∞ | N_u=10n | N_u=3n | N_u=n |
|---|---|---|---|---|
| Ctrl-World pooled-21 | 3.7% | 10% | 18% | 44.7% |
| WorldGym pooled-51 | 7.0% | 32% | 52% | 83.3% |
| SimplerEnv Pick Coke Full-6（n=75） | 2.3% | 3.0% | 3.3% | 10.3% |

表中是误判率。WorldGym 一行说明，即使 N_u=∞，plug-in 式的 Louis 先验也会让检验偏离名义水平（7.0% 对 2.5%）。

**这次检验没有覆盖的方面**
- 孪生对照的两半使用不同的初始状态，没有 CRN 配对，所以对论文中“同初始态配对”的代理略显苛刻。
- 但论文的 ρ_trial 只有 0.01–0.17，配对带来的帮助很小，结论方向不受影响。

## Step 2：数学与统计

**Prop 3.1**
- 推导我逐行复核，是正确的。
- 本质上它是 point-biserial 相关在 Δ_F→∞ 时的极限，属于初等结果。
- 它只在无界代理尺度下成立。审计主体是 [0,1] 成功率，主统计量又是 Kendall τ，不是 Pearson。
- 图 2a 和 L184、L206 的说法“m=1 就把 −0.79 拉到 +0.943”只对极限成立，正文应注明“仅在无界尺度下”。

**Prop 3.2**
- 本质是 Rogan–Gladen 加 Wald MDE。论文的署名是诚实的（L223）。
- 但 “n_eff = κ_J² n” 只是近似：方差是在 p̃ 处取的，不是在 p 处，而 L428 写的是 “establishing”。
- MDE 超过 100 pp（κ=0.5 时 125.29 pp），说明在 n=10 时 Wald 近似已经失效，应改用精确二项功效。

**Louis-EB（附录 A.3）**
- 公式正确，与 Louis 1984 的 ensemble 方差匹配是等价的。
- 问题一：在 K=4 的面板上（SimplerEnv Top-4、WorldEval NonZero-4）用 4 个点估计 B，没有计入估计的不确定性，而 null 把 p̃ 当成已知值。
- 问题二：Bin(20)/20 被称为 “exact half-step grid”（L172，P1:813），这是错的。它隐含的假设是“试次内两个半分相互独立”，是方差最小、最反保守的模型；真实的半分高度正相关。WorldGym 17-task 的 FAIL 结论恰恰依赖这个模型：在保守的 Bin(10) 下，Louis-EB 给出 p=0.041，结论是 ENV。可 Table 2（L247）仍把它列为失败模式。

**有限代理方差（N_u→∞）**
- 论文只在 L120 一笔带过（“would further attenuate τ”），没有意识到：这个方向恰好让“genuine failure”的结论系统性反保守。
- 按上面的实证，这是 P0 级的杀伤力，不是正文里一句 limitation 能化解的。

**q_{0.025} < 0.45 阈值（L373）**：这是无理论依据的经验数，应改为等价检验或容差 null。

**PPI 剪刀差**
- ρ_trial ≤ 0.175 时，PPI++ 的理论增益上限 1/(1−ρ²) ≈ 1.03，这直接由 PPI++ 理论推出，算不上新发现。
- “contact bifurcations 造成低 ρ”这个因果归因没有经过检验：target 注入了独立的 σ_act=0.025 噪声和 1 步延迟，论文没有做无噪声 target 的消融。

## Step 3：新颖度与文献

**引用真实性**：联网核验 74 条 bib，全部真实存在，标题和第一作者均匹配，没有幻觉文献。

**撞车风险：漏引最近工作 arXiv 2611.41627（Viola，“Ninety-Six Percent Correct…”，2026-11-30）**
- 论点：模拟器、世界模型、LLM judge 的相关系数不能保证决策 regret，并审计了 11 篇机器人评测论文中的 51 个相关系数。
- 它用的正是 SIMPLER、Ctrl-World、WorldGym 这几张表。
- 早期版本曾投 ICLR 2027 后撤回（OpenReview `jfCJOU1Jly`）。
- 技术上与本文不重叠：它没有二项 null、floor 极限、Youden-J 或 PPI gate。但立场高度相近，审稿人很可能会找到它，必须引用并划清边界。
- 建议一并核查：“Certify or Abstain”（OpenReview `aI4Dxf0xSG`）、“When Does Sim-and-Real Co-Training Make Simulation a Reliable Evaluator?”（OpenReview `qleevFDXIh`，已撤回）、WorldFailBench（arXiv 2610.33565）。

**Scope 边界逐篇核对**
| 工作 | 核对结果 |
|---|---|
| #50440 | 可识别性与不可能性论证 |
| RAVEL | 排名与审计分离，DMC 环境 |
| Li & Ni | LLM 测量，F-gated 校正 |
| SureSim/SCAPE | 把 PPI 当估计器使用 |
| Vandergrift / Oh / Yang / Jiang | 概念性或通用的 position |

这些描述基本公允，没有稻草人化。

**WorldEval 失真（P0）**
- 原文的主评测器是“世界模型生成视频 + Gemini 成功判定器”，avg r = 0.942。
- 本文的 37 面板用的是原文 Table 3（Bussing）里的 FID，这只是原文建议的次要廉价指标。正文 L171、L246 和 Table 4 #23–28 却把结论写成 “WorldEval Task A collapses …”。
- 另外，原表中 “Succ.” 是真实成功率还是 WM 判定的成功率，原文没有写明，必须核实。
- 次要的数据问题：Ctrl-World 的 n=20 原文没有写明，是从 0.05 的步长推断出来的；原文也没有给相关系数，pooled-21 τ 是本文自己构造的，应如实说明。

**准入切分**
- 9 个系统里，只有 5 个真正跑了 Check 1：SimplerEnv、WorldGym、WorldEval、Ctrl-World、WorldArena2。dWorldEval、WoW、WiW、VISER 只做了定性审计。
- 标准前后不一：Ctrl-World 的跨任务 pooled-21 被当作旗舰正例（L170），而 VISER 的跨任务 pooling 却受到批评（L207、L245）。pooled 面板上的 Top-1 regret（Ctrl-World、WorldGym 都是 0.0 pp）也没有意义。
- 正面反例（dWorldEval、SimplerEnv VM、Veo、PolaRiS）保留得比较充分，这一点值得肯定。

**伪重复**
- 37 个面板只对应大约 12 个独立的真实向量：SimplerEnv 的 VA/VM、Full-6/Top-4 共用同一组真实数据，WorldArena 的 8 个面板共用 2–4 组。
- 因此 51.4% 这样的“占比”不能解读为流行率。L166 说“11/19 confirms not double-counting”，这个说法不成立。

## Step 4：排版与图表

**页数与版式**
- 正文在第 8 页结束，Impact Statement 位于第 8 页末，References 从第 9 页开始，合规。共 15 页。
- `icml2027.sty` 是 2026 版改名而来，第 161 行仍是 “Seoul, South Korea. PMLR 306”。官方 2027 样式发布后必须替换。

**图**
- 图 3a（`fig4_failure_taxonomy_and_protocol.pdf`）：图例遮住了 SimplerEnv VM 在 τ=0.000（#4）和 τ=0.333（#16）的点。我放大到 200 dpi 确认过。这与图注 “No positive axes are hidden” 矛盾。
- 图 1a 用虚线把互不相关的类别面板连起来，容易误导。
- 图 2b 封顶 100 的做法已在坐标轴标签里注明，可以接受。
- 图 4 的数字与正文一致。

**表**
- Table 3 的同一列里混写了掩盖率（“Fail (83.5%)”）和检出率（“Env (3.5% det)”）。
- Table 5 图注 “Zero proxy rows are omitted” 语义不清。
- “ExactPhys” 这个命名有误导性：它没有延迟和噪声，并不“exact”。

**bib 修正**
- `anon2026reliabilityfloor` 的作者已公开（Agrahari & Joji），不应写作 Anonymous。
- IRASim 用的是旧标题，WoW 的标题应改为原题。
- Oh 和 Vandergrift 两条缺 arXiv 号。
- SureSim 的 “ICRA 2026” 我没能核实。

**本地重编译**：没有完成（MiKTeX 卡住）。PDF 的检查基于仓库里的 `main.pdf`。

## Step 5：与原审计对照

**原红队（双 GO）明显过于乐观**
- “preflight 0 ERROR” 在 HEAD 上不成立。
- 它没有发现以下问题：有限代理方差造成的检验失控（也没做正对照）、WorldEval 的 FID 失真、Bin(20) 的反保守、CRN 下 null 的错设、跨任务 pooling 的双标、伪重复、图例遮挡、Viola 的撞车风险。
- 它修好的三个 P0（单双侧口径、τ@128 对 null@10 错配、RNG 加盐）我复核确认已经修好。

**P-Accept 的 71.6%（Accept）偏高**
- 10 个对照同行都是主会论文，不是 Position track，平均主题相似度只有 0.162。挑选靠的是 “proxy”“world model” 这类关键词撞车，例如 GFlowNet 和 LM compression 两篇。
- 评审运行时离线、没有联网，所以发现不了 Viola。
- 它把 N_u 问题列为第 1 号缺口，结论却仍是 Accept，没有量化这个问题的杀伤力。
- 它的两条批评我认为是公允的，并不苛刻：“Prop 3.1 是初等结果”，以及“MuJoCo 定义藏在附录”。

## 分级缺陷清单

### P0（阻断投稿）

**1. 核心检验的第一类错误率失控，且没有正对照**
- 位置：`main.tex` L120、L126–129、L65、L328–329；P1:224–281；P2:115–207。
- 实证：孪生代理被误判 15–42%；Det@n 同设计下为 1.5–23.5%；在 Ctrl-World 和 WorldGym 的配置下最高达 44.7% 和 83.3%。
- 受影响的结论：19/37、13/15、24.1%/75.9%，以及几个“失败”格子（Square ActPert、Can ObsPert、Can Obs+Act），这些都无法与完美代理区分。

**2. WorldEval 审计对象错误**
- 位置：P1:819–823；`main.tex` L171、L246，Table 4 #23–28。
- 审计的是 FID 而不是 WorldEval 的主评测器，原表 “Succ.” 是真实还是 WM 判定也未核实。

### P1（强烈建议修改）

3. 漏引 Viola 2611.41627 及几篇新出的 OpenReview 工作。`novelty_audit_log.json` 的 stage 仍是 `gateA`（2026-12-13），需要在 2027-01-08 之后做一次 `pre_deadline` 刷新。
4. 伪重复：37 个面板约等于 12 个独立真实数据集。L166 的“非双计”说法不成立。应按独立数据集分层报告。
5. Bin(20)/20 被称为 “exact”，实际是反保守模型。WorldGym 17-task 的 FAIL 依赖它。位置：L172、L247，P1:813。
6. CRN 共享噪声（P2:653）导致独立二项 null 被错设，掩盖率的量级被混淆。
7. Ctrl-World 与 VISER 的 pooling 标准不一致；pooled 面板上的 Top-1 regret 没有意义；Ctrl-World 的 n=20 与 τ 都是本文推断或构造的，需要说明。
8. 两条 “Certification Laws” 包装过度：Prop 3.1 是初等的 point-biserial 极限，与 [0,1] 成功率和 τ 无关；Prop 3.2 中 n_eff=κ²n 只是近似，Wald MDE >100 pp 说明近似失效。
9. 剪刀差的结论可由 PPI++ 理论直接推出；“contact bifurcation” 的因果归因没有做无噪声 target 消融；被测的“真实”仍是仿真。
10. K=4 时 Louis-EB 的 B 估计没有计入不确定性；即便 N_u=∞，检验也会偏离名义水平（WorldGym pooled-51 为 7%）。
11. 图 3a 图例遮挡数据点。
12. 复现清单：preflight 有 1 ERROR；哈希口径在 CRLF 与 LF 之间不统一；`verify_manuscript_numbers.py` 只做子串匹配、不覆盖表格。

### P2（抛光）

- `icml2027.sty` 是 2026 版改名而来。
- bib 四处修正（见 Step 4）。
- Table 3 列语义混写，Table 5 图注不清。
- “ExactPhys” 命名有误导性。
- “9 audited systems” 中只有 5 个跑了 Check 1。
- q<0.45 是经验阈值。
- 图 1a 的连线。
- P2 单测横幅写 U1–U5，实际跑了 U6。
- Li & Ni 的 “infinite MSE” 表述需要核对原文。
- 术语过密（scissor gap、denominator hygiene、diagnostic allies……），一句话塞太多数字，不利于 Position track 读者把握主张。

## Top-3 最高杠杆修改（截稿 2027-01-22 前）

**1. 把核心检验改成“双样本、经过校准”的版本，并补正对照。**
- null 同时模拟真实端 Bin(n,p) 和代理端 Bin(N_u,p)。CRN 设计下改用配对的参数或置换 bootstrap。
- P2 里用新的 `env_tag` 重跑一遍 `real_target_gt` 当作“孪生完美代理”（3 个任务约 2 小时的 GPU）。用它报告检验的 size 和 power 曲线，再重算 19/37、13/15 和掩盖率。
- 把 “genuine failure” 改述为“拒绝完美代理 null”。更好的做法是换成容差或等价 null（例如 τ ≥ τ_oracle − δ）。这样最大的 veto 点会变成卖点。

**2. 清理数据与署名。**
- WorldEval：改用主评测器的数据（如果原文给了），否则把面板改名为 “FID（WorldEval 次要指标）”，并撤回 WorldEval 失败的表述。同时核实 “Succ.” 是否真实成功率。
- Ctrl-World：注明 n 和 τ 来源；跨任务 pooling 统一标准，pooled 面板不报 Top-1。
- 37 个面板改为按约 12 个独立数据集分层报告。
- 引用 Viola 2611.41627 等工作，划清边界，并刷新 `novelty_audit_log.json`。
- 修好图 3a 的遮挡、Bin(20) 的措辞和 bib。

**3. 按 Position track 的写法重构。**
- 把两条 “Laws” 降格为附带经典出处的 Lemma 框，缩到半页左右。
- 腾出的篇幅用来写清楚“社区应改变的具体实践”（一页的报告清单或 EvalCard），并加强反方论证。
- 为剪刀差补一个无噪声 target 消融，最好再加一个公开配对 sim–real 数据点（例如 SureSim 公开的配对数据）上的 ρ_trial，用来支撑 “contact bifurcation” 的因果说法。
