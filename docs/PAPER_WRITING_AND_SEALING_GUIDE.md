# Auto-Research 论文撰写、图表排版与双核封版收尾指南（`L3 → L5` 专用 · 零阉割完整版）

> **按需加载边界**：本指南汇总了全仓历次双盲红队（PR #1/#2/#4/#5，`G1–G41`）沉淀的**最终收尾期（论文撰写、Matplotlib 出图、LaTeX 编译排版、表格对账、独立双盲红队与 `P-Accept` 同赛道盲审封版）**全部硬门槛与实操命令。
> - **前中期调研查重、Gate-0 探针与 Tier-1/2 训练对话无需常驻加载本文件**；
> - **自动探索在[结果卡](RESULT_CARD.md)停止。Tier-2、L3_REWORK、PASS 和推荐候选均无写稿授权。仅用户明确点名该题要求写稿或返工后，按[授权范围](RESULT_REVIEW.md)完整精读本指南并执行对应步骤。只审已有稿件时保留原件。**

---

## 1. 目标顶会模板、篇幅与编译期零污染硬门槛（`G13 / G16 / G21 / G22 / G23`）

> **ICML 2027 投稿前人工复核**　[Author Instructions](https://icml.cc/Conferences/2027/AuthorInstructions) 要求每篇投稿在参考文献前以无编号专节给出 AI Disclosure Statement，不计入正文页数。[Position 专项例外](https://icml.cc/Conferences/2027/CallForPositionPapers) 豁免 Impact Statement，未豁免 AI 披露。下列保留 Impact Statement 的要求属于仓库内部检查。现有预检不能代替这项披露核对。另见[逐格注错与投稿前检查单](audits/2026-12-15_bench04_reaudit/checklist.md)。

1. **分会议排版与附件硬规格**：
   - **`ICML 2027`**（摘要 `2027-01-14` / 全文 `2027-01-22`）：必须使用当届官方 `icml2027.sty` 双盲匿名宏包，**正文严格 `≤ 8.00` 页**（不含参考文献与附录），正文末尾/参考文献前**必含 `Impact Statement` 专节**；同届 Position Track 全仓硬配额 **1 篇**，且 Position 稿件**参考文献必须 `≥ 30–40` 篇（`G23`）**。
   - **`RSS 2027`**（兼顾 `CoRL`）：官方双盲匿名模板，**正文严格 `≤ 8.00` 页**（不含参考文献与附录），重原创物理/控制/学习机制与强机器人基线。
   - **`IROS 2027`**（兼顾 `ICRA`）：IEEE `ieeeconf.cls` 双栏模板，**总篇幅严格 `≤ 8.00` 页（含参考文献，严禁内嵌长附录）**，且**必配 1–3 分钟高质量闭环仿真/真机补充视频（`Supplementary Video`）**。
2. **结构化初稿与 LaTeX 排版插件（`Solved-paper-writing` + Antigravity `solved-paper-writing` 插件）**：
   - 获写稿授权后，可通过桥接脚本 `scripts/run_paper_writing_bridge.py`（或 Antigravity `solved-paper-writing` 技能）完成脚手架初始化、实证素材聚合、免 Key 真引文核验（OpenAlex / CrossRef / arXiv）、沙箱编译（`pdflatex -no-shell-escape` + `bibtex` + `150 DPI` 逐页 PNG）与 Overleaf ZIP 导出：
     ```powershell
     # 1) 初始化 experiments/<dir>/manuscript_<venue>/ 并自动聚合 manifest/results/novelty_audit_log
     python -X utf8 scripts/run_paper_writing_bridge.py prepare experiments/<dir> --venue icml2026 --title "<英文标题>" --authorize-write "<授权token或说明>"
     # 2) （可选）全自动 5 阶段起草初稿（默认禁用 preview-mode，严禁占位数据；支持 gemini-cli / codex-cli / claude-cli / BYOK）
     python -X utf8 scripts/run_paper_writing_bridge.py write experiments/<dir> --venue icml2026 --title "<英文标题>" --provider gemini-cli --tier balanced --authorize-write "<授权token或说明>"
     # 3) 沙箱编译 + 150 DPI 逐页渲染 + 版式合规与 G13/G41 审计
     python -X utf8 scripts/run_paper_writing_bridge.py compile experiments/<dir>/manuscript_icml2026 --venue icml2026
     # 4) 配合 research_consumer.py write-selected 自动驱动写作
     python -X utf8 scripts/research_consumer.py write-selected --state <state> --ideas <ID> --scope draft --live-driver scripts/run_paper_writing_bridge.py
     ```
   - 亦可采用 **Antigravity 原生协作写稿**（`prepare` → `verify-cites` → 直接编辑 `sections/*.tex` → `compile` + 目检 `build_pages/p-*.png` → `export-zip`）或启动交互式 Web Studio（`serve --port 8816`）。**生成内容仅为初稿，仍须人工审校并完整通过下文第 2–5 节全部门禁与双核封版。**
3. **PDF 编译期零污染扫描（`G13 / G21 / G22`）**：
   - 编译生成的 `main.pdf` 全文严禁残留：① 任何占位符（`Pending`、`TODO`、`TBD`、`auto-populated`、`XXX`）；② 仓库内部脚本名或中间 JSON 文件名（`*.py`、`run_gate*`、`verified_*.json`）；③ 未解析引用或裸 `\label` 标签（`??`、印出裸 `tab:` / `fig:` / `sec:` / `eq:`）；④ 内部台账代号（如 `NV1-53`、`W2-07`、`BENCH-04`、`CA-01`）；⑤ 本地绝对路径（如 `C:\Users\...` 或 `/workspace/...`，确保外部干净目录 `git clone` 不依赖 gitignore 数据即可一键复现 `G21`）；⑥ 已禁用基准（核心证据严禁含 `RoboDojo` `G22`）。
   - **跨稿组合一致性（`G16`）**：同一会议投递多稿时，抽取 `(骨干, 基准, 算子)` 结论方向不得自相矛盾，同赛道标题与行文结构严禁套同一模板。

---

## 1.5 按章节验收与中稿级叙事/数字密度硬标准（仅授权写作后；已固化至 `conformance.py`）

只遵守当届官方格式与篇幅，不另规定内容必须落在哪一页，也不限制附录页数。每个章节按它的作用验收；章节可以合并。**全篇叙事一切以中稿为核心目标（100% 真实数据零造假前提下讲锋利故事、做实验减法、优雅包装贡献），严禁受法医红队惯性拖累写成“排错流水账 / 提前认罪书”**。全领域通用写作铁律、15 篇 ICLR 2027 真实高分中稿案例与英文句式模板详见 [TOP_VENUE_WRITING_PLAYBOOK.md](TOP_VENUE_WRITING_PLAYBOOK.md)（与 `Solved-paper-writing` 技能参考同步）。

**开稿前必守 6 条通用科研写稿铁律**（适用 ML / RL / 具身 / 系统 / 理论 / 物理等全领域）：
- **① 换主角起病名**：先凝练 1 个 2–5 词的反常识概念名/二元对立主张贯穿全文；若复杂模块仅与简单强基线打平或耗时反增，果断升格**失效机理 / 结构保底 / 选型法则**为第一主角，将复杂模块降格为反过度设计对照臂。
- **② 四拍 Intro + 无黑盒 Fig. 1 + 精准控界 2–3 条贡献**：主流范式 → 核心失灵与锋利反问 → 根因与第 2 页极简诊断锚定图 → 2–3 条 100% 可辩护的控界贡献（可附 1–2 句 *What we are and are not claiming*）。
- **③ 切正交轴 + 强底座分工**：当单一均值指标内卷时，拆出第二正交评价轴（一致性、最坏风险、严格验收通过率、排序稳定性、真实墙钟等），并强调“经典/解析/结构底座保底 + 学习或最小干预只补单一缺口”。
- **④ 正文 8–9 页狠剪裁（三刀流）**：正文仅留 **2–4 个**一剑封喉主图表（Why 诊断 / 同预算主对照 / 核心消融 / 实用选型表）；长证明、多 seed 明细、配对 CI、次要基线全沉 `07_appendix.tex`（零隐藏 `G4`）；历史试错流水账（`v1→vN` 中途改道）、小样初探与草稿计时直接丢弃。
- **⑤ 戒除 5 种 AI 法医排错日志味**：戒提前认罪书（环境仅 Setup 交代 1–2 句）、戒代码流水账、戒正文统计数字墙、戒没赢经典就自卑/赢一点就吹爆（把开销/边界转化为 *Practical Guidance*）、戒内部题号与黑话残留。
- **⑥ 极简 2 短段 Conclusion & Limitations**：零数字堆砌、零 `(i)–(v)` 自我拆台清单，中性收口并顺滑转向未来工作。

1. **摘要与引言（低数字密度 + 高屋建瓴洞见）**：用一项可核实的现象说明问题为什么重要、现有方法为什么仍有缺口、核心发现会改变哪一个决定。**硬门禁**：Abstract 仅留 `1–3` 个标志性宏观数字（**`≤ 3.5` 数字/百词**，严禁统计 `[lo, hi]` 置信区间方括号与分号 `;`），加粗核心方法/基线名，且紧凑收束于首页左栏内；Introduction 按真实贡献条数（通常 2–3 条）凝练规律与设计准则，不抄表内数字与 CI。
2. **相关工作与贡献边界**：正面对比最可能否定新意的**前置既有近邻**，逐项写清假设、可用信息、成本、它已有的能力和我们新增的能力。删掉方法名后仍能说清贡献；正文不堆砌难以记忆的单字母内部代号。**同期近期文章免引规则**：2026 年 12 月近期公开的论文与预印本（如 `arXiv:2612.*`）属独立并行的同期工作，**写文时一律不加入引用，也不得让其影响我们的实验设计、对照臂设置或行文主线**。
3. **方法或核心论证**：把触发条件、失效机制、最小干预、可证伪预测串成一条线，写明必要假设，不加无关复杂度；具体网格尺寸、节点计数、断言分支与次要配置放附录。立场稿还要回应最强反方、采用成本和例外。
4. **实验与结果分析（问题驱动 + 图表载数字、正文讲因果）**：围绕清晰的核心研究问题（RQ）或核心主张组织，主表精选最能证明核心结论的主实验与关键消融（次要/历史基线、冗长队列清单、完整配对 CI 与扩展诊断干净收纳至 `sections/07_appendix.tex`，不隐藏臂 `G4`）；**硬门禁**：Experiments 正文（剔除表格与符号公式）数字密度 **软目标 `≤ 5`、硬上限 `≤ 7.5` 数字/百词**，不复读表内数字与 CI；硬件与运行环境仅在 Setup 中用 1–2 句中性交代，严禁逐段重复免责，文末可配简明 *Design Takeaways*。
5. **结论与局限（极简 2 短段，严禁自我拆台清单）**：**硬门禁**：`05_conclusion.tex` 压缩为 **2 短段（软目标 `120–180` 词、硬上限 `≤ 220` 词，`≤ 4.5` 数字/百词）**——第 1 段（3–4 句，零数字堆砌）凝练核心洞见与设计启发；第 2 段（3–4 句，中性且面向未来）概括当前范围边界并指出未来扩展方向；局限性段落**严禁**出现 `(i)–(iv)/(v)` 或 `≥ 4` 条长篇自我否决/自我拆台清单。
6. **附录与防删除硬门禁（`07_appendix.tex`）**：每一节注明支撑正文哪一小节/主张或用于复现。保留完整证明、配置、全臂表、完整配对 CI、负例、稳健性与数据来源；`main_template.tex` 已默认挂载 `\IfFileExists{sections/07_appendix.tex}`，凡正文引用 `Appendix`/`\cref{app:...}`，`conformance.py` 硬性校验 `07_appendix.tex` 存在、非空且已挂载进 `main.tex`，自动润色阶段禁止删表或腰斩附录；精简主表时同步更新 `verify_manuscript_numbers.py` 覆检正文+附录全部表格（`G41-3`）。
7. **版式防污与两遍审查**：自动化门禁 `conformance.py` 同步拦截正文/图注中的 Markdown 残留（`**bold**` / 裸反引号）、缺核心章节与悬空引用；`workspace.py` 自动转义标题特殊字符（`& % _ #`）；`writer.py` 落实图表三态（`REAL / PREVIEW_TARGET / MISSING`），严禁非预览模式将缺失数据标 `REAL` 或补 `0.0`；`run_paper_writing_bridge.py` 禁止缺作者/年份文献伪造 `Anonymous/2025` 写入 `VerifiedReference`，且 `compile`/`write`/`live-driver` 退出码严格绑定 `compile.ok & conformance.passed & preflight.ok`。若正文在末页左栏自然收束，可去除 `Impact Statement` 前多余 `\clearpage` 避免半空页，附录尾表优先 `table*` 合并防孤页。150 DPI 逐页目检除 `G41-2` 图例零遮挡外，必查**散点标注引线不压字**。

改动本节只影响写作与写作审查，不得改变选题排序、实验放行或结果卡。

## 2. 封版期双路查重刷新锁与语料组合指纹（`G14 / G15 / G18 / G36 / G40`）

1. **封版查重阶段代码级硬锁（`G40`）**：
   - 凡拟晋升 `L4_REDTEAM_HOLD / L5_SEALED / sealed_vault`，或在 `--strict` 下已含 `manuscript_*/main.tex` 的课题，其 `<dir>/novelty_audit_log.json` 的 `stage` **必须已刷新为 `"freeze"` 或 `"pre_deadline"`（且时间戳距封版/截稿 `≤ 14` 天）**；停留在 `"ideation"` 或 `"gateA"` 将被 `audit_preflight.py` 与 `lint_repo_hygiene.py` 直接判 `ERROR` 阻断封版。
2. **封版刷新执行标准（零缩水）**：
   ```bash
   python -X utf8 scripts/batch_novelty_fetch.py --out-dir experiments/<dir> \
     --title "<论文英文正式标题>" --abstract "<论文英文正式摘要>" \
     --benchmarks "BenchA,BenchB,BenchC" \
     --venues ICML,RSS,IROS,CoRL,ICRA --query "q1" --query "q2"
   ```
   - 必传 `--title` 与 `--abstract` 扫描本地 5.7 万篇 `P-Accept` 真录用库；**多基准/元审计/Position 稿件必传 `--benchmarks "B1,B2,B3"` 自动生成 `Q5_corpus_triplet`（3+ 被审基准名共现组合指纹检索，防漏检同语料近期新文如 `Viola 2611.41627` `G40`）**；
   - 并行派发 **`≥ 2` 路无共享上下文的独立 `research` 子代理（`Model="inherit"`）**，先全量通览 `novelty_prefetched_digest.md` 再深读高疑全文/代码仓，两路并集 **`≥ 10` 条查询**完整覆盖 `Q1_de_embodied`、`Q2_model_module`、`Q3_headline_paraphrase`、`Q4_openreview`（`site:openreview.net`，必保 `openreview_attribution_clean: true`，严禁抹除公开审稿意见出处或把在审匿名稿当批判靶子 `G15`）与 `Q5_corpus_triplet`；
   - 运行 `batch_novelty_fetch.py --verify-ids "..."` 经官方 arXiv API 校验**精确标题与摘要真实任务域**（`G36`），并用 `--build-audit-log -` 落盘 `"stage": "freeze"`（或 `"pre_deadline"`）；凡**前置既有文献**中 `overlap_level="high"` 的近邻必须在正文中 `cited: true` 并写明可证伪的 `delta_boundary`；**2026 年 12 月近期公开的同期论文/预印本（如 `arXiv:2612.*`）属独立同期工作，不强制引用、不自动种入 `references.bib`，亦不因此修改实验与行文**（`audit_preflight.py` 与 `run_paper_writing_bridge.py` 已同步豁免）。

---

## 3. 论文 = 代码 = JSON 法医对账与统计/溯源诚实（`G1–G4 / G7 / G9–G12 / G19 / G23 / G30 / G37–G39`）

1. **`audit_manifest.json` 机器复算与代码分支逐字对齐（`G1 / G2 / G3`）**：
   - 调用 `tier1_harness.write_audit_manifest(...)` 生成 `<dir>/audit_manifest.json`，所有摘要与主表头条数字必须绑定原始 `json_path` 与 `json_keys` 可由脚本直接复算；
   - **常数对齐（`G1`）**：正文、伪代码与图注中的每个协议常数（`T`、`max_steps`、`s_max`、分位数、`seed`、`n_trials`、参数量、显存/耗时）必须严格等于生成该 JSON 的运行 `args/config`，且 `success && steps > 声明上限` 条数为 `0`；
   - **执行分支对齐（`G2`）**：Algorithm 框与公式（`Eq.`）中的每个方法名和超参必须映射到 runner 实际调用的代码分支，严禁把废弃分支/未启用探针写进正文公式；
   - **布尔全字段诚实（`G3`）**：结果 JSON 中只要存在任一 `*_match / *_passed / *_exact / *verified == false`，正文严禁宣称 `"all / 16/16 / 100% / 全部通过"`。
2. **无隐藏披露、方法版本锁定与反伪定理/反浮夸（`G4 / G7 / G9–G12 / G23 / G30`）**：
   - **禁挑轴隐藏（`G4`）**：结果 JSON 内的实验臂、条件、子轴与裁判集合必须全量进入论文表格，省略项必须在正文显式说明并报告敏感性区间；Algorithm 框中每个模式至少出现在一张真实 3D 基准主表（`G9`）；
   - **单一 `"Ours"` 锁定与禁伪零超参（`G10 / G30`）**：全文所有表/图的 `"Ours"` 必须锁定同一算法版本与同一默认配置（严禁跨表混拼 `v2/v3`/原始值）；含阈值/幂次/阻尼/迭代轮数等设计常数的算法严禁自称 `"zero-hyperparameter"`；迭代算法必附 $\|w^{t+1}-w^t\|_\infty$ 收敛判据、多初值敏感性与不动点唯一性反例测试，且同表完整披露单步版、线性前身、`Hard_Dedup` 与 Bonferroni 基线；
   - **定理健全性（`G10 / G23`）**：凡形如 `"X → ∞ 时 Y → 1"` 的渐近命题必须用 `1e2 / 1e4 / 1e9` 及宽方差极端构型做数值反例核验；声称定理数必须等于实际定理环境数；**一行代数恒等式一律降级为 `Remark` / `Observation`，严禁为迎合审稿堆砌平凡定理或浮夸词**（禁 `大满贯/碾压/暴打/grand_slam/sota_crusher/domination/颠覆共识/大一统/100% Ready`）；
   - **分层统计与同卡同精度口径（`G7 / G11 / G12`）**：禁止强弱模型或跨饱和度（`≥85%` 仅作非劣效护栏 `G25`）不等量混池凑 pooled $p$，每个骨干/套件单独报 `n / W-L / Holm-p / Task-Clustered Bootstrap 95% CI`（标明 `std` 的 `ddof`；`MDE` 必带功效项 $z_{1-\beta}$；`N ≤ 10` 相关系数附 CI 或精确置换 $p$；`eRank` 按 Roy–Vetterli 奇异值分布熵定义 `G11`）；同一对比引用的结果必须来自**同一张物理 GPU + 严格 `torch.float32 (allow_tf32=False)` + 本课题目录内 JSON**（`G12`）。
3. **双侧有限样本正对照、一手 `.tex` 溯源与独立分母（`G19 / G37 / G38 / G39`）**：
   - **`G19 / G37` 双侧有限样本切半孪生正对照**：凡涉及代理评测相关性衰减、统计判决规则或安全证书违约判据，必调 `tier1_harness.verify_g37_twin_positive_control(...)`（支持原始试次矩阵 `(K, M)` 无重叠随机切半孪生代理模式，以及参数化有限双侧预算 `(n_real, n_proxy)` 含 `crn_rho` 配对初始帧相关模式；严禁单侧 `n_proxy=inf`），确保实测第一类错误率 `empirical_false_reject_rate <= max_allowed_type1`（如 `alpha=2.5%` 时 `<= 4.0%`）；
   - **`G38` 外部公开表一手 `.tex` 溯源**：`data_public/*.json` 每条记录必含完整 7 键（`source_arxiv_id`、`source_table_or_fig`、`extracted_metric_col`、`is_authors_primary_method`、`n_real_provenance`、`n_proxy_rollouts`、`omitted_sibling_cols`）；若抽取的是原作者次要/初筛/消融列（`is_authors_primary_method=false`），正文与表格必须显式标注 `<System> (<SubMetric>)` 并引述原作者免责边界，严禁冠以主系统之名报崩溃；
   - **`G39` 独立真实数据单元分母 $M_{\mathrm{ind}}$**：含嵌套子集切片（如 `Full6/Top4`、`All9/NonZero`）或多代理共享同一真实结果向量时，摘要、结论与主表 headline 必须以**独立真实结果表数 $M_{\mathrm{ind}}$** 为主分母（派生切片单列敏感性），严禁相加凑分母或写 `"not double counting"`。

---

## 4. LaTeX 反粘连、Matplotlib 图例零遮挡、全表一次舍入与 120–150 DPI 目检（`G26 / G41`）

1. **LaTeX 数学短横反粘连（`G41-1`）**：
   - 在 `.tex` 数学模式 `$...$` / `\[...\]` 内表达倍率或数值区间时，**严禁裸写 `\times\text{--}` 或 `\times--`**（TeX 会将二元运算符 `\times` 与短横粘连排版为“乘以负数” `0.41 × –0.88×`）；
   - **正确写法**：用花括号隔离算符 **`$0.41{\times}\text{--}0.88{\times}$`**，或拆出数学模式 `$0.41\times$--$0.88\times$`（`audit_preflight.py` 内置正则自动扫描拦截）。
2. **Matplotlib 矢量图图例零遮挡像素检测（`G41-2`）**：
   - 所有论文绘图脚本（`build_figures.py` 等）在每张图 `savefig` 前，必须调用 `tier1_harness.check_matplotlib_legend_occlusion(fig)` 做像素级碰撞断言（多模态整页缩略图对局部图例盖住 1–2 个极端散点极易漏检）：
     ```python
     from experiments.common import tier1_harness

     occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
     assert occ["g41_zero_occlusion_ok"], f"G41 图例遮挡散点: {occ}"
     ```
3. **全 `\begin{tabular}` 单元格逐格一次舍入核验（`G41-3`）**：
   - `verify_manuscript_numbers.py` **严禁只写 20 行孤立字符串 `assert "+0.519" in tex` 包含检查**，必须解析 `.tex` 内全部 `\begin{tabular}...\end{tabular}` 的每一行每一列单元格，直接从原始结果 JSON 浮点数按该表显示精度做**一次四舍五入**逐格比对（严禁拿附录已舍入过的小数做二次舍入进位，防 `.6046 -> .605 -> .61` 二次进位误差）。
4. **120–150 DPI 逐页渲染视觉巡检（`G26`）与跨平台 LF 封版哈希**：
   - 编译出最终 `main.pdf` 后，必须用 PyMuPDF（`fitz`）或 `pdftoppm` 将**每一页**渲染为 `120–150 DPI` PNG 逐页目检：核查文字压线、子图标签越界、误差棒截断、`\resizebox` 缩至 `< 7pt`、图题定理/公式编号与正文错位；
   - 仓库已配 `.gitattributes` 文本 `LF` 归一，`lint_repo_hygiene.py` 对 `sealed_vault` 封版文本文件（`.tex / .json / .py / .md / .bib`）统一按规范 `LF` blob（`raw.replace(b"\r\n", b"\n")`）计算 SHA-256，确保 Windows 与 Linux 审计机哈希 100% 一致。

---

## 5. 双核串联封版标准工作流（先验真 `G17/G38`，再验同行站位 `G31/G32/G40`）

1. **Step 1 — 本地双自动化门禁清零**：
   ```bash
   python -X utf8 scripts/audit_preflight.py --strict experiments/<dir>   # 必须 0 ERROR，G5/G6/G8/G34/G40/G41 WARN 清零
   python -X utf8 scripts/lint_repo_hygiene.py --strict                   # 必须 0 FAIL
   ```
2. **Step 2 — 派发 `≥ 2` 路无共享上下文独立双盲法医红队（`G17 / G38`）**：
   - 并行启动 **至少 2 个 `Model="inherit"` 全新上下文独立审计子代理**；
   - **投喂白名单与黑名单**：**只准提供** `main.tex`、`main.pdf`、实验与绘图源码 `*.py / *.sh`、原始 `results/*.json`、`data_public/*.json`，并要求红队对所有外部引用表格直接下载拆包 **`https://arxiv.org/e-print/<id>` 一手 `.tex` 源码**核对主评测器与原作者免责声明（`G38`）；**严禁向红队投喂 `SUMMARY.md`、作者自评清单或任何辩护文档**；
   - 两路完整审计报告归档至 `docs/audits/`，所有 `P0 / P1` 缺陷彻底修复并复核全绿后，方可标记 `independent_red_team_passed: true`。
3. **Step 3 — 运行 `P-Accept` 同赛道锚定离线盲审（`G31 / G32 / G40`）**：
   ```bash
   python -X utf8 scripts/run_p_accept_gate.py evaluate experiments/<dir> --authorize-evaluate "<ID>@<SHA256>" \
     --venue <ICML|RSS|IROS> --year 2027 --track <main|position> --lang zh
   ```
   - **反偷工减料硬锁**：严禁孤立让单个 LLM 打 1–10 分自评；强制锚定目标顶会前一年同细分领域 **$K \ge 10$ 篇真录用论文**、**$M \ge 3$ 轮零泄漏随机混洗**、内页脱敏视觉审计、独立维度分叉、`A vs B` 与 `B vs A` 双向换位正反辩论（翻转计 `0.5` 平局消位置偏置）及反清晰度税（独立量化 `fatal_flaw_severity` 与 `champion_strength`），**未经用户明确授权严禁缩减 $K/M$ 或私传 `--allow-nonstandard-protocol`**；
   - **断点续跑推荐执行器（防服务端重启烧 Token）**：在 `host:subagent` 桥接模式下，推荐使用标准可续跑工作流 `scripts/p_accept_workflow.py`（底层核心库 `scripts/p_accept_subagent_runner.py`，通过 `run_workflow(ScriptPath=".../scripts/p_accept_workflow.py", Args={...})` 调用），按 `cache_key` 逐任务原子写 `<out_dir>/.p_accept_subagent/workflow_cache/done_<stage>/<hash>.json`，遇服务端重启自动跳过已完成任务无缝续跑。
   - **同赛道锚点占比与相似度校验（`G40`）**：必须显式传入 `--track position` 或 `--track main`（必要时加 `--strict-track`），严查同赛道录用锚点占比与 `mean_sim >= 0.20`，杜绝拿普通 Main Track 算法文代锚 Position/Benchmark 稿件导致录用率虚高；理性解读审稿噪声天花板（优秀稿件校准区间通常为 **`45%–75%`**）；
   - **人类 AC 视角与防过度补实验守则**：`P-Accept`（已内置人类 AC 校准规则）用于**查核核心硬漏洞（主基线公平性、协议/计时矛盾、过度夸大宣称）与同赛道站位**；严禁按完美主义检察官思维逐条照单全收去补 **100% 边角细节实验**、强行添加无实测背书的泛化外推，或把已剪裁好的高信噪比正文改回防御性认罪流水账。
   - **可选进阶复验与拍板推荐（非强制硬门禁，按需选用）**：
     1. **强对抗高分交叉池**：旗舰冲刺稿或常规盲审初评异常高分（如 `>85%`）时，可按需加跑 10 篇近期顶会 Oral/Spotlight 交叉参考池防止自我陶醉；
     2. **轻量跨模型硬漏洞复核**：高分封版前可做 1 轮克制的 Antigravity + Codex 互审问答，**明确限定只查数学/统计/协议硬漏洞与 Fig.1/Abstract 钩子锋利度，严禁引入边角消融**；
     3. **封版前通俗速览卡**：提交负责人最终拍板前，推荐附一页 `report-brief` 风格的中文通俗速览卡（核心主张、测试矩阵与实证覆盖），打破 8 页密排英文 PDF 的视觉疲劳，便于 1 分钟扫描实证薄弱点。
4. **Step 4 — 台账封版或解封返工（`scripts/ledger_cli.py`）**：
   - 双核全绿封版：`python -X utf8 scripts/ledger_cli.py update --id <ID> --level L5_SEALED --note "..."`；
   - 若已封版稿件在后续复审中暴露需补实验/改稿的硬伤，使用 `python -X utf8 scripts/ledger_cli.py update --id <ID> --level L3_REWORK --unseal --note "..."` 原子移出 `sealed_vault` 退回返工。
