# 红队审计门禁（Red-Team Audit Gates）

> 来源：2026-12-13 对 6 篇 ICML 2027 候选的独立红队审计（完整报告见 [`audits/2026-12-13_icml2027_red_team_report.md`](audits/2026-12-13_icml2027_red_team_report.md)）。
> 用途：补充 `PLAYBOOK.md §11–13` 与 `scripts/lint_repo_hygiene.py`。现有自查只验证“表格数字 = JSON 数字”，以下门禁验证“协议 = 代码、样本 = 独立、对比 = 公平、新颖性 = 截稿时仍成立”。


仓库现有的 `verify_*.py` / `lint_repo_hygiene.py` 都在检查 “表格数字 = JSON 数字” 和封版 SHA，这正是这次几乎所有问题都没被拦住的原因：**数字对得上，不代表协议、方法、样本和对比对得上**。另外，“L5 封版 + SHA 锁定” 在独立审计之前就生效，反而把错误锁死了。建议加下面这些门禁：

| # | 门禁 | 自动检查什么 | 本次拦截案例 |
|---|---|---|---|
| G1 | **论文常数 ↔ 运行配置** | 抽出 `main.tex` 里所有协议/超参常数（T、max_steps、step cap、s_max、分位数、seed、n_trials、显存），逐一断言等于结果 JSON 的 `args`/`config`/`preflight`；还要检查 `success && steps > 声明上限` 的条数 | VLA-02 ×6，CA-01 T=100/200 和显存 |
| G2 | **方法名 ↔ 实际执行分支** | 论文 Algorithm/Eq. 里每个方法名，必须映射到 runner 里实际被调用的分支和参数（AST/覆盖率），并标出 “公式常数只出现在废弃分支” 的情况 | VLA-02 Ada-Blend、Id-Jac |
| G3 | **JSON 全字段扫描** | 结果 JSON 里所有 `*_match/*_passed/*_exact/early_stop` 布尔字段，只要有 false，就禁止正文出现 “all/16/16” 这类全称表述 | W2-07 norm_stats 12/16 |
| G4 | **不许省略条件 / 子轴** | JSON 里的条件或子轴集合 ⊇ 论文表格列；被省略的条件必须在正文出现，或附敏感性区间 | BENCH-01 `sim_vis_only`，BENCH-04 Task B/C、GPT-5.4 |
| G5 | **选样排序键审查** | 子集/面板选择代码里，如果 `sorted(key=…)` 引用了结果类指标（flips、差值、τ），正文就禁止写 “pre-registered / non-cherry-picked” | CA-01，BENCH-04 |
| G6 | **样本独立性** | (a) 每个 seed 的 `unique(init_state_idx)` 数量；(b) 确定性策略跨 seed 必须逐局一致，否则报 “环境随机性没锁住” | VLA-06 |
| G7 | **分层显著性** | 凡是 pooled p<0.05，都强制输出每个骨干/套件自己的 n、W/L、p；各层 n 不相等时报警 | VLA-06 Table 3，CA-01 π0 |
| G8 | **基线公平** | 比较等效步长（LoRA α/r × lr 对比直接参数）、追踪分位数/H 的对称性、原论文关键机制是否保留（软掩码、BID 前向项）、同协议下是否漏跑强基线（TE） | W2-07 LoRA，VLA-02 PI-RTC/TE，VLA-06 BID |
| G9 | **算法 ↔ 实验映射** | Algorithm 框里的每个模式，至少要在一张真实基准主表里出现，否则标 Critical Gap | VLA-06 Adaptive-K |
| G10 | **定理健全性** | 对 “X→∞ 时 Y→1” 类命题在 {1e2, 1e4, 1e9} 和宽方差反例上做数值验证；正文写的 “N theorems” 要和实际数量一致；图标题里的定理编号要和正文一致；“定理 = 一行恒等式” 时要求降级为 Remark | BENCH-04 Prop 1，CA-01 编号 |
| G11 | **统计口径** | MDE 必须带功效项 z_{1−β}；N≤10 的 τ/r 必须附 CI 或精确置换 p；std 的 ddof 要标明；多重比较要做 Holm | BENCH-01，VLA-06 |
| G12 | **跨硬件/跨稿混用** | 同一句对比里引用的 JSON，`gpu_name`/机器必须一致；正文引用的每个文件必须在本稿声明的数据目录里 | VLA-02 5090/L40S，BENCH-01 引用 bench02 的 JSON |
| G13 | **编译期占位符扫描** | PDF 文本里出现 `Pending/ongoing/auto-populated`、`*.py`、`verified_*`、原始 label（`tab:`/`app:`）、整列 `--`、缺 Impact Statement、`icml2026` 时，直接拦截 | CA-01，BENCH-04，VLA-02 |
| G14 | **投稿前近 6 个月撞车复检**（加强现有 §13.8） | 立项时查过不够：封版前和截稿前 2 周各重跑一次；用 “本文 headline 结论的通用改写” 加 “同模型名 + 同模块名” 检索 arXiv **和 OpenReview 在审稿**；每篇至少保存 10 条检索日志；结果必须写进 `references.bib` 的对比矩阵 | W2-07 / 2609.34599，CA-01 / 2610.37196，VLA-02 / FreeBar |
| G15 | **思想来源** | 课题源自审稿意见或他人在审稿的，必须在正文致谢或说明；禁止把在审匿名稿当批判靶子 | CA-01 / 3bcr |
| G16 | **组合冲突** | 同一会议的多篇稿件，自动抽取 (骨干, 基准, 算子) 三元组上的结论方向，方向相反就报警；同 Track 稿件做标题/摘要/章节结构相似度检测；论文核心证据如果用了仓库自己禁用的资源，也要报警 | VLA-06×CA-01，BENCH-01×04，RoboDojo |
| G17 | **封版前独立红队** | “L5 封版 / SHA 锁定” 必须在一次**看不到任何自评文档**的独立审计（本次这种流程）通过之后才能执行；自评 agent 和审计 agent 不能共享上下文 | 全部六篇 |

> 根因：管线的自查都由同一套生成流程完成，检查的是 “自洽”（数字 = JSON），不是 “真实”（协议 = 代码，样本 = 独立，对比 = 公平，新颖 = 截稿时仍然成立）。G1–G6 和 G13 都可以写成脚本、零 GPU 跑；G14/G16/G17 需要流程强制。
