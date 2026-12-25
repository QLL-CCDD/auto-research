# 红队审计门禁（Red-Team Audit Gates · v4.0）

> **来源**：2026-12-13 两路独立红队审计（A：[`audits/2026-12-13_icml2027_red_team_report.md`](audits/2026-12-13_icml2027_red_team_report.md)；B：[`audits/2026-12-13_icml2027_red_team_report_b.md`](audits/2026-12-13_icml2027_red_team_report_b.md)；交叉：[`audits/2026-12-13_icml2027_cross_analysis.md`](audits/2026-12-13_icml2027_cross_analysis.md)）及 2026-12-14 `BENCH-01 ⊕ BENCH-04` 双路独立审计（[`audits/2026-12-14_bench04_position_dual_independent_audit.md`](audits/2026-12-14_bench04_position_dual_independent_audit.md)，新增 G37–G41）。
> **地位**：[`PLAYBOOK.md §14`](PLAYBOOK.md) 的条款清单。撞车查重与“爆炸提升/刷爆榜单”的操作细则见 [`NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`](NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md)。
> **根因一句话**：旧自查只验证“自洽”（表格数字 = JSON），没有验证“真实”（论文 = 代码、样本 = 独立、对比 = 公平、新颖性在截稿时仍成立）。

## 何时执行

统计判决、代理评测与跨论文数据复用可先填写[反例检查单](audits/2026-12-15_bench04_reaudit/checklist.md)。其中 G37 用独立重复的误拒区间区分超界、证据不足和受测范围内达标，G41 通过注入错误检查验证器的覆盖盲区。参见 [BENCH-04 的反例与复算](audits/2026-12-15_bench04_reaudit/README.md)。

| 节点 | 必过门禁 | 执行者 |
|---|---|---|
| 立项（0-GPU） | G14、G18（双路查重 `novelty_audit_log.json` stage=ideation + `run_p_accept_gate.py search-peers` 扫 5.7 万篇顶会录用库）、G22、G36（arXiv API 标题+任务域强核验）、G38（公开表一手 `.tex` 溯源）、G40（语料组合指纹查重）、**G42（反 1+1=2 具名靶子 + 目标顶会载体对齐 + `search-peers` 相似度预检）** | 立项 agent + 1 个独立检索 agent |
| 上卡前（Gate-A 代码审） | G1、G2、G5、G6、G8、G20、G21、G33（Adam 单位 RMS 步长同构）、G34（`.sh`↔`.py` 参数一致与首轮步长护栏）、G35（源码入库）、G37（统计检验双侧有限样本正对照） + `scripts/audit_preflight.py <dir>` 无 ERROR | 写代码的 agent 自查 + 审码 agent |
| 出结果后（自动探索终点） | G3、G4、G7、G11、G19、G24、G25（`audit_manifest.json`）、G35（负结果入 `FALS` 前必过 `G20` 排雷）、G39（独立数据单元分母）。按[结果审核](RESULT_REVIEW.md)复算并交卡，未核标明原因 | 实验 agent，再由另一个 agent 复核 |
| 用户点名要求写稿后 | [写作指南](PAPER_WRITING_AND_SEALING_GUIDE.md)及 G41（排版反粘连与全表单元格解析）。复用原始数据，论文新增数字也要核验 | 写作与复核分离 |
| 封版前 | 全部 G1–G43（含 G43 双向实证覆盖度核查）；G14/G40 重查（stage=freeze）；G17 独立红队验真（含拆一手 `.tex`） → G31/G40 `P-Accept` 同赛道锚定盲审验站位 | **不共享上下文**的红队 agent（≥2 路）+ 离线盲审插件 |
| 截稿前 14 天内 | G14 再查（stage=pre_deadline）、G13、G16 | 红队 agent |

“自动”一列：`P` = `scripts/audit_preflight.py` 会报，`L` = `scripts/lint_repo_hygiene.py` v4 会报，`—` = 需要人或 agent 判断。

## 门禁清单

| # | 门禁 | 检查什么 | 自动 | 本次拦截案例 |
|---|---|---|---|---|
| G1 | 论文常数 ↔ 运行配置 | 论文写的每个协议/超参常数（T、max_steps、step cap、s_max、分位数、seed、n_trials、显存）都要等于结果 JSON 的 `args`/`config`；`success && steps > 声明上限` 的条数为 0；manifest 数字必须能从 JSON 复算 | P（启发式 + manifest 复算） | VLA-02 220 vs 280、s_max 14 vs 10、p75 vs p90；CA-01 T=100 vs 200 |
| G2 | 方法名 ↔ 实际执行分支 | Algorithm/Eq. 里的每个方法名，映射到 runner 实际调用的分支与参数；公式常数只出现在废弃分支即报警 | — | VLA-02 Eq.5 来自 `ada_rtc_v2`；Id-Jac 实为 `vjp_steps=1`；5-call 探针未实现 |
| G3 | JSON 全字段扫描 | 结果 JSON 中 `*_match/*_passed/*_exact/*verified` 为 false 时，禁止正文写“all / 16/16 / 全部通过” | P | W2-07 norm_stats 实为 12/16 |
| G4 | 不许省略条件 / 子轴 | JSON 中的条件、子轴、裁判集合 ⊇ 论文表格；省略的必须在正文出现或给敏感性区间 | — | BENCH-01 隐 `sim_vis_only`；BENCH-04 14/44 轴、藏 GPT-5.4 与 Task B/C |
| G5 | 选样排序键 | 子集/面板选择代码的 `sorted(key=…)` 引用结果类指标（flips、SR、τ、差值）时，正文禁止写 pre-registered / non-cherry-picked | P | CA-01 按 `-flips` 选 16 任务（约 6.4× 富集） |
| G6 | 样本独立性 | 每个 seed 的 `unique(init_state_idx)`；确定性策略跨 seed 必须逐局一致；按簇做 bootstrap CI | P（模式扫描） | VLA-06 `inits[ep % len(inits)]`，K1_zero 换 seed 翻转 |
| G7 | 分层显著性 | pooled p<0.05 时，每个骨干/套件都要单独给出 n、W/L、p、CI；各层 n 不等要报警 | — | VLA-06 π0.5 无显著项；CA-01 π0 单独 p=0.0625 |
| G8 | 基线公平 | 等效步长（LoRA α/r × lr）、追踪分位数/H 的对称性、原论文关键机制是否保留、同协议是否漏跑强基线 | P（α/r） | W2-07 LoRA α/r=16；VLA-02 PI-RTC 软窗 1 步、移除 TE；VLA-06 BID 去前向项 |
| G9 | 算法 ↔ 实验映射 | Algorithm 框中的每个模式至少出现在一张真实基准主表里 | — | VLA-06 Adaptive-K 只在 2D 玩具上跑过 |
| G10 | 定理健全性 | “X→∞ 时 Y→1”类命题做数值反例（1e2/1e4/1e9 + 宽方差构型）；声称的定理数 = 实际数；图标题编号与正文一致；一行恒等式降级为 Remark | P（数量） | BENCH-04 Prop.1(1) 极限 <1；CA-01“prove four theorems”实为 3 个 |
| G11 | 统计口径 | MDE 带功效项 z_{1−β}；N≤10 的 τ/r 附 CI 或精确置换 p；标明 std 的 ddof；多重比较做 Holm；eRank 按 Roy–Vetterli 定义 | — | BENCH-01 MDE 低估约 51%、eRank 用 S² |
| G12 | 跨硬件 / 跨稿混用 | 同一句对比引用的 JSON 必须来自同一 GPU/精度/max_steps；正文引用的文件必须在本稿数据目录内 | — | VLA-02 5090 vs L40S；BENCH-01 引用 bench02 JSON |
| G13 | 编译期合规扫描（按目标会议适配） | PDF 中的 Pending/auto-populated/`*.py`/`verified_*`/原始 label/内部代号/本地路径；**ICML**：必含 `Impact Statement`、正文 ≤8 页、`icml2027.sty`；**RSS/CoRL**：正文 ≤8 页、官方双盲匿名模板；**IROS/ICRA**：IEEE `ieeeconf` 总长 ≤8 页（含参考文献，无内嵌长附录）+ 必附闭环操作补充视频 `Supplementary Video` | P | CA-01 占位段；BENCH-04 缺 Impact Statement、印出 `tab:` 与 `run_gateB`；VLA-02 `verified_vla02_stats.json` |
| G14 | 撞车复查四节点 | 立项、Gate-A、封版、截稿前 14 天各查一次；2026-12 前前置文献 HIGH 重叠必须引用并写 `delta_boundary`（2026-12 同期公开预印本 `arXiv:2612.*` 按钱磊拍板属独立并行同期工作，豁免强制引用且不牵制主线） | P / L | W2-07 ↔ 2609.34599；VLA-06 ↔ 2610.30735；CA-01 ↔ 2610.37196 |
| G15 | 思想来源 | 课题源自审稿意见/他人在审稿的，正文必须致谢；不得把在审匿名稿当批判靶子 | P（log 字段） | CA-01 ↔ Reviewer 3bcr |
| G16 | 组合冲突 | 同一会议多稿：抽取 (骨干, 基准, 算子) 结论方向，方向相反报警；同 Track 标题/结构相似度检测 | — | VLA-06 × CA-01（z=0、Medoid 结论相反）；BENCH-01 × 04 同模板 |
| G17 | 封版前独立红队 | `sealed_vault` 只收 `independent_red_team_passed=true` 且附 `red_team_report` 的稿件；红队不得看自评文档，且至少 2 路 | L | 5/5 原封版被击穿 |
| G18 | 双路查重取并集 | ≥2 个不共享上下文的检索 agent，合计 ≥10 条查询，覆盖去外壳改写、同模型同模块、headline 改写、OpenReview 在审 | P / L | 两路审计各漏掉了致命撞车 |
| G19 | 真值噪声衰减基线 | 论证“代理与真值排序不一致”时，必须附“完美代理 + 真值按实际 n 抽样”的 τ 零分布 | — | BENCH-01 / BENCH-04 头条论据 |
| G20 | 强基线崩塌三步归因 / KL 归约 | 基线崩到 <20% 或低于 SFT 时：扫 3 档 lr、归一 α/r、查 logprob/KL 是 sum 还是 mean（必须 sum） | P | W2-07 `.mean(dim=(1,2))`、LoRA 第 15 iter 崩溃 |
| G21 | 干净目录一键复现 | 临时目录 clone，不带 gitignore 的 data，跑每篇复现脚本；硬编码 `C:\Users\…` 即失败 | P（路径扫描） | BENCH-01 / BENCH-04 `data/` 被 gitignore、脚本含 Windows 路径 |
| G22 | 内部政策一致 | 论文核心证据用到仓库已禁用的资源（RoboDojo 等）即报警 | P（manifest） | BENCH-01 核心证据为 RoboDojo |
| G23 | 停用“迎合 LLM 审稿人”写法 | 不为高分堆定理/大词；Position 稿参考文献 ≥30 篇才可封版 | — | 多篇平凡恒等式定理；BENCH-01 仅 15 篇文献 |
| G24 | 爆炸提升暂挂（EXPLOSIVE_GAIN_HOLD） | ΔSR ≥ +20 pp、或相对 ≥2×、或基线 <20% 时，必须完成协议 §2.2 的 7 步排雷并记录，再由另一 agent 复核 | P / L | VLA-02 “+41.3 pp”来自被截断的 PI-RTC；CA-01 “Clone +37.5 pp”来自挑样；W2-07 “4.5× OOD”是 n=20 且任务 SFT 已见 |
| G25 | 饱和榜单护栏 | 基线 ≥85% 的榜单只能做非劣效护栏（95% CI 下界 > −2 pp），核心能力必须在 25–75% 分辨区的伴随基准上证明；禁止饱和强模型与低基线弱模型混池 | P / L | VLA-06 π0.5 LIBERO 94–98%、与 SmolVLA 不等量混池 |
| G26 | 图表视觉巡检 | 120 DPI 逐页渲染查看：文字压线、图例遮挡、误差棒越界、`\resizebox` 压到 <7pt、图标题编号错 | — | VLA-02 Fig.3b 遮挡；BENCH-04 Fig.4(a) 越界；CA-01 图题写 Theorem 4 |
| G27 | 零效应合成负对照与量尺链接 | 新评测协议/参考真值/谱诊断量（$N_{\text{eff}}$、MP 尖峰、斜率比 $\kappa$）必先在“零目标效应 + 同维 $N/M$ / 同平局截断 / 合理模型失拟”的 0-GPU 合成数据上测零分布；参考集须从训练池剔除（留一家族外预测 NLL/Brier）并用共同锚点链接量尺（Scale Linking）且报参考集分半噪声底 | — | BENCH-05 Sim A 无克隆 Rasch 上仍判 Oracle $p\approx 0$ 大胜（未对齐原点 + 参考集 $\subset$ 训练池）；Sim D $\rho=0$ 丢平局造出 $\kappa=1.29$（PR #1/#2） |
| G28 | 统计与相关量纲同构 | 严禁把原始响应相关（含公共题难度）、拟合残差相关（受和为零约束，零基线 $N_{\text{eff}}/N \approx (1+N/M)^{-1}$）与对战潜效用噪声相关（probit vs logit 链接不同）直接相比、相除算“衰减倍数”或宣称“跨生态统一常数”；`unknown/other` 兜底桶严禁当成同一亲缘家族赋权或计入同族正例 | — | BENCH-05 混用 0.440 原始相关、0.03–0.13 残差相关与 0.416 潜效用反推相关；RB2 把 64 个 `other` 当同一家族占正例对 42.9%（PR #1/#2） |
| G29 | 聚类推断单元与严格折内嵌套 CV | 检验单元须匹配估计自由度（跨模型校准按家族×题簇聚类重抽并重拟合，对战按模型对聚类，严禁把共享同一批 $\theta$/权重的 $M$ 道题或固定首层预测的逐票重抽当 iid 刷 $p=10^{-269}$）；两阶段/堆叠 CV 必须在每个外层训练折内独立重建内层 OOF 特征，严禁复用见过外测折标签的全局 OOF | — | BENCH-05 `run_irt_r2_kish_v3:164` 逐题 $t$ 检验伪重复；`run_arena_106k_full:260` 二层斜率复用全局 `oof_diff` 跨折泄漏（PR #1/#2） |
| G30 | 方法身份跨表锁定与禁伪“零超参” | 全文各表/图中的 `"Ours"` 必须锁定同一算法版本与同一默认配置（严禁表 1 拼 `v2`/原始值、表 2 放 `v3`）；含阈值/幂次/阻尼/轮数等设计常数的算法禁止称“零超参”，迭代法须附 $\|w^{t+1}-w^t\|_\infty$ 收敛判据、多初值测试与不动点反例核查（配合 G10），且开发期单步版、线性前身与平凡硬去重/Bonferroni 基线须同表同图全披露 | — | BENCH-05 Table 1 跨行拼 `v2` 与原始值、多代选幂次仍称零超参、固定 10 轮未收敛且 $12\times 800$ 反例存在 $\ge 3$ 个不动点、Fig.4 删去赢家 `Res_Hard_Dedup`（PR #1/#2） |
| G31 | 同行锚定盲审与反降级合规回执（`P-Accept`） | 严禁孤立让 LLM 给自家手稿打 1–10 分自封 `Strong Accept`（消除 2.31 分跨模型宽严差与归属感讨好畸变）；在 G1–G30 法医验真 `0 ERROR` 后，锚定目标顶会前一年 $K \ge 10$ 篇同领域真录用论文（内置 42 届 57,750 篇库：含 `ICML 2026` 6,341 篇、`RSS 2024–2026`、`IROS 2024–2025`、`CoRL 2024–2025`、`ICRA 2024–2025`）执行 $M \ge 3$ 轮零泄漏离线盲排，校验 `Protocol Compliance Receipt`（`compliant=true`） | P（`run_p_accept_gate.py`） | FALS-35 同源自评孤立打高分；P-Accept Exp 1A/1B 实证孤立打分跨模型差 2.31 分且暴露归属诱发显著双向畸变 |
| G32 | 反清晰度税与双向换位零位置偏置 | 审稿与内部盲评严禁把“排版好看的微增量换皮”判为 `champion`（分离 `fatal_flaw_severity` 一票否决风险与 `champion_strength` 力保强度）；所有成对比较（如对阵 `#2/#5/#8` 录用锚点）必须并发执行 `A vs B` 与 `B vs A` 双向正反辩护（Advocate + Skeptic），翻转计 0.5 平局以彻底消除顺序偏置 | P（`P-Accept` Stage A/C） | P-Accept v1 描述性摘要平滑掉硬伤，切为法医档案 + 双向换位对决后 AUC `0.718 → 0.822`、跨域 `0.529 → 0.804` |
| G33 | Adam 子空间/适配器有效步长同构（防 $\sqrt{D/k}\times$ 步长饥饿） | 在 Adam/AdamW 下对比不同维度的子空间/正交基/LoRA 时，严禁将单位 $L_2$ 范数正交列基 $Q \in \mathbb{R}^{D\times k}$（坐标 $\text{RMS}=1/\sqrt{D}$）与直接坐标参数（坐标 $\text{RMS}=1$）锁同一数值 LR；必须采用**单位坐标 RMS 基底（$Q \leftarrow Q\sqrt{D/k}$）**，或按实际每步策略 `approx_kl` / $\|\Delta\theta\|_{\text{RMS}}$ 对齐有效步长 | — | `W2-07` Step 2 `Span25`（25 维单位正交基）相对 568K `T-Table` 产生 **`150.8×`** 有效步长饥饿（PR #4） |
| G34 | 启动 `.sh`/队列 CLI ↔ `.py` 协议同构与首轮无 clip 护栏 | 上卡审码必须同时审查 `.sh` 包装器与队列实际 CLI 参数，确保 `max_steps`、`num_iters`、LR 档数与 `.py` 协议 100% 一致；PPO/GRPO 的 `_ep=0` 恒有 `ratio=1.0` 不受 clip 与 `target_kl` 约束，禁止拿 15 轮短扫选出的大常数 LR 裸跑 80 轮而不配余弦退火或每轮 KL 自适应步长 | — | `W2-07` `P114` `.sh` 硬编码 `100` 步/`15` 轮/2 档 LR 抵触 `P110` `200` 步协议，且 `_ep=0` 无刹车（PR #4） |
| G35 | 禁活跃幽灵目录、禁删生成源码与负结果 `FALS` 反向排雷 | ① 活跃课题绑定的物理目录必须真实存在且核心脚本/`novelty_audit_log.json` 入 Git 追踪（`lint_repo_hygiene.py` 显式告警）；② 严禁保留结果 JSON 却删除生成它的 `.py` 脚本；③ 任何“全员崩到 0%”的负结果在升格为封杀后续方向的 `FALS` 定律前，必须先过同等 `G20` Bug 排雷 | L（目录核查） | `W2-14` 主分支缺目录被旧 `is_dir()` 静默跳过；`W2-09` 删 `run_p97.py`；`W2-12 FALS-31` 受 `.mean()` 污染被误引为必崩定律（PR #4） |
| G36 | 引文真实标题与所属任务域 API 强校验 | 所有写入查重日志、台账或手稿的近邻论文，必须经官方 arXiv API 同时校验**精确标题**（禁杜撰别名）与**摘要真实任务域**（禁把纯文生图/纯文本工作误标为机器人基线） | P（`verify_arxiv.py`） | `REF-08` 把文生图 DPO `2610.04980` 误归为机器人 RL 近邻；`2605.28803 HoloQ-VLA` 被误记为 `Ω-QVLA`（PR #4） |
| G37 | 统计检验双侧有限样本正对照（Type-I 校准） | 凡提出或使用统计判决规则/零包络判别“失效/显著”的稿件，`--unit_test` 必须包含**无偏完美代理/孪生正对照**：同时计入真实端 $n_{\mathrm{real}}$ 与代理端实际 $N_{\mathrm{proxy}}$ 的双侧有限采样方差（及 CRN 配对结构），并在原始试次矩阵切半（或独立噪声重跑的 twin target）上记录退化、有效和总次数。固定误拒上限，条件与全样本区间上界均达标且坏代理检出下界达标才允许放行（`g37_release_ok`）；单侧 $N_u{=}\infty$ 未校准检验一律 `NO_GO` | P（`--unit_test` 断言） | `BENCH-04 P0-1`：forward oracle null 忽略有限代理方差，切半孪生代理误杀率 15%–42%、`WorldGym` $N_u{=}10$ 误杀率 83.3%，`Gate P2` 双样本校准后 13/15 掉至 9/15（PR #5） |
| G38 | 外部公开数据一手 `.tex` 溯源与主评测器保真 | 转录他人论文表格（如 `data_public/*.json`）时，每条数据必须记录 `source_arxiv_id`、`source_table_or_fig`、`extracted_metric_col`、`is_authors_primary_method`、`n_real_provenance`（明文 vs 步长反推）、`n_proxy_rollouts` 、`n_real`、`truth_group` 与 `omitted_sibling_cols`（[逐面板格式](BATCH.md)）；独立红队必须直接拉取 `arxiv.org/e-print/<id>` 一手源码核对，严禁把原作者已免责的次要/初筛指标冠以主系统之名报崩溃 | —（红队拆 `.tex` + Schema） | `BENCH-04 P0-2`：抽取 `WorldEval` §4.3 明文免责的附录 `FID` 初筛列（非 `Gemini-2.0` 主评测器 $r{=}0.942$）却写成 `WorldEval` 崩溃；`Ctrl-World` 漏报同表 `IF` 列与反推 $n{=}20$（PR #5） |
| G39 | 独立数据单元分母与防伪重复 | 含嵌套子集切片（`Full6/Top4`、`All9/NonZero`、`51/Close34`）或多代理共享同一真实结果向量的元审计，摘要、结论与主表 headline 必须以**独立真实结果表数 $M_{\mathrm{ind}}$** 为主分母（派生切片单列敏感性），严禁把相关切片直接相加凑总分母或跨相关面板套独立 Holm-FWER，更禁止声称 `"not double counting"` | — / L | `BENCH-04 P1-2`：37 个面板背后仅约 12 组独立真实结果向量（PR #5） |
| G40 | 封版查重阶段硬锁、语料组合指纹与 `P-Accept` 同赛道锚定 | ① 拟入 `L5` / `sealed_vault` 的条目，`novelty_audit_log.json` 的 `stage` 必须已刷新至 `freeze` 或 `pre_deadline`（停在 `gateA` 严禁封版）；② 元审计/基准论文查重必须加搜“3 个以上被审基准名组合指纹”（如 `"WorldGym" "SIMPLER" "Ctrl-World"`）；③ Position Track 投稿跑 `P-Accept` 必须使用同赛道 Position/Benchmark 录用锚点（若用普通技术文代锚必须标红跨赛道虚高风险并下调校准） | L / P | `BENCH-04 P1-1`：查重停在 `gateA` 漏检早两周上线的同语料论文 `Viola 2611.41627`；`P-Accept` 用 10 篇普通技术文代锚虚高至 71.6%（PR #5） |
| G41 | LaTeX 数学短横反粘连、图例零遮挡与全表逐格校验 | ① `.tex` 数学模式内禁止裸写 `\times\text{--}`（须加花括号 `{\times}\text{--}`，防渲染成“乘以负数” `× –0.88`）；② 矢量图图例/注释框严禁覆盖任何真实散点或折线（尤其是极端值点）；③ `verify_manuscript_numbers.py` 必须解析全部 `\begin{tabular}` 单元格对 JSON 原始值做一次舍入校验（禁从附录二次进位） | P（`G41` 正则）+ — | `BENCH-04 P1-10 & P2-1`：Fig 3a 图例遮死 `SimplerEnv VM` $\tau{=}0, 0.333$ 两点；全文 10+ 处 `0.41 × –0.88×`；Table 3 `.6046 -> .61` 二次舍入（PR #5） |
| G42 | 反“1+1=2 常识/自造沙箱”与目标顶会载体对齐（按题型分治） | ① 仅 `diagnostic/benchmark/analysis/phenomenon` 类课题须在 `scope.json` 具名列出 **≥2 条**被直接推翻或修正的已发表论文(arXiv/顶会ID)或公开榜单结论（`overturned_targets`）并附 1 句 0-GPU 反常识预验尸（`premortem_triviality`），**方法创新题聚焦“真实瓶颈 + 强基线缺口”，不硬逼凑推翻靶子**；② 目标为纯 ML 顶会（`ICML/NeurIPS/ICLR` 非 Position）须含真实学习型模型与公开基准（纯力学/数值求解器改挂对口出口）；③ 立项 `search-peers` 均相似度 `<0.15` 须显式说明或调整出口（0 额外模型调用，不提前触发 P4/P5 模拟审稿） | P（`make_evidence.py check` + `core_claim_review.py`） | `NV10-04 (DIS)`：全篇 0 个 ML 模型、0 篇被推翻已发表论文、`search-peers mean_sim=0.103`，虽 Clarity 90%/Methodology 77%、300 项数字零误差，仍被 `P-Accept` 判 `0.6%` Reject（2026-12-23） |
| G43 | 实证覆盖度与避免过于局部（Confirm/封版前双向护栏） | 与“防过度防御”互补，防研究实证过于局部、测试量偏薄（不适用于探索期，不适用项可说明理由豁免）：① **模型多样性（Advisory 软建议，严禁设死线）**：涉及预训练 VLM/LLM/世界模型/骨干的主张，算力与开源权重允许时建议覆盖多个独立模型家族/架构，但**不设固定模型数量硬死线**；须如实区分“有效非塌缩模型”与“零样本直接塌缩下限”，严禁拿塌缩模型充数；② **差异化任务覆盖**：核心 GPU 实证避免仅停留在 1 个最简单物体任务（如仅 `Lift`），尽量在 **≥2 个机理有实质差异的任务或难度阶梯**上验证，排查跨任务失效或偏差翻转；③ **核心设定稳健性对照**：结论依赖帧数/Prompt/关键推理设定时，主模型补 **≥1 组低成本稳健性对照**；④ **现成冻结神经载体实测**：主张覆盖学习型世界模型或神经代理且盘上已有成熟开源冻结权重（约 1–2 GPUh 零微调前向可测，不碰 `3B+` 训练红线）时，优先补齐 **≥1 组真实冻结神经载体**端到端实测 | —（Confirm / 封版前权威度体检；① 为软建议披露核查，非硬阻断死线） | `BENCH-04 (CertSplit)`：早期仅 1 个有效 8B VLM + 1 个 100% 塌缩 0.5B 模型、单测 `Wide-Lift` 且未跑盘上现成 `DINO-WM`；补 ~3.5 GPUh 前向实验后挖出跨任务符号反转 `+21.1pp -> -55.5pp`、三门正交与 `DINO-WM` 双向验证（2026-12-24） |

## 使用方式

```bash
python scripts/audit_preflight.py experiments/<dir>                              # 单篇法医预检（ERROR 必须清零）
python scripts/audit_preflight.py --active                                       # 台账中所有活跃条目
python scripts/lint_repo_hygiene.py                                              # 仓库卫生 + Check 10/11（novelty log / manifest）
python scripts/lint_repo_hygiene.py --strict                                     # 宽限期后 / 封版前必须用 strict
python scripts/run_p_accept_gate.py search-peers experiments/<dir> --venue ICML  # 立项/写稿检索 ICML 2026 真录用同领域论文
python scripts/run_p_accept_gate.py evaluate experiments/<dir> --venue ICML      # 封版前先过 preflight 再跑 P-Accept 盲审
```

> **预检通过不等于可以封版**：`audit_preflight.py` 只能发现机器可查的问题。G2、G4、G7、G9、G16、G19 这类判断题，必须由独立红队完成（G17）。
