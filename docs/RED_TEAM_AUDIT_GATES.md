# 红队审计门禁（Red-Team Audit Gates · v4.0）

> **来源**：2026-12-13 两路独立红队审计（A：[`audits/2026-12-13_icml2027_red_team_report.md`](audits/2026-12-13_icml2027_red_team_report.md)；B：[`audits/2026-12-13_icml2027_red_team_report_b.md`](audits/2026-12-13_icml2027_red_team_report_b.md)；交叉：[`audits/2026-12-13_icml2027_cross_analysis.md`](audits/2026-12-13_icml2027_cross_analysis.md)）。当时 5 篇“SAC 绿灯封版”稿件全部被击穿（FALS-32~35）。
> **地位**：[`PLAYBOOK.md §14`](PLAYBOOK.md) 的条款清单。撞车查重与“爆炸提升/刷爆榜单”的操作细则见 [`NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`](NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md)。
> **根因一句话**：旧自查只验证“自洽”（表格数字 = JSON），没有验证“真实”（论文 = 代码、样本 = 独立、对比 = 公平、新颖性在截稿时仍成立）。

## 何时执行

| 节点 | 必过门禁 | 执行者 |
|---|---|---|
| 立项（0-GPU） | G14、G18（双路查重 `novelty_audit_log.json` stage=ideation）、G22 | 立项 agent + 1 个独立检索 agent |
| 上卡前（Gate-A 代码审） | G1、G2、G5、G6、G8、G20、G21 + `scripts/audit_preflight.py <dir>` 无 ERROR | 写代码的 agent 自查 + 审码 agent |
| 出结果后、写稿前 | G3、G4、G7、G11、G19、G24、G25（`audit_manifest.json`） | 实验 agent，再由另一个 agent 复核 |
| 封版前 | 全部 G1–G26；G14 重查（stage=freeze）；G17 独立红队 | **不共享上下文**的红队 agent（至少 2 路） |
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
| G13 | 编译期合规扫描 | PDF 中的 Pending/auto-populated/`*.py`/`verified_*`/原始 label/内部代号/本地路径；缺 Impact Statement；正文 >8 页；旧年份 sty | P | CA-01 占位段；BENCH-04 缺 Impact Statement、印出 `tab:` 与 `run_gateB`；VLA-02 `verified_vla02_stats.json` |
| G14 | 撞车复查四节点 | 立项、Gate-A、封版、截稿前 14 天各查一次；HIGH 重叠必须引用并写 `delta_boundary` | P / L | W2-07 ↔ 2609.34599；VLA-06 ↔ 2610.30735；CA-01 ↔ 2610.37196 |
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

## 使用方式

```bash
python scripts/audit_preflight.py experiments/<dir>          # 单篇法医预检（ERROR 必须清零）
python scripts/audit_preflight.py --active                   # 台账中所有活跃条目
python scripts/lint_repo_hygiene.py                          # 仓库卫生 + Check 10/11（novelty log / manifest）
python scripts/lint_repo_hygiene.py --strict                 # 宽限期后 / 封版前必须用 strict
```

> **预检通过不等于可以封版**：`audit_preflight.py` 只能发现机器可查的问题。G2、G4、G7、G9、G16、G19 这类判断题，必须由独立红队完成（G17）。
