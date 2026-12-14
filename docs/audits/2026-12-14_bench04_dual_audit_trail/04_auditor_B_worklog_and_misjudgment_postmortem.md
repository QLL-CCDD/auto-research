# 审计 B（`g1` 独立会话 `c-2511b2b03ae97d3556ba041898603c22`）全过程时间线工作日志与误判复盘

> **审计对象**：`QLL-CCDD/auto-research@main`（封版提交 `65bb5f2` / `fed3078`），`experiments/bench04_wm_evaluator_audit/`（`BENCH-01 ⊕ BENCH-04` 合并 ICML 2027 Position Paper Track 投稿包）  
> **运行环境**：调度机 `g1`（GCP 2 核 Linux，无本地 `numpy/scipy`、含 `poppler-utils/pdftotext` 与 `gh-qll`） + 算力机 `autodl-ql-2`（钱磊专属环境 `/root/miniconda3/envs/sim311/bin/python`，全程设 `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` 跑 0-GPU 单线程 CPU 复算）  
> **记录原则**：按真实 UTC 时间戳记录每一步操作、跑过的命令、走错的弯路、首轮盲审的真实误判原因（为何初判 `CONDITIONAL_GO` / `P0=0`，低估了 `P0-1` 并漏检了 `P0-2`）以及交叉复核后的纠偏过程，供后续任务返工与管线升级复盘。

---

## 一、分阶段真实执行时间线（UTC，2026-12-14）

### 阶段 1：盲审物理隔离建仓与原始产物拉取（`13:28:18Z – 13:30:38Z`）
- **`13:28:18Z`**：收到首条盲审指令（当时模板中的交付路径仍为占位符 `<填入另一台机器上的目录路径，例如 ./bench04_wm_evaluator_audit>`，且严令禁止读取任何自评总结或旧红队报告）。
- **`13:28:28Z – 13:29:03Z`**：读取 `auto-research/SKILL.md`，用 `GH_CONFIG_DIR=/home/dk/.config/gh-qll gh api` 检索 `QLL-CCDD/auto-research` 的 `main` 目录树与最近 5 条提交（确认封版提交 `fed3078` / `65bb5f2` 位于 `experiments/bench04_wm_evaluator_audit/`）。
- **`13:29:11Z`**：为从物理层面杜绝先入为主，使用 `git clone --filter=blob:none --no-checkout --depth 1` 建空工作树 `repo_sparse`，**仅检出**原始手稿、代码与数据文件（`manuscript_icml2027_position/{main.pdf, main.tex, references.bib, build_figures.py, figures/*}`、`run_position_gateP1_unified_audit.py`、`run_position_gateP2_confounder_free_ppi.py`、`data_public/public_proxy_panels.json`、`results/position_gateP1_unified_audit.json`、`results/position_gateP2_confounder_free_ppi.json`、`novelty_audit_log.json`、`wm_evalcard/*`）拷入独立目录 `audit_bench04/`，**物理不检出** `redteam_audit_signoff.md`、`SUBMISSION_AUDIT_AND_REBUTTAL.md` 与 `p_accept_review/*`。
- **`13:29:48Z`**：在 `g1` 上运行 `pdfinfo` 与 `pdftoppm -png -r 150` 将 `main.pdf` 全部 15 页渲染为高清 PNG（`page-01.png`–`page-15.png`）。

### 阶段 2：全文源码、排版目检与跨机 CPU 复算排障（`13:30:38Z – 13:40:12Z`）
- **`13:30:38Z – 13:32:50Z`**：完整通读 `main.tex`（618 行）、`references.bib`、`build_figures.py`、`run_position_gateP1_unified_audit.py`、`run_position_gateP2_confounder_free_ppi.py`、`data_public/public_proxy_panels.json`、`wm_evalcard/auditor.py`、`novelty_audit_log.json`，并逐页目检全部 15 张渲染图 `page-01.png`–`page-15.png`。
  - **目检直接捕获两项原红队与 `P-Accept` 均漏掉的显著视觉/排版缺陷**：
    1. `page-05.png`（正文 Figure 3a，对应 `fig4_failure_taxonomy_and_protocol.pdf`）：左下角不透明图例框压在底行 `SimplerEnv VM (10 panels)` 上，把 $\tau=0.000$（`Pick Coke Can Top4`）与 $\tau=+0.333$（`Close Drawer Top4`）两个绿色数据点彻底遮死；
    2. `page-07/08/14/15.png`：`main.tex` 中 10 余处 `$0.41\times\text{--}0.88\times$` 等公式因 TeX 二元运算符间距被渲染成 `0.41 × –0.88×`（视觉等同于“乘以负数”）；另检出 `page-03.png` Fig 1b 右下注释框压蓝色折线、`page-08.png` Fig 4b 图例压 `y=1.0` 基准线、`Impact Statement` 在第 8 页末尾仅排 4 行后跨页断段。
- **`13:32:54Z – 13:37:55Z`（走弯路 #1：本地缺科学计算包与首台远端 SSH 超时）**：
  - 编写首版全量独立复算脚本 `forensic_audit_verify.py`（一次性覆盖 SHA-256、`Gate P1` 重跑比对、37 面板与 19 非嵌套面板重算、`SimplerEnv` Top-4 核查、`WorldGym` 17-task $K=3$ 逐任务 $df=2$ vs 跨任务池化 $df=34$ 重算、Prop 1/2 闭式验算、`Gate P2` 从 `24×128` 原始二值矩阵重算 75 条固定种子子管线、跨策略种子难度 SD 比值 `1.30x–1.76x`、`Top-12` `NaiveSim` vs `real_target_gt` vs `self` 重选、`Can@n=10` `valid_reps=198/200` 的 `B=0` 丢弃核查）。
  - 在 `g1` 试跑报错 `ModuleNotFoundError: No module named 'scipy'`（且 `g1` 严禁跑数值计算）。
  - `13:35:23Z` 首次尝试 `ssh autodl-ql`，连接卡住超时（后台 `task-71`，后用 `manage_task` 终止）；`13:36:53Z` 改测 `ssh autodl-ql-2`（`/root/miniconda3/envs/sim311/bin/python`），秒通（`numpy 2.2.6, scipy 1.15.3`）。
  - `13:37:55Z` 将 `audit_bench04` 核心文件与 `forensic_audit_verify.py` 流式打包送至 `autodl-ql-2` `/tmp` 单线程纯 CPU 执行（跑 `Gate P1 --unit_test`、`Gate P2 --unit_test`、`Gate P1` 全量重跑、`build_figures.py` 与 `forensic_audit_verify.py`）。
- **`13:35:53Z – 13:39:52Z`（联网文献核查——此处埋下漏检 Viola `2611.41627` 的盲区）**：
  - 并行发起 15 轮 `search_web`，逐一核实 `references.bib` 中的高风险条目（`ICLR 2027 #50440`、`RAVEL 2611.01139`、`Li & Ni 2610.38015`、`SureSim 2510.04354`、`SCAPE 2608.19425`、`dWorldEval 2604.22152`、`WorldArena 2.0 2605.17912`、`Vandergrift ICML 2026`、`OpenReview J2Yg9vJcYb` 等），查出 `J2Yg9vJcYb` 已实名发表于 TMLR 2026（Agrahari & Joji），以及本文未引经典 **Noise Ceiling**（Spearman 1904; Nili 2014; Schrimpf 2018）和计量排序推断（Mogstad 2024）。
  - **当时的检索失误**：检索词围绕“手稿已引文献查真”和“统计概念溯源（noise ceiling + rank correlation）”展开，**没有按“被审数据集组合指纹”（如 `"WorldGym" "SIMPLER" "Ctrl-World" "MMRV" "regret"`）去搜 2026 年 11–12 月新上线的 arXiv**，因此漏掉了 2026-11-30 上线的 `Viola (arXiv:2611.41627)`。

### 阶段 3：追加预检脚本核验、表格全格扫描排错与首轮报告产出（`13:40:12Z – 13:56:05Z`）
- **`13:40:12Z – 13:42:43Z`（走弯路 #2：稀疏检出路径错与 CRLF/LF 哈希定位）**：
  - 收到钱磊补充的 5 步详细审计清单（含仓库 SHA-256 前缀、`verify_manuscript_numbers.py`、`scripts/audit_preflight.py` 及 Step 5 对照要求）。
  - `13:40:45Z` 在 `repo_sparse` 执行 `git checkout HEAD -- MASTER_IDEA_LEDGER.md` 报错 `pathspec did not match`（文件实际在 `docs/ideas/` 下）；修正后检出 `verify_manuscript_numbers.py`、`audit_manifest.json`、`scripts/audit_preflight.py`、`scripts/lint_repo_hygiene.py`。
  - 发现 Git 检出的 `main.tex` SHA-256 为 `19ed0035...`、`position_gateP1_unified_audit.json` 为 `a2d5a203...`，与提示中的 `b0b9740b...` / `775cbd9b...` 不一致；立即写单行 Python 将 `\n` 替换为 `\r\n` 后重算哈希，**逐位吻合 `b0b9740bbbd95ac9...` 与 `775cbd9b3ed0e65c...`**，并实测 `lint_repo_hygiene.py:check_sealed_vault` 在 Linux 下直接报 `[Check 1] SHA-256 mismatch for BENCH-04 TEX` 错误。
  - 在 `g1` 上运行 `verify_manuscript_numbers.py`（`21/21 PASS`）与 `scripts/audit_preflight.py`（`0 ERROR / 1 WARN`，`WARN` 为遗留 `results/gateA_wm_audit.json`）。
- **`13:43:10Z – 13:47:48Z`（走弯路 #3：`forensic_audit_verify.py` 第 6 节正则多匹配 1 行与 `scan_tables.py` 两次 `$` 解析报错）**：
  - `autodl-ql-2` 任务返回（`steps/98/output.txt`）：第 1–5 节全部跑通（75 个固定种子子管线 100% 逐位复现、检出 `WorldGym` 池化 `df=34` 使 `Bin(10)` 从 `p=0.0411 ENV` 翻转为 `p=0.0123 FAIL`、检出 `Can@n=10` `valid_reps=198/200`、检出 `s_0` 跨种子 SD 比值 `1.30x/1.66x/1.76x`、检出 `Top-12` 按 `real_target_gt` 重选后 `Can|ObsPert` 从 `+.831` 跌至 `+.626`），但在第 6 节第 275 行因过滤条件过宽匹配到 38 行触发 `AssertionError: Expected 37 rows in Table 4, found 38`。
  - 随即在 `g1` 独立编写 `scan_tables.py`（改用 `re.match(r"^\s*\d+\s*&", ln)` 并同时扫描 Table 4 全部 37 行、Table 5 全部 15 行、Table 3 全部 8 行）。首跑在 `$10.2$` 与 `$.159$` 处因未剥离 `$` 触发两次 `ValueError`，两轮 `sed` 修复后于 `13:47:47Z` 全表扫通，抓出 **Table 3 末行 `Lift | ActPert` 的 $r=0.6046$ 被从附录 `.605` 二次进位错写为 `.61`**（以及 Table 4 第 25 行 `0.7845 -> +0.785` 四舍五入 vs 银行家舍入差异）。
- **`13:47:49Z – 13:56:05Z`**：
  - 在独立结论与缺陷清单全部锁定后，首次检出并阅读 `redteam_audit_signoff.md` 与 `p_accept_review/p_accept_icml2027_zh.md`（发现 `P-Accept` 10 篇锚点论文全为 ICML 2026 Main Track 普通技术论文、0 篇 Position Paper，虚高约 10–15 pp）。
  - `13:52:07Z` 发布首轮 6 节盲审报告（初判 **`CONDITIONAL_GO`，`P0=0 / P1=6 / P2=5`，`Borderline Accept` `52%–58%`**）；`13:56:05Z` 应钱磊要求发布量化评分卡（ICML 6 分制 `4.00/6.00 [5,4,4,3]`，10 分制 `6.1/10`，百分制 `81/100`）。

---

## 二、首轮盲审的核心误判深度复盘（为什么最初给了 `CONDITIONAL_GO / P0=0`，错在哪里？）

`14:20:48Z` 收到另一路独立审计 `shenhe`（审计 A，`Borderline Reject, P0=2`）的对账函与 3 个正对照脚本后，我立即在 `autodl-ql-2` 实跑其脚本、自编 `two_sample_reaudit.py` 测试 `Gate P2` 自身，并拉取 5 篇原论文官方 arXiv `.tex` 源码逐行核实。事实证明，**我首轮的 `CONDITIONAL_GO / P0=0` 存在两处严重判断失误**：

### 误判 1：看出了 Check 1 忽略有限代理预算 $N_u$ 的公式缺陷，却没跑“孪生正对照”也没查原论文真实 $N_u$，把致命 `P0-1` 轻判成了“10 秒 CPU 可修的 `P1-2`”
- **我首轮做对了什么、漏了什么**：
  - 我在首轮读代码时**已经敏锐发现了** `simulate_oracle_null`（`P1:224-248`）假设 $S_k \equiv \tilde{p}_k$（$N_u \to \infty$），并在首轮报告中写进了 `P1-2`、Skeptic 致命攻击 #2 和尖锐问题 #2（明确指出它对 $N_u=10\text{--}20$ 的慢速扩散视频世界模型有反保守过拒偏差，建议改成双侧 `Bin(N_u, p)/N_u`）。
  - **但我犯了三个致命的“手懒/想当然”错误**：
    1. **没有动手跑一个完美代理正对照（Positive Control）**：当时 `Gate P2` 的 `24×128` 原始二值矩阵就在我手里，我写了 336 行 `forensic_audit_verify.py` 去核对作者的 75 个随机种子管线是否“代码 = JSON = 论文逐位一致”，却没有花 10 行代码把 `real_mat` 对半切开喂给 `oracle_null_deattenuation` 看看完美代理的误报率是多少！直到跑了审计 A 的 `twin_splithalf.py`（误杀率 **15%–42%** vs 名义 **2.5%**）和 `finite_Nu_param.py`（`WorldGym` $N_u=n=10$ 误杀率 **83.3%**，`Ctrl-World` $N_u=n=20$ 误杀率 **44.7%**），才看到第一类错误已经崩盘到完全不可解读的程度。
    2. **忽略了 `Gate P2` 自身也是有限 $N_u=128$**：我首轮以为有限 $N_u$ 只影响 `Gate P1` 里的部分视频世界模型，没意识到 `Gate P2` 的 5 个 MuJoCo 代理同样只跑了 $N_u=128$ 次，而 `P2:819` 却调用单样本 $N_u=\infty$ 零分布去判 `@128` 真值！后来我写 `two_sample_reaudit.py` 一跑，仅补上 `Gate P2` 自己真实的 $N_u=128$ 双样本方差，**13/15 个 `@128 FAIL` 当场掉到 9/15（4 格直接翻转为 `ENV`）**，连带证明那 4 格在 $n=10$ 检出率 ~7.5% 纯属正常噪声，作者把它们算进分母直接虚抬了 `75.9%` 的头条掩盖率！
    3. **被仓库过往“查假账”思维定势误导**：前一天（12-13）仓库 v3.6 爆雷的论文主要是“代码参数 ≠ 论文公式 / 挑题 / 跨环境种子泄漏”。看到这篇 `BENCH-04` 的 75 条管线和 630+ 个表格数字几乎 100% 逐位诚实复现、零代码造假，我就产生了宽容心理，把统计检验本身的校准失效当成了“小修补表即可守住的 `P1`”。**教训：代码与论文 100% 自洽 $\neq$ 统计检验本身有效；核心检验工具未过第一类错误正对照，一律是 `P0`。**

### 误判 2：把仓内 `data_public/public_proxy_panels.json` 当成了可信源，首轮未拆 `WorldEval` 原论文 `.tex`，漏检了靶标错位 `P0-2`
- **我首轮错在哪里**：
  - 我在首轮读 `public_proxy_panels.json` 和 `P1:819-823` 时看到了 `neg_fid`，甚至在首轮报告第 4 节写了句 *“`WorldEval`（`-FID` 连续特征均值）不受二项噪声影响”*——说明我明明知道代码算的是 `-FID`，**却轻信了 `public_proxy_panels.json` 把它标作 `WorldEval` 代表性面板的做法，没有去下载 `arXiv:2505.19017` 原文核查 `-FID` 在 `WorldEval` 论文里的真实地位**！
  - `14:21:15Z` 拆开 `2505.19017` 官方 `.tex` 后真相一目了然：`WorldEval` 的主评测器是 `Policy2Vec + Gemini-2.0` 视频成功判定器（主表 Table 1 平均 $r=0.942$），而 `neurips_2025.tex:335` 第 4.3 节末段**原作者自己已经白纸黑字声明 FID 只是简单任务初筛廉价指标、在复杂任务 Table Bussing 上相关性显著下降应改用 Gemini-2.0**！`BENCH-04` 拿原作者已免责的附录初筛指标当作 `WorldEval` 系统本身批判为“坍缩到 $\tau=0.000$”，属于绝对的 `P0` 硬伤。

---

## 三、阶段 4：双路交叉实证、补充原论文 `.tex` 铁证与归档 PR（`14:20:48Z – 14:36:05Z`）

- **`14:21:15Z – 14:23:57Z`**：
  1. 在 `autodl-ql-2` 上实跑审计 A 发来的 `twin_splithalf.py`、`twin_detn_matched.py`、`finite_Nu_param.py`，逐行复现其全部数字；
  2. 编写并实跑 `two_sample_reaudit.py`，量化证实 `Gate P2` 自身在双样本 $N_u=128$（及有放回独立 twin-bootstrap）下 `@128 FAIL` 从 `13/15` 降至 `9/15`（`Square|ActPert`、`Can|ObsPert`、`Can|Obs+Act`、`Lift|ObsPert` 四格翻转为 `ENV`）；
  3. 直接从 `arxiv.org/e-print/` 拉取并拆包 `2505.19017 (WorldEval)`、`2506.00613 (WorldGym)`、`2510.10125 (Ctrl-World)`、`2605.17912 (WorldArena 2.0)` 与 `2611.41627 (Viola)` 的官方 `.tex` 源码，锁定三条关键一手证据：
     - `WorldGym`（`experiment.tex:49`）与 `Ctrl-World`（`sec/3Exp.tex:169`）确为 **1:1 初始帧配对 rollout（$N_u = n_{\mathrm{real}}$）**，彻底封死“代理 $N_u$ 很大”的辩护退路；
     - `WorldEval` `neurips_2025.tex:335` 原文对 `Table Busing` 上 FID 失效的自我免责声明，以及 `appendix.tex:13, 28-41` 全部 27 个 `Succ.` 均为 `1/40 = 0.025` 整数倍（坐实为 40-trial 真实机器人成功率）；
     - `Ctrl-World` 原文未写试次数（`20 interactions` 指单轨迹内 20 步交互）、未印相关系数（留有 `%%CF.9.20` 批注），且同表并列存在 `Instruction Following` 列（$r=0.968, \text{MMRV}=0$）；以及确认 `Viola 2611.41627` 高度重叠必须补引。
  4. 查明两台机器运行 `scripts/audit_preflight.py` 出现 `0 ERROR`（Linux `g1`）vs `1 ERROR`（Windows `LAPTOP-4477N05S`）的根因：`audit_preflight.py:98-103` 的 `sh(["pdftotext", ...])` 用 `except Exception: return ""` 静默吞掉了外部命令缺失异常。
- **`14:25:46Z – 14:28:45Z`**：通过 `session_send` 将复核结论、`two_sample_reaudit.py` 与 `.tex` 行号铁证发回审计 A，并在主对话向钱磊公开承认首轮漏判/轻判，将裁决正式下调对齐至 **`NO_GO` / `Borderline Reject`（`P0=2 / P1=11 / P2=8`，当前单次录用率 `20%–35%`，闭环修改后 `40%–55%`）**（注：`14:25:46Z` 首次调用 `chat_post` 时因误把跨会话信件 `ts` 填入 `about` 参数被拒，去掉 `about` 后于 `14:28:45Z` 发送成功）。
- **`14:31:02Z – 14:36:05Z`**：核实钱磊在审计 A 会话中的提 PR 授权后，在 `g1` `repo_sparse` 上应用审计 A 汇总的首版补丁（commit `31e98da`），用 `gh-qll` 以 `QLL-CCDD` 身份推送分支 `review/bench04-dual-independent-audit-2026-12-14` 并创建 PR #5（未合并）。
- **`17:49:43Z – 当前`**：按钱磊“将两路对话完整分析记录、复算脚本与原始输出、原文 `.tex` 摘录、真实工作日志与管线优化建议合并入同一 PR #5”的指示，将首轮综合脚本拆解补齐为 6 个独立可移植 `.py` 脚本并重跑采集完整 `.txt` 原始输出、提取官方 `.tex` 精确引文及撰写本日志与管线改进方案。

- **`18:03:42Z`（接手双路全量归档与管线补丁收口）**：审计 A（`LAPTOP-4477N05S`）在完成 37 面板双样本重算（`reaudit37.py`）与 `audit_preflight.py` / `lint_repo_hygiene.py` 跨平台修复验证后，因在命令行读取自身 Claude 会话 `.jsonl` 日志意外触发 Anthropic API `[reasoning_extraction]` 安全拦截而无法继续响应；由审计 B 通过 `chat_read` 与 `session_history` 完整提取审计 A 的全部分析记录、复算脚本及已验证的工具补丁，统一并入 PR #5。
