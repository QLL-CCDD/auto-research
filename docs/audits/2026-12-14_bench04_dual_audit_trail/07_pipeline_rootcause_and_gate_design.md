# 从 `BENCH-01 ⊕ BENCH-04` 双盲审计复盘 `auto-research` v4.0 管线漏洞与门禁升级方案（审计 B）

> **核心问题**：为什么一篇经过了 **① 仓内原双路红队签字（`P0=0, P1=0, GO`）**、**② `audit_preflight.py` `0 ERROR` 绿灯**、**③ `verify_manuscript_numbers.py` `21/21 PASS`**、**④ `P-Accept` 离线盲审 `71.6% Accept`** 的“封版示范稿”，仍然存在 **2 项足以一票否决的 `P0` 硬伤与 11 项 `P1` 缺陷**（甚至连审计 B 首轮盲审都低估了 `P0-1` 并漏检了 `P0-2`）？  
> 下面逐层剖析现有 v4.0 管线的 **5 个结构性盲区**，并给出可直接写入 `docs/RED_TEAM_AUDIT_GATES.md` 与 `scripts/` 的 **5 条新门禁（`G37`–`G41`）及工具链补丁规范**。

---

## 一、本次暴露的 5 大管线流程漏洞（Root-Cause Post-Mortem）

### 漏洞 1：“自洽校验”替代了“检验校准”，甚至受 v4.0 旧条款单边措辞诱导（导致 `P0-1`）
- **机制根因**：翻看现行 [`docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md` 第二节第 7 条]：
  > *“当真值试次 $n \le 25$ 时，先跑完美代理蒙特卡洛零分布（Oracle De-Attenuation），禁止把真值抽样噪声造成的 $\tau$ 坍缩宣称为代理模型崩塌”*
  作者 Agent 严格照搬了这条规则的字面意思——**只给真实端加了 $\mathrm{Bin}(n, p)/n$ 抽样噪声，而把代理端当成无噪真值（$N_u = \infty$）**！随后写的 7 个单元测试（`U1–U7`）全部在测代数恒等式（如 Louis-EB 方差匹配 `Var(r_louis)/Var(r) == B`），原双路红队和审计 B 首轮也把精力花在核查“代码算出来的数和论文表格是否逐位一致”。**全链路没有任何一关强制要求：凡是提出或使用统计判决规则（判别人 `FAIL`），必须先在匹配实际实验样本量 $(n_{\mathrm{real}}, N_{\mathrm{proxy}})$ 的“无偏孪生正对照（Positive Control）”上实测第一类错误率（Type-I Error）是否受控在名义水平 $\alpha$ 附近！**

### 漏洞 2：把仓内二手转录文件 `data_public/*.json` 当作审计起点，缺少“回溯被审论文一手 `.tex`/原表”硬门禁（导致 `P0-2` 与 `Ctrl-World` 口径失真）
- **机制根因**：现有 `G1`–`G4` 只检查 `main.tex ↔ results/*.json ↔ data_public/*.json` 的内部闭环。一旦作者 Agent 在立项抽取数据时把 `WorldEval` 附录里已免责的初筛廉价指标 `-FID` 录进 `public_proxy_panels.json` 并命名为 `WorldEval|TaskA_Bowl|All9`，后续所有自动化脚本、原红队乃至审计 B 首轮都在这个已污染的 JSON 上验算，谁也没去拆 `arXiv:2505.19017` 原文看一眼 Table 1 主评测器是什么、第 4.3 节对 FID 写了什么免责声明。

### 漏洞 3：封版前查重刷新（`Stage N2`）缺乏代码级时间戳/阶段卡口，且缺“语料指纹检索”（导致漏引 `Viola 2611.41627`）
- **机制根因**：虽然 `NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md` 写了封版前必须跑 `Stage N2 (stage=freeze)`，但 `BENCH-04` 的 `novelty_audit_log.json` 停留在 `"stage": "gateA"` 就直接进了 `sealed_vault`，`lint_repo_hygiene.py` Check 10 **只检查文件是否存在及条目格式，未拦截 `sealed_vault` / `L5` 条目仍停在 `gateA` 的违规状态**。同时，对于元审计/综述/Position 类论文，仅搜概念词极易漏掉同月新文，必须增加**“被审基准组合指纹检索”**（如同时搜 `"WorldGym" "SIMPLER" "Ctrl-World"`）。

### 漏洞 4：`P-Accept` 跨赛道错配锚点（Main Track 锚点审 Position 稿）+ VLM 整页截图对“局部图例遮点 & 数学符号粘连”失明
- **机制根因**：
  1. `p_accept_icml2027_zh.md` 抽取的 10 篇对比锚点 **100% 是 ICML 2026 Main Track 普通算法论文**（平均相似度仅 `0.162`，0 篇 Position Paper）。用普通技术论文作参照系时，LLM 看到本文“有 37 个面板、有定理、有 4 张图”就会给出 `71.6% Accept` 的高分，完全无法模拟真实 **ICML Position Track** 审稿人对“是否只是经典 Noise Ceiling / Rogan–Gladen 换皮”、“批评知名系统（WorldEval / SureSim）是否靶标精准且公平”的严苛审视。
  2. 即便开启 `vision=ON`，多模态大模型看整页缩略图时对 **Figure 3a 图例框恰好盖住两个绿点** 以及 **`$0.41\times\text{--}0.88\times$` 渲染成 `0.41 × –0.88×`** 召回率为 0%，而这两类问题恰恰能用 20 行确定性 Python/正则脚本 100% 机器拦截。

### 漏洞 5：工具链跨平台脆弱性与表格核验脚本颗粒度不足
- **`scripts/audit_preflight.py:98-103`**：`sh()` 函数用 `except Exception: return ""` 静默吞掉 `FileNotFoundError`。Linux 有 `pdftotext` 报 `0 ERROR`，Windows 无 `pdftotext` 返回空文本误报 `[G13] no 'Impact Statement'`（反之若某项检查依赖外部命令报警，缺命令时反而会被静默放行！）。
- **`scripts/lint_repo_hygiene.py:118`**：`sha256_file` 直接读取工作树原始字节而不做文本换行符归一化（`CRLF` vs `LF`），导致 Windows 封版写入 `sealed_vault` 的 `.tex`/`.json` 哈希在 Linux CI/审计机上必挂。
- **`verify_manuscript_numbers.py`**：仅用 `assert "+0.519" in tex` 做 21 个孤立字符串包含检查，不解析 LaTeX 表格行列结构，漏掉了 `Table 3 Lift|ActPert .61 vs .6046` 二次舍入错误。

---

## 二、建议直接落地的门禁与工具升级清单（`G37`–`G41` + 2 项脚本直修）

### 1. 在 `docs/RED_TEAM_AUDIT_GATES.md` 新增 5 条门禁（`G37`–`G41`）

| # | 门禁名称 | 检查内容与硬门槛 | 自动/人工 | 本次对应教训 |
|---|---|---|---|---|
| **G37** | **统计检验第一类错误校准与孪生正对照（Null Calibration & Twin Positive Control）** | 凡提出或应用统计判决规则/置信包络/显著性检验的稿件，脚本 `--unit_test` **必须内置正对照单测 `U_pos_control`**：① 在**与被审数据真实双侧预算完全一致**的 $(n_{\mathrm{real}}, N_{\mathrm{proxy}})$ 下对无偏理想代理做蒙特卡洛校准；② 若有原始试次矩阵，必须跑同分布随机切半孪生代理（或独立重跑同环境不同噪声种子的 twin target）。实测误拒率必须落在名义水平 $\alpha$ 的二项容差带内（如 $\alpha=2.5\%, B=1000$ 时误拒率 $\le 4.0\%$），违者一票否决（`P0`）。同步修订 `ANTI_MIRAGE_PROTOCOL` 第 7 条为**双侧有限样本零包络**。 | `P`（单测强制断言） | `BENCH-04 P0-1`：单侧 $N_u=\infty$ 检验在孪生代理上误杀率达 15%–83.3%，`Gate P2` 双样本重算从 13/15 掉至 9/15 |
| **G38** | **外部公开数据一手溯源与主评测器保真（Primary-Source & Metric Fidelity）** | 凡转录他人论文数据（如 `data_public/*.json`）作元审计或基线对比：① JSON 每条记录必须包含结构化溯源字段 `source_arxiv_id`、`source_table_or_fig`、`extracted_metric_col`、`is_authors_primary_method`（布尔）、`n_real_provenance`（`"stated"` 或 `"inferred_from_grid"`）、`n_proxy_rollouts`、`omitted_sibling_cols`；② 独立红队**必须直接拉取 `arxiv.org/e-print/<id>` 一手 `.tex`/原表核对**，严禁只读仓内 JSON；③ 若抽取的是次要/初筛/消融列（`is_authors_primary_method=false`），正文与表格必须显式标注 `<System> (<SubMetric>)` 并引述原作者适用边界，严禁冠以主系统之名判死刑。 | `L`（Schema 校验）+ `—`（红队拆 `.tex`） | `BENCH-04 P0-2`：拿 `WorldEval` 原文 §4.3 已免责的附录 `FID` 初筛列当作主系统（`Gemini-2.0` $r=0.942$）报坍缩；`Ctrl-World` 漏报 `IF` 列与反推 $n=20$ |
| **G39** | **独立数据单元分母与防伪重复（Independent-Unit Headline Denominator）** | 当审计面板含嵌套切片（如 `Full6`/`Top4`、`All9`/`NonZero`、`51`/`Close34`）或多个代理复用同一组真实结果向量时：摘要、结论与主表 headline **必须以独立真实结果表（Independent Outcome Tables $M_{\mathrm{ind}}$）或预注册唯一主面板为主分母**，严禁把强相关派生切片直接相加包装成大样本比例（如 `19/37`），且禁止在正文声称嵌套切片 `"not double counting"`。 | `L`（`audit_manifest` 字段）+ `—` | `BENCH-04 P1-2`：37 个面板仅源自约 12 组独立真实向量 |
| **G40** | **封版查重阶段硬锁、语料指纹检索与 `P-Accept` 同赛道锚定** | ① `lint_repo_hygiene.py` 对处于 `L4+` / `L5` / `sealed_vault` 的条目，若 `novelty_audit_log.json` 的 `stage` 不是 `"freeze"` 或 `"pre_deadline"`（或距封版日超过 14 天），直接报 **`ERROR`**；② 元审计/基准论文查重必须包含 `Q5 · 被审语料组合指纹检索`（同时检索 3 个以上被审基准名 + `"correlation" OR "regret" OR "evaluation"`）；③ Position Track 投稿跑 `P-Accept` 时，锚点池必须显式匹配 Position Track 录用论文（若库内同赛道锚点 `< 5` 篇，必须在报告头部标红跨赛道虚高风险并下调门槛校准）。 | `L` + `P` | `BENCH-04 P1-1`：`novelty_audit_log.json` 停在 `gateA`，漏检早两周上线的同语料论文 `Viola 2611.41627`；`P-Accept` 用 10 篇普通技术文锚定虚高至 71.6% |
| **G41** | **LaTeX 数学排版反粘连、Matplotlib 图例零遮挡与全表单元格解析校验** | ① `audit_preflight.py` 扫描 `.tex` 源码，禁止在数学模式内裸写 `\times\text{--}` / `\times--`（必须写为 `{\times}\text{--}` 或拆出数学模式，防止渲染成 `× –0.88`）；② `build_figures.py` 渲染末尾调用 `fig.canvas.draw()` 后自动检测 `legend.get_window_extent()` 与散点 `PathCollection` 像素包围盒的交集，遮挡 > 0 个数据点即报错退出；③ `verify_manuscript_numbers.py` 必须逐行解析所有 `\begin{tabular}` 单元格并与 JSON 原始浮点按该表精度四舍五入逐格比对（禁止从附录已舍入值做二次舍入）。 | `P` | `BENCH-04 P1-10 & P2-1`：Fig 3a 图例遮死 `SimplerEnv VM` 两低分点、全文 10+ 处 `0.41 × –0.88×`、Table 3 `.6046 -> .61` 二次舍入 |

---

### 2. 现有两个仓库级脚本的直接代码修复建议

1. **`scripts/audit_preflight.py`（消除 `pdftotext` 跨平台静默吞异常误报）**：
   - **现状问题**：`sh()` 对 `subprocess.check_output` 捕获所有 `Exception` 并静默返回 `""`，导致无 `pdftotext` 的 Windows 机器把 PDF 页数读成 `0 pages` 并误报 `[G13]`，掩盖真实状态。
   - **修法**：先用 `shutil.which("pdftotext")` 检测；若不存在，优先回退到 Python 原生 `fitz`（PyMuPDF）或 `pypdf` 逐页提取文本；若三者均不可用，必须输出明确 `ERROR [ENV] Neither pdftotext nor PyMuPDF/pypdf is installed — cannot verify PDF page limits (G13)`，**绝不允许静默返回空串伪装成 PDF 内容缺失**。
2. **`scripts/lint_repo_hygiene.py` & `.gitattributes`（消除 Windows/Linux CRLF vs LF 封版哈希冲突）**：
   - **现状问题**：`check_sealed_vault()` 用原始字节计算 `.tex` / `.json` 的 SHA-256，在 Windows（`core.autocrlf=true`）与 Linux（LF）之间必然不一致。
   - **修法**：① 在仓库根目录加 `.gitattributes`（`*.tex text eol=lf`、`*.py text eol=lf`、`*.json text eol=lf`、`*.md text eol=lf`）；② 在 `lint_repo_hygiene.py` 的 `sha256_file(path)` 中，对文本后缀（`.tex/.json/.md/.py/.bib/.yaml`）统一先对 `raw_bytes.replace(b"\r\n", b"\n")` 计算规范 LF SHA-256（同时兼容校验旧台账已存的 CRLF 哈希并给出 `WARN` 提示迁移），彻底根治跨机校验不一致。
