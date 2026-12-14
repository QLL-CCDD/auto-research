# 审计 A（`LAPTOP-4477N05S` 独立会话 `c-10bd29cd57c8334bcb2917736f491ddc`）执行记录、文献核验表与继续/止损可行性分析

> **归档说明**：本文件完整整理自审计 A（运行于 Windows 节点 `LAPTOP-4477N05S`，Python 3.12 / NumPy 2.4.4 / SciPy 1.17.1 / PyMuPDF 1.28.2）在首轮独立盲审、74 篇参考文献与原表联网核查、37 面板双样本重算（回答“是否值得继续修改还是放弃”）及跨平台工具排障阶段的全部命令、原始输出与分析记录。审计 A 的首轮独立报告全文另见同目录 [`01_auditor_A_blind_report.md`](01_auditor_A_blind_report.md)。

---

## 一、审计 A 时间线与关键实跑输出（UTC，2026-12-14）

### 1.1 克隆、跨平台 CRLF/LF 哈希校验与 4 条官方验证命令（`13:41:54Z – 13:42:48Z`）
- **克隆基线**：`git clone https://github.com/QLL-CCDD/auto-research.git`（当时 `origin/main` 为 `26b100d`，`experiments/bench04_wm_evaluator_audit` 最后封版提交为 `65bb5f2` / `fed3078`）。
- **工作树（Windows `core.autocrlf=true`）vs Git Blob（LF）SHA-256 实测对照**：

```text
# Windows 工作树（CRLF 检出）sha256sum：
191c5089ce7377e0b3ffb77df8d5454547e7caebcb3d83c4e5baad696933c414 *manuscript_icml2027_position/main.pdf
b0b9740bbbd95ac96602868e81eb3b44652754ead9f81f0bfe06c0bc466233c9 *manuscript_icml2027_position/main.tex
775cbd9b3ed0e65c63b2f9ec2ce04914fc5104c211bcec32240ede0d4fd3e6ce *results/position_gateP1_unified_audit.json
bd6a8be91dae20140dbb2732971c6d22c695d3d76d0af9c05ad65d845d1938e4 *results/position_gateP2_confounder_free_ppi.json

# Git 原始 blob（git show HEAD:<path> | sha256sum，LF）：
191c5089ce7377e0b3ffb77df8d5454547e7caebcb3d83c4e5baad696933c414  main.pdf
19ed0035b6177ff3cd4f044808f41e7a4aed50079360fbd53540b473f4ab144b  main.tex
a2d5a2036f2002cd9d3d6ca7dfeaf672d6017a332e2bbaf36b16d65c7e5fe9ff  position_gateP1_unified_audit.json
fbdddcc8130b7a7529c04d6f83fc59820e8485493b0ceb7acbb78b3e86847678  position_gateP2_confounder_free_ppi.json
```

  - **发现**：封版台账 `master_idea_ledger.json` 里 `tex_sha256`（`b0b9740b…`）与 `redteam_audit_signoff.md` 里 P1 JSON（`775cbd9b…`）记录的是 **Windows CRLF 哈希**，而 `json_sha256`（P2 JSON，`fbdddcc8…`）记录的却是 **Linux LF（`l40s-1`）哈希**！导致 Windows 上运行 `scripts/lint_repo_hygiene.py` 在 P2 JSON 报 Check 1 错（`bd6a8be9… != fbdddcc8…`），而 Linux 上运行则在 `main.tex` 报 Check 1 错（`19ed0035… != b0b9740b…`）——两台机器各自必挂一头。

- **4 条官方验证命令 Windows 实跑输出**：
  1. `python -X utf8 run_position_gateP1_unified_audit.py --unit_test`：**`7/7 PASS`**（`4.617s`）。
  2. `python -X utf8 run_position_gateP2_confounder_free_ppi.py --unit_test`：**`6/6 PASS`**（`1.468s`，注：输出横幅写 `Running U1-U5`，实际执行并通过 `U1–U6`）。
  3. `python -X utf8 verify_manuscript_numbers.py`：**`21/21 PASS`**（注：审计源码发现仅含 21 条字符串子串包含断言，未解析任何 LaTeX 表格单元格）。
  4. `python -X utf8 scripts/audit_preflight.py experiments/bench04_wm_evaluator_audit`：**`PREFLIGHT FAIL: 1 ERROR / 2 WARN`**：

```text
=== experiments/bench04_wm_evaluator_audit: 1 ERROR / 2 WARN
  info  experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.pdf [icml]: 15 pages; Impact Statement starts pNone; References start p9
  ERROR [G13] experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.pdf: no 'Impact Statement' heading found in PDF (mandatory at ICML)
  WARN  [G13] experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.pdf: Impact/References start on p9 — confirm main text ends on p8
  WARN  [G3] experiments/bench04_wm_evaluator_audit/results/gateA_wm_audit.json has False check flags: modules.5_robotrust.judge_vs_human_ranking.GPT-5.4.Adversarial.top1_match — the paper may not claim 'all passed'
```

  - **PyMuPDF 坐标核查与 `pdftotext` 跨平台根因定位**（`13:47:57Z` & `17:50:08Z`）：
    - 用 `PyMuPDF` 直接读取 `main.pdf` 第 8 页 block 坐标：`Limitations & Conclusion` 位于 `[307, 492, 543, 622]`，**`Impact Statement` 标题位于第 8 页右栏 `[307, 639, 399, 651]`**，`References` 位于第 9 页左栏 `[55, 240, 111, 252]`，正文确在 8.00 页内合规。
    - 后续排障查明该 Windows 节点装有 Git-for-Windows 自带的 `C:\Program Files\Git\mingw64\bin\pdftotext.EXE`，它在不带 `-layout` 提取双栏第 8 页时将左栏行与右栏标题拼成了同一行 `' Anti-Floor, Counterfactual & Denomina- Impact Statement\n\n434\n\ntor Hyg'`，使 `audit_preflight.py:153` 要求行首匹配的正则 `(?:^|\n)\s*Impact Statement` 匹配失败；而在完全无 `pdftotext` 的机器上，`sh()` 又会因 `except Exception: return ""` 静默返回空串。

### 1.2 构造 3 个完美代理正对照并击穿 `P0-1`（`13:45:19Z – 13:47:46Z`）
- 审计 A 直接针对论文的核心判决函数 `oracle_null_deattenuation` / `simulate_oracle_null` 编写了 3 个零 GPU 正对照脚本（源码及原始输出已归档于 `2026-12-14_bench04_audit_sims/`）：
  1. `twin_splithalf.py`：将 `Gate P2` `real_target_gt` 的 128 列随机无放回对半切分为代理（$A$）与真实（$B$），测试 $n=64, 10, 20$。完美孪生代理被判为 `GENUINE_PROXY_FAILURE` 的误报率达 **`15.0% – 42.0%`**（名义值 `2.5%`）。
  2. `twin_detn_matched.py`：严格复刻 `Det@n` 设计（真实取 $n$ 列，代理取其余 $128-n$ 列均值），孪生误报率在 `Square` 为 `8.0% / 7.0% / 11.0%`、`Can` 为 `7.5% / 6.0% / 11.0%`、`Lift` 为 `1.5% / 12.0% / 23.5%`，与论文中判为 `FAIL` 的 `Square ActPert`（`7.5/11.5/15.5`）、`Can ObsPert`（`8.1/11.5/8.5`）、`Can Obs+Act`（`7.6/14.0/12.5`）不可区分。
  3. `finite_Nu_param.py`：以 Louis-EB 先验参数为真值，模拟有限代理预算 $N_u \in \{\infty, 10n, 3n, 1n\}$。在 $N_u = n$ 时，`Ctrl-World pooled-21` 误判率 **`44.7%`**，`WorldGym pooled-51` 误判率 **`83.3%`**（即使 $N_u=\infty$，`WorldGym pooled-51` 因二阶 plug-in 估计也有 `7.0%` 误判率）。

### 1.3 PDF 逐页渲染目检与本地 MiKTeX 重编译尝试（`13:47:56Z – 14:00:22Z`）
- 用 `PyMuPDF` 将 15 页渲染为 PNG 逐页查看，并于 `13:49:36Z` 裁剪放大第 5 页 Figure 3a 左下角（保存为 `fig3a_legend_occlusion.png`），确认图例遮住 `SimplerEnv VM` 在 $\tau=0.000$ 与 $+0.333$ 的数据点。
- **走过的弯路（照实记录）**：`13:49:55Z` 尝试在 Windows 本地调用 MiKTeX `pdflatex` 重编译 `main.tex`，因 MiKTeX 后台缺包弹窗挂起满 600s 超时（`main.log` 0 字节），于 `14:00:20Z` 手动 `kill` 残留 `pdflatex` 进程并在首轮报告中如实声明“本地重编译未完成，版面检查基于仓库 `main.pdf`”。

---

## 二、74 条参考文献 arXiv API 联网核验与公开数据原表 HTML 核查

审计 A 派生只读核查子代理通过 `export.arxiv.org/api/query` 与 `arxiv.org/html/<id>` 对 `references.bib` 全部 74 条文献及被审公开表做了逐条核验：

1. **引文真实性总评**：
   - `main.tex` 中所有 `\cite` 键均在 `references.bib` 中存在，且 74 条 bib 条目均被正文或附录至少引用一次（0 悬空引用、0 幻觉/僵尸文献）。
   - **检出漏引最接近同期论文**：**Michele Viola, `arXiv:2611.41627`（2026-11-30）**，*“Ninety-Six Percent Correct: What an Evaluator's Agreement with Reality Guarantees About Decision Regret”*（早期版本曾投 ICLR 2027 后撤回，OpenReview `jfCJOU1Jly`）。
   - **细微元数据问题**：
     - `zhu2024irasim`（`2406.14540`）：bib 仍用 v1 旧标题 *Learning Interactive Real-Robot Action Simulators*，当前 arXiv 标题已改为 *IRASim: A Fine-Grained World Model for Robot Manipulation*；
     - `badithela2026suresim`（`2510.04354`）：arXiv 页面未列出接收会议，bib 中的 `ICRA 2026` 待核实；
     - `fan2026woweval`（`2601.04137`）：arXiv 原标题为 *Wow, wo, val! A Comprehensive Embodied World Model Evaluation Turing Test*，bib 缩写成了 `WoW:`；
     - `oh2026position`（`2605.17273`，ICML 2026 PMLR v306）确认为独作 YongKyung Oh，`yang2026position`（`2602.00785`）确认为独作 Sherry Yang；
     - 审计 B 另查实 `anon2026reliabilityfloor`（OpenReview `J2Yg9vJcYb`）已由 **Tautik Agrahari & Jeff Joji** 实名发表于 **TMLR（2026）**。
2. **公开数据原表 HTML 抽取核查发现**：
   - **`WorldEval (2505.19017)`**：HTML 版确认主评测器是 `WorldEval` 视频生成 + `Gemini-2.0` 成功检测器（Table 1：`Place Cup 0.958`、`Strike Block 0.887`、`Handover Block 0.980`，平均 $r=0.942$，`MMRV=0.044`）；而 `BENCH-04` 抽取的 Bowl/Plate/Mug 9-checkpoint 数据来自附录 Table 3 的 `FID` 列（原文明确将 FID 定位为简单任务上的次要 cheap metric）。当时 HTML 版未能单凭表头确认 `Succ.` 列是真机还是 WM 判定，后由审计 B 拆解官方 `appendix.tex:13, 28-41` 确认全部 27 个值均为 `1/40=0.025` 整数倍且表前明文写明为 40-trial 真实成功率。
   - **`Ctrl-World (2510.10125)`**：确认 7 任务 × 3 策略表位于 Appendix B Table 3，同时含 `Instruction Following` 与 `Success Rate` 两套列；原文未声明每格试次数（`0.05` 步长反推 $n=20$），也未印出任何相关系数数字。
   - **`SimplerEnv (2405.05941)`**：确认 Google Robot 各任务真实试次数确为 `Pick Coke Can 75`、`Move Near 60`、`Open/Close Drawer 27`、`Open Top Drawer + Place Apple 27`（注：Viola `app_corpus.tex:42` 指出 Drawer 合并表合计 54 次，其中 `RT-1 (Begin)` 仅跑了 2 次但成功率为 0）。

---

## 三、针对“这个 Idea 还建议继续修改吗，还是应该放弃”的 37 面板双样本重算与止损评估（`17:46:11Z – 17:47:10Z`）

为客观判断修完两项 `P0` 后论文核心证据链是否依然成立，审计 A 编写并运行了 [`reaudit37_twosample.py`](../2026-12-14_bench04_audit_sims/reaudit37_twosample.py)（完整输出见 [`outputs/reaudit37_twosample.txt`](../2026-12-14_bench04_audit_sims/outputs/reaudit37_twosample.txt)）：将 6 个错审 FID 的 `WorldEval` 面板剔除，对剩余 **31 个面板**统一补入代理侧有限采样噪声 $\mathrm{Bin}(N_u, \tilde{p})/N_u$（`SimplerEnv` 大量仿真取 $N_u=\infty$；`WorldGym` 按原文取 $N_u=10$；`Ctrl-World` 按原文取 $N_u=20$；`WorldArena 2.0` 原文未写仿真试次数，分别测试 $N_u=100$ 与 $N_u=n$）。

### 3.1 重算结果对比

| 范围 | 原论文单侧检验判 `FAIL` | 双样本重算后判 `FAIL` | 关键变化明细 |
|---|---|---|---|
| **全部 37 面板** | `19 / 37` | —（剔除 6 个 `WorldEval-FID` 错位面板） | `#23–#25` 原判 `FAIL` 因靶标错误撤回 |
| **剩余 31 个有效面板** | `16 / 31` | **`13 / 31`**（若 `WorldArena` $N_u=100$）<br>**`10 / 31`**（若 `WorldArena` $N_u=n$） | **稳健保住**：`SimplerEnv VA` 4 个任务（7 面板）+ `SimplerEnv VM` 2 个任务（2 面板）+ **`WorldGym Pooled-51`**（即使 $N_u=10$，$\tau=+0.580 < q_{0.025}=+0.619$ 仍判 `FAIL`！）；<br>**翻转为 `ENV`（不可区分）**：`WorldGym Close-34`（$\tau=+0.349 > +0.298$），以及 `WorldArena 2.0` 的 5–8 个面板 |
| **Gate P2 3D 受控实验（15 格）** | `13 / 15` | **`9 / 15`**（按真实 $N_u=128$ 双样本校准） | `Square|ActPert`、`Can|ObsPert`、`Can|Obs+Act`、`Lift|ObsPert` 四格翻转为 `ENV`；其余 **9 格（3 任务 × `ExactPhys`/`NaiveSim`/`ActPert` 等核心失配）全部稳健保住** |

### 3.2 核心判断：**建议继续改，不放弃（修完预期录用率 40%–55%，设两道硬止损线）**
1. **为什么不该放弃**：
   - 两项 `P0` 均为统计检验未做双侧校准与个别面板选列失误，**可在 1–1.5 周内彻底修干净（离 2027-01-22 截稿尚有 5 周余裕）**；
   - 修正后的双样本检验下，论文的**双侧立场反而逻辑更自洽**：“表面高相关实则代理失效”一侧仍有 `SimplerEnv`、`WorldGym Pooled-51` 及 `Gate P2` 9/15 格真证据支撑；而“$n=10\text{--}20$ 的小样本评测连代理好坏都判不出来（检出功效极低）”一侧在计入代理侧方差后**证据更强了**！只需把 headline 从虚胖的 `19/37` 改为按独立数据集报告的诚实数字，并考虑引入容差零假设（$\tau \ge \tau_{\mathrm{oracle}} - \delta$）。
2. **修完后的客观上限（为何最高在 `Borderline Accept` 40%–55%）**：
   - 统计工具本质是经典方法（Noise Ceiling、Rogan–Gladen、PPI++ 理论）的组合校准；
   - 核心警示与 `Viola (2611.41627)` 及 `ICLR 2027 #50440` 邻近，必须靠“双侧有限样本校准协议 + 具身评测首次实证校准 + 双向 PPI 相变边界”拉开实操区分度；
   - `Gate P2` 仍是 MuJoCo 仿真对仿真，需补无噪 target 消融与宽场景高 $\rho_{\mathrm{trial}}$ 正向相变点。
3. **两道硬性止损节点**：
   - **止损节点 1（`2026-12-21` 前，约 1 周，投入 ≤ 2 GPU 小时）**：落盘校准后的双样本检验代码，并在 `Gate P2` 用新 `env_tag` 重跑一组真实孪生 target（`real_target_twin`）。**放行标准**：孪生完美代理误报率回到名义 `2.5%` 容差带（`≤ 4.0%`），且至少 3 组独立真实数据集仍稳定判为失败；**未达标则立即降级 TMLR / Workshop，释放 ICML Position 唯一配额**。
   - **止损节点 2（`2027-01-08` 截稿前 14 天查重刷新）**：运行 `Stage N2 (pre_deadline)` 全量查重；若出现与“双侧校准检验协议”本身直接撞车的新预印本，或独立冷读认为改写后仍与 `Viola 2611.41627` 区分不开，同样止损降级。
