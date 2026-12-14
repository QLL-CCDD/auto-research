# BENCH-01 ⊕ BENCH-04 ICML 2027 Position 稿 · 双路独立审计合并报告（2026-12-14）

- **审计对象**：`experiments/bench04_wm_evaluator_audit/`，封版提交为 `65bb5f2` / `fed3078`。两路审计都基于 `main@26b100d` 只读进行，该目录在此之后没有变动。
- **审计方式**：两路审计互不共享上下文（审计 A 在 `LAPTOP-4477N05S`，审计 B 在 `g1` / `autodl-ql-2`）。两路都在各自完成第 1–4 步之后，才打开 `redteam_audit_signoff.md` 与 `p_accept_review/`。两路成稿后通过书面往来逐条对齐，分歧均已经实跑复核后达成一致。
- **复现脚本与原始输出**：[`2026-12-14_bench04_audit_sims/`](2026-12-14_bench04_audit_sims/)（共 11 个 0-GPU 复现脚本、图 3a 图例遮挡截图，以及 `outputs/` 下全部 12 份完整原始 `.txt` 输出）。
- **两路完整原始记录与往来对账**：[`2026-12-14_bench04_dual_audit_trail/`](2026-12-14_bench04_dual_audit_trail/)（含审计 A/B 各自首轮盲审报告与评分原文、执行与误判复盘日志、74 篇引文核验与 37 面板双样本重算可行性评估、4 篇被审/近邻论文官方 arXiv `.tex` 逐行引文核验、5 封跨机对账信件原文、管线漏洞根因与 `G37–G41` 设计说明）。
- **返工分派任务单与止损节点**：[`2026-12-14_bench04_rework_tasklist_and_stoploss.md`](2026-12-14_bench04_rework_tasklist_and_stoploss.md)（精确到文件与行号的 21 项修改工单 + `12-21` / `01-08` 两道硬止损线）。

## 1. 合并裁决

| 项 | 结论 |
|---|---|
| 法医门禁 | **NO_GO**（当前封版稿不宜直接投稿） |
| ICML 2027 Position 档位 | **Borderline Reject** |
| 当前单次投稿录用概率 | **约 20–35%**。审计 A 估 20–30%，审计 B 修正后估 25–35%。 |
| 截稿（2027-01-22）前闭环 2 项 P0 与 Top-3 后 | **约 40–55%（Borderline Accept）** |
| 缺陷计数 | **P0 = 2 / P1 = 11 / P2 = 8** |

**最大拒稿风险**：全文 headline 数字（19/37、13/15、n=10 时 75.9% 被掩盖）都建立在 forward oracle null 上。但这个检验在代理本身也是有限次 rollout 估计的现实条件下，第一类错误率失控，而论文一个正对照都没有做。审稿人只要跑一次“孪生代理”实验，就会触发一票否决。

**做得扎实的部分（两路一致）**：
- 数据与代码真值高度一致。我们逐位比对了 Table 1、Table 3–6 与 JSON，共 630+ 个数，零偏差（仅一处舍入，见 P2-1）。
- Gate P1 全量重跑后与交付 JSON 逐字节一致。
- 原红队修复的 3 个 P0（单侧与双侧口径混写、τ@128 对 null@10 错配、RNG 未加盐）复核确认已修好。
- 74 条参考文献经联网核验，零幻觉、零僵尸。
- 署名边界写得诚实，正面反例保留得比较充分。

## 2. 真值与复现核验

| 核验项 | 结果 |
|---|---|
| `run_position_gateP1_unified_audit.py --unit_test` | PASS，7/7 |
| `run_position_gateP2_confounder_free_ppi.py --unit_test` | PASS，6/6（横幅写 U1–U5，实际跑了 U6） |
| `verify_manuscript_numbers.py` | PASS，21/21。但它只做子串匹配，没有覆盖任何一张表。 |
| `scripts/audit_preflight.py` | Linux（g1）上 0 ERROR；Windows 上 **1 ERROR**（G13 找不到 Impact Statement）。根因见 P1-11。 |
| `main.pdf` SHA-256 | 与声明值 `191c5089…` 一致 |
| `main.tex` / P1 JSON SHA-256 | 声明值 `b0b9740b…` / `775cbd9b…` 只在 CRLF 检出下成立。git blob（LF）的值是 `19ed0035…` / `a2d5a203…`，所以 Linux 上 `lint_repo_hygiene.py` Check 1 会失败。 |
| P2 JSON SHA-256 | 声明值 `fbdddcc8…` 只与 git blob（LF）一致。三个文件的哈希口径不统一。 |
| P2 代码 | 以下各项均确认属实：env-salted RNG（P2:210-213）、匹配 n 的无放回子抽样（P2:151-207）、`allow_tf32=False`（P2:540-542）、不使用 RoboDojo。 |
| 页数 | 正文在第 8 页右栏结束，Impact Statement 位于第 8 页末，References 从第 9 页开始，合规。 |

## 3. P0（阻断投稿）

### P0-1　核心检验忽略有限代理方差（N_u→∞）且没有正对照，第一类错误率失控

**位置**：`main.tex` L65、L120、L126–129、L328–329；`run_position_gateP1_unified_audit.py:224-281`；`run_position_gateP2_confounder_free_ppi.py:115-149, 819`。

`simulate_oracle_null` 只对真实端抽 Bin(n, p̃)，把代理分数当成无噪声的真值。论文仅在 L120 一笔带过（“would further attenuate τ”），没有意识到这个方向恰好让 “genuine failure” 的判定反保守。

**实证一：孪生正对照**（`twin_splithalf.py`）

把 target 自身 128 列随机切成两半，一半当“代理”、一半当“真实”，得到一个在分布上完美的代理，再直接调用论文的 Louis-EB null。被判为 GENUINE_PROXY_FAILURE 的比例（名义值 2.5%）：

| 任务 | n=64 | n=10 | n=20 |
|---|---|---|---|
| Square | 28.5% | 37.5% | 42.0% |
| Can | 22.5% | 33.0% | 29.5% |
| Lift | 37.0% | 15.0% | 28.5% |

**实证二：与 Det@n 同设计的孪生对照**（`twin_detn_matched.py`）

代理取其余 128−n 列的均值。孪生的误报率如下：

| 任务 | n=10 | n=20 | n=40 |
|---|---|---|---|
| Square | 8.0% | 7.0% | 11.0% |
| Can | 7.5% | 6.0% | 11.0% |
| Lift | 1.5% | 12.0% | 23.5% |

论文中以下三格被判 FAIL，但检出率与完美孪生不可区分：

| 格子 | 论文 Det@10/20/40 |
|---|---|
| Square ActPert | 7.5 / 11.5 / 15.5 |
| Can ObsPert | 8.1 / 11.5 / 8.5 |
| Can Obs+Act | 7.6 / 14.0 / 12.5 |

注意：n=40 时孪生的代理样本缩到 88，还叠加了互斥切分带来的有限总体负相关，所以 n=40 一列的数值偏高。

**实证三：参数模拟**（`finite_Nu_param.py`，完美代理 + 有限 N_u）

| 面板 | N_u=∞ | N_u=10n | N_u=3n | N_u=n |
|---|---|---|---|---|
| WorldGym pooled-51 | 7.0% | 32.3% | 51.7% | **83.3%** |
| Ctrl-World pooled-21 | 3.7% | 10.0% | 18.3% | **44.7%** |
| SimplerEnv Pick Coke Full-6 | 2.3% | 3.0% | 3.3% | 10.3% |

- 审计 B 读了原文 `.tex`，确认实际就是 N_u = n_real：
  - WorldGym（`2506.00613/experiment.tex:49`）：“simulate each of the 10 real-world trials by using the original initial frame”，即 N_u = 10。
  - Ctrl-World（`2510.10125/sec/3Exp.tex:169`）：“initialize real-world and world model rollouts with the same initial observations”，即 1:1 配对。
- WorldGym 一行在 N_u=∞ 时仍有 7.0%，说明 plug-in 式的 Louis 先验本身也会让检验偏离名义水平。

**实证四：按 Gate P2 实际代理预算（N_u=128）做双样本重算**（`two_sample_reaudit.py`，由审计 B 编写，审计 A 本机复跑一致）

在 n=128 下判为 FAIL 的格子从 **13/15 降到 9/15**。翻转为 ENV 的 4 格是：Square ActPert、Can ObsPert、Can Obs+Act、Lift ObsPert。Lift Obs+Act 的 τ=0.714，阈值为 0.715，处在边界上。

这个重算没有建模代理与 target 共用初始 seed 的 CRN 配对。但论文实测的 ρ_trial ≤ 0.175，配对带来的帮助很小，不影响结论方向。

**后果**：19/37、13/15、24.1%/75.9% 在重新校准之前都不可解读。

### P0-2　WorldEval 面板审计的对象错位

**位置**：`run_position_gateP1_unified_audit.py:819-823`；`main.tex` L171、L246，Table 4 #23–28。

- 代码取的 `neg_fid` 来自 WorldEval 附录的 checkpoint 对比表（`2505.19017/appendix.tex:15-44`），是 FID。
- WorldEval 的主评测器是 “Policy2Vec + Gemini-2.0 成功判定器”，主表 avg r = 0.942。
- 原文第 4.3 节（`neurips_2025.tex:335`）已经明文声明 FID 只是“cheap metric … for simpler tasks”，并说它在 Table Busing 这类复杂任务上效果明显下降。
- 原表的 “Succ.” 确认是 40-trial 真实成功率：所有值都是 1/40 的整数倍，`appendix.tex:13` 写的是 “FID exhibits a strong correlation with real-world task success rates”。
- 本稿却把结果写成 “WorldEval Task A collapses to τ=0.000 … 80 pp regret”，并在 Table 2 中列为 WorldEval 已证实的失败模式。如果审稿人恰好是 WorldEval 的作者，可以直接一票否决。

## 4. P1（强烈建议修改）

1. **撞车与查重**：漏引 arXiv 2611.41627（Viola，“Ninety-Six Percent Correct…”，2026-11-30；早期版本投 ICLR 2027 后撤回，OpenReview `jfCJOU1Jly`）。它用同一批 WorldGym、SIMPLER、Ctrl-World、WorldEval 表论证“相关系数不能保证 regret”。它的技术与本稿不重叠（没有二项 null、Youden-J、PPI gate），但主张与选表高度重叠，必须引用并划界。另外建议核查 OpenReview 上的 `aI4Dxf0xSG`、`qleevFDXIh` 和 arXiv 2610.33565。`novelty_audit_log.json` 的 stage 仍是 `gateA`（2026-12-13），需要在 2027-01-08 之后刷新为 `pre_deadline`。
2. **伪重复**：37 个面板只对应约 12 组独立真实向量。SimplerEnv 的 VA/VM、Full-6/Top-4 共用 5 组真实数据，WorldArena2 共用 2–4 组。因此 51.4% 这类占比不能作流行率解读。L166 “confirming the split is not a double-counting artifact” 的说法不成立，应按独立数据集分层报告。
3. **WorldGym 17-task 属于边界情形**：
   - Bin(20)/20 被称为 “exact half-step grid”（L172，P1:813），这是错的。WorldGym 单试次的打分是 {0, 0.5, 1}（`2506.00613/appendix.tex:88-99`），Bin(20)/20 等价于假设同一试次的两个半分相互独立，是最反保守的模型。
   - 这个结论同时对三件事敏感：B 的估计自由度（逐任务 df=2 时 p=0.041，判 ENV；跨任务池化 df=34 时 p=0.0123，判 FAIL），半分网格的假设，以及有限 N_u=10。
   - 所以 Table 2（L247）把它列为“已证实失败”不成立，应改写为“统计上不可区分的边界情形”。
4. **CRN 共享噪声导致 null 被错设**：P2:653 让 24 个策略对同一 seed 共用同一噪声流。实测跨种子难度的标准差是独立二项期望的 1.30–1.76 倍。null 按策略间独立来算，因而偏宽，掩盖率被高估。这一点与 P0-1 方向相反，两者叠加使掩盖率的量级无法解读，必须用正对照与负对照一起校准。
5. **Ctrl-World 的标准前后不一**：
   - Ctrl-World 的跨任务 pooled-21 被当作旗舰正例（L170），而 VISER 的跨任务 pooling 却受到批评（L207、L245）。
   - 原文没有写明 n=20（是从 0.05 的步长反推出来的），也没有给出任何相关系数，pooled-21 的 τ 是本稿自己构造的。
   - 本稿只取了 SR 列，没有提同表的 Instruction Following 列（r=0.968，MMRV=0）。
   - pooled 面板上的 Top-1 regret（Ctrl-World、WorldGym 都是 0.0 pp）没有意义。
6. **两条 “Certification Laws” 包装过度**：
   - Prop 3.1 的推导我们逐行复核过，是正确的。但它只是 point-biserial 相关在 Δ_F→∞ 时的极限，只在无界尺度下成立，而审计主体是 [0,1] 成功率加 Kendall τ。L184、L206 中 “m=1 把 −0.79 拉到 +0.943” 只在这个极限下成立。
   - Prop 3.2 就是 Rogan–Gladen 加 Wald MDE。n_eff = κ²n 只是近似（方差取在 p̃ 而非 p 处，L428 却写 “establishing”）。MDE 超过 100 pp 说明 Wald 近似在 n=10 时已经失效。
   - 论文没有引用 Noise Ceiling（Spearman 1904；Nili et al. 2014；Schrimpf et al. 2018）与排序置信集（Mogstad et al. 2024）这两个源头文献，统计背景的审稿人会说本稿是“给经典方法重新命名”。
7. **5.2 节剪刀差的外部效度不足**：
   - 初始状态 s0 只解释 5–15% 的试次方差，这给 ρ_trial 设了一个天花板。另一方面，ρ_trial ≤ 0.175 时 PPI++ 的增益上限 1/(1−ρ²) ≈ 1.03，这直接由 PPI++ 理论推出，算不上新发现。
   - “contact bifurcation” 这个因果解释没有经过检验：target 注入了 σ_act = 0.025 的独立噪声和 1 步延迟，论文没有做无噪声 target 的消融，也没有宽场景（ρ_trial > 0.5）的正向相变对照。
   - 5 种代理的扰动参数只写在附录 C.1。“ExactPhys” 在正文里看起来像完美代理，读者会困惑它为什么也失败。
8. **Top-12 选取未披露**：P2:804-805 写死按 NaiveSim 选 Top-12，正文没有说明。若改按 `real_target_gt` 选，Can ObsPert 的 τ12 会从 +.831 跌到 +.626。
9. **小 K 下的 Louis-EB**：K=3 或 4 时没有计入 B 的估计不确定性。B=0 时 p̃ 退化成常数，τ 变成 0/0。在 Gate P2 中，Can 的 n=10 有 2/200 次被判 `UNCOMPUTABLE`，并被静默剔出分母。
10. **图表与排版**：
    - **图 3a 的图例遮住了 SimplerEnv VM 在 τ=0.000 和 0.333 的两个点**（截图 `2026-12-14_bench04_audit_sims/fig3a_legend_occlusion.png`），与图注 “No positive axes are hidden” 矛盾。
    - 全文 10 余处 `$0.41\times\text{--}0.88\times$`（L317、L335、L559-561、L589）渲染成 “0.41 × –0.88×”，看起来像乘以负数。
    - 图 1b 的文本框、图 4b 的图例压线。
11. **工具链与封版台账**：
    - CRLF 与 LF 哈希口径不一致（见第 2 节）。
    - `audit_preflight.py:98-103` 用 `except Exception: return ""` 静默吞掉了 `pdftotext` 缺失的异常，因此同一份 PDF 在不同平台上结论不同。
    - `verify_manuscript_numbers.py` 只做 21 个子串匹配，没有覆盖表格。
    - 原红队签字记录中的 “preflight 0 ERROR” 不能在所有平台上复现。

## 5. P2（抛光）

1. Table 3 中 Lift ActPert 的 r=0.6046 被二次舍入成 `.61`，应为 `.60`。同一列里混写了掩盖率（“Fail (83.5%)”）和检出率（“Env (3.5% det)”）。Table 5 图注 “Zero proxy rows are omitted” 语义不清。
2. `icml2027.sty` 是 2026 版改名而来，第 161 行仍是 “Seoul, South Korea. PMLR 306”。官方样式发布后需要替换。
3. `references.bib`：
   - `anon2026reliabilityfloor` 的作者已公开（Agrahari & Joji，TMLR 2026），不应写作 Anonymous。
   - IRASim 用的是旧标题，WoW 应改为原题 “Wow, wo, val!”。
   - Oh 与 Vandergrift 两条缺 arXiv 号。
   - SureSim 的 “ICRA 2026” 尚未核实。
4. “ExactPhys” 命名有误导性：它没有延迟和噪声，并不“exact”。
5. “9 audited systems” 中只有 5 个真正跑了 Check 1，dWorldEval、WoW、WiW、VISER 只做了定性审计。
6. Check 1 中 q_{0.025} < 0.45 是没有理论依据的经验阈值，应改为等价检验或容差 null。
7. 图 1a 用虚线把互不相关的类别面板连起来；Impact Statement 在第 8 页与第 9 页之间断段。
8. P2 单测横幅写 U1–U5，实际跑了 U6；`figures/` 与 `results/` 下残留未引用的旧过程文件；fig3 与 fig4 的 PDF 文件名与正文图号对调。

## 6. 与原审计的对照

- **原双路红队（双 GO）过于乐观**：上面两项 P0 以及 P1-1 到 P1-5、P1-8 到 P1-10 都没有发现。它修好的 3 个 P0 确认已经修好。
- **P-Accept 给的 71.6%（Accept）偏高约 30–40 pp**：
  - 10 个对照同行全部是 ICML 2026 主会论文，没有 1 篇 Position，平均主题相似度只有 0.162，是靠 “proxy” 这类关键词凑上的。
  - 评审离线运行、不能联网，发现不了 Viola。
  - 它把 N_u 问题列为第 1 号缺口，却没有量化杀伤力，仍判 Accept。
  - 它的文字诊断（N_u、Prop 3.1 是初等结果、MuJoCo 定义藏在附录、K=4 时 EB 不稳）与本审计一致，并不苛刻。

## 7. Top-3 高杠杆修改（截稿 2027-01-22 前）

**1. 把核心检验改成“双样本、经过校准”的版本，并补正对照（对应 P0-1、P1-3、P1-4、P1-9）。**
- `simulate_oracle_null` 加入 `n_proxy_trials`，同时抽 Bin(N_u, p̃)/N_u 和 Bin(n, p̃)/n。CRN 设计下改用配对的参数或置换 bootstrap。
- 在 P2 中用新的 `env_tag` 重跑一遍 `real_target_gt`，作为孪生完美代理（3 个任务约 2 GPU·h），报告检验的 size 和 power 曲线。
- 在此基础上重算 19/37、13/15 和掩盖率。B=0 时一律判为 “Underpowered/ENV”，不要剔出分母。
- 把 “genuine failure” 改述为“拒绝完美代理 null”。更好的做法是改用容差 null（例如 τ ≥ τ_oracle − δ），这样最大的否决点会变成卖点。

**2. 清理数据与署名（对应 P0-2、P1-1、P1-2、P1-5）。**
- WorldEval 面板改名为 “FID（WorldEval 的次要指标）”，并撤回 “WorldEval 失败” 的表述；如果能拿到主评测器的逐 checkpoint 数据，就改用它。
- Ctrl-World 注明 n 与 τ 的来源，补上 IF 列；跨任务 pooling 统一标准，pooled 面板不报 Top-1。
- 37 个面板改为按约 12 组独立数据集分层报告。
- 补引 Viola 2611.41627、Noise Ceiling 与 Mogstad et al. 2024，并划清边界；刷新 `novelty_audit_log.json`。

**3. 按 Position track 的写法重构，并修好图表（对应 P1-6、P1-7、P1-10）。**
- 把两条 “Laws” 降格为附带经典出处的 Lemma 框，压缩到半页左右。腾出的篇幅写清楚“社区应改变的具体实践”（报告清单或 EvalCard），并加强反方论证。
- 5.2 节把扰动参数写进正文，补一个无噪声 target 消融和一组宽场景下 ρ_trial > 0.5 的正向相变对照，把单向否定 PPI 改为双向定界。
- 修好图 3a 的图例遮挡、`\times\text{--}` 负号粘连、Table 3 的舍入以及工具链的哈希与 preflight 问题。

## 8. 复现

```bash
D=experiments/bench04_wm_evaluator_audit
S=docs/audits/2026-12-14_bench04_audit_sims
python -X utf8 $S/twin_splithalf.py                    $D   # P0-1 实证一：切半孪生正对照（误判 15–42%）
python -X utf8 $S/twin_detn_matched.py                 $D   # P0-1 实证二：匹配 Det@n 孪生对照
python -X utf8 $S/finite_Nu_param.py                   $D   # P0-1 实证三：有限 N_u 参数模拟（WorldGym 83.3%）
python -X utf8 $S/two_sample_reaudit.py                $D   # P0-1 实证四：Gate P2 双样本重算（13/15 → 9/15）
python -X utf8 $S/reaudit37_twosample.py               $D   # P0-1/P0-2 实证五：37 面板双样本重算与存活评估（19/37 → 10–13/31）
python -X utf8 $S/forensic_audit_verify.py             $D   # 全量 75 子管线与真值逐位复算
python -X utf8 $S/scan_tables.py                       $D   # Table 3/4/5 全单元格扫描（检出 Table 3 .61 舍入偏差）
python -X utf8 $S/s0_seed_variance_decomposition.py    $D   # P1-4/P1-7：s_0 跨种子难度方差分解（1.30–1.76x SD，ICC <9%）
python -X utf8 $S/worldgym_pooled_df34_and_b0_audit.py $D   # P1-3/P1-9：WorldGym df=34 池化 B 与 Can@n=10 B=0 丢分母复现
python -X utf8 $S/top12_selection_bias_audit.py        $D   # P1-8：Top-12 按 NaiveSim vs real_target_gt vs Self 对比
python -X utf8 $S/crlf_hygiene_and_preflight_check.py  $D   # P1-11：CRLF/LF 封版哈希与历史 preflight pdftotext 差异复现
```

各脚本完整原始输出均已保存在 [`2026-12-14_bench04_audit_sims/outputs/`](2026-12-14_bench04_audit_sims/outputs/)；固定随机种子脚本在审计 A（Windows，Python 3.12，NumPy 2.4，SciPy 1.17）与审计 B（`autodl-ql-2`，Linux，Python 3.11，NumPy 2.2，SciPy 1.15）两台机器上输出逐行一致。
