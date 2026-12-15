# `BENCH-04`（ICML 2027 Position）返工后双路独立双盲法医红队 A/B 审计归档

- **审计日期**：`2026-12-15`
- **红队模式**：2 路无共享上下文独立双盲 `Model="inherit"` 法医审稿人，仅投喂 `main.tex`、`main.pdf`、实验/绘图源码、`results/*.json`、`data_public/*.json` 及官方一手 arXiv `.tex` 源码，严禁投喂任何作者自评/摘要。
- **初审结论**：红队 A `NO_GO`（P0=1, P1=6, P2=8）；红队 B `NO_GO`（P0=2, P1=6, P2=3）。所有缺陷均为纯 CPU 统计口径、一手构念归组与文本/版面问题，零 GPU 重跑即可 100% 闭环修复。

---

## 红队 A 摘要（统计、代码、数据对账与排版）
- **P0-1**：`simulate_oracle_null` 内层 `b_in=300` 未加 `(1+cnt)/(B+1)` 平滑导致 Plug-in 先验 10/32 面板出现零原子不可拒绝 bug（`obs_tau=-1.0` 仍判 `ENV`），且线性插值 `q025_cal` 与离散 `p_cal <= alpha` 不完全等价（导致 Table 4 Row #30 / #16 出现 `tau_obs vs CI` 矛盾）。
- **P1-1**：`Wide-Lift` 正向相变对照组正文遗漏披露同步降低 3× 外生噪声（`obs=0.002, act=0.008`）。
- **P1-2**：`WorldGym` 17-task `df=2 Bin(20)` 硬编码传入 `n=10` 而非 `n_eff=20`（L1108 / L368）。
- **P1-3**：`WorldArena 2.0` 正文误写 `$B \approx 0$`（实测 `0.338–0.625`）、敏感性带翻转描述不准及 `b_cal=200` 导致 Holm 地板偏粗。
- **P1-4**：Gate P2 `oracle_null_deattenuation` 在 `p_raw > 0.20` 时跳过 prepivoting 却仍标 `prepivoted: True`。
- **P1-5**：正文孪生 Type-I 写 `0.0%–3.7%` 与自家 U8 `4.0%` 冲突；Can `RealTwin` `rho_twin` 正文写 `0.184`（二次舍入，一次舍入应 `0.183`）；24 策略网格描述应区分 `w=128`（无 dropout/强 wd）与 4 个 `w=256` 正则化模型。
- **P1-6**：`VideoPhy-2` (`0.26` 仅限 prior baselines，自训 `AutoEval=0.37`) 与 `WorldPhy` (`0/7 baseline evaluators` 而非 `generators`) 表述微调。
- **P2-1..8**：Table 2 末行微碰、Eq (2) 编号掉行、Fig 2b 橙框压 10 pp 线、Fig 2/3b 引理号统一 `Lemma 3.1/3.2`、`\times/` 改 `{\times}/`、Appendix A.3 参数精确对齐、清理 `Ctrl-World` 硬编码旧摘要、`verify_manuscript_numbers.py` 补全 4 先验 + 散文数字 + `tau_obs < ci_lo <-> FAIL` 充要断言。

## 红队 B 摘要（外部一手 `.tex` 溯源、文献划界与 Position 定位）
- **一手数值核对**：SimplerEnv、WorldEval、WorldGym、Ctrl-World、WorldArena 2.0、dWorldEval 全部 **100% 逐位无错抄**；86/86 条 BibTeX 零幽灵零未引。
- **P0-1 (G39)**：`Ctrl-World` 的 IF 与 SR 系同一批 20 条真机轨迹的嵌套标注（$\mathrm{SR}\le\mathrm{IF}$），不得拆作 $M_{\mathrm{ind}}$ 中 2 个独立真机结果表，须合并为 1 个独立单元（SR 为主、IF 为同单元伴随列）。
- **P0-2 (G38)**：`WorldArena 2.0` `tab:engine_planner` 排的是 6 个世界模型在跨任务/跨机器人平台上的描述性能力（原作者 L755 明文免责），非同任务策略评测代理，须移出 Check 1 定量代理策略主池；诚实以真正提供逐策略真机-代理成对表的 **3 套系统（$M_{\mathrm{ind}}=7$ 独立真机任务表，24 面板）**为主分母，并将“公开成对表匮乏”升格为强 Position 论据。
- **P1-1**：`WorldArena 2.0` WM-RL 锚点复制应准确表述为 `across reward-design pairs`，并注明原作者已在 `tab:wm_only_correlations` 主动排除复制锚点作为主比较。
- **P1-2**：同红队 A P1-1（`Wide-Lift` 双因素披露）。
- **P1-3**：`dWorldEval` Appendix A.2 L58 已注明统一 `n=20 sim / 30 real`，修正 Table 2 措辞。
- **P1-5**：正文写明 SimplerEnv $K \ge 4$ 纳入标准（解释单列排除 WidowX Bridge $K=3$），附录披露 `RT-1 (Begin)` 在 Drawer 的 2-trial 安全截断与 VA 7–9 变体多倍放大。
- **P1-6**：补强单调偏移代理（monotone-but-biased proxy）讨论，并深化与 `Viola (arXiv:2611.41627)` 的互补对比。
- **P2-1..3**：`novelty_audit_log.json` 中 `2603.08546` 改 `cited: false`；`references.bib` 更新 `guo2025ctrlworld` (ICLR 2026) 与 `angelopoulos2024ppipp` (ICML 2024)；`public_proxy_panels.json` 修正 `WorldArena 2.0` 表行号为 `main.tex:L420-450`。

---

## 复检闭环裁决（2026-12-15 13:24）

两路无共享上下文独立双盲红队均已完成源码、JSON、单元测试、独立小样本压测及编译后 `main.pdf`（17 页、正文 7.98 页）逐页复检：

| 独立红队 | 复检裁决 | 残余缺陷计数 | 关键实测验证摘要 |
|---|---|---|---|
| **红队 A** (`cfe5f71a`) | **`GO`** | `P0=0 / P1=0 / P2=0` | `gateP1 --unit_test` 9/9 PASS（U8 孪生 Type-I=`3.7%<=4.0%`，U9 PASS）；`gateP2 --unit_test` 7/7 PASS（U7 分半孪生=`1.0%`）；遍历 P1 96 格 + FID 24 格 + P2 42 格 = 162 格 **0 例 IFF 违例**；`obs_tau=-1.0` 8/8 100% 拒绝；独立小样本压测 `K=6,n=27 -> 0.4%`、`K=6,n=10 -> 1.6%`、`K=24,n=10 -> 1.5%`；`verify_manuscript_numbers.py` 551 格 0 DIFF；`0 Overfull \hbox`；正文严控 Page 8 底部、Impact Statement 居 Page 9 左栏顶。 |
| **红队 B** (`65a3f770`) | **`GO`** | `P0=0 / P1=0 / P2=0` | `Ctrl-World` SR/IF 合并为单独立单元（G39）；跨平台 `WorldArena 2.0` 移出 Check 1 主池（G38），新主池为 **3/9 系统、24 面板（12 主+12 切片）、$M_{\mathrm{ind}}=7$**（5/7 主 $N_u$ 拒绝，3/7 保守 $N_u=n$ 拒绝，表内 Bonferroni+7 表 Holm 最强 `p=0.0559`）；旧口径全文正则扫描 0 残留；86 条 BibTeX 0 幽灵 0 未引。 |

- **P-Accept v3.0 同赛道离线盲审（最终 18 页成稿复测，`STANDARD PROTOCOL VERIFIED`）**：沿用经 arXiv 核验下载的 10 篇正式录用 `ICML 2026 Position Paper Track` 全文 PDF（13–20 页），对含新增 Table 5（$H_{0,\mathrm{rank}}$）与 Appendix E / Table 10（Mogstad 2024 同时排名置信集）的最终 18 页 `main.pdf` 执行全流程零泄漏隔离盲审（`K=10, M=3`, 全内页视觉脱敏 + 独立维度分叉 + `#2/#5/#8` 双向正反辩论），产出 `experiments/bench04_wm_evaluator_audit/p_accept_icml2027_position/p_accept_icml2027_zh.pdf`：**`Strong Accept`**（由补表前 `Accept` 升档）· 标称 $P(\text{Accept})=93.7\%$（90% CI `[81.7%, 98.4%]`，G40 低相似度 `mean_sim=0.136` 折算约 `79%–84%`）· $P_{\text{1-shot}}=76.4\%$（折算约 `61%–66%`）· 六维均 `100.0%` 同行百分位（均值排名 `1.00/11`, $\sigma_{\mathrm{perm}}=0.000$）· `#2/#5/#8` 双向对决 **`3/3` 全胜**（100% 换位一致，均优势 `+2.17 / 3`）。

---

## 增量增补项法医复核裁决（2026-12-15 11:27，0-GPU 补齐 Top-1 / Top-2）

按用户指示补齐 **① 24 面板单调保序零假设敏感性检验 $H_{0,\mathrm{rank}}$ + PAVA 拟合（`U10` / Table 5）** 与 **② Check 3 Mogstad et al. (2024) 95% 同时排名置信集实算（`U11` / Appendix E / Table 10）** 后，由红队 A（`cfe5f71a`）完成独立代码、统计压测、全表对账与 18 页成稿逐页目检：

| 独立红队 | 增量复核裁决 | 残余缺陷计数 | 关键实测验证摘要 |
|---|---|---|---|
| **红队 A** (`cfe5f71a`) | **`GO`** | `P0=0 / P1=0 / P2=0` | ① **$H_{0,\mathrm{rank}}$ 零窥探与压测**：`_rank_align_marginal` 对 `s_obs` 做 20 次随机置换输出逐位一致（`atol=1e-15`）；PAVA 满足单调与逐块 KKT 均值条件；`U10` 良性压缩 $g(p)=0.30+0.40p$ 误拒率由 `60.0%` 压至 **`0.5% <= 4.0%`**，独立非线性压测 $g(p)=0.25+0.5\sqrt{p}$ 为 **`0.7%`**；24/24 面板原始浮点与 Table 5 三位小数 **0 例 IFF 违例**（`3/7` 独立表 / `4/12` 主面板 / `8/24` 全表保持拒绝）。<br>② **Mogstad (2024) 覆盖率压测**：`U11` **`100.0% >= 93.0%`**；独立边界压测近距 `99.3%`、小样本 `100.0%`、全相等边界 `92.7%`；Table 10 全格与 JSON 100% 一致。<br>③ **零回归与版面**：`gateP1 --unit_test` **11/11 PASS（U1–U11）**；`verify_manuscript_numbers.py` **791 格 0 DIFF**；`audit_preflight.py --strict` **0 ERROR**；`main.log` **0 Overfull `\hbox`、0 Undefined**；18 页 `main.pdf` 实拍确认正文严格止于第 8 页底部（$\le 8.00$ 页），第 9 页左栏顶部为 `Impact Statement`，Table 5（p15）与 Table 10（p18）无溢出压线。 |

- **台账与封版状态**：当前台账严格保持 `L3_REWORK`（严禁自封 `L5_SEALED`），等待用户最终复审拍板是否封版/提交。
