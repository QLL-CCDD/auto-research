# `BENCH-01 ⊕ BENCH-04`（ICML 2027 Position）返工任务单与止损验收清单

> **依据**：双路独立审计合并报告 [`2026-12-14_bench04_position_dual_independent_audit.md`](2026-12-14_bench04_position_dual_independent_audit.md)（`NO_GO`，`P0=2 / P1=11 / P2=8`）  
> **目标截稿日**：ICML 2027 Position Paper Track（摘要 `2027-01-14` / 全文 `2027-01-22`，正文 `≤ 8.00` 页 + `Impact Statement`）  
> **预计总返工成本**：约 `1–1.5 周`（其中 GPU 算力仅需 `~2–3 GPUh` 跑 `Gate P2` 孪生正对照与宽场景/无噪消融，其余全部为 `< 1 min` 0-GPU CPU 脚本与文本重构）。

---

## 一、两道硬性止损关卡（Stop-Loss Milestones）

| 节点日期 | 必交产物 | 量化放行标准（Pass Criteria） | 未达标处置 |
|---|---|---|---|
| **Milestone 1**<br>`2026-12-21` | 1. 升级双样本校准后的 `run_position_gateP1_unified_audit.py`（含 `U8` 正对照单测）；<br>2. `Gate P2` 新增独立 `env_tag="real_target_twin"` 的 24×128 孪生运行 + 无噪 target 消融 + 宽场景高 $\rho_{\mathrm{trial}}$ 正向对照（≤ 3 GPUh）；<br>3. 清理 `WorldEval-FID` 错位后的新面板汇总 JSON | ① 孪生完美代理在所有真实 $(n_{\mathrm{real}}, N_u)$ 配置下的第一类错误率落回 `≤ 4.0%`（名义 `2.5%`）；<br>② 剔除 `WorldEval-FID` 后，按独立真实数据集计仍至少有 **≥ 3 组独立真实数据集**（如 `SimplerEnv`、`WorldGym Pooled-51`、`Gate P2`）稳定检出代理失配，且 $n=10\text{--}20$ 低检出功效结论保持成立 | 立即止损降级投 **TMLR** 或 **ICML/RSS Workshop**，释放 ICML 2027 Position Track 唯一配额 |
| **Milestone 2**<br>`2027-01-08` | 1. 全文重构完稿 PDF（含 `Viola 2611.41627` 正面划界、Noise Ceiling 归功、全部图表重绘）；<br>2. `novelty_audit_log.json` 刷新至 `stage="pre_deadline"`（含被审语料组合指纹检索）；<br>3. 新一轮无上下文独立红队复审 + 同赛道校准盲评 | ① 无新增直接撞车“双侧有限样本校准检验协议”的同期论文；<br>② 独立冷读审稿人能用一句话清晰说出本文相对 `Viola 2611.41627` 与 `ICLR #50440` 的不可替代实操增量；<br>③ `audit_preflight.py --strict`、`lint_repo_hygiene.py --strict` 与全表单元格校验脚本 `0 ERROR` | 若与新出预印本撞车或无法与 Viola 拉开区分度，转投 TMLR |

---

## 二、逐项返工任务单（按优先级分派，精确到文件、行号与验收断言）

### A. 阻断级硬伤闭环（`P0-1`、`P0-2` —— 必须 100% 清零）

#### `[TASK-P0-1]` 将前向零检验升级为校准过的双侧有限样本零包络，并补入真孪生正对照
- **涉及文件与行号**：
  - `experiments/bench04_wm_evaluator_audit/run_position_gateP1_unified_audit.py:224-281`（`simulate_oracle_null`）、`284-360`（`analyze_panel`）、`658-713`（`run_unit_tests`）
  - `experiments/bench04_wm_evaluator_audit/run_position_gateP2_confounder_free_ppi.py:115-208`（`oracle_null_deattenuation`, `subsample_n_detection_power`）、`720-835`
  - `experiments/bench04_wm_evaluator_audit/wm_evalcard/auditor.py`
  - `experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.tex:65, 120, 126-138, 146-175, 328-331, 446-545`
- **具体修法**：
  1. 在 `simulate_oracle_null` 与 `oracle_null_deattenuation` 中显式引入代理侧采样预算参数 `n_proxy_trials: Optional[int]`：当 `n_proxy_trials` 有限时（`WorldGym` $N_u=10$、`Ctrl-World` $N_u=20$、`Gate P2` $N_u=128$；`WorldArena 2.0` 原文未声明则并报 $N_u \in \{n, 100\}$ 敏感性区间），每次蒙特卡洛同时独立抽样 $\hat{p}_k^{(b)} \sim \mathrm{Bin}(n_k, \tilde{p}_k)/n_k$ 与 $\hat{S}_k^{(b)} \sim \mathrm{Bin}(N_{u,k}, \tilde{p}_k)/N_{u,k}$ 计算 $\tau_b(\hat{S}^{(b)}, \hat{p}^{(b)})$；并校正 plug-in/EB 二阶估计偏差（如 bootstrap studentization 或精确校准分位数）使有限 $N_u$ 下第一类错误率对齐名义 $2.5\%$（可选并报容差零假设 $\tau_{\mathrm{true}} \ge 1 - \delta$）。
  2. 在 `Gate P2` 中用独立盐值 `env_tag="real_target_twin"`（物理配置与 `real_target_gt` 100% 相同，仅外生传感/执行噪声流独立）跑完 `24 × 128` 试次，作为主文与图 1b 的**实验正对照基线**（同时展示完美孪生代理在 $n \in \{10, 20, 40, 128\}$ 下的实测误报率曲线）。
  3. 同步更新全文所有受影响的统计数字（如 `Gate P2` `@128 FAIL` 从 `13/15` 更新为校准后的 `9/15` 及对应的掩盖率/检出率，31 个有效公开面板更新为 `10–13/31` 并按独立数据集分层汇总）。
- **验收标准**：
  - `twin_splithalf.py`、`finite_Nu_param.py` 与 `Gate P2` `real_target_twin` 在新检验下的误判率全部 `≤ 4.0%`（`--unit_test` 新增 `U8` 硬断言，不过直接 `AssertionError`）。

#### `[TASK-P0-2]` 纠正 `WorldEval` 审计靶标错位
- **涉及文件与行号**：
  - `experiments/bench04_wm_evaluator_audit/data_public/public_proxy_panels.json`（`worldeval_2505_19017` 节）
  - `experiments/bench04_wm_evaluator_audit/run_position_gateP1_unified_audit.py:815-828`
  - `experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.tex:171, 246, 255-268`（Table 2）、`470-476`（Table 4 #23–28）
- **具体修法**（二选一或组合）：
  - **方案 A（推荐）**：将附录 Table 3 的 6 个 `FID` 面板从“世界模型主评测器胜负面板池”中移出（主面板池减为 31 面板，或在 `WorldEval` 论文/公开附录能提取到 `Gemini-2.0` 主评测器逐策略散点数据时改为审计其主评测器），并将 Table 3 `FID` 数据单独移入第 3.1 节作为 **Proposition 3.1（无界视频距离指标 `-FID` 在 6/9 零成功率检查点上的零底相关性膨胀，且与 `WorldEval` 原文 §4.3 自述局限完全印证）** 的正面教学案例！
  - **方案 B**：若保留在附录全表中，必须将所有面板 ID 与正文表述明确改名为 `WorldEval-FID (secondary cheap metric)`，在正文明文引用 `WorldEval` §4.3（*"effectiveness diminishes for intricate tasks like Table Busing"*）对该次要指标的自我免责，**严禁在任何位置写 `"WorldEval collapses"`**，并在 Table 2 中区分 `WorldEval (Policy2Vec + Gemini-2.0 primary judge, avg r=0.942)` 与 `WorldEval (Appendix FID pre-filter)`。
- **验收标准**：
  - `grep -n "WorldEval Task" main.tex` 零未限定 `-FID` 的主系统崩溃指称；`data_public/public_proxy_panels.json` 新增 `extracted_metric_col: "neg_fid"` 与 `is_authors_primary_method: false` 元数据。

---

### B. 重要方法学、文献、消融与版面缺陷闭环（`P1-1` 至 `P1-11`）

| 工单号 | 对应缺陷 | 精确文件与行号 | 具体修法 | 验收标准 |
|---|---|---|---|---|
| `TASK-P1-1` | 漏引 Viola `2611.41627` 且查重日志停留在 `gateA` | `main.tex:86-112`（Scope & Attribution）、`references.bib`、`novelty_audit_log.json` | 补引 `viola2026ninetysix`（`arXiv:2611.41627`），在 Scope 框与 Section 2 明确对比：Viola 假设印刷比例无误差推导最坏几何后悔上界（`evalceil`），本文解决有限试次 $(n, N_u)$ 与有噪 VLM 评委（$\kappa_J$）下的统计去衰减检验与配对试次 PPI 相变；用 `batch_novelty_fetch.py` 刷新 `novelty_audit_log.json` 至 `stage="freeze"`（截稿前 14 天再刷 `pre_deadline`）。 | `references.bib` 与 `main.tex` 含 `2611.41627`；`novelty_audit_log.json` `stage` 为 `freeze` 且含语料组合指纹查询。 |
| `TASK-P1-2` | 37 面板伪重复与 `"not double counting"` 失实表述 | `main.tex:65, 146-175`、`run_position_gateP1_unified_audit.py` | 删除 `main.tex:166` 的 `"not a double-counting artifact"`；将主文 headline 改为**按独立真实结果向量（约 10–11 组独立真机实验表）分层汇总**，把 `Top-4`、`Close-34`、`Pour10/Wipe10` 明确归为附录条件子集敏感性分析，不与全量面板直接相加凑总分母，也不跨相关面板套独立假设的 Holm-FWER。 | 摘要与 Table 1 首列主指标均以独立真实数据集为单位，子集切片单列于旁。 |
| `TASK-P1-3` | `WorldGym` 17-task `Bin(20)` 误称 `"exact"` 且对 $B$ 自由度/$N_u$ 敏感 | `main.tex:172, 258`（Table 2）、`run_position_gateP1_unified_audit.py:768-814` | 删除 `"exact half-step grid"` 措辞，说明 `{0, 0.5, 1}` 单试次三值打分的真实方差介于 Bhatia–Davis 上界 `Bin(10)/10` 与独立半步下界 `Bin(20)/20` 之间；并报跨任务池化 $B$（$df=34$）与双样本 $N_u=10$ 下的敏感性结果（`Pooled df=34 + N_u=10` 下 `Bin(10)` $p=0.138$ `ENV`、`Bin(20)` $p=0.005$ `FAIL`），在正文与 Table 2 诚实定性为**模型假设敏感的统计边界情形（Boundary / Inconclusive）**，撤回“已证实失败”定性。 | `main.tex` 无 `"exact half-step"`，Table 2 `WorldGym` 17-task 标为边界敏感而非单边失败。 |
| `TASK-P1-4` | `Gate P2` 24 策略共享 CRN 种子/噪声流致独立二项 null 偏宽 | `run_position_gateP2_confounder_free_ppi.py:151-208, 653`、`main.tex:328-331` | 在 `Gate P2` 子抽样功效分析中改用（或并报）**按列（episode seed 簇）有放回/无放回重抽样的配对经验零分布（Cluster / Paired-Seed Bootstrap Null）**，消除策略间 CRN 正相关（实测种子均值 SD 为独立二项的 `1.30x–1.76x`）对独立二项 null 的展宽偏差，并在正文披露 CRN 设计。 | `P2` JSON 同时输出独立二项 null 与配对列重抽样 null 下的误报率与检出率。 |
| `TASK-P1-5` | `Ctrl-World` vs `VISER` 跨任务 pooling 双标、未说明反推 $n=20$、漏报 `IF` 列 | `main.tex:170, 207, 255-268`、`data_public/public_proxy_panels.json` | ① 明确区分“单策略跨任务难度相关（`VISER` $K_{\mathrm{policy}}=1$，零策略对比对）”与“多策略×多任务混池（`Ctrl-World` $3\times 7=21$，仍混入任务难度方差）”；② 对 `Ctrl-World` 补算其逐任务 $K=3$ 平均 $\tau$（与 `WorldGym` 同口径），补报同表 `Instruction Following` 列（$r=0.968, \text{MMRV}=0$），并注明 $n=20$ 系由 `0.05` 刻度反推、$\tau$ 系本文自算。 | `Ctrl-World` 同时含 `SR` 与 `IF` 两列及逐任务均值，明确标注 `n=20 (inferred)`。 |
| `TASK-P1-6` | 两条“Certification Laws”包装过度且缺经典 Noise Ceiling 归功 | `main.tex:86-95, 123-138, 180-228`、`references.bib` | ① 将“Two Analytical Certification Laws”降调为“Analytical Diagnostics / Operational Lemmas”，把 `Prop 3.1`（注明系 point-biserial 无界极限，并补充 $[0,1]$ 有界代理 $S_f=0$ 时的非渐近闭式项）与 `Prop 3.2`（明确冠名 `after Bross 1954; Rogan & Gladen 1978`，注明 $n_{\mathrm{eff}}=\kappa_J^2 n$ 为局部替代近似且在 $\mathrm{MDE}>100\text{ pp}$ 时改用精确二项功效或标 `Vacuous (>100 pp)`）压缩至约半页；② 补引心理测量/计算神经 **Noise Ceiling**（Spearman 1904; Nili et al. 2014; Schrimpf et al. 2018）与计量排序置信集（Mogstad et al. 2024），腾出篇幅强化 Position Track 核心社区行动路线图与反方辩论。 | `Prop 3.1/3.2` 篇幅压缩、无 `>100 pp` 裸 Wald 数字、已引 Spearman/Nili/Mogstad。 |
| `TASK-P1-7` | Section 5.2 $s_0$ 可解释方差天花板（3%–17%）未点破，缺无噪 target 与宽场景正向对照 | `run_position_gateP2_confounder_free_ppi.py:570-630`、`main.tex:322-365` | ① 在 Section 5.2 正文直接用紧凑 4 行微表列出 `Target`（1 步延迟 + 独立传感/执行噪声）与 5 个代理的物理差异（避免将 `ExactPhys` 误读为零失配）；② 给出 $s_0$ 可重复性上限解释（窄桌面出生框 + 400 步独立执行噪声使 $s_0$ 仅占单试次方差 <17%）；③ 补跑 **无噪 target 消融**（分离“随机执行噪声”与“确定性接触分岔”）以及 **1 组宽初始位姿/多场景协变量正向对照**（展示当场景异质性推高 $\rho_{\mathrm{trial}} > 0.55$ 时 PPI++ 效率跃升至 $>1.5\times$，与 `SureSim`/`SCAPE` 形成双向相变闭环）。 | Section 5.2 含代理扰动定义表、无噪消融与 $\rho_{\mathrm{trial}}>0.5$ 正向相变点。 |
| `TASK-P1-8` | `Gate P2` 附录 Table 5 `Top-12` 固定按 `NaiveSim` 选取且零披露 | `run_position_gateP2_confounder_free_ppi.py:804-805`、`main.tex:518-545` | 将主 `Top-12` 指标改为按真实目标环境 `real_target_gt` 的前 12 名竞争策略计算（并可在括号或补充列并报各代理自身预测 Top-12），在表注中明确写明选择基准。 | `P2` 代码与 Table 5 显式使用并说明 `real_target_gt` Top-12。 |
| `TASK-P1-9` | 小 $K$（$K=3,4$）Louis-EB 方差估计不稳定及 $B=0$ 返回 `UNCOMPUTABLE` 静默丢分母 | `run_position_gateP1_unified_audit.py:200-248`、`run_position_gateP2_confounder_free_ppi.py:104-195`、`main.tex:425-442` | ① 明文规定当 $s_{\hat{p}}^2 \le \bar{v} \Rightarrow B=0$（观测方差完全落入二项抽样噪声内）时，确定性归入 `ATTENUATION_CONSISTENT (Underpowered)`，禁止返回 `UNCOMPUTABLE` 并从 `valid_reps` 分母剔除（消除 `Can@n=10` `198/200` 偏置）；② 对 $K \le 4$ 面板同时对 $B$ 做不确定性传播或规定以连续 Jeffreys / 跨任务池化 $B$ 为主。 | `valid_reps == 200/200` 全满，Appendix A.3 写明 $B=0$ 确定性回退规则。 |
| `TASK-P1-10` | 图 3a 图例遮挡数据点 + 全文 10+ 处 `× –0.88×` 负号粘连 + 图 1b/4b 压线 | `manuscript_icml2027_position/build_figures.py:126, 286, 342`、`main.tex:317, 335, 559-561, 589` | ① `build_figures.py`：将 Fig 3a 图例移至坐标轴上方框外 `bbox_to_anchor=(0.5, 1.15)` 或下扩 `ylim`，彻底露出 `SimplerEnv VM` 在 $\tau=0.000$ 与 $+0.333$ 的两个绿点；微调 Fig 1b 注释框与 Fig 4b 图例避开折线与基准虚线，并统一 Fig 4b 图注范围与所画曲线；② `main.tex`：全局将 `$A\times\text{--}B\times$` 替换为 `$A{\times}\text{--}B{\times}$`（消除 `0.41 × –0.88×` 负号错觉）。 | 150-DPI 渲染目检 0 图例遮点、0 压线、`main.tex` 零裸 `\times\text{--}`。 |
| `TASK-P1-11` | 跨平台 CRLF/LF 哈希不一致、`audit_preflight.py` 误报与 `verify_manuscript_numbers.py` 未扫表格 | `scripts/audit_preflight.py`、`scripts/lint_repo_hygiene.py`、`verify_manuscript_numbers.py` | **前两项仓库工具已在本 PR #5 直接修复落地**；返工重封版时统一用 `git cat-file blob HEAD:<path> \| sha256sum`（LF）记录哈希，并将 `scan_tables.py` 的全表逐单元格比对逻辑并入 `verify_manuscript_numbers.py`。 | Windows 与 Linux 双平台跑 `audit_preflight.py` 与 `lint_repo_hygiene.py` 均 `0 ERROR`。 |

---

### C. 轻微抛光项清单（`P2-1` 至 `P2-8` —— 随完稿一并顺手清零）

1. **`[TASK-P2-1]`** `main.tex:359`（Table 3）：`Lift | ActPert` 的 `.35/.61` 修正为 `.35/.60`（原始 $r=0.6046$，避免从附录 `.605` 二次舍入），并将第 5 列混合“掩盖率 / 误警率”拆开或统一为同一方向（如统一报 `Det@10` 检出/误报率）。
2. **`[TASK-P2-2]`** `manuscript_icml2027_position/icml2027.sty:161`：关注 ICML 2027 官方宏包发布（当前占位文件第 161 行仍含 `Seoul, South Korea. PMLR 306` 2026 地点字符串，盲审模式虽不印出，正式提交前须替换为官方 `icml2027.sty`）。
3. **`[TASK-P2-3]`** `references.bib`：将 `anon2026reliabilityfloor`（`J2Yg9vJcYb`）更新为实名发表版 **Tautik Agrahari & Jeff Joji (TMLR 2026)**；更新 `zhu2024irasim` 为新版标题 *IRASim...*；核实 `badithela2026suresim` 会议状态；补齐 `oh2026position` 的 `arXiv:2605.17273` 链接；将 `fan2026woweval` 标题还原为精确原名 *Wow, wo, val!...*。
4. **`[TASK-P2-4]`** `main.tex` & `Gate P2`：将 `ExactPhys` 更名为 `NoiselessZeroDelaySim`（或 `NominalPhys`），避免读者误以为它与含 1 步延迟和噪声的 `real_target_gt` 具有完全相同的马尔可夫转移核。
5. **`[TASK-P2-5]`** `main.tex:255-268`（Table 2）：明确说明 9 个被审系统中哪些具备逐策略公开散点进入了 Check 1 定量面板检验、哪些因原论文未开源逐策略表仅作协议/结构审计。
6. **`[TASK-P2-6]`** `main.tex:373`：为 Check 1 中的经验退化阈值 $q_{0.025} < 0.45$ 补充统计功效含义说明（或直接用检验对目标效应量 $\Delta\tau$ 的统计功效 $< 80\%$ 替代硬编码常数 `0.45`）。
7. **`[TASK-P2-7]`** `build_figures.py`（Fig 1a）& `main.tex:395`：① Fig 1a 横轴为 4 个离散先验类别，去掉误导连续趋势的折线改为分组柱状/点图；② 微调正文间距 5–10 行或加 `\newpage`，避免 `Impact Statement` 在第 8 页底部仅留 4 行跨页断段；③ 将 `fig3_*.pdf` 与 `fig4_*.pdf` 的文件名和正文图号对齐，清理 `figures/fig1_five_stage_cascade.*` 与 `results/gateA_wm_audit.json` 等废弃历史文件。
8. **`[TASK-P2-8]`** `run_position_gateP2_confounder_free_ppi.py`：将 `--unit_test` 打印横幅 `Running U1-U5` 更正为 `Running U1-U6`。
