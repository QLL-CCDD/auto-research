# 红队审计报告：[Position #1 · BENCH-01 rank inversion]

**审计对象**：`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.tex` & `main.pdf`（含 `build_figures.py`、`figures/`、`bench_selection_audit.py`、`run_*.py`、`results/*.json`）  
**基准仓库**：`auto-research`（commit `2a261e5`，只读核验）

---

## 一、一句话核心机制（通用 ML 语言）

当代理评估器（proxy evaluator）在“极弱基线截断（floor inflation）/跨任务跨度混叠/单轴低维压缩/终态与过程指标混用/小样本二项检验欠功效（underpowered）”下运行时，全局相关性（Pearson $r$）会被极端值虚高，但剥离底部基线后的竞争域保序性（Kendall $\tau$）与邻近排名可区分性崩溃；作者据此主张停止堆砌资产规模，改用一套零重建五门禁报告规范（floor-stripped $\tau$/MMRV、跨策略检验、$\mathrm{eRank}$/$\mathrm{PC1}$ 维度门禁、组合扰动与过程指标分离、任务分层双样本 Wald 显著性分档与 MDE 披露）。

---

## 二、预测 ICML 2027 Position Track 分数与定级

- **预测分数**：**4.0 / 10**（若与同仓库姐妹稿 `BENCH-04` 并投 ICML 2027，双篇共同送审/重合审稿人识别后的组合风险可压低至 **2.5–3.0 / 10**）
- **定级**：**高危（建议大改并重新切分定位，或退一步保留为单一 Position 生态中的附属性审计并让位于更扎实的 `BENCH-04`）**
- **最致命判词**：**论文一面痛批整个机器人评测界忽视统计显著性与复现透明度，一面却对自身全部 8 个基准、几乎所有小样本子集（$N=3\sim 10$）的 $\tau$/$r$/MMRV 零报置信区间（95% CI 实则宽达 $[-1.00, +1.00]$）、将 50% 功效临界值误标为 MDE、隐藏实证消融中表现最好但源于数据噪声混杂的 `sim_vis_only` 对照组、且仓库内缺失全部 8 篇原始 `.tex` 数据源导致“一行脚本端到端可复现”与“5 门禁 CLI 工具”均名不副实。**

---

## 三、真实亮点（≤ 2 条）

1. **五类“排行榜失效模式”的故障分类与部分一手表格拆解直观且击中痛点**：例如指出 `VISER`（`arXiv:2605.06311`）用单策略跨任务相关性（0 个跨策略真机对比）冒充策略选择保真度、用 `RoboDojo`（`arXiv:2607.04434`）展示去除地板后竞争子集排序崩塌、用 `LIBERO-Pro2.0`（`arXiv:2610.24587`）和 `RoboInF`（`arXiv:2611.30555`）揭露组合扰动与终态别名（TR vs JR）反转；这几类现象直击具身社区痛点，作为 Position 叙事底盘有说服力。
2. **Position 文本格式干净、不超页**：正文（含图表与 Conclusion）在第 8 页上部第 394 行结束，Impact Statement 与 References 完整留在第 8 页内（未溢出到第 9 页），无匿名作者泄漏或工程内部代号残留进 `main.pdf`。

---

## 四、重点专题核查（回答指派的 4 个核心问题）

### 专题 A：“8 个 benchmark 法医审计”的数据来源与抄录准确性核查
1. **数据并非自己跑出来的，而是从公开论文表格提取——但“全自动从官方 `.tex` 源码解析”的声称仅成立一半**：
   - `main.tex:L53`、`L60`、`L374` 声称“directly recomputing every metric from official published LaTeX tables... deterministically reproducible from a single open-source script (`run_eight_bench_forensic_audit.py`)”。
   - 核查源码发现：**仓库内根本没有 `data/` 目录**（`robodojo_tex`、`liberopro2_tex`、`roboinf_tex`、`meta_tex` 全部缺失，亦无下载脚本或 arXiv API 校验清单），且所有脚本均硬编码作者个人 Windows 路径 `Path(r"C:\Users\33539\Desktop\auto\auto-research\experiments\bench01_rank_inversion_dafc")`（`run_eight_bench_forensic_audit.py:L20`、`run_stage2_five_bench_audit.py:L18`、`run_pilot_partA_robodojo_audit.py:L22`、`bench_selection_audit.py:L185`、`build_figures.py:L27`、`analyze_p69.py:L7`），Linux/第三方环境无法直接运行。
   - 更关键的是：`run_eight_bench_forensic_audit.py:L429` 只解析了 3.5 个基准的 `.tex`（`meta_tex`、`liberopro2_tex`、`roboinf_tex` 及 `robodojo_tex/table/real_benchmark.tex`）；而 **`SimplerEnv`、`VISER`、`Sim-Real Recipe` 并非程序化解析 `.tex`，而是在 `run_stage2_five_bench_audit.py:L41-67, L105-111, L137-149` 中人工硬编码为 Python 字面量数组**；同时 `run_stage2_five_bench_audit.py:L6` 注释宣称包含 `SimplerEnv Bridge (3 policies x 4 tasks)`，源码中实际完全未审计 Bridge。
2. **`search_web` 抽查对照原论文的结果**：
   - **大部分核心数字真实源自对应 arXiv 论文**（`2405.05941`、`2605.06311`、`2606.04233`、`2606.10366`、`2607.04434`、`2610.24587`、`2611.30555`、`2611.37509` 经检索均证实为真实论文，且检索核实到一致的关键原表数值：如 `SimplerEnv` Google Robot `0.853/0.920/0.760/0.907/0.293/0.133` 与 `0.898/0.813`、`VISER` 的 Octo `0.9988` / OpenVLA `0.8496` / avg `0.92` / `0.417, 0.083, 0.100, 0.433`、`Sim-Real Recipe` 的 `11,800` sim + `1,115` real rollouts、`RoboDojo` 的 `11.41` ($\pi_{0.5}$)、`18.32` (X-VLA Prec)、`12.0`/`22.9`、`RoboInF` 的 `861` 测试分支/episode 及 `JR/TR`、`BenchmarkAudit` 的 ~80% 不显著率）。
   - **但核查发现两处明显出处/归因偏差**：
     1. **`VISER` 表号张冠李戴**：`main.tex:L94` 称 *"Auditing Table 2 of Zhu et al. (2026)"*（源自 `run_stage2_five_bench_audit.py:L104` 注释 `sec/6_experiment.tex Table 2`）。但 `search_web` 检索 `arXiv:2605.06311` 证实：论文编译版的 **Table 2** 是高光消融表（`Grasp Eggplant / Put Eggplant into Pot`: `10%` vs `90%` vs `100%`），而包含 Octo `0.9988`、OpenVLA `0.8496` 及 `0.417/0.433` 的 sim-to-real 相关性表在原论文是 **Table 5**（作者只看章节 `.tex` 源码数第 2 个 table 导致表号错误）。
     2. **`SimplerEnv` Headline Claim 归因不准**：`Table 1`（`main.tex:L73`）将 `Google Robot VM mean r=+0.911, \tau=+0.806` 列为 SimplerEnv 的“Headline Claim”，但检索 `arXiv:2405.05941` 显示 SimplerEnv 原论文报告的是 Pearson $r$ 与 MMRV，并不主打 Kendall $\tau=+0.806$（该值系 `bench01` 自己对 5 任务求宏平均所得）。

### 专题 B：rank inversion / Kendall $\tau$ 统计是否有置信区间（CI）？
- **答案：几乎完全没有！** 全文 8 个基准的所有 Kendall $\tau$、Pearson $r$、MMRV 均只报单点估计（仅 `Table 4` 附带了 1 个失败消融的 `SQUARE` $\Delta\text{MMRV}$ bootstrap CI `[-8.59, +7.66]`）。
- **我们在隔离脚本中用 2,000 次 bootstrap 重抽样补算 95% CI 后发现严重问题**：
  - `RoboDojo` 全量 $N=10$：`Sim-Avg` $\tau=+0.378$（95% CI **$[-0.26, +0.80]$**，$p=0.141$；JSON 双边精确 $p=0.156$），$r=+0.700$（95% CI **$[-0.04, +0.95]$**）——连全量本来就已经跨过 0！
  - `RoboDojo` `Active-8`（$N=8$）：`Sim-Avg` $\tau=+0.071$（95% CI **$[-0.67, +0.71]$**），`Sim-Prec` $\tau=0.000$（95% CI **$[-0.73, +0.58]$**）。
  - `RoboDojo` `Competitor-7`（$N=7$）：`Sim-Avg` $\tau=-0.238$（95% CI **$[-1.00, +0.41]$**，$p=0.562$），`Sim-Prec` $\tau=-0.238$（95% CI **$[-1.00, +0.41]$**）。
  - `SimplerEnv` `Top-4`（$N=4$，仅 6 对）：`Pick Coke Can` VM $\tau=0.000$（95% CI **$[-1.00, +1.00]$**），`Close Drawer` VM $\tau=+0.333$（95% CI **$[-1.00, +1.00]$**）。
  - `LIBERO-Pro2.0`（$N=5$）：`Hold` vs `Composed20` $\tau=0.000$（95% CI **$[-1.00, +1.00]$**，精确 $p=1.000$），且第 1 名 $\pi_{0.5}$（$41.62\%$）与第 2 名 `Cosmos`（$39.75\%$）仅差 **1.87 pp**——远小于正文自己给 `LIBERO-Pro2.0` 标的 MDE **9.2 pp**（按 80% 功效实为 13.9–15.7 pp），用作者自己的 G5 门禁判定，这两者本身就在噪声带内不可区分！

### 专题 C：与 benchmark 评测可靠性文献（2021–2026）的撞车与遗漏
**撞车极度严重，且相关核心文献在 `references.bib` 中几乎全部缺引（只引了 `Jiang et al. 2026` 一篇）**：
1. **Agarwal et al. (NeurIPS 2021), `arXiv:2108.13264`**（*Deep Reinforcement Learning at the Edge of the Statistical Precipice* / `rliable`）：**未引用**。已系统批判小样本点估计排名陷阱，提出分层 bootstrap CI、性能分布曲线与统计并列处理，直接覆盖本稿“欠功效排行榜不能靠点估计宣称 SOTA”的核心诉求。
2. **Perlitz et al. (2024), `arXiv:2407.13696`**（*Benchmark Agreement Testing Done Right: A Guide for LLM Benchmark Evaluation* / `BenchBench`）：**未引用**。专门研究 benchmark 间 rank correlation（$\tau/\rho$）如何受模型池选取、聚合方式与粒度偏差扭曲，并给出标准化 BAT 审计工具与多粒度报告规范——与 `bench01` G1/G2 高度同构。
3. **Jiang et al. (CoRL 2026 Oral), `arXiv:2606.04233`**（*What Are We Actually Benchmarking in Robot Manipulation?*）：**已引用**，但属于**核心方法直接撞车且被当作“被审计对象之一”凑进 8 个基准**——`Jiang et al.` 已在 `SimplerEnv` 和 `LIBERO` 上用任务分层 Wald 检验证明约 80% 的 SOTA 宣称统计不显著（LIBERO 19.8% 显著、SimplerEnv 19.7% 显著）并开源了诊断代码；`bench01` 在 `Table 1` 将 `BenchmarkAudit` 列为 8 篇被审计对象之一，实则只是把他的 Wald 公式套用到 `RoboDojo` 和 `SimplerEnv Top-4` 上，并未审计出 `BenchmarkAudit` 自身的失效。
4. **Snyder et al. (RSS 2026), `arXiv:2603.13616`**（*Beyond Binary Success: Sample-Efficient and Statistically Rigorous Robot Policy Comparison*）与 **TRI 技术报告 (Nishimura & Itkina, Mar 2026, *Statistical Thinking for Robot Policy Evaluation*)**：**均未引用**。后者已明确提出用修正成对检验 + **Compact Letter Display (CLD) 统计并列分档**替代“差 1 pp 就排 #3/#4”的虚假排名——与 `bench01` G5 的 `Tier A/B/C` 统计并列徽章几乎完全撞车。
5. **Badithela et al. (Oct 2025), `arXiv:2510.04354`**（*Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators*）：**未引用**。用 Prediction-Powered Inference (PPI) 将不完美仿真与少量真机样本结合以给出无偏置信区间，直接反驳/限定了 `bench01` 第 3 节“事后统计校准无法修补前端失真”的全称断言。
6. **Vincent/Nishimura et al. (RA-L 2024), `arXiv:2405.05439`**（*How Generalizable Is My Behavior Cloning Policy?*）、**Weng et al. (2025), `arXiv:2505.08216`**（*Rethink Repeatable Measures of Robot Performance with Statistical Query*）、**Jain et al. (Dec 2025), `arXiv:2512.16881`**（*PolaRiS*）、**Benchmark² (2026), `arXiv:2601.03986`**、**On the Stability of Prompt Ranking (2026), `arXiv:2606.24381`**、**When Calibration Rankings Reverse (EMNLP 2026), `arXiv:2606.30814`**、**ReasonBENCH (2025), `arXiv:2512.07795`**：**全部未引用**。

### 专题 D：与同仓库 `bench04`（`experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.tex`）同投 ICML 2027 Position Track 是否雷同？如何切割？
- **结论：两篇若按当前形态同时投递 ICML 2027 Position Track，属于高风险“同模版兄弟稿 / 香肠切片（salami slicing）”雷同！**
- **雷同点实证**（逐行对比两篇 `main.tex`）：
  1. **标题与结构完全套模版**：`BENCH-01`（*Modern Robot Manipulation Benchmarks Measure Everything Except Policy Selection — A Forensic Audit of Eight Suites*） vs `BENCH-04`（*Visual Fidelity Does Not Certify Policy Evaluators — A Forensic Meta-Audit of Sixteen Embodied World-Model Benchmarks*）；摘要与引言使用几乎逐句对仗的同一套修辞（“forensic, source-level audit of X landmark... programmatically/directly recomputing from official LaTeX tables... zero-rebuild five-point/five-gate protocol... open-source CLI in under X seconds on CPU”）。
  2. **核心统计工具与机制高度重合**：两篇都在打同一套三板斧——① **Floor Inflation**（在 `BENCH-01` 是 Failure Mode 2，在 `BENCH-04` 成了 Proposition 1）；② **Task-Stratified / Two-Sample Wald 不可区分率 + $p=0.5$ MDE**（`BENCH-01` 的 `8/9` vs `BENCH-04` 的 `19/20`）；③ **5 门禁零重建清单 + CLI**（`Selection-Valid Protocol` G1–G5 vs `WM-EvalCard` G1–G5）+ **“Alternative Views”+ 负例/因果验证实验**。
  3. **且 `BENCH-04` 质量明显碾压 `BENCH-01`**：`BENCH-04` 真的带有 `data/*_tex` 与 arXiv API XML、真的算了 2,000 次 bootstrap 95% CI、用了正确的双边 80% 功效 MDE（$62.6$ pp，而 `BENCH-01` 用错成 $36.8$ pp）、有完整 80 格门禁评分 JSON 与可运行的 `wm_evalcard` 包、且做了 5-seed MuJoCo 验证；把 `BENCH-01` 与 `BENCH-04` 同场送审，不仅容易被 AC 怀疑同一作者拆稿，还会衬托出 `BENCH-01` 像未精修的早期草稿。
- **如何切割**：
  - **最优策略（强烈推荐）**：**只主投 `BENCH-04`（或将两篇合并为 1 篇统一的 Embodied Evaluation Position Paper）**，不把两篇同模板 Position 稿并投同一会议同一 Track。
  - **若必须保两篇并投，需彻底改写 `BENCH-01` 的“立场与机制轴”**：不要再写“八套件大杂烩 + Floor Inflation + Wald + 5 门禁 CLI”，而把 `BENCH-01` 缩窄为专攻 **“行为—视觉失配与多轴非加性组合崩溃（Physical Contact Forgiveness, Compositional Runtime Shifts & Instruction-Fidelity Aliasing）”**，引入 `Snyder et al. 2026`/`Badithela et al. 2025`（PPI 校准条件而非一概否定校准），并撤掉与 `BENCH-04` 重叠的 Floor-Inflation/Wald/CLI 门禁模板；让 `BENCH-01` 讲“**仿真评测协议的结构性维度失配**”，`BENCH-04` 讲“**生成式世界模型与 MLLM 裁判的认证失效**”。

---

## 五、Top 3 致命攻击点（按严重度排序）

### 致命点 1（严重度：极高）：Stage 3 实证“反面证据”存在严重混杂与选择性隐瞒（隐瞒 `sim_vis_only` 组，且以“已证伪实验 P69”冒充“严格受控检查”）
- **证据**：
  - `main.tex:L213-229`（`Table 4`）和 `L366-368`（`Appendix B.1`）声称他们做了“strictly controlled FP32 empirical checks”：在 $N=20$ 条 3D RoboMimic 策略上对比 `Raw`（`sim_forgiving`）与 16-rollout `Probe`（`dafc_0p_a075`），结论是事后探针不可用、统计不显著。
  - 然而核对 `run_stage3_3d_kappa_phase.py:L246-251` 与 `results/stage3_3d_kappa_phase.json` 发现：**该实验实际跑了 4 个仿真条件**——除了正文展示的 `sim_forgiving` 和 `dafc_phys_probe`，还有第 3 个隐藏条件 **`sim_vis_only`**（保持 `1.60x` 宽松摩擦和 `1.40x` 软接触不变，仅加 `obs_noise=0.008`）！
  - 在 `results/stage3_3d_kappa_phase.json` 中，`sim_vis_only` 表现远超 `Raw` 与 `Probe`：
    - `Lift`：`sim_forgiving` $\tau=+0.211$（MMRV $24.38$） vs **`sim_vis_only` $\tau=+0.623$ ($p=0.0003$), MMRV $17.81$**；
    - `Can`：`sim_forgiving` $\tau=+0.097$（MMRV $38.75$） vs **`sim_vis_only` $\tau=+0.576$ ($p=0.0006$), MMRV $12.34$**；
    - `Square`：`sim_forgiving` $\tau=+0.427$（MMRV $24.37$） vs **`sim_vis_only` $\tau=+0.678$ ($p=0.0001$), MMRV $14.53$**；`Square Top-10` 上 **`sim_vis_only` $\tau=+0.820, \text{MMRV}=4.38$**（vs `Raw` $+0.075 / 22.81$，`Probe` $-0.141 / 32.19$）！
  - **为什么会出现这种反转？** 因为 `run_stage3_3d_kappa_phase.py:L229-244` 人为给 8/20 条策略训练时掺入了 `obs_noise`（0.08–0.18），且测试真值 `real_physics_gt`（L250，其实也是合成 MuJoCo 环境而非真机！）加了 `obs_noise=0.008`，而 `sim_forgiving` 与 `dafc_phys_probe` 的 `obs_noise=0.000`！作者自己在后续脚本 `run_stage4_confounder_free_micropert.py:L7` 注释中明确承认：`"CRITICAL ANTI-CONFOUNDING DESIGN (resolving P69 confounder)"`，却仍把存在观测噪声混杂的 Stage 3 结果放进 `Table 4`、隐去 `sim_vis_only` 一列，并省略了把“合成 MuJoCo 目标”写成真物理真值的实验细节（同时 `Appendix B.2` 的 `N=162` 实验还来自跨目录的 `experiments/bench02_vpa_pdar/results/pilot_vpa_pdar_runtime_drop.json`，`bench01` 目录内根本无脚本与数据）。
  - 这对 Position 稿的“诚实负面证据”信誉是毁灭性打击：审稿人一旦看代码，会直接认定为 cherry-picking + confounder concealment。

### 致命点 2（严重度：极高）：关键统计口径与可复现承诺大面积失真（50% 功效误作 MDE、无 CI、CLI 缺 2 个门禁、源码硬编码 Windows 路径且缺 `.tex` 数据）
- **证据**：
  1. **MDE 公式少算 $\beta$ 功效项（低估 $1.51\times\sim 1.70\times$）**：`run_eight_bench_forensic_audit.py:L403-404` 与 `bench_selection_audit.py:L125` 用 `z = norm.ppf(0.95) = 1.645` 计算 `mde_viser_10 = 36.8 pp`、`mde_lpro_160 = 9.2 pp`、`RoboDojo = 8.7 pp`（`main.tex:L206, L280`）。`1.645 * SE` 只是单边 $\alpha=0.05$ 显著性临界值（对应 **50% 统计功效**），标准 80% 功效（$z_{0.95}+z_{0.80}=2.486$ 单边；$z_{0.975}+z_{0.80}=2.802$ 双边）下，真正的 MDE 应为 **55.6 pp（单边）/ 62.6 pp（双边）**（$S=10$）、**13.9 / 15.7 pp**（$S=160$）和 **13.1 / 14.8 pp**（$S=180$）。
  2. **零 CI 与后验截断偏倚**：全篇 8 个基准的 $\tau/r$ 无一报告 CI（在 $N=4\sim 8$ 下 bootstrap 95% CI 全部跨 0 至 $[-1, +1]$）。且在 `RoboDojo` 中，作者一边用 Wald 证明 `#2..#8` 中 `8/9` 邻对无法区分（噪声主导），一边把噪声排序当真值再人为去掉 `#1` $\pi_{0.5}$ 构造 `Competitor-7` 宣称 $\tau=-0.238$（截断区间放大噪声占比，属于 range restriction artifact）。
  3. **开源工具与 5 门禁合规表无法核验**：`main.tex:L41, L279` 宣称 `bench_selection_audit.py` 一键落实五门禁，且文档头 `bench_selection_audit.py:L5-10` 也列出 5 项，但实际函数 `audit_leaderboard()`（L42-148）**只实现了 3 项（G1、G3、G5），完全没有实现 G4（组合扰动与 TR-JR 别名）和 G2（跨任务 vs 跨策略校验）**；`Table 5` 的 `2024–26 Pass`（`0/8, 2/8, 1/8, 2/8, 1/8`）没有任何代码或附录逐套件评分矩阵支撑（例如 G4 要求 `composed shift slice + separate JR vs TR`，8 篇里其实没有 1 篇同时满足“+”号两项，作者自己标了 `2/8`）；且 `data/*_tex` 未入库 + 所有脚本硬编码 `C:\Users\33539\...`，使 `main.tex:L53, L374` 的“一键 3 秒从官方 LaTeX 表复现”在公开仓库中无法运行。

### 致命点 3（严重度：高）：理论“Proposition 1”平凡且有误导性，核心主张与方法在 2021–2026 文献中严重撞车而未定位差异
- **证据**：
  1. **`Proposition 1` 仅是独立随机变量线性组合方差恒等式**：`main.tex:L231-234` 把 $\mathrm{Var}((1-\alpha)\hat{R}_s + \alpha\hat{R}_p) = (1-\alpha)^2\mathrm{Var}(\hat{R}_s) + \alpha^2\mathrm{Var}(\hat{R}_p)$ 包装为 Proposition 1，既没有给出“超过 $\mathrm{Var}(\hat{R}_{\mathrm{sim}})$”的精确阈值条件（在 $p_p(1-p_p) \approx 0$ 或足够小 $\alpha < \frac{2\sigma_s^2/n_s}{\sigma_s^2/n_s + \sigma_p^2/n_p}$ 时命题文字描述 *"whenever $n_p \ll n_s$ and $\alpha$ is non-trivial"* 本身不成立），也忽略了 paired CRN 探针（如作者自己在 `run_pilot_partB_dafc_l40s.py` 用的 CRN）中两项非独立带正协方差的情况。
  2. **核心立场与现有文献撞车且未引关键先驱**：统计显著性分档/CI（`Agarwal 2021 rliable`、`Snyder 2026 arXiv:2603.13616`、TRI CLD）、benchmark agreement 测试陷阱（`Perlitz 2024 arXiv:2407.13696`）、机器人 benchmark 分层 Wald 检验（`Jiang 2026 arXiv:2606.04233`）、用预测动力推理打破“小样本校准无效”断言（`Badithela 2025 arXiv:2510.04354`）均未展开切割。尤其把 `Jiang et al. (2026)` 列进“被审计的 8 个基准之一”（`Table 1:L83`），实则全盘借用了其分层 Wald 显著性框架却未审出 `Jiang et al.` 自身的失效。

---

## 六、其余次要问题清单（简短，带证据）

1. **`G3` 的 `PC1 < 75%` 阈值对策略池极其敏感且与匹配真机集矛盾**：`main.tex:L198` 用 29 个纯仿真策略里的 `Top-12` 算得 `PC1 = 63.8%`（触发 G3 警告）；但我们按 `Matched-10` 与 `Active-8`（有真机对照的集合）重算 SVD，`PC1` 分别为 **`86.4%`（`eRank=1.710`）与 `81.7%`（`eRank=1.948`）**，均高于 75% 门禁！`bench_selection_audit.py:L88` 在不同输入池下会给出相反门禁结论。
2. **RoboDojo Wald 检验用二值 SR 而排名反转用加权 Score**：`run_pilot_partA_robodojo_audit.py:L159` 按 `overall_score`（加权分）给 10 个策略排序；但 `run_eight_bench_forensic_audit.py:L299-301, L321` 的 `Table 6`（`main.tex:L320-342`）提取二值 `SR`，导致 `#6 GR00T-N1.7` vs `#7 pi0` vs `#8 StarVLA-alpha` 的 `SR` 全是 `1.7%`（`diff = +0.00 pp`），尽管三者 `real_score` 分别为 `5.9 / 5.8 / 4.1`；且若改用 `real_sr` 算 `RoboDojo` $\tau$，结果会从 `+0.378 / +0.071 / -0.238` 变成 `+0.460 / +0.189 / -0.103`。
3. **SE 缩减幅度范围夸大**：`main.tex:L206, L318` 声称任务分层使 `RoboDojo-RealEval` 的 SE 缩小 `15–24%`；对 `Table 6` 全部 9 组邻对实算，缩减幅度实为 **`3.6%–24.3%`**（仅 4/9 对落在 15–24%）。
4. **`LIBERO-Pro2.0` 的 `S=160` 口径未说明**：`run_eight_bench_forensic_audit.py:L404` 用 `S=160` 算出 `9.2 pp` MDE（`main.tex:L280`），正文未解释 `160` 对应何种聚合单元（任务×试次）；且 `Table 3` 中 `Composed20` 第 1 名 $\pi_{0.5}$（$41.62\%$）领先第 2 名 `Cosmos`（$39.75\%$）仅 `1.87 pp`、`Retry` 上 `49.68%` 领先 `49.26%` 与 `49.14%` 仅 `0.42–0.54 pp`，用作者自己的 9.2 pp MDE 衡量本就无统计学排名差异，却被当作 $\tau=0.000$ 的严格反转铁证。
5. **`Fig. 3(b)` 图例颜色误导**：`figures/fig3_scalar_collapse_and_power.pdf` 右图 8 根柱为红色、1 根为绿色，但图例仅画了绿色方块标注 `Observed Adjacent Gap (pp)`，未说明红/绿颜色含义（`build_figures.py:L219-221`）。
6. **`bench_selection_audit.py` 假设各任务试次 $S_t$ 均等**：`bench_selection_audit.py:L135` 用 `trials_per_task` 标量，无法直接处理 `SimplerEnv` 这种各子任务试次不等（`25, 27, 60, 27`）的真实数据集。
7. **匿名/路径工程风险**：虽然 `main.pdf` 无泄露，但仓库所有 `.py` 脚本硬编码 `C:\Users\33539\...`，且部分脚本注释与 JSON 键名含 `SAC`、`P48`、`P69`、`P72`、`vla_flow_tts`（`eight_bench_forensic_audit.json:L3, L324`），若未清理直接随论文开源会破坏盲审匿名与可运行性。

---

## 七、数字核对表

| 论文数字 | 位置 | JSON / 代码来源键 | 复算值 | 一致? |
|---|---|---|---|---|
| RoboDojo Full-10 `Sim-Avg`: $r=+.700, \tau=+.378 (p=.156)$, MMRV $4.47$ | `main.tex:L123, L137` | `eight_bench_forensic_audit.json`: `five_bench_core.robodojo_2607_04434.sim_avg_all10` | $r=+.700, \tau=+.378$ (置换 $p=.141$; CI $[-.26, +.80]$), MMRV $4.47$ | **一致**（缺 CI） |
| RoboDojo Active-8 `Sim-Avg/Prec`: $\tau=+.071/.000$, MMRV $5.19/7.93$ | `main.tex:L123-124, L137` | `...competitive_regime["Active-8 (no floor)"]` | $\tau=+.071/+.000$ (CI $[-.67,+.71]$ / $[-.73,+.58]$), MMRV $5.19/7.93$ | **一致**（缺 CI） |
| RoboDojo Comp-7 `Sim-Avg/Prec`: $\tau=-.238/-.238$, MMRV $5.93/5.31$ | `main.tex:L126-127, L137` | `...competitive_regime["Competitor-7 (no pi0.5/floor)"]` | $\tau=-.238/-.238$ (CI $[-1.00, +.41]$), MMRV $5.93/5.31$ | **一致**（缺 CI） |
| SimplerEnv VA 宏平均: Full $r=+.665, \tau=+.557 \to$ Top-4 $+.202, +.163$ | `main.tex:L129, L139` | `...simplerenv_2405_05941` (5 任务均值) | Full $r=+.665, \tau=+.557$; Top-4 $+.202, +.163$ | **一致**（缺 CI） |
| SimplerEnv VM Coke Top-4: $\tau: +.600 \to .000$; Close Drw: $+.600 \to +.333$ | `main.tex:L131-132, L139` | `...simplerenv_2405_05941["Pick Coke Can (Coarse)" / "Close Drawer (Contact)"].vm` | Coke $.600 \to .000$ (CI $[-1, +1]$); Close Drw $.600 \to +.333$ (CI $[-1, +1]$) | **一致**（缺 CI） |
| VISER Octo $r=0.9988$; OpenVLA $r=0.8496$, Top-3 $r=-0.5000, \tau=-0.333$ | `main.tex:L92-97` | `...viser_2605_06311` | $r=0.9988, 0.8496$; Top-3 $r=-0.5000, \tau=-0.333$ | **数值一致**；**原论文表号为 Table 5 非 Table 2** |
| Sim-Real Recipe: `Behavior=1.000, Vision=0.008` ($125.0\times$); SIMPLER `0.540` | `main.tex:L75, L145` | `...recipe_2606_10366` | $1.000/0.008=125.0\times$, $0.540/0.008=67.5\times$ | **一致**（源自硬编码 dict） |
| LIBERO-Pro2.0 `Hold` vs `Comp20` $\tau=0.000$; `11/19` 反转 + `2/19` 平局 | `main.tex:L160-178` | `liberopro2_2610_24587` | $\tau=0.000$ ($p=1.0$, CI $[-1,+1]$), `11/19` + `2/19` | **一致**（缺 CI；仅差 `1.87 pp`） |
| RoboInF `TR-JR` 均值 `+35.5 pp`, max `+100.0`, per-task $\tau=+0.614$, `3/16`, `61.8x` | `main.tex:L79, L181` | `roboinf_2611_30555` | mean `35.475 pp`, max `100.0`, $\tau=+0.614$, `3/16`, `61.8/1.0=61.8x` | **一致** |
| Meta-Analysis Elo: 隐藏基准翻转 `15-29%`, `LIBERO 0.249>0.248`, `21 pts`, `657 Elo` | `main.tex:L81, L195-198` | `meta_elo_2611_37509` | 15–29%, 0.249 vs 0.248, $12-(-9)=21$ pts, 657 | **一致** |
| RoboDojo Top-12 SVD `PC1 = 63.8%`, `PC2+3 = 29.9%` | `main.tex:L198` | `...robodojo_2607_04434.svd_top12_var_ratio` | Top-12 `PC1=63.8%, PC2+3=29.9%`（但 Matched-10 `PC1=86.4%`） | **Top-12 一致；对选池敏感** |
| RoboDojo RealEval Wald: `8/9 (88.9%)` 不可区分；SE 降幅 `15-24%` | `main.tex:L206, L318-341` | `statistical_power_2606_04233.robodojo_pairs` | `8/9 (88.9%)`；但 SE 降幅实为 **`3.6%–24.3%`** | **部分一致**（SE 降幅范围不准） |
| SimplerEnv Top-4 Wald: `10/12 (83.3%)`, primary-3 `8/9 (88.9%)` | `main.tex:L73, L206` | `statistical_power_2606_04233.simplerenv_pairs` | `10/12 (83.3%)`, `8/9 (88.9%)` | **一致**（1-sided $\alpha=0.05$） |
| MDE: VISER ($S=10$) `36.8 pp`; LIBERO-Pro2.0 ($S=160$) `9.2 pp`; RoboDojo `8.7 pp` | `main.tex:L69, L206, L280` | `...viser_n10_mde_pp`, `liberopro2_n160_mde_pp` | `1.645*SE` = `36.78 / 9.20 / 8.67 pp`（实为 **50% 功效临界值**） | **公式口径有误**（80% 功效应为 `55.6/62.6 pp` 等） |
| Stage 3 (`Table 4`): `Lift/Can/Square` Raw vs Probe $\tau$/MMRV, `Square CI [-8.59, +7.66]` | `main.tex:L215-226` | `stage3_3d_kappa_phase.json` | 与 `sim_forgiving` 及 `dafc_0p_a075` 数值全同（B=2000 seed=42 完全复现） | **数值一致，但隐去 `sim_vis_only`（$\tau=+0.623/+0.576/+0.678$）** |
| RoboDojo 2D Ridge LOO MMRV `6.11` | `main.tex:L236` | 由 `pilot_partA_robodojo_audit.json` 重算 | `6.11` ($\alpha=5.0$) | **一致** |
| Table 5 `2024-26 Pass`: `0/8, 2/8, 1/8, 2/8, 1/8` | `main.tex:L254-262` | **无任何 JSON 或脚本产出** | 未能核实 | **无代码/数据支撑** |

---

## 八、排版结论

- **总页数**：**10 页**（`pdfinfo` 核实）。
- **正文页数**：**约 7.1 页**（正文 1–6 节在第 8 页第 394 行结束，同页包含 Impact Statement 与全部 References，完全满足 ICML 8 页正文上限；Appendix A/B/C 占第 9–10 页）。
- **样式与元数据**：`pdfinfo` 显示 Subject 为 `ICML 2026`，`main.tex:L10` 加载 `icml2026`（因 2027 模板未出情有可原，正式提交前需换 `icml2027`）。
- **匿名 / 代号 / 引用检查**：
  - `main.tex` 与 `main.pdf` 正文/附录未检出 `P48`、`P69`、`P71`、`P72`、`SAC`、`33539`、`TODO`、`??` 或作者身份信息，图表无明显文字重叠；
  - 但仓库脚本/JSON 中普遍残留 `C:\Users\33539\...`、`SAC`、`P48`、`P69`、`P72`、`vla_flow_tts` 等内部标记。

---

## 九、撞车文献列表

| arXiv 号 / 出处 | 标题 | 是否已引用 | 撞车程度 & 冲突点 |
|---|---|---|---|
| `arXiv:2606.04233` (CoRL 2026 Oral) | *What Are We Actually Benchmarking in Robot Manipulation?* (Jiang et al.) | **是**（列为 Table 1 第 8 项） | **极高**：已用任务分层 Wald 证伪 LIBERO/SimplerEnv ~80% 显著性宣称并发布诊断工具 |
| `arXiv:2108.13264` (NeurIPS 2021) | *Deep Reinforcement Learning at the Edge of the Statistical Precipice* (Agarwal et al., `rliable`) | **否** | **高**：点估计排名假象、分层 bootstrap CI、IQM 与统计并列比较鼻祖 |
| `arXiv:2407.13696` (2024) | *Benchmark Agreement Testing Done Right* (Perlitz et al., `BenchBench`) | **否** | **高**：系统审计跨基准 rank correlation 受模型池、弱基线与聚合粒度扭曲的机理并提供 CLI 工具 |
| `arXiv:2603.13616` (RSS 2026) & TRI Tech Blog (2026) | *Beyond Binary Success: Sample-Efficient and Statistically Rigorous Robot Policy Comparison* (Snyder et al.) & *Statistical Thinking for Robot Policy Evaluation* (Nishimura & Itkina) | **否** | **高**：直接针对机器人小样本评测提出显著性检验 + **CLD 统计并列分档（Tier）** 与序贯检验 |
| `arXiv:2510.04354` (2025) | *Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators* (Badithela et al.) | **否** | **中高**：用 PPI 将不完美仿真与少量真机结合实现无偏统计校准，直接挑战本文第 3 节立场 |
| `arXiv:2405.05439` (RA-L 2024) | *How Generalizable Is My Behavior Cloning Policy?* (Vincent, Nishimura et al.) | **否** | **中**：小样本机器人分布偏移与置信下界评价 |
| `arXiv:2505.08216` (2025) | *Rethink Repeatable Measures of Robot Performance with Statistical Query* (Weng et al.) | **否** | **中**：机器人策略评估方差与可重复度度量 |
| `arXiv:2512.16881` (2025) | *PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies* (Jain et al.) | **否** | **中**：同期的 real-to-sim 评估失效实证批判（姐妹稿 `BENCH-04` 已引，本稿未引） |
| `arXiv:2601.03986` / `2606.24381` / `2606.30814` / `2512.07795` (2025–2026) | *Benchmark²* / *On the Stability of Prompt Ranking* / *When Calibration Rankings Reverse* / *ReasonBENCH* | **否** | **中**：LLM/ML 领域关于 rank reversal、$\tau$ 稳定性、基准间不一致性及方差导致排名翻转的同步工作 |
| 同仓库姐妹稿 `BENCH-04` (`bench04_wm_evaluator_audit`) | *Position: Visual Fidelity Does Not Certify Policy Evaluators* | **否** | **极高（组合冲突）**：虽被审论文集 0 重叠（8 vs 16），但方法模板、立意框架、5 门禁 CLI 叙事与核心统计（Floor Inflation + Wald + MDE）高度同质化 |

---

## 十、资源受限下的最优先决定性动作（1 台 L40S 48GB + 2–10 小时 / 最小修稿处方）

**Position Paper 不缺新基准测试，最致命缺陷是“实证反面证据被 P69 混杂污染”及“全部审计统计缺乏 CI 与代码自洽性”——因此在 1 台 L40S（2–4 小时）+ 纯 CPU（1 小时）下最该做的唯一决定性补救如下**：
1. **L40S 决定性实验（替换 `Table 4` 污染证据）**：
   - 运行已写好但未产出结果的干净版脚本 `run_stage4_confounder_free_micropert.py`（$N=24$ 条 **100% 干净训练数据**、无 `obs_noise` 混杂的策略，`Lift / Can / Square` 3 任务，每协议 $n=24$、目标代理 $n=32$ rollouts），并**在源码之上显式追加第 5 路对照组 `dafc_probe_a075`（同样保证训练和探测均零 `obs_noise` 混杂）**；预计耗时 2–3 小时。
   - **预期判据**：在无 `obs_noise` 混杂后，诚实展示所有 5 路（`naive_sim`、`exact_phys_only`、`micropert_act`、`micropert_obs_act`、`dafc_probe`）及其 **95% bootstrap CI**，彻底删除来源于 `bench02` 的孤立 `Appendix B.2` 或将对应脚本/JSON 并入仓库。
2. **纯 CPU 最小修稿处方（必做）**：
   - 补齐 8 个基准所有 $\tau$ / $r$ / MMRV 的 **2,000-sample bootstrap 95% CI**，并在正文中诚实承认 $N=4\sim 8$ 下的超宽置信区间本身正是“基准小样本验证不可靠”的证据，而非单点宣称 `-0.238` 是确凿负相关；
   - 把 `MDE` 公式修正为标准 **80% 功效**（$z_{0.95}+z_{0.80}=2.486$ 或双边 $2.802$），更正 `36.8 / 9.2 / 8.7 pp`；
   - 改正 `VISER` **Table 2 → Table 5** 表号错误，把 `Jiang et al. 2026` 从“被审计的 8 个失败基准”移出至“先驱诊断基线”并补引 `rliable (2108.13264)`、`Perlitz (2407.13696)`、`Snyder (2603.13616)`、`Badithela (2510.04354)`；
   - 在 `bench_selection_audit.py` 中补齐 G4（组合扰动 & TR-JR 别名）和 G2 逻辑、清除硬编码 `C:\Users\33539\...` 改用相对路径、提供可自动下载/校验 8 篇 arXiv `.tex` 源码的 manifest 脚本（对标 `BENCH-04`）及 `Table 5` 逐套件 `8×5` 得分表；
   - **决策层切割**：除非对 `BENCH-01` 做主题重构（剥离与 `BENCH-04` 重叠的 Floor-Inflation/Wald 门禁外壳，聚焦“物理接触与多轴组合/过程失真”），否则**强烈建议只主投更成熟的 `BENCH-04`**，避免两篇同模版 Position 稿互伤。

---

## 十一、给审计管线的教训（一般化可自动检查规则）

1. **源码数据链路闭合检查（No-Missing-Input & No-Hardcoded-Literal Gate）**：自动扫描所有审计脚本，禁止出现 `C:\Users\...` 等绝对个人路径；校验声称“parsed from official LaTeX tables”的基准是否真有 `.tex` 解析器与本地下载校验清单（`sha256`/API XML），拦截“名义解析 `.tex`、实际手抄 Python 字面量”与“引用跨目录孤儿实验结果（如 `Appendix B.2` 引用 `bench02` JSON）”的问题。
2. **实验条件全列核对规则（No-Omitted-Condition Gate）**：自动比对 `results/*.json` 中的条件/方法键名集合与论文表格列数，一旦发现 JSON 中存在更优或关键对照组（如 `stage3_3d_kappa_phase.json` 中的 `sim_vis_only`）被正文表格静默剔除，立即标红阻断并追查混杂因子。
3. **跨脚本混杂演进追踪规则（Superseded-Experiment Gate）**：若仓库同一目录下后续脚本（如 `run_stage4_confounder_free_micropert.py`）或状态笔记（`summary_*_falsified.md`）明确标注前代脚本（`P69`/`Stage 3`）存在 confounder 并声称修复，自动禁止论文主文继续引用旧版受污染实验结果作为正面或反面核心论据。
4. **统计量定义与 CI 完整性检查（MDE-Power & CI-Completeness Gate）**：凡脚本出现 `MDE` 计算，自动检查是否包含功效项 $z_{1-\beta}$（而非仅用 $z_{1-\alpha}$ 50% 功效临界值）；凡正文出现相关性（$\tau, r, \rho$）或排名反转主张，强制检查是否附带 95% CI 或精确置换 $p$ 值，防止 $N=3\sim 8$ 的单点过拟合叙事。
5. **CLI 宣称与代码函数一致性检查（Docstring-vs-Implementation Gate）**：自动校验开源工具 docstring 与正文宣称的“$K$-gate auditor”是否与实际实现函数一一对应（拦截如 `bench_selection_audit.py` 文档写 5 门禁却只实现 3 门禁），以及正文合规矩阵计数（如 `Table 5` 的 `2/8`）是否有对应 JSON 明细表生成。
6. **跨候选投稿组合相似度门禁（Portfolio Similarity Check）**：同一会议同一 Track（尤其是 Position Track）多篇候选稿件提交前，自动比对标题句式、摘要/章节结构、核心数学机制与 CLI 门禁设计相似度，预防同模版兄弟稿互噬。
