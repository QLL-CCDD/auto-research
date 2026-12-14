# 审计 B（`g1` / `autodl-ql-2`）首轮独立盲审报告与量化评分原文（未修改存档）

> **归档说明**：以下完整保留审计 B 在与审计 A 交叉对账**之前**（2026-12-14 `13:52:07Z` 与 `13:56:05Z`）独立输出的 6 节盲审报告与量化评分卡原文，一字未改。
> 注意：首轮盲审时审计 B 虽然在 `P1-2` 中指出了 Check 1 假设 $N_u \to \infty$ 的反保守偏差，但因未跑孪生完美代理正对照、也未拆包 `WorldEval` 官方 `.tex` 核查其第 4.3 节 FID 免责声明，初判给出了偏乐观的 `CONDITIONAL_GO`（`P0=0 / P1=6 / P2=5`，`52%–58%`）。在 `14:20Z` 收到审计 A 的正对照脚本并完成实跑与原论文 `.tex` 拆包后，审计 B 确认两项 `P0` 成立并将裁决下调对齐为 **`NO_GO` / `Borderline Reject`（`P0=2 / P1=11 / P2=8`，`20%–35%`）**（详见 `04_auditor_B_worklog_and_misjudgment_postmortem.md` 与 `06_cross_audit_alignment_correspondence.md`）。

---

## 第一部分：首轮 6 节独立盲审报告（`2026-12-14T13:52:07Z`）

# ICML 2027 Position Paper Track 独立第三方科研法医审计与 Senior AC 评估报告

> **审计对象**：`experiments/bench04_wm_evaluator_audit/`（`BENCH-01 ⊕ BENCH-04` 合并稿，GitHub `QLL-CCDD/auto-research@main`）  
> **审计隔离声明**：第 1–4 步全部真值复算、源码审查、15 页 PNG 渲染目检与联网文献核验均在**物理未检出** `redteam_audit_signoff.md`、`SUBMISSION_AUDIT_AND_REBUTTAL.md` 与 `p_accept_review/*` 的稀疏隔离工作区中独立锁定；第 5 节再检出原审计记录做逐项交叉对照。

---

## 1. 独立裁决（总体裁决 + 剩余缺陷计数）

- **法医门禁裁决**：**`CONDITIONAL_GO`**（数据真值与可复现性层面**零造假、零样本泄漏**，无阻断级造假/崩溃硬伤；但检出原双路红队与 `P-Accept` 均未发现的 **6 项 `P1` 重要统计方法学、图表遮挡、LaTeX 负号粘连与跨平台封版哈希缺陷**，强烈建议在提交前修毕）。
- **剩余缺陷计数**：**`P0 阻断数 = 0 / P1 重要数 = 6 / P2 轻微数 = 5`**。
- **ICML 2027 Position Track 独立录用档位**：**`Borderline Accept`**
  - **当前封版状态单次投稿真实命中率区间**：**`52% – 58%`**
  - **按第 6 节 Top-3 处方闭环修改后命中率区间**：**`65% – 72%`（稳健进入 `Accept` 档）**

---

## 2. 真值、SHA-256 与代码复现核验表（Step 1 & Step 2 实跑证据）

### 2.1 实际执行的独立复算与测试命令
1. `run_position_gateP1_unified_audit.py --unit_test`（0-GPU 单线程 CPU）：**`7/7 PASS`（U1–U7）**。
2. `run_position_gateP2_confounder_free_ppi.py --unit_test`（0-GPU 单线程 CPU）：**`6/6 PASS`（U1–U6，跨环境加盐噪声流实测 $|r|=0.0101 < 0.02$）**。
3. `run_position_gateP1_unified_audit.py --out_json _repro_gateP1.json`（全量 CPU 重跑，`4.21s`）：除时间戳/耗时外，**全部 payload 键值与交付 `results/position_gateP1_unified_audit.json` 100% 逐字节吻合**。
4. `manuscript_icml2027_position/build_figures.py`（`2.15s`）：4 张矢量 PDF 零硬编码重新生成成功。
5. `verify_manuscript_numbers.py`：**`21/21 PASS`**（0 占位符、0 `RoboDojo`、0 `ICML 2026` 残留）。
6. `scripts/audit_preflight.py experiments/bench04_wm_evaluator_audit`：**`0 ERROR / 1 WARN`**（唯一 `WARN` 来自目录下未清理的历史遗留文件 `results/gateA_wm_audit.json` 内含 `GPT-5.4.Adversarial.top1_match=false`，正文未引用该旧文件）。
7. **自编独立法医复算脚本 `forensic_audit_verify.py` + `scan_tables.py`**：直接从 `data_public/public_proxy_panels.json` 与 `position_gateP2_confounder_free_ppi.json` 中的 `raw_binary_trials_real`（$24\times 128$）和 `raw_binary_trials_proxy_paired`（$5\times 24\times 128$）原始二值矩阵重算全部相关系数、75 条固定种子子管线（`oracle_null_deattenuation`、`subsample_n_detection_power`、`compute_ppi_phase_stats`），并对 **Table 1（12 格）、Table 3（56 格）、Table 4（37 行 × 8 列 = 296 格）、Table 5（15 行 × 16 值 = 240 格）、Table 6（27 格）及正文所有区间上下界（合计 > 630 个数值点）** 逐位比对。

### 2.2 关键真值与代码核验明细表

| 核验项 | 源码 / 论文位置 | 原始 JSON / 独立复算真值 | 核验结论与差值 |
|---|---|---|---|
| **SHA-256 指纹 (PDF & P2 JSON)** | `main.pdf` / `position_gateP2_confounder_free_ppi.json` | `191c5089ce7377e0...` / `fbdddcc8130b7a75...` | **PASS**（与封版台账逐位一致） |
| **SHA-256 指纹 (`main.tex` & P1 JSON)** | `master_idea_ledger.json` (`sealed_vault[0].tex_sha256`) & `scripts/lint_repo_hygiene.py:118` | Git 仓库 LF 哈希分别为 `19ed0035b6177ff3...` 与 `a2d5a2036f2002cd...`；转 Windows CRLF (`\r\n`) 后恰好等于 `b0b9740bbbd95ac9...` 与 `775cbd9b3ed0e65c...` | **FAIL [P1-6]**（内容完全一致，但封版台账写入了 Windows CRLF 哈希，导致 **Linux 下运行 `lint_repo_hygiene.py` Check 1 直接报错失败**） |
| **37 面板全分布与 19 非嵌套子集** | `main.tex:65, 166` | 37 面板中位数 `+0.5189`（文 `+0.519`）、均值 `+0.4558`（`+0.456`）、范围 `[-0.2582, +1.0000]`、IQR `[0.0000, 0.8333]`；19 非嵌套面板 Louis-EB `11/19 (57.89%)` FAIL、`8/19 (42.11%)` ENV | **PASS**（差值 $< 10^{-4}$） |
| **四先验阶梯与显著性口径统一** | `main.tex:146-154` (Table 1) & `446-491` (Table 4) | 双侧 95% CI 下界（单侧 $\alpha=0.025$）：Plug-in `26/11 (Holm 16)`、Jeffreys `22/15 (Holm 8)`、Louis-EB `19/18 (Holm 7)`、EB-LB `14/23 (Holm 5)`；Louis-EB 单侧 $\alpha=0.05$ 为 `23/37`（Holm 仍 `7/37`）；Table 4 全部 **296 格**（含 `#2/#4` 离散边界平局 $\tau_{\mathrm{obs}}=q_{0.025}=0.000 \to$ `ENV`） | **PASS**（296/296 格零错行错列；仅 #25 `0.7845` 按四舍五入记 `+0.785`，Python 银行家舍入为 `0.784`，属正常舍入约定） |
| **WorldGym 17-task 双网格与 $K=3$ EB 稳定性** | `main.tex:172, 247` vs `run_position_gateP1_unified_audit.py:768-803` | 观测均值 `+0.7411`，平均 Top-1 regret `1.18 pp`；`Bin(10)` Plug-in `[0.798, 0.968] (p=0.003)`、Jeffreys `[0.728, 0.950] (p=0.040)`、Louis-EB `[0.7215, 0.9568] (p=0.0411)`；`Bin(20)` Louis-EB `[0.800, 0.978] (p=0.002)`。**但代码在 $K=3$ ($df=2$) 上逐任务估计 $B_t$**：若跨 17 任务池化自由度（$df=34, B_{\mathrm{pooled}}=0.8779$），`Bin(10)` Louis-EB 变为 **`[0.7607, 0.9568], p=0.0123 < 0.025` (FAIL)** | **数值搬运 PASS / 统计实现 WARN [P1-3]**（论文数字与脚本一致，但 $K=3$ 逐任务经验贝叶斯自由度过低） |
| **Prop 3.1 渐近零底膨胀极限** | `main.tex:192-206, 404-422` vs `run_position_gateP1_unified_audit.py:362-409` | 代数推导严格无误（使用总体方差 `ddof=0`）；Narrow $r_{\mathcal{C}}=-0.7898,\tau_{\mathcal{C}}=-0.6000$，$m=1\to 0.943319$，$m=4\to 0.977568$；Wide $m=1\to 0.554312$，$m=4\to 0.736118$；$\Delta_F=10^9$ 最大误差 `1.157e-08` | **PASS**（差值 `0`） |
| **Prop 3.2 80%-Power 复合 MDE** | `main.tex:209-227, 424-429` vs `run_position_gateP1_unified_audit.py:75-103` | $n=10,\bar{\tilde{p}}=0.5,\alpha=0.05$：$\kappa_J=1.00\to 62.65\text{ pp}$ ($n_{10\text{pp}}=393$)；$\kappa_J=0.78\to 80.31\text{ pp}$ ($n_{10\text{pp}}=646$)；$\kappa_J=0.50\to 125.29\text{ pp}$ ($n_{10\text{pp}}=1,570$) | **PASS**（差值 `0`） |
| **Gate P2 无混杂训练、FP32 与环境加盐隔离** | `run_position_gateP2_confounder_free_ppi.py:210-214, 540-543, 607-695` | `allow_tf32=False`、`torch.float32`、训练 0 观测噪声、Flow-8 评估确定性 $x_0=\mathbf{0}$ 8 步 Euler ODE、`make_env_episode_rng(seed, env_tag)` SHA-256 加盐隔离外生传感器/执行器噪声，0 `RoboDojo` | **PASS** |
| **Gate P2 匹配-$n$ 无放回子抽样与 $B=0$ 退化** | `main.tex:327-331, 516-546` (Table 5) vs `run_position_gateP2_confounder_free_ppi.py:151-208` | 13/15 格在 $n=128$ 检出 FAIL；200 次匹配-$n$ 子抽样平均掩盖率 `75.89%`（文 `75.9%`，范围 `44.0%–93.0%`），平均检出率 `@10=24.11%`、`@20=47.62%`、`@40=64.81%`。Table 5 全部 **240 个数值 100% 一致**。**但检出两处隐式行为**：① `Can` 在 $n=10$ 有 `2/200` 次抽样因 $B=0$ 返回 `UNCOMPUTABLE` 被从分母 `n_valid=198` 静默剔除；② 子抽样共享跨策略 CRN 种子（种子间真实难度 SD 为二项独立期望的 `1.30x–1.76x`），但零分布按跨策略独立二项分布模拟 | **数值搬运 PASS / 统计边界 WARN [P1-3, P1-4]** |
| **Gate P2 `Top-12` 竞争子集定义未声明** | `main.tex:525-545` (Table 5 $\tau_{12}, r_{12}$) vs `run_position_gateP2_confounder_free_ppi.py:804-805` | 代码写死 `top12 = np.argsort(-proxy_sr_pct["naive_forgiving_sim"])[:12]`，正文与表注均未说明；若改按真实 `real_target_gt` Top-12，`Can | ObsPert` 的 $\tau_{12}$ 从 **`+0.831` 跌至 `+0.626`**，`Square | NaiveSim` 从 `+0.616` 升至 `+0.800` | **WARN [P1-4]**（未构成造假，但固定以 `NaiveSim` 选竞争集对其他代理不对称且未披露） |
| **Gate P2 135 格 PPI/PPI++ 效率与对称覆盖率** | `main.tex:333-337, 548-564` (Table 6) vs `run_position_gateP2_confounder_free_ppi.py:229-364` | Oracle $\rho_{\mathrm{trial}}\in[0.0085, 0.1749]$（文 `[0.009, 0.175]`），GPT-4o `[0.0070, 0.1394]`，Noisy VLM `[0.0044, 0.0797]`；135/135 格固定 $\lambda=1$ PPI `<1.00x`（`[0.405, 0.883]`，伤害 `83.3%–100.0%` 非退化策略），PPI++ `[0.917, 1.010]`；Table 6 全部 27 个区间端点与中位数 100% 吻合 | **PASS**（差值 `0`） |
| **主表 Table 3 二次四舍五入偏差** | `main.tex:359` (Table 3 末行 `Lift \| ActPert`) | 原始 JSON `r = 0.6046`；Appendix Table 5 保留 3 位记 `+.605`，主表 Table 3 对 `.605` 二次舍入写成了 **`.61`**（直接对 `0.6046` 保留 2 位应为 **`.60`**） | **MINOR DIFF [P2-1]**（偏差 `+0.0054`） |

---

## 3. 致命缺陷与否决风险评级 + 分级缺陷全清单

### 3.1 否决风险与力保强度独立评级
- **`fatal_flaw_severity`：`major`**（非 `fatal`，因为不存在任何数据伪造、测试集泄漏或代码崩溃；但存在 **major** 级别的审稿攻击面——尤其是 `Gate P2` 初始状态 $s_0$ 本身仅占试次方差 5%–15% 导致 $\rho_{\mathrm{trial}}\le 0.175$ 的构造性天花板、Check 1 忽略昂贵视频世界模型有限代理采样数 $N_u$ 的反保守偏差，以及 Figure 3a 图例直接遮挡数据点与 LaTeX 负号排版错误，若不修补极易被挑剔审稿人抓住打 `3/10 Reject`）。
- **`champion_strength`：`solid`**（资深 Position Track AC 完全有动力在讨论期力保：在充斥空泛倡议的 Position 赛道中，本文拿出了 37 个公开面板无过滤复算、诚实保留 `dWorldEval`/`Ctrl-World`/`SimplerEnv VM` 正面证据、干净剥离 9 个被审系统与 11 个诊断盟友，并给出了可直接落地的 4 步协议；但由于统计组件多为经典方法综合且 3D 实验限于同引擎扰动，不会产生抢 Best Paper 的 `strong_champion`）。

### 3.2 分级缺陷全清单（`P0 = 0 / P1 = 6 / P2 = 5`）

#### `P0`（阻断投稿硬伤）：**0 项**

#### `P1`（强烈建议修改的重要缺陷）：**6 项**
1. **`[P1-1]` 外部效度核心软肋：`Gate P2` 窄初始分布 + 高单步执行噪声人为锁死了 $\rho_{\mathrm{trial}}$ 的物理上限，未能公平覆盖 `SureSim`/`SCAPE` 的宽场景条件设定**（`run_position_gateP2_confounder_free_ppi.py:740`，`main.tex:322-338`）
   - **法医证据**：我们对 `raw_binary_trials_real`（$24\times 128$）做了跨策略种子难度方差分解：在 `Square` 上，128 个初始种子跨 24 个策略的平均成功率标准差仅为 `0.1066`（而纯 i.i.d. 二项噪声期望就已经有 `0.0822`），说明初始状态 $s_0$ 本身在 RoboMimic 窄桌面出生框 + 400 步独立随机执行抖动（`act_noise=0.025`）下仅解释了约 **5%–15% 的单试次成败方差**！这意味着**哪怕拿第二台物理完全相同的真实环境（零动力学差距）独立重跑同一 $s_0$**，其试次级相关系数 $\rho_{\mathrm{trial}}$ 天花板也只有 $\sim 0.15\text{--}0.25$。而 `SureSim` 与 `SCAPE` 针对的是**宽场景/多样初始位姿 $x\sim\mathcal{X}$**（简单位姿 vs 极端角落/遮挡位姿，$\mathrm{Var}(\mathbb{E}[Y\mid x])$ 大，$\rho_{\mathrm{trial}}\ge 0.5$）。不点破这一“状态可重复性（ICC）决定 $\rho_{\mathrm{trial}}$”机制、且缺少一组高场景异质性下 PPI++ 确实跨过相变生效的正向对照，极易被 `SureSim`/`SCAPE` 阵营审稿人反击为实验设定偏向负面结论。
2. **`[P1-2]` Check 1 前向零分布假设代理采样数 $N_u \to \infty$，对慢速生成式视频世界模型具有反保守（过拒）偏差**（`run_position_gateP1_unified_audit.py:224-248`，`main.tex:120, 126, 372`）
   - **法医证据**：`simulate_oracle_null` 仅对真实试次抽样 $\hat{p}^{(b)}\sim\mathrm{Bin}(n,\tilde{p})/n$，而将理想代理分数固定为无噪真值 $S_k \equiv \tilde{p}_k$。对廉价物理仿真（$N_u\ge 500$）该近似成立；但对单次推理昂贵的扩散视频世界模型（如 `WorldGym`、`WorldArena 2.0` 常仅跑 $N_u=10\text{--}20$ 次代理 rollout），代理侧自身的二项采样方差同样会向下衰减 $\tau_{\mathrm{obs}}$。用 $N_u=\infty$ 零包络去裁决有限 $N_u$ 的世界模型，会把“代理侧 rollout 预算不足”误判为 `GENUINE_PROXY_FAILURE`。只需在 `simulate_oracle_null` 中加入双侧有限预算 $\hat{S}_k^{(b)}\sim\mathrm{Bin}(N_u,\tilde{p}_k)/N_u$（默认 $N_u=\infty$，当 $N_u<\infty$ 时联合抽样），即可彻底堵死这一理论漏洞。
3. **`[P1-3]` 小策略数（$K=3,4$）下 Louis-EB 先验方差估计低自由度不稳定性，以及 $s_{\hat{p}}^2\le\bar{v}\Rightarrow B=0$ 平坦退化未定义**（`run_position_gateP1_unified_audit.py:200-221, 783`；`run_position_gateP2_confounder_free_ppi.py:181-190`；`main.tex:172, 373, 431`）
   - **法医证据**：① Table 4 中 13/37 个面板为 $K=4$（$df=3$），WorldGym 17-task 更是逐任务在 **$K=3$（$df=2$）** 上单独估计 $B_t$；实测将 WorldGym 17-task 改为跨 17 任务池化组内自由度（$df=34, B_{\mathrm{pooled}}=0.8779$）后，`Bin(10)` Louis-EB 从论文报告的 `CI [0.722, 0.957], p=0.041 (ENV)` **直接翻转为 `CI [0.761, 0.957], p=0.0123 (FAIL)`**（反而使 `Bin(10)` 与 `Bin(20)` 结论完全一致！）。② 当低信噪比下面板样本方差 $s_{\hat{p}}^2\le\bar{v}$ 时，$B=0\Rightarrow \tilde{p}_k^{\mathrm{Louis}}\equiv\bar{p}$，导致 $\tau_b(\tilde{p},\hat{p}^{(b)})=0/0=\mathrm{NaN}$（在 `Gate P2` `Can` $n=10$ 中导致 `2/200` 次抽样返回 `UNCOMPUTABLE` 并被从分母静默剔除为 `198`）。Appendix A.3 与 Check 1 必须明确规定 $B=0$ 时自动判为 `Underpowered / Attenuation-Consistent`（而非 `UNCOMPUTABLE`），并建议 $K\le 4$ 时优先并报 Jeffreys 先验或跨任务池化 $B$。
4. **`[P1-4]` `Gate P2` 附录表 `Top-12` 竞争子集写死按 `NaiveSim` 排序且正文零披露 + 子抽样共享 CRN 种子与独立二项零分布口径微偏**（`run_position_gateP2_confounder_free_ppi.py:172, 804-805`，`main.tex:322-331, 518-545`）
   - **法医证据**：`top12 = np.argsort(-r_naive)[:12]` 用单一基线代理 `NaiveSim` 选出的前 12 名去考核全部 5 个代理，论文未作任何说明（改按真实 `real_target_gt` Top-12 后 `Can|ObsPert` $\tau_{12}$ 从 `+0.831` 降至 `+0.626`）；同时正文第 5.2 节未写出 Target 与 5 个代理的具体物理扰动参数（读者在正文看到 `ExactPhys` 也失败且 $\rho_{\mathrm{trial}}=0.159$ 会困惑为何“精确物理”也失败，翻到第 13 页附录 C.1 才看到 Target 含 1 步延迟与传感器/执行器噪声而 `ExactPhys` 无延迟无噪声）。
5. **`[P1-5]` 两处显著版面与图表硬伤：Figure 3(a) 图例直接遮挡真实数据点 + 全文 10+ 处 LaTeX 数学范围渲染成“乘以负数”**（`main.pdf` 第 5/7/8/14/15 页；`build_figures.py:342`；`main.tex:317, 335, 559-561, 589`）
   - **法医目检证据**：
     1. **Figure 3(a)（PDF 第 5 页，`fig4_failure_taxonomy_and_protocol.pdf`）**：左下角不透明图例框（`loc="lower left"`，覆盖横轴 $\tau\in[-0.32,+0.41]$）正好压在底行 `SimplerEnv VM (10 panels)` 上，**把 `SimplerEnv VM` 的两个最低分面板（`Pick Coke Can Top4` $\tau=0.000$ 与 `Close Drawer Top4` $\tau=+0.333$）及左端横线彻底遮没**，视觉上造成 `SimplerEnv VM` 全部 $\ge 0.60$ 的假象，与下方图注 *"Full-axis distribution of all 37 audited real-vs-proxy panels... No positive axes are hidden"* 形成刺眼反差。
     2. **LaTeX 负号粘连排版 Bug**：`main.tex:317, 335, 559-561, 589` 中所有形如 `$0.41\times\text{--}0.88\times$`、`$0.92\times\text{--}1.01\times$`、`$1.00\times\text{--}1.33\times$` 的数学公式，因首个 `\times` 后接 `\text{--}` 被 TeX 当作二元运算符在 `\times` 后插入空格、而在短横后无空格，在 PDF（第 7、8、14、15 页共 10 余处）全部渲染成了 **`0.44 × –0.88×`** 与 **`1.00 × –1.33×`**，肉眼几乎与“0.44 乘以负 0.88”无法区分！应改为 `0.44$\times$--0.88$\times$` 或 `$0.44{\times}\text{--}0.88{\times}$`。
6. **`[P1-6]` 仓库封版台账 `tex_sha256` 跨平台 CRLF/LF 失配，导致 Linux 环境下 `lint_repo_hygiene.py` Check 1 失败**（`docs/ideas/master_idea_ledger.json` `sealed_vault[0].tex_sha256` vs `scripts/lint_repo_hygiene.py:118`）
   - **法医实测证据**：Linux 实跑 `check_sealed_vault` 直接报错 `[Check 1] SHA-256 mismatch for BENCH-04 TEX: 19ed0035... != b0b9740b...`。根因是封版时在 Windows CRLF 工作树计算了 `main.tex` 的 SHA-256，而 Git 远端存储为 LF。

#### `P2`（轻微抛光项）：**5 项**
1. **`[P2-1]` 主表 Table 3 末行二次舍入偏差**（`main.tex:359`）：`Lift | ActPert` 的 $r=0.6046$ 应记为 `.60`（现误从附录表 `.605` 二次进位为 `.61`）。
2. **`[P2-2]` Figure 1(b) 与 Figure 4(b) 局部图例/文本框压线**（`build_figures.py:126-133, 286`）：PDF 第 3 页 Figure 1(b) 右下文本框压住蓝色 `Square` 折线（$n=20$）及 $n=40, y=15.5\%$ 散点；第 8 页 Figure 4(b) 右上图例压住 `y=1.0` 基准虚线；且 Figure 4(b) 画的是 $n=20$ 五代理中位数，图注却引用了全 135 格单格范围 `(0.41x–0.88x)`。
3. **`[P2-3]` 跨学科“噪声天花板（Noise Ceiling）”与排序推断经典文献归功缺失**（`main.tex:86-89, 123-138`）：本文“Forward Oracle-Proxy Null Envelope”在统计本质上是针对二项观测误差的**参数自助法经验贝叶斯噪声天花板（Noise Ceiling）**。补充引用计算神经/视觉评测中的经典 Noise Ceiling 文献（如 Spearman 1904; Nili et al. 2014 *PLOS Comput. Biol.* RSA noise ceiling; Schrimpf et al. 2018 *Brain-Score*）及计量经济学排序置信集权威文献（Mogstad, Romano, Shaikh, & Wilhelm 2024 *Rev. Econ. Stud.*），可有效预防统计背景审稿人批评“给经典 Noise Ceiling 重新起名”。同时建议将教科书级代入式 `Proposition 3.2` 降调命名为 `Corollary 3.2` 或 `Proposition 3.2 (Compound Binary Misclassification Power, after Rogan & Gladen 1978)`。
4. **`[P2-4]` 参考文献元数据更新**（`references.bib:93, 451, 528`）：`anon2026reliabilityfloor`（`OpenReview J2Yg9vJcYb`，*Below the Reliability Floor: Recovering True Success from Judge-Gated Loops*）联网核实已由 **Tautik Agrahari & Jeff Joji** 正式实名发表于 **TMLR（入选 NeurIPS 2026 Journal Track）**，不应再列为 `Anonymous Authors`；`lee2025correctlyreport`（`2511.21140`）已发表于 ICML/PMLR。全篇 74 条文献经联网抽核 **0 幻觉/僵尸文献**。
5. **`[P2-5]` `Impact Statement` 跨页断段与目录历史残留文件**（`main.pdf` 第 8–9 页；`manuscript_icml2027_position/figures/`）：正文于第 8 页右栏第 433 行结束（约 `7.80 页 <= 8.00 页`，完全符合 ICML 官方“正文 ≤ 8 页、Impact Statement 与 References 不计入 8 页上限”的规定）；但 `Impact Statement` 在第 8 页底部仅排 4 行后断页至第 9 页排 13 行，若遇机械按“含 Impact Statement ≤ 8 页”硬卡的脚本或为美观起见，建议微缩前文 10–13 行垂直间距让 `Impact Statement` 完整收进第 8 页（或直接 `\newpage` 置于第 9 页顶部）。此外 `figures/` 与 `results/` 下仍残留旧版未引用的 `fig1_five_stage_cascade.pdf/.png`、`gateA_wm_audit.json` 等过程文件（且 `fig3` 与 `fig4` PDF 文件名与正文图号对调），建议提交源码包前清理。

---

## 4. 反方攻防压力测试 & 模拟顶会审稿人最尖锐的 5 个问题（按拒稿杀伤力排序）

### 反方（Skeptic）3 大致命攻击 vs 力保者（Advocate）Rebuttal 防守评估
- **致命攻击 1（针对 Section 5.2 外部效度与 `SureSim`/`SCAPE` 公平性）**：`Gate P2` 在窄初始状态分布上叠加 400 步独立执行噪声，使 $s_0$ 本身只决定 <15% 的成败方差，从构造上扼杀了 $\rho_{\mathrm{trial}}$（连 `ExactPhys` 也只有 $0.159$），据此宣称 PPI++ 在接触操作中普遍停滞属于以偏概全。
  - *Advocate 能否守住？* **不改论文仅靠口头 Rebuttal 较难完全守住（50% 胜率）**；但只要在论文中显式给出 $\rho_{\mathrm{trial}} \le \sqrt{\mathrm{ICC}(s_0)}$ 的方差分解解释，并补一组宽初始状态/多场景难度（使 $\rho_{\mathrm{trial}}>0.5$、PPI++ 效率跃升至 $>1.5\times$）的双向相变曲线，就能从“被质疑实验偏置”反杀为“精确刻画了 `SureSim`/`SCAPE` 何时生效、何时失效的充要边界”（**90% 胜率**）。
- **致命攻击 2（针对 Check 1 忽略代理侧有限 rollout 方差 $N_u$）**：扩散视频世界模型生成极其昂贵，往往每个策略只跑 $N_u=10\text{--}20$ 条视频；Check 1 用 $N_u=\infty$ 零包络把代理侧自身的蒙特卡洛噪声也判成“代理物理失效”，对世界模型不公平。
  - *Advocate 能否守住？* **极易通过补跑 5 秒 CPU 双侧二项零分布完美守住（95% 胜率）**：因为 `WorldEval`（`-FID` 连续特征均值）、`SimplerEnv`（大 $N_u$ 仿真）不受影响，而对 `WorldGym` 等补充有限 $N_u$ 双侧二项包络对比表即可彻底消解质疑。
- **致命攻击 3（针对统计原创性“新瓶装旧酒”）**：Forward Oracle Null 就是心理测量/神经科学里的 Noise Ceiling，Prop 3.2 就是 Rogan–Gladen 1978 + Wald MDE，Prop 3.1 只在无界代理分数 $\Delta_F\to\infty$ 下成立而绝大多数机器人成功率有界于 $[0,1]$。
  - *Advocate 能否守住？* **在 Position Paper Track 可以守住（80% 胜率）**：ICML Position Track 评审核心标准是“立场是否切中社区普遍病灶、证据是否扎实、处方是否可操作”，而非发明新统计定理；只要主动补齐 Noise Ceiling 与计量排序推断引用、将 Prop 3.2 谦逊定位为操作性推论，审稿人便失去了攻击“夸大理论原创”的靶子。

### 模拟顶会审稿人最尖锐的 5 个问题（拒稿杀伤力由高到低）
1. **[杀伤力 #1 — 极高]** 在 Section 5.2 中，如果用完全相同的 `real_target_gt` 环境独立跑两遍（仅更换传感器与执行器噪声的随机种子），配对试次相关系数 $\rho_{\mathrm{trial}}(Y_{\mathrm{real}}^{(1)}, Y_{\mathrm{real}}^{(2)})$ 本身最高能到多少？如果真实环境自身同初始状态可重复性上限就只有 $\sim 0.2$，那么 PPI++ 停滞究竟是因为“代理动力学失配”，还是因为你们没像 `SCAPE` 那样对高方差场景协变量 $x$ 条件化？
2. **[杀伤力 #2 — 高]** Check 1 的零假设假设代理分数 $S_k$ 具有无限采样精度（$N_u\to\infty$）。对于 Table 4 中同样只有 $N_{\mathrm{proxy}}=10\text{--}20$ 次视频生成试次的世界模型面板（如 `WorldGym`、`WorldArena 2.0`），若在零分布中同时注入 $\mathrm{Bin}(N_{\mathrm{proxy}}, \tilde{p}_k)/N_{\mathrm{proxy}}$ 代理采样方差，`19/37` 的失效比例会下降多少？
3. **[杀伤力 #3 — 中高]** Table 4 中有 13 个面板策略数 $K=4$，WorldGym 逐任务分析更是 $K=3$。在 $df=2\text{--}3$ 上做矩估计经验贝叶斯去卷积（Louis-EB）具有极高的方差估计噪声，且当 $s_{\hat{p}}^2 \le \bar{v}$ 时 $B=0$ 会令 $\tilde{p}^{\mathrm{Louis}}$ 坍缩为常数使 $\tau_b$ 无定义（`0/0`）。协议在 $B=0$ 或 $K\le 4$ 时的确定性回退规则是什么？Check 1 中 $q_{0.025}<0.45$ 的阈值是否有功效或等价性检验推导支撑？
4. **[杀伤力 #4 — 中]** Proposition 3.1 取极限 $\Delta_F \to \infty$，但你们审计的 37 个面板中有 31 个面板的代理指标是严格有界于 $[0,1]$ 的成功率（此时 $\Delta_F \le \bar{s}_{\mathcal{C}} \le 1$，$r_{\mathrm{pool}}$ 仍依赖于 $r_{\mathcal{C}}$）。为什么不在命题中一并给出有界 $[0,1]$ 代理零底（$S_f=0$）下的精确闭式表达式？
5. **[杀伤力 #5 — 中低]** Appendix Table 5 的竞争子集 $\tau_{12}, r_{12}$ 是按什么基准选出的前 12 名策略？如果是按 `NaiveSim` 排序选出的固定子集，为什么不用真实目标环境 `real_target_gt` 的 Top-12 或各代理自身的预测 Top-12，以避免基准选择偏置？

---

## 5. Step 5 交叉对照（对比原 `redteam_audit_signoff.md` 与 `P-Accept` 报告）+ 诚实相对定位

### 5.1 与仓内原双路红队及 `P-Accept` 的逐项对照
1. **原双路红队（`redteam_audit_signoff.md`）做得非常扎实的部分**：首轮精准拦截并闭环修复了三大真正的致命硬伤（`q025` 双侧 95% CI 与单侧 0.05 混写、`tau@128 vs null@10` 样本量错配、`Gate P2 v1` 跨环境未加盐 RNG 噪声共享），使当前版本的**数据-代码真值一致性达到了极高水准**。
2. **原双路红队（签出 `P0=0, P1=0, GO`）与 `P-Accept` 共同漏检的新问题（本次独立审计新增检出）**：
   - **视觉/排版真盲区**（即便 `P-Accept` 开了 `vision=ON` 也完全漏检）：① **Figure 3(a) 左下图例直接遮死 `SimplerEnv VM` 的 $\tau=0.000$ 与 $+0.333$ 两个数据点**；② **`main.tex` 10+ 处 `$0.41\times\text{--}0.88\times$` 渲染为 `0.41 × –0.88×` 负号粘连**；③ Figure 1(b) 文本框压蓝色曲线；④ Table 3 `Lift|ActPert` `.61` vs `.60` 二次舍入。
   - **代码/统计深层盲区**：① `Gate P2` 初始状态 $s_0$ 仅解释 5%–15% 试次方差的**定量方差分解**（揭示为何 `ExactPhys` 自身 $\rho_{\mathrm{trial}}$ 也只有 $0.159$，以及与 `SureSim`/`SCAPE` 宽场景设定的结构性差异）；② WorldGym 17-task 在 $K=3$ ($df=2$) 逐任务估计 $B_t$ vs 跨任务池化 $df=34$（$p=0.041$ `ENV` 翻转为 $p=0.0123$ `FAIL`）及 $B=0$ 时 `Gate P2` `Can@n=10` 静默丢弃 `2/200` 分母样本；③ `Gate P2` `Top-12` 固定按 `NaiveSim` 切片未披露；④ `master_idea_ledger.json` 封版 `tex_sha256` 写入 CRLF 哈希导致 Linux 下 `lint_repo_hygiene.py` Check 1 报错；⑤ 经典 **Noise Ceiling** 跨学科归功缺失与 `OpenReview J2Yg9vJcYb` 已在 TMLR（Agrahari & Joji, 2026）实名发表。
3. **对 `P-Accept` 评分（`71.6% Accept` / 单次抽签 `55.9%`）的冷静校准**：
   - `P-Accept` 的文字诊断（指出了 Check 1 忽略 $N_u$、第 5.2 节未在正文交代 MuJoCo 扰动参数、Prop 3.1/3.2 偏综合与有界 $[0,1]$ 差距、$K=4$ EB 不稳定）相当犀利且与本次独立审计高度印证！
   - **但 `P-Accept` 的 `71.6%` 去噪共识分偏乐观约 `10–15 pp`**，原因在于其参考锚点池（`p_accept_icml2027_zh.md:81-93`）抽取的 **10 篇对比论文全部是 ICML 2026 Main Track 普通技术论文**（GFlowNet、语言模型字节压缩、时序预测、代码仓库优化等，平均主题相似度仅 `0.162`，**0 篇 Position Paper**）！真实的 **ICML Position Paper Track** 审稿人池会更集中地拷问“立场是否只是把众所周知的统计常识搬到机器人评测”以及“受控实验是否对替代观点（PPI/SCAPE）足够公平”。因此，其含审稿人委员会方差的 **`P_1-shot = 55.9%`** 反而更接近当前原稿在真实 ICML 2027 Position Track 的单次投稿录用概率。

### 5.2 诚实相对定位
- **当前原稿定位**：**`Borderline Accept`（真实单次录用概率 `52% – 58%`）**。
  - **为什么没有更低（不至于落入 Reject / Borderline Reject）**：相比往年 ICML Position Track 大量纯观点综述（如 `Vandergrift et al., ICML 2026` 仅作概念区分无统计检验），本文拥有极罕见的 37 面板无过滤定量元审计、严谨的四先验敏感性阶梯、零分母注水的 9 vs 11 分类体系以及诚实保留的正面反例，数据与代码链条干净扎实，足以赢得至少 1–2 位实证派审稿人与 AC 的尊重。
  - **为什么当前没有更高（尚未站稳 `Accept` 70%+）**：6 项 `P1` 隐患（尤其是 `Figure 3a` 图例遮挡数据点 + `× –0.88×` 排版硬伤一眼破坏“法医级严谨”第一印象，外加 Check 1 忽略 $N_u$ 与 Section 5.2 缺少高场景方差正向 PPI++ 相变对照）给了挑剔的统计审稿人现成的拒稿抓手。

---

## 6. 高杠杆修改处方（Top-3，截稿前投入产出比最高）

1. **[Top-1 | 仅需 <15 分钟改脚本+重绘，直接消除全部视觉/排版与封版校验硬伤]** **修复 `build_figures.py` 图例遮挡、`main.tex` 数学短横粘连与 LF 封版哈希**
   - 在 `manuscript_icml2027_position/build_figures.py:342`（Figure 3a）将 `ax1.set_ylim(-0.85, 5.55)` 或把 `ax1.legend` 移至顶部框外 `bbox_to_anchor=(0.5, 1.15)`，彻底露出 `SimplerEnv VM` 在 $\tau=0.000$ 与 $+0.333$ 的两个绿点；在 `build_figures.py:126`（Figure 1b）将右下文本框移至左上图例下方或缩小字号避开蓝色 `Square` 折线。
   - 全局替换 `main.tex:317, 335, 559-561, 589` 中的 `$A\times\text{--}B\times$` 为 `$A{\times}\text{--}B{\times}$`（消除 `0.41 × –0.88×` 负号错觉），修正 `main.tex:359` Table 3 `.35/.61` $\to$ `.35/.60`，微调 10 行间距让 `Impact Statement` 完整收进第 8 页（或 `\newpage` 起于第 9 页），更新 `references.bib:528` 为 `Agrahari & Joji (TMLR 2026)`，并在 `scripts/lint_repo_hygiene.py:118` 对 `.tex` 统一按 `.replace(b"\r\n", b"\n")` 归一化哈希（同步更新 `master_idea_ledger.json` 的 `tex_sha256`）。
2. **[Top-2 | 仅需 ~10 秒 CPU 增补，封死统计审稿人最大拒稿点]** **在 Check 1（`run_position_gateP1_unified_audit.py` & Section 2.1 / Appendix A.3）补入有限代理预算 $N_u$ 双侧二项包络、跨任务池化 $B$ 与 $B=0$ 确定性回退规则**
   - 将 `simulate_oracle_null` 升级为支持可选 `n_proxy_trials`（当 $N_u<\infty$ 时同时抽样 $\hat{S}_k^{(b)}\sim\mathrm{Bin}(N_u,\tilde{p}_k)/N_u$ 与 $\hat{p}_k^{(b)}\sim\mathrm{Bin}(n_k,\tilde{p}_k)/n_k$），在附录加一小表展示 $N_u\in\{20, 50, \infty\}$ 下失效面板数的稳健性；明文规定 $s_{\hat{p}}^2\le\bar{v}\Rightarrow B=0$ 时直接归入 `Attenuation-Consistent (Underpowered)`（修复 `subsample_n_detection_power` 丢弃 `UNCOMPUTABLE` 的微小分母漂移），并在 Section 2.1 主动引用经典 **Noise Ceiling**（Spearman 1904; Nili et al. 2014; Schrimpf et al. 2018）与排序置信集（Mogstad et al. 2024）文献。
3. **[Top-3 | 仅需在 Section 5.2 正文加 4 行参数表 + 1 组轻量双向相变对照，彻底化解 `SureSim`/`SCAPE` 阵营反扑]** **透明化 `Gate P2` 物理扰动定义并展示 PPI++“由负转正”的双向相变边界**
   - 在 Section 5.2 正文用紧凑单行/微表直接写明 `Target`（含 1 步延迟 + 独立传感/执行噪声）与 5 个代理的物理差异（解释为何无延迟无噪的 `ExactPhys` 也会产生接触分岔），并在 Appendix Table 5 同时披露 `real_target_gt` Top-12 口径；
   - 在 Section 5.2 显式指出试次相关性受场景可重复性 $\rho_{\mathrm{trial}} \le \sqrt{\mathrm{Var}(\mathbb{E}[Y\mid s_0])/\mathrm{Var}(Y)}$ 制约，并补入一组**高场景难度异质性（宽出生域/多物理场景协变量 $x$）**的合成或 MuJoCo 对照点，直观展示当场景异质性把 $\rho_{\mathrm{trial}}$ 推过 $0.50\text{--}0.75$ 相变线时 PPI++ 确实如 `SureSim`/`SCAPE` 预期般取得 $>1.5\times\text{--}2.5\times$ 样本效率增益——这将把 Section 5.2 从“单向否定 PPI”升华为无懈可击的**双向相变定界**。

---

## 第二部分：首轮独立量化评分卡（`2026-12-14T13:56:05Z`）

按 **ICML 官方最新 OpenReview 6 分制**（1=Strong Reject, 2=Reject, 3=Weak Reject, 4=Weak Accept, 5=Accept, 6=Strong Accept）、**传统顶会 10 分制**与**法医审计 100 分制扣分表**，不掺水分的独立量化打分如下：

---

### 一、核心总分速览（当前原封版 vs 修完 Top-3 处方后）

| 评分体系 | 当前封版稿（含 6 项 `P1` 隐患） | 修完 Top-3 `P1` 处方后预期 | 档位说明 |
|---|---|---|---|
| **ICML 官方 6 分制（均值）** | **`4.00 / 6.00`**（组合 `[5, 4, 4, 3]`） | **`4.50 / 6.00`**（组合 `[5, 5, 4, 4]`） | ICML 录用生死线约 `4.0–4.25`；`4.00` 属 **Borderline / Weak Accept**，`4.50` 稳进 **Accept** |
| **传统顶会 10 分制（校准分）** | **`6.1 / 10`** | **`6.9 / 10`** | 对照仓内 `P-Accept` 给的 `6.93/10`：原评估漏检了图例遮数据点、负号排版错与 $s_0$ 方差天花板，扣回虚高 `0.8` 分后真实水位在 `6.1` |
| **法医审计百分制** | **`81 / 100`** | **`89 / 100`** | 数据代码真值接近满分，主要失分在统计边界、外部效度对称性与图表版面 |
| **单次投稿真实录用概率** | **`55%`**（`52% – 58%`） | **`68%`**（`65% – 72%`） | Position Track 单次委员会抽签口径 |

---

### 二、模拟 ICML 2027 Position Track 四位审稿人面板打分（6 分制 & 10 分制）

| 审稿人画像 | ICML 6 分制 | 对应 10 分制 | Confidence (1–5) | 打分核心依据（不讨好实话） |
|---|---|---|---|---|
| **R1：具身评测 / Benchmark 实证派** | **`5 / 6`** (Accept) | `7 / 10` | `4 / 5` | 高度认可 37 个公开面板无过滤元审计、9 vs 11 严格分母剥离、诚实保留 `dWorldEval`/`Ctrl-World`/`SimplerEnv VM` 正面结果及 4 步可落地协议。 |
| **R2：Position Track 综合方法派** | **`4 / 6`** (Weak Accept) | `6 / 10` | `3 / 5` | 立场鲜明且比往年纯倡议型 Position 扎实得多；但指出 Figure 3a 图例遮住 `SimplerEnv VM` 低分点、`× –0.88×` 排版失误，以及正文未直接交代 MuJoCo 5 种代理物理差异。 |
| **R3：统计方法学 / LLM-as-a-Judge 专家** | **`4 / 6`** (Weak Accept，偏严可掉至 `3`) | `6 / 10` | `4 / 5` | 赞赏避免无限 MSE 插件去衰减与对称报告 Wald 覆盖率；但挑出 **Check 1 忽略有限代理预算 $N_u$**、**$K=3,4$ ($df=2,3$) Louis-EB 不稳定且 $B=0$ 退化未定义**、未引经典 **Noise Ceiling** 文献，以及 Prop 3.2 实为教科书 Rogan–Gladen 代入。 |
| **R4：`SureSim` / `SCAPE` / Sim-to-Real 阵营** | **`3 / 6`** (Weak Reject) | `5 / 10` | `4 / 5` | 攻击 Section 5.2 在窄出生框 + 高单步执行噪声下令 $s_0$ 仅占 <15% 成败方差，人为锁死 $\rho_{\mathrm{trial}}\le 0.175$（连 `ExactPhys` 也仅 `0.159`），未覆盖宽场景异质性下 PPI++ 真正生效的正向相变区。 |
| **Senior AC 终审综合** | **`4.00 / 6.00`** | **`6.1 / 10`** | — | **Borderline Accept**：无 `2/6 (Reject)` 硬伤票，R1 愿保，但需作者在 Rebuttal 顶住 R3/R4 的方法学质询。若投稿前先把 R3/R4 的靶子堵上，R4 可从 `3` 升 `4`、R2/R3 升 `4–5`。 |

---

### 三、法医审计 100 分制分项成绩与精确扣分账单

| 审计维度（权重） | 得分 | ICML 1–4 子分 | 得分亮点与精确扣分项 |
|---|---|---|---|
| **1. 数据真值与代码可复现性（25 分）** | **`24 / 25`** | Soundness: `3.5 / 4` | **亮点**：`--unit_test` 全过、Gate P1 全量重跑逐字节一致、Gate P2 75 条随机种子管线从原始 `24×128` 二值矩阵逐位复算 0 误差、630+ 表格数字零造假、严格 FP32 与加盐 RNG 隔离。<br>**扣分**：`-0.5`（`master_idea_ledger.json` 写入 Windows CRLF `tex_sha256` 致 Linux `lint_repo_hygiene.py` Check 1 报错）；`-0.5`（Table 3 `Lift\|ActPert` `.6046` 二次舍入写为 `.61`）。 |
| **2. 核心立场价值与社区影响力（20 分）** | **`17.5 / 20`** | Contribution: `3.5 / 4` | **亮点**：“双侧盲区（既防零底/锚点虚高，又防小样本真值噪声冤杀好代理）+ 试次级 $\rho_{\mathrm{trial}}$ 门控 PPI++”直击具身评测当前最大痛点，实用价值极高。<br>**扣分**：`-2.5`（协议中 $q_{0.025}<0.45$ 等经验阈值尚缺严格等价性检验推导）。 |
| **3. 统计与数学严谨度（20 分）** | **`14.5 / 20`** | — | **亮点**：Prop 3.1/3.2 代数推导精确无误，四先验阶梯与 Holm-FWER 透明。<br>**扣分**：`-2.5`（Check 1 假设 $N_u\to\infty$，对慢速视频世界模型反保守）；`-2.0`（$K=3,4$ 下 Louis-EB 自由度过低——池化 $df=34$ 会翻转 WorldGym `Bin(10)` 结论，且 $B=0$ 退化未定义）；`-1.0`（Prop 3.1 $\Delta_F\to\infty$ 与 31/37 有界 $[0,1]$ 成功率面板存在渐近距离，Prop 3.2 理论原创度偏低）。 |
| **4. 受控实验设计与外部效度（15 分）** | **`10.5 / 15`** | — | **亮点**：24 策略干净训练、去除了早期版本跨环境噪声泄漏与样本量错配。<br>**扣分**：`-3.0`（窄初始分布锁死 $s_0$ 可解释方差上限，缺少宽场景 $\rho_{\mathrm{trial}}>0.5$ 使 PPI++ 生效的正向相变对照，且全为同引擎 MuJoCo 无真机/视频 WM 配对试次）；`-1.5`（`Top-12` 固定按 `NaiveSim` 切片未披露，正文隐藏了 5 代理具体扰动参数）。 |
| **5. 文献公允性、查重与归功边界（10 分）** | **`8.5 / 10`** | — | **亮点**：74 篇文献 0 幻觉，对 `ICLR27 #50440`、`RAVEL`、`Li & Ni`、`SureSim`/`SCAPE`、`Dorner`/`Lee`/`Chen` 划界极其诚实。<br>**扣分**：`-1.0`（漏引跨学科 **Noise Ceiling** 与计量经济学排序置信集经典源头文献）；`-0.5`（`OpenReview J2Yg9vJcYb` 已由 Agrahari & Joji 实名发于 TMLR 2026 未更新）。 |
| **6. 图表视觉质量与排版合规（10 分）** | **`6.0 / 10`** | Presentation: `2.8 / 4` | **亮点**：正文 `7.80 页 <= 8.00 页` 合规，行文逻辑紧凑清晰。<br>**扣分**：`-2.0`（**Figure 3a 图例直接遮挡 `SimplerEnv VM` 两个低分真实数据点**）；`-1.5`（全文 10+ 处 `$0.41\times\text{--}0.88\times$` 渲染成 `0.41 × –0.88×` 似乘以负数）；`-0.5`（Figure 1b 文本框压线、`Impact Statement` 第 8/9 页断段）。 |
| **总计** | **`81.0 / 100`** | — | **修完 Top-3 处方后可追回 `+8.0` 分 $\to$ `89.0 / 100`（稳态 `Accept`）** |
