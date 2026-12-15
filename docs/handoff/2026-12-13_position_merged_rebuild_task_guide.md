# 任务指导书（Position Track 唯一保留主力）：`BENCH-01 + BENCH-04` 合并重构执行单

> **2026-12-15 归档更正**　[合并题已停止投入](../audits/2026-12-15_bench04_closeout/README.md)。下文涉及 BENCH-01 和 BENCH-04 的旧封版、排期与算力授权均已失效。ICML 2027 Position 占用 0/1。

> **发布日期**：2026-12-13（双盲外部红队审计终局校准版）  
> **当前状态**：原 `BENCH-01` 与原 `BENCH-04` 的 `L5_SEALED` 均已撤销；合并为 ICML 2027 Position Paper Track **唯一冲刺线（`L3_REWORK_PRIORITY`，全仓 Position 硬配额收缩为 1 篇）**。  
> **算力授权**：先跑 **30 分钟远端 CPU 去衰减蒙特卡洛（Gate P0，严禁在 station 本地跑）** + 约 **4–6 小时 `l40s-1`（NVIDIA L40S 48GB）** 无混淆因果实验（严禁碰 4090/5090）。  
> **前置必读**：`docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`、`docs/RED_TEAM_AUDIT_GATES.md`、`docs/audits/2026-12-13_icml2027_red_team_report_b.md`。

---

## 一、为什么必须彻底合并重构？（禁止再单独投原版）

1. **避免同轨 Salami-Slicing 自杀**：原两篇标题模板、结构、图风、5-Gate `*-Card` 套路高度克隆，且居然在同一个统计量 **MDE** 上公式互打（`BENCH-01` 用 50% 功效临界值，`BENCH-04` 用 80% 功效公式）。
2. **两篇各自的单飞硬伤均不可直接修补**：
   - 原 `BENCH-01` 把已被仓库 `2026-12-13` 禁用的 **`RoboDojo`** 当头号实证支柱（25 次引用），塞入已知混淆的 `stage3` 并隐藏狂胜的 `sim_vis_only`，犯 **FM2 vs FM5 实机噪声衰减偏差自相矛盾**，且仅 15 篇文献与一般 ML 脱节；
   - 原 `BENCH-04` 的标题主张（“视觉保真度不能认证策略评估器”）在 2026 年底已是行业共识（VAML 2017、Objective Mismatch `2002.04523`、`WorldSimBench`、`World-in-World`、`2609.16697`），Prop.1(1) 数学证伪，头条 “14 轴 $\tau=+0.024$ / 0/16 认证” 修完挑数与 4 处代码 Bug 后直接坍塌，且唯一实验是零像素混淆 8D MLP、还缺强制 `Impact Statement`。

---

## 二、合体新 Position 的核心立场与差异化切口

- **建议新主线**：  
  ***Position: Proxy Policy Evaluators Require De-Attenuated Statistical Certification — From Simulators to Embodied World Models***
- **为什么 ICML 2027 通用 ML 社区会买账？**
  - 不再写“机器人仿真器/世界模型很差”（过时吐槽），而是针对所有依赖 **“廉价代理（物理仿真器 / 生成式世界模型 / 自动化 VLM-LLM 裁判）+ 小样本昂贵真值（实机 / 人工评测）”** 的 AI 排行榜，提出一套**可计算、去衰减、防误分类的统计认证立场**：
  1. **核心统计洞察（把原 `BENCH-01` 的漏洞反转为最强卖点）**：实机/真值仅 $n=10\text{--}25$ 试次时，哪怕上帝造出零偏差完美代理器，其与单次有噪实机排序的期望 Kendall $\tau$ 也会受**真值采样噪声衰减偏差（Attenuation Bias）**压低！必须先算**完美代理零分布 $\tau_{\mathrm{oracle}}$**，严格拆开“真值预算太小”与“代理器物理/构念失效”。
  2. **复合评委-试次功效定律（修正并诚实归属原 `BENCH-04` Prop.2）**：将自动化评委误分类（Youden's $J = \mathrm{TP}-\mathrm{FP}$）与有限试次 $n$ 结合为标准 **80% 功效 MDE** 与有效样本量 $n_{\text{eff}} = \kappa_J^2 n$（明确归功 Bross 1954、Rogan–Gladen 1978 与 Dorner et al. ICLR'25 `arXiv:2410.13341`，杜绝跨量纲拿序数 $\tau$ 错代二元 $J$），并升级到**同时排序置信集（`arXiv:2607.16259`）**。
  3. **跨仿真器与世界模型的真实结构性失效谱系（彻底甩掉 `RoboDojo`，只留硬核无争议证据）**：
     - **跨任务伪相关 & 地板膨胀**（`VISER` 单策略 0 跨策略对；`WorldArena 2.0` `SFT/Sim-RL` 锚点复制虚增 $r$ `+0.148`；`WoW` 去 0% 地板断崖 —— 使用**数学修正后的 Prop.1 渐近闭式界**）；
     - **生成式世界模型独有失效**：动作置乱反事实盲区（`dWorldEval` 对比旧模型）、角色正交性（`World-in-World` / `WorldArena`）、微调自举泄露（`WorldEval` 附录）；
     - **协议与指标别名**：TR-JR 别名（`RoboInF`，**必须同时诚实报 `global_8cfg_tau = +0.929`**）、运行时恢复干预敏感性（**修正 `LIBERO-Pro2.0` `Hold/Retry/Reset` 语义**）。
  4. **直面最强反方（ICML Position 必备！）**：单设一节严谨交锋并给出量化边界——**SureSim PPI (`arXiv:2510.04354`)**（不完美代理+少量真值何时能缩窄置信区间、何时因跨构念失配相关性不足而失效）、**RoboArena (`2506.18123`)**（分布式实机 A/B）、**Veo 评估器 (`2512.10675`)** 与 **Tseng et al. (`2511.11520`) / `dWorldEval` (`2604.22152`)** 的最新正面进展。

---

## 三、分阶段硬实验与纠错清单（先 30m CPU 定生死，再上 4–6h L40S）

### Gate P0（30 分钟远端 CPU，最先跑！）— 完美代理噪声衰减蒙特卡洛审计
- **目的**：在 `SimplerEnv`（$n=27\text{--}75$）、`WorldGym`（$n=10$）、`WorldArena 2.0`（$n=10$）等真实小样本真值配置上，用 $B=10{,}000$ 蒙特卡洛模拟“零偏差完美代理（$S_k \equiv p_k$）”对比二项抽样实机 $\hat{p}_k \sim \mathrm{Bin}(n, p_k)/n$ 的期望 $\tau_{\mathrm{oracle}}$、95% 区间与 Top-1 Regret。
- **直接判定**：
  - 凡实测 $\tau_{\mathrm{proxy}}$ 落在 $\tau_{\mathrm{oracle}}$ 95% 区间内的套件 → 归因于 **“真值试次预算锁死选型天花板”**（证明现有 $n=10$ 榜单在统计学上根本无法认证任何代理器）；
  - 凡实测 $\tau_{\mathrm{proxy}}$ **显著低于 $\tau_{\mathrm{oracle}}$ 95% 下界**的套件 → 才是铁打的 **“代理器构念/物理失效”**！
- **🔴 熔断线**：脚本必须在 `l40s-1`（或指定算力机）上跑，严禁在 2 核 station 本机跑；跑完后所有 $\tau/r$ 必须附 **Bootstrap 95% CI 或精确置换 $p$ 值**。

### Gate P1（1h 清理与全量重算）— 一次性清零原两篇全部数学、代码与事实 Bug
1. **彻底甩掉 `RoboDojo` 与拼贴数据**：删掉 `RoboDojo` 作为核心支柱（遵守 `2026-12-13_ban_robodojo_notice.md`）；删掉 `BENCH-01` 混淆的 `stage3` Table 4 与拼贴自 `bench02` 的 Appendix B.2；删掉 `BENCH-04` 零像素 8D MLP 与合成抛硬币循环验证。
2. **把“被审代理系统”与“上游诊断文献”严格分表**：
   - **禁止**把 `BenchmarkAudit`、`Sim-Real Recipe`、`Meta-Analysis Elo`、`PolaRiS`、`RoboTrustBench`、`WorldPhy`、`VideoPhy-2`、`RankRight`、`DetectingIsNotChoosing`、`WorldLeague` 塞进不合格认证分母！它们是**诊断证据来源 / 盟友文献**，只能分列引用，绝不再造“0/16、0/8”假分母。
3. **彻底去樱桃采摘（全量无筛选面板）**：
   - 对每一被审系统预先规定唯一主轴规则，并公布**全量轴分布 + 中位数 + 最差/最好区间**；
   - 必须如实报告：`WorldEval` Task A/B/C 全部 3 任务（`0.00 / +0.67 / +0.91`）、`RoboTrustBench` `GPT-5.4`（`+0.43 ~ +0.905`）、`WorldGym` `mean_per_task_tau = +0.741` 与 `pooled_51 top1_regret = 0.0 pp`、`Ctrl-World` `pooled_21 = +0.731`、`dWorldEval` 已发表跨架构/真机策略评估（$r=0.910\text{–}0.927$）、`SimplerEnv VM` Top-4 3/5 任务 $\tau \in [0.913, 1.000]$、`RoboInF global_8cfg_tau = +0.929`。
4. **修复全部 6 处公式与代码 Bug**：
   - **Prop. 1(1) 数学修复**：改写为精确极限 $\lim_{\Delta_F\to\infty} r_{\text{pool}} = \big(1 + \frac{N}{m}\frac{\mathrm{Var}_{\mathcal{C}}(J)}{\bar{J}_{\mathcal{C}}^2}\big)^{-1/2}$（并用数值 fuzzing 验证 $\Delta_F \in \{10^2, 10^4, 10^9\}$ 零误差）；
   - **MDE 统一为标准 80% 功效**：$(z_{1-\alpha/2}+z_{0.80})\sqrt{2\bar{\tilde{p}}(1-\bar{\tilde{p}})/(\kappa_J^2 n)}$，删去错误的 50% 功效临界值，删去拿有序 $\tau$ 硬代二元 Youden $J$ 的跨量纲算例；
   - **Roy–Vetterli `eRank` 修复**：`p = S / np.sum(S)`（$L_1$ 归一化奇异值，而非 `S**2`）；
   - **修复评分卡 3 处代码 Bug**：`WorldGym` `top1_regret_pp` 不再误填 `abs_err_pp=50.0`；`World-in-World`（`pools_orthogonal_roles=False`）不再被判 G3 FAIL；`PolaRiS` 不再替 `Ctrl-World` 的 `MMRV=0.22` 背锅；
   - **修正事实误读**：纠正 `LIBERO-Pro2.0` `Hold/Retry/Reset` 为运行时恢复干预；纠正 `VISER` 表号（Table 5 而非 Table 2）；
   - **一键复现打包**：将提取后的公开论文结构化表格 JSON（非大体积源码包）正式入库到相对路径 `data_public/`，清除所有 `C:\Users\33539\...`、`SAC/P48/P69/gateB` 痕迹，在干净临时目录验证单命令 `<5s` 100% 复现全部数字与图。

### Gate P2（4–6h L40S 48GB，二选一补 1 组干净无混淆因果实证）
- **方案 A（推荐，约 4h，稳妥且紧扣反方交锋）— 无混淆 `stage4` + `SureSim PPI` 相界实证**：
  - 跑完并扩展已写好的 `experiments/bench01_rank_inversion_dafc/run_stage4_confounder_free_micropert.py`（24 个 100% 干净训练 3D Franka Panda 策略，零 `obs_noise` 混淆）；
  - 额外加入 **SureSim-style Prediction-Powered Inference (`2510.04354`)** 在小样本真实预算 $n \in \{10, 20, 40\}$ 下的置信区间宽度与 Top-1 覆盖率，实测展示：**当代理相关性 $\rho$ 高于阈值时 PPI 显著提效，但当接触物理跨构念失配导致 $\rho$ 跌破相界时，连 PPI 也退化为纯实机效率——从而证明“认证代理器本身”与“统计去偏”缺一不可**！
- **方案 B（备选，约 6–8h，视觉世界模型方向）— 真实 RGB 世界模型 + 真实 MLLM 评委**：
  - 在 `LIBERO/ManiSkill3` 真实 RGB 上微调**严格同容量、同超参**动作条件视频/潜世界模型（对比单锚点成功轨 vs 多架构含失败轨）+ 开源 `Qwen2.5-VL` 真实评委，同测 FVD/LPIPS、动作置乱比、无地板策略排名与真实 $(\mathrm{TP}, \mathrm{FP})$，彻底取代 8D MLP 与抛硬币。

---

## 四、合体 Position 必引文献（≥ 40 篇）与合规红线

### 4.1 必引核心文献清单（补齐原两篇全部致命漏引）
- **ICML / 顶会 Position 与评测科学**：`2605.17273`（Oh, ICML'26 Position *SOTA Claims*）、`2604.03244`（OpenEval）、`2502.00561`（Wallach, ICML'25 Position）、`2406.16241`（Jordan, ICML'24 Position）、`2306.10512`（Zhuang, ICML'25 Position）、`2407.13696`（BenchBench / BAT）、`2107.07002`（Benchmark Lottery）。
- **统计推断、评委理论与排序不确定性**：Bross (1954)、Rogan & Gladen (1978)、`2410.13341`（Dorner et al., ICLR'25 LLM-as-Judge 极限）、`2607.16259`（Simultaneous Rank CIs）、`2609.32211`（Anytime-valid Rank CS）、`2108.13264`（rliable）。
- **机器人评测与代理校准反方**：`2409.09491`（Kress-Gazit）、`2510.04354`（SureSim PPI, ICRA'26）、`2603.13616`（Beyond Binary Success / SAVI）、`2506.18123`（RoboArena, CoRL'25）、`2503.01238`（$\star$-Gen）、`1912.06321`（Sim2Real Predictivity）。
- **模型预测失配与世界模型评估**：Farahmand et al. (AISTATS 2017 VAML; `1806.01265`)、`2002.04523`（Lambert Objective Mismatch）、`2410.18072`（WorldSimBench）、`2410.05363`（PhyGenBench）、`2504.00983`（WorldScore）、`2505.09694`（EWMBench）、`2508.05635`（Genie Envisioner）、`2406.14540`（IRASim）、`2512.10675`（DeepMind Veo Policy Eval）、`2511.11520`（Tseng Scalable Video WM Eval）、`2602.13977`（WoVR）、`2609.16697`（Plausible→Controllable→Actionable）、`2602.00785`（Yang Position）及原有真实 2025–2026 审计文献。

### 4.2 封版合规硬红线（零容忍）
- [ ] **强制包含 `Impact Statement`**（位于第 8 页末尾之后，不计入正文 8.00 页上限）；
- [ ] **正文严格 $\le 8.00$ 页**，使用 **`icml2027.sty`**（清理 `icml2026` 元数据）；
- [ ] 零内部脚本名（`run_gateB_*`、`bench01`、`P69`）、零原文 `\label` 字串（`tab:wm_lpips` 等）、BibTeX 全部专有名词加花括号修复大小写；
- [ ] 120 DPI 逐页目检全部图表：零误差棒突破数学边界（如 $>1.0$）、零文字/箭头重叠、零表格被 `\resizebox` 压至 `<7pt`、图例与全部数据系列完整对应；
- [ ] 在合并后的目录中落盘符合 `docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md` 规范的 `novelty_audit_log.json`（含 `2605.17273`、`2604.03244`、`2510.04354`、`2410.13341` 等高相关文献全部 `cited: true`）与 `audit_manifest.json`（确认无 `RoboDojo`），通过 `scripts/lint_repo_hygiene.py` 全部门禁 + 独立红队盲审签字。
