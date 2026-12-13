# BENCH-04 ICML 2027 Position Paper Submission Audit & Rebuttal Playbook

> **目标会议**：ICML 2027 Position Paper Track（正文硬限 8 页，不限参考文献与附录）  
> **核验日期**：2026-12-13  
> **稿件路径**：`experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.pdf`

---

## 一、硬性合规与红队核验清单

- [x] **0 自我撞车**：与已封版 `BENCH-01`（8 个传统物理引擎仿真器 Sim-Real 审计）覆盖对象 **0/8 严格零重叠**；`BENCH-04` 审计 16 篇 2025.02–2026.11 生成式世界模型策略评估器与 MLLM 自动物理裁判。
- [x] **0 禁用基准污染**：`verify_manuscript_numbers.py` 强制断言 `RoboDojo` 在 `main.tex` 中出现次数 = `0`。
- [x] **100% 一手源码零手算**：全部 16 篇论文的官方 arXiv `.tex` 源码已下载归档并通过 `export.arxiv.org/api/query` XML 核验，所有表格数字与 4 张矢量图 100% 由程序化 JSON 生成，`verify_manuscript_numbers.py` 22/22 关键指标逐字通过。
- [x] **真实多随机种子物理因果验证**：在真实 **MuJoCo 3.5.0** 非对称摩擦刚体接触环境（5 个独立随机种子 × 12 异架构策略 × 3 真实神经世界模型评估器）上端到端复现 L2/L4/L5 崩塌，并诚实披露混合非光滑碰撞样本对固定容量光滑 MLP 安全边界分辨力的权衡。
- [x] **开源可即插即用工具**：`wm_evalcard/` Python 包 + CLI 单元测试 100% 通过，一键输出全部 16 篇 `0/16 CERTIFIED (1P/26F/53U)` 认证报告。
- [x] **3 个 `L5` 封版目录与在研 `w207/w208` 零触碰**：仅新增独立目录 `experiments/bench03_harness_identifiability/`（止损留痕）与 `experiments/bench04_wm_evaluator_audit/`。

---

## 二、预期审稿人 4 大尖锐攻击与 Rebuttal 封死方案

### 攻击 1：“没有重新训练 14B 大视频世界模型，是否只是对别人表格做二次统计？”
- **封死点**：
  1. **赛道定位匹配**：ICML Position Paper Track 明确奖励以系统性跨文献证据重塑社区共识并给出可执行规范的工作；我们首次打通 16 篇跨越 22 个月的官方 `.tex` 源码，发现 14 条独立竞争/跨角色/裁判轴中位 $\tau = +0.024$，避免任何重实现弱基线指控；
  2. **非平凡闭式理论**：Proposition 1 量化非对称支持集偏移的池化相关幻觉（$m=1$ 个地板把 $r$ 从 $-0.790$ 翻成 $+0.930$）；Proposition 2 给出裁判噪底 $\kappa_J$ 与试验数 $n$ 的复合 MDE 闭式界（$\kappa_J^2 n$ 有效样本缩水）；
  3. **真实 MuJoCo 3.5 5-Seed 因果实验**：在真实刚体接触物理中训练真实神经世界模型，直接重现 `WM_AnchorOnly`（$r=0.766 \to$ 去地板 $\tau=+0.028$，Pooled $0.963 \to$ Within-Decision $0.631$）与 `WM_FailureAware` 的减遗憾及边界平滑权衡，证明机理不依赖特定视频架构。

### 攻击 2：“部分基准只有 6–8 个模型，单篇 Kendall $\tau$ 方差大、不够显著。”
- **封死点**：这正是我们的论据而非漏洞！① 单篇极宽的 95% CI 和 $95\%$–$100\%$ 相邻不可区分率证明**原论文自身没有统计功效支撑其 SOTA 排序宣称**；② 跨 16 篇独立实验室的 14 条独立轴呈现压倒性同向坍缩（$11/14 < 0.30$，$7/14 \le 0$），单篇小样本随机噪声不可能系统性指向同一结构性断崖。

### 攻击 3：“你们是否对 `dWorldEval` / `AFFECT` / `WorldPhyReward` 等 2026 新进展过于悲观？”
- **封死点**：Section 6（Alternative Views）专门给予正面肯定与量化定位：`dWorldEval` 是 16 篇中**唯一通过 `WM-EvalCard G1`（`0.505x <= 0.65x`）**的工作，`WorldPhyReward` 将未见生成器对齐提至 `76.0%`。但按 Proposition 2，即便 `76%`（$\kappa_J \approx 0.52$）仍需 $n \approx 1{,}450$ 局才能检出 $10$\,pp 差异，且 G2–G5 尚未认证。我们的立场不是禁用世界模型，而是“**先过 `WM-EvalCard` 再作裁判**”。

### 攻击 4：“在 MuJoCo 实验中，为什么 `WM_FailureAware` 的 AUROC 反而低于 `WM_ExpertAll`？是不是实验失败？”
- **封死点**：恰恰是本文最具深度的诚实物理洞见！朴素把非光滑刚体弹性碰撞轨迹塞进同一固定容量光滑 MLP（L2 回归）会导致碰撞接触边界均值模糊，压低局部安全判别力（`0.965/0.862 → 0.724/0.693`），即使它把跨架构 Top-1 选型遗憾砍了 `61.6%`（`18.5 → 7.1 pp`）。这说明**单靠堆失败数据无法自动兼顾 G2 策略排序与 G5 同状态安全决策**，强力反证必须逐门核查 `WM-EvalCard` 的全部五道门！

---

## 三、SAC 终审 3 项整改闭环实证（2026-12-13 05:08 CST，状态：`L4_MANUSCRIPT_AUDIT` 待复审）

1. **P0-1｜Table 1 L102 `Overfull \hbox` 彻底清零**：将 Table 1 第一列由 `p{2.35cm}` 调优为 `p{2.65cm}`（总宽不变）并将第一列 `\textsc{...}~\citep{...}` 改为允许自然断行；双遍 `pdflatex` 验证 **`0 Overfull \hbox`、`0 Warning`**，全篇 10 页（正文严格收尾于第 8 页，第 9 页首行起为 `References`，第 10 页为 `Appendix A`）。
2. **P0-2｜Table 2（Proposition 2 复合 MDE 表）补齐量纲桥接注记**：在 `Table 2` 标题、表内 `^\dagger` 标记与 Section 3 正文中明示 `RoboTrustBench` 原始发布指标为视频级物理 Kendall $\tau$（`0.196` / `0.049`），此处采用 $\kappa_J \approx \tau_{\text{phys}}$ 作为二值裁判分辨力的一阶量纲代理（且精确 MDE 公式基于条件二值裁判误差假设）。
3. **P1-1｜Section 5（MuJoCo 3.5.0）补齐最小可控机理反例范围声明**：在 Section 5 首段明示 2-DoF 平面推块（8D 无视觉噪声物理状态）为 *minimal controlled causal counterexample*，不替代 7-DoF RGB VLA 基准，用于证明即使彻底剥离视觉渲染与感知误差，仅靠锚点支持偏移与光滑容量碰撞偏置即可因果复现 L1/L2/L4/L5 崩塌。
4. **复验指纹**：`verify_manuscript_numbers.py` 通过 `22/22` 精确数字校验（0 占位符，0 `RoboDojo`）；`main.pdf` SHA-256 = `8ae493fc36898021fdb7b22ff4e4b2e145e7f088efd13668e23409fed33a4a38`（688,137 B）。
