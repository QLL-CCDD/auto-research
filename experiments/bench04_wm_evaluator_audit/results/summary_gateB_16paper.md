# BENCH-04 Gate B 全量 16 篇顶会源码法医审计与 `WM-EvalCard` 认证汇总

> **定位**：ICML 2027 Position Paper Track（8 页正文 + 开源 `wm_evalcard` 诊断套件 + 真实 `MuJoCo 3.5.0` 5-Seed 神经世界模型受控因果压力测试）  
> **严格红线合规**：与我方已封版 `BENCH-01`（8 个传统物理仿真器）**0/8 零重合**；**0 使用 `RoboDojo`**；**0 抢占远端 GPU**；**100% 一手官方 arXiv `.tex` 源码程序化解析（0 手算，全部经官方 arXiv API XML 校验）**。  
> **核心可复现产物**：
> - 16 篇程序化审计脚本：`experiments/bench04_wm_evaluator_audit/run_gateB_16paper_audit.py`
> - 16 篇结构化 JSON：`experiments/bench04_wm_evaluator_audit/results/gateB_16paper_audit.json`
> - `WM-EvalCard` 工具包：`experiments/bench04_wm_evaluator_audit/wm_evalcard/`
> - 16 篇 5 门控认证结果：`experiments/bench04_wm_evaluator_audit/results/wm_evalcard_16suites.json`
> - 理论界精确校验：`experiments/bench04_wm_evaluator_audit/results/theory_bounds.json`

---

## 一、跨 16 篇顶会体系全局元统计（2025-02 至 2026-11）

- **14 条独立竞争区 / 跨具身角色 / 自动物理裁判 Kendall $\tau$ 轴**：
  - **中位数 $\tau = +0.0238$**，**均值 $\tau = +0.0037$**（统计学上近乎纯随机噪声）；
  - **`11/14 (78.6%)` 严格低于 `0.30`**；
  - **`7/14 (50.0%)` 小于等于 `0.00`（归零或系统性翻负）**。
- **`WM-EvalCard` 5 门控全量认证成绩单（16 篇 × 5 门 = 80 检查格）**：
  - **认证通过率：`CERTIFIED = 0/16`，`PROVISIONAL = 0/16`，`NOT_CERTIFIED = 16/16`**；
  - **逐格统计**：仅 **`1/80` PASS**（唯一通过：`dWorldEval` 的 `G1 fail/shuf = 0.505x`）、**`26/80` FAIL**、**`53/80 (66.3%)` 甚至未报告（UNREPORTED）**；
  - **凡主动报告者全线崩塌的 4 道门**：`G2 跨架构选型 (0P/10F)`、`G3 角色解耦 (0P/4F)`、`G4 裁判校准与功效 (0P/6F)`、`G5 同状态决策与认证 (0P/3F)`。

---

## 二、五级失效断崖（16 篇全量一手程序化数字）

### L1｜失败分布动力学崩塌、自举微调泄漏与接触坍缩
1. **`WorldEval` (`2505.19017`)**：Task A 去 0% 地板（非零 $n=4$）$\tau = \mathbf{0.0000}$ ($p=1.0$)；跨架构最终模型 `DexVLA Final` FID 完胜 $\pi_0$ (`57.96` vs `74.65`) 但真机成功率反败 **`-80.0 pp`** (`12.5%` vs `92.5%`)，Task B 反败 **`-35.0 pp`**；`appendix.tex` 原文确认用最终策略潜动作微调视频世界模型（自举泄漏）。
2. **`dWorldEval` (`2604.22152`)**：在失败策略轨迹 ($\mathcal{D}_{\text{fail}}$) 上动态误差 $\Delta$LPIPS 暴涨——`WorldEval` `0.423 → 0.701` (**`+65.7%`**)、`WorldGym` `0.347 → 0.650` (**`+87.3%`**)、`Ctrl-World` `0.334 → 0.416` (`+24.6%`)；对照随机打乱动作基线 (`0.697`)，`WorldEval` 失败误差达 **`1.006×`**、`WorldGym` 达 **`0.933×`**（走出专家示范即退化为随机乱配动作水平）。
3. **`WorldGym` (`2506.00613`)**：Bridge 17 任务（$n=10$）去掉断层强者 `OpenVLA` 后，近邻双雄 `RT-1-X` vs `Octo`（34 格）仅 **`τ = 0.3492` (`95% CI [0.0799, 0.5744]`)**，逐任务严格反转 **`4/15 (26.7%)`**，`Lift White Tape` 发生严格 Top-1 反转（真机 `RT-1-X 30% > OpenVLA 10%`，WM 判 `OpenVLA 60% > RT-1-X 10%`），`Flip Pot Upright` 单格误差 **`-50.0 pp`** (`60% → 10%`)。
4. **`Ctrl-World` (`2510.10125`, ICLR'26) & `PolaRiS` (`2512.16881`)**：`Ctrl-World` 全部 7 个真机 DROID 任务仅测单一 $\pi$ 架构家族（0 跨架构检验），平均低估 **`-20.24 pp`**，在接触密集铰接任务 `Close-laptop` 上全线坍缩（真机 `15%/50%/70%` → WM `0%/0%/5%`，最大偏差 **`-65.0 pp`**），`Drawer` 低估 **`-50.0 pp`**；独立第三方 `PolaRiS` 在 6 个未见真机场景复测 `Ctrl-World`（人工判分）仍录得 **`MMRV = 0.22`**。

### L2｜高人工视觉/物理分 → 真机闭环执行断崖 & 具身角色正交定律
5. **`WoW-World-Eval` (`2601.04137`)**：22 项指标去 3 个 `0%` 地板后（5 非零竞争模型），`Overall` 翻负 **`τ = -0.2000`** ($p=0.8167$)、`Physical Law` **`τ = -0.2000`**、`Planning DAG` **`τ = -0.6000`**、`Instr. Underst.` **`τ = 0.0000`**，Top-1 选型遗憾 **`38.27 pp`**（Overall `#1` Hailuo 真机仅 `2.47%` vs `WoW-wan 40.74%`）。
6. **`World-in-World` (`2510.18135`, ICLR'26 Oral)**：6 个动作条件后训练世界模型在 **`AR` vs `A-EQA`** 间排序翻负 **`τ = -0.0667`**，在 **`ImageNav` vs `A-EQA`** 间精确归零 **`τ = 0.0000`**；具身操控上 5 个 Zero-Shot 视频世界模型 **`0/5` 战胜无 WM 裸 VLM 基线 (`44.5%`)，`3/5` 反降**。
7. **`WorldArena 1.0` (`2602.08971`)**：16 项视频/物理指标对具身效用均值相关仅 **`τ = 0.2083`（Data Engine）** 与 **`τ = 0.1417`（Action Planner）**（`4/16` 翻负，`ActionFollow` vs Planner **`τ = -0.2000`**）；同一批模型在 **`Data Engine` vs `Action Planner` 之间 `τ = 0.0667`**。

### L3｜跨平台排序崩塌、锚点复制通胀与 `n=10` 欠效能
8. **`WorldArena 2.0` (`2605.17912`)**：Action Planner 跨平台迁移 `RoboTwin → Real` **`τ = -0.2000`**、`LIBERO → Real` **`τ = 0.0667`**；Engine `LIBERO → Real` **`τ = 0.0772`**；WM-RL 将 2 个非 WM 锚点（SFT / Sim-RL）复制粘贴到两轴把相关从 **`r = 0.7676` 虚增至 `r = 0.9160` (`+0.1484`)**，且 Table 7 采用固定测试集峰值挑检；4 项真机任务（$n=10$，20 对相邻名次）**Wald `19/20 (95.0%)`、Fisher `20/20 (100.0%)` 不可区分**（`MDE = 62.6 pp`）。

### L4｜MLLM 与专用物理自动裁判全线崩塌
9. **`RoboTrustBench` (`2606.01600`, EMNLP'26 Findings)**：Table 10 物理 4 维（STC+IR）逐视频平均 $\tau$：`Qwen3-VL-32B` **`0.0493`**、`GPT-5-mini` **`0.0593`**、`GPT-5.4` **`0.1957`**（人工 `0.4290`）；人类 4 场景全垫底 `#7/7` 的 `HunyuanVideo-1.5` 被 `Qwen3-VL-32B` 在 Counterfactual 抬至 **`#2/7` (+5 名反转)**，`GPT-5-mini` 在 Normal 翻负 **`τ = -0.0976`**；人类 Table 11 `#2..#7` 相邻 95% CI 重叠 **`19/20 (95.0%)`**。
10. **`WorldPhy` (`2611.34130`)**：Table 6 全部 7 个已有物理/视频自动裁判在 50 对人类偏好上：**Seen `0/7` 显著胜过 50% 掷硬币 (`6/7` 严格 `<50%`)，Unseen `0/7` 显著胜过 50% (`3/7` 低至 `34%–44%`)**；跨榜对齐 `WorldPhy` vs `WoW Real IDM` 仅 **`τ = 0.1054`** ($p=0.8005$)，vs `RoboTrust Ctrf` 仅 **`τ = 0.3333`**。
11. **`VideoPhy-2` (`2503.06800`, ICLR'26) & `WorldModelBench` (`2502.20694`)**：未见视频模型物理常识自动裁判 Pearson $r$ 最高既有基线仅 **`0.260`**（`VideoCon 0.008`, `VideoLLaVA 0.050`, `Gemini-2.0-Flash 0.110`）；`VBench` 6 维与物理遵循平均相关仅 **`0.2133`**（`Dynamic Degree = -0.05`）。（并可交叉引用 2026 年底 `FailBench 2609.03611` 13 个 VLM 判官在强接触装配平衡准确率 `<0.60`。）

### L5｜检测 ≠ 同状态选动作 ≠ 实机认证 ≠ 语义 QA
12. **`Detecting Is Not Choosing` (`2611.29553`, CoRL'26 WS)**：池化检测 AUROC `0.778–0.864` → 同状态选动作崩至 **`0.551–0.560`**，Cosmos 视频世界模型反而令安全率下降 **`-1.0 pp`**。
13. **`RankRight` (`2611.01139`, NeurIPS'26 WS)**：即使 DMC 全局 $\tau_b = 0.962/0.800$，实机 2× 省预算假说 H2 双任务被拒（saving `1.000× / 1.333×`）。
14. **`WorldLeague` (`2611.30989`)**：8 个前沿 VLM 共 **347 条终端 QA=100% 回合中 `249/347 (71.76%)` 物理交互零分**（最高 `88.4%`），`Mean QA` vs 物理成功仅 **`τ = 0.3706`**，`27/59 (45.8%)` 任务全 13 系统零进展。

---

## 三、Proposition 2 复合 MDE 精确数值表（双侧 $\alpha=0.05$, 80% 功效）

| 裁判档位 | 实证对应基准 | Youden's $\kappa_J = \mathrm{TP}-\mathrm{FP}$ | 有效样本留存 $\kappa_J^2$ | $n=10$ 复合 MDE | 检出 10 pp 所需 $n$ |
|---|---|---:|---:|---:|---:|
| Human Oracle | `WorldArena 2.0` Real | `1.00` | `100.0%` | **`62.65 pp`** | `393` |
| GPT-4o VLM Judge | `WorldGym` RT-1 (`TP=0.81, FP=0.03`) | `0.78` | `60.8%` | **`80.32 pp`** | `646` |
| Mid-tier VLM Judge | 中等 VLM 裁判 | `0.50` | `25.0%` | `125.29 pp` *(不可检出)* | `1,570` |
| Frontier MLLM Physics | `RoboTrustBench` `GPT-5.4` ($\tau\approx0.20$) | `0.20` | `4.0%` | `>100 pp` *(不可检出)* | `9,812` |
| Open MLLM Physics | `RoboTrustBench` `Qwen3-VL-32B` ($\tau\approx0.05$) | `0.05` | `0.25%` | `>100 pp` *(不可检出)* | `156,978` |
