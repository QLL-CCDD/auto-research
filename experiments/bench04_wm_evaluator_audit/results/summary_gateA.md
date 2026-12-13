# BENCH-04 Gate A 0-GPU 法医审计报告：生成式世界模型作为具身策略评估器（World-Model-as-Evaluator）

> **裁决**：**✅ STRONG GO（强通过 Gate A，推荐直冲 ICML 2027 Position Paper Track）**  
> **审计范围**：11 篇 2025-05 至 2026-11 具身世界模型评测与评估器一手 arXiv `.tex` 源码（0 篇 PDF-only，100% 程序化解析，0 手算）  
> **与既有工作零撞车**：与已封版 `BENCH-01`（8 个传统物理仿真器 Sim-Real 审计）**0/8 零重叠**；**0 使用 `RoboDojo`**；**0-GPU 全量可复现**。  
> **数据与脚本溯源**：
> - 审计脚本：`experiments/bench04_wm_evaluator_audit/run_gateA_wm_audit.py`
> - 结构化实算结果：`experiments/bench04_wm_evaluator_audit/results/gateA_wm_audit.json`
> - 官方 arXiv API 元数据校验：`experiments/bench04_wm_evaluator_audit/data/arxiv_api_verified.xml`

---

## 一、核心论点（Core Position）

> **视觉保真与静态物理评分高并不意味着世界模型可作为策略评估器。** 跨越 11 篇 2025–2026 代表性具身世界模型评测体系（`WorldEval`、`PolaRiS`、`WoW-World-Eval`、`WorldArena 1.0/2.0`、`dWorldEval`、`RoboTrustBench`、`WorldPhy`、`Detecting Is Not Choosing`、`RankRight`、`WorldLeague`）的 0-GPU 一手数据法医重算揭示了 **“评估器幻觉（The World-Model Evaluator Illusion）”**——当前“以世界模型评策略、以 MLLM 评世界模型”的评估范式存在 **五级系统性失效断崖（Five-Stage Collapse Cascade）**，使得跨架构策略选型、具身角色迁移与自动物理评审在统计上普遍失效甚至系统性反转。

---

## 二、11 篇一手 `.tex` 源码 Gate A 实测汇总表（100% 源自 `gateA_wm_audit.json`）

| 失效层级 | 论文 / 基准（arXiv ID） | 审计对象与原表来源 | 核心程序化实测指标（0 手算） | 法医机制结论 |
|---|---|---|---|---|
| **L1 失败分布动力学崩塌 & 自举泄漏** | **WorldEval** (`2505.19017`) | `appendix.tex` `tab:ckpt_comparison`（9 ckpt × 3 任务） | Task A 去零地板（$n=4$）$\tau = \mathbf{0.0000}$ ($p=1.0$)；最终模型跨架构 `DexVLA Final` FID 完胜 $\pi_0$ (`57.96` vs `74.65`) 但真机成功率反败 **`-80.0 pp`** (`12.5%` vs `92.5%`)，Task B **`-35.0 pp`**；`self_bootstrap_finetune_leakage_disclosed = True` | 仅靠 0% 地板拉出虚假单调性；用目标最终策略潜动作微调视频模型导致跨架构严重反转 |
| **L1 失败分布动力学崩塌** | **dWorldEval** (`2604.22152`) | `4_experiment.tex` `tab:wm_lpips` + `appendix.tex` `tab:action_shuffle` | 失败轨迹 $\Delta$LPIPS 退化：`WorldEval` `0.423 → 0.701` (**`+65.7%`**)、`WorldGym` `0.347 → 0.650` (**`+87.3%`**)、`Ctrl-World` `0.334 → 0.416` (`+24.6%`)；对照随机打乱动作基线 (`0.697`)，`WorldEval` 失败误差达 **`1.006×`**、`WorldGym` 达 **`0.933×`** | 视频世界模型在专家分布记忆，一进入失败策略分布即退化至**与随机打乱动作同等级的动力学盲区** |
| **L1 闭环幻觉排序违规** | **PolaRiS** (`2512.16881`) | `05_experiments.tex`（6 未见真实 DROID 场景，20 rollouts/策略） | 开源视频世界模型评估器 `Ctrl-World`（即便用人工打分）在未见真实场景仍录得 **`MMRV = 0.22`** | 物体交互阶段生成幻觉导致策略排序违规，即使人工逐帧判分亦无法消除 |
| **L2 视觉/物理分 → 具身执行断崖** | **WoW-World-Eval** (`2601.04137`) | `4_experiments.tex` Tables 1/2/4（8 模型，22 项指标 vs 真机 IDM） | 去 3 个 `0%` 地板后（5 非零竞争模型）：`Overall` **`τ = -0.2000`** ($p=0.8167$)、`Physical Law` **`τ = -0.2000`**、`Planning DAG` **`τ = -0.6000`**、`Instr. Underst.` **`τ = 0.0000`**；Top-1 选型遗憾 **`38.27 pp`**（Overall `#1` Hailuo 真机 `2.47%` vs `WoW-wan 40.74%`） | 高人工视觉偏好 (`r>0.93`) 与真机闭环执行在竞争区完全脱钩甚至反向 |
| **L2 多维视频分 & 角色正交** | **WorldArena 1.0** (`2602.08971`) | `example_paper.tex` Tables 2/3/4/5（6 模型 × 16 指标 vs 具身任务） | 16 项视频/物理指标平均相关：vs Data Engine **`τ = 0.2083`**、vs Action Planner **`τ = 0.1417`**（4/16 指标翻负，`ActionFollow` vs Planner **`τ = -0.2000`**）；且同一批模型在 **Data Engine vs Action Planner 间 `τ = 0.0667`** | 静态/通用指标无法预测具身效用；**不同具身角色之间排名几乎正交**，单一总榜不可行 |
| **L3 跨平台反转 & `n=10` 欠效能** | **WorldArena 2.0** (`2605.17912`) | `main.tex` Tables 2/3/7（6 模型跨平台 + 7 WM-RL） | Action Planner 跨平台迁移：`RoboTwin→Real` **`τ = -0.2000`**、`LIBERO→Real` **`τ = 0.0667`**；Engine `LIBERO→Real` **`τ = 0.0772`**；4 项真机任务（$n=10$，20 对相邻名次）**Wald `19/20 (95.0%)`、Fisher `20/20 (100.0%)` 不可区分**（80% 功效 **`MDE = 62.6 pp`**）；WM-RL Table 7 存在固定评估集**峰值挑检** (`peak_ckpt_cherrypick = True`) | 仿真世界模型代理排不出真机序；真机 $n=10$ 导致整张榜单统计不可区分 |
| **L4 MLLM/物理自动裁判崩塌** | **RoboTrustBench** (`2606.01600`) | `main.tex` Tables 2/7/8/9/10/11（7 模型 × 4 场景 × 3 MLLM 裁判） | Table 10 物理 4 维（STC+IR）平均逐视频 $\tau$：`Qwen3-VL-32B` **`0.0493`**、`GPT-5-mini` **`0.0593`**、`GPT-5.4` **`0.1957`**（人工 `0.4290`）；裁判致榜大反转：人类 4 场景均垫底 `#7/7` 的 `HunyuanVideo-1.5` 被 `Qwen3-VL-32B` 在 Counterfactual 抬至 **`#2/7` (+5 名)**，`GPT-5-mini` 在 Normal 翻负 **`τ = -0.0976`**；人类 Table 11 `#2..#7` 相邻 95% CI 重叠 **`19/20 (95.0%)`** | 闭源/开源前沿 MLLM 无法充当物理裁判，直接颠覆排行榜末位与亚军 |
| **L4 专用物理裁判低于掷硬币 & 跨榜矛盾** | **WorldPhy** (`2611.34130`) | `main.tex` Tables 2/5/6（13 模型 + 7 物理奖励基线 + 跨榜共享族） | Table 6 全部 7 个已有物理/视频自动裁判在 50 对人类偏好上：**Seen `0/7` 显著胜过 50% 掷硬币 (`6/7` 严格 `<50%`)，Unseen `0/7` 显著胜过 50% (`3/7` 低至 `34%–44%`)**；跨榜对齐：`WorldPhy` vs `WoW Real IDM`（5 共享族）仅 **`τ = 0.1054`** ($p=0.8005$)，vs `RoboTrust Ctrf` 仅 **`τ = 0.3333`** | 既有专用物理奖励模型全线不敌掷硬币；不同世界模型榜单间共识极低 |
| **L5 判别→决策→认证三重结构鸿沟** | **DetectNotChoose** (`2611.29553`) + **RankRight** (`2611.01139`) + **WorldLeague** (`2611.30989`) | 三篇一手 `.tex` 主表与附录（`numbers.tex`, `tab:verdicts`, `tab:paired_qa_outcomes`, `tab:shared_task_coverage`） | ① **检测 ≠ 选动作**：池化 AUROC `0.778–0.864` → 同状态选动作崩至 **`0.551–0.560`**，Cosmos 视频世界模型致安全率 **`-1.0 pp`**；② **全局排序 ≠ 审计认证**：即使 DMC $\tau_b = 0.962/0.800$，实机 2× 省预算假说 H2 双任务被拒（saving `1.000× / 1.333×`）；③ **语义 QA ≠ 物理交互**：8 个前沿 VLM 共 **347 条终端 QA=100% 回合中 `249/347 (71.76%)` 物理交互得分为 0**（最高 `88.4%`），`Mean QA` vs 物理成功仅 **`τ = 0.3706`**，`27/59 (45.8%)` 任务全 13 系统零进展 | 从“看得像/答得对/测得出”到“选对策略/认证真机安全”之间存在不可跨越的度量鸿沟 |

---

## 三、Gate A 硬门槛逐条核查

- [x] **跨基准规模门槛（≥ 3 个主流基准）**：实际实锤 **11 篇 / 8 大独立评测模块**（远超 3 个底线）。
- [x] **效应强度与反直觉门槛**：去地板后多基准出现 **$\tau \le 0$ 甚至 `-0.60`**、跨架构 **`-80.0 pp`** 反转、失败轨迹动力学误差 **`1.006×` 乱序动作基线**、真机 `n=10` **`95%–100%` 不可区分**、7/7 物理自动裁判 **`0/7` 胜过掷硬币**、QA 满分回合 **`71.76%` 物理零分**。
- [x] **零重合 & 防红线门槛**：与 `BENCH-01`（传统物理仿真器）0/8 重合；0 使用 `RoboDojo`；0 占用 GPU；100% 一手 `.tex` 程序化复现。
- [x] **32 天 ICML 2027 完稿可行性**：0-GPU 即可补充扩展验证（如加入极轻的 0-GPU 合成策略-世界模型控制理论分析与 MDE/审计成本下界闭式推导，以及开源评测协议最小审计规范 `WM-EvalCard`），30 天内完稿 8 页 Position Paper 把握极高。
