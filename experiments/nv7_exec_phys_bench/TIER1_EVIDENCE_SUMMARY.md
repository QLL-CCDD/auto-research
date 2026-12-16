# NV7-01 (`SimFixBench-72`) Tier-1 Evidence Summary & Cold-Water Disclosure

> **Target Venue**: ICML 2027 (Regular Research Paper, strictly NOT a Position Paper) / RSS 2027  
> **Directory**: `experiments/nv7_exec_phys_bench/`  
> **Protocol**: `v2.0-robust-xpath-strict-fp32-greedy` (strict `torch.float32`, `allow_tf32=False`, greedy decoding `do_sample=False`, deterministic FP64 MuJoCo verifier, zero `LLM-as-a-Judge`, same physical NVIDIA L40S 48GB GPU across all models & RLVR arms).  
> **Audit Preflight**: `python -X utf8 scripts/audit_preflight.py --strict experiments/nv7_exec_phys_bench` -> **`0 ERROR`**; `G13` desensitization scan -> **`0` sensitive hits**.

---

## 置顶《冷水四问披露表》

| 冷水四问 | 实测硬核披露（全部直接来自原始 JSON 可机算复核） |
|---|---|
| **Q1. 满配真基线净增益** | ① **基准可执行鸿沟主证（9 模型 × 6 独立家族 × 72 题 = 648 条轨迹）**：`L1_Declarative` 均分 `96.14%` vs `L3_Zero (5-Gate)` 均分 `40.0%`（双向聚类 Bootstrap 95% CI：`Gap = +56.20 pp [39.16, 72.69]`，条件失效率 $P(\text{L3\_Fail}\mid\text{L1\_Pass}) = 59.96\% [43.37\%, 76.04\%]$）；强规则钢人 `Veto1_Universal_Sanitizer = 12.50%`；最强开源模型 `Llama-3.1-8B` 经 3 轮 MuJoCo 引擎反馈 `ReAct-3` 仅达 `66.67%`（相对 `Oracle = 100.0%` 仍有 `+33.33 pp` 真实可解缺口）。<br>② **在线 MuJoCo 5-Gate RLVR 净增益（`Qwen2.5-3B-Instruct` FP32 原生 LoRA `r=16, alpha=16`, 同卡 Holdout 盲测）**：`Binary-5Gate GRPO` 在 `Seen-Clusters (n=40)` 上由 `47.5% → 60.0%`（**`+12.50 pp`**，`W/L = 7/2`），在全 `Holdout-48` 由 `43.75% → 54.17%`（**`+10.42 pp`**），并显著击败 `Gate-Staged Verifier GRPO` 消融（`Seen-40: 50.0%`，净胜 **`+10.00 pp`**）。 |
| **Q2. 榜单余量与分层显著性** | ① **非饱和主证区**：全部 `8` 个主力模型（剔除 `1.5B`）零样本落在 `25.0%–59.7%`（ReAct-3 落在 `26.4%–66.7%`），RLVR 基线落在 `43.8%–47.5%`，严格避开 `≥85%` 饱和榜红线（`G25`）。<br>② **零过拟合分层验证**：`Probe-24 (n=216)` vs 盲测 `Holdout-48 (n=432)` 的静默失败率完全一致（`19.91 pp` vs `19.91 pp`），`L3_Zero` 为 `38.89%` vs `40.51%`。<br>③ **单模型 McNemar + Holm-Bonferroni**：9/9 模型 `L1→L3_Zero` 均达极高显著（`Holm-p ≤ 1.32e-3`）；反观 `ReAct-3 vs Zero-Shot` **0/9 达 Holm 显著**。 |
| **Q3. 失效边界 (Where It Fails)** | ① **跨物理机理簇 LOCO-OOD 零迁移**：`Binary-5Gate GRPO` 在 5 个训练簇未见题上 `+12.50 pp`，但在完整留出的几何拓扑簇 `C1_collision_topology (n=8)` 上为 **`+0.00 pp` (`25.0% → 25.0%`)**，实证印证 `BeamPERL (2603.04124)` 关于跨拓扑机制迁移困难的警示。<br>② **部分门禁奖励作弊退化**：`Gate-Staged GRPO` 因在原题物理已过前 4 关的 `C6` 判据漏洞题上给予 `0.50` 部分分，导致 `C6` 倒退 **`-12.5 pp` (`12.5% → 0.0%`)**。<br>③ **被剔除模型透明披露（G4/Q4）**：`DeepSeek-R1-Distill-Qwen-7B` 因 `<think>` 在 `L1/L2` token 预算内截断退化（`L1=2.8%`）、`InternLM2.5-7B-Chat` 与 `Phi-3.5-mini-instruct` 因自定义旧版 `trust_remote_code` 与 `transformers 4.57.6` `DynamicCache` 冲突，均显式记入 `excluded_disclosed_g4`。 |
| **Q4. 最小切片样本量与统计效力** | ① **基准评测矩阵**：每模型 `n = 72`（远超 `n ≥ 50`），6 故障簇每簇 `9 × 12 = 108` 观测，总计 `648` 条配对轨迹；`L3_Zero` 分半信度 Spearman-Brown **`0.9434 [0.8652, 0.9875]`**；跨模型 `L1 vs L3` 秩相关 `Spearman ρ = 0.105 (p=0.788)`（`N=8` 强模型 `ρ = 0.180, p=0.671`）。<br>② **RLVR 统计效力诚实局限**：当前 `P171` 双臂 RLVR 为单 seed (`n=48`, `W/L = 7/2, p = 0.1797`)，属于 Tier-1 机制验证证据；进入 Tier-2 需补跑 `3 seeds × 2 家族`（如 `Qwen2.5-3B` + `Llama-3.2-3B`）以达 `W+L ≥ 20` 与 `Holm-p < 0.01`。 |

---

## 核心文件与原始数据清单（供独立冷水初审官直接复核）

- **查重日志（`YELLOW`, 25 篇 arXiv ID 经 G36 核验, `openreview_attribution_clean: true`）**：`experiments/nv7_exec_phys_bench/novelty_audit_log.json`
- **基准与验证器源码**：
  - `experiments/nv7_exec_phys_bench/benchmark_tasks.py`（24 题核心机制）
  - `experiments/nv7_exec_phys_bench/benchmark_tasks_72.py`（72 题正式集：`Probe-24 + Holdout-48`）
  - `experiments/nv7_exec_phys_bench/verifier.py`（FP64 五层硬门禁 + 强容错 XPath 解析器）
  - `experiments/nv7_exec_phys_bench/veto1_sanitizer.py`（25 行万能静态清洗钢人）
  - `experiments/nv7_exec_phys_bench/run_stage0a_probe.py`（严格 FP32 多模型评测器）
  - `experiments/nv7_exec_phys_bench/train_rlvr_grpo.py`（原生 FP32 LoRA `alpha==rank`, 联合 `.sum()` KL, `Binary` vs `Gate-Staged` 双臂 LOCO-GRPO）
  - `experiments/nv7_exec_phys_bench/analyze_multifamily_stats.py`（`G27–G30` 统计认证脚本）
- **原始结果 JSON 与清单**：
  - `experiments/nv7_exec_phys_bench/results/cpu_seed24_gate_report.json`（纯 CPU + `G27` 校准 `type1=0.015`）
  - `experiments/nv7_exec_phys_bench/results/simfix72_batch1.json`、`simfix72_batch2.json`、`simfix72_batch3.json`、`simfix72_batch5_2fam.json`（9 模型 × 6 家族全量逐题结果）
  - `experiments/nv7_exec_phys_bench/results/g27_g30_statistical_certification.json`（完整 `G27–G30` 统计认证）
  - `experiments/nv7_exec_phys_bench/results/loco_grpo_duel_c1.json`（`P171` 同卡双臂 LOCO-GRPO 完整逐题结果）
  - `experiments/nv7_exec_phys_bench/results/nv7_tier1_unified_summary.json` & `experiments/nv7_exec_phys_bench/audit_manifest.json`
