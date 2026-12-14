# 去壳防撞车查重机制 × 反“爆炸提升 / 刷爆榜单”硬规范（v4.0 核心操作协议）

> **生效日期**：2026-12-13（双盲外部红队审计复盘升级，配合 `docs/PLAYBOOK.md` v4.0 与 `docs/RED_TEAM_AUDIT_GATES.md` 强制执行）  
> **适用对象**：`QLL-CCDD/auto-research` 下所有调研 Agent、实验执行 Agent、写稿 Agent 及 SAC 审计官。  
> **设立背景**：2026-12-13 独立双盲红队审计暴露了旧管线（v3.6）的三大系统性漏洞——① **4/4 篇 Main Track 全部踩中 2026 Q3–Q4 直接撞车论文**（`VLA-06 ← 2610.30735`、`W2-07 ← 2609.34599`、`CA-01 ← 2610.37196`、`VLA-02 ← 2610.14997/2612.10747`）；② **旧版“追求大反差”导向诱发 AI 制造“12%→92%”式虚假爆炸提升**（靠打残基线、挑题富集、KL 归约 Bug、超时截断拼出局部假象）；③ **在已刷爆榜单（>90%）或低基线弱权重上混池刷显著性，掩盖真实泛化短板**。

---

## 一、三阶段双路去壳防撞车检查机制（Dual-Path Novelty Collision Protocol）

**核心原则：未完成留痕防撞车校验，严禁新建实验目录、严禁申请 L40S 上卡、严禁封版！**

### 1.1 为什么旧版查重会漏撞？（复盘教训）
1. **单路检索盲区大**：本次双盲审计中，两路独立 Agent 用同一工具各自查重，A 漏掉了 `arXiv:2610.30735`（直接封喉 `VLA-06`），B 漏掉了 `arXiv:2609.34599`（直接抢先 `W2-07`）与 `2610.37196`（直接抢先 `CA-01`）——**单 Agent 查重召回率天然不足，必须双路并集！**
2. **只查立项不查截稿窗口**：立项时没撞，不代表 2 个月后的 arXiv / ICLR OpenReview 没撞。
3. **只查领域热词或只查纯理论词**：既需要剥离具身外壳查纯 ML 算子（防 A+B 迁移），也需要反过来查**“同模型名 + 同模块名”**（如 `pi0.5 + adaRMS`、`SmolVLA + 1-step Euler`）精准狙击同期具身撞车文。
4. **遗漏 OpenReview 在审稿与公开审稿意见**：`2609.34599`、`Reviewer 3bcr` 均在 OpenReview 公开可见，忽略在审池会导致直接撞车或学术伦理事故。

### 1.2 三阶段强制查重卡口（Stage N0 / N1 / N2）

| 关卡 | 触发时机 | 执行方式 | 硬拦截门槛 |
|---|---|---|---|
| **Stage N0（立项前 0-GPU）** | 新建 `experiments/<id>` 或 `ideas/<id>` 之前 | **2 路独立检索员（无共享上下文）** 按下方 4 类查询矩阵并行检索后取并集，产出 `novelty_audit_log.json` | 命中 **RED** 直接 0-GPU 止损；未落盘 `novelty_audit_log.json` 禁止入台账/上卡 |
| **Stage N1（Gate-A 过关、烧卡 2–10h 前）** | 进入 Tier-2 完整实验前 | 增量检索近 60 天新预印本，更新 Top-5 竞品差异对比矩阵（精确到 arXiv ID、模型数、基准数、核心增量） | 无法一句话证伪竞品覆盖范围 → 暂停上卡，先重定位或止损 |
| **Stage N2（封版前 & 截稿前 14 天）** | 拟定投稿终稿前 | 由**看不到任何自评文档**的独立红队 Agent 重扫近 6 个月 arXiv + OpenReview | 发现未引用强撞车文 → 撤销封版资格，强制补对比或撤稿 |

### 1.3 四类强制查询矩阵（每路检索员每类至少 2–3 条，合计 ≥ 10 条检索留痕）
1. **Q1 · 剥壳纯 ML 算子检索**：完全去掉 `VLA / robot / manipulation / embodied`，只用纯数学/统计/生成模型算子（例：`"flow matching" "one-step" "posterior mean" OR "divergence uncertainty"`、`"AdaLN" OR "adaRMS" "low-rank" "RL"`、`"Best-of-N" "common random numbers" OR "continuation noise"`）。
2. **Q2 · 同模型 + 同模块精准狙击检索**：直接拼目标基座名与架构模块名（例：`"pi0.5" OR "pi0" "RL" "timestep" OR "adaRMS"`、`"SmolVLA" OR "pi0.5" "one-step" OR "Euler"`、`"action chunking" "asynchronous" "VJP" OR "barrier"`）。
3. **Q3 · 头条结论同义改写检索**：把本文拟定的核心卖点改写成 2–3 种通用学术标题直查近 12 个月 arXiv / 顶会（例：`"when one step is enough" flow matching`、`"low-rank structure" VLA reinforcement learning`、`"selectable headroom" Best-of-N`）。
4. **Q4 · OpenReview 在审池 & 审稿意见核查**：定向检索 `site:openreview.net`（ICLR / ICML / NeurIPS / CoRL 在审稿），严查是否存在同题在审稿；**红线：严禁将他人公开审稿意见的批评直接抹去出处包装成我方原创主贡献（`CA-01 / Reviewer 3bcr` 教训）！**

### 1.4 碰撞裁决三级红绿灯
- **🔴 RED（零卡一票止损 `L0_STOPPED`）**：存在近 12 个月公开论文给出相同核心结论/算子，且实验规模（模型数、基准数、真机）≥ 我方（典型案例：`VLA-06 ← 2610.30735`、`CA-01 ← 2610.37196`、`W2-11 ← 2605.20296`）。
- **🟡 YELLOW（暂停烧卡，先写增量边界证明）**：前半篇现象/基础机制已被抢先，但存在清晰可证伪的差异化机理或算法增量（典型案例：`W2-07 ← 2609.34599`）。必须明确放弃“首创”表述，将新定位、对照实验与止损线写入文档并经独立审稿人签字后方可进入 Tier-2。
- **🟢 GREEN（放行）**：双路并集检索完备、Top-5 最接近论文均有明确方法/理论/实证切割边界。

### 1.5 强制落盘文件：`novelty_audit_log.json` 机器可读标准 Schema
每个进入 `L1+` 推进或拟重开的实验/课题目录（`<experiment_or_idea_dir>/novelty_audit_log.json`，例如 `experiments/w207_rl_anatomy/novelty_audit_log.json`）必须保存如下精确字段名（与 `scripts/lint_repo_hygiene.py` & `scripts/audit_preflight.py` 严格绑定）：

```json
{
  "idea_id": "W2-07",
  "stage": "pre_deadline",
  "date": "2026-12-13",
  "searchers": [
    {
      "name": "independent_retriever_a",
      "queries": [
        {"category": "Q1_de_embodied", "query": "\"AdaLN\" OR \"adaRMS\" \"low-rank\" reinforcement learning"},
        {"category": "Q2_model_module", "query": "\"pi0.5\" RL \"timestep\" OR \"adaRMS\" low-rank"},
        {"category": "Q3_headline_paraphrase", "query": "\"low-rank structure\" VLA reinforcement learning"},
        {"category": "Q4_openreview", "query": "site:openreview.net \"pi0.5\" reinforcement learning low-rank"}
      ]
    },
    {
      "name": "independent_retriever_b",
      "queries": [
        {"category": "Q1_de_embodied", "query": "parameter-efficient fine-tuning DiT modulation scale shift RL"},
        {"category": "Q2_model_module", "query": "\"pi_RL\" OR \"Flow-SDE\" \"pi0.5\" MetaWorld"},
        {"category": "Q3_headline_paraphrase", "query": "orthogonal residual timestep modulation flow matching RL"},
        {"category": "Q4_openreview", "query": "site:openreview.net flow-matching VLA RL timestep"}
      ]
    }
  ],
  "hits": [
    {
      "arxiv_id": "2609.34599",
      "title": "The Low-Rank Structure of VLA Reinforcement Learning",
      "date": "2026-09",
      "overlap_level": "high",
      "cited": true,
      "delta_boundary": "Reframed explicitly around orthogonal residual reversal (Delta T_perp) + explicit single-GPU T-Table RL vs tuned LoRA."
    }
  ],
  "openreview_attribution_clean": true,
  "verdict": "YELLOW"
}
```

**自动化 Lint 强拦截条件（与 `scripts/lint_repo_hygiene.py` v4 & `scripts/audit_preflight.py` 对齐）**：
- `stage` 取值须为 `{"ideation", "gateA", "freeze", "pre_deadline"}`；
- **过渡宽限期（`NOVELTY_GRACE_UNTIL = 2026-12-16`）**：为不卡死存量在研条目补录，`2026-12-16`（含）前常规 `lint_repo_hygiene.py` 对**缺失** `novelty_audit_log.json` / `audit_manifest.json` 报 `WARN`；但**凡已存在但不合规的文件立即 `LINT_FAIL`**，且执行 `audit_preflight.py`、`lint_repo_hygiene.py --strict` 或过了 `2026-12-16` 后缺失文件一律硬拦截 `LINT_FAIL`；
- `freeze` / `pre_deadline` 阶段 `date` 距今 **超过 14 天**；
- `len(searchers) < 2`，或所有 searcher 的 `queries` 总数 `< 10`；
- `hits` 中存在任意 `overlap_level == "high"` 且 `cited == false`；
- `openreview_attribution_clean != true` 或 `verdict == "RED"`。

---

## 二、反“12% → 92% 爆炸式提升”红灯熔断规范（Anti-Explosive-Gain Protocol）

**核心原则：彻底废除旧版 `PLAYBOOK §1` 中“现象差 ≥15–20% 才算强”诱发造假/挑题的错误导向！在真实 3D 具身与大模型微调中，合理、诚实、跨多任务稳定的改进往往是 `+5 ~ +15 pp`；凡出现“12% → 92%”式爆炸跃升，超过 80% 概率是代码 Bug、稻草人基线或局部挑题幻觉！**

### 2.1 自动触发红灯警报的 4 条定量阈值
只要实验日志或对比表中出现以下任意一条，**严禁乐观宣称突破、严禁立刻扩表或写稿**，必须自动挂载 **`EXPLOSIVE_GAIN_HOLD`（爆炸提升暂挂核查）**：
1. **单改暴涨**：单一个简单模块/采样技巧/轻量微调带来 **`ΔSR ≥ +20 pp`** 或 **相对翻倍（`SR_ours / SR_base ≥ 2.0×`）**；
2. **强基线异常崩盘**：任何公认合理基线（如全参/LoRA RL、官方 PI-RTC、ACT TE、原版 SFT）出现 **`SR < 20%`** 或 **训练后显著低于 step-0 SFT 起点（掉点 > 5 pp）**；
3. **极端二极反转**：跨组/跨轴相关性或成功率出现从 `0%` 直跳 `90%+` 或相关系数从 `0.0` 直跳 `0.95+` 的悬崖反差；
4. **单子集暴涨但全集平淡**：某挑出子集（如 5 任务 OOD、16 任务子集、单个弱模型）暴涨 >20 pp，但全量基准或另一强架构增益 < +3 pp 或不显著。

### 2.2 解除警报必须逐项打勾的 7 步法医排雷清单
出现爆炸提升后，执行 Agent **必须把以下 7 项排查代码与原始输出写入实验日志**，缺一不得解除 `HOLD`：

| # | 排查项 | 怎么查（精确动作） | 历史血案反例 |
|---:|---|---|---|
| **1** | **基线是否被打残（超参/缩放/组件对称性）** | 检查 LoRA 缩放 $\alpha/r$ 是否膨胀（必须测试 $\alpha=r$）；强基线必扫至少 **3 档 LR**（如 `{0.1×, 0.3×, 1×}`）；检查是否截断了原论文关键机制（软掩码宽度、前向对比项）；检查执行视野 $H$、延迟分位数、距离权重是否与我方完全对称 | `W2-07` LoRA $\alpha/r=16$ 共用 `lr=2e-4` 崩到 29%；`VLA-02` PI-RTC 软窗被截成 1 步 + Vanilla 锁死 `H=10` |
| **2** | **Loss / KL / 裁剪归约维度 Bug** | 逐行核对 PPO / GRPO / SDE 的 `logprob` 和 `approx_kl`：联合动作分布的对数概率**必须沿动作维与块时间维 `.sum()`**，严禁 `.mean()`（否则将 KL 缩小 $D^2$ 倍并压死 PPO clip！） | `W2-07` `run_p92b:L445` `.mean(dim=(1,2))` 造成 ~800× KL 衰减与 `clip_frac=0.0` 假象 |
| **3** | **选样污染与任务泄漏核查** | 检查子集选择脚本中 `sorted(key=...)` 是否引用了先验评测结果（`flips / mixed_sft / error`）；检查“OOD / unseen”任务列表是否已包含在基座 SFT/预训练数据集中 | `CA-01` 按 `-flips` 挑出 6.4× 富集面板却称非挑题；`W2-07` `ML45-OOD` 全部 5 题已在 MT50 SFT 见过 |
| **4** | **推理精度/步数上限/超时混杂核查** | 检查失败局中因 `max_steps` 超时终止的比例；若失败超时率 `> 70%`，必须补测 `2× max_steps` 验证增益不是“单纯提速跨过超时线”；涉及真实延迟悬崖时，必须同步测标准优化栈（BF16 + SDPA/`torch.compile`），禁止仅凭 eager FP32 造假悬崖 | `W2-07` 100% 失败撞 `max_steps=100`；`VLA-02` eager FP32 硬造 581ms 悬崖且 280 步谎写 220 |
| **5** | **样本独立性与伪重复核查** | 打印每个 seed 的 `len(set(init_state_idx))` 与总官方初始态占比；跑确定性策略跨 2 个 seed，断言逐局结果 100% 一致（防环境随机性泄漏）；多任务汇总强制用 **Task-Clustered Bootstrap 95% CI** | `VLA-06` `inits[ep % 3]` 3-seed 仅测同 3/50 状态，确定性 `K1_zero` 跨 seed 翻 21 局 |
| **6** | **同 JSON 隐藏反例与全集对账** | 打印结果 JSON 里**全部**实验臂、**全部**子轴、**全部**套件的完整结果（含中位数、最差与最优），严禁隐藏跑赢自己的基线或对自己不利的子套件 | `BENCH-01` 藏 `sim_vis_only_0p`（$\tau=+0.82$）；`BENCH-04` 从 44 轴藏 30 条高分轴；`VLA-02` 藏反杀的 `ACT TE` |
| **7** | **双侧小样本噪声衰减与正对照校准核查（对齐 `G37`）** | 当真值试次 $n \le 25$ 或代理采样 $N_u$ 有限时，必须跑**同时计入真实端 $n$ 与代理端实际 $N_u$ 的双侧有限样本零分布**，且必须先在同分布切半孪生完美代理正对照上验证误拒率 $\le$ 名义水平 $\alpha$（容差带内），既禁止把抽样噪声造成的 $\tau$ 坍缩宣称为代理崩塌，也禁止用单侧 $N_u=\infty$ 零包络误杀有限 rollout 代理 | `BENCH-01` FM2 vs FM5 自相矛盾；`BENCH-04` 单侧 $N_u=\infty$ 致孪生代理误判 15%–83.3%（PR #5） |

---

## 三、反“刷爆榜单幻觉”与诚实对比基准规范（Anti-Saturated-Benchmark Protocol）

**核心原则：成功率高（如 95%–98%）本身什么都说明不了！评价任何实验结论，必须同时看「基座绝对水平」、「榜单剩余上升空间（Headroom）」与「同期强基线真实表现」。**

### 3.1 榜单饱和度三级分类（立项与写表强制标注）
1. **🔴 饱和榜单（Saturated，`SR_base ≥ 85%`）**：典型如 $\pi_{0.5}$ 在标准 LIBERO Spatial / Object / Goal（`94%–98%`）。
   - **硬禁令**：严禁把饱和榜单上的 `+1~3 pp` 或排第一包装成主要性能突破；严禁靠“把饱和强模型（$n=120$）与低基线弱模型（$n=160$）混池”制造表面显著的 pooled $p$ 值！
   - **唯一合法用途**：仅可作为**效率/提速/轻量化方法的非劣效护栏（Non-Inferiority Check）**——要求 95% cluster CI 下界 $> -2.0\text{ pp}$，且必须另配未饱和挑战基准证明核心能力。
2. **🟡 弱基线陷阱（Underperforming Checkpoint，`SR_base` 明显低于社区公认复现水平 `> 10 pp`）**：典型如 `SmolVLA-v1` 在 LIBERO 仅 `66.7%`（社区成熟复现 `~85%`）。
   - **硬禁令**：严禁仅凭单个低基线弱权重上的 +10 pp 涨点宣称“普适规律”！必须在至少 1 个**高水准但未饱和**的模型/基准组合上独立复现同等方向收益。
3. **🟢 黄金有效分辨区（Discriminative Zone，`25% ≤ SR_base ≤ 75%`）**：优先作为 ICML 2027 主实验战场：
   - **推荐公开 3D 主战场**：`LIBERO-10`（全 50 互异初始态）、`LIBERO-Pro / LIBERO-Plus / LIBERO-CF` 强扰动、`MetaWorld-MT50`（按 4 难度层分层且严禁把 SFT-seen 标为 OOD）、`ManiSkill3`、`CALVIN LH-MTLC`、`RoboTwin`、`RoboMimic Square / ToolHang`；
   - **⛔ 持续禁用**：`RoboDojo`（无论实验还是 Position 审计主支柱均全面禁用）。

### 3.2 诚实局部结论汇报铁律（Anti-Overgeneralization）
1. **单模型显著不等于跨架构成立**：凡汇总 `pooled p < 0.05`，正表必须并排展示每个模型、每个套件各自的 `n`、`W/L`、精确 $p$ 值与 Task-Clustered 95% CI；若强模型单测不显著，摘要与标题**必须明确限定适用范围**。
2. **必须主动暴露失效边界**：每份实验总结必须单列 **`Where It Fails / Does Not Improve`**（具体写明在哪些子套件、哪些难度层、哪些对比指标上未胜出或落后全量基线，如 `W2-07` 单卡 T-Table 在 Very-Hard 落后全量 RL 50 pp），严禁只报总均值掩盖局部短板。
3. **禁止跨硬件/跨精度/跨版本混比**：主表与消融中的所有对比数字必须来自**同一 GPU 型号、同一数值精度、同一 `max_steps`、同一软件栈与同一初始化种子集**。

---

## 四、机器可读告警清单：`audit_manifest.json` 标准 Schema（对接 `lint_repo_hygiene.py`）

为让“反爆炸提升”与“反刷爆榜单”从口号变为硬拦截，每篇进入 `L2+` / `L3+` / `L5` 的实验或投稿目录（`<experiment_or_idea_dir>/audit_manifest.json`）须落盘如下清单，由 `scripts/lint_repo_hygiene.py` / `scripts/audit_preflight.py` 自动扫描：

```json
{
  "idea_id": "W2-07",
  "manuscript_tex": "experiments/w207_rl_anatomy/manuscript_icml2027/main.tex",
  "headlines": [
    {
      "name": "T-Table RL vs Frozen SFT (MT50, max_steps=200, 3-seed)",
      "benchmark": "MetaWorld-MT50",
      "backbone": "pi0.5-3.6B",
      "baseline_sr": 42.0,
      "method_sr": 61.0,
      "n": 300,
      "unique_init_states": 100,
      "json_path": "experiments/w207_rl_anatomy/results/p92b_single_gpu_ttable_rl.json",
      "json_keys": {
        "baseline": "eval.sft.pooled_sr_pct",
        "method": "eval.ttable_final.pooled_sr_pct"
      },
      "explosive_gain_cleared": true,
      "explosive_gain_checklist_note": "Delta=+19.0pp (<20pp), ratio=1.45x (<2.0x), tuned LoRA alpha=r verified, max_steps=200 verified.",
      "saturated_guard_cleared": true,
      "unsaturated_companion_benchmark": "MetaWorld-MT50 (baseline 42.0% in discriminative 25-75% zone)"
    }
  ],
  "kl_reduction_mode": "sum",
  "deterministic_seed_invariance_verified": true,
  "pdf_visual_120dpi_checked": true
}
```

**自动化告警与拦截规则（缺失文件同适用 `2026-12-16` 过渡宽限；存在不合规、`--strict` 或 `audit_preflight.py` 一律立即 `FAIL`）**：
- `audit_preflight.py` 会按 `json_keys` 从原始 `json_path` 实际重算 `baseline_sr` 与 `method_sr`（不轻信手填数字），布尔标记仅作声明并需附非空核查说明；
- 若任意 `headline` 满足 `method_sr - baseline_sr >= 20.0` 或 `(baseline_sr > 0 and method_sr / baseline_sr >= 2.0)` 或 `baseline_sr < 20.0`：必须满足 `explosive_gain_cleared == true` 且 `explosive_gain_checklist_note` 非空，否则触发 **`EXPLOSIVE_GAIN_HOLD`** 拦截；
- 若任意 `headline` 满足 `baseline_sr >= 85.0`：判定为饱和榜单，必须满足 `saturated_guard_cleared == true` 且 `unsaturated_companion_benchmark` 指向 `25%–75%` 有效分辨区的真实伴随基准，否则拦截；
- 若 `benchmark` 含 `RoboDojo` 或 `kl_reduction_mode == "mean"` 或 `deterministic_seed_invariance_verified == false`：直接 `LINT_FAIL`；
- 封版阶段若 `pdf_visual_120dpi_checked != true`：直接禁止封版。

---

## 五、执行清单（每次上卡与写稿前 60 秒自检）

- [ ] `novelty_audit_log.json` 已落盘（`searchers >= 2`、`queries >= 10`、覆盖 arXiv 2024–2026 + OpenReview、无未引用 `high` 撞车、无 `RED`）？
- [ ] `audit_manifest.json` 已落盘且无未解除的 `EXPLOSIVE_GAIN_HOLD`（`ΔSR ≥ +20 pp` / 翻倍 / 基线 `< 20%` 或低于 SFT 必须跑完 7 步法医排雷）？
- [ ] 主实验基准处于 `25%–75%` 有效分辨区，而非依赖 `≥85%` 刷爆榜单或单一弱基线权重混池？
- [ ] PPO/GRPO/SDE `logprob` 为 `.sum()`（`kl_reduction_mode == "sum"`）？LoRA 已测 `alpha=rank` + 3 档 LR？
- [ ] `unique_init_states` 覆盖充分且确定性策略跨 seed 逐局一致？
- [ ] 原始 JSON 中所有条件/子轴/基线已完整披露，无隐藏反例，且 120 DPI PDF 视觉目检通过？
