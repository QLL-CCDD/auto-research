# 任务指导书（Main Track 唯一保留主力）：`W2-07` 重构、纠偏与止损验证执行单

> **发布日期**：2026-12-13（双盲外部红队审计终局校准版）  
> **当前状态**：原 `L5_SEALED` 已撤销，降级为 **`L3_REWORK_PRIORITY`**（ICML 2027 全文截稿 `2027-01-22`）。  
> **算力授权**：单张 **`l40s-1`（NVIDIA L40S 48GB）**，预算 **~8.5 小时**（严格先过 Step 1 1.5h 止损门再烧后续 7h！严禁碰 4090/5090）。  
> **前置必读**：`docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`、`docs/RED_TEAM_AUDIT_GATES.md`、`docs/audits/2026-12-13_icml2027_red_team_report_b.md`。

---

## 一、为什么留下 `W2-07`，以及为什么必须彻底改写定位？

### 1.1 必须正视的正面撞车（严禁回避！）
双盲审计核实：**`arXiv:2609.34599`（*The Low-Rank Structure of VLA Reinforcement Learning*, 2026-09, ICLR 2027 在审）** 已经提前在同一个模型 $\pi_{0.5}$ 上发表了：
- RL 微调参数更新高度低秩，并集中在 action expert 的 **Timestep Modules（Time MLP / adaRMS，约占 expert 27.6%）**；
- 归因于推理离散去噪步数的特化；
- 仅保留 Timestep 模块更新即可恢复近乎全量 RL 的性能；
- `shift` 向量变化主导任务成败，且可沿 shift 方向做免训练 steering。

**因此，`W2-07` 严禁再声称“first mechanistic and causal anatomy of VLA-RL”！** 若不正面引用并精准切割 `2609.34599`，ICML 2027 审稿人将直接以 Novelty 拒稿。

### 1.2 `W2-07` 真正尚未被抢先、值得冲刺的三大差异化增量
1. **径向能量海市蜃楼 vs 正交因果核反转（`P92A`，全篇最硬核发现）**：`2609.34599` 只发现了更新集中在 Timestep 模块且 shift 变化大，**并未发现**其中占 92%–97% 能量的预训练基投影 $\mathrm{span}(T_{\text{sft}})$ 单独移植反而让闭环崩盘至 **17.0%**（$p=3.2\times 10^{-15}$），真正起因果作用的是仅占 2.7%–8.0% 能量的正交残差 $\Delta T_\perp$（单独 55–56%，与径向合体超加性跃升至 70–73%）！
2. **显式单卡 `T-Table` 在线 RL 算法（`P92B`）**：把“事后解剖/免训练 steering”推进到**训练期直接冻结 99.98% 骨干、仅训 563K 时间查找表做单卡在线 RL**——前提是必须用**真正公平的 LoRA / `adaRMS-LoRA` / `Span25-RL` 多 seed 实证**证明其真实优势！
3. **去混杂的跨架构对照（$\pi_{0.5}$ adaRMS vs $\pi_0$ 拼接时间编码）**：须老实剥离 37.2× 参数量差与本体输入差异后，诚实呈现参数配额 + 因果可分离性的真实结构差异。

---

## 二、上卡前必修的 4 处代码与审计 Bug（严禁带着旧 Bug 重跑！）

| # | 文件与行号 | 原 Bug 详情 | 强制修复动作 |
|---:|---|---|---|
| 1 | `experiments/w207_rl_anatomy/run_p92b_single_gpu_ttable_rl.py:L445` | `_compute_sde_logprob_grad` 返回 `lp_full[:, :H, :D].mean(dim=(1, 2))`，把 20 维动作联合对数概率缩小 20×，导致 `approx_kl` 衰减 **400×**（叠加 epoch-0 恒 0 平均总计 **~800×**）且压死 `clip_frac=0.0` | **必须改为 `.sum(dim=(1, 2))`**；KL 诊断只统计 `ppo_epoch >= 1` 的真实更新步（或单独记录每 epoch KL），并重校 `target_kl` 硬刹车阈值 |
| 2 | `run_p92b_single_gpu_ttable_rl.py:L209,224-226,681` | `TrainableAttnMLPLoRAAdapter` 设 `attn_rank=2, mlp_rank=1, lora_alpha=16.0` $\Rightarrow$ 缩放 $\alpha/r = 8$（Attn）/ **$16$（MLP）**，却与 `scale=1.0` 的 `T-Table` 强制共用 `lr=2e-4` 零调参，直接把 LoRA 打崩 | ① 强制改标准缩放 **`lora_alpha = rank`（即 `scale = 1.0`）**；② 给 LoRA 独立扫描 3 档学习率 `{2e-5, 5e-5, 2e-4}` 选最优再进主对比；③ 新增同位置 **`TrainableAdaRMSLoRAAdapter`（~590K, `scale=1.0`）** |
| 3 | `experiments/w207_rl_anatomy/manuscript_icml2027/verify_w207_numbers.py:L255` | `split_audit` 缺 `ml45_ood_unseen_tasks` 键导致 `id90` 实际跑在 `n=100`；`23.5 GiB reserved` 在 JSON 中无对应键 | 修复键名断言并显式落盘 `torch.cuda.max_memory_reserved()` 与 `max_memory_allocated()` |
| 4 | `run_p91_pi0_mw_rl_anatomy_pilot.py:L582` | `sde_timemod_only` 混入了 `5b_state_proj`（本体状态）与 `action_time_mlp`（78.7% 能量在 action-half） | 在新分析脚本中将 `time_half`、`action_half`、`state_proj` 三者拆开分别报告能量与因果归因 |

---

## 三、L40S 48GB 精确执行流水线（总计 ~8.5h，带三道硬止损熔断门）

> ⛔ **严格按 Step 0 → Step 1（1.5h）→ Step 2–3（7h）串行推进！Step 0 查重不过或 Step 1 熔断，严禁烧后续卡时。**

### Step 0（0-GPU 前置门禁，动卡前必做！）— 正面界定 `2609.34599` + 新定位双路复查重
1. 先在草稿与实验计划中**正面引用并界定 `arXiv:2609.34599`**，明确彻底撤回“first mechanistic anatomy of VLA-RL”表述，只保留它未做的三大差异化增量（① `span/orth` 因果反转、② 去混杂 $\pi_0/\pi_{0.5}$ 架构对照、③ 显式单卡 `T-Table` 在线 RL）。
2. **对这个收窄后的新定位重跑一次双路去壳查重**（按 `docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md §1`），确认 2026-09~12 无新论文抢先“径向/正交残差反转”或“冻结骨干时间查表在线 RL”，并将完整检索留痕落盘至 `experiments/w207_rl_anatomy/novelty_audit_log.json`（含 `2609.34599` 标为 `overlap_level: "high", cited: true`）。

### Step 1（~1.5h，纯评测无训练）— 排除“100 步超时提速幻觉”硬门禁
- **背景**：旧实验 `p90`/`p92b` 中 **100% 失败局均因 `max_steps=100` 超时终止**，且 `TimeMod/T-Table` 把成功步数平均缩短 4–12.4 步。必须立刻验证增益不是靠“加速跨过 100 步线”蹭出来的。
- **执行内容**：在 MetaWorld-MT50（全 50 任务 × 2 trials = 100 局，严格 CRN FP32）上，将 **`max_steps=200`**（可选抽测 `300`）重评以下 5 个已有权重：
  1. `sft`（Frozen SFT）
  2. `flowsde_full`（8-GPU 全量 RL）
  3. `sde_timemod_only`（纯时间模块移植）
  4. `sde_anti_timemod`（去时间模块）
  5. `p92b_ttable_iter45`（已有单卡 T-Table）
- **🔴 熔断标准（Gate W1）**：
  - 若 `max_steps=200` 下 `sde_timemod_only` 或 `T-Table` 相对 `sft` 的净增益**缩水超过 50% 且跌破 `+7 pp`**（同时 `sft` 自己大幅涨分），立即判定原现象大部分是超时截断幻觉，**停卡止损，不再进入 Step 2**！
  - 若长时域下 `TimeMod` 恢复比例仍 `≥ 70%` 且净增益稳健（`≥ +12 pp`），放行进入 Step 2。

### Step 2（~1.5h）— 公平基线 LR 扫描（彻底堵死稻草人质疑）
- 在修复 `.sum()` KL 与 `lora_alpha = rank`（`scale=1.0`）后，对 **`Attn+MLP LoRA` (~590K)** 与 **`adaRMS-LoRA` (~590K)** 各跑 20–25 iter（`seed=7`）扫 3 档学习率 `{2e-5, 5e-5, 2e-4}`，记录真实 KL、clip fraction、step-20 盲测 MT50 成功率，选出各自**最强且不崩塌的 LR**进入 Step 3。

### Step 3（~5.5h）— 3-Seed 收敛主表（`seed ∈ {7, 19, 42}`）
- 统一采用 **充分收敛预算（`80–100 iters`，视显存与耗时微调，确保 `T-Table` `param_l2` 趋于平稳而非停在半山腰）**，同训练日程、同 CRN 盲测、严格 FP32 跑齐 **4 组对比臂**：
  1. **`T-Table RL` (563K)**：同步记录各迭代的真实梯度均值/标准差 SNR $|\mu_i|/\sigma_i$（直接闭合 Theorem 3.2，不再空口假设）；
  2. **`Attn+MLP LoRA (Best LR, α=r, ~590K)`**：真正公平的同参数标准 PEFT 基线；
  3. **`adaRMS-LoRA (Best LR, α=r, ~590K)`**：同模块权重空间 LoRA，直接裁决“显式时间查表” vs “权重低秩微调”；
  4. **`Span25-RL`（直接启用代码里已有的 `TrainableSpan25Adapter`）**：在在线 RL 闭环中直接验证“只允许沿预训练径向基更新会失败”，把 `P92A` 的离线因果反转闭环贯通到在线训练！
- **加分项（若剩 1–1.5h）**：额外补测 `DSRL` 风格的轻量噪声策略基线（~500K 冻结骨干）或在 `LIBERO-10` 非饱和子集上补 1 组跨环境验证（不再隐藏 `p89` 试点结果）。

### 🔴 终局 Go / No-Go 止损门禁（Gate W2）
- **✅ GO（全力冲刺 ICML 2027 Main Track）**：
  1. 过 Gate W1（`max_steps=200` 增益稳健）；
  2. 3-seed 汇总下 **`T-Table RL` 显著超越 Frozen SFT（`≥ +15 pp`，50-task cluster 95% CI 下界 > 0，目标逼近 `≥ 66%–68%`）**；
  3. **`T-Table RL` 显著超越公平调优后的 `Attn+MLP LoRA`（`≥ +8 pp`, 配对检验 $p < 0.01$）** 且明显优于 `Span25-RL`（验证径向海市蜃楼在在线训练中同样成立）；
  4. 若 `adaRMS-LoRA` 与 `T-Table RL` 打平，如实分析二者同属时间调制子空间但在显存/零反向传播穿透上的工程取舍（绝不隐瞒）。
- **⛔ NO-GO（立即止损，放弃 ICML 2027）**：
  - 一旦修正 $\alpha=r$ 和学习率后 **`Attn+MLP LoRA` 追平或反超 `T-Table RL`**（且差距 `< +3 pp` 或不显著），证明 `P92B` 核心算法卖点不成立；叠加前半篇已被 `2609.34599` 抢先，整体已无 ICML 胜算，**果断停卡撤稿**。

---

## 四、论文诚实重写与合标清零清单（零容忍项）

1. **彻底重构故事线与文献对比（至少 35–40 篇）**：
   - 第 1 节与 Related Work **正面高调引用 `arXiv:2609.34599`**，用一张清晰对比表界定差异：`2609.34599`（发现低秩与 Timestep 集中 + shift steering）vs 本文（发现 91.5% 径向能量反有害的**正交核反转** + **单卡显式 `T-Table` 在线 RL 优于公平 LoRA** + **去混杂跨架构分析**）。
   - 必须补引：**$\pi_{\text{RL}}$ (`2510.25889`)**、**DSRL (`2506.15799`)**、**DiffFit (`2304.06648`)**、ReinFlow (`2505.22094`)、DPPO (`2409.00588`)、FPO (`2507.21053`)、SimpleVLA-RL (`2509.09674`)、SteeringDiffusion (`2605.01653`)、T-LoRA (`2507.05964`)、RL's Razor (`2509.04259`)、Align Your Steps (`2404.14507`)。
2. **修正全部数据与统计口径失实**：
   - `main.tex:L127` 改为如实披露 **12/16 `norm_stats.json` SHA-256 匹配**（注明 ManiSkill 4 对不匹配的原因及影响）；
   - 将 "strict frozen-VLM" 精确限定为 **VLM Attn+MLP 冻结**，并在附录给出全模型更新能量占比（含 `vision_tower` 与 RoboTwin $\pi_0$ 的 `vlm_layernorm` 61.1%）；
   - **重做 Table 1**：补列 `Params`、`TM_dRMS / AM_dRMS`（逐参数更新比）、**同模块对齐的 $r_{90}$**（分别列 `TimeMod r90` 与 `Attn+MLP r90`）以及真实的 `H5/H10` 捕获率（如实解释 AdamW/weight decay 如何破坏线性秩-$K$ 界，并将 Thm 3.1 降格为 Observation/Lemma、Prop 2.1 降为正文计数）；
   - **彻底改名 `ML45-OOD`**：改为 **`RL-Held-Out Tasks (ML45-test, SFT-seen during pre-RL stage)`**，禁止出现 “completely unseen / zero-shot OOD”，同步报告 $N=5$ 任务级检验；
   - 如实披露失败边界（Very-Hard 难度层与全量 RL 的差距、以及附录如实交代 `P89` LIBERO 试点负结果）；
   - 压缩 Abstract 至 ≤220 词，修正 Table 2 `427M` 错标（430.1M vs 314.7M）、Fig. 2(b) 标签轻碰与 Fig. 3(b) 连线歧义，切换 `icml2027.sty`。
3. **封版前强制过闸**：落盘 `experiments/w207_rl_anatomy/novelty_audit_log.json`（Stage N2，含 `2609.34599` `cited: true`）与 `experiments/w207_rl_anatomy/audit_manifest.json`（确认 `kl_reduction_mode == "sum"` 与 `explosive_gain_cleared`）、跑通 `scripts/lint_repo_hygiene.py`（含 `G1–G26`）、在干净目录一键复现图表与全部数字、完成 120 DPI 逐页 PDF 视觉目检、并交由独立红队签字后方可封版。
