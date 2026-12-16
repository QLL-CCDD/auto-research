> **[SAC 审计状态声明]** `NV3-02 (CLIFF-MIX-HL)` 经独立冷水法医初审官（`00773743-61af-49e6-9369-02d3f1c9f587`）裁定 `[VERDICT: MIRAGE_DETECTED]`，已诚实采纳选项 2 直接止损结案（`L0_FALSIFIED` / `VETO4_NO_VANILLA_GAIN`），严禁排入 Tier-2。

# `NV3-02 (CLIFF-MIX-HL)` 独立冷水初审拦截与诚实止损报告（STOP_NOTE）

### 🧊 冷水四问与独立法医初审复核表（来源：`results/nv3_02_cliff_mix_hl_tier1.json`）

| 冷水四问 | 独立法医初审实测核定 |
|---|---|
| **Q1. 满配真基线净增益是多少？** | `button-press-topdown-v3`（`lr=1e-4`, 3 Seeds）：表面 `Ours 22.92%` vs `Fixed-HL 11.98%`（`+10.94 pp`），但实属**代码致残基线 + 统计伪重复海市蜃楼**。独立 Seed 级自由度（`df=2`）配对 $t=1.257$、**双侧 `p = 0.3357`**（95% $t$-CI `[-26.49, +48.36] pp`；Two-way `seed × state` Bootstrap 95% CI `[-2.08, +27.60] pp`），完全不显著。 |
| **Q2. 榜单余量与中期分解？** | `button-press` 基线被 `lr=1e-4` 压在 `11.98% (<20%)`，`upd=52` 时 `Ours 3.65% < Fixed-HL 6.25%`；`faucet-open-v3` 终态 `100%` 饱和护栏下，唯一分辨区 `upd=26` 上 **`Ours 61.98%` 暴跌落后于 `Fixed-HL 89.06%` (`-27.08 pp`)**，且两任务 Critic eRank 均劣于 `Fixed-HL`（`18.86 < 19.95`；`19.59 < 19.70`）。 |
| **Q3. 实锤代码与方法学硬伤？** | ① `run_tier1.py:443-459` 未归一化 MSE/QR-DQN 损失与 Actor 共用 `clip_grad_norm_(0.50)` 致 Actor 梯度饿死 `10^3×`；② `arm2_dysel` 移动 bin 未重投影 logits；③ Step-0 仅用 `Fixed-HL` 锁死 `lr=1e-4`；④ 实跑 On-Policy 多尺度 GAE 混合偏离原立项 Off-Policy Twin-Action 查重且缺等均值标量 `Veto-1` 对照。 |
| **Q4. 独立样本自由度？** | 每任务 `3 seeds × 64` 唯一态，但 64 评估态共享同一训练策略权重，真实独立训练自由度仅 `n_seeds = 3`（后续实验强制扩至 `n_seeds = 5` 并以 Seed 级 / Two-way 聚类推断为准）。 |

---

## 沉淀为 `NV3` 赛道后续不可违背的 4 条工程铁律
1. **Actor 与 Critic 必须独立优化器 + 独立梯度裁剪**，彻底杜绝 Critic 梯度挤占饿死 Actor；
2. **异构基线各自独立调优或同量纲严格归一化**，严禁让基线停在 `<20%` 致残区；
3. **强制以 `n_seeds >= 5` 的独立 Seed 级 $t$-test / Two-way (`seed × state`) Bootstrap 为唯一统计口径**，杜绝跨状态伪重复；
4. **代码算子、数学定理与双路查重 100% 逐行对齐（G2/G14）**，必含等期望/等预算 `Veto-1` 平凡基线。
