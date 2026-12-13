# 外部独立法医审计（两路合并版）：VLA 与 🌀 噪声/流场 35 项课题（2026-12-13）

> **审计对象**：`QLL-CCDD/auto-research` `main` @ `f919b0b`（2026-12-13 拉取）
> **审计口径**：零预设，只认 `.py` 实际运行源码与原始 `results/*.json`；`SUMMARY.md`/手稿视为辩方陈述，`STOP_NOTE.md`/`docs/audits/*` 视为控方指控，都只当线索。全程 0-GPU 只读，未改动 `ideas/*`、`experiments/*` 与 `master_idea_ledger.json`。
> **两路独立执行，再合并**：
> - **审计 1（主笔）**：主审带 12 路互不共享上下文的只读分区审计员（梯队 A 1 路、梯队 B 每项 1 路、梯队 C/D 5 路）。每题依次做：逐行读源码 → 单进程复算原始 JSON → 核查 ≤10 行平凡基线 → 剥壳四类联网查重（Q1 去壳算子 / Q2 同模型同模块 / Q3 头条改写 / Q4 OpenReview）→ 四档终裁。主审对梯队 A 的核心数字做了二次复算，并逐一抽检关键 Bug 行号。
> - **审计 2**：另一会话独立完成同一任务，与审计 1 不共享过程。两路成稿后逐条对照，分歧通过书面往来达成一致（见 §〇·二）。审计 2 独有的发现，以「审计 2 补充」的形式并入各题解剖单，审计 1 抽检了其中的关键行号。
> - 两路引用的全部 arXiv 编号取并集，用官方 API 统一核验（附录 A）。
> **未执行项**：本机（调度机）没有运行 `scripts/audit_preflight.py`，改由人工逐行核查它的规则（`.mean()` logprob、`inits[ep % len]`、`sorted(key=结果)`、α/r、manifest 复算）。审计 2 在其工作区运行过 `lint_repo_hygiene.py`，结果为 `LINT_PASS`。
> **四档**：🟢 `KEEP_MAIN` / 🟡 `SALVAGE_TO_ROBOTICS` / 🔧 `MISKILLED_BY_BUG` / 🔴 `CONFIRMED_DEAD`。

---

## 〇、《冷水四问总评表》

| # | 冷水问 | 结论（两路一致） |
|---|---|---|
| 1 | **35 项里真实还能活几项？** | **有实证支撑的 `KEEP_MAIN`：0 项。**<br>• 有条件 `KEEP_MAIN` 1 项：`W2-14 ATGD`。查重边界干净，但仓内 **0 行代码、0 个 JSON**；台账声称的 `experiments/w214_atgd_flow/` 在 `main` 中不存在，而且 lint 因为 `is_dir()` 过滤没有报出来。<br>• `SALVAGE_TO_ROBOTICS` 1 项：`W2-07`。ICML Main 边界被三篇 2026 Q3–Q4 论文合围，附「升回 `KEEP_MAIN` 的硬条件」。<br>• `MISKILLED_BY_BUG` 0 项；`CONFIRMED_DEAD` 33 项。<br>**名义存活率 2/35 = 5.7%；有数据支撑的存活率 1/35 = 2.9%，而且是降级存活。** |
| 2 | **共性致命病灶 Top-5？** | ① **被抢先发表**（30/35）：2026 Q2–Q4 的 arXiv/OpenReview 已发表同样的算子或结论，且规模不小于我方。<br>② **没打赢 ≤10 行的平凡基线**（28/35）：`indep_k`、3 行 Live-EMA、`h=3`、在线去均值 + Hadamard、5–10 行全空间残差 `ResiP`、固定 2 步连续流、被删掉的 ACT TE，都能打平或反超。<br>③ **物理/机制前提不成立**（13/35）：所假定的坍缩/盲区/捷径在强基座上并不存在，例如 π0.5 对本体扰动原生免疫、1-NFE 不崩、位置记忆在第三视角而非盲眼分支。<br>④ **论文与代码不一致**（12/35）：常数、公式分支、步数上限、分位数与实际 runner 对不上。<br>⑤ **基线被打残 / 人为制造悬崖**（11/35）：α/r 膨胀、LR 不扫、软窗截断、只给自家方法离线数据与预热、KL `.mean()` 压死 PPO clip、eager FP32 造出延迟悬崖。 |
| 3 | **有没有被低级 Bug 冤杀的真金子？** | **没有可判 `MISKILLED_BY_BUG` 的题。** 两路共查出 6 处「Bug 污染了死刑证据」，但每题都另有无 Bug 的致死证据，因此不翻案：<br>• `W2-12 P105`：`run_p105_w212_ao_flow_pilot.py:L759,L1064` 用了 `.mean(dim=(1,2))`。**由此 `FALS-31` 的「单卡全参 Flow-RL 必崩」降为未证实。**<br>• `VAL-02` Stage 3b SAC：`L135-145` 用标量门控替代了 `eigh` 投影；`L139,L190,L264` 相对坐标没更新、门控未设种子。<br>• `VAL-01`：`run_stage3:L366` 删掉了 RACE 的累积项；`run_stage4:L542` 在 `t_c=1` 处奇异；汇总表隐藏了 `mlp_iso_jac`。<br>• `CA-03:L108`：尾部复制末步噪声，导致相关系数 0.9025，与其自身定理 1 矛盾。<br>• `BD-02:L455/L195`：离线库没加外参偏移，共形门控反向锁死。<br>• `W2-09`：源码已从 git 历史中删除，无法复核。 |
| 4 | **有没有意外的可打捞发现？** | ① **审计 2 漏掉、审计 1 查出的撞车文** `arXiv:2611.26627`（*RL Post-Training in Diffusion Transformers Is Activation Steering*，2026-11-19）：冻结 DiT，只加输入无关的块输出转向向量，在线 RL 就超过了权重 LoRA。仓库里的 `novelty_audit_log.json` 也没有收录它。这篇论文是 `W2-07` 由 KEEP 改判 SALVAGE 的决定性证据。<br>② `W2-07` 新加固的 Step 2（两路独立发现）：`Span25` 存在 **150.8× 的有效步长饥饿**；`.sh` 有三处失配（100 步 / 15 iter / 2 档 LR）；epoch-0 时 clip 不生效。<br>③ `W2-07` 唯一没被抢先的资产：**`P92A` 径向能量幻象（91.5%）vs 正交核 \(\Delta T_\perp\)（2.7–8.0%）的反转**，17% vs 55–56%，\(p\le1.4\times10^{-8}\)。另外，adaRMS 单通道 shift 只有 27%，三通道合起来 73%，这是对 2611.26627 的部分切割证据。<br>④ 治理层：lint `L316` 存在盲区；两路都独立发现台账把 T2I 论文 `2610.04980` 误归为机器人近邻；报告中出现的全部 187 个 arXiv 编号（两路引用并集 167 个，加正文另见 20 个）经官方 API 核实全部存在，审计 2 把 `2605.28803` 记成「Ω-QVLA」，API 标题实为 *HoloQ-VLA*，已纠正。 |

---

## 〇·二、两路对照与合并裁决

| 项目 | 审计 1 | 审计 2（初稿） | 合并裁决 | 依据 |
|---|---|---|---|---|
| 33 项 `CONFIRMED_DEAD` | 🔴 | 🔴 | 🔴 | 两路独立一致 |
| `W2-14` | 🟢 有条件 | 🟢 有条件 | 🟢 有条件 | 一致；Tier-1 必须与 `lr_enc=0.1x/0.3x`、`Frozen/KI`、`1-w(t)`、仅作用于编码器的 Min-SNR 同场对比 |
| **`W2-07`** | 🟡 `SALVAGE` | 🟢 `KEEP_MAIN` | **🟡 `SALVAGE`，附升回 KEEP 的硬条件** | 审计 2 初稿未覆盖 `2611.26627`；经审计 2 用 API 独立核验后改判同意。审计 2 初稿的第 2 根柱子（有限网格代数坍缩 + \(J\equiv I\) 消除步长漂移）同时被 2609.34599（离散步特化）与 2611.26627（观测无关加性转向 + 在线 RL 胜 LoRA）覆盖，而且 \(J\equiv I\) 消除漂移目前只有代数论证、没有实测 |
| **`W2-12` P105 的 `.mean()`** | 是 G20 Bug，`FALS-31` 证据作废 | 初稿认为「无爆炸 Bug，坍缩源于无 KL 锚 + 60 步全参更新」 | **W2-12 维持 🔴；`FALS-31` 降为「未证实（受 G20 污染）」** | 审计 2 复核后同意：`.mean()` 正是 G20 要拦的约 400× 联合 KL 衰减 |
| `REF-08` 引用 `2610.04980` | 误归类（T2I DPO） | 误归类（T2I DPO） | 误归类 | 两路独立一致 |
| `MISKILLED_BY_BUG` | 0 | 0 | 0 | 两路一致 |

**`W2-07` 升回 `KEEP_MAIN` 的硬条件**（两路共同签字）：Step 3 在 3 seed（`{7, 19, 42}`）、`max_steps=200`、80 iter、`.sum()` 口径下，需同时满足：
① `T-Table-RL` 显著优于 PE-RL 式步长受控 / 步长匹配的全量 LoRA 和 `adaRMS-LoRA`，并实测证明自身不需要外部步长约束也不会出现步长上漂；
② 修正 150.8× 步长饥饿之后（单位 RMS 基底，或 LR 扫到 ≥3e-2 至 8e-2），`Span25-RL` 仍显著劣于 \(\Delta T_\perp\) / `T-Table-RL`；
③ 补一臂「块输出加性转向向量 RL」（即 2611.26627 的算子，加在 π0.5 上），并显著胜出，完成同位置切割。
任一条不满足：维持 SALVAGE。如果连对 PE-RL 式 LoRA 都做不到非劣，降为 🔴。

---

## 一、全量 35 项四档终裁总表

计数：🟢 `KEEP_MAIN` 1 · 🟡 `SALVAGE_TO_ROBOTICS` 1 · 🔧 `MISKILLED_BY_BUG` 0 · 🔴 `CONFIRMED_DEAD` 33（合计 35；`REF-01`/`REF-02` 为 `VAL-01`/`VAL-02` 的参考池源头，单独计条）

| # | ID | 梯队 | 目录 | 台账原状态 | 终裁 | 置信度 | 一句话 |
|---:|---|:-:|---|---|---|:-:|---|
| 1 | `W2-07` | A | `experiments/w207_rl_anatomy` | RED_TEAM_REWORK_MAIN (L3_REWORK) | 🟡 `SALVAGE_TO_ROBOTICS` | medium | P110 (max_steps=200) 干净过关证明增益非超时幻觉，P92A 径向幻象 vs 正交因果核反转真实且未撞车；但 P92B-v3 因 .mean() KL 与 alpha=16 失效、Step 2/3 仅代码就绪尚无数据（且 .sh 仍跑 100 步/15 iter），外加新挖出 arXiv:2611.26627 与 2609.34599、2611.39685 三面合围，ICML Main 边界脆弱，宜剥离改投 RSS/CoRL/IROS。 |
| 2 | `W2-14` | A | `experiments/w214_atgd_flow/` | CODING_TIER1_AUDIT_PENDING | 🟢 `KEEP_MAIN` | medium | 在端到端流匹配策略中用 z_in=w(t)z+(1-w(t))sg(z) 按时间步非对称解耦编码器梯度；去壳查重无直接算子撞车且数学上不等价于 lr_enc=0.1x，但 main (f919b0b) 缺失目录与代码，且高/低噪方向与对称 Min-SNR 对照尚待 Tier-1 闭环实证。 |
| 3 | `VAL-01` | B | `experiments/exp01_restoring_field_blindspot/` | FALSIFIED_STOPPED / L0_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 3D 5-seed 主表除个别拼接子集外全面不显著且理论正统版输给错项、选模靠崩溃稻草人虚撑、真 RGB 外力仅 +0.84pp 且缺 JSON，同时被 MSFM/CDPs/RACE 2026 真文献重度包夹，确认彻底死亡。 |
| 4 | `VAL-02` | B | `experiments/exp02_latent_bottleneck_collapse` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | Stage 3b 真 3D SAC 败给 DSRL/ResiP 既有未实现特征投影+63D动作爆炸的代码硬伤，更在真 3D 物理坍缩选择性、Veto-1 ResiP 压制与 PSS/RFS/USR/LJS 撞车三重封喉下彻底死亡。 |
| 5 | `VLA-02` | B | `ideas/idea02_adartc` | RED_TEAM_KILLED / L0_STOPPED (FALS-33) | 🔴 `CONFIRMED_DEAD` | high | 宣称用1-VJP/0-VJP异步拼接与自适应视野破解20Hz流VLA延迟悬崖，但核心公式/消融/步数上限/探针6处论文与代码不符、PI-RTC软窗被截成1步且隐匿反杀自己的TE、核心命题H-d物理含义倒置，且被2026年FreeBar/2612.10747/VLASH/PAINT/FASTER/AAC全面撞车围剿。 |
| 6 | `VLA-06` | B | `ideas/idea06_flow_tts/manuscript_icml2027` | L0_STOPPED / RED_TEAM_KILLED (FALS-32; prior L5 sealed @ 5dcf711) | 🔴 `CONFIRMED_DEAD` | high | 零训练 1-2 步 Euler 截断 + 原点壳层修复 + t=0.5 门控被 2610.30735/2606.05737/2604.05656/2605.00941/2607.27933 全面撞车，且 3-seed 实为同 3/50 初始态伪重复、确定性策略跨 seed 翻 21-27 局、pi0.5 零显著且 K1_zero 在 LIBERO-10 反居第一 (92.22%)、对平凡 K1_rand 无显著增益。 |
| 7 | `CA-01` | B | `experiments/ca01_bon_mirage/` | RED_TEAM_KILLED / L0_STOPPED (FALS-34) | 🔴 `CONFIRMED_DEAD` | high | 核心诊断与 CRN 去噪协议已被 arXiv:2610.37196v2 全面抢先并超越，想法源自 ICLR Sub #51955 Reviewer 3bcr 却删去出处，16 任务面板按 -mixed_sft/-flips 挑选致 6.38x 翻转率富集，未挑题的 LIBERO-10 实测 CNI=0.0% 且零真实 verifier。 |
| 8 | `VLA-01` | C | `ideas/idea01_adavfg` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | SmolVLA与Pi0.5全系引导在核心指标F.Succ上均未超越Vanilla，RAMEKIN 0/180零支撑且流匹配CFG机理与2503.18886/2609.24287等重叠，确证死亡。 |
| 9 | `VLA-03` | C | `ideas/idea03_tvscp` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | P82 v2与SmolVLA四套件闭环均未统计显著胜过Vanilla(+2.0pp p=1.000 / +3.75pp p=0.3915)，Pi0.5流通道反向(0.2214)，且核心闭环共形回退撞车Rewind-IL(2604.16683)。 |
| 10 | `VLA-04` | C | `ideas/idea04_viewtta` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 纯2D单应性撞穿强基座(-20.83pp, p=4.13e-5)与3D高耸物体视差剪切(-32.22pp, p=1.31e-7)双物理边界，早期Spatial正向亦缺逐局CRN隔离。 |
| 11 | `VLA-05` | C | `ideas/idea05_proprio_heal` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | Pi0.5对本体损坏原生免疫(95.24%/88.89%)，SmolVLA受限于64-Token粗网格瓶颈致推理补丁与LoRA-PIT均失效(clean -15pp, pos8 +0pp)，且本体接口与捷径机理已撞2608.03052/2602.12032/2509.18644。 |
| 12 | `W2-01` | C | `experiments/w201_asym_cam_kv/` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 试图跨 K=8 周期冻结第三视角 KV 以加速 3.3B π0.5，因无本体状态下第三视角是唯一全局视觉本体反馈致闭环从 91.67% 暴跌至 12.50%（p=3.81e-6），且 NFE=10 实测仅提速 1.285x。 |
| 13 | `W2-02` | C | `experiments/w202_ds_fg/` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 试图通过减去视觉盲眼分支速度场破除 3.3B π0.5 空间记忆快捷键，但探针证实快捷键在第三人称视觉而非盲眼分支，盲减反剥离接近骨架致 s01_shift 暴跌 -40.00 pp (p=0.001831) 且耗时 1.67x。 |
| 14 | `W2-03` | C | `experiments/wave2_exflow/` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 针对 LIBERO-Spatial 排除否定指令的粉红大象劫持，1 行正则删去否定词即借场景记忆捷径拿 86.67% (vs oracle 93.33%, p=0.625)，触发 Veto-1 极速早停。 |
| 15 | `W2-06` | C | `experiments/w206_sec_clock/` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 在近场 0.30x 限速下用空间弧长游标重参数化动作块，虽从 50.0% 升至 66.67%，但与 3 行实时 EMA 标量慢放 12/12 逐局完全一致 (0W/0L, p=1.000) 且输高频 h=3 (83.33%)。 |
| 16 | `W2-09` | C | `experiments/w209_homo_rms/` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 0-GPU 纯 CPU 阶段即被零校准在线按 token 去均值 + Hadamard 基线击败 (rel_L2 8.83% vs 9.96%)，且外部已被 Massive Activations、CentriQ、HadaNorm、HoloQ-VLA、QuantVLA 全面占坑。 |
| 17 | `W2-10` | C | `experiments/w210_ghost_flow/` | L0_STOPPED / FALSIFIED_STOPPED (FALS-29) | 🔴 `CONFIRMED_DEAD` | high | 推理端幽灵维对偶平均因多模态 Mode Averaging 净增益为 0.00 pp（打平 indep2 且 ghost_anti2 倒跌 -6.25 pp），且反相噪声算子已撞车 arXiv:2506.06185，彻底死亡。 |
| 18 | `W2-12` | C | `experiments/w212_ao_flow/` | L0_STOPPED / FALSIFIED_STOPPED (FALS-31) | 🔴 `CONFIRMED_DEAD` | high | P105 5/5 坍缩确由 W2-07 同款 logprob .mean() 与 60 步微批过冲等代码 Bug 导致（FALS-31 坍缩定律证据无效），但正交球壳物理前提已被 W2-13 证伪且与 W2-07 同轨冲突，仍判彻底死亡。 |
| 19 | `W2-13` | C | `experiments/w213_isoshell_sft/` | L0_FALSIFIED / FALSIFIED_STOPPED (FALS-36) | 🔴 `CONFIRMED_DEAD` | high | 代码与统计干净，闭环盲测 arm3_isoshell 显著劣于原版 32D 随机噪声 SFT（48.44% vs 56.25%, -7.81 pp, 0W/5L），诚实证伪并彻底死亡。 |
| 20 | `FRONTIER-03` | C | `experiments/vlarl01_cikl_semantic/` | FALSIFIED_STOPPED / L0_FALSIFIED (FALS-19) | 🔴 `CONFIRMED_DEAD` | high | 零训练现象排雷证实主流 130 任务 RLinf-Pi05-PPO 在官方 LIBERO-CF 上反事实成功率不降反升（43.33% -> 50.00%, +6.67 pp），前提证伪且赛道拥挤，彻底死亡。 |
| 21 | `CA-02` | C | `experiments/ca02_precontact_aoi/` | FALSIFIED_STOPPED (L0_STOPPED) | 🔴 `CONFIRMED_DEAD` | high | 试图利用冻结动作块预判夹爪/减速事件并让 GPU 战略空闲以压低接触瞬间 AoI，0-GPU 阶段即被三面撞车、eager FP32 人造延迟悬崖与 Gate A 漏检平凡基线拦截。 |
| 22 | `CA-03` | C | `experiments/ca03_latent_momentum/` | FALSIFIED_STOPPED (L0_FALSIFIED / STOP_CODE_AUDIT_FALS27) | 🔴 `CONFIRMED_DEAD` | high | 试图以时间平移 AR(1) 球面潜噪声解决多模态均值塌缩与跨块振荡，实核存在 L73 事后挑题同种子 Double-Dipping、强基座 Pi0.5 无塌缩前提及 PYoCo/Legato/MAWS/SEAM 重度撞车。 |
| 23 | `BD-01` | C | `experiments/batchd_flow_singularities/` | FALSIFIED_STOPPED (L0_FALSIFIED / STOP_CODE_AUDIT_FALS27) | 🔴 `CONFIRMED_DEAD` | high | 堆叠约 15 个启发式阈值做流内环残差 QP 与停滞分叉锁模，被 0-GPU 代码审码拦截 Gate A2 放水与剔除 h1 对照，且与 SafeFlowMatcher/Barrier-VLA/SEAM/Legato 高度撞车。 |
| 24 | `BD-02` | C | `experiments/batchd_d3_stein_dare_o2o/` | FALSIFIED_STOPPED (L0_FALSIFIED / STOP_CODE_AUDIT_FALS27) | 🔴 `CONFIRMED_DEAD` | high | 试图拼接 RFM+DARE+OCULAR 做 0-BPTT 流策略 O2O RL，0-GPU 审码查出 L667 单边偷喂 150 条专家演示与 250 步 Critic 预热致残 DSRL/ResiP、缺 3B+ 基座且算子实现走样与重度撞车。 |
| 25 | `WILD-01` | C | `experiments/wild01_elastic_offload/` | FALSIFIED_STOPPED (L0_FALSIFIED / FROZEN_INVALID) | 🔴 `CONFIRMED_DEAD` | high | 用24道纯文本整数加减题冒充±1mm VLA坐标基准、手写假RTN量化且在自建玩具Pilot中被50%显存小模型(97.0% vs 91.2%)直接反杀的伪具身实验。 |
| 26 | `WILD-03` | C | `experiments/wild03_anti_demo/` | FALSIFIED_STOPPED (L0_FALSIFIED / STOPPED_CLEANLY, FALS-08) | 🔴 `CONFIRMED_DEAD` | high | 在干净无Bug的真3D 7-DoF NutAssemblySquare 50-Demo配对测试中，40专家+10失败排斥以31.25%惨败于50专家43.75%(-12.50 pp)，高维无向排斥将动作推向其他失败流形。 |
| 27 | `WILD-07` | C | `experiments/wild07_forcing_das/` | FALSIFIED_STOPPED (L0_FALSIFIED / STOPPED_CLEANLY) | 🔴 `CONFIRMED_DEAD` | high | 在带特权触觉提示的悬浮刚体玩具上，短视窗Diffusion Forcing固定滞后平滑在强遮挡(occ=0.90)下以44.79%惨败给5行世界系EKF基线(69.17%)且过力36.25% vs 0%，同时底层迁移已被ICRA'26 MDF撞车。 |
| 28 | `WILD-08` | C | `experiments/wild08_flexicache_seka/` | FALSIFIED_STOPPED (L0_FALSIFIED / FROZEN_INVALID, FALS-07 & FALS-16) | 🔴 `CONFIRMED_DEAD` | high | 全目录仅为纯文本LLM大海捞针(无VLA与具身闭环)，SEKA在3B反伤崩塌(FALS-07)，而剩余FlexiCache+QFetch照搬MLSys'26+Quest且开QFetch后选层净增量为0.0 pp，亦未比LRU/固定间隔基线。 |
| 29 | `WILD-09` | C | `experiments/wild09_ctmc_prophet/` | FALSIFIED_STOPPED (L0_FALSIFIED / STOPPED_CLEANLY, FALS-06) | 🔴 `CONFIRMED_DEAD` | high | 17–19s玩具Pilot确有采样混用/覆写已解码维及任务把多峰放进自由空间的Bug，但即使修复Bug，连续动作量化bin平摊质量+连续2步流(62.0%)与GeCO/2610.30735撞车仍令该范式彻底无效。 |
| 30 | `REF-01` | D | `docs/pools/reference_problem_pool.md` | FALSIFIED_STOPPED / L0_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 已并入 VAL-01，其在真实 3D 上的离线选模相关性全靠崩溃稻草人 mlp_iso_jac 与 +jac_norm 虚撑（剔除后 trs_cos 为负且 DRG 跑输负 OMN/纯梯度范数），且被 RACE (2611.05838) 正面覆盖，确认彻底死亡。 |
| 31 | `REF-02` | D | `docs/pools/reference_problem_pool.md` | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | VAL-02 的参考池源头问题，0 独立代码/JSON；其 3D 瓶颈坍缩假设弱且无阶段选择性，算法路线被 ResiP 击穿并遭 PSS/RFS/USR/LJS 全面撞车，随 VAL-02 彻底死亡。 |
| 32 | `REF-03` | D | — | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 1-step 臂低频 DCT 与夹爪独立监督已被 OneRobo、FAFM(2606.20135)、FreqFM(2609.10405) 正面抢先，且 1-NFE 崩塌前提被 2610.30735 等实证反驳，无误杀。 |
| 33 | `REF-08` | D | — | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 正面撞车 Principal Steering Subspaces (2609.33765) 与 OpenReview RetraQ，且宿主 VAL-02 已在真实 3D SAC 上被 5 行全空间残差 ResiP (72.9% vs 55.2%) 击败，无误杀。 |
| 34 | `REF-10` | D | — | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | arXiv API 核实 STEP (2602.08245) 已在 9 仿真+2 真机揭示 warm-start 执行卡死并提出速度感知扰动破锁，叠加 OpenReview Beyond Noise 先验存活调控与 WarmPrior/MAWS 合围，清退无误杀。 |
| 35 | `W2-05` | D | — | FALSIFIED_STOPPED | 🔴 `CONFIRMED_DEAD` | high | 0-GPU 前置 Veto-1 弃用完全正确：静态场景被单模型长块 LazyReplan 与 1-step Euler 击穿且双模型级联加重接触期最坏延迟，外围亦拥挤 HiRT/DeeR-VLA/Spec-VLA/DepthFlow-VLA。 |

共性病灶标签计数（多选）：`collision_scooped` 30，`trivial_baseline_unbeaten` 28，`physics_premise_wrong` 13，`paper_code_mismatch` 12，`crippled_baseline` 11，`underpowered_n` 7，`toy_only_no_real_vla` 7，`no_experiment_concept_only` 6，`cherry_pick_subset` 4，`timeout_confound` 4，`mode_averaging` 3，`kl_mean_reduction` 2，`pseudo_replication_seeds` 2，`ood_sft_seen_mislabeled` 1，`saturated_benchmark_pooling` 1，`openreview_attribution_omission` 1，`missing_real_verifier` 1，`incomplete_manuscript` 1，`missing_source_script` 1

---

## 二、梯队 A & B：7 大核心项目逐篇法医解剖单

> 每篇含：宣称指标 vs 原始 JSON 亲手重算值、关键源码行号核查、平凡基线核查、独立联网撞车核验、终裁定性、对控方指控的复核。梯队 A 另附主审独立复核附注。

### 梯队 A：现役流场苗子

### W2-07 · RL-ANATOMY / T-Table Flow-RL（adaRMS 0.0156% 时间调制子空间单卡在线 Flow-RL）

**课题一句话**：在带 `adaRMS` 的 3.6B 流式 VLA（$\pi_{0.5}$）中解剖在线 RL 权重更新向 563.2K（0.0156%）时间调制表 `T-Table` 坍缩及 91.5% 径向能量幻象 vs 2.7%–8.0% 正交因果核 $\Delta T_\perp$ 反转，并提出单卡严格 FP32 在线 `T-Table Flow-RL`。  
**台账原状态**：`RED_TEAM_REWORK_MAIN` / `L3_REWORK`（2026-12-13 由原 `L5_SEALED` 解封重构，仓库唯一保留冲刺 ICML 2027 Main Track 的流场现役苗子；已归档 `P110` Gate W1，提交 `P114` Step 2/3 加固脚本但尚无 Step 2/3 运行结果）。

---

#### 一、宣称指标 vs 原始 JSON 亲手重算值

以下数值均由 `OPENBLAS_NUM_THREADS=1` 单进程 Python 直接从原始 `results/*.json` 逐局复算得到（括号内为 `main.tex` / `tables_generated.tex` / `P110` / `v3` JSON 宣称出处）：

| 指标 | 宣称值（出处） | 亲手重算值 | JSON 路径 + Key | 是否一致 |
|---|---|---|---|---|
| `P110` @200 `sft` / `flowsde_full` SR | 46.0% / 75.0%（`P110`） | 46/100 (46.0%) / 75/100 (75.0%), v<=100 为 41%/73%, 超时率 100% (54/54, 25/25) | `results/w207_step1_gateW1_maxsteps200.json` → `results.{sft,flowsde_full}.episodes` | 一致 |
| `P110` @200 `sde_timemod_only` | 75.0%（+29.0 pp, 100.0% 恢复, CI [18,40], p=0.0） | 75/100 (75.0%), v<=100 为 74%, 32W/3L, cluster CI [18.0, 40.0], McNemar $p=4.2\times 10^{-7}$ | `w207_step1_gateW1_maxsteps200.json` → `results.sde_timemod_only` & `comparisons.sde_timemod_only_vs_sft` | 一致（stored `mcnemar_p` 截断为 `0.0`） |
| `P110` @200 `p92b_ttable_iter45` | 69.0%（+23.0 pp, 79.31% 恢复, CI [14,33], p=6e-6） | 69/100 (69.0%), v<=100 为 65%, 25W/2L, CI [14.0, 33.0], $p=5.65\times 10^{-6}$；ML45-train 67.78%(61/90), test 80.0%(8/10) | `w207_step1_gateW1_maxsteps200.json` → `results.p92b_ttable_iter45` & `comparisons.p92b_ttable_iter45_vs_sft` | 一致（注：较 `v3` 同权重 61% 漂移 +4pp@100） |
| `P110` 样本独立性与 CRN 对齐 | 100 unique init states, 5 臂同种子 | 5 臂均 `n=100`, `unique_ep_key=100`, `unique_ep_seed=100`, 与 `sft` 逐局密钥 100% 一致 | `w207_step1_gateW1_maxsteps200.json` → `results.*.episodes` | 一致 |
| `P92B-v3` `ttable_rl_568k@45` MT50 / ID90 / OOD20 | 61.0% / 60.0% ($p=0.0026$) / 45.0% ($p=0.016$)（`main.tex:L212`） | MT50 61/100 (22W/3L, $p=1.57\times 10^{-4}$)；真 ID90 54/90 (17W/3L, $p=0.00258$)；OOD20 9/20 (7W/0L, $p=0.01563$) | `results/p92b_single_gpu_ttable_rl_v3.json` → `methods.ttable_rl_568k.eval_checkpoints[-1]` | 一致（但 `verified_w207_stats.json` id90 误算成 n=100, $p=1.57\times 10^{-4}$） |
| `P92B-v3` `LoRA` (`@30` / `@45`) & `KL` | 33.0% / 14.0%, mean KL $5.5\times 10^{-6}$, clip 0.0（`L213`） | MT50 33% / 14%, OOD20 10% / 0%, mean KL $5.47\times 10^{-6}$, max $2.6\times 10^{-5}$, clip 0.0 | `p92b_single_gpu_ttable_rl_v3.json` → `methods.attn_mlp_lora_590k` | 数值一致（指标因 `.mean()` 缩小 ~800× 且 $\alpha/r=16$） |
| `P92B-v3` OOD20 内部分层 & 同Run矛盾 | Zero-shot unseen 45.0% | `trial_id {0,1}` 8/10 vs `{2,3}` 1/10；同一 `@45` checkpoint 内 `bin-picking-v3|e01` 在 `MT50=False(100)` 但 `OOD20=True(92)` | `p92b_single_gpu_ttable_rl_v3.json` → `eval_checkpoints[-1].{mt50,ood20}_episodes` | **内部自相矛盾 + 非 OOD** |
| `P92A` `Span-25` vs $\Delta T_\perp$ | SDE 17% vs 55% ($p=1.4\text{e-}8$)；Noise 17% vs 56% ($p=8.6\text{e-}10$) | SDE: 17% vs 55% (43W/5L, $p=1.37\times 10^{-8}$)；Noise: 17% vs 56% (42W/3L, $p=8.65\times 10^{-10}$) | `results/p92a_ttable_dissection.json` → `results.ttable_{sde,noise}_{25scalars_span,orth_*}` | 一致 |
| `P90/P91` $\pi_{0.5}$ vs $\pi_0$ 双分离 | $\pi_{0.5}$ TM 74% ($p=1.2\text{e-}7$), $\pi_0$ TM 46% ($p=3.2\text{e-}4$), AntiTM 77% ($p=0.052$) | $\pi_{0.5}$ 34W/3L ($1.23\times 10^{-7}$)；$\pi_0$ TM 5W/25L ($3.25\times 10^{-4}$), AntiTM 19W/8L ($p=0.0522$) | `results/p90_mw_rl_anatomy_full.json` & `p91_pi0_mw_rl_anatomy.json` | 数值一致（$\pi_0$ 定义混杂） |
| `5-Bench` `norm_stats` 校验 & $r_{90}$ & 专家总参 | 16/16 SHA 一致、`r90 ≈ 5.7`、专家 `427M`（`main.tex:L47,127`） | `norm_stats` **12/16 True, ManiSkill 4/4 False**；$\pi_{0.5}$ 8 对均值 $r_{90}=\mathbf{8.48}$（RoboTwin 28.59）；专家 **430.10M** | `results/universal_5bench_audit.json` → `groups.*.pairs.*` | **3 项均不一致（事实错误）** |

**`P110` 与旧 `max_steps=100` 对账结论**：在 `P110`（`max_steps=200`）中，SFT 的虚拟 $\le 100$ 步 SR 为 41.0%，放宽到 200 步仅多救回 5 局（`46.0%`, +5.0 pp），而 `flowsde_full`（73%→75%）、`sde_timemod_only`（74%→75%, 恢复度 100.0%）和旧 `p92b_ttable_iter45`（65%→69%, +23.0 pp vs SFT, 恢复度 79.31%）依然保持高显著绝对增益，**Gate W1 真实通过**，排除了“全部增益仅为 100 步超时提速幻觉”的指控。但需注意跨次评测存在浮点/CUDA ULP 轨迹敏感性：同样 `seed=7`、`<=100` 步切片下，`P90` SFT 为 43%→`P92B` 42%→`P110` 41%，而同一 `ttable_rl_568k_adapter_fp32.pt` 在 `P92B` MT50 为 61% 到 `P110` v<=100 却跳至 65%（4 局翻正、15 局步数不同）。

---

#### 二、关键源码行号核查（含 `P110`/`P114` 与旧 `P92B`）

1. **最新提交 `f919b0b` 与 `b33e82c` 溯源（重大审计发现）**：
   - `git show 1324325` 证实原封版 `results/p92b_single_gpu_ttable_rl_v3.json` 由含两处致命 Bug 的旧版 `run_p92b_single_gpu_ttable_rl.py` 跑出：**`L401` 与 `L445` 对 20 维有效动作（`H=5 × D=4`）取 `.mean(dim=(1, 2))`**，以及 **`L226, L681` 对 `Attn+MLP LoRA` 设 `lora_alpha=16.0`（attn `r=2` 倍率 8×、mlp `r=1` 倍率 16×）却与 `T-Table` 锁死同 `lr=2e-4`**。
   - 提交 `b33e82c`（2026-12-13 18:16）在原位修改 `run_p92b_single_gpu_ttable_rl.py`（`L401/L446` 改为 `.sum(dim=(1, 2))`，`L226/L682` 改为 `lora_alpha=2.0`），但**从未重跑 `v3` JSON**（且 `mlp_rank=1` 下 `lora_alpha=2.0` 仍使 MLP 缩放为 `2.0×`）。因此 `v3` JSON 对 `LoRA` 对比完全失效（`KL` 被缩小 $20^2\times 2\approx 800\times$，PPO `clip_frac` 全程被压死为 `0.0`，`target_kl=0.015` 相当于 `6.0` 从未触发，叠加 `16×` 步长使 `LoRA` 在 iter 30→45 崩溃）；`v3` 中唯一剩余可信信息是 `T-Table` 确实在严格冻结骨干（`backbone_max_abs_diff=0.0`）下学到了有效策略（由 `P110` 200 步重评 69% 印证），但因其训练全程无有效 PPO clip、仅 `seed=7` 未收敛（`param_l2=2.07` vs 离线 `dT_sde=266.5`）、且 `OOD-20` 5 题全在 MT50 SFT 见过且同 run 内 `MT50/OOD20` 在 `bin-picking-v3|e01` 矛盾，`v3` **不能**证明 `T-Table` 胜过公平 `LoRA`。
   - 最新提交 `f919b0b` 归档了 `P110`（`w207_step1_gateW1_maxsteps200.json`）、`P113`（Position 线 `position_gateP2_confounder_free_ppi.json`）及 `P114`（`run_l40s_w207_step2_lr_sweep.sh` + `run_w207_step2_3_fair_rl.py` 小修）。

2. **P110 脚本 `run_w207_step1_gateW1_maxsteps200.py` 核查**：
   - `L255-337` 流式读取 `safetensors` 提取非零差值并校验 `vlm_attn_mlp_max_abs_diff == 0.0`；`L80-110` 50-task clustered bootstrap 与精确 McNemar 无误。
   - **次要缺陷（`L595-637`）**：G6 跨 seed 确定性检查只跑 50 步 `det_check_tasks = [all_50_tasks[0], all_50_tasks[10]]`，两局均以 `(False, 50)` 超时结束，未能验证步内数值轨迹完全一致；且未开启 `torch.use_deterministic_algorithms` 或 `cudnn.deterministic=True`（与 `P92B` 同源，导致跨 run 出现 1–4 局翻转）。

3. **新加固脚本 `run_w207_step2_3_fair_rl.py` & `run_l40s_w207_step2_lr_sweep.sh` 逐行审计**：
   - **当前状态：仅“代码就绪（Code-Ready）”，零运行数据**——仓库内无任何 `w207_step2_*.json` 或 `w207_step3_*.json`，且尚无 `step3_main` 的 `.sh` 启动脚本。
   - **已修复项（确认正确）**：
     - `logprob/KL` 归约：`L77-82` `joint_action_logprob_sum` 在 `sample_batch_flow_sde_sum` (`L327`) 与 `compute_sde_logprob_grad_sum` (`L379`) 双处均沿 `dim=(1,2)` 对 `5×4=20` 维 `.sum()`；`L817` `post_step_kl` 仅平均 `epoch_kls[1:]` 排除恒零 epoch 0；`L790-793` `target_kl=0.15` 在 epoch $\ge 1$ 超限即 `zero_grad` 并退出。
     - 对称公平基线：`FairAttnMLPLoRAAdapter` (`L168-169`, `scale=1.0`, ~590K) 与 `FairAdaRMSLoRAAdapter` (`L190-232`, 37 层 `adaRMS`, rank=4, `alpha=4.0`, `scale=1.0`, 606,208 参数) 均强制 `alpha=rank`；`FairOrthonormalSpan25Adapter` (`L116-136, L234-272`) 采用 FP64 Thin-QR 对称正交基（保 Frobenius 等距 `||Delta_T||_F == ||Delta_A||_F`，并加了奇异值退化断言）；所有臂在 `L630-631` 共用不含 `arm_tag` 的 `rollout_rng`/`ppo_rng` 配对 CRN 探索。
     - PPO 与优势：`L458-467` 组内标准化 + `1/n_chunks` 长度均衡权重；`L709-718` 二次加权标准化保持零均值单位方差；`L757` 全批梯度累积后每 epoch 仅 `step()` 一次；VLM 冻结无 `ref_policy` KL 惩罚项，遵循原生 RLinf PPO-clip 范式。
     - 诚实命名：`L1010-1011` 将 `ML45_test` 明确标为 `ml45_rl_heldout_sft_seen_tasks`（不再称 unseen OOD）。
   - **仍存在的 6 处漏洞/失配（必须指明）**：
     1. **Step 2 `.sh` 未用 `max_steps=200` 且迭代过短（Major）**：`run_l40s_w207_step2_lr_sweep.sh:L25-30` 硬编码 `--max_steps 100 --eval_max_steps 100 --num_iters 15 --tasks_per_iter 6`，不仅未对齐 `P110` 的 200 步去超时协议，还将训练预算缩至 `360` 局（`P92B-v3` LoRA 在 `@30` 尚有 33% 直到 `@45` 才崩，15 iter 无法捕获后期崩溃！）。
     2. **Span25 实扫仅 2 档 LR 且 Step 2 缺 `T-Table` 对照**：`run_w207_step2_3_fair_rl.py:L20` 文档称 `Span25` 扫 `{2e-4, 2e-3, 2e-2}` 3 档 24 iter，但 `run_l40s_w207_step2_lr_sweep.sh:L34` 实际只传 `--span25_sweep_lrs "2e-3,2e-2"`（2 档），且 `step2_lr_sweep` (`L1077-1084`) 不跑 `ttable_rl_568k`。
     3. **移除 G6 确定性检验与确定性开关（Major）**：`L959-961` 仅关 `allow_tf32`，未设 `cudnn.deterministic=True` 且删除了 `P110` 的确定性种子不变性检查，无法防范前文 `P92B-v3` 同 run `MT50 vs OOD20` 翻转问题。
     4. **梯度 SNR 统计存在选择偏置（Minor）**：`L805` `active_mask = g_mu > 1e-10` 过滤掉了因跨批正负抵消导致均值接近零的扩散漂移坐标（同时 `T-Table` 第 37 层死门控亦有 5,120 个零梯度坐标），高估低 SNR 臂的 `grad_snr_mean`（应改用 `g_sd > 1e-12`）。
     5. **`--resume` 配置校验不全（Minor）**：`L992` 仅核对 `seed` 与 `eval_max_steps`，未核对 `num_iters`、`max_steps`、`tasks_per_iter`、`lr`，改参续跑会混用旧臂数据。
     6. **`Q_basis` 包含第 37 层无效 `gate` 坐标（Minor）**：`L108, L246` 对 `(5, 37, 3072)` 全张量做 QR（113,664 维而非 112,640 有效维，含第 37 层被丢弃的 1,024 维 `gate` 占 ~0.9%）。

4. **其他源码问题复核**：`run_p91_pi0_mw_rl_anatomy_pilot.py:L116, L582` 确实将 $\pi_0$ 的 `action_time_mlp`（78.7% 能量在 `action_half`）与 `state_proj` 一并塞入 `sde_timemod_only`，至今未补拆分脚本；`verify_w207_numbers.py:L255` 读不存在的 `ml45_ood_unseen_tasks` 键致 `id90` 实算成 `n=100`，`L671` 漏检 `norm_stats_sha256_match=False`。

---

#### 三、平凡基线（Veto-1）核查

- **因果解剖线（`P90/P91/P92A`）**：**已完备且稳健击败 Veto-1**。`P90` 中零参数推理控制 `sft_zero_noise_t0` (47%)、`sft_low_noise_t03` (48%)、`sft_nfe2_zero` (51%) 均不显著（$p \ge 0.169$），显著弱于 `sde_timemod_only` (74%, $p=1.2\times 10^{-7}$)；`P92A` 中静态时间平均调制 `step_mean_const` 仅 42% ($p=1.0$ vs SFT)、5 标量 `diag5` 14%、`span25` 17%，远输 `ttable_sde_exact` (73%) 与正交核 `orth_2pct` (55%)。
- **在线单卡 RL 线（`P92B` / `Step 2-3`）**：**尚未满足**。`P92B-v3` 中 `Attn+MLP LoRA` 因 `alpha=16` + 锁定 `lr` 致残且未跑 `Span25-RL`、`adaRMS-LoRA`、`DSRL`；新脚本 `run_w207_step2_3_fair_rl.py` 已实现公平 `Attn+MLP LoRA`、`adaRMS-LoRA` 与正交 `Span25-RL`（仍未含 `DSRL`），但**尚未产出任何结果**。

---

#### 四、独立联网撞车核验（含本轮新发现）

实际使用检索词（共 7 组，涵盖 Q1 剥壳算子、Q2 同模型同模块、Q3 头条改写、Q4 OpenReview）：
1. `"The Low-Rank Structure of VLA Reinforcement Learning" OR "2609.34599"`
2. `"2611.39685" OR "PE-RL" "Vision-Language-Action" parameter-efficient reinforcement learning`
3. `"AdaLN" OR "adaRMS" "timestep modulation" fine-tuning reinforcement learning diffusion flow matching`
4. `"DiT" modulation parameter-efficient fine-tuning reinforcement learning OR steering`
5. `"pi0.5" RL low-rank OR adaRMS OR timestep`
6. `site:openreview.net "The Low-Rank Structure of VLA" OR "pi0.5" reinforcement learning low-rank adaRMS`
7. `"RL Post-Training in Diffusion Transformers Is Activation Steering" arxiv` 与 `"2611.26627" "Flow-GRPO" OR "timestep" OR "AdaLN" OR "steering vectors"`

| arXiv ID | 标题 | arXiv API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2609.34599` (OpenReview `xmJrldZD2r`) | *The Low-Rank Structure of VLA Reinforcement Learning* (Oh et al., 2026-09-28) | **存在（已核实）** | **高** | **正面抢先前半篇**：同用 $\pi_{0.5}$ 及 LIBERO/ManiSkill/MetaWorld/CALVIN 四大基准，已发表 RL 更新低秩且集中在 Timestep Modules（Time MLP + adaRMS）、离散步特化成因、模块替换恢复近全量 RL、shift 变化最大及 steering（OpenReview 审稿亦含 targeted LoRA）。 |
| `2611.39685` | *Parameter-Efficient Multi-Task Reinforcement Learning for Vision-Language-Action Models (PE-RL)* (Guo et al., 2026-11-29) | **存在（已核实）** | **高** | **正面挤压算法与 Thm 3.2**：证明 VLA PEFT 性能差异主因是“有效策略步长（step size）”而非容量（直接点破 `v3` LoRA 溃败本质）；指出单步梯度被噪声主导、仅微弱共享信号累积（撞车 Thm 3.2）；以 `<0.5%` 主方向 LoRA + 闭环步长调控追平全参 RL（而 T-Table 目前尚落后全参 6–11 pp）。 |
| **`2611.26627`** | ***RL Post-Training in Diffusion Transformers Is Activation Steering*** (Meral et al., 2026-11-19) | **存在（已核实，仓库 `novelty_audit_log.json` 完全漏检！）** | **高** | **剥壳搜出的致命新撞车**：在 SD3.5-M / FLUX.1-dev 流匹配 DiT 上冻结 100% 骨干，仅向各 block 输出加**与输入/prompt 无关的按时间步固定转向向量**（参数比 LoRA 少 65×），离线拟合即恢复 90%–96% 奖励，**零初始化直接跑在线 Flow-GRPO 亦追平/反超权重 LoRA**！几乎完整抢先了 `T-Table` 在纯流匹配 Transformer 中的算法机制，仅差 `adaRMS` 内部分解与 VLA 闭环。 |
| `2609.34344` | *Learning to Steer, Steering to See (Alpha-Stabler)* (Cai et al., 2026-09-28) | **存在（已核实）** | **中** | LLM RLVR 激活空间转向发现有效控制在激活主子空间的正交补上，去除主子空间侵入可稳定训练；但不涉及连续流匹配 VLA 的 `adaRMS` 与 91.5% 径向崩塌 vs 正交超加性协同。 |
| `2511.08567` | *The Path Not Taken: RLVR Provably Learns Off the Principals* (2025-11-11) | **存在（已核实）** | **中** | 证明 LLM RLVR 绕开主奇异子空间；与 `W2-07` $\pi_{0.5}$ 相反之处在于 $\pi_{0.5}$ 92% 能量落入主基却无因果效力。 |
| `2510.25889` | *$\pi_{\text{RL}}$: Online RL Fine-tuning for Flow-based VLAs* (2025-10-29) | **存在（已核实）** | **中** | 提出 Flow-SDE / Flow-Noise 及基准权重来源，原稿漏引。 |
| `2609.33765` / `2605.01653` / `2606.30934` / `2507.05964` / `2506.15799` / `2304.06648` / `2611.04987` / `2505.11711` / `2602.01599` | *PSS / SteeringDiffusion / QRM / T-LoRA / DSRL / DiffFit / ZEMA / LLM Small Subnetworks / Multiple Ticket* | **全部经 API 核实存在** | **中–低** | 分别覆盖噪声空间控制、冻结骨干 FiLM/AdaLN 调制、时间步相关 LoRA、$\mathrm{erf}(\mu/\sqrt{2}\sigma)$ 符号漂移公式与 RL 稀疏子网络。 |

**ICML 2027 边界站位评估**：在 `2609.34599` + `2611.39685` + **新检出 `2611.26627`** 三面合围下，**`T-Table` 在线算法作为 ICML 通用 ML 创新点已很难站住**（DiT 冻结骨干 + 观察无关按步偏移 + Flow-GRPO 在线超 LoRA 已被 `2611.26627` 抢先；VLA PEFT 步长与梯度噪声剖析已被 `2611.39685` 抢先；`adaRMS`/Timestep 模块集中已被 `2609.34599` 抢先）。全案真正尚未被抢先的硬核资产只剩：**① `P92A` `adaRMS` 内 91.5% 径向能量幻象 vs 2.7%–8.0% 正交因果核 $\Delta T_\perp$ 反转与超加性协同；② 严格去混杂后 $\pi_{0.5}$ (`adaRMS`) vs $\pi_0$ (输入拼接) 的机器人架构可分离性规律；③ 实证验证上述机制的单卡 2.2 MB 具身操作在线部署/热插拔系统（已通过 `P110` 200 步抗超时检验）**。

---

#### 五、终裁档位与改投重构方案

**终裁档位**：🟡 **`SALVAGE_TO_ROBOTICS`**（置信度：`medium`）

**裁决理由**：
1. **不能判 `KEEP_MAIN`**：`KEEP_MAIN` 要求“代码=数据干净、查重边界稳固”，当前两者均不满足——Step 2/3 公平对比**尚无任何实验数据**，`P92B-v3` 对比因 Bug 失效，`P91` $\pi_0$ 分组混杂未修，`main.tex` 仍存 16/16 `norm_stats` 假陈述与未引撞车；更关键的是本轮剥壳检索新挖出 `arXiv:2611.26627`（2026-11-19）已抢先在线 Flow-GRPO 冻结骨干观察无关偏移向量，与 `2609.34599`、`2611.39685` 形成三面合围，强冲 ICML 2027 Main Track 被 Novelty + “增量过窄” 拒稿风险极高。
2. **绝非 `CONFIRMED_DEAD`**：`P110`（`max_steps=200`）真实验证了 `sde_timemod_only`（75%, +29 pp）和 `p92b_ttable_iter45`（69%, +23 pp）的增益绝非超时假象，且 `P92A` 径向幻象 vs 正交核反转具高原创物理洞见。
3. **改投 `RSS / CoRL / IROS 2027` 方案（`SALVAGE_TO_ROBOTICS`）**：
   - **新定位**：不再包装成通用 ML “首次发现低秩/发明时间查找表”，改为面向具身机器人操作的 **“Why Naive Flow-VLA Subspace Adaptation Fails & How Orthogonal adaRMS Surgery Enables 2.2 MB Single-GPU Robot RL”**——把 `P92A` 正交因果核反转作为主发现，把去混杂的 $\pi_{0.5}$ vs $\pi_0$ 作为机器人 VLA 架构选型律，把 `T-Table`（含 2.2 MB 热插拔多任务适配器）作为轻量工程载体，正面引用并切割 `2609.34599`、`2611.39685`、`2611.26627`。
   - **最小补实验清单（单卡 L40S ~7–8h）**：
     1. 先修正 `run_l40s_w207_step2_lr_sweep.sh` 为 `--max_steps 200 --eval_max_steps 200 --num_iters 24 --tasks_per_iter 8 --span25_sweep_lrs "2e-4,2e-3,2e-2"`（外加 `cudnn.deterministic=True` 与 SNR 掩码修复），跑通 Step 2 并按最优 LR 跑通 **3-seed (`{7,19,42}`, `max_steps=200`, `iters=80`) 的 Step 3**，验证 `T-Table RL` 显著优于 `Span25-RL`（将正交反转闭环至在线 RL）且不劣于公平 `Attn+MLP LoRA` / `adaRMS-LoRA`；
     2. 补 1 个 0.5h 小表：在 `max_steps=200` 下重跑 `P92A` 关键 4 臂（`span25`, `orth_2pct`, `late_t04_t02`, `step_mean_const`）彻底闭合 `P110` 对 `P92A` 的对齐，并用新脚本把 `P91` 的 `time_half` / `action_half` / `state_proj` 拆净；
     3. 若投 IROS/ICRA，按 G13 补双盲合规闭环仿真/真机对比视频；若 Step 3 中 `T-Table RL` 在 3-seed 下对公平调参后的 `Attn+MLP LoRA` 及 `adaRMS-LoRA` 取得压倒性统计优势（且正交约束 `Span25-RL` 确认坍缩），也可仅凭极收窄边界评估是否回投，但默认稳健路径仍为改投 RSS/CoRL/IROS。

---

#### 六、对“此前控方指控”的独立复核

1. **完全成立的指控**：
   - `arXiv:2609.34599`（`xmJrldZD2r`）正面撞车 `W2-07` 前半篇且未引 ✅；
   - `run_p92b`（原 `1324325` 版）`L445`（及 `L401`）`.mean(dim=(1,2))` 造成 ~800× KL 衰减与 `clip_frac=0` 假象 ✅，且 `L226/L681` `lora_alpha=16.0` + 锁死 `lr=2e-4` 打残 LoRA ✅；
   - `main.tex:L127` 虚称 16/16 `norm_stats` SHA 一致（实 12/16，ManiSkill 4/4 `False`）✅；
   - `ML45-OOD` 5 题全属 MT50 SFT 训练集而非 unseen OOD ✅；
   - `run_p91:L582` 混入 `action_time_mlp`（78.7% action_half）与 `state_proj` ✅；
   - `427M` vs `430.1M`、`r90≈5.7` 漏双臂 `28.59`（均值 `8.48`）、`23.5 GiB reserved` 无 JSON 依据、`verify_w207_numbers.py:L255` `id90` 实算 `n=100`、`Prop 2.1/Thm 3.1/3.2` 平凡化 ✅。
2. **有补充/修正的指控**：
   - **新补重大撞车**：此前两路审计均漏掉了 **`arXiv:2611.26627`**（DiT 冻结骨干 + 观察无关按步激活转向 + Flow-GRPO 在线超 LoRA），这是本轮剥壳检索出的最大增量风险；
   - **旧代码被原位修改痕迹**：`b33e82c` 已在原位修掉 `run_p92b_single_gpu_ttable_rl.py` 的 `.mean()` 和 `lora_alpha=16`，若只看 `HEAD` 源码会误以为 `v3` JSON 无该 Bug，必须对照 `1324325` 才能坐实；
   - **100 步超时指控已被 `P110` 证伪（不成立为推翻理由）**：`P110`（`max_steps=200`）已实证 SFT 仅 +5 pp，核心增益稳健留存；
   - **新发现非确定性缺陷**：`P92B-v3` 同一 `@45` checkpoint 内 `MT50` 与 `OOD20` 在 `bin-picking-v3|e01` 出现同局反转，说明 `cudnn.deterministic` 缺失导致 100 步接触仿真存在跨次 ULP 漂移。

#### 审计 1 主审独立复核附注（W2-07）

**1. P110 配对复算（主审亲算，与分区审计员独立）**：`w207_step1_gateW1_maxsteps200.json`，`seed=7`，50 任务 × 2 trial，n=100，5 臂 `ep_seed` 逐局一致；失败局 100% 为 200 步超时（MetaWorld 无提前失败终止，属正常，不构成混杂）。

| 对比 | SR | 不一致对 (a胜:b胜) | 精确 McNemar p | 任务聚类 bootstrap 95% CI |
|---|---|---|---|---|
| `p92b_ttable_iter45` vs `sft` | 69 vs 46 | 25:2 | 1e-5 | [+14, +33] pp |
| `sde_timemod_only` vs `flowsde_full` | 75 vs 75 | 7:7 | 1.0 | [−7, +7] pp |
| `sde_timemod_only` vs `sde_anti_timemod` | 75 vs 62 | 20:7 | 0.019 | [+3, +24] pp |
| **`p92b_ttable_iter45` vs `flowsde_full`（8 卡全量）** | **69 vs 75** | **11:17** | **0.345** | **[−17, +5] pp** |

结论：+23 pp 触发 `EXPLOSIVE_GAIN_HOLD` 阈值，但 200 步下 SFT 只多救回 5 局，增益不是超时幻觉；单卡 T-Table 与 8 卡全量 RL 在 n=100 单 seed 下**统计上分不开**（CI 下界 −17 pp，功效不足以宣称"追平"，`very_hard` 层 30% vs 80%）。注意 `p92b_ttable_iter45` 这份适配器是用含 `.mean()` Bug 的旧版 `run_p92b` 训练出来的——它的评测数字本身可信，但它**不能**用来证明 T-Table 胜过 LoRA。

**2. 三篇撞车文摘要逐字核对（arXiv API）**：
- `2609.34599`（2026-09-28）摘要原文即含：RL 更新"highly concentrated in the action expert's Timestep Modules"、"module-replacement experiments"（= 本仓 `sde_timemod_only`）、"RL specializes them to the discrete denoising timesteps used during rollouts"（= 本仓"有限网格精确同构 → T-Table"），并覆盖 π0.5 + MetaWorld。**W2-07 的解剖前半篇（能量坍缩 + 模块替换 + 离散步特化）已被完整抢先。**
- `2611.26627`（2026-11-19）：冻结 DiT，只学"identical for every prompt, token, and sampling seed"的块输出转向向量，"initialized at zero and trained with online RL, the vectors alone exceed the reward gains of weight-based RL"——这与"观测无关 T-Table 在线 RL 胜过 LoRA"在算子层面同构，只差 VLA 外壳。
- `2611.39685` PE-RL（2026-11-29）：适配器间差距"stem primarily from the per-update policy step size … rather than from adapter capacity"，"this mapping drifts upward during training"，并以 <0.5% 参数追平全参 RL——直接解释了 `P92B-v3` LoRA 在 iter 30→45 的崩盘，也意味着 T-Table vs LoRA 的任何比较**必须在匹配策略步长下做**，否则无效。

**3. `Span25` 有效步长饥饿（主审对源码复核属实）**：`FairOrthonormalSpan25Adapter`（`run_w207_step2_3_fair_rl.py:L234-272`）只训练 5×5 `delta_A`，经单位范数正交基 `Q_basis`（113,664 维）映射；Adam 下每个标量每步约移动 `lr`，故每步 \(\|\Delta T\|_F\approx 5\cdot lr\)，而 T-Table 的 568,320 个坐标各移动 `lr`，\(\|\Delta T\|_F\approx 754\cdot lr\)，二者相差 \(\sqrt{568320/25}\approx150.8\times\)。`run_l40s_w207_step2_lr_sweep.sh:L34` 只扫 `2e-3,2e-2`（相对 T-Table 的 `2e-4` 仅放大 10–100×，仍不足 150×），且 `L25-30` 硬编码 `--max_steps 100 --eval_max_steps 100 --num_iters 15`，与 P110 的 200 步去超时口径相抵触。**不修就跑，`Span25-RL` 坍缩将是步长伪影而非"径向幻象"的在线证据。**（审计 2 独立得到同一结论，审计 1 已对照源码复核。）

**4. 对 `FALS-31` 的连带影响**：若 W2-07 叙事中"单卡全参 Flow-RL 必崩、所以需要 T-Table"引用了 `FALS-31`/`P105`，该论据随 `W2-12` 审计结论一并失效（P105 带 `.mean()` logprob、无 `target_kl`）。

**合并终裁**（两路一致）：🟡 `SALVAGE_TO_ROBOTICS`，**不建议冲 ICML 2027 Main**。
- **改投 RSS/CoRL/IROS 的门槛**：在 `max_steps=200`、3 seed 下，T-Table-RL 对 **PE-RL 式闭环步长调节的单 LoRA**（匹配每步策略 KL）与 `adaRMS-LoRA` 至少非劣（95% 任务聚类 CI 下界 > −5 pp）。
- **降为 🔴 的条件**：若对 PE-RL 式 LoRA 显著落后，降为 🔴。
- **升回 `KEEP_MAIN` 的三条硬条件**：见 §〇·二。

#### 审计 2 补充（W2-07）

- **TF32 / 确定性口径不一**：`run_w207_step2_3_fair_rl.py:L959-960` 已设 `allow_tf32=False`，但 P110 的 `run_w207_step1_gateW1_maxsteps200.py` 没有设；它的确定性抽检（`L446-455`）也只截到前 50 步双败局，没有断言动作张量逐元素一致。
- **epoch-0 时 PPO 刹车不生效**：`run_w207_step2_3_fair_rl.py:L724-798` 中 `_ep=0` 时恒有 `ratio=1.0`，每轮第 1 次 AdamW 更新不受 clip 与 `target_kl` 约束。用 15 iter 选出的常数 LR 去跑 80 iter，容易重演 `P92B-v3` LoRA 的后期步长上漂崩盘（PE-RL 2611.39685 描述的正是这一机制）。
- **对 `2611.26627` 的部分切割证据**（审计 1 已对 `p92a_ttable_dissection.json` 复核数字）：只保留 adaRMS 单通道时，`ttable_sde_shift_only` 27%、`scale_only` 11%、`gate_only` 19%，三通道联合 `ttable_sde_exact` 73%（SFT 42%）。说明在 π0.5 闭环里，单通道加性平移远不够。注意：2611.26627 的转向向量加在**块输出残差流**上，与 adaRMS 内部的 shift 不是同一位置，所以这只是间接切割，不是同位置对照；要正式切割，需补「块输出加性转向 RL」一臂。
- **加固建议**：`Span25` 改用单位坐标 RMS 基底（`Q_basis × 150.774`），或把 LR 扫到 `8e-2`；公平 LoRA 加余弦退火或每轮 KL 自适应步长缩放，正面回应 PE-RL；落盘 `audit_manifest.json`。


---

### W2-14 · ATGD（面向端到端流匹配视觉运动策略的非对称时间步梯度解耦）

- **一句话总结**：在端到端流匹配视觉运动策略的前向输入构造 $z_{\mathrm{in}} = w(t)z + (1 - w(t))\,\mathrm{sg}(z)$，在保持动作头前向/反向无偏的同时，按时间步 $t$ 非对称衰减或阻断回传给视觉编码器的梯度，以避免特定噪声区间的梯度干扰或破坏视觉表征。
- **台账原状态**：`CODING_TIER1_AUDIT_PENDING`（`evidence_level: L1_STAGED`，`docs/ideas/master_idea_ledger.json:1743-1768`，排队 `P112` / 规划 `P109`；注：`main` 主分支 `f919b0b` 物理仓库中**尚无代码、无目录、无实验结果**）。

---

#### 一、宣称指标 vs 原始 JSON 亲手重算值

| 指标 | 宣称值（出处） | 重算值 | JSON 路径 + Key | 是否一致 |
|---|---|---|---|---|
| Tier-1/Tier-2 闭环 SR | 无提前结果宣称（`master_idea_ledger.json:1761`：`尚未上卡实测（零提前正向结果宣称）`） | 仓内 0 份 `results/*.json`，无数字可重算 | `experiments/w214_atgd_flow/`（目录在 `f919b0b` 不存在） | 一致（均未实测） |
| `novelty_audit_log.json` 落盘 | 宣称已落盘（`master_idea_ledger.json:1754`；`2026-12-13_idea_pool_0gpu_triage.md:42` 称 3 路 16 查询合规） | `f919b0b` 全仓检索 `find . -name "novelty_audit_log.json"` 未见 `w214` | `experiments/w214_atgd_flow/novelty_audit_log.json`（缺失） | **不一致**（仅在外部未跟踪工作区存在，未合入 `main`） |

---

#### 二、仓库源码核查与数学机理剖析

在 `auto-research`（`f919b0b`）执行 `grep -ril "ATGD\|W2-14" --include=*.py --include=*.md --include=*.json .`，仅命中 9 份治理台账/审计/交接文档与 `experiments/ref07_bimanual_phase_interlock/README.md`，**命中 `.py` 文件数为 0**；`ls experiments/w214_atgd_flow/` 报错不存在，`git log --all --stat -- "*w214*" "*atgd*"` 为空（仅有台账登记提交 `67f7710`）。核查源码与治理脚本发现以下关键事实：

| 文件与行号 | 问题 / 结论 | 严重度 | 是否 Bug |
|---|---|---|---|
| `docs/ideas/master_idea_ledger.json:1754,1767` | 绑定路径 `experiments/w214_atgd_flow/` 并宣称 `novelty_audit_log.json` 已合规落盘，但 `f919b0b` `main` 上该目录完全缺失（`triage.md:51` 将其列为“未跟踪产物”） | major | 否（跨机未提交同步缺口） |
| `scripts/lint_repo_hygiene.py:310-318,356-369` | `_idea_dirs()` 过滤 `(ROOT / d).is_dir()`，当 `L1_STAGED` 条目目录在远端未提交至当前克隆时，Check 10/11 直接跳过该条目且静默通过，无法拦截“台账已入列但主仓零代码”的脱节 | minor | 否（脚本设计盲区） |
| `docs/MASTER_IDEA_LEDGER.md:56` vs 命题描述 | **噪声区间方向自相矛盾风险**：命题述为“防**高噪**时间步梯度冲毁视觉编码器”，而台账 `sac_flags` 与 `triage.md:66` 警告“严禁宣称首次发现**低噪区**破坏编码器（须对比 `LCF 2509.20952`）”。流匹配中 `openpi`（$t=1$ 为纯噪）与 Lipman CFM（$t=0$ 为纯噪）方向相反，且仓内无 `.py` 实现，无法核实 $w(t)$ 实际抑制高噪端还是低噪端 | major | 否（代码缺失致口径未锁定） |

**闭式可区分度手算核查（`z_in = w(t)z + (1-w(t))sg(z)`）**：
1. **前向恒等、反向非对称重加权**：因 $\mathrm{sg}(z)=z$ 数值相等，前向特征 $z_{\mathrm{in}} \equiv z$ 不变；反向传播时 $\frac{\partial z_{\mathrm{in}}}{\partial \phi} = w(t)\frac{\partial z}{\partial \phi}$。因此对流匹配损失 $\mathbb{E}_t[\mathcal{L}(\theta,\phi;t)]$，动作头参数 $\theta$ 仍受无偏全时间步梯度 $\mathbb{E}_t[\nabla_\theta \mathcal{L}(t)]$，而编码器参数 $\phi$ 仅受时间步重加权梯度 $\mathbb{E}_t[w(t)\nabla_\phi \mathcal{L}(t)]$。
2. **与 `lr_enc = 0.1x` 平凡基线的可区分度**：静态 `lr_enc = c · lr_head` 对已跨时间步平均的梯度乘以常数 $c$，**无法改变高噪与低噪时间步梯度在 batch 内的相对混合比例**（在 AdamW 下，进入一/二阶矩前的梯度常数缩放还会被尺度不变性部分抵消，仅通过步长尺度与权重衰减生效）；而 $w(t)$ 改变了每个 batch 内跨 $t$ 的梯度的谱加权结构。**但该机制产生真实增益的必要前提是**：被 $w(t)$ 抑制的噪声区间确实在方向上损坏视觉表征（而非仅通过降低有效梯度方差起效——后者极易被 `lr_enc=0.1x` 或对称 `Min-SNR` 吸收，且 `W2-13` `FALS-36` 已证明压低梯度方差未必提升闭环 SR）。
3. **物理自洽警示**：若 $w(t)$ 屏蔽的是**高噪端**（接近纯噪声 $x_t \approx \epsilon$），此时速度场输入中几乎不含动作信息，动作预测 $\mathbb{E}[a\mid o]$ 完全依赖视觉特征 $z$；完全截断高噪端对编码器的监督可能削弱任务目标语义耦合，反而与传统直觉相反——这必须在真实代码与 3D 闭环中用双向对照（截高噪 vs 截低噪）实证检验。

---

#### 三、平凡基线（Veto-1）核查

仓内尚未落盘 Tier-1 训练脚本，故 **当前不存在任何已跑平凡基线数据**。进入 Tier-1 / Tier-2 必须强制同场绑定的 Veto-1 与近邻对照如下（缺一不得进 Tier-2）：
1. **静态低编码器学习率 `lr_enc ∈ {0.1×, 0.3×} · lr_head`**：检验是否仅靠“压低编码器总更新幅值”即可拿满全部收益（原台账与 `0gpu_inventory` 漏列此条，仅 `0gpu_triage_sync` 建议补入 Tier-2，应前移至 Tier-1）。
2. **`Frozen Encoder`（全冻结，等同 $w(t) \equiv 0$）** 与 **`Full End-to-End`（$w(t) \equiv 1$）**：夹住边界。
3. **`Knowledge Insulation` 式全时间步 `sg(z)`**（即使保留/剥离离散 token 辅损，也要单测纯连续流 $w(t)\equiv 0$）与 **对称时间步重加权（`Min-SNR` / `Logit-Normal` $t$ 采样偏置）**：区分“非对称仅改编码器梯度”与“对称改全模型时间步权重”。
4. **`LCF`（`2509.20952` 低噪区对比对齐）** 与 **反向消融 $1-w(t)$**：验证到底保护高噪还是低噪区间。

---

#### 四、独立联网撞车核验

| arXiv ID | 标题 | arXiv API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2512.15020` | *ISS Policy: Scalable Diffusion Policy with Implicit Scene Supervision* | ✅ 已核实 (`v3`, 2025-12-17) | **low** | 3D 点云 DiT 策略中的 "asymmetric gradient routing" 是**对辅助末端运动回归分支的动作/状态输入 detach**（防辅助目标拉偏主 BC 策略），而观测编码器仍由主 BC 全程端到端更新；无任何时间步 $w(t)$ 门控机制，边界清晰。 |
| `2505.23705` | *Knowledge Insulating Vision-Language-Action Models (KI)* | ✅ 已核实 (`v1`, 2025-05-29) | **medium** | 在 VLM 主干与连续流匹配动作专家间置入**时间步无关的全域硬 `stop_gradient`**（$\forall t, w(t)\equiv 0$），同时用 FAST 离散动作 token 与图文数据监督 VLM；ATGD 不依赖离散 token 辅损且按 $t$ 连续软解耦，属于同家族演进但算子不同。 |
| `2509.20952` | *Flow Matching in the Low-Noise Regime: Pathologies and a Contrastive Remedy (LCF)* | ✅ 已核实 (`v1`, 2025-09-25) | **medium** | 理论证明流匹配在**低噪区**（$\sigma\to 0$）条件数发散并迫使编码器将 Jacobian 容量浪费在噪声方向，提出低噪区改用对比特征对齐（LCF）；与 ATGD 在“按噪声区间保护编码器”动机上高度相邻，但干预算子（对比损失 vs $w(t)\,\mathrm{sg}(z)$）不同。 |
| `2504.10483` | *REPA-E: Unlocking VAE for End-to-End Tuning with Latent Diffusion Transformers* | ✅ 已核实 (`v3`, 2025-04-14) | **low** | 研究潜扩散端到端微调 VAE 退化问题，靠外部 REPA 表征对齐解锁，未使用时间步依赖 `sg(z)` 凸组合。 |
| `2303.09556` | *Efficient Diffusion Training via Min-SNR Weighting Strategy* | ✅ 已核实 (`v3`, 2023-03-16) | **medium** | 按时间步 SNR 对总损失加权缓解多时间步梯度冲突，但对编码器与去噪器**对称**加权（非编码器专属解耦）。 |
| `2606.08530` | *GEAR-VLA: Learning Geometry-Aware Action Representations...* | ✅ 已核实 (`v2`, 2026-06-07) | **low** | 冻结原 VLM 视觉通路并解耦低层动作头梯度，无时间步连续权重 $w(t)$。 |
| `2612.06802` | *GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution...* | ✅ 已核实 (`v2`, 2026-12-04) | **low** | 3,000 步冻结 VLM 训练几何锚点，非时间步梯度解耦。 |

**实际使用检索词**：
- `"stop-gradient" OR "stop gradient" timestep-dependent encoder diffusion OR "flow matching"`
- `"gradient decoupling" noise level OR timestep representation learning diffusion OR "flow matching"`
- `"timestep" "gradient" visual encoder "diffusion policy" OR "flow matching" "stop gradient" OR "detach"`
- `site:openreview.net "stop-gradient" OR "gradient decoupling" OR "detach" diffusion OR "flow matching" encoder timestep`
- `"ISS Policy" "asymmetric gradient routing" OR "2512.15020"` / `"Knowledge Insulating Vision-Language-Action" "stop-gradient" OR "stop gradient"`
- `"w(t)" "sg(" OR "stop_gradient" diffusion OR "flow matching" encoder timestep conditioning`
- `"asymmetric" "timestep" "gradient" diffusion OR "flow matching" encoder OR conditioning` / `"gradient gating" OR "gradient modulation" "timestep" OR "noise level" diffusion OR "flow matching" encoder 2024 2025 2026`

---

#### 五、终裁档位与理由

- **终裁档位**：🟢 **`KEEP_MAIN`**（条件保留，confidence: `medium`）
- **核心理由**：经 9 条覆盖 Q1–Q4 的独立去壳检索与 arXiv API 逐一校验，**未发现 `z_in = w(t)z + (1-w(t))sg(z)` 这一“单向按时间步软/非对称阻断编码器梯度、同时保留去噪头全时间步无偏梯度”的算子在 2024–2026 文献中被抢发**；其数学形式上亦不等价于静态 `lr_enc = 0.1x`（后者仅线性缩放而不改变跨 $t$ 梯度谱分布）、`ISS Policy`（辅助运动分支 detach）、`Knowledge Insulation`（全 $t$ 硬阻断且绑离散 token）或对称 `Min-SNR`。但当前 `main`（`f919b0b`）缺失 `experiments/w214_atgd_flow/` 目录、源码及 `novelty_audit_log.json`，且存在“防高噪 vs 禁宣低噪”表述摩擦，必须先将 Tier-1 代码及 `novelty_audit_log.json` 合入主仓、锁定 $w(t)$ 噪声方向定义，并在 `25%–75%` 有效分辨区真实 3D 闭环（禁梯度方差/MSE 代理，防 `FALS-36`）中同场击败 `lr_enc=0.1x/0.3x`、`Frozen`、`KI (w=0)`、`Min-SNR` 与反向 $1-w(t)$ 后方能进入 Tier-2。

---

#### 六、对"此前控方/预审指控"的独立复核

1. **成立的既有审慎要求**：① `0gpu_inventory_and_precheck_audit.md` 与 `master_idea_ledger.json` 要求“放弃首次发现低噪区破坏编码器宣称，正面引用对比 `LCF (2509.20952)` 与 `KI (2505.23705)`，仅以真实 3D 闭环裁决（防 `FALS-36`）”**完全成立**；② `0gpu_triage_sync_f467_to_4138.md:29` 提出必补 `lr_enc = 0.1x/0.3x` 与 `Frozen Encoder` 基线**完全成立且应前移至 Tier-1**。
2. **存疑/夸大的既往断言**：① `master_idea_ledger.json:1754` 与 `idea_pool_0gpu_triage.md:42` 声称 `experiments/w214_atgd_flow/` 与 `novelty_audit_log.json` “已合规落盘、过 `0 ERROR`”，以及台账称“已通过 SAC 闭式定理手算复核”——**在 `origin/main`（`f919b0b`）均无文件可核验**，属于跨机未同步的悬空状态；② 台账描述“防高噪”与 `sac_flags` 警告“低噪 `LCF`”未对齐流匹配时间轴约定，需在 Tier-1 脚本落盘时写死显式符号公式与反向对照 `1-w(t)`。

#### 审计 1 主审独立复核附注（W2-14）

- 档位维持 🟢 `KEEP_MAIN`，但属**有条件放行**：唯一依据是查重边界干净（ISS Policy 是辅助分支 detach、KI 是全时间步硬 `sg`、LCF 是低噪区对比损失，三者都不是 \(w(t)\) 软门控），**没有任何实验证据**。
- **AdamW 尺度不变性提醒**：\(\nabla_\phi\mathcal{L}_{\text{ATGD}}=\mathbb{E}_t[w(t)\nabla_\phi\mathcal{L}(t)]\) 中的全局均值 \(\mathbb{E}[w]\) 会被 Adam 二阶矩归一化基本抵消，因此 ATGD **不能**当作"更小的编码器学习率"起效，只剩"编码器内部跨 \(t\) 的相对重加权"这一个自由度。由此 Tier-1 必须同场硬考：`lr_enc ∈ {0.1×, 0.3×}`、KI 式 \(w\equiv0\)、仅作用于编码器的 Min-SNR/Logit-Normal 重加权、以及反向 \(1-w(t)\)（同时锁定 \(t\) 方向约定：openpi \(t=1\) 为纯噪，Lipman CFM \(t=0\) 为纯噪）。
- **止损线**：真 3D 闭环（RoboMimic/LIBERO-10/MT50 分辨区）3 seed 下对最强平凡基线 < +3 pp 或 CI 跨零 → 直接 🔴，不进 Tier-2。

#### 审计 2 补充（W2-14）

- **门禁盲区**：`scripts/lint_repo_hygiene.py:L316` 用 `(ROOT / d).is_dir()` 过滤 artifacts，台账里声明了但没入库的活跃目录（如 `experiments/w214_atgd_flow/`）会被静默跳过，不报缺失（审计 1 已复核该行）。
- **时间步混合权重的等价表述**：在同 LR 的 AdamW 下，ATGD 只把编码器看到的时间步分布改成 \(\tilde p(t)\propto w(t)p(t)\)，并不缩小编码器的有效步长；再结合 LCF（2509.20952）指出低噪区才是编码器条件数恶化处，`lr_enc=0.1x`、`Frozen/KI (w≡0)`、反向 `1-w(t)` 必须全部放进 Tier-1。


---

### 梯队 B：重算力 / 撤稿核心案卷

### VAL-01 · 流形法向恢复力盲区（OT 恒等式 + `TRS/DRG` + `v-CTRC`）

- **一句话**：提取汇聚对 $(s_i,s_j)$，做零仿真选模 `TRS/DRG` 与 5 行正则 `v-CTRC`（OT 恒等式 Prop.1 与 Prop.2）。
- **台账状态**：`FALSIFIED_STOPPED / L0_STOPPED`（`REF-01` 晋级，`P72` 入 `FALS-15`）。

#### 一、宣称指标 vs 原始 JSON 重算值

目录含 **26 个 JSON**（S1/S2/S3 各 1/2/23 个）；**S4a/S4b(`P72`) 无 JSON**（`run_stage4_visuomotor_extforce.py:675` 全 5 seed 才写盘）。有痕算力 `53,176.7s`+`5,557.3s`=**`16.32h`**（低于 `~34h`）。

| 指标 | 宣称值 | 重算值 (CI / $p$ / $n$) | JSON + key | 一致 |
|---|---|---|---|---|
| S1 `mlp_ctrc` | `21.6→99.2%` | `21.61→99.22%`($n=3$); 宽MLP `92.71%` | `metrics.json` `all_records_shortcut` | 是 |
| S2 6-DoF | `54.9→100`/`9.1→97.4`/`24.2→90.6%` | `54.95→100`/`9.11→97.40`/`24.22→90.62%` | `metrics_stage2.json` | 是 |
| S2 Top1/2b | `trs1 99.7%` vs `race 91.3%`; `0/35.4/77.9%` | `99.67%` vs `91.34%`; `0.0/35.4/77.9%` | `metrics_stage2*.json` | 是 |
| 3D `H2` `sep` | `62.5→65.0%(+2.5pp, p=0.375)` | `+2.50pp`[-3.35,+8.35], $p=0.3752$($n=15$); 输 `mid_bad +4.03pp` | `metrics_stage3*.json` | 是 |
| 3D `H2` `x1`/MLP/Chk | `+6.5pp(0.0155)`/`+2.4`/`+0.3pp` | `x1 +6.53pp`(单任务 $p>0.15$); `+2.36`/`+0.28pp` | 同上 `raw_records` | 是 |
| 3D `H1` `Can+Sq` `sep` | `62.3→67.9%(+5.6pp, p=0.0471)` | `+5.63pp`[+0.09,+11.16], $p=0.04705$($n=10$) | `metrics_stage3b_h1_*.json` | 是 |
| 全3D 46组(`H2+H1`) | 未合并 | `mlp +1.54pp`; `chk -0.45pp`; `sep +4.30pp(0.0037)` | 17份 S3 `raw_records` | 补核 |
| 3D `H2` 选模($\rho$) | `All26 drg_lin +0.268`, `MLP +0.620` | **去 `iso_jac`: `All24 +0.044`(`Can -0.639`); `MLP6 -0.215`(< `+jac_norm +0.333`)** | 同 `H2` JSON | **否** |
| S4b `P72` RGB | `88.33→89.17%(+0.84pp, 40N -10pp)` | **无 JSON 可复算** | `metrics_stage4_*.json`(缺) | **否** |

#### 二、源码行号与 `FALS-04`

1. **基线/稻草人**：同架构 LR(`3e-4`)、epoch、EMA(`0.995`) 对称（`ours` 多采 `256` 对）。`mlp_iso_jac`（`run_pilot.py:629-633`, `run_stage2_velocity_ctrc.py:974-978`, `run_stage3_robomimic_3d.py:538,597-602`）重罚未归一 Frobenius 平方和（未扫小 $\lambda$），致 `NomSR` 瘫至 `0–27.1%`，虚撑 `DRG`。
2. **S3 缺陷**（`run_stage3_robomimic_3d.py`）：`L365-372` `race_exact` 丢 S2(`L807-819`) soft-min 与 `cumprod` 改为逐帧均值；`L293-295` k-NN 未屏蔽同轨；`L340-347,392-425,633` Flow 用 EMA+`M=6`（`jac_norm` 用 `z=0,4步`），闭环用 `M=1,10步`（`robomimic_vec_env.py:252`），MLP/Chunk 无 EMA。
3. **Seed/截断/特权**：`robomimic_vec_env.py:47-52,128,231` 每局独立种子，26 JSON 零重复；`max_steps`(`250/400`) 对称；S3 用特权 `object-state`，`PertSR` 为动作噪+阵风（`L18,261-271`）。S4b `run_stage4_visuomotor_extforce.py:540,543,585,675` 罚全 8 步、`x1` 设 `t=1`、训练集固定且未完 5 seed 不写盘。
4. **`FALS-04`**：依 `iso_jac` 与 `mid_naive` 导出 Prop.1，但 3D `H2` 中 `mid_bad(+4.03pp)` 反超 `sep(+2.50pp)`。

#### 三、Veto-1 与撞车核验

- **Veto-1**：缺 1 行输入加噪（`obs+σε`）；去 `iso_jac` 后 `DRG` 输 `neg_omn` 与 `+jac_norm`。
- **检索词**：`flow matching normal component manifold restoring`、`tangent normal decomposition flow matching`、`site:openreview.net flow matching contraction`、`rollout-free checkpoint selection imitation learning`
- **撞车核验**：`2609.35454`(**MSFM**, ✅API, 高)：切向+法向收缩，Push-T(`74→82%`) 与 Square(`60→72%`) 实证；`2601.01003`(**CDPs**, ICLR'26 ✅API, 高)：采样 Jacobian 收缩，配 `CDIP(2412.07544✅)`、`VeCoR(2511.18942✅)`；`2611.05838`(**RACE**, ✅API, 高)：k-NN 校准+累积评分选模，配 `2611.00283✅`、`2611.01565✅`。

#### 四、终裁与指控复核

- **终裁**：🔴 **`CONFIRMED_DEAD`**（`high`）。3D 主表不显著且正统版输错项，`P72` 仅 `+0.84pp` 缺 JSON，选模靠稻草人且输 `+jac_norm`，双柱遭 2026 顶会包夹，非 Bug 冤杀且无可挽救。
- **指控复核**：`sep +2.5pp n.s.`、`mid_bad` 反超、`Can DRG -0.64`、`P72` 缺 JSON 与撞车全成立。**新发现**：有痕算力 `16.32h`(非 `34h`)；`H1 p=0.047` 靠去 `Lift`；S3 `race_exact` 丢 `cumprod`、k-NN 未屏蔽同轨、Flow `M=6`/EMA 失配及 `MLP-6` `trs_cos` 为负。

#### 审计 2 补充（VAL-01）

- `run_stage3_robomimic_3d.py:L366` 一带的 `race_exact` 删掉了 RACE 的死区 / 累积项；`run_stage4_visuomotor_extforce.py:L542` 在 `t_c=1` 处有奇异点。
- `summary_stage3b_h1_5seeds.md:L5` 声称已剔除 `mlp_iso_jac`，但 `metrics_stage3b_h1_*.json` 的 `raw_records` 里每个 seed 仍保留 2 个 `mlp_iso_jac` checkpoint，只是没出现在 Markdown 汇总表里。
- P72 真 RGB 结果（+0.84 pp / EEF40N −10.0 pp）仓内没有任何 JSON，只存在于 `VAL01_FINAL_CLOSURE_REPORT.md:L35-48` 的文字里。


---

### VAL-02 · 潜噪声雅可比瓶颈零空间坍缩与 NSCS 自校准

- **课题一句话**：诊断预训练 Diffusion/Flow 策略在狭窄接触瓶颈处潜-动雅可比 $J_z(s)=\partial G_\theta(z;s)/\partial z$ 发生相位依赖的各向异性秩坍缩，并提出在线协方差特征分解零空间互补探索/残差 RL（`NSCS`）以突破 `Best-of-N` 与 `DSRL` 天花板、同时保护自由空间多模态先验。
- **台账原状态**：`docs/ideas/master_idea_ledger.json` 为 `FALSIFIED_STOPPED` / `STOPPED_CLEANLY`（`evidence_level: L0_FALSIFIED`，`sac_verdict: ⛔ L0 彻底止损`，归档 `FALS-14`）；同源设计/特征教训另归档 `FALS-05`。

---

#### 一、宣称指标 vs 原始 JSON 亲手重算值（全量 9 个 JSON 核验）

用单进程 Python 从 `experiments/exp02_latent_bottleneck_collapse/` 全部 9 个原始 JSON 的 `raw` / `runs` / `part_a_spectra` / `part_b_online_rl` 字段逐条复算（注：全仓标准差均使用总体标准差 `ddof=0`）：

| 阶段 / 指标 | 宣称值（出处） | 亲手重算值 | JSON 路径 + key | 一致性 |
|---|---|---|---|---|
| **Stage 1** 2D 标称 SR & 坍缩倍比 | `82.8%`; `Ctrl_Y ↓15.5×`, `X/Y ↑12.3×` (`results/summary.md:L7,L13`) | `0.8281` (`[0.7812, 0.8828, 0.8203]`); `Ctrl_Y` `0.0603→0.0039` (`15.56×`), `X/Y` `0.4527→5.5506` (`12.26×`) | `results/metrics.json` `raw.spectra` | 一致 |
| **Stage 1** Oracle `shift=0.075` | `BoN 0.0%`, `DSRL 0.0%`, `Iso 91.4±1.3%`, `NSCS 88.3±2.2%` (`summary.md:L40-44`) | `BoN 0.00%`, `DSRL 0.00%`, `Iso 91.41±1.28%`, `NSCS 88.28±2.21%` (`inj_free=0.577 vs slot=0.585`) | `results/metrics.json` `raw.methods` | 一致 |
| **Stage 2** 带噪 TTS（被省略） | `summary_stage2.md` **未披露** Stage 2 Battle A | 4 档噪声 `nscs_spatial_ours` **全输** `iso_action_noise`：`0.00%/27.86%/47.40%/52.60%` vs `0.52%/30.99%/50.78%/54.69%` | `results_stage2/metrics_stage2.json` `raw.noisy_tts` | 漏报反例 |
| **Stage 2** 2D 在线 PPO (`H=4,k=2`) | `DSRL 0%`, `ResiP 66.4±47.0%`, `NSCS 80.7±11.0%` (`summary_stage2.md:L56-58`) | `DSRL 0.00%`, `ResiP 66.41±46.96%` (`[1.0, 0.9922, 0.0]`), `NSCS 80.73±10.98%`; 但训练撞障率 `NSCS 22.74% > ResiP 9.30%` | `results_stage2/metrics_stage2.json` `raw.online_rl` | 一致（略不利项） |
| **Stage 2b** 带噪 TTS (`H=6,k=4`) | `σ_v=0/0.35/0.7/1.1`: `NSCS 62.2/69.3/76.0/77.3%` vs `Iso 12.5/48.7/65.6/69.5%` (`summary_stage2.md:L32-35`) | `NSCS 62.24/69.27/76.04/77.34%` vs `Iso 12.50/48.70/65.62/69.53%`（`Iso` 随噪声增大从 `12.5%` 反升至 `69.5%`） | `results_stage2/metrics_stage2b_calibrated.json` `raw.noisy_tts` | 一致 |
| **Stage 2b** 2D 在线 PPO (`H=6,k=4`) | `DSRL 0%`, `ResiP 99.7±0.4% (upper 0%)`, `NSCS 89.6±5.2% (upper 49.2%)` (`summary_stage2.md:L48-51`) | `DSRL 0.00%`, `ResiP 99.74±0.37%` (`train_obs_crash 6.99%`), `NSCS 89.58±5.16%` (`train_obs_crash 11.51%`, `upper 49.15%`) | `results_stage2/metrics_stage2b_calibrated.json` `raw.online_rl` | 一致 |
| **Stage 2b** 6-DoF 36D 坍缩谱 | `Ctrl_YZ ↓2.90×`, `Ctrl_Rot ↓2.94×`, `eRank6 1.61→3.14→3.70` (`summary_stage2.md:L74-76`) | `Ctrl_YZ 2.89×`, `Ctrl_Rot 2.95×`, `eRank6 1.61→3.14→3.70` (**瓶颈有效秩不降反升**，且 `nom_6d_sr=44.79%`) | `results_stage2/metrics_stage2b_calibrated.json` `raw.spec_6dof` | 一致 |
| **Stage 3 (4090-A)** 3D 谱 + PPO | `Can Ctrl_XY ↓1.76×`; `Square eRank 2.82`, `svMax/Min 21.69 (+51%)`; PPO `9.4%/18.8%/9.4%` (`summary_stage3.md:L19-45`) | `Can` `1.76×`（但 `phase3_free_transport` `eRank=2.51 < phase2 2.82`、`Z/XY=1.79 > 1.37`）；`Square` `14.36→21.69 (+51.03%)`；PPO `0.09375/0.1875/0.09375` | `results_stage3/metrics_stage3_robomimic_3d.json` `part_a_spectra`, `part_b_online_rl` | 一致 |
| **Stage 3b (L40S)** 复跑谱 + PPO | 未单列报告；`FALS-14` 引“条件数缩水至 `+19.8%`” | `Square p2→p4` `14.5325→17.3966 (+19.71%)`; `Can p3` 仍最低 `eRank=2.52`; PPO (`40 iters`, `frozen 21.88%`): `dsrl 25.0%/resip 25.0%/nscs 31.25%` (`n=32`) | `results_stage3/metrics_stage3b_l40s_nscs.json` `part_a_spectra`, `part_b_online_rl` | 一致 |
| **Stage 3b SAC v1** (`2 seeds`) | `Can`: `dsrl 39.1/resip 35.9/nscs 25.0%`; `Square`: `15.6/21.9/10.9%` (`summary_sac_*_3d.md`) | `Can`: `39.06/35.94/25.00%`; `Square`: `15.62/21.87/10.94%`（`ddof=1` 方差更大） | `results_stage3/metrics_sac_{can,square}_3d.json` `runs` | 一致 |
| **Stage 3b SAC v2** (`3 seeds`) | `Can`: `dsrl 60.4/resip 72.9/nscs 55.2%` vs `frozen 64.6%`; `Square`: `36.5/38.5/34.4%` vs `31.2%` (`summary_sac_*_v2_3d.md`, `FALS-14`) | `Can`: `60.42±18.46% / 72.91±5.31% / 55.21±10.31%` (`nscs -9.37 pp` vs frozen); `Square`: `36.46±5.31% / 38.54±2.94% / 34.37±5.10%` | `results_stage3/metrics_sac_{can,square}_v2_3d.json` `runs` | 一致 |

---

#### 二、关键源码行号核查：真 3D SAC 败北是实现问题还是物理机制问题？

逐行核查全部 5 个实验脚本后，结论是**“严重实现失真与物理机制局限双重叠加”**：

1. **严重实现 Bug / 与方法定义违背（`run_stage3b_sac_3d.py` 精确行号实锤）**：
   - **核心算子被偷换（`G2` 违背，无特征分解也无零空间投影）**：Stage 1/2/2b/3 PPO（`run_pilot.py:L455-463`、`run_stage2_online_rl_nscs.py:L236-240`、`run_stage2b_calibrated_nscs.py:L246-251`、`run_stage3_robomimic_3d_nscs.py:L268-272`）中，`NSCS` 的核心定义为用 $M=12\text{–}16$ 个样本协方差做特征分解 `torch.linalg.eigh(cov)`，构造 $6\times 6$ 各向异性投影矩阵 $P_\perp(s)=V\mathrm{diag}(g_i)V^\top$ 仅作用于 6D 位姿残差。但 `run_stage3b_sac_3d.py:L135-145, L174-179` **完全删除了 `eigh` 与 $P_\perp(s)$**，仅用 $K=4$ 个样本对前 6 维均值标准差 `spread = ac[:,:,0,:6].std(dim=1).mean(dim=-1, keepdim=True)` 计算一个**各向同性标量门控** `gate ∈ (0,1)`，并乘到包含二值夹爪第 7 维的整个 `7D` 残差上！`summary_stage3.md:L33` 刚论证“3D `Square` 坍缩发生在旋转 6D 子空间，必须用 SO(3) 不变特征分解投影”，Stage 3b 却退化成标量开关。
   - **63D 动作空间爆炸 + 过早高 UTD 更新 + 不对称 L2 惩罚导致首轮崩零**：Stage 2/2b/3 PPO 的 `nscs_rl_ours` 均随机采样 `z0 ~ N(0,I)`，仅学习 2D/6D 残差（`run_stage3_robomimic_3d_nscs.py:L390, L444`）；而 `run_stage3b_sac_3d.py:L264` 强行让 `nscs_sac_ours` 同时学 `56D z0 + 7D delta = 63D`（对比 `resip_sac` 仅 `7D` 且 `z0=0`、`dsrl_sac` `56D`）。同时 `L330` 在 `buf.size >= 512`（约 10–16 条未完整回合）即启动 `n_grad=40`（`UTD=10`）梯度更新，且 `L346` 信任域正则 `+ 0.02 * (pa ** 2).mean()` 对动作维取均值，使每维正则强度在 `63D nscs`（`0.02/63`）与 `56D dsrl`（`0.02/56`）上比 `7D resip`（`0.02/7`）弱 **8×–9×**！证据直观写在 `metrics_sac_*_v2_3d.json` 首个评估点（`chunks≈800–1300`）：`resip_sac` 仍稳在 `59.4%/40.6%/12.5%`（Can）与 `28.1%/34.4%/37.5%`（Square），而 `dsrl_sac` 瞬间崩至 `6.2%/31.2%/12.5%`，`nscs_sac_ours` 更是崩至 **`0.0%/3.1%/6.2%`**（Can）与 **`6.2%/0.0%/3.1%`**（Square），随后整轮 32k 步预算都在爬回起点。（注：`L74-75` 的 `logp` 正确使用 `.sum(dim=-1)`，且 `L276` 用 `alpha_fixed = 0.005 / max(act_dim/7, 1)` 已修正 v1 自动熵调崩问题，并非 `.mean()` KL Bug。）
   - **`tau` 校准失效 + 观测偏移残缺**：`run_stage3b_sac_3d.py:L380-386` 未设随机种子仅在 `t=0` 复位态（非瓶颈态）取 `tau = 0.85 * median(spread)`，导致跨次运行漂移（Can `0.415→0.486`、Square `0.326→0.382`），且 `t=0` 门控即开至 `sigmoid(-0.706) ≈ 0.33` 无法在自由空间关门；`L190-191` 仅偏移物体世界坐标 `0:2` 而漏偏 `object-to-eef` 相对坐标 `7:9`（对比 `run_stage3_robomimic_3d_nscs.py:L328-331`），把 Square 零样本从 `12.5%/21.9%` 拉高到 `31.25%`；`L157` 实际 `z_scale=1.8` 也与文档 `L10` 写的 `[-2, 2]` 不一致。此外，实验仅跑 `total_chunks=8000`（`32,000` 步，约 `100–160` 回合）且每次评估仅 `n_eval=32`（单局即 `3.125 pp`，二项标准误约 `8.8 pp`），`Can/Square` 的 `seed 2` 末点仍在爬升；所有 JSON 中的标准差亦统一按总体方差 `ddof=0` 汇报（在 `n=2/3` 种子下比样本标准差 `ddof=1` 偏小 `1.22×–1.41×`，如 `Can v2` 实为 `±22.61% / ±6.51% / ±12.63%`）。

2. **真实物理与机制层面的硬伤（并非“修好 Bug 就能赢”）**：
   - **真 `eigh` 投影版在 3D 同样未胜出**：`run_stage3_robomimic_3d_nscs.py:L255-272, L389-397` 完整实现了 6×6 `eigh` 投影 $P_\perp(s)$（6D 残差 + 随机 `z0`），在 3D `Square` 25 轮 PPO 仍跌至 `9.4%`（低于 `frozen 12.5%` 与 `resip 18.8%`），L40S 40 轮复跑也仅 `31.25%`（`10/32` vs `ResiP 8/32`，`p≈0.77` 无显著性），且每控制步须额外跑 `12×` 10 步 Flow ODE。
   - **真实 3D 瓶颈谱坍缩微弱且不具阶段选择性**：在真 3D `Can`（`metrics_stage3_robomimic_3d.json` & `metrics_stage3b_l40s_nscs.json`）中，自由搬运 `phase3_free_transport` 的 `eRank`（`2.51/2.52`）**低于**抓取瓶颈 `phase2`（`2.82/2.81`），各向异性 `Z/XY`（`1.79/1.80`）**高于** `phase2`（`1.37/1.23`），意味着按低方差开残差门控会在自由搬运期误开启。`Square` 条件数跳变复跑亦从 `+51.0%` 缩水至 `+19.7%`；Stage 2b 的 6-DoF 合成实验 `eRank6` 甚至在瓶颈期从 `1.61` **反升**至 `3.70`，且基座自身标称成功率仅 `44.79%`。
   - **外参偏移下限制自由空间更新本身适得其反**：真实相机外参偏移 `(2.5cm, -2.0cm)` 贯穿接近/抓取/搬运/插入全过程，阻断非零空间修正反而妨碍策略纠偏；即使在 Stage 2b 2D 中，`nscs_rl_ours` 仅保住了人工设定的 50/50 绕障对称性（`upper 49.2%` vs `0%`），在真实成功率（`89.6% vs 99.7%`）与训练期撞障率（`11.51% vs 6.99%`）均输给全空间残差 `ResiP`；而在真实操作任务中并不存在需要刻意维持 `50/50` 对称绕障的奖励目标。

---

#### 三、平凡基线（Veto-1）核查与 FALS-05 关系

- **Veto-1（≤10 行全空间残差 `ResiP` / `iso_action_noise`）**：代码已实测内置。在 `ResiP`（无需 `M=12..16` 次协方差采样与特征分解的极简 7D 残差）面前，`NSCS` 在 Stage 2b 2D PPO（`89.6% vs 99.7%`）、Stage 3 3D PPO（`9.4% vs 18.8%`）和 Stage 3b 3D SAC（Can `55.2% vs 72.9%`，Square `34.4% vs 38.5%`）全面败退或持平，推理还慢 `13×–17×`。TTS 线中，`iso_action_noise` 在 Stage 1（`91.4% vs 88.3%`）及 Stage 2（4/4 噪声档）均胜过 `NSCS`，仅在 Stage 2b 靠人工设置 `obs_blind_margin=0.045` 把无噪验证器感知半径从 `0.185` 缩小到 `0.140` 诱发擦障陷阱才反超（加噪 `σ_v=1.1` 后 `iso` 反而从 `12.5%` 涨回 `69.5%` 印证了该人造盲区效应）。
- **与 `FALS-05` 关系**：`FALS-05`（Stage 1/2 早期内部教训）仅揭示了 **2D 玩具内**的两个局部陷阱——无噪 Oracle 替 `iso_action_noise` 兜底掩盖 `87.5%` 撞障，以及向观测塞入 `prev_vel` 触发因果惯性捷径令 2D 标称 SR 从 `82.8%` 暴跌至 `28.9%`（`run_stage2b_calibrated_nscs.py:L7-9` 已切回纯位姿 `H=6,k=4` 规避）。真正宣判 `VAL-02` 死刑的是后续真实 3D 表现与外部撞车（`FALS-14` + `PSS/RFS`）。

---

#### 四、独立联网撞车核验

| 编号 / 来源 | 标题 | arXiv API 核实 | 重叠度 | 核验说明 |
|---|---|---|---|---|
| `arXiv:2609.33765` | *Principal Steering Subspaces for Online Adaptation of Frozen Generative Robot Policies* (`PSS`, 2026-09) | **是** | **High** | 同测 RoboMimic 扩散/流策略、同用前向查询响应谱揭示高度各向异性浓度并构造低维子空间给 SAC；但 `PSS` **选主方向控制、随机重采零空间补集**，且在 Diffusion-Square 消融证实主方向显著优于最低响应方向。 |
| `arXiv:2602.01789` | *RFS: Reinforcement Learning with Residual Flow Steering for Dexterous Manipulation* (ICLR 2026) | **是** | **High** | 在线 RL 联合优化冻结流策略的潜噪声转向与动作空间残差（直接覆盖 Stage 3b `[z_steer, res_delta]` 混合架构）。 |
| `OpenReview:DbBD2aT1OG` | *Unified Latent Steering and Residual Refinement for Online Improvement of Diffusion Policy Models* (`USR`) | OpenReview 在线核实 | **High** | 同期独立提出轻量 actor 联合输出潜噪声转向与动作残差以突破原示范支撑域。 |
| `arXiv:2611.27338` | *Latent Jacobian Steer: Eliciting Contact-Rich Out-of-Distribution Behaviors from Pretrained Humanoid Controllers* (2026-11) | **是** | **Medium-High** | 明确利用策略雅可比耦合动作空间微扰与潜空间转向以激发接触丰富 OOD 行为。 |
| `arXiv:2506.15799` | *Steering Your Diffusion Policy with Latent Space Reinforcement Learning* (`DSRL`, CoRL 2025 Oral) | **是** | **基线** | 原文确已提及浓缩动作分布下可转向性定量刻画问题（对应 `summary_stage2.md:L16` 所引），为潜空间 RL 基准线。 |
| `arXiv:2407.16677` | *From Imitation to Refinement -- Residual RL for Precise Assembly* (`ResiP`) | **是** | **Veto-1 基线** | 冻结 action-chunk BC/Diffusion 策略 + 稀疏奖励闭环残差 RL，真 3D 全面压制 `NSCS`。 |
| `arXiv:2506.17811` | *RoboMonkey* | **是** | **基线** | 动作采样式测试时缩放 + VLM 验证器基线。 |
| `arXiv:2606.01151` / `2609.11270` / `2606.13675` / `2609.21220` | `LP-DS` / `DLSRL` / `FRS` / `INSPO` | **均已 API 核实** | **Medium** | 2026 年潜空间 trust-region / 中间隐层 / 流反转 / 约束轨迹优化全面合围赛道。 |

> **实际使用检索词**：`"latent noise space RL diffusion policy steering Jacobian rank collapse"`；`"noise-space policy optimization null space"`；`"Principal Steering Subspaces"` / `"2609.33765"`；`"RFS: Reinforcement Learning with Residual Flow Steering"`；`"Unified Latent Steering and Residual Refinement"`；`"Latent Jacobian Steer"`；`site:openreview.net "latent" "steering" "diffusion" "subspace" OR "null space" OR "Jacobian"`。

---

#### 五、终裁档位与此前控方指控复核

- **终裁档位**：🔴 **`CONFIRMED_DEAD`**（置信度 `high`）。
- **为什么不判 `MISKILLED_BY_BUG`**：尽管我们发现了 `run_stage3b_sac_3d.py` 中确凿的 4 项实现缺陷（`L135-145` 丢弃 `eigh` 投影改用标量门控并误门夹爪、`L264/L330/L346` 63D 维度爆炸 + 512 样本即高 UTD 更新 + `.mean()` 9× 弱化正则、`L380-386` 未设种 `t=0` 校准 `tau`、`L190-191` 漏移相对坐标），但判定 `MISKILLED_BY_BUG` 要求**“点子未撞车且物理逻辑成立”**。本课题同时不满足这两条：① 已遭 `PSS (2609.33765)`、`RFS (2602.01789)`、`USR`、`LJS (2611.27338)` 密集围剿撞车，且 `PSS` 证实主方向优于最低响应方向；② 真实 3D 真 `eigh` 版 PPO（`run_stage3_robomimic_3d_nscs.py`）同样未赢过 `ResiP`，3D `Can` 自由搬运期反而比抓取瓶颈更坍缩，外参偏移下全空间 `ResiP` 既更快又更强。无可剥离未撞车子模块可供 `SALVAGE_TO_ROBOTICS`。
- **对此前控方指控的独立复核**：
  1. **`FALS-14` 底线结论成立，但归因不完整**：9 个 JSON 数字 100% 实锤；但 `FALS-14` 归因“额外零空间门控抑制更新”忽略了 `run_stage3b_sac_3d.py` **根本没实现零空间投影且把维度扩到 63D** 这一直接代码根因。
  2. **外部 triage 对 `PSS (2609.33765)` 的指控方向需精修**：`PSS` 确与诊断/光谱基部分高度撞车，但算法策略与 `NSCS` 恰好相反（主方向 vs 零空间），其杀伤力在于**用 RoboMimic-Square 消融反证了最小响应子空间不如主子空间**。
  3. **关联条目引用的 `FALS-31`（300M 全参坍缩）对本线不成立**：`VAL-02` 冻结基座流模型仅训轻量化 MLP，`resip_sac` 在同配置拿到 `72.9%`，并非 `FALS-31` 现象，属邻近报告过度外推。

#### 审计 2 补充（VAL-02）

- `run_stage3b_sac_3d.py:L139,L190,L264`：相对坐标 `f[:, 7:9]` 没随状态更新；`K=4` 门控没有设种子，且是非马尔可夫的。和审计 1 发现的 `L135-145` 标量门控替换 `eigh` 投影是同一份脚本里的不同问题；两边都认为修掉后仍会输给 `ResiP`。


---

### VLA-02 · Ada-RTC / Flow-Stitch（1-VJP 异步流动作块拼接）

- **课题一句话**：主张将流匹配 VLA（$\pi_{0.5}$ 3.3B / SmolVLA 0.45B）的异步测试时前缀引导（PI-RTC）从全步 10-VJP 缩减为“仅在最大噪声步 $\tau=1$ 做 1 步 VJP（`Sparse-VJP-1`）或 0-VJP 分歧门控混合（`Ada-Blend`）+ 分歧自适应执行视野（`Adaptive-H`）”，以消除挂钟延迟量化悬崖。
- **台账原状态**：`RED_TEAM_KILLED / L0_STOPPED`（2026-12-13 双路红队撤稿，记为 `FALS-33`；原 ICML 2027 封版快照位于 `ideas/idea02_adartc/manuscript_icml2027_official/main.tex`）。

---

#### 一、宣称指标 vs 原始 JSON 亲手重算值

对 `ideas/idea02_adartc/` 下全部 **150 份 JSON**（`results_p71_audit/` 24 份、`results_4suites_fair/` 45 份、`results/` 80 份及 `verified_vla02_stats.json` 1 份）批量重算后确认：L40S FP32 主表（67 组评估共 2,010 局，全为 `seed=7`、`ep_idx∈{0,1,2}` 仅占官方 50 个初始态的 6%，`total_starvation_steps=0`，全部 740 局失败均因撞满 `max_steps` 超时）的汇总数字与 `verified_vla02_stats.json` 表面一致，但在步数上限截断、超参配置、消融定义、跨卡混比及 RTX 5090 隐匿反例上存在严重失真：

| 指标 | 宣称值（出处） | 原始 JSON 重算值 | JSON 路径 + key | 是否一致 |
|---|---|---|---|---|
| 20Hz Pooled (`n=240`) Ours vs PI-RTC / Vanilla | 72.1% vs 30.8% / 62.1%; p=1.08e-22 / 3.16e-3 (`L244-246,L287-288`) | 72.08% (173/240) vs 30.83% (108W/9L p=1.083e-22) / 62.08% (43W/19L p=3.156e-3) | `p71_*_20hz_*` + `p7{5,6}_*_20hz_*` | 数字一致（协议含硬伤） |
| 10Hz Pooled (`n=240`) Ours vs PI-RTC / Vanilla | 79.2% vs 60.4% / 72.1%; p=3.74e-8 / 0.0241 (`L263-265,L295-296`) | 79.17% (190/240) vs 60.42% (57W/12L p=3.742e-8) / 72.08% (34W/17L p=0.0241) | `p71_*_10hz_*` + `p7{5,6}_*_10hz_*` | 数字一致（协议含硬伤） |
| SmolVLA 20Hz `Ada-Blend` vs Vanilla | 67.5% vs 66.7%, +0.8pp, p=1.000 (`L240-241,L286`) | 67.50% vs 66.67%, 12W/11L, p=1.000, CI [-5.83, +8.33]pp（Object 与 Long-10 均输） | `p71_smol_20hz_*` + `p76_smol_*_20hz_*` | 一致（无统计增益） |
| SmolVLA 10Hz `Ada-Blend` vs Vanilla / PI-RTC | 68.3% vs 58.3% (Holm 0.143) / 60.8% (Holm 0.366) (`L256-258,L293-294`) | 68.33% (82/120) vs 58.33% (Holm=0.1428) / 60.83% (Holm=0.3662) | `p71_smol_10hz_*` + `p76_smol_*_10hz_*` | 一致（Holm 不显著） |
| Spatial `max_steps=220` 下 $\pi_{0.5}$ 20Hz `SVJP-1` | 声明上限 220，Spatial 20Hz SR 83.3% (25/30) (`L212,L236,L349`) | 实跑 `max_steps=280`；按 220 截断降至 **73.33% (22/30)**（-10.0pp）；4 套件降至 **74.17%** vs Vanilla 56.67% | `p71_pi05_20hz_*.json` (`max_steps`, `steps`) | **不一致** |
| SmolVLA `s_max` & `PI-RTC` tracker | `(s_min, s_max)=(6, 14)` (`L182,L441`)；`ceil(p75)` (`L118`) | 全部 36 份 L40S SmolVLA 实为 `(6, 10)`；代码实为 **`ceil(p90)`** | `p71_smol_*`, `p76_*`; `eval_async_rtc.py:L190` | **不一致** |
| `Id-Jac` 消融 (`zero backward graph`) | 声称零反向图，Pi0.5 86.7% / SmolVLA 53.3% (`L343,L378,L391`) | 实跑 `vjp_steps=1, late_zo_gain=1.0`，VRAM 同 `SVJP-1`，耗时 296.7 / 284.4 ms | `p71_{pi05,smol}_10hz_svjp1_idjac_f0.json` | **不一致** |
| 5-call 开销探针 ($\rho_1, \Delta\hat{d}_1$) | 测 `t0, t1, \rho_1, \Delta\hat{d}_1` 并自动路由 (`L86,L189,L445`) | 仅存 `M_mean=0.0443/0.1005, M_std=0.0147/0.0306`，**无 `t0/t1/\rho_1`** | `p71_5call_probe_{pi05,smolvla}.json` | **不一致** |
| Spatial 20Hz `f=2 -> f=0` (50.0% -> 83.3%) | 称禁用 `f=2` 从 50.0% 提至 83.3% (`L379`) | L40S 无该组；50.0% 来自 **RTX 5090** (`311.8ms, d=7.00`)，83.3% 来自 **L40S** (`294.9ms, d=6.08`) | `pi05_sp_wc20hz_sparsevjp1_30` vs `p71_pi05_20hz_svjp1_f0` | **跨 GPU 混比** |
| RTX 5090 SmolVLA `TE` vs `Ada-Blend` | App C.1 仅报 TE 10Hz 68.3%，隐去同切片 `Ada-Blend` 与 20Hz (`L507`) | 5090 10Hz (`ep<=2, n=120`) TE **68.33%** > 66.67%；`n=160` **70.62%** > 69.38%；20Hz TE **63.33%** > **46.67%** | `results/w{4,6..10}*_{te,adablend,ada_blend}_*.json` | **隐匿反例** |
| RTX 5090 $\pi_{0.5}$ `Fixed-H` & 3-Seed | App C.3/C.4 仅报 FixH 73.3% 与 3-seed 86.7%±5.4% (`L509-510`) | 同机 `Vanilla(H=10)` Goal+Obj 高达 **93.3%**（超 FixH +20pp）；3-seed `Vanilla` 85.56%（seed=42 反超） | `results/pi05_{goal,obj}_wc10hz_*` & `s*_*.json` | **隐匿配对基线** |

---

#### 二、关键源码行号核查（G1 / G2 / G8 / G10 / G12）

1. **论文方法、超参、消融与实际运行代码的 6 处直接脱节（G1 / G2）**：
   - **Eq. (5) `Ada-Blend` 抄自已废弃分支**：`main.tex:L168-174` 与 Table 4（`L443`）将 `Ada-Blend` 写成两块重叠 $L_2$ 散度混合 $\gamma_j = \exp(-\max(0, D - 0.35)/\tau_c)\exp(-0.12 j)$（且未给出 $\tau_c$ 取值）。逐行检索全部代码，常数 `0.35` 与 `0.12` 仅出现于早期 RTX 5090 废弃分支 `ada_rtc_v2` 的 `consensus_blend` 中（`eval_async_rtc.py:L838-848`，在 `eval_async_rtc_pi05.py` 中根本不存在该分支）。L40S 实跑 `ada_blend`（`eval_async_rtc.py:L374-400, L898-927`；`eval_async_rtc_pi05.py:L378-401, L690-711`）实际是 **3-chunk 短窗 ACT Temporal Ensembling**（`blend_max_chunks=3, te_k=0.08, blend_div_boost=1.5`）叠 **3 步余弦进入斜坡**（`blend_ramp_steps=3`）加第 6 维夹爪强制覆写，散度 $D$ 则是步 0（$\tau=1.0$）单步预测 `x0_free` 在 `[d_med, d_med+6)` 上的归一化 RMSE。
   - **Eq. (4) 羽化公式不符**：`main.tex:L162-164` 写线性权重 $(j+1)/(F+1)$ 从 `new[j]` 起混合；`eval_async_rtc.py:L855-857` 与 `eval_async_rtc_pi05.py:L653-655` 实际执行**余弦权重** `0.5*(1 - cos(pi*(j+1)/(F+1)))` 且从 `new[d_act + j]` 起混合。
   - **`Id-Jac` 实为 `vjp_steps=1`**：`main.tex:L378, L391` 宣称 `Id-Jac` 替换反向 VJP 为零反向图恒等代理，但 `run_p71_fair_pirtc_audit.py:L110, L220` 均以 `method="sparse_vjp", vjp_steps=1, late_zo_gain=1.0` 调用，在 `eval_async_rtc_pi05.py:L418-455` 第 0 步仍完整触发 `requires_grad_(True)` 与 `torch.autograd.grad`（实测 VRAM 与耗时完全等同 `SVJP-1`）。真正零反传的 `vjp_steps=0` 从未运行。
   - **220 vs 280 步、`s_max` 14 vs 10、`p75` vs `p90`、5-call 探针**：`main.tex:L212` 声称 Spatial 官方步数上限 `220`，但 `run_p71_fair_pirtc_audit.py:L92, L204` 设为 `280`；按 220 截断后，$\pi_{0.5}$ Spatial 20Hz `SVJP-1` 降为 `73.3%`（-10.0pp），10Hz `PI-RTC` 降为 `40.0%`（-10.0pp）。`main.tex:L182, L441` 声称 SmolVLA 用 `s_max=14`，但 `run_p71:L94` 与 `run_p75:L72` 均设为 `10`。`main.tex:L118` 声称追踪器用 `ceil(p75)`，而 `eval_async_rtc.py:L190` 与 `eval_async_rtc_pi05.py:L218` 实际计算 `np.quantile(arr, 0.90)`（`ceil(p90)`）。`run_p71:L33-82` 的 5-call 探针仅以 `vanilla` 测了 5 次开环块间 RMSE `M`，未测 `t0/t1/\rho_1/\Delta\hat{d}_1`，且没有任何脚本读取探针自动路由（`verify_vla02_numbers.py:L166` 为事后硬编码，Table 4 `L445` 的 `+4.7%` / `+16.8%` 系全量 30 局均值反推）。

2. **基线不公平、$H-d$ 理论倒置与环境失真（G8 / G10 / G12）**：
   - **`PI-RTC` 软窗在 20Hz 被截成 1 步且分位数不对称**：`eval_async_rtc.py:L478-480` 与 `eval_async_rtc_pi05.py:L458-460` 将 `eff_h = min(max(d_fixed_hat + 1, exec_h_hint), valid_len)`（`exec_h_hint=10`）传入 `get_prefix_weights(d_use, eff_h, 50)`。结合 `LeRobot` 源码核查，该权重仅在 `[d_use, eff_h)` 施放软衰减；20Hz 下两模型 $\hat{d}\ge 10$（$\pi_{0.5}$ $\hat{d}=9.48$、SmolVLA $\hat{d}=12.50$），导致 `eff_h = d_fixed_hat + 1`，原论文及 `main.tex:L116` 声明的 $[\hat{d}, C-s)=[d,40)$ 软过渡窗被截成**仅 1 步** `[d, d+1)`（几乎退化为硬掩码）。且 `PI-RTC` 取保守上界 `d_hi = ceil(p90)`（`eval_async_rtc_pi05.py:L606`），而 `Flow-Stitch` 取折中值 `d_med = round(0.5*(d_lo + d_hi))`（`L405`）。
   - **`Vanilla` 锁死 `H=10` 与 `$H-d$` 物理意义倒置**：全部 150 份 JSON 中 `exec_horizon` 均固定为 `10`；`Vanilla` 锁死 `s_chosen=10`（`eval_async_rtc_pi05.py:L671`），而 `Flow-Stitch` 启用 `adaptive_horizon` 将 $H$ 缩至 `8.13–8.36`。逐行追踪主循环 `eval_async_rtc_pi05.py:L597-674`：旧块执行至 `req_t + d_k`，新块到达后在 `[req_t + d_k, req_t + H)` 执行 $H - d_k$ 步，于 `next_req_t = req_t + H` 触发下次请求并在等待期内继续执行同一块索引 `[H, H + d_{k+1})`；每块实际总执行长度为 $(H - d_k) + d_{k+1} \approx H$，**$H-d$ 实为“新块到达后到下次请求发出前的 GPU 空闲等待步数”**，并非“新鲜反应带宽”。Table 1 全部 4 组中 `Flow-Stitch` 的 $H-\hat{d}$ 均**小于** `Vanilla`（如 20Hz $\pi_{0.5}$ `1.98` vs `3.99`）却胜出，直接证伪了 `Prop. 3.2`（`main.tex:L142-145`）。另 `Prop. 3.1`（`L126-133`）将 Lipschitz 上界 $\tau L_v$ 在 $\tau=1$ 最大误写为速度场 Jacobian 算子范数 $\tau\|\partial_{A_\tau}v_\theta\|_{\mathrm{op}}$ 在 $\tau=1$ 最大（实际流场在分岔中段 $\tau\in(0,1)$ 往往远大于纯高斯端 $\tau=1$）。
   - **Eager FP32 人造悬崖与 10Hz 物理失真**：`eval_async_rtc_pi05.py:L7, L331` 禁止 BF16 并显式强制 `_attn_implementation="eager"`（SmolVLA 亦未启 BF16/SDPA/`torch.compile`），将无 VJP 基础耗时拖至 `282.3 ms` / `246.3 ms`、10-VJP 拖至 `446.4 ms` / `580.9 ms`；而“Simulated 10Hz”仅把延迟公式分母改为 `100 ms`，MuJoCo 物理 `control_freq` 仍为 `20.0 Hz`（`p71_5call_probe_*.json` 证实）。此外，`main.tex:L379` 混入 RTX 5090 `50.0%` 与 L40S `83.3%` 跨卡对比，Table 5 标题（`L459`）泄露 `verified_vla02_stats.json` 违背双盲（G13）。

---

#### 三、公平残余增益与平凡基线（Veto-1）核查

- **公平 `PI-RTC`（保留 `[d, C-s)` 软窗、同 `d_med` 追踪器、可调 `H`）对比**：检查全部 150 份 JSON，**没有任何一组跑过完整 `[d, C-s)=[d,40)` 软窗的 `PI-RTC`**，与 `FreeBar (2610.14997)` / `2612.10747` 亦**完全缺数据**。
- **剥除已知作弊/混杂后，现有 JSON 中的真实残余表现**：
  1. **SmolVLA（0.45B）净增益为零甚至落后原生 `TE`**：L40S 20Hz `Ada-Blend` 67.5% vs `Vanilla` 66.7%（+0.8pp, `p=1.000`）；10Hz 68.3% vs `Vanilla` 58.3%（Holm `p=0.143` 不显著）且 vs `PI-RTC` 60.8%（Holm `p=0.366` 不显著）；在 RTX 5090 上反输简单 ACT `TE`（10Hz `ep<=2` 66.7% vs 68.3%；20Hz Spatial 46.7% vs 63.3%）。强制跑 `SVJP-1` 在 20Hz 更跌至 43.3%（低于 Vanilla 16.7pp）。
  2. **$\pi_{0.5}$（3.3B）残余增量无法归因于 `1-VJP`**：L40S 10Hz `SVJP-1` 90.0% vs `Vanilla` 85.8% 不显著（`p=0.405`, Holm `0.810`, CI `[-3.3,+12.5]`）；5090 3-seed（`n=90`）`86.7%` 仅打平 `Vanilla 85.6%`；5090 Goal+Object 固定 `H=10`（`fixh`）时，`SVJP-1`（73.3%）反输同视野 `Vanilla (H=10)`（93.3%）高达 **-20.0 pp**；L40S 20Hz 虽胜 `Vanilla (H=10)` +19.2pp（220 步截断后为 **+17.5pp**：74.17% vs 56.67%），但物理 EEFJ 反劣化（0.583 vs 0.575 mm），且该增益与 `Adaptive-H`（$H=8.13$ vs $10.00$）完全混杂。
- **平凡基线（Veto-1）核查**：遍历全部 150 份 JSON，`args.exec_horizon` 唯一取值为 `{10}`，`args.method` 无任何 EMA 变体，**高频重规划 `h=3` 与 3 行 `Live-EMA` 均未跑过**（仅 `probe_smolvla_rtc.py:L200` 含 9 局 `replan_steps=[10,25,5]` 冒烟，无 `h=3` 与正式 JSON）。

---

#### 四、独立联网撞车核验

实际执行 Q1–Q4 共 8 条检索并经 `export.arxiv.org` API 逐一核验存在性：
- Q1（去壳算子）：`"flow matching" inpainting guidance "VJP" OR "Jacobian" single-step OR one-step`
- Q2（同模型+模块）：`"pi0.5" OR "SmolVLA" "real-time chunking" OR "action chunking" asynchronous VJP`；`"asynchronous action chunking" inpainting guidance flow matching VJP`
- Q3（头条改写/竞品）：`"real-time chunking" "training-free"`；`"FreeBar" "Barrier-Constrained Guidance" OR "2610.14997" OR "2612.10747"`；`"How Smooth Can Real-Time Action Chunking Be" "2612.10747" guidance methods Kinetix`
- Q4（OpenReview 与编译栈延迟）：`site:openreview.net "real-time chunking" OR "action chunking" asynchronous flow matching`；`"pi0.5" OR "pi0" OR "SmolVLA" inference latency ms bfloat16 OR "torch.compile" OR TensorRT`

| arXiv ID | 标题 | API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2610.14997` | FreeBar (CoRL'26): 障碍约束引导异步执行 | 是 | **高** | 免训练 0-VJP 闭式 CBF 约束替代 RTC VJP，单块耗时降 >45%，直击本文动机，未引用 |
| `2612.10747` | How Smooth Can Real-Time Action Chunking Be? (2026-12) | 是 | **高** | 对比 RTC 与 3 种无 Jacobian 方法 Pareto 前沿，证明含 Jacobian 的 RTC 严格劣势，未引用 |
| `2512.01031` | VLASH (2025-11): 未来状态感知异步 VLA | 是 | **高** | 免训练 0-VJP 未来状态前推异步推理，已于 $\pi_{0.5}$ 真机高频落地，未引用 |
| `2606.19774` | PAINT (CoRL'26): 前缀锚定初噪异步执行 | 是 | **高** | 免训练 0-VJP 后向 Euler 初噪筛选实现无梯度异步连续，未引用 |
| `2605.24433` | POTR (2026-05): 先验修正正交信任域 RTC | 是 | **高** | 同在 LIBERO + $\pi_{0.5}$ 上修正 RTC 权重并做正交信任域降抖动，未引用 |
| `2603.19199` | FASTER (2026-03): 重思流 VLA 实时反应 | 是 | **高** | 剖析 $\pi_{0.5}$ 真实 GPU 反应延迟（TTFA+horizon）并将近端动作压缩为 1 步，未引用 |
| `2604.04161` | AAC (CVPR'26): 推理期自适应动作分块 | 是 | **中高** | 免训练基于动作熵动态调整执行视野长度，抢先本文自适应视野，未引用 |
| `2609.00908` | Knowing When to Stop (2026-09): 交叉注意力截断 | 是 | **中高** | 同在 $\pi_{0.5}$ + LIBERO 上利用注意力熵做免训练自适应截断视野，未引用 |
| `2602.21445` | AutoHorizon (2026-02): VLA 自适应执行视野 | 是 | **中高** | 基于动作自注意力的免训练动态执行视野估计，未引用 |
| `2611.03103` | VLALagBench (2026-11): VLA 延迟敏感基准 | 是 | **中** | 系统刻画异步与同步推理延迟对成功率的影响规律 |
| `2603.07860` | Spin (2026-03): 稀疏调度扩散逆问题引导 | 是 | **中** | 纯扩散逆问题稀疏步无反传引导，去壳算子思路撞车 |
| `2405.17673` | Fast Samplers for Inverse Problems (NeurIPS'24) | 是 | **中** | 少步 $\Pi$GDM 逆问题加速先驱，未引用 |
| `2506.07339` | PI-RTC (NeurIPS'25): 动作分块流策略实时执行 | 是 | 基线 | 已引用，但代码在 20Hz 下将其软窗截断为仅 1 步 |
| `2408.17355` | BID (ICLR'25): 双向解码引导动作分块采样 | 是 | 相关基线 | 已引用，但全文所有实验均未实现对比 |

---

#### 五、面向 IROS/RSS 2027 系统论文的残余价值评估与终裁

- **标准编译栈（BF16 + SDPA + `torch.compile` / TensorRT）下 1-VJP 的真实系统价值**：检索文献表明，在 `bfloat16` + 编译优化/TensorRT-Edge-LLM 栈下，$\pi_0/\pi_{0.5}$ 单块推理可从 eager FP32 的 ~282 ms 压缩至 ~28–97 ms，10 步 VJP 的额外绝对延迟也从 ~164 ms 缩减至 ~15–50 ms。仅在“禁止重训、强制使用 $K=10$ 步、强制用 VJP inpainting 且控制频率 $\ge 30$–$50$ Hz”的极窄工况下，1-VJP 才可省下 1–2 个控制 tick。然而该窄缝已被两侧彻底封死：① 免训练 **0-VJP** 替代方案（`FreeBar` `2610.14997`、`PAINT` `2606.19774`、`VLASH` `2512.01031`）零反向图成本，且 `2612.10747` 实证 RTC Jacobian 项在成功率–平滑度前沿上**本就劣于** Jacobian-free 方法；② 少步推理（`FASTER` `2603.19199` 及同库 `VLA-06`）已将 $K=10$ 压缩为 1–2 步，直接抽干“10 步 VJP 悬崖”前提；③ 在 `VLA-02` 自身数据中，`1-VJP` 在 SmolVLA 负增益（43.3%）、在 $\pi_{0.5}$ 10Hz 不显著、在 5090 固定 `H=10` 反输 Vanilla 20 pp、在 L40S 20Hz EEFJ 劣于 Vanilla 且缺真机实验与未混杂 `Adaptive-H` 对照。
- **终裁档位**：**`CONFIRMED_DEAD`**（高置信度）。论文与代码 6 处核心脱节、基线软窗与 TE 失真、$H-d$ 物理定义倒置、无 `h=3`/`Live-EMA`/公平 PI-RTC 对照，叠加 `FreeBar / 2612.10747 / VLASH / PAINT / POTR / FASTER / AAC` 全方位撞车与标准编译栈下前提崩塌，已无足以改投 IROS/RSS 的独立未撞车净价值。

---

#### 六、对“此前控方指控”的独立复核

- **全部核实属实的指控**：Eq.5 来自废弃分支 `ada_rtc_v2`；`Id-Jac` 实跑 `vjp_steps=1`；Spatial 步数上限 220 实跑 280（截断后 $\pi_{0.5}$ 20Hz 降 10.0pp）；SmolVLA `s_max` 14 实为 10；tracker `p75` 实为 `p90`；Eq.4 线性实为余弦；5-call 探针未测 `t0/t1/\rho_1`；PI-RTC 20Hz 软窗被截成 1 步；`main.tex:L379` 跨 5090/L40S 混比；Table 5 泄露内部文件名；以及 `cross_analysis.md:L78` 原标“未复核”的 **$H-d$ 物理含义写反**（经 `eval_async_rtc_pi05.py:L597-674` 逐行验证，确为 GPU 空等步数，且被 Table 1 自身数据反证）。
- **精确修正/补充之处**：① 主表与 `verified_vla02_stats.json` 的算术汇总与 McNemar/Holm 数值本身无误，造假根源在于实验协议与代码逻辑不符；② App C.1（`L507`）实际披露了 5090 SmolVLA 10Hz TE `68.3%`，真正被隐瞒的是同切片 `Ada-Blend` 仅 `66.7%` 及 20Hz Spatial TE `63.3% > Ada-Blend 46.7%`；③ 10Hz $\pi_{0.5}$ 上 `PI-RTC` 在 `H-d=5.00`、`d=5` 且有 `[5,10)` 5 步软窗时仍跌至 `60.0%`，证明 10 步 VJP 对 $\pi_{0.5}$ 本身存在过约束伤点，但因同时叠用 `p90` 与缩短窗（非 `[5,40)`），仍无法确立公平对比下的净胜。

#### 审计 2 补充（VLA-02）

- 行号补充：论文 Eq.5 的常数 `(0.35, 0.12)` 只出现在死分支 `ada_rtc_v2`（`eval_async_rtc.py:L838-848`），实际生效的 `ada_blend`（`L374-401, L898-927`）是 3-chunk 的 ACT TE；`run_p71_fair_pirtc_audit.py:L110, L220` 的 `Id-Jac` 传的是 `vjp_steps=1`（step 0 仍跑了 1 次完整反向 VJP）；`eval_async_rtc_pi05.py:L218, L458-460, L669` 实际取的是 `p90`，并把 PI-RTC 软引导窗口截成 `[d_use, d_use+1)` 的 1 步。
- **标准栈下的延迟悬崖不存在**：换成 BF16 编译栈后，π0.5 的 10-VJP PI-RTC 约 97 ms（20 Hz 下 \(d=2\)），论文里的 581 ms 悬崖消失。


---

### VLA-06 · One Step Is Better Than Ten (Tweedie Flow-VLA)

**课题一句话**：在零训练微调下，将流匹配 VLA（$\pi_{0.5}$ 3.3B 与 SmolVLA-v1 0.45B）的默认 $K=10$ 步 Euler 采样截断为 $1\text{--}2$ 步（`K2_zero`/`K1_mean8`/`K1_rand`）以近似 Tweedie 后验均值、规避 $D=1{,}600$ 原点高斯壳层 OOD 陷阱，并配 $t=0.5$ 对偶分叉门控 `Adaptive-K`。

**台账原状态**：`docs/ideas/master_idea_ledger.json` 原为 `L5` ICML 2027 封版（`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`），2026-12-13 红队审计后已解封撤稿为 `L0_STOPPED / RED_TEAM_KILLED`（`FALS-32`）。

---

#### 一、宣称指标 vs 原始 JSON 亲手重算值（含伪重复聚类纠偏）

以下均基于 `ideas/idea06_flow_tts/results/*.json` 用单进程 Python (`math.comb` / `numpy`) 现场复算：

| 指标 | 宣称值（出处） | 亲手重算值 | JSON 路径 + key | 是否一致 |
|---|---|---|---|---|
| 净独立 rollout 数 | `6,320` 净 / `6,800` 毛（`main.tex:L58,L226`） | `2160+(2240-480)+1920+480 = 6,320`；480 重合局 `success` `480/480` 一致 | `kstep` + `blockA` + `3seed` + `k2zero` | 口径一致（实测仅前 6% 初始态） |
| 3-Seed `K2_zero` vs `K10_rand` 汇总 | `86.94%` vs `80.56%`, `+6.39 pp`, `79W/33L`, `p=1.64e-5`, CI `[+2.78,+10.14]`（`L58,L279`） | `626/720=86.94%`, `d=+6.39pp`, `79/33`, McNemar `p=1.636e-5`, 80 簇 CI `[+2.78,+10.14]`; **任务聚类 `perm_p=0.0011`** | `kstep` (s7) + `3seed_k2zero` (s42/123) | 数字一致，p 值系伪 iid 夸大 67× |
| 3-Seed $\pi_{0.5}$ 全 4 方法 vs `K10_rand` | `K2_zero 96.39%` (`p=.248`), `K1_mean8 96.11%` (`.327`), `K1_rand 95.56%` (`.523`), `K1_zero 95.56%` (`.572`)（`L279-282`） | 全 4 项 McNemar `p=0.2478–0.5716`；**任务聚类(K=40) 95% CI 全部跨 0**（`[-1.39,+5.83]` 等，`perm_p=0.3867–0.5111`） | `l40s_kstep_discovery_pi05.json` + `l40s_3seed_*.json` | 一致（**旗舰骨干无一显著**） |
| 3-Seed SmolVLA `K2_zero` / `K1_mean8` / `K1_rand` | `+10.83 pp` (`2.8e-5`), `+10.28 pp` (`3.4e-4`), `+10.28 pp` (`4.5e-4`)；**摘要 `L58` 写 `p<=3.4e-4`**（`L58,L279-281`） | `77.50%` (`62/23, p=2.77e-5`, 簇CI `[+4.72,+16.67], perm_p=0.0019`)；`K1_mean8` `p=3.41e-4` (`perm_p=0.0201`)；`K1_rand` `p=4.453e-4` (`perm_p=0.0078`) | `l40s_kstep_discovery_smolvla.json` + `l40s_3seed_*.json` | **摘要 `p<=3.4e-4` 矛盾**（`K1_rand` 实 `4.45e-4`） |
| $\pi_{0.5}$ LIBERO-10 (`n=90`) `K1_zero` 表现 | 称 `K1_zero` 落入 OOD 陷阱（`L141`） | **`K1_zero 83/90=92.22%` 排第一** > `K1_mean8 91.11%` > `K2_zero 90.00%` > `K1_rand 87.78%` > `K10_rand 86.67%` | 合并 3-seed `episodes` 按 `libero_10` 统计 | **被自身数据直接反证** |
| Table 7 聚类 CI 与 Shell-OOD 检验 | `L492` 称 Table 7 报 80 簇 bootstrap 95% CI（`L494-510`） | **Table 7 无任何 CI 列**。补算 SmolVLA 40 簇：`K2_zero` `[+1.39,+11.67]` (`perm_p=0.0309`)，但 **`K1_mean8` `[-1.94,+12.78]` (`perm_p=0.1579`) 与 `K1_rand` `[-1.67,+12.22]` (`perm_p=0.1385`) 均坍缩不显著**；Pooled 同崩（`perm_p=0.141/0.160`） | 同上 3-seed 数据集（`verify_all_numbers.py:L140-151` 未算 CI） | **虚假陈述 + 2/3 结论在聚类下崩溃** |
| 跨 seed 方差收紧宣称 | `K1_mean8` std `0.52%` vs `K10 1.68%`（`3.2×` 更稳，`L262`） | `ddof=0` 确为 `0.52` vs `1.68`（`ddof=1` 为 `0.64` vs `2.06`）；但 **$\pi_{0.5}$ 上 `K10_rand` std 仅 `0.39%`，比 `K1_mean8` (`1.04%`) 稳 `2.7×`** | 3-seed 按 `seed` 分组均值 | 局部真实但隐去单骨干反向结果 |
| Table 3（8 方法 280 对） | `euler_1step 86.79%` #1 > `mean_bon 86.07%` (`p=0.87`)（`L299-307`） | $\pi_{0.5}$(`n=120`) **`medoid_bon 98.33%` #1**、`tweedie_max 95.00%` 平 `mean_bon`；Smol(`n=160`) **`mean_bon 79.38%` #1**。等权 120+120 下 `medoid_bon`/`bid_coh` 对 `vanilla` 不显著（`p=0.081/0.111`） | `l40s_pi05_blockA_4suites.json` + `l40s_smolvla_blockA_40ep_4suites.json` | 数值一致，系 120 vs 160 非对称混池 |
| 白盒半径扫描 & 2D 相图 | `Table 5` 扫半径 `r`（`L449-455`）；`Table 6` 5×4 相图（`L334,L485`） | `Table 5` **静默删除 `r=1.25`**（JSON 有 `0.2353/0.5282`）；`mc10_mean` 当 GT 强令 `K=10` 偏置 `0`；`R=0.90` 专家轨迹 100% 撞障 | `l40s_whitebox_tweedie_*.json` + `l40s_theorem3_multimodal_phase.json` | 局部删格+标签循环定义 |

**按初始态/任务聚类重算真实显著性 & 混池拆包（G7 + G25）**：把 3 个 seed 视为同一批初始态 `inits[0:3]` 的重复测量（按任务 `K=40` 簇或按初始态 `K=120` 簇均值做 `B=10,000` bootstrap 与配对符号翻转置换检验）：
- **$\pi_{0.5}$ 全面零显著**：`K2_zero vs K10_rand` 任务簇 CI `[-1.39, +5.83] pp`（`perm_p=0.4063`，初始态簇 `perm_p=0.3932`）；`K1_mean8` `[-0.83, +4.72] pp`（`perm_p=0.3867`）；`K1_rand` `[-0.56, +3.06] pp`（`perm_p=0.3965`）；Table 7 对 `K1_zero` 三项同样全部不显著（`perm_p=0.7649 / 0.8482 / 1.000`）。$\pi_{0.5}$ 基线已达 `94.44%`（Object `100%`、Spatial/Goal `95.56%`），属饱和榜单，仅能做非劣效护栏而非性能突破。
- **弱模型单腿支撑与内部反例**：`SmolVLA-v1` 的 `K10_rand` 仅 `66.67%`（显著低于社区 ~85% 水准），但即便在 `SmolVLA` 上，未饱和的 `LIBERO-10` 套件中 `K2_zero` 也仅 `43.33%`（`39/90`），反落后 `K1_mean8`（`54.44%`, `49/90`）达 `-11.11 pp`；Table 7 补算任务簇 CI 后，`K1_mean8`（`[-1.94, +12.78] pp`, `perm_p=0.1579`）与 `K1_rand`（`[-1.67, +12.22] pp`, `perm_p=0.1385`）对 `K1_zero` 同样丧失显著性，这解释了为何 `main.tex:L492` 虽声称 Table 7 报聚类 CI 却在正表中删去 CI 列。

---

#### 二、关键源码行号核查

1. **伪 3-Seed 与仅 6% 初始态覆盖（Fatal）**：`ideas/idea06_flow_tts/l40s_kstep_tweedie_discovery.py:L237-241` 写死 `for ep in range(n_trials):`、`obs = env.set_init_state(inits[ep % len(inits)])`，且 `L283` 默认 `n_trials=3`。`l40s_3seed_zero_vs_ten.py:L22-26, L41, L61` 直接导入并复用该函数跑 `seeds=[42, 123]`。因此全部 `seeds ∈ {7, 42, 123}` 均只测每个任务前 `3/50`（**6%**）初始态（`ep_idx ∈ {0, 1, 2}`，每骨干 120 个独特 `(task, init)`，而非 360 个）。`l40s_pi05_seal_suite.py:L214`（`ep_idx ∈ {0,1,2}`）与 `l40s_smolvla_seal_suite.py:L254`（Block A `n_trials=4` 亦仅 8%）同理。
2. **确定性策略跨 Seed 成败翻转（Fatal）**：`l40s_kstep_tweedie_discovery.py:L113-123`（SmolVLA）与 `L190-200`（$\pi_{0.5}$）中，`euler_1step_zero`（`K1_zero`）与 `euler_2step_zero`（`K2_zero`）完全使用 `torch.zeros(...)`、不读取任何流采样随机种子 `g`；但 `L238-241` 先调用 `env.seed(ep_seed)`（随 `seed ∈ {7,42,123}` 变化）再 `set_init_state(inits[ep % len(inits)])`。现场逐局比对证明：
   - **SmolVLA `K1_zero`**（120 局位）：`seed=7 vs 42` 翻转 **`21/120` 局**（`libero_10` 7、`spatial` 7、`goal` 7、`object` 0；步数不同 `74/120` 局）——**完全坐实控方“21 局”指控**；`7 vs 123` 翻 `13/120`，`42 vs 123` 翻 `20/120`；三 seed 并集共 **`27/120` 局（22.5%）成败翻转**、**`85/120` 局（70.8%）步数不同**。
   - **SmolVLA `K2_zero`**：三 seed 翻转 **`20/120` 局**（`7 vs 42` 翻 `16` 局）、`91/120` 局步数不同；**$\pi_{0.5}$ `K1_zero`**：三 seed 翻转 **`8/120` 局**、`82/120` 步数不同。环境/GPU 随机性未锁定，所谓“3-seed 方差”实为仿真器隐式抖动。
3. **`Adaptive-K` 零 VLA 实验 + 2D 玩具泄密与几何 Bug（Fatal）**：全仓无任何真 VLA 上的 `Adaptive-K` 代码或 JSON。唯一实现 `exp_multimodal_phase_boundary.py:L65-71` 是 2D 动作 `[dx, dy]` 玩具 MLP，且**第 3 维状态 `states[:, 2]` 直接把障碍半径 `r_obs` 当显式输入喂给网络**（`L71`）；`L76` 绕行只沿 $y$ 轴，与 `L165` 硬编码的 4 个轴向探针 `[[1,0],[-1,0],[0,1],[0,-1]]` 对齐；`L180-182, L214` 将 4 次探针前向计为 `1` 次 batched NFE（`eff_nfe = 2 + 10*sw`）。更严重的是，由 `L62-83, L185-200` 复现直线航点几何可知：**`R=0.65` 时干净专家轨迹本身即有 `26.42%` 撞障，`R=0.90` 时 `100.00%` 撞障**！此外 `main.tex:L206, L210` `Algorithm 1` 用作者自己批判的 `K1_zero` 当单峰输出与锚点，与 Prop. 1 自相矛盾；SmolVLA 白盒实测 `k1_zero_to_k2_zero_curv_l2=0.4560` 已卡在 $\tau=0.45$ 阈值上。
4. **BID 删前向项 & `medoid_bon` 跨模型不等权重（Major）**：`l40s_pi05_seal_suite.py:L168-174` 与 `l40s_smolvla_seal_suite.py:L208-214` 中，`bid_coh` 删除了 BID 原文（`2408.17355`）的前向强弱对比项（正文 `L264` 有写“without a weak policy”但首步 `prev_tail is None` 悄悄回退到 `argmin(curv)` 即 `tweedie_proj`）；`medoid_bon` 在 $\pi_{0.5}$ 加权 `[1,1,1,0.5,0.5,0.5,0.5]`（`L164`）而在 SmolVLA 无权重（`L205`）。
5. **白盒循环指标、遗漏实验与工程卫生（Major/Minor）**：`exp_whitebox_tweedie_audit.py:L214` 以 16 次 $K=10$ 均值 `mc10_mean` 充当 $\E[\bx_0|o]$，且 `L243` 变量名 `radius_mse_mc10` 实算均值 $L_2$ 范数；`l40s_3seed_k2zero_*.json` 无对应生成脚本入库（其延迟 `198 ms` 显著快于并发跑的 `3seed_zero_vs_ten` `242–539 ms`）；`verify_all_numbers.py:L7-8` 与 `make_figures_icml.py:L15-16` 硬编码 `C:\Users\33539\...`；`results/l40s_{pi05,smolvla}_blockB_n_scaling.json` 中途停跑未披露；`main.tex:L11` 仍用 `icml2026.sty`。

---

#### 三、平凡基线（Veto-1）核查

本课题中**最核心的 $\le 10$ 行平凡基线就是“直接把默认 Euler 步数改为 $K=1$（`K1_rand`）或 $K=2$（`K2_rand`）”**（仅改 `k_steps` 一行参数）。现场对 720 对 3-Seed 数据做头对头配对检验，结果极其致命：
- **`K2_zero` (`86.94%`) vs 平凡 1 行 `K1_rand` (`86.25%`)**：全集仅 `+0.69 pp`（`43W/38L`, **McNemar $p=0.6570$**）；$\pi_{0.5}$ 上 `+0.83 pp`（`12W/9L`, **$p=0.6636$**）；SmolVLA 上 `+0.56 pp`（`31W/29L`, **$p=0.8974$**）。
- **`K1_mean8` (`86.53%`, 8 倍批前向) vs 平凡 1 行 `K1_rand` (`86.25%`)**：全集仅 `+0.28 pp`（`28W/26L`, **$p=0.8919$**）；SmolVLA 上 **完全平手 `76.94%` vs `76.94%`（`19W/19L`, $p=1.0000$）**；$\pi_{0.5}$ 上 `$p=0.8036$`。
- **理论最优半径 `K1_r075` 缺失**：Prop. 1(a) 与 Table 5 白盒均宣称 $r^*=0.75$ 误差最小，但从未在 LIBERO 闭环上测过 2 行代码即可实现的 `K1_r075`；`K2_rand` 在 Table 1 (`78.33%`/`95.83%`) 表现与 `K1_rand` 一致却被剔出 3-Seed Table 2。

结论：**作者提出的所有零训练“壳层修复方案”（`K2_zero`、`K1_mean8`）仅在修复自己强行设 $\bx_1=\mathbf{0}$ 造成的退化，相比平凡 1 行 `K1_rand` 没有任何统计增益（$p=0.66\text{--}1.00$）**。

---

#### 四、独立联网撞车核验

本轮实际使用检索词：
1. `"one-step Euler" "flow matching" policy OR VLA "multi-step"`（Q1 去壳算子）
2. `"few-step" sampling "flow policy" "posterior mean" OR "Tweedie"`（Q1 去壳机理）
3. `"2610.30735" OR "When One Step Is Enough" flow matching VLA`（Q3 头条改写）
4. `site:openreview.net "one-step" "flow matching" VLA OR policy OR SmolVLA OR pi0.5`（Q4 OpenReview 在审）
5. `"One Step Is Often Enough: Accelerating VLA Action Heads"` / `"The Geometry of Flow-Matching Uncertainty: A Cost-free Uncertainty Proxy" arxiv`（Q2/Q3 追加核验）
6. `"When One Step Is Enough..." SmolVLA pi0.5 LIBERO` / `"Let It Be Simple..." pi0.5 SmolVLA LIBERO` / `"2604.05656" "SnapFlow" pi0.5 SmolVLA LIBERO`（Q2 同模型同基准精准核对）

经 `export.arxiv.org` API 单条核实与检索确认的撞车矩阵如下（全部**未在 VLA-06 引用**，除 `2512.01809` 与 `2408.17355` 外）：

| arXiv ID / 来源 | 标题（年份） | arXiv API 核实 | 重叠度 | 核心冲突说明 |
|---|---|---|---|---|
| `2610.30735` | *When One Step Is Enough: An Empirical Study of Euler Integration in Flow-Matching Policies* (2026-10) | ✅ 存在 | **High（直接封喉）** | 覆盖 **6 个流匹配 VLA（0.45B–4.7B，含 SmolVLA 与 $\pi_{0.5}$）+ 4 个仿真基准（含 LIBERO）+ 真机（Franka）**，直接证明零训练 1-step Euler 匹配多步、多步集成在规模化 VLA 上无一致优势。连“$\pi_{0.5}$/SmolVLA 少步非劣效”都被其完整覆盖。 |
| `2606.05737` | *Let It Be Simple: One-Step Action Generation for Vision-Language-Action Models* (2026-06) | ✅ 存在 | **High** | 实证开源 VLA 直接替换为单步前向在 LIBERO/CALVIN/SimplerEnv 上与多步相当；用“强观测约束紧凑动作”的条件-目标结构与 Jacobian 奇异值解释为何 VLA 与文生图不同，覆盖本文动机与机理叙事。 |
| `2604.05656` | *SnapFlow: One-Step Action Generation for Flow-Matching VLAs via Progressive Self-Distillation* (2026-04) | ✅ 存在 | **High** | 同测 **$\pi_{0.5}$ + SmolVLA + 全 4 套 LIBERO + 双臂人形真机**，其 $\pi_{0.5}$ 10-NFE 基线已达 **97.75%**（高于 VLA-06 的 94.44%）。 |
| `2605.00941` | *Uncertainty in a Single Pass: A Closed-Form Identity for One-Step Flow Matching* (2026-05) | ✅ 存在 | **High** | 将 Tweedie 公式推广至线性流匹配插值，给出后验协方差对速度场散度/雅可比的闭式恒等式并用于免训练单步不确定性估计，直接撞车 Theorem 2(b) 方法核心。 |
| `2607.27933` | *The Geometry of Flow-Matching Uncertainty: A Cost-free Uncertainty Proxy and Its Application in Flow-based VLA Failure Detection* (2026-07) | ✅ 存在 | **Medium-High** | 提出单步速度场加速度/弯曲度 `accel` 作为免训练零开销不确定性代理用于流匹配 VLA 失败检测，覆盖白盒曲率/步间偏移叙事。 |
| `2609.21216` | *Fewer Steps, Better Actions: Rethinking Flow-Matching Inference for VLA Policies* (2026-09) | ✅ 存在 | **Medium** | 在冻结官方 SmolVLA 上测少步（2 步）推理，进一步压缩 SmolVLA 少步结论空间。 |
| `2603.12480` / `2603.01469` / `2507.10543` | *One-Step Flow Policy* / *Mean-Flow VLA* / *MP1* (2025-07~2026-03) | ✅ 全部存在 | **Medium** | 均早于本文提出单步流策略（含 $\pi_{0.5}$ 对比），仅在“需微调/蒸馏”上与本文区隔。 |
| `2503.18886` / `2510.01184` | *CFG-Zero\** (2025-03) / *Temporal Score Rescaling* (2025-10) | ✅ 存在 | **Medium** | 前者讨论流匹配零初始化/高噪初段速度不准，后者做免训练流模型温度/方差缩放。 |
| OpenReview (ICLR'27 在审) | *One Step Is Often Enough: Accelerating VLA Action Heads with Training-Free Marginal-Aligned Warm Starts* | ⚠️ OpenReview 在审（未上 arXiv） | **High** | 同探免训练 1-step VLA 为何在部分任务失败，提出用上一块动作重加噪 warm-start 替代冷启。 |

---

#### 五、终裁档位与残值评估

**终裁档位：`CONFIRMED_DEAD`（🔴 彻底死亡，100% 无翻案可能，置信度：`high`）**。

**为何连“$\pi_{0.5}$/SmolVLA 少步推理非劣效”的 IROS 系统小结论也无剥离残值？**
1. **外部文献已彻底抽干新颖性**：`arXiv:2610.30735` 已用 **6 个 VLA（含 SmolVLA 与 $\pi_{0.5}$）+ 4 个仿真基准 + Franka 真机**完成了完全相同的零训练单步 Euler 非劣效实证，外加 `2606.05737`（含 LIBERO-Plus/Pro/CALVIN/SimplerEnv + 真机）与 `2604.05656`（含 $\pi_{0.5}$/SmolVLA + 人形真机）。VLA-06 既无真机实验（IROS 硬件/闭环部署硬需求），仿真规模也远小于上述 3 篇。
2. **现存数据本身不可挽救**：所有 LIBERO 实验因 `inits[ep % len(inits)]` 仅测了 **6% 初始状态**（3/50），且未锁环境随机数导致确定性 `K1_zero` 跨 seed 翻 `27/120` 局；$\pi_{0.5}$ 上 `K1_mean8`/`K2_zero`/`K1_rand` 对 `K10` 在聚类下 `perm_p=0.39–0.41`，且对平凡 1 行 `K1_rand` 零增益（$p=0.66\text{--}1.00$）；`Adaptive-K` 零 VLA 验证；且同组 `CA-01` 对 $z=0$ 与 $L_2$-Medoid 结论截然相反。若重写补齐全 50 初始态 + 真机，只是低配复现 `2610.30735`，毫无投出价值。

---

#### 六、对“此前控方指控”的独立复核

- **完全成立的致命指控**：
  1. `2610.30735`、`2606.05737`、`2604.05656`、`2605.00941` 等撞车文献全部真实存在且未引用（本轮还补查出 `2607.27933` 与 OpenReview `One Step Is Often Enough`）；
  2. `l40s_kstep_tweedie_discovery.py:L241` `inits[ep % len(inits)]` + `n_trials=3` 伪 3-seed 仅测 6% 初始态，SmolVLA `K1_zero` 在 `seed=7 vs 42` 确翻 **21 局**（三 seed 共 27 局）；
  3. $\pi_{0.5}$ 全无显著项（`p=0.25–0.57`，聚类 `perm_p=0.39–0.51`），且 `K1_zero` 在 $\pi_{0.5}$ `LIBERO-10` 上反居第 1（`92.22%`）；
  4. `main.tex:L492` 谎称 Table 7 报聚类 CI 实则无 CI 列，补算后 `K1_mean8`/`K1_rand` 对 `K1_zero` 全部崩溃（`perm_p=0.14–0.16`）；
  5. `Adaptive-K` 从未在真实 VLA 上跑过，2D 玩具把 `r_obs` 直接输入网络且 `R=0.90` 专家 100% 撞障；
  6. 摘要 `L58` 错写 `p<=3.4e-4`（`K1_rand` 实 `4.45e-4`）；`bid_coh` 去掉前向项；Table 3 非对称混池（120 vs 160）。
- **需微调/精准化的细节（控方轻微表述偏差）**：
  1. `red_team_report_b.md:L27` 误写“Fig. 3(a) 隐去 `R=0.90`”及“Fig. 2(b) 截断 `r=1.50`”，实查 `make_figures_icml.py:L165,L248`：隐去 `R=0.90` 的热力图是 **`Fig. 4(a)`**，而 `Fig. 2(b)` 画到了 `r=1.50`（截断的是 `r=2.00`）、真正静默删除 `r=1.25` 的是 **`Table 5`**（`main.tex:L453-455`）；
  2. `main.tex:L264` 对 `BID-Back.` 括号注明了“without a weak policy”，并非完全隐瞒缺弱策略（但未披露首步回退到 `argmin(curv)`）。

#### 审计 2 补充（VLA-06）

- 伪重复的成因：`l40s_kstep_tweedie_discovery.py:L237-241` 中 `env.seed(ep_seed)` 在 `set_init_state` 之前调用，又因为 `inits[ep % len(inits)]`，确定性 `K1_zero` 跨 seed 翻转 27/120（22.5%）。
- `l40s_smolvla_seal_suite.py:L208-215` 与 `l40s_pi05_seal_suite.py:L168-175` 删掉了 BID 的前向强弱对比项；`Adaptive-K` 没有任何 VLA 代码，2D 玩具版 `L66-71` 还把真值障碍半径 `r_vec` 泄露给了方法。


---

### CA-01 · The Best-of-N Mirage in Embodied TTS（具身测试时扩展 Best-of-N 幻象）

- **课题一句话**：试图证明闭环流匹配 VLA 的 Best-of-$N$“Oracle Headroom”主要源自独立下游随机续演带来的伯努利方差膨胀（Continuation-Noise Inflation, CNI），并提出用 Paired Common Random Numbers（CRN）与零多样性 `Identical-Clone` 对照剥离真动作余量、以 `Det-Cont`（$z_{>t^*}\equiv 0$）作补救。
- **台账原状态**：`RED_TEAM_KILLED / L0_STOPPED`（`FALS-34`，2026-12-13 双路红队审计撤稿；P106 LIBERO-10 终止、P107 取消），目标曾为 `ICML 2027 Main Track`；本次外部独立法医审计分区为 **梯队 B**。

---

#### 一、宣称指标 vs 全部 5 个原始 JSON 亲手重算值（全集 vs 挑选子集分列）

仓库 `experiments/ca01_bon_mirage/` 下共有 5 个 JSON 文件：先验协议与全景审计 `results/ca01_0gpu_protocol_audit.json`、MetaWorld 双骨干闭环主实验 `results/p99_ca01_bon_mirage_pi05.json` 与 `results/p99_ca01_bon_mirage_pi0.json`、P106 终止现场保留的 LIBERO-10 结果 `results/p104_ca01_libero10_pi05_PARTIAL_at_kill_20261213.json`，以及手稿单源汇总 `manuscript_icml2027/verified_ca01_stats.json`。下表按**全集 vs 挑选子集**逐项复算对账：

| 指标（全集 / 挑选子集） | 宣称值（出处） | 亲手重算值 | JSON 路径 + key | 一致？ |
|---|---|---|---|---|
| **P90 `Pi0.5` 全集 50 题** (`n=100`, `T=100`) | SFT 43.0%, 翻转率 16.0% (`12/50` 题) (`audit.json`) | SFT `43.00%`, `z0=47.00%`, 翻转 `16/100=16.00%` (`12/50` 题, 13 混合题) | `ca01_0gpu_protocol_audit.json` → `empirical_p90_p91_cni_landscape.pi05_mt50_p90`（回溯 `p90_mw_rl_anatomy_full.json`） | 一致 |
| **P90 `Pi0.5` 挑出 16 子集 vs 剔除 34 题** | 正文称 `non-cherry-picked / pre-registered` (`main.tex:L216,L404`) | **选中 16 题** (`n=32`): 翻转 `12/32=37.50%`, SFT `25.00%`, 混合 `8/16=50.0%`；**剔除 34 题** (`n=68`): 翻转 `4/68=5.88%`, SFT `51.47%`, 混合 `5/34=14.71%` → **翻转率富集 `6.375×`（~`6.4×`），占全集翻转 `75.0%` (`12/16`)** | `ca01_0gpu_protocol_audit.json` → `stratified_16task_list` 交叉 `p90_mw_rl_anatomy_full.json` | **与“非挑题”声明严重冲突** |
| **P91 `Pi0` 全集 50 题 vs 16 子集** (`n=100`, `T=100`) | SFT 66.0%, 翻转率 12.0% (`audit.json`) | **全集 50 题**: SFT `66.00%`, `z0=62.00%` (**`-4.0 pp`**), 翻转 `12/100=12.00%`；**16 子集**: SFT `59.38%`, `z0=53.12%`, 翻转 `4/32=12.50%` vs 剔除 34 题 `8/68=11.76%`（富集仅 `1.063×`） | `ca01_0gpu_protocol_audit.json` → `pi0_mt50_p91` + `p91_pi0_mw_rl_anatomy.json` | 数值一致（未挑题模型无富集） |
| **8 篇 TTS 协议审计表** | `5/8` 报独立续演 Oracle (`main.tex:L68`, Table 1) | 表中仅 `OR27-Sub51955` 实为闭环独立续演 Oracle；RoboMonkey 实测离线 RMSE、DSRL 为潜空间 RL、GPC 为分数合成、AFFECT 无 Oracle 声明（实仅 **1/8** 严格符合） | `ca01_0gpu_protocol_audit.json` → `literature_protocol_summary` / `literature_audit_table` | **数字自洽但归类严重失实** |
| **MW `Pi0.5` $t^*=0$**（16 挑题子集 `n=32`） | Van `43.8`, Naive `84.4`, Clone `81.3`, CRN `59.4`, Det `75.0`, $\Delta_{\text{cl}}=+37.5$, $\rho=61.5\%$, CvsV `12/0 (p=5e-4)`, NvsR `10/2 (0.039)` (`main.tex:L248`, Table 2) | Van `43.75`, Naive `84.38`, Clone `81.25`, CRN `59.38`, Det8 `75.00`, Det1 `53.12`, MedCRN `37.50` (`-6.25`), $\Delta_{\text{cl}}=+37.50$, $\rho=61.54\%$, $\gamma=92.31\%$, CvsV `12W/0L (p=4.88e-4)`, NvsR `10W/2L (0.0386)`, Det1vsV `5W/2L (p=0.453 n.s.)` | `p99_ca01_bon_mirage_pi05.json` → `records_by_fork["0"]` (`pre_fork_success=0`) | 数值一致（未跑全 50 题；`Det-1` 不显著未报） |
| **MW `Pi0` $t^*=0$**（16 挑题子集 `n=32`） | Van `53.1`, Naive `71.9`, Clone `68.8`, CRN `56.3`, $\rho=83.3\%$, CvsV `5/0 (0.062)` (`tables_generated.tex:L44`) | Van `53.12`, Naive `71.88`, Clone `68.75`, CRN `56.25`, Det8 `62.50`, Det1 `56.25`, MedCRN `50.00` (`-3.12`), $\rho=83.33\%$, CvsV `5W/0L (p=0.0625)`, NvsR `5W/0L (p=0.0625)`, CRNvsV `1W/0L (p=1.00)` | `p99_ca01_bon_mirage_pi0.json` → `records_by_fork["0"]` (`pre_fork_success=0`) | 数值一致（**`Pi0` 单独所有主对比均 $p \ge 0.0625$ 不显著**） |
| **MW 汇总 $t^*=0$**（两骨干共享 32 态 `n=64`） | Van `48.4`, Naive `78.1`, Clone `75.0`, CRN `57.8`, $\Delta_{\text{cl}}=+26.6$, $\rho=68.4\%$, CvsV `17/0 (1.53e-5)`, NvsR `15/2 (2.35e-3)`, NvsC `0.688` (`main.tex:L54,L246`) | Van `48.44`, Naive `78.12`, Clone `75.00`, CRN `57.81`, Det8 `68.75`, Det1 `54.69` (`p=0.344`), $\Delta_{\text{cl}}=+26.56$, $\rho=68.42\%$, $\gamma=89.47\%$, CvsV `17W/0L (1.53e-5)`, NvsR `15W/2L (2.35e-3)`, NvsC `4W/2L (0.6875)`；Task-Cluster CI: $\Delta_{\text{cl}}=[+15.62, +37.50]$, $\Delta_{\text{CNI}}=[+9.38, +31.25]$ | `verified_ca01_stats.json` → `slices.mw_pooled_f0`（由 `p99_pi05+p99_pi0` 复算） | 数值一致（未按任务/初态聚类做 McNemar） |
| **MW $t^*=20$ 中段接触**（`Pi0.5 n=16`, `Pi0 n=16`, 汇总 `n=32`） | 汇总 Van `62.5`, Naive `75.0`, CRN `75.0`, $\rho=0.0\%$ 证实相变 (`main.tex:L260`) | 汇总确为 Van `62.50`, Naive `75.00`, Clone `71.88`, CRN `75.00`, $\rho=0.00\%$ (`1W/1L, p=1.00`)；但实为 `Pi0.5` $\rho=-50.00\%$ (`0W/1L`) 与 `Pi0` $\rho=+50.00\%$ (`1W/0L`, $\gamma=100\%$) 反向抵消 | `p99_pi05` & `p99_pi0` → `records_by_fork["4"]`；`verified_ca01_stats.json` → `slices.mw_pooled_f4` | 数值一致，**“证实相变”系小样本正负抵消** |
| **MW $t^*=0$ 难度四层**（`n=16`/层） | Easy $\rho=0\%$, Med `85.7%`, Hard `100.0%`, VHard `37.5%`, $\Delta_{\text{CRN}}=+31.2$/`+31.3` (`main.tex:L270`, Table 3) | Easy `100/100/100/100` ($\rho=0\%$), Med `50.0/93.8/93.8/56.2` ($\rho=85.71\%$), Hard `43.8/68.8/62.5/43.8` ($\rho=100.00\%$), VHard `0.0/50.0/43.8/31.25` ($\rho=37.50\%$, $\Delta_{\text{CRN}}=+31.25$; 但 `Det-1=Det-8=25.00%`) | `verified_ca01_stats.json` → `tiers_mw_f0` | 数值一致（正文 `+31.2` vs 表格 `+31.3` 舍入微差） |
| **LIBERO-10 `Pi0.5`** (`t*=0 n=20` 全完成; `t*=40 n=1` 残片) | 正文留 `Pending` 占位符、`PureZ0` 列全 `--` (`main.tex:L288`, `verified_ca01_stats.json` `libero.present=false`) | **`t*=0 (n=20)` 已完赛**：Van `90.0% (18/20)`, Naive `95.0%`, Clone `95.0%` (`1W/0L, p=1.00`), CRN `95.0%` (**$\rho_{\text{mirage}}=0.00\%, \Delta_{\text{CNI}}=0.0\text{ pp}$**), Det8 `95.0%`, Det1 `85.0% (-5.0 pp)`, PureZ0 `85.0% (-5.0 pp)`, MedCRN `85.0% (-5.0 pp)`, MedDet `90.0% (+5.0 pp vs PureZ0, p=1.00)`；Gate A (`n=10`) 靠 `8/10 -> 9/10` 擦边放行；`t*=40` 仅 `n=1` (`100%`) | `p104_ca01_libero10_pi05_PARTIAL_at_kill_20261213.json` → `records_by_fork["0"]` & `["4"]` & `gate_a` | **原稿未收该 JSON；新核查显示 LIBERO $\rho=0\%$ 且补救全部掉点** |
| **协议参数与硬件消耗** | $T=100$ (`main.tex:L211-212`)；VRAM `16.1 / 14.8 GiB` (`L411`) | `max_steps=200`（`Vanilla` 有 `4/64` 局于 $101$–$149$ 步成功，`T=100` 截断后 `Pi0.5` 从 `43.75%` 降至 `34.38%`）；实际 VRAM `16112.9 MiB = 15.74 GiB` (`Pi0.5`)、`15628.2 MiB = 15.26 GiB` (`Pi0`) | `p99_*.json` → `config.max_steps`, `preflight.peak_vram_mib`, `records_by_fork.*.vanilla_steps` | **明显不一致（G1 违例）** |

> **挑样对“Clone +37.5 pp”的定量拆解**：在 `P99` `Pi0.5` ($t^*=0$, `n=32`) 的 12 场 `Clone` 净胜（`12W/0L, +37.5 pp`）中，仅从 `P90` 已有噪声翻转（`flips > 0`）且未在 `P99` 饱和到 100% 的 5 题（`bin-picking`, `push-back`, `stick-pull`, `disassemble`, `stick-push`, 共 10 态）就独占 **8/12 胜场（80% 胜率）**；加上按 `-mixed_sft` 优先选入的 `push-wall`（+1 胜），12 个按 `(-mixed_sft, -flips)` 排序选入的任务包揽 **9/12 胜场**，仅剩 3 胜来自字母序补齐的 `basketball`/`box-close`。反观未被当作排序键的 `Pi0`（`flips` 富集仅 `1.06×`），`Clone` 跌至 `+15.6 pp (p=0.0625)`；未经挑题的 `LIBERO-10` 全 10 题（`n=20`）`Clone` 仅 `+5.0 pp (p=1.000)` 且 $\rho_{\text{mirage}}=0.0\%$。由此可见，`+37.5 pp` 虽非数学零效应，但显著受到 **6.38× 挑题富集**的剧烈放大。

---

#### 二、关键源码行号核查（含工程完整性与 Bug 判定）

1. **`experiments/ca01_bon_mirage/run_0gpu_tts_protocol_audit.py:L225-239`**（**严重违例 G5，非运行 Bug**）：`L226` 注释写 `"without cherry-picking"`，但 `L232-236` 的 `sorted(..., key=...)` 显式按 `-(1 if (0 < per_task[t]["sft_ok"] < per_task[t]["n"]) else 0), -per_task[t]["flips"], t` 对 `Pi0.5 P90` 降序选出 16 题，人为制造 `6.375×` 翻转率富集；随后 `run_p99_ca01_bon_mirage_pilot.py:L63-74` 与 `main.tex:L216,L404` 仍将其标榜为 `"non-cherry-picked"` / `"pre-registered"`。
2. **`experiments/ca01_bon_mirage/run_0gpu_tts_protocol_audit.py:L36-135`**（**学术归类失实，非代码 Bug**）：硬编码 8 篇审计表把仅测离线动作 RMSE Oracle 的 `RoboMonkey (2506.17811)`、训练期 RL `DSRL (2506.15799)`、分布组合 `GPC (2510.01068)` 与未报 Oracle 的 `AFFECT (2611.25980)` 均标为 `uses_independent_continuation_for_oracle=True`，将实为 `1/8`（且是在审匿名稿）夸大为 `5/8`。
3. **`experiments/ca01_bon_mirage/theory_proofs.md:L3`、`experiments/ca01_bon_mirage/references.bib:L9` vs `manuscript_icml2027/references.bib:L1-7`**（**严重伦理违例 G15**）：原始笔记与早期 BibTeX 明载课题源自 `ICLR 2027 Sub #51955 Reviewer 3bcr`（`run_0gpu_tts_protocol_audit.py:L49` 亦引述其公式 $O_N=\mathbb{E}[1-(1-\bar{p})^N]$ 质疑），但投稿版 `.bib` 将 `Reviewer 3bcr` 说明删除改为 `{Under review}`，正文 `main.tex` 全篇隐去出处却将 `Sub #51955` 列为 Table 1 批判靶子（`Critical`）。
4. **`experiments/ca01_bon_mirage/run_p99_ca01_bon_mirage_pilot.py:L977` vs `manuscript_icml2027/main.tex:L211-212`**（**协议失实 G1，非代码 Bug**）：运行脚本与 `run_l40s_p99_ca01.sh:L31` 实跑 `max_steps=200`，正文却写 $T=100$；另有 `4/64` 条 `Vanilla` 成功局发生在 `101–149` 步。此外 `run_p99` 的 CRN 与 bit-exact 工程防线本身无 Bug（`L693` `set_task`、`L730` `fork_diff == 0.0`、`L794` `pkv_diff == 0.0` 全部严格落地，且 `trial_id` 仅 0/1 无伪重复）。
5. **`experiments/ca01_bon_mirage/run_p99_ca01_bon_mirage_pilot.py:L184-188` & `manuscript_icml2027/verify_ca01_numbers.py:L94-114`**（**统计口径瑕疵 G6/G11**）：`paired_bootstrap_ci` 在 `Pooled n=64` 上把共享同一批 32 个 MetaWorld 物理状态的两模型当作 64 个独立观测抽样（未按 `env_name` 或 `state_key` 聚类）；另 `verify_ca01_numbers.py:L222` 寻找 `p104_ca01_bon_mirage_libero_10_pi05.json`，与实际落盘文件名不符。
6. **`manuscript_icml2027/main.tex:L54,L72,L288,L411` & `make_figures_ca01_icml.py:L99,L357` & `tables_generated.tex:L53,L92-97`**（**未完稿编译泄露 G10/G13**）：正文第 6 页（`L288`）与编译出的 `main.pdf` 直接印出内部脚本名 `verify_ca01_numbers.py` 及 `auto-populated` 占位段落；Table 2 印出 `Pending`、Table 4 `PureZ0` 整列为 `--`；`L72` 宣称 `"prove four theorems"` 但正文实为 3 条 Theorem + 1 条无证明的 `Proposition 2.5`，图题仍残留 `Theorem 2`/`Theorem 4`；`L54` 摘要残留未闭合反引号；`L411` 显存 `16.1/14.8 GiB` 与原始 JSON `15.74/15.26 GiB` 不符。

---

#### 三、平凡基线（Veto-1）核查

- **单粒子基线（`Vanilla` / `PureZ0` / `Det-1`）**：`Vanilla (N=1)` 已跑；`PureZ0`（$z_{t^*}=0$ 且 $z_{>t^*}=0$）**仅在 LIBERO-10 (`p104`) 实现**，在 MetaWorld (`p99`) 完全缺失（仅测了 `Det-1`，即首步随机、后续 $z=0$）。实际结果中，`Det-1` 在 `Pi0.5` $t^*=0$ (`53.12% vs 43.75%, p=0.453`)、`Pi0` $t^*=0$ (`56.25% vs 53.12%, p=1.000`) 均不显著；在 `LIBERO-10` 上 `Det-1` 与 `PureZ0` 均反跌至 `85.0%`（vs `Vanilla 90.0%, -5.0 pp`）；在 `P91 Pi0` 全 50 题上 `z=0` 亦跌至 `62.0%`（vs `SFT 66.0%, -4.0 pp`）。
- **多粒子共识 `L2-Medoid` vs `indep_k`（`FALS-29`）**：CA-01 未在闭环中运行多粒子动作欧氏均值 `indep_k`（仅测了 `L2-Medoid`），但 `L2-Medoid` 本身直接触犯 `FALS-29` Mode Averaging 陷阱：`Medoid-CRN` 在所有切片上均**不敌甚至劣于单粒子 `Vanilla`**（`Pi0.5` $t^*=0$ 与 $t^*=20$ 均 `-6.25 pp`，`Pi0` $t^*=0$ `-3.12 pp`，`LIBERO-10` `-5.00 pp`），`Medoid-Det` 在 `Pi0.5` $t^*=20$ 亦跌至 `43.75%`（落后 `Vanilla` `-12.5 pp`），且 `CA-01` “`L2-Medoid` 在 $\pi_{0.5}$ 因模式平均掉点”的定论与同库 `VLA-06`（`l40s_pi05_blockA_4suites.json` 中 `medoid_bon = 118/120 = 98.33%` vs `vanilla 94.17%`）正面矛盾（`G16`）。
- **多续演对照（Repeated Continuations）与 CRN 局限**：`CA-01` 仅运行单条共享下游流 $\xi^*$ 的 `CRN-Locked`（未运行 $M$ 次内层重复续演以估计真正因果上限 $V^*(N)$）。结果在 `Very Hard`（$n=16$）上暴露残余混沌方差：`Det-Oracle (N=8)` 与 `Det-1` 完全持平（`25.0% == 25.0%, 0.0 pp`），但带下游随机性的 `CRN-Locked` 仍报 `+31.25 pp`。

---

#### 四、独立联网撞车核验（arXiv API + OpenReview + Web 检索）

本次独立检索实际使用的 7 条查询词（覆盖 Q1–Q4）：
1. `"Best-of-N" "selectable headroom" "oracle" verifier gap`
2. `"test-time scaling" robot policy "best-of-N" verifier`
3. `site:openreview.net "Evaluating Test-Time Scaling in Robot Policies and World Models" OR "3bcr"`
4. `"2610.37196" OR "How Much Can Best-of-N Help a World Action Model"`
5. `site:openreview.net "51955" "3bcr" OR "Bernoulli" "Best-of-N"`
6. `"CRN" OR "common random numbers" "best-of-N" "embodied" OR "robot" OR "action"`
7. `"Common Random Numbers" "best-of-N" OR "Pass@k" variance reduction OR "continuation noise"`

| 编号 / 来源 | 标题 | arXiv API / OpenReview 核实 | 重叠度 | 核心冲突与细节说明 |
|---|---|---|---|---|
| **`arXiv:2610.37196v2`** (Gao et al., 2026-10-27; v2 2026-12-09) | *Selectable Headroom: How Much Best-of-N Can Gain in World Action Models and Where to Find It* | **已通过 API + HTML 全文核实存在** | **极高（致命正面撞车）** | 已提出位级可复现分支 + CRN + **17 次重复续演**协议，界定 held-out oracle $\bar{O}^L$（24–33%）与 in-sample oracle $\bar{O}^{\mathrm{in}}$（52–66%），用方差分解 $\tau^2$ vs $e_{cj}$ 证实单次续演 oracle 被延续随机性主导（98% 方差重抽），测试了 `KeyStone` medoid（`-0.4/+0.6 pp`），并做出了真能提分的 fail-gated selector（`76.9%→81.6%` / `62.6%→69.8%`）。覆盖并超越 CA-01 全部核心评估主张。 |
| **ICLR 2027 Sub `#51955` Reviewer `3bcr`** | OpenReview 公开评审意见（针对 *Evaluating Test-Time Scaling in Robot Policies and World Models*） | **已通过 OpenReview 检索核实存在** | **极高（思想溯源冲突 G15）** | Reviewer `3bcr` 已明确写出当续演噪声独立时、即使候选无异其成功分布也按 $O_N = \mathbb{E}[1-(1-\bar{p})^N]$ 虚高膨胀。CA-01 内部文件明确记录脱胎于此意见，但正式投稿 `.bib` 删除该出处并反将其在审靶稿列为批评首行。 |
| **`arXiv:2610.31544v2`** (2026-10-22) | *Same Luck, Different Choice: Twin-World Credit Assignment for Agentic Reinforcement Learning* | **已通过 API 核实存在** | **高** | 在多轮序贯决策分叉点利用 CRN 锁定下游采样噪声（Twin-World），证明独立反事实分支混淆决策质量与后续运气。 |
| **`arXiv:2506.04210v3`** (Ghosal et al., 2025-06-04) | *Does Thinking More always Help? Mirage of Test-Time Scaling in Reasoning Models* | **已通过 API 核实存在** | **中** | 同以“Test-Time Scaling Mirage”为核心叙事揭示测试时缩放虚高假象（未引）。 |
| **`arXiv:2411.17501v3`** (Stroebl et al., 2024-11-26) | *The Limits of Inference Scaling Through Resampling* | **已通过 API 核实存在** | **中** | 论证带不完美 verifier 的重采样缩放上限与退化（未引）。 |
| **`arXiv:2503.21878v2`** (Huang et al., 2025-03-27) | *Is Best-of-N the Best of Them? Coverage, Scaling, and Optimality in Inference-Time Alignment* | **已通过 API 核实存在** | **中** | 理论分析 BoN 覆盖度、缩放上限与奖赏过优化次优性（未引）。 |
| **`arXiv:2510.03199v2`** (Di et al., 2025-10-03) | *Best-of-Majority: Minimax-Optimal Strategy for Pass@$k$ Inference Scaling* | **已通过 API 核实存在** | **中** | 给出 Pass@$k$ 与 BoN 选择次优性理论界（未引）。 |
| **`arXiv:2504.20879v2`** (Singh et al., 2025-04-29) | *The Leaderboard Illusion* | **已通过 API 核实存在** | **中** | 指出多重抽样选择偏置对榜单能力的虚高膨胀（未引）。 |
| **`arXiv:2508.21188v2`** (Wu et al., 2025-08-28) | *Mirage or Method? How Model-Task Alignment Induces Divergent RL Conclusions* | **已通过 API 核实存在** | **中** | 利用 Pass@$k$ 解剖测试时/RL 归因假象（未引）。 |
| **`arXiv:2605.08638v1`** / **`2609.24745v1`** / **`2611.33398v1`** | *KeyStone* / *Beyond Visual Quality* / *BoN Reward Hacking in VLAs* | **均已通过 API 核实存在** | **低–中** | 前二者已讨论无判别器 medoid 共识与 WAM 反事实分叉（未引）；后者（`2611.33398`）为文内已引之近期正交文献。 |

---

#### 五、终裁档位、可剥离残值判断与对“此前控方指控”的复核

- **终裁档位**：🔴 **`CONFIRMED_DEAD`**（置信度：`high`）。
- **“oracle BoN 上限 vs 可实现 verifier 差距分解”是否有可剥离残值？——结论：已被撞死，无可改投残值。**
  1. **方法与结论均已被 `arXiv:2610.37196v2` 正面覆盖并超越**：该文在 100,000+ 闭环分叉轨迹、4 个模型、2 个基准上，不仅已给出单次续演 oracle $O^1$ vs CRN+17 次重复续演界定的可选择上限 $O^\star \in [\bar{O}^L, \bar{O}^{\mathrm{in}}]$ 的完整分解，还实际接入了价值头、线性探针、`KeyStone` medoid 与真正提分的 fail-gated selector；反观 `CA-01` 既未跑 $M$ 次重复续演估计 $V^*(N)$，**也未测试任何 1 个真实 verifier**，因此“oracle vs verifier 差距分解”本身没有独立于 `2610.37196v2` 的增量。
  2. **现有实测数据本身也无法支撑小结论改投**：剥去 `6.38×` flips 挑题后，未用作挑题依据的 `Pi0` ($p=0.0625$) 与未挑题的 `LIBERO-10` 全 10 题（`p104` $\rho_{\text{mirage}}=0.00\%$、`Clone` $+5.0\text{ pp}, p=1.00$）均未呈现强 CNI 幻象；`Det-1` / `PureZ0` 补救不显著甚至在 `LIBERO-10` 与全量 `P91 Pi0` 上掉点（`-5.0 / -4.0 pp`）；`L2-Medoid` 既落入 `FALS-29`，又已被 `2610.37196v2` 测过且与 `VLA-06` 矛盾；此外 `Reviewer 3bcr` 学术溯源问题无法简单通过换外壳洗白。唯一工程资产（bit-exact MuJoCo CRN 重放代码）仅可作仓库工具参考，不足以支撑任何 RSS/IROS 论文。
- **对此前控方指控（`A_ca01.md` / `red_team_report*.md`）的独立复核**：
  - **完全成立的指控**：① `arXiv:2610.37196` 直接撞车且未引；② `Reviewer 3bcr` 出处从 `.bib` 删除而把 `#51955` 当靶子（`G15`）；③ `run_0gpu_tts_protocol_audit.py:L230-239` 按 `(-mixed_sft, -flips)` 挑题致 `6.38×` 富集却称 non-cherry-picked（`G5`）；④ Table 1 归类 `5/8` 夸大（RoboMonkey/DSRL/GPC/AFFECT 4 篇误归，实为 `1/8`）；⑤ `T=100` vs `max_steps=200`、VRAM `16.1/14.8` vs `15.74/15.26 GiB`、Theorem 编号错位、`t*=20` 正负抵消、`Pi0` 单独 $p=0.0625$、`Det-1` $p=0.453$、`L2-Medoid` 与 `VLA-06` 互拆、PDF 残留 `verify_ca01_numbers.py` 占位符。
  - **本轮补充与细化修正**：① 精确核实“Clone +37.5 pp 是否全来自挑样”：挑样确实贡献了核心放大（12 个挑出优先任务占 `9/12` 胜场、`5` 个有翻转的 med/hard/vhard 题占 `8/12` 胜场），但非挑样中概率题（如 `basketball`/`box-close`）亦贡献 `3/12` 胜场，说明物理机制本身为真，问题在于 `G5` 挑题与省略边界制造了普适假象；② 首次补验了前序审计时尚未落盘的 **`p104_ca01_libero10_pi05_PARTIAL_at_kill_20261213.json`**：其中 LIBERO-10 $t^*=0$（`n=20`）其实已跑完，实测 $\rho_{\text{mirage}}=0.00\%$、`Det-1/PureZ0 = -5.0 pp`，用作者自己的跨基准验证直接补全了终局死刑证据。

#### 审计 2 补充（CA-01）

- `run_0gpu_tts_protocol_audit.py:L230-239` 按 `(-mixed_sft, -flips)` 事后排序挑出 16 题（翻转率富集 6.38×）；`run_p99_ca01_bon_mirage_pilot.py:L977` 实跑 `max_steps=200`，与 `main.tex:L211` 写的 `T=100` 不符。
- 思想来源：`theory_proofs.md:L3` 与 `run_0gpu_tts_protocol_audit.py:L49` 记录了核心命题来自 ICLR 2027 Sub #51955 Reviewer 3bcr，而 `manuscript_icml2027/references.bib:L6` 删掉了这条致谢（G15）。


---

## 三、梯队 C & D：批量核验单

### 梯队 C：有实验代码与 JSON 的探索项

### VLA-01 · Ada-VFG（反事实视觉-语言 CFG 纠偏）

- **课题一句话**：在推理期对流匹配 VLA 做跨模态 KV 掩码、早步退火与 Tweedie $\hat{x}_1$ 冲突门控 CFG，试图无训练纠正视觉捷径。
- **台账原状态**：`FALSIFIED_STOPPED`（`L0_FALSIFIED` / `FALS-02`），止损依据为双向 VLM KV 泄漏 98.2%（25.5×）及 $\pi_{0.5}$ `RAMEKIN` 180/180 零支撑天花板。

#### 宣称指标 vs 原始 JSON 亲手重算值

| 指标 | 宣称值(出处) | 重算值 | JSON 路径+key | 是否一致 |
|---|---|---|---|---|
| SmolVLA Vanilla F.Succ / F.Touch | 16.7% / 64.4% (`SUMMARY.md`) | 16.7% (15/90) / 64.4% (58/90) | `d1_cf_spatial_vanilla.json` `per_task` | 一致 |
| SmolVLA Ada-VFG v2 F.Succ / F.Touch | 11.1% / 67.8% (`SUMMARY.md`) | 11.1% (10/90) / 67.8% (61/90) | `d1_cf_spatial_ada_vfg_v2_rope.json` `per_task` | 一致 |
| SmolVLA TF-CAG w=2 F.Succ / F.Touch | 0.0% / 6.7% (`SUMMARY.md`) | 0.0% (0/90) / 6.7% (6/90) | `d1_cf_spatial_tfcag_w2.json` `per_task` | 一致 |
| $\pi_{0.5}$ Vanilla F.Succ / B.Succ | 25.6% / 55.6% (`SUMMARY.md`) | 25.6% (23/90) / 55.6% (50/90) | `d1_pi05_cf_vanilla.json` `per_task` | 一致 |
| $\pi_{0.5}$ TF-CAG w=2 F.Succ / B.Succ | 22.2% / 33.3% (`SUMMARY.md`) | 22.2% (20/90) / 33.3% (30/90) | `d1_pi05_cf_tfcag_w2.json` `per_task` | 一致 |
| $\pi_{0.5}$ Tweedie $\hat{x}_1$ Ada-VFG F.Succ | 24.4% (`SUMMARY.md`) | 24.4% (22/90) | `d1_pi05_cf_x1_ada_vfg.json` `per_task` | 一致 |
| $\pi_{0.5}$ `RAMEKIN` 6 路总计 | 0.0%/0.0% (180/180) | 0/30 × 6 路 = 0/180 (0.0%) | 6 份 `d1_pi05_cf_*.json` `per_task` | 一致 |
| Server Log `avg_conflict` / `98.2%` 泄漏 | `0.000`→`0.286` (`SUMMARY.md`) | 无法核实（仓内无 `*_server.log`） | `results/` 仅含 12 份 JSON | 缺原始日志 |

#### 关键源码行号核查
- `serve_d1_vfg.py:L663,L789`（minor，非致死 Bug）：`use_dual_prefix=True` 且 `uncond_mode="mask_lang"` 时，`_prefill_kv` 用 `pad_u` 算 `cumsum` 使 `State:` 位置左移，而 `_denoise_step` 用 `rope_u=pad_c` 未对齐；但全掩码 `nostate`（25.6%）与官方 `sample_actions` 版 `tf_cag`（22.2%、`RAMEKIN` 0/30）同样无支撑，非 Bug 冤杀。
- `serve_d1_vfg.py:L191-209,L726-735`（ok）：Tweedie $\hat{x}_1 = x_t - t v$ 与 $t:1\to 0$ 流积分方向自洽；OpenPI 分位数归一化与 `d1_pi05_sanity.json`（3/3）及 `VLA-CF` 基线对齐。
- `eval_cf_fast.py:L228-255`（minor）：JSON 仅存 `per_task` 聚合计数、未落盘逐局布尔列表，无法补算精确配对 McNemar $p$。

#### 平凡基线（Veto-1）核查
- **要求基线**：不加引导的 `Vanilla (w=1.0)`。
- **核查结论**：主指标 `ALL F.Succ` 上，**`Ada-VFG` 在两基座上均未击败 `Vanilla`**——SmolVLA 上 `Ada-VFG v2` 仅 `11.1%` 低于 `Vanilla 16.7% (-5.6 pp)`（`BOWL F.Succ 50%→33.3%`）；$\pi_{0.5}$ 上全 5 路引导均 `≤ 25.6%`（`x1-Ada-VFG 24.4% < Vanilla 25.6%`）。`SUMMARY.md` 对 SmolVLA 的乐观表述主要依赖 `F.Touch` 对比崩盘的 `TF-CAG (6.7%→67.8%)`。

#### 独立联网撞车核验

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2602.17659` | When Vision Overrides Language (VLA-CF / TF-CAG) | 已核实 | high | 同基准与原始无训练 `TF-CAG` 基线 |
| `2609.24287` | CFG in Flow Matching: Non-Autonomous Potentials, Overshoot, and Posterior-Mean Control | 已核实 | high | 流匹配 CFG 过冲理论与后验均值控制 (`PMC-CFG`) |
| `2503.18886` | CFG-Zero*: Improved CFG for Flow Matching Models | 已核实 | medium | 揭示早步流估计不准致 CFG 偏离并提出改进 |
| `2601.21892` | Improving CFG of Flow Matching via Manifold Projection | 已核实 | medium | 解决流匹配线性外推脱离流形问题 |

检索词：`"flow matching" "classifier-free guidance" "Tweedie" OR "conflict" OR "adaptive" 2025 2026 arxiv`；`"VLA-CF" OR "TF-CAG" ...`；`"PaliGemma" OR "pi0" OR "SmolVLA" "KV cache" ...`；`site:openreview.net "classifier-free guidance" "vision-language-action" ...`。

#### 终裁档位与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信）。无训练 CFG 无法突破底座零支撑区（`RAMEKIN 0/180`），且实际 `F.Succ` 在 SmolVLA 与 $\pi_{0.5}$ 上均未赢 `Vanilla`，流匹配 CFG 早步/过冲与后验均值控制机制又与 `2609.24287`、`2503.18886`、`2601.21892` 高度重叠，不具备独立改投价值。
- **控方指控复核**：`FALS-02` 关于“零支撑天花板、无非训练解、不可重启”完全成立；补充指出 SmolVLA 上 `Ada-VFG v2` 实测 `F.Succ` 反低于 `Vanilla (-5.6 pp)`，且仓内缺失 `*_server.log` 导致 `98.2% KV 泄漏 / 25.5×` 诊断数值无法从本地资产复算。

#### 审计 2 补充（VLA-01）

- 补充文献：`2505.13255`（*Policy Contrastive Decoding for Robotic Foundation Models*，API 已核实）。


---

### VLA-03 · TV-SCP / Conformal-Recovery（0ms 共形预警自救）

- **课题一句话**：用相位归一化序列上确界共形检测（0 ms 流曲率 + VLM-OOD + 运动学停滞）触发两级恢复（BoN + 安全回撤）。
- **台账原状态**：`FALSIFIED_STOPPED`（`L0_FALSIFIED` / `FALS-17`, `FALS-20`），主因 `P82 v2` 扰动集相对 `Vanilla` 仅 `+2.0 pp (p=1.000)`、干净集 `-4.0 pp`。

#### 宣称指标 vs 原始 JSON 亲手重算值

| 指标 | 宣称值(出处) | 重算值 | JSON 路径+key | 是否一致 |
|---|---|---|---|---|
| `P82 v2` 干净集 TV-SCP vs Vanilla | 94.0% vs 98.0% (-4.0 pp, FWER 4%) | 94.0% (47/50) vs 98.0% (49/50), 0W/2L | `results_p82/p82_tvscp_disturb_pi05.json` `clean_episodes` | 一致 |
| `P82 v2` 扰动集 TV-SCP vs Vanilla | 60.0% vs 58.0% (+2.0 pp, p=1.000) | 60.0% (30/50) vs 58.0% (29/50), 5W/4L, p=1.0 | `results_p82/p82_tvscp_disturb_pi05.json` `disturbed_episodes` | 一致 |
| `P82 v2` 扰动集 Static / Periodic / Grip-Kin | 52.0% / 30.0% / 32.0% | 52.0% / 30.0% / 32.0% (Static vs TV p=0.344) | `results_p82/p82_tvscp_disturb_pi05.json` `disturbed_summary` | 一致 |
| SmolVLA 4 套件闭环 Two-Tier vs Vanilla | 74.38% vs 70.62% (+3.75 pp, p=0.3915) | 119/160 vs 113/160, 20W/14L, p=0.3915 | `results_v2/*_v2_*.json` + `grand_slam_4suites_stats.json` | 一致 |
| $\pi_{0.5}$ L10 离线 Flow-Only / VLM-OOD | AUROC 0.2214 / 0.9987 (`FALS-17`) | 0.2214 (Chunk 0.1977) / 0.9987 | `results_pi05/pi05_l10_t8_r10_conformal_eval.json` | 一致 |
| $\pi_{0.5}$ L10 闭环 Two-Tier vs Vanilla | 90.0% vs 92.5% (`SUMMARY.md`) | 36/40 vs 37/40 (-2.5 pp, 1S/2H, p=1.0) | `results_pi05/pi05_l10_v2_paired_comparison.json` | 一致 |

#### 关键源码行号核查
- `run_p82_tvscp_disturb.py:L149-155,L218-277,L460-533`（minor/ok）：零特权探测与 `(M-1)` 严格 LOO 校准无作弊；`L527` 回撤一律发 `gripper=-1.0` 强开夹爪（不同于 `eval_conformal_recovery.py:L265` 持握判定），但 `post_contact_slip` 仅对基线成功局误报 3/18 且对 0/7 失败局报警，真实根因仍是 $\pi_{0.5}$ 原生闭环自愈率已达 `72.0% (18/25)`。
- `conformal_eval.py:L256-322`（major）：`fit_tv_scp` 在同一 `cal_sigs` 上先拟合 `comp_mean/std` 与 `bin_mu/sigma` 再取上确界分位数（虽 `L189` 对 `vlm_ood` 做了 LOEO），存在轻度样本内插件偏差。
- `eval_conformal_recovery.py:L265-269`（minor）：硬编码 LIBERO 桌面高度 `0.965 m` 与夹爪宽度 `0.065 m`；另 `data/spatial_rigor_eval.json` 缺失。

#### 平凡基线（Veto-1）核查
- **要求基线**：不干预 `Vanilla`（与轻量 `Gripper-Kin`）。
- **核查结论**：**未击败 `Vanilla`**。SmolVLA `n=160` 仅 `+3.75 pp (p=0.3915 n.s.)`；$\pi_{0.5}$ `L10` 为 `-2.5 pp`；`P82 v2` 扰动集 `+2.0 pp (p=1.000)` 且干净集 `-4.0 pp`。`Periodic (30%, 2.0 次盲撤)` 与 `Gripper-Kin (32%, 76% 干净误报)` 属高频自残基线，胜之不代表系统净增益。

#### 独立联网撞车核验

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2604.16683` | Rewind-IL: Online Failure Detection and State Respawning for IL | 已核实 | high | 动作块重规划间差异 + Split-CP + 视觉检查点回卷状态自救（含流策略） |
| `2606.23085` | Foresight: Failure Detection for Long-Horizon Manipulation | 已核实 | high | 用函数共形预测 (FCP) 校准长程操作时变阈值，测 LIBERO-Long |
| `2510.09459` | FIPER: Failure Prediction at Runtime for Generative Policies | 已核实 | high | 无失败数据 + 观测 OOD + 动作块不确定度 + 共形预测 |
| `2506.09937` | SAFE: Multitask Failure Detection for VLAs | 已核实 | medium | VLM 特征 + 共形预警（$\pi_{0.5}$ 上 `VLM-OOD Only=0.9987` 远胜 `Flow-Only=0.2214`） |
| `2511.10586` | Safe Planning in Interactive Environments (L4DC'26) | 已核实 | medium | 解释闭环策略介入破坏离线共形可交换性 |

检索词：`"functional conformal" OR "sequential conformal" supremum time-varying FWER trajectory 2024 2025 2026 arxiv`；`"SAFE" "2506.09937" OR "FIPER" "2510.09459" OR "Foresight" "2606.23085"`；`"pi0" OR "SmolVLA" OR "flow matching" runtime failure detection conformal recovery manipulation 2025 2026`；`site:openreview.net "conformal" failure detection recovery robot manipulation 2025 2026`。

#### 终裁档位与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信）。跨基座净增益为统计零效应（`p=0.3915` / `p=1.000`），$\pi_{0.5}$ 上核心流曲率信号反向（`Flow-Only 0.2214`），且“分块一致性+共形检测+状态回退”完整闭环架构已被 `2604.16683 (Rewind-IL)`、`2606.23085`、`2510.09459` 全面撞车。
- **控方指控复核**：`FALS-17`（模板违规、Flow-Only 0.2214 反向、n.s. vs Vanilla）与 `FALS-20`（P82 触犯 Veto-2 & Veto-4）经逐局 JSON 重算全部成立，无夸大。

---

### VLA-04 · GeoAnchor-VTTA（2D 单应性视角偏移自适应）

- **课题一句话**：零微调下利用 1-shot 稀疏 RootSIFT + USAC_MAGSAC 2D 单应性矩阵把偏移视角拉正回规范平面，以期零遗忘适应相机偏移。
- **台账原状态**：`FALSIFIED_STOPPED`（`L0_FALSIFIED` / `FALS-01`, `FALS-03`），实测双边界反跌：$\pi_{0.5}$ `-20.83 pp`，高耸 3D 物体 `LIBERO-Object` `-32.22 pp`。

#### 宣称指标 vs 原始 JSON 亲手重算值

| 指标 | 宣称值(出处) | 重算值 | JSON 路径+key | 是否一致 |
|---|---|---|---|---|
| $\pi_{0.5}$ Spatial clean_pre / post | 96.7% / 96.7% (`SUMMARY.md`) | 29/30 (96.7%) / 29/30 (96.7%), 0W/0L | `d4_pi05_libero_spatial_{vanilla,asift_v1}.json` `phases` | 一致 |
| $\pi_{0.5}$ Spatial 4 档偏移合并 | 60.00% vs 80.83% (-20.83 pp, p=4.13e-5) | 72/120 vs 97/120, 6W/31L, p=4.126e-5 | `d4_pi05_libero_spatial_{vanilla,asift_v1}.json` `episode_records` | 一致 |
| SmolVLA Object 3 档偏移合并 | 22.22% vs 54.44% (-32.22 pp, p=1.31e-7) | 20/90 vs 49/90, 2W/31L, p=1.309e-7 | `d4_smolvla_crn_libero_object_{vanilla,asift_v1}.json` `episode_records` | 一致 |
| SmolVLA Object 对齐残差 | 0.26–0.61 px (`SUMMARY.md`) | 0.610 / 0.293 / 0.259 px (100% 触发) | `d4_smolvla_crn_libero_object_asift_v1.json` `telemetry_mean` | 一致 |
| SmolVLA Spatial v1 vs Vanilla | 38.5% vs 26.0% (`SUMMARY.md`) | 77/200 vs 52/200（但 clean 58% vs 66%→78%） | `d4_{vanilla,asift_homog}_curve.json` `phases` | 数值对但无 CRN |
| Naive Tent 遗忘与耗时 | 0.0%→0.0%, 2.93× (`FALS-03`) | 0/50→0/50, 1042.7/1072.1 ms (2.89–2.97×) | `d4_naive_tent_forget.json` `phases` | 一致 |

#### 关键源码行号核查
- `scripts/eval_viewtta_pi05.py:L343-356,L380` & `scripts/eval_viewtta_smolvla_crn.py:L221-234,L255`（ok）：严格按 `ep_seed` 隔离 `env.seed` 与 `engine.reset_seed`，并通过 `loto_prompt` 切换跨任务参考帧（`asift_rectifier.py:L142`）；clean 零遗忘验证 `0W/0L`，崩溃非 Bug 所致，而是 2D 单应性拉平桌面时对高 $h$ 物体施加 $\Delta u \propto h \tan\theta$ 视差剪切与黑边裁剪。
- `scripts/eval_viewtta.py:L84,L98`（major）：早期 `SmolVLA × Spatial` 脚本未逐回合调用 `env.seed(ep_seed)` 且未按局重置服务端 RNG，导致 `is_shifted=0%` 的 `clean_pre/post` 已出现 `58% vs 66% vs 78%` 漂移，早期 `+12.5 pp` 存在非 CRN 混杂。
- `scripts/test_siglip_ransac.py:L59-95`（ok）：密集 ViT 特征因绝对位置编码强制自匹配坍缩至 $H=I$。

#### 平凡基线（Veto-1）核查
- **要求基线**：直接原图推理 `Vanilla`。
- **核查结论**：**在强基座与 3D 高物体场景被 `Vanilla` 全面反杀**（$\pi_{0.5}$ `-20.83 pp, p=4.13e-5`；`Object` `-32.22 pp, p=1.31e-7`）。

#### 独立联网撞车核验

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `OpenReview-2026` | ReView: Give the Policy Its View Back (OpenReview) | 无法核实(非arXiv) | high | 同样用平面诱导单应性将偏移视角图像扭曲回演示参考帧 |
| `2608.01066` | OC-VLA++: Monocular Geometry-Guided Cross-View Consistency | 已核实 | medium | 采用 3D 几何与跨视角动作等变性解决有限相机覆盖视角泛化 |
| `2609.36518` | LIBERO-MAX: Do Robot Policies Adapt When the World Changes? | 已核实 | medium | 配对评估 14 种 VLA 在视角偏移等事件下的退化基准 |
| `2606.15569` | A Decision-Theoretic View of Test-Time Training | 已核实 | low | 理论解释无锚定全参 TTA (`Naive Tent`) 为何瞬时崩塌 |

检索词：`"homography" OR "viewpoint" "test-time adaptation" OR "rectification" robotic manipulation policy 2024 2025 2026 arxiv`；`"pi0" OR "SmolVLA" OR "vision-language-action" "camera shift" ...`；`"LIBERO" viewpoint shift OR camera perturbation ...`；`site:openreview.net "viewpoint" "test-time adaptation" OR "homography" manipulation VLA 2025 2026`。

#### 终裁档位与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信）。纯 2D 单应性受物理视差剪切铁律与强基座表征损毁双边界封死，且连 2D 单应性纠偏本身亦与 `ReView`（OpenReview）重叠。
- **控方指控复核**：`FALS-01`、`FALS-03` 指控全部成立；补充指出早期 `SmolVLA × Spatial` `+12.5 pp` 亦受 `eval_viewtta.py:L98` 缺逐回合 CRN 隔离污染（`clean` 58%→66%→78%）。

#### 审计 2 补充（VLA-04）

- 补充文献：`2608.06965`（*Cross-View Action Consistency for Camera-Robust VLA Policies*，API 已核实）。


---

### VLA-05 · Proprio-Heal / PIT（本体劫持自愈）

- **课题一句话**：诊断流匹配 VLA 在测试时遭本体感知偏移/卡死劫持的机制，并尝试推理期视觉替代探针与无示范自蒸馏（LoRA-PIT）脱敏。
- **台账原状态**：`FALSIFIED_STOPPED`（`L0_FALSIFIED`），600 eps 实锤仅弱基座 SmolVLA 被劫持（-32.38 pp），$\pi_{0.5}$ 原生免疫，且 SmolVLA 触及 64-Token 视觉瓶颈封顶。

#### 宣称指标 vs 原始 JSON 亲手重算值

| 指标 | 宣称值(出处) | 重算值 | JSON 路径+key | 是否一致 |
|---|---|---|---|---|
| SmolVLA Spatial 7 扰动合并 | 14.29% vs 46.67% (-32.38 pp, p=1.72e-13) | 30/210 vs 14/30, 12W/80L, p=1.716e-13 | `pilot_smolvla_spatial.json` `modes` | 一致 |
| $\pi_{0.5}$ Spatial 7 扰动合并 | 95.24% vs 90.00% (+5.24 pp, p=0.00342) | 200/210 vs 27/30, 12W/1L, p=3.418e-3 | `pilot_pi05_spatial.json` `modes` | 一致 |
| $\pi_{0.5}$ LIBERO-10 3 扰动合并 | 88.89% vs 86.67% (+2.22 pp, p=0.7905) | 80/90 vs 26/30, 8W/6L, p=0.7905 | `pilot_pi05_libero10.json` `modes` | 一致 |
| SmolVLA LOTO 补丁 (mask / vis / heal) | 0.0% / 5.0% / 70.0% (`SUMMARY.md`) | 0/20 / 1/20 / 14/20 (`pos_4cm` 缺 `heal`) | `poc_proprio_heal_loto_v1_partial.json` | 一致 |
| LoRA-PIT v2 未见 Spatial T5-9 | clean 55%(-15pp), pos8 5%, grip 10% | 11/20 vs 14/20, 1/20 vs 1/20, 2/20 vs 0/20 | `poc_pit_v2_lora.json` `unseen_spatial_t59` | 一致 |
| 视觉探针 XY MAE 天花板 (KRR / SS / CNN) | 5.60 / 4.79 / 9.68 cm (`SUMMARY.md`) | 5.596 / 4.792 / 9.680 cm | `bench_{probes_loto,spatial_softmax}.json` | 一致 |

#### 关键源码行号核查
- `pilot_proprio_hijack.py:L166-192` & `../idea03_tvscp/pi05_probe.py:L147-157`（ok）：核查 `PLAYBOOK:L177` 疑点——`Pi0.5` 将 `observation.state` 经 OpenPI `q01/q99` 归一化后传入 `preprocess`，离散化拼接在短提示末尾（远未超 `max_length=200`），确实完整送入模型；`Pi0.5` 免疫源于 256-Token 视觉占主导而非参数截断。
- `probe_whitebox_and_cnn_selfcalib.py:L5,L75-150`（minor）：注释宣称测了 `SmolVLA and Pi0.5` 白盒灵敏度，实际代码仅运行 SmolVLA（无 $\pi_{0.5}$ `||da/ds||` 数据）。
- `poc_pit_v2_lora.py:L417,L432,L528-544`（minor）：`LoRA-PIT v2` 用 `r=8, alpha=16`（未扫 $\alpha=r$ 与 3 档 LR），且仅跑完 3/7 模式、`zeroshot_object_t04` 为空 `{}`；但 32 组独立视觉探针均锁死 `4.8–9.7 cm` XY 误差，实证瓶颈在冻结 `8×8` PixelShuffle 而非 LoRA 调参。`diag_pit_ckpt.py:L74` 验证训练/推理 `max_diff=0.0`。

#### 平凡基线（Veto-1）核查
- **要求基线**：强基座原生 `Vanilla` 与简单屏蔽/视觉替代（`state_mask`、`vis_only`）。
- **核查结论**：$\pi_{0.5}$ 原生 `Vanilla` 已完全免疫本体劫持（95.24% / 88.89%，触犯 Veto-2）；SmolVLA 上 `state_mask (0%)`、`vis_only (5%)` 崩盘，`LoRA-PIT v2` 干净表现反掉 `-15.0 pp (70%→55%)` 且 `pos_8cm` 零改善（5%→5%）。

#### 独立联网撞车核验

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2608.03052` | How Should Vision-Language-Action Models Use Proprioceptive State? | 已核实 | high | 系统对比离散文本/VLM前缀/动作前缀/专家等本体接口及历史长度 |
| `2602.12032` | When would Vision-Proprioception Policies Fail in Robotic Manipulation? | 已核实 | high | 揭示本体通道捷径主导梯度并抑制视觉学习，提出相位梯度调节 (`GAP`) |
| `2509.18644` | Do You Need Proprioceptive States in Visuomotor Policies? | 已核实 | high | 实证本体依赖导致空间过拟合，提出无状态视觉策略 |
| `2506.23944` | Adapt Your Body: Mitigating Proprioception Shifts in Imitation Learning | 已核实 | medium | 用时间条件 Wasserstein + 噪声对齐缓解本体分布偏移 |
| `2611.28867` | LIBERO-MOR: A Multimodal Robustness Benchmark Across VLA Pipeline | 已核实 | medium | 系统评测 VLA 在本体损坏/丢帧下的鲁棒性 |

检索词：`"proprioception" OR "proprioceptive" "corruption" OR "dropout" OR "bias" "vision-language-action" OR "diffusion policy" 2024 2025 2026 arxiv`；`"SmolVLA" "proprioception" OR "state" OR "64" tokens "pi0.5" 2025 2026`；`"proprioceptive" over-reliance OR shortcut OR "self-distillation" visuomotor ...`；`site:openreview.net "proprioception" "vision-language-action" OR "proprioceptive" shortcut 2025 2026`。

#### 终裁档位与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信）。强基座 $\pi_{0.5}$ 原生免疫（Veto-2），弱基座 SmolVLA 受限于 64-Token 空间压缩无法靠下游自愈修补，且“离散 vs 连续本体接口抗劫持/通道主导机理”已被 `2608.03052`、`2602.12032`、`2509.18644` 全面覆盖。
- **控方指控复核**：台账止损结论成立；补充确认 $\pi_{0.5}$ 本体状态确已正常送入文本分词器而非截断，同时指出 `probe_whitebox_and_cnn_selfcalib.py` 缺失 $\pi_{0.5}$ 白盒实测且 `poc_pit_v2_lora.json` 仅完赛部分模式。

---

### W2-01 · ASYM-CAM-KV（双视角时空不对称块 KV 复用）

**课题一句话**：试图利用第三视角与腕部相机的时间尺度不对称，在零重训下每 $K$ 次重规划刷新第三视角+文本 KV、仅增量 prefill 腕部视角以加速 3.3B $\pi_{0.5}$。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_VETO4`（`L0_FALSIFIED`，`FALS-22`，P86 跑 `1676s` 后止损）。

#### 1. 宣称指标 vs 原始 JSON 亲手重算值
数据源：`experiments/w201_asym_cam_kv/results/p83_w201_asym_cam_kv.json`（`32,414 B`，无 BOM，无 `comparison` 尾段）。

| 指标 | 宣称值（出处） | 重算值 | JSON 路径 + key | 一致 |
|---|---|---|---|---|
| Full vs DenseTrim 等价误差 | `2.384e-7`（台账/摘要） | `max=2.384e-7, mean=7.493e-8` | `part1_profiling.equivalence_full_vs_dense_trim` | ✅ |
| Part1 K=8 vs DenseTrim 加速 | `1.306x / 1.549x / 1.656x` | `1.306x / 1.549x / 1.656x`（NFE=10/3/2） | `part1_profiling.regimes.{nfe10,nfe3,nfe2}.speedup_K8_vs_dense_trim` | ✅ |
| Part1 摘要局部数字 | `50.8%` / `2.173x` / `83.7%` / `2.403x`（`summary_p86`） | `49.35%` / `2.215x` / `84.12%` / `2.381x`（vs Full） | `part1_profiling.regimes.*.prefill_share...`, `speedup_K8_vs_vanilla_full` | ⚠️ 摘要疑似沿用 smoke 值 |
| `vanilla_dense_trim_rep5` | `91.67% (22/24)`（台账） | `91.67% (22/24)`，`224.856 ms` | `part2_methods.vanilla_dense_trim_rep5.episodes` | ✅ |
| `ablation_blockcausal_K1` | `83.33% (20/24), p=0.625` | `83.33% (20/24)`，`3W/1L`, `p=0.625`, `231.231 ms` | `part2_methods.ablation_blockcausal_K1.episodes` | ✅ |
| `ours_slowbase_fastwrist_K8` | `12.50% (3/24), 19W/0L, p=3.81e-6` | `12.50% (3/24)`，`19W/0L`, `p=3.815e-6`, `174.991 ms` | `part2_methods.ours_slowbase_fastwrist_K8.episodes` | ✅ |

#### 2. 关键源码行号核查
- `run_p83_asym_cam_kv.py:L227-256`：该模型（`rlinf_pi05_libero130_sft`）推理接口无 `state` 输入，实证 `discrete_state_input=False`，第三视角是唯一全局本体位置视觉反馈。
- `run_p83_asym_cam_kv.py:L316-375`（`infer_asym_kv`）与 `L96-97`（`clone_kv_cache`）：原生 RoPE `position_ids`（base `0..255`、wrist `256..511`、lang `512..512+L-1`）与每次深拷贝 KV 均正确；同分支 `ablation_blockcausal_K1`（`L528-529`）获 `83.33% (20/24)`、`spatial 6/6`，排除代码实现 Bug。
- `run_p83_asym_cam_kv.py:L532-533` 与 `L489`：`K=8, replan_steps=5` 使 `agentview` 冻结达 40 物理步，触发闭环延迟发散；且标准 `NFE=10` 下闭环实测仅 `1.285x`（`224.86 vs 174.99 ms`），未达自设 `1.35x/1.40x` Amdahl 门禁。

#### 3. 平凡基线（Veto-1）核查
代码已预设 `ablation_blockcausal_K1`、`base_only`、`wrist_only`、`longer_replan_rep10`、`uniform_skip_all_K8`（`L526-543`）。实际执行前 3 组后因 `K=8` 崩盘止损：`K=1` 零陈旧度已掉 `-8.33 pp` 且更慢（`231.2 vs 224.9 ms`，两次 forward+clone 开销）。

#### 4. 独立联网撞车核验
检索词：`Q1` `"KV cache" OR "block KV" asymmetric refresh multi-view diffusion transformer inference`；`Q2` `"pi0" OR "pi0.5" "KV cache" "wrist" OR "camera" reuse OR pruning`；`Q3` `"VLA-Cache" OR "SpecPrune-VLA" OR "AsyncVLA" KV cache reuse robotic manipulation`；`Q4` `site:openreview.net "VLA" "KV cache" multi-view OR camera reuse`；补充 `site:arxiv.org` 精确查号。

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2502.02175` | *VLA-Cache: Efficient VLA Manipulation via Adaptive Token Caching* | ✅ | high | 免训跨帧静态视觉 token KV 复用 |
| `2610.34519` | *TRIAGE: Efficient VLA Inference Needs Both Reuse and Pruning* | ✅ | high | 联合 token 漂移 KV 复用与剪枝 |
| `2509.05614` | *SpecPrune-VLA: Action-Aware Self-Speculative Pruning* | ✅ | medium | 动作感知跨层视觉 token 剪枝 |
| `2512.20188` | *Asynchronous Fast-Slow VLA Policies (DuoCore-FS)* | ✅ | medium | 异步快慢双系统 VLA 架构 |

#### 5. 终裁与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信度）。
- **控方复核**：核心指控（无本体状态下冻结第三视角致 `-79.17 pp` 闭环崩溃、半因果退化 `-8.33 pp`、`NFE=10` 仅 `~1.3x`）全部成立；额外发现 `summary_p86_falsified.md` 表格中的 Part 1 个别毫秒与占比（如 `50.8%`、`2.403x`）与最终 JSON 略有出入，属未随全量重算更新的次要瑕疵，不影响死刑结论。

---

### W2-02 · DS-FG（盲眼差分流场门控破位置记忆快捷键）

**课题一句话**：试图用视觉盲眼分支速度场做 CFG 差分引导 $v_{\text{full}} + w(v_{\text{full}} - v_{\text{blind}})$，剥离 3.3B $\pi_{0.5}$ 在物体平移/互换下的空间记忆快捷键。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_VETO4`（`L0_FALSIFIED`，`FALS-23`，P87 跑 11 条件 330 局后早停）。

#### 1. 宣称指标 vs 原始 JSON 亲手重算值
数据源：`experiments/w202_ds_fg/results/p84_dsfg_pi05.json`（`333,805 B`，无 BOM）及 `p84_preflight_physics.json`（`173 B`）。

| 指标 | 宣称值（出处） | 重算值 | JSON 路径 + key | 一致 |
|---|---|---|---|---|
| 物理预检 30 对 | `S01=10.0cm, S04=17.17cm, clr=10.6cm` | `10.0, 17.17, 10.60, bounce=0.0` | `p84_preflight_physics.json` | ✅ |
| 启动敏感度审计 | `state=0.0577, vis=4.2334, cos=0.8735` | `0.05772, 4.23336, cos=0.87348` | `startup_sensitivity_audit.*` | ✅ |
| `clean__vanilla_k10` | `100.00% (30/30)` | `100.00% (30/30)`, `281.1 ms` | `conditions.clean__vanilla_k10.episodes` | ✅ |
| `clean__dsfg_pose6_w1.0_k5_iso` | `90.00% (27/30), p=0.250` | `90.00% (27/30)`, `0W/3L`, `p=0.250`, `472.7 ms` | `conditions.clean__dsfg_pose6_w1.0_k5_iso.episodes` | ✅ |
| `clean__dsfg_w1.0_k5_iso` | `86.67% (26/30), p=0.125` | `86.67% (26/30)`, `0W/4L`, `p=0.125`, `474.2 ms` | `conditions.clean__dsfg_w1.0_k5_iso.episodes` | ✅ |
| `s01_shift__vanilla_k10` | `70.00% (21/30)` | `70.00% (21/30)`, `282.8 ms` | `conditions.s01_shift__vanilla_k10.episodes` | ✅ |
| `s01_shift__dsfg_pose6_w1.0_k5_iso` | `30.00% (9/30), 1W/13L, p=0.001831` | `30.00% (9/30)`, `1W/13L`, `p=0.001831`, `472.9 ms` | `conditions.s01_shift__dsfg_pose6_w1.0_k5_iso.episodes` | ✅ |
| `s04_swap__vanilla_k10` | `26.67% (8/30), new/old=6.40/3.90` | `26.67% (8/30)`, `6.40/3.90 cm` | `conditions.s04_swap__vanilla_k10.episodes` | ✅ |
| 原始 JSON 文件字节数 | `346,312 B`（`summary_falsified_dsfg`） | `333,805 B` | 文件元数据 | ⚠️ 摘要字节数不符 |

#### 2. 关键源码行号核查
- `run_p84_dsfg_pilot.py:L348-383, L401-402`：`v_blind` 输入全灰图像（`128`），`cos(v_full, v_blind)=0.8735`、`||v_blind||=8.01` vs `||v_full||=8.64`。$\pi_{0.5}$ 从未经过 CFG dropout 训练，灰图属于 OOD 条件；且 `v_blind` 携带共享的向下接近运动骨架。
- `run_p84_dsfg_pilot.py:L449-456`：因 `state_l2_sensitivity=0.0577 > 1e-4`（`state_sensitive=True`），`kv_blind` 无法跨步缓存，导致仅 5 步欧拉的 `k5_iso` 反而耗时 `472.9 ms`（慢于 `vanilla_k10` `282.8 ms` 约 `1.67x`）。
- `run_p84_dsfg_pilot.py:L429-434, L1063-1075`：存在轻微对照瑕疵——`dsfg_k5_iso` 用 `k_steps=5` 而 `vanilla` 只测了 `k=10/20` 未补 `vanilla_k5`；但 `clean` 上即掉 `-10/-13.3 pp`，且 `mean_dv_norm=4.27~5.83` 剧烈偏离流形，叠加 `blind_vision_probe (0/30, minDist=23.47 cm)` 与 `wrist_only (0/30, minDist=26.54 cm)` 铁证，绝非 `k=5` 步数导致的冤杀。

#### 3. 平凡基线（Veto-1）核查
已实测 `blind_vision_probe (0%)`、`wrist_only_veto1 (0%)`、`state_frozen_veto1`（clean `96.67%`, s01 `53.33%`）及 `vanilla_k20`（s01 `60.00%`），共同定位出位置记忆编码在第三人称图像布局而非盲眼/状态分支。

#### 4. 独立联网撞车核验
检索词：`Q1` `"classifier-free guidance" unconditional prior subtraction shortcut flow matching`；`Q2` `"pi0" OR "pi0.5" "classifier-free guidance" OR "CFG" spatial memorization OR shortcut`；`Q3` `contrastive flow guidance "vision" unconditional "shortcut" robot manipulation`；`Q4` `site:openreview.net "classifier-free guidance" "flow matching" "shortcut" OR "memorization" VLA`。

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2508.06426` | *Shortcut Learning in Generalist Robot Policies* | ✅ | medium | 剖析通用策略空间/数据快捷键机理 |
| `2506.05350` | *Contrastive Flow Matching* | ✅ | medium | 条件间对比流匹配排斥（训练期） |
| `2503.18886` | *CFG-Zero\*: Improved CFG for Flow Matching Models* | ✅ | low | 指出高噪初段不准条件下盲做 CFG 易偏航 |
| `2510.03827` | *LIBERO-PRO: Robust Evaluation Beyond Memorization* | ✅ | medium | 揭示 LIBERO 位置记忆崩塌现象 |

#### 5. 终裁与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信度）。
- **控方复核**：控方关于"位置快捷键在第三人称视觉而非盲眼分支、盲减破坏接近骨架致 `s01_shift` 显著跌 `-40.00 pp` (`p=0.001831`)"的指控全部成立；审计补充指出 `k5_iso` 缺同 `k=5` 对照及 `summary` 文件字节数小偏差（`346,312` vs `333,805`），均不改变物理机理已证伪的终裁。

---

### W2-03 · WAVE2-EXFLOW（排除式空间指代流形禁忌雕刻）

**课题一句话**：针对双同款黑碗排除式否定指令（`"that is not <forb>"`）引发的"粉红大象"劫持，试图用流形内拒绝采样或早期斥力流引导消除误抓。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_VETO1`（`L0_FALSIFIED`，`FALS-21`，P85 触发 Veto-1 极速早停）。

#### 1. 宣称指标 vs 原始 JSON 亲手重算值
数据源：`experiments/wave2_exflow/results/p85_step1_bimodal_probe.json`（`10,966 B`）与 `p85_step2_closed_loop_pi05.json`（`20,103 B`）。

| 指标 | 宣称值（出处） | 重算值 | JSON 路径 + key | 一致 |
|---|---|---|---|---|
| Step1 `c_base` 目标碗命中率 | `299/320 (93.4%)` | `299/320 (93.44%)` | `tasks[*].c_base_tot_tgt` | ✅ |
| Step1 双峰任务数 | `2/10` | `2/10`（仅 T2, T3） | `bimodal_tasks_out_of_10` | ✅ |
| Step1 排除句劫持率 | `50.0% (10/20)` | `10/20 (50.0%)` | `excl_pink_elephant_hijack_rate` | ✅ |
| Step2 `oracle_pos` | `93.33% (28/30), 276.2 ms` | `28/30 (93.33%)`, `276.2 ms` | `runs.oracle_pos.{sr_pct,episodes}` | ✅ |
| Step2 `vanilla_excl` | `50.00% (15/30)` | `15/30 (50.00%)`, `274.5 ms` | `runs.vanilla_excl.{sr_pct,episodes}` | ✅ |
| Step2 `trivial_regex_base` | `86.67% (26/30), 275.5 ms` | `26/30 (86.67%)`, `275.5 ms` | `runs.trivial_regex_base.{sr_pct,episodes}` | ✅ |

配对 McNemar 重算（`n=30`）：`trivial_regex_base` vs `vanilla_excl` 呈 `12W/1L (+36.67 pp, p=0.003418)`；vs `oracle_pos` 仅 `1W/3L (-6.67 pp, p=0.625)`。

#### 2. 关键源码行号核查
- `run_p85_exflow_pilot.py:L94-96`（`regex_strip_not`）与 `L730-731`：经核对 JSON `prompt_used`，`trivial_regex_base` 在全 30 局严格只输入无位置短语的同一句 `"pick up the black bowl and place it on the plate"`，绝对零位置信息泄漏，不存在作弊。
- `run_p85_exflow_pilot.py:L521-531`：Stage 1 门禁存在放水设计——`reject_path_ok` 已失败（`2/10 < 5/10`, `0.1875 < 0.20`），仅因全 20 局中有 `n_forb_default_episodes=1` 局（`T3 ep=1`）`split25` 命中目标（`1/1=100%`）即判 `sac_p0_1_gate_passed=True`。但 Stage 2 迅速通过 `trivial_regex_base` 自纠早停。
- 因早停熔断，`exflow_reject`、`exflow_split`、`naive_flow_cfg`、`ext_llm_rewrite`、`vlm_img_rewrite`（`L566-893`）均未实跑。

#### 3. 平凡基线（Veto-1）核查
1 行正则去否定 `trivial_regex_base` 借助 `LIBERO-Spatial` 强场景布局记忆捷径（`c_base` 93.44% 直奔目标碗）直接取得 `86.67% (26/30)`，与 `oracle_pos (93.33%)` 无统计差异（`p=0.625`），仅剩 `6.67 pp` 天花板空间，彻底击穿复杂流场干预的必要性；即使构造无场景捷径的对称新场景，脚本已内置的 `ext_llm_rewrite` / `vlm_img_rewrite` 改写基线同样构成极强 Veto-1 上界。

#### 4. 独立联网撞车核验
检索词：`Q1` `negation "classifier-free guidance" OR "negative prompt" flow matching "not"`；`Q2` `"pi0" OR "pi0.5" OR "VLA" negation OR "exclusion" instruction manipulation LIBERO`；`Q3` `"negative" OR "exclusion" spatial referring robotic manipulation diffusion flow`；`Q4` `site:openreview.net negation OR exclusionary instruction VLA OR "flow matching" robot`。

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2510.03827` | *LIBERO-PRO: Towards Robust Evaluation Beyond Memorization* | ✅ | high | 揭露 LIBERO 高分依赖场景/初始态记忆而非指令解析 |
| `2508.10931` | *VSF: Negative Guidance in Few-Step Models By Value Sign Flip* | ✅ | medium | 少步流/扩散模型免重训负向提示引导算子 |
| `2506.05350` | *Contrastive Flow Matching* | ✅ | medium | 多条件排斥流场引导 |

#### 5. 终裁与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信度）。
- **控方复核**：控方"1 行正则删 `not` 获 `86.67%` 触发 `VETO1_TRIVIAL_BEATEN`"完全属实、源码干净；唯一补充是 Stage 1 门禁逻辑曾靠 `n=1` 样本放行，好在 Stage 2 及时止损，未浪费额外卡时。

#### 审计 2 补充（W2-03）

- 补充文献：`2610.11952`（*Tell Robot What Not to Do: A Negation Understanding Perspective*，API 已核实）。


---

### W2-06 · SEC（空间事件时钟重参数化破安全限速早闭退化）

**课题一句话**：试图以空间弧长投影游标 `u(t) ∈ [0, h]` 替代固定壁钟索引执行 3.3B $\pi_{0.5}$ 动作块，缓解近场 `0.30x` 安全限速下的夹爪半空早闭退化。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_VETO1`（`L0_FALSIFIED`，`FALS-25`，P94 跑 `1046s` 触发 Gate A2 早停）。

#### 1. 宣称指标 vs 原始 JSON 亲手重算值
数据源：`experiments/w206_sec_clock/results/p94_w206_sec_pilot.json`（`33,937 B`，SHA-256 `cab288c9...cb5abcd7`，无 BOM）。

| 指标 | 宣称值（出处） | 重算值 | JSON 路径 + key | 一致 |
|---|---|---|---|---|
| `nominal__vanilla_timeclock (h=10)` | `91.67% (11/12)`, 早闭 `10.53%` | `11/12 (91.67%)`, `2/19 (10.53%)`, `191.08` 步 | `gate_a.arms.nominal__vanilla_timeclock` | ✅ |
| `iso_prox_cap__vanilla_timeclock` | `50.00% (6/12)`, 早闭 `32.43%` | `6/12 (50.00%)`, `24/74 (32.43%)`, `417.92` 步 | `gate_a.arms.iso_prox_cap__vanilla_timeclock` | ✅ |
| `iso_prox_cap__veto1_highfreq_h3` | `83.33% (10/12)`, 早闭 `0.00%` | `10/12 (83.33%)`, `0/39 (0.00%)`, `334.17` 步 | `gate_a.arms.iso_prox_cap__veto1_highfreq_h3` | ✅ |
| `iso_prox_cap__veto1_online_timestretch` | `66.67% (8/12)`, 早闭 `5.26%` | `8/12 (66.67%)`, `1/19 (5.26%)`, `374.25` 步 | `gate_a.arms.iso_prox_cap__veto1_online_timestretch` | ✅ |
| `iso_prox_cap__ours_sec` | `66.67% (8/12)`, 早闭 `6.67%` | `8/12 (66.67%)`, `1/15 (6.67%)`, `358.17` 步 | `gate_a.arms.iso_prox_cap__ours_sec` | ✅ |
| SEC vs TimeStretch 配对 McNemar | `0W/0L, p=1.000` | `0W/0L (12/12 完全一致), p=1.000` | `gate_a.mcnemar_sec_vs_timestretch` | ✅ |
| SEC vs HighFreq-h3 配对 McNemar | `0W/2L (-16.67 pp), p=0.500` | `0W/2L (-16.67 pp), p=0.500` | `gate_a.mcnemar_sec_vs_highfreq_h3` | ✅ |

#### 2. 关键源码行号核查
- `run_w206_sec_pilot.py:L151-190`（`PhysicalRateLimitWrapper`）：物理限速直接施加于 `controller.output_max/min` 并清零 `action_scale`，`max_steps=450/700` 充分消除超时混杂，Gate A1 `-41.67 pp` 退化真实无伪。
- `run_w206_sec_pilot.py:L219-372`（`SpatialEventClock`）：发现两处微设计细节——① 仅对 `:3` 平移定义 `S_NOM_VEC`（`L62, L274`），纯旋转帧 `seg_len < 0.0020` 会走驻留分支（`L336-349`）在 1 步内跳过；② 常规到达 `proj >= 0.85`（`L358`）时不重锚定后续路点 `P_plan`。但这并非导致失败的 Bug：`ours_sec` 在 `spatial (3/3)` 与 `goal (3/3)` 全胜，且均步/推理比 `358.17/13.83=25.9` 与 `TimeStretch` `374.25/14.08=26.6` 完全一致。
- 真正根因：`libero_object (t0, t1)` 与 `libero_10 (t0, t1)` 上，把 `h=10` 块开环拉伸到 `~26–30` 物理步（约 1.3–1.5 秒无视觉反馈）会引发接触漂移；而 `h=3` 仅凭缩短视觉闭环周期即在 `object` 夺回 `3/3`（总 `83.33%`, `0%` 早闭）。

#### 3. 平凡基线（Veto-1）核查
Veto-1 双基线均同场运行且全部命中：3 行 EMA 实时标量慢放 `veto1_online_timestretch`（`L193-216, L695-698`）与 `ours_sec` 12/12 逐局成败完全一致（`66.67%`, `0W/0L`, 早闭率还略低 `5.26% vs 6.67%`）；高频闭环 `veto1_highfreq_h3` 则以 `83.33%` 领先 `+16.67 pp`（`2W/0L`）。

#### 4. 独立联网撞车核验
检索词：`Q1` `"arc-length" OR "path parameterization" trajectory execution time scaling control`；`Q2` `"action chunking" "pi0" OR "ACT" execution speed limit OR "time scaling" OR impedance`；`Q3` `"spatial" "clock" OR "phase" "action chunking" impedance OR speed limit VLA`；`Q4` `site:openreview.net "action chunking" "time" OR "phase" OR "horizon" impedance OR velocity limit`。

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2610.09696` | *RoboPace: Contact-Aware Time-Optimal Retiming for Action-Chunk Policies* | ✅ | high | 免重训动作块时间重参数化/接触限速 |
| `2610.05734` | *FreeSpeed: Training-Free Speed Control for Generative Robot Policies* | ✅ | high | 免训生成策略速度/时间尺度控制 |
| `2606.00537` | *PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking* | ✅ | medium | 速度谷值动态切分 chunk 执行视域 |
| `2511.19433` | *Mixture of Horizons in Action Chunking* | ✅ | medium | 多视域融合权衡闭环反应速度 |
| `2609.31225` | *Imp-ACT: Adaptive Impedance Control and Action Chunking* | ✅ | medium | 变阻抗动作块接触操作 |

#### 5. 终裁与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信度）。
- **控方复核**：全部核心数字 `0.00` 偏差复核通过；`Gate A` 虽仅 `n=12`，但 `ours_sec` 与 3 行 EMA 基线逐局 `12/12` 完全等价、落后 `h=3`（`0W/2L`）且外部已被 `RoboPace` / `FreeSpeed` / `PACE` 全面覆盖，Gate A2 止损完全成立。

#### 审计 2 补充（W2-06）

- 新撞车 `2611.01390`（*Same Path, Less Time: Training-Free Fast Execution of VLA Models under Inference Latency*，2026-11-01，API 已核实）。


---

### W2-09 · HOMO-RMS（单噪声图去均值 + Hadamard 激活量化）

**课题一句话**：试图利用 1 张离线噪声图对 $\pi_{0.5}$ RMSNorm/激活做去均值中心化结合 Hadamard 旋转以提升 W32A4 量化精度；在 0-GPU 纯 CPU 阶段即被在线零校准基线击败止损。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_PRE_GPU_VETO1`（`L0_FALSIFIED`，`FALS-26`，`0s` GPU / `123.9s` CPU 止损）。

#### 1. 宣称指标 vs 原始 JSON 亲手重算值
数据源：`experiments/w209_homo_rms/FALS_W209_0GPU_POSTMORTEM.json`（`1,844 B`，SHA-256 `496cadb3...`，无 BOM）。

| 指标 | 宣称值（出处） | 重算值 | JSON 路径 + key | 一致 |
|---|---|---|---|---|
| GPU 消耗 | `0.0s`（台账/FALS-26） | `0.0` | `gpu_seconds_spent` | ✅ |
| `ours_1noise_center_full_hadamard_sym` | `rel_L2=9.96%, max=0.12519` | `9.96%, 0.12519` | `zero_gpu_veto1_results_pi05_unseen_scene_b_w32a4_fp32` | ✅ |
| `veto1_b1_online_chunk_token_mean_hadamard_sym` | `rel_L2=8.83%, max=0.09899` | `8.83%, 0.09899` | `zero_gpu_veto1_results_pi05_unseen_scene_b_w32a4_fp32` | ✅ |
| `veto1_b2_online_chunk_token_mean_hadamard_asym` | 未单列（仅台账提 B1） | `9.71%, 0.13428` | `zero_gpu_veto1_results_pi05_unseen_scene_b_w32a4_fp32` | ✅ |
| `ref_hadamard_sym_quarot` | 未单列 | `32.53%, 0.39678` | `zero_gpu_veto1_results_pi05_unseen_scene_b_w32a4_fp32` | ✅ |
| `veto1_c1_centriq_channel_mean_hadamard_sym` | 未单列 | `24.44%, 0.26055` | `zero_gpu_veto1_results_pi05_unseen_scene_b_w32a4_fp32` | ✅ |

#### 2. 关键源码行号核查
- **源码缺失核查（重要审计记录）**：`FALS_W209_0GPU_POSTMORTEM.json:L24` 明载 `"Draft script run_p97_w209_homo_rms_pilot.py removed; zero L40S GPU time consumed; no queue slot occupied."`，经查全仓与 `git log` 历史，`run_p97_w209_homo_rms_pilot.py` 从未提交入库。因此本课题**无法从 `.py` 源码级独立复算或逐行验证 `rel_L2`、Hadamard 旋转维度与 `123.9s` CPU 计时**，仅能核对归档的 Postmortem JSON 汇总表。
- 此外，`FALS_W209_0GPU_POSTMORTEM.json:L8` 指出假设前提中的 `add_bos=False` 属人为误用分词器稻草人（对照 `run_p83_asym_cam_kv.py:L186` 可见官方 $\pi_{0.5}$ 实际使用 `add_bos=True`）。

#### 3. 平凡基线（Veto-1）核查
Postmortem JSON 记录了 11 组对比：零校准在线按 chunk/token 维去均值 + 对称 Hadamard（`Veto1-B1`）取得 `rel_L2=8.83%`（`max_abs=0.09899`），`Veto1-B2`（非对称）取得 `9.71%`，双双直接击败需 1 张噪声图离线校准的 `Ours`（`9.96%`, `0.12519`）。在线去均值加 Hadamard 仅数行代码即可实时消除通道恒定偏置，完全吸收所提增益。

#### 4. 独立联网撞车核验
检索词：`Q1` `"massive activations" "RMSNorm" Hadamard activation quantization centering`；`Q2` `"pi0" OR "pi0.5" OR "VLA" activation quantization Hadamard "W4A4" OR "W8A4" OR "A4"`；`Q3` `"QuantVLA" OR "QuaRot" OR "SpinQuant" OR "CentriQ" activation centering Hadamard`；`Q4` `site:openreview.net "activation quantization" centering OR "mean subtraction" Hadamard`。

| arXiv ID | 标题 | API核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2402.17762` | *Massive Activations in Large Language Models* | ✅ | high | 揭示输入无关通道恒定大激活偏置与 RMSNorm 关联 |
| `2610.06260` | *CentriQ: Calibration-Free Quantization of DiTs via Exact Mean Centering* | ✅ | high | 明确提出先 exact mean centering 再 Hadamard 旋转 |
| `2506.09932` | *HadaNorm: DiT Quantization through Mean-Centered Transformations* | ✅ | high | 均值中心化变换 + Hadamard 消除激活离群值 |
| `2605.28803` | *HoloQ-VLA: Uniform W4A4 Quantization of VLA Models* | ✅ | high | 已在 $\pi_{0.5}$/VLA 上实现 SVD·Hadamard 统一 W4A4 量化 |
| `2602.20309` | *QuantVLA: Scale-Calibrated PTQ for VLA Models* | ✅ | high | 免训 VLA+DiT 动作头激活量化 |
| `2404.00456` | *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* | ✅ | medium | 经典 Hadamard 旋转去离群值 4-bit 量化 |

#### 5. 终裁与控方复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（高置信度）。
- **控方复核**：`Veto-1` 在线去均值击败离线 1-Noise 校准、`add_bos=False` 稻草人、以及与 `arXiv:2402.17762` 重叠均成立；独立联网检索进一步补实外部已被 `CentriQ (2610.06260)`、`HadaNorm (2506.09932)`、`HoloQ-VLA (2605.28803)` 与 `QuantVLA (2602.20309)` 彻底占坑。仅按法医规范注明原 `.py` 脚本未入库，后续 0-GPU 验尸也应保留只读脚本入库以便复现。

#### 审计 2 补充（W2-09）

- 审计 2 将 `2605.28803` 记作「Ω-QVLA」；经 API 核对，该编号的标题是 *HoloQ-VLA: Uniform W4A4 Quantization of Vision-Language-Action Models*（与审计 1 一致），合并版按 API 标题记。


---

### W2-10 · GHOST-FLOW（32D 幽灵维劫持与推理对偶平均）

**命题与台账**：以推理期对偶平均消 28D 幽灵维噪声。台账：`L0_STOPPED`（`FALS-29`）。

**重算对账**（`p101_w210_ghost_flow_pilot.json` `n=32` 唯一态）：
|指标|宣称|重算|JSON key|一致|
|---|---|---|---|---|
|默认单流|62.50%|62.50%(20/32,12超时)|`default_single_k5`|是|
|对偶等壳|65.62%(平indep2)|65.62%(21/32);vs indep2 +0.00pp(3W/3L,p=1)|`ours_equi_anti2_k5`|是|
|对偶随机|56.25%(-6.25pp)|56.25%(18/32,1W/3L,p=0.625)|`ours_ghost_anti2_k5`|是|
|置零/单壳|28.12%/59.38%|28.12%(p=9.8e-4)/59.38%(p=6.3e-3)|`zeropad`/`equi_single`|是|
|翻转/列占比|43.75%/72.5-97%|14/32=43.75%/MW93-97%,7D78-88%|`ghost_flip`/`5bench`|是|

**源码（`run_p101_w210_ghost_flow_pilot.py`）**：`L206-280` 锁 `z_act`；`L571-605` 批等价 `1.34e-6`；`L320-381,L1171` Gate-A 正常熔断；`L513` 轨迹线性均值致闭环 Mode Averaging。
**Veto-1**：7 项基线全跑，`indep2` 与 `full_anti2` 均 `65.62%` 打平，`equi_single` 59.38%<原版。
**撞车**：`2506.06185`(Antithetic Noise,API核实,**high**)；`2610.09369`(API,medium)；`2609.27070`(API,medium)；`2605.25044`(API,low)；`lerobot#5335`。检索：`"antithetic" "diffusion"`、`"mode averaging" "flow matching"`、`"action padding" "pi0.5"`、`site:openreview.net "mode averaging"`。
**终裁**：🔴 **`CONFIRMED_DEAD`**。净增益零且撞车，修复线均证伪，`FALS-29` 成立。

---

### W2-12 · AO-Flow（单卡 Flow-RL 幽灵泄漏与正交球壳）

**命题与台账**：单卡 Flow-SDE GRPO 用 `±t*C_g` 与冻输入幽灵列消噪。台账：`L0_STOPPED`（`FALS-31`：“全 300M 5/5 臂 1–3 步坍缩 0%”）。

**重算对账**（`p105_w212_ao_flow_pilot.json` `basketball-v3` `n=16`）：
|指标|宣称|重算|JSON key|一致|
|---|---|---|---|---|
|Step-0 SR|0/6.2/12.5%|0/16,1/16(6.25%),Clamped 0/16,t1Only 2/16|`eval.*`|是|
|5 臂终态 SR|全 0.0%|5 臂均 0/16，16/16 撞 `max_steps=100` 超时|`eval.arm*`|是|
|步数/ratio|1-3步坍缩|u=0 连更**60步**(总60-120步);ratio=0.874-0.914|`train.arm*.history`|**否**|
|参数量|全 300M|693,422,112(430.1M 有效+263.3M 闲置 `lm_head`)|`n_trainable_params`|**否**|

**源码（`run_p105_w212_ao_flow_pilot.py` 对照 `W2-07 run_p92b`）**：
1. `L759,L1064`：复刻 `run_p92b:L401,L445` 修复前 `.mean(dim=(1,2))` Bug，20D 概率比缩 20×、KL 缩 400×，令 `clip=0.2` 失效（`u=0 ratio=0.874` 即联合概率崩至 $0.874^{20}=0.068$）。
2. `L1037-1086`：复刻 `run_p92b:L828` 修复前微批过冲，`optimizer.step()`（`L1086`）在 `minibatch=8` 内连更 60 步；缺 `target_kl`（比 `L898`）与长度权重（比 `L620`），未扫 `lr=3e-6`（无 LoRA 故无 `α/r` 问题）；`L1387` `eval_ids` 起点已 `0/16`（`W2-07` 证 8 卡 RLinf 该题亦 `0/2`）。

**Veto-1 与撞车**：`arm1/2/3` 同因 Bug 归零。撞车：`2510.25889`($\pi_{\text{RL}}$,API核实,medium)、`2505.05470`(API,low)、`2505.22094`(API,low)。检索：`"RLinf" "pi_RL"`、`site:openreview.net "Flow-SDE" "GRPO"`、`"stiefel" "gradient variance"`、`"action padding" "pi0.5"`。
**终裁**：🔴 **`CONFIRMED_DEAD`**（但 **`FALS-31` 定律无效**）。坍缩确系 `W2-07` 同款 `.mean()`+60 步过冲制造；然 `W2-13` 已证伪 `t*C_g`（-7.81pp），RLinf 93% 幽灵漂移照拿 73% MT50，1 行 `arm2` 已停漂移且低维 RL 撞 `W2-07`，不满足 `MISKILLED_BY_BUG` 物理前提。

#### 审计 2 补充（W2-12）

- **两路共识**：`run_p105_w212_ao_flow_pilot.py:L759, L1064` 的 `.mean(dim=(1, 2))` 违反 G20（联合 KL 被压小约 400×），再加上无 `target_kl`、无 KL 锚、没扫低 LR、留出任务 `sft_init=0/16`，这些配置都不足以支撑 `FALS-31`「单卡全参 300M Flow-RL 必崩」的结论。合并版统一口径：W2-12 仍判 🔴（等范数壳层假说已被无 Bug 的 `W2-13` 独立证伪），`FALS-31` 降为「未证实（受 G20 污染）」，`PLAYBOOK §13.9` 与 W2-07 引言停止把 P105 当铁证。
- 补充文献：`2609.27070`（*The Gaussian Is Enough: Flow-Matching Priors Do Not Help When Fine-Tuning Large Behavior Models*，API 已核实），W2-10/12/13 均适用。


---

### W2-13 · ISO-SHELL SFT（跨形态等球壳 SFT）

**命题与台账**：4D 少样本 SFT 用确定性 $t\cdot C_g$ 替 28D 随机噪声并冻幽灵切片。台账：`L0_FALSIFIED`（`FALS-36`）。

**重算对账**（`p108_w213_isoshell_sft_pilot.json` `n=64 mod50`）：
|指标|宣称|重算|JSON key|一致|
|---|---|---|---|---|
|Step-0 方差|52.94%→0.00%|52.944%(cos=0.716)→0.000%(1.0)|`step0_grad_audit`|是|
|幽灵能量/MSE|90.5/91%→0%,0.068→0.062|90.514/91.030%→0%,0.0678→0.0619|`weight_audit`/`loss`|是|
|Step-600 SR|48.44% vs 56.25%(-7.81pp)|31/64 vs 36/64(-7.81pp,0W/5L,p=0.0625)|`ckpt_evals.600`|是|
|零起点对比|53.12%持平|34/64 vs 34/64(+0.00pp,1W/1L,p=1.0)|`final_z0_diag_eval`|是|

**源码（`run_p108_w213_isoshell_sft_pilot.py`）**：`L937-989,L1480-1568` `mod50` 严隔离、训练集 `q01/q99`、`B=64` 累积、`L1643` 零漂移、`L1285-1308` 对齐无 Bug。`L1540-1560` 因 `arm3` 仅对 4D 求均值触发 `L1559` 裁剪（`gnorm 2.08→1.17` vs `arm0 0.52→0.14`），但 `arm3` MSE 更低且零起点打平，排除欠拟合——证实 28D 随机噪声起隐式正则作用。
**Veto-1**：`arm1/2a/2b` 已实现并测完 Step-0（`L1104-1237`），因 Fuse-1 早停跳过 GPU。
**撞车**：`2609.27070`(Gaussian Is Enough,API核实,medium)；`2604.25289`(API,low)；`2610.34356`(API,low)；`lerobot#5335`/`openpi#871`/`GR00T#741`。检索：`"input noise" "flow matching" "SFT"`、`site:openreview.net "flow matching" "Gaussian noise"`、`"action padding" "pi0.5"`、`site:openreview.net "pi0.5" "action padding"`。
**终裁**：🔴 **`CONFIRMED_DEAD`**。代码统计干净，代理改善反害闭环泛化，`FALS-36` 成立。

---

### FRONTIER-03 · VLARL-01 / CI-KL（语义剥离排雷）

**命题与台账**：认为 VLA 在线 RL 致反事实遵循暴跌，拟用跨指令 JS 锚定修复。台账：`FALSIFIED_STOPPED`（`FALS-19`）。

**重算对账**（`p81_frontier03_vlarl_cf.json` `RLinf-Pi05-SFT` vs `PPO`）：
|指标|宣称|重算|JSON key|一致|
|---|---|---|---|---|
|标准 LIBERO(n=20)|90.0%→95.0%(+5.0pp)|18/20→19/20(+5.0pp,1W/0L,p=1.0)|`overall_standard_libero`|是|
|CF `F.Touch`(n=60)|63.3%→61.7%(-1.7pp)|38/60(63.33%)→37/60(61.67%)(p=1.0)|`libero_cf_*.episodes`|是|
|CF `F.Succ`(n=60)|43.3%→50.0%(+6.67pp)|26/60→30/60(+6.67pp,6W/2L,p=0.289)|同上|是|
|CF `B.Touch/Succ`|43.3→40%/30→31.7%|26/60→24/60(40%)/18/60→19/60(31.7%)|同上|是|
|t=0 灵敏度|+16.96%|SFT 0.372343→PPO 0.435499(+16.96%)|`cf_lang_sens_l2_t0`|是|

**源码（`run_p81_vlarl_cf.py`）**：`L270-374` 严格 FP32、同源 `norm_stats` 哈希一致、`missing/unexpected=[]`；`L218-251,L470-620` 覆盖官方 `LIBERO-CF` 全 35 题 60 唯一初始态，锚定 90%/95% 证对齐无 Bug。
**Veto-1**：`P81` 为零训练排雷探针；因反事实反升，触发止损、零训练浪费，合理未跑 `CI-KL` 基线对比。
**撞车**：`2602.17659`(LIBERO-CF/CAG,API核实,**high**)；`2508.13446`(CAST,API,medium)；`2611.27401`(LDS,API,medium)；`2612.14234`(Write-Back,API,medium)；`2510.25889`($\pi_{\text{RL}}$,API,low)。检索：`"LIBERO-CF" "pi0.5"`、`"VLA" "reinforcement learning" "counterfactual"`、`"conditional mutual information" "VLA"`、`site:openreview.net "LIBERO-CF"`。
**终裁**：🔴 **`CONFIRMED_DEAD`**。130 题强 VLA-RL 下前提方向相反且赛道拥挤，`FALS-19` 成立。

#### 审计 2 补充（FRONTIER-03）

- 补充文献：`2603.11653`（*Simple Recipe Works: VLA Models are Natural Continual Learners with RL*，API 已核实），支持「VLA 在线 RL 不伤语义」，与本题的前提相反。


---

### CA-02 · Pre-Contact Idle AoI Scheduling（接触前空闲信息年龄调度）

**课题一句话**：在冻结 `π0.5` 异步执行中预读当前块夹爪跳变与减速拐点 $k_{\text{crit}}$，并在自由空间刻意让 GPU 空闲等待至 $t_{\text{crit}}-(\hat{d}_{75}+m)$ 再触发推理，以压低关键接触瞬间的 AoI 与调用次数。  
**台账原状态**：`FALSIFIED_STOPPED` / `L0_STOPPED`（`0.0 s` GPU 消耗，预审 RED 三面撞车清退）。

#### 一、宣称指标 vs 原始 JSON 亲手重算值

目录内无 GPU 实测结果（`p101_ca02_aoi_libero_pi05.json` 未生成），仅存 0-GPU 历史轨迹审计 `ca02_0gpu_libero_latency_audit.json`（数据源为已撤稿 `VLA-02` 的 `ideas/idea02_adartc/results_p71_audit/p71_*` 与 `results_4suites_fair/p75_*`）。

| 指标 | 宣称值（出处） | 亲手重算值 | JSON 路径 + key | 是否一致 |
|---|---|---|---|---|
| 10Hz 4 套件均值 SR | `85.84%`（`ca02_0gpu_libero_latency_audit.json`） | `85.835%`（`86.67/93.33/86.67/76.67`，各 `n=30`） | `summary_by_freq.10hz.mean_sr_pct` | 一致 |
| 20Hz 4 套件均值 SR / 跌落 | `57.50%` / `-28.34 pp`（`table1_0gpu_slack.md`） | `57.50%`（`63.33/50.00/63.33/53.33`）/ `-28.34 pp` | `summary_by_freq.20hz.mean_sr_pct` | 一致 |
| 10Hz / 20Hz 平均调用与 calls/flip | `21.78c (6.77x)` / `28.02c (4.24x)`（同上） | `21.78 (6.77x)` / `28.02 (4.24x)` | `summary_by_freq.{10hz,20hz}` | 一致 |
| 源日志单次推理耗时 | 隐含真实物理延迟悬崖 | `278.7–284.1 ms`（eager FP32，非编译栈） | `p71/p75_*.json -> episodes[].mean_infer_ms` | 揭示人造悬崖 |
| 局均夹爪跳变数（方法偏差） | `3.21 / 5.57` 等（`suite_breakdown`） | 逐局求均 `3.42 / 6.23`（原脚本用均值乘积近似） | `run_0gpu_vla02_delay_forensics.py:L59` | 轻微近似偏差 |

#### 二、关键源码行号核查

- `run_p101_ca02_aoi_pilot.py:L283-297`（`evaluate_gate_a_ca02`）：**重大缺陷（非冤杀 Bug）**——仅检验 `d_eager >= 5.0` 或 `(red_x >= 1.5 and d_eager >= -2.0 and d_p18 >= 7.0)`，完全未要求击败同场配置的 `gripper_only_lookahead`、`naive_pixeldiff` 与 `periodic_h10`。
- `run_p101_ca02_aoi_pilot.py:L415, L469`：强锁 `dtype=torch.float32` 与 `_attn_implementation = "eager"`，复刻 `VLA-02 (FALS-33)` 慢栈；且 `L94-114`（`sample_physical_tick_delay_field`）人造注入 `25%` 概率 `6–9 ticks (300–450 ms)` 相关重尾拥塞。
- `run_0gpu_vla02_delay_forensics.py:L58-60`：`est_flips_ep = flips100 * mean_steps / 100.0` 用均值乘积代替逐局乘积均值（实测如 `libero_spatial 20hz` 为 `5.57` vs `6.23`），属轻度统计口径粗糙。

#### 三、平凡基线（Veto-1）核查

源码 `L610-617` 虽把 `eager_async`、`periodic_h10`、`periodic_h18`、`naive_pixeldiff`、`gripper_only_lookahead` 写入评估列表，但：① `0.0 s` GPU 实跑（`p101` 从未执行）；② `L289` 熔断判定彻底绕过 `gripper_only_lookahead`（仅看 `eager` 与 `periodic_h18`），即使纯夹爪触发打平或反超也会被放行。

#### 四、独立联网撞车核验

| 来源 / ID | 标题 | arXiv API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `arXiv:2609.22587` | *React When You Need To: Event-Triggered Asynchronous Inference for VLA Policies* | 是（2026-09-18） | 高 | 直接撞车事件触发 VLA 异步重规划调度 |
| `OpenReview #26172` | *When to Launch Inference for Action Chunking under Latency?* | OpenReview 检索核实 | 高 | 直接形式化延迟下动作块发射时机元控制 |
| `arXiv:2612.16123` | *How Far Next: Interaction-Guided Adaptive Action Chunking (IGAC)* | 是（2026-12-10） | 高 | 用夹爪反馈+腕视+动作分歧自适应切换块长 |
| `arXiv:2604.04161` | *Adaptive Action Chunking at Inference-time for VLA Models* | 是（2026-04-05） | 中高 | 免训练推理期动作方差自适应块长 |
| `arXiv:2609.00908` | *Knowing When to Stop: Adaptive Action Chunking via Internal Cross-Attention* | 是（2026-09-01） | 中高 | 推理期自适应停止执行当前动作块 |
| `arXiv:2602.12978` | *Learning Native Continuation for Action Chunking Flow Policies (Legato)* | 是（2026-02-13） | 中 | RSS'26 解决异步块切换边界停顿与连贯性 |

检索词：`Q1` `"Age of Information" OR "event-triggered" "action chunking" inference scheduling`；`Q2` `"pi0" OR "pi0.5" OR "VLA" "event-triggered" OR "when to launch" asynchronous inference`；`Q3` `"React When You Need To" OR "How Far Next" action chunking VLA`；`Q4` `site:openreview.net "When to Launch Inference for Action Chunking"`。

#### 五、终裁与控方指控复核

- **终裁档位**：🔴 `CONFIRMED_DEAD`（置信度：高）。核心机制被 2026-04 至 2026-12 五篇论文/在审稿合围撞穿，0-GPU 证据全依托已撤稿 `VLA-02` 的 280 ms eager FP32 人工延迟悬崖，无独立可剥离真机/算法资产。
- **控方指控复核**：① “三面撞车 RED（`2609.22587` + `#26172` + `2612.16123`）”**完全成立**；② “Gate A 漏检 `gripper_only`”**成立**（准确指向 `run_p101_ca02_aoi_pilot.py:L289` 虽纳入列表却未进准入门槛）；③ “依赖人造重尾延迟悬崖（同根 `FALS-33`）”**成立**（源日志推理均值 `278.7–284.1 ms` 且脚本注入 `300–450 ms` 人造拥塞）。

---

### CA-03 · Latent-Sphere Momentum（潜球面动量多模态防塌缩）

**课题一句话**：在流策略滚动重规划时以 $z_n = \rho\,\mathcal{S}_K(z_{n-1}) + \sqrt{1-\rho^2}\,\varepsilon_n$ 保持精确 $\mathcal{N}(0,I)$ 边际并跨周期锁定模态，试图同时化解 $z=0$ 均值塌缩与 i.i.d. 采样振荡。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_CODE_AUDIT_FALS27`（`0.0 s` GPU 拦截，归档 `FALS-27`）。

#### 一、宣称指标 vs 原始 JSON 亲手重算值

目录内无 GPU 结果（`p100_ca03_momentum_*.json` 不存在），仅存 0-GPU 双机制对比审计 `ca03_0gpu_dual_regime_audit.json`（读自 `w207_rl_anatomy` 的 `p90` 与 `p91`）。

| 指标 | 宣称值（出处） | 亲手重算值 | JSON 路径 + key | 是否一致 |
|---|---|---|---|---|
| `Pi0.5 MT50 (P90)` `sft_iid` vs `z0_k5` / `z0_k2` | `43.0%` vs `47.0%` / `51.0%` | `43.0%` vs `47.0%` (`6W/10L, p=0.4545`) / `51.0%` (`9W/17L, p=0.1686`) | `backbones.pi05_mt50_p90.pooled_sr_pct` | 一致（强基座无塌缩） |
| `Pi0 MT50 (P91)` `sft_iid` vs `z0_k5` / `z0_k2` | `66.0%` vs `62.0%` / `63.0%` | `66.0%` vs `62.0%` (`8W/4L, p=0.3877`) / `63.0%` (`11W/8L, p=0.6476`) | `backbones.pi0_mt50_p91.pooled_sr_pct` | 一致（全量不显著） |
| `Pi0` Hard tier (`n=12`) `z0` 塌缩 | `-16.66 / -25.00 pp`（`table1_dual_regime_audit.md`） | `58.33%` vs `41.67%` (`2W/0L, p=0.500`) / `33.33%` (`3W/0L, p=0.250`) | `backbones.pi0_mt50_p91.tier_comparison.hard` | 数字一致，显著性不足 |
| `MULTIMODAL_16` vs 余下 34 题（`P91` 复算） | 宣称多模态硬题子集 | 16 题 `53.12% vs 34.38% (+18.75 pp)`；余 34 题 `72.06% vs 75.00% (-2.94 pp)` | `p91_pi0_mw_rl_anatomy.json -> results.{sft,sft_zero_noise_t0}` | 揭露挑题偏置 |

#### 二、关键源码行号核查

- `run_p100_ca03_momentum_pilot.py:L73-80, L392, L395, L451`：**致命 Double-Dipping 挑题偏置**——`MULTIMODAL_16_TASKS` 明确挑出 `P91` 中 `iid_beats_z0_episodes`（`ca03_0gpu_dual_regime_audit.json:L104-113`）覆盖的**全部 7 题**，并以同一 `seed=7, trials_per_task=2, ep_seed=stable_seed(7,"mw_reset",env,trial_id)` 复测（现场验证 `assembly-v3|0` `ep_seed=1327821918` 与 `P91` 逐位相同）。
- `run_p100_ca03_momentum_pilot.py:L298 vs L312`：**Gate A 漏检强基线**——文档注释 `L298` 约定须超 `static_seed_rho1 >= +3.0 pp`，但代码 `L312` 仅写 `passed = bool(d_van >= 7.0 and d_triv >= 5.0)`，未检验 `d_static`。
- `run_p100_ca03_momentum_pilot.py:L108`：`base[keep:] = z_prev[-1:]` 将同一向量复制进全部 `shift_k` 个尾部槽位，注入块内时间步秩 1 相关（单测 `U1` `L333-340` 仅测全局均值方差而漏检）。
- `analyze_ca03.py:L52` / `table1_dual_regime_audit.md:L10`：将 Hard 层（`n=12`）的 `-16.66/-25.00 pp` 与全集 `8 vs 4`（`n=100, p=0.388`）混写在同一句。

#### 三、平凡基线（Veto-1）核查

源码 `L413-421` 虽包含 `vanilla_iid`、`zero_init`、`act_ema`、`posthoc_lowpass`、`static_seed_rho1`，但：① `0.0 s` GPU 实跑；② `L312` 放走了 `static_seed_rho1`；③ `run_l40s_p100_ca03.sh:L12` 默认仅跑弱基座 `pi0`（逃避 `z0_k2=51% > 43%` 的强基座 `pi05`）。

#### 四、独立联网撞车核验

| 来源 / ID | 标题 | arXiv API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `arXiv:2305.10474` | *Preserve Your Own Correlation (PYoCo)* | 是（2023-05-17） | 高 | AR(1) 高斯保方差时间相关噪声先验原算子 |
| `arXiv:2602.12978` | *Learning Native Continuation for Action Chunking Flow Policies (Legato)* | 是（2026-02-13） | 高 | RSS'26 原生续接解决流分块跨边界振荡与停顿 |
| `OpenReview #59521` | *One Step Is Often Enough: Marginal-Aligned Warm Starts (MAWS)* | OpenReview 检索核实 | 高 | 时移历史块并保边际重加噪实现单步连续生成 |
| `arXiv:2607.04609` | *SEAM: Smooth Execution of Action-Chunked Motion* | 是（2026-07-06） | 高 | 免训练利用未执行尾段约束消除跨块模态切换抖动 |
| `arXiv:2605.24433` | *Smoother Action Chunking Flow Policy via POTR* | 是（2026-05-23） | 中高 | 先验修正正交信任域平滑流策略动作块边界 |
| `arXiv:2609.39038` | *Looking Back to Move Forward: Temporal Verification (TeV)* | 是（2026-09-30） | 中 | 时序验证器抑制跨块模态振荡 |
| `arXiv:2601.23087` | *CoLA-Flow Policy* / `2610.30735` *When One Step Is Enough* | 是（2026-01/10） | 中 | 潜空间时间连贯流；且多模型单步 $z=0$ 不坍缩 |

检索词：`Q1` `"flow matching" OR "diffusion" correlated noise OR "noise momentum" sequential control OR action chunking`；`Q2` `"pi0" OR "pi0.5" OR "flow policy" correlated latent noise OR temporally coherent noise action chunking`；`Q3` `"mode oscillation" OR "mode averaging" flow matching policy closed-loop action chunking`；`Q4` `site:openreview.net "Marginal-Aligned Warm Starts" OR "MAWS" OR "KI-VLA" flow policy action chunking`。

#### 五、终裁与控方指控复核

- **终裁档位**：🔴 `CONFIRMED_DEAD`（置信度：高）。强基座 `Pi0.5` 无均值塌缩（`z0_k2 51% > iid 43%`），`Pi0` 差距统计不显著（`p=0.388`），`L73` 事后挑题同种子复测，且算子（`PYoCo`）与具身流连续化（`Legato / MAWS / SEAM / POTR`）均已被正面抢发。
- **控方指控复核**：`FALS-27` 两项核心指控（`L73` 事后挑题同 `trial 0,1` 复测 + `Pi0.5` 无均值塌缩）**全部成立**；补充核出 `L312` 漏判 `static_seed_rho1` 与 `L108` 尾部噪声秩 1 复制问题。

#### 审计 2 补充（CA-03）

- `run_p100_ca03_momentum_pilot.py:L108` 把末步噪声重复粘贴到新露出的尾部槽位（`base[keep:] = z_prev[-1:]`），块内跨步相关系数可达 0.9025，与其自身 Theorem 1（联合边际不变性）矛盾（审计 1 已复核该行）。


---

### BD-01 · Dissipative-Flow-QP & Bifurcation-Hysteresis（CHAIN-D1/D2）

**课题一句话**：在冻结 `π0.5/π0` 流内环注入基于命令-本体残差的耗散投影（`D1`）并在停滞时用 4 路反对称探针做分叉迟滞锁模（`D2`），试图解决接触受阻与鞍点横跳。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_CODE_AUDIT_FALS27`（`0.0 s` GPU 拦截，归档 `FALS-27`）。

#### 一、宣称指标 vs 原始 JSON 亲手重算值

目录内无 GPU 实验结果（`p99_batchd_*.json` 未生成），仅存 0-GPU 历史数据盘点 `gate_a0_0gpu_phenomenon_audit.json` 与止损档 `FALS_BD01_0GPU_POSTMORTEM.json`。

| 指标 | 宣称值（出处） | 亲手重算值 | JSON 路径 + key | 是否一致 |
|---|---|---|---|---|
| `Pi0.5 MT50` 4 模式 / 失败超时率 | `43/47/48/51%`，Union `63%`，`fail_to=100%` | `43.0/47.0/48.0/51.0%` (`n=100`), `fail_to=100.0%` (`max_steps=100`) | `datasets_audited.pi05_metaworld_mt50.arm_summaries` | 一致 |
| `Pi0 MT50` 4 模式 / 失败超时率 | `66/62/62/63%`，Union `75%`，`fail_to=100%` | `66.0/62.0/62.0/63.0%` (`n=100`), `fail_to=100.0%` (`max_steps=100`) | `datasets_audited.pi0_metaworld_mt50.arm_summaries` | 一致 |
| `Pi0.5 LIBERO 4Suites` 常胜与覆盖 | `always=84.17%`, `unique=120`, `fail_to=100%` | `always=84.17%` (`unique=120`, 仅 `ep_idx in [0,1,2]`), `fail_to=100%` | `datasets_audited.pi05_libero_4suites.support_anatomy` | 一致（暴露 `3/50` 种子局限） |
| `SmolVLA LIBERO 4Suites` | `always=41.67%`, `bif=52.50%`, `fail_to=100%` | `always=41.67%`, `bif=52.50%`, `fail_to=100%` (`960 eps`) | `datasets_audited.smolvla_libero_4suites.support_anatomy` | 一致 |

#### 二、关键源码行号核查

- `run_batchd_flow_singularities_pilot.py:L366-384, L185-186, L286, L430-435, L481`：**触犯 P4 启发式补丁禁区**——`SingularityFlowController` 与算子共堆叠约 15 个手工经验常数（`stall_window_steps=15`, `stall_disp_thresh_m=0.0075`, `grip_active_thresh=0.04`, `min_cmd_disp_m=0.0080`, `jam_ratio_thresh=0.35`, `commit_chunks=3`, `nominal_step_gain_m=0.010`, `c_allow_base=0.04`, `flow_gain=0.85`, `hysteresis_weight=0.65` 等）。
- `run_batchd_flow_singularities_pilot.py:L1393` & `L1374`：**Gate A2 门槛放水**——`batch_d:L101, L120` 预注册须胜最强同频 Veto-1 `>= +5.0~+7.0 pp` 且胜 Vanilla `>= +7.0 pp`，但源码 `L1393` 放水为 `delta_vs_best_van < 6.25 or delta_vs_best_veto1 <= 0.0`（仅 1 局净胜即过关），且 `L1374` 计算的 `delta_vs_h1` 未进拦截条件。
- `run_batchd_flow_singularities_pilot.py:L1410-1422` & `run_l40s_batchd_pilot.sh:L20-33`：Phase 2 默认剔除 `veto1_highfreq_h1`（需显式加 `--include_highfreq_h1_in_full`，启动脚本未传）。
- `run_batchd_flow_singularities_pilot.py:L1290` & `L993-1010`：默认沿用 `max_steps=100`（`gate_a0` 自身刚证明 `max_steps=100` 下失败 `100%` 超时）；且 `chain_d2` 停滞时多跑 4×2 步共 `+8 NFE`，算力不对等 `veto1_isotropic_stall`（`L942-950`）。

#### 三、平凡基线（Veto-1）核查

源码 `L1323-1334` 在 Gate A 写入了 `veto1_terminal_dir_clip`、`veto1_isotropic_stall`、`veto1_z_lift_retract`、`veto1_highfreq_h1`，但：`0.0 s` GPU 执行；`L1393` 仅要求对同频 Veto-1 `> 0.0 pp` 并放过 `h1`；`L1421` 全量阶段默认删去 `h1`。

#### 四、独立联网撞车核验

| 来源 / ID | 标题 | arXiv API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `arXiv:2509.24243` | *SafeFlowMatcher: Safe and Fast Planning using Flow Matching with CBFs* | 是（2025-09-29） | 高 | 在流匹配生成期结合 CBF 预测-校正 QP 投影 |
| `arXiv:2607.29569` | *Safe Vision Language Action Models via Barrier Enhanced Flow Matching* | 是（2026-07-31） | 高 | 直接在 VLA 流速度场内嵌平滑障碍函数投影 |
| `arXiv:2511.05355` | *SAD-Flower: Flow Matching for Safe, Admissible, and Dynamically Consistent Planning* | 是（2025-11-07） | 高 | 测试期虚拟控制流 CBF 投影（立项即已引用） |
| `arXiv:2607.04609` | *SEAM: Smooth Execution of Action-Chunked Motion for VLA Policies* | 是（2026-07-06） | 高 | 免训练测试期解决流 VLA 跨块分叉模态横跳 |
| `arXiv:2602.12978` | *Learning Native Continuation for Action Chunking Flow Policies (Legato)* | 是（2026-02-13） | 中高 | RSS'26 消除分叉犹豫与停顿（`2605.24433` POTR 亦同） |
| `arXiv:2612.10781` | *The Illusion of Success* / `2607.17898` *Tight Assemblies* | 是（2026-07/12） | 中 | 分别先行揭示策略冻结与接触切锥流形几何 |

检索词：`Q1` `"flow matching" OR "diffusion" "CBF" OR "dissipative" OR "QP" projection test-time robot control 2025 2026`；`Q2` `"pi0" OR "pi0.5" OR "VLA" contact deadlock OR jamming test-time proprioceptive projection OR hysteresis`；`Q3` `"flow matching" bifurcation OR "mode commitment" OR "parasitic fixed point" robot manipulation 2025 2026`；`Q4` `site:openreview.net "flow matching" "CBF" OR "dissipative" OR "contact" "test-time" robot`。

#### 五、终裁与控方指控复核

- **终裁档位**：🔴 `CONFIRMED_DEAD`（置信度：高）。堆叠启发式状态机触犯 `P4`、私放 Gate A2 并剔除 `h1` 强对照、延续 `max_steps=100` 截断配置，且流内 QP 障碍投影（`SafeFlowMatcher` / `Barrier Enhanced Flow VLA`）与分叉防横跳（`SEAM` / `Legato` / `POTR`）均已撞车，`gate_a0` 仅系旧 JSON 盘点无独立可剥离增益。
- **控方指控复核**：`FALS-27` 与 `FALS_BD01_0GPU_POSTMORTEM.json` 两项指控（`P4` 启发式补丁堆叠 + `L1393` 放水 Gate A2 至 `>0.0 pp` 并于全量阶段 `L1421` 剔除 `highfreq_h1`）**全部精确成立**。

#### 审计 2 补充（BD-01）

- 补充文献：`2604.27147`（*How to Guide Your Flow: Few-Step Alignment via Flow Map Reward Guidance*，API 已核实）。


---

### BD-02 · STEIN-DARE-O2O（CHAIN-D3 零反传共形流离线到在线 RL）

**课题一句话**：用零 ODE 反传的一步 `dQ/da` 提案、参考流中点残差共形分位数门控与加权流回归，解决稀疏 0/1 奖励离线到在线 RL 的首轮雪崩与保守锁死。  
**台账原状态**：`FALSIFIED_STOPPED` / `STOP_CODE_AUDIT_FALS27`（`0.0 s` GPU 拦截，归档 `FALS-27`）。

#### 一、宣称指标 vs 原始 JSON 亲手重算值

目录内仅存止损元信息 `FALS_BD02_0GPU_POSTMORTEM.json`（`gpu_seconds_spent: 0.0`），预期实跑文件 `p100_batchd_d3_stein_dare_3d.json` 未生成。以下逐项核验止损档案声明与脚本配置：

| 指标 / 声明 | 宣称值（出处） | 亲手核查值 | 文件 / JSON 路径 | 是否一致 |
|---|---|---|---|---|
| 实耗 GPU 时长 | `0.0 s`（`FALS_BD02_0GPU_POSTMORTEM.json`） | `0.0 s`，无任何实验输出 JSON | `results/FALS_BD02_0GPU_POSTMORTEM.json -> gpu_seconds_spent` | 一致 |
| 离线演示数 / 预热步数 | `150` 条演示 / `250` 步预热（仅流分支） | `n_train_demos=150`（`L900`），`250` 步预热（`L670`）仅限 3 个流分支 | `run_d3_stein_dare_3d_pilot.py:L667-682, L900` | 一致 |
| 基座参数规模 | 缺 `>=3B` 强基座，仅 `hidden=512` | `FlowChunkPolicy(obs_dim=38, hidden=512, n_blocks=4)` | `run_d3_stein_dare_3d_pilot.py:L100, L490` | 一致 |
| 在线/离线混合比例 | `50/50` 仅流分支，SAC 零离线 | `128+128` (`L802-808`) vs `on_buf.sample(256)` (`L781`) | `run_d3_stein_dare_3d_pilot.py:L781, L802` | 一致 |

#### 二、关键源码行号核查

- `run_d3_stein_dare_3d_pilot.py:L667-682, L779-809`：**致命数据双标作弊（非冤杀 Bug）**——仅当 `method in ("bptt_flow_ql", "static_awr_o2o", "stein_dare_o2o")` 时才将 150 条全成功专家演示写入 `off_buf` 并跑 250 步 Critic TD 预热，且训练期 50/50 混采 `on_buf + off_buf`；而强对照 `dsrl_sac` 与 `resip_sac` 既无 `off_buf` 演示（稀疏 0/1 奖励冷启极不利），也无 Critic 预热（`L781` 纯采 `on_buf`）。
- `run_d3_stein_dare_3d_pilot.py:L100, L490-492, L899-901`：全片仅在低维 state 空间 `RoboMimic (square/can)` 上重训轻量 MLP `FlowChunkPolicy (hidden=512)`，无任何 `>=3B` 预训练 VLA 基座。（注：原止损引用的 `FALS-31`「单卡全参 1–3 步即坍缩」证据因 `W2-12 P105` 含 G20 `.mean()` Bug 已降为未证实，不再作为本题论据；本题仍由缺 `>=3B` 基座、只给己方 150 条演示与预热、算子未实现及重度撞车独立判死。）
- `run_d3_stein_dare_3d_pilot.py:L195-208, L266-289`：**方法↔公式严重脱节（G2）**——`batch_d:L131` 写逆流重构残差，源码 `L204-205` 实写 $v_{\text{ref}}(0.5a, 0.5)$（隐含 $z=0$ 单峰假设，多模态下必失真）；`L266-288` 实为确定性单位梯度上升 + AWR 回归，未实现 `RFM` Stein 算子；且 `L280` 注释写回退 `a_ref_det`，`L281` 代码却混回批次采样 `act_norm_b`。
- `run_d3_stein_dare_3d_pilot.py:L943-946`：`batch_d:L137` 要求胜 `Frozen >= +10 pp`、胜 `max(DSRL, ResiP) >= +7 pp`，`L946` 放水至 `+7 pp` 与 `> 0 pp`，且未检 `static_awr_o2o` 与 `bptt_flow_ql`。

#### 三、平凡基线（Veto-1）核查

源码 `L883` 列有 `bptt_flow_ql`、`static_awr_o2o`、`dsrl_sac`、`resip_sac`，但：① `0.0 s` GPU 执行；② `L667` 对 `dsrl_sac / resip_sac` 实施离线数据与预热饥饿，直接致残基线；③ `L946` 漏检 `static_awr_o2o`。

#### 四、独立联网撞车核验

| 来源 / ID | 标题 | arXiv API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `arXiv:2601.08136` | *Reverse Flow Matching (RFM)* | 是（2026-01-13） | 高 | ICML'26 Spotlight 0-BPTT Stein 后验流 RL 原算子 |
| `arXiv:2511.03828` | *DARE: Sample-Level Constraint Relaxation for O2O RL* | 是（2025-11-05） | 高 | ICML'26 样本级一致性动态松弛 O2O RL 原算子 |
| `arXiv:2605.13028` | *OCULAR: Local Conformal Calibration from Semantic Images* | 是（2026-05-13） | 高 | WAFR'26 局部条件共形动力学标定 |
| `arXiv:2502.02538` | *Flow Q-Learning (FQL)* | 是（2025-02-04） | 高 | 无需 BPTT 的流策略 O2O/离线 Q-Learning |
| `arXiv:2602.18117` | *FINO: Flow Matching with Injected Noise for O2O RL* | 是（2026-02-20） | 高 | 面向 O2O RL 的免反传流策略加噪探索与微调 |
| `arXiv:2605.03065` / `2605.12379` | *OGPO*（ICML'26）/ *DRIFT*（离散流 O2O RL） | 是（2026-05） | 中高 | 同期主流流策略 O2O RL 竞争基线均未纳入对打 |

检索词：`Q1` `"Reverse Flow Matching" OR "Stein" "conformal" "offline-to-online" reinforcement learning 2026`；`Q2` `"flow matching" "offline-to-online" reinforcement learning "backpropagation through time" OR "BPTT" 2025 2026`；`Q3` `"conformal" gate OR calibration "offline-to-online" reinforcement learning flow OR diffusion policy 2025 2026`；`Q4` `site:openreview.net "Reverse Flow Matching" OR "Stein" "offline-to-online" flow policy RL`。

#### 五、终裁与控方指控复核

- **终裁档位**：🔴 `CONFIRMED_DEAD`（置信度：高）。单边偷喂 150 条离线专家演示与 250 步 Critic 预热致残 `DSRL/ResiP` 基线，无 `>=3B` 基座且属 `RFM + DARE + OCULAR` 拼装并在 `FQL / FINO / OGPO` 拥挤赛道内无真增益空间（同时源码自身存在 `G2` 算子实现走样）。
- **控方指控复核**：`FALS-27` 两项核心指控（`L667` 双标偷喂离线演示与预热 + 缺 `>=3B` 强基座）**完全成立**；补充核出 `L195-208` 单峰 $z=0$ 残差失真、`L281` 回退目标错用 `act_norm_b` 及 `L946` Gate A 放水。

#### 审计 2 补充（BD-02）

- `run_d3_stein_dare_3d_pilot.py:L455` 构建离线库时漏加了 `L882` 的 +2.5 cm 外参偏移，`L195` 又用未偏移的 `ref_flow` 做共形门控，把对偏移的适应反向锁死。


---

### WILD-01 · 弹速卸载 VLA (Elastic Offload)

- **命题与台账**：牺牲 5× 物理速度换半显存无量化层流卸载跑大模型；原状态 `FALSIFIED_STOPPED`（`L0_FALSIFIED/FROZEN_INVALID`）。

#### 宣称 vs 原始 JSON 重算
| 指标 | 宣称值 | 重算值 | JSON+Key | 一致 |
|---|---|---|---|---|
| 3B 10%常驻 | `3.0GB(-74.6%)`, `2.56Hz`, `0.0` | `3006.3MB(25.4%,-74.6%)`, `390.96ms(12.10×)`, 差 `0.0` | `metrics_3b_doublebuf_pareto_l40s.json:rows[3]` | 是 |
| 3B 25%常驻 | `91.7%`, `0.71mm`, `~5.4×` | `91.7%`, `0.71mm`, `35689.8ms vs 208.7ms(171.01×)` | `metrics_3b_same_vram_l40s.json:wild01_offload25_3b_fp32` | 否 |
| Pilot `v=0/0.03` | `91.2%` / `34.3%` | `91.17±2.66%` / `34.33±4.13%` (`small_fast`: `97.00%`/`93.67%`) | `metrics.json:summary["0.00"/"0.03"]` | 是 |
| Pilot 50%卸载 | `1127.3MB`, `53.03×` | `1127.3MB(154.3% vs 730.7MB)`, `71.06ms(53.03×)` | `metrics.json:hw_bench.offload_50pct` | 是 |
| Colab 3D 93.8% | `summary_3d_mujoco_crossover_colab.md` | 仓内无 `.py` 与 JSON | — | 无法核实 |

#### 源码核查
- `run_3b_same_vram_showdown.py:L44-65`（Fatal）：`build_coord_episodes` 为 24 道纯文本整数加减题冒充 `±1mm` 坐标（Veto-6）。
- `run_3b_same_vram_showdown.py:L20-35,L171-173`（Major）：手写朴素 RTN 权重量化，显存为硬编码估算 `(est)`。
- `run_pilot.py:L199-210`（Major）：全张量 3-bit RTN 致 `quant_w3` 崩零（`0.0%`）。
- `run_pilot.py:L343-347`（Major Bug）：`elastic_time_offload_ours` 未调 `forward_layer_offload`（后者占 154.3% 显存/53× 慢），仅硬写 `speed_scale=0.20`。
- `run_3b_doublebuf_pareto_l40s.py:L57-77`（Major）：仅单步 Prefill，无 VLA 闭环。

#### 平凡基线（Veto-1）
`run_pilot.py` 同 50% 显存 `small_fast` 在 `v=0`（`97.00% vs 91.17%`）与 `v=0.03`（`93.67% vs 34.33%`）反杀本法；3B 仅差 1.5B `1/24` 题且未比真实 AWQ/W4A4。

#### 独立撞车核验（arXiv API 均已核实）
检索词：Q1 `"elastic" execution speed OR slow down robot policy inference latency VRAM tradeoff 2025 2026`；Q2 `"Qwen2.5" OR "OpenVLA" OR "pi0" layer offload quantization memory latency robot manipulation 2025 2026`；Q3 `"layer offloading" OR "CPU offloading" "vision-language-action" OR "VLA" latency execution speed robot manipulation`；Q4 `site:openreview.net "offload" "vision-language-action" OR "VLA" quantization latency`。
| arXiv ID | 标题 | API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2611.03103` | VLALagBench | 是 | 高 | 推理延迟与动态任务成功率悬崖 |
| `2608.15502` | EcoVLA | 是 | 中 | 实时约束端-边协同卸载 |
| `2610.25961` | PaceVLA | 是 | 中 | 变步频动作粒度自适应 |
| `2610.02666` | CHASE-VLA | 是 | 中 | W4A4 扩散动作头量化强基线 |
| `2303.06865` | FlexGen | 是 | 高 | CPU-GPU 层流卸载原系统 |

#### 终裁与控方复核
- **终裁**：🔴 `CONFIRMED_DEAD`（`high`）。
- **复核**：台账与 `FALS-16` 指控全成立（24 道整数题、假 RTN、无闭环、`v_crit=δ/τ` 平凡），且 Colab 3D 无源码 JSON、Pilot 已被小模型反杀。

---

### WILD-03 · Anti-Demo 故意搞砸教学

- **命题与台账**：紧预算混入刻意边界失败轨做排斥损失替代专家演示；原状态 `FALSIFIED_STOPPED`（`L0_FALSIFIED/STOPPED_CLEANLY`，FALS-08）。

#### 宣称 vs 原始 JSON 重算
| 指标 | 宣称值 | 重算值 | JSON+Key | 一致 |
|---|---|---|---|---|
| Square 3D `40+10anti` vs `50exp` `NomSR` | `31.2±6.8%` vs `43.8±6.8%` (`-12.6pp`) | `31.25±6.80%` vs `43.75±6.80%` (`-12.50pp`) | `metrics_square_3d.json:nom.chunk_40exp_10anti_ours/50_expert` | 是(0.1pp舍入) |
| Square 3D `40+10anti` vs `50exp` `PertSR` | `11.1±2.6%` vs `12.5±3.4%` (`-1.4pp`) | `11.11±2.60%` vs `12.50±3.40%` (`-1.39pp, t=-0.329`) | `metrics_square_3d.json:pert.chunk_40exp_10anti_ours/50_expert` | 是 |
| Square 3D `50exp+10anti_aug` | `41.7±0.0%` / `16.0±1.0%` | `41.67±0.00%` / `15.97±0.98%` (平`40_exp` `15.97%`) | `metrics_square_3d.json:nom/pert.chunk_50exp_10anti_aug` | 是 |
| 2D Pilot `N=20..80` | `99.0%..100%` | `98.96%..100%` (`expert_aug_bc`: `99.87%..100%`) | `results/metrics.json:summary` | 是 |

#### 源码核查
- `run_square_3d_antidemo.py:L174-180,L235-251`（OK，无 Bug）：标准化空间 `F.relu(margin-dist)`（`lam=0.08, margin=0.75`），5 组同超参、`48 eps × 3 seeds` 独立重置种子配对 CRN 公平评测，`-12.50 pp` 系 7-DoF 高维无向排斥推离窄流形所致。
- `run_pilot.py:L169-170,L283-284`（Major）：早期 2D 玩具曾硬编码已知悬崖方向（`x>-0.01` 推向 `-0.06`），真 3D 剥离后即现倒退。

#### 平凡基线（Veto-1）
真 3D 中全专家 `chunk_50_expert`（`43.75%`）与减量 `chunk_40_expert`（`33.33%` Nom / `15.97%` Pert）均战胜 `40exp_10anti_ours`（`31.25%` / `11.11%`）；玩具 Pilot 中 `expert_aug_bc`（`99.87%–100%`）亦占优。

#### 独立撞车核验
检索词：Q1 `"negative demonstrations" OR "failed demonstrations" repulsive imitation learning margin loss continuous control 2024 2025 2026`；Q2 `"NutAssemblySquare" OR "robomimic" failed trajectories negative demonstrations imitation learning 2024 2025 2026`；Q3 `"anti-demonstrations" OR "learning from failure" boundary demonstrations behavior cloning manipulation 2025 2026`；Q4 `site:openreview.net "failed demonstrations" OR "negative demonstrations" imitation learning manipulation 2025 2026`。
| arXiv ID | 标题 | API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2610.17709` | SCRIM: Where Small Mistakes Matter | 是 | 高 | 不可逆安全悬崖重加权 BC |
| `2604.16683` | Rewind-IL | 是 | 中 | 在线失败检测与状态回溯 |
| `2509.01746` | Fail2Progress | 是 | 中 | 真实机器人失败边界学习 |
| `2606.18328` | Recover, Discover, Plan | 是 | 中 | 失败恢复与规避规划 |
| OpenReview | Learning What to Do and What Not to Do (ICLR'26) | 未入 arXiv | 高 | 正反混合示范离线对比 BC |

#### 终裁与控方复核
- **终裁**：🔴 `CONFIRMED_DEAD`（`high`）。
- **复核**：`FALS-08` 与台账指控完全成立（干净代码无 Bug、真 3D 3/3 种子均跌 `-12.50 pp`），仅指出 `31.2-43.8=-12.6 pp` 实为 `31.25-43.75=-12.50 pp` 奇偶舍入。

---

### WILD-07 · 气象同化遮挡-触觉闭环 (ForcingDAS)

- **命题与台账**：遮挡触发免重训切换 Diffusion Forcing 固定滞后平滑 + RNE；原状态 `FALSIFIED_STOPPED`（`L0_FALSIFIED/STOPPED_CLEANLY`）。

#### 宣称 vs 原始 JSON 重算
| 指标 | 宣称值 | 重算值 | JSON+Key | 一致 |
|---|---|---|---|---|
| `occ=0.90` `smooth_rne` vs `ekf_bc` SR | `44.8%` vs `69.2%` | `44.79±25.85%` vs `69.17±22.86%` (`-24.38pp`) | `results_v2/metrics.json:summary["0.90"]` | 是 |
| `occ=0.90` 过力违规率 / MSE | `36.3%` vs `0%` | `36.25%`(Filter `64.38%`) vs `0.00%`; MSE `0.01565` vs `0.00009` | `results_v2/metrics.json:summary["0.90"]` | 是 |
| `occ=0.75` `smooth_rne` vs `filter/ekf` | `74.4%` vs `77.7%/71.9%`, 过力 `22.1%` | `74.38±17.55%` vs `77.71%/71.88%`, 过力 `22.08%` vs `0.00%` | `results_v2/metrics.json:summary["0.75"]` | 是 |
| `v1` `occ=0.90` SR | `21.7%` | `21.67±1.47%` | `results/metrics.json:summary["0.90"]` | 是 |

#### 源码核查
- `run_pilot.py:L147-160`（Major）：无机械臂悬浮刚体玩具，且触觉向量 `tact_sig` 直接按真值孔心方向 `rel_xy/err_xy` 生成（特权线索）。
- `run_pilot.py:L557-577,L608`（Minor Bug）：SDEdit 温启加固定 `0.035*randn` 与训练 `(1-t_s)*N(0,1)` 不匹配，且逐帧写回 `assim_rel` 致长遮挡误差滚雪球（MSE 为 EKF `173×`）并盲目下冲过力（`36.25%`）。
- `run_pilot.py:L479-508`（OK）：`ekf_bc` 用 5 行世界系 EMA 记忆即达 `0.00009` MSE 与 `0%` 过力。

#### 平凡基线（Veto-1）
`occ=0.90` 下 5 行世界系滤波 `ekf_bc`（`69.17%`, `0%` 过力）与无滤波 `bc_mlp`（`60.21%`, `0.21%` 过力）均大胜 `forcing_das_smooth_rne`（`44.79%`, `36.25%` 过力）；`W=6` 短窗同化在持续遮挡下必然输给持久世界坐标记忆。

#### 独立撞车核验（arXiv API 均已核实）
检索词：Q1 `"diffusion forcing" data assimilation OR tactile OR occlusion robot manipulation 2025 2026`；Q2 `"ForcingDAS" OR "2605.14285" OR "2506.05668" "RNE" diffusion forcing data assimilation robotics`；Q3 `"fixed-lag smoothing" diffusion policy occlusion tactile manipulation 2024 2025 2026`；Q4 `site:openreview.net "diffusion forcing" occlusion OR tactile manipulation OR state estimation 2025 2026`。
| arXiv ID | 标题 | API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2511.04812` | Multimodal Diffusion Forcing (ICRA'26 MDF) | 是 | **高（直接撞车）** | 已将 Diffusion Forcing 用于视触觉遮蔽重建与接触状态同化 |
| `2608.25798` | TacForcing | 是 | 中 | 以 Forcing 流式同化执行期触觉反馈 |
| `2605.14285` | ForcingDAS | 是 | 高（原算子） | 地球物理同化原方法 |
| `2506.05668` | RNE | 是 | 高（原算子） | 路径密度比引导原方法 |

#### 终裁与控方复核
- **终裁**：🔴 `CONFIRMED_DEAD`（`high`）。
- **复核**：台账与 `FALS-16` 指控全成立；另查出原文献库漏检了 ICRA'26 直接撞车论文 `MDF (2511.04812)`。

---

### WILD-08 · FlexiCache VLA 稳定性画像 KV 卸载

- **命题与台账**：`FlexiCache` 头稳定性 KV 卸载 + `SEKA` 谱纠偏；`FALS-07` 砍 `SEKA` 保留主干，后 `FALS-16`/台账全面冻结为 `FALSIFIED_STOPPED`（`FROZEN_INVALID`）。

#### 宣称 vs 原始 JSON 重算
| 指标 | 宣称值 | 重算值 | JSON+Key | 一致 |
|---|---|---|---|---|
| `SEKA` 3B 反伤 (FALS-07) | `99.8% → 42.1%` (`0/24`) | `α=1.0: 100% (99.84%)` → `α=1.15..2: 41.67..62.50% (0/24)` | `metrics_multiscale.json:models.*3B*.seka_sdpa_curve` | 是 |
| 3B@9.1K 静态 vs `+QFetch` | 静态 `57.5% vs 30.8%`; `+QFetch 100%` | 静态 `57.5% vs 随机30.8%`; `+QFetch1` **三者全 `100.0%` (`0.0pp`)** | `metrics_3b_layer_selection_l40s.json:acc_40eps` | 是 |
| 3B `4K/8K` 覆写 | `0.0%` | `T=6350/12771`: `fc_ov_acc=0.0%` (`Full=100%`) | `metrics_3b_longctx.json:lengths["4096"/"8192"]` | 是 |
| 3B@12.4K 五深度热图 | 静态 `78.7%`, `QFetch 100%` | 均值 `static=78.74%`, `qfetch=100.00%`, `sw=25.00%` | `metrics_3b_8k_heatmap.json:depths` | 是 |

#### 源码核查
- **全部 6 份 `.py`**（Fatal，Veto-6）：均为纯文本 `Qwen2.5` 大海捞针或合成矢量 MSE，**零图像 Token、零 VLA 策略、零真 3D 闭环**。
- `run_3b_8k_qfetch_heatmap.py:L123-125,L87,L142` & `run_3b_layer_selection_l40s.py:L148-150`（Major Bug）：无前缀缓存单跑问题取 **RoPE 前** `q_proj(pos=0)` 点乘 **RoPE 后**中段 Key。
- `run_l40s_multiscale.py:L47,L107,L121`（Major Bug）：朴素 `SEKA` 仅将整段 `k_proj` 乘 `α`，把 `"Cancel LEFT"` 旧词同放大。
- `run_3b_8k_qfetch_heatmap.py:L174` vs `.md:L8`（Minor）：代码表头 `Static Sink (StreamingLLM)` 手改成 `Static Volatile 20%`；`colab_batch18` 无对应 `.py`。

#### 平凡基线（Veto-1）
开 `QFetch`（照搬 `Quest`）后，**随机选层与最稳定层同达 `100.0%`**，稳定性选层 `0.0 pp` 增量；且全库**未测 LRU 驱逐或固定间隔 KV 基线**。

#### 独立撞车核验（arXiv API 均已核实）
检索词：Q1 `"KV cache" offloading "attention head" stability OR LRU OR "fixed interval" long context 2025 2026`；Q2 `"FlexiCache" OR "2511.00868" OR "SEKA" OR "2603.01281" KV cache offloading attention head stability`；Q3 `"KV cache" offloading OR compression "vision-language-action" OR "VLA" OR "embodied" long horizon 2025 2026`；Q4 `site:openreview.net "FlexiCache" OR "SEKA" OR ("KV cache" "VLA" offload) 2025 2026`。
| arXiv ID | 标题 | API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2511.00868` | FlexiCache (MLSys'26) | 是 | **高（零增量）** | 头稳定性分层 KV 卸载原方法 |
| `2406.10774` | Quest (ICML'24) | 是 | **高（零增量）** | `QFetch` min/max 页边界盒即 Quest 原算子 |
| `2603.01281` | SEKA | 是 | 高 | 原谱分解被误简化为标量缩放并在 3B 崩塌 |
| `2502.02175` | VLA-Cache | 是 | 高 | 真实 VLA 自适应视觉 Token KV 复用 |
| `2509.21354` | KV-Efficient VLA | 是 | 高 | 真实长程 VLA 分块 KV 压缩 |

#### 终裁与控方复核
- **终裁**：🔴 `CONFIRMED_DEAD`（`high`）。
- **复核**：`FALS-07` 与 `FALS-16`/台账指控（零增量、选层无效、覆写 `0%`、无具身闭环）全成立，后续冻结正确推翻了 `FALS-07`“保留主干”的早期判断。

---

### WILD-09 · CTMC 离散流 × Prophet 变步频

- **命题与台账**：CTMC 离散流（DFMP）+ Prophet Top-2 边际差早停；原状态 `FALSIFIED_STOPPED`（`L0_FALSIFIED/STOPPED_CLEANLY`，FALS-06，19s 止损）。

#### 宣称 vs 原始 JSON 重算
| 指标 | 宣称值 | 重算值 | JSON+Key | 一致 |
|---|---|---|---|---|
| `cflow_8/2/1` SR | `66.3% / 62.0% / 45.7%` | `66.28±5.09% / 61.98±2.67% / 45.70±7.82%` | `metrics.json:summary.cflow_*` | 是 |
| `dfmp_fixed_8/4/2/1` | `32.4% / 29.4% / 25.0% / 25.7%` | `32.42% / 29.43% / 25.00% / 25.65%` | `metrics.json:summary.dfmp_fixed_*` | 是 |
| `dfmp_prophet_0.15` | `17.6%`, `free 4.11 > trans 2.29` | `17.58±4.17%`, `avg=3.92`, **`free=4.11 > trans=2.29`** | `metrics.json:summary.dfmp_prophet_0.15` | 是 |
| `prophet_0.30..0.70` | `20.8% / 25.9% / 29.0%` | `20.83% / 25.91% / 29.04%`（全线 `free > trans`） | `metrics.json:summary.dfmp_prophet_*` | 是 |
| Pilot 耗时 | `19s`（台账）/ `17.0s` | `elapsed_sec = 17.0s` | `metrics.json:elapsed_sec` | 基本一致 |

#### 源码核查（重点审 17–19s 止损是否草率/有 Bug）
1. `run_pilot.py:L337-347,L353,L364`（Major Bug）：早停对含已解码维在内的全 4 维算 `min_margin`，且 `L342` 用 **`argmax` 覆写已解出 Token**，而常规步用 **`T=1.0 multinomial`**，致使 `prophet_0.15` 低于 `dfmp_fixed_1`（`17.58% < 25.65%`）。
2. `run_pilot.py:L41-165,L115,L392`（Major Bug）：代码仅 **4-DoF** 质点（虚标 6-DoF）；更将绕障双峰（`vy=±0.55`）设在 **`is_free`**，而 `is_trans` 位于过障后单峰 `v≈0`，任务结构自身导致 `free_nfe > trans_nfe`。
3. `run_pilot.py:L285,L362`（Minor）：未掩码位同算 CE；每次至多解 1 维非标准 CTMC 速率。

#### 平凡基线（Veto-1）
`dfmp_fixed_1..8`（`25.7%–32.4%`）严格 Pareto 支配全部 Prophet 配置（`17.6%–29.0% @ 3.92–6.87 NFE`）；固定 2 步连续流 **`cflow_2`（`61.98% @ 2.00 NFE`）** 全面优于所有离散方案。

#### 独立撞车核验
检索词：Q1 `"discrete flow matching" CTMC "early stopping" OR "adaptive" OR "margin" OR "Prophet" 2025 2026`；Q2 `"Discrete Diffusion VLA" OR "From Tokens to Actions: Discrete Flow Matching" robot manipulation 2025 2026`；Q3 `"adaptive" denoising steps OR "variable step" flow matching OR diffusion policy manipulation contact 2025 2026`；Q4 `site:openreview.net "Discrete Flow Matching" OR "Prophet" OR "discrete diffusion" action manipulation 2025 2026`。
| arXiv ID | 标题 | API 核实 | 重叠度 | 说明 |
|---|---|---|---|---|
| `2508.19982` | Prophet (ICLR'26 Oral) | 是 | 高（原算子） | 面向离散 NLP 词表的 Top-2 边际差早停 |
| `2508.20072` | Discrete Diffusion VLA | 是 | 高 | 已在 VLA 内做高置信先解码 |
| `2603.17834` | GeCO (NeurIPS'26) | 是 | **高** | 连续动作流自适应早停与接触精修 |
| `2610.30735` | When One Step Is Enough | 是 | 高 | 6 VLA 实证连续流 1–2 步已近饱和 |
| OpenReview | DFMP (ICLR'26) | 未入 arXiv | 高 | CTMC 离散流动作策略原工作 |

#### 终裁与控方复核
- **终裁**：🔴 `CONFIRMED_DEAD`（`high`）。
- **复核**：**17–19s Pilot 确含代码与任务设计 Bug（非标准干净证伪），但并非冤杀**：即使修 Bug，连续速度离散化平摊相邻 bin 质量仍令 `p_(1)-p_(2)` 失效，且 `cflow_2`/`2610.30735` 与 `GeCO` 已堵死变步频离散流路线。

---

### 梯队 D：0-GPU 概念拦截项

### REF-01 · 离线评估「流形法向恢复力盲区」

- **一句话**：指出现有指标漏测法向恢复导数，用汇聚对 `TRS/DRG` 零仿真选模（`L0_STOPPED`，已并入 `VAL-01`）。
- **重算/源码/撞车**：`H2` 宣称 `All26 drg_lin +0.268`/`MLP +0.620`，去 `mlp_iso_jac`(`NomSR 6.7–27.1%`) 后 `All24` 跌至 `+0.044`(`Can -0.639`)，`MLP6 -0.215`/`trs_cos -0.378`（输 `+jac_norm +0.333`）；`H1 All24` Top1(`70.8%`) 输 `neg_omn(72.8%)`。`run_stage3_robomimic_3d.py:365-372` 删 `race_exact` `cumprod`、`:293-295` 未屏蔽同轨、`:340-347` 混 `EMA+M=6`。`RACE(2611.05838)`、`2611.00283`、`2611.01565`(✅API) 覆盖命题。
- **终裁**：🔴 **`CONFIRMED_DEAD`**（`high`）。靠稻草人与 `+jac_norm` 虚撑，输 Veto-1 并撞 `RACE`；指控成立，新证 `MLP6 trs_cos` 为负及 `race_exact` 失真。

---

### REF-02 · 生成式策略潜噪声雅可比的瓶颈零空间坍缩

- **课题一句话**：`VAL-02` 的参考池源头问题——提出扩散/流策略在狭窄接触瓶颈处潜-动雅可比 $J_z(s)$ 发生相位依赖的各向异性坍缩，导致 `Best-of-N`（`RoboMonkey`）与 `DSRL` 失效，拟用零空间互补转向（`NSCS`）破局。
- **台账原状态**：`FALSIFIED_STOPPED` / `STOPPED_CLEANLY`（`evidence_level: L0_FALSIFIED`，随 `VAL-02` 止损；自身 0 独立代码与 JSON，档案见 `docs/pools/reference_problem_pool.md`，与同源衍生题 `REF-08` 共源）。
- **指标与源码复核**：实证全部依托宿主 `VAL-02`（`experiments/exp02_latent_bottleneck_collapse/` 9 份 JSON）。亲手复算证实：虽然 2D 玩具给出 `15.56×` 坍缩，但在真实 3D RoboMimic 中 `Can` 自由搬运期（`eRank=2.51`）反比抓取瓶颈（`2.82`）更坍缩，且 `Square` 条件数增幅在 L40S 复跑从 `+51.03%` 缩水至 `+19.71%`；真 `eigh` 投影 3D PPO（`run_stage3_robomimic_3d_nscs.py:L255-272`）仅 `9.4%/31.25%` 未显著胜出，Stage 3b SAC 更因未实现特征分解与 63D 维度爆炸（`run_stage3b_sac_3d.py:L135-145, L264`）以 `55.2%/34.4%` 垫底。
- **Veto-1 与联网撞车**：10 行全空间残差 `ResiP`（`2407.16677`）在 3D `Can/Square` 达 `72.9%/38.5%` 全面压制 `NSCS`。arXiv API 实名核实 **`PSS`（`2609.33765`）** 已发表 RoboMimic 前向谱各向异性与低维 SAC 子空间（且证明主方向优于最低响应方向），叠加 **`RFS`（`2602.01789`）**、`USR`（`OpenReview:DbBD2aT1OG`）与 **`LJS`（`2611.27338`）** 覆盖潜+残差与雅可比耦合转向。
- **终裁档位**：🔴 **`CONFIRMED_DEAD`**（置信度 `high`）。理论假设与实证均依托已双双落败且撞车的 `VAL-02` 线，先前台账“随 `VAL-02` 止损”及 `FALS-14` 结论成立，仅补充澄清：其 3D SAC 败北含代码错漏，但物理机理与新颖性均已不成立，无独立复活或转投价值。

---

### REF-03 · Flow Matching 少步推理离散夹爪-连续位姿频谱失步

- **一句话与台账原状态**：主张流匹配 1–4 NFE 推理因连续位姿（低频）与二值夹爪（阶跃奇点）频谱刚性失配引发 1–3 步相位错位；台账状态 `FALSIFIED_STOPPED`（`L0_STOPPED`，`0 代码 0 数据`，归档于 `docs/pools/reference_problem_pool.md:20,43-46`）。

#### 宣称指标 vs 原始 JSON 重算（与前提出处核对）
| 指标 | 宣称/参考值 | 重算值 | JSON 路径+key | 一致 |
|---|---|---|---|---|
| 少步（1–4 NFE）性能崩塌前提 | `REF-03` 假定夹爪失步致大幅掉点（`reference_problem_pool.md:46` 预估 60%+）；`VLA-06` 称 `K=1,2` 胜 `K=10` | `π0.5` `euler_1step_mean8=96.67% (232/240)`、`euler_1step_zero=95.42% (229/240)` vs `kstep=94.58% (454/480)`；`SmolVLA` `76.25% (183/240)` vs `72.08% (346/480)` | `ideas/idea06_flow_tts/results/l40s_3seed_zero_vs_ten_{pi05,smolvla}.json` → `runs.*.succ/n` | 一致（且强基座无 1-NFE 大崩塌；注 `VLA-06` 存在 `FALS-32` `inits[ep%3]` 采样瑕疵） |

#### 源码与平凡基线（Veto-1）核查
- `REF-03` 自身 **0 `.py`、0 JSON**，无代码 Bug 误杀。
- **Veto-1**：单独对夹爪通道设更大离散步长/独立阈值或直接 `K=2` 步 Euler（在 `π0.5` 达 95.4%–97.5%），均构成极强平凡基线。

#### 独立联网撞车核验
| arXiv ID | 标题 | API 核实 | 重叠 | 说明 |
|---|---|---|---|---|
| OpenReview | *OneRobo: Temporally Structured Distribution Matching for One-Step Robot Policies* | ❌ (`search_web` 核实 OpenReview 在审) | **high** | 在 `π0.5` 与 50 个 RoboTwin 任务上把**臂部低频 DCT 子空间**与**夹爪独立跳变监督**解耦至 1 步，完全覆盖核心切口。 |
| `2606.20135` | *Frequency-Aware Flow Matching (FAFM)* | ✅ `v2` (2026-06-18) | **high** | 对动作块做 DCT 频域流匹配并加一阶时间导数 Sobolev 正则，覆盖频谱平滑机制。 |
| `2609.10405` | *Frequency-Conditioned Flow Matching (FreqFM)* | ✅ `v1` (2026-09-09) | **high** | 显式在 DCT 频域对 VLA 动作进行频谱匹配先验与分频自适应平衡。 |
| `2609.39526` | *Discrete Forcing* | ✅ `v1` (2026-09-30) | **medium** | 联合离散粗粒度动作与连续去噪头做少步 VLA。 |
| `2610.30735` | *When One Step Is Enough* | ✅ `v1` (2026-10-22) | **high** | 实证 6 个 VLA 上 1 步 Euler 基本持平多步，直接动摇问题前提。 |
| `2606.05737` / `2604.05656` | *Let It Be Simple* / *SnapFlow* | ✅ 已核实 | **medium** | 分别用偏置 $t$ 采样与自蒸馏实现 1-NFE VLA（`98.75%`）。 |

检索词：`"OneRobo" "flow matching" OR "DCT" gripper openreview 2026`；`"Discrete Forcing" OR "STORK" OR "CHDP" "flow matching" robot action gripper 2025 2026`；`"mixed continuous" discrete "flow matching" OR "diffusion" step singularity stiffness gripper OR multimodal 2025 2026`；`"DeeR-VLA" "HiRT" "Spec-VLA" "DLSRL" "Discrete Forcing" arxiv id`。

#### 终裁与指控复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（confidence: `high`），无误杀。
- **控方复核**：三连撞车（`OneRobo` + `FAFM` + `FreqFM`）及前提反证（`2610.30735`）均成立；另纠偏早期 `A_l1pool.md:78` 将图像/图结构论文 `2604.15521 / 2607.28760 / 2610.32602` 混入机器人碰撞列表的瑕疵，剔除后仍被上述 4 篇具身文直接撞死。

---

### REF-08 · 稀疏奖励 RL 后训练中的切向过探索与法向零探索错位

- **一句话与台账原状态**：主张将 `VAL-02`（潜噪声雅可比 $J_z$ 各向异性与瓶颈零空间坍缩）延伸至稀疏奖励在线 RL，防止探索噪声沿切向消耗；台账状态 `FALSIFIED_STOPPED`（`L0_STOPPED`，`0 代码 0 数据`，明确作 `VAL-02` 延伸储备）。

#### 宣称指标 vs 宿主 `VAL-02` 原始 JSON 重算
| 指标 | 宣称值（出处） | 重算值 | JSON 路径+key | 一致 |
|---|---|---|---|---|
| 宿主 `Can` 3D SAC (`nscs_sac_ours`) | `55.2%` vs `ResiP 72.9%` / `DSRL 60.4%`（`FALS-14`） | `0.5521±0.1031` (`[0.5312,0.4375,0.6875]`) vs `resip 0.7291` / `dsrl 0.6042` / `zero_shot 0.6458` | `experiments/exp02_latent_bottleneck_collapse/results_stage3/metrics_sac_can_v2_3d.json` → `summary` | 一致 |
| 宿主 `Square` 3D SAC (`nscs_sac_ours`) | `34.4%` vs `ResiP 38.5%` / `DSRL 36.5%`（`FALS-14`） | `0.3437±0.0510` (`[0.3438,0.2812,0.4062]`) vs `resip 0.3854` / `dsrl 0.3646` / `zero_shot 0.3125` | `experiments/exp02_latent_bottleneck_collapse/results_stage3/metrics_sac_square_v2_3d.json` → `summary` | 一致 |

#### 源码与平凡基线（Veto-1）核查
- `REF-08` 自身 0 代码；核查宿主 `run_stage3b_sac_3d.py`: `L168-178` 中 `resip_sac` 仅为 5 行无门控 7D 动作残差，`nscs_sac_ours` 用 4 样本 `spread` 门控（`L135-145`）耦合 `56D z + 7D res`；`L315` 为纯稀疏终端奖励，`L276` 按维度缩放 `alpha_fixed`，**未见致残基线 Bug**，门控结构实测稳定败于 5 行全空间 `ResiP`（`Veto-1`）。

#### 独立联网撞车核验
| arXiv ID | 标题 | API 核实 | 重叠 | 说明 |
|---|---|---|---|---|
| `2609.33765` | *Principal Steering Subspaces for Online Adaptation of Frozen Generative Robot Policies (PSS)* | ✅ `v1` (2026-09-27) | **high** | 明确指出潜空间 RL 噪声对解码动作具强烈各向异性，用有限差分构造主导响应子空间供 SAC 控制并重采样正交补空间，在 RoboMimic 与 3B VLA 实证，**正面撞穿 `REF-08` 核心机制**。 |
| OpenReview | *RetraQ: Manifold-Constrained Critic Guidance for Flow Policies in RL* | ❌ (`search_web` 核实 OpenReview) | **high** | 利用预训练流策略几何做**切向梯度滤波与流形回缩**，直接切入切向/法向 RL 更新错位。 |
| `2606.01151` | *Lagrangian Perturbation Diffusion Steering (LP-DS)* | ✅ `v2` (2026-05-31) | **medium** | 拉格朗日信任域潜空间扰动 RL，RoboMimic/Adroit/Franka 实证。 |
| `2506.15799` / `2505.22094` / `2602.02481` | `DSRL` / `ReinFlow` / `Flow Policy Gradients` | ✅ 已核实 | **medium** | 领域既定强基线。 |
| `2610.04980` | *Geometry-Aware Preference Optimization (APO)* | ✅ `v1` (2026-10-04) | **low** | 实为**文生图扩散 DPO**（压制切向、放纵法向），非机器人 RL。 |

检索词：`"tangent" OR "anisotropic" "normal" exploration "latent" "diffusion" OR "flow" reinforcement learning robot 2025 2026`；`site:openreview.net "latent" "reinforcement learning" "diffusion" OR "flow matching" "subspace" OR "anisotropic" OR "RetraQ" OR "DLSRL"`；`"RetraQ" OR "Latent Policy Steering through One-Step Flow Policies" OR "DLSRL" OR "ProAct" reinforcement learning robot`；`"cascade" "routing" "diffusion" OR "flow matching"`（仅辅助区分）。

#### 终裁与指控复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（confidence: `high`），无误杀。
- **控方复核**：`PSS (2609.33765)` 撞车 + 宿主 `VAL-02` 实测败于 `ResiP`（`FALS-14`）两项核心死刑指控成立；关联引用的 `FALS-31`（单卡稀疏全参坍缩）因 `W2-12 P105` 含 G20 `.mean()` Bug 降为未证实，不影响本题判死；仅修正台账中将 T2I 论文 `APO (2610.04980)` 并列为机器人近邻的轻微误归类，去掉后仍被 `PSS` 与 `RetraQ` 及 `FALS-14` 彻底判死。

#### 审计 2 补充（REF-08）

- 两路都独立发现：台账把 `2610.04980`（*Geometry-Aware Preference Optimization for Text-to-Image Diffusion Models*）列为机器人近邻，属于误归类；真正的撞车文是 `PSS 2609.33765`，审计 2 另补 `LP-DS 2606.01151`。


---

### REF-10 · 历史动作初始化流匹配（A2A）的接触回撤惰性死锁

- **一句话与台账原状态**：主张以历史动作初始化 1-NFE 流匹配（`A2A`）在接触卡滞、滑脱或非平滑回撤时陷入不动点死锁，拟用“平滑段 A2A + 停滞切回高斯混合先验重置”解决；台账原经 `0-GPU` 查重清退为 `FALSIFIED_STOPPED`（`L0_STOPPED`，`0 代码 0 数据`）。

#### 宣称指标 vs 原始 JSON 重算
| 指标 | 宣称值（出处） | 重算值 | JSON 路径+key | 一致 |
|---|---|---|---|---|
| 实证/预算 | `0 代码 0 数据`（`master_idea_ledger.json:1058`；预计省 ~8.5h L40S） | 全仓无 `REF-10` 脚本或结果 JSON | N/A | 一致 |

#### 源码与平凡基线（Veto-1）核查
- 全仓 0 `.py`、0 JSON，不存在代码 Bug 误杀。
- **Veto-1**：停滞阈值硬切换为独立 `Gaussian-FM (K=2)`（或 `A2A + 固定尺度噪声注入`）即可实现几乎相同的脱困逻辑，且 `VLA-06`/`2610.30735` 显示高斯先验本身在 1–2 NFE 亦很强，压缩了 `A2A` 不可替代空间。

#### 独立联网撞车核验（重点复核 `STEP arXiv:2602.08245`）
| arXiv ID | 标题 | API 核实 | 重叠 | 说明 |
|---|---|---|---|---|
| `2602.08245` | *STEP: Warm-Started Visuomotor Policies with Spatiotemporal Consistency Prediction* | ✅ `v2` (2026-02-09) | **high** | **经 arXiv API 原文摘要核实：确切命中**。STEP 显式构建局部收缩映射的时空一致性 warm-start 动作，并专门针对真机易发的**执行卡死（execution stall）**提出**基于时间动作变化的速度感知扰动注入（velocity-aware perturbation injection）**，已在 9 个仿真基准 + 2 项真机任务上完成 2-step 实证（+21.6%/+27.5%）。虽未用 `A2A` 混合高斯插值形式，但**现象（warm-start 收缩停滞死锁）与解围核心（运动变化检测+自适应扰动破锁）均已正面抢先**。 |
| OpenReview | *Beyond Noise: Regulating How Much of the Prior Survives in Flow-Matching Robot Policies* | ❌ (`search_web` 核实 ICLR'27 OpenReview) | **high** | 直接研究流匹配策略中状态变化如何使先验失效，提出**状态条件调控“保留多少先验 vs 抑制/重置先验”**，补齐 `REF-10` 混合先验门控的最后一块差异化空间。 |
| `2605.13959` | *WarmPrior: Straightening Flow-Matching Policies with Temporal Priors* | ✅ `v1` (2026-05-13) | **high** | 用历史动作构造时序先验替代高斯分布拉直概率路径并延伸至先验空间 RL。 |
| OpenReview | *One Step Is Often Enough: Accelerating VLA Action Heads with Training-Free Marginal-Aligned Warm Starts (MAWS)* | ❌ (`search_web` 核实 OpenReview) | **medium** | 将上一块动作尾部平移并**重加噪对齐边缘分布**做 1 步热启动。 |
| `2606.17408` / `2606.23420` | *LeaP* / *LAFM* | ✅ 均已核实 | **medium** | 分别用状态条件源先验与潜动作原语库替换静态高斯先验（RoboTwin 15 题 / LIBERO-90 + 真机）。 |
| `2602.07322` | *Action-to-Action Flow Matching (A2A)* | ✅ `v2` (2026-02-07) | **medium** | 被诊断对象本身（RSS 2026）。 |

检索词：`"Regulating How Much of the Prior Survives" openreview ICLR 2027 OR "STEP" "2602.08245" warm-start stall`；`"MAWS" "warm start" OR "warm-start" "flow matching" OR "diffusion policy" robot OR openreview`；`"warm start" OR "warm-start" "flow matching" OR "diffusion" "stall" OR "fixed point" OR "modal" prior reset 2025 2026`；`site:openreview.net "Regulating How Much of the Prior Survives" OR "Marginal-Aligned Warm Starts"`。

#### 终裁与指控复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（confidence: `high`），**非误杀**。
- **控方复核**：早期 `A_l1pool.md` 与 `2026-12-13_icml2027_red_team_report.md` 曾误将 `REF-10` 捧为“唯一黑马”，系单路检索漏掉 `STEP`、`WarmPrior` 与 OpenReview *Beyond Noise* 所致。经独立 arXiv API 逐字核查 `STEP (2602.08245)` 摘要，其“warm-start 收缩致执行卡死 + 速度感知扰动破死锁”加上 *Beyond Noise* 的先验存活调控与 `WarmPrior/MAWS/LeaP/LAFM` 形成合围，2026-12-13 0-GPU 双路清退裁决完全正确。

---

### W2-05 · FLOW-CASCADE（双规模级联流式 VLA 路由）

- **一句话与台账原状态**：试图用“小模型（如 SmolVLA）+ 大模型（如 $\pi_{0.5}$）”双规模级联路由加速流式 VLA 推理；在 0-GPU 阶段即被 SAC 以 `Veto-1` 主动否决弃用，台账状态 `FALSIFIED_STOPPED`（`STOP_PRE_GPU_VETO1`，`L0_FALSIFIED`，0 代码、¥0 GPU 耗时，见 `docs/WAVE2_CANDIDATES.md:54`、`docs/PLAYBOOK.md:254`）。

#### 宣称指标 vs 原始 JSON 重算
| 指标 | 宣称值（出处） | 重算值 | JSON 路径+key | 一致 |
|---|---|---|---|---|
| 实证/消耗 | `0-GPU 速审拦截（¥0 GPU 耗时）`（`master_idea_ledger.json:1203`） | 全仓无 `w205` 目录或结果 JSON | N/A | 一致 |

#### 源码与平凡基线（Veto-1）核查
- 全仓 0 `.py`、0 JSON，无代码 Bug 误杀。
- **Veto-1（立项弃用主因完全成立）**：① 在静态 LIBERO 桌面基准上，**单模型长块 `LazyReplan`**（增大开环步长）或直接 1–2 步 Euler（`2610.30735` / `2606.05737`）即可把强模型 $\pi_{0.5}$ 推理均摊耗时压低 2–5×，无需在单卡同时常驻大小两套异构 VLA 权重（显存翻倍且切换开销大）；② 在接触关键帧若小模型不确定触发回退大模型，最坏单步延迟退化为 `T_small + T_large > T_large`，恰恰在最需要实时响应的接触瞬间制造更严重的延迟悬崖（同 `VLA-02 FALS-33` 痛点）。

#### 独立联网撞车核验（补齐原弃用记录空白）
| arXiv ID | 标题 | API 核实 | 重叠 | 说明 |
|---|---|---|---|---|
| `2410.05273` | *HiRT: Enhancing Robotic Control with Hierarchical Robot Transformers* | ✅ `v3` (2024-09-12) | **medium** | 慢速大模型提取不变表征 + 高频轻量控制头的经典快慢分层架构。 |
| `2411.02359` | *DeeR-VLA: Dynamic Inference of MLLMs for Efficient Robot Execution* | ✅ `v1` (2024-11-04) | **medium** | 同一 MLLM 内部多出口早退自适应计算量，免去双模型级联显存 tax。 |
| `2507.22424` | *Spec-VLA: Speculative Decoding for VLA Models with Relaxed Acceptance* | ✅ `v2` (2025-07-30) | **high** | 用小草稿模型 + 大模型松弛校验的推测执行加速 VLA。 |
| OpenReview | *DepthFlow-VLA: Routed Low-Noise Flow Refinement for Compact VLA Models* | ❌ (`search_web` 核实 OpenReview) | **high** | 用轻量路由器选择性触发低噪细化流解码阶段平衡延迟与精度。 |

检索词：`"cascade" OR "speculative" "VLA" OR "vision-language-action" small large model routing fast slow 2025 2026`；`site:openreview.net "VLA" cascade OR speculative OR routing "small" "large" "action chunk" OR "flow matching"`；`"model cascade" OR "speculative" "VLA" "small" "large" "DeeR-VLA" OR "HiRT" OR "SwitchVLA" OR "DepthFlow-VLA"`；`"cascade" "routing" "diffusion" OR "flow matching" "small" "large" inference latency 2025 2026`。

#### 终裁与指控复核
- **终裁**：🔴 **`CONFIRMED_DEAD`**（confidence: `high`），无误杀。
- **控方复核**：SAC 在 0-GPU 阶段给出 `Veto-1 (LazyReplan)` 前置否决完全准确且高效；本次补查进一步证实该方向外围亦已被 `HiRT`、`DeeR-VLA`、`Spec-VLA` 与 `DepthFlow-VLA` 占满，绝无重启价值。

#### 审计 2 补充（W2-05）

- 新撞车 `2610.21160`（*When to Ask for Help: A Decision-Theoretic Account … Slow-Module Scheduling in Dual-System VLA*，2026-10-15，API 已核实）：在双系统 VLA 上证明固定周期刷新与闭环 Oracle 只差约 2.4%，进一步封死级联路由的增益空间。


---

## 附录 A：引用文献 arXiv 官方 API 批量核验

审计 1 把 35 份分区 JSON 中全部 `collisions` 的 arXiv 编号（共 154 个）用 `export.arxiv.org/api/query?id_list=` 批量回查：**154 / 154 存在**，审计员所写标题与 API 标题的词重叠率均 ≥30%，没有张冠李戴。审计 2 报告中出现、但审计 1 未引用的另 13 个编号也已回查，**全部存在**。并集共 167 个；审计 2 复核时又从正文多编号单元格里抽出 20 个未进入 `collisions` 字段的编号，审计 1 回查后也全部存在。**全报告共 187 个 arXiv 编号，全部真实存在。**下表只列四档判定直接依赖的关键撞车文：

| arXiv | API 标题 | 发布 | 涉及课题 |
|---|---|---|---|
| `2609.34599` | The Low-Rank Structure of VLA Reinforcement Learning | 2026-09-28 | `W2-07` |
| `2611.26627` | RL Post-Training in Diffusion Transformers Is Activation Steering | 2026-11-19 | `W2-07` |
| `2611.39685` | Parameter-Efficient Multi-Task Reinforcement Learning for Vision-Language-Action Models | 2026-11-29 | `W2-07` |
| `2512.15020` | ISS Policy : Scalable Diffusion Policy with Implicit Scene Supervision | 2025-12-17 | `W2-14` |
| `2505.23705` | Knowledge Insulating Vision-Language-Action Models: Train Fast, Run Fast, Generalize Better | 2025-05-29 | `W2-14` |
| `2509.20952` | Flow Matching in the Low-Noise Regime: Pathologies and a Contrastive Remedy | 2025-09-25 | `W2-14` |
| `2609.35454` | Manifold-Stable Flow Matching | 2026-09-28 | `VAL-01` |
| `2611.05838` | RACE: Calibrated Cumulative Scoring for Rollout-Free Robot Policy Checkpoint Selection | 2026-11-04 | `REF-01`, `VAL-01` |
| `2609.33765` | Principal Steering Subspaces for Online Adaptation of Frozen Generative Robot Policies | 2026-09-27 | `REF-02`, `REF-08`, `VAL-02` |
| `2407.16677` | From Imitation to Refinement -- Residual RL for Precise Assembly | 2024-07-23 | `REF-02`, `VAL-02` |
| `2610.14997` | Barrier-Constrained Guidance For Real-time Asynchronous VLA Execution | 2026-10-10 | `VLA-02` |
| `2612.10747` | How Smooth Can Real-Time Action Chunking Be? Success--Smoothness Trade-offs of Inference-Time Guidance | 2026-12-07 | `VLA-02` |
| `2610.30735` | When One Step Is Enough: An Empirical Study of Euler Integration in Flow-Matching Policies | 2026-10-22 | `CA-03`, `REF-03`, `VLA-06`, `WILD-09` |
| `2606.05737` | Let It Be Simple: One-Step Action Generation for Vision-Language-Action Models | 2026-06-04 | `VLA-06` |
| `2604.05656` | SnapFlow: One-Step Action Generation for Flow-Matching VLAs via Progressive Self-Distillation | 2026-04-07 | `VLA-06` |
| `2610.37196` | Selectable Headroom: How Much Best-of-N Can Gain in World Action Models and Where to Find It | 2026-10-27 | `CA-01` |
| `2602.08245` | STEP: Warm-Started Visuomotor Policies with Spatiotemporal Consistency Prediction | 2026-02-09 | `REF-10` |
| `2506.06185` | Antithetic Noise in Diffusion Models | 2025-06-06 | `W2-10` |

非 arXiv 文献（OpenReview 在审稿/审稿意见，仅经 `search_web` 命中公开页核实，未能 API 二次核验）：

- `VAL-02`：OpenReview:DbBD2aT1OG — *Unified Latent Steering and Residual Refinement for Online Improvement of Diffusion Policy Models (USR)*
- `VLA-06`：OpenReview:ICLR2027_MAWS — *One Step Is Often Enough: Accelerating VLA Action Heads with Training-Free Marginal-Aligned Warm Starts*
- `CA-01`：OpenReview:ICLR2027-Sub51955-Reviewer3bcr — *Official Review by Reviewer 3bcr on 'Evaluating Test-Time Scaling in Robot Policies and World Models'*
- `VLA-04`：OpenReview-2026 — *ReView: Give the Policy Its View Back: Recovering Frozen Visuomotor Policies from Camera Drift*
- `CA-02`：OpenReview:#26172 — *When to Launch Inference for Action Chunking under Latency?*
- `CA-03`：OpenReview:#59521 — *One Step Is Often Enough: Accelerating VLA Action Heads with Training-Free Marginal-Aligned Warm Starts*
- `WILD-03`：OpenReview:ICLR26 — *Learning What to Do and What Not to Do: Offline Imitation from Expert and Undesirable Demonstrations*
- `WILD-09`：OpenReview:ICLR26-DFMP — *From Tokens to Actions: Discrete Flow Matching for Visuomotor Policy Learning*
- `REF-03`：OpenReview — *OneRobo: Temporally Structured Distribution Matching for One-Step Robot Policies*
- `REF-08`：OpenReview — *RetraQ: Manifold-Constrained Critic Guidance for Flow Policies in RL*
- `REF-10`：OpenReview — *Beyond Noise: Regulating How Much of the Prior Survives in Flow-Matching Robot Policies*
- `REF-10`：OpenReview — *One Step Is Often Enough: Accelerating VLA Action Heads with Training-Free Marginal-Aligned Warm Starts (MAWS)*
- `W2-05`：OpenReview — *DepthFlow-VLA: Routed Low-Noise Flow Refinement for Compact VLA Models*

完整核验清单见同名 `.json` 的 `arxiv_verification` 字段。

## 附录 B：仓内缺失、无法从原始数据复核的产物

| 课题 | 缺失物 | 影响 |
|---|---|---|
| `W2-14` | 台账声称的 `experiments/w214_atgd_flow/` 与 `novelty_audit_log.json` 在 `main@f919b0b` 中不存在 | 无法核实 \(w(t)\) 的方向约定与实现；只能做概念级判定 |
| `W2-09` | `run_p97_w209_homo_rms_pilot.py` 提交前已删除，git 全历史无源码 | `rel_L2` 只能采信 `FALS_W209_0GPU_POSTMORTEM.json`；Veto-1 与撞车已足以判死 |
| `VLA-06` | `results/l40s_3seed_k2zero_{pi05,smolvla}.json` 的生成脚本未入库 | 该次运行的精确参数无法锁定；不影响伪种子与撞车结论 |
| `VAL-01` | Stage 4a（Colab T4）与 Stage 4b（`P72`）无任何 JSON / log | 真 RGB + 外力的 `+0.84 pp` 只能凭 summary 与源码交叉印证 |
| `WILD-01` / `WILD-08` | `summary_3d_mujoco_crossover_colab.md`、`colab_batch18_multineedle.json` 无生成脚本 | 只能核对产物数字 |
| `VLA-01` | `*_server.log` 缺失 | "KV 泄漏 98.2%" 无法复算；主结论由 12 份 JSON 支撑 |

## 附录 C：给主仓的修订建议（本次未改动，供负责人决定）

1. **`FALS-31` 降级**：将"单卡小 batch 稀疏奖励下全 300M Action Expert 必坍缩"从定律降为"未证实"，并在 `docs/PLAYBOOK.md §13.9` 删除以 `W2-12 P105` 为"实证铁证"的表述（证据：`experiments/w212_ao_flow/run_p105_w212_ao_flow_pilot.py:L759,L1064` `.mean(dim=(1, 2))`，无 `target_kl`）。
2. **`W2-07` 查重日志补漏**：`experiments/w207_rl_anatomy/novelty_audit_log.json` 补 `2611.26627`（high）与 `2510.25889` πRL（权重来源，手稿漏引）。
3. **`W2-07` Step 2 启动脚本**：`run_l40s_w207_step2_lr_sweep.sh` 改为 `--max_steps 200 --eval_max_steps 200`、`--num_iters ≥ 24`、`--span25_sweep_lrs "2e-3,2e-2,6e-2"`（或对 `delta_A` 按 \(\sqrt{D/25}\) 重参数化后再共用 LR 网格），并加 `cudnn.deterministic=True` 与 P110 的确定性种子不变性检查；Step 2 同场加入 PE-RL 式步长匹配 LoRA。
4. **`W2-07` 手稿事实错误**：`main.tex:L127` 的 16/16 `norm_stats` 一致（实为 12/16，ManiSkill 4/4 不一致）、`427M`（实 430.1M）、\(r_{90}\approx5.7\)（π0.5 8 对均值 8.48）、"zero-shot unseen ML45-OOD"（5 题均在 MT50 SFT 见过）、"+47 pp over LoRA"（来自 α/r=16 + `.mean()` 致残基线）须全部改正；`verify_w207_numbers.py:L255` 读不存在的键导致 `id90` 按 n=100 计算。
5. **`W2-14` 台账**：在目录真正入库前，台账 `artifacts` 不应指向不存在的路径。

## 附录 D：方法与局限

- 复算全部为单进程 Python 读原始 JSON（McNemar 精确检验、任务聚类 bootstrap 5,000 次）；未运行任何模型、仿真或训练。
- 分区审计员之间不共享上下文；主审对 `W2-07` P110、`run_w207_step2_3_fair_rl.py` `Span25`、`VLA-06` `l40s_kstep_tweedie_discovery.py:L241`（`inits[ep % len(inits)]`）、`W2-12` `run_p105:L759/L1064` 做了逐行抽检，均与分区结论一致。
- 两路审计独立成稿、逐条对照后合并；分歧（`W2-07` 档位、`W2-12` 的 `.mean()` 定性）经书面往来达成一致，见 §〇·二。审计 2 独有的行号发现以「审计 2 补充」标注；其中 `W2-07`（P92A 通道拆分数字）、`W2-14`（lint `L316`）、`CA-03`（`L108`）已由审计 1 复核。
- 撞车判定依赖 2026-12-13 当日可检索到的 arXiv/OpenReview；OpenReview 在审稿仅凭公开页核实。
