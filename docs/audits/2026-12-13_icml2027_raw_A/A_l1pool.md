# Auto-Research L1/L2 储备条目全量法医盘点、黑马筛选与组合重叠审计报告

> 审计人 ID：`l1pool` ｜ 基准仓库：`auto-research` (`commit 2a261e5`，严格只读，0 修改 / 0 跑卡 / 0 发聊天)
> 事实核对口径：不采信仓库内自评结论，所有有数据条目的结论均从 `results/*.json` 与 `run_*.py` 源码逐项核验/复算，文献编号全部来自本次 `search_web` 或仓库已核验记录。

---

## 一、全仓条目清点与范围界定

核对 `docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md`、`docs/ideas/master_idea_ledger.json` 与 `dashboard/idea_tags.json`（全仓共 57 条，另加 0-GPU 未建目录即驳回的 `W2-11`）：
- **排除的 6 篇已入选论文**：`VLA-06`（L5，`ideas/idea06_flow_tts`）、`VLA-02`（L5，`ideas/idea02_adartc`）、`W2-07`（L5，`experiments/w207_rl_anatomy`）、`BENCH-01`（L5，`experiments/bench01_rank_inversion_dafc`）、`BENCH-04`（L5，`experiments/bench04_wm_evaluator_audit`）、`CA-01`（L2 活跃推进，`experiments/ca01_bon_mirage`）。
- **已转 L0 止损（39 条）**：含早期 `L1_STAGED` 的 `W2-08`（`FALS-30`）、`W2-10`（`FALS-29`）、`W2-12`（`FALS-31`）、`VAL-02`（`FALS-14`）等均已入 `L0`。
- **本次审计的 L1/L2 静态储备/暂停条目共 12 项**：
  - **10 项 `L1_RESERVE`**：`CA-02`、`BD-03`、`REF-01`、`REF-03`、`REF-04`、`REF-05`、`REF-07`、`REF-08`、`REF-09`、`REF-10`；
  - **2 项 `L2` 暂停/冻结储备**（`IDEA_TAXONOMY_AND_AUDIT_INDEX.md` 与 `master_idea_ledger.json` 将其与上述 10 项并列为“其余 12 项暂停/静态储备”）：`VAL-01`（由 `REF-01` 晋级，熔断暂停）、`RUA-03`（冻结储备）。

---

## 二、12 项 L1/L2 储备条目逐条审计

### 1. `VAL-01`（`experiments/exp01_restoring_field_blindspot/`，含源头 `REF-01`）
- **通用 ML 核心机制**：对条件速度场/策略 $\pi_\theta(s)$（特别是 OT 直线流 $v^*(x,t,s)=(a^*(s)-x)/(1-t)$），利用离线数据中的局部近邻汇聚对 $(s_i, s_j)$ 构造一阶差分回归正则以强化流形法向恢复反馈 $\partial\pi/\partial s_\perp$，并用线性内积对齐分数替代二次残差来做无偏离线模型选择。
- **已有证据与原始 JSON 复算**：
  - **JSON 存在性**：Stage 1 (`results/metrics.json`)、Stage 2 (`results_stage2/metrics_stage2.json`、`metrics_stage2b_ot_ablation.json`) 及 Stage 3/3b（`results_stage3/` 下 22 份 JSON）均有原始记录；**但 `summary_stage4_visuomotor_colab.md` 所称的 Stage 4a（Colab T4）与 Stage 4b（`P72` L40S Seed0 真 RGB + `xfrc_applied` 外力：`89.17%` vs `88.33%`，`+0.84 pp`，`EEF40N -10.0 pp`）在仓库内无任何 `results/*.json` 落盘，无法从原始 JSON 复算**。
  - **原始 JSON 复算揭示三大内伤**：
    1. **3D 5-seed 主实验效果微弱且与 Prop.1 理论自相矛盾**：复算 `H_obs=2`、`150 demos`、`3 tasks × 5 seeds`（`metrics_stage3_h2_s0.json` + `metrics_stage3b_*`）原始 `raw_records` 末轮均值：`flow_std PertSR = 62.5%`，`flow_vctrc_x1 = 69.0%`（`+6.5 pp`, 15 对配对 $t = 2.7545, df=14$），而**理论唯一无偏的 `flow_vctrc_sep` 仅 `65.0%`（`+2.5 pp`, $t = 0.916$, 完全不显著）**，反而不如理论被证伪的“错项”`flow_vctrc_mid_bad`（`66.5%`, $t=1.362$；在 `Can` 上 `mid_bad 73.8%` 甚至高于 `x1 71.2%` 和 `sep 67.1%`）！且 3 个单任务各自均不显著（且跨任务均值未过 `+7 pp` 门禁）。在 `d50`（50 demos）和 `h1`（1-step obs）3-seed 汇总中，`flow_vctrc_sep` 也分别仅 `+5.8 pp`（`56.0%→61.8%`）和 `+6.9 pp`（`70.8%→77.8%`），`mlp_ctrc_ours` 在 `d50` 为 `0.0 pp`、在 `h1` 反跌 `-1.6 pp`。
    2. **Stage 3/3b 的 `PertSR` 并非物理外力，而是带特权 `object-state` 观测下的执行步高斯动作噪声**（`common/robomimic_vec_env.py:18-24,262-270`）；`metrics_stage3_repr_robust.json` 显示用 `clean_state` 挖掘在 `Can` 上 `PertSR` 仅从 `70.1%` 升至 `72.9% (+2.8 pp)` 且 `NomSR` 从 `95.1%` 跌至 `91.0% (-4.1 pp)`。
    3. **离线选模线（`DRG / trs_cos`）剔除稻草人后崩溃**：直接对 `H_obs=2` 5-seed `raw_records` 复算 Spearman $\rho$（`PertSR`）：在 `Can` 上，含 `mlp_iso_jac` 时 `trs_cos / drg / drg_lin` 即为负相关（`-0.293 / -0.287 / -0.280`）；**剔除崩溃稻草人 `mlp_iso_jac` 后，`Can` 上恶化至 `-0.592 / -0.637 / -0.628`（比 `val_mse` 的 `-0.513` 更差）**，`Lift` 上 `trs_cos = +0.342` 亦输给 `omn (+0.375)` 与 `race_exact (+0.362)`，仅 `Square` 为 `+0.449`（vs `race_exact +0.337`）。
- **2024–2026 文献查重**：
  - `arXiv:2601.01003` (*Contractive Diffusion Policies: Robust Action Diffusion via Contractive Score-Based Sampling with Differential Equations*, ICLR 2026) —— 对采样 ODE score Jacobian 施加收缩正则；
  - `arXiv:2609.35454` (*Manifold-Stable Flow Matching*) —— 动作流形 PCA 收缩投影；
  - `arXiv:2611.05838` (*RACE: Calibrated Cumulative Scoring for Rollout-Free Robot Policy Checkpoint Selection*) & `arXiv:2611.00283` (*Does Validation Loss Predict Real-Robot Success?*)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。该线已累计消耗 ~34h L40S（约 11 万局），在低维特权 3D 上仅拿到微弱/理论倒挂结果，在真 RGB+物理外力 `P72` 上触顶失败（`+0.84 pp`、`EEF40N -10 pp`），再投 2–10h 无法逆转“高维像素/强基座下无稳定净增益”的结构天花板。

### 2. `REF-01`（`docs/pools/reference_problem_pool.md`）
- **通用 ML 核心机制**：同 `VAL-01` 的离线选模分支（用状态邻域汇聚动作差分替代 on-manifold 残差，评估闭环恢复导数 $\partial\pi/\partial s_\perp$）。
- **已有证据**：无独立 JSON，已全部晋级并合并至 `VAL-01`。
- **2024–2026 文献查重**：同 `VAL-01`（`arXiv:2611.05838` RACE、`arXiv:2611.00283`、`arXiv:2601.01003`）。
- **1× L40S 48GB + 2–10h 决定性实验**：**不能**（已并入 `VAL-01` 并经 `FALS-15` 证伪剔除）。

### 3. `RUA-03`（`experiments/rua03_contract_memory/`）
- **通用 ML 核心机制**：利用静态 AST 反向数据流切片从缓存的程序化策略中提取显式参数前提约束，在分布偏移执行前零成本拦截违例并定位 1–2 行常量供 LLM 局部修补。
- **已有证据与原始 JSON 复算**：
  - `results/rua03_qwen3_4b_fp32_pilot.json` 存在，其内 `overall_shift` 均值（`contract_rua_ours sr=0.6806`，`irrev_collision_rate=0.2222`）与 `by_regime` 三项平均算术自洽，且 JSON 自身已给出 `verdict = "REVIEW_OR_STOP"`。
  - **审读 `run_pilot.py` 发现三大致命缺陷（远超台账只提的“键名 Bug”）**：
    1. **基线因键名不一致假性归零**：`synthesize_from_scratch` 给 LLM 喂 `scene_obs`（键名为 `obj_x, obj_y, obj_z`，`run_pilot.py:357,399-406`），但运行时 `exec_skill_safely` 传给函数的 `obj` 字典键名为 `x, y, z`（`run_pilot.py:398,504`），导致 `zero_memory_scratch` 与 `textual_reflection` 全部触发 `KeyError` 报错（`o["success"]=False`，`id_nominal` 也全为 `0.0%` 且 `irrev_collision_rate=0.0`），完全不可比。
    2. **确定性 Python 几何硬算伪装 LLM（变相 Veto 1）**：`evaluate_contract_guard`（`run_pilot.py:103-156`）直接用 Python 算出了精确安全浮点数 `safe_value`（如 `"Align APPROACH_YAW={obj_yaw:.3f}"`、`"Require JAW_SPAN >= {safe_js:.3f}m"`、`"HOVER_Z <= {safe_hz:.3f}m"`）塞进 Prompt，`patch_skill`（`run_pilot.py:334-348`）只是让 `Qwen3-4B` 把这三个数字抄一遍；同脚本里 5 行纯正则的 0-LLM `DryRunPatchAgent.patch_skill`（`run_pilot.py:365-372`）不调用任何 LLM 即可拿到完全一致的结果。
    3. **即使确定性喂答案，`shift_clearance` 仍惨败至 `4.17%`（1/24）与 `66.7%` 不可逆碰撞**，且环境为自建 6-DoF 方块 MuJoCo 玩具（违反 `Veto 3`）。
- **2024–2026 文献查重**：
  - `arXiv:2507.18957` (*SLICEMATE: Accurate and Scalable Static Program Slicing via LLM-Powered Agents*, Jul 2025) —— LLM 静态程序切片；
  - `arXiv:2603.22435` (*CaP-X*)、`arXiv:2610.02459` (*OpenRUA*)、`arXiv:2610.04929` (*RobotUse*)、`arXiv:2612.10501` (*e2RUA*)；另有 *Robo-Instruct*（arXiv 2024，本次检索摘要未打印其 2024 精确编号，按约定标注“arXiv 号未能核实”）。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。剥离 Prompt 喂答案后，纯 AST 确定性几何修补（0-LLM）和修复键名后的 `zero_memory_scratch`（直接读 `scene_obs` 坐标）构成了极难击败的 `Veto 1` 平凡基线；且 RUA 路线在仓库内 0/4 存活，2–10h 内难以接上真实大型多文件 ROS 代码库并显著打赢 0-LLM 规则修补与无记忆重写。

### 4. `CA-02`（Pre-Contact Idle AoI Scheduling）
- **通用 ML 核心机制**：在异步闭环序列控制中，根据观测信息年龄（AoI）与接触状态临界度动态调度重规划触发频率（自由空间稀疏重规划，临近接触密集刷新），以缓解推理延迟悬崖。
- **已有证据**：`master_idea_ledger.json` 指向 `experiments/ca02_precontact_aoi/`，且 `experiments/ca01_bon_mirage/run_p103_ca01_bon_mirage_libero.py:48-68` 从 `ca02_precontact_aoi/run_p101_ca02_aoi_pilot.py` 导入了公共适配器；但**在当前仓库 `commit 2a261e5` 中 `experiments/ca02_precontact_aoi/` 目录不存在，0 脚本 / 0 `results/*.json`**。
- **2024–2026 文献查重（正面撞车严重）**：
  - `arXiv:2609.22587` (*React When You Need To: Event-Triggered Asynchronous Inference for VLA Policies*, Sep 2026) —— **事件触发动态异步 VLA 推理，直接撞车**；
  - `arXiv:2609.00908` (*Knowing When to Stop: Adaptive Action Chunking via Internal Cross-Attention Dynamics in VLAs*, Sep 2026)；
  - `arXiv:2604.04161` (*Adaptive Action Chunking at Inference-time for Vision-Language-Action Models*, Apr 2026)；
  - `arXiv:2606.11408` (*PACE: Phase-Aware Chunk Execution*, 2026)；`arXiv:2506.07339` (*RTC*)；另有 *A2C2*（2025）与 *Kinematic AoI*（arXiv 号本次检索未显示具体数字）。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。既被 `arXiv:2609.22587` 等 2026 新文直接抢先，又与本团队已封版主力 `VLA-02`（同为 $\pi_{0.5}$ LIBERO 20Hz 异步延迟赛道）严重拆篇冲突（触发 `Veto 8`），且未过 `gripper_only` 平凡对照（`Veto 1`）。

### 5. `BD-03`（Conformal Safety 18-Paper Audit）
- **通用 ML 核心机制**：对闭环序贯控制中的共形预测安全护盾做元审计，揭示分布偏移下严格有限样本覆盖保证会以高频动作冻结（$>50\%$）和效用方差崩溃为代价。
- **已有证据**：`master_idea_ledger.json` 引用了 `experiments/bd03_conformal_safety_audit/` 并记述 `7-DoF Panda safe_sr = 24.44% ± 33.01%`、`75.56%` 步数冻结；但**在当前仓库 `commit 2a261e5` 中 `experiments/bd03_conformal_safety_audit/` 目录不存在，0 脚本 / 0 `results/*.json`**，数字无法从原始 JSON 复算。
- **2024–2026 文献查重**：
  - `arXiv:2611.23685` (*Measuring the Conservatism of Latent Safety Filters for World Models*, Nov 2026) —— **直接度量共形校准安全滤波器的过度保守/误拒安全动作问题**；
  - `arXiv:2606.02562` (*Permissive Safety Through Trusted Inference: Verifiable Belief-Space Neural Safety Filters*, Jun 2026)；
  - `arXiv:2603.02196` (*Conformal Policy Control*, Mar 2026)；`arXiv:2310.05921` (*Conformal Decision Theory*)；`arXiv:2503.08558` (*FAIL-Detect*, RSS 2025)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。一方面 `BENCH-01` + `BENCH-04` 已占满 ICML 2027 Position Track `2/2` 配额且结构高度雷同（`Veto 8`）；另一方面其自身唯一实验反例冻结率高达 `75.56%` 且跨 seed 方差失控（`±33.01%`），且 `arXiv:2611.23685` 已在 2026 年 11 月专门探讨安全滤波器保守度测量。

### 6. `REF-03`（Flow Matching 少步推理的离散-连续频谱刚性失步）
- **通用 ML 核心机制**：对由平滑低频连续坐标与二值阶跃开关维度混合构成的向量场执行均匀 $L_2$ 流匹配与少步欧拉积分（1–4 NFE）时，阶跃奇点在流末端的刚性梯度导致连续维度与离散切换发生相位错位。
- **已有证据**：0 代码、0 `results/*.json`（仅见 `docs/pools/reference_problem_pool.md`、`docs/ideas/candidate_ideas.md` Idea 03）。
- **2024–2026 文献查重**：
  - `arXiv:2606.20135` (*Frequency-Aware Flow Matching for Continuous and Consistent Robotic Action Generation*, FAFM, Jun 2026 / NeurIPS 2026) —— 已把 DCT 频域与一阶时间导数正则引入 Flow Matching 机器人动作生成；
  - `arXiv:2604.15521` (*FreqFlow*, CVPR 2026)、`arXiv:2607.28760` (*WaiT for the Signal*, Jul 2026)、`arXiv:2610.32602` (*Trajectory Matching*, Oct 2026)、`arXiv:2501.09747` (*FAST*, RSS 2025)、`arXiv:2509.01819` (*ManiFlow*, 2025)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**极低 / 不建议**。不仅撞车 `FAFM` (`2606.20135`)，更**与已封版主力 `VLA-06` 直接迎头相撞**：`VLA-06` 已在 6,320 局真实 FP32 LIBERO 评测中证明 `K=1, 2` 少步流推理在 $\pi_{0.5}$ 和 SmolVLA 上**全面击败** `K=10`（`+6.39 pp`），若再强推“1–4 NFE 夹爪相位错位解释 60% 掉点”，要么在标准基准上现象根本不成立，要么只能退化为 `VLA-06` 的局部补充注脚。

### 7. `REF-04`（物理「非对称不可逆悬崖」与等权 BC 的风险中性失效）
- **通用 ML 核心机制**：标准均方误差模仿学习在风险与恢复成本高度非对称的边界附近保持风险中性，当存在预测方差时，期望均值会落向不可逆吸收失败态的一侧而非向可逆安全域单边偏移。
- **已有证据**：`REF-04` 本身 0 代码、0 JSON；**但其直接实证衍生线 `WILD-03 (Anti-Demo)` 已有 3D 原始 JSON (`experiments/wild03_anti_demo/results/metrics_square_3d.json`)**，在 7-DoF 真实 3D RoboMimic `Square` 上 3 seeds 实测：40 专家 + 10 失败排斥的标称 SR 为 `[0.3125, 0.2292, 0.3958]`（均值 `31.2%`），显著输给 50 专家 `[0.4375, 0.3542, 0.5208]`（均值 `43.8%`, `-12.6 pp`），触发 `FALS-08` 证伪。
- **2024–2026 文献查重**：
  - `arXiv:2503.08558` (*FAIL-Detect*, RSS 2025)、`arXiv:2509.01746` (*Fail2Progress*, CoRL 2025)、`arXiv:2604.16683` (*Rewind-IL*, Apr 2026)、`arXiv:2606.18328` (*Recover, Discover, Plan*, CoRL 2026 Oral)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。纯离线静态专家数据中没有“单边不可逆梯度”信号；若引入仿真 rollout 采集失败边界，3D 连续空间负排斥已被 `WILD-03` 证伪（推入其他失败维），而有向恢复监督与安全恢复又已被 `VAL-01`（自身已触顶停卡）和 `Fail2Progress` / `Rewind-IL` 覆盖。

### 8. `REF-05`（动作分块与低层 PD/阻抗控制器的「刚度-视域共振失稳」）
- **通用 ML 核心机制**：开环多步动作块（视域 $h$）与有限带宽低层 PD/阻抗控制器（$K_p, K_d$）及环境接触刚度 $K_e$ 构成采样反馈环，负载或接触刚度变化诱发追踪相位滞后累积与块末端接触力尖峰振荡。
- **已有证据**：`REF-05` 本身 0 代码、0 JSON；但**高度相近的 `W2-06 (SEC)` 已有 L40S FP32 原始 JSON (`experiments/w206_sec_clock/results/p94_w206_sec_pilot.json`) 证伪记录（`FALS-25`）**：在限速/滞后环境下，简单缩短重规划周期 `veto1_highfreq_h3 (83.33%)` 轻松击败时空重参数化 `ours_sec (66.67%)` 与在线 EMA 慢放 (`66.67%`)。
- **2024–2026 文献查重（非常拥挤）**：
  - `arXiv:2609.31225` (*Imp-ACT: Adaptive Impedance Control and Action Chunking with Transformers*, Sep 2026)；
  - `arXiv:2609.23614` (*CompVLA: A Variable Compliance Vision-Language-Action Model for Contact-rich Manipulation*, CoRL 2026)；
  - `arXiv:2609.01596` (*Facet-0*, Sep 2026)；
  - `arXiv:2604.04161` (*Adaptive Action Chunking at Inference-time*) & `arXiv:2609.00908` (*Knowing When to Stop: Adaptive Action Chunking*) & `arXiv:2610.16308` (*PACE*, CoRL 2026 Oral)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**低 / 不建议**。不仅 2026 下半年刚集中涌现 `Imp-ACT`、`CompVLA`、`Facet-0`、`AAC` 等多篇强直接相关工作，且在冻结 VLA 推理期缩短步长 `h` 又与已封版 `VLA-02`（以及已被 `h=3` 击败的 `W2-06`）高度重叠，很难同时过 `Veto 1`（vs 缩短 $h$ / `VLA-02`）和 `Veto 2`（查重）。

### 9. `REF-07`（双臂协同操作中的「非对称相位漂移与单臂锁死」）
- **通用 ML 核心机制**：将双臂联合策略打包为按统一壁钟索引执行的同步动作块 $A=(A^{(L)},A^{(R)})$，隐含了等速耦合假设；当单臂遭遇非预期阻力/物理卡滞发生相位延迟时，另一臂按固定时钟前推会破坏双臂几何不变约束并引发撕扯或掉落。
- **已有证据**：0 代码、0 `results/*.json`。
- **2024–2026 文献查重（已有 2 篇强近邻，须极窄改口）**：
  - `arXiv:2610.26507` (*Learn the Task, Not the Schedule: Reducing Spurious Cross-Arm Coupling in Bimanual Imitation Learning*, Oct 2026) —— **直接切入双臂模仿学习中的虚假跨臂时间同步耦合问题**；
  - `arXiv:2606.11408` (*PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking*, May/Nov 2026) —— **在 RoboTwin 2.0 和双臂 ALOHA 上做相位感知动作块执行**；
  - `arXiv:2503.13916` (*Learning Bimanual Manipulation via Action Chunking and Inter-Arm Coordination with Transformers*, IACE, Mar 2025)；
  - `arXiv:2506.05168` (*Fabrica*, CoRL 2025 Best Paper)；`arXiv:2604.06589` (*BiDexGrasp*, CoRL 2026)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**勉强可探，但风险极高（仅作条件备选 #2）**。虽然可复用仓库 `W2-07` 已有体系中的 RoboTwin-ALOHA 14-DoF 权重/环境（约 6–9h 可跑完单臂突发物理阻力/阻尼注入测试），但**必须在 1.5h Gate-A 内证明两件事**（否则立即止损）：(1) **单臂物理受阻时，高频闭环重规划 `h=1/3`（或 `VLA-02 Flow-Stitch`）无法自愈仍会撕扯/掉物**（汲取 `W2-06` 教训）；(2) 方法定位严格限定在“**物理外力堵转下的跨臂相对进度互锁（而非 `PACE` 的单臂速度谷点或 `2610.26507` 的离线数据重组）**”。

### 10. `REF-08`（稀疏奖励 RL 后训练中的「切向过探索与法向零探索错位」）
- **通用 ML 核心机制**：在预训练生成式策略的潜空间在线 RL 探索中，各向同性噪声经由条件生成器雅可比 $J_z(s)$ 映射后高度集中于演示流形切向（速度变化），而在逃离狭窄瓶颈所需的法向纠偏方向呈近零方差。
- **已有证据**：`REF-08` 本身 0 代码、0 JSON；**但其宿主 `VAL-02` 已在 `experiments/exp02_latent_bottleneck_collapse/results_stage3/` 实测证伪（`FALS-14`）**：核对 `metrics_sac_can_v2_3d.json` 与 `metrics_sac_square_v2_3d.json` 原始 JSON，`nscs_sac_ours` final 均值分别为 `0.5521` / `0.3437`，全面垫底，低于 `dsrl_sac`（`0.6042` / `0.3646`）与 `resip_sac`（`0.7291` / `0.3854`）。
- **2024–2026 文献查重**：
  - `arXiv:2505.22094` (*ReinFlow*, NeurIPS 2025)、`arXiv:2602.02481` (*Flow Policy Gradients / FPO++*, CoRL 2026 Oral)、`arXiv:2506.15799` (*DSRL*, CoRL 2025 Oral)、`arXiv:2602.18117` (*FINO*, ICLR 2026)、`arXiv:2605.25477` (*EXPO-FT*, CoRL 2026)。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。宿主 `VAL-02` 已在真 3D 基准被 `ResiP` 和 `DSRL` 击败，`W2-12 (FALS-31)` 也刚实证单卡小 batch 稀疏 Flow-RL 全参微调必崩，且同构赛道已被 `W2-07` 封版占领。

### 11. `REF-09`（跨任务/多操作员混合训练中的「隐性前缀相位干涉」）
- **通用 ML 核心机制**：多任务联合经验风险最小化中，共享近似观测前缀但后续分叉到互斥动作的任务对会在前缀表征处产生反向梯度对消，诱发负迁移与表征模糊。
- **已有证据**：0 代码、0 `results/*.json`。
- **2024–2026 文献查重（重度拥挤）**：
  - `arXiv:2512.05693` (*HiMoE-VLA: Hierarchical Mixture-of-Experts for Generalist Vision-Language-Action Policies*, Dec 2025/Jul 2026) —— 专门解决多任务异构 VLA 负迁移；
  - `arXiv:2603.09298` (*CORAL: Scalable Multi-Task Robot Learning via LoRA Experts*, Mar 2026) —— 冻结 VLA + 任务 LoRA 消除负迁移；
  - `arXiv:2411.18615` (*Proactive Gradient Conflict Mitigation in Multi-Task Learning*, Nov 2024)；
  - `arXiv:2508.06426` (*Shortcut Learning in Generalist Robot Policies*, CoRL 2025)；`arXiv:2602.01067` (*TRI Systematic Study of Co-training*, RSS 2026)；另有 `MoE-ACT` (Sep 2026)、`LMoE-DP` (Oct 2025)（arXiv 号本次检索未返回）。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**不能**。验证“前缀干涉矩阵预测混训负迁移”需要跑大量多任务/两两任务联合微调网格，在 3B+ VLA 上远超 10 小时单卡预算；且在带语言指令的强基座（如 $\pi_{0.5}$）上，文本条件在 $t=0$ 已区分任务（参考 `FRONTIER-03` 实证），加上 `HiMoE-VLA` / `CORAL` / `PCGrad` 系列文献已高度拥挤，全仓视觉板块历史上亦为 `0/8` 存活。

### 12. `REF-10`（历史动作初始化流匹配 `A2A` 的「惰性卡滞与非平滑回撤陷阱」）
- **通用 ML 核心机制**：在条件流匹配中以信息先验 $x_1 = f(a_{t-1})$（前一时刻动作历史）替代无信息高斯先验 $x_1 \sim \mathcal{N}(0, I)$ 可在平滑轨段降低传输代价，但在条件目标分布发生非平滑跳跃或反向分叉（如接触受阻、滑脱重抓、目标突变回撤）时，会诱发先验惯性不动点锁死（Inertial Fixed-Point Trap）并丧失高斯支撑域的跨模态脱困能力。
- **已有证据**：0 代码、0 `results/*.json`（仅概念储备，未实测、未证伪）。
- **2024–2026 文献查重（新且尚未被证伪）**：
  - `arXiv:2602.07322` (*Action-to-Action Flow Matching (A2A)*, Feb 2026 / RSS 2026) —— 提出历史动作初始化 1-NFE 流匹配；
  - `arXiv:2608.03052` (*How Should Vision-Language-Action Models Use Proprioceptive State?*, Aug 2026) —— 揭示本体历史捷径；
  - `arXiv:2612.10781` (*The Illusion of Success*, Dec 2026) —— 讨论示教停顿导致的推理死锁；
  - `arXiv:2508.06426` (*Shortcut Learning in Generalist Robot Policies*)。
  - **关键空白**：目前**尚无工作**系统对比 Gaussian-Init 与 A2A History-Init 在“平滑段 vs 突发卡滞/滑脱回撤/多模态折返”下的闭环相变曲线，或解决 A2A 遇到突变物理反常时的先验惯性死锁。
- **1× L40S 48GB + 2–10h 能否出 ICML 决定性实验**：**可以！且是全储备池中最可行、信号风险比最高的一条（但必须显式绕开与 `VLA-06` 的自相矛盾——详见下文实验设计）**。

---

## 三、Top 1–3 最值得救活的黑马（诚实推荐 Top 2，不硬凑第 3 个）

经过严格过筛（对照 `Veto 1–8`、2026 文献拥挤度、与已入选 6 篇的冲突度及 1× L40S 2–10h 算力可行性），全仓 12 项储备中**真正值得投入 L40S 抢救的黑马只有 1 个强主力（`REF-10`）+ 1 个高门槛条件备选（`REF-07`）**；其余 10 项均不建议为凑数而强救。

### 黑马 #1（最值得救）：`REF-10` —— History-Prior Flow Matching (`A2A`) 的非平滑回撤惰性陷阱与混合先验重置
- **为什么能成 ICML 黑马**：
  1. 靶心紧盯 RSS 2026 最新爆款范式 `A2A (arXiv:2602.07322)`，属于“**主流新共识反直觉边界打脸**”，且落在仓内最高胜率板块之一 `🌀 噪声与流场`；
  2. 没有与 2026 文献正面撞车，此前也零证伪记录；
  3. 训练轻量 Flow Policy / 微调 `SmolVLA` (0.45B) 耗时短，1 张 L40S 48GB 在 6–8 小时内即可出 3-seed 公开 3D 闭环主表。
- **核心防撞护城河（避免撞死自家的 `VLA-06`）**：
  - `VLA-06` 已证明标准高斯先验 `K2_zero` 也能做到 1–2 NFE。因此 `REF-10` **绝不能泛泛说“需要 1 NFE 提速”**，而必须精准切入 `VLA-06` Theorem 3 留出的空白：**在存在多模态分叉的平滑轨段，1-NFE 高斯均值（`K1/K2_zero`）会因模式平均撞障，而 `A2A` 靠历史动作先验可在 1-NFE 保持分支连续性；但一旦遇到接触滑脱、抓空重抓或目标反向突变，`A2A` 会卡死在历史动作不动点上！** 进而提出无需外部验证器的 **Dual-Prior Flow + Progress-Residual Prior Reset（混合先验流 + 进度残差退回高斯先验）**。
- **具体实验设计（1× L40S 48GB，Strict FP32，零特权，零 `RoboDojo`）**：
  - **公开 3D 基准**：RoboMimic `PickPlaceCan` + `NutAssemblySquare`（官方 84×84 双视角 RGB + 9D 本体状态，零 `object-state`）+ MetaWorld `pick-place` / `peg-insert-side`（及/或扩展 `A2A arXiv:2602.07322` 官方开源任务），共 3 Seeds（`0, 1, 2`），配对 CRN。
  - **对比方法（含强制 Veto-1 平凡对照）**：
    1. `Gaussian-FM (K=10)` & `Gaussian-FM (K=2, zero-init)`（强基线，对齐 `VLA-06`）；
    2. `A2A-FM`（严格复现 `arXiv:2602.07322` 历史动作先验流匹配，$K=1, 2, 10$）；
    3. **Veto-1 平凡对照**：① `A2A + Isotropic Noise`（简单在 $a_{t-1}$ 加固定高斯噪声）；② `Stall-Threshold Switch`（速度低于阈值时硬切换成独立训练的 `Gaussian-FM K=2`）；
    4. **Ours（Dual-Prior Flow with Divergence/Stall Reset）**：训练期以 $\alpha \sim \text{Beta/Bernoulli}$ 在 $(1-\alpha)\mathcal{N}(0,I) + \alpha f(a_{t-1})$ 间连续插值构造统一速度场；推理期平稳段用 $\alpha=1$ 保持 1-NFE 分支一致性，当本体位移停滞/视觉-本体不一致度超阈值时平滑拉低 $\alpha \to 0$ 并注入多步局部采样逃逸。
  - **双工况评测**：(A) **平滑标称工况**（含带障碍物多模态绕行）；(B) **非平滑回撤/失稳工况**（MuJoCo `xfrc_applied` 抓取瞬间侧推滑脱、物体位置中途跳移 4–6 cm、强制抓空复位重来）。
- **硬性 Go / No-Go 判据**：
  - **Gate A1 现象门（~1.5h 完赛）**：在平滑多模态绕障工况，`A2A-FM (K=1)` $\ge$ `Gaussian-FM (K=1/2)`；但在滑脱/突变回撤工况，`A2A-FM` 较自身标称 SR 暴跌 **$\ge 15\text{ pp}$** 且落后于 `Gaussian-FM (K=2/10)` **$\ge 10\text{ pp}$**（exact McNemar $p < 0.05$），同时观测到明显的动作自相关卡滞（停滞步比例 $>2\times$）。**若 `A2A` 在突变回撤下掉点 $< 5\text{ pp}$ 或本身并未在任何工况优于 `Gaussian-FM (K=2)`，立即止损放弃！**
  - **Gate A2 主表门（再跑 ~5.5–6.5h）**：`Ours` 在标称工况持平 `A2A`（差值 $\le 2\text{ pp}$），并在回撤/滑脱工况同时显著击败 `A2A-FM` 与全部 `Veto-1` 平凡对照 **$\ge +7.0\text{ pp}$**（3 seeds 配对 $p < 0.05$）。
- **预计 GPU 时长**：**6.5–8.5 小时**（1× L40S 48GB：1.5h Gate A1 探针 + 5–7h 3-Seed 全量训练与 RGB 物理扰动评测）。

### 黑马 #2（条件备选 / 高淘汰率预警）：`REF-07` —— 14-DoF 双臂物理堵转下的「相对进度相位耦合（Relative-Progress Coupling）」
- **为什么只列“条件备选”**：10 月新文 `arXiv:2610.26507` (*Learn the Task, Not the Schedule*) 与 `arXiv:2606.11408` (*PACE*) 已极度贴近时间相位与跨臂同步，且 `W2-06 (SEC)` 在单臂上刚败给高频重规划 `h=3`。唯一未死切口在于：**双臂物理接触耦合（如协同搬运/开盖抓取）中，一臂遭遇未知物理阻尼/卡滞延迟时，高频闭环 `h=3` 是否依然因未阻臂提前推进而撕扯/掉落**。
- **具体实验设计（1× L40S 48GB，Strict FP32）**：
  - **基准与基座**：直接复用仓内 `W2-07` 已有配置的公开 14-DoF 双臂 **RoboTwin-ALOHA**（挑 4–6 个双臂强耦合任务：如协同抬托盘、双手传递、开盒取物），3 Seeds，配对 CRN。
  - **物理非对称延迟注入**：在接近或交接期随机对左臂关节施加 `0.2–0.5s` 高阻尼/物理挡块卡滞（`n=32` Gate A -> `n=96` 主表）。
  - **必配 Veto-1 强对照**：① `Vanilla Joint-Chunk (h=10)`；② **`Veto1_HighFreq_h1/h3`**（每 1–3 步高频重规划）；③ **`Veto1_PACE_Kinematic`**（按 `2606.11408` 速度谷点自适应切块）；④ `Ours`：基于双臂实际本体进度残差 $\Delta\phi = \|\Delta q_L\| - \|\Delta q_R\|$ 的跨臂协同门控（单臂物理受阻时冻结/顺应耦合维的块游标推进并触发局部位姿柔顺等待）。
- **硬性 Go / No-Go 判据（1.5h Gate A1/A2 硬熔断）**：
  - 必须在物理卡滞注入下满足 `Ours` 同时击败 `Vanilla (h=10)` 与 `Veto1_HighFreq (h=1/3)` **$\ge +7.0\text{ pp}$**（exact McNemar $p < 0.05$）。**如果 `h=1/3` 闭环视觉已自然学会等待卡滞臂（差距 $< +5\text{ pp}$），1.5 小时内直接止损，绝不扩跑**。
- **预计 GPU 时长**：**1.5 小时（Gate A 验真伪）+ 若通过再需 5–7 小时（共 6.5–8.5 小时）**。

---

## 四、明确不值得救的条目及理由（共 10 项）

| 条目 | 明确不救的核心理由 |
|---|---|
| **`VAL-01`** | **实证触顶+理论倒挂+高沉没成本**：已跑 ~34h L40S 仍未过门禁（`H_obs=2` 5-seed 15 对 `flow_vctrc_sep` 仅 `+2.5 pp`, $t=0.916$ 不显著；`mid_bad` 反而超 `sep`；Stage 4 `P72` 真 RGB+外力无原始 JSON 且仅 `+0.84 pp`、`EEF40N -10 pp`；`DRG` 选模线剔除稻草人后在 `Can` 上跌至 `-0.64`）。且紧邻 `arXiv:2601.01003` (ICLR'26)。 |
| **`REF-01`** | `VAL-01` 选模分支源头，已随 `DRG` 剔除稻草人后负相关而证伪（`FALS-15`）。 |
| **`REF-08`** | 其宿主实证 `VAL-02` 已在真 3D RoboMimic SAC 上全面垫底止损（`metrics_sac_*_v2_3d.json`: `55.2%/34.4%` 输 `DSRL` `60.4%/36.5%` 与 `ResiP` `72.9%/38.5%`），且 `W2-12` 证明单卡稀疏 Flow-RL 全参微调必崩，同轨已被 `W2-07` 占领。 |
| **`CA-02`** | 目录已缺席（0 JSON），**同时撞车三道红线**：① 与已封版 `VLA-02` 同抢 $\pi_{0.5}$ LIBERO 20Hz 异步延迟赛道（`Veto 8`）；② 2026 年 9 月 `arXiv:2609.22587` (*React When You Need To*) 与 `2609.00908` 已直接做了事件触发/动态异步 VLA 推理；③ 漏检 `gripper_only` 平凡对照。 |
| **`BD-03`** | 目录已缺席（0 JSON），**触犯 `Veto 8` 与 `Veto 2`**：ICML Position Track 2/2 配额已被 `BENCH-01` + `BENCH-04` 占满；自身唯一实验反例冻结率高达 `75.56%` 且方差 `±33.01%` 失控；且 `arXiv:2611.23685` 已在 2026.11 专门研究了安全滤波器过度保守问题。 |
| **`RUA-03`** | 原始脚本实查暴露 **3 个致命硬伤**：① 两项基线因 `obj_x` vs `x` 键名 Bug 全 0% 不可比；② Python `evaluate_contract_guard` 算出精确安全浮点值直接塞进 Prompt 让 LLM 抄写（0-LLM `DryRunPatchAgent` 5 行正则完全等价，`Veto 1`）；③ 即使喂答案 `shift_clearance` 仍仅 `4.17%`（`66.7%` 碰撞），且属自建玩具场景（`Veto 3`），RUA 全板块 0/4 存活。 |
| **`REF-03`** | 与 `arXiv:2606.20135` (*FAFM*, NeurIPS 2026) 频域流匹配撞车，且**与自家已封版主力 `VLA-06` 叙事直接对撞**（`VLA-06` 已证 $K=1,2$ 在 4 套 LIBERO 上全胜 $K=10$）。 |
| **`REF-04`** | 衍生实证 `WILD-03` 已在真 3D `Square` 上惨跌 `-12.6 pp`（`FALS-08`），高维连续空间负排斥把动作推入其他失败维；且 `Fail2Progress (2509.01746)`、`Rewind-IL (2604.16683)`、`Recover, Discover, Plan (2606.18328)` 已覆盖失败边界恢复。 |
| **`REF-05`** | 已被 `Imp-ACT (2609.31225)`、`CompVLA (2609.23614)`、`Facet-0 (2609.01596)`、`AAC (2604.04161)` 密集包围；且物理降速/滞后下 `W2-06 (FALS-25)` 已证明简单高频重规划 `h=3 (83.33%)` 击穿时间重参数化 (`66.67%`)，与 `VLA-02` 赛道亦重叠。 |
| **`REF-09`** | 多任务负迁移与梯度冲突在 2025–2026 已被 `HiMoE-VLA (2512.05693)`、`CORAL (2603.09298)`、`Proactive Gradient Conflict Mitigation (2411.18615)`、`TRI Co-training (2602.01067)` 做烂；3B+ 语言条件 VLA 有文本提示破除 $t=0$ 前缀对称性，且 1× L40S 2–10h 根本跑不动大规模多任务混训矩阵，同时属全仓 `0/8` 视觉高危区。 |

---

## 五、题材重叠与组合风险分析（6 篇入选之间 & 入选 vs 储备）

### A. 6 篇已入选论文之间的重叠风险
1. **🔴 中高重叠：`VLA-06` (*One Step Is Better Than Ten*) ↔ `CA-01` (*The Best-of-N Mirage*)**
   - **具体重叠点**：两者研究**完全同一类策略**（$\pi_{0.5}$ / $\pi_0$ 流匹配 VLA，Gaussian 潜噪声 $z \sim \mathcal{N}(0,I)$）。
     - `VLA-06`（`ideas/idea06_flow_tts/manuscript_icml2027/main.tex:58,76-78`）已论证多步采样引入下游噪声方差、单步均值打平 80-pass `mean_bon`（86.79% vs 86.07%）并胜过 `medoid_bon`（83.21%），主推确定性 $z=0$ 推理（`K2_zero`）。
     - `CA-01`（`experiments/ca01_bon_mirage/manuscript_icml2027/main.tex:54,66,74-75`）同样证明 Best-of-8 假象（68.4% CNI）源于**下游流匹配潜噪声 $z_{>t^*}$ 方差**，同样批评 `L2-Medoid` 模式平均（`-6.2 pp`），并在 Abstract 与第 1 节直接给出**完全相同的实践救济结论**：“确定性延续（$z_{>t^*} \equiv 0$）带来 `+9.4 pp` 单样本提升”。
   - **组合风险**：若同投 ICML 2027 Main Track 并被同一位 AC 审阅，两篇对“流匹配下游噪声注入导致方差膨胀、$z=0$ 确定性采样胜过随机多步与 Medoid Best-of-N”的核心物理洞察高度互文；建议 `CA-01` **严守“CRN 评测协议拆解与 Identical-Clone 统计学定律”主线**，把 `Det-Cont (+9.4 pp)` 弱化为与并行/先验文献 `VLA-06` 一致的现象交叉印证而非自身独立发现。
2. **🔴 高模板重叠：`BENCH-01` ↔ `BENCH-04`（双 ICML Position Track）**
   - **具体重叠点**：两篇均为 0-GPU Position Track 投稿，且方法论与叙事结构几乎同构——都是从官方 arXiv `.tar.gz`/LaTeX 表格抓取原始数字重算 Kendall's $\tau$（剔除地板基线后塌缩）、做任务分层两样本 Wald/Fisher 不可区分检验（83%–100% 不可区分）与 MMRV，最后都交付一个“零重建五点/五关 CLI 审计卡协议”（`Five-Point Selection-Valid Benchmark Protocol` vs `Five-Gate WM-EvalCard`）。
   - **组合风险**：尽管“操作仿真基准”与“视频世界模型评估器/MLLM 物理裁判”对象不重合，不构成直接 `double-submission`，但同届投出两篇高度同模板的 `*-Audit + *-Card` Position 论文存在审稿风格审美疲劳与拆篇质疑风险（`Veto 8` 已严禁再增第 3 篇）。
3. **🟡 中度生态与前提张力：`VLA-06` ↔ `VLA-02` ↔ `W2-07`**
   - **`VLA-06` vs `VLA-02`**：共享完全相同的测试平台（4 套 LIBERO + $\pi_{0.5}$ 3.3B + SmolVLA 0.45B）与相同的直线流终态估计式 $\hat{x}_0 = x_t - t v_\theta$。潜在逻辑张力在于：`VLA-02` 在 `K=10` 步推理（`282 ms` / `246 ms`）下于 20Hz 撞上延迟悬崖；而 `VLA-06` 证明同一批模型切到 `K=1..2` 步时延可压低 $1.6\times\text{–}3.4\times$（$\pi_{0.5}$ 达 `42.2 Hz`）且成功率更高，客观上会削弱 `VLA-02`“必须用 `K=10` 才需要异步 VJP 拼接”的紧迫感（不过在更重底座或更高控制频下 `VLA-02` 的墙钟延迟定律仍独立成立）。
   - **`W2-07` vs `VLA-06` / `CA-01`**：`W2-07` 的 `T-Table` 严格依赖固定 $K$ 步网格（文中主取 $K=5$），而 `CA-01` 同样在 MetaWorld-MT50 的 $\pi_{0.5}/\pi_0$ 上评测；二者分别切入“在线 RL 参数子空间解剖”与“测试时 Best-of-N 评测偏差”，科学问题正交、冲突较小。

### B. 6 篇入选论文与 12 项储备条目的重叠映射
- `VLA-06` 覆盖/重叠：`REF-03`（少步 Euler 夹爪-位姿失步，已被吸收进 Limitations）、`REF-10`（同属少步流匹配推理先验选择，但 `REF-10` 切向 RSS'26 A2A 历史动作先验缺陷，可借 `VLA-06` Theorem 3 多模态边界形成互补而非冲突）。
- `VLA-02` 覆盖/重叠：`CA-02`（同为 $\pi_{0.5}$ LIBERO 20Hz 异步延迟调度，已撤出）、`REF-05`（同为 Action Chunk 执行视域/滞后问题）、`REF-07`（同为分块执行的相位同步）。
- `W2-07` 覆盖/重叠：`REF-08`（同为 Flow-VLA 在线 RL 探索与更新机制，且 `VAL-02` 已败）、`REF-09`（`W2-07` 已实证 `Attn+MLP LoRA` 在 MT50 发生跨任务干扰崩塌）。
- `BENCH-01` / `BENCH-04` 覆盖/重叠：`BD-03`（同为 0-GPU `*-Card` 法医审计 Position 模板，触发 `Veto 8` 冻结）、`VAL-01 / REF-01` 的离线选模叙事（`BENCH-01` 已覆盖基准选模排序反转与 DAFC 探针止损）。
- **无直接重叠的干净储备**：仅 `RUA-03`（代码代理领域，但本身技术与基线硬伤过多不值得救）、`REF-04`（物理不可逆悬崖，已被 `WILD-03` 反证）、以及经过本文档精确切割后的 **`REF-10`（针对 A2A 范式的新切口）**。

---

## 六、最终决策建议摘要

1. **集中资源**：不要为“清库存”在已证伪或红海储备上耗卡；若 1 台 L40S 48GB 仅有 **2–10 小时**额外预算，**唯一优先值得投的是 `REF-10`（1.5h Gate A1 快速验 A2A 接触回撤死锁现象，成立再花 5–7h 收齐 3-seed 混合先验重置主表）**。
2. **严格熔断**：若打算探测 `#2 REF-07`（14-DoF RoboTwin 双臂物理堵转相位耦合），**务必严格锁死 1.5 小时 Gate A1/A2（强制打赢 `h=1/3` 与 `PACE`）**，不过线立刻停卡，总投入不超过 1.5h。
3. **其余 10 项（含 `VAL-01`、`RUA-03`、`CA-02`、`BD-03`、`REF-01/03/04/05/08/09`）**：建议保持冻结或彻底淘汰，同时重点防范 6 篇主力中 **`VLA-06` ↔ `CA-01`** 的机制重叠与 **`BENCH-01` ↔ `BENCH-04`** 的同模板审稿疲劳。
