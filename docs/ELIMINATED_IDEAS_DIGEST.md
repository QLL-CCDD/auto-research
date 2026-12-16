# 全仓已淘汰/证伪课题实时避坑总表（Auto-Synced Eliminated Tombstones Digest · v4.2）

> **自动同步时间戳**：`2026-12-16 13:39 CST` | **总淘汰数（`L0`）**：`115`（其中去 VLA 新战线 **`NV*/RSS*/IROS*` = `58`**，早期历史批次 = `57`）
> **强制立项铁律**：任何新 Idea 探索、Stage-0a 探针设计与初审把关前，**必须先运行 `python -X utf8 scripts/ledger_cli.py lessons [--tag <赛道>] [--query <关键词>]` 检索本表**，确认未重复任何已死切口，且已将击败前人的平凡钢人（如 3 行 `Cross-Coupled Sync PD`、恒定速度上限、撞前物理动量守恒、`Exact KKT`、`Blind-DR`、`GRU-PPO`、`DSAL+Hermite/LPF2`）纳入首轮 `Veto-1` 对照！

---

## 一、去 VLA 现役赛道最新实测淘汰墓碑（`58` 项 · 按最新止损倒序，严禁撞碑！）

| ID | 主赛道 | 死因代码 | 淘汰方案简称 | 实测死因铁证与击败它的钢人 / 物理反例 |
|---|---|---|---|---|
| `NV7-03` | `eval_safety` | `VETO4_NO_VANILLA_GAIN` | SRP-FQE (Sensitivity-Calibrated Residual-Pushf | GATE0_G27_FAILED: 2D Hopper-v5 mislabeled as 3D + G27 zero-shift FQE collapsed (Ours rho=-0.085 vs MB_OPE +0.438); STOP_NOTE.md archived |
| `NV7-02` | `contact_ctrl` | `GATE0_FLOOR_DEADZONE` | QBR-RL (Policy-Conditioned Asymmetric Return-T | Stage-0a(P180, robosuite 1.4.1 7-DoF Panda Lift OSC_POSE, table_xy=0.36m, FP32, 60k步/臂)触发双止损: (1) A0_Oracle_Episodic_SAC 60k步(18.6m)评测SR仅20k:15%->40k:20%->60k:5%, 远低于>=60%可解门槛; (2) A1_Naive仅... |
| `NV1-60` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | Contact-Gated Anisotropic Friction Innovation  | GATE0_FLOOR_DEADZONE + VETO1_TRIVIAL_BEATEN: Pusher-v5 7-DoF torque space under-converged at 80k (O0=8.3%, O1=3.3%, B1=1.7% on T4); 0-GPU Veto-1 audit on MetaWorld push-v3 (m=0.75kg, locked ... |
| `NV5-12` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | UBB-Tow: Beyond-Workspace Blind Elastic Tether | Early Auditor MIRAGE_DETECTED: contype=0 Python xfrc_applied 2-DoF toy physics, handicapped RLS/SingleInt/NoVisco baselines, privileged ft_delay_steps readout, missing 3-line two-stage algeb... |
| `NV1-59` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | 3D 8-DoF四足逐腿非对称接触摩擦跳变与粘滑相变在线RL (Ant-v5) | GATE0_FLOOR_DEADZONE: Ant-v5 asymmetric per-limb ice/mud phase switch yields O0=78.0%(88.97m) dry, but O1_oracle=4.0%(8.27m) < B1_blind_dr=24.0%(10.14m), B2_hist_k8=0.0%(0.51m) on strict FP3... |
| `NV3-06` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | PULLBACK-SAC (Tikhonov-LM Pullback Dynamics Me | 5090双环境3-Seed实测HalfCheetah+16.6%(靠s33单点拉高,s22持平)但Ant-v5 105D 824.0落后SlidingWindow 844.1(-2.4%,1/3胜)与DiagPB 842.7(-2.2%); 105D短窗口控制仿射雅可比噪声钝化死关节辨识(g_dead=0.45)且AdamW+滑窗自行吸收耦合, 诚实止损 |
| `NV1-58` | `contact_ctrl` | `GATE0_FLOOR_DEADZONE` | 17-DoF 3D人形突发非对称足底接触摩擦相变在线RL (Humanoid-v5) | Gate-0 Stage-0a (P169, 288k步, 3614s) 确认17-DoF Humanoid-v5标称O0仅前行1.08m(SR=0.0%, 未抵相变带即倒)，需1.5M+步超出快筛算力标尺，触发FAIL_FLOOR_DEADZONE诚实止损，切换至2分钟高平台期公开3D 8-DoF多接触基准Ant-v5逐腿非对称接触摩擦相变(NV1-59) |
| `NV1-57` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | 7-DoF易碎轻壳与重质湿滑抓取接触相变的无损触探在线RL (robosuite Lift) | 0-GPU CPU标定与双路查重确认静态robosuite Lift易碎-重滑存在Romano(2011)/Costanzo(2020)/Pavlic(2609.12737) 15行零训练反应式防滑控制Veto-1漏洞，且robosuite默认夹爪为饱和位置伺服，零GPU止损切换至无经典PD漏洞的17-DoF 3D Humanoid-v5非对称接触摩擦相变(NV1-58) |
| `NV9-06` | `contact_ctrl` | `PHYSICS_FALSIFIED_PRE_GPU` | CCSC: Complementarity-Stratified Piecewise-Smo | 3.8-min Fig.1 phenomenon precheck on qianlei-2 RTX 5090 (10k steps FP32) falsified CCSC: TwoArmPegInHole showed Var(TD_cross)/Var(TD_within)=1.00x (AbsTD=1.04x, no boundary spike), NutAssemb... |
| `NV8-04` | `noise_flow` | `NOVELTY_RED_PRE_GPU` | ES-DSAL: Sobolev Energy-Score 1-Step Continuou | 0-GPU dual-searcher novelty audit hit direct RED collisions with Energy Policy (arXiv:2510.12483, ICLR 2026 on RoboMimic) and ESP (arXiv:2610.07696, 2026-10) plus DSAL (arXiv:2612.14443); So... |
| `NV8-03` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | NV8-03 物理执行器硬包络内生一步连续动力学动作生成 (方向2B 公开3D快筛) | 公开3D RoboMimic 500Hz硬件力矩率法医自检证伪：初跑R1-R3掉点源于tau_abs=18-40Nm低于Panda静态重力补偿之人造悬崖(G20)；修正回真实Panda 87Nm+FCI 1000/500/250 Nm/s后，3行底层500Hz一阶力矩低通滤波(Veto-1)即将tr=250专家SR从30%翻倍至60%(超2x时间拉长Oracle 50%)并将t... |
| `NV5-08` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | RH-GASP: Derivative-Free Double-Integral Sub-H | Early Auditor MIRAGE_DETECTED: unstable non-Gramian baselines (RHP eigenvalues), beaten by 1-line zero-ID LQR (MidGust 75% vs 60.9%) and 112s GC_RMA_GRU (10/10); payload_2 blindspot & fixed ... |
| `NV9-05` | `contact_ctrl` | `STAGE0_CORE_HYPOTHESIS_FALSIFIED` | CP-HER: Persistence-Certified Hindsight Relabe | HandManipulateEggRotate-v1 200k paired CRN (n=60): clean persistence-certified HER collapsed to 3.3% SR (Ret -98.7) vs unfiltered standard SAC+HER 20.0% SR (Ret -85.4, -16.7pp); veto1_vel_fi... |
| `NV9-04` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | WE-Impulse: Work-Energy Dimensionless Impulse  | FetchSlide-v4 Stage-0a (n=60x5 regimes, ProbeOOW=0.0%): 10-line constant-scalar Veto-1 (13.8% pooled OOD) and 0-param textbook formula (12.1%) strictly beat all 3 neural arms (6.7%-7.9%). Mo... |
| `NV4-17` | `eval_safety` | `STAGE0_CORE_HYPOTHESIS_FALSIFIED` | J-FASC: Control-Affine Jacobian Inversion & Se | 3套MuJoCo(HalfCheetah/Ant/Doggo)纯本体广义速度通道实测证伪: 宏观多子步接触打破Control-Affine假设(Ant/Doggo Affine R2 0.566/0.636全面低于MLP 0.661/0.712); 无偏EG-CR-BRLS在HalfCheetah R2被Veto1a_Vanilla_RLS_080反杀(0.187 vs 0.2... |
| `NV8-02` | `noise_flow` | `CAUSAL_DISENTANGLE_NULL_STAGE0B` | NV8-02 物理时间动力学监督×一步多模态流映射 (Post-DSAL 1-NFE 公开3 | RTX 5090 严格FP32公开3D RoboMimic(Square-PH+Can-PH, n=100, 50/100ms) Stage-0b v2纯净因果对决证伪：公平向全部1-step钢人喂入a_s后，steelman_as_cond_only=69%/67%、MVP+DM1+a_s=68%/70%，DSAL闭式收缩目标净增益仅+2.0pp/+0.0pp(Holm-p=... |
| `NV2-05` | `memory` | `FALS-16` | SGCB-PPO: Survival-Gated Contrastive Belief Pr | 独立冷水初审(00773743)一票否决[MIRAGE_DETECTED]: (1)手搓4滑块XML+软件硬切摩擦/瞬移+9步宏动作老虎机违背公开3D低层连续控制底线(FALS-16); (2)v4存在全局安全微探力5N,5行手写跨槽位相对刚度FSM必拿100%; (3)ours_slot_d2c含y_prog密集进度监督+低力warmup+40网格与纯0/1稀疏PPO严重G8... |
| `NV9-03` | `contact_ctrl` | `NO_HEADROOM_STRONG_BASELINE` | Adjoint-Pivot: Differentiable SE(3) Adjoint Vi | Stage-0b n=30 forensic check revealed plain wrist_tcp_fm already reaches 63.3% (19/30) on ToolHang-PH vs ours 70.0% (21/30, McNemar p=0.7539) with PivotFieldNet collapsed to 0.14-1.31cm; Squ... |
| `NV4-16` | `eval_safety` | `STAGE0B_FALSIFIED` | JF-SC: Jacobian-Factorized Safety Critic for S | Stage-0b falsified on SafetyCarGoal1-v0 and SafetyPointGoal2-v0 (d=5.0, 120k FP32): despite 1-step dynamics R^2=0.81-0.86, Ours_JF_SC still had near-zero twin gradient cosine (0.048/0.038) a... |
| `NV9-02` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | Fiber-DSAL: 双臂闭链 SE(3)xSE(3) 协同任务空间主纤维丛一步连续动力学 | Colab 3D robosuite TwoArmLift (40-45deg 协同旋转 + 1步非对称延迟) 双轮实测：正式 6 臂 n=25 中 NV1-54 护栏 3行 Sync PD 达 80.0% RotSR 反超 oracle_fiber_cts 68.0%；消除自由段延迟后的同平滑度帕累托对决(n=12)中，DSAL + 3行 SE(3) Rel-PD 达 91.... |
| `NV4-15` | `eval_safety` | `GATE0_NO_GAP` | NABP: Normal-Asymmetric Bijective Policy for Z | Stage-0a falsified: fair SAC_Lag_PID already achieves 100.0% zero-violation & 93.5% velocity ceiling on SafetyHalfCheetahVelocity-v1 (d=1.0), and model-free twin Q_c action-gradient cosine a... |
| `NV4-14` | `eval_safety` | `VETO1_TRIVIAL_BEATEN` | CHEB-OSCBF: Nullspace Chebyshev-Feasibility OS | robosuite 7-DoF Panda真实实体碰撞+额定力矩Stage-0b (N=48 CRN): v1 Ours(41.7%)与纯运动学消融Kinematic-Cheb(41.7%)完全打平(+0.00pp,0W/0L); v2高速重载+动态横扫障Ours(45.8%,Coll=35.4%,7.88ms)反输纯运动学消融(50.0%,-4.17pp)与5行Veto-1b... |
| `NV4-13` | `eval_safety` | `FALSIFIED_STOPPED` | RC-CBF: Right-Censored Braking-Envelope CBF un | SafetyRacecarCircle1/2 Stage-0b (N=64 CRN)实测: v1核心消融No-Probe仅+1.56pp(p=1.0)/No-Asym仅+4.69pp(p=0.375); v2调强RLS(forget=0.90)在Circle1达50.0%/SafeRet 10.05反超Oracle(53.1%/9.95), 且非对称1步硬收缩因电机滞后假阳性崩... |
| `NV9-01` | `contact_ctrl` | `PHYSICS_FALSIFIED_PRE_GPU` | Moreau-DSAL: 分段解析秩-1 各向异性接触相变一步连续动作半群 | Stage-0a Colab T4 严格 FP32 实测（NutAssemblySquare n=50 闭环 + n=25 真示教 MuJoCo 接触力重放）复现 NV6-01 墓碑结论：F_all95 在 raw(71.8N)/DSAL-k6(71.0N)/DSAL-k3(69.2N) 差异<4%，闭环 Veto-1 Hermite(30.0%, tau99=971, LDL... |
| `NV5-06` | `contact_ctrl` | `STEELMAN_PARITY` | IET-SGET: First-Law Integral Calorimetry & Sta | P156 Heavy-Tow 12Armx64实证：虽Ours_IETSGET_TCBF(82.8%,der=16%)大幅胜过2026竞品Nominal2Node(62.5%,der=36%)与CaseTemp(64.1%,der=36%)及Ungated(0%)，但Veto-1无传感器统一削峰限流Steelman_Uniform_0.65(2611.22231范式)凭削去I^... |
| `NV1-56` | `contact_ctrl` | `GATE0_FLOOR_DEADZONE` | 7-DoF受限铰接接触相变与力限变阻抗在线RL (robosuite Door) | Gate-0 Stage-0a v2 (P163, 120k UTD=1.0 FP32) 确认无约束标称 robosuite Door 仍为 0.0% SR (ret=91.9)，触发 FAIL_FLOOR_DEADZONE 诚实止损，切换至 50k 步可解的公开 7-DoF Panda 基准 robosuite Lift 易碎-重滑抓取接触相变 (NV1-57) |
| `NV1-55` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | 3D接触模态跃迁下摩擦锥法向混叠与刚度跳变的李雅普诺夫阻抗解耦在线RL | 0-GPU Veto-1物理验尸确认Fixed Admittance 96.0% SR、Force-Aligned Admittance 100.0% SR，单平面跟踪无结构性RL缺口，零GPU浪费果断止损并切换至公开7-DoF Panda基准robosuite Door (NV1-56) |
| `NV4-12` | `contact_ctrl` | `FALSIFIED_STOPPED` | BPW-CBF: Irrevocable Blind-Push Work-Energy Ba | Gate-0 3D Robosuite Wipe Panda (N=48 CRN, 119s): 1-line trivial Veto-1 constant speed cap (arm7) scored 85.4% SafeSR (6.2% Viol, 0% Freeze), beating Ours BPW-CBF (56.2% SafeSR, 28.3% Freeze)... |
| `NV8-01` | `noise_flow` | `VETO1_BEATEN_STAGE0B` | NV8-01 Post-DSAL 异步延迟与多模态分叉一步连续动力学动作生成快筛 | RTX 5090 严格FP32公开3D RoboMimic(Square-PH+Can-PH, n=100) Stage-0b 7臂对决证伪：ours_ml_ps2在0/50/100ms延迟下SR为54%/51%/50%，全面负于满配dsal_fixed(55%/58%/55%)、veto1_hermite_1step(55%/62%/34%)与flow16_async_her... |
| `NV7-01` | `eval_safety` | `MIRAGE_DETECTED` | SimFixBench: Executable Simulation-Physics Gap | 独立冷水初审(00773743)一票否决: 手搓原语XML+24->72参数克隆伪重复、C2_02/C3_03/C3_04无真实动力学故障、GRPO单步lp_old==lp_new致KL=0死代码+空else泄露+全线不显著、LOCO-OOD零迁移(+0.00pp)、L1饱和96.1%假秩反转且2026同赛道极度拥挤(PhysCodeBench/PhysMent/PhysEvo... |
| `NV6-01` | `contact_ctrl` | `PHYSICS_FALSIFIED_PRE_GPU` | 闭式接触互补各向异性动作流在线RL (NV6-CAF) | 0-GPU 3D 7-DoF MuJoCo 500Hz物理实测证伪：刚体碰撞峰值冲击力由撞前连杆物理动量主导，各接近速度(-0.15/-0.22/-0.30m/s)下ZOH(57.6/83.5/111.1N)、DSAL-ODE(57.4/86.9/122.3N)与CAF接触瞬时法向湮灭(57.8/83.9/119.0N)冲击峰几乎无差(<4%)，且CAF法向重置反增Jerk(1... |
| `NV1-54` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | 闭链双臂非对称粘滑与延迟下内力零空间相位互锁在线RL | Gate-0 Stage-0a + Veto-1 CPU验尸确认3行经典Cross-Coupled Sync PD即达100.0% SR / 0.0% slip，无真实结构性RL缺口，零浪费果断止损切换NV1-55 |
| `NV4-11` | `eval_safety` | `FALSIFIED_STOPPED` | TC-BP: Moreau Tangent-Cone Projection Backprop | Gate-0 3D MuJoCo steelman probe (probe_seed=0, 45k SAC FP32): Exact KKT (OptLayer) achieved #1 on HalfCheetah-v4 (3334.3) while Ours TC-BP scored 2323.3 (-1011.0, 0W/12L) and lost to axis ab... |
| `NV1-53` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | PlayBank-SAC (Rate-Independent Play-Operator L | Tier-1 2-Seed 10-arm AdroitHandPen-v1 (Std/Mismatch/G27): A7_ours_pfb_state (24%/25%/26%) and A8_softinv (24%/20%/20%) defeated by B5_gru_bptt (34%/27%/30%, -10pp, p=0.031) and killer ablati... |
| `NV5-04` | `contact_ctrl` | `NET_GAIN_BELOW_5PP` | BUS-REGEN-RL (共享直流母线免撞墙阻抗前馈 × 动力学加权双边非对称功率椭球与跨 | Colab T4 3-seed (101/201/301, N=144/regime, FP32, 2532.2s): Ours_RegenBus_PPO lost to Classic_Trot_WeightedKKT (-68.75pp g27_zero, -11.81pp main_mid_sag) and to simpler ablation Ours_StopGra... |
| `NV2-03` | `memory` | `EM_3D_CONTACT_OVERCONFIDENCE` | SLBF-RL（自监督空假设混合动力学贝叶斯实体滤波与对数后验偏置等变注意力） | 真实3D MuJoCo 7-DoF Panda 10臂FP32实测证伪: ours M3/M4/M5=39.1%/42.2%/42.2% vs 最强基线 slot_gru_auxdyn/gru_ds_lr3e3 68.8%/59.4%/67.2% (-29.7/-17.2/-25.0pp); 3D斜角接触噪声致无监督EM准确率仅36-48%且过自信(0.55-0.71), 硬l... |
| `NV4-09` | `eval_safety` | `FALSIFIED_STOPPED` | PHASE-CERT (Multi-Channel Active Phase-Boundar | Real 3D Panda 16D (8 CRN clusters, N=180, Blind N=480): Stage 2 conformal CertCov collapsed to 2.4% vs 0.0% (1W-0L-7T, p=0.351 n.s.); Stage 1 tangent refinement gained only +3.2% Mean3R over... |
| `NV1-38` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | TOPA-SAC: KL鲜度门控On-Policy软回报伸缩锚定抑制接触RL估值泡沫 | Tier-1 2-Seed 10-arm AdroitHandPen-v1: A8_topa_sac 20.0% (-24pp vs B4_pilar 44.0%, -6pp vs B2 26.0%); A9_topa_pilar 45.0% (+1.0pp vs B4_pilar 44.0%, McNemar p=1.000). 24-DoF tanh saturation ... |
| `NV2-02` | `memory` | `ASYMPTOTIC_TIE_WITH_GRU_AND_ORACLE` | R2-BIG（留出法条件回报方差归因因子化信念信息增益+终止残余熵守恒） | 0-GPU 严格零侧信道(0.000e+00)3D MuJoCo Panda实测：R2-BIG 虽零误差学出 w=[1,0,0,0] 并使中期样本效率大幅领先(mid_sr@22 43.8% vs GRU 6.2%), 但在无偏信息增益(gamma_ig=1.0)+对称风险博弈下, 满配 GRU-PPO 收敛后自主达 66.67% 追平 Oracle-Key-Entropy (... |
| `NV5-03` | `contact_ctrl` | `NET_GAIN_BELOW_5PP` | CAPSTAN-UNSNAG-RL (欧拉绞盘尺度不变滞回双恒等式在线解耦 × 柔性线缆防自 | 全3-Seed Colab L4实测大胜经典钢人(+19.8~+47.9pp),但因Blind_DR单轨迹斜拉折中(76.56%)、GRU(76.04%/77.08%)及自身消融NoProbe(79.17%)/RawDelta(78.12% OOD)均打平或反超Ours(77.08%/77.60%),净增益<5pp免审直砍 |
| `NV1-33` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | SynCov-SAC: Critic梯度主动子空间涌现低秩协同协方差探索 | 4090-D AdroitHandPen-v1 160k步9臂Seed0触发Fuse-1: Ours(8.0%/AUC 14.40%)显著落后B2_diag_lr1e3(38.0%/23.20%,-30pp)与Veto1_LearnableLR(28.0%/20.40%),子空间谱诊断证伪全局低秩假设(eff_rank=22.9/24接近满秩各向同性,接触协同高度依赖瞬时状态)... |
| `NV3-05` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | EPI-PHYMIX (Epistemic-Discounted Zero-Flush Ph | 4090-C 5-Seed实测HalfCheetah+20.0%(2721.8 vs 2268.1)但Ant-v5 105D 0/5全败(-69.7%,452.1 vs 1490.8); 5090逐维马氏核+活跃通道消融仍572.6 vs 1428.2(-59.9%,wP1_P2=0.668), 实锤高维认知盾牌-状态漂移悖论, 诚实止损切NV3-06 |
| `NV4-08` | `contact_ctrl` | `MIRAGE_DETECTED` | DUAL-ESCAPE-CBF (KKT Dual-Cone Deadlock Certif | 独立冷水初审官实锤MIRAGE_DETECTED: 1)全集+29.3pp几乎100%来自单切片mixed_over_gate(74-82% vs MPPI 4%), 真非凸tall_u_pocket仅4-8%全灭; 2)arm3被硬锁z=0、arm5 MPPI缺跨步温启动、Part B arm10被剥夺12步锁定致双标; 3)缺3行veto1_persistent_z_lif... |
| `NV1-28` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | CS-TD: 接触切换停时自适应多步Off-Policy Bellman算子 | 4090-D AdroitHandPen-v1 120k步11臂Seed0触发Fuse-1: Ours(16.0%/10.67%/-270.5)显著落后PiLaR(32.0%/21.00%/+974.9,-16pp)与Fixed_5Step(24.0%/19.67%/+334.6)且与MatchedRandom(16.0%)打平,多指灵巧接触发力瞬间恰需跨步长动量信用而非1-s... |
| `NV4-07` | `eval_safety` | `VETO4_NO_VANILLA_GAIN` | SUBSPACE-MIS (Multi-Channel Rank-1 Active-Subs | 16D 3D Panda 10x320x7实测中, 相对Naive MC全局MSE反输(0.45x, 0.1736 vs 0.1168)且最稀缺模态1.95x不显著(p=0.248, 6W/4L); 相对去除秩-1子空间的核心消融arm5_fulldim_topo_mis无净增益(RRMSE 0.3189 vs 0.3314, CV 0.224 vs 0.206, 3W/7L,... |
| `NV5-02` | `contact_ctrl` | `FUSE1_LOST_TO_CLASSIC_PID` | LIMIT-SURF-RL (免力传感尺度不变射影极限面在线遗忘辨识 × 运动锥对齐非抓取推 | Colab L4 (Strict FP32) Seed 101 实测 main_eccentric_jump 上 Ours_LimitSurf_RL 仅 6.2%(Spin=79.7%), 远逊经典积分 PID 钢人 Classic_PID_IntegralYaw 53.1%(-46.88pp, p=0.0) 及无遗忘消融 Ours_NoForgetting_LimitSurf... |
| `NV3-04` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | STEIN-PG (Batch-Normalized James-Stein Cross-I | Walker2d-v5 5-Seed(101-505)实测揭穿单Seed离群假象: 均值585.6全靠seed101单点1433.4撑起, 其余4-Seed均值仅373.7、中位数368.8<Vanilla 415.9, 仅2/5胜Vanilla(配对t=0.92,p=0.41完全不显著), 提前止损免审直砍并记STOP_NOTE |
| `NV1-26` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | MSH-SAC: 接触模态分层回合级Hotelling-T2非平稳选择性回放 | 4090-D FetchPush-v4 稀疏4阶段9臂Seed0触发Fuse-1: 全臂Stage0均<=4%未进分辨区,且权重诊断暴露3D策略分布漂移下在线滑窗动力学遗忘被自由空间小方差分母放大反杀自由空间经验(S0_free_w=0.3989<S0_con_w=0.6763),免审直砍止损 |
| `NV1-14` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | Spectrum-H∞-SAC (连续 H∞ 耗散谱鞍点 SAC × 标称死区校准滞回残差调 | 4090-D 3D Wipe 50k 步 9臂x3工况x2seeds 实测: Ours 3工况均值擦除率 15.39% 显著落后 B0(28.84%, -13.45pp)、B3_Fixed_Hinf(27.00%, -11.61pp)与 Veto1_HardSwitch(31.12%, -15.73pp),连续谱采样在有限步数下产生严重样本稀释税,免审直砍止损 |
| `NV3-03` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | V-DECOUPLED-DRO (Action-Decoupled Non-Rectangu | Hopper-v5 4D物理DR 3-Seed实测全败: Ours Hard20=508.3 vs Asym_DR 598.9(-15.1%) vs Asym_TrajKL 744.5(-31.7%), Leak=0.114 vs 0.112 证伪机理, 见STOP_NOTE.md |
| `NV4-06` | `eval_safety` | `VETO1_TRIVIAL_BEATEN` | TOPO-MIS (Contact-Channel Stratified Defensive | Colab L4 3D Panda Tier-1 v3 (18,400 eps, 3079s): TOPO-MIS beats SAIS(4.22x)/CFI-GMM(2.97x)/CE-AIS(1.86x) on rarest mode, but ties Veto-1 Naive MC (rarest Rel-RMSE 0.5306 vs 0.5213, 0.97x, di... |
| `NV1-01` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | CC-Metric-v2 (Shrinkage-Regularized Contact-Co | 4090-D Door 6臂2-Seed严格FP32实测: Ours 50.0% 虽胜同LR 0.0% 与 FrameStack4 27.0%, 但被3-LR独立调优基线 B0_indep_sac_lr1e4 (50.0%) 完全打平 (+0.00pp, 0W/0L p=1.0), 触发免审直砍 |
| `NV3-02` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | CLIFF-MIX-HL (Anti-Mean-Collapse Twin-Action M | 独立冷水初审 [VERDICT: MIRAGE_DETECTED]：MSE/QR-DQN共用clip_grad_norm饿死Actor、Seed级df=2 p=0.3357不显著、faucet分辨区u26落后Fixed-HL -27.08pp、eRank反向且On-Policy GAE混合偏离原查重，采纳选项2诚实止损 |
| `NV5-01` | `contact_ctrl` | `NET_GAIN_BELOW_5PP` | NS-SMITH-RL (接触帧剔除在线延迟-滞后联合辨识 × 非光滑单侧接触互补史密斯预估 | 3D MuJoCo(Robosuite Franka Push3D, 3 seeds x 64) 实测 main_var_delay Task SR 13.02% 输给经典钢人 Classic_EKF_Smith 15.10%(-2.08pp, p=0.523) 与 Hybrid_MLP_NoCompl 15.63%(-2.61pp), Safe SR 6.25% 较 Clas... |
| `NV2-01` | `memory` | `BOOTSTRAP_COLLAPSE_CONTINUOUS_POMDP` | CQ-Regret (反事实 QMDP 后悔势能塑形与终止残余守恒 · 零 VLA/BC/扩 | 3D Franka Panda 零侧信道净室(0.000e+00)实测：CQ-Regret 因在轨 MC 拟合 Q_priv 冷启动鸡生蛋坍缩(max/Phi_CQ/=0.27)停在 33.33% (Touch=0%), 输给监督信念熵减基线 Entropy-Bonus 62.50% (Touch=100%) 达 -29.17 pp；v6 的 62.50% (+3.12pp) ... |
| `NV3-01` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | PAIR-CHI2-RESET (Aleatoric-Disentangled & Reve | 4090-C FP32 Tier-1 (1135s, Fuse-1) 实测 PAIR-CHI2-RESET 15.62% 显著落后 SFL 43.75% (-28.13 pp) 与 Uniform 32.03% (-16.41 pp)：同态成对采样腰斩批内状态多样性且早期未收敛期滑脱去噪信噪比不足 |
| `NV4-02` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | INTENT-CBF (Contact-Intent Decoupled Stratifie | 4090-A 3D Panda Tier-1 (n=150 CRN, 5-seed): INTENT-CBF Safe-SR 51.33% vs Force-Only CBF 50.67% (+0.67pp, p=0.778 n.s.), Freeze 18.24%>15%; Part B 51.1% vs zero-train 51.3% (+0pp) |
| `NV1-08` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | OMIF-RL (Orthogonal Motion & Internal-Force Su | 4090-D TwoArmPegInHole 40k步6臂FP32实测 Ours 0.0% (hf 0.0%) vs 最佳基线/Veto1 0.0%-2.0%, 净增益<=0pp (<+5pp门禁), 免审直砍 |

---

## 二、`FALS-01 ~ FALS-37` 跨赛道方法论铁律速查（源自 `FALSIFICATION_LESSONS.md` 提纯 · `35` 条）

| 编号 | 关联旧案 | 核心误判根因 | 现役强制防重犯铁律（`Veto-1` / `Gate-0`） |
|---|---|---|---|
| **FALS-01** | `VLA-04` | 用「弱基座 + 近平面矮物体」的正向局部结果，错误外推至「强预训练基座 + 3D 高耸物体」 | 视觉前处理/几何纠偏 Pilot 首日**必测双基座（弱+强）× 双几何（平面矮物+3D 高物）** |
| **FALS-02** | `VLA-01` | 误以为推理期重加权可凭空造出底座不存在的抓取能力，且未先查双向 VLM 跨模态 KV 泄漏与归一化稀释 | 免训练推理期引导/重排类 Idea 立项前**必先跑 5 分钟 Best-of-32 支撑度探针**，零支撑直接弃推理期改微调 |
| **FALS-03** | `VLA-04` | 忽视了 ViT 绝对位置编码对空间匹配的锁死效应，以及无锚定测试时更新对动作头的瞬间破坏 | 禁用无锚定 TTA 更新底座权重；用 ViT 特征做几何匹配前先做 10 秒 `H=I` 坍缩检查 |
| **FALS-04** | `VAL-01` | 凭直觉写正则而未先核验闭环动力学方向性（把正确恢复梯度一起压死）和 OT 直线流 $1/(1-t)$ 边界微分恒等式 | 给生成式流场加结构正则前，**必须先手推 $t\to 1$ 边界微分恒等式**，并直接约束单步速度场而非穿多步 ODE 反传 |
| **FALS-05** | `VAL-02` | 用上帝视角 Oracle 给粗暴基线兜底；往模仿策略观测里随意塞历史速度诱发 Copycat 捷径 | 对比安全探索算法**严禁只用无噪 Oracle**（必测带噪 Verifier 或无 Oracle 在线 RL）；观测禁加未经审计的历史速度/动作 |
| **FALS-06** | `WILD-09` | 误将语言/离散 Token 的 Top-2 Logit 边际差直接搬到量化连续动作上（自由空间连续坐标跨邻近 bin 概率平坦致边际低，反而多跑步；离散 32-bin 量化直接损毁 6-DoF 精细插装精度） | 跨界把 LLM 离散扩散早停指标迁往连续机器人动作前，**必先做 30 秒连续 vs 离散基准对齐及自由/接触区边际分布反转检验**；仅限纯离散动作/子目标符号层使用 |
| **FALS-07** | `WILD-08` | 又一次踩中「小模型有效误推大模型」陷阱：对强模型全层 `k_proj` 统一乘标量会破坏深层校准注意力温度，连带放大纠偏句里的否定旧目标词（如 `Cancel LEFT`）导致倒灌 | 任何免训练 KV/Key 缩放改写**首日必跨 ≥3 档模型规模（如 0.5B/1.5B/3B）**压测，强模型基线已近 100% 时若出现倒退立刻砍掉该子模块 |
| **FALS-09** | `Bench02` | 误以为运行时掉物失败源自语言相位注意力锁死，忽略了强基座原生具备闭环重抓、而弱基座失败是底层非标称态运动能力缺失 | 任何「测试时注意力/指令路由修复」Pilot **首日必测强基座原生恢复率与文本重写对照**，原生已高或打不过简单重写立刻止损 |
| **FALS-10** | `Bench01-DAFC` | ① 16 回合差分探针抽样方差淹没物理信号；② 在同一仿真器中人工造“假真机目标”再去证明某类微扰协议最像该目标，构成致命自指循环 | 评测校准类方法**严禁拿有参 LOO 与有参基线互比**，且**严禁在同一仿真器里人为加噪构造“假真机真值”来验证同类加噪评测协议**——仿真校准验证必须以独立真实硬件榜单（如 `RoboDojo-RealEval` / `SimplerEnv-Real`）或独立第三方真机数据为唯一真值 |
| **FALS-11** | `RUA-01` | 误以为接触区开长链思考能提升物理试探精度，忽视小模型思考 Token 挤占闭环物理反馈轮次且环境为无重力玩具 | 接触控制类 LLM 代理必比**无思考高频闭环基线**，严禁在无重力玩具环境得出结论 |
| **FALS-12** | `RUA-02` | 早期 `P56` 成功依赖 Prompt 喂闭式公式且输给 `always_2_view`；剥除特权与公式喂饭后，开源 LLM 口算连续 3D 正交浮点坐标远不如解析几何 | 遵循 `PLAYBOOK §11` 门禁 1：严禁向 LLM Prompt 喂闭式几何公式，首轮必比 **0-LLM 解析几何上界与固定多视角基线** |
| **FALS-13** | `FRONTIER-01` | 保留并截断历史坐标的边际收益远小于直接清空过期历史做无状态重规划 | 上下文记忆/清理类方法必含 **`stateless` 无历史平凡基线**，未过预注册门禁立即停卡 |
| **FALS-14** | `VAL-02` | 2D/6-DoF 受控探索增益未能迁移到真实 3D 稀疏奖励在线 SAC，额外零空间门控反而抑制有效策略更新 | 任何在线 RL 探索干预必须第一时间在真实 3D 基准对比全空间残差 `ResiP` 与标准 `DSRL` |
| **FALS-15** | `VAL-01` | 靠崩溃稻草人撑起的相关系数无实际选模价值；低维状态高斯噪声收益在真 RGB 外力脉冲与高基线饱和区大幅衰减 | 遵循 `PLAYBOOK §11` 门禁 3：选模相关性**剔除崩溃稻草人后仍须显著**；低维动作噪声必须过真实视觉+外力脉冲复验 |
| **FALS-16** | `WILD-01~08` | 在未挂公开 3D 基准、未做零特权与代码审计前，用自建玩具脚本与局部包装指标自嗨，误标“真 3D 封箱” | 严格执行 `PLAYBOOK §11` 门禁 1–4：无真实公开 3D 基准、无原始 JSON 生成脚本、含特权/改题硬编码的实验一律判无效冻结 |
| **FALS-17** | `VLA-03` | 仅靠胜过弱对照 `Static` 包装大胜，未统计显著击败不折腾 `Vanilla`，且隐藏反向通道并误用非官方模板 | 遵循 `PLAYBOOK §11` 门禁 3–4：主对比必显著胜过 `Vanilla`、不得隐藏子通道指标、模板必须过官方 `.cls/.sty` SHA-256 校验 |
| **FALS-18** | `FRONTIER-02` | 只盯相对帧间自漂移（mm 级）而忽视单目深度基座本身的绝对尺标误差（300–500 mm 级），且用 $t=0$ 背景回填稳定静止目标本质等价于直接缓存 $z(0)$（Veto 1 平凡解） | 严格执行 **Veto 1**（先比 ≤10 行缓存 $z(0)$/解析上界）与 **双指标审计**（相对稳定度与绝对定位误差、真实闭环成功率同步检验） |
| **FALS-19** | `FRONTIER-03` | 在 **130 多任务多指令联合 RL** 下策略必须保持语言条件区分度才能拿高回报，由单任务低条件熵外推的“奖励诱导语义剥离”在多任务强 VLA-RL 上不成立 | 任何“先发现某主流训练范式退化再给正则修复”的课题，**必须先花 <1 小时拿公开 SFT vs RL 权重做零训练现象排雷**，一旦主现象不存在或方向相反立刻止损，绝不盲目开训练 |
| **FALS-20** | `VLA-03` | 错把“击败高频误报警自残基线 `Static/Periodic/Gripper-Kin`”当成系统净增益，忽略了 3.3B $\pi_{0.5}$ 原生 10 步视觉闭环已能自愈 `72%` 滑脱，直接触犯 **Veto | 任何运行时安全包装/监测自救方法**必须统计显著超越不折腾的公平 `Vanilla`（而非只胜过高频误报警自残基线）**，同时守住干净集零掉点 |
| **FALS-21** | `W2-03` | 在双物场景里简单去掉否定词转由基座视觉习惯直接抓另一物体（Scene Shortcut）就能拿到 86.7%，无需复杂流场禁忌模式雕刻，直接触犯 **Veto 1** | 任何否定/排除式指令改写或引导类实验，**首轮必须内置 1 行正则去否定/去模板基线**，一旦平凡基线逼近 Oracle 立刻早停止损 |
| **FALS-22** | `W2-01` | 无显式本体状态输入（`discrete_state_input=False`）的双摄 VLA 以第三视角作为唯一全局视觉本体闭环反馈，跨多周期冻结第三视角 KV 等同于切断闭环状态观测 | 对 `discrete_state_input=False` 或双向视觉前缀的双摄 VLA，**严禁跨多周期冻结第三视角 KV**，首轮必测 `K=1` 块因果掩码与闭环 SR 门禁 |
| **FALS-23** | `W2-02` | 误将第三人称场景布局编码的空间记忆快捷键归因于无视觉的盲眼动作先验，减去盲眼速度场反而破坏基础接近运动骨架 | 提出“减法去快捷键引导（CFG/差分流）”前，**必先跑 5 分钟反事实探针定位快捷键究竟编码在视觉布局还是盲眼分支**，绝不盲减 |
| **FALS-24** | `W2-04` | 连续重规划流匹配动作块的采样曲率方差与闭合帧抖动远大于慢速目标单周期位移，对原始相邻动作块做数值微分直接被噪声淹没 | 禁止未验信噪比（SNR）直接对原始相邻动作块做数值微分提取速度；动作衍生代理信号必须设首 5 分钟 Gate A 相关性/误差硬熔断 |
| **FALS-25** | `W2-06` | 近场 `0.30×` 限速下，零特权实时 EMA 标量慢放（Online-TimeStretch）已 100% 等价吸收空间弧长积分时钟的全部收益（`12/12` 逐局零差异），剩余 `16.67 pp` 缺口源于开环拉 | 凡动作块时间重参数化/弧长时钟类方法，首轮必须同场内置「零特权实时 EMA 标量慢放」与「缩短重规划周期 `h=3`」两项 Veto 1 平凡基线，逐局 McNemar 无法拉开差距即刻早停止损 |
| **FALS-26** | `W2-09` | 在线按 token 维去均值本身即可零校准实时吸收激活偏置离群值且误差更低，无需 1-Noise 离线校准表，直接触犯 **Veto 1**，且学术机理与已有 Massive Activations 文献重叠 | **v3.0 标杆范式**：凡量化/激活旋转/权重压缩类候选，上卡前**必须先在纯 CPU 跑 2 分钟 0-GPU Veto-1 验尸题**（强制对照零校准在线均值+Hadamard 基线），打不过立刻 0 卡时止损，绝不占用 GPU 队列 |
| **FALS-27** | `CA-03 / BD-01 / BD-02` | 在上卡前未执行独立逐行审码，企图用“双标喂专家预热、事后挑题同种子复测、放水 Gate A2 门槛与踢掉强基线”制造虚假胜绩 | 严格落实 `PLAYBOOK §13.1`：**严禁未过 SAC 逐行代码审计擅自入队上卡**；审码必查三项红线：① 所有对比方法离线数据/预算/预热严格对等；② 严禁从历史日志事后挑题在同 `trial` 复测（`Double-Dipping`）；③ Gate A2 门槛严禁放水或私删 `Veto-1` 强对照 |
| **FALS-28** | `BENCH-03 / 05 / 06 / 07` | ① 评测参考集嵌于训练池且未做量尺链接，未跑零效应合成负对照；② 混用原始/残差/潜效用三种相关量纲与逐题伪重复 $t$ 检验（$p=10^{-269}$）；③ 跨表拼贴 `v2`/`v3`/原始值、多代选幂次仍伪称“零 | 严格落实 **`PLAYBOOK v4.0`、`lint_repo_hygiene.py v4`（Check 6 & 7）与 `RED_TEAM_AUDIT_GATES.md` `G27–G30`**：① 新评测指标/协议必先过 **2 分钟 0-GPU 零效应合成负对照**，参考集须留出并对齐量尺；② 严禁跨层级混比 |
| **FALS-29** | `W2-10 (& CA-01 L2-Medoid)` | 在多模态流匹配/扩散 VLA（`Pi0.5 / Pi0`）中，对多个动作轨迹做欧氏均值、对偶均值或几何中位数共识会落入跨模态折中（Mode Averaging）死谷；高敏感度翻转诊断并不自动推出线性聚合增益 | 严格落实 **`PLAYBOOK v3.2 §13.6`**：任何流/扩散多粒子推理聚合方法（TTS / Antithetic / Ensemble）立项**必须强制绑定同粒子数独立均值 `indep_k` 作为 Veto-1 必配基线**，并在 `n=32` Gate A 25 分钟内验真伪，打不赢 `indep_k |
| **FALS-30** | `W2-08` | 误将视频帧长差异导致的原版 TOPReward 虚低归因于“时间对称偶分量污染”，忽略了三大平凡混杂因素（帧长先验、卡死 vs 运动幅值、单末帧/首尾双帧静态充分性），2× 算力时间反演净收益为负 | 严格落实 **`PLAYBOOK v3.3 §13.7`**：凡视频/VLM/世界模型过程打分与验证器提案，Gate-A **必须同时捆绑三大混杂控制基线**：① `Uniform-M Log-Odds`（控帧长）；② `pixel_l2 / state_disp`（控运动量）；③ `final_frame` 与 `e |
| **FALS-31** | `W2-12` | 离线梯度余弦提升（`0.926 → 0.992`）无法克服单卡小 batch 稀疏 0/1 奖励下 $3\times 10^8$ 自由度的极低策略梯度信噪比——Adam 逐坐标自适应归一化会直接把低 SNR 噪声放大并摧 | [⚠️ G35 已降级为未证实，严禁引用背书] 原 P105 受 .mean() KL Bug 污染，任何全崩负结果升 FALS 前必先过 G20 排雷 |
| **FALS-32** | `VLA-06` | 只在立项时查重、没在封版前复查；把同 3 个初始态的重复当独立样本；用弱模型（SmolVLA）的显著性代表整体 | PLAYBOOK §14.1 撞车四节点复查；§14.3 G6 样本独立性（确定性策略跨 seed 必须逐局一致）、G7 分层显著性 |
| **FALS-33** | `VLA-02` | `verify_*.py` 只核“表格数字 = JSON”，从未核“论文常数/公式 = 运行配置/执行分支” | §14.3 G1 论文常数↔运行配置、G2 方法名↔执行分支、G8 基线公平、G12 跨硬件混用 |
| **FALS-34** | `CA-01` | 在审稿意见基础上立项却没查是否已有人做；选样代码直接用结果指标排序 | §14.1 撞车机制、§14.3 G5 选样排序键、G13 占位符、G15 思想来源 |
| **FALS-35** | `流程级（5 篇 L5）` | 审计者与写作者共享流程与上下文；检查“自洽”（数字=JSON）而非“真实”；按 LLM 审稿人偏好写大词定理；SHA 封版把错误锁死 | §14.4 G17 独立红队前置于封版、§14.1 双路查重取并集、§14.2 爆炸提升/饱和榜单警报、废止 §1 |
| **FALS-36** | `W2-13` | 少样本 SFT（32 demos）中，28D 随机高斯幽灵噪声在 `action_in_proj` 中充当隐式 Input-Noise / Gaussian-Dropout 正则化器；用确定性球壳替换虽压低梯度方差与训练 | 严禁把离线梯度方差清零、投影能量归零或训练 MSE 下降当成闭环泛化收益的代理证明；凡去噪/掩码/结构化 SFT 提案，必须直接以 `n>=64` 真实 3D 闭环盲测 `Fuse-1` 对比原版随机噪声 SFT，并加测确定性 vs 随机初始噪声诊断 |

---

## 三、早期历史批次（`W2 / BENCH / VLA / WILD / VAL` · `57` 项归档，注：`3B+` VLA 微调与离线 BC 已禁新立项）

| ID | 主赛道 | 死因代码 | 历史淘汰方案 | 一句话死因摘要 |
|---|---|---|---|---|
| `W2-14` | `noise_flow` | `FALS_PROXY_CLOSEDLOOP_DECOUPLE` | ATGD (Asymmetric Timestep Gradient Decoupl | P112 PickPlaceCan n=50 CRN FP32: B0 final=78%(best=84%) vs Ours_ATGD final=82%(best=82%), final_delta=+4.0pp (McNemar p=0.6875 n.s |
| `W2-13` | `noise_flow` | `VETO4_NO_VANILLA_GAIN` | ISO-SHELL SFT (Schema v3.6 L40S 大 Batch 跨形 | 诚实证伪止损（P111 7206.4s 触发 EARLY_STOP_FUSE1_GAIN_LT_10PP，省 ~2h L40S：Step-0 28D 幽灵梯度方差 52.94%→0.00%、投影层幽灵更新能量 >90%→0.00%、4D 训练 MSE 0.06 |
| `W2-12` | `noise_flow` | `VETO4_NO_VANILLA_GAIN` | AO-Flow (流匹配 VLA 后训练非对称零填充幽灵列梯度泄漏与正交对偶球壳机制 | / CONFIRMED_DEAD（PR#4 双路外部审计：维持死刑——正交球壳物理前提已被干净的 W2-13/FALS-36 证伪且与 W2-07 同轨冲突；但订正 P105 L759/L1064 含 .mean() logprob G20 Bug 与缺 ta |
| `W2-10` | `noise_flow` | `VETO1_TRIVIAL_BEATEN` | GHOST-FLOW (跨形态 Flow-VLA 32D 零填充幽灵维外积劫持与球壳 | 彻底止损（P101 Gate A 27min 诚实熔断，省 ~5h 算力：28D 幽灵维敏感性真实但推理端对偶平均 ours_equi_anti2 65.62% == veto1_indep2 65.62%，gain_vs_best_veto1 = 0.0 p |
| `BD-03` | `eval_safety` | `VETO8_TEMPLATE_SATURATION` | Conformal Safety 18-Paper Audit (0-GPU 共形安 | 清退结案（撞 arXiv:2611.23685 保守性下界定理 + Position 唯一配额锁死 BENCH-01⊕04 + 75.56% 冻结无解法） |
| `BENCH-07` | `eval_safety` | `VETO2_STATISTICAL_INVALIDITY` | Drift-Valid Sequential PPI (漂移有效序贯预测驱动推断) | 彻底止损（零漂移宽度比 0.987 无收益；真实漂移下标称 95% CI 实测覆盖率崩盘至 75.8% / 42.4%） |
| `BENCH-06` | `eval_safety` | `VETO2_STATISTICAL_INVALIDITY` | Right-Tail Judge Inversion (右尾裁判平局反转) | 彻底止损（29,760 rollouts 平局率仅 1.44%，去平局前后 within_auroc 差 2.5e-5 零效应自证伪） |
| `BENCH-05` | `eval_safety` | `VETO1_TRIVIAL_BEATEN` | Phylogenetic Collapse in LLM Arena / IRT B | 彻底止损（Arena 106k CV NLL p=0.1944 不显著；2/3 榜单输平凡硬去重 Res_Hard_Dedup；历史 grand_slam 命名已加帽冻结） |
| `BENCH-04` | `eval_safety` | `STOP_INSUFFICIENT_EVIDENCE` | Embodied World-Model Evaluator Forensic Me | 同率双峰误拒 74/200，超出 4% 上限。用途分离无独立确认集，释放 ICML 2027 Position 名额 |
| `BENCH-03` | `eval_safety` | `RED_OCEAN` | Harness Identifiability (Model×Harness 不可辨 | 0-GPU 文献撞车止损（与 2612.00693 / 2611.38676 等 12 篇撞车） |
| `BD-02` | `noise_flow` | `VETO3_TOY_OR_PRIVILEGE` | STEIN-DARE-O2O (CHAIN-D3 零反传共形流离线到在线 RL) | / CONFIRMED_DEAD（PR#4 双路审计：L667 单边偷喂 150 条专家演示与 250 步 Critic 预热致残 DSRL/ResiP、L455 离线库漏加 L882 +2.5cm 外参偏移、L195 共形门控锁死、RFM Stein 算子未 |
| `BD-01` | `noise_flow` | `VETO1_TRIVIAL_BEATEN` | Dissipative-Flow-QP & Bifurcation-Hysteres | 0-GPU 代码审码拦截止损（触犯 P4 启发式推理补丁禁区 + L1393 放水 Gate A2 至 >0.0pp 并剔除 highfreq_h1） |
| `CA-03` | `noise_flow` | `VETO2_STRONG_BACKBONE_IMMUNE` | Latent-Sphere Momentum (潜球面动量多模态防塌缩) | / CONFIRMED_DEAD（PR#4 双路审计：补查出 L108 尾部槽复制末步噪声致块内相关 0.9025 与自身定理 1 自相矛盾，叠加 L73 事后挑题 Double-Dipping、Pi0.5 无均值塌缩及 PYoCo/Legato/MAWS/S |
| `CA-02` | `perf_sys` | `RED_OCEAN` | Pre-Contact Idle AoI Scheduling (接触前空闲信息年龄 | 清退结案（RED 三面合围：2609.22587 + ICLR'27 #26172 + 2612.16123 IGAC；且漏检 gripper_only Veto-1） |
| `CA-01` | `eval_safety` | `RED_TEAM_KILLED` | The Best-of-N Mirage in Embodied TTS (具身测试 | 红队撤稿（FALS-34）— 被 arXiv:2610.37196（闭环 BoN + CRN + 重复续演测 selectable headroom）正面撞车；核心思路源自 ICLR 2027 Sub #51955 Reviewer 3bcr 却在投稿稿删去出 |
| `W2-09` | `perf_sys` | `VETO1_TRIVIAL_BEATEN` | HOMO-RMS (单噪声图去均值中心化 + Hadamard 激活量化，0-GPU | / CONFIRMED_DEAD（PR#4 双路审计：0-GPU CPU 阶段即败给零校准在线去均值+Hadamard 基线且被 Massive Activations / CentriQ / HadaNorm / HoloQ-VLA [2605.28803] |
| `W2-08` | `eval_safety` | `VETO1_TRIVIAL_BEATEN` | TIME-ARROW (零样本 VLM 机器人奖励的奇偶时间反演正交分解) | 彻底止损（P102 21.9min 触发 EARLY_STOP_GATE_A2_VETO5 / VETO1_TRIVIAL_BEATEN：单向 Uniform-M AUROC 0.8888 > ours 0.7666，0 参数 pixel_l2 88.89%  |
| `W2-06` | `contact_ctrl` | `VETO1_TRIVIAL_BEATEN` | SEC (空间事件时钟重参数化破安全限速早闭退化) | P94 19.6 分钟早停止损（SEC 66.67% 与平凡 EMA 慢放 66.67% 呈 0W/0L p=1.000，落后 h=3 83.33%） |
| `W2-05` | `perf_sys` | `VETO1_TRIVIAL_BEATEN` | FLOW-CASCADE (双规模级联流式 VLA 路由，0-GPU 前置 Veto | 0-GPU 前置 Veto-1 否决弃用（静态 LIBERO 易被单模型长块 LazyReplan 击穿，未上卡） |
| `W2-04` | `perf_sys` | `VETO5_PROXY_DECOUPLED` | Action-Doppler v2 (相邻动作块差分动态目标速度补偿) | P88 4 分钟 Gate A 硬熔断止损（mean_approach_cos=0.1022 < 0.50, 省 35min） |
| `W2-03` | `noise_flow` | `VETO1_TRIVIAL_BEATEN` | WAVE2-EXFLOW (排除式空间指代流形禁忌雕刻) | P85 极速早停止损（1 行正则删 not 拿 86.67% 触发 VETO1_TRIVIAL_BEATEN） |
| `W2-02` | `noise_flow` | `VETO4_NO_VANILLA_GAIN` | DS-FG (盲眼差分流场门控破位置记忆快捷键) | P87 早停证伪止损（盲眼减法致 s01_shift -40.00 pp, 1W/13L, p=0.001831） |
| `W2-01` | `perf_sys` | `VETO4_NO_VANILLA_GAIN` | ASYM-CAM-KV (双视角时空不对称块 KV 复用) | P86 28m 提前熔断证伪止损（SlowBase-FastWrist K=8 12.5% vs Vanilla 91.7%, -79.2 pp） |
| `REF-10` | `noise_flow` | `RED_OCEAN` | 历史动作初始化流匹配(A2A)接触回撤惰性死锁 | 清退结案（双路查重截获先前遗漏的两枚撞车弹：STEP 2602.08245 [ICML'26: warm-start 死锁+速度感知扰动] 与 WarmPrior 2605.13959 [历史+高斯先验] 前后夹击） |
| `REF-09` | `vision` | `RED_OCEAN` | 跨任务混合训练隐性视觉前缀相位干涉 | 清退结案（RED：撞 ICLR'26 Residual Feature Integration + HiMoE-VLA 2512.05693 + CORAL 2603.09298 + ShareVLA；视觉板块 0/8 存活） |
| `REF-08` | `noise_flow` | `VETO1_TRIVIAL_BEATEN` | 稀疏RL切向过探索与法向零探索错位 | / CONFIRMED_DEAD（PR#4 双路审计：正面撞车 Principal Steering Subspaces 2609.33765 与 OpenReview RetraQ，且宿主 VAL-02 在真 3D SAC 上被 5-10 行无门控全空间残差 |
| `REF-06` | `eval_safety` | `RED_OCEAN` | 视频/潜空间世界模型接触物理幻觉 | ⛔ 红海淘汰 |
| `REF-05` | `contact_ctrl` | `RED_OCEAN` | 动作分块与底层PD/阻抗刚度-视域共振 | 清退结案（RED：2026-09 爆发 Imp-ACT 2609.31225 + CompVLA 2609.23614 + Facet-0 2609.01596 等 6 篇围剿，且紧邻 W2-06 败于 h=3） |
| `REF-04` | `contact_ctrl` | `VETO3_TOY_OR_PRIVILEGE` | 物理非对称不可逆悬崖与风险中性BC | 清退结案（虽查重较干净，但离线成功演示零单边悬崖信号且衍生实证 WILD-03 在 3D Square 反跌 -12.6pp FALS-08） |
| `REF-03` | `noise_flow` | `RED_OCEAN` | Flow Matching少步离散夹爪-连续位姿频谱失步 | 清退结案（RED：撞 OpenReview'26 OneRobo 臂低频/爪独立 + FAFM 2606.20135 + FreqFM 2609.10405，且前提被 2610.30735 反证） |
| `REF-02` | `noise_flow` | `VETO4_NO_VANILLA_GAIN` | 潜噪声雅可比瓶颈坍缩 (源头→VAL-02) | ⛔ 随 VAL-02 止损 |
| `REF-01` | `noise_flow` | `RED_OCEAN` | 离线评估流形法向恢复力盲区 (源头→VAL-01) | 清退结案（源头已并入 VAL-01；离线选模正面撞车 RACE 2611.05838 且 DRG 剔除稻草人后负相关 FALS-15） |
| `WILD-09` | `noise_flow` | `VETO5_PROXY_DECOUPLED` | CTMC 离散流 × Prophet 变步频 | 19s 极速证伪止损（FALS-06：离散 32.4% vs 连续 66.3%，步数反转） |
| `WILD-08` | `perf_sys` | `VETO6_FAKE_EMBODIED` | FlexiCache VLA (稳定性画像KV卸载) | 已止损/无效实验冻结（开 QFetch 后选层 0 增量，与 MLSys'26 零增量，无真实具身闭环） |
| `WILD-07` | `vision` | `VETO1_TRIVIAL_BEATEN` | 气象同化遮挡-触觉闭环 (ForcingDAS) | 已止损/无效实验冻结（occ=0.90 强遮挡 44.8% 惨败 EKF 69.2%，过力 36.3% vs 0%） |
| `WILD-06` | `memory` | `VETO3_TOY_OR_PRIVILEGE` | 桌面即显存 (Workspace-as-RAM) | 已止损/无效实验冻结（源码硬编码 arch=='workspace_ram' 只准自家改题搬块） |
| `WILD-05` | `vision` | `VETO3_TOY_OR_PRIVILEGE` | 刻意闭眼与降质控制 (Blind-Pulse) | 已止损/无效实验冻结（0 JSON 玩具到达任务，高危弱基座假阳性） |
| `WILD-04` | `contact_ctrl` | `VETO3_TOY_OR_PRIVILEGE` | 1-Bit 物理回声探针 (Micro-Poke) | 已止损/无效实验冻结（零重力浮块玩具偷喂近真值槽位与 occ_std，6-DoF 峰值力 124–149N） |
| `WILD-03` | `contact_ctrl` | `VETO4_NO_VANILLA_GAIN` | Anti-Demo 故意搞砸教学 | 科学止损归档（FALS-08：真 3D Square -12.6 pp） |
| `WILD-02` | `perf_sys` | `VETO3_TOY_OR_PRIVILEGE` | 睡眠编译策略 (Task-JIT) | 已止损/无效实验冻结（全仓 0 脚本 0 JSON 且前后数字 85.6% vs 57.3% 矛盾） |
| `WILD-01` | `perf_sys` | `VETO6_FAKE_EMBODIED` | 弹速卸载 VLA (Elastic Offload) | 已止损/无效实验冻结（24 道纯文本整数加法冒充 VLA 精度 + 手写假 RTN INT4） |
| `FRONTIER-03` | `noise_flow` | `VETO2_STRONG_BACKBONE_IMMUNE` | VLA-RL 奖励诱导语义剥离与跨指令互信息锚定 (CI-KL) | P81 严格 FP32 证伪止损（RL 反事实不降反升 +6.67 pp，零续训浪费） |
| `FRONTIER-02` | `vision` | `VETO1_TRIVIAL_BEATEN` | 前馈3D模型自诱导目标漂移 (J_self & KMS-GL) | P80 双指标+Veto 1 诚实自证伪止损（不补跑 P81） |
| `FRONTIER-01` | `rua_agent` | `VETO1_TRIVIAL_BEATEN` | RUA 物理悬垂指针 (Physical Use-After-Free & CEI) | 已诚实证伪止损（P74 +2.78 pp 未过 +12 pp 门禁，且输 stateless 36.11%） |
| `RUA-01` | `rua_agent` | `VETO1_TRIVIAL_BEATEN` | PhaseBudget-RUA (接触相变思考预算对偶调节) | ⛔ P58 12/7mm 实测证伪提前止损 |
| `RUA-03` | `rua_agent` | `VETO1_TRIVIAL_BEATEN` | ContractRUA (AST物理契约后向切片微创修补) | 清退结案（撞 ICLR'27 OpenReview CAPSULE + 源码 Python 喂精确安全值给 LLM 抄写触犯 Veto-1 + 键名 Bug + RUA 0/4） |
| `RUA-02` | `rua_agent` | `VETO1_TRIVIAL_BEATEN` | PhyType-RUA (物理精度类型系统 UncertainArray) | 已诚实证伪止损（P78 4B 40.7% / P79 8B 63.9% 显著落后于 0-LLM 解析正交 89.8%） |
| `BENCH-02` | `vision` | `VETO2_STRONG_BACKBONE_IMMUNE` | VPA-PDAR 运行时掉物相位路由 | ⛔ P49 实测双项止损结题 |
| `BENCH-01` | `eval_safety` | `MERGED_INTO_BENCH04` | 具身基准评测排序反转与源码审计 (ICML Position Track) | 已并入 BENCH-04，合并题停止投入，未占用 Position 名额 |
| `VAL-02` | `noise_flow` | `VETO4_NO_VANILLA_GAIN` | 潜噪声雅可比瓶颈零空间坍缩 (NSCS) | / CONFIRMED_DEAD（PR#4 双路审计：虽查出 run_stage3b_sac_3d:L135 用标量门控替代 eigh 投影且 .mean 正则污染了 Stage3b 数字，但代码正确的 Stage3 PPO 无选择性、真 3D 被 5 行 R |
| `VAL-01` | `noise_flow` | `RED_OCEAN` | 流形法向恢复力盲区 (OT边界恒等式 + v-CTRC) | / CONFIRMED_DEAD（PR#4 双路审计：查出 run_stage3:L366 删 RACE 累积项、run_stage4:L542 t_c=1 奇异及汇总隐藏崩溃稻草人 mlp_iso_jac [去后 Can 选模 -0.639]，叠加 3D 5 |
| `VLA-05` | `vision` | `VETO2_STRONG_BACKBONE_IMMUNE` | Proprio-Heal / PIT (本体劫持自愈) | ⛔ 科学止损结题 |
| `VLA-04` | `vision` | `VETO2_STRONG_BACKBONE_IMMUNE` | GeoAnchor-VTTA (2D单应性视角偏移自适应) | ⛔ 科学止损结题 (FALS-01/03) |
| `VLA-01` | `vision` | `VETO2_STRONG_BACKBONE_IMMUNE` | Ada-VFG (反事实视觉-语言CFG纠偏) | ⛔ 科学止损结题 (FALS-02) |
| `VLA-03` | `eval_safety` | `VETO4_NO_VANILLA_GAIN` | TV-SCP / Conformal-Recovery (0ms共形预警自救) | P82 v2 完赛证伪止损（490 局 π0.5：扰动集 vs Vanilla +2.0 pp, p=1.000；干净集 -4.0 pp） |
| `VLA-02` | `perf_sys` | `RED_TEAM_KILLED` | Ada-RTC / Flow-Stitch (1-VJP异步流分块) | 红队撤稿（FALS-33）— 论文 ≠ 代码：Eq.5 Ada-Blend 来自废弃分支 ada_rtc_v2、Id-Jac 实为 vjp_steps=1、Spatial 上限写 220 实跑 280（按 220 截断主结果 -10pp）、s_max 写 14 |
| `VLA-06` | `noise_flow` | `RED_TEAM_KILLED` | One Step Is Better Than Ten (Tweedie Flow- | 红队撤稿（FALS-32）— 被 arXiv:2610.30735（6 VLA + 真机：单步 Euler 基本不输多步）与 2606.05737 / 2604.05656 正面撞车；3-seed 实为每任务仅前 3/50 初始态（inits[ep % len |
