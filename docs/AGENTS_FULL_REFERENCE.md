# Auto-Research v4.2 科研治理、防撞车与反虚高全量参考规范（原 `31.3 KB` 完整细则 · 与内联 `AGENTS.md` 同步）

> **任务范围优先**　下文自动推进仅适用于已委托的探索和实验。按[结果审核](RESULT_REVIEW.md)交[结果卡](RESULT_CARD.md)后切下一题。用户只要调研或审核已有结果时，不注册、派单或启动实验。即使初审、总控通过或已有返工单，也须用户明确点名要求写稿才进入写作。§6 的论文和封版要求在相应阶段执行。

本规则适用于 `c:\Users\33539\Desktop\auto` 及其所有子目录（特别是 `auto-research/`）下的调研、立项、实验编码、算力调度、写稿与红队审计任务。权威细则位于 `auto-research/docs/PLAYBOOK.md`（v4.0 §14 最高优先级）、`auto-research/docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`、`auto-research/docs/RED_TEAM_AUDIT_GATES.md`（G1–G36）与 `auto-research/docs/FALSIFICATION_LESSONS.md`（FALS-01~37）。

> **批量执行优先读[执行契约](BATCH.md)**。旧命令示例统一加进程级范围，审核登记和结单绑定同一证据版本。任务级探索、写作授权不得从数据或上个任务继承。

## 1. 多会议投递矩阵（ICML 2027 + 具身 RSS / IROS）、唯一台账与算力/基准红线

- **双轨目标投递矩阵（通用 ML 顶会 + 具身机器人旗舰顶会协同布局）**：
  1. **通用机器学习主战场 `ICML 2027`**（摘要 `2027-01-14` / 全文 `2027-01-22`）：聚焦跨架构普适 ML 机理与统计理论。经 PR #4 35 项外部双路法医审计校准后现役布局：
     - **Position Track 唯一主力 `BENCH-01 ⊕ BENCH-04` 解封返工（`L3_REWORK`）**：经 PR #5 双路独立盲审（`NO_GO, P0=2 / P1=11 / P2=8`）已自 `sealed_vault` 解封退回 `L3_REWORK`，按[复审 #6](https://github.com/QLL-CCDD/auto-research/pull/6)先评估主张。`docs/audits/2026-12-14_bench04_rework_tasklist_and_stoploss.md` 的 21 项返工仅供获授权后的对应工作参考（全仓同届 Position 硬配额维持 1 篇；返工重封前必全过 `G1–G41`）。
     - **去 VLA 具身/RL 现象先行探索线（`NV1–NV5`）**：原 `W2-14 (ATGD)` 已因 `P112` `Δ=+4.0 pp (p=0.6875)` 正式止损结案（`L0_FALSIFIED`，0 GPU）；原 `W2-07` 经 `P121`（`2611.26627 BlockSteering=69.0%` 胜出、`G33 Span25=48%–51%`）已正式停烧 `l40s-1` 并锁定 `SALVAGE_TO_ROBOTICS`（改投 `RSS / CoRL / IROS 2027`）。新主力候选全面按下方 **Gate-0 现象先行门禁** 筛选。
  2. **具身智能与机器人旗舰出口 `RSS 2027` & `IROS 2027`**（兼顾 `CoRL / ICRA`）：
     - 凡**物理接触动力学、连续闭环控制、推理延迟-控制频率物理耦合、多阶段精细操作或 Sim2Real 闭环**见长的具身课题（含在研探索线或从纯 ML 线分流的具身实证课题），支持直接对标 **`RSS`**（8 页正文 + 参考文献/附录，双盲，高度看重原创物理/控制/学习机制与强机器人基线）与 **`IROS`**（IEEE `ieeeconf.cls` 双栏 **6–8 页总长含参考文献、无内嵌长附录**，**必配 1–3 分钟高质量闭环仿真/真机补充视频 `Supplementary Video`**，看重完整机器人系统闭环与工程复现性）；
     - **防伪铁律跨会零妥协**：无论目标会议是 `ICML`、`RSS` 还是 `IROS`，本规则 §2–§6 的双路查重、反爆炸提升 7 步排雷、反饱和榜混池、置顶《冷水四问披露表》、论文=代码=JSON 对账、独立红队与 `P-Accept`（`--venue ICML / RSS / IROS`）同行盲审一律 100% 强制执行；已因硬伤红队撤稿的 `VLA-06`（FALS-32）、`VLA-02`（FALS-33）、`CA-01`（FALS-34）未经负责人显式重立项不得自动复燃耗卡。
- **选题方向硬禁令与唯一窄口子（严禁改训 VLA 大基模与常规 BC/SFT 刷榜，精准放行 `10M–100M` 真视觉/下游一步物理动力学动作层）**：
  - **严禁新立项 VLA 大基模（`3B+`）改动/微调与常规 BC（纯离线模仿学习 / SFT 刷榜）课题**：任何探索与调研对话一律不得加载、训练或全参微调重型 VLA 视觉语言基座权重，也不得做无连续时间物理机制的常规离线 BC 刷榜或扩散/流场噪声微调小补丁；
  - **唯一精准窄豁免（防放水三道紧箍咒 + 告别低维玩具）**：允许研究**上游大基模无关（Backbone-Agnostic）的下游「连续时间物理动力学/接触/执行器约束一步并行动作轨迹生成层（Post-DSAL 1-Step Dynamical Action Head）」**——① 支持 **`10M–100M` 正规高维 RGB/点云 Visuomotor Policy 闭环**（如 `ResNet / ViT-S / PointNet + UNet / Transformer`）或至多 1 个 `≤0.5B–1B` 开源轻量预训练策略的冻结骨干挂载评测（既不碰 `3B+` VLA 巨无霸，也**严禁退化为手搓凑数玩具 XML 或纯 2 层小 MLP 自嗨**）；② 允许用公开 3D 基准标准轨迹监督或在线 RL 训练该动作生成层，但 **Gate-0 Stage-0a 必须同台硬刚 `DSAL (arXiv:2612.14443)` 闭式一阶 ODE 复现 + `Veto-1`（普通一步块预测 + 三次 Hermite 样条插值 / 二阶临界阻尼低通滤波）**，赢不了两者之一立即 0 沉没止损；③ 立项查重必须正面引用 `2612.14443` 并写清 `delta_boundary`；
  - **全仓主力聚焦领域**：具身物理接触控制、连续在线 RL / 自适应控制、部分可观测主动探测（POMDP）与长程物理记忆、安全控制屏障与失效相界认证、机器人电机/延迟动力学、一步物理动力学动作生成层及评测统计认证等未解真问题。
- **零黑户目录与四表同步**：全仓唯一事实源为 `auto-research/docs/ideas/master_idea_ledger.json`，新建任何 `experiments/<dir>` 或 `ideas/<dir>` 当天必须同步四份台账（`master_idea_ledger.json`、`MASTER_IDEA_LEDGER.md`、`IDEA_TAXONOMY_AND_AUDIT_INDEX.md`、`dashboard/idea_tags.json`），确保 `unregistered_dirs=0`。
- **算力与环境铁律（全卡无差别满载 + 《三级可负担算力硬标尺 Compute Envelope》防两极失真）**：
  - **全池可用单卡盘子（`qianlei-1/2` 5090 + `L40S` + `4090` + `Colab` 共享池）**：
    - **全卡可用原则**：`l40s-1`（NVIDIA L40S 48GB，`/workspace/auto_queue`）、**`4090_first_use`**（别名 **`qianlei` / `qianlei-1`**，RTX 5090 32GB）、**`qianlei-2`**（RTX 5090 32GB）、**`4090-A`、`4090-B`、`4090-C`、`4090-D`、`4090-E`**（RTX 4090 24GB）、**`5090-A`** 与 **Colab Pro+**，**全部授权直接用于并行实验验证**（永久禁碰 `4090_youxian1 [50734]`、`4090_youxian2 [50646]`、`westd:48571` 与 `featurize-3`；`4090-B / 4090-E / 5090-A` 关机时免空探，上线即用）；
    - **《三级可负担算力硬标尺》（所有调研找 Idea 与实验排期必须严格落在此甜点区间，严禁“要求零算力手搓玩具 XML”或“盲目乐观画百卡 5 大榜烂尾大饼”）**：
      1. **Stage-0 快筛探针**：单卡严格 `FP32` **`0.25 – 0.75 GPUh`（`15–45 分钟`）**，在 **1 个**公开标准 3D 基准的 `2–4` 个代表任务 × `3–4` 臂验明缺口（**下限硬红线：严禁手搓凑数玩具 XML**）；
      2. **Tier-1 立柱实验**：同一张物理单卡严格 `FP32` **`2 – 6 GPUh`**（半天内跑完），支持 **`10M–100M` 真 RGB / 点云视觉闭环**在 1 个主力公开 3D 基准（`4–8` 任务 × `6–8` 臂 × `3` seeds）定生死；
      3. **Tier-2 顶会主力正表默认预算**：同一张物理单卡严格 `FP32` **默认整篇论文合计 `12 – 36 GPUh`（默认封顶 `≤ 48 GPUh`，单张 `L40S / qianlei-1·2 5090 / 4090` 1–2 天内 100% 跑穿主表；严禁依赖多机多卡 DDP）**，默认采用 **「1 主力深打（含真视觉闭环+全消融）+ 1 跨套件泛化验证」共 `≤ 2 个`公开 3D 基准** × `3–5` seeds（未经用户批准严禁前期擅自狂铺大量重型视觉榜烧卡烂尾）；
      4. **通关前人工触发「多基准重装加分可选包（User-Triggered Heavy Bench Expansion）」**：不盲目一刀切否定多基准测试对顶会中稿率的实质加成！当某个好 Idea 已跑通默认 `≤ 2` 套基准核心闭环、经红队/`P-Accept` 初评验证方法过硬进入通关冲刺前，若判断增测第 3–4 套公开 3D 基准能显著拔高审稿竞争力（消除覆盖面挑刺），主攻总控/调研官应将其整理为**带明确 `GPUh` 估算与预期中稿率增益的【通关前可选扩展事项】呈报用户**，**待用户点头启动后即可突破 `2` 套基准 / `48 GPUh` 默认上限执行重装补表**。
    - **防排队空等与榨干 GPU 算力**：当 `l40s-1` 出现排队（`pending >= 1`）时，必须第一时间将待跑作业并行分流至当时任何空闲的 `Colab L4` 或空闲 `4090 / 5090` 节点（绝不允许有空卡闲置却在单队列干等）；编写 3D 采样/RL 脚本时优先采用**并行向量化环境（`SyncVectorEnv / AsyncVectorEnv`）+ 大 Batch GPU 张量更新**真正吃满显卡算力，避免单环境纯 CPU 慢循环浪费 GPU。
    - **`l40s-1` 环境防秒崩须知**：`/opt/conda/bin/python` 原生已装 `torch 2.7.1 + mujoco 3.1.6 + robosuite`，且已在个人数据盘配妥零污染隔离依赖 `/root/gpufree-data/pydeps`（`gymnasium 1.4.0`，未动共享 `/opt/conda`）——跑 `gymnasium` 脚本入队时在命令前加 **`PYTHONPATH=/root/gpufree-data/pydeps`** 即可直接在 `l40s-1` 满速运行，杜绝 `0.5s ModuleNotFoundError` 废单。
    - **Colab Pro+ NVIDIA L4（22.5GB）零 Token 守护**：后台 `start_new_session=True` 拉起 Colab 作业后，**严禁挂载每 15–30 分钟唤醒一次 LLM 的 `schedule` 定时器刷日志**，一律使用 `wait_job_done.py --colab-wait` 零 Token 自动备份与完赛单次唤醒（见 §7 刀 ①）。
  - **余量弹性合跑与登记红线**：派发非队列直连节点前先查 `NO_PROXY=127.0.0.1 python C:\Users\33539\gpu-manager\client.py status` + `nvidia-smi`（**优先选空卡；若卡上仍有充足显存与算力余量，轻量快筛/小任务可共享合跑，严禁过多任务扎堆挤占导致显存溢出或吞吐效率下降；测墙钟耗时/FPS 基准时仍须独占物理卡**），启动必调 `client.py start`、完赛必调 `client.py finish`（`4090-D` 手动启动必加 `taskset -c 0-11,14-31`）；
  - **跨卡数值与对比公平铁律**：全线严格 **`torch.float32`（`allow_tf32=False`）**；**同一实验的所有对比臂（`Ours`、调优强基线、`Veto-1` 平凡基线）必须在同一张物理 GPU 上完整跑完**（严禁跨不同型号 GPU 混拼墙钟耗时或闭环轨迹）；2 核本机禁跑重蒙特卡洛；所有输出 JSON 必须用 Python 原子写入**无 BOM UTF-8**（严禁用 PowerShell `>` 重定向）。
- **Gate-0「现象先行（Phenomenon-First）与 3D 强基线天花板探针」中稿导向硬门禁（终结“生僻词包装老题 / 1D 玩具大胜 → 3D 连败”断层）**：
  1. **中稿导向的“新现象”定位（拒绝生僻术语换皮老题，聚焦真实未解物理/系统盲区）**：禁止先拍脑袋拼凑跨学科生僻名词再去成熟老任务凑微增量（AI 与人类审稿均会剥壳判 `incremental / over-complicated`）；立项切口必须瞄准**真实具身物理或闭环系统中主流范式集体失灵的具体未解失效现象**。评价主轴不限于终态 `Task SR`，同等支持**安全零违约界、5×+ 样本/墙钟效率帕累托、多速率异步延迟/单侧接触切换死锁、求解器/Sim2Real 接触失配鲁棒性与严格统计校准界**等高价值中稿维度（严禁为圆故事削弱基线或挑有利切片）。
  2. **写多臂代码前必过 Gate-0 真实 3D 现象与强基线收敛探针（= 论文 Figure 1 动机实证前置）**：
     - **玩具胜绩零放行权（非对称铁律）**：2 分钟纯 CPU 代数 / `G27` 零效应反例**仅具一票否决权，绝无立项放行权**——严禁以“1D / 离散 / 准静态 CPU 玩具赢了”作为开写 3D 多臂脚本的依据；
     - **Stage-0a 两段式 3 臂快筛（严禁 Gate-0 一上来塞 8–16 臂在慢卡跑数小时）**：任何新探索课题（`NV1–NV5` 等）在编码多臂 `run_tier1.py` 前，必须先在目标真实 3D 环境（使用独立 `probe_seed`，跑在空闲 GPU / Colab 上，禁 2 核本机裸跑）先仅跑 **`标称/Oracle 可解锚点 + 2 个最强无特权钢人基线`（共 3 臂，总墙钟 `≤ 15–20 min`；选自 `3-LR SAC` / `GRU-PPO` / `Blind-DR` 反单轨迹折中基线 / 经典 `PID·EKF·FSM` 钢人，且从零训练 3D 在线 RL 类**必须训至最强基线学习曲线进入平台期，严禁砍短步数把慢收敛 `GRU-PPO / SAC` 误判为瓶颈**）**，调用 `tier1_harness.evaluate_gate0_probe(...)` 同时确认两项硬条件方可进入 Stage-0b（未过立即止损换题）：
       - **物理可解下限**：标称工况或特权 `Oracle` `SR ≥ 60%`（排除全臂 `0%–5%` 地板死区浪费算力）；
       - **真实结构性未解鸿沟**：`Oracle/标称上界 − max(全部调优强基线与经典钢人) ≥ +15 pp`，或在安全违约率 / 样本效率 / 校准误差主轴上存在 `≥ 2–3×` 调参与单轨迹折中（Hedging）均无法消除的硬缺口（该实测缺口直接作为论文 Figure 1 的 **Motivating Failure** 基石；无真实鸿沟立即换题）。
  3. **单核心极简机制、种子硬隔离与“单 Seed 双臂试刀”渐进扩臂**：
     - 针对 Gate-0 实测痛点仅设计**单一干净核心机制**（禁止堆叠 `A+B+C` 多补丁）；探针 `probe_seed` 与正式 Tier-1 盲测种子/初始态必须**严格互斥**（严禁看着正式评测集改环境参数或捏启发式，防 `G5`）；
     - 探针过关后，先在同单 seed 仅加跑 **`Ours` + `1 个去核心机制消融臂`**，唯有同时净胜探针最强基线与自身核心消融（`ΔSR ≥ +5.0 pp` 或效率/违约主轴 `≥ 2×` 且无退化），才允许扩写全套 8–10 臂 × 多 seeds 完整 Tier-1（最终由 `G17` 双盲独立红队 + `G31` `P-Accept` 真录用同行盲排双重检验真实中稿竞争力）。
- **上卡前 10 秒物理/协议自检硬断言（所有 3D `run_tier1.py` 强制调用 `tier1_harness` + `audit_preflight`）**：
  - 任何 3D `run_tier1.py` 入队或上卡前，**必须直接调用 `experiments/common/tier1_harness.py` 内置断言函数通过 10 秒自检**，未通过严禁入队或开跑：
    1. **`tier1_harness.assert_zero_t0_leakage(obs_by_regime, atol=1e-6)`**：实测核验 MuJoCo 软接触重力沉降、初始接触穿透反力、物体初始微偏移在 $t=0$ 与预探测窗口内绝对不向观测泄露隐变量标签或真实摩擦/刚度参数；
    2. **`tier1_harness.assert_arm_parity(arm_configs)`**：逐臂核验所有强基线与 `Ours` 使用完全相同的可控自由度（`action_dim`）、动作限幅（`action_limit`）、观测维（`obs_dim`）、步数上限（`max_steps`）与反馈频率（`control_hz`），**严禁给基线硬锁轴、降频或设置虚拟坐标障碍**；
    3. **`python -X utf8 scripts/audit_preflight.py --strict experiments/<dir>`（含自动 `G34` `.sh ↔ .py` 参数校验，`0 ERROR` 且代码/启动器 `G5/G6/G8/G34 WARN` 必须清零）**：自动静态比对 `.sh` 启动脚本与 `.py` `argparse` 默认超参（`max_steps`、`train_steps`、`num_iters`、`n_eval` 及严格 FP32 禁令），严禁 `.sh` 静默缩水步数或启用混合精度（`--strict` 确保尚无手稿的上卡前目录同样强制校验 `novelty_audit_log.json`）。
- **禁用基准**：所有新任务、重跑与 Position 核心支柱**全面禁用 `RoboDojo`**，统一采用公开 3D 强基准（`MetaWorld-MT50`、`ManiSkill3`、`CALVIN`、`RoboTwin`、`LIBERO-10 / Pro / Plus / CF`、`RoboMimic`、`SimplerEnv`、`RLBench`）。

## 2. 先双路去壳查重，后建目录/花卡（Stage N0 / N1 / N2 · G14 / G15 / G18）

- **无当期双路日志严禁上卡**：在立项（`ideation`）、Gate-A 过关进 Tier-2 前（`gateA`）、封版前（`freeze`）及截稿前 14 天（`pre_deadline`），必须由 **≥2 路不共享上下文的独立检索 Agent** 并行检索后取并集，落盘 `<dir>/novelty_audit_log.json`。
- **四类查询矩阵缺一不可（合计 ≥10 条查询）**：
  1. `Q1_de_embodied`：剥离全部 `VLA / robot / embodied / LLM` 外壳，纯查 ML/统计/生成算子（评测与统计类课题须额外延伸查**心理测量 IRT/DIF/Scale Linking、生物统计 GWAS/Kish DEFF、计量经济 Nested Logit/IIA** 经典公式，防 Veto 2 `A+B` 迁移）；
  2. `Q2_model_module`：目标基座名 + 模块名精准组合（如 `"pi0.5" "adaRMS" RL`、`"SmolVLA" "Euler"`；若用公开榜单/投票数据，必须按**具体数据集名与样本量**反查同数据集先例，如 `"Chatbot Arena" "106,134"`、`"RewardBench" IRT`）；
  3. `Q3_headline_paraphrase`：将核心结论改写为 2–3 种通用学术标题直查近 12 个月 arXiv / 顶会；
  4. `Q4_openreview`：核查 `site:openreview.net`（及公开投稿快照库）在审稿与审稿意见（**严禁抹去公开审稿意见出处包装成原创贡献**，`openreview_attribution_clean` 必须为 `true`）。
- **三级红绿灯与引文真实标题/任务域 API 强核验（G36）**：命中 `RED` 立即 0-GPU 止损；命中 `high` 重叠（`YELLOW`）必须正面 `cited: true` 并写清可证伪的 `delta_boundary`，放弃“首创”宣称；所有引用入库前须经官方 arXiv API（`papers/verify_arxiv.py`）同时核验**精确标题**（禁杜撰别名，如 `2605.28803` 实为 `HoloQ-VLA`）与**摘要真实任务域**（禁把纯文生图论文 `2610.04980` 误标为机器人 RL 近邻）。
- **已知高撞车禁区快查**：`2610.30735 / 2606.05737`（VLA 单步流推理）、`2609.34599`（$\pi_{0.5}$ RL 时间模块低秩集中与离散步特化）、**`2611.26627`**（DiT 冻结骨干 + 块输出观察无关转向向量在线 Flow-GRPO 超 LoRA）、**`2611.39685`**（`PE-RL` VLA PEFT 步长漂移与 `<0.5%` 追平全参 RL）、**`2609.33765`**（`PSS` 潜噪声主转向子空间）、`2610.37196`（BoN 噪声/余量分解）、`2610.14997 / 2612.10747`（零 VJP 异步动作块衔接）、`2605.20296 / 2412.00081`（权重奇异谱去遗忘）、`2612.00693 / 2611.38676`（Model×Harness 不可辨识性）、`2610.19095 / 2602.24086`（Arena 同族斜率倍率 $\kappa=\sqrt{(1-\rho_0)/(1-\rho_f)}$ 与同质面板题难度吸收）。

## 3. 反“12% → 92% 爆炸提升”熔断与 7 步法医排雷（`EXPLOSIVE_GAIN_HOLD` · G20 / G24 / G33 / G34）

- **废止迎合 LLM 审稿导向**：废除“追求 ≥15–20% 大反差、堆砌平凡恒等式定理与大词”的旧导向。真实 3D 具身诚实稳健增益常为 **`+5 ~ +15 pp`**；**看到暴涨第一反应是找 Bug，绝不是开香槟写稿**。
- **自动暂挂阈值**：凡出现 ① 单改 `ΔSR ≥ +20 pp` 或相对 `≥ 2.0×`；② 合理基线 `SR < 20%` 或微调后低于 Step-0 SFT `> 3–5 pp`；③ 相关性/成功率从 `0` 直跳 `0.9+`；④ 单挑子集暴涨而全集 `< +3 pp`，必须立即挂起 **`EXPLOSIVE_GAIN_HOLD`**，逐项跑完并记录 **7 步法医排雷**（再由另一 Agent 复核）：
  1. **基线对称性、Adam 单位坐标 RMS 步长同构与 `.sh` 协议对齐（G8/G33/G34）**：LoRA 强制测试 `alpha = rank`（`scale=1.0`）并独立扫 ≥3 档 LR；**在 Adam/AdamW 下对比正交列基子空间 $Q \in \mathbb{R}^{D\times k}$ 与直接坐标参数时，必须将正交基缩放为单位坐标 RMS（$Q \leftarrow Q\sqrt{D/k}$）或按每步实际策略 `approx_kl` 匹配有效步长（防 $\sqrt{D/k}\times$ 步长饥饿）**；审码必须同时核对 `.sh` 启动脚本与 CLI 传参（防 `.sh` 覆盖 `max_steps/num_iters` 及 `_ep=0` 首轮无 clip 后期步长上漂）；严禁“先打断腿再递拐杖”。
  2. **联合对数概率与 KL 归约**：PPO / GRPO / Flow-SDE 的联合动作 `logprob` 与 `approx_kl` **必须沿动作维与块时间维 `.sum()`**，严禁 `.mean()`（否则 KL 衰减 $D^2$ 倍并压死 clip）。
  3. **选样污染与任务泄漏**：子集选择代码严禁 `sorted(key=...)` 引用结果指标（`flips / sr / tau / gain`）；基座 SFT 已见任务严禁称为 `zero-shot / unseen OOD`。
  4. **超时步数与推理栈混杂**：若失败局超时率 `> 70%`，必须补测 `2× max_steps` 排除“单纯提速跨过超时线”假象。
  5. **样本独立性与种子不变性**：打印每 seed 的 `len(set(init_state_idx))`（禁 `inits[ep % 3]` 伪重复）；确定性策略跨 2 个 seed 必须逐局 100% 一致；多任务汇总用 Task-Clustered Bootstrap 95% CI。
  6. **同 JSON 全量无隐藏对账**：完整披露结果 JSON 中全部实验臂、全部子轴与套件（含中位数、最优/最差），严禁隐藏跑赢自己的基线或不利子集。
  7. **小样本真值噪声衰减基线**：真值试次 $n \le 25$ 时，必先跑完美代理蒙特卡洛零分布 $\tau_{\mathrm{oracle}}$（Oracle De-Attenuation），严禁把真值二项抽样噪声当成代理模型失效。

## 4. 反“刷爆榜单幻觉”与强制置顶《冷水四问披露表》（G7 / G25）

- **榜单饱和度分级**：
  - `SR_base ≥ 85%`（饱和榜单，如 $\pi_{0.5}$ 在标准 LIBERO `94%–98%`）：**严禁作为性能突破证据**，仅可作效率/轻量化方法的**非劣效护栏**（95% CI 下界 `> -2.0 pp`），且必须配对 `25%–75%` 黄金分辨区的伴随基准；**严禁将饱和强模型与低基线弱模型（低于社区公认复现 `>10 pp`）不等量混池凑 pooled $p$**。
  - 最小切片统计底线：单切片 `n < 50` 或不一致对 `W + L < 10` 严禁报比值倍数或“相变定律”；排序相关须具备 `N ≥ 8` 个**同代非退化**策略点（禁跨代模型错配凑高相关，且须在剔除崩溃稻草人后的 Top-K 竞争子集复核）。
- **报告置顶《冷水四问披露表》与反浮夸禁令**：全仓所有 Pilot 报告、`SUMMARY.md`、阶段汇报与论文草稿开头**必须置顶填写《冷水四问披露表》**：
  1. **Q1. 满配真基线净增益**：相对 $\max(\text{Init/SFT}, \text{同视域 Vanilla}, \text{独立调优强基线})$ 的 $\Delta_{\text{net}}$；
  2. **Q2. 榜单余量与单骨干拆解**：基座所处分辨区间，按每个骨干/套件独立列 `n / W-L / Holm-p / 95% CI`；
  3. **Q3. 失效边界（Where It Fails）**：显式列出零增益或倒跌的子套件/难度层/骨干，标题与摘要严格收窄至实测域；
  4. **Q4. 最小切片样本量**：最小子表 `n`、`W+L`、同代非退化模型数 `N` 与跨 seed 波动。
  - **严禁使用** `大满贯 / 碾压 / 暴打 / grand_slam / sota_crusher / 颠覆共识 / 大一统 / 100% Ready` 等浮夸词（`lint_repo_hygiene.py` 自动拦截）。

## 5. 赛道专属 Veto-1 必配对照（源自 `FALS-01~35` 血泪教训）

- **流/扩散多粒子推理聚合（TTS / Antithetic / Consensus）**：Gate-A 必配同粒子数独立采样均值 `indep_k` + 单粒子 `Vanilla`（防 Mode Averaging 死谷，`FALS-29`）。
- **视频/VLM/世界模型过程奖励与验证器**：Gate-A 必同时捆绑三项混杂基线——① 固定均匀采样 `Uniform-M Log-Odds`（控帧长）；② 0 参数运动幅值 `pixel_l2 / state_disp`（控卡死 vs 运动）；③ 单末帧 `final_frame` 与首尾双帧 `endpoint`（控快照充分性）（`FALS-30`）。
- **在线稀疏 Flow/VLA RL 与负结果反向排雷（校准 `FALS-31` · G33 / G35）**：在线稀疏 RL 必开 **`.sum()` 联合 `logprob/KL`**、显式 `target_kl` 硬刹车 + 步长退火、回合长度倒数等权 $w_i=1/|\tau_i|$ 与 Full-Batch 梯度累积，子空间对比必守 **Adam 单位坐标 RMS 步长同构（`G33`）**；注：原 `W2-12 P105` 受 `.mean()` KL 污染，故 **`FALS-31`“单卡全参 300M 必物理坍缩”已降为未证实，严禁在论文/立项中引用 `FALS-31` 背书**，且任何负结果升格为 `FALS` 禁令前必须先过同等 `G20` Bug 排雷（严禁删生成 `.py` 源码，`G35`）。
- **动作块时间重参数化 / 弧长时钟**：首轮必配零特权实时标量 `Live-EMA TimeStretch` + 高频重规划 `h=3`（`FALS-25`）。
- **量化 / 激活旋转 / 压缩**：上卡前必先跑 2 分钟**纯 CPU 0-GPU 验尸**，对照零校准在线 Token 去均值 + Hadamard 基线（`FALS-26`）。
- **免训练推理期引导 / 视觉几何 TTA**：引导类立项前必跑 5 分钟 `Best-of-32` 底座零支撑探针（`FALS-02`）；视觉/注意力干预首轮必双验「弱基座 + 3B+ 强基座」×「矮平面物 + 高耸 3D 物」（`FALS-01/07/09`）。
- **评测科学 / 榜单统计校准 / 重加权算法（源自 `BENCH-05` PR #1/#2 外部双盲审计 · G27–G30）**：
  1. **2 分钟 0-GPU 零效应合成负对照（G27）**：新评测协议/参考真值/谱诊断量（$N_{\text{eff}}$、MP 尖峰、斜率比 $\kappa$）上真实数据前，必先在“零目标效应 + 同维 $N/M$ / 同平局截断 / 合理模型失拟”的合成数据上验零分布（若零效应仍判新方法“大胜”即属循环协议作废）；参考集必须从训练池严格留出（留一家族外预测 NLL/Brier）并用共同锚点对齐量尺（Scale Linking）且报告参考集分半噪声底；
  2. **相关量纲与分组桶严守同构（G28）**：严禁将原始响应相关（含公共题难度）、拟合残差相关与成对比较潜效用相关直接互比、相除算衰减倍数或称统一常数；严禁把 `unknown/other` 兜底桶当成同一亲缘家族赋权或计入同族正例；
  3. **聚类重拟合推断与折内重建 OOF（G29）**：严禁拿共享同一批参数的 $M$ 道题或固定首层预测的逐票重抽当 iid 刷 $10^{-100}$ 级假 $p$ 值（须按家族×题簇或模型对聚类重抽并重拟合）；两阶段嵌套 CV 必须在每个外层训练折内独立重建内层 OOF，严禁复用全局预计算 OOF；
  4. **方法身份锁定、代数不变量与禁伪零超参（G10/G30）**：全文各表/图 `"Ours"` 锁定单一算法版本与配置（禁跨表拼 `v2`/`v3`/原始值）；含阻尼/阈值/幂次/轮数的算法禁称“零超参”，迭代法必检 $\|w^{t+1}-w^t\|_\infty$ 收敛判据、多初值敏感性与不动点唯一性反例，并先核查代数保序不变量（如完整矩阵 1PL 正行权不翻转模型总分序）。

## 6. 论文 = 代码门禁（G1–G41）、`P-Accept` 同赛道锚定盲审与独立红队封版（收尾期完整实操见 [`docs/PAPER_WRITING_AND_SEALING_GUIDE.md`](PAPER_WRITING_AND_SEALING_GUIDE.md)）

- **每次上卡前、写稿前、提交台账前必跑**：
  ```bash
  python -X utf8 scripts/audit_preflight.py --strict experiments/<dir>             # ERROR 必须清零；WARN 逐条在日志写明处置
  python -X utf8 scripts/lint_repo_hygiene.py --strict                             # 封版前及 2026-12-16 后强制 --strict
  python -X utf8 scripts/run_p_accept_gate.py search-peers experiments/<dir> --venue ICML --track <main|position>
  ```
- **`G37–G41` 双盲审计新增硬门禁（源自 PR #5 `BENCH-01⊕04` 复盘）**：
  1. **`G37` 双侧有限样本 $(n_{\mathrm{real}}, N_{\mathrm{proxy}})$ 切半孪生正对照**：凡提出或使用统计判决规则/零包络/安全证书的稿件，必调 `tier1_harness.verify_g37_twin_positive_control` 在真实有限双侧预算及原始试次切半孪生代理上按预设上限同时检查条件和全样本区间，且坏代理检出下界达标才放行，严禁单侧 $N_u=\infty$ 未校准零分布；
  2. **`G38` 外部公开数据一手 `.tex` 溯源与主评测器保真**：`data_public/*.json` 每条记录必含 `source_arxiv_id`、`source_table_or_fig`、`extracted_metric_col`、`is_authors_primary_method`、`n_real_provenance`、`n_proxy_rollouts`、`omitted_sibling_cols`，独立红队必拆 `arxiv.org/e-print/<id>` 一手 `.tex` 核对，严禁拿原作者已免责次要列判主系统崩溃；
  3. **`G39` 独立数据单元分母 $M_{\mathrm{ind}}$**：含嵌套切片或共享真值向量的审计，头条分母必为独立真实结果表数 $M_{\mathrm{ind}}$，严禁相加凑分母或称 `"not double counting"`；
  4. **`G40` 封版查重阶段硬锁、`Q5` 语料三元组指纹与 `P-Accept` 同赛道锚定**：`L4+/L5/sealed_vault` 或 `--strict` 下含 `manuscript_*/main.tex` 的课题，`novelty_audit_log.json` 的 `stage` 必须为 `freeze` 或 `pre_deadline`；多基准/元审计预取必传 `batch_novelty_fetch.py --benchmarks "B1,B2,B3"` 执行 `Q5` 数据集三元组共现查重；跑 `run_p_accept_gate.py --track position|main` 必检同赛道锚点占比与 `mean_sim >= 0.20`；
  5. **`G41` 数学短横反粘连、图例零遮挡与全表逐格校验**：`.tex` 禁裸 `\times\text{--}`（须写 `{\times}\text{--}`），`build_figures.py` 必调 `tier1_harness.check_matplotlib_legend_occlusion(fig)` 确保 `0` 数据点被遮挡，表格核验须解析全 `\begin{tabular}` 单元格一次舍入，封版文本哈希统一取 LF blob（`git cat-file blob`）。
- **写稿、同行锚定盲审与封版硬门槛（双核串联：先验真 G1–G30，再验同行站位 G31–G32）**：
  1. 落盘 `<dir>/audit_manifest.json`，所有头条数字附 `json_path` 与 `json_keys` 由脚本从原始 JSON 实算复核，且论文中每个协议常数（`max_steps`、`T`、分位数、seed、模型参数量）必须严格等于运行代码实际执行分支配置（G1/G2）；
  2. 正文 `≤ 8.00` 页、使用目标年份 `icml2027.sty`、必含 `Impact Statement`、零占位符/内部代号/裸 `\label`/本地路径、Position 参考文献 `≥ 30–40` 篇、完成 **120 DPI 逐页 PDF 视觉巡检**（G13/G23/G26）；
  3. **严禁同源自评与孤立绝对打分（FALS-35 + `P-Accept` G31/G32）**：
     - **先过独立法医红队（G17）**：`sealed_vault` 仅接收经 **≥2 路互不共享上下文、未阅读任何 `SUMMARY.md`/自评文档的独立红队 Agent** 逐行核对“论文=代码=JSON”盲审通过（`independent_red_team_passed=true` 并归档报告至 `docs/audits/`）的稿件；
     - **再过 `P-Accept` 同行锚定严格离线盲审（G31/G32，已集成为原生插件 `p-accept`）**：严禁让单个 LLM 孤立给手稿打 1–10 分（跨模型宽严差达 2.31 分且暴露归属诱发讨好/苛扣双向畸变）；通过 `python scripts/run_p_accept_gate.py evaluate experiments/<dir> --venue ICML --year 2027 --lang zh` 将手稿与 $K \ge 10$ 篇 `ICML 2026` 同领域真录用论文零泄漏脱敏混洗（$M \ge 3$ 轮 + 内页遮边视觉 + 独立分维分叉 + `A/B + B/A` 双向换位正反辩论），强制校验防偷工减料 **`Protocol Compliance Receipt`**（严禁私自减 $K$/$M$ 或传 `--allow-nonstandard-protocol`），拒绝“漂亮排版微增量换皮”（反清晰度税，分离 `fatal_flaw_severity` 与 `champion_strength`），并按去审稿噪声校准概率理性定位（顶会优秀稿合理区间 `45%–75%`）。

## 7. 多智能体永动管线 Token 效能硬规范（砍空唤醒 · 禁轮询裂变 · CLI 读表）

- **刀 ①：禁止各执行线设 25–30 分钟排队盲轮询 `schedule`，全面改为“完赛事件单次唤醒”**：
  - 全仓仅保留**公共治理总管**唯一一个 30 分钟全局巡检 `schedule`（发现作业完赛/报错时主动 `send_message` 精准单次唤醒对应战线）；**`NV1~NV5` 及各实验执行线严禁在排队/训练期间各自挂载周期 `schedule` 反复空唤醒刷百 KB 上下文**，且在排队等待期间严禁“没活硬写冗余备选笔记”膨胀历史。
  - 执行线需要等待远端作业完赛时，统一挂起 **0-LLM-Token 阻塞监听器**（完赛瞬间自动退出唤醒 Agent 1 次，中途 0 Token）：
    - 等待 `l40s-1` 队列任务：`python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --l40s-job <job_id>`（`WaitMsBeforeAsync=1000`, `NotificationTimeoutSeconds=14400`）；
    - 等待直连空闲 GPU（如 `4090-C / 4090-D`）任务：`python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --ssh-host <host> --pid <pid> --remote-json <path>`；
    - 等待 Colab Pro+ L4 后台守护任务（含每 3 分钟 0-Token 自动静默拉回备份日志与结果 JSON，彻底替代 15 分钟 LLM `schedule` 巡检）：`python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --colab-wait --pid <pid> --remote-json <r_json> --remote-log <r_log> --local-json <l_json> --local-log <l_log>`（`WaitMsBeforeAsync=1000`, `NotificationTimeoutSeconds=14400`）；
    - 入队 `l40s-1` 前原子分配唯一槽位号（防多窗口手猜撞号如双 `P138`）：`python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --alloc-l40s-slot <slug>`（设 `WaitMsBeforeAsync=10000` 秒回唯一 `slot=P<N>` 与 `job_id=p<N>_<slug>`）；
    - 单次秒查 `l40s-1` 队列（45s 跨对话共享缓存，免并发 SSH）：`python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --l40s-status`（设 `WaitMsBeforeAsync=10000` 同步秒回）。
- **刀 ②：强制 `WaitMsBeforeAsync=10000`、远端 `nohup` 脱钩与“等卡期 0-GPU 备胎重叠”，消灭 `manage_task` 轮询裂变与等卡断流**：
  - 凡预期 `≤ 10s` 的本地脚本、跳板状态查询、文件传输与 `ledger_cli.py` 调用，**一律设 `WaitMsBeforeAsync: 10000`** 一次同步拿回输出，杜绝因 3–5s 超时转后台导致 1 次命令裂变为 3 轮完整上下文推理；
  - 凡 `> 10s` 的远端 GPU 训练/评测，**必须在远端使用 `nohup <cmd> > <log> 2>&1 & echo PID=$!`** 在 1 秒内脱钩返回 PID（再交由 `wait_job_done.py` 零 Token 守候），严禁本地前台 SSH 长时间占线，且在后台任务未完成通知前**严禁手动轮询 `manage_task(Action="status")`**；
  - **CPU/GPU 流水线重叠**：挂载 `wait_job_done.py` 等待预期 `> 25 min` 的长实验前，若当前战线手上尚无已过查重的 `Next-Up` 备选 Idea，须利用 0-GPU 同步备妥 1 个备选课题的三源查重与 3 臂 Stage-0a 探针草稿，确保当前实验一旦完赛或止损即可 **0 空窗秒接下一棒**。
- **刀 ③：四表读写与已淘汰墓碑避坑一律走 `scripts/ledger_cli.py`，严禁 `read_file` 读取 120KB 四份大台账**：
  - **立项前强制查全仓实时淘汰墓碑（消除 73KB 旧表断链）**：运行 `python -X utf8 scripts/ledger_cli.py lessons [--tag <赛道>] [--query <关键词>]`（`<0.2s` 输出最新 `NV*` 及历史 `L0` 实测死因与击败前人的钢人基线；每次 `stop` 自动实时同步 [`docs/ELIMINATED_IDEAS_DIGEST.md`](ELIMINATED_IDEAS_DIGEST.md)）；
  - **全自动永动闭环与双通道不阻塞送审（严禁“只调研停下等人工点选”或“送审后原地死等”）**：仅获委托开展自动探索的对话开窗必调 `python C:\Users\33539\Desktop\auto\offline-queue\wait_job_done.py --enroll-lane <NVx> --cid <cid> --track "..."` 接入 30m 防停滞巡检，筛题后**严禁停下等人工挑题**，必自动推进 `register → 排队/上空卡 Stage-0a/0b → 净胜 ≥+5.0 pp 双通道送审（调 wait_job_done.py --enqueue-review <ID> --evidence-version <hash> --role auditor --cid <my_cid> --dir experiments/<dir> 持久化登记 + 动态读 offline-queue/early_auditor_id.txt 最新 UUID 发 send_message 交独立冷水初审官盲审；未获初审 PASS 严禁升 Tier-2，但等审期间严禁停工空等，须并行补强验证或切入下一备选课题；初审过关后跑 Tier-2，再以 --role controller 把实际结果送主攻总控（读 lead_controller_id.txt），总控 PASS 前写 checks.json）→ 证伪自动 stop 切下一备选`；
  - 查询现役/单题台账：`python scripts/ledger_cli.py status --active` 或 `python scripts/ledger_cli.py status --id <ID>`（`< 700 B` 单屏摘要）；
  - 新立项入账 / 更新进展 / 止损结案：直接运行 `python scripts/ledger_cli.py register|update|stop ...`（内置 `.ledger.lock` 原子锁 + 无 BOM UTF-8 四表同步 + 自动跑 `lint_repo_hygiene.py`），**禁止任何执行对话用 `read_file` / `edit_file` 反复加载 `master_idea_ledger.json`、`MASTER_IDEA_LEDGER.md`、`IDEA_TAXONOMY_AND_AUDIT_INDEX.md`、`dashboard/idea_tags.json`**；
  - **共享工作树 Git 安全硬禁令**：多代理并发工作树内**严禁执行 `git add -A`、`git stash`、`git reset --hard`、`git checkout -- .`**，仅允许对本人负责的具体文件显式 `git add -- <files>`。
- **刀 ④：严禁对 `> 5 KB` 已存在文件用 `write_file(Overwrite=true)` 修 Bug + 强制复用公共统计底座 `tier1_harness.py`（砍昂贵 Output Token）**：
  - 凡修改已存在的 `> 5 KB` 实验脚本、分析代码或文档（修 Bug、改超参、补对照基线），**必须使用局部 `edit_file`**，**严禁调用 `write_file(Overwrite=true)` 将 30–50 KB 整份文件重新默写一遍**（节省 ~98% Output Token 且不污染历史上下文）；
  - 新建 Tier-1 / Tier-2 实验脚本时，直接引用公共统计评测底座 `experiments/common/tier1_harness.py`（远端单目录运行可同传该单文件 `import tier1_harness`）执行严格 FP32 锁、无重用 CRN 初始态生成（G6）、Exact McNemar 检验、按簇 Bootstrap 95% CI（G6/G29）、Holm-Bonferroni 校正（G11）、`G33` 单位坐标 RMS 正交基、`G27` 零效应校准、无 BOM 原子 JSON 落盘、`audit_manifest.json` 与置顶《冷水四问披露表》生成，禁止每轮重复手敲 30KB 统计样板代码；
  - 检查 `> 15 KB` 的 `results/*.json` 时，优先调 `python experiments/common/tier1_harness.py --summarize <path>` 提取聚合指标，禁止 `read_file` 整读数百局原始 episode 数组。
- **刀 ⑤：三源无损并发文献预拉取 `batch_novelty_fetch.py`（严禁缩减检索范围、严禁少读文件、严禁降级子代理模型）**：
  - **零质量妥协红线**：查重与调研**严禁减少查询条数、严禁削减对相关论文/代码文件的深度阅读、严禁将查重/审计子代理降级为小模型（保持默认 `Model="inherit"`）**；
  - **纯去机械冗余省 Token 流程**：在启动查重时，先把拟检索的全部关键词一次性传给 `python scripts/batch_novelty_fetch.py --out-dir experiments/<dir> --title "..." --abstract "..." --venues ICML,RSS,IROS,CoRL,ICRA --query "..." --query "..."`（不设条数上限），由本地 Python 并发直连 **官方 arXiv API + OpenAlex API + 本地 `P-Accept` 5.7 万篇真录用库**，自动跨查询无损去重并以 0 Output Token 同时直写完整版 `<dir>/novelty_prefetched_candidates.json` 与 100% 全覆盖紧凑索引 `<dir>/novelty_prefetched_digest.md`（体积直降 ~85%，消灭子代理重复硬啃 150KB 缩进 JSON 与手工默写 20–30KB `write_batch_*.py` 的开销）；随后双路独立 `research` 子代理优先扫全量 `novelty_prefetched_digest.md` 定位高疑近邻，再不受限地对可疑近邻查读 `novelty_prefetched_candidates.json` 完整摘要、全文 PDF、OpenReview 与代码仓，并用 `--verify-ids "id1,id2,..."` 或 `--build-audit-log -`（从 stdin 喂极简判定 JSON 自动回填 G36 官方精确标题并跑 `audit_preflight` 校验）零手抄落盘 `<dir>/novelty_audit_log.json`。
- **刀 ⑥：零隐性唤醒广播、禁空回执、多单积压逐单流式回传（防队头阻塞） & 同回合多工具并行**：
  - 规则升级、新工具上线或算力池变更一律静默写入 `AGENTS.md`（各对话下次自然醒来自动零成本注入），非紧急停卡/抢修**严禁群发纯知会型 `send_message` 唤醒休眠窗口空跑一轮百 KB 推理**；收到单向治理通知时直接按规程执行，**严禁回传“收到”类空回执消息**；
  - **防攒批队头阻塞（Streaming Per-Item Reply）**：独立初审官、主攻总控或治理总管遇到多单待审/待办积压（或多路并发子代理陆续返回）时，**严禁把已完成的单据扣在手里等全部 $N$ 单跑完再统一批量回复**——**每处理/复核完 1 单，必须在当回合立即调用 `send_message` 回传该单结果并运行 `wait_job_done.py --resolve-review <ID> --role <role> --evidence-version <hash> --verdict <verdict>` 销账**，第一时间解除对应上游对话的等待阻塞；
  - 同一阶段无前后依赖的多文件读取或短命令检查必须合并在同一回合内并行调用。
