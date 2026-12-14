> **[⛔ SAC 审计状态声明 · v4.2 历史淘汰归档]**：本文件为早期 `Wave 2` 历史候选归档（所涉 VLA 大基模微调路线已淘汰禁新立项）。现役立项避坑必查 `python -X utf8 scripts/ledger_cli.py lessons` 与实时同步的 [`docs/ELIMINATED_IDEAS_DIGEST.md`](ELIMINATED_IDEAS_DIGEST.md)。

# Wave 2 前沿调研与预注册候选蓝图（2026-12-12）

> ### ⛔ `W2-01 (ASYM-CAM-KV, P86)` 实证证伪止损归档（2026-12-12）
> - `Part 1` 严格 FP32 数值等价通过（`max_abs_diff = 2.38e-7`），`NFE=2` 真实 CUDA 墙钟 `K=8` 达 `1.656×`（vs `DenseTrim`）/ `2.403×`（vs `Full`）；
> - 但 `Part 2` LIBERO 全 4 套件闭环（`n=24` 对 CRN）实测：`Vanilla-DenseTrim 91.7% (22/24)` → `BlockCausal-K1 83.3% (20/24, -8.3 pp, p=0.625)` → **`SlowBase-FastWrist (K=8) 12.5% (3/24, -79.2 pp, n10=19, n01=0, exact McNemar p=4e-6)`**！
> - **核心机理**：无显式本体输入（`discrete_state_input=False`）的 3.3B `Pi0.5` 将第三视角 `agentview` 当作实时视觉本体定位闭环反馈，跨 40 物理步冻结第三视角直接触发延迟发散。已主动提前熔断释放 `l40s-1` 交棒 `P87`，详见 `experiments/w201_asym_cam_kv/results/summary_p86_falsified.md`。

> 严格执行 `docs/CONTRARIAN_2026_THREE_CHAINS.md` v2.0 六道过滤铁律（Veto 1–6），全面避开 2026 已拥挤红海（QuantVLA/Ω-QVLA、PACE/AutoHorizon/AAC、VLA-Cache/TRIAGE/SpecPrune、IGAR/COAST/VLS、ActionCache、PTS）及团队已做/在研线（`VLA-06`/`VLA-02`/`VAL-01`/`BENCH-01`/`RUA-02`、`FRONTIER-01/02/03`）。

---

## 候选 W2-01（主推首跑，`ASYM-CAM-KV`）：双视角 VLA 的物理时间尺度不对称相变与零重训稠密块 KV 解耦（`Slow-Base, Fast-Wrist`）

1. **核心反直觉命题**：
   - 社区以为（`VLA-Cache`、`TRIAGE`、`SpecPrune-VLA`）VLA 视觉冗余来自相邻帧局部像素静态，必须每步重跑全部相机编码器再做不规则稀疏 Token 缓存；`AsyncVLA`、`DuoCore-FS`、`AR-VLA` 则需重训整套快慢双系统架构。
   - **但实际上**：在冻结预训练多视角 VLA（3.3B `Pi0.5` + `SmolVLA`）中，第三视角 `base`（慢变全局定位锚点）与腕部视角 `wrist`（快变局部接触伺服）存在跨数量级的控制带宽不对称。利用原生 RoPE 位置保真（`base: 0..255`, `wrist: 256..511`, `lang: 512..512+L-1`），将 `base + lang` 冻结为低频稠密前缀块 `DynamicCache`（每 $K \in \{4, 8\}$ 次 replan 或相位跃迁时刷新 1 次），中间步骤跳过 `base` SigLIP，仅对 256 个 `wrist` token 做 **100% 连续稠密增量 Prefill**（零重训、零稀疏核开销）。
2. **公平强基线与反因果防线（Veto 1）**：
   - `Vanilla-Full`：原始 3 路相机 + 200-len lang（968 tokens）；
   - `Vanilla-DenseTrim`：**公平强基线**（剔除掩码为 `False` 的空右腕 256 token 与 lang 尾部废 PAD，数学严格等价，仅 ~532 tokens，所有净加速比均严格以此为基准，绝不虚标！）；
   - `Uniform-Skip-K`：双相机同频每 $K$ 次 replan 复用全前缀 KV；
   - `Reverse-Asym-K`（**反向因果铁证**）：`Fast-Base + Slow-Wrist`（冻结 `wrist`、每步刷新 `base`，同等算力下预期断崖崩塌，证伪“随便跳帧都行”）；
   - `SlowBase-FastWrist-K`（**Ours**）：`base + lang` 每 $K$ 次 replan 刷新，中间步仅增量刷新 `wrist`（含原始 RoPE `position_ids` 保真）。
3. **预注册唯一闭环 GO / STOP 门槛（Veto 2–6，35–45 分钟首轮 Pilot，严格 FP32 + `torch.cuda.Event` 实测墙钟 + 配对 CRN）**：
   - **Part 1（0.1 ms 级算力解剖）**：在 `L40S 48GB` 上精确测量 `Pi0.5 (3.3B)` 各组件实测墙钟（`SigLIP-base`、`SigLIP-wrist`、`PaliGemma-Prefill`、`10-step Action Expert`、`Sparse-vs-Dense` 真实开销）；
   - **Part 2（LIBERO 4 套件闭环配对 CRN，`n = 40` 局起跑）**：
     - **GO 门槛**：相对公平强基线 `Vanilla-DenseTrim`，`SlowBase-FastWrist` 达成 **端到端单步推理真实 CUDA 墙钟加速 ≥ 1.40×**（相对原始 `Vanilla-Full` ≥ 1.70×）、闭环成功率损失 **≤ 2.0 pp**，且同等跳过率下显著优于 `Reverse-Asym` 与 `Uniform-Skip` **≥ +15 pp**（exact McNemar `p < 0.05`）；
     - **硬止损**：若半因果块缓存零重训掉点 > 5 pp，或因 Action Expert 占主导（Amdahl 定律）导致相对 `Vanilla-DenseTrim` 真实墙钟加速 < 1.35×，立即止损！

---

## 候选 W2-06（⛔ `P94` 实证证伪止损归档，`SEC: Spatial-Event Clocking`）

> ### ⛔ `W2-06 (SEC, P94)` Gate A2 实证证伪止损归档（2026-12-13，SAC 盲核 `0.00` 偏差入账 **`FALS-25`**）
> - 3.3B `pi05_libero_base` 严格 FP32、跨 `LIBERO` 4 套件 `n=12` 配对 CRN（`1174.2 s` 自动早停交棒 `P95`，SHA-256 `cab288c9fb8c58d6...`）：
>   - **Gate A1（Veto 2 现象门）通过**：`nominal__vanilla 91.7% (11/12)` → `iso_prox_cap__vanilla 50.0% (6/12, -41.7 pp)`，半空早闭率 `10.5% → 32.4%`；
>   - **Gate A2（Veto 1 不可替代门）击穿止损**：`veto1_highfreq_h3` 达 **`83.3% (10/12)`**（`0.0%` 早闭），3 行标量 `veto1_online_timestretch` 达 **`66.7% (8/12)`**，与 `ours_sec` **`66.7% (8/12)`** `12/12` 逐局完全持平（`0 胜 0 负, p=1.0`，反负 `HighFreq-h3` `−16.7 pp`）。
> - 详见 `experiments/w206_sec_clock/results/summary_p94_falsified.md` 与 `p94_w206_sec_pilot.json`（`33,937 B`, 无 BOM UTF-8）。

1. **核心反直觉命题（直击 `Physical-Intelligence/openpi` Issue `#766` & `#912`）**：
   - 社区以为预训练 Action-Chunking VLA（如 3.3B `Pi0.5`、`SmolVLA`）在协作低刚度柔顺控制（`kp = 0.20×`）或工业 ISO/TS 15066 近场安全降速（高空 `1.0×` → 近桌面 `0.30×`）下掉点只需调大增益或等下一次重规划；
   - **但实际上**：动作块把**连续位姿动力学**（受未知硬件限速/阻抗滞后影响）和**离散夹爪事件**（按墙钟索引瞬间触发）强耦合在同一壁钟轴 $k=0,\dots,h-1$ 上，一旦遭遇未知非均匀时间膨胀 $\dot{\tau}(t)$，夹爪会在机械臂尚未抵达抓取位姿时**半空早闭**（或在放置途中半空早松），引发不可逆的混杂相位撕裂；在线标量增益（`Online-ScalarGain-RLS`）撞硬件 `[-1,1]` 饱和墙失效，开环时间慢放（`Online-TimeStretch`）因高空测得 $\hat{\alpha}=1.0$ 而在近桌面非均匀限速区滞后。
2. **极简零特权解法（`Ours-SEC`）**：
   - 仅读机器人自身本体 `robot0_eef_pos` 与训练机器人静态标称步长增益 `S_NOM_VEC`，将动作块映射为名义 3D 路点折线 $P_{\text{plan}}(0\dots h)$，按实际末端位移正交投影单调推进空间进度游标 $u(t) \in [0, h]$，同步锁定连续位姿与离散夹爪事件；内置零弧长驻留帧防死锁守卫与接触停滞重锚定守卫，在标称 `1.0×` 下严格退化为原版 `Vanilla-TimeClock`（0 退化）。
3. **预注册脚本与 5 分钟 Gate A 双熔断（已过 SAC 红线 1–5 速审与 0-GPU 6 项物理单元测试）**：
   - 正式脚本：`experiments/w206_sec_clock/run_w206_sec_pilot.py`、`experiments/w206_sec_clock/run_l40s_w206.sh`（严格 FP32、3.3B `pi05_libero_base` `chunk_size=50`、宽裕公平 `max_steps=450/700`）；
   - **Gate A1（Veto 2）**：`nominal/vanilla - iso_prox_cap/vanilla < 20.0 pp` 立即止损；
   - **Gate A2（Veto 1）**：`ours_sec - max(veto1_highfreq_h3, veto1_online_timestretch) < 7.0 pp` 或 `ours_sec - vanilla < 10.0 pp` 立即止损。
   - **状态**：已获 SAC `97fcb750` **0-Defect 逐行审码绿灯**与总控 `55bbb9d7` 核准，正式入队 `l40s-1` `/workspace/auto_queue` **`P94`（`--priority 94`）** 紧随 `P92 → P93` 自动接棒。

---

## 候选 W2-08（⛔ `P102` 实证证伪止损归档，`TIME-ARROW: Even-Odd Time-Reversal Decomposition of Zero-Shot VLM Robot Rewards`）

> ### ⛔ `W2-08 (TIME-ARROW, P102)` Gate A2 实证证伪止损归档（2026-12-13，SAC 逐字节盲核判定 **`L0_STOPPED`**）
> - `l40s-1` 严格 FP32、0% `RoboDojo`、`Qwen/Qwen3-VL-8B-Instruct`（`1311.03 s ≈ 21.9 min` 自动触发 `EARLY_STOP_GATE_A2_VETO5`，原始 JSON SHA-256 `743e619c00a85aa7...`，`204,238 B`，无 BOM UTF-8）：
>   - **现象端成立**：自然长度 72 eps（53 成功均值 `11.64` 帧 vs 19 失败均值 `20.89` 帧）上，官方 `TOPReward` 非平凡倒放 VOC=`+0.7875`、成败 `AUROC = 0.2790`、`BoN4_SR = 66.67%`；
>   - **方法端被 1× / 0.5× / 0-VLM 平凡基线击穿**：去长度混杂 + `LogOdds` 的 `1×` 基线 `veto1_uniform_m_logodds` 即达 **`AUROC = 0.8888`**，显著击败 `2×` `ours_timearrow_unif_logodds`（`0.7666`, `-0.1221`, `p = 0.016`）；闭环 `BoN4_SR`（`n=18`, `n_mixed=8`）上，`ours_timearrow_unif_logodds` (`72.22%`) 与 `ours_timearrow_logodds` (`83.33%`) 均不敌 `0-VLM veto1_pixel_l2` (**`88.89%`**) 与 `0.5× veto1_endpoint_odd_logodds` (**`88.89%`**)。
> - 已按 SAC 指令创建 [`experiments/w208_time_arrow/STOP_NOTE.md`](../experiments/w208_time_arrow/STOP_NOTE.md) 与 [`results/summary_p102_falsified.md`](../experiments/w208_time_arrow/results/summary_p102_falsified.md) 规范封存，严禁扩表或重启。

1. **核心数学与反直觉切口（靶向 2026 旗舰零样本奖励模型 `TOPReward`, `arXiv:2602.19313v2`）**：
   - 经逐行审计官方源码 `TOPReward/topreward/clients/qwen.py` 证实：官方对增长前缀 `frames[:length]` 仅取单 token `log P("True")`（无 `LogOdds`、无恒长重采样、逐局 min-max 归一化）。
   - 提出任意前缀对数似然的精确奇偶时间反演正交分解：$R(v_{1:t},\ell) = R_{\text{even}} + R_{\text{odd}}$，其中 $R_{\text{even}} = \frac{1}{2}[R(v_{1:t}) + R(v_{t:1})]$ 吸收前缀长度先验与无向机械臂运动代理，$R_{\text{odd}} = \frac{1}{2}[R(v_{1:t}) - R(v_{t:1})]$ 提取精确时间箭头因果进度。
   - **严格区分代数恒等与非平凡检验（落实 SAC 红线 1）**：$t=T$ 终点反对称与静止恒零仅列为 `algebraic_invariants_audit` 绝不计入实验胜利；核心裁决完全落于**中间前缀 $1\le t<T$ 倒放撤销 VOC**（$\text{rev}(u_{1:t}) = v_{T-t+1:T} \neq v_{1:t}$）、**真实 `LIBERO` 4 套件 On-Policy 成功/失败未归一化 AUROC** 与 **Part 2 真实 3D 闭环 Best-of-4 选轨成功率（`>= +7.0 pp`, exact McNemar `p < 0.05`）**。
2. **全套 13 路钢人对照矩阵与 10 分钟 Gate A 双熔断（落实 SAC 红线 2–4）**：
   - 覆盖全部 $\le 1\times$ 算力强对手：`TOPReward-Official`（逐字对齐 `add_chat_template=False`）、`Pixel-L2`、`LogOdds (1×)`、`UniformM (1×)`、`UniformM-LogOdds (1×)`、`FinalFrameOnly`、`EndpointPair`、`EndpointOdd (2帧奇分解, 0.5×)`、`FrozenSubtracted` 及 `Ours-TimeArrow (Raw/LogOdds/Unif-LogOdds)`。
   - 正式脚本：`experiments/w208_time_arrow/run_w208_timearrow_pilot.py`、`experiments/w208_time_arrow/run_l40s_w208.sh`（严格 FP32、零特权、已过本地 0-GPU 单元测试）。
   - **当前状态**：已获 **SAC `97fcb750` 热修 `0-Defect PASS` 绿灯**（`run_w208_timearrow_pilot.py` SHA-256 `cc529417a687a6b9...`, `run_l40s_w208.sh` SHA-256 `9ed1da46c2a8592c...`, `U1–U6` 全绿；`Qwen/Qwen3-VL-8B-Instruct` 已完整缓存且 28 帧严格 FP32 冒烟仅 `32.79 GiB`），经总控 `55bbb9d7` 批准重排入队 **`P102`（`p102_w208_timearrow_v2`, `--priority 102`）** 紧随 `P99/P100/P101` 自动运行。

---

## 历史备选（已主动弃用）
- ~~`W2-02 (VIEW-SHOCK)`~~：视觉前缀/反事实雷区且与既有线重叠，已弃用。
- ~~`W2-05 (FLOW-CASCADE)`~~：静态 LIBERO 易被单模型长块 `LazyReplan` 击穿，采纳 SAC 选项 B 弃用。
