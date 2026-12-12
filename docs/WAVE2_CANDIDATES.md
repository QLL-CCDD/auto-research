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

## 历史备选（已主动弃用）
- ~~`W2-02 (VIEW-SHOCK)`~~：视觉前缀/反事实雷区且与既有线重叠，已弃用。
- ~~`W2-05 (FLOW-CASCADE)`~~：静态 LIBERO 易被单模型长块 `LazyReplan` 击穿，采纳 SAC 选项 B 弃用。
