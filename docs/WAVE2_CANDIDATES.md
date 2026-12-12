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

## 候选 W2-02（次推备选，`VIEW-SHOCK`）：第三视角场景快捷键主导 VLA 反事实失明

- **切口**：针对 `P81` 实测 3.3B `Pi0.5` 在官方 `LIBERO-CF` 仅 `30–50%`（`B.Succ 30–32%`）的硬痛点，严禁做简单 CFG 或像素滤镜；在 `W2-01` 完成后若需第二赛道，可先做零重训视角因果剖析（检验 `B.Succ` 偏置究竟由第三视角还是腕部主导，严格区分于 `IGAR 2603.11033`）。
