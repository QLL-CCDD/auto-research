<!-- SEAL_BANNER_START -->
> **🔒 2026-12-12 SAC 终审治理封版公告（唯一事实源：`docs/ideas/master_idea_ledger.json`）**
> 全仓严格限定 **3 篇 SAC 终审绿灯封版论文**（列入只读冻结保护区，严禁修改，禁止任何未过 SAC 终审的项目使用夸大措辞）：
> 1. **绿灯 #1 · `VLA-06`** (*One Step Is Better Than Ten (Tweedie Flow-VLA)*, ICML 2027 Main Track)：`commit 5dcf711` · `ideas/idea06_flow_tts/manuscript_icml2027/main.pdf` · SHA256 `99cd4c76c0d843594beec4a6f649c0726b797a72945685d592580a07347a6b46` — K2_zero 86.94% (626/720, +6.39 pp vs K10 80.56%, p=1.64e-5, 80-task CI [+2.78, +10.14] pp); 官方 icml2026.sty 7.0 页正文 PDF 封版。
> 2. **绿灯 #2 · `BENCH-01`** (*Modern Robot Manipulation Benchmarks Measure Everything Except Policy Selection*, ICML 2027 Position Track (0-GPU))：`commit 7a67d0a` · `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf` · SHA256 `5a2060478e622591645b6a1aee4f8e404986cb3a5ec0991a7c2af15e84ebe4c1` — 8 套官方 arXiv 源码法医审计 (2024-2026); 0-GPU Position Track 论文封版（DAFC 探针方法线与不显著 n=10 OLS w_Prec 已正式止损移除）。
> 3. **绿灯 #3 · `VLA-02`** (*Breaking the Wall-Clock Reactivity Cliff (Ada-RTC / Flow-Stitch)*, ICML 2027 Main Track)：`commit 77d7f31` · `ideas/idea02_adartc/manuscript_icml2027_official/main.pdf` · SHA256 `9c8066e78a5b22f05d7336695cf693001877c77a4fb722ea961d49946b2464be` — L40S FP32 全 4/4 套件等权 n=240 (2,010 局, starv=0): 真 20Hz 72.1% vs Fair Online-d PI-RTC 30.8% (+41.3 pp, p=1.08e-22) & vs Vanilla 62.1% (+10.0 pp, p=3.16e-3); 10Hz 79.2% vs PI-RTC 60.4% (+18.8 pp) & vs Vanilla 72.1% (+7.1 pp)。
> - **⚠️ L3 待返工整改（冻结 GPU）**：`VLA-03`（已摘除虚假 Ready 标签：非 `IEEEtran` 模板、`Two-Tier vs Vanilla +3.75 pp (p=0.3915 n.s.)`、`π0.5 Flow-Only AUROC=0.2214` 反向、`Early-Stop` 闭环误杀 `12.39%`）。
> - **⛔ L0 诚实止损 / 无效实验冻结（21/35 全员沉底标红）**：`FRONTIER-01 (P74)`、`FRONTIER-02 (P80)`、`FRONTIER-03 (P81)` 三条前沿线已全部干净证伪清零；连同 `RUA-01/02`、`WILD-01~09` 全员、`VAL-02`、`BENCH-02`、`VLA-01/04/05`、`REF-02/06` 共 21 项；`VAL-01` 触发熔断暂停（当前 `L4=0`）。
<!-- SEAL_BANNER_END -->

# Auto-Research 全对话统一 Idea 总台账与 SAC 法医终审索引（35 项全收口）

> **更新时间**：`2026-12-12 05:47 CST`  
> **总控对话**：`55bbb9d7-f12d-4458-a209-58e7e912deb6` ｜ **SAC 法医审计**：`97fcb750-705f-4d74-b723-2451f36a5157`  
> **投稿死线**：**ICML 2027 (Abstract 2027-01-14 / Full Paper 2027-01-22, 8 pages strict)**  
> **唯一机读事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（直接驱动桌面看板 `http://127.0.0.1:8768`）  
> **推进门禁规范**：[`docs/PLAYBOOK.md §11`](PLAYBOOK.md)（SAC 五道硬门禁） ｜ **筛选硬槛**：[`docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md`](IDEA_TAXONOMY_AND_AUDIT_INDEX.md)（Veto 1–4） ｜ **证伪复盘库**：[`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md)

---

## 一、只读封版保护区（3 篇 SAC 终审绿灯 PDF 校验表）

| 编号 | 论文标题 | 目标轨道 | 锁版 Commit | 只读 PDF 路径 | SHA-256 校验和 |
|---|---|---|---|---|---|
| **`VLA-06`** | One Step Is Better Than Ten (Tweedie Flow-VLA) | ICML 2027 Main Track | `5dcf711` | `ideas/idea06_flow_tts/manuscript_icml2027/main.pdf` | `99cd4c76c0d843594beec4a6f649c0726b797a72945685d592580a07347a6b46` |
| **`BENCH-01`** | Modern Robot Manipulation Benchmarks Measure Everything Except Policy Selection | ICML 2027 Position Track (0-GPU) | `7a67d0a` | `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf` | `5a2060478e622591645b6a1aee4f8e404986cb3a5ec0991a7c2af15e84ebe4c1` |
| **`VLA-02`** | Breaking the Wall-Clock Reactivity Cliff (Ada-RTC / Flow-Stitch) | ICML 2027 Main Track | `77d7f31` | `ideas/idea02_adartc/manuscript_icml2027_official/main.pdf` | `9c8066e78a5b22f05d7336695cf693001877c77a4fb722ea961d49946b2464be` |

---

## 二、全对话全景与算力政策

- **唯一授权算力**：`l40s-1`（NVIDIA L40S 48GB，独占队列 `/workspace/auto_queue/gpu_queue_runner.py` + `nvidia-smi` 防抢卡门禁）与 Google Colab Pro+（NVIDIA L4 22.5GB）；**严禁占用任何 4090 / 5090**。
- **严格数值一致性**：全线 `torch.float32`，禁止擅自降精度或更换计算库。

| 对话 ID | 职责与产出池 | 当前状态 |
|---|---|---|
| `55bbb9d7` | 总控协调 + 核心 VLA 实证线 (VLA-01..06) | 活跃总控（3 篇 ICML 2027 封版交付，三条前沿线已全部排雷收口） |
| `97fcb750` | ICML 2027 SAC 法医级只读审计员 | SAC 法医终审完成（3 篇绿灯封版 / 拦截 VLA-03 / 推进五道硬门禁） |
| `490aa131` | 桌面看板(8768) + VAL-01/02 & WILD-01..09 | 仓库公共治理 + 桌面看板(8768) + 30min 持续巡检清理（VAL-01 熔断 / WILD 全冻结） |
| `69d30667` | 代码代理 RUA 实证线 (RUA-01..03) | RUA-01/02 诚实证伪止损，RUA-03 冻结储备 |
| `30a49362` | Benchmark 搭便车审计 (BENCH-01/02) | BENCH-01 Position 绿灯封版 (7a67d0a) / DAFC 方法线与 BENCH-02 已止损 |
| `ce9e3987` | 2026 全A会反直觉前沿调研 (FRONTIER-01..03) | FRONTIER-01/02/03 三条前沿线均已诚实证伪止损（零续训浪费） |
| `2b5cd446` | 7大方向分类打标 & 收口初检 | 已完成归档 |
| `f0685bf4` | 初始调研与参考问题池 (REF-01..10) | 源头池已并入主仓 |

---

## 三、全量 35 条具身 Idea 统一台账（按证据等级 L5 → L0 排序，已止损/无效项强制置底）

| 等级 | ID | 选题名称 | 来源 / 池 | 主大类 | SAC 裁决 | 核实状态与关键指标 | SAC 审计要点与处置 | 算力/预算 |
|---|---|---|---|---|---|---|---|---|
| `L5` | **`BENCH-01`** | 具身基准评测排序反转与源码审计 (ICML Position Track) | `30a49362` / Benchmark审计 | 🛡️安全与评测 | **L5 · SAC 终审绿灯封版 (#2 · Position Track)** | 🔒 Position Track SAC 终审绿灯封版（commit 7a67d0a · 只读保护区）；DAFC 探针方法线已止损 — 8 套官方 arXiv 源码法医审计 (2024-2026): LIBERO-Pro2.0 11/19 严格易主 + 2/19 并列 (τ=0.000), RoboInF TR 虚高 +35.5 pp (61.8× 倒挂), 分层 Wald 8/9 与 10/12 不可区分; 官方 icml2026.sty 7.1 页 PDF 封版 (commit 7a67d0a, SHA256 5a2060478e62...) | 已清除旧版不显著 n=10 OLS w_Prec=-0.779 宣传并剥离已证伪的 DAFC 探针线；Position 稿 0 P0/0 P1 通过 SAC 终审，目录列为只读冻结保护区 **→ 处置**：保持只读冻结，严禁误改，仅待 OpenReview 提交 | 已结清 ¥7 (2.47 L40S卡时, 增量¥0) |
| `L5` | **`VLA-02`** | Ada-RTC / Flow-Stitch (1-VJP异步流分块) | `55bbb9d7` / VLA核心 | ⚡性能与系统 | **L5 · SAC 终审绿灯封版 (#3)** | 🔒 SAC 终审绿灯封版（commit 77d7f31 · 只读保护区） — L40S FP32 全 4/4 套件等权 n=240 (2,010 局, starv=0): 真 20Hz 72.1% vs Fair Online-d PI-RTC 30.8% (+41.3 pp, p=1.08e-22) & vs Vanilla 62.1% (+10.0 pp, p=3.16e-3); 10Hz 79.2% vs PI-RTC 60.4% (+18.8 pp) & vs Vanilla 72.1% (+7.1 pp); 官方 icml2026.sty 7.5 页正文 PDF 封版 (commit 77d7f31, SHA256 9c8066e78a5b...) | 已彻底废弃旧版 Static-d / n=280 口径与旧 M-路由声明，全面替换为公平 Online-d PI-RTC 等权 n=240 实测，0 P0/0 P1 通过 SAC 终审，目录列为只读冻结保护区 **→ 处置**：保持只读冻结，严禁误改，仅待 OpenReview 提交 | 已耗¥5 + 验真~¥15(L40S/Colab) |
| `L5` | **`VLA-06`** | One Step Is Better Than Ten (Tweedie Flow-VLA) | `55bbb9d7` / VLA核心 | 🌀噪声与流场 | **L5 · SAC 终审绿灯封版 (#1)** | 🔒 SAC 终审绿灯封版（commit 5dcf711 · 只读保护区） — K2_zero 86.94% (626/720, +6.39 pp vs K10 80.56%, p=1.64e-5, 80-task CI [+2.78, +10.14] pp); 官方 icml2026.sty 7.0 页正文 PDF 封版 (commit 5dcf711, SHA256 99cd4c76c0d8...) | 全部 4 P0 + 5 P1 + 3 P2 已清零并通过 SAC 终审，目录列为只读冻结保护区 **→ 处置**：保持只读冻结，严禁误改，仅待 OpenReview 提交 | 已耗¥60.3 + 补测~¥2(L40S) |
| `L3` | **`VLA-03`** | TV-SCP / Conformal-Recovery (0ms共形预警自救) | `55bbb9d7` / VLA核心 | 🛡️安全与评测 | **⚠️ L3 待返工整改（冻结 GPU）** | ⚠️ L3 待返工整改（SAC 预审抓出 4 项硬伤，已摘除虚假 Ready 标签，本轮冻结 GPU） — SAC 法医实查 4 项硬伤: (1) 非官方 IEEEtran 模板（误用 article+geometry + 单栏附录）; (2) 闭环 Two-Tier 74.38% vs Vanilla 70.62% 仅 +3.75 pp (p=0.3915 n.s.) 且 π0.5 90.0% < Vanilla 92.5%; (3) π0.5 纯流通道 Flow-Only AUROC=0.2214 严重反向、正表隐去 VLM-OOD Only=0.9987; (4) Early-Stop (α=5%) 闭环误杀 14/113 = 12.39% 违背定理 1 | 已摘除旧版虚假 Ready 标签：模板不合规 + 闭环未显著胜过 Vanilla + π0.5 纯流信号反向 + 闭环误杀率超 5% 定理界 **→ 处置**：本轮 0 GPU 投入；ICML 截稿后再切换真 IEEEtran 官方模板，重构为受控物理外力扰动 + Wrapper 定位并补齐诚实消融后重审 | 已结清(¥0增量) |
| `L2` | **`RUA-03`** | ContractRUA (AST物理契约后向切片微创修补) | `69d30667` / 代码代理RUA | 🤖代码代理RUA | **🟡 L2 冻结储备（待修清基线键名 Bug）** | P57 908s完赛(Shift 68.06% vs 0.0%)；暂留后浪 — P57 96对CRN: ID 100%(0 tok), 朝向/尺度Shift双100%(仅20 tok微创修补), 零动作拦截100% | zero_memory_scratch因键名Bug全0%不可比，shift_clearance仅4.2%(verdict=REVIEW_OR_STOP)，属自建搁板玩具 **→ 处置**：下周期修复基线键名+架下净空+对接复杂控制流技能库与Zero-AST强基线 | 已耗¥0.7 + 后续暂缓 |
| `L2` | **`VAL-01`** | 流形法向恢复力盲区 (OT边界恒等式 + v-CTRC) | `490aa131` / 验证池 | 🌀噪声与流场 | **🟡 L2 熔断暂停（停卡观察）** | 🟡 L2 熔断暂停（P72 Can 真 RGB 外力脉冲 +0.84 pp 远未达 +7 pp 门禁，已停卡） — 低维状态 H2 5-Seed flow_vctrc_x1 PertSR 62.5% → 69.0% (+6.5 pp, p=0.0155, 但单任务 Holm 未过 <0.05 且 mid_bad 超 sep); 真 RGB 视觉 P72 Can Seed0 ext_force_mean 89.17% vs 88.33% (+0.84 pp, EEF40N -10 pp) 触顶熔断 | DRG 选模靠崩溃稻草人 mlp_iso_jac 虚撑已彻底砍除；真视觉 Can 150-demo 触顶且 EEF40N 反跌 -10 pp，已触发熔断停止耗卡 **→ 处置**：暂停全部 L40S 算力；仅保留 Prop.1 理论与低维消融记录，不列入本轮 ICML 投稿 | ~¥95 (L40S ~34h) |
| `L1_RESERVE` | **`REF-01`** | 离线评估流形法向恢复力盲区 (源头→VAL-01) | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③合并→VAL-01** | ✅ 已晋级 VAL-01 — 见 VAL-01 | 与VAL-01去重 **→ 处置**：合并审核 | ¥0 |
| `L1_RESERVE` | **`REF-03`** | Flow Matching少步离散夹爪-连续位姿频谱失步 | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③冻结(吸收进VLA-06)** | 🔁 查新撞FAFM降级 — 0代码0数据 | FAFM/TP-Flow已切入，单开易撞Incremental **→ 处置**：并入VLA-06讨论 | ¥0 |
| `L1_RESERVE` | **`REF-04`** | 物理非对称不可逆悬崖与风险中性BC | `f0685bf4` / 参考池 | 🤏接触与控制 | **③冻结(吸收进VAL-01)** | 🟢 理论储备 — 0代码0数据(派生WILD-03已证伪无向排斥) | 暂无Pilot **→ 处置**：写入VAL-01讨论 | ¥0 |
| `L1_RESERVE` | **`REF-05`** | 动作分块与底层PD/阻抗刚度-视域共振 | `f0685bf4` / 参考池 | 🤏接触与控制 | **③冻结(吸收进VLA-02)** | 🟡 工程储备 — 0代码0数据 | 偏真机底层工程 **→ 处置**：写入VLA-02 Future Work | ¥0 |
| `L1_RESERVE` | **`REF-07`** | 双臂协同非对称相位漂移与单臂锁死 | `f0685bf4` / 参考池 | 🤏接触与控制 | **③冻结(吸收进VLA-02)** | 🔁 查新撞PACE需改口 — 0代码0数据 | PACE已占运动学相位 **→ 处置**：写入VLA-02 Future Work | ¥0 |
| `L1_RESERVE` | **`REF-08`** | 稀疏RL切向过探索与法向零探索错位 | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③本轮冻结** | 🟡 储备冻结 — 0代码0数据 | 宿主VAL-02 3D已败 **→ 处置**：搁置 | ¥0 |
| `L1_RESERVE` | **`REF-09`** | 跨任务混合训练隐性视觉前缀相位干涉 | `f0685bf4` / 参考池 | 👁️视觉与感知 | **③本轮冻结** | ⚪ 储备未启动 — 0代码0数据 | 未完成查新且属高危视觉板块 **→ 处置**：本轮不动 | ¥0 |
| `L1_RESERVE` | **`REF-10`** | 历史动作初始化流匹配(A2A)接触回撤惰性死锁 | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③本轮冻结(吸收进VLA-06)** | 🟢 高潜储备 — 0代码0数据 | 切口极准但距ICML仅34天来不及双基座 **→ 处置**：先写进VLA-06 Related Work对比 | ¥0 |
| `L0_FALSIFIED` | **`BENCH-02`** | VPA-PDAR 运行时掉物相位路由 | `30a49362` / Benchmark审计 | 👁️视觉与感知 | **⛔ L0 彻底止损** | ⛔ P49 实测双项止损结题 — P49 162eps: π0.5原生Overshoot=0%且Vanilla=Rewrite=PDAR=77.78%(+0pp); SmolVLA DropSR 0.0% | 强基座无现象、弱基座救不活、源码依赖特权qpos Oracle **→ 处置**：已止损归档 | ¥0 |
| `L0_FALSIFIED` | **`FRONTIER-01`** | RUA 物理悬垂指针 (Physical Use-After-Free & CEI) | `ce9e3987` / 2026前沿调研 | 🤖代码代理RUA | **⛔ L0 彻底止损（已停卡）** | ⛔ L0 已诚实证伪止损（P74 +2.78 pp 未过 +12 pp 门禁，且输 stateless 36.11%） — Qwen3-4B 216局CRN: cei_ours 22.22% vs full_history 19.44%(+2.78pp < +12pp门槛), stateless 36.11%反超; 已归档summary_falsified.md并冻结 | 接触纪元失效锁增量微弱且不如直接无历史 stateless 重规划，已按门禁立即止损 **→ 处置**：已归档 summary_falsified.md 并入 FALSIFICATION_LESSONS.md，严禁重启 | Pilot ~¥3 / 全文 ~¥120(L40S) |
| `L0_FALSIFIED` | **`FRONTIER-02`** | 前馈3D模型自诱导目标漂移 (J_self & KMS-GL) | `ce9e3987` / 2026前沿调研 | 👁️视觉与感知 | **⛔ L0 彻底止损（已停卡）** | ⛔ L0 P80 双指标+Veto 1 诚实自证伪止损（不补跑 P81） — P80 (16公开LIBERO×6架构): 虽压低自漂移至0.01-1.24mm，但6模型静态绝对深度误差高达292-505mm(DAv2-Metric-B raw 289.3mm < halo14 300.7mm)，且回填t=0像素触犯Veto1(败给0ms直接复用z(0))，shadow_on/off差<0.02mm，零特权闭环抬升5.56% vs raw 16.67%(p=0.50)。已彻底止损归档 | Veto 1 缓存 z(0) 同义反复 + 6 模型静态绝对深度误差 289–505 mm 压倒漂移 + LIBERO shadow_on/off <0.03 mm 证伪阴影假说 + 闭环 5.56% vs 16.67% **→ 处置**：已归档 summary_stage3_falsified.md 与 FALS-18，严禁补跑 P81 | Pilot ~¥2 / 全文 ~¥100(L40S+Colab) |
| `L0_FALSIFIED` | **`FRONTIER-03`** | VLA-RL 奖励诱导语义剥离与跨指令互信息锚定 (CI-KL) | `ce9e3987` / 2026前沿调研 | 🌀噪声与流场 | **⛔ L0 彻底止损（已停卡）** | ⛔ L0 P81 严格 FP32 证伪止损（RL 反事实不降反升 +6.67 pp，零续训浪费） — RLinf-Pi05-SFT vs PPO (官方openpi C1校准, 严格FP32 Bit-Exact CRN): 标准LIBERO(n=20) 90.0%->95.0%(+5pp); 官方LIBERO-CF全35题(n=60) F.Succ 43.3%->50.0%(+6.67pp, p=0.289, 方向相反!), B.Succ 30.0%->31.7%, 语言灵敏度+16.96%。果断止损不投CI-KL训练算力 | 预注册证伪红线触发：开源 RLinf-Pi05-PPO 在反事实语言套件上不仅未发生语义剥离掉点，反而高于 SFT (+6.67 pp) 且语言灵敏度上升 +16.96% **→ 处置**：已归档 FALS-19 诚实止损，零 CI-KL 续训算力浪费 | Pilot ~¥2 / 全文 ~¥140(L40S) |
| `L0_FALSIFIED` | **`REF-02`** | 潜噪声雅可比瓶颈坍缩 (源头→VAL-02) | `f0685bf4` / 参考池 | 🌀噪声与流场 | **⛔ L0 随 VAL-02 止损** | ⛔ 随 VAL-02 止损 — 见 VAL-02 | 真3D SAC已证伪 **→ 处置**：无 | ¥0 |
| `L0_FALSIFIED` | **`REF-06`** | 视频/潜空间世界模型接触物理幻觉 | `f0685bf4` / 参考池 | 🛡️安全与评测 | **⛔ L0 红海淘汰** | ⛔ 红海淘汰 — 0代码0数据 | WorldPhy/WorldEval/World Models Dream of Success(2610.09134)已扎堆 **→ 处置**：果断放弃 | ¥0 |
| `L0_FALSIFIED` | **`RUA-01`** | PhaseBudget-RUA (接触相变思考预算对偶调节) | `69d30667` / 代码代理RUA | 🤖代码代理RUA | **⛔ L0 彻底止损** | ⛔ P58 12/7mm 实测证伪提前止损 — P58 7mm: Ours开思考 25.0%(867 tok) 惨输 FastRUA无思考 66.7%(434 tok) 及 phase_h_only 41.7% | 4B模型接触区开<think>消耗预算挤占物理试探轮数；且为无重力方孔玩具 **→ 处置**：已按PLAYBOOK§3.6止损落盘 | ¥0 |
| `L0_FALSIFIED` | **`RUA-02`** | PhyType-RUA (物理精度类型系统 UncertainArray) | `69d30667` / 代码代理RUA | 🤖代码代理RUA | **⛔ L0 彻底止损（已停卡）** | ⛔ L0 已诚实证伪止损（P78 4B 40.7% / P79 8B 63.9% 显著落后于 0-LLM 解析正交 89.8%） — 108组零特权真RGB-D双基座终检: Qwen3-4B 40.7% / Qwen3-8B 63.9% 显著落后于0-LLM analytic_orth_oracle 89.8%(-25.9pp, p=1e-6)与fixed_orth_2_view 83.3%; 沉淀“协方差引擎有效但LLM不应口算连续3D正交坐标”洞见并停止耗卡 | 剥除 Prompt 闭式公式喂饭与特权后，开源 LLM 口算连续 3D 正交浮点坐标显著逊于 0-LLM 解析几何与固定正交双视角 **→ 处置**：已诚实止损结题并入 FALSIFICATION_LESSONS.md，严禁重启耗卡 | 已耗¥0.2 + Stage 2 ~¥15(L40S) |
| `L0_FALSIFIED` | **`VAL-02`** | 潜噪声雅可比瓶颈零空间坍缩 (NSCS) | `490aa131` / 验证池 | 🌀噪声与流场 | **⛔ L0 彻底止损** | ⛔ L0 真 3D SAC 垫底止损（nscs 55.2%/34.4% 输 dsrl/resip/冻结基座） — 真3D SAC Can/Square: nscs 55.2%/34.4% 全场垫底，输dsrl 60.4%/36.5%、resip 72.9%/38.5%及冻结基座64.6% | 真3D核心指标倒退-9.4pp，条件数+51%复跑缩水至+19.8% **→ 处置**：移出ICML，暂不投入 | ¥0 |
| `L0_FALSIFIED` | **`VLA-01`** | Ada-VFG (反事实视觉-语言CFG纠偏) | `55bbb9d7` / VLA核心 | 👁️视觉与感知 | **⛔ L0 彻底止损** | ⛔ 科学止损结题 (FALS-02) — 990 eps实锤双向VLM KV泄漏98.2%(25.5x)且π0.5 RAMEKIN零支撑180/180全0% | FALS-02 数学无解区，供VLA-06 Related Work引用 **→ 处置**：无，严禁重启 | ¥0 |
| `L0_FALSIFIED` | **`VLA-04`** | GeoAnchor-VTTA (2D单应性视角偏移自适应) | `55bbb9d7` / VLA核心 | 👁️视觉与感知 | **⛔ L0 彻底止损** | ⛔ 科学止损结题 (FALS-01/03) — 1,850 eps实锤双边界失效：π0.5反跌-20.83pp，高耸3D物体视差剪切反跌-32.22pp | FALS-01/03 经典弱基座假阳性反例 **→ 处置**：无，严禁重启 | ¥0 |
| `L0_FALSIFIED` | **`VLA-05`** | Proprio-Heal / PIT (本体劫持自愈) | `55bbb9d7` / VLA核心 | 👁️视觉与感知 | **⛔ L0 彻底止损** | ⛔ 科学止损结题 — 600 eps实锤仅弱基座SmolVLA被劫持(-32.38pp)，π0.5原生免疫，64-Token瓶颈封顶 | 无强基座迁移价值，仅可作讨论小节 **→ 处置**：无，严禁重启 | ¥0 |
| `L0_FALSIFIED` | **`WILD-01`** | 弹速卸载 VLA (Elastic Offload) | `490aa131` / 剑走偏锋 | ⚡性能与系统 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（24 道纯文本整数加法冒充 VLA 精度 + 手写假 RTN INT4） — P55 Qwen2.5-3B 10%常驻 3.0GB(-74.6%) 2.56Hz 0.0漂移 | 所谓±1mm精密坐标实为24道纯文本整数加法Prompt+手写假RTN INT4，无真实VLA闭环，v_crit=δ/τ公式平凡 **→ 处置**：已冻结停卡 | ¥0 |
| `L0_FALSIFIED` | **`WILD-02`** | 睡眠编译策略 (Task-JIT) | `490aa131` / 剑走偏锋 | ⚡性能与系统 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（全仓 0 脚本 0 JSON 且前后数字 85.6% vs 57.3% 矛盾） — 全仓0脚本0 JSON，仅4份MD | 无代码无JSON，同16mm扰动两表写85.6% vs 57.3%矛盾，所谓Adaptive 100%是100%唤醒原教师模型 **→ 处置**：已冻结停卡 | ¥0 |
| `L0_FALSIFIED` | **`WILD-03`** | Anti-Demo 故意搞砸教学 | `490aa131` / 剑走偏锋 | 🤏接触与控制 | **⛔ L0 彻底止损（反事实记录）** | ⛔ L0 科学止损归档（FALS-08：真 3D Square -12.6 pp） — 真3D Square 50-Demo: 40专家+10失败 31.2% 惨输 50专家 43.8%(-12.6pp) | 高维无符号排斥推入死区，完美佐证VAL-01需有向恢复导数 **→ 处置**：直接作为VAL-01反事实消融引用 | ¥0 |
| `L0_FALSIFIED` | **`WILD-04`** | 1-Bit 物理回声探针 (Micro-Poke) | `490aa131` / 剑走偏锋 | 🤏接触与控制 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（零重力浮块玩具偷喂近真值槽位与 occ_std，6-DoF 峰值力 124–149N） — 5-Seed主表实为Ours/force_bc比值包装 | 无机械臂gravity=0 0 0浮块玩具，源码L262/L316给自家偷喂近真值槽位与私有occ_std，3/4域仍输force_bc_passive **→ 处置**：已冻结停卡 | ¥0 |
| `L0_FALSIFIED` | **`WILD-05`** | 刻意闭眼与降质控制 (Blind-Pulse) | `490aa131` / 剑走偏锋 | 👁️视觉与感知 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（0 JSON 玩具到达任务，高危弱基座假阳性） — 玩具到达任务 5%→27.3%，0 JSON | 高危FALS-01弱玩具假阳性，0 JSON **→ 处置**：已冻结停卡 | ¥0 |
| `L0_FALSIFIED` | **`WILD-06`** | 桌面即显存 (Workspace-as-RAM) | `490aa131` / 剑走偏锋 | 🧠记忆与长程 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（源码硬编码 arch=='workspace_ram' 只准自家改题搬块） — 72.2%/65.6%主表无生成脚本，吸盘版N=12仅13.3% | 源码L467硬编码do_physical_write=(arch=='workspace_ram')，公然只准自家搬方块改题 **→ 处置**：已冻结停卡 | ¥0 |
| `L0_FALSIFIED` | **`WILD-07`** | 气象同化遮挡-触觉闭环 (ForcingDAS) | `490aa131` / 剑走偏锋 | 👁️视觉与感知 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（occ=0.90 强遮挡 44.8% 惨败 EKF 69.2%，过力 36.3% vs 0%） — occ=0.90强遮挡 44.8% 惨输 EKF 69.2%，过力违规36.3% vs EKF 0% | 最需发力的强遮挡区大败经典EKF **→ 处置**：已冻结停卡 | ¥0 |
| `L0_FALSIFIED` | **`WILD-08`** | FlexiCache VLA (稳定性画像KV卸载) | `490aa131` / 剑走偏锋 | ⚡性能与系统 | **⛔ L0 已止损/无效实验冻结** | ⛔ L0 已止损/无效实验冻结（开 QFetch 后选层 0 增量，与 MLSys'26 零增量，无真实具身闭环） — P59 3B@9.1K: 静态波动层57.5% vs 随机30.8%(+26.7pp)，但+QFetch后随机=最稳=波动=100% | 与MLSys'26 FlexiCache零方法增量；开QFetch后选层零增量；4K/8K覆写0.0%；无真实具身闭环 **→ 处置**：已取消P68彻底停卡 | ¥0增量 |
| `L0_FALSIFIED` | **`WILD-09`** | CTMC 离散流 × Prophet 变步频 | `490aa131` / 剑走偏锋 | 🌀噪声与流场 | **⛔ L0 彻底止损（反事实记录）** | ⛔ L0 19s 极速证伪止损（FALS-06：离散 32.4% vs 连续 66.3%，步数反转） — 离散32.4%腰斩于连续66.3%，自由空间4.11 NFE > 接触区2.29 NFE倒挂 | FALS-06 反面实证 **→ 处置**：一句写入VLA-06 Related Work | ¥0 |
