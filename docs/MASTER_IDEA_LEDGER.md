<!-- SEAL_BANNER_START -->
> **🏆 2026-12-12 03:25 CST 里程碑封箱公告：ICML 2027 三连 SAC 终审绿灯大满贯正式锁定！**
> 1. **🥇 绿灯 #1 · `VLA-06`** (*One Step Is Better Than Ten*, Main Track)：`K2_zero 86.94%` (`+6.39 pp`, $p=1.64\times 10^{-5}$, `6,320` 局 FP32)，官方 `icml2026.sty` 7.0 页正文 PDF 封版（commit `5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`）。
> 2. **🥈 绿灯 #2 · `BENCH-01`** (*Modern Robot Manipulation Benchmarks Measure Everything Except Policy Selection*, Position Track · **0-GPU**)：8 套官方 arXiv `.tex` 源码法医审计，官方 `icml2026.sty` 7.08 页正文 PDF 封版（commit `7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`）。
> 3. **🥉 绿灯 #3 · `VLA-02`** (*Breaking the Wall-Clock Reactivity Cliff*, Main Track)：`2,010` 局 L40S FP32 严格零饥饿 (`starv=0`)，真实物理 20 Hz 双基座等权 $n=240$ **`72.1%` 胜 Fair `Online-d PI-RTC +41.3 pp` ($p=1.08\times 10^{-22}$) & 胜 `Vanilla +10.0 pp` ($p=3.16\times 10^{-3}$)**，模拟 10 Hz `79.2%` 胜 `PI-RTC +18.8 pp` & 胜 `Vanilla +7.1 pp`，官方 `icml2026.sty` 7.50 页正文 PDF 封版（commit `77d7f31`，SHA256 `9c8066e7...`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`）。
> 4. **🔥 下一波（CoRL / ICCV / NeurIPS 2027）接棒核弹**：`FRONTIER-02 (GEO-01)` P77 公开 7-DoF LIBERO 零特权 FK 投影在绝对米制深度 `DAv2-Metric-Indoor-Base` 实测 `137.90 mm -> 4.07 mm (-97.3% / 37x, Peak J_self 0.70 < 1.0)`，已批 `P80` 夜间主表冲刺；`RUA-02` P78(4B) 已完赛、P79(8B) 冲刺收尾；`FRONTIER-01 (RUA-04, P74)` 已诚实止损。
<!-- SEAL_BANNER_END -->

# Auto-Research 全对话统一 Idea 总台账与防抢卡指挥中心（35 项具身选题全收口）

> **更新时间**：`2026-12-11T21:32:00+08:00`  
> **总控对话**：`55bbb9d7-f12d-4458-a209-58e7e912deb6` ｜ **SAC 法医审计**：`97fcb750-705f-4d74-b723-2451f36a5157`  
> **唯一头号死线**：**ICML 2027 (Abstract 2027-01-14 / Full Paper 2027-01-22, 8 pages strict)**  
> **机读数据源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（供桌面审核台 `http://127.0.0.1:8768` 直接挂载）

---

## 一、全对话全景与算力防抢卡铁律

- **严格硬件红线**：**绝对 0 占用任何 4090 / 5090**（`4090_first_use`、`qianlei-2` 仅作 2 秒 SSH 跳板、`4090-A/B/C/D/E` 全部留给 `a2r` RL 实验）。AutoResearch **仅使用 `l40s-1`（48 GB，`/workspace/auto_queue` 独占单作业守护进程 `PID 515936` + `external_gpu_busy(2000)` 防抢卡门禁，严格同时 ≤1 个重 GPU 进程）** 与 **Google Colab Pro+（NVIDIA L4 22.5 GB，`2,498.67 CU` 空闲第二赛道）**。
- **严格数值一致性**：全线严格 **FP32**，禁止擅自降精度（BF16/FP16）或替换计算库。
- **参考租卡单价**：`RTX 4090 24G ¥1.38/h` ｜ `L40 48G ¥2.28/h` ｜ `L40S 48G ¥2.78/h` ｜ `A100 80G ¥5.99/h`。

### 纳入总控的 8 个具身调研/实验/审计对话

| 对话 ID | 职责与产出池 | 当前状态 |
|---|---|---|
| `55bbb9d7` | 总控协调 + 核心 VLA 实证线 (VLA-01..06) | 活跃总控 |
| `97fcb750` | ICML 2027 SAC 法医级只读审计员 | 已完成全仓 32 题终审 |
| `490aa131` | 桌面看板(8768) + VAL-01/02 & WILD-01..09 | 已停 WILD / 聚焦 VAL-01 真视觉 |
| `69d30667` | 代码代理 RUA 实证线 (RUA-01..03) | 三线 Pilot 收官 / RUA-02 备战 Stage 2 |
| `30a49362` | Benchmark 搭便车审计 (BENCH-01/02) | Bench02 止损 / Bench01 热升 N=20 排队 P69 |
| `ce9e3987` | 2026 全A会反直觉前沿调研 (FRONTIER-01..03) | 3 链条已入总台账 / 筹备 Pilot |
| `2b5cd446` | 7大方向分类打标 & 收口初检 | 已完成归档 |
| `f0685bf4` | 初始调研与参考问题池 (REF-01..10) | 源头池已并入主仓 |

> **已核实非具身对话（排除出本台账防混淆）**：`8356a38d`（CS182 课程项目）、`3d432c12/a571d661/b221372b/68d27d0d`（a2r 布料/液体/番茄酱/电饭煲）、`ff4f199a`（L40S 离线队列脚本支持）。

---

## 二、ICML 2027 SAC 砍单裁决速览（35 项分层，严防盲目乐观）

- **🥇 必投主力 #1**：**`VLA-06`（One Step Is Better Than Ten）** — 全仓最干净王牌（720 对 3-Seed 已封箱）；补 **`P70` `K2_zero s42/123`** + 切 `icml2027.sty` 8 页 + 修正 4 项 P0 口径即成稳稿。
- **🥈 必投主力 #2（生死验真）**：**`VLA-02`（Ada-RTC / Flow-Stitch）** — SAC 抓出 `eval_async_rtc.py:760-766` / `pi05:591-597` 将基线 `PI-RTC` 锁死静态 `prior_d=3/4` 且暗开 `feather_steps=2`；**立即排 `P71` 重跑公平 Online-d `PI-RTC` + 去羽化 + `Identity-Jacobian` + 真 5-call 标定验真**，过关即保！
- **🥉 唯一限时备选黑马（12-24 熔断）**：**`VAL-01`（OT $1/(1-t)$ + `v-CTRC`）** — `H2` 5-Seed `flow_vctrc_x1` 3/3 胜（`+6.5 pp, p=0.0155`）；砍掉依赖稻草人 `mlp_iso_jac` 的 `DRG` 选模，12-24 前须过 **RoboMimic 真 RGB 视觉 5-Seed + 真外力脉冲（`xfrc_applied`）** 熔断门禁（$≥ +7	ext{ pp}, p<0.02$）。
- **🆕 2026 反直觉新前沿三链条（首次正式归档入总台账，`ce9e3987`）**：**`FRONTIER-03`（VLA-RL 语义剥离与 CI-KL，30m 零训练可验真）**、**`FRONTIER-02`（VGGT/DA3 自诱导目标漂移 $J_{	ext{self}}$，1h 零训练可验真）**、**`FRONTIER-01`（RUA 物理悬垂指针 CEI）**。
- **🚀 后浪潜力储备（不抢 ICML 34 天主算力）**：**`RUA-02`（PhyType-RUA，Stage 2 拉开 Fisher 方向与 `msg_only` 差距）**、**`BENCH-01`（跨 5 基准评测审计，正在跑 `P69` N=20 零参数版，可评估 ICML Position Track）**、**`VLA-03`（留 IROS 2027 3月1日）**、**`RUA-03`**。
- **⛔ 已彻底止损 / 冻结停卡（严禁再耗 GPU）**：`WILD-01/02/03/04/05/06/07/08/09`（已取消 `P68` 全冻结）、`VAL-02`（真 3D SAC 垫底）、`VLA-01/04/05`、`BENCH-02 (P49)`、`RUA-01 (P58)`、`REF-06`。

---

## 三、全量 35 条具身 Idea 统一台账（双轨呈现：实测进度 vs SAC 法医红灯）

| ID | 选题名称 | 来源对话 / 池 | 主大类 | SAC 裁决 | 实时状态与核心实测指标 | SAC 法医红灯与最小修复 | 算力/预算 |
|---|---|---|---|---|---|---|---|
| **`VLA-06`** | One Step Is Better Than Ten (Tweedie Flow-VLA) | `55bbb9d7` / VLA核心 | 🌀噪声与流场 | **①必投主力(#1头号王牌)** | 🏆 官方 icml2026.sty 8页投稿版 PDF 已编译清零！(正文p1-7, 12页总长, 0 Error / 0 Undefined / 0 Overfull>2pt, 4 P0+5 P1+3 P2全清) — 720对3-Seed(5方法全齐): K2_zero 86.94%(626/720, +6.39pp vs K10 80.56%, p=1.64e-5)双基座均第一! K1_mean8 86.53%(p=1.92e-4), K1_rand 86.25%(p=3.87e-4); SmolVLA K2_zero 77.50% vs K1_zero 71.11%(+6.39pp实证2步脱壳); π0.5 K2_zero 96.39%(347/360)无损5×步数压缩 | 全部 4 P0 + 5 P1 + 3 P2 已在 manuscript_icml2027/main.tex 清零，待 SAC 最终盲核 **→ 修复**：仅剩最终交叉盲核与 OpenReview 匿名检查 | 已耗¥60.3 + 补测~¥2(L40S) |
| **`VLA-02`** | Ada-RTC / Flow-Stitch (1-VJP异步流分块) | `55bbb9d7` / VLA核心 | ⚡性能与系统 | **①必投主力(#2·须过公平基线关)** | 🟢 P75(Pi0.5剩余3套件10/20Hz)独占运行中(预计~23:15完工) → 紧接P76(SmolVLA剩余3套件，~00:55完工) — P71 libero_spatial(n=30 CRN): π0.5 10Hz 去羽化svjp1_f0 90.0% vs 公平PI-RTC 50.0%(12W/0L, p=4.88e-4); π0.5 真实20Hz svjp1_f0 83.3% vs 公平PI-RTC 10.0%(22W/0L, p=4.77e-7) & Vanilla 63.3%(+20pp!); SmolVLA 10/20Hz Ada-Blend 63.3%/63.3%(BndJ 0.150/0.149)双杀公平PI-RTC(53.3%/50.0%) | P0-1(公平Online-d PI-RTC)已实测通过且差距更大! P0-2真5-call探针测得SmolVLA M=0.1005 > π0.5 M=0.0443(推翻旧稿M-路由，将删除改写); P0-6实锤LIBERO默认20Hz; 须补齐剩余3套件后切icml2026.sty重写 **→ 修复**：排P75补齐剩余3套件公平Online-d PI-RTC + svjp1_f0 + ada_blend，随后切官方icml2026.sty 8页重写 | 已耗¥5 + 验真~¥15(L40S/Colab) |
| **`VLA-03`** | TV-SCP / Conformal-Recovery (0ms共形预警自救) | `55bbb9d7` / VLA核心 | 🛡️安全与评测 | **③本轮冻结(不投ICML/留IROS)** | 8页IROS PDF已成稿，ICML冻结，留IROS修P0 — SmolVLA AUROC 0.994 / FPR 4.75%; π0.5 AUROC 0.9599; 两级省63.8% BoN | Early-Stop(α=5%)闭环误杀12.4%(L10 36.8%)违背FWER定理; π0.5纯流通道AUROC 0.221反向; 隐藏Static-Sup强基线; Two-Tier vs Vanilla +3.75pp(p=0.39); 残留4-step误写与漏引FAIL-Detect/Rewind-IL **→ 修复**：本轮0投入，ICML后再为IROS 2027修清P0并重写定位 | 已结清(¥0增量) |
| **`VLA-01`** | Ada-VFG (反事实视觉-语言CFG纠偏) | `55bbb9d7` / VLA核心 | 👁️视觉与感知 | **④彻底止损** | ⛔ 科学止损结题 (FALS-02) — 990 eps实锤双向VLM KV泄漏98.2%(25.5x)且π0.5 RAMEKIN零支撑180/180全0% | FALS-02 数学无解区，供VLA-06 Related Work引用 **→ 修复**：无，严禁重启 | ¥0 |
| **`VLA-04`** | GeoAnchor-VTTA (2D单应性视角偏移自适应) | `55bbb9d7` / VLA核心 | 👁️视觉与感知 | **④彻底止损** | ⛔ 科学止损结题 (FALS-01/03) — 1,850 eps实锤双边界失效：π0.5反跌-20.83pp，高耸3D物体视差剪切反跌-32.22pp | FALS-01/03 经典弱基座假阳性反例 **→ 修复**：无，严禁重启 | ¥0 |
| **`VLA-05`** | Proprio-Heal / PIT (本体劫持自愈) | `55bbb9d7` / VLA核心 | 👁️视觉与感知 | **④彻底止损** | ⛔ 科学止损结题 — 600 eps实锤仅弱基座SmolVLA被劫持(-32.38pp)，π0.5原生免疫，64-Token瓶颈封顶 | 无强基座迁移价值，仅可作讨论小节 **→ 修复**：无，严禁重启 | ¥0 |
| **`VAL-01`** | 流形法向恢复力盲区 (OT边界恒等式 + v-CTRC) | `490aa131` / 验证池 | 🌀噪声与流场 | **③本轮熔断暂停(未达+7pp真视觉线)** | 🟡 P72 Can 真RGB视觉 Seed0 触顶提前熔断让卡(ext_force 89.17% vs 88.33%, +0.84pp, EEF40N -10pp)；全面让路VLA-02 — 真3D RoboMimic H2 3任务×5种子(37,440回合): flow_vctrc_x1 PertSR 62.5→69.0%(+6.5pp, p=0.0155); H1 5-Seed收尾中 | DRG选模靠崩溃稻草人mlp_iso_jac撑场(剔除后相关转负-0.37~-0.20)且seed0缺drg键; 64D仅冻结MLP非真图像; 物理微扰仅动作高斯噪声 **→ 修复**：砍掉DRG选模半边、聚焦Prop.1+v-CTRC+吸收WILD-03反事实消融; 12-24前补RoboMimic真RGB图像(ResNet-18)5-Seed+真外力脉冲(xfrc_applied)，未达+7pp/p<0.02立刻熔断 | ~¥95 (L40S ~34h) |
| **`VAL-02`** | 潜噪声雅可比瓶颈零空间坍缩 (NSCS) | `490aa131` / 验证池 | 🌀噪声与流场 | **④彻底止损** | 🚨 真3D SAC落败已止损 — 真3D SAC Can/Square: nscs 55.2%/34.4% 全场垫底，输dsrl 60.4%/36.5%、resip 72.9%/38.5%及冻结基座64.6% | 真3D核心指标倒退-9.4pp，条件数+51%复跑缩水至+19.8% **→ 修复**：移出ICML，暂不投入 | ¥0 |
| **`BENCH-01`** | DAFC 仿真接触宽容补贴与Sim-Real排序反转审计 | `30a49362` / Benchmark审计 | 🛡️安全与评测 | **④方法线止损(保留0-GPU审计作Position储备)** | ⛔ 方法线(DAFC P69 N=20)科学止损结题；保留0-GPU跨5大基准评测审计作Position Paper储备 — P69 20策略零参数严苛检验: Lift/Can/Square DAFC-0p MMRV 43.91/42.66/22.03(p=0.99/0.89/0.42全不显著)输原始仿真；跨5基准0-GPU审计完好保留 | Part A仅n=10策略选轴在LOO外(嵌套LOO -2%, p=0.111)且2D MMRV 6.11输零参数Sim-Avg 4.47/Sim-Gen 3.53; P69已热升至N=20策略+纯零参数主对比修复 **→ 修复**：DAFC方法线已止损释放全部GPU，零投入；未来仅在需投Position Track时复用0-GPU五基准审计 | 已结清 ¥7 (2.47 L40S卡时, 增量¥0) |
| **`BENCH-02`** | VPA-PDAR 运行时掉物相位路由 | `30a49362` / Benchmark审计 | 👁️视觉与感知 | **④彻底止损** | ⛔ P49 实测双项止损结题 — P49 162eps: π0.5原生Overshoot=0%且Vanilla=Rewrite=PDAR=77.78%(+0pp); SmolVLA DropSR 0.0% | 强基座无现象、弱基座救不活、源码依赖特权qpos Oracle **→ 修复**：已止损归档 | ¥0 |
| **`RUA-02`** | PhyType-RUA (物理精度类型系统 UncertainArray) | `69d30667` / 代码代理RUA | 🤖代码代理RUA | **③本轮冻结ICML(下周期头号新星)** | P56 179s完赛(96.67% vs 34.44%)；按SAC反馈筹备Stage 2 — P56 Qwen3-4B FP32 90对CRN: Ours 96.67% vs Vanilla 34.44%(+62.23pp), 空抓59→3(-94.9%), 4B 100%自主生成有效主动视角代码 | [SAC复核] P56 JSON中phytype_msg_only与phytype_ours逐档100%全同(96.67% vs 96.67%, Fisher方向增益=0.00pp)，且输零LLM基线always_2_view(100%)；当前为自建圆柱玩具 **→ 修复**：Stage 2加安全球约束+拉开Fisher正交轴vs msg_only差异+引入视角成本打赢always_2_view+迁入公开3D基准与9B模型(顺排P72) | 已耗¥0.2 + Stage 2 ~¥15(L40S) |
| **`RUA-03`** | ContractRUA (AST物理契约后向切片微创修补) | `69d30667` / 代码代理RUA | 🤖代码代理RUA | **③本轮冻结ICML(后浪储备)** | P57 908s完赛(Shift 68.06% vs 0.0%)；暂留后浪 — P57 96对CRN: ID 100%(0 tok), 朝向/尺度Shift双100%(仅20 tok微创修补), 零动作拦截100% | zero_memory_scratch因键名Bug全0%不可比，shift_clearance仅4.2%(verdict=REVIEW_OR_STOP)，属自建搁板玩具 **→ 修复**：下周期修复基线键名+架下净空+对接复杂控制流技能库与Zero-AST强基线 | 已耗¥0.7 + 后续暂缓 |
| **`RUA-01`** | PhaseBudget-RUA (接触相变思考预算对偶调节) | `69d30667` / 代码代理RUA | 🤖代码代理RUA | **④彻底止损** | ⛔ P58 12/7mm 实测证伪提前止损 — P58 7mm: Ours开思考 25.0%(867 tok) 惨输 FastRUA无思考 66.7%(434 tok) 及 phase_h_only 41.7% | 4B模型接触区开<think>消耗预算挤占物理试探轮数；且为无重力方孔玩具 **→ 修复**：已按PLAYBOOK§3.6止损落盘 | ¥0 |
| **`FRONTIER-01`** | RUA 物理悬垂指针 (Physical Use-After-Free & CEI) | `ce9e3987` / 2026前沿调研 | 🤖代码代理RUA | **🆕新前沿Pilot待验真(后浪重点)** | 🆕 完整论文链条+1h Pilot设计就绪(待编码验真) — 理论下界+待跑1h Pilot(目标PCRR +15-35%且省30-50% Token) | 尚未出代码与JSON，须防玩具化(必须直接跑RoboDojo/RoboTwin 2.0 + 开源uni-robot-agent) **→ 修复**：1h Pilot: 5个RoboDojo精细任务注入3cm滑移，验证幽灵坐标重访率≥40%与等长<STALE>恢复≥60%缺口(顺排P73/Colab) | Pilot ~¥3 / 全文 ~¥120(L40S) |
| **`FRONTIER-02`** | 前馈3D模型自诱导目标漂移 (J_self & KMS-GL) | `ce9e3987` / 2026前沿调研 | 👁️视觉与感知 | **🆕新前沿Pilot待验真(视觉控制跨界王牌)** | 🆕 完整论文链条+1h零训练Pilot设计就绪(最快验真) — 控制论稳定性相变定理 + 待跑1h零训练Pilot(直接对现成LIBERO/RoboTwin rollout视频跑VGGT/DA3测静止目标漂移) | 视觉类高危板块须严格用真3D开源权重(VGGT-1B / DA3)验真，若接触前静止目标漂移<4mm立即止损 **→ 修复**：1h零训练Pilot：对10条现有LIBERO抓取视频跑VGGT/DA3测接触前漂移(可走Colab L4零冲突!) | Pilot ~¥2 / 全文 ~¥100(L40S+Colab) |
| **`FRONTIER-03`** | VLA-RL 奖励诱导语义剥离与跨指令互信息锚定 (CI-KL) | `ce9e3987` / 2026前沿调研 | 🌀噪声与流场 | **🆕新前沿Pilot待验真(最高ML理论味)** | 🆕 完整论文链条+30min零训练权重验真设计就绪 — 信息论定理3 + 待跑30min零训练验真(下载SimpleVLA-RL开源SFT vs RL权重直测LIBERO-CF) | 若开源SimpleVLA-RL权重在LIBERO-CF上反而高于SFT则1h内直接止损 **→ 修复**：30min零训练Pilot：拉取SimpleVLA-RL公开SFT与RL checkpoint在已有LIBERO-CF套件零样本对决(优先走Colab L4或P73) | Pilot ~¥2 / 全文 ~¥140(L40S) |
| **`WILD-01`** | 弹速卸载 VLA (Elastic Offload) | `490aa131` / 剑走偏锋 | ⚡性能与系统 | **④彻底止损(已停投卡)** | ⛔ P55实测3B压至3GB 0漂移，但SAC已判出局冻结 — P55 Qwen2.5-3B 10%常驻 3.0GB(-74.6%) 2.56Hz 0.0漂移 | 所谓±1mm精密坐标实为24道纯文本整数加法Prompt+手写假RTN INT4，无真实VLA闭环，v_crit=δ/τ公式平凡 **→ 修复**：已冻结停卡 | ¥0 |
| **`WILD-02`** | 睡眠编译策略 (Task-JIT) | `490aa131` / 剑走偏锋 | ⚡性能与系统 | **④彻底止损(已停投卡)** | ⛔ SAC已判出局冻结 — 全仓0脚本0 JSON，仅4份MD | 无代码无JSON，同16mm扰动两表写85.6% vs 57.3%矛盾，所谓Adaptive 100%是100%唤醒原教师模型 **→ 修复**：已冻结停卡 | ¥0 |
| **`WILD-03`** | Anti-Demo 故意搞砸教学 | `490aa131` / 剑走偏锋 | 🤏接触与控制 | **④彻底止损(吸收进VAL-01)** | ⛔ 科学止损 (FALS-08) — 真3D Square 50-Demo: 40专家+10失败 31.2% 惨输 50专家 43.8%(-12.6pp) | 高维无符号排斥推入死区，完美佐证VAL-01需有向恢复导数 **→ 修复**：直接作为VAL-01反事实消融引用 | ¥0 |
| **`WILD-04`** | 1-Bit 物理回声探针 (Micro-Poke) | `490aa131` / 剑走偏锋 | 🤏接触与控制 | **④彻底止损(已停投卡)** | ⛔ SAC已判出局冻结 — 5-Seed主表实为Ours/force_bc比值包装 | 无机械臂gravity=0 0 0浮块玩具，源码L262/L316给自家偷喂近真值槽位与私有occ_std，3/4域仍输force_bc_passive **→ 修复**：已冻结停卡 | ¥0 |
| **`WILD-05`** | 刻意闭眼与降质控制 (Blind-Pulse) | `490aa131` / 剑走偏锋 | 👁️视觉与感知 | **④彻底止损** | ⛔ SAC已判出局冻结 — 玩具到达任务 5%→27.3%，0 JSON | 高危FALS-01弱玩具假阳性，0 JSON **→ 修复**：已冻结停卡 | ¥0 |
| **`WILD-06`** | 桌面即显存 (Workspace-as-RAM) | `490aa131` / 剑走偏锋 | 🧠记忆与长程 | **④彻底止损(已停投卡)** | ⛔ SAC已判出局冻结 — 72.2%/65.6%主表无生成脚本，吸盘版N=12仅13.3% | 源码L467硬编码do_physical_write=(arch=='workspace_ram')，公然只准自家搬方块改题 **→ 修复**：已冻结停卡 | ¥0 |
| **`WILD-07`** | 气象同化遮挡-触觉闭环 (ForcingDAS) | `490aa131` / 剑走偏锋 | 👁️视觉与感知 | **④彻底止损** | ⛔ SAC已判出局冻结 — occ=0.90强遮挡 44.8% 惨输 EKF 69.2%，过力违规36.3% vs EKF 0% | 最需发力的强遮挡区大败经典EKF **→ 修复**：已冻结停卡 | ¥0 |
| **`WILD-08`** | FlexiCache VLA (稳定性画像KV卸载) | `490aa131` / 剑走偏锋 | ⚡性能与系统 | **③本轮冻结(已停投卡)** | ⛔ P59完工(静态57.5% vs 随机30.8%，但+QFetch全100%)；已取消P68冻结 — P59 3B@9.1K: 静态波动层57.5% vs 随机30.8%(+26.7pp)，但+QFetch后随机=最稳=波动=100% | 与MLSys'26 FlexiCache零方法增量；开QFetch后选层零增量；4K/8K覆写0.0%；无真实具身闭环 **→ 修复**：已取消P68彻底停卡 | ¥0增量 |
| **`WILD-09`** | CTMC 离散流 × Prophet 变步频 | `490aa131` / 剑走偏锋 | 🌀噪声与流场 | **④彻底止损(吸收进VLA-06)** | ⛔ 19s极速证伪 (FALS-06) — 离散32.4%腰斩于连续66.3%，自由空间4.11 NFE > 接触区2.29 NFE倒挂 | FALS-06 反面实证 **→ 修复**：一句写入VLA-06 Related Work | ¥0 |
| **`REF-01`** | 离线评估流形法向恢复力盲区 (源头→VAL-01) | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③合并→VAL-01** | ✅ 已晋级 VAL-01 — 见 VAL-01 | 与VAL-01去重 **→ 修复**：合并审核 | ¥0 |
| **`REF-02`** | 潜噪声雅可比瓶颈坍缩 (源头→VAL-02) | `f0685bf4` / 参考池 | 🌀噪声与流场 | **④随VAL-02止损** | ⛔ 随 VAL-02 止损 — 见 VAL-02 | 真3D SAC已证伪 **→ 修复**：无 | ¥0 |
| **`REF-03`** | Flow Matching少步离散夹爪-连续位姿频谱失步 | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③冻结(吸收进VLA-06)** | 🔁 查新撞FAFM降级 — 0代码0数据 | FAFM/TP-Flow已切入，单开易撞Incremental **→ 修复**：并入VLA-06讨论 | ¥0 |
| **`REF-04`** | 物理非对称不可逆悬崖与风险中性BC | `f0685bf4` / 参考池 | 🤏接触与控制 | **③冻结(吸收进VAL-01)** | 🟢 理论储备 — 0代码0数据(派生WILD-03已证伪无向排斥) | 暂无Pilot **→ 修复**：写入VAL-01讨论 | ¥0 |
| **`REF-05`** | 动作分块与底层PD/阻抗刚度-视域共振 | `f0685bf4` / 参考池 | 🤏接触与控制 | **③冻结(吸收进VLA-02)** | 🟡 工程储备 — 0代码0数据 | 偏真机底层工程 **→ 修复**：写入VLA-02 Future Work | ¥0 |
| **`REF-06`** | 视频/潜空间世界模型接触物理幻觉 | `f0685bf4` / 参考池 | 🛡️安全与评测 | **④彻底止损(红海)** | ⛔ 红海淘汰 — 0代码0数据 | WorldPhy/WorldEval/World Models Dream of Success(2610.09134)已扎堆 **→ 修复**：果断放弃 | ¥0 |
| **`REF-07`** | 双臂协同非对称相位漂移与单臂锁死 | `f0685bf4` / 参考池 | 🤏接触与控制 | **③冻结(吸收进VLA-02)** | 🔁 查新撞PACE需改口 — 0代码0数据 | PACE已占运动学相位 **→ 修复**：写入VLA-02 Future Work | ¥0 |
| **`REF-08`** | 稀疏RL切向过探索与法向零探索错位 | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③本轮冻结** | 🟡 储备冻结 — 0代码0数据 | 宿主VAL-02 3D已败 **→ 修复**：搁置 | ¥0 |
| **`REF-09`** | 跨任务混合训练隐性视觉前缀相位干涉 | `f0685bf4` / 参考池 | 👁️视觉与感知 | **③本轮冻结** | ⚪ 储备未启动 — 0代码0数据 | 未完成查新且属高危视觉板块 **→ 修复**：本轮不动 | ¥0 |
| **`REF-10`** | 历史动作初始化流匹配(A2A)接触回撤惰性死锁 | `f0685bf4` / 参考池 | 🌀噪声与流场 | **③本轮冻结(吸收进VLA-06)** | 🟢 高潜储备 — 0代码0数据 | 切口极准但距ICML仅34天来不及双基座 **→ 修复**：先写进VLA-06 Related Work对比 | ¥0 |
