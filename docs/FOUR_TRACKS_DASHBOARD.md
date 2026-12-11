# 具身智能 VLA AutoResearch 五线总控看板与实战经验沉淀

> **最后更新**：2026-12-12 03:36 CST（已与唯一事实源 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json) 及 SAC 终审治理结论严格对齐）  
> **数值与硬件铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；**授权硬件严格限定为 `l40s-1`（NVIDIA L40S 48GB，统一走 `/workspace/auto_queue` 零空转独占队列）与 Google Colab Pro+（NVIDIA L4 22.5GB），严禁占用任何 4090 / 5090**。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`。

---

## 一、2027 顶会投稿接力路线图（严格限定 3 篇 SAC 终审绿灯封版）

| 波次 | 目标会议 | 截稿节点 | 主攻方向与当前核实状态 |
|---|---|---|---|
| **第一波（1 月 · Main）** | **ICML 2027 Main Track** | 摘要 2027-01-14 / 全文 2027-01-22 | **🔒 SAC 终审绿灯封版（2 篇 Main 只读保护区）**：<br>① **Idea ⑥ `One Step Is Better Than Ten`**（`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`，720 对 3-Seed `K2_zero 86.94%` vs `K10 80.56%`, `+6.39 pp, p=1.64×10⁻⁵`）；<br>② **Idea ② `Ada-RTC / Flow-Stitch`**（`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`，L40S FP32 公平 `Online-d PI-RTC` `starv=0` 等权 `n=240`：`20Hz 72.1%` vs `PI-RTC 30.8% (+41.3 pp)` & `Vanilla 62.1% (+10.0 pp)`；`10Hz 79.2%` vs `PI-RTC 60.4% (+18.8 pp)` & `Vanilla 72.1% (+7.1 pp)`）。 |
| **第一波（1 月 · Position）** | **ICML 2027 Position Track** | 摘要 2027-01-14 / 全文 2027-01-22 | **🔒 SAC 终审绿灯封版（0-GPU 只读保护区）**：**`BENCH-01 Position`**（`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`，8 套官方 arXiv 源码法医审计；已剥离证伪的 DAFC 探针方法线与不显著 `n=10 OLS w_Prec`）。 |
| **第二波（3 月）** | **IROS 2027** | 2027-03-01 *(PaperPlaza)* | **⛔ `L0 终局证伪止损`（全仓 `L3` 悬案归零）**：Idea ③ `TV-SCP` 经 `P82 v2`（490 局 $\pi_{0.5}$ FP32）实测，物理扰动集 `60.0% vs Vanilla 58.0% (+2.0 pp, 5W/4L, p=1.000)`、干净集 `94.0% < Vanilla 98.0% (-4.0 pp)`，触犯 Veto 2 & Veto 4 正式止损归档 `FALS-20`。 |
| **第三波（Wave 2）** | **CoRL / ICCV / RSS 2027** | 2027 Q2 | **⛔ 前沿三线全部排雷清零（`L4=0`）**：`FRONTIER-01 (P74)`、`FRONTIER-02 (P80)`、`FRONTIER-03 (P81)` 均已通过低成本预注册实测诚实证伪止损（零续训算力浪费），后续新题严格经 `Veto 1–4` 筛选后再开卡。 |

---

## 二、六条 VLA 方向全景战绩与算力台账（对齐 SAC 终审口径）

| 方向 | 归档与论文资产 | 监控 HTML（`Report-Transit`） | 最新核实硬实测战绩 | 最终定级（SAC 口径） | 实际算力与经费 |
|---|---|---|---|---|---|
| **Idea ⑥ `One Step Is Better Than Ten`**<br>流匹配 VLA 少步 Tweedie 期望、高维壳层几何与多模态相变 | [`main.pdf`](../ideas/idea06_flow_tts/manuscript_icml2027/main.pdf) *(只读封版 `5dcf711`)*<br>[`results/`](../ideas/idea06_flow_tts/results/) | `autoresearch-idea06-onestep-flow-vla-2026-12-10.html` | • **720 对双基座 3-Seed (`seeds={7,42,123}`, FP32)**：`K2_zero 86.94% (626/720, +6.39 pp vs K10 80.56%, p=1.64×10⁻⁵, 80-task CI [+2.78, +10.14] pp)`；`K1_mean8 86.53% (p=1.92×10⁻⁴)`、`K1_rand 86.25% (p=3.87×10⁻⁴)`；`SmolVLA K2_zero 77.50%` vs `K1_zero 71.11% (+6.39 pp)`；`π0.5 K2_zero 96.39% (347/360)` 实现 `5×` 步数压缩。<br>• 官方 `icml2026.sty` 7.0 页正文 PDF 通过 SAC 终审锁版（4 P0 + 5 P1 + 3 P2 全清）。 | **🔒 L5 · ICML 2027 Main SAC 终审绿灯封版 (#1)** | 实耗 `14.5h L40S + 9h Colab L4` ≈ **¥60.3**（0 用 4090） |
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`main.pdf`](../ideas/idea02_adartc/manuscript_icml2027_official/main.pdf) *(只读封版 `77d7f31`)*<br>[`results_p71_audit/`](../ideas/idea02_adartc/results_p71_audit/) | `autoresearch-idea02-ada-rtc-2026-12-08.html` | • **全面替换为 L40S FP32 公平 `Online-d PI-RTC` `starv=0` 全 4/4 套件等权 `n=240` (2,010 局)**（已废弃旧版 `Static-d` / `n=280` 口径）：<br>• **真实物理 20 Hz**：Ours **`72.1%`** vs Fair `Online-d PI-RTC 30.8% (+41.3 pp, p=1.08×10⁻²², CI [+33.3, +49.2])`、vs `Vanilla 62.1% (+10.0 pp, p=3.16×10⁻³)`。<br>• **模拟 10 Hz**：Ours **`79.2%`** vs Fair `Online-d PI-RTC 60.4% (+18.8 pp, p=3.74×10⁻⁸)`、vs `Vanilla 72.1% (+7.1 pp, p=0.024)`。<br>• 官方 `icml2026.sty` 7.5 页正文 PDF 通过 SAC 终审锁版（0 P0 / 0 P1）。 | **🔒 L5 · ICML 2027 Main SAC 终审绿灯封版 (#3)** | 总计约 **~¥20**（含 P71/P75/P76 公平重跑验真） |
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`p82_tvscp_disturb_pi05.json`](../ideas/idea03_tvscp/results_p82/p82_tvscp_disturb_pi05.json)<br>[`SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` | • **`P82 v2` 终局证伪（490 局 $\pi_{0.5}$ FP32，SAC 逐局盲核 `STOP_FALSIFIED_L0`）**：留出干净集 (`n=50`) `SR 94.0% < Vanilla 98.0% (-4.0 pp)`；留出物理扰动集 (`n=50`) `TV-SCP 60.0%` 对比公平 `Vanilla 58.0%` 仅 **`+2.0 pp`（`5W/4L, exact McNemar p=1.000`）**，3.3B $\pi_{0.5}$ 原生视觉闭环已自愈 `72%` 滑脱，触犯 Veto 2 & Veto 4 正式止损。 | **⛔ L0 · 终局证伪止损 (`FALS-20`)** | 已结清（停止全部后续投入） |
| **Idea ⑤ `Proprio-Heal / PIT`**<br>跨架构本体劫持二分律与 64-Token 视觉瓶颈 | [`SUMMARY.md`](../ideas/idea05_proprio_heal/SUMMARY.md) | `autoresearch-idea05-proprio-heal-2026-12-09.html` | • 600 eps 实锤跨架构二分律（`SmolVLA -32.4 pp` vs `π0.5` 原生免疫）与 64-Token 冻结视觉信息瓶颈，无强基座迁移价值。 | **⛔ L0 · 科学止损结题** | ~4.2 卡时（~¥5.8） |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调 2D 单应性视角纠偏 | [`SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` | • 1,850 eps 实锤双边界失效：`π0.5 Spatial -20.83 pp (p=4.13×10⁻⁵)` + `SmolVLA Object` 0.26 px 对齐反跌 `-32.22 pp (p=1.31×10⁻⁷)`。 | **⛔ L0 · 科学止损结题 (`FALS-01/03`)** | ~7.16 卡时（~¥9.9） |
| **Idea ① `Ada-VFG`**<br>反事实视觉-语言 CFG 纠偏 | [`SUMMARY.md`](../ideas/idea01_adavfg/SUMMARY.md) | `autoresearch-idea01-vla-cf-adavfg-2026-12-08.html` | • 990 eps 实锤双向 VLM KV 泄漏 `98.2% (25.5×)` 与 `π0.5 RAMEKIN` 180/180 零支撑天花板。 | **⛔ L0 · 科学止损结题 (`FALS-02`)** | ~3.8 卡时（~¥5.2） |

---

## 三、同期并行探索线真实收口记录（去夸大、全透明）

- **🔒 ICML 2027 Position Track 绿灯封版**：`BENCH-01 Position`（`commit 7a67d0a`，0-GPU 8 套官方源码审计）；同步记录其 DAFC 低摩擦探针方法线已在 `P69 (N=20)` 实测证伪止损。
- **🟡 熔断暂停 / 冻结储备**：`VAL-01`（P72 `Can` 真 RGB 外力脉冲 `+0.84 pp` 未达 `+7 pp` 门禁且 `EEF40N -10 pp`，已熔断停卡并砍除 `DRG` 选模线）、`RUA-03`（冻结储备，待修清基线键名 Bug）。
- **⛔ 诚实证伪 / 无效实验冻结（22/35 全员停卡沉底，L4=0 / L3=0 终局清盘）**：
  - `VLA-03 (TV-SCP P82 v2)`（490 局 $\pi_{0.5}$ 终检：扰动集 `60.0% vs Vanilla 58.0% (+2.0 pp, p=1.000)`、干净集 `94.0% < 98.0%`，触犯 Veto 2 & Veto 4 正式止损，详见 `FALS-20`）；
  - `FRONTIER-03 (VLARL-01)`（`P81` 44 分钟零训练排雷：`RLinf-Pi05-PPO` 在官方 `LIBERO-CF` 上 `F.Succ 43.3% → 50.0% (+6.67 pp, p=0.289)` 方向与语义剥离假说相反，零续训浪费，详见 `FALS-19`）；
  - `FRONTIER-02 (GEO-01)`（`P80` 公开 16 项 LIBERO × 6 架构自证伪：Veto 1 缓存 $z(0)$ 同义反复、静态绝对误差 `289–505 mm` 压倒时间漂移、`shadow_on/off < 0.03 mm` 证伪阴影假说、零特权闭环 `5.56% vs 16.67%`，详见 `FALS-18`）；
  - `RUA-02`（`P78/P79` 零特权真 RGB-D 双基座终检：`Qwen3-4B 40.7%` / `Qwen3-8B 63.9%` 显著落后于 0-LLM `analytic_orth_oracle 89.8%` 与 `fixed_orth_2_view 83.3%`）；
  - `FRONTIER-01 (RUA-04)`（`P74` `cei_ours 22.22%` vs `full_history 19.44% (+2.78 pp < +12 pp)`，且被 `stateless 36.11%` 反超）；
  - `WILD-01~09` 全员冻结（含纯文本冒充 VLA、0 JSON 矛盾、零重力偷喂特权、硬编码改题、强遮挡输 EKF、开 QFetch 后选层 0 增量等法医审计问题，详见 [`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md)）；
  - `VAL-02`（真 3D SAC 垫底）、`RUA-01`（P58 开思考反跌 `-29.2 pp`）、`BENCH-02`（P49 双基座无增益）。
