# 具身智能 VLA AutoResearch 五线总控看板与实战经验沉淀

> **最后更新**：2026-12-10 17:16 CST  
> **数值与硬件铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；**当前硬件约束：全部新实验严格仅使用 `l40s-1`（NVIDIA L40S 48GB，统一走 `/workspace/auto_queue` 零空转队列）与 Google Colab（NVIDIA L4 22.5GB），4090/5090 完全空出给其他实验**；所有长作业同步登记本地 GPU 管理台。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`（避开摩尔线程 S4000）。

---

## 一、2027 顶会投稿接力路线图（双王牌 100% 封箱 + 第 3 支新赛道已起飞）

| 波次 | 目标会议 | 截稿节点 | 主攻方向与当前状态 |
|---|---|---|---|
| **第一波（1 月）** | **ICML 2027** | 摘要 2027-01-14 / 全文 2027-01-22 | **✅ 100% 实验封箱 & 零警告定稿 PDF + 法医级审计就绪：Idea ② `Ada-RTC / Flow-Stitch`**（78 JSON / 2,456 eps · 仅 ~9.8 卡时 ¥13.5：`main.pdf` 9 页含 2 页定理附录，0 Error / 0 Warning / 0 Overfull，全 P0/P1 审计清零 + 8 大 Rebuttal 攻防清单） |
| **第二波（3 月）** | **IROS 2027** | 2027-03-01 *(PaperPlaza 非 OpenReview)* | **✅ 100% 双基座大满贯封箱 & 零警告定稿 PDF + 法医级审计就绪：Idea ③ `TV-SCP / Conformal-Recovery`**（SmolVLA 4/4 + `π0.5 3.3B LIBERO-10` · 仅 ~8.3 卡时 ¥11.5：`main.pdf` 8 页含 2 页定理附录，0 Error / 0 Warning / 0 Overfull，全 P0/P1 审计清零 + 8 大 Rebuttal 攻防清单） |
| **第三波（5–6 月）** | **NeurIPS 2027 / CoRL 2027** | 5 月中下旬 / 5 月底–6 月初 | ① 承接 Idea ③ 双基座升格版冲 NeurIPS 2027；<br>② **🔥 第 3 支强 GO 王牌升级冲刺：Idea ⑥ `One Step Is Better Than Ten`**（零训练 1 步 Tweedie 期望 + 高维高斯壳层 OOD + 多模态相变与零训练 `Adaptive-K`：双基座 8/8 全 LIBERO 280 对 CRN **`86.79% vs 77.50% (+9.29 pp, p=0.00086***)`** + `π0.5 K1_zero 93.3% / K3 96.7%` + `SmolVLA K1_mean8 66.7% (+16.7 pp)` + 定理 3 `Adaptive-K 75.07%` 双杀，L40S 零空转队列 `P42–P45` 全速封箱中） |

---

## 二、五条 VLA 方向全景战绩与算力台账

| 方向 | 归档与论文资产 | 监控 HTML（`Report-Transit`） | 最新核实硬实测战绩 | 最终定级 | 实际算力与经费（4090 ¥1.38/h 口径） |
|---|---|---|---|---|---|
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`SUMMARY.md`](../ideas/idea02_adartc/SUMMARY.md)<br>[`main.pdf`](../ideas/idea02_adartc/manuscript_icml2027/main.pdf)<br>[`AUDIT & REBUTTAL`](../ideas/idea02_adartc/manuscript_icml2027/SUBMISSION_AUDIT_AND_REBUTTAL.md) | `autoresearch-idea02-ada-rtc-2026-12-08.html` *(v2.2 ICML 封箱终版)* | • **10 Hz 4/4 大满贯 (`n=280`)**：Ours **`76.43%`** 暴赢 PI-RTC `50.71% (+25.71 pp, p=1.87×10⁻¹²)`、暴赢 TE `51.79% (+24.64 pp, p=8.22×10⁻¹³)`，边界抖动 `-63.3%~-81.4%`。<br>• **20 Hz 悬崖 (`n=60`)**：`π0.5 PI-RTC 0.0%` 归零、`SmolVLA PI-RTC 30.0%`，双基座合并 Ours **`48.33%`** 暴赢 PI-RTC **`+33.33 pp (p=0.00054)`**。<br>• **3-Seed (`n=180`)**：`π0.5 86.7±6.7% (+55.6 pp vs PI-RTC)` + `SmolVLA 63.3±3.3% (+14.4 pp, 3/3 全胜)`，合并 **`75.00% (+35.00 pp, p=1.29×10⁻¹²)`**。<br>• **法医级数字审计全清零 + 9 页零警告 PDF 编通**。 | **🏆 ICML 2027 封箱王牌（100% Ready）** | **~9.8 卡时（4090 ~¥13.5 / 自有 5090 ¥0）**，仅为原预算 ¥65–130 的 1/6 |
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md)<br>[`main.pdf`](../ideas/idea03_tvscp/manuscript_iros2027/main.pdf)<br>[`AUDIT & REBUTTAL`](../ideas/idea03_tvscp/manuscript_iros2027/SUBMISSION_AUDIT_AND_REBUTTAL.md) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` *(v3.0 双基座大满贯终版)* | • **SmolVLA 4/4**：离线 0 ms 均值 **`AUROC 0.9940`**（`Object 1.0000`）、4/4 严守 `FPR ≤ 10%`（`4.75%` vs Frame-CP `38.24%`）、LOTO `0.974`；160 eps CRN **`Two-Tier 74.38%`** 暴赢 Static `+15.00 pp (p=0.00054)` 与 Early-Stop `+12.50 pp (p=0.0022)`，省 `63.8%` BoN，`Goal` 反超 `1.92× Always-BoN +7.5 pp`。<br>• **`π0.5 (3.3B)` `LIBERO-10`**：离线 0 ms **`AUROC 0.9599 / AUPRC 0.8777 (+12.9 pp vs SAFE)`**、4/4 全档严守 FWER、LOTO `7.2%` vs SAFE `100%`；闭环 **`Early-Stop 92.5%` 0 误杀省步 `-4.2%`**、`Static` `87.5%` 狂误触拖慢 `+21.9%`、**`Always-BoN (1.69×)` 反跌 `-7.5 pp` 至 `85.0%`**。<br>• **法医级数字审计全清零 + 8 页零警告 PDF 编通**。 | **🏆 IROS & NeurIPS 2027 双料封箱王牌（100% Ready）** | **~8.3 卡时（4090 ~¥11.5 / 自有 5090 ¥0）**，仅为原预算 ¥70–150 的 1/8 |
| **Idea ⑥ `One Step Is Better Than Ten`** *(原 `Flow-TTS` 跃迁升级)*<br>流匹配 VLA 1 步 Tweedie 期望、高维壳层几何与多模态相变 | [`l40s_kstep_tweedie_discovery.py`](../ideas/idea06_flow_tts/l40s_kstep_tweedie_discovery.py)<br>[`exp_whitebox_tweedie_audit.py`](../ideas/idea06_flow_tts/exp_whitebox_tweedie_audit.py)<br>[`exp_multimodal_phase_boundary.py`](../ideas/idea06_flow_tts/exp_multimodal_phase_boundary.py)<br>[`l40s_3seed_zero_vs_ten.py`](../ideas/idea06_flow_tts/l40s_3seed_zero_vs_ten.py) | `autoresearch-idea06-onestep-flow-vla-2026-12-10.html` *(v1.0 暖白视觉复检通过)* | • **双基座 8/8 官方全 LIBERO（280 对 CRN / 2,240 eps，L40S 48GB FP32）**：零训练 1 步直出 **`86.79% (243/280)`** 暴赢 10 步 Vanilla **`77.50% (217/280, +9.29 pp, +42/-16, p=0.00086***)`**，8/8 全胜或满分持平（`π0.5`: `97.50% vs 94.17%` 失误 `-57%`；`SmolVLA-v1`: `78.75% vs 65.00% +13.75 pp`），快 `1.7–2.4×`（较 8× BoN 快 `3–4×`）。<br>• **`LIBERO-10` 步数曲线与高维壳层发现**：`π0.5` `K1_zero 93.3% / K3 96.7% (29/30)` 全面胜 `K10/K20 86.7%`；`SmolVLA-v1` 在原点 `K1_zero` 暴露壳层 OOD (`46.7%`)，壳层 1-NFE 批均值 **`K1_mean8 66.7% (+16.7 pp vs K10 50.0%)`** 且快 `2.1×`。<br>• **定理 3 2D 多模态相图（5 Seeds）**：零训练 `Adaptive-K` 单模态 `100.0%`、绕障 100% 召回、混合场景 **`75.07%`** 双杀 `K10 (69.53%)` 与 `K1_zero (50.47%)`（切换率 `49.53%`）。<br>• **零空转队列全速收口中**：`P42/P43`（双基座 4/4 K-Step）→ `P44`（白盒定理 1/2 + 半径扫描 + 纯单进程延迟）→ `P45`（3-Seed 4 套件配对封箱）。 | **🔥 强 GO 第 3 支王牌（目标 NeurIPS / CoRL 2027，同步备选 ICML）** | 已实耗 **~9.5 L40S 卡时（~¥26）+ Colab L4 CU**；总封箱预算 **¥56–98（0 用 4090）** |
| **Idea ⑤ `Proprio-Heal / PIT`**<br>跨架构本体劫持二分律与 64-Token 视觉瓶颈 | [`SUMMARY.md`](../ideas/idea05_proprio_heal/SUMMARY.md) | `autoresearch-idea05-proprio-heal-2026-12-09.html` *(v2.0 科学止损诊断终版)* | • 7 轮完整实验实锤 600 eps 跨架构二分律（`SmolVLA -32.4 pp` vs `π0.5` 双套件免疫）、9 通道白盒灵敏度（`Grip 12.1× Z`）与 **64-Token 冻结视觉信息瓶颈**（`LoRA-PIT v2` 未见 `clean` 挽回至 `55%`、但 `pos_8cm 5%` / `grip_closed 10%`）。 | **⏸️ 科学止损结题** | **~4.2 卡时（4090 ~¥5.8）**，果断省下 ¥35–65 |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调视角偏移纠偏 | [`SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` *(v2.3 科学止损诊断版)* | • 1,850 eps 完整闭环实锤「2D 单应性双边界失效定理」：`π0.5 Spatial -20.83 pp (p=4.13×10⁻⁵)` + `SmolVLA Object 0.26 px 亚像素对齐反跌 -32.22 pp (p=1.31×10⁻⁷)`。 | **⏸️ 科学止损结题** | **~7.16 卡时（4090 ~¥9.9）**，果断省下 ¥115–230 |
| **Idea ① `Ada-VFG`**<br>反事实视觉-语言纠偏 | [`SUMMARY.md`](../ideas/idea01_adavfg/SUMMARY.md) | `autoresearch-idea01-vla-cf-adavfg-2026-12-08.html` *(v6.0 结题分析终版)* | • 990 eps 跨基座实锤双向 VLM KV 泄漏 `25.5×`、`State:`/RoPE Bug 与纯免训练 CFG 流形支撑天花板。 | **⏸️ 科学止损结题** | **~3.8 卡时（4090 ~¥5.2）** |

---

## 三、全周期实战总结与成本奇迹

- **六线总实耗仅 `~34.3 卡时`（4090 外部口径 `~¥47.3` / 自有双 RTX 5090 实付 `¥0`）**，通过快速跨基座压测 + 法医级数字审计 + 果断科学止损，已 **100% 封箱两篇零误差零警告顶会定稿论文（ICML 2027 + IROS/NeurIPS 2027，附全套 Rebuttal 攻防清单）**，并已在新赛道 **Idea ⑥ `Flow-TTS`** 首波 320 eps 实测拿到 **`+30.0 pp (p=0.0075)`** 与 **`+22.5 pp (p=0.0352)`** 双向因果实锤，正全速推进 `SmolVLA Object+LIBERO-10` 与 `π0.5 (3.3B) LIBERO-10` 动态 OT 跨基座大考！
