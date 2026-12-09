# 具身智能 VLA AutoResearch 五线总控看板与实战经验沉淀

> **最后更新**：2026-12-10 00:51 CST  
> **数值与实验铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；单 Idea 同时最多占 2 个实验，双 RTX 5090（`4090_first_use` & `qianlei-2`）长作业统一走 `qll_gpu_queue.py`（≥3B 模型显存配额 `--vram_gb 28` + 单进程常驻防并发 OOM）并同步登记本地 GPU 管理台。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`（避开摩尔线程 S4000）。

---

## 一、2027 顶会投稿接力路线图（双王牌 100% 封箱 + 第 3 支新赛道已起飞）

| 波次 | 目标会议 | 截稿节点 | 主攻方向与当前状态 |
|---|---|---|---|
| **第一波（1 月）** | **ICML 2027** | 摘要 2027-01-14 / 全文 2027-01-22 | **✅ 100% 实验封箱 & 零警告定稿 PDF + 法医级审计就绪：Idea ② `Ada-RTC / Flow-Stitch`**（78 JSON / 2,456 eps · 仅 ~9.8 卡时 ¥13.5：`main.pdf` 9 页含 2 页定理附录，0 Error / 0 Warning / 0 Overfull，全 P0/P1 审计清零 + 8 大 Rebuttal 攻防清单） |
| **第二波（3 月）** | **IROS 2027** | 2027-03-01 *(PaperPlaza 非 OpenReview)* | **✅ 100% 双基座大满贯封箱 & 零警告定稿 PDF + 法医级审计就绪：Idea ③ `TV-SCP / Conformal-Recovery`**（SmolVLA 4/4 + `π0.5 3.3B LIBERO-10` · 仅 ~8.3 卡时 ¥11.5：`main.pdf` 8 页含 2 页定理附录，0 Error / 0 Warning / 0 Overfull，全 P0/P1 审计清零 + 8 大 Rebuttal 攻防清单） |
| **第三波（5–6 月）** | **NeurIPS 2027 / CoRL 2027** | 5 月中下旬 / 5 月底–6 月初 | ① 承接 Idea ③ 双基座升格版冲 NeurIPS 2027；<br>② **🚀 新孵化第 3 支免训练强候选：Idea ⑥ `Flow-TTS`**（开箱即用 Flow-VLA 零训练免验证器流几何测试时缩放，直击 `8× Medoid` 在 `π0.5 (-7.5 pp)` 与 `Goal (-5.0 pp)` 系统性掉点痛点，8 路正反因果 Pilot 正在 `qianlei-2` 运行中） |

---

## 二、五条 VLA 方向全景战绩与算力台账

| 方向 | 归档与论文资产 | 监控 HTML（`Report-Transit`） | 最新核实硬实测战绩 | 最终定级 | 实际算力与经费（4090 ¥1.38/h 口径） |
|---|---|---|---|---|---|
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`SUMMARY.md`](../ideas/idea02_adartc/SUMMARY.md)<br>[`main.pdf`](../ideas/idea02_adartc/manuscript_icml2027/main.pdf)<br>[`AUDIT & REBUTTAL`](../ideas/idea02_adartc/manuscript_icml2027/SUBMISSION_AUDIT_AND_REBUTTAL.md) | `autoresearch-idea02-ada-rtc-2026-12-08.html` *(v2.2 ICML 封箱终版)* | • **10 Hz 4/4 大满贯 (`n=280`)**：Ours **`76.43%`** 暴赢 PI-RTC `50.71% (+25.71 pp, p=1.87×10⁻¹²)`、暴赢 TE `51.79% (+24.64 pp, p=8.22×10⁻¹³)`，边界抖动 `-63.3%~-81.4%`。<br>• **20 Hz 悬崖 (`n=60`)**：`π0.5 PI-RTC 0.0%` 归零、`SmolVLA PI-RTC 30.0%`，双基座合并 Ours **`48.33%`** 暴赢 PI-RTC **`+33.33 pp (p=0.00054)`**。<br>• **3-Seed (`n=180`)**：`π0.5 86.7±6.7% (+55.6 pp vs PI-RTC)` + `SmolVLA 63.3±3.3% (+14.4 pp, 3/3 全胜)`，合并 **`75.00% (+35.00 pp, p=1.29×10⁻¹²)`**。<br>• **法医级数字审计全清零 + 9 页零警告 PDF 编通**。 | **🏆 ICML 2027 封箱王牌（100% Ready）** | **~9.8 卡时（4090 ~¥13.5 / 自有 5090 ¥0）**，仅为原预算 ¥65–130 的 1/6 |
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md)<br>[`main.pdf`](../ideas/idea03_tvscp/manuscript_iros2027/main.pdf)<br>[`AUDIT & REBUTTAL`](../ideas/idea03_tvscp/manuscript_iros2027/SUBMISSION_AUDIT_AND_REBUTTAL.md) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` *(v3.0 双基座大满贯终版)* | • **SmolVLA 4/4**：离线 0 ms 均值 **`AUROC 0.9940`**（`Object 1.0000`）、4/4 严守 `FPR ≤ 10%`（`4.75%` vs Frame-CP `38.24%`）、LOTO `0.974`；160 eps CRN **`Two-Tier 74.38%`** 暴赢 Static `+15.00 pp (p=0.00054)` 与 Early-Stop `+12.50 pp (p=0.0022)`，省 `63.8%` BoN，`Goal` 反超 `1.92× Always-BoN +7.5 pp`。<br>• **`π0.5 (3.3B)` `LIBERO-10`**：离线 0 ms **`AUROC 0.9599 / AUPRC 0.8777 (+12.9 pp vs SAFE)`**、4/4 全档严守 FWER、LOTO `7.2%` vs SAFE `100%`；闭环 **`Early-Stop 92.5%` 0 误杀省步 `-4.2%`**、`Static` `87.5%` 狂误触拖慢 `+21.9%`、**`Always-BoN (1.69×)` 反跌 `-7.5 pp` 至 `85.0%`**。<br>• **法医级数字审计全清零 + 8 页零警告 PDF 编通**。 | **🏆 IROS & NeurIPS 2027 双料封箱王牌（100% Ready）** | **~8.3 卡时（4090 ~¥11.5 / 自有 5090 ¥0）**，仅为原预算 ¥70–150 的 1/8 |
| **Idea ⑥ `Flow-TTS`**<br>零训练免验证器动态 OT 流几何测试时缩放 | [`pilot_flow_tts.py`](../ideas/idea06_flow_tts/pilot_flow_tts.py)<br>[`pilot_smolvla_ot_wave2.py`](../ideas/idea06_flow_tts/pilot_smolvla_ot_wave2.py)<br>[`pilot_pi05_flow_tts.py`](../ideas/idea06_flow_tts/pilot_pi05_flow_tts.py) | *(Wave 2 + `π0.5` 双基座确认后立即建暖白监控页)* | • **SmolVLA `Spatial + Goal` 首波（320 eps CRN，严格 FP32）已落盘**：纯单粒子 **`straight_min` 合并 `77.5%`（`+30.0 pp vs Vanilla 47.5%`, $p=0.0075^{**}$）**，在 `Goal` 达 **`85.0%`** 暴赢 `medoid_bon 70.0% (+15.0 pp)` 与 ICLR'25 `bid_coh 75.0% (+10.0 pp)`；反向因果对照 **`straight_min` vs `straight_max` 净差 `+22.5 pp (+12/-3, p=0.0352^*)`**；共享 KV 批推理延迟仅 `+18 ms (+5.9%)`。<br>• **Wave 2 & 跨基座正在推进**：`qianlei-2` MPS 槽 2 正在运行 `SmolVLA` `Object + LIBERO-10` 8 法（新增 Benamou–Brenier `ot_energy_min` 与零超参保模态 `ot_basin_mean`），`#1` 预排 `π0.5 (3.3B) LIBERO-10` 同口径 8 法对照。 | **🔥 强候选推进中（目标 NeurIPS / CoRL 2027）** | 已实耗 **~0.9 卡时（4090 ~¥1.2）**；全量双基座预算 10–14 卡时（¥14–¥20） |
| **Idea ⑤ `Proprio-Heal / PIT`**<br>跨架构本体劫持二分律与 64-Token 视觉瓶颈 | [`SUMMARY.md`](../ideas/idea05_proprio_heal/SUMMARY.md) | `autoresearch-idea05-proprio-heal-2026-12-09.html` *(v2.0 科学止损诊断终版)* | • 7 轮完整实验实锤 600 eps 跨架构二分律（`SmolVLA -32.4 pp` vs `π0.5` 双套件免疫）、9 通道白盒灵敏度（`Grip 12.1× Z`）与 **64-Token 冻结视觉信息瓶颈**（`LoRA-PIT v2` 未见 `clean` 挽回至 `55%`、但 `pos_8cm 5%` / `grip_closed 10%`）。 | **⏸️ 科学止损结题** | **~4.2 卡时（4090 ~¥5.8）**，果断省下 ¥35–65 |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调视角偏移纠偏 | [`SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` *(v2.3 科学止损诊断版)* | • 1,850 eps 完整闭环实锤「2D 单应性双边界失效定理」：`π0.5 Spatial -20.83 pp (p=4.13×10⁻⁵)` + `SmolVLA Object 0.26 px 亚像素对齐反跌 -32.22 pp (p=1.31×10⁻⁷)`。 | **⏸️ 科学止损结题** | **~7.16 卡时（4090 ~¥9.9）**，果断省下 ¥115–230 |
| **Idea ① `Ada-VFG`**<br>反事实视觉-语言纠偏 | [`SUMMARY.md`](../ideas/idea01_adavfg/SUMMARY.md) | `autoresearch-idea01-vla-cf-adavfg-2026-12-08.html` *(v6.0 结题分析终版)* | • 990 eps 跨基座实锤双向 VLM KV 泄漏 `25.5×`、`State:`/RoPE Bug 与纯免训练 CFG 流形支撑天花板。 | **⏸️ 科学止损结题** | **~3.8 卡时（4090 ~¥5.2）** |

---

## 三、全周期实战总结与成本奇迹

- **六线总实耗仅 `~34.3 卡时`（4090 外部口径 `~¥47.3` / 自有双 RTX 5090 实付 `¥0`）**，通过快速跨基座压测 + 法医级数字审计 + 果断科学止损，已 **100% 封箱两篇零误差零警告顶会定稿论文（ICML 2027 + IROS/NeurIPS 2027，附全套 Rebuttal 攻防清单）**，并已在新赛道 **Idea ⑥ `Flow-TTS`** 首波 320 eps 实测拿到 **`+30.0 pp (p=0.0075)`** 与 **`+22.5 pp (p=0.0352)`** 双向因果实锤，正全速推进 `SmolVLA Object+LIBERO-10` 与 `π0.5 (3.3B) LIBERO-10` 动态 OT 跨基座大考！
