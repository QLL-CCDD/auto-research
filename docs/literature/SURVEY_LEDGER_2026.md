# 2026 文献调研足迹台账与接续地图（Survey Ledger）

> **最后更新**：2026-12-12 CST  
> **⚠️ 跨界移植教训提示（Veto 6 实证）**：早期从本库跨学科论文直接移植衍生的 **`WILD-01 ~ WILD-09` 成活率为 `0/9`（全员归入 `⛔ L0` 冻结，见 [`FALSIFICATION_LESSONS.md`](../FALSIFICATION_LESSONS.md)）**——跨界借刀绝不能脱离真实物理接触/闭环控制动力学，所有后续新题必须先过 [`IDEA_TAXONOMY_AND_AUDIT_INDEX.md`](../IDEA_TAXONOMY_AND_AUDIT_INDEX.md) **Veto 1–6**！  
> **数据单一事实源**：[`docs/literature/survey_ledger.json`](survey_ledger.json) + [`papers/INDEX.md`](../../papers/INDEX.md)  
> **建设目的**：为 `auto-research` 留下清晰、可追溯、可接续的文献调研足迹，避免每次新开对话重复搜索，也避免只盯着 2025 年旧文而错过 2026 顶会新文、OpenReview 未中宝藏与跨学科降维机制。

---

## 一、当前调研范围与精确论文量统计

| 维度 | 论文数量 | 说明与占比 |
|---|---:|---|
| **本地精读与 PDF 校验库（`papers/INDEX.md`）** | **17 篇** | 100% 经 arXiv Official API 反查校验并下载本地 PDF（2025 年 11 篇 / 2026 年 6 篇） |
| **本轮新增 2026 全景深挖库（`survey_ledger.json`）** | **54 篇** *(去重后净增 53 篇)* | **100% 为 2026 年发表/录用/挂网/OpenReview 周期成果**：<br>• **2026 顶会中稿（RSS / CoRL / ICLR / NeurIPS 2026）**：23 篇<br>• **OpenReview 2026 未中 / 撤稿 / Desk-Reject 高潜宝藏**：7 篇<br>• **arXiv 2026 下半年最新预印本（`2607–2612`）**：14 篇<br>• **2026 跨学科降维源论文（MLSys / ICLR / ICML / NeurIPS）**：10 篇 |
| **合计有效建账论文总量（去重）** | **71 篇** | **2026 年论文 60 篇（84.5%）** + 2025 年经典基石 11 篇（15.5%）；外加早期综述顺带扫描的 ~15 篇辅助对照文 |

---

## 二、已执行调研足迹日志（Search Provenance Log）

| 批次 | 日期 | 调研范围与专题 | 核心检索词 / 来源 | 命中入库 | 核心结论与产出 |
|---|---|---|---|---:|---|
| **TRACE-01** | 2026-12-08 | 2025–2026 RSS / CoRL 基础痛点建库 | `DSRL`, `RoboMonkey`, `RACE`, `FAST`, `RTC`, `FAIL-Detect`, `Fabrica`, `ReinFlow`, `A2A`, `2611.00283` | 17 | 建成本地 PDF 精读库，产出 `REF-01~10` 与 `VAL-01/02` |
| **TRACE-02** | 2026-12-09 | **ICLR 2026 & NeurIPS 2026 中稿 + OpenReview 未中/撤稿宝藏** | `site:openreview.net "ICLR 2026" Withdrawn/Reject/Desk Rejected VLA/diffusion/flow`, `NeurIPS 2026 GeCO` | 15 | 挖出 7 篇 OpenReview 2026 未中宝藏（`DFMP` Desk Reject、`Discrete Diffusion VLA`、`GateFlow`、`UAOR/AWARE` 等）+ 提前捕获 `VAL-01/02` 必引护城河（`Contractive Diffusion Policies`, `FINO`） |
| **TRACE-03** | 2026-12-09 | **RSS 2026 (210 篇) & CoRL 2026 (687 篇) 最新前沿** | `RSS 2026 best paper/oral`, `CoRL 2026 oral/spotlight manipulation VLA tactile bimanual real-world RL` | 15 | 摸清 RSS'26 三大最佳论文（`FlashSAC`, `NeuralActuator`, `Muninn`）与 CoRL'26 Oral（`π0.7`, `RoboTTT`, `DreamZero`, `Play2Perfect`, `PACE`, `CompVLA`, `EXPO-FT`）；标出 3 条 2026 新红海 |
| **TRACE-04** | 2026-12-09 | **arXiv 2026 下半年（`2607–2612`）最新预印本** | `site:arxiv.org 2607..2612 VLA quantization/offloading/sensorless/active probing/benchmark critique` | 14 | 挖出 4 篇强批判文章（`Faster and Better?` 22 个基准 Bug、`VLALagBench`、`One Look Is All You Need`、`The Illusion of Success` 冻结陷阱）及端边/无传感器触觉新脉络 |
| **TRACE-05** | 2026-12-09 | **2026 跨学科降维打击** | `MLSys/ICLR/ICML/NeurIPS 2026 speculative flow, FlexiCache, SEKA, ForcingDAS, RNE, RAM, Prophet, K2SVD` | 10 | 锁定 10 项在机器人界近乎空白的 2026 跨界机制，直接催生 `WILD-07 / WILD-08 / WILD-09` |

---

## 三、下次接续调研待扫空白区（Next Unexplored Gaps）

后续想继续拓展视野时，直接从以下尚未扫过的 4 个板块接续，避免重复：
1. **CVPR 2026 & ECCV 2026**：3D 几何/动态重建、手物交互（HOI）与零样本可供性迁移到操作的最新中稿与未中预印本；
2. **ICRA 2026 & IROS 2026**：低成本硬件控制、线缆/布料/流体柔性体操作、物理安全屏障（CBF）与柔顺装配；
3. **CoRL 2026 & NeurIPS 2026 OpenReview 未中/撤稿专项**：本轮 OpenReview 未中矿脉主要挖了 ICLR 2026，可接续深挖 CoRL 2026 与 NeurIPS 2026 的高分歧/未中宝藏；
4. **2026 边缘显存与系统硬件协同专项**：结合 `WILD-01`（半显存 × 慢 5 倍）深挖 MLSys/OSDI/ASPLOS 2026 异构内存卸载与实时调度原语。
