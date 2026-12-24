# 精选低算力科研复用库（Solver · RL · World Model · 低工作量 Bench/评价）

> **更新时间**：2026-12-24 · **总收录**：**209 篇**（严格净化：0 地图/导航/SLAM、0 灵巧手与现实特殊外接设备、0 大算力 VLA 从头预训练、0 ICML 2025 过早会议）

## 严格分层使用原则（区分“同行评审标杆/备选”与“未中稿 Idea 补充”）

### 第一梯队：经同行评审的高质量标杆与备选（可参考选题、实验设计、推进逻辑与行文结构）
1. **`iclr2027_frontier`（49 篇）**：ICLR 2027 最新高分中稿（尤其 3.33–3.67 梯队），主力选题与实验设计参考。
2. **`tpami_gold_standard`（20 篇）**：2025–2026 **IEEE TPAMI** 顶刊真录用论文，高质量形式化与系统分析标杆。
3. **`corl_peer_reviewed_backup`（20 篇）**：**CoRL 2026 主会 + CoRL 2025 主会** 优秀机器人相关论文（备选与上游参考）。
4. **`h2_2026_top_venues_backup`（29 篇）**：**2026 下半年具身与顶会备选池**——**NeurIPS 2026 Oral/Spotlight（12月）** + **RSS 2026 主会（7月）** + **IROS 2026 主会（10月）**。
5. **`icml2026_venue_alignment`（16 篇）**：最新一届 ICML 2026 代表作（14 篇 Spotlight + 2 篇三者融合），**仅用于对齐 ICML 投稿特性**。

### 第二梯队：未中稿预印本（仅作 Idea/痛点补充，不作管线与写作标准）
6. **`arxiv_2610_2611_idea_supplement`（75 篇，`role=idea_supplement_only`）**：2026 年 10–11 月 arXiv 预印本（避开 `2612.*` 同期免引区）。质量参差不齐，**仅用于补充前沿新痛点、新切口与防撞车，不作管线与写作标准**。

### 早期上游谱系补充
- `upstream_lineage_map.json`：记录早期经典上游底座（2018–2025）如何为当前前沿工作提供上游谱系补充。
## 配套方法论实战手册与一手逐篇深析（`reports/`）

- [METHODOLOGY_EMBODIED_34PAPERS.md](./reports/METHODOLOGY_EMBODIED_34PAPERS.md)：34 篇具身低算力高分顶会论文实证方法论（选题杠杆、实验黄金骨架、反钻牛角尖与宽探索严判死推进原则、包装控界 + 独立分列的 ICML 2026 投稿特性）。
- [METHODOLOGY_SOLVER_RL_WM_CROSS.md](./reports/METHODOLOGY_SOLVER_RL_WM_CROSS.md)：求解器（Solver）× 强化学习（RL）× 世界模型（World Model）单打与自然融合范式全景及 24 篇交叉卡片。
- [METHODOLOGY_LOW_WORKLOAD_BENCH_EVAL.md](./reports/METHODOLOGY_LOW_WORKLOAD_BENCH_EVAL.md)：低工作量 Bench / 评价指标 / 诊断协议高分实战手册（含宽探索严判死闭环与 ICML 2026 评测文口味）。
- 一手逐篇深析原始证据表：[ICLR 2027 19篇](./reports/raw_analyses/analysis_iclr.md) · [ICML 15篇](./reports/raw_analyses/analysis_icml.md) · [Solver×WM×RL A路](./reports/raw_analyses/analysis_cross_A.md) · [Solver×RL / WM×RL B路](./reports/raw_analyses/analysis_cross_B.md)。
