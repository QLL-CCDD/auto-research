# auto-research

面向具身智能（RSS / CoRL / ICLR / NeurIPS）的自动化科研（Auto-Research）中转仓库，沉淀顶会文献洞察、本地校验论文库、**双问题池（参考池 + 验证池）**、实战防走偏经验手册、GPU 深度实验代码与阶段传递文档。

## 核心导航

- **实战经验手册（持续迭代防走偏，已更新 11 条实战铁律）**：[`docs/PLAYBOOK.md`](docs/PLAYBOOK.md)
- **双问题池（科研推进中枢）**：
  - **参考问题池（10 个真实未解问题种子 + 红海排雷）**：[`docs/pools/reference_problem_pool.md`](docs/pools/reference_problem_pool.md)
  - **验证问题池（活跃推进看板与 `G0→G3` 门禁记录）**：[`docs/pools/validation_problem_pool.md`](docs/pools/validation_problem_pool.md)
- **文献综述与本地论文库（17/17 篇 arXiv 官方 API 校验 + 核心原文精读）**：
  - 2025–2026 RSS / CoRL / ICLR 痛点全景图：[`docs/literature/2025_2026_rss_corl_survey.md`](docs/literature/2025_2026_rss_corl_survey.md)
  - 本地论文索引、元数据与一键下载/防幻觉校验脚本：[`papers/INDEX.md`](papers/INDEX.md) | [`papers/download_papers.py`](papers/download_papers.py) | [`papers/verify_arxiv.py`](papers/verify_arxiv.py)
- **阶段传递文档**：
  - 启动交接：[`docs/handoff/2026-12-08_kickoff_handoff.md`](docs/handoff/2026-12-08_kickoff_handoff.md)
  - **Stage 2 深度实验完结交接与 Stage 3 决胜路线**：[`docs/handoff/2026-12-09_stage2_handoff.md`](docs/handoff/2026-12-09_stage2_handoff.md)

## Stage 2 GPU 深度实验总览（`4090-A`, 3 seeds，双课题均打穿 `G2` 晋级 Stage 3！）

| 验证ID | 课题 | 门禁状态 | Stage 2 核心实证突破 | 完整报告 |
|---|---|---|---|---|
| **VAL-01** *(🥇 首推主攻)* | 流形法向恢复力盲区 (`TRS` + 5 行 `v-CTRC`) | **`SCALING_TO_BENCHMARK`** (`G1+G2` 全票强势通过) | 6-DoF 捷径下 5 行离线正则救活三大架构：**MLP `54.9%→100.0%`**、**Chunk `9.1%→97.4%` (+88.3%)**、**Flow `v-CTRC` `24.2%→90.6%` (+66.4%, 比 ODE 快 2.2×)**；证明并验证 OT 速度场中点缩放恒等式三阶消融；324 ckpts 跨架构 Top-1 选模 **`TRS` 99.3% vs Exact RACE 82.7% (+16.6%, nRegret ↓112×)** | [`Stage 1`](experiments/exp01_restoring_field_blindspot/results/summary.md) \| [**`Stage 2`**](experiments/exp01_restoring_field_blindspot/results_stage2/summary_stage2.md) |
| **VAL-02** *(🥈 强力双轨)* | 潜噪声雅可比瓶颈零空间坍缩 (`NSCS`) | **`SCALING_TO_BENCHMARK`** (`G1+G2` 通过) | 去 Oracle 带噪 Verifier TTS 全 4 档噪声 **`NSCS` 全面击败 `Iso-Noise` (+7.8%–49.7%)** 与 **`Best-of-64` (0.0%)**；真实无 Oracle 在线 PPO **`DSRL` 90 轮锁死 `0.0%`**，**`NSCS-RL` 仅 10 轮达 `89.8%` (Seed0 `98.4%`) 且 100% 保留 `49.2%` 双模态先验**（`ResiP` 坍缩至 `0.0%`）；6-DoF 36D 证实 YZ (`↓2.90×`) 与 3D 旋转 (`↓2.94×`) 全 5 约束轴同步坍缩 | [`Stage 1`](experiments/exp02_latent_bottleneck_collapse/results/summary.md) \| [**`Stage 2`**](experiments/exp02_latent_bottleneck_collapse/results_stage2/summary_stage2.md) |
