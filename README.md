# auto-research

面向具身智能（RSS / CoRL / ICLR / NeurIPS）的自动化科研（Auto-Research）中转仓库，沉淀顶会文献洞察、本地校验论文库、**双问题池（参考池 + 验证池）**、实战防走偏经验手册、GPU 先导实验代码与阶段传递文档。

## 核心导航

- **实战经验手册（持续迭代防走偏）**：[`docs/PLAYBOOK.md`](docs/PLAYBOOK.md)
- **双问题池（科研推进中枢）**：
  - **参考问题池（10 个真实未解问题种子 + 红海排雷）**：[`docs/pools/reference_problem_pool.md`](docs/pools/reference_problem_pool.md)
  - **验证问题池（活跃推进看板与门禁记录）**：[`docs/pools/validation_problem_pool.md`](docs/pools/validation_problem_pool.md)
- **文献综述与本地论文库（17/17 篇 arXiv 官方 API 校验）**：
  - 2025–2026 RSS / CoRL / ICLR 痛点全景图：[`docs/literature/2025_2026_rss_corl_survey.md`](docs/literature/2025_2026_rss_corl_survey.md)
  - 本地论文索引、元数据与一键下载/防幻觉校验脚本：[`papers/INDEX.md`](papers/INDEX.md) | [`papers/download_papers.py`](papers/download_papers.py) | [`papers/verify_arxiv.py`](papers/verify_arxiv.py)
- **阶段传递文档**：[`docs/handoff/2026-12-08_kickoff_handoff.md`](docs/handoff/2026-12-08_kickoff_handoff.md)

## 首轮 GPU 先导实验亮点（`4090-A`, 3 seeds）

| 验证ID | 课题 | 首轮核心实证现象 | 详细报告 |
|---|---|---|---|
| **VAL-01** | 流形法向恢复力盲区 | 5 行离线 CTRC 正则（零仿真零新数据）将 Shortcut 扰动闭环 SR 从 **`21.6% → 99.2%` (+77.6%)**；证伪传统 Jacobian 平滑惩罚（与闭环呈 **`-0.89`** 强负相关）；TRS Top-3 选模均值 **`95.3%` vs MSE/RACE `69.8%` (+25.5%)** | [`exp01 summary`](experiments/exp01_restoring_field_blindspot/results/summary.md) |
| **VAL-02** | 潜噪声雅可比瓶颈零空间坍缩 | Flow Matching 在接触瓶颈处横向可控能暴跌 **`15.5×`**、各向异性反转 **`12.3×`**；微小偏移下 Oracle **Best-of-512** 与 **DSRL** 上界全锁死 **`0.0%`**，零空间互补探索突破至 **`88.3%`** | [`exp02 summary`](experiments/exp02_latent_bottleneck_collapse/results/summary.md) |
