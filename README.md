# auto-research

面向具身智能（RSS / CoRL / ICLR / NeurIPS）的自动化科研（Auto-Research）中转仓库，沉淀顶会文献洞察、双问题池（参考池 + 验证池）、实战防走偏经验手册、先导实验代码与阶段传递文档。

## 仓库结构

- [`docs/PLAYBOOK.md`](docs/PLAYBOOK.md)：**Auto-Research 实战经验手册**（AI 审稿高分模型、防走偏 4 阶段漏斗与六条铁律、选题打分卡、踩坑复盘日志）
- [`docs/literature/2025_2026_rss_corl_survey.md`](docs/literature/2025_2026_rss_corl_survey.md)：**RSS / CoRL / ICLR (2025–2026) 顶会中稿痛点全景与未解问题地图**
- [`docs/pools/reference_problem_pool.md`](docs/pools/reference_problem_pool.md)：**参考问题池**（持续沉淀有价值、有陌生感、尚未被解决的原始问题种子，宁缺毋滥）
- [`docs/pools/validation_problem_pool.md`](docs/pools/validation_problem_pool.md)：**验证问题池**（通过查新门禁 `G0` 的活跃 Idea 推进看板、假说判据与实验记录）
- [`docs/ideas/candidate_ideas.md`](docs/ideas/candidate_ideas.md)：高分候选课题深度分析与评估打分总览
- [`papers/download_papers.py`](papers/download_papers.py)：核心参考论文 PDF 一键本地下载脚本（本地 PDF 存放于 `papers/pdfs/`，已由 `.gitignore` 排除避免仓库膨胀）
- `experiments/`：在现有空闲 GPU 算力上快速验证现象的先导实验代码与结果
  - [`experiments/exp01_restoring_field_blindspot/`](experiments/exp01_restoring_field_blindspot/)：`VAL-01` 流形法向恢复力盲区（TRS 零仿真审计 + 5 行 CTRC 差分恢复正则）
  - [`experiments/exp02_latent_bottleneck_collapse/`](experiments/exp02_latent_bottleneck_collapse/)：`VAL-02` Flow Matching 潜噪声雅可比瓶颈零空间坍缩（揭穿 Best-of-N / DSRL 天花板 + NSCS 破局）
