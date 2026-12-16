# auto-research

[对话分工](docs/ARCHITECTURE.md) · [搜索对话用的管线工具](docs/BATCH.md) · **默认自动调研与实验，交付结果卡后切下一题。** 收到已有实验结果时，只评估预期差距、最强质疑和写作价值。用户明确指定课题并要求写稿才进入论文流程。[执行规则、选题与管线改进](docs/RESULT_REVIEW.md) · [可复制结果卡](docs/RESULT_CARD.md)

> **🧨 v4.0 红队审计与反虚高科研治理（2026-12-13 生效 · 最高优先级）**：
> - 全仓 59 条课题唯一事实源见 [**`docs/MASTER_IDEA_LEDGER.md`**](docs/MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](docs/ideas/master_idea_ledger.json)。
> - 针对“爆炸提升（如 `12%→92%`）默认找 bug、严禁致残基线衬托、已刷爆饱和榜单（`≥85%`）不作突破证据、严禁人造退化造题、局部结论严守实测边界及强制置顶《冷水四问披露表》”的硬性规范，详见 [**`docs/PLAYBOOK.md`（§14）**](docs/PLAYBOOK.md)、[**`docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`**](docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md) 与 [**`docs/RED_TEAM_AUDIT_GATES.md`**](docs/RED_TEAM_AUDIT_GATES.md)。
>
> **🎯 统一投稿目标**：后续所有在研与新立项项目统一冲刺 **ICML 2027**（摘要截稿 `2027-01-14` / 全文截稿 `2027-01-22`），优先聚焦具备普适 ML 理论洞察、清晰适用边界、极简无 hack 算法与 `25%–75%` 分辨区开源标准基准强实证的方向。
>
> **⛔ 全仓基准红线（2026-12-13 生效 · 跨对话强制通告）**：后续**所有新任务与新实验全面禁用 `RoboDojo`**（该基准质量不足），统一改用公开 3D 强基准（`MetaWorld-MT50` / `ManiSkill3` / `CALVIN` / `RoboTwin` / `LIBERO & LIBERO-CF` / `RoboMimic` / `SimplerEnv` / `RLBench`）；历史已验证归档结果维持原样。详见 [**`docs/handoff/2026-12-13_ban_robodojo_notice.md`**](docs/handoff/2026-12-13_ban_robodojo_notice.md)。

面向具身智能与机器学习顶会（**统一主攻 ICML 2027**）的自动化科研（Auto-Research）中转仓库，沉淀顶会文献洞察、本地校验论文库、**全量 59 题审计台账**、反虚高与双路查重协议、实战防走偏经验手册与真实 3D 基准实验代码。

## 核心导航

- **全量 59 题主台账与分类审核索引（唯一权威状态源）**：[**`docs/MASTER_IDEA_LEDGER.md`**](docs/MASTER_IDEA_LEDGER.md) | [**`docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md`**](docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md)
- **实战经验手册（含 v4.0 反虚高铁律、《冷水四问披露表》与证伪收口）**：[**`docs/PLAYBOOK.md`**](docs/PLAYBOOK.md)
- **双路查重与防海市蜃楼反虚高协议 + 26 道红队门禁**：[**`docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`**](docs/NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md) | [**`docs/RED_TEAM_AUDIT_GATES.md`**](docs/RED_TEAM_AUDIT_GATES.md)
- **已证伪课题与误判核心复盘库（`FALS-01 ~ FALS-35` 立项防误判必读）**：[**`docs/FALSIFICATION_LESSONS.md`**](docs/FALSIFICATION_LESSONS.md)
- **跨界发散、2026 顶会查新改判与剑走偏锋备选池（`WILD-01~09`）**：[`docs/IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md`](docs/IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md)
- **2026 文献调研足迹台账（71 篇建账 · 84.5% 为 2026 新文）**：[`docs/literature/SURVEY_LEDGER_2026.md`](docs/literature/SURVEY_LEDGER_2026.md)
- **本地可视化总控与 Idea 审核台**：运行 [`start_dashboard.cmd`](start_dashboard.cmd)（默认 `http://127.0.0.1:8768`）
- **自动化预检与仓库卫生守卫脚本**：[`scripts/audit_preflight.py`](scripts/audit_preflight.py) | [`scripts/lint_repo_hygiene.py`](scripts/lint_repo_hygiene.py)
- **双问题池（早期种子归档）**：
  - [`docs/pools/reference_problem_pool.md`](docs/pools/reference_problem_pool.md) | [`docs/pools/validation_problem_pool.md`](docs/pools/validation_problem_pool.md)
- **文献综述与本地论文库（arXiv 官方 API 校验）**：
  - [`docs/literature/2025_2026_rss_corl_survey.md`](docs/literature/2025_2026_rss_corl_survey.md) | [`papers/INDEX.md`](papers/INDEX.md) | [`papers/download_papers.py`](papers/download_papers.py) | [`papers/verify_arxiv.py`](papers/verify_arxiv.py)

## 早期 Stage 3 实验归档与防虚高警示（历史记录，状态以 `MASTER_IDEA_LEDGER.md` 为准）

| 验证ID | 课题 | 当前权威状态 | 审计复盘结论（为何不能直接采信早期大幅数字） | 历史归档 |
|---|---|---|---|---|
| **VAL-01** | 流形法向恢复力盲区 (`TRS / DRG` + `v-CTRC`) | **`PAUSED_VETO4`** *(归档 `FALS-15`)* | 早期离线选模“Top1 `12%→92%`”系候选池混入过平滑崩溃稻草人策略（`mlp_iso_jac`）所致；剔除崩溃策略后在竞争性头部模型池内缺乏统计显著净增益，作为“防稻草人虚高对比”典型反例保留。 | [`Stage 3 归档`](experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3.md) \| [`FALS-15`](docs/FALSIFICATION_LESSONS.md) |
| **VAL-02** | 潜噪声雅可比瓶颈零空间坍缩 (`NSCS`) | **`L0_STOPPED`** *(归档 `FALS-14`)* | 真实 3D 轨迹上局部奇异谱各向异性现象存在，但闭环在线微调未能在公平预算下稳定击败同算力强基线，已按 `Veto 4` 诚实止损归档。 | [`Stage 3 归档`](experiments/exp02_latent_bottleneck_collapse/results_stage3/summary_stage3.md) \| [`FALS-14`](docs/FALSIFICATION_LESSONS.md) |
