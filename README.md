# auto-research

> **🎯 统一投稿目标**：后续所有在研与新立项项目统一冲刺 **ICML 2027**（摘要截稿 `2027-01-14` / 全文截稿 `2027-01-22`），优先聚焦具备普适 ML 理论洞察、清晰相变/误差界、极简算法与开源标准基准强实证的方向。
>
> **⛔ 全仓基准红线（2026-12-13 生效 · 跨对话强制通告）**：后续**所有新任务与新实验全面禁用 `RoboDojo`**（该基准质量不足），统一改用公开 3D 强基准（`MetaWorld-MT50` / `ManiSkill3` / `CALVIN` / `RoboTwin` / `LIBERO & LIBERO-CF` / `RoboMimic` / `SimplerEnv` / `RLBench`）；历史已验证归档结果维持原样。详见 [**`docs/handoff/2026-12-13_ban_robodojo_notice.md`**](docs/handoff/2026-12-13_ban_robodojo_notice.md)。

面向具身智能与机器学习顶会（**统一主攻 ICML 2027**）的自动化科研（Auto-Research）中转仓库，沉淀顶会文献洞察、本地校验论文库、**双问题池（参考池 + 验证池）**、剑走偏锋备选池、实战防走偏经验手册、GPU 深度实验代码、真实 3D 基准实证与顶会论文骨架。

## 核心导航

- **实战经验手册（含 ICML 2027 适配铁律、极端波动 6 项排雷与证伪收口）**：[`docs/PLAYBOOK.md`](docs/PLAYBOOK.md)
- **已证伪课题与误判核心复盘库（立项防误判必读）**：[`docs/FALSIFICATION_LESSONS.md`](docs/FALSIFICATION_LESSONS.md)
- **跨界发散、2026 顶会查新改判与剑走偏锋备选池（`WILD-01~09`）**：[`docs/IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md`](docs/IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md)
- **2026 文献调研足迹台账（71 篇建账 · 84.5% 为 2026 新文）**：[`docs/literature/SURVEY_LEDGER_2026.md`](docs/literature/SURVEY_LEDGER_2026.md)
- **本地可视化总控与 Idea 审核台**：运行 [`start_dashboard.cmd`](start_dashboard.cmd)（默认 `http://127.0.0.1:8768`）
- **顶会论文投稿级骨架与模拟 AI 审稿自检**：
  - **`VAL-01` 论文 Blueprint（RSS / CoRL / ICLR）**：[`docs/manuscripts/val01_paper_blueprint.md`](docs/manuscripts/val01_paper_blueprint.md)
- **双问题池（科研推进中枢）**：
  - **参考问题池（10 个真实未解问题种子 + 红海排雷）**：[`docs/pools/reference_problem_pool.md`](docs/pools/reference_problem_pool.md)
  - **验证问题池（活跃推进看板与 `G0→G3` 门禁记录）**：[`docs/pools/validation_problem_pool.md`](docs/pools/validation_problem_pool.md)
- **文献综述与本地论文库（17/17 篇 arXiv 官方 API 校验 + 核心原文精读）**：
  - 2025–2026 RSS / CoRL / ICLR 痛点全景图：[`docs/literature/2025_2026_rss_corl_survey.md`](docs/literature/2025_2026_rss_corl_survey.md)
  - 本地论文索引与防幻觉校验脚本：[`papers/INDEX.md`](papers/INDEX.md) | [`papers/download_papers.py`](papers/download_papers.py) | [`papers/verify_arxiv.py`](papers/verify_arxiv.py)
- **阶段传递文档**：
  - [`2026-12-08_kickoff_handoff.md`](docs/handoff/2026-12-08_kickoff_handoff.md) | [`2026-12-09_stage2_handoff.md`](docs/handoff/2026-12-09_stage2_handoff.md) | [**`2026-12-09_stage3_robomimic_handoff.md`**](docs/handoff/2026-12-09_stage3_robomimic_handoff.md) | [**`2026-12-13_ban_robodojo_notice.md`（⛔ 禁用 RoboDojo 通告）**](docs/handoff/2026-12-13_ban_robodojo_notice.md)

## Stage 3 真实 3D MuJoCo Franka Panda 7-DoF 基准实证总览（Stanford RoboMimic `Can` & `Square`）

| 验证ID | 课题 | 门禁状态 | 真实 3D 7-DoF 基准最新核心突破 | 完整报告 |
|---|---|---|---|---|
| **VAL-01** *(🥇 论文冲刺)* | 流形法向恢复力盲区 (`TRS / DRG` + 5 行 `CTRC / v-CTRC`) | **`SCALING_TO_BENCHMARK`** (3D 首轮全面打穿 + 论文骨架就绪) | 100% 原版真实 3D RoboMimic（4,992 回合）：`Square` 5 行 `v-CTRC` 将 Flow 从 `62.5%/33.3%` 推至 **`77.1% (+14.6%) / 39.6% (+6.3%, 全场第一)`**（$\lambda=0.4/0.8$ 一致）；`Can` MLP 扰动 **`66.7% → 91.7% (+25.0%)`**；发现真实含噪人手数据收缩偏置（`Exact RACE` 同架构倒挂至 `-0.76/-0.95`），`trs_cos / DRG` 跨架构达 `ρ=+0.54/+0.51`、MLP 池翻转至 **`+0.95/+0.81`**（Top1 `12%→92%`）！ | [`Stage 2`](experiments/exp01_restoring_field_blindspot/results_stage2/summary_stage2.md) \| [**`Stage 3 (3D)`**](experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3.md) \| [**`Blueprint`**](docs/manuscripts/val01_paper_blueprint.md) |
| **VAL-02** *(🥈 双轨跟进)* | 潜噪声雅可比瓶颈零空间坍缩 (`NSCS`) | **`SCALING_TO_BENCHMARK`** (3D $J_z$ 谱证实，在线 RL 待切 SAC) | 沿 5,426 步真实 3D 成功轨迹首测全相位 7-DoF $J_z(s)$ 谱：`Can` 窄抓取瓶颈 `Ctrl_XY ↓1.76×`、`Ctrl_R ↓1.70×`、`Z/XY → 1.37`；`Square` 窄方柱插入瓶颈 `eRank 3.17 → 2.82`、6D 条件数 **`svMax/svMin 14.4 → 21.69 (+51%)`**！真实 3D 外参偏移下 `DSRL` 25 轮卡死 `9.4%`。 | [`Stage 2`](experiments/exp02_latent_bottleneck_collapse/results_stage2/summary_stage2.md) \| [**`Stage 3 (3D)`**](experiments/exp02_latent_bottleneck_collapse/results_stage3/summary_stage3.md) |
