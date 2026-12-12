> 📌 **[历史过程文档声明 (2026-12-12)]**：本文件为早期探索/规划过程稿；全仓所有 35 题实时权威结论请一律以唯一事实源 [`docs/ideas/master_idea_ledger.json`](../ideas/master_idea_ledger.json) 与 [`docs/MASTER_IDEA_LEDGER.md`](../MASTER_IDEA_LEDGER.md) 为准。

# Auto-Research 阶段传递文档（2026-12-08 Kickoff & Pilot 1）

> **用途**：供后续任意会话或协作者快速接力，无缝承接当前双问题池状态、本地论文库、已验证实验现象与下一阶段行动计划。

---

## 1. 本次已完成的基础设施与资产

1. **GitHub 仓库与本地工作区**
   - 远端仓库：`https://github.com/QLL-CCDD/auto-research`（`PRIVATE`，分支 `main`）
   - 本地目录：`C:\Users\33539\Desktop\auto\auto-research`
2. **本地顶会论文库（17/17 篇官方 arXiv API 校验通过）**
   - 索引：[`papers/INDEX.md`](../../papers/INDEX.md)
   - 元数据（含精确摘要）：[`papers/metadata.json`](../../papers/metadata.json)
   - 一键下载与标题防幻觉校验脚本：[`papers/download_papers.py`](../../papers/download_papers.py)、[`papers/verify_arxiv.py`](../../papers/verify_arxiv.py)
   - 本地 PDF（17 篇，`.gitignore` 排除防仓库膨胀）：`papers/pdfs/`
3. **方法论与双池体系**
   - 实战经验手册（含 AI 审稿评分模型、4 阶段防偏漏斗、7 条首日踩坑复盘）：[`docs/PLAYBOOK.md`](../PLAYBOOK.md)
   - 顶会痛点全景图（RSS/CoRL/ICLR 2025–2026）：[`docs/literature/2025_2026_rss_corl_survey.md`](../literature/2025_2026_rss_corl_survey.md)
   - **参考问题池**（10 个真实未解问题种子 + 5 个已排雷红海）：[`docs/pools/reference_problem_pool.md`](../pools/reference_problem_pool.md)
   - **验证问题池**（2 个已跑完 Stage 1 GPU 先导实验的头号课题）：[`docs/pools/validation_problem_pool.md`](../pools/validation_problem_pool.md)

---

## 2. 首轮 GPU 先导实验（`4090-A`）硬核实测结论

| 验证课题 | 算力耗时 | 核心实测现象（3 seeds） | 门禁判断 |
|---|---|---|---|
| **VAL-01**（流形法向恢复力盲区） | `4090-A`, `387s` | ① **5 行离线 CTRC 正则**在 Shortcut 设定下把扰动闭环 SR 从 **`21.6% → 99.2%` (+77.6%)**（零仿真/零新数据）；<br>② 证伪传统各向同性 Jacobian 平滑正则：`-‖∇_s π‖_F` 与闭环 SR 呈 **`-0.89`** 强负相关，加弱惩罚闭环即归 `0%`；<br>③ Shortcut 扰动下 **TRS Top-3 选模均值 `95.3%` vs Val MSE/RACE `69.8%` (+25.5%)** | **G1 + G2 首轮强通过**；Flow 速度场级 CTRC 与 Horizon-TRS 待 Stage 2 补齐 |
| **VAL-02**（潜噪声雅可比瓶颈零空间坍缩） | `4090-A`, `48s` | ① 预训练 Flow Policy（标称 SR `82.8%`, 50%-50% 多模态）在狭窄接触瓶颈处横向可控能 `Ctrl_Y` 骤降 **`15.5×`**、各向异性比 `X/Y` 反转 **`12.3×`**；<br>② 微小偏移下，哪怕配备**完美 Oracle Verifier**，**Best-of-512** 与 **DSRL 潜空间上界**均锁死 **`0.0%`**（无约束潜范数爆炸致 `83%–98%` 撞障）；<br>③ 零空间互补探索突破 `0% → 88.3%`，但暴露初版阈值过大与完美 Oracle 掩盖 `iso_action_noise` 副作用的问题 | **G1 现象级强通过**；G2 需在**真实无 Oracle Online RL / 带噪 Verifier** 下收口 |

---

## 3. 下一阶段（Stage 2）立即可执行的接力任务

### 路线 A（最快出完整顶会级实验闭环 — 推荐优先二选一或双线并行）
1. **推进 `VAL-01` 至 Stage 2**：
   - 写 `experiments/exp01_restoring_field_blindspot/run_stage2_velocity_ctrc.py`：
     - 把 CTRC 直接加到 Flow Matching 速度场层 $\Delta v_\theta(x_t, t; s_j, s_i) \approx \Delta a^*$，测试是否把 Flow 扰动 SR 从 `24%` 拉升至 `90%+`；
     - 实现 **Horizon-Aware TRS** 并完整复现 `RACE (2611.05838)` 原始状态近邻分母公式，检验跨单步/Chunk/Flow 架构的统一 Spearman $\rho$ 高于；
     - 在标准具身仿真（如 PushT / RoboMimic Square / `a2r` 接触密集任务）上复现全部曲线。
2. **推进 `VAL-02` 至 Stage 2**：
   - 写 `experiments/exp02_latent_bottleneck_collapse/run_stage2_online_rl_nscs.py`：
     - 去掉完美 Oracle，直接跑 **Online RL（PPO/SAC）** 对比 `DSRL (纯潜空间)` vs `Full-Action Residual RL` vs **`NSCS-RL (潜空间 + 仅瓶颈零空间自适应残差)`**，验证 NSCS-RL 同时击败 DSRL（0% 瓶颈天花板）与全动作残差（自由空间先验破坏与低样本效率）；
     - 读取 `4090-A` 已缓存的真实 6-DoF/7-DoF 机械臂演示数据（`datasets--Shiki42--a2r-e10-demos`）训练 Flow Matching，验证真实高维机械臂在抓取/插孔瓶颈帧上同样出现 $J_z(s)$ 奇异值谱坍缩！

### 路线 B（参考池快速试水新题）
- 如需扩充候选，优先从参考池抽取 **`REF-03`（Flow Matching 1–4 NFE 夹爪-位姿频谱刚性失步）** 或 **`REF-10`（RSS 2026 A2A 历史动作流匹配在接触卡滞/回撤时的惰性死锁）** 跑 30 分钟内快速 Pilot。
