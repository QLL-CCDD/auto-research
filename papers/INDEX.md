# 本地核心参考论文库索引（Papers Index）

> 所有核心 PDF 均已通过 arXiv Official API 标题反查校验（杜绝搜索摘要幻觉导致的编号张冠李戴），并通过 [`download_papers.py`](download_papers.py) 下载至本地 `papers/pdfs/`（已加入 `.gitignore` 防止仓库膨胀；在新机器上运行 `python papers/download_papers.py` 即可一键同步全部 17 篇原文）。

| arXiv ID | 会议 / 年份 | 论文标题 | 核心痛点与本库关联 | 本地文件 |
|---|---|---|---|---|
| `2611.00283` | arXiv 2026 | *Does Validation Loss Predict Real-Robot Success?* | 930 次真机测试揭露验证集 Loss / Action MSE 无法预测闭环成功（跨架构反转 $\rho=+0.90$）与 Rest-Pose 盲区 → 触发 `REF-01 / VAL-01` | `pdfs/2611.00283_val_loss_predict_real_robot_2026.pdf` |
| `2611.05838` | arXiv 2026 | *RACE: Calibrated Cumulative Scoring for Rollout-Free Robot Policy Checkpoint Selection* | 最新无 rollout 选模基线（仅测 on-manifold 累积误差，漏测法向恢复导数）→ `VAL-01` 头号对标基线 | `pdfs/2611.05838_race_checkpoint_selection_2026.pdf` |
| `2506.15799` | CoRL 2025 Oral | *DSRL: Steering Your Diffusion Policy with Latent Space RL* | 冻结基座策略在潜噪声空间跑 RL → 触发 `REF-02 / VAL-02`（瓶颈零空间坍缩天花板） | `pdfs/2506.15799_dsrl_corl2025.pdf` |
| `2506.17811` | CoRL 2025 | *RoboMonkey: Scaling Test-Time Sampling and Verification for VLAs* | 机器人测试时 Best-of-N 缩放幂律 → 触发 `REF-02 / VAL-02`（瓶颈处 Best-of-N 失灵天花板） | `pdfs/2506.17811_robomonkey_corl2025.pdf` |
| `2503.08558` | RSS 2025 | *FAIL-Detect: Can We Detect Failures Without Failure Data?* | 仅用成功演示做在线共形预测 OOD 报警 → `REF-04` 关联与排雷对照 | `pdfs/2503.08558_fail_detect_rss2025.pdf` |
| `2608.03052` | arXiv 2026 | *How Should Vision-Language-Action Models Use Proprioceptive State?* | 实证剖析本体感知捷径导致 VLA 闭眼复读 → `REF-01 / VAL-01` 捷径盲化机理参照 | `pdfs/2608.03052_vla_proprioceptive_state_2026.pdf` |
| `2508.06426` | CoRL 2025 | *Shortcut Learning in Generalist Robot Policies* | 数据集碎片化与多样性引发的伪相关捷径 → `REF-01 / REF-09` 参照 | `pdfs/2508.06426_shortcut_learning_generalist_corl2025.pdf` |
| `2503.02881` | RSS 2025 Best Student Finalist | *Reactive Diffusion Policy (RDP)* | 慢-快视觉-触觉分层控制应对接触突变 → `REF-03 / REF-05` 接触反应参照 | `pdfs/2503.02881_reactive_diffusion_policy_rss2025.pdf` |
| `2501.09747` | RSS 2025 Outstanding Finalist | *FAST: Efficient Action Tokenization for VLAs* | DCT 频域动作压缩 → `REF-03` 离散-连续频谱失步参照 | `pdfs/2501.09747_fast_action_tokenization_rss2025.pdf` |
| `2506.07339` | NeurIPS/arXiv 2025 | *Real-Time Execution of Action Chunking Flow Policies (RTC)* | 异步推理冻结 + inpainting 解决块边界延迟 → `REF-05` 块内跟踪滞后参照 | `pdfs/2506.07339_real_time_chunking_2025.pdf` |
| `2602.02481` | CoRL 2026 Oral | *Flow Policy Gradients for Robot Control* | Flow Matching 策略梯度在线 RL → `REF-08` 切向过探索/法向零探索参照 | `pdfs/2602.02481_flow_policy_gradients_corl2026.pdf` |
| `2609.35454` | arXiv 2026 | *Manifold-Stable Flow Matching* | 生成侧动作流形 PCA 收缩投影 → 与 `VAL-01`（环境状态空间横向恢复导数）划清边界 | `pdfs/2609.35454_manifold_stable_flow_matching_2026.pdf` |
| `2506.05064` | CoRL 2025 Oral | *DemoSpeedup: Entropy-Guided Demonstration Acceleration* | 动作熵引导演示加速应对人类遥操作速度异质性 | `pdfs/2506.05064_demospeedup_corl2025.pdf` |
| `2506.05168` | CoRL 2025 Best Paper | *Fabrica: Dual-Arm Assembly via Integrated Planning and Learning* | 双臂多件接触装配的规划+RL结合 → `REF-07` 双臂协同参照 | `pdfs/2506.05168_fabrica_corl2025_best.pdf` |
| `2505.22094` | NeurIPS 2025 | *ReinFlow: Fine-tuning Flow Matching Policy with Online RL* | 注入可学习噪声将确定性流 ODE 转为 SDE 做 PPO → `REF-08` 参照 | `pdfs/2505.22094_reinflow_2025.pdf` |
| `2509.01819` | arXiv 2025 | *ManiFlow: General Robot Manipulation Policy via Consistency Flow* | 1–2 NFE 一致性流操作策略 → `REF-03` 少步失同步参照 | `pdfs/2509.01819_maniflow_2025.pdf` |
| `2602.07322` | RSS 2026 | *Action-to-Action Flow Matching (A2A)* | 从历史本体动作出发的单步流匹配 → `REF-03 / REF-05` 参照 | `pdfs/2602.07322_a2a_flow_rss2026.pdf` |
