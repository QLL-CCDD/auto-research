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
| `2603.22435` | arXiv 2026 | *CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation* | S1–S4 抽象层级基准与 CaP-Agent0 自动技能库（布局扰动易负迁移）→ `RUA-03` 锚定 | *(arXiv API 已校验)* |
| `2610.02459` | arXiv 2026 | *OpenRUA: Robot-Use Agents Are Zero-Shot Visuomotor Policies* | 零抽象 ROS 2 终端 Harness；高延迟且放弃跨回合记忆防污染 → `RUA-01 / RUA-03` 锚定 | *(arXiv API 已校验)* |
| `2610.04929` | arXiv 2026 | *RobotUse: Allocating Computation, Context, and Decisions* | Persistent Playbook 首次成功后不得不手工冻结防污染 → `RUA-03` 锚定 | *(arXiv API 已校验)* |
| `2610.40799` | arXiv 2026 | *CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic* | Qwen3.5-4B 后训练 RUA，测试期拆掉 Physics Critic 后无边界安全校验 → `RUA-01 / RUA-02` 锚定 | *(arXiv API 已校验)* |
| `2611.01560` | arXiv 2026 | *Democratizing Robot-Use Agents: A Unified Harness with Open Models* | 开源统一 Harness `uni-robot-agent`；高平均进度 vs 低严格成功率断层 → `RUA-01 / RUA-02` 锚定 | *(arXiv API 已校验)* |
| `2611.16009` | arXiv 2026 | *JustRUA: A Controlled Study of GPT-6 Robot-Use Agents* | 93.2% 代码做几何计算、20-step 硬截断致 65 轮决策、单目深度空抓与精插掉点 → `RUA-01 / RUA-02` 核心锚定 | *(arXiv API 已校验)* |
| `2612.06021` | arXiv 2026 | *Fast-RUA: Post-Training a Real-Time Robot-Use Agent* | 统一精简推理 <1s 但 held-out RoboLab 止步 50.8%、感知工具误差无阻尼穿透 → `RUA-01 / RUA-02` 核心锚定 | *(arXiv API 已校验)* |
| `2612.07934` | arXiv 2026 | *Cléo: From Robot-Use To Robot-Dev Agents* | 离线造数反证在线 RUA 自由空间算力浪费与接触区带宽矛盾 → `RUA-01` 参照 | *(arXiv API 已校验)* |
| `2612.10501` | arXiv 2026 | *e2RUA: Evaluating and Evolving Vision-Language Robot-Use Agents* | 24 双臂理解-执行悬崖（理解全对执行 0%–19%）、2D 指向 ≠ 3D 可抓取定位 → `RUA-02 / RUA-03` 核心锚定 | *(arXiv API 已校验)* |
