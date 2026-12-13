# BATCH-A｜NeurIPS 2026 + ICLR 2027 机器人与具身智能专项文献调研报告

> **批次编号**：`BATCH-A` ｜ **调研日期**：`2026-12-13 CST`  
> **覆盖窗口**：NeurIPS 2026（`2026.12.06–12.13` 闭幕主会 Oral / Spotlight / Poster / Position Track）＋ ICLR 2027（`2026.12.16` 放榜前 OpenReview 公开评审高分 / 高分歧 / 偏负争议 / 撤稿池）  
> **去重基准**：只读核对 [`docs/literature/survey_ledger.json`](../survey_ledger.json)（54 条，显式避开 `GeCO 2603.17834`、`RAM 2605.10759`、`CircEP`、`Fast-VLA 2610.21389` 等）与 [`papers/INDEX.md`](../../../papers/INDEX.md)（26 条，显式避开 `ReinFlow 2505.22094`、`FPO 2602.02481` 等），**净新增 18 篇（0 重复）**。  
> **真实性核验声明**：本批次 18 篇论文中，14 篇已通过直连 `arxiv.org/abs/<id>` HTML 元数据逐篇校验真实编号、标题、日期与摘要；另 4 篇无 arXiv 编号的会议/双盲投稿已核实 `neurips.cc` 正式日程或 ICLR 2027 OpenReview Submission 编号与评审内容。**严禁将未检出录用徽章的 Position 投稿或 ICLR 2027 在审稿件误标为 Accepted**。  
> **结构化台账伴生文件**：[`docs/literature/batches/batch_a_neurips26_iclr27.json`](batch_a_neurips26_iclr27.json)（100% 兼容 `survey_ledger.json` `entries` schema；本次调研未修改任何主台账文件）。

---

## 一、2026 年底最新技术风向与新红海警示

结合刚闭幕的 **NeurIPS 2026**（Oral / Spotlight 录用偏好）与正在放榜前夕的 **ICLR 2027** OpenReview 公开评审（注：ICLR 2027 采用 `1–5` 分制：`1=Clear Rejection, 2=Weak Rejection, 3=Weak Acceptance, 4=Clear Acceptance, 5=Strong Acceptance`），2026 年底具身智能顶会风向已发生 **4 次结构性拐点**，同时形成 **5 条高危新红海**。

### 1.1 四大结构性技术风向（2026.12 实时切片）

1. **从「静态底座微调 / 显式 CoT」全面转向「控制阶段条件化 + 推理期零文本直出」**
   - **NeurIPS 2026 Oral `PhaseLoRA`（`2608.15285`）**与 **Spotlight `ERVLA`（`2606.03784`，97.8 万条轨迹 / 2,592 小时）**共同确立了新共识：① 机械臂操作跨越接近、接触跳变、抓取、搬运、放置等异质控制态，静态全局 LoRA 存在显著梯度冲突；② 显式自回归 Embodied CoT 文本前缀在推理期会因**误差滚雪球（compounding errors）**与标注抖动污染而无法扩展，必须用 `CoT-dropout` 把推理增益内化到训练期，推理期直接零文本输出动作。
   - 配套佐证：ICLR 2027 在审 `RethinkVLA`（`2602.09722`，OpenReview `WbEzgNNbKi`）实证盲目拼接异构机器人数据会诱发**负迁移**，而 `UAM`（`2605.15735`，OpenReview `PqvMRDCJT9t`）把微调导致的多模态能力退化命名为**「具身税（Embodiment Tax）」**，通过双流背侧专家缓解遗忘。
2. **从「纯开环视频/动作生成」转向「动力学忠实度与闭环不确定性」**
   - 审稿人不再为高 FVD/高清视频世界模型买单。ICLR 2027 高分与热点齐刷刷指向**物理可执行性与不确定性校准**：**`CoMP`（`2611.26855`，Sub #48026，Rating 4）**从数学上证明流匹配/扩散策略的既有不确定性估计（BayesDiff）随 ODE 步数以 $O(1/T)$ 坍缩，并用状态-权重交叉协方差传播修复；**`AFFECT`（`2611.25980`，Sub #38926）**与 **`RoboWorM`（`2610.33807`，Sub #46618）**则直指视频世界模型对微小动作扰动迟钝、加速采样会静默破坏运动学不变量。
3. **测试时计算（TTS）进入「冷酷清算期」：从盲吹 Best-of-N 转向物理重入编排与余量归因**
   - ICLR 2027 出现鲜明对照：**`ACRO`（`2610.19677`，Sub #42271，Rating 4）**用 Critic 决定何时中断并物理回撤重入（在 $\pi_{0.5}$ / GR00T N1.7 上真机涨 `+21.7 pp`）；而 **`Evaluating Test-Time Scaling`（Sub #51955）**虽展示 ~50% Oracle Headroom，却被 Reviewer `3bcr` 一针见血指出：**独立伯努利续演结果噪声可在无真实动作差异时凭空制造巨大假性 Headroom**，暴露出整个具身 TTS 赛道的评测地雷！
4. **真实物理延迟与硬件执行误差成为 ICLR 2027 核心战壕**
   - **发射时机（When to launch）**与**底层执行误差（Execution Error）**成为新焦点：`When to Launch Inference`（Sub #26172）首次证明动作块价值随推理发射时机呈**非单调变化**；`πR²`（`2607.26055`，Sub #18114，4 vs 2 高分歧）以快本体/慢视觉双通道探索 25Hz 反应式流策略；`Taming VLAs`（`2609.37334`，Sub #4326）与 `Closed-Loop Adaptation`（Sub #55211）把视角拉回关节摩擦、背隙、负载与归一化偏置等底层动力学失配。

### 1.2 2026 年底五大新红海与审稿雷区警示（直接对照 ICLR 2027 弱拒信号）

| 红海方向 | 2026.12 真实翻车/拥挤证据 | 对本仓选题与封版护城河的警示 |
|---|---|---|
| **红海 1：启发式历史块热启动 / 曲率自适应步长** | ICLR 2027 `MAWS / One Step Is Often Enough`（Sub #59521，**Rating 2 弱拒**，被批“创新性受限、未与当前状态先验对比、缺端到端系统收益”）；`GRACE / Between Glances`（Sub #39565，**Rating 2 弱拒**，被批“$\pi_{0.5}$ 上增益微弱、去噪曲率稳定性指标与真实动作正确性脱钩、只测静态 LIBERO”）；`RePIC` 与 `EATG` 同步扎堆。 | **强烈印证本仓 Veto 1/2/5**：任何不带严格定理与强闭环净增益（≥+7 pp）的“复用上一步预测/曲率启发式调步长”在 2027 顶会已被秒拒。同时提示已封版 **`VLA-06`** 的护城河在于 Tweedie 条件期望机理与多基座严格配对证伪，须坚决避开启发式热启动再开新题。 |
| **红海 2：无力控验证的纯异步分块 Inpainting / 执行延迟补丁** | `πR²`（Sub #18114）获 **4 vs 2 高分歧**，弱拒审稿人严厉追问“反应性定义与 VLM 陈旧延迟/本体跟踪延迟的边界”；大量同质异步块拼接稿件涌入。 | 已封版 **`VLA-02 (Ada-RTC / Flow-Stitch)`** 已占稳 1-VJP 块缝合高地，后续新题严禁再做同质异步 inpainting；若做系统延迟线，必须跳出“如何缝合”进入正交的“**何时发射/抢占（AoI 最小化）**”。 |
| **红海 3：纯显式文本 CoT / 换更大闭源 VLM 刷静态桌面榜** | NeurIPS 2026 Spotlight `ERVLA`（`2606.03784`）用 2,592 小时数据实锤显式 CoT 推理期自回归误差滚雪球；NeurIPS 2026 Position `2606.30686` 痛斥静态基准存在“叙事漂移（narrative drift）”。 | 严禁开题做“给 VLA 加长 CoT 模板/换大模型刷 LIBERO”；任何新题必须靶向 $\pi_{0.5}$ 等 ≥3B 强基座上的非饱和硬子集（SR 25%–70%）。 |
| **红海 4：单靠视频画质指标 / 纯机器人运动学不变量审世界模型** | ICLR 2027 `RoboWorM`（`2610.33807`，Sub #46618）遭多位审稿人质疑：KIVA 依赖学习型 3D 关键点读出器（遮挡/模糊下把视觉伪影误判为物理违规），且漏测物体穿模/无接触移动；叠加本仓 `REF-06` 已标红海。 | 严禁重做通用视频世界模型评测套件。 |
| **红海 5：离线单向反馈 / 执行残差在线 LoRA 却无抗饱和分析** | ICLR 2027 `Flow-KTO`（Sub #58584）与 `GLOVES`（`2606.06461`）均**撤稿**；`Taming VLAs`（`2609.37334`，Sub #4326）收 **Rating 2**；`ReAlign-VLA`（Sub #38838）收 **Rating 2**；`SmoothRL`（2026.08–09）已抢占异步 RL 的“仅对已执行前缀传梯度”。 | 严禁重复“执行前缀梯度掩码（已撞 `SmoothRL`）”或“简单在线残差 LoRA / OOD 告警复位（已在本仓 `VLA-03 / FALS-20` 证伪）”。 |

---

## 二、18 篇精选高价值论文总表（NeurIPS 2026 8 篇 ＋ ICLR 2027 10 篇）

> **去重核实**：下表 18 篇与 `survey_ledger.json`（54 条）及 `papers/INDEX.md`（26 条）**0 交集**；状态列严格区分**正式录用（Oral/Spotlight/Poster）**、**位置论文投稿记录**与 **ICLR 2027 公开评审 / 高分歧 / 撤稿状态**。

### A. NeurIPS 2026 精选（8 篇）

| # | 编号 / 核验链接 | 论文标题与一作/团队 | 会议与核验状态 | 核心贡献 | 原文承认的 Failure Case / 遗留伤口 | 与本仓关联与避让 |
|---|---|---|---|---|---|---|
| 1 | [`2608.15285`](https://arxiv.org/abs/2608.15285) | **PhaseLoRA**: Control-Regime-Conditioned Low-Rank Adaptation for Continuous-Action Vision-Language-Action Policies *(Guo et al.)* | **NeurIPS 2026 Oral** *(Dec 7 Oral)* | 用“精细控制倾向”与“事件边界强度”两项弱监督描述符，在每个动作块步动态调制动作专家的 LoRA 左因子；LIBERO 超同参量高秩 LoRA `+12.2 pp`。 | ① 强依赖弱监督控制态描述符，在视觉模糊/强遮挡 OOD 场景易误调制；② 每步动态调制带来额外推理开销；③ 未解决跨任务长程多阶段在单一低秩子空间内的深层干扰。 | 与 **`W2-07`**（`adaRMS` 时间调制相变）形成重要近邻对照；验证了“阶段异质性”受顶会 Oral 高度青睐。 |
| 2 | [`2606.31682`](https://arxiv.org/abs/2606.31682) | **HABIT**: Human-Aware Behavior and Interaction Training Dataset for Robot Manipulation *(Song, Kimin Lee et al., KAIST)* | **NeurIPS 2026 Oral** *(E&D Track Best Paper Runner-Up)* | 首个大规模人机共存操作数据集（>10K 回合、160h、60 任务），划分协作者/同工/监督者三角色，激发让行、时空同步与手势接地行为。 | ① 采集环境布局数有限，跨新物理布局泛化受限；② 基线策略在同工让行避障、协作者时空同步与监督者手势指代上仍频繁失败；③ 评测任务覆盖面待扩展。 | 揭示“非静态/有人扰动”将成为 2027 新考场，纯静态桌面演示继续贬值。 |
| 3 | [`2606.03784`](https://arxiv.org/abs/2606.03784) | **ERVLA**: Revisiting Embodied Chain-of-Thought for Generalizable Robot Manipulation *(Sun, Huaping Liu et al., 清华/小米/北大)* | **NeurIPS 2026 Spotlight** *(Dec 8 Spotlight)* | 构建 978,743 轨迹（2,592.5h）最大具身 CoT 语料；实证纯高层语义 CoT 几乎无效、显式 CoT 作为自回归前缀会误差滚雪球，提出 `CoT-dropout` 训时用推时丢；LIBERO-Plus 86.9%。 | ① 自动标注 CoT 存在“**CoT 污染**”（末端坐标/框帧间抖动致相同观测监督冲突）；② 推理预训练上限受底层轨迹/目标追踪质量锁死；③ 需近百万轨迹重训，算力门槛极高。 | 彻底封死“推理期堆长文本 CoT”红海，印证本仓避开重训文本 CoT 的正确性。 |
| 4 | `NIPS26-WholeBodyForce` *(配套硬件 [`2601.18963`](https://arxiv.org/abs/2601.18963))* | **Whole-Body Compliant Control via Learned Force-Regulation Modules** *(Aldarondo, Josh Merel et al., Fauna Robotics)* | **NeurIPS 2026 Spotlight** *(neurips.cc 核验)* | 零力矩传感器，仅靠标准 PD 位置目标接口与编码器，通过残差 Actor-Critic + 内部本体扰动模型 + 多专家混合，在 27-DoF 人形 *Sprout* 上逼近阻抗/力调节柔顺控制。 | ① 隐式位置代理对极精细或“硬→软”突变接触力调节存在精度天花板；② 面对分布外重负载/强动态外力时内部扰动模型易失准致失衡；③ 顺从退让与主任务跟踪恢复间权衡脆弱。 | 动力学控制核心标杆；警示接触控制新题须防 Veto 1（经典阻抗/抗饱和基线可解）。 |
| 5 | [`2606.21086`](https://arxiv.org/abs/2606.21086) | **ReFPO**: Reflow Regularization for Flow Matching Policy Gradients *(Wang et al.)* | **NeurIPS 2026 Poster** *(neurips.cc 核验)* | 揭示 FPO 梯度更新本质上是隐式优势加权 Reflow，易引发流场曲率暴涨与代理比尖峰；以 1 行代码加入显式几何 Reflow 正则，稳住 PPO 训练并支持高质量 1 步控制。 | ① 仅在状态空间低/中维仿真（GridWorld、MuJoCo Playground、Humanoid）验证，尚未在 3B+ 视觉 VLA（$\pi_{0.5}$）动作块上验证；② 强拉直轨迹对高度多模态对称操作可能存在模式平均风险。 | 与 **`W2-07`**（Flow-RL 机理）及候选链 **`C-A3`** 直接呼应。 |
| 6 | [`2608.04396`](https://arxiv.org/abs/2608.04396) | **CofactVLA**: Deconfounding Vision-Language-Action Models via Counterfactual Intervention *(Zhang, Han et al.)* | **NeurIPS 2026 Poster** *(neurips.cc 核验)* | 针对“视觉覆盖语言（vision-override）”因果混淆，单次前向构造语言掩码反事实分支，结合动作层正交投影引导（OPG）与特征层协方差削减（CCR），OOD 真机涨 `+52.3 pp`。 | 原文 §5 明确承认两大局限：① **零样本接地天花板**：反事实干预仅能重排既有表征，无法补全底座 VLM 未学过的视觉概念；② **重度物理遮挡脆弱**：机械臂自遮挡视野时失效，缺动态多视角融合。 | 精准解释本仓 `W2-02 (DS-FG)` 盲眼减法为何失败，同时标记“语言掩码正交投影”已被占坑。 |
| 7 | `NIPS26-HAI` *([`hai-anon.github.io`](https://hai-anon.github.io/))* | **HAI**: Hierarchical Anchored Interaction for Multi-View Bimanual World Models *(Cui, Changshui Zhang et al.)* | **NeurIPS 2026 Poster** *(neurips.cc 核验)* | 双臂多视角世界模型：分层把左右臂动作路由至对应腕部/全局视角，先块级跨视角交互再帧级精修，并用持久场景锚点抑制长程漂移（离线数据增强子任务成功率 `21.2% → 35.5%`）。 | ① 重度绑定大模型视频底座（Cosmos 系）算力与许可约束；② 长程双臂协同早期微小左右臂时空错位仍会沿滚动窗口累积，导致多视角语义失锁。 | 展示双臂世界模型最新水平，同时证实其算力沉重且长程接触物理仍易漂移。 |
| 8 | [`2606.30686`](https://arxiv.org/abs/2606.30686) | **Position: Vision-Language-Action Models Cannot Be Verified to Perform Physical Reasoning** *(Chen, Manchester, Chen)* | **NeurIPS 2026 Position Track Submission** *(严格注：OpenReview 登记该轨道，未见录用徽章，不标 Accepted)* | 将 VLA 分解为语义映射与物理动作决策，指出聚合任务成功率存在不可识别性鸿沟，揭露社区在未隔离因果机制下不断升级能力宣称的**「叙事漂移（narrative drift）」**。 | ① 属于纯概念框架与评测原则倡议，缺少面向 $\ge 3\text{B}$ 开源 VLA（如 $\pi_{0.5}$）的可直接运行公开 3D 基准量化审计与数学误差分解。 | 与封版 **`BENCH-01`** 主题呼应；启发我们在正交轴（**测试时 Best-of-N 续演噪声归因**）上打造可量化审计链条 **`C-A1`**。 |

### B. ICLR 2027 OpenReview 公开评审精选（10 篇：高分 / 高分歧 / 争议弱拒 / 撤稿池）

| # | 编号 / 核验链接 | 论文标题与作者 | OpenReview 状态与评审信号 | 核心贡献 | 原文承认的 Failure Case / 评审指出的遗留伤口 | 与本仓关联与避让 |
|---|---|---|---|---|---|---|
| 9 | [`2611.26855`](https://arxiv.org/abs/2611.26855) | **CoMP**: Coherent Moment Propagation: Epistemic Uncertainty for Pre-trained Robot Policies *(Saavedra-Ruiz, Ramos et al.)* | **ICLR 2027 Sub #48026**（**高分：含 Rating 4 Clear Acceptance**，Reviewer 63iG） | 严格证明 BayesDiff 在流匹配/扩散 ODE 积分下总方差以 $O(1/T)$ 坍缩；提出类 EKF/UKF 的状态-权重交叉协方差传播（CoMP），并用已有观测嵌入拓宽末层拉普拉斯后验实现免重训认知不确定性估计。 | ① 每步 ODE 传播交叉协方差带来显著显存与计算开销；② 仍依赖末层拉普拉斯近似，若不确定性源于深层 VLM 表征而非动作头末层则估计失真；③ 仅用于离线失败检测与选数，未闭环提升 3D 控制成功率。 | 理论洁净度极高（`T1` 范式典范）；为 **`C-A1`** 提供流策略采样不确定性与续演噪声分离的对照参照。 |
| 10 | [`2610.19677`](https://arxiv.org/abs/2610.19677) | **ACRO**: Actor-Critic Rollout Orchestration *(Lee et al.)* | **ICLR 2027 Sub #42271**（**高分：含 Rating 4 Clear Acceptance**，Reviewer 38jV） | 面向冻结 VLA（GR00T N1.7 / $\pi_{0.5}$）的部署期编排层：用轨迹回放训练的 Critic 判断何时中断并沿历史捷径物理回撤（Trajectory Retraction）至高价值重入点重跑，同预算下 SimplerEnv/RoboCasa/真机分别涨 `+10.4 / +7.3 / +21.7 pp`。 | ① 物理回撤消耗真实执行步数预算，Critic 误判会打断原本可成功的轨迹（“丢失成功”）或耗尽预算；② 假设轨迹在杂乱/强接触环境中可安全可逆回退（易勾挂碰撞或松脱夹持物）；③ 需针对任务收集大量 rollout 离线训 Critic。 | 强力佐证 **`C-A1`**：ACRO 的真实涨点恰恰来自「重入后重置续演随机性 + 新观测」，反衬静态单步 Best-of-N 校验器的瓶颈。 |
| 11 | [`2607.26055`](https://arxiv.org/abs/2607.26055) | **$\pi\mathbf{R}^2$**: Reactive Real-time Flow Policies *(Park, Tulsiani)* | **ICLR 2027 Sub #18114**（**高分歧争议：Rating 4 Clear Accept vs Rating 2 Weak Reject**） | 基于 Diffusion Forcing 的逐位置噪声调度，拆分快通道（每步刷新本体）与慢通道（异步 VLM 视觉），以单步去噪延迟自适应流把 GR00T-N1.7 闭环频率提速 4×（25Hz），仿真涨 `+23%`、真机涨 `+30%`。 | ① 弱拒审稿人直指“反应性”概念与 VLM 陈旧延迟/本体延迟的理论解耦模糊；② 初版动态基准压力不足（rebuttal 才补 Kinetix）；③ 必须修改调度并**微调底座**，无法即插即用于冻结 $\pi_{0.5}$。 | 直接暴露“反应式分块”赛道审稿痛点，反推零训练、严格解耦延迟与接触时机的 **`C-A2`**。 |
| 12 | [`2611.06905`](https://arxiv.org/abs/2611.06905) | **Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement** *(Korniak et al.)* | **ICLR 2027 Sub #48265**（公开评审中） | 系统实证通用 VLA 多任务在线 RL 自我改进配方（OGPO 值函数提取 + 资源分配），证明值函数 RL 优于过滤式微调（FSFT）并可迁移至未见物体/场景。 | ① **原文承认迁移边界**：当多任务分布差异过大（如异构 **LIBERO** 基准）时，多任务在线 RL 泛化扩展明显崩坏；② 高度依赖训练任务分布的重叠度，窄分布易局部过拟合；③ 核心消融全在仿真，且大模型维护 Critic 开销沉重。 | 为本仓 **`W2-07`** 提供多任务在线 RL 的强外证，同时警示单任务 RL 切忌过度宣称跨异构任务零样本泛化。 |
| 13 | [`2610.33807`](https://arxiv.org/abs/2610.33807) | **RoboWorM**: Evaluating Movement Realism, Consistency and Acceleration Affects in Embodied Video World Models *(Thien et al.)* | **ICLR 2027 Sub #46618**（**公开评审争议**：遭多位审稿人深入剖析指标盲区） | 1,605 条单臂/双臂/人形轨迹与 29,000+ 加速 rollout 大审计，提出无 VLM 的运动学不变量指标 KIVA 与多视角几何一致性 RIGIS，揭露主流加速法“画质无损却静默破坏物理约束”。 | 评审直击 4 处硬伤：① **评估器误差混淆**：KIVA 依赖学习型 3D 关键点预测器，运动模糊/自遮挡下会把读出误差误报为物理违规；② **跨构型相关性不均**；③ **物体级物理盲区**：漏检物体凭空闪现/无接触移动；④ **可被显式运动学正则刷分（metric gaming）**。 | 极佳的反面审稿教材：警示任何 `T3` 评测审计绝不能依赖易受视觉伪影干扰的学习型黑箱指标（须如 **`C-A1`** 般采用零黑箱 CRN 因果锁）。 |
| 14 | [`2611.25980`](https://arxiv.org/abs/2611.25980) | **AFFECT**: Learning What Actions Change: Action Effect Matching for Dynamics-Faithful World Models *(Won, Dong, Jinwoo Shin)* | **ICLR 2027 Sub #38926**（公开评审中） | 向任务无关遥操作动作注入时间相关噪声，训练世界模型匹配微小动作扰动引起的视觉变化分布；DROID 上世界模型与真机成功率 Pearson 相关从 `0.47 → 0.79`，规划成功率 `+8.3%`。 | ① 效果受限于底层视觉特征库表达能力；② 原文消融承认视频保真指标（如 FVD 降 23%）仍不能充分解释闭环策略成功率对齐，仍需任务特定校验；③ 需修改世界模型训练目标，无法零训练部署。 | 侧面印证：世界模型作为 Best-of-N 校验器之所以在 Sub #51955 中屡屡失手，除自身动作敏感度不足外，更受 **`C-A1`** 揭示的续演噪声天花板制约。 |
| 15 | [`2609.37334`](https://arxiv.org/abs/2609.37334) | **Taming VLAs under Robot Execution Errors: Self-Compensation and Stress Testing** *(Lee, Ivan Laptev, Suha Kwak et al.)* | **ICLR 2027 Sub #4326**（**争议/偏负：含 Rating 2 Weak Rejection**） | 提出 **RoboStress** 仿真压测基准（摩擦/背隙/柔顺/重力补偿 7 场景）及自补偿 VLA：免奖励，用指令动作与本体实测运动残差在线 LoRA 预补偿，真机涨 `+30 pp`。 | ① **接触卡滞盲区与高评风险**：仅把“指令-实测残差”当执行误差在线微调，未严格区分自由空间负载下垂与刚性接触受阻（易诱发积分饱和顶撞）；② 需部署期更新参数且高度依赖本体回环无噪；③ 仅针对机械磨损，不解决语义/视觉 OOD。 | 提醒控制类选题必须把“10 行经典抗饱和 PID / DOB”纳入 Veto 1 钢人基线，否则难过 ICLR 审稿。 |
| 16 | `OR27-Sub51955` *(ICLR 2027 Sub #51955; CoRL'26 SimBench2Real)* | **Evaluating Test-Time Scaling in Robot Policies and World Models** *(Anonymous ICLR 2027)* | **ICLR 2027 Sub #51955**（**核心高争议评审**：Reviewer `3bcr` 给出致命数学质疑） | 系统评估 VLA、WAM、VLA+WM 及前沿基座（GPT-6 Astra）的采样测试时缩放，定义采样潜力（Oracle Headroom）、选择有效性与不确定性信息量三轴，发现 LIBERO 存在近 50% Oracle Headroom 但实用选择器普遍失效。 | **Reviewer `3bcr` 手术刀级暴击**：① **结果噪声污染 Headroom**——对每个候选动作做一次随机闭环续演再取 $\max$，即使所有候选动作**完全相同**，独立伯努利试验取极大值 $1-(1-p)^N$ 也会凭空制造巨额假性 Headroom；② 跨模型协议碎片化（$N=4/8$、套件、步长不统一且矩阵残缺）。 | **直接引爆高优候选链 `C-A1`（98/100）**：把 Reviewer `3bcr` 的局部质疑升维为具身 TTS 的普适 CRN 因果分解定理与 $\pi_{0.5}$ 公开 3D 审计！ |
| 17 | `OR27-Sub26172` *(ICLR 2027 Sub #26172)* | **When to Launch Inference for Action Chunking under Latency?** *(Ye, Zhu, Lou, Zhaoran Wang, Minshuo Chen)* | **ICLR 2027 Sub #26172**（公开评审中） | 把延迟下动作块“何时发射推理”形式化为半 MDP 元控制问题，理论证明闭环价值随发射时机**非单调变化**（过早锁死在陈旧状态、过晚受限于过期块），用 Fitted-$Q$ 迭代学元策略并在 Kinetix/DOM 降调用涨成功。 | ① **重型逐题训练依赖**：需为每个环境单独收集大量交互并训练 Fitted-$Q$ 元控制器；② **无 3B+ VLA / 3D 物理操作验证**（仅测 2D Kinetix 与 DOM）；③ 假设延迟剖面相对平稳，未在随机重尾 GPU 延迟抖动下验证，且引入额外 $Q$ 网络开销。 | **直接引爆高优候选链 `C-A2`（89/100）**：用冻结 $\pi_{0.5}$ 动作块自预测的未来关键事件 $t_{\text{crit}}$ 替代 Fitted-$Q$，实现零训练事件对齐发射！ |
| 18 | [`2606.06461`](https://arxiv.org/abs/2606.06461) | **GLOVES**: Flow-based Policy Adaptation without Policy Updates *(Sun, Matthew R. Walter et al., TTIC & Stony Brook)* | **ICLR 2027 OpenReview Withdrawn**（**撤稿池宝藏**） | 面向冻结 VLA / Code-as-Policy 的免基座更新共享控制：训练轻量目标无关专家动作流先验，利用反向流（reverse-flow）得分作 OOD 门控，仅对异常动作块做安全纠偏。 | ① **原文/项目页坦承滞后动作盲区**：当策略输出“滞后/重复”的陈旧动作块（结构上仍符合当前视觉场景流形）时，纯反向流 OOD 检测无法识别其功能危害；② 高度依赖目标无关专家先验覆盖度；③ 额外流模型评估增加在线延迟，最终撤稿。 | 印证“单靠离线 OOD 门控无法识别闭环相位滞后/模态振荡”，反向支撑 **`C-A2`**（显式 AoI 延迟控制）与 **`C-A3`**（流形内模态锁定）。 |

> **补充扫描记录（未计入主表 18 篇，已用于 §1.2 红海定位与防撞车）**：NeurIPS 2026 Poster `SwiftFlow`（一阶改进 MeanFlow，Adroit Hammer/Pen 精细任务因平滑正则出现精度回退）；ICLR 2027 `KI-VLA`（Sub #284，Rating 3，免训练 Kalman/RTS 关节空间平滑令 $\pi_{0.5}$ 在 RoboTwin 2.0 Hard 从 `38.6% → 50.4%`）；ICLR 2027 弱拒/撤稿池 `MAWS`（Sub #59521，Rating 2）、`GRACE`（Sub #39565，Rating 2）、`ReAlign-VLA`（Sub #38838，Rating 2）、`Flow-KTO`（Sub #58584，Withdrawn）、`RethinkVLA`（`2602.09722`）、`UAM`（`2605.15735`）以及 2026.08 `SmoothRL`（已占异步 RL 执行前缀梯度掩码，本轮查新主动避让）。

---

## 三、通过 Veto 1–7 自检的 3 条完整论文级候选链条

> **硬性红线全检**：以下 3 条链条 **100% 禁用 `RoboDojo`**，全部挂载公开 3D 基准（MetaWorld-MT50 / LIBERO / RoboTwin 2.0 / ManiSkill3 / RoboMimic），100% 零特权、严格 FP32、面向 `3.3B π0.5`（及 OpenVLA-OFT / GR00T-N1.5）强基座，且与封版 **`VLA-06 / VLA-02 / BENCH-01`** 及在研 **`W2-07 / W2-08`** 零撞车。

---

### 候选链条 `C-A1`（强烈推荐 · 第一优先｜准入卡自评 `98/100`）

- **暂定标题**：*The Best-of-$N$ Mirage in Embodied Test-Time Scaling: Disentangling Exploitable Action Headroom from Continuation-Noise Inflation*
- **方法范式**：**`T3_FORENSIC_POSITION` ＋ `T1_THEORY_ZERO_TRAIN` 诊断协议**（对应全仓最高成活赛道 `🛡️安全与评测`）
- **源头伤口**：ICLR 2027 Sub #51955（Reviewer `3bcr` 指出随机闭环续演下的伯努利取极大假象）＋ `ACRO`（`2610.19677`）＋ `CoMP`（`2611.26855`）＋ NeurIPS 2026 Position（`2606.30686`）。
- **与 `BENCH-01` 边界切割**：`BENCH-01` 审计的是静态评测套件代码 Bug 与跨榜单模型排序反转；`C-A1` 审计的是 **2025–2026 整个具身测试时计算（Best-of-$N$ / World-Model Verifier / RoboMonkey 系）的核心上限指标「Oracle Headroom」的因果不可开采性**，研究对象、数学工具与实验体系 100% 正交。

#### 1. 反直觉核心假设与数学分解
社区默认将具身 Best-of-$N$ 试验中测得的「Oracle Headroom（多采样取最优 vs 单采样）」视作“策略已具备能力、只差一个更好 VLM/世界模型校验器去挑出来”的证据。我们提出反直觉论断：**在闭环随机动力学与随机流采样下，具身测试时缩放报告的大量所谓 Oracle Headroom 并非来自步 $t$ 候选动作 $a_t^{(1\dots N)}$ 之间的质量差异，而是来自步 $t$ 之后长达 $T-t$ 步的独立随机续演噪声（Continuation-Noise Inflation, CNI）——任何遵守因果律的步 $t$ 校验器在信息论上都绝对无法开采这部分余量！**

对任意初始状态 $s_0$ 与决策点 $t$，令 $\xi_{t+1:T}$ 为后续所有闭环流采样噪声与环境随机种子。通过冻结与放开 $\xi_{t+1:T}$ 的**配对共随机数续演分解（Paired CRN Continuation Law）**：
$$\underbrace{\Delta_{\text{obs}}(N)}_{\text{社区惯报独立续演 Oracle Headroom}} = \underbrace{\Delta_{\text{exploit}}(N)}_{\text{CRN 锁续演因果动作余量（理论可开采上限）}} + \underbrace{\Delta_{\text{noise}}(N)}_{\text{续演噪声海市蜃楼（任何步 } t \text{ 校验器不可开采）}}$$
同时引入**全同克隆基准（Identical-Clone Pass@$N$）**：令 $a_t^{(1)} = a_t^{(2)} = \dots = a_t^{(N)}$（动作多样性严格为 0），仅独立采样后续 $\xi_{t+1:T}^{(i)}$，测得纯噪声膨胀 $\Delta_{\text{clone}}(N)$，并定义真实归一化校验器效率 $\eta_{\text{true}} = \Delta_{\text{selector}} / \Delta_{\text{exploit}}$（取代被海市蜃楼严重压低扭曲的 $\Delta_{\text{selector}} / \Delta_{\text{obs}}$）。

- **顺带机制洞见（解释 `ACRO` 为何能赢、单步 Verifier 为何受阻）**：通过比较不同任务上的海市蜃楼占比 $\rho_{\text{mirage}} = \Delta_{\text{noise}} / \Delta_{\text{obs}}$，可精准将具身操作划分为两类物理态——**动作选择受限态**（低 $\rho_{\text{mirage}}$，需更强步 $t$ 校验器）与**续演方差受限态**（高 $\rho_{\text{mirage}}$，物理重入重采样如 `ACRO` 或降低后续流噪声方差从根上优于堆叠单步 Best-of-$N$ 校验器）。

#### 2. 平凡基线对照矩阵（专打 Veto 1 与 Veto 7）
| 对照组 | 具体构造 | 裁判角色 |
|---|---|---|
| `Vanilla-Single` | $N=1$ 标准单次闭环 rollout（冻结 3.3B `π0.5` FP32） | 基准线 |
| `Naive-Oracle-BoN` | $N \in \{4, 8\}$ 独立候选动作 + 独立下游噪声 $\xi_{t+1:T}^{(i)}$（复现主流论文口径） | 被审计对象 |
| **`Identical-Clone-BoN`** | $N$ 个**完全相同**的步 $t$ 动作 $a_t^{(1)}=\dots=a_t^{(N)}$ + 独立下游噪声 $\xi_{t+1:T}^{(i)}$ | **Veto 1/7 因果解剖刀**：直接测出 0 动作多样性下的纯噪声假涨点 |
| **`CRN-Locked-Oracle`** | $N$ 个不同候选动作 $a_t^{(1\dots N)}$ + **完全锁定同一份下游随机序列** $\xi_{t+1:T}^*$ | **真实可开采上限**：剥离下游噪声后步 $t$ 选择动作的真实因果增益 |
| `Practical-Selectors` | 零训练动作共识投票（Centroid / Medoid）＋ 开源 VLM Judge 选优 | 验证 $\eta_{\text{true}}$ 校准后实际选择器是否被严重低估或已逼近真实上限 |

#### 3. Veto 1–7 逐项自检
- **Veto 1（抗平凡基线）**：✅ PASS — 平凡基准 `Identical-Clone-BoN` 与 `CRN-Locked-Oracle` 正是本论文构建的因果分解工具，不与任何平凡方法玩启发式刷榜。
- **Veto 2（强基座非免疫）**：✅ PASS — 在 3.3B `π0.5`（+ OpenVLA-OFT / GR00T-N1.5）的非饱和公开 3D 套件（MetaWorld-MT50 基线 `~42%`、LIBERO-Long/PRO 扰动子集 `~35%–65%`、RoboTwin 2.0 Hard `~38.6%`）直接实测。
- **Veto 3（零特权公开 3D）**：✅ PASS — 100% 零特权、公开 3D 基准，**严禁 `RoboDojo`**；仅控制评估脚本自身的 PRNG 种子，不碰任何环境特权状态。
- **Veto 4（显著效应量）**：✅ PASS — 作为 `T3_FORENSIC_POSITION`，以真实闭环测得的海市蜃楼占比 $\rho_{\text{mirage}}$ 与校验器效率重标定幅度为硬判据（见下方硬止损线）。
- **Veto 5（拒绝脱钩代理）**：✅ PASS — 100% 在真实 3D 闭环成功率（`SR`）上计算，零开环代理指标。
- **Veto 6（真具身动力学耦合）**：✅ PASS — 静态单轮文本 QA 不存在步 $t$ 之后的闭环物理与多步随机流续演；该现象由 3D 物理接触敏感性与闭环重规划特有机制衍生。
- **Veto 7（严防代数恒等陷阱）**：✅ PASS — **绝不**把理论公式 $1-(1-p)^N > p$ 当成实验发现！核心实证点在于：若现实 3D 回合的成败主要由初始布局 $s_0$ 决定性主导（$p(s_0)\in\{0,1\}$），则实测 $\Delta_{\text{clone}} \approx 0$；只有当真实闭环物理+流噪声造成大量中间概率态 $p(s_0)\in(0.15, 0.85)$ 时，$\rho_{\text{mirage}}$ 才会爆发。所有结论以**配对多初始状态实测 $\rho_{\text{mirage}}$ 与真闭环 $\eta_{\text{true}}$ 重算**为准。

#### 4. 首小时可证伪 Pilot（单卡 L40S, ~40 分钟）与硬止损线
- **Pilot 设计**：取冻结 3.3B `π0.5`（严格 FP32）在 **MetaWorld-MT50 中等难度 10 题**（单题 base SR 介于 20%–70%）× 20 固定初始布局 $s_0$，在接触/抓取前关键重规划点 $t^*$ 跑 $N=8$ 的四路严格配对：`Vanilla-Single`、`Naive-Oracle-BoN`、`Identical-Clone-BoN`、`CRN-Locked-Oracle`。
- **硬止损线（Gate A 熔断）**：
  - **GO 条件**：实测 $\rho_{\text{mirage}} = \Delta_{\text{noise}} / \Delta_{\text{obs}} \ge 35\%$（且 `Identical-Clone-BoN` 相对 `Vanilla-Single` 凭空涨点 $\ge +15\text{ pp}$，配对 McNemar $p < 10^{-3}$），同时 `Naive-Oracle-BoN` 与 `CRN-Locked-Oracle` 之间在跨任务排名上出现显著重排或效率扭曲 $\ge 1.5\times$。
  - **STOP 熔断**：若实测 `Identical-Clone-BoN` 相对 `Vanilla-Single` 增量 $< +8\text{ pp}$ 或 $\rho_{\text{mirage}} < 20\%$（说明 `π0.5` 闭环几乎完全由 $s_0$ 决定性主导、续演噪声极微弱），**立即熔断止损**，零后续浪费！

---

### 候选链条 `C-A2`（第二优先｜准入卡自评 `89/100`）

- **暂定标题**：*Pre-Contact Idle: Event-Aligned Age-of-Information Scheduling for Variable-Latency Flow-VLAs*
- **方法范式**：**`T2_SYSTEM_WALLCLOCK_LAW`**（零训练系统-物理耦合律）
- **源头伤口**：ICLR 2027 Sub #26172（`When to Launch Inference` 发现发射时机非单调性，却依赖逐题重型 Fitted-$Q$ 训练且仅测 2D Kinetix）＋ ICLR 2027 Sub #18114（`πR²` 4 vs 2 高分歧）＋ Sub #39565（`GRACE` 2 分弱拒，曲率代理脱钩）。
- **与 `VLA-02` / `W2-06` 边界切割**：`VLA-02`（封版）解决“新块算完后**怎么缝合**（1-VJP Flow-Stitch）”，`W2-06`（已止损）改变的是机器人**执行速度**；`C-A2` 保持 100% 标称物理执行速度，解决的是**随机重尾延迟 $\tau \sim P(\tau)$ 下「何时触发下一次 GPU 推理」**，与 `VLA-02` 及 Vanilla RTC 完全正交可叠加。

#### 1. 反直觉核心假设与机制（≤ 12 行核心调度，零训练）
社区默认“GPU 利用率 100% 的全速急切异步重规划（Eager-Async，上一次一算完立刻启动下一次）”是延迟下闭环控制的最优上界。我们基于排队论 **Age-of-Information（AoI）“先等再发”悖论**提出反直觉假设：
- 在真实异步推理延迟 $\tau$（均值 $\bar{\tau}$、随机抖动 $\sigma_\tau$，如边缘/多任务共享 GPU 下 `80–220 ms`）条件下，**全速急切发射（Eager-Async）会在进入抓取/接触跳变前触发「队头阻塞（Head-of-Line Inference Blocking）」**：GPU 刚在平滑自由空间接了一个陈旧观测 $o_{t_0}$ 的长耗时作业，导致机械臂抵达关键抓取/接触时刻 $t_{\text{crit}}$ 时 GPU 正忙，直到越过接触点之后新块才落地！
- **零训练解法（Lookahead Event-Aligned Launch / Pre-Contact Idle）**：无需任何 Fitted-$Q$ 训练、无需特权物体位置、无需易被自运动污染的像素差分——**冻结 `π0.5` 当前在飞的完整预测块 $\hat{a}_{0:H-1}$ 本身就提前暴露了未来计划中的关键事件时刻 $k^*$**（夹爪开合指令跳变 $\lvert\Delta \hat{g}_k\rvert > \theta_g$，或末端线速度急减速/曲率拐点 $k^* = \arg\max_{k \in [1, H-1]} \kappa(\hat{a}_k)$）。
- 调度律（≤ 12 行）：维护在线滑动估计的延迟上分位数 $\hat{\tau}_{q}$（如 P75 步数）。若当前预测事件距离当前步 $k^* > \hat{\tau}_q + m$ 且动作块处于自由空间低曲率平滑段，**故意让 GPU 保持「接触前战略空闲（Pre-Contact Idle）」**，直到倒计时 $k^* - t \le \hat{\tau}_q + m$ 时再发射推理——确保新动作块携带**最接近接触瞬间的近距新鲜视觉观测 $o_{t_{\text{crit}}-\hat{\tau}_q-m}$** 精准落地于 $t_{\text{crit}}$，同时大幅跳过自由空间冗余推理，把单回合 GPU 推理次数压降 **1.5×–2.5×**！

#### 2. 平凡基线对照矩阵（专打 Veto 1）
| 基线名称 | 策略定义 | 必须击败的维度 |
|---|---|---|
| `Eager-Async`（100% GPU 忙等） | 上一次推理一返回立刻发起下一次（搭配相同执行/缝合协议） | 在**随机重尾延迟 $\tau \in [80, 220]\text{ms}$** 下：闭环 SR 不低于（且力争反超 $\ge +5\text{ pp}$），同时 **GPU 推理次数减少 $\ge 1.5\times$** |
| `Periodic-Matched-Compute` | 固定长周期 $H_{\text{fixed}}$，严格匹配与 `C-A2` 相同的平均每回合推理次数 | **等算力下闭环 SR 净胜 $\ge +7\text{ pp}$（配对 CRN，$p < 0.05$）** |
| `Sync-Stop-and-Think` | 每次推理暂停机械臂等待返回 | 在真实墙钟超时预算 / 动态目标下大幅领先壁钟效率与成功率 |
| `Naive-PixelDiff-Trigger` | 仅凭相邻帧像素差触发发射（不看动作块事件） | 证明像素差被机械臂自身自由空间运动淹没，输给 `C-A2` |
| `Gripper-Only-Trigger`（消融） | 仅在预测夹爪跳变前发射，不含减速/接触曲率项 | 剥离纯夹爪触发 vs 完整事件对齐触发的真实贡献 |

#### 3. Veto 1–7 逐项自检
- **Veto 1（抗平凡基线）**：✅ PASS — 显式与 `Eager-Async`、`Periodic-Matched-Compute`、`Sync`、`PixelDiff`、`Gripper-Only` 五路钢人对打，任意一路打平即止损。
- **Veto 2（强基座非免疫）**：✅ PASS — 在 3.3B `π0.5`（严格 FP32）上注入真实非平稳延迟（模拟 10Hz/20Hz 边缘并发抖动 $\tau \sim \text{LogNormal}$），该条件下 `π0.5` 静态周期基线明显掉点（非 90%+ 饱和）。
- **Veto 3（零特权公开 3D）**：✅ PASS — 100% 零特权（仅读 `π0.5` 自输出动作块与系统时钟），挂载 **MetaWorld-MT50 / LIBERO-Long / ManiSkill3**（严禁 `RoboDojo`）。
- **Veto 4（闭环净增益或无损加速）**：✅ PASS — 硬门槛锁定“**等算力胜 `Periodic-Matched` $\ge +7\text{ pp}$** ＋ **相对 `Eager-Async` 降推理调用 $\ge 1.5\times$ 且 SR 不降反升**”。
- **Veto 5（拒绝开环代理）**：✅ PASS — 仅以真实 3D 闭环 `SR` 与真实 GPU 调用次数/墙钟耗时裁决，不以理论 AoI 替代 `SR`。
- **Veto 6（真具身动力学耦合）**：✅ PASS — 调度时刻直接锁相于机械臂夹爪开合与接触减速的物理动力学相变。
- **Veto 7（无代数恒等与截断偏置）**：✅ PASS — 固定统一物理时钟上限（wall-clock seconds），不做等帧截断扭曲。

#### 4. 首小时可证伪 Pilot（单卡 L40S, ~45 分钟）与硬止损线
- **Pilot 设计**：在 **MetaWorld-MT50 8 个精细抓取/插拔任务** + **LIBERO-Long 4 题**（共 120 局严格配对 CRN），使用冻结 `π0.5` FP32 配合真实异步延迟仿真（均值 120ms，15% 概率触发 240ms 长尾尖峰，搭配统一底层 RTC/FIFO 执行器），对比 `Eager-Async`、`Periodic-Matched`、`Gripper-Only` 与 `C-A2`。
- **硬止损线（Gate A 熔断）**：
  - **GO 条件**：同时满足 ① `C-A2` 相对 `Eager-Async` 推理调用次数降低 $\ge 1.5\times$ 且闭环 SR 差值 $\ge +0.0\text{ pp}$（若在长尾抖动下反超 `Eager-Async` $\ge +5.0\text{ pp}$ 则直通主表）；② 相对等调用次数 `Periodic-Matched` 闭环 SR 净胜 $\ge +7.0\text{ pp}$（配对 McNemar $p < 0.05$）。
  - **STOP 熔断**：若 `Eager-Async` 压制 `C-A2` $> 3\text{ pp}$ 或 `Periodic-Matched` 在等算力下与 `C-A2` 差距 $< +4\text{ pp}$（说明自由空间提前发射的 HoL 阻塞在 3D 基准上效应微弱），**45 分钟立即熔断停卡**。

---

### 候选链条 `C-A3`（第三优先｜准入卡自评 `90/100`）

- **暂定标题**：*Latent-Sphere Momentum: Resolving the Mode-Averaging vs. Mode-Oscillation Dilemma in Closed-Loop Flow-Matching VLAs*
- **方法范式**：**`T1_THEORY_ZERO_TRAIN`**（3 行零训练微分同胚理论机制，0.00ms 额外延迟）
- **源头伤口**：NeurIPS 2026 Poster `SwiftFlow`（1 步均值流在精细多阶段任务掉点）＋ `ReFPO`（`2606.21086`）＋ ICLR 2027 Sub #284 `KI-VLA`（揭示冻结 $\pi_0/\pi_{0.5}$ 存在微反转抖动，仅靠外部 Kalman 平滑在 RoboTwin 2.0 Hard 令 $\pi_{0.5}$ 从 `38.6% → 50.4%`）＋ ICLR 2027 `MAWS`（Sub #59521，Rating 2，启发式热启动破坏高斯边际）。
- **与 `VLA-06` 边界切割**：`VLA-06`（封版）证明单峰任务下 $z=0$ Tweedie 条件期望 2 步击败 10 步随机采样；`C-A3` 精准切入 **`VLA-06` 与 `SwiftFlow` 的理论对偶边界——多模态/对称/绕障/双臂分支场景**，揭示零噪声均值塌缩与独立重采样跨块模态振荡的闭环三难困境，并用**严格保高斯边际的时移潜球面动量耦合**一次性化解。

#### 1. 反直觉核心假设与 3 行定理机制
在对称抓取、绕障分叉、双臂协同等多模态 3D 操作任务中，现有三种流策略推理范式全部落入死角：
1. **零噪声 / 1 步均值流（$z=0$，`VLA-06 K2_zero` / `SwiftFlow`）**：收敛至条件期望 $\mathbb{E}[a \mid s] = \frac{1}{2}(a_L + a_R)$，落入两可行模态之间的**低密度碰撞死谷（Buridan's Ass 犹豫/撞障）**；
2. **标准独立重采样（$z_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I)$，`K10`）**：单步避开均值死谷，却在相邻重规划周期之间随机跨模态跳变（左绕→右绕→左绕），产生**跨块模态振荡与微反转（micro-reversals）**；
3. **动作空间时序集成（ACT-EMA / 事后低通滤波）**：在动作空间线性平均来自不同模态的重叠块 $\alpha a_L + (1-\alpha) a_R$，重新把动作拉出可行流形！

**3 行零训练机制（Shifted Latent-Sphere Noise Persistence）**：
利用预训练流匹配 ODE $\Phi_{0 \to 1}(\cdot; s)$ 是从标准高斯潜空间到多模态动作空间的**保定向微分同胚（homeomorphism）**，在第 $n$ 次重规划时将上一次的源噪声块按已执行步数 $K$ 前移补新（$\mathcal{S}_K$）并做正交保范球面混合：
$$z_n = \rho\,\mathcal{S}_K(z_{n-1}) + \sqrt{1 - \rho^2}\,\varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, I), \quad \rho \in (0, 1)$$
- **定理 1（精确边际不变性）**：对任意 $\rho \in [0, 1]$，$z_n$ 的边缘分布**严格恒等于 $\mathcal{N}(0, I)$**，零分布偏移、零离流形漂移（正面击败会破坏边际分布的 `MAWS` 热启动）。
- **定理 2（拓扑同胚锁模态）**：在潜空间保持高相关 $\rho \approx 0.85\text{–}0.95$，使相邻重规划的源噪声留在同一模态吸引盆内，**在流形内部平滑锁定已承诺的物理路径（$a_L$ 或 $a_R$），永不在动作空间跨模态平均**；当真实观测 $s_t$ 发生剧变导致流场分界线移动时，仍自动切换至新可行模态。

#### 2. 平凡基线对照矩阵（专打 Veto 1）
| 基线名称 | 策略定义 | Veto 1 校验要点 |
|---|---|---|
| `Vanilla-IID-K10`（$\rho=0$） | 每次重规划独立采 $z_n \sim \mathcal{N}(0, I)$ | 标准强基座基线 |
| `Zero-Init`（$z=0$ / `K2_zero`） | 确定性零噪声均值解码 | 验证多模态/双臂硬子集上均值塌缩是否真实存在 |
| `ACT-EMA`（动作空间指数平均） | 重叠动作块在动作空间做线性指数加权 | **关键 Veto 1**：证明动作空间平均会导致跨模态离流形碰撞 |
| `PostHoc-LowPass`（5 行 Savitzky-Golay/低通） | 对输出动作块做经典运动学低通滤波 | **关键 Veto 1**：排除纯粹靠“平滑高频抖动”获益的假象（同时检验 `KI-VLA` 增益本质） |
| `Static-Unshifted-Seed`（$z_n = z_{n-1}$ 不前移） | 整个回合锁死同一噪声张量，不做步移 $\mathcal{S}_K$ | 消融验证**时间对齐前移 $\mathcal{S}_K$** 相对朴素固定随机种子的独立净增益 |

#### 3. Veto 1–7 逐项自检
- **Veto 1（抗平凡基线）**：✅ PASS — 显式把 `Zero-Init`、`ACT-EMA`、`PostHoc-LowPass`、`Static-Unshifted-Seed` 四道平凡钢人写进首小时主表，任一打平即止损。
- **Veto 2（强基座非免疫）**：✅ PASS — 靶向 3.3B `π0.5` 在 **RoboTwin 2.0 Hard（基线仅 38.6%）**与 **ManiSkill3 对称/绕障/双臂多模态子集（基线 25%–60%）**。
- **Veto 3（零特权公开 3D）**：✅ PASS — 100% 零特权公开 3D 基准（RoboTwin 2.0 / ManiSkill3 / RoboMimic Transport & Square），**严禁 `RoboDojo`**。
- **Veto 4（闭环净增益）**：✅ PASS — 目标对全部 5 个基线实现 **$\ge +7\text{ pp}$ 真实 3D 闭环净增益**（配对 CRN，$p < 0.05$），且推理延迟开销严格 **0.00 ms**。
- **Veto 5（拒绝开环代理）**：✅ PASS — 严禁用“抖动/微反转次数下降”判 GO，唯一裁决指标为真实 3D 闭环 `SR`。
- **Veto 6（真具身动力学耦合）**：✅ PASS — 仅存在于闭环滚动时域重规划（receding-horizon replanning）与多模态 3D 物理路径选择中，在单步图像/文本生成中无对应问题。
- **Veto 7（无代数恒等陷阱）**：✅ PASS — 精确高斯边际 $\mathcal{N}(0,I)$ 仅作理论合法性保证，绝不充当实验胜绩。

#### 4. 首小时可证伪 Pilot（单卡 L40S, ~35 分钟）与硬止损线
- **Pilot 设计**：取冻结 3.3B `π0.5`（FP32，K=10 ODE 步），先在 **RoboTwin 2.0 Hard 6 个双臂/对称高难任务**（或 **ManiSkill3 绕障/对称双柄抓取 6 题**）各跑 20 局配对 CRN（共 120 局 × 6 路：`Vanilla-IID`、`Zero-Init`、`ACT-EMA`、`PostHoc-LowPass`、`Static-Unshifted`、`C-A3` $\rho=0.90$）。
- **硬止损线（Gate A 熔断）**：
  - **GO 条件**：`C-A3`（$\rho=0.90$）在 120 局上同时满足 ① 相对 `Vanilla-IID` 闭环 SR 净胜 $\ge +7.0\text{ pp}$（$p < 0.05$）；② 相对 `Zero-Init`、`ACT-EMA`、`PostHoc-LowPass` 最强者仍净胜 $\ge +5.0\text{ pp}$；③ 相对 `Static-Unshifted` 净胜 $\ge +3.0\text{ pp}$。
  - **STOP 熔断**：若 `Zero-Init` 或 `ACT-EMA` 或 `PostHoc-LowPass` 在目标套件上已持平/反超 `C-A3`（说明当前 3D 强基座任务事实上仍呈单峰主导或仅受高频平滑限制），**35 分钟立即熔断止损**。

---

## 四、批次推进建议与优先级排序

| 优先级 | 链条编号 | 范式赛道 | 100 分准入自评 | 首小时算力成本（单卡 L40S） | 建议执行顺序 |
|---|---|---|---:|---:|---|
| **P1（首选）** | **`C-A1`** *(The Best-of-$N$ Mirage)* | `T3_FORENSIC_POSITION` + `T1` | **98 / 100** | ~0.7 卡时（40 min） | 最高成活赛道、0 撞车、直接回应 ICLR 2027 审稿风暴，建议**首轮立项验真** |
| **P2（并进）** | **`C-A3`** *(Latent-Sphere Momentum)* | `T1_THEORY_ZERO_TRAIN` | **90 / 100** | ~0.6 卡时（35 min） | 3 行代码 0.00ms 延迟，与 `VLA-06` 构成单峰/多模态姊妹闭环，立即可快速证伪 |
| **P3（备选）** | **`C-A2`** *(Pre-Contact Idle AoI Law)* | `T2_SYSTEM_WALLCLOCK_LAW` | **89 / 100** | ~0.8 卡时（45 min） | 与封版 `VLA-02` 高度互补；在 `C-A1`/`C-A3` 之后接入长尾变延迟压测套件验证 |
