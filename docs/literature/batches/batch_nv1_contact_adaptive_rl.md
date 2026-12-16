# BATCH-NV1：去 VLA / 去 BC / 去扩散流场 · 接触丰富操控在线 RL 与自适应物理控制高吞吐选题调研

> **赛道代号**：`TRACK_ID = NV1` ｜ **更新日期**：`2026-12-13 17:38 CST` ｜ **规范版本**：`Auto-Research v4.0 (G1–G32)`
> **硬性赛道边界**：零 VLA、零 BC/模仿学习、零 Diffusion/Flow 采样去噪、全面禁用 `RoboDojo`；仅用 `l40s-1`（严格 `torch.float32`, `allow_tf32=False`）；单赛道 `Max-1` 排队令牌制。

---

## 一、四道筛选漏斗总览（9 原始点子 → 7 项 0-GPU 淘汰 → Top-1 入队 `P115` + 1 项 `Reserve-Next`）

| 编号 | 代号 | 经典理论包装锚点 | 撞车红绿灯 | 本地 57,750 篇真录用库最高近邻 | CPU 物理验算 & G27 结论 | 最终裁决 |
|---|---|---|---|---|---|---|
| **`NV1-01`** | `CC-Metric-RL` | 拉格朗日接触互补刚度张量 × 黎曼拉回度量自然策略梯度 (Pullback Metric NPG) | **YELLOW (偏绿)** | RSS'26 0.3517 / ICML'26 0.3284 (无同算子) | v2 收缩正则门控过 G27 (零效应 cond=6.6->I, 差 0.0006); 旋转刚性接触误差较 Veto1-DiagStd 降 103x | **Phase 3 Reserve-Next #1（备选接棒 ICML/RSS 2027）** |
| **`NV1-02`** | `CD-Critic` | 互补分段光滑值函数分解 × 异方差逆方差加权 TD | **YELLOW (偏高)** | ICML'26 0.3788 Focus-Then-Contact | 未跑（撞 YANN-RL 2505.07054 + HGPQ，且易被接触标志+LN+Huber MLP 打平） | **0-GPU 淘汰** |
| **`NV1-03`** | `ET-VIC-RL` | 端口哈密顿能量罐无源耗散 × 可微安全阀门 | **RED** | RSS'26 0.3320 FlashSAC | 未跑（正面撞 IIT 2503.00287 + ICRA'26 C-GMS 2511.16330 + T-RO'25 PH-SAC） | **0-GPU 淘汰** |
| **`NV1-04`** | `DC-Fisher-RL` | Feldbaum 双重控制 × Fisher 信息矩阵主动激励 | **RED-YELLOW** | IROS'25 0.3535 Kalman SysID | 未跑（正面撞 ICLR'24 Oral ASID 2404.12308 + RSS'25 2505.12214） | **0-GPU 淘汰** |
| **`NV1-05`** | `LuGre-Residual-RL` | LuGre 动态鬃毛摩擦观测器 × 残差 RL | **YELLOW (工程向)** | ICML'26 0.4181 DAWN Value Learning | 未跑（DOB/LuGre+残差 RL 高度拥挤，仿真易被质疑自造齿隙靶子且易被帧堆叠 GRU 打平） | **0-GPU 淘汰** |
| **`NV1-06`** | `TS-SP-RL` | Tikhonov 双时标奇异摄动耦合柔顺内环-RL 外环 | **RED-YELLOW** | ICML'26 0.3588 Two-Timescale SA | 未跑（撞 2026.10 奇异摄动机械臂安全证书，且快柔顺内环+慢 RL 属 VICES 惯例易被低通限幅打平） | **0-GPU 淘汰** |
| **`NV1-07`** | `FCP-RL` | 库仑二阶摩擦锥闭式可微 KKT 投影层 | **RED** | RSS'26 0.1817 asRoBallet | 未跑（撞 RA-L'25 2502.17221 + Dec'26 2612.10615 + OptLayer/SOCP 安全层家族） | **0-GPU 淘汰** |
| **`NV1-08`** | `OMIF-RL` | Uchiyama-Dauchez 绝对-相对正交分解 × 抓取零空间正定内力门控与解耦探索协方差 | **GREEN-YELLOW (最干净)** | RSS'26 0.2424 Force Policy / IROS'25 0.2183 / ICML'26 0.3216 (0 撞车) | 12-seed 3-LR 实测 75.9% vs Veto1 31.8% vs Indep 0.0%; G27 零耦合 21.4% vs 20.3% 完全中性通过 | **本轮唯一 Top-1，已建目录同步四表并顺延入队 l40s-1 P115** |
| **`NV1-09`** | `MY-ST-SAC` | Moreau-Yosida 曲率近端平滑 × 灵敏度条件调温 Off-Policy SAC | **RED-YELLOW (核弹撞车)** | ICML'26 0.2659 PAVE (Oral/Spotlight!) | 未跑（正面撞 ICML 2026 Oral PAVE 2601.22970：Critic 灵敏度/曲率比稳定 Q 梯度场） | **0-GPU 淘汰** |

### 核心淘汰法医证据（arXiv Official API 100% 实名核验）
- **`NV1-09` 核弹拦截**：撞车 **PAVE (`arXiv:2601.22970`, ICML 2026 Oral/Spotlight)** — *Stabilizing the Q-Gradient Field for Policy Smoothness in Actor-Critic Methods*，该文已直接用 Critic 灵敏度/曲率比稳定 Q 梯度场。
- **`NV1-04` 撞车拦截**：撞车 **ASID (`arXiv:2404.12308`, ICLR 2024 Oral)** 与 **RSS 2025 (`arXiv:2505.12214`)** 接触感知 Fisher 信息主动辨识。
- **`NV1-03` 撞车拦截**：撞车 **IIT Passivity-Centric Safe RL (`arXiv:2503.00287`)** 与 **ICRA 2026 C-GMS (`arXiv:2511.16330`)** + T-RO 2025 Port-Hamiltonian SAC。
- **`NV1-07` 撞车拦截**：撞车 **RA-L 2025 在线摩擦滑推 RL (`2502.17221`)** + **Dec 2026 (`2612.10615`)** + OptLayer/SOCP 安全投影层。
- **`NV1-02 / NV1-05 / NV1-06` 淘汰**：分别撞车 **YANNs (`arXiv:2505.07054`)**、DOB/LuGre+Residual RL 拥挤区与 2026.10 奇异摄动机械臂安全证书，且均面临极高 `Veto-1` 平凡基线打平风险。

---

## 二、15 篇 2025–2026 精选核验文献（全部通过 arXiv Official API 验真）

| # | arXiv ID | 会议/年份 | 细分方向 | 标题 | 一句话核心洞察与本赛道关联 |
|---|---|---|---|---|---|
| `BATCH-NV1-01` | [`2505.12214`](https://arxiv.org/abs/2505.12214) | RSS 2025 | Contact-Aware Active SysID | Behavior Synthesis via Contact-Aware Fisher Information Maximization | 将接触感知 Fisher 信息矩阵最大化嵌入轨迹与行为综合，实现物理参数主动辨识。 （直接覆盖纯离线/开环 Fisher 激励辨识（联合 ICLR'24 Oral ASID 2404.12308 构成了 NV1-04 的强撞车拦截线）。） |
| `BATCH-NV1-02` | [`2602.08557`](https://arxiv.org/abs/2602.08557) | CoRL 2026 | Constrained Sampling + Contact RL | Combining Constrained Sampling and Reinforcement Learning for Manipulation | 结合约束采样规划与强化学习攻克受约束接触操作，无需人类演示。 （说明纯交互式 RL 在紧约束接触空间中必须引入显式可行域/子空间结构才能高效探索。） |
| `BATCH-NV1-03` | [`2609.10137`](https://arxiv.org/abs/2609.10137) | CoRL 2026 | In-Hand Dual-Part Assembly RL | Assembling Two Parts in One Hand | 纯在线 RL 在单手/多指内完成两零件精密接触装配，展示高接触刚度下的 RL 探索瓶颈。 （为无演示精密装配在线 RL 提供了核心对比语境，但聚焦单手多指而非双臂闭链正交分解。） |
| `BATCH-NV1-04` | [`2509.13949`](https://arxiv.org/abs/2509.13949) | IEEE ICRA/IROS 2025-2026 | Structured Interactive Assembly RL (SHaRe-RL) | SHaRe-RL: Structured, Interactive Reinforcement Learning for Contact-Rich Industrial Assembly Tasks | 面向接触丰富工业装配的结构化交互 RL，通过动作结构化降低接触冲击与样本复杂度。 （印证无 VLA/无 BC 路线在工业精密装配中的高吞吐实操优势。） |
| `BATCH-NV1-05` | [`2610.36961`](https://arxiv.org/abs/2610.36961) | IEEE RA-L 2026 | Bimanual Non-Prehensile Friction Margins | Keeping Contact: Task-Adaptive Friction Margins for Bimanual Non-Prehensile Manipulation | 面向双臂非抓取操控的任务自适应摩擦裕度优化（Keeping Contact），动态调节防滑挤压内力。 （NV1-08 (OMIF-RL) 核心正面引用近邻：其依赖模型基规划，而 OMIF-RL 为零模型无演示在线 RL 正交子空间与解耦探索协方差。） |
| `BATCH-NV1-06` | [`2609.00771`](https://arxiv.org/abs/2609.00771) | IROS 2026 | Non-Prehensile Dynamic RL | Non-Prehensile Throwing: A Reinforcement Learning Perspective | 从纯强化学习视角系统剖析非抓取动态抛掷/滑移的接触切换动力学。 （确立纯在线 RL 在非抓取接触模态切换中的基准协议。） |
| `BATCH-NV1-07` | [`2510.19974`](https://arxiv.org/abs/2510.19974) | ICRA 2026 | Contact-Implicit MPC Pushing | Push Anything: Single- and Multi-Object Pushing From First Sight with Contact-Implicit MPC | 基于接触隐式 MPC 实现单/多物体初次所见即推（Push Anything）。 （揭示接触隐式规划对局部几何/摩擦模型的强依赖，凸显无模型在线接触自适应 RL 的互补价值。） |
| `BATCH-NV1-08` | [`2607.24036`](https://arxiv.org/abs/2607.24036) | IROS 2026 | Wrench-Augmented RL (WARL) | WARL: Wrench-Augmented Reinforcement Learning for Task-Agnostic Learning in Legged Robots | 将交互力/力矩（Wrench）先验融入任务无关 RL，提升接触稳定性与抗扰性。 （验证接触力/残差信号进入 RL 策略结构的有效性，同时提示无额外六维力传感器的本体替代需求。） |
| `BATCH-NV1-09` | [`2506.14411`](https://arxiv.org/abs/2506.14411) | ICML 2026 | Adaptive RL for Random Delays | Adaptive Reinforcement Learning for Unobservable Random Delays | 面向不可观测随机控制延迟的自适应强化学习理论与算法。 （为接触控制中的执行器滞后/随机延迟耦合提供纯 ML 顶会理论锚点。） |
| `BATCH-NV1-10` | [`2506.17868`](https://arxiv.org/abs/2506.17868) | ICML 2025 | Geometric Contact Flows | Geometric Contact Flows: Contactomorphisms for Dynamics and Control | 利用接触同胚（Contactomorphisms）从几何力学视角重构接触动力学与控制流形。 （为接触流形黎曼/几何预条件（NV1-01 CC-Metric）提供 AI 顶会高辨识度经典数学包装锚点。） |
| `BATCH-NV1-11` | [`2606.10596`](https://arxiv.org/abs/2606.10596) | ICML 2026 | Hybrid Systems Continuous Latent Fields | Embedding Hybrid Systems into Continuous Latent Vector Fields | 将非光滑混合动力学系统嵌入连续潜向量场，缓解模式切换不连续性。 （与非光滑接触模态切换（自由空间->碰撞->粘滑）的梯度方差分析高度呼应。） |
| `BATCH-NV1-12` | [`2601.21297`](https://arxiv.org/abs/2601.21297) | L4DC 2026 | Model-Free Deep QP Safety Filter | Deep QP Safety Filter: Model-free Learning for Reachability-based Safety Filter | 基于可达性的无模型深度 QP 安全滤波器，保障连续控制约束。 （凸显事后硬 QP 滤波与策略内生无偏流形参数化之间的梯度失配张力。） |
| `BATCH-NV1-13` | [`2504.17647`](https://arxiv.org/abs/2504.17647) | IEEE TAC 2025/2026 | Complementarity + CBF Control | Unifying Complementarity Constraints and Control Barrier Functions for Safe Whole-Body Robot Control | 统一线性互补接触约束（LCP）与控制障碍函数（CBF）用于全身安全接触控制。 （为拉格朗日接触互补约束提供权威控制理论母体引用。） |
| `BATCH-NV1-14` | [`2503.00287`](https://arxiv.org/abs/2503.00287) | RAS 2025 | Passivity-Centric Safe Contact RL | Passivity-Centric Safe Reinforcement Learning for Contact-Rich Robotic Tasks | 将虚拟能量罐与无源耗散约束编入接触丰富安全 RL。 （与 ICRA 2026 C-GMS (2511.16330) 共同构成 NV1-03 的高密度撞车禁区。） |
| `BATCH-NV1-15` | [`2609.13516`](https://arxiv.org/abs/2609.13516) | arXiv 2026-09 | Constraint-Grounded VIC RL | Constraint-Grounded Reinforcement Learning for Variable Impedance Control in Contact-Rich Robotic Insertion | 面向接触丰富插装的约束落地变阻抗在线 RL，基于实时力反馈安全调度阻抗增益。 （证明变阻抗在线 RL 在无演示插拔装配中具备直接落地价值。） |

---

## 三、Top-1 精品方案（已编码入队 `l40s-1` `P115`）：`NV1-08`（`OMIF-RL`）

- **英文标题**：*Orthogonal Motion and Internal-Force Subspace Online Reinforcement Learning for Contact-Rich Bimanual Manipulation*
- **推荐目标顶会**：**RSS 2027（主攻）** / **IROS 2027（兼顾，配 1–3 分钟双臂闭环装配视频）**
- **经典理论母体**：Uchiyama-Dauchez 双臂绝对-相对协同正交分解 × 抓取矩阵零空间正定内力耦合门控 × 正交子空间解耦最大熵 SAC（独立双熵温 $\alpha_{\text{abs}}, \alpha_{\text{rel}}$）。
- **三路查重最近邻与 `delta_boundary`**：正面引用 `DA-VIL`（ICRA'25, `2410.19712`）、`Keeping Contact`（RA-L'26, `2610.36961`）、`Grasp2Twist`（`2609.32064`）与 `Force Policy`（RSS'26）；本地 57,750 篇真录用库最高相似度仅 `0.2424 (RSS) / 0.2183 (IROS) / 0.3216 (ICML)`，零算子撞车。核心增量在于**零演示、零物体模型**纯在线 RL 下用无特权接触耦合门控 + 正交解耦探索协方差消除对抗内力探索崩溃，同时在无耦合自由空间精确退化为正交等距变换。
- **纯 CPU 最小物理验算 + `G27` 零效应负对照（12 seeds × 3-LR 公平扫优）**：
  - 双臂闭链未知摩擦与偏心负载：`Indep-RL` **`0.0%`** (`-27.08`)｜最强平凡 `Veto1-Center-ConstSqueeze` **`31.8% ± 30.8%`** (`-2.70`)｜**`OMIF-RL` `75.9% ± 28.9%`** (`-0.0418`，净胜 Veto-1 `+44.1 pp`)；
  - `G27` 零耦合独立自由空间负对照：`Indep-RL` **`20.3% ± 16.2%`**｜`Veto1` 崩至 `0.0%`｜**`OMIF-RL` `21.4% ± 24.2%`**（完全统计中性，零假胜）。
- **`L40S` 35 分钟 Tier-1 实验脚本蓝图**：
  - 脚本：`experiments/nv1_omif_bimanual_rl/run_tier1.py`（已过 `py_compile` 与 `audit_preflight.py` `0 ERROR`，入队 `p115_nv1_omif_bimanual_rl_tier1`，`--priority 115`）；
  - 基准：`robosuite 1.4.1 + MuJoCo 3.1.6` `TwoArmPegInHole`（双 7-DoF Panda 12-DoF `OSC_POSE`, `horizon=200`, `20Hz`，Nominal + `2.5×` 高静摩擦双套件盲测）；
  - 6 臂对照：`B0/B1/B2`（`1e-4 / 3e-4 / 1e-3` 独立 3-LR 现代 LN-SAC）、`B3`（单臂冻结 `Veto-1` 平凡钢人）、`B4`（无门控/单熵温正交基消融）、`A5`（完整 `OMIF-SAC`）；严格 `torch.float32`（`allow_tf32=False`）、`~1.6M` 参数、`log_prob` 严格 `.sum(dim=-1)`、2 seeds × 50 唯一初始态 CRN + Seed-0 `Fuse-1` 早停。
- **预填《冷水四问披露表》**：
  - **Q1（满配基线净增益）**：相对 $\max(\text{3-LR Indep-SAC}, \text{Veto1-SingleArm})$ 追求 `+6 ~ +15 pp` 诚实净增益（`< +5 pp` 立即止损，`>= +20 pp` 触发 `EXPLOSIVE_GAIN_HOLD` 7 步排雷）；
  - **Q2（分辨区与单套件拆解）**：Nominal 与 `2.5×` 高摩擦分套件独立报告 `n=100`、`W/L`、`McNemar p` 与 `95% CI`，核验处于 `25%–75%` 黄金分辨区；
  - **Q3（失效边界）**：① 双臂完全无物理耦合任务（预期 `~0 pp`，仅作非劣效护栏）；② 大幅非对称换手拓扑切换；③ 零接触阻抗超轻物；
  - **Q4（最小切片样本量）**：每套件每臂 `n=100` 独立局（每 seed 显式验证 `unique_init_states=50` + 确定性复测 100% 一致 + 记录超时失败率）。

---

## 四、Reserve-Next 强力储备（Phase 3 已完成 v2 CPU 验算升级）：`NV1-01`（`CC-Metric-v2`）

- **核心升级（解决 v1 零效应噪声退化）**：引入 Ledoit-Wolf 风格条件数收缩门控（`cond <= 25` 强制锁回 $M_c = I$），在无特权旋转刚性接触面（$K_n=1000, K_t=1, \theta=37^\circ$）上实时估计条件数 `417,569`：
  - 各向异性旋转接触回报：**`CC-Metric-v2 = -0.00626 ± 0.00213`** vs `Vanilla-PG = -0.08619 ± 0.04771`（误差降 **13.8×**）vs `Veto1-DiagStd-PG = -0.64388 ± 1.62026`（误差降 **103×**）；
  - `G27` 零效应自由空间负对照：在线条件数 **`6.6 <= 25`** 触发精确单位阵锁回，回报 `-0.00773` vs `Veto1-DiagStd -0.00713`（差仅 `0.0006`，零退化通过 `G27`！）。
- **待接棒基准**：`robosuite 1.4.1` `Door`（旋转铰链法向）+ `Wipe`（刚性接触面滑动），严格对照 3-LR SAC 与 `Veto1-FrameStack-DiagStd`（目标顶会：`ICML 2027 / RSS 2027`）。
