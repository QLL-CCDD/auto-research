# 低工作量 Bench / 评价指标 / 诊断协议高分实战手册（+ 四大方向长期复用库说明）

> **实证池（16 篇最新作，零 ICML 2025、零千人众包/重型资产、零地图/特殊外设）**：
> - **选题前沿参考（12 篇 ICLR 2027 最新中稿，均分 3.00–3.67）**：`From Ranking to Selection` (3.67)、`Coordinates Are Labels / GraFINS` (3.67)、`InCOPE` (3.33)、`Revealing After Overwriting` (3.33)、`Concept-Conditioned Scores` (3.33)、`Understanding the Limits of Latent WMs / LRC` (3.00)、`Latent Metrics / LENS & T2G` (3.00)、`Shadow Evaluation` (3.00)、`Phys-WorldBench` (3.00)、`Auditing Rectangularization` (3.00)、`Conformal Coverage for Time Series` (3.00)、`ADAC OOD Quantile Advantage` (3.00)。
> - **ICML 投稿特性对齐（4 篇 ICML 2026 Spotlight，独立分列于第四章）**：`Relative Instability of Model Comparison with CV`、`HypoSpace`、`MIRA`、`Provable Accuracy Collapse under Dimensionality Mismatch`。

---

## 一、不堆人力标注、不搭重型场景：低工作量 Bench/评价拿 3.33–3.67 高分的 5 大杠杆

观察这 12 篇 ICLR 2027 最新中稿，**真正的低工作量高分评测文绝不是“建一个 500 场景的大杂烩榜单”**，而是靠以下 5 把锋利手术刀以小博大：

1. **杠杆 ①：揭穿“常用代理指标 vs 真实选型目标”脱钩（零新模型训练，直接重审旧表！）**
   - **`From Ranking to Selection`** (`hweb3jGXCJ`, **3.67**)：学界习惯用全池秩相关 $\rho$ 评判 RL 表征代理（线性探测/有效秩）好不好，但真实选型只在乎“挑出的 Top-1 强不强”。它仅提出面向选优的 `NFoO`（归一化最优比例）并复用已有 RL 表征代理做大规模重审，零新算法就拿 **3.67**！
   - **同期 10–11 月 arXiv 热点印证**：`One-Step Prediction Fidelity Is a Poor Proxy` (`2610.19375`)、`Beyond Prediction Gain: LASR` (`2611.17775`)、`When Do Better Visual WMs Make Better Plans?` (`2611.28919`)、`CriticHack` (`2610.02527`)、`Sensorimotor Alignment` (`2610.31670`)。
2. **杠杆 ②：用极简“反例/置换压力测试”戳破捷径与作弊假象**
   - **`Coordinates Are Labels, Not Physics` (GraFINS)** (`Td87itrJu6`, **3.67**)：揭露神经物理代理公开榜上“固定朝向 + 固定来流”让模型单靠绝对坐标就能背出大半压强场（**Coordinate Shortcut**）；只做一次“改侧向/背向来流”的低成本压力测试直接打穿现有强基线，再配参考系不变图特征稳拿 **3.67**。
   - **`Concept-Conditioned Scores Can Rank Without Using Concepts`** (`aD1zhekGUI`, **3.33**)：只做一把 **10 行代码的置换负对照**——把每个概念的标签替换成同大小的随机集合，结果绝大多数稀疏字典评分排序纹丝不动，甚至把塌缩字典排第一！零大模型重训即拿 **3.33**。
3. **杠杆 ③：复用冻结开源模型/轨迹，做“内部忠实度与度量”轻量诊断**
   - **`Understanding the Limits of Latent World Models`** (`WcwDYquMvl`, `2610.37588v2`)：直接复用现成 `TD-MPC2 / DreamerV3 / LeWM`，定义等变性忠实度指标 **LRC（Latent Rollout Consistency）**，一把戳破“高任务回报 ≠ 忠实学到动力学”，并用极简注入真值速度 (`+v`) 与可逆观测混合对照，精准揪出两大像素级死因（速度不可观 + 非线性混合）。
   - **`Latent Metrics for Planning with World Models`** (`shrZrxHBY2`, `2611.05847v1`)：冻结 `LeWM` 零重训，专门诊断欧氏距离在长偏移下丧失时间区分度，用极轻量离线轨迹三元组排序（T2G）或马氏距（LENS）就把 flat LeWM 从 `32.7% → 63.0%`。
4. **杠杆 ④：把评测/审计直接建模成“极小极大边界 / 上下文推断 / 证书分解”**
   - **`Revealing After Overwriting`** (`fHnt37QnF2`, **3.33**)：只构造 2 个 4 动作极简 POMDP，就证出历史相关日志下即使覆盖与可揭示性全满，离线策略评估（OPE）样本复杂度仍指数爆炸 $\Theta(4^{-(H-1)})$，直接改写前人认知。
   - **`InCOPE`** (`oCe9jXGzQE`, **3.33**)：用合成 MDP 先验训练 Prior-Data Fitted Network，在新任务上**零微调上下文直接输出 OPE 估值**。
   - **`Auditing Rectangularization in Robust MDPs`** (`YAXalaMD3x`) & **`Conformal Coverage for Time Series`** (`Yyt95EDHQU`)：分别给出鲁棒 MDP 矩形化过度悲观的精确缺口分解证书、以及时间序列实测保形覆盖率是否真正异常的块采样假设检验。
5. **高分（3.33–3.67）vs 压线（3.00）分水岭**
   - **为什么 `Phys-WorldBench`（采了 4500 条真机 30 小时数据，工作量最大！）反而只拿 3.00，而 `From Ranking to Selection` / `GraFINS` / `Concept Scores` 工作量小 10 倍却拿 3.33–3.67？**
   - 审稿记录一针见血：`Phys-WorldBench` 辛苦建了大库，但核心发现只是温和相关性（$r=0.33\text{–}0.38$），因果能力迁移说不清；而 3.33–3.67 的低工作量文全都是**“反常识一针见血打穿社区默认假设 + 极简可复现诊断协议 + 立刻改写模型选择或给出清晰修复”**！

---

## 二、低工作量 Bench/评价类的“防钻牛角尖”三步实验闭环

低工作量评测类论文最容易犯两种极端毛病：**① 陷入重型工程泥潭**（怕审稿人嫌薄，拼命往基准里加第 30 个环境、写几万行平台代码）；**② 沦为“1+1=2 教科书常识”**（只在玩具合成数据上演示众所周知的统计性质，审稿人直接秒拒）。

从这批高分论文中，可以直接锁定**极简高分三步实验闭环**：

| 步骤 | 做什么（低工程苦力 + 保留合理探索） | 避开什么牛角尖？ | 标杆案例 |
|---|---|---|---|
| **第 1 步：构造“可控反例/负对照”检验立足点** | 用 1 个极简解析构造、随机置换负对照、或视角/来流翻转，检验旧指标是否真出现方向性反转或失明 | 先把“根本立足点是否成立”测清楚，不靠堆 50 个任务靠平均分差 2% 硬撑 | `Concept Scores` 随机替换标签排序不变；`GraFINS` 翻转来流暴露坐标捷径；`POMDP OPE` 4 动作双 POMDP 证指数下界；`LRC` 注入真值速度 `+v` 定位速度盲区 |
| **第 2 步：在现成开源模型/公开轨迹上“重排审计与机理探索”** | **免去从头重训大模型**——复用主流开源模型/公开日志，检验该问题是否实质影响真实排名或决策，并允许围绕现象做合理深挖与归因探索 | 不把精力耗在重训大基模或搭庞大工程平台上，把探索算力留给挖透现象背后的真机制 | `From Ranking to Selection` 重审 7 类代理在选优/早停中的真实得失；`LRC` 直接审计 3 大现成 WM 家族；`T2G/LENS` 冻结 LeWM 直接重测规划 |
| **第 3 步：探索建设性出路，成文即收口** | 基于前两步的真现象，探索并迭代 1 个站得住脚的新指标、审计协议或轻量修复方案（不强制一次就 10 行写死，允许在有成文潜力时做适度机制探索，同时补齐最简平凡替代对照） | 避免膨胀成“大而散的新平台”，也避免第一版简单方案没打通就草率否掉整个好问题 | `GraFINS` 补上“仅用相对来流坐标能否够用”+等参对照后稳拿 3.67；`InCOPE` 补上同先验显式贝叶斯基线稳拿 3.33 |

> **关于探索与止损的平衡（校准原则）**：
> - **保留合理探索**：只要第 1–2 步证实核心痛点/立足点真实成立，即使第一版极简修复或指标设计不够理想，仍应保留探索空间（换切口、深化机理或迭代机制），**绝不机械一刀切**。
> - **彻底否定一个 Idea 只看两条硬线**：① **根本立足点被证伪**（核心假设/痛点本身不成立）；② **所有可能方向上的优化都过于细碎，缺乏独立成文的潜力**。

> **评测类最容易在 Rebuttal 被抓的两个必防基线**：
> 1. **“最简平凡替代指标”不能漏**：例如 `GraFINS` 审稿人追问“把坐标改成相对来流+地面坐标够不够？”、`InCOPE` 审稿人追问“同先验下的显式贝叶斯估计器呢？”——在写稿前主动补上 1 个最简平凡对照，基本稳过。
> 2. **把“相关”和“因果/选型收益”分清**：像 `LRC`、`Phys-WorldBench` 一样，审稿人极敏感“你测出的指标差异到底是量纲/尺度的伪影，还是真的预测下游控制成败”——做一次尺度归一化检验 + 下游规划/选型对照就能彻底堵嘴。

---

## 三、【独立分列】ICML 2026 对低工作量 Bench / Evaluation 论文的投稿特性

> 严格基于本次完整精读的 **4 篇 ICML 2026 Spotlight**（`Relative Instability CV`、`HypoSpace`、`MIRA`、`Provable Accuracy Collapse`），仅用于对齐 ICML 投稿特性：

1. **ICML 极其宠爱“极低工程工作量 + 极高理论/统计锋利度”的评测文**：
   - `Relative Instability of Model Comparison with CV`（仅 3 张图，用 Lasso 和软阈值证 CV 比较失效）、`Provable Accuracy Collapse`（仅 13 页、2 张图，证嵌入维不匹配断崖崩至 50%）、`MIRA`（无训练条件分布样本评分 + 理论参考分布，5 张图）——**全部 0 众包、0 重型平台、单机 CPU/单卡几分钟就能复现，全部直冲 ICML 2026 Spotlight！**
2. **即便做 Benchmark，ICML 偏爱“可精确枚举真值 + 确定性验证器 + 发现普适规模塌缩律”的诊断基准**：
   - `HypoSpace` 之所以拿下 ICML 2026 Spotlight，核心不在数据量有多大，而在它把欠定推理做成**可精确枚举解空间 + 确定性验证器**（零主观人工打分），精准撕裂出“Validity 很高、但随解空间扩大 Uniqueness/Recovery 亚线性塌缩”的普适规律，并给出分层解码缓解验证。
3. **一句总结 ICML 评测文口味**：在 ICML 投 Bench/Eval，**宁可做“3 张图推翻一个全社区默认评测做法（或给出带解析参考分布的新标尺）”的锋利手术刀，绝不做“累死人但只有温和相关性的重型数据大拼盘”**。

---

## 四、已落盘的长期复用结构化论文库（随时可直接复用）

按照您的建议，已仿照 `docs/literature/good_papers/` 在工作区新建独立可复用目录（未改动原有 `good_papers/` 或任何规则文件）：
- 目录：[focused_research_pool](../README.md)
- 核心文件：
  - [focused_pool.json](../focused_pool.json)（及压缩版 `focused_pool.json.gz`）：完整结构化收录 **140 篇**四大偏好方向（`solver` / `rl` / `world_model` / `bench_eval`）干净低算力论文，严格三层分流：
    1. **`iclr2027_frontier`（49 篇）**：ICLR 2027 最新高分中稿（选题前沿主力参考）；
    2. **`arxiv_2610_2611_frontier`（75 篇）**：2026 年 10–11 月最新 arXiv 前沿新文（已避开 2612.* 同期免引区）；
    3. **`icml2026_venue_alignment`（16 篇）**：ICML 2026 代表作（含 14 篇 Spotlight，专用于对齐 ICML 投稿特性，零 ICML 2025）。
  - [upstream_lineage_map.json](../upstream_lineage_map.json)：整理 5 大经典早期上游底座（2018–2025）的“裂缝 → 2026–2027 前沿后代”谱系对照，专供上游溯源补充。
  - [INDEX.md](../INDEX.md) & [README.md](../README.md)：人类可读速查总表与复用说明。
