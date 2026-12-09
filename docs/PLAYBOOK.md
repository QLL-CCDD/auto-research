# Auto-Research 实战经验手册（Playbook）

> **目标**：沉淀面向 RSS / CoRL / ICLR / NeurIPS 等顶会具身智能方向的自动化研究经验，提高「发现问题 → 快速验证 → 迭代止损 → 成文投稿」的效率，并在全流程中**防止走偏、防止做无效工程、防止撞车、最大化 AI 审稿 + 人类 AC 双重通过率**。
>
> **维护约定**：每完成一轮文献查新、先导实验（Pilot）、失败止损或审稿模拟，必须向本文件追加条目（特别是 **§6 踩坑与走偏复盘日志**）。

---

## 1. AI 审稿人（LLM-as-a-Reviewer）评分偏好与高频扣分模型

基于 2025–2026 年 ICLR / NeurIPS 对 LLM 辅助审稿的实证研究，以及顶会实际审稿结构，当审稿人重度依赖 AI 辅助审稿时，论文能否拿高分取决于以下 **“5 个强加分项 + 6 个一票否决雷区”**：

### ✅ AI 审稿人最容易给高分（Strong Accept / Oral）的 5 个特征

1. **反直觉但逻辑自洽的实证现象（Surprising Empirical Discovery）**
   - 开篇用一张极其干净的受控实验图直接“打脸”一个社区默认共识（例如：*“大家都以为验证集 MSE 降了策略就变好，或者以为给 Flow Policy 采样更多噪声就能提升瓶颈成功率——实测数据证明恰恰相反，且存在清晰的相变阈值”*）。
   - AI 审稿人对 **“Problem Formulation 清晰 + 现象可量化 + 原因说得通”** 的论文天然极度宽容且会给极高 Novelty / Significance 分数。
2. **对审稿人“略显陌生但一听就极有道理”的问题切口（Unfamiliar-yet-Inevitably-True Gap）**
   - 避开极度拥挤的纯卷榜词条（如“又提出一个新 VLA 骨干涨 2%”“又换了一个 attention 融合”），AI 会立刻检索出几十篇相似工作并扣 `Incremental / Limited Novelty`。
   - 优先选择**跨领域借刀切入的新视角**：例如用**控制论的流形法向收缩（Transverse Contraction）**审视离线模仿学习 checkpoint 选择，或用**生成映射雅可比奇异谱（Jacobian Null-Space Collapse）**解剖 CoRL 2025 最火的潜空间 RL（DSRL）与测试时缩放（RoboMonkey）。审稿人第一眼会觉得新鲜，第二眼会觉得“这太本质了，居然之前没人这么测过”。
3. **「诊断指标 → 机理归因 → 极简干预」的三段式闭环（Diagnose → Explain → Fix）**
   - 只做分析不给解法，容易被喷 `No actionable method`；只给复杂拼装模块不做机理分析，容易被喷 `Heuristic / Ad-hoc / Lack of insight`。
   - 黄金结构：**现象暴露（1–2 个清晰指标） → 简洁形式化/理论解释（1 个命题或分解式） → 极简无 hack 干预（3–10 行核心代码，零复杂超参） → 跨任务/跨架构闭环验证**。
4. **声明与证据 100% 严格对齐（Zero Overclaiming）**
   - AI 审稿人极其擅长抓取「摘要吹太大、正文实验没支撑」的矛盾（`Claims not supported by evidence`）。每一条核心 Claim 必须在正文中有一一对应的定量表格、消融或反事实实验支撑。
5. **附录与细节零硬伤（AI 审稿人 50%+ 弱点来自扫读细节与附录）**
   - 2026 年实证发现：LLM 审稿人超过一半的 critique 会从附录、超参表、复现细节、缺失基线和实验设置裂缝里挖出来。
   - **防御策略**：正文+附录严格自洽；明确报告随机种子数（≥3–5 seeds）、均值±标准差/95% CI、计算开销、公平超参调优、失败案例（Failure Cases）和诚实的局限性（Limitations）。

### ❌ AI 审稿人高频扣分 / 一票否决的 6 大雷区

| 雷区 | AI 审稿人典型评语 | 防御铁律 |
|---|---|---|
| **1. 撞车 / 伪新意** | "Very similar to [2025/2026 paper X], delta is incremental" | 立项前强制做 **3 轮关键词变体查新**（搜 2025–2026 RSS/CoRL/ICLR/arXiv），明确写清与最接近 3 篇论文的**本质边界差异** |
| **2. 只有 Toy 实验 / 缺现实连接** | "Only validated on synthetic 2D environments" | Pilot 可以用受控物理仿真快速打穿机理（省 90% 时间），但立项进入中后期**必须**对接标准具身基准（如 LIBERO / RoboMimic / ManiSkill3 / PushT / `a2r` 接触密集 6-DoF 操作） |
| **3. 缺最直接强基线** | "Missing comparison with obvious baseline Y" | 任何指标或算法必须对比当前最直接的 2025–2026 SOTA 基线（例如 checkpoint 选择必比 Val Loss / Action MSE / RACE / Jacobian Norm；潜空间微调必比 Vanilla Best-of-N / DSRL / Action Residual） |
| **4. 效应量太弱 / 统计不显著** | "Improvements are marginal and within noise" | 先导实验阶段就设硬门槛：**现象级对比差异至少 ≥15–20% 绝对值或相关性 Δρ ≥ 0.30**，否则直接放弃该方向，绝不靠调 seed 硬凑 |
| **5. 靠复杂工程堆料取胜** | "Too many moving parts, unclear what helps" | 干预方法严禁超过 1–2 个核心组件，每个组件必须有独立消融证明不可替代 |
| **6. 隐含假设未检验** | "Relies on unverified assumption Z" | 主动做反例测试（什么时候我们的方法也会失效？边界条件是什么？），自己先写进 Limitations |

---

## 2. Auto-Research 防走偏红绿灯工作流（4 阶段漏斗）

为了避免在错误的方向上浪费几天算力与写代码时间，强制执行以下 **4 阶段门禁漏斗**：

```text
Stage 0: 顶会痛点扫描 + 3轮查新排雷 (1–2h)
   └─ 门禁 G0：能一句话说出“社区默认假设 X 错在哪 + 与最接近 3 篇 2025/2026 论文的本质区别”？
        ├─ 否 → 立刻淘汰或重构切口
        └─ 是 ↓
Stage 1: 极简先导现象实验 Pilot (10–60 min 单卡 GPU)
   └─ 门禁 G1：能否在受控物理环境/已有真实轨迹上，复现出**强、稳、反直觉、可量化**的核心现象？
        ├─ 否（效应弱 / 只在极端参数下出现 / 基线其实已经解决）→ 立即止损记录原因，切换候选池下一题！
        └─ 是 ↓
Stage 2: 极简干预验证 + 反事实排查 (2–6h 单卡)
   └─ 门禁 G2：基于机理提出的 5–10 行极简方法，是否在不调魔术超参的前提下稳定击败强基线（多 seed）？
        ├─ 否（发现现象真实但解法无效，或纯靠附带正则起效）→ 重新诊断机理或退回纯分析/基准路线
        └─ 是 ↓
Stage 3: 跨基准扩展（标准 3D 具身仿真 / 真实机器人数据 / 开源 VLA）+ 模拟 AI 审稿压力测试
   └─ 门禁 G3：用严格模拟 AI 审稿 Prompt 挑刺 2 轮，补齐所有消融与边界实验后定稿！
```

---

## 3. 防走偏六条铁律（Anti-Drift Rules）

1. **现象先于方法（Phenomenon Before Method）**
   - 严禁还没看到明确失效现象就开始写几千行复杂框架！先写 ≤300 行的干净诊断脚本，把“现有方法到底怎么死的、死在哪个指标上”打成冷冰冰的数字和图表。
2. **先控变量、后升维度（Controlled Physics First, Then High-Dim VLA）**
   - 在 7B VLA 上直接调试假说，一次实验要数小时，极易陷入工程泥潭把“代码 bug / 归一化错误”当成“科研发现”。
   - 正确姿势：先在 **毫秒级闭环的受控连续物理操作环境 + 真实机器人低维/多模态轨迹** 上把机理和数学关系验证到无可辩驳，再迁移到大型标准基准（LIBERO / ManiSkill3 / `a2r` / LeRobot VLA）。
3. **永远先给强基线“拉满公平待遇”**
   - 不要为了衬托新方法故意把 baseline 写弱（比如用过小网络、欠训练、乱设学习率）。先把 baseline 调到合理强水平，再看问题是否依然顽固存在——**只有连强基线都躲不过去的系统性失效，才是真问题**。
4. **单次实验不超过 2 个核心假说**
   - 每个 `expXX_*` 目录只验证 1–2 个清晰可证伪的假说（写明 `H1 / H2` 和提前定好的成功/失败判据 `Pass/Fail Criteria`），禁止边跑边改口水结论（防止事后编故事 HARKing）。
5. **所有结论必须落在可复现产物上**
   - 每个实验目录必须保留：`run_pilot.py`（一键复现）、`results/metrics.json`（完整数值）、`results/summary.md`（现象解读与下一步决策），严禁只把结果留在聊天记录里。
6. **快速止损是高产的核心能力**
   - 如果一个候选方向在 Stage 1 Pilot 里需要疯狂调参才能勉强看到一点现象，**立刻标记 `STOPPED / REJECTED` 并记入经验日志**，果断切到候选池下一题。能用 1 小时证伪 3 个伪命题，比花 2 周死磕 1 个弱结论值钱 10 倍。

---

## 4. 选题评估打分卡（用于快速给候选 Idea 排序）

每个候选方向按以下 6 项打分（每项 1–5 分，总分 30 分，**≥23 分且无单项 ≤2 分**才进入 Stage 1 Pilot）：

| 维度 | 含义 | 满分标准 (5分) |
|---|---|---|
| **陌生感与新意 (Novelty)** | 审稿人是否耳目一新且无近期直接撞车 | 2025–2026 无同机制论文，跨学科切口眼前一亮 |
| **问题合理性 (Plausibility)** | 审稿人读完 1 段是否觉得“确实是个大问题” | 直击当前主流范式（VLA/Flow/Diffusion/RL）核心痛点 |
| **AI 审稿友好度 (AI-Review Fit)** | 结构是否清晰、易形式化、易做完整消融 | 有干净数学分解 + 明确诊断指标 + 极简方法 + 无争议指标 |
| **先导验证速度 (Pilot Speed)** | 现有单卡算力多久能打出第一手硬现象 | ≤30 分钟在单卡 4090/5090 跑完多 seed 闭环验证 |
| **上限潜力 (Ceiling)** | 跑通后能否扩成 RSS/CoRL/ICLR 正文甚至 Oral | 结论跨架构、跨任务普适，不绑死单一私有场景 |
| **方法简洁度 (Simplicity)** | 核心解法是否优雅无 hack | 核心公式 1–2 行，代码改动 ≤20 行，超参不敏感 |

---

## 5. 模拟 AI 审稿自检 Prompt 模板（投稿与阶段复盘必跑）

每次完成 Stage 2 或论文初稿，强制用以下视角自我拷打：
1. **Novelty Audit**：列出最接近的 3 篇 2025–2026 RSS/CoRL/ICLR 论文，如果审稿人说“这不就是论文 X 的变体吗”，核心反驳依据是什么？
2. **Claim-Evidence Matrix**：把所有宣称逐条列出，哪一条目前只有直觉、还没有对应表格或图？
3. **Confounder Check**：观察到的现象有没有可能是“欠训练 / 学习率太大 / 归一化问题 / 步长不匹配”造成的假象？做过控制变量了吗？
4. **Failure & Boundary**：在什么任务或条件下，这个现象会消失、我们的方法会退化？

---

## 6. 踩坑与走偏复盘日志（持续追加）

### [2026-12-08] 初始建库与首批文献查新经验
- **经验 1（2026 年查新必须覆盖到 RSS/CoRL 2026，不能只停留在 2025）**：
  - 本次最初脑暴了 6 个方向，但查新 2025–2026 文献后立刻排雷了 4 个已极度拥挤的赛道：`AdaVLA/CAT-Flow`（流场曲率与自适应步数）、`RTC/BID/F2S-VLA`（异步 chunk 拼接）、`VLA-Pruner/QuantVLA/GLUESTICK`（VLA 剪枝量化）、`Immiscible Diffusion`（多模态路径交叉）。**提前 15 分钟做精准查新直接省下了几周白干！**
- **经验 2（区分“表面关键词撞车”与“深层机理空白”）**：
  - 比如离线 checkpoint 选择已有 `RACE`（2025/2026），但深挖细节发现它只在专家轨迹 *on-manifold* 测动作偏差累乘，**并未测量闭环误差演化的真正决定项——流形法向恢复反馈（Transverse Restoring Jacobian）**；而传统 Jacobian 范数惩罚又错误地把法向恢复梯度一起压平。这就是极佳的“切口升级”。
  - 同理，`DSRL` / `RoboMonkey`（CoRL 2025）已非常火，但它们默认潜噪声 $z \mapsto a$ 在全任务相位都同样可控——**尚未有人系统量化并揭示精细接触瓶颈处 $J_z G_\theta(z; s)$ 的「相位依赖各向异性零空间坍缩」**，直接解释了 Test-Time Scaling 与 Latent RL 在精细任务上失效的根本原因。
- **经验 3（工具链避坑）**：
  - 本地 `gh` 登录在 `QLL-CCDD` 而默认 SSH 密钥可能绑定其他账号时，直接使用 `gh repo clone` / `gh auth setup-git` 走 token，避免 `git clone git@github.com:...` 卡住或报权限错。
- **经验 4（致命引用防幻觉铁律：arXiv Official API 标题反查）**：
  - 实测发现搜索引擎/LLM 摘要会拼错近期论文的 arXiv 编号（本次把 `RACE` 误报为 `2611.02324`，经官方 API 反查那是生命科学细胞染色论文，真正编号为 `2611.05838`）。
  - **硬规则**：所有进入论文引用池与本地 PDF 库的文献，**必须先跑 `papers/verify_arxiv.py` 经 arXiv 官方 API 按标题校验真实编号与摘要**，严禁直接照抄搜索摘要里的 ID！
- **经验 5（Windows PowerShell → Linux SSH 避坑）**：
  - PowerShell 会把双引号内的 `$HOME`、`$$` 和内置只读变量 `$pid` 提前在本地展开或报错。远程跑实验统一将执行命令写成独立 `.sh` 脚本 `scp` 上传后 `sed -i 's/\r$//'` 再执行，并用 `$rpid` 代替 `$pid`。
- **经验 6（VAL-02 首轮 Pilot 教训：警惕完美 Oracle 掩盖基线副作用）**：
  - 在 `VAL-02` Pilot 中，我们用完美无噪 Oracle Verifier 测试 `Best-of-N` 和 `DSRL`，这极其有力地证伪了它们（哪怕有上帝视角照样 `0.0%`）；但同一个完美 Oracle 却帮粗暴的 `iso_action_noise` 兜了底（完美筛掉了它在自由空间产生的所有撞障废样本），导致初版 `NSCS` 在自由空间保护先验的优势没被测出来。
  - **规则**：证明现有方法“理论上限锁死”可以用 Oracle；但对比“安全/高效探索干预方法”时，**必须使用带噪 Verifier 或真实无 Oracle 在线 RL（PPO/SAC）**，才能真实暴露粗暴动作噪声对流形先验的破坏！
- **经验 7（VAL-01 首轮 Pilot 洞察：生成式策略正则必须在速度场层对齐）**：
  - 在 `VAL-01` Pilot 中，5 行 `CTRC` 把 MLP 扰动闭环成功率从 `21.6%` 暴拉到 `99.2%`（+77.6%），但在 Flow Matching 终态（穿过 4 步 ODE 反传）仅涨 +3.1%。说明对 Flow/Diffusion 策略施加结构正则时，不应只惩罚多步采样终态，而应直接作用于**单步速度场 $v_\theta(x_t, t, s)$** 避免梯度稀释与中间时间步捷径残留；同时离线选模跨不同 chunk 长度 $k$ 时必须计入开环执行视域 $k$ 的误差放大。

### [2026-12-09] Stage 2 深度实验与原文精读实战经验
- **经验 8（黄金 Motivation 挖矿法：直读最新顶会原文的 Limitations / Discussion 段）**：
  - 精读下载到本地的 3 篇核心 PDF 原文后，直接挖出原作者亲口承认的头号未解盲区，作为论文开篇动机无懈可击：
    - `RACE` (*arXiv:2611.05838*, Sec. 5, p.11) 亲口承认 on-manifold 动作方差 *"cannot establish whether a candidate policy would recover from an error or predict its behavior at unseen states induced by its own actions"* → 完美锚定 `VAL-01`。
    - `DSRL` (*CoRL 2025 Oral, arXiv:2506.15799*, Sec. 6 & Limitations p.18) 亲口承认 *"A highly concentrated action distribution might not provide enough 'options' ... our approach does not currently offer a clear way to quantify in advance how much improvement is possible"* → 完美锚定 `VAL-02`。
- **经验 9（切勿想当然做“对称中点差分”：先核验 OT Flow 边界微分恒等式）**：
  - 在 `VAL-01 Stage 2` 中，原直觉以为在共享中点 $\bar{x}_t$ 上强迫 $v_\theta(\bar{x}_t,t,s_j) - v_\theta(\bar{x}_t,t,s_i) = \Delta a^*$ 可杜绝 $x_t$ 泄露；结果实证全线崩盘（`0.0%–6.5%`）。第一性原理推导立破谜团：OT 直线流精确速度差在共享点处是 $\frac{1}{1-t}\Delta a^*$ 而非 $\Delta a^*$！乘上 $(1-t)$ 可修好 Clean（`98.4%`）但受 $(1-t)^2$ 末段梯度衰减限制；唯有**耦合噪声沿各自路径 $x_t^k=(1-t)z+t a_k$ 的 `v-CTRC`** 同时满足无偏 OT 恒等式 + 全时间等权梯度，一举把 6-DoF Flow Matching 从 `24.2% → 90.6%`（且比 ODE 反传快 `2.2×`）！
  - **启示**：意外的负面消融结果只要立刻回溯第一性原理证明并补一组定向消融，往往能直接升华为整篇论文最吸睛的 **Proposition + 消融阶梯**！
- **经验 10（Action-Chunking 的“双重零空间”陷阱与自校准阈值）**：
  - 在 `VAL-02` 中，对展开的 $H \times d_a$ 动作块直接做协方差特征分解，会把“所有相位都存在的时间平滑冗余零空间”和“仅接触瓶颈才出现的物理坍缩零空间”混为一谈；必须在物理控制空间 $\mathbb{R}^{d_a}$ 上做协方差分解并沿时间轴光滑广播，且阈值 $\tau$ 须匹配真实特征值谱的对数中点 $\sqrt{\mathrm{median}(\sigma_{\max})\cdot q_{20}(\sigma_{\min})}$，绝不能凭直觉拍大于切向标准差的常数。
- **经验 11（警惕历史观测引入的 Causal Inertia Shortcut / 速度方差泄露）**：
  - 在 `VAL-02 Stage 2b` 中尝试把上一步速度 `prev_vel` 塞进观测以减少分叉点横跳，结果立刻触发了经典惯性捷径（Causal Confusion）：Flow 策略偷懒复制 `prev_vel`、切向速度方差被 `prev_vel` 泄露归零，标称 SR 反而从 `82.8%` 暴跌至 `28.9%`！发现后 10 秒果断止损，改用**纯位姿观测 + 标准 Action-Chunking (`H=6, k=4`)** 彻底治本。**教训：看首分钟日志发现基础模型标称指标异常时，立刻 `kill` 止损排查根因，绝不硬等 10 分钟跑完废数据！**

### [2026-12-09] Stage 3 真实 3D MuJoCo RoboMimic 7-DoF 基准实战经验
- **经验 12（3D 物理基准必须先做 5/5 回放逐维对齐校验 + `hard_reset=False` 防并发文件锁）**：
  - 对接 Stanford RoboMimic `v141` + `robosuite==1.4.1` 时，务必先回放 5 条官方人类演示核对实时观测与 HDF5 误差（本轮确认 `1.1e-7 ~ 4.2e-7`，15/15 全通，同时提前避开实时键名 `object-state` vs HDF5 键名 `object` 的大坑！）。
  - 多进程并发评测 MuJoCo 必须设 `hard_reset=False` 并错开 worker 冷启动（0.08s），否则 `robosuite` 默认 `hard_reset=True` 反复重建 XML 会触发 16 进程争抢读取 `.obj` 报错；开启 `hard_reset=False` 同时还能将 `reset()` 提速 **5×**。
- **经验 13（真实人类遥操作数据的“收缩偏置 Shrinkage Bias”规律 — Proposition 2）**：
  - 在合成无噪专家数据上，平方误差型指标（Val MSE、Exact RACE、OMN、平方误差 TRS）表现正常；但在**真实含噪人类遥操作 3D 数据**（`Can` & `Square`）上，任何含 $\|\hat{a}\|^2$ 二次项的指标都会系统性偏爱把梯度压平的过平滑模型（如 `mlp_iso_jac` 拿全场最低 MSE 与 3.4× RACE，真实 3D 闭环却崩至 `0%–12.5%`！）。
  - **解法**：使用对零均值人手噪声天然无偏的**线性有向恢复对齐 `trs_cos` × 恢复增益幅值 `||∂π/∂s||_F`（`DRG`）**，在真实 3D `Can/Square` MLP 池内直接将相关性从 `-0.76/-0.95` 逆转至 `+0.95/+0.53`！且跨架构评测必须严格统一 EMA 与采样口径，绝不让某架构独享多样本均值平滑红利。
- **经验 14（真实 3D 复杂接触瓶颈的零空间是“随姿态旋转的局部子空间”）**：
  - 在真实 3D `NutAssemblySquare` 方柱插入瓶颈，固定世界坐标轴的 `Ctrl_XY` 混入了姿态旋转，看不出明显单轴骤降；但 SO(3) 坐标系旋转不变的 **6D 有效秩 `eRank`（`3.17 → 2.82`）与局部奇异值条件数 `svMax/svMin`（`14.4 → 21.69, +51%`）** 清晰抓出了极端各向异性坍缩！说明 3D 真实零空间控制必须采用旋转不变的协方差特征分解投影 $P_\perp(s) = V\mathrm{diag}(g)V^\top$。
- **经验 15（真实 3D 稀疏长视域在线微调必须用 Off-Policy SAC + 高 UTD，绝不用小预算 On-Policy PPO）**：
  - 在 90 决策步、纯稀疏成功奖励的真实 3D `NutAssemblySquare` 上，25 轮 on-policy PPO（仅 800 条轨迹）对全空间残差 RL (`18.8%`) 与 `NSCS-RL` (`9.4%–18.8%`) 均严重样本不足；对标 CoRL 2025 Oral `DSRL` 做真实 3D 在线 RL 对比时，必须采用对等的 **Off-Policy SAC（UTD=10–20 + 经验回放缓冲）**。

---

## 7. 证伪后强制收口与误判核心沉淀铁律（提升后续 Auto-Research 效率）

> 完整已证伪案例与深度误判复盘统一归档于：[**`docs/FALSIFICATION_LESSONS.md`**](FALSIFICATION_LESSONS.md)

每当任意课题或核心假说被实验证伪、科学止损或审核否决，**禁止草草丢弃了事**，必须按以下 3 步闭环收口：
1. **显著标出并强制置底**：在看板与可视化前端（`http://127.0.0.1:8768`）中显著打上 `⛔ 已证伪 / 止损` 红标并自动沉底，避免持续干扰高优先级活跃线的注意力；
2. **必须提炼「误判核心」写入 `docs/FALSIFICATION_LESSONS.md`**：用统一结构写清「当时为什么会乐观立项 → 哪组硬数据证伪了它 → 认知盲区/误判核心到底是什么 → 下次怎么用 5 分钟提前排雷」；
3. **回流前置硬检清单**：新课题立项 `G0` 与进 `Stage 1 Pilot` 前，强制核对 `FALSIFICATION_LESSONS.md §三` 的 **5 条防误判前置硬检**（底座支撑度体检、强弱基座双验、3D/高维反例压力场景、流匹配边界恒等式/KV 泄漏核查、无 Oracle/防因果捷径协议）。
