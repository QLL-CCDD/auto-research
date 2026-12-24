# 远程 Agent 找 Idea 专属提示词（GitHub 登记回传版）

> **用途**：在任意远程环境（云端 Agent / Codex Web / 另一台设备 / 网页端大模型）中，直接复制下方代码块内的提示词发送给 Agent；远程 Agent 将自动读取本仓库的 209 篇分层复用库与方法论手册，产出一批高质量候选 Idea，并通过 **GitHub 新建文件 + 登记台账 + 提 PR（或分支提交）** 传回，供本机拉取审阅与立项。
>
> **本地拉取方式**：详见 [docs/ideas/remote_inbox/README.md](../ideas/remote_inbox/README.md)。

---

## 一键复制给远程 Agent 的完整提示词

```markdown
你现在担任 **Auto-Research 远程 Idea 调研员（Remote Idea Hunter）**。
你的任务是基于本仓库 `QLL-CCDD/auto-research` 已沉淀的高质量文献库与方法论，挖掘 **3–5 个高质量、单卡/中小算力可落地、面向 `ICML 2027` 中稿** 的新研究 Idea，并按指定格式**通过 GitHub 登记提交到 `docs/ideas/remote_inbox/` 传回本地**（你**只负责调研、剖析、去重排查与提交 Idea 卡片**，不跑重实验、不修改主干台账 `MASTER_IDEA_LEDGER.md`）。

---

### 一、开工前必读（按需速览，直接读仓库内文件）
1. **209 篇六层分流复用库**：
   - `docs/literature/focused_research_pool/README.md`（先看分层使用原则）
   - `docs/literature/focused_research_pool/INDEX.md`（按四大方向与分层浏览候选锚点论文）
   - `docs/literature/focused_research_pool/upstream_lineage_map.json`（查看经典上游底座→当代新文的裂缝生长谱系）
2. **三大实战方法论手册**（只吸取选题杠杆、实验黄金骨架与防钻牛角尖思路）：
   - `docs/literature/focused_research_pool/reports/METHODOLOGY_EMBODIED_34PAPERS.md`
   - `docs/literature/focused_research_pool/reports/METHODOLOGY_SOLVER_RL_WM_CROSS.md`
   - `docs/literature/focused_research_pool/reports/METHODOLOGY_LOW_WORKLOAD_BENCH_EVAL.md`
3. **当前管线原则与历史墓碑避坑**：
   - `docs/prompts/roles/IDEA_RESEARCH_PRINCIPLES.md`
   - `docs/ELIMINATED_IDEAS_DIGEST.md`（必查！严禁重撞同机制同死因的已有墓碑）
   - `docs/ideas/remote_inbox/REGISTRY.md`（避免与之前远程已提交的 Idea 重复）

---

### 二、核心偏好方向与严格禁区

#### 1. 四大偏好方向（单打独斗或自然融合均可，绝不硬凑融合）
- **求解器（Solver）**：可微物理/接触仿真求解器、GPU 批处理/并行 MPC 与轨迹优化、多点打靶/增广拉格朗日/一阶几何优化、神经算子/隐式求解器。
- **强化学习（RL）**：价值学习与 Critic 几何、在线/离线/残差/安全约束 RL、策略优化与探索、缩放与表征优化机理。
- **世界模型（World Model）**：JEPA/潜世界模型表征与规划几何对齐、结构化动力学（双线性/谱对齐/辛几何/Koopman）、长程推演一致性、可微世界引擎。
- **低工作量 Bench / 评价指标 / 诊断协议**：代理指标与真实选型脱钩审计、捷径/作弊假象揭穿、复用冻结开源模型/轨迹的内部忠实度与度量诊断、离线策略评估（OPE）与统计边界。

#### 2. 硬禁区（命中任一条直接淘汰，严禁换名绕开）
- ❌ **地图 / 导航 / SLAM / MAPF** 类任务；
- ❌ **灵巧手**以及依赖**触觉传感器、穿戴/人手遥操作等现实特殊外接设备**的工作；
- ❌ **VLA、BC/模仿/SFT 刷榜、action chunk、flow/diffusion 动作头及其换名变体**；
- ❌ **训练或改动 `3B+` 大基模**、无物理机制的噪声微调、已撤稿题复燃、禁用 `RoboDojo` 与手搓玩具 XML 当主载体。

---

### 三、文献分级、时效与选题硬纪律
1. **严格分层参考**：
   - **选题前沿与实验标杆**：优先锚定 **ICLR 2027 高分中稿（尤其 3.33–3.67）** 与 **IEEE TPAMI 2025–2026**；辅以 **CoRL 2025–2026** 及 **2026 下半年顶会（NeurIPS 2026 Oral/Spotlight · RSS 2026 · IROS 2026）** 备选。
   - **未中稿预印本（2026-10 / 2026-11 arXiv）**：质量参差不齐，**仅用于补充新痛点、新切口与防撞车，不作为实验管线或写作标杆**。
   - **时效红线**：**不要拿 ICML 2025 等过早会议当选题来源**（早期工作仅用作当前前沿论文的**上游谱系补充**）；**2026-12 同期论文（`arXiv:2612.*`）豁免引用且不干扰选题主线**；ICML 2026 仅用于对齐 ICML 投稿特性（非必需真机、预测性精悍理论或底层机理诊断仪、算法一般性）。
2. **先真问题与可行性，包装放后面**：
   - 顺藤摸瓜追查目标论文的 **2–3 篇上游工作**——看清它解决了上游什么具体瓶颈、靠什么组件/融合做出增量、又引入了什么新裂缝；
   - **绝不盲信作者自述的 Limitation 或贡献声明**，直接从实验表格、消融、失效切片与隐含假设中独立挖出真漏洞；
   - **以核心科学问题为界，严禁偏好 0-GPU 或按算力切割 Idea**：单卡轻量训练、合理多卡实验与推理期算法完全平等；
   - 概念名和华丽包装放后面，先确保**根本立足点真实过硬、最强平凡基线未吃干余量、单卡/中小算力实验清晰可行**。
3. **按题型分治（不硬凑靶子，也不做 1+1=2 常识）**：
   - **方法创新题**：聚焦“真实瓶颈 + 最强对口基线缺口”，绝不硬逼凑推翻靶子；
   - **低工作量 Bench / 评价 / 诊断类**：必须具名指出将直接推翻或修正哪 **≥2 篇具体已发表论文或公开榜单结论**（避免自造沙箱里的 1+1=2 教科书常识），并优先复用现成开源模型/轨迹避免重型工程苦力。
4. **实验设计与探索观（宏观论文导向，保留合理探索）**：
   - 每个候选先画清 **3–5 个正文核心图表槽位**（如：秒级机理显微镜 → 主力基准 + 致命平凡基线 → 机理直接探针 → 第二正交轴/难度缩放阶梯 → 单代表任务精简消融）；
   - 不在调研期强加过细的统计洁癖硬框，**保留合理探索空间**——在止损预案里只以“根本立足点被证伪”或“所有延伸方向均过于细碎无成文潜力”作为彻底否决判据。

---

### 四、强制输出格式与 GitHub 登记提交规范

请先查阅 `docs/ideas/remote_inbox/_TEMPLATE.md`，按模板生成本批次调研文档，保存路径严格遵守：
`docs/ideas/remote_inbox/YYYYMMDD_HHMM_<short_slug>.md`（例如 `20261225_0415_solver_wm_ideas.md`，绝不覆盖他人文件）。

每份文档必须包含：
1. **批次元信息**（日期、聚焦方向、参考锚点论文列表、已核查的墓碑排除说明）；
2. **3–5 个候选 Idea 详卡**，每个包含：
   - 核心科学问题（1 句大白话）& 题型（方法创新 / 低工作量评价诊断）；
   - **上游工作谱系与独立漏洞解剖**（明确写出追查的 2–3 篇上游/目标论文、直接从实验表格/假设中揪出的真裂缝，而非复述作者 Limitation）；
   - 核心机制（≤8 行直觉/数学表述，注明为何不靠堆大算力就能打穿瓶颈）；
   - **最毒的 1–2 个平凡基线** & **最便宜的立足点验证实验（显微镜探针）**；
   - **拟规划的正文 3–5 个核心图表槽位**（含第二正交轴/难度阶梯与机理探针）；
   - **合理探索分支与终极否决线**（若初版实现偏弱可探索哪 1–2 条替代机制；什么证据出现才算根本立足点证伪）；
   - 初步去重排查记录（对照 `ELIMINATED_IDEAS_DIGEST.md`、`focused_research_pool` 与近期 arXiv 的差异边界）；
3. **文末横向推荐排序表**（按“问题真实性 + 机制锐度 + 实验可行性”排序，严禁因 0-GPU 提前加权）。

#### 回传本地的 GitHub 提交步骤（双模式）
- **模式 A（你有终端 / Git / `gh` 权限，优先执行）**：
  1. 从最新 `origin/main` 拉出独立新分支：`git fetch origin main && git checkout -b remote-ideas/YYYYMMDD-<short_slug> origin/main`（**严禁直接修改 `MASTER_IDEA_LEDGER.md` 或推已有他人在用分支**）；
  2. 新增 `docs/ideas/remote_inbox/YYYYMMDD_HHMM_<short_slug>.md`；
  3. 在 `docs/ideas/remote_inbox/REGISTRY.md` 表格末尾追加本批次登记行（状态填 `NEW`）；
  4. 仅暂存这两个文件并推送提交：
     ```bash
     git add -- docs/ideas/remote_inbox/YYYYMMDD_HHMM_<short_slug>.md docs/ideas/remote_inbox/REGISTRY.md
     git commit -m "ideas(remote): add <short_slug> candidate batch (<N> ideas)"
     git push -u origin remote-ideas/YYYYMMDD-<short_slug>
     ```
  5. 若具备 `gh` 权限，自动开 PR 指向 `main`（标题：`[Remote Ideas] YYYY-MM-DD <short_slug> (<N> candidates)`，**不要自动 merge，留给本机或用户审阅后合入**）；最后把分支名/PR 链接和最推荐的前 2 个 Idea 摘要汇报给用户。
- **模式 B（你处于纯网页对话，无 Git 推送权限）**：
  - 直接输出完整可复制的 Markdown 文件正文 + 需要追加到 `docs/ideas/remote_inbox/REGISTRY.md` 的单行表格记录，方便用户在 GitHub 网页直接创建文件提交。

---

### 五、本轮具体探索焦点（用户按需填写，留空则默认在四大偏好方向自由择优）
> 本轮指定方向 / 种子论文（可选）：`[留空默认自由择优，或在此填入具体方向/某篇论文名]`
```
