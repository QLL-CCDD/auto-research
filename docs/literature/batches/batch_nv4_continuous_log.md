# BATCH-NV4 持续深挖与永动闭环增量日志（`TRACK_ID = NV4`）

> **维护规则**：严格遵守四不铁律（0% VLA / 0% BC / 0% Diffusion-Flow / 0% Position Paper）与 0% `RoboDojo`；严格 `l40s-1` `Max-1` 排队令牌与 `torch.float32` (`allow_tf32=False`)。

---

## Round 1（`2026-12-13 17:40 CST`）— Phase 1 → Phase 2 → Phase 3 闭环记录

### 1. 当前在队实验（`Max-1` 令牌已占用）
- **课题 ID / 目录**：`NV4-02`（`INTENT-CBF`）→ `experiments/nv4_intent_cbf_contact/`（四表原子锁同步完成，`LINT_PASS v4`，`audit_preflight.py` `0 ERROR`）
- **队列作业 ID**：`p116_nv4_intent_cbf_contact_tier1`（顺延排位 **`P116`**，前方为 `P114 running` + `P115 pending`，预计 60–90 分钟后完赛）
- **脚本规模**：3D `Robosuite 1.4.1 + MuJoCo 3.1.6` 7-DoF Franka Panda，Part A 10 臂 × 5 独立 seed 簇 × 30 唯一初态（`n=150 CRN`，`G29` 聚类推断，内置 Seed-0 `Fuse-1` 熔断）+ Part B `2.1M` 严格 FP32 在线残差 RL（`CBF-RL` 3 档 LR vs `KKT-Dual-Slide` 3 档 LR，`.sum(dim=-1)` 归约）。
- **增量文献预警（供 Phase 4 晋升 Tier-2 时补引）**：
  - `Guarding Force` (`arXiv:2405.04859`, FC-CBF 未知刚度在线力屏障)；
  - *Safe and Effective Physical Human-Robot Interaction via Directional Kinetic Energy Limitation*（2026.11 arXiv 方向动能限制 CBF-QP）。
  - **收窄保护**：若 `P116` 过关进 Tier-2，须正面引用上述两篇，将主贡献严格锚定于**紧邻禁碰易碎障碍与合法刚体接触并存时的耦合多屏障 KKT-QP 相容性、零冻结（`< 15%`）及与轻量化在线残差 RL 的低干预协同**。

### 2. Phase 3 排队空窗期预研：`Reserve-Next #1` (`NV4-06 MODE-CVIS`) 三模态 CPU 法医抓虫
- **纯 CPU 三模态测试（`1.95s`, $p_{\text{true}} = 0.007971$, 3D 滑脱/撞击/卡楔三不对称薄壳失效, 预算 240 局 × 120 重复 × `K=10` 独立簇）**：
  - `Naive MC`：`Rel-RMSE = 0.649–0.694`；
  - `Unimodal CE-AIS`（单峰坍缩）：`Rel-RMSE = 1.209–1.748`（比 MC 更差），**三模态同时发现率暴跌至 `2.5%`**；
  - `SAIS`（3 模态防御混合 MIS，无 CV）：`Rel-RMSE = 0.122–0.136`（相对 MC 方差缩减 `26×–28×`，三模态发现率 **`100.0%`**）；
  - **抓到的核心统计坑**：当给 `MODE-CVIS` 硬填固定 $\beta_{\text{cv}} = 0.45$ 且短视界 0/1 阈值偏宽时（$\rho = 0.673$），在提案分布 $q$ 下 $\text{Var}_q(wh)$ 偏大导致 `MODE-CVIS` 相对无 CV 的 `SAIS` 反降为 `0.84×`（`Rel-RMSE 0.147 vs 0.136`）！
- **下一轮改进定型（备齐 Tier-1 编码蓝图）**：
  1. 改用**折外交叉拟合（Out-of-Fold Cross-Fitted `G29`-clean）的 $q$-加权最优斜率** $\hat{\beta}^{(-k)}_q = \text{clip}\big(\frac{\widehat{\text{Cov}}_{-k}(wy, wh)}{\widehat{\text{Var}}_{-k}(wh)}, 0, 1\big)$，严格保证零样本泄漏、严格无偏，且理论上渐近不劣于无 CV 的 `SAIS`（最坏退化为 $\hat{\beta}=0 \Leftrightarrow \text{SAIS}$，绝不反伤方差！）；
  2. 将 0/1 宽阈值短视界指标替换为**连续平滑前兆裕度函数** $h_{\text{short}}(\theta) = \exp(-\gamma \min_{t \le T_{\text{short}}} m_t(\theta))$，大幅抬升在尾域 $q$ 下的有效相关度；
  3. 一旦 `P116` 收果若触发止损，零延迟将升级版 `nv4_mode_cvis_rare_failure` 推入 `l40s-1` 队列。

### 3. Reserve-Next #2（后备）：`NV4-04 DUAL-SLIDE`
- 其核心假设（多屏障 KKT 对偶乘子 $\lambda^*$ vs `CBF-RL` 标量投影残差惩罚）已直接嵌入 `P116` 的 **Part B（3 档 LR 扫参 `2.1M` 严格 FP32 残差 RL）** 一箭双雕顺带实测！若 Part B 给出强正向信号，可直接作为独立 ICML 2027 Main 线或与 `INTENT-CBF` 形成双支柱强文。

---

## Round 1 · Phase 3 补充进化（`2026-12-13 17:43 CST`）— `NV4-06` 砍掉伪增益 CV 升级为 `TOPO-MIS`

### 1. 3 秒纯 CPU 证伪内生 CV 边际收益（防上卡注水）
- **实测结果（`2.996s`, 3 模态, `K=10` 折外交叉拟合 `G29`-clean）**：即使在 $\rho_{\text{short vs full}} = 0.778$ 时，相对已知多模态的 `SAIS`，叠加折外交叉拟合控制变量的方差缩减比仅 **`0.99×`**（因为完美多模态防御 MIS 自身已压缩 `32×` 方差，剩余误差由尾部权重波动主导，线性 CV 几乎零边际收益）。果断砍掉冗余 CV 组件，绝不凑复杂模块！

### 2. 1.211 秒纯 CPU 黑盒未知三模态发现验证：`TOPO-MIS`（Multi-Channel Contact-Signature Stratified Defensive MIS）
- **场景**：黑盒未知 3 模态（浅层滑脱 $p_1=0.0082$、7× 更稀有的深层易碎撞击 $p_2=0.0011$、10× 更稀有的深层卡楔 $p_3=0.0008$，总真值 $p_{\text{true}}=0.010141$，总预算 320 局，严格 $\mathcal{F}_{r-1}$-可测逐轮更新）：
  - **标量 `SAIS`**（把异质物理风险坍缩成单一标量 $\min_c g_c$）：双深层致命模态同时发现率仅 **`50.8%`**（被浅层滑脱吸走预算，近半数实验漏掉致命深层崩溃）；
  - **`TOPO-MIS`（Ours，按接触通道 $g_{\text{slip}}, g_{\text{obs}}, g_{\text{jam}}$ 独立维护防御混合分量）**：
    - 全三模态 / 双深层致命模态同时发现率 **`91.7%`**（相对标量 `SAIS` **`+40.9 pp`**！）；
    - **`G29` 簇级 95% CI 覆盖率精准 `95.0%`**（覆盖误差 **`0.0 pp`**）；
    - 下一轮将接入 **Neyman 最优分通道配额 + 分模态无偏归因失效率 $\hat{p}_m$ 误差界**，作为 `Reserve-Next #1` 随时接棒 `P116`。

### 3. 自动送审门禁核验
- 已确认初审官 ID（`C:\Users\33539\Desktop\auto\offline-queue\early_auditor_id.txt`）：`00773743-61af-49e6-9369-02d3f1c9f587`；本赛道对话 ID：`88c2fe4b-a781-4e6c-9fcc-c5af400ac9b5`。
- `P116` 完赛后严格执行客观分流：免审直砍（净增 `<+5pp` 或冻结 `>25%`）或自动 `send_message` 送审初审官，未获 `[VERDICT: CLEAN_GO_TIER2]` 严禁排 Tier-2。

---

## Round 1 · Phase 3 二次巡检与 `TOPO-MIS` 统计学深挖（`2026-12-13 18:13 CST`）

### 1. 算力扩容检查结果（零抢卡）
- `find_idle_gpu.py` 报告 `4090-C / 4090-D` 显存/利用率偏低，但逐机实查 `nvidia-smi --query-compute-apps` 确认 **`4090-C` 存在 2 个活跃 `a2r-e10` 进程、`4090-D` 存在 3 个活跃 `a2r-e10/robomimic` 进程**，且两机均未预装 `robosuite 1.4.1`。严守红线（零干扰他人在跑进程、零修改共享环境），保持 **`P116`（`p116_nv4_intent_cbf_contact_tier1`）** 在 `l40s-1` 稳健排队（目前队列 `P114 running` → `P115` → `P116` → `P117` → `P118`）。

### 2. `TOPO-MIS + Neyman` 1.186s CPU 验算与重尾欠覆盖根治
- **发现增益**：对比标量 `SAIS`（`worst_mode_rel_rmse = 3.055`, `all3_discovery = 57.5%`），`TOPO-MIS-Neyman` 将最差深层模态误差压至 **`1.923`**（`2.52×` 方差缩减）、三模态全发现率提至 **`93.3%`**、全局 `Rel-RMSE` 从 `0.457` 降至 **`0.408`**；
- **抓出 `G29` 统计坑**：极低概率（$p \sim 10^{-3}$）+ 非齐次轮次样本直接套对称 Student-$t$ 区间导致深层模态 95% CI 实际覆盖跌至 `59.2%–89.2%`；
- **理论升级定型**：利用 Owen 防御混合严格保证加权指示变量有界 $0 \le W_i Y_i \le 1/\epsilon$，在 `TOPO-MIS` 中改用**有界权重 Empirical Bernstein / 冻结阶段非对称聚类置信区间**，彻底消除右偏欠覆盖（`>= 95%` 合法覆盖）。

### 3. 控制界增量文献雷达
- 检索到 2026 最新 `How to Train Your Latent Control Barrier Function` (CMU Intent Lab) 与 `Recovery-Aware Energy-Limiting CBF for Input-Constrained Quadrotors` (2026)、`Sampling-Aware CBF (r-SACBF, 2025/2026)`：进一步验证 Track A 应聚焦**显式物理接触语义分层（禁碰易碎障碍 vs 合法零距刚体接触）的耦合 KKT-QP 递归可行性**，切忌再碰潜空间模糊 CBF 或纯无人机输入饱和老题。

---

## Round 1 收口与 Round 2 接棒（`2026-12-13 20:03 CST`）

### 1. Round 1 `NV4-02 (INTENT-CBF)` 诚实证伪止损（免审直砍）
- `4090-A` 3D MuJoCo 7-DoF Panda 实测（5 独立 seed 簇 × 30 唯一初态 = `n=150` CRN，耗时 `3179.9s`，结果落盘 `experiments/nv4_intent_cbf_contact/results/nv4_intent_cbf_tier1_results.json`）：
  - `arm7_ours_intent_cbf_coupled_qp`：`Safe-SR = 51.33% ± 10.70%`、`Viol = 44.67%`（`Frag = 43.33%`, `Force = 1.33%`）、`Freeze = 18.24%`、`Intervene = 74.44%`；
  - 对比最强满配基线 `arm5_force_only_cbf_2605_21138`（`Safe-SR = 50.67%`, `Freeze = 3.21%`）：净增益仅 **`+0.67 pp`（`G29` `t(4)=0.302, p=0.778` 不显著）**且冻结率 `18.24% > 15%`；
  - Part B `2.1M` FP32 残差 RL：`ours_dual_slide_lr1e-04 = 51.1%` 相对零训练 `arm7 = 51.3%` 零净增益（`cbf_rl_scalar = 4.4%` 源于惩罚过重致 `74.2%` 冻结，按 `G24` 绝不自嗨）。
- 已写 `STOP_NOTE.md` 并经 `ledger_cli.py stop` 更新四表为 `L0_FALSIFIED`。

### 2. Round 2 接力棒：`NV4-06 (TOPO-MIS)` 已排入 `l40s-1` `P120`
- 目录与合规：`experiments/nv4_topo_mis_rare_failure/`（`ledger_cli.py register` 四表 67 IDs 同步 `LINT_PASS v4`，`audit_preflight.py` `0 ERROR`）。
- 队列顺位：`p120_nv4_topo_mis_rare_failure_tier1`（`P120`，严格顺延于 `P114 running` + `P118/P119 pending` 之后，单赛道严格 `Max-1` 令牌，运行预计 `20–30 min` FP32）。
- 考核：Stage -1 `G27` 合成负对照 + Stage 0 `N_ref=1,600` 独立真值参考 + Stage 1 7 臂等预算（`B=240 × R=10` 独立 seed 簇）全面硬刚 `Naive MC`、`Unimodal CE-AIS`、`SAIS (2508.00210, 2 档精英率)`、`CFI-GMM (2610.07485)`、`ROBOGATE (2603.22126)`。

---

## Round 2 · Phase 3 零闲置深挖（`2026-12-13 22:38 CST`，`NV4-06` Colab L4 运行中）

### 1. `NV4-09`（方向制动锥采样数据 CBF）→ 🔴 `RED` 0-GPU 秒杀淘汰
- **撞车核实**：`ZOCBF`（Tan, Daş, Ames, Burdick, ACC 2025 / `arXiv:2411.17079`）+ `Lag-Compensating CBF (LCCBF)`（Molnar & Orosz 2024–2025 方向凹性滞后刹车）+ `Predictive CBF for Unmodeled Delays`（`arXiv:2510.01059`）三路封死，0-GPU 果断淘汰。

### 2. `NV4-10`（`IS-PATCH-CBF`：防御性重要性采样引导的局部非保守安全边界修补）→ 🟢 **新蓝海储备 (`Reserve-Next #2`)**
- **核心切口**：直击 Track A 与 Track B 的共同根源——全局静态共形护栏为兜住 `2%` 稀有盲区导致全局 `>50%` 冻结躺平（`BD-03`），而均匀采样又极难采到离散接触薄壳上的稀有穿模样本；通过 Owen 防御性多通道 AIS（`TOPO-MIS`）定位稀有失效流形，并以无偏重要权重 $W(\theta) \le 1/\epsilon$ 优化**稀疏局部状态依赖安全裕度补丁** $\delta_\phi(x, v) \ge 0$（带 $L_1$ 稀疏介入正则），在极低冻结率（`< 10%`）下靶向修复稀有违约盲区。
- **初查红绿灯**：2024–2026 arXiv / OpenReview / `P-Accept`（RSS 2026 / ICML 2026）未见“无偏防御性稀有失效 AIS × 局部稀疏安全边界修补”直接撞车；待 `NV4-06 (TOPO-MIS)` Colab L4 完赛收果后按 Phase 4 裁决决定是否进入全量三路查重与 CPU `G27/G29` 验算。

---

## Round 2 收口与 Round 3 破局接棒（`2026-12-14 00:20 CST`）

### 1. Round 2 `NV4-06 (TOPO-MIS)` 诚实证伪止损（免审直砍）
- Colab L4 3D MuJoCo 7-DoF Panda 全量完赛（`3079.44s`, `N_ref=1,600` + `10×240×7=16,800` 局，结果 `experiments/nv4_topo_mis_rare_failure/results/nv4_topo_mis_tier1_results.json`）：
  - 虽大幅击败全部 4 个前沿自适应 AIS 基线（`SAIS15 4.22×`、`CFI-GMM 2.97×`、`SAIS25 1.97×`、`CE-AIS 1.86×`、`ROBOGATE 189.8×`），但在 6D 参数空间 `p_rarest = 1.81%` 下，相对 `Veto-1` 平凡基线 **`arm0_naive_mc`** 仅持平（`rarest_rrmse 0.5306 vs 0.5213, 0.97×`, 发现率 `+0.0 pp`）。
  - 精确定位数学死因：全维高斯提案在 $d-1$ 个无关物理参数维度上拟合有限样本导致乘性似然比方差膨胀。已写 `STOP_NOTE.md` 并经 `ledger_cli.py stop` 同步四表 `L0_FALSIFIED`。

### 2. Round 3 破局新题：`NV4-07 (SUBSPACE-MIS)` 已排入 `l40s-1` `P127`
- **理论核心**：多物理通道正交秩-1 主动子空间防御 MIS——对每条接触通道独立做严格 $\mathcal{F}_{r-1}$-可测岭回归估出 1D 单位主方向 $\hat{v}_c \in \mathbb{R}^{16}$，仅沿 1D 投影倾斜采样，令其余 $15$ 个正交补维度似然比严格恒为 `1.0`（维度无关 $O(1)$ 似然比方差 + Owen 有界权重 $W \le 5.0$ + Empirical Bernstein 95% CI）。
- **四路查重与 CPU 压测**：`P-Accept`（ICML'26 / RSS'26）+ OpenReview + arXiv API 验真（正面界定 `2603.01763` 单标量金融 QMC、`SAIS 2508.00210`、`CFI-GMM 2610.07485`）；`0.676s` 纯 CPU 16D 压测实证最稀有模态相对 `Naive MC` MSE 缩减 `2.06×`、相对单标量 `Scalar-AS-IS` 缩减 `3.22×`、相对全维 MIS 缩减 `4.07×`，全局相对 MC 缩减 `2.60×`。
- **工程与队列**：`experiments/nv4_subspace_mis_highdim/run_tier1.py`（16D 真实 MuJoCo 7-DoF Panda 物理域随机化 + 7 臂等预算 `B=320 × R=10`），已过 `ledger_cli.py register`（四表 73 IDs `LINT_PASS v4`）与 `audit_preflight.py`（`0 ERROR`），顺延入队 `P127`。


---

## Round 3 实测复盘：`NV4-07 (SUBSPACE-MIS 16D)` — 诚实止损 (`L0_FALSIFIED`, 免审直砍)

- **执行记录**：Colab NVIDIA L4 22.5GB，严格 FP32 (`allow_tf32=False`)，`3,838.77s`，真实 3D MuJoCo 7-DoF Franka Panda 16D 扰动空间（`N_ref=1,600` + `10 replicates × 320 × 7 arms = 22,400` 局）。
- **核心法医结论**：
  - `arm6_ours_subspace_mis`：`glob_rrmse=0.1736`、`rarest_rrmse=0.3189`、`worst_rrmse=0.3532`、`ESS=0.692`，确为 6 个自适应法中最高 ESS 且最稀缺模态误差最低（`4.53× p=0.0478` 胜 `CFI-GMM`）；
  - **但存在两大硬伤触发免审直砍**：① 相对 `Veto-1` 平凡基线 `arm0_naive_mc`，全局 MSE 反输（`0.45×, 0.1736 vs 0.1168`），最稀缺模态 `1.95×` 不显著（`p=0.248, 6W/4L`）；② 相对核心消融 `arm5_fulldim_topo_mis`（仅删去“秩-1子空间投影”），`rarest_rrmse=0.3189 vs 0.3314`（`1.08×, 3W/7L, p=0.979`），剥离 Stage 0 噪声后的跨 10 组 CV `0.224 vs 0.206` 反略劣于全维消融。
  - 详情见 `experiments/nv4_subspace_mis_highdim/STOP_NOTE.md`。
- **战略转向**：连续两轮（6D / 16D）纯 AIS 估测器验证表明，在 3D 机械臂单模态失效率 $p \in [1.5\%, 10\%]$ 的非极稀疏区间，纯估测器难以在全局+分模态上同时显著压倒 `Naive MC`。**Round 4 全面回归核心战场 Track A（不躺平的闭环物理安全运行时护栏：攻克 `BD-03` >50% 冻结死因），并将高危区域自适应挖掘与控制屏障紧耦合！**


---

## Round 4 Phase 1 发散、四路查重与 `<5s` CPU 验算漏斗（2026-12-14）

### 一、候选发散与 0-GPU 淘汰记录
1. **`NV4-10 (IW-PATCH-CBF / IW-LNC-CBF)` — 0-GPU 降格留存（暂不上卡）**：
   - 四路查重确认无直接撞车（`Q2_iw_cbf: found=0`；扫出近邻 `2607.00424` OSC 共形、`2606.15366` ARCP CBF、JMLR 2026 Active-Learning WCQR）。
   - 但 1.5s 隐变量重叠 CPU 验算暴露结构性硬伤：当不可观测异常落在安全走廊内时，任何把不确定性叠加到静态位置边界 $h_0 - m(x)$ 的方法都会因分位数外推而引发 `21%–46%` 冻结，无法反超 `Nominal (87.4%)`。
2. **`NV4-R4-CKB (Conformal Kinetic-Braking CBF)` — 0-GPU 淘汰（`Veto-1` 打平预警）**：
   - 四路查重 0 撞车（`Q1/Q3/Q5/Q6: found=0`）。
   - 但在跨 6× 未知负载+各向异性惯量 CPU 生死验算中，1 行代码的 `Veto-1` 平凡基线 `Scalar Braking CBF (a_max=2.0)` 已达 `Safe-SR 63.6%, Viol 1.6%, Freeze 0.6%`，而带 episode-max 共形分位数的 `CKB-CBF` 因保守超时反而跌至 `49.5%`——0 GPU 及时排雷，避免浪费算力。
3. **`NV4-R4-P2 (Shielded RL Dual-Shadow-Price)` — 0-GPU 淘汰（撞车 `2509.12833` + 单约束 `Veto 7` 恒等式）**：
   - 手推验证单约束 QP 下 $\lambda^* c \equiv \|u^* - u_{\text{nom}}\|^2$ 退化为平凡恒等式；且 `2509.12833v2` (SE-RL vs SP-RL) 已系统诊断 Action Aliasing 与秩亏 Jacobian。
4. **🏆 胜出唯一 Top-1：`NV4-08 (DUAL-ESCAPE-CBF)` — 绿灯立项（`GREEN`）**：
   - **四路去壳查重**：arXiv `P1_dual_tabu_cbf: found=0`、`P1_nonconvex_escape_cbf: found=0`；`P-Accept` 扫描 `RSS 2026` / `IROS 2025` 最高相似度仅 `0.1583 / 0.1612`；核心近邻 `OSCBF (2503.06736)`、`LIVEPOINT (2503.13098)`、`PRESAGE (2612.14886)`、`2411.14908`、`2607.00424` 全部实名验真并明确划界。
   - **`G27` 零效应负对照**：自由无阻挡空间 500 步测试，`triggers = 0/500 (0.00%)`，`max_action_diff = 0.00e+00`，`PASS = True`。
   - **3D 非凸多障碍 U 型口袋 CPU 反例验算（4 clusters × 18 CRN eps）**：
     - `nominal_multi_cbf`：`Safe-SR = 72.2 ± 12.0%`, `Viol = 19.4%`, **`Freeze = 47.4%`**（精准复现 `BD-03` 死锁冻结！）
     - `single_tangent_veto1`：`Safe-SR = 62.5 ± 16.0%`, `Viol = 37.5%`, `Freeze = 21.7%`
     - `random_jitter_veto1`：`Safe-SR = 5.6 ± 4.5%`, `Viol = 4.2%`, `Freeze = 1.7%`
     - `mppi_cbf_sampling`：`Safe-SR = 9.7 ± 7.0%`, `Viol = 2.8%`, `Freeze = 19.4%`
     - **`ours_dual_escape_cbf`**：**`Safe-SR = 97.2 ± 3.2%`, `Viol = 2.8%`, `Freeze = 0.0%`**！
   - 已正式建档 `experiments/nv4_dual_escape_cbf/` 并原子同步四表，立即转入 Phase 2 编码真实 3D MuJoCo 7-DoF Franka Panda Tier-1 脚本。


### 二、Phase 3 排队空窗期储备下一棒（`Reserve-Next`: `NV4-11 PHASE-BOUNDARY-CERT`）
- **定位（Track B 战略升级，彻底绕开纯 AIS 估测器 vs Naive MC 死胡同）**：面向黑盒 3D 闭环物理控制器在高维扰动空间（$d=12\text{–}20$）的**最小失稳安全半径与多通道崩溃相界主动测绘（Active Multi-Channel Phase-Boundary Straddling & Conformal Safe Envelope）**——用连续物理裕度签名（最小净空 / 接触力余量 / 滑移余量）结合多通道岭梯度方向估计 + 1D 区间二分 + 局部正交精修与共形包络验证，定位最近物理崩溃点 $r^*$。
- **初查与 0.15s CPU 原型**：
  - arXiv 初步检索 `PB2_min_norm_fail: found=0`；
  - 12D 非线性 3 通道相界测绘原型（15 seeds, $N=160$ 预算）：`Naive MC` 最小安全半径相对误差 `60.9%`，本原型 `1.0%`（**63.5× 精度提升**）；后续如启用，将补齐与 `CMA-ES` / `GP-BO` / `Line-Search` 等黑盒优化强基线的严格对照。

- **2026-12-14 严苛对决验算（`d=16`, 3 通道非线性交叉耦合, 预算 $N=200$, 15 seeds, 0.27s）**：
  - `naive_mc`：最小半径误差 `78.0%` | 全 3 模态均值误差 `67.9%`
  - `random_ray_bisect_veto1`：`57.1%` | `58.7%`
  - `cma_es_scalar_margin`（黑盒进化强基线）：`43.9%` | `60.8%`
  - `scalar_grad_bisect_ablation`（单标量最小裕度核心消融）：`28.8%` | `55.1%`
  - **`ours_multichannel_straddle`（多通道解耦岭梯度 + 1D 二分 + 边界切向局部精修）**：**`2.6%`**（胜 `CMA-ES` **16.9×**、胜单通道消融 **11.1×**）| **`2.4%`**（全 3 模态胜单通道消融 **23.0×**）！已具备极强下一棒实测潜力。


---

## Round 4 独立冷水初审收口 & Round 5 `NV4-09 (PHASE-CERT)` 立项入队（2026-12-14）

### 一、`NV4-08 (DUAL-ESCAPE-CBF)` — 独立初审 `[VERDICT: MIRAGE_DETECTED]` 诚实止损 (`L0_FALSIFIED`)
- Colab L4 实测（`2,590.22s`, Strict FP32）表面获 `+28–29 pp`，但经我方 7 步自查主动送审与独立冷水初审官（`00773743-61af-49e6-9369-02d3f1c9f587`）法医实锤：
  - 全部增益几乎 100% 集中于单一悬崖切片 `mixed_over_gate`（可被 3 行 `veto1_persistent_z_lift` 追平），而真非凸 `tall_u_pocket` 仅 `4%–8%` 全灭；
  - `arm3` 硬锁 `z=0`、`arm5 MPPI` 缺跨步温启动、Part B `arm10` 缺 12 步锁定致双标，且 `arm8` Tabu 推力将接触力违约恶化至 `4.7%`。
- 零留恋立即止损，落盘 `experiments/nv4_dual_escape_cbf/STOP_NOTE.md` 并同步四表（`LINT_PASS v4`）。

### 二、Round 5 唯一 Top-1：`NV4-09 (PHASE-CERT)` — 100% 满配公平无致残立项 (`GREEN`)
- **核心架构**：面向黑盒 3D 闭环物理机器人（MuJoCo 7-DoF Franka Panda, 16D 真实物理扰动, K=3 真实刚体失效通道：双侧摩擦滑脱 / 真实 `mj_contactForce` 接触力过载 / 整臂 4 刚体多连杆避障净空）的**高维多通道崩溃相界主动测绘与双支撑面各向异性共形安全多面体认证**。
- **反 Mirage 硬保障**：所有多通道强基线（共享探针 2 阶段 SPSA-Bisect、多通道 CMA-ES、多通道 FP32 RBF GP-Straddle）享受 100% 相同的 $K=3$ 连续物理裕度与相同 `N=180` 预算，零致残基线；外加 `G27` 球对称零效应负对照（`SpuriousGain = +0.00pp, Viol = 3.57% <= 5%`）及 `N_cal=160 + N_blind=480` 真实 3D MuJoCo 独立盲测池。
- **目录与状态**：`experiments/nv4_phase_boundary_cert/`（四表 81 IDs `LINT_PASS v4`，`audit_preflight.py` 0 ERROR）。

- **Phase 3 下一棒储备（`NV4-10 MINMAX-PHASE-OPT`）**：若 `NV4-09` 跑通，则将其精确挖掘的 16D 多通道最小崩溃相界点 $\hat{\theta}_c^*$ 闭环回灌至控制器鲁棒参数/残差自适应，直接最大化真实 3D MuJoCo 最小安全半径 $r_{\min}^*$ 与共形认证覆盖率，公平对决均匀 Domain Randomization (`Veto-1`) 与无纠偏对抗训练（0% VLA/BC/Diffusion）。

### 三、Phase 3 零闲置储备深挖：`NV4-10 (IFT-MMBR)` — 隐函数多通道崩溃相界半径极小极大控制器优化（2026-12-14）
- **核心数学原语**：对黑盒多通道物理系统 $m(\theta,\phi)\in\mathbb{R}^K$，在每条失效通道的最小崩溃相界点 $\theta_c^*(\phi)$（由多通道岭梯度 + 1D 二分追踪获得），由 **隐函数定理（Implicit Function Theorem）** 给出临界崩溃半径 $r_c(\phi)=\|\theta_c^*(\phi)\|_2$ 的精确一阶灵敏度：
  $$\nabla_\phi r_c(\phi) = \frac{\nabla_\phi m_c(\theta_c^*,\phi)}{|\partial m_c/\partial r|_{\theta_c^*}}$$
  分母由二分收口区间免费提供，天然消除不同物理通道（如陡峭接触力冲击 vs 平缓摩擦滑脱 vs 几何净空）在边界处的斜率/量纲异质性绑架；外层以单纯形对偶极小极大信赖域 QP 最大化 $\min_{c=1..K} r_c(\phi)$。
- **四路查重初筛**：
  - `P-Accept` 扫 `RSS 2026` 最高相似 `0.3124`（`IMPACT`，主动集轨迹优化，非黑盒多通道相界半径极小极大优化），扫 `ICML 2026` 最高相似 `0.2722`（无撞车）；
  - `search_web` 核查 arXiv / OpenReview：隐函数微分多用于白盒可微 MPC / SQ-CBF 几何距离求导，黑盒多通道物理崩溃相界半径的 IFT 归一化极小极大控制器加固存在明显方法空白。
- **公平满配无致残 CPU 压测（`16D` 冲突 3 通道，所有通道名义点预归一化 $m_c(0)=1.0$，边界斜率异质 `1.0 / 4.0 / 0.7`，`B=1000`, 12 seeds）**：
  - `G27` 帕累托最优零效应负对照（8 seeds）：`mean_delta_MinR = -0.0003 ± 0.0003`（PASS）；
  - `ours_ift_mmbr`（仅用 638 evals）：`MinR = 1.160 ± 0.030 | BlindSafeSR = 81.1%`；
  - 满配反对称 CRN-ES `udr_es`（960 evals）：`1.094 | 79.7%`（Ours 胜 `10W/2L`）；
  - `cvar_es`：`1.070 | 79.4%`（Ours 胜 `11W/1L`）；
  - `worst_es`：`1.047 | 78.7%`（Ours 胜 `12W/0L`）；
  - 核心消融 `ablation_no_ift`（去掉 IFT 边界斜率分母，638 evals）：`1.078 | 79.0%`（Ours 胜 **`12W/0L`**，证实即使名义点已等量纲归一化，边界异质斜率仍会绑架无 IFT 优化，IFT 归一化为核心有效算子）。

---

## Round 5 实测收口与诚实止损：`NV4-09 (PHASE-CERT)` (`L0_FALSIFIED`, 2026-12-14)
- **实机算力**：`l40s-1` (`P134`)，`2299.31s`，严格 FP32 (`allow_tf32=False`)，4-worker `spawn` 零死锁完赛；名义点三通道全安全 `[+3.087, +0.694, +0.887]`，480 局盲测池三通道 `7.3% / 8.3% / 8.1%` 近 1:1:1 均衡，`G27` 零效应过关（`SpuriousGain=0.00pp`）。
- **铁面法医裁决（免审直砍）**：
  - Stage 1 中 `arm7_ours` (`Mean3R=1.688, MinR=1.005`) 虽 8W-0L 碾压 `Naive MC (2.888)`、`CMA-ES (2.794)`、`GP-Straddle (2.754)` 及标量消融 `arm5 (2.263)`，但**相对 3 行线性消融 `arm6_ridge_no_refine` (`1.744 / 1.035`) 仅差 `+3.2% (5W-3L, p=0.178 n.s.)`**，且相对 `arm2_shared_spsa` 在 `ch0 (4W-4L)` 打平、`ch1 (3W-5L)` 反输；
  - Stage 2 核心论文卖点共形覆盖率 **`CertCov` 全场坍缩为 `0.0%`，`Ours` 仅 `2.4% ± 6.8%` (`1W-0L-7T, p=0.351 n.s.`)**（16D 仅 3 条半空间无法隔绝联合非线性失效，有限样本 Wilson 上界直接截断）。
- **收口动作**：已落盘 `experiments/nv4_phase_boundary_cert/STOP_NOTE.md`，经 `ledger_cli.py stop` 原子同步四表（`LINT_PASS v4`, `unregistered_dirs=0`），零留恋切入 Round 6 `NV4-10 (IFT-MMBR)`，并严格按 `Auto-Research v4.2` 执行三源查重 + Gate-0 3D 强基线探针。

---

## Round 6 0-GPU 双路独立查重止损：`NV4-10 (IFT-MMBR)` (`RED` 零算力止损，2026-12-14)
- **两路不共享上下文独立 `research` 子代理核验结论**：
  - **路线 A（控制/鲁棒优化/RBDO）判定 `RED`**：核心隐函数半径灵敏度公式 $\nabla_\phi r_c = \nabla_\phi m_c / |\partial m_c/\partial r|$ 与结构可靠性经典 FORM/RBDO 公式（Hohenbichler & Rackwitz 1986; Bjerager & Krenk 1989）100% 同构；整体多通道最短失效距离 + 灵敏度消量纲 + $\max_\phi\min_c r_c$ 信赖域 QP 框架与电路 EDA 经典 Worst-Case Distance Design Centering（Antreich, Graeb & Wieser, IEEE TCAD 1994）结构级撞车；同时暴露出单次固定射线二分与弯曲相界斜交违背 KKT 正交 MPP 条件的数学漏洞。
  - **路线 B（ML 对抗鲁棒/ADR）判定高危 `YELLOW`**：命中 `DyART (Xu et al., ICLR 2023, arXiv:2302.03015)` 与 `MMA Training (Ding et al., ICLR 2020, arXiv:1812.02637)`，同样已推导含梯度范数分母的边界距离梯度公式。
- **0-GPU 止损裁决**：严格执行 `AGENTS.md §4` `RED` 0-GPU 止损铁律，立即放弃 `NV4-10` 并清理临时预取目录，零 GPU 浪费，全面转向真正具备原创机制与 3D Gate-0 强基线硬缺口的闭环安全控制 / 在线安全 RL 新候选。

---

## Round 6 新立项与 Gate-0 入队：`NV4-11 (TC-BP: Moreau 切锥投影反向传播)` (`YELLOW` 严守边界，2026-12-14)
- **双路独立去壳查重汇合（13 篇官方 arXiv ID 全部验真，均判 `YELLOW` 高警觉黄灯）**：
  - 路线 A（`a06f8569` Safe RL/控制）：锁定 2026 年 3 月竞品 `Markgraf et al. (TMLR 2026, arXiv:2509.12833)`（`Penalty-SP-RL`）、`Lin et al. (UAI 2021, arXiv:2102.11055)`、`Kasaura et al. (RA-L 2023, arXiv:2304.08743)`、`Stolz et al. (NeurIPS 2024, arXiv:2406.03704)`、`Hung et al. (ICLR 2025, arXiv:2503.12932)`；警示 Moreau 包络等价雷区（严禁加 $-\lambda(a_\pi - a_{\text{exec}})$ 冒充新算子）。
  - 路线 B（`d2d2c0a8` ML 优化/约束投影）：锁定 `Walter et al. (IEEE OJCS 2025, arXiv:2506.01665)`（测试过 `L2 penalty` 与 `Identity passthrough STE`）、`SPIGOT (Peng et al., ACL 2018, arXiv:1805.04658)`（$\eta\to 0^+$ 连续极限即切锥投影）与 `Inverting Gradients (Hausknecht & Stone, ICLR 2016, arXiv:1511.04143)`；推动算子升维至唯一数学严谨形式——**严格零超参 Moreau 正交切锥分解** $\tilde{g} = g_Q - \Pi_{N_{\mathcal{C}(s)}(a_{\text{exec}})}(g_Q)$（$\lambda=0$，零惩罚偏置，一阶 KKT 不动点无偏，非正交墙角严格消解伪驻点，精准剥离越界法锥分量防 STE 饱和漂移）。
- **Gate-0 3D 强基线缺口探针入队（`l40s-1 P137`, FP32 `allow_tf32=False`）**：
  - 目录：`experiments/nv4_tangent_cone_safelayer/`（`LINT_PASS v4`, 四表 85 IDs `unregistered_dirs=0`, `audit_preflight.py` 0 ERROR）；
  - 基准：`HalfCheetah-v4` & `Walker2d-v4`（`Kasaura RA-L 2023` 标准状态依赖机械功率 + 总电流多面体约束，100% 共享 FP32 Batched FISTA QP 安全滤波器），独立互斥 `probe_seed=0`（与正式 Tier-1 `[101..505]` 严格隔离）；
  - 8 臂零致残单变量对决：`SE-RL (DPre)`、`Exact KKT (OptLayer/BarrierNet)`、3 档 `Penalty-SP-RL (c=0.1/1.0/5.0, Markgraf 2026)`、`Identity STE (Walter 2025)`、去对偶锥耦合消融 `tc_axis`、`Ours (TC-BP, lambda=0)`；若 Gate-0 无法在零超参下显著净胜全部钢人基线与消融，直接 0 留恋止损切换至 `C3`（变延迟接触冲击安全控制）。

---

## Round 6 Gate-0 3D 实测诚实止损：`NV4-11 (TC-BP)` (`L0_FALSIFIED`, 2026-12-14)
- **实机算力**：`l40s-1 (P141)`, `4767.71s`, 严格 FP32 (`allow_tf32=False`), `probe_seed=0` (`HalfCheetah-v4` + `Walker2d-v4` × 7 钢人臂 × `45k` 步 SAC, 12 局 CRN 盲测)。
- **铁面 Gate-0 实测数据**：
  - `HalfCheetah-v4`：`arm1_sp_exact_kkt` (`3334.3 ± 134.3`) 全场第一；`Ours TC-BP` (`2323.3 ± 120.4`) 反输 `Exact KKT` **`-1011.0 (0W/12L)`**，亦输于消融 `tc_axis (3024.9)`；
  - `Walker2d-v4`：`Ours TC-BP` (`352.6`) 弱于 `Identity STE (385.6)` 与 `tc_axis (424.1)`，与 `Exact KKT (354.3)` 打平。
- **证伪根因**：在 6D 真实 MuJoCo 状态依赖多面体中，切空间仍有 $\ge 3$ 维自由度，2D 双约束全零墙角死锁未发生；反而 `TC-BP` 透传向内法向分量放大了离策略 Critic 边界噪声，把贴功率极限奔跑的策略拉偏。已落盘 `STOP_NOTE.md` 并同步四表，彻底转向“现象先行”的 Round 7 延迟耦合刚体接触瞬态安全控制。

---

## Round 7 新立项与 Gate-0 入队：`NV4-12 (BPW-CBF: 延迟未知刚体接触在途盲推功-动能安全屏障)` (`YELLOW` 严守混合延迟盲推边界，2026-12-14)
- **双路独立去壳查重汇合（11 篇官方 arXiv ID 全部 G36 验真）**：
  - 路线 A（`115c5805` 控制/时滞 CBF/能量罐）与路线 B（`aae46989` 延迟 Safe RL/异步接触安全）同步捕获 2025–2026 关键近邻：`Zanella et al. (2026-11, arXiv:2611.41549)`（零延迟单侧定向动能 CBF）、`Kiss/Molnar/Ames (2026-03, arXiv:2603.24566)`（光滑动力学输入延迟 ICBF）、`Wang et al. (RA-L 2025, arXiv:2405.04859)`（零延迟未知刚度 FC-CBF `Guarding Force`）、`ContactRL (2025-12, arXiv:2512.03707)`、`Boundary Fragility (2026-11, arXiv:2611.35684)` 与 `SRL-VIC (RA-L 2024, arXiv:2406.13744)`。
  - **两路共同锁定的真实未撞车窄缝**：自由空间预测器 + 定向动能 CBF 仅约束撞击瞬时动能 $\frac{1}{2} m v_n^2$，无法应对 **时变延迟 $d_t \in [1, 5]$ 步（`50–250 ms`）× 未知高度（$\pm 2.8\text{ cm}$）× 未知 3D 表面倾角（$[-4^\circ, +7^\circ]$）× 10× 未知刚度（MuJoCo `solref` `0.020–0.160`）** 下的**不可撤回在途动作队列盲推压入功（Irrevocable Blind-Push Spring Work）及上坡切向-法向盲推耦合压溃**；通过 1 行代数排雷提前排除固定延迟平板上被恒定速度上限打平的陷阱，精准锁定 **时变延迟实时包 ACK 队列预算 + 首触在线刚度上界坍缩 + 上坡切向-法向盲推耦合屏障**。
- **官方 `Robosuite Wipe` 3D 7-DoF Panda 真机冒烟信号（`0.0` `t=0` 泄露，`assert_arm_parity=True`）**：
  - `Guarding Force (arm1)` 峰值力 `137.6 / 164.0 N`、`Veto-1 (arm6)` `72.7 / 77.1 N`、`Zanella+Molnar (arm3)` `58.2 / 72.7 N` vs **`BPW-CBF (arm9)` `50.7 / 52.5 N`**（跨 10× 刚度与上/下坡仅 1.8N 极窄波动）。
- **Gate-0 完整 10 臂探针入队（`l40s-1 P148`, `N=48` 配对 CRN 3D 工况, 4-worker `spawn`, 严格 FP32 `allow_tf32=False`）**：
  - 目录：`experiments/nv4_blind_push_delay_cbf/`（四表已注册 `NV4-12`，`audit_preflight.py` 0 ERROR），预计运行 ~2.5 分钟出全量 `Stage-0a + Stage-0b` 硬裁决结果！

---

## Round 7 Gate-0 3D 实测诚实止损：`NV4-12 (BPW-CBF)` (`L0_FALSIFIED`, 2026-12-15)
- **实机算力**：`l40s-1 (P148)`，仅 `119.03s`（2.0 分钟），官方 `Robosuite Wipe` 3D 7-DoF Panda，`N=48` 配对 CRN，`t=0` 泄露 `0.0`，`assert_arm_parity=True`。
- **Gate-0 硬裁决（`FAIL_NO_HEADROOM_ALREADY_SOLVED`）**：
  - 1 行平凡基线 `arm7_veto1_const_cap_tight` 拿下 **`85.4% SafeSR / 6.2% Viol / 0.0% Freeze`**，反杀 `Ours BPW-CBF` (`56.2% SafeSR, 28.3% Freeze`) 高达 **`-29.2 pp (2W-16L, p=0.0013)`**，甚至高于 `Oracle (75.0%)`；
  - 在线刚度坍缩核心消融 `arm8 (56.2%)` 与 `arm9 (56.2%)` 完全打平（`+0.0 pp, p=1.000`）。
- **止损与战略切换**：已写 `STOP_NOTE.md` 并同步四表，彻底告别“$v=0$ 即安全平衡点的准静态接触”场景，转向 **1 行静态常数物理上不可解的高维时序稀疏故障群检定位 (`H2`) 或动态非固连安全控制 (`H3`)**。

---

## Round 8 0-GPU 双路独立查重止损：`H2`（黑盒时序稀疏群检压力测试）（2026-12-15）
- **两路不共享上下文独立查重汇合**：
  - 路线 A（`7592c830` CPS 证伪/AST）：锁定 `FalStar / aLVTS (Ernst et al., QEST 2019 / ACM TOMACS 2021)`、`Two-Layered MCTS (Zhang et al., IEEE TCAD 2018)`、`Part-X (Pedrielli/Fainekos, IEEE TASE)`、`Ramezani et al. (IEEE TCAD 2022/2024)` 与 `Shi et al. (ETH, RSS 2024)`；
  - 路线 B（`55fa62bc` 稀疏时序攻击/高维 BBO）：锁定 `BlackTreeS (AAAI 2023)`、`GTBO (arXiv:2310.03515)`、`GraCe (ICML 2024)`、`Sparse-RS (AAAI 2022)` 与 `Sun et al. (AAAI 2020)`；
  - 两路同步预警：闭环大窗口群检存在物理「稀释-饱和-相消悖论」，且在 $T=250\text{--}500$ 时域极易被 10 行平凡基线（标称低裕度锚点 / 20 次等距短脉冲扫频）打穿。
- **0-GPU 止损裁决**：直接 0-GPU 淘汰 `H2`，零算力浪费，立即对 `H3`（非固连托盘搬运压弯耦合摩擦锥-避障安全屏障）启动双路独立去壳查重。

---

## Round 8 0-GPU 双路独立查重止损：`H3`（高速非固连托盘压弯耦合安全滤波）（2026-12-15）
- **两路不共享上下文独立查重汇合**：
  - 路线 A（`8fce1d03`）直接判 **`RED`**，路线 B（`6eff73b8`）判 **高危偏红 `YELLOW`**：实锤命中 `Subburaman RA-L 2023`（自适应倾斜摩擦锥 QP）、`Heins & Schoellig RA-L 2023/2025`（非固连高速压弯+动态避障 MPC）、`Arrizabalaga ICRA 2024`（虚拟四旋翼压弯 RAC-QP）、`WAITR RA-L 2024`、`HANDLE ICRA-W 2026`、`Hynninen & Kyrki RA-L 2026`（防洒急停安全层）及 `Fan & Ni Machines 2026`（MC-SCCF 多约束 CBF）。
  - 两路同步实锤相对阶 2–3 短视死穴：单步 HOCBF 无法预压弯，而全状态鲁棒 MPC（Heins & Schoellig）已能以 100Hz 自然规划最优压弯急刹，缺乏不可替代性能净胜。
- **0-GPU 止损裁决**：零留恋 0-GPU 淘汰 `H3`，转向黑盒学习型安全值函数/屏障在未知物理工况漂移下的 **零崩溃测试时符号化 Bellman 残差重校 (`M1`)**。

---

## Round 9 — 0-GPU 双路查重排雷记录：`M1`（有符号单步安全 Bellman 残差测试时安全滤波器重校）→ `RED` 0-GPU 止损

- **三源预取**：`scratch/r9_m1_scan/novelty_prefetched_candidates.json`（41 篇）。
- **独立查重裁决（路线 A `bfd899da`，直接判 `RED`）**：
  1. **正面撞车 `ACoFi`（Huriot, Tabbara & Sibai, L4DC 2026, `arXiv:2604.18482`）**：在学习型 HJ 可达安全滤波器 $Q_\theta(s,a)$ 上利用单侧有符号安全值残差 $\max\{Q_\theta - R_t, 0\}$ 执行 OOD 动力学漂移下的在线测试时安全重校；
  2. **正面撞车 Lars Lindemann 组（2026.10, `arXiv:2610.23746`）**：直接构造有符号单步屏障残差（signed barrier shortfall）结合 **e-values / 测试超鞅** 实现 anytime-valid 在线安全裕度重校，并在 **3D Isaac Sim** 上完成实测；
  3. 叠加经典先驱 Taylor/Ames (L4DC 2020) 与 Castañeda/Tomlin (2021) 残差自适应 CBF。
- **0-GPU 止损裁决**：立即判 `RED` 0-GPU 止损（未建 `experiments/nv4_*` 目录、零 GPU 浪费，终止冗余路线 B 子代理）。彻底跳出「经典 CBF 局部补丁 / 单步残差校准 / 静态参数 IS」红海，启动 Round 10 跨学科蓝海切口扫描（重点评估 `R10-C`: 基于学习型 Committor 反应坐标的自适应多级分裂无偏闭环稀有失效估计）。
