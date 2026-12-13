# [Main #1 · VLA-06] 红队深度审计报告

**审计对象**：`ideas/idea06_flow_tts/manuscript_icml2027/main.tex` & `main.pdf`（对照 `manuscript_neurips2027` 及 `experiments/ca01_bon_mirage`）
**代码与数据核查范围**：`ideas/idea06_flow_tts/*.py`、`ideas/idea06_flow_tts/results/*.json`（commit `2a261e5`，绝对只读，零实验运行，全部统计量基于原始 JSON 用 Python `math.comb` / `numpy` 独立复算）。

---

## 1. 一句话核心机制（通用 ML 语言）

对于在条件分布 $p(\bx_0 \mid o)$ 上训练的线性条件流匹配（Linear CFM）速度场 $v_\theta(\bx_t, t \mid o) \approx \E[\bx_1-\bx_0 \mid \bx_t, o]$：在 $t=1$ 处因噪声先验 $\bx_1 \perp \bx_0$，单步欧拉投影 $\bx_1 - v_\theta(\bx_1, 1 \mid o)$ 直接逼近条件期望 $\E[\bx_0 \mid o]$（从而抹除后续 ODE 积分在 $t\to 0$ 重新注入的数据集方差 $\sigma^2$），利用大样本批量平均（`K1_mean8`）或二步确定性收缩（`K2_zero`）规避高维高斯球壳在 $\bx_1=\mathbf{0}$ 处的 OOD 盲区，并以 $t=0.5$ 处的反向对称探测差 $\|\hat{\bx}_0(\tfrac{1}{2}\bar{\ba}+\tfrac{1}{2}\bdelta)-\hat{\bx}_0(\tfrac{1}{2}\bar{\ba}-\tfrac{1}{2}\bdelta)\|_2$（Tweedie 后验协方差身份）作为门控决定是否退回多步采样。

---

## 2. 预测 ICML 2027 分数与判词

- **预测分数**：**4.0 / 10**（Weak Reject）
- **分级**：**高危建议撤或大改**（若不补 `Adaptive-K` 的真实 VLA/LIBERO 实验、不扩大 LIBERO 初始状态覆盖至全量、不补引并区隔 2026 年多篇直接撞车文献，在 ICML 2027 几乎必被强审稿人以“经验收益仅来自单一 0.45B 弱模型 + 评测仅有 6% 初始状态 + 关键模块零 VLA 验证 + 重大漏引”击穿）。
- **最致命判词**：**论文把“在单一 0.45B 弱模型和 6% LIBERO 初始状态上偶得的 1–2 步提分”包装成覆盖双架构的普遍定律，同时作为卖点的 `Adaptive-K` 在真实 VLA 上零实验、理论恒等式与白盒实测自相矛盾，且彻底漏引 2026 年直接撞车的单步 VLA 与 Flow-Tweedie 文献。**

---

## 3. 真实亮点（≤ 2 条）

1. **严格的 Paired-CRN 工程对照与透明的重叠账本**：所有 LIBERO 实验采用统一 FP32、同初始状态与同底噪张量银行配对（`ep_seed * 100 + ci`），并在 `main.tex:L226` 与 `L291` 明确披露 Table 1 与 Table 3 之间存在 `480` 条共享 `seed=7` 基线轨迹（经逐回合核对，`120×4` 组 `success` 完全 `120/120` 一致、`steps` `117–119/120` 一致），没有重复记作独立样本；对 `mean_bon` 等于 80-pass 蒙特卡洛估计 $\E[\bx_0 \mid o]$ 的机制诊断直觉清晰。
2. **发现并双架构白盒复现了 $r=0$ 原点 OOD 与 $r=0.75$ U 型误差曲线**：在 `64` 个真实 LIBERO 状态上（`exp_whitebox_tweedie_audit.py`），$\pi_{0.5}$ 与 SmolVLA 均出现随半径 $r=\|\bx_1\|_2/\sqrt{D}$ 先降后升的 U 型曲线（共同在 $r=0.75$ 取最小，`0.1915` / `0.4358`），且在 SmolVLA 上 `K2_zero` 与 `K1_mean8` 确能显著修复 `K1_zero` 的性能塌陷（$p=0.0117$ / $0.0154$）。

---

## 4. Top 3 致命攻击点（按严重度排序）

### 致命攻击点 1：全部统计显著增益 100% 依赖单一 0.45B 弱模型（SmolVLA），旗舰 $\pi_{0.5}$ 无一显著；LIBERO 仅测前 3/50 初始状态（6%），且确定性策略跨“3-seed”出现大面积结果翻转
- **证据 1（$\pi_{0.5}$ 全面不显著且反例频出）**：
  - 在 3-seed 验证（`Table 2`, `main.tex:L279-284`，复算见 `l40s_3seed_zero_vs_ten_pi05.json` + `l40s_3seed_k2zero_pi05.json`）中，**$\pi_{0.5}$ (3.3B, $n=360$) 没有任何一项对比达到 $p<0.05$**：`K2_zero` vs `K10_rand` 仅 `17W/10L`（$p=0.2478$）、`K1_mean8`（$p=0.3269$）、`K1_rand`（$p=0.5235$）、`K1_zero`（$p=0.5716$）；`Table 7` 壳层 OOD 检验在 $\pi_{0.5}$ 上同样全部不显著（`K2_zero` vs `K1_zero` $+0.83$\,pp, $p=0.6476$；`K1_mean8` $p=0.8238$；`K1_rand` $p=1.000$）。
  - 在 8 方法基准（`Table 3`, `main.tex:L299-307`, `l40s_pi05_blockA_4suites.json`）中，**$\pi_{0.5}$ ($n=120$) 上排名第一的是被作者批评的 `medoid_bon`（`98.33%`）**，而非 `euler_1step`（`97.50%`，vs `vanilla` `6W/2L`, $p=0.2891$）；作者自己的 `tweedie_proj`（`93.33%`）和 `bid_coh`（`92.50%`）还**低于** `vanilla`（`94.17%`）；而反向对照 `tweedie_max` 在 $\pi_{0.5}$ 上竟得 **`95.00%`（高于 `vanilla` 且平 `mean_bon`）**！SmolVLA ($n=160$, `l40s_smolvla_blockA_40ep_4suites.json`) 上排第一的则是 `mean_bon`（`79.38%` > `euler_1step` `78.75%`）。`Table 3` 通过把 $\pi_{0.5}$ 的 `120` 回合与 SmolVLA 的 `160` 回合**非对称混池**（SmolVLA 占 57.1%），制造了 `euler_1step` 独占榜首的假象。
  - **跨 seed 方差宣称以偏概全**：`main.tex:L262` 与 `Table 2` 宣称 `K1_mean8` 跨 seed 标准差收紧 $3.2\times$（`0.52%` vs `1.68%`），但分骨干看，$\pi_{0.5}$ 上 `K10_rand` 的跨 seed 标准差仅为 **`0.39%`**（3 个 seed：`94.17%, 95.00%, 94.17%`），反而比 `K1_mean8`（`1.04%`）、`K2_zero`（`1.04%`）、`K1_rand`（`1.42%`）**稳 $2.7\times\text{--}3.6\times$**！且 `std` 用的是 $N=3$ 的总体标准差 `ddof=0`（样本标准差 `ddof=1` 为 `0.64%` vs `2.06%`）。
- **证据 2（LIBERO 仅测 6% 初始状态 + 伪 3-seed + 确定性策略跨 seed 巨幅漂移）**：
  - `l40s_kstep_tweedie_discovery.py:L241`（被 `l40s_3seed_zero_vs_ten.py:L22-25` 直接导入）写死 `obs = env.set_init_state(inits[ep % len(inits)])`，且 `n_trials=3`。官方 LIBERO 每任务有 **50** 个初始状态（4 套件共 2,000 局），该论文**全篇 3-seed 共 360 局/模型实际上只测了每个任务的前 3 个初始状态 `inits[0:3]`（仅占官方测试集 6%）**，并非 9 个独立初始状态（`main.tex:L492` 仍按“80 簇每簇 9 局”做 cluster bootstrap）。
  - 更反常的是，逐回合比对 `l40s_kstep_discovery_smolvla.json`、`l40s_3seed_zero_vs_ten_smolvla.json` 与 `l40s_3seed_k2zero_smolvla.json` 发现：**完全不使用流噪声随机种子的确定性策略 `K1_zero` 与 `K2_zero`（$\bx_1=\mathbf{0}$）在同一批 `inits[0:3]` 上跨 `seed ∈ {7, 42, 123}` 竟有 `74–82/120` 局步数不一致、`10–21/120` 局成败直接翻转**（如 `K2_zero` 在 `libero_10` `tid=0, ep=0`：`seed=7` 成/393 步、`seed=42` 败/520 步、`seed=123` 成/509 步）。这意味着所谓“跨 seed 方差”混入了 `env.seed(ep_seed)` 在 `OffScreenRenderEnv.reset()` 中未被 `set_init_state` 覆盖的环境/CUDA 隐式抖动，而非纯流采样方差。

### 致命攻击点 2：`Adaptive-K` 在真实 VLA 上零实验、与 Proposition 1 自相矛盾、且存在 NFE 统计双标
- **证据 1（核心门控在真实 VLA 与高维场景下零验证）**：
  - 论文标题三大支柱之一为 “Multimodal Phase Gates”，`Algorithm 1`（`main.tex:L205-214`）主打 `Adaptive-K`。然而通读所有脚本与 JSON，**`Adaptive-K` 从未在 $\pi_{0.5}$、SmolVLA 或 LIBERO 上跑过哪怕 1 个 episode**！
  - `Adaptive-K` 的全部实验仅存在于 `exp_multimodal_phase_boundary.py`（结果 `l40s_theorem3_multimodal_phase.json`）：一个 **2D 合成单步玩具环境**（3 层 SiLU MLP，`hidden=128`，动作仅 `[dx, dy]` 2 维，且第 3 维状态 `states[:, 2]` 直接把障碍物半径 `r_obs` 当作显式输入传给网络！`exp_multimodal_phase_boundary.py:L65-71`）。且障碍绕行方向 $\mathbf{u}$ 严格沿 $y$ 轴，代码中 4 个正交探针 `[[1,0],[-1,0],[0,1],[0,-1]]`（`L165`）恰好与 $\mathbf{u}$ 平行、阈值 $\tau=0.45$ 硬编码。
  - 论文在 `Limitations`（`main.tex:L353`）轻描淡写“扩展到 $D=1{,}600$ 需限制到末端平移子空间”，但从未验证：在真实 VLA（如 SmolVLA 单步分散度已达 `0.2393`、`k1_zero_to_k2_zero_curv_l2` 达 **`0.4560`**，本身就卡在 $\tau=0.45$ 上！）上，`Adaptive-K` 不会在正常单峰 LIBERO 任务上疯狂误触发 $K=10$，且若在 $d$ 维块动作中出现未与坐标轴对齐的分叉 $\mathbf{u}$，Eq. (10) 内 $\bdelta_p^\top \mathbf{u}$ 会被 $1/\sqrt{d}$ 严重稀释，而穷举坐标轴则需 $2d$ 次评估，代价远超 $K=10$。
- **证据 2（算法设计自相矛盾）**：
  - `Proposition 1` 与 `Table 7` 刚刚证明 `K1_zero`（$\bx_1=\mathbf{0}$）在 $D=1{,}600$ 落入原点 OOD 陷阱（SmolVLA 暴跌 $-6.39$\,pp vs `K2_zero`, $p=0.0117$），`Conclusion`（`main.tex:L350`）也呼吁改用 `K2_zero` 或 `K1_mean8`；然而 **`Algorithm 1` (`main.tex:L206, L210`) 中 `Adaptive-K` 的锚点与单峰输出却依然是 `K1_zero`（$\bar{\ba} \leftarrow -v_\theta(\mathbf{0}, 1 \mid \mathcal{C}(o))$）**！
- **证据 3（NFE 口径双标）**：
  - 在 `exp_multimodal_phase_boundary.py:L173-174, L214` 与 `main.tex:L328, L485` 中，`Adaptive-K` 的 `6.95 NFE` 按 `2.0 + 10.0 * 0.4953` 计算——把 `1` 次 `K1_zero` + **`4` 次正交探针前向**（2 对反对称探针，在 $D$ 维对应 $2P$ 次）算作 `2` 次 batched NFE；`K1_mean8`（`batch=8`）在 `main.tex:L189` 算作 `1` 次 pass；但 `Table 3` 中同样采用 batched 前向的 `mean_bon`（`batch=8` × 10 步）却被记为 **`80 Passes`**，以此突出“$80\times$ fewer denoiser passes”（实际同卡耗时 `Table 3` 仅快 `3.47×–3.52×`：`1123→324 ms` / `447→127 ms`，见 `Fig 3(b)`）。

### 致命攻击点 3：理论过度包装（恒等式/先假设后求导/机制错位）、白盒基准循环论证并反证 Theorem 1(a)、且严重漏引 2026 直接撞车先验
- **证据 1（理论定理实质较浅且部分脱离真实 VLA 训练机制）**：
  - **Theorem 1(a)**（`main.tex:L110-115`）并非 Tweedie 公式，而是线性插值 $\bx_t=(1-t)\bx_0+t\bx_1$ 在 $t=1$ 独立点上 $\bx_1 - \E[\bx_1-\bx_0 \mid \bx_1,o] = \E[\bx_0 \mid o]$ 的一行条件期望恒等式；**Theorem 1(b)** 依赖 $\bx_0 \sim \Ncal(\bmu, \sigma^2 I_D)$ 的各向同性高斯模型。
  - **Proposition 1(a)**（`main.tex:L147-152, L387`）声称证明了“向内偏移的 U 型误差曲线”，但证明 `main.tex:L387` 直接写着 *"Under the empirical hypothesis that radial extrapolation bias $b(r)$ achieves its minimum near the training shell ($r\approx 1, b'(1)\approx 0$) while angular variance satisfies $\frac{\mathrm{d}}{\mathrm{d}r}\nu(r)^2>0$..."*——先预设经验结论再对 $b(r)^2+\nu(r)^2$ 求一阶导数，且文中强调在两个模型上误差均最小于 $r^*=0.75$，**却从未在 LIBERO 闭环上评测过 `r=0.75`（如 `K1_r075`）**！
  - **Proposition 1(c)**（`main.tex:L154-160`）未解释核心矛盾：若 $\bx_1=\mathbf{0}$ 在 $t=1$ 因落入 $\Ncal(\mathbf{0}, I_D)$ 零概率空腔而 OOD，则 `K2_zero` 第一步落到 $\bx_{0.5}=\frac{1}{2}(\bmu(o)+\mathbf{e}_0)$ **同样落入 $t=0.5$ 训练分布 $\bx_{0.5}\mid o \sim \Ncal(\tfrac{1}{2}\bmu, \tfrac{1+\sigma^2}{4}I_D)$ 的高维壳层空腔中心**（球壳半径 $\approx \tfrac{1}{2}\sqrt{1+\sigma^2}\sqrt{D}\approx 20$），且 Eq. (8) 中的网络残差 $\tfrac{1}{2}\|\boldsymbol{\eta}_{0.5}\|_2$ 从未在真实 VLA 上测量或给出上界。
- **证据 2（白盒实测循环定义 GT 并直接反证 Theorem 1(a)）**：
  - `exp_whitebox_tweedie_audit.py:L214` 将 `16` 个样本的 $K=10$ 均值 `mc10_mean` 定义为 $\E[\bx_0 \mid o]$，导致 `Table 5` 中 $K=10$ 的 `Bias` 人为强制为 `0.0000`，并在 `Fig 2(a)(b)` 图例与纵轴直接标注为 `RMSE to E[x_0|o]` / `Relative Error to E[x_0|o]`（仅在附录 B `L410` 才交代是以 `mc10` 为参考）。此外 `radius_mse_mc10`（`exp_whitebox_tweedie_audit.py:L243`）计算的是平均 $L_2$ 范数而非 MSE/RMS。
  - 更致命的是，`Table 5` 实测：**$K=1$ 的真实 VLA 完全不满足 Theorem 1(a) 的零方差、无偏预期**——SmolVLA 在 $K=1$ 时色散高达 `0.2393`（$\pi_{0.5}$ 为 `0.0809`），对 `mc10` 的 $L_2$ 均值偏移高达 `0.3631`（$\pi_{0.5}$ 为 `0.1770`）。其根本原因之一在于 $\pi_0$/$\pi_{0.5}$ 等真实 VLA 采用 Beta 分布采样时间步（而非标准均匀分布涵盖 $t=1$ 端点，甚至截断在 $0.999$，见 `exp_multimodal_phase_boundary.py:L108` 注释错把 Uniform 写成“mirrors Pi0/SmolVLA training”），导致 $t=1$ 边界本身拟合不充分。
- **证据 3（严重漏引 2026 多篇直接撞车文献）**：
  - 完全未引用 **`arXiv:2606.05737`**（*Let It Be Simple: One-Step Action Generation for Vision-Language-Action Models*，已提出 VLA 因高信息量观测 $\to$ 低维紧凑动作的条件结构差异，可直接单步 Flow-Matching 并在 LIBERO 评测）；
  - 完全未引用 **`arXiv:2604.05656`**（*SnapFlow*，直接在 $\pi_{0.5}$ 与 SmolVLA 的全套 LIBERO 40 任务 400 回合上对比 1-step 与 10-step）；
  - 完全未引用 **`arXiv:2605.00941`**（*The Divergence is the Uncertainty: A Closed-Form Identity for Flow Matching*，已通过 Tweedie 公式在线性流匹配中导出速度场雅可比/散度与后验协方差的闭式恒等式并用于免训练不确定性估计，与 Theorem 2(b) 高度重合）；
  - 同时漏引 **`arXiv:2603.12480`**（*One-Step Flow Policy*，含 $\pi_{0.5}$ 实验）、**`arXiv:2603.01469`**（*Mean-Flow based One-Step VLA*）、**`arXiv:2507.10543`**（*MP1*）及探讨流匹配初始步零化/OOD 的 **`arXiv:2503.18886`**（*CFG-Zero\**）。

---

## 5. 其余次要问题清单（含多稿重叠与 CA-01 协同风险）

1. **摘要内部数字小口径矛盾**：`main.tex:L58` 称 SmolVLA 1–2 步提升 `+10.28 to +10.83 pp, p <= 3.4e-4`，但其中 `+10.28 pp` 的 `K1_rand` 实测 $p = 4.45 \times 10^{-4} > 3.4\times 10^{-4}$（`Table 2` 与正文 `L262` 已写为 `p <= 4.5e-4`，摘要忘改）；`L58` 称 $\pi_{0.5}$ `p >= 0.25, up to 42.2 Hz`，但 `K2_zero` 实测 $p=0.2478$，且 `42.2 Hz`（`1.60×`）是 `K1_zero` 的速度而非 `1–2 步`推荐方案（`K1_rand` `39.8 Hz`, `K2_zero` `35.7 Hz`）。
2. **`BID-Coh` 基线被简化削弱 & 实现不对齐**：`l40s_pi05_seal_suite.py:L168-174` 与 `l40s_smolvla_seal_suite.py:L208-214` 中的 `bid_coh` 缺失了 BID 原论文（`arXiv:2408.17355`）核心的“强/弱策略前向对比项”，仅留后向重叠 L2 项，且首步 `prev_tail is None` 时回退到作者自己的 `argmin(curv)`（`tweedie_proj`），采样数也仅 $N=8$；另 `medoid_bon` 在 $\pi_{0.5}$ 中加权 `[1,1,1,0.5,0.5,0.5,0.5]`（`l40s_pi05_seal_suite.py:L164`），在 SmolVLA 中未加权（`l40s_smolvla_seal_suite.py:L205`）。
3. **Table 1 速度表混用均值延迟与中位数频率**：`main.tex:L230` 虽作了标注，但导致 SmolVLA 上 `K1_mean8` 均值延迟更慢（`77.0 ms` vs `K1_rand` `74.3 ms`，加速 `3.29×` vs `3.42×`）却标出更高 `Hz`（`136.9 Hz` vs `134.2 Hz`）。
4. **未报告的历史/未完成文件**：`results/l40s_pi05_blockB_n_scaling.json`（仅 1 个键 `N2__tweedie_proj`: 90.0%）与 `l40s_smolvla_blockB_n_scaling.json`（仅跑到 `N=4`, `N2__tweedie_proj` 40.0% < `N1__vanilla` 50.0%）停在早期 `N`-scaling 路线后放弃；`K2_zero` 的 3-seed 结果无对应 `.py` 脚本归档在仓内；`verify_all_numbers.py:L7-8` 和 `make_figures_icml.py:L15-16` 硬编码作者本地 Windows 路径 `C:\Users\33539\Desktop\auto\...`。
5. **与 `manuscript_neurips2027` 重叠风险**：`manuscript_icml2027` 与 `manuscript_neurips2027` 共享完全相同的实验 JSON 账本和完全相同（`fig1`/`fig4` MD5 完全一致）的 4 张核心图，只是压缩版面、重排定理编号（Theorem 2→Prop 1, Theorem 3→Theorem 2）并补入 `K2_zero` 3-seed 与 5 篇文献。**严禁两份同时投递（百分百一稿多投）**，仅能保留一份。
6. **与 `CA-01`（`experiments/ca01_bon_mirage`）同投 ICML 2027 的互相拆台风险（高风险！）**：
   - 两篇不仅**共享高度雷同的方法论与行文模板**（均使用 `icml2026.sty`、均强调“strict `torch.float32` on L40S”、“paired CRN”、“exact two-sided McNemar tests”、“shared VLM KV cache”、“180° alignment”、“replan=10”且**同测 $\pi_{0.5}$ (3.3B) 在 LIBERO-10 上的表现**），若落入同一 AC/审稿池极易被识别为同一团队拆分或相互隐瞒关联工作。
   - **核心科学叙事存在直接冲突（互相拆台）**：
     1. **对 `z=0`（确定性零噪声采样）态度截然相反**：`CA-01`（`main.tex:L227, L300-301`）把 `Det-Cont`（$z_{>t^*}\equiv\mathbf{0}$）和 `PureZ0`（全轨迹 $z\equiv\mathbf{0}$）作为核心工程解药（称可把 $\pi_{0.5}$ 单样本提升 `+9.4 pp`），却**未察觉 $z=\mathbf{0}$ 落入 $t=1$ 高维壳层 OOD 陷阱**；而 `VLA-06` 恰好以揭示并批判 `z=0` 的原点 OOD 陷阱（`Prop. 1`）作为核心贡献之一。
     2. **对 $K=1$ 后验均值 vs $N=8$ 动作方差/几何共识的结论冲突**：`CA-01` 在 $\pi_{0.5}$ 启用 `Det-Cont` 消除了下游噪声后，仍测得 `+21.9 pp`（$53.1\% \to 75.0\%$）的“纯步-$t^*$ 因果动作冗余空间（`Det-Oracle`）”，且指出 `t^*=20` 时多样本动作选择有效（`+18.8 pp`）而 `L2-Medoid` 因多模态塌缩在 $\pi_{0.5}$ 掉 `-6.2 pp`；但 `VLA-06` 主张操控任务局部单峰、$K=1$ 已直达 Bayes 最优均值、无需 $N=8$ 采样的同时，在 $\pi_{0.5}$ LIBERO 上 **`medoid_bon` 却以 `98.33%` 排名第一**（`LIBERO-10` 上 `medoid_bon` 93.3% > `euler_1step` 90.0% > `vanilla` 86.7%）。两篇在同模型（$\pi_{0.5}$）、同基准（LIBERO-10）上各执一词且互不引用，同投 ICML 会让审稿人质疑作者对同一现象的解释前后矛盾。

---

## 6. 数字核对表（核心指标全量复算）

| 论文数字 | 位置 | JSON 来源键 | 独立复算值 | 一致? |
|---|---|---|---|---|
| 严格不重叠 rollout 总数 `6,320`（毛数 `6,800`，重叠 `480`） | `L58, L226, L492` | `kstep` (2160) + `blockA` (2240−480) + `3seed` (1920) + `k2zero` (480) | `6,320`（`480` 共享 `seed=7` 基线 `success` `480/480` 一致） | 一致（注：仅用 `inits[0:3]`） |
| Table 1: `K2_zero` 均值/池化 (`97.50 / 79.17 / 88.33%`, `+9.17`, `31/9`, `p=.0007`) | `L240` | `l40s_kstep_discovery_{pi05,smolvla}.json` -> `runs[*__K2_zero]` | `97.50 / 79.17 / 88.33%`, `+9.17`, `31/9`, `p=0.00068` | 一致 |
| Table 1: `K10_rand` (`94.17 / 64.17 / 79.17%`) | `L249` | `l40s_kstep_discovery_{pi05,smolvla}.json` -> `runs[*__K10_rand]` | `94.17 / 64.17 / 79.17%` | 一致 |
| Table 1: `K20_rand` (`95.83 / 66.67 / 81.25%`, `12/7`, `p=.3593`) | `L247` | `l40s_kstep_discovery_{pi05,smolvla}.json` -> `runs[*__K20_rand]` | `95.83 / 66.67 / 81.25%`, `12/7`, `p=0.35928` | 一致 |
| Table 1 隔离频率/增速：`K1_rand` $\pi_{0.5}$ `39.8 Hz (1.47×)`，Smol `134.2 Hz (3.42×)`；`K1_mean8` Smol `136.9 Hz (3.29×)` | `L241, L243` | `l40s_whitebox_tweedie_{pi05,smolvla}.json` -> `isolated_latency` | `39.8 Hz` (mean `1.47×`), `134.2 Hz` (`3.42×`), `136.9 Hz` (mean `3.29×`) | 一致（混用 median Hz 与 mean 增速） |
| Table 2: `K2_zero` 3-seed (`96.39±1.04`, `p=.248`; `77.50±1.36`, `p=2.8e-5`; 池化 `86.94%`, `+6.39`, `[+2.78,+10.14]`, `79/33`, `p=1.6e-5`, `p_Holm=6.5e-5`) | `L279` | `kstep` (s7) + `3seed_k2zero` (s42,s123) vs `K10_rand` | `96.39±1.04` (`p=0.2478`); `77.50±1.36` (`p=2.77e-5`); `86.94%`, `+6.39`, `[+2.78,+10.14]`, `79/33`, `1.636e-5`, `6.543e-5` | 一致（`ddof=0`，`ddof=1` 未报） |
| Table 2: `K1_mean8` 3-seed (`96.11±1.04`, `p=.327`; `76.94±1.04`, `p=3.4e-4`; 池化 `86.53±0.52%`, `+5.97`, `[+1.67,+10.14]`, `86/43`, `1.9e-4`, `5.8e-4`) | `L280, L262` | `kstep` (s7) + `3seed_zero_vs_ten` (s42,s123) | `96.11±1.04` (`0.3269`); `76.94±1.04` (`3.41e-4`); `86.53±0.52%` (`ddof=0`), `+5.97`, `[+1.67,+10.14]`, `86/43`, `1.919e-4`, `5.758e-4` | 一致 |
| Table 2: `K1_rand` 3-seed (`76.94±1.96`, `p=4.5e-4`; 池化 `86.25%`, `+5.69`, `[+2.08,+9.31]`, `85/44`, `3.9e-4`, `7.7e-4`) | `L281` | `kstep` (s7) + `3seed_zero_vs_ten` (s42,s123) | `76.94±1.96` (`p=4.453e-4`); `86.25%`, `+5.69`, `[+2.08,+9.31]`, `85/44`, `3.872e-4`, `7.743e-4` | 一致（但摘要 `L58` 误写 `p<=3.4e-4`） |
| Table 7: SmolVLA `K2_zero`/`K1_mean8`/`K1_rand` vs `K1_zero` (`+6.39`, `50/27`, `p=.0117`; `+5.83`, `45/24`, `p=.0154`) | `L505-507` | 同上 3-seed 合并数据集 | `+6.39` (`50/27`, `p=0.01167`); `+5.83` (`45/24`, `p=0.01543`) | 一致 |
| Table 3: `euler_1step` (`97.50 / 78.75 / 86.79%`, `42/16`, `.0009`) vs `mean_bon` (`86.07%`, `19/17`, `p=.87`) vs `tweedie_max` (`73.93%`, `51/15`, `p=1.0e-5`) | `L299-307, L264` | `l40s_pi05_blockA_4suites.json` + `l40s_smolvla_blockA_40ep_4suites.json` | `97.50 / 78.75 / 86.79%`, `42/16` (`p=0.00086`); `86.07%`, `19/17` (`p=0.8679`); `73.93%`, `51/15` (`p=1.01e-5`) | 一致（未报单模型 $p$ 与非对称样本数混池） |
| 白盒审计：$\sigma_{10}/\sigma_1$ `4.24×` ($\pi_{0.5}$) / `3.89×` (SmolVLA)；$r=0.75$ 最小 (`0.1915` / `0.4358`)；$r=0$ 增量 (`+22.9%` / `+6.8%`) | `L315-323, L449-455` | `l40s_whitebox_tweedie_{pi05,smolvla}.json` -> `theorem1_k_curve`, `theorem2_radius_sweep` | `4.242×` / `3.889×`; min `0.1915` / `0.4358`; `+22.91%` / `+6.76%` | 一致（但参考均值是 `mc10` 非真 $\E[\bx_0\|o]$） |
| Table 6 相图：Mixed `Adaptive-K` `75.07±1.51%` vs `K10` `69.53%` vs `K1_zero` `50.47%` (`49.53%` switch, `6.95 NFE`) | `L328, L334, L485` | `l40s_theorem3_multimodal_phase.json` -> `mixed_regime` | `75.07±1.51%`, `69.53%`, `50.47%`, `49.53%`, `eff_nfe_batched=6.95` | 一致（NFE 把 4 次探针算 1 次） |
| Prop 1(a) 尾概率上界 `< 10^{-194}` ($D=1600, r=0.25$) | `L147, L387` | 理论公式计算 | `exp(-449.2503) = 7.818e-196 < 10^{-194}` | 一致 |

---

## 7. 排版、匿名与视觉检查结论

- **总页数与正文页数**：`pdfinfo` 显示共 **12 页**；正文（Sections 1–7）在 **第 7 页第 2 栏中上结束**，紧接 `Impact Statement` 后 `References` 于 **第 7 页末尾起**至 **第 9 页顶部结束**，Appendix A–C 为第 10–12 页。正文严格满足 ≤8 页上限（富余 >1 页）。
- **匿名 / 代号 / 引用检查**：
  - 全文无作者真实姓名、机构、GitHub 链接或自引泄露，也未残余 `P71`/`Wave2`/`VLA-06`/`CA-01`/`idea06` 等内部工程代号；无 `TODO`、`??` 或未定义 `\ref`/`\cite`（经脚本自动核对全部为 `set()`）。
  - **模板年份错误**：`main.tex:L11, L358` 与 `main.pdf` 元数据（`Subject`）均仍使用 **`icml2026`**（`Proceedings of the International Conference on Machine Learning 2026`），投 ICML 2027 需替换为 `icml2027.sty`。
  - **小排版/视觉瑕疵**：`Algorithm 1`（`page-04.png`）第 13、16 行 `\COMMENT` 在 `algorithmic.sty` 下直接输出带花括号文本 `{Unimodal: posterior mean}`；`Fig 1(b)` 中 SmolVLA 端 `K2(0)` 与 `K1`、`K1(N=8)` 标签贴近折线较挤；`Fig 3(b)`（`page-11.png`）中 `Medoid-BoN` 与 `Tweedie-Basin` 圆点在 `(0.62–0.63, 5.36–5.71)` 处几乎重合；`Fig 4(a)` 热力图漏画了 `Table 6` 中的 `R=0.90` 行，且 `+26.55 pp` 四舍五入为 `+26.5pp`（正文写 `+26.55 pp`）。

---

## 8. 撞车文献列表（2025–2026 检索核实）

| arXiv 号 | 标题 | 是否已引用 | 撞车程度与核心冲突 |
|---|---|---|---|
| `arXiv:2606.05737` | *Let It Be Simple: One-Step Action Generation for Vision-Language-Action Models* | **未引用** | **极高（直接撞车）**：论证 VLA 因观测信息富集、动作目标紧凑而天然支持 1-step Flow Matching，并在 LIBERO 对比 1-step 与 10-step。 |
| `arXiv:2605.00941` | *The Divergence is the Uncertainty: A Closed-Form Identity for Flow Matching* | **未引用** | **高（理论直接撞车）**：将 Tweedie 公式推广至线性流匹配，证明 $\Cov(\bx_1 \mid \bx_t)$ 闭式等于速度场散度/雅可比（免训练直接算），与 Theorem 2(b) 方法核心重叠。 |
| `arXiv:2604.05656` | *SnapFlow: One-Step Action Generation for Flow-Matching VLAs via Progressive Self-Distillation* | **未引用** | **高**：同样在 $\pi_{0.5}$ 与 SmolVLA 上测 LIBERO 全 4 套件（40 任务 400 回合）1-step vs 10-step（注意其 $\pi_{0.5}$ 10-step 达 97.75%，高于本稿的 94.17%）。 |
| `arXiv:2603.12480` | *One-Step Flow Policy: Self-Distillation for Fast Visuomotor Policies* | **未引用** | **中高**：做 1-step 机器人流策略并与 $\pi_{0.5}$ 10-step 对比。 |
| `arXiv:2603.01469` | *Mean-Flow based One-Step Vision-Language-Action* | **未引用** | **中高**：将 MeanFlow 单步生成直接应用于 VLA 消除流采样噪声与延迟。 |
| `arXiv:2507.10543` | *MP1: MeanFlow Tames Policy Learning in 1-step for Robotic Manipulation* | **未引用** | **中**：早于本文的 1-NFE 机器人操作流匹配策略。 |
| `arXiv:2503.18886` | *CFG-Zero\*: Improved Classifier-Free Guidance for Flow Matching Models* | **未引用** | **中**：提出流匹配起点的零初始化/早步归零策略（Zero-Init）应对高噪起点速度场不准。 |
| `arXiv:2512.01809` | *Much Ado About Noising: Dispelling the Myths of Generative Robotic Control* | **已引用**（`pan2025mip`） | **高（叙事先驱）**：已系统否定多模态迷思并指出 2-step 回归足以匹配流策略；本稿仅以其需要重训作“正交”辩护。 |
| `arXiv:2408.17355` | *Bidirectional Decoding: Improving Action Chunking via Closed-Loop Resampling* | **已引用**（`liu2025bid`） | **基线被削弱**：本稿 `bid_coh` 省去了强/弱策略前向对比项。 |

---

## 9. 若有 1 台 L40S 48GB + 2–10 小时：最该补的 1 个决定性实验与最小修稿处方

### 最该补的 1 个决定性实验（~6–8 小时内可跑完）
**“高维真 VLA 上的 `Adaptive-K`（末端平移子空间探针 + `K2_zero` 锚点）+ 全量初始状态扩展验证”**：
1. **脚本与设置**：基于 `l40s_kstep_tweedie_discovery.py` 新建评估脚本，在 **SmolVLA-v1** 与 **$\pi_{0.5}$** 上：
   - **修复 1（扩充初始状态）**：把 `inits[ep % len(inits)]` 且 `n_trials=3` 扩为 **`n_trials=20`（或全量 `50`）** 覆盖 LIBERO 真实初始分布（重点测差异最大的 `libero_10` 与 `libero_spatial`：`40 tasks` 或 `20 tasks × 20 eps = 400–800 episodes`），同时测试**论文预测的理论最优点 `K1_r075`（单步与 `mean8`）**！
   - **修复 2（真 VLA 上的 `Adaptive-K` 验证）**：将 `Algorithm 1` 的锚点与单峰分支从 `K1_zero` 修正为 `K2_zero`（或 `K1_mean8`），在末端平移子空间（前 10 步 `dx,dy,dz` 投影或主方向探针）上于真实 LIBERO 4 套件（及一个带对称避障的 LIBERO/双路径仿真任务）实测 `Adaptive-K` 的 **误触发率（FPR）、触发召回率、真实延迟（ms）与成功率**。
2. **预期判据**：
   - 若在 `n_trials=20`（独立初始态）下 SmolVLA 仍稳健提升 $\ge +8\text{ pp}$、且 `K1_r075` 在 SmolVLA 上显著高于 `K1_zero` 且逼近/持平 `K1_rand`（$p < 0.05$），才能真正坐实 Proposition 1；
   - 若 `Adaptive-K` 在 LIBERO 单峰任务上误触发率 $< 5\%$ 且在双峰避障任务上触发率 $> 90\%$、成功显著压过 `K1_zero`/`K2_zero`，`Algorithm 1` 才不再是“纸上空转”。

### 最小修稿处方（零新增算力即可立即修复）
1. **诚实降格宣称**：标题与主命题不要把“SmolVLA 大涨 + $\pi_{0.5}$ 无损压缩”混写为双模型均显著提分；明确说明 $\pi_{0.5}$ 上准确性无显著差异（$p\ge 0.25$）且提速受限于 VLM prefix（仅 $1.3\text{--}1.5\times$）。
2. **修正算法与统计口径**：把 `Algorithm 1` 默认单峰输出改为 `K2_zero`；统一 `Table 3` 为每骨干 $n=120$ 对等池化并补全单骨干 $p$ 值；如实披露 3-seed 实际上只测了 `inits[0:3]`；统一 NFE 计数（明确区分 sequential steps vs total expert passes）；`Fig 2` 纵轴/图例改回 `to 16-sample K=10 mean`；修正摘要 `p <= 3.4e-4` 笔误及 `icml2027.sty`。
3. **补齐全部 2026 文献对比与与 CA-01 协同**：完整引用并定位对比 `arXiv:2606.05737`、`2605.00941`、`2604.05656`、`2603.12480`、`2603.01469`、`2503.18886`；与 `CA-01` 决策二选一或彻底重构双方边界。

---

## 10. 给审计管线的教训（可自动检查的通用规则）

1. **循环切片/假多 Seed 自动静态检测规则**：扫描所有基准评测脚本的 `for ep in range(n_trials):` 与 `inits[...]` 索引逻辑，自动检查 **`unique(initial_state_idx)` 是否随 `seed` 变化**；以及自动核对**确定性消融（如 `K1_zero` / `PureZ0`）跨 seed 是否出现非零胜负翻转**——一旦确定性策略跨 seed 出现步数/成败漂移，立即报警“存在未锁定的环境/CUDA 随机性且仅复用同一子集初始态”。
2. **模型分层拆包检验规则（Anti-Pooling / Simpson 检查）**：凡是多骨干/多套件汇总报告“Pooled significant ($p < 0.05$)”，审计脚本必须强制输出**每个子骨干的独立 $n$、独立 $W/L$、独立 McNemar $p$ 与独立 $\mathrm{std}$**，以及各子骨干样本量是否相等（抓出 `120` vs `160` 非对称混池），严禁“单弱模型驱动池化显著 + 反拉池化方差”蒙混过关。
3. **核心模块跨表存在性对齐检查（Algorithm-to-Table 映射检查）**：建立“论文主算法每个 `mode` / 每个定理提出的策略（如 `Adaptive-K`、`r*=0.75`）$\to$ 至少一个主表中的真实骨干闭环实验”强制映射；凡主算法核心模式仅在合成玩具（2D MLP）出现而在真实 VLA 主表中缺失者，自动标为 **Critical Gap**。
4. **Proxy-as-GT 与 NFE 口径一致性检查**：检查白盒/理论图表的纵轴标签（如 `E[x_0|o]`）与源码分母/参考点（如 `k_outs[10].mean()`）是否等价；检查所有方法算 NFE / Passes 时是否把“己方 batched 探针”计作 `1` 而把“基线 batched 采样”计作 `N×K`。
5. **同课题组组合风险（Portfolio Collision）交叉检索规则**：在同一会议窗口内，跨所有待投稿件自动检索**共享相同骨干+数据集（如 $\pi_{0.5}$ + LIBERO-10）、共享模板/话术指纹、或对同一算子（如 $z=0$ 确定性采样、$L_2$-Medoid）给出相反结论的稿件对**，提前拦截“审稿池碰撞与内部互相拆台”。
