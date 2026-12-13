# [Main #2 · VLA-02] 红队审计报告

（完整报告副本已写至 `/home/dk/.stillfail/homes/hzhe0083-gmail-com-2/agy/.gemini/antigravity-cli/brain/88b3d266-35c9-4937-9a7c-b387c502d814/scratch/vla02/audit_report.md`，仓库 `/home/dk/.stillfail/sessions/chat/c-103a68ae4ce26a62b2b367405aec4f0b/workspace/auto-research` 保持零修改。）

- **一句话核心机制（通用 ML 语言）**：针对因计算延迟耦合进闭环控制周期的异步流匹配（flow-matching）序列预测器，将反向传播 Vector-Jacobian Product（VJP）前缀引导约束仅保留在最大噪声第一步（$\tau=1$）执行（当单步 VJP 延迟增幅 $>10\%$ 或跨过离散控制步长阈值时，退化为零梯度的 3-chunk 散度加速指数时间集成 + 入口余弦平滑），并依据单步预测散度指数衰减地自适应收缩开环执行步长 $H_t$。
- **预测 ICML 2027 分数**：**3.5 / 10**｜**分级：高危，建议撤稿大改或重构重跑**
- **最致命判词**：**论文核心算法公式（Eq. 5 的 `Ada-Blend`）、消融实验主张（`Id-Jac` 无反向图）、实验边界设定（Spatial `max_steps=220`、SmolVLA `s_max=14`、`p75` 延迟追踪、PI-RTC `[d, C-s)` 软掩码）至少有 6 处与实际执行代码及 JSON 产物严重不符，且未对比 2026 年已有的零 VJP 异步块方法（FreeBar/VLASH）与 L40S 上的 Temporal Ensembling。**

---

## 一、真实亮点（≤2 条）

1. **揭示了一个真实且被忽视的工程/评测盲区**：在实测 GPU wall-clock 耦合下，全步长 VJP（10 步）的确在 L40S FP32 上将单块推理延迟从 282.3 ms 推高到 446.4 ms（$\pi_{0.5}$，+58.1%）和从 246.3 ms 推高到 580.9 ms（SmolVLA，+135.8%），且在所有 L40S 运行中通过 `H_t >= d_hat + 1` 做到了 `total_starvation_steps = 0`（核验 67 份 L40S JSON 确认为 0）。
2. **主表与统计检验脚本的数字口径自身高度一致**：对照 `results_p71_audit/*.json` 和 `results_4suites_fair/*.json` 逐条复算，Table 1、Table 2（含精确双边 McNemar p 值、Holm-Bonferroni 校正、80-task cluster-bootstrap CI）、Table 3、Table 5 的几乎所有数值均能精确复现（仅超参/方法定义/跨硬件引用存在严重图文不符）。

---

## 二、重点核查专项结论（针对审计任务要求）

### 1. “公平对比”是否真公平（同 seed / 同延迟模型 / 同 episode 数）？
- **相同点（真对齐部分）**：67 份 L40S JSON（共 2,010 episodes）确实全部使用 `seed=7`、`ep_seed = 70000 + tid*100 + ep`、每 suite 10 tasks × 3 trials = 30 episodes（4 suites 合计 120/backbone）、相同初始状态与 CRN 初始噪声，且 `total_starvation_steps == 0`。
- **不公平 / 不对称点（伪公平）**：
  1. **延迟追踪分位数不对称**：`main.tex:118` 声称 `Fair Online-d PI-RTC` 使用 `ceil(p75)`，但 `eval_async_rtc.py:190` 与 `eval_async_rtc_pi05.py:218` 实际用的是 **`ceil(p90)`**（`d_hi`），且 `PI-RTC` 直接取保守上界 `d_fixed_hat = d_hi`（`eval_async_rtc.py:775`, `eval_async_rtc_pi05.py:606`）；而 `Sparse-VJP-1` 和 `Ada-Blend` 取的是折中值 `d_med = round(0.5*(floor(p25) + ceil(p90)))`（`eval_async_rtc.py:408`, `eval_async_rtc_pi05.py:405`）。
  2. **Horizon 约束不对称**：`PI-RTC` 被硬锁为固定基线 `H_t = max(10, d_hi + 1)`，在 20 Hz 时将新步骤数 $H-\hat{d}$ 锁死到 `1.09–1.28` 步（未调大执行期 $s \in [d, C-d]$ 或给 `PI-RTC` 配自适应 $H$）；而 `Flow-Stitch` 启用了额外的 `adaptive_horizon`（`s_min=6`）。
  3. **跨基线漏跑与消融隐瞒**：L40S 主实验完全未跑 `TE`（Temporal Ensembling）基线，而此前 RTX 5090 数据（`results/w6..w10*.json`）显示在 SmolVLA 上 `TE` 在 Spatial 10 Hz（73.3% vs 63.3%）、Object 10 Hz（92.0% vs 90.0%）、Spatial 20 Hz（63.3% vs 46.7%）均优于或持平 `Ada-Blend`。

### 2. $\pi$-RTC 实现是否忠实于原论文（Black et al. 2025, `arXiv:2506.07339`）？
- **梯度顺序已修正，指导权重公式对齐，但软掩码作用域严重失真**：
  - 原论文（`arXiv:2506.07339`）与 `main.tex:116` 均定义为：冻结 $[0, \hat{d})$，并在 **$[\hat{d}, C - s)$**（即 `[d, 40)`，共 30–35 步）上施加指数衰减软掩码（Black et al. 2025 Eq. 5）。
  - 但实际代码 `eval_async_rtc.py:478-480` 与 `eval_async_rtc_pi05.py:458-460` 将 `eff_h = min(max(d_fixed_hat + 1, exec_h_hint), valid_len)` 传给 LeRobot 的 `get_prefix_weights(d_use, eff_h, 50)`。由于 `exec_h_hint = 10`，**在 20 Hz（$d \approx 10$ 或 $13$）下，`eff_h = d + 1`，导致软掩码过渡带退化为仅 1 步（`[10,11)` / `[13,14)`），相当于关闭了原论文最核心的 Soft Masking 机制（退化为 Hard Masking）**。
  - **重要反证**：即使在 10 Hz（$\pi_{0.5}$ 上 `d=5.00, H=10.00`，拥有 `H-d=5.00` 步新鲜动作，与 `SVJP-1` 的 `5.03` 步完全相同）时，`PI-RTC` 成功率依然从 `Vanilla` 的 `85.8%` 暴跌到 **`60.0%`**（`-25.8 pp`，在 Spatial 10 Hz 上 `50.0%` 低于 `Vanilla 20 Hz` 的 `63.3%`）；而 SmolVLA 10 Hz 上 `PI-RTC`（`d=6.60, H-d=3.40`）反而以 `60.8%` 略高于 `Vanilla`（`58.3%`）。这说明 $\pi_{0.5}$ 上 10 步 VJP 的崩盘并不全由“20 Hz 反应悬崖”导致，本身 10 步全轨迹 VJP（`gw` 在 $\tau=0.9$ 回弹到 `5.0`，且同时约束 7 维含夹爪）对 $\pi_{0.5}$ 就存在剧烈破坏。

### 3. 延迟是模拟还是真实 wall-clock？
- **真实单卡 GPU 耗时测量 + 同步停等式离散模拟（非真异步多线程）**：
  - `eval_async_rtc.py:350-640`、`eval_async_rtc_pi05.py:359-491` 在单线程循环中用 `torch.cuda.synchronize() + time.perf_counter()` 测量单次推理真实耗时 `infer_ms`（含图像预处理、VLM KV prefill、10 步去噪/VJP、反归一化），这是**真实的 L40S FP32 GPU wall-clock 推理耗时**。
  - 但仿真器物理并不在 GPU 推理期间并发运行，而是测完 `infer_ms` 后用 `d_actual = max(1, ceil(infer_ms / ctrl_dt_ms))` 步进消费旧 chunk。
  - **隐藏失真**：“Simulated 10 Hz (`ctrl_dt_ms=100.0`)” 只把 `d_actual` 公式里的分母从 `50` 改成了 `100`（延迟步数减半），但 LIBERO `OffScreenRenderEnv` 每次 `env.step(action)` 依然以 **20 Hz (`0.05 s/step`)** 推进物理，导致“10 Hz”实际上只是 **“0.5× 人工减半延迟的 20 Hz 控制”**。

### 4. `official` 稿是否引用了旧草稿 `manuscript_icml2027`（RTX 5090 `results/*.json`）的数字？
- **是，且存在未披露的跨硬件混用**：
  1. **正文主节未标注混用**：`main.tex:379` 在介绍 L40S 实验的 Section 5.3 中声称 *"raising Spatial 20 Hz SR from 50.0% with legacy f=2 feathering to 83.3% with f=0"*。核查证实 L40S (`results_p71_audit/`) **根本没有运行过 `pi05 20hz svjp1 f=2`**；该 `50.0%` 来自旧草稿的 **RTX 5090** 文件 `results/pi05_sp_wc20hz_sparsevjp1_30.json`（`infer_ms=311.8 ms, d=7.00`，跨进了第 7 个 20 Hz 延迟桶，且同台机器 `Vanilla` 仅 `53.3%`），而 `83.3%` 来自 L40S (`294.9 ms, d=6.08`，L40S `Vanilla` 已是 `63.3%`)。把跨硬件+跨延迟桶的差距归功于 `f=2 -> f=0` 属于严重误导。
  2. **Appendix C 全部来自旧草稿 RTX 5090 数据**（`main.tex:502-511`，正文 L384-385 亦引用）：包括 $\pi_{0.5}$ TE 26.7%、SmolVLA TE 68.3%（从 `w6/w7` 50-ep 文件切片 `ep_idx in {0,1,2}`）、SmolVLA burst、自适应 horizon 消融和 3-seed（`86.7% ± 5.4%`）。其中 Appendix C.4 **隐瞒了同目录中配对的 `Vanilla` 3-seed 结果**（`83.3%, 93.3%, 80.0%`，均值 `85.6%`，seed 42 上 `Vanilla 93.3%` 反超 `SVJP-1 86.7%`）。

---

## 三、Top 3 致命攻击点（按严重度排序）

### 致命点 1（最严重）：论文公式/算法/实验协议与源码及 JSON 存在多处直接矛盾（6 处硬伤）
1. **`Ada-Blend` 核心公式与超参彻底图文不符**：
   - `main.tex:168-174`（Eq. 5）与 Table 4（`main.tex:443`）声称 `Ada-Blend` 计算两块重叠的 $L_2$ 范数散度 $D = \|A^{\mathrm{old}}_{s:s+m,0:6} - A^{\mathrm{new}}_{0:m,0:6}\|_2$，并用 $\gamma_j = \exp(-\max(0, D - 0.35)/\tau_c)\exp(-0.12j)$ 对新旧两块做加权混合（且全文未给出 $\tau_c$ 数值）。
   - 实际代码 `eval_async_rtc.py:374-400, 898-927` 与 `eval_async_rtc_pi05.py:378-401, 690-711` 中，`method=="ada_blend"` **完全没有用 `0.35`、`0.12` 或 $\tau_c$**（那是已废弃分支 `ada_rtc_v2` 的 `consensus_blend` 代码：`eval_async_rtc.py:838-848`）。真实运行的 `ada_blend` 实际上是 **3-chunk 短窗口 Temporal Ensembling**（`blend_max_chunks=3, te_k=0.08, blend_div_boost=1.5`），外加对最新到达 chunk 前 `blend_ramp_steps=3` 步施加余弦渐入斜坡 `0.5*(1 - cos(pi*(since_arr+1)/4))`，并将第 6 维夹爪强制覆写为最新 chunk。且散度 $D$ 实际测的是 $\tau=1$ 单步估计 $\hat{A}_0(A_1,1.0)$ 在 `[d_med, d_med+6)` 上的归一化动作 **RMSE**，而非完稿动作的 $L_2$ 范数。
2. **Table 3 / Fig. 3a 的 `Id-Jac` 消融虚假声称“零反向图”**：
   - `main.tex:378` 及 Fig. 3 标题（`main.tex:391`）声称 `Id-Jac` *"replacing the backward VJP with an Identity-Jacobian surrogate (Id-Jac, J_τ ≡ I, zero backward graph)"*。
   - 实际脚本 `run_p71_fair_pirtc_audit.py:110, 220` 运行的是 `method="sparse_vjp", vjp_steps=1, late_zo_gain=1.0`。核查 `eval_async_rtc_pi05.py:418-454` 与 JSON：`p71_pi05_10hz_svjp1_idjac_f0.json` 耗时 `296.7 ms`（与 `svjp1_f0` `297.5 ms` 相同，显著慢于 `Vanilla 283.2 ms`），`p71_smol_10hz_svjp1_idjac_f0.json` 耗时 `284.4 ms`、显存 `1287 MB`（与 `svjp1_f0` `1287 MB` 相同，高于 `Vanilla 1225 MB`）。它**依然运行了第 0 步完整反向 VJP**，只是在步骤 1–9 额外叠加了零阶恒等 Jacobian 项，根本不是“无反向图替代品”。
3. **LIBERO-Spatial 违背声明的官方步数上限（`280` vs `220`）**：
   - `main.tex:212` 明确写 *"Official step caps are 220 (Spatial)..."*。
   - 但 `run_p71_fair_pirtc_audit.py:92, 204` 与所有 `results_p71_audit/*.json` 的 `args.max_steps` 均为 **`280`**。按论文声明的 220 步上限重算 JSON，$\pi_{0.5}$ Spatial 20 Hz `SVJP-1` 有 3 条成功轨迹在 >220 步才完成（`steps = 224, 228, 223`），成功率将从 **83.3% (25/30) 降至 73.3% (22/30)**；`Vanilla` 从 `63.3%` 降至 `60.0%`；`PI-RTC` 20 Hz 从 `10.0%` 降至 `3.3%`，10 Hz 从 `50.0%` 降至 `40.0%`。
4. **SmolVLA 的 `s_max`、`OnlineDelayTracker` 分位数、`Eq. (4)` 羽化公式均不符**：
   - `main.tex:182` 与 Table 4（`main.tex:441`）称 SmolVLA 用 `(s_min, s_max) = (6, 14)`，但 `run_p71_fair_pirtc_audit.py:94`、`run_p75_3suites_fair_pirtc.py:72` 及全部 L40S SmolVLA JSON 实际均为 **`(6, 10)`**。
   - `main.tex:118` 称追踪器用 `ceil(p75)`，实际 `eval_async_rtc.py:190` / `eval_async_rtc_pi05.py:218` 用 **`ceil(p90)`**。
   - `main.tex:163`（Eq. 4）写线性羽化 `(j+1)/(F+1)` 且从 `new[j]` 开始，实际代码 `eval_async_rtc.py:855` / `eval_async_rtc_pi05.py:653` 用 **余弦权重** `0.5*(1 - cos(pi*(j+1)/(F+1)))` 且从 `new[d_act + j]` 开始。

### 致命点 2：被忽视的 2026 密集撞车文献与理论命题的空洞/瑕疵
1. **严重遗漏直接竞争文献（均未引用且未对比）**：
   - **零 VJP / 无 Jacobian 异步控制**：`arXiv:2610.14997` (*FreeBar: Barrier-Constrained Guidance For Real-time Asynchronous VLA Execution*, CoRL) 直接用控制障碍函数（CBF）闭式修正代替 PI-RTC 的 VJP 以消除推理延迟惩罚；`arXiv:2512.01031` (*VLASH: Real-Time VLAs via Future-State-Aware Asynchronous Inference*) 同样无训练、零 VJP 解决异步状态滞后；`arXiv:2612.10747` (*How Smooth Can Real-Time Action Chunking Be?*) 专门解剖 PI-RTC 含 Jacobian 项在成功率–平滑度 Pareto 前沿上的固有劣势。
   - **基于 Wall-Clock 延迟与自适应执行期**：`arXiv:2603.19199` (*FASTER: Rethinking Real-Time Flow VLAs*) 直接分析了 $\pi_{0.5}$ 在真实 GPU 耗时下反应延迟由 TTFA + horizon 决定；`arXiv:2604.04161` (*Adaptive Action Chunking at Inference-time*, CVPR 2026) 与 `arXiv:2609.00908` (*Knowing When to Stop*, $\pi_{0.5}$ + LIBERO) 均已提出基于分歧/不确定性的免训练自适应 chunk 长度收缩。
   - **稀疏步 $\Pi$GDM 加速**：`arXiv:2405.17673` (*Fast Samplers for Inverse Problems in Iterative Refinement Models*, NeurIPS 2024) 已探讨少步数下 $\Pi$GDM 引导加速。
2. **理论命题注水与局部谬误**：
   - Proposition 3.1（`main.tex:126-137`）只是对线性定义 $\hat{A}_0 = A_\tau - \tau v_\theta$ 求导后套 Lipschitz 上界 $\tau L_v$ 的一步代数恒等式；且其第 (2) 条声称 $\tau \|\partial_{A_\tau} v_\theta\|_{\mathrm{op}}$ 在 $\tau=1$ 取最大（*attains its largest scale*）**在数学上不成立**——只有常数上界 $\tau L_v$ 在 $\tau=1$ 最大，真实流匹配速度场在分岔中段 $\tau\in(0,1)$ 的 Jacobian 算子范数往往远大于纯高斯端 $\tau=1$。
   - Proposition 3.2（`main.tex:142-145`）将 $H = d + 1$ 代入 $(H-d)/H$ 得到 $1/(d+1)$，属于小学分数代数。

### 致命点 3：SmolVLA 支线增益薄弱、统计效力单一（单 seed=7）且存在过度声称
1. **SmolVLA 上 `Ada-Blend` 几乎没有显著成功率优势**：
   - 在 True 20 Hz 上，`Ada-Blend` vs `Vanilla Async` 为 **`67.5%` (81/120) vs `66.7%` (80/120)**，仅 **+0.8 pp**（12W/11L，McNemar **`p = 1.000`**），Object（86.7% vs 90.0%）和 Long-10（43.3% vs 46.7%）反而输给 Vanilla。
   - 在 Simulated 10 Hz 上，`Ada-Blend` vs `Vanilla` 为 `+10.0 pp`（原始 $p=0.0357$），但 **Holm-Bonferroni 校正后不显著（`p = 0.143`）**；vs `PI-RTC` 为 `+7.5 pp`（$p=0.122$，Holm `p=0.366`）。
   - 同时，10 Hz 下 $\pi_{0.5}$ 上 `SVJP-1` vs `Vanilla` 为 `+4.2 pp`（`90.0%` vs `85.8%`, $p=0.405$, Holm `p=0.810`, 95% CI `[-3.3, +12.5]`）同样不显著。因此标题与结论中“*consistent win across task success*”及 Section 5.2 “*Dominating Both Baselines at 20 Hz and 10 Hz*” 明显过度声称。
2. **全量主实验仅单一随机种子 (`seed=7`) 且每任务仅 3 trials**：2,010 次 rollout 全部固定 `seed=7`（每任务 3 条，单 suite 仅 30 条）。在唯一有 3-seed 检查的 Appendix C.4（RTX 5090）中，seed 42 上 `Vanilla`（93.3%）反超 `SVJP-1`（86.7%），seed 123 上两者打平（80.0% vs 80.0%）。
3. **跨硬件混用隐瞒**：正文 `main.tex:379` 混入 RTX 5090 数据（详见专项 4）。

---

## 四、其余次要问题清单

1. **物理 EEF Jerk 并非一致性最优**：$\pi_{0.5}$ 20 Hz 下，`Sparse-VJP-1 (f=0)` 的物理 EEFJ 为 `0.583 mm`，**差于** `Vanilla Async` (`0.575 mm`) 和 `Fair PI-RTC` (`0.515 mm`)（`main.tex:234-236`）。
2. **10 Hz 物理失真**：`ctrl_dt_ms=100.0` 未修改 LIBERO MuJoCo `control_freq=20.0 Hz`，只是人工将异步延迟步数减半（`main.tex:215`）。
3. **5-call probe 门限硬编码**：$\rho_1 \le 0.10 \land \Delta \hat{d}_1 = 0$（`main.tex:190`）仅在两个模型上事后划定，未给出跨 GPU / FP16 / BF16 下的泛化验证；且 $\pi_{0.5}$ 仅测了 FP32（16 GB VRAM, 282 ms），未测主流部署精度 BF16/compile（若延迟降至 <100 ms，10 步 VJP 的 20 Hz 悬崖是否依然存在未验证）。
4. **图表瑕疵与排版缺陷**：
   - **Figure 3b**（`figures/fig3_smoothness_ablation_and_pareto.pdf`）：`SmolVLA Vanilla (66.7%)` 文字与箭头直接穿过 `π0.5 Vanilla (57.5%)` 散点与箭头并跨过虚线前沿；且 `SmolVLA Vanilla` 灰色方块被 `Ada-Blend` 绿色五角星完全遮挡。
   - **Appendix 浮动顺序**：Table 5（App B）被推到第 11 页，导致第 10 页先出现 Appendix C 再出现 Table 5。
   - **模板年份**：使用 `\usepackage{icml2026}`（页脚/PDF 元数据为 ICML 2026），投稿 ICML 2027 需注意届时替换新 sty。

---

## 五、核心数字核对表（抽取关键数值逐一复算）

| 论文数字 | 位置 | JSON 来源键 | 复算值 | 一致? |
|---|---|---|---|---|
| $\pi_{0.5}$ 20Hz PI-RTC SR `15.8% (19/120)`, Lat `446.4`, $\hat{d}$ `9.48`, $H-\hat{d}$ `1.28`, EEFJ `0.515` | Table 1 (`main.tex:234`) | `p71_pi05_20hz_pirtc_online` + `p75_pi05_*_20hz_pirtc_online` (`success_count`, `mean_infer_ms`, `mean_real_delay`, `mean_horizon`, `eef_jerk_mm`) | `15.83% (19/120)`, `446.42`, `9.48`, `1.28`, `0.515` | 一致 |
| $\pi_{0.5}$ 20Hz SVJP-1 SR `76.7% (92/120)`, Lat `295.6`, $\hat{d}$ `6.16`, $H-\hat{d}$ `1.98`, EEFJ `0.583` | Table 1 (`main.tex:236`) | `p71_pi05_20hz_svjp1_f0` + `p75_pi05_*_20hz_svjp1_f0` | `76.67% (92/120)`, `295.63`, `6.16`, `1.98`, `0.583` | 一致 |
| SmolVLA 20Hz PI-RTC `45.8% (55/120)`, Vanilla `66.7% (80/120)`, Ada-Blend `67.5% (81/120)` | Table 1 (`main.tex:239-241`) | `p71_smol_20hz_*` + `p76_smol_*_20hz_*` | `45.83% (55/120)`, `66.67% (80/120)`, `67.50% (81/120)` | 一致 |
| Pooled 20Hz Ours `72.1% (173/240)` vs PI-RTC `30.8% (74/240)` vs Vanilla `62.1% (149/240)` | Table 1 (`main.tex:244-246`) | 上述 20Hz 16 个 JSON 合并 | `72.08%`, `30.83%`, `62.08%` | 一致 |
| Pooled 20Hz McNemar: Ours vs PI-RTC `108/9, p=1.08e-22`, Ours vs Vanilla `43/19, p=3.16e-3` | Table 2 (`main.tex:287-288`) | 逐 episode `(task_id, ep_idx)` 配对复算（精确双边二项检验） | `108/9, p=1.083e-22`; `43/19, p=3.156e-3` | 一致 |
| Pooled 10Hz Ours `79.2% (190/240)` vs PI-RTC `60.4% (145/240)` (`p=3.74e-8`) vs Vanilla `72.1% (173/240)` (`p=0.0241`) | Table 1 & 2 (`main.tex:263-265, 295-296`) | 10Hz 16 个 JSON 合并逐 episode 配对 | `79.17%`, `60.42%` (`57W/12L, p=3.742e-8`), `72.08%` (`34W/17L, p=0.02409`) | 一致 |
| SmolVLA 10Hz Ada-Blend vs Vanilla `+10.0 pp, 20/8, p=0.0357 (Holm 0.143)` | Table 2 (`main.tex:294`) | `p71_smol_10hz_*` + `p76_smol_*_10hz_*` | `+10.00 pp, 20/8, p=0.03570, Holm=0.1428` | 一致 |
| 5-call 散度探针 $\mathcal{M}$: $\pi_{0.5}$ `0.0443±0.0147`, SmolVLA `0.1005±0.0306` | Table 4 & `main.tex:382` | `p71_5call_probe_{pi05,smolvla}.json` (`M_mean, M_std`) | `0.04427±0.01473`, `0.10051±0.03059` | 一致 |
| Spatial 20Hz `SVJP-1 (f=0)` `83.3%` vs "legacy `f=2` `50.0%`" | `main.tex:379` | L40S `p71_pi05_20hz_svjp1_f0` vs **RTX 5090** `results/pi05_sp_wc20hz_sparsevjp1_30.json` | L40S `83.3% (d=6.08)` vs **5090** `50.0% (d=7.00)` | **混用跨 GPU** |
| Spatial `max_steps = 220` | `main.tex:212` | `results_p71_audit/p71_*.json` (`args.max_steps`, `episodes[*].steps`) | 实为 **`280`**；若截断 220，$\pi_{0.5}$ 20Hz SVJP-1 降为 **`73.3%`** | **不一致** |
| SmolVLA `(s_min, s_max) = (6, 14)` | `main.tex:182, 441` | `results_p71_audit/p71_smol_*.json` & `results_4suites_fair/p76_*.json` (`args`) | 实为 **`(6, 10)`** | **不一致** |
| `PI-RTC` tracker `ceil(p75)` | `main.tex:118` | `eval_async_rtc.py:190`, `eval_async_rtc_pi05.py:218` | 实为 **`ceil(p90)`** | **不一致** |
| `Ada-Blend` 参数 `0.35 / 0.12` | `main.tex:171, 443` | `eval_async_rtc.py:898-927`, `eval_async_rtc_pi05.py:690-711` | 实为 `te_k=0.08, blend_max_chunks=3, blend_div_boost=1.5, blend_ramp_steps=3` | **不一致** |
| `Id-Jac` "zero backward graph" | `main.tex:378, 391` | `p71_{pi05,smol}_10hz_svjp1_idjac_f0.json` & `run_p71_fair_pirtc_audit.py:110,220` | 实为 `vjp_steps=1, late_zo_gain=1.0`（含 1 步完整 VJP） | **不一致** |
| Appendix C.1 $\pi_{0.5}$ TE `26.7% (32/120)`, SmolVLA TE `68.3% (82/120)` | `main.tex:507` | `results/pi05_*_wc10hz_te_30.json` & `results/w{6..9}*_te_*.json` (`ep_idx in 0,1,2`) | `32/120 (26.67%)`, `82/120 (68.33%)`（RTX 5090） | 一致（旧机） |
| Appendix C.4 3-seed $\pi_{0.5}$ `86.7% ± 5.4%` | `main.tex:510` | `results/pi05_sp_wc10hz_{s42,s123,}_sparsevjp1_30.json` | `93.3, 86.7, 80.0` (ddof=0 std `5.44%`)；同组 Vanilla 为 `83.3, 93.3, 80.0` | 一致（缺报基线） |

---

## 六、排版结论

- **总页数**：11 页（正文严格占第 1–8 页，第 8 页左栏结束 Conclusion，右栏为 Impact Statement 及 References 开头；第 9 页为 References；第 10–11 页为 Appendix A–C）。**正文未超过 8 页上限**。
- **匿名与泄露检查**：未发现作者姓名、单位或 GitHub 自引链接；**但 Appendix B Table 5 标题（`main.tex:459`，PDF 第 11 页第 564 行）泄露了内部统计文件命名 `verified_vla02_stats.json`（含内部代号 `vla02`）**。
- **未定义引用/TODO**：无 `??`、无 `TODO/FIXME`。
- **图表问题**：Fig. 3b 文字标签与箭头交叉且遮挡 `SmolVLA Vanilla` 数据点；Table 5 浮动到 Appendix C 之后。

---

## 七、撞车文献列表（检索确认）

| arXiv 编号 | 标题 | 是否已引用 | 撞车程度 |
|---|---|---|---|
| `arXiv:2506.07339` | *Real-Time Execution of Action Chunking Flow Policies* (PI-RTC, Black et al., NeurIPS 2025) | 已引用 | 基线 |
| `arXiv:2512.05964` | *Training-Time Action Conditioning for Efficient Real-Time Chunking* (Black et al., 2025) | 已引用 | 同向替代方案 |
| `arXiv:2511.14148` | *AsyncVLA: Asynchronous Flow Matching for Vision-Language-Action Models* | 已引用 | 异步 VLA |
| `arXiv:2509.23224` | *Leave No Observation Behind: Real-time Correction for VLA Action Chunks* (A2C2) | 已引用 | 异步纠偏 |
| `arXiv:2610.14997` | *Barrier-Constrained Guidance For Real-time Asynchronous VLA Execution* (**FreeBar**, CoRL) | **未引用** | **高（同样以零 VJP 免训练消除 RTC 延迟税）** |
| `arXiv:2612.10747` | *How Smooth Can Real-Time Action Chunking Be? Success–Smoothness Trade-offs of Inference-Time Guidance* | **未引用** | **高（直接剖析 RTC Jacobian vs Jacobian-free 平滑–成功率前沿）** |
| `arXiv:2512.01031` | *VLASH: Real-Time VLAs via Future-State-Aware Asynchronous Inference* | **未引用** | **高（免训练零 VJP 异步 VLA 消除延迟漂移）** |
| `arXiv:2603.19199` | *FASTER: Rethinking Real-Time Flow VLAs* | **未引用** | **高（$\pi_{0.5}$ 真实 GPU 延迟下反应时间 = TTFA + horizon 分析）** |
| `arXiv:2604.04161` | *Adaptive Action Chunking at Inference-time for Vision-Language-Action Models* (AAC, CVPR 2026) | **未引用** | **中高（免训练基于分歧/不确定性自适应收缩执行 horizon）** |
| `arXiv:2609.00908` | *Knowing When to Stop: Adaptive Action Chunking via Internal Cross-Attention Dynamics in VLAs* | **未引用** | **中高（$\pi_{0.5}$ + LIBERO 免训练自适应 chunk 长度）** |
| `arXiv:2405.17673` | *Fast Samplers for Inverse Problems in Iterative Refinement Models* (c-$\Pi$GDM, NeurIPS 2024) | **未引用** | **中（少步/稀疏 $\Pi$GDM 加速）** |

---

## 八、若有 1 台 L40S 48GB + 2–10 小时的最小救稿/决定性实验与修稿处方

1. **必须补跑的决定性实验（预计 L40S 上 4–6 小时）**：
   - 在 `run_p71_fair_pirtc_audit.py` / `run_p75_3suites_fair_pirtc.py` 同协议下补齐 4 组关键对照：
     1. 修复 Spatial `max_steps=220` 重跑 `p71`（并补全真零反向图 `Id-Jac`：`vjp_steps=0` + 零阶引导 `late_zo_gain=1.0`）；
     2. 在 L40S 上补跑 `PI-RTC` 启用与 `SVJP-1` 完全对齐的 `d_med` 追踪器 + `[d, C-s)` 原论文软掩码 + 调优 `exec_horizon > d`（如 20 Hz 下 `H = d + 4`），澄清 10 Hz $\pi_{0.5}$ 下 `PI-RTC` 掉点究竟来自软掩码 bug 还是 10 步 VJP 过约束；
     3. 在 L40S 上补跑 `TE`（Temporal Ensembling）在 SmolVLA 4 suites (10Hz/20Hz) 的结果，并与真按 Eq. (5) 还是按 3-chunk 写的 `Ada-Blend` 对齐；
     4. 至少对主表 $\pi_{0.5}$ 20 Hz 与 SmolVLA 20 Hz 补跑 **3 个 seed（`7, 42, 123`）**。
2. **最小修稿处方（如暂不补跑 L40S，只做诚实化修稿也会严重削弱结论）**：
   - 彻底重写 Section 4.2（Eq. 5）与 Table 4 为实际执行的 3-chunk 散度加权 TE + 3 步余弦斜坡代码；将 `Id-Jac` 更名为 `SVJP-1 + Late-ZO`（或移除“zero backward graph”声明）；修正 Spatial 步数说明（写明 280 或按 220 截断重算）、SmolVLA `s_max=10`、`p90` tracker、cosine feathering 公式、`[d, eff_h)` 掩码及“Simulated 10 Hz 仍为 20 Hz 物理步”；删除 `main.tex:379` 混入的 RTX 5090 `50.0%`；补齐并讨论 `FreeBar`/`VLASH`/`FASTER`/`AAC` 与 `2612.10747`；移除 Table 5 中的 `verified_vla02_stats.json` 并重绘 Fig. 3b 消除重叠。

---

## 九、组合风险标记（供组合筛选参考）

- **重叠风险面**：本文占据 **Flow-matching VLA（$\pi_{0.5}$ 3.3B & SmolVLA 0.45B）+ LIBERO 4 suites（L40S FP32）+ 免训练测试时异步/VJP 引导与延迟分析**。若同批投递中存在另一篇同样使用 **$\pi_{0.5}$ / SmolVLA on LIBERO** 或 **测试时流匹配速度场引导/少步加速/延迟感知控制** 的论文，在 ICML 评审池中将面临高概率同审稿人重合与方法/设定撞车风险。

---

## 十、给审计管线的教训（可自动化规则）

1. **公式–超参–Runner 代码 AST 自动一致性审计**：不要只校对 `verified_stats.json` 与论文表格的数字一致，必须抽查论文方法章节/超参表中的每个关键常数与分支逻辑（如 `0.35`, `0.12`, `p75`, `s_max=14`, `max_steps=220`, `zero backward graph`）是否真正在最终 runner 的 `args` 与执行路径中被调用，防止“**论文写了废弃分支 `v2` 的公式、实验跑的却是旧分支 `v1` 的代码**”。
2. **JSON `args` 与物理/协议断言检查**：自动比对每份结果 JSON 中的 `args.{max_steps, s_min, s_max, seed, gpu_name, feather_steps}` 是否跨 suite/方法一致且与正文协议声明一致；自动检索 `gpu_name=None` 或不同硬件 JSON 是否混入正文同一消融对比句。
3. **截断步长敏感性检查**：若论文声称某 benchmark 官方 step cap 为 $T_{\mathrm{cap}}$，自动检查 `episodes[*].steps > T_cap` 且 `success == True` 的样本数。
4. **PDF 文本与图表像素审查**：自动化检查 `pdftotext` 输出中是否出现 `verified_*`、`p71`、`vla02` 等工程文件名/代号；用多模态视觉模型逐页查看导出 PDF 图表，拦截图例/标注箭头穿线或散点完全遮挡。
5. **最新并发 arXiv 强制检索门禁**：对“首个提出 / 唯一无反向传播替代方案”类主张，强制检索投稿截止前 12 个月内同主题 arXiv（2025.12–2026.12），避免遗漏已被接收或公开的强撞车工作（如 `FreeBar`、`VLASH`、`FASTER`、`AAC`）。
