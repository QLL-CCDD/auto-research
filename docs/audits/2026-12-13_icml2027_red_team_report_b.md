# ICML 2027 六篇候选论文独立红队法医审计报告（审计 B · 双盲交叉校准版）

> **审计元信息**
> - **审计基线**：`QLL-CCDD/auto-research` @ `2a261e5`（2026-12-13 16:23 CST，100% 纯只读复核，未采信任何仓库自评汇总文档）。
> - **审计方式**：6 篇候选由 6 路独立子审计员并行逐行核对 `main.tex` ↔ `run_*.py` ↔ `results/*.json`，以 120 DPI `pdftoppm` 逐页目检 `main.pdf`，并对 2024–2026 arXiv / ICML / NeurIPS / ICLR / CoRL / RSS 执行剥离具身外壳的联网查重；全部最致命指控经主审二次源码/联网核验。
> - **双盲交叉校准**：本报告（审计 B，`c-c847ad57`）已与另一路独立审计（审计 A，`c-103a68ae`，见同目录 `2026-12-13_icml2027_red_team_report.md` 与 `2026-12-13_icml2027_cross_analysis.md`）完成逐项交叉比对与二次核实。两路独立审计在 ~80% 的代码/数学/统计硬伤上高度一致，并在 2026 撞车文献上形成关键互补（合集证实 **4/4 篇 Main Track 均存在 2026 Q3–Q4 直接撞车论文**）。

---

## 一、双盲交叉校准总评排序表（终局裁决）

> **核心结论**：当前 6 篇候选稿中 **0 篇达到 ICML 2027 “主力稳中（≥7 分）”水平**。按原状 6 篇同投，预期录取数为 **0–1 篇**。仓库旧版 “5/5 L5 终审绿灯封版” 已被证伪失效。

| 校准排名 | ID | 审计 B 初评 | 交叉校准现状分 | 修补后上限 | 终局处置决策 | 最致命一句话审稿人判词（合并双审铁证） |
|---:|---|---:|---:|---:|---|---|
| **1** | **合体新 Position** (`BENCH-01` + `BENCH-04` 重构) | 原两篇均 3.0 | **2.5–3.0**（原稿） | **6.5 / 10** | **🔥 唯一保留 Position 主力（合并重写，原两版解封）** | 原 `BENCH-01` 绑死已禁用 `RoboDojo` + 塞入混淆 `stage3` 藏 `sim_vis_only` + FM2/FM5 噪声衰减自相矛盾 + MDE 错 51%；原 `BENCH-04` Prop.1(1) 数学证伪 + 14/44 轴樱桃采摘 + `PolaRiS`/`WorldGym`/`dWorldEval`/`World-in-World` 四重 Bug + 缺强制 `Impact Statement`。合并去雷重构为「代理评测器去衰减统计认证」是唯一未被单篇 2026 文献直接掀桌的冲刺项。 |
| **2** | **W2-07** (Main #3) | 4.0 | **3.0 / 10** *(因 `2609.34599` 下调)* | **6.0–6.5 / 10** | **⚡ 唯一保留 Main 主力（解封 L5 → `L3_REWORK`，先过 8.5h 止损门）** | 前半篇核心发现被 `arXiv:2609.34599`（2026-09，同 $\pi_{0.5}$、同 27.6% Timestep/adaRMS 低秩、同 shift steering）正面抢先且未引；LoRA 基线被 $\alpha/r=16$ + 共享 `lr=2e-4` 打残且 `run_p92b:L445` `.mean()` 导致 ~800× KL 衰减 Bug；`main.tex:L127` 虚称 16/16 `norm_stats` 一致（实 12/16）；Table 1 混杂 37.2× 参数量差与苹果比橘子 $r_{90}$；`ML45-OOD` 全部 5 题实已在 MT50 SFT 见过且 100% 失败撞 100 步超时。仅靠 `P92A` 正交核反转 + 真收敛多 seed 算法仍有翻盘窗口。 |
| **3** | **VLA-06** (Main #1) | 3.0 | **3.0 / 10** | **5.0–5.5 / 10** | **❌ 解除 L5，撤出 ICML 2027 主力（高危止损/降级）** | 被 `arXiv:2610.30735`（6 VLAs + 真机免训练 1 步 Euler）、`2606.05737`、`2609.21216`、`2604.05656`、`2605.00941` 五面合围且零引用；“3-seed”实为同 3/50 初始态伪重复（`l40s_kstep_tweedie_discovery.py:L241`）且确定性策略换 seed 会翻转；$\pi_{0.5}$ 全不显著；`main.tex:L492` 虚称 Table 7 报了 cluster CI 实则缺失且聚类检验崩盘，`K1_zero` 在 $\pi_{0.5}$ `LIBERO-10` 反而夺冠（92.2%）；Prop.1(c) $t=0.5$ 同处零质量空腔自相矛盾；`Adaptive-K` 从未上过 VLA 且 2D 玩具专家自身在 `R=0.90` 100% 撞障。 |
| **4** | **VLA-02** (Main #2) | 3.0 | **2.5 / 10** | **≤ 5.0 / 10** *(ICML 天花板低)* | **❌ 双审一致立刻杀稿撤出 ICML 2027** | 论文公式/消融/路由与实际代码至少 6 处脱节（Eq.5 抄死代码 `ada_rtc_v2`、`Id-Jac` 实跑 `vjp_steps=1` 谎称零反向图、5-call 探针从未实现、Spatial 步数 280 谎写 220、`s_max` 10 写 14、`p90` 写 `p75`）；核心量 $H-d$ 物理意义颠倒（实为 GPU 空闲步数）且被自家 Table 1 反证；eager FP32 硬造延迟悬崖 + 1 步截断软窗打压 PI-RTC + 隐匿反杀自己的 ACT TE + 跨 5090/L40S 混比；撞车 `FreeBar (2610.14997)` / `VLASH (2512.01031)` / `2612.10747`。 |
| **5** | **CA-01** (Main #4) | 2.0 | **1.5–2.0 / 10** *(Desk-Reject + 诚信红线)* | ICML Main 无解 | **❌ 双审一致永久杀稿止损** | 被 `arXiv:2610.37196`（2026-10，bitwise 分支 + CRN + 17 次重复续演 + 真 fail-gated selector）正面抢先且做得更全；课题源自 `ICLR 2027 Sub #51955 Reviewer 3bcr`（`run_0gpu_tts_protocol_audit.py:L49`、`theory_proofs.md:L3`）但在投稿版故意删除出处；宣称 `"Non-Cherry-Picked"` 的 16 任务面板实按 `(-mixed_sft, -flips)` 排序精选（翻转率富集 **6.4×**）；8 篇审计表 4/5 失实；$T=200$ 错写 $T=100$；零真实 verifier；PDF 印出 `Pending`、`verify_ca01_numbers.py` 泄露与畸形反引号。 |

---

## 二、逐篇红队法医解剖记录（1–6 完整存档）

### 1. [Main #1 · VLA-06] `ideas/idea06_flow_tts/manuscript_icml2027/`
- **版面、PDF 视觉与双盲核查**：总 12 页，正文 ~6.75 页（止于 Page 7 右栏 L361，合规）；`icml2026.sty` 元数据带 `2026`。`main.pdf` 无个人姓名泄露，但 `verify_all_numbers.py:L7-8` / `make_figures_icml.py:L15-16` 硬编码 `C:\Users\33539\Desktop\auto\auto-research\...` 与 `VLA-06`，`colab_overnight_smolvla_scaling.py:L29` 含 `autoresearch_idea06`。120 DPI 目检发现：Fig. 1(b) 与 App. Fig. 4(b) 多点标签重叠；Fig. 2(b) 截断 `r=1.50` 且 Table 5 静默删去 `r=1.25`；Fig. 3(a) 只画 4×4 却称 5×4（隐去 `R=0.90`）；Algorithm 1 `\COMMENT` 花括号直出 PDF。
- **真实亮点（≤2 条）**：
  1. 配对 CRN 计数相对诚实：主动扣除 Table 1 与 Table 3 重合的 480 条 `seed=7` 基线（报 6,320 净独立而非 6,800），并在 Table 2 承认 $\pi_{0.5}$ 单模型不显著。
  2. 64 个真实 LIBERO 状态白盒扫描直观测出了 $K=10$ 方差放大（3.9–4.2×）与 $r=0.75$ 极小值（也反向暴露 `K=1` 总 MSE 的 68%–81% 来自偏差而非方差）。
- **核心拒稿铁证**：
  1. **五面文献撞车零引用**：`arXiv:2610.30735`（Sujit et al., Oct 2026, 6 VLAs + 真机免训练 1 步 Euler）、`arXiv:2606.05737`（Chen et al., Jun 2026, LIBERO/Plus/Pro/CALVIN/SimplerEnv + 真机）、`arXiv:2609.21216`（Tang et al., Sep 2026, 冻结 $\pi_{0.5}$/SmolVLA）、`arXiv:2604.05656`（SnapFlow）、`arXiv:2605.00941`（Xing et al., May 2026, Flow 单步后验协方差闭式解）、`arXiv:2510.01184`（ICML 2026 零训练流模型温度缩放）。
  2. **初始态伪重复 + Table 7 虚假声明与聚类崩盘**：`l40s_kstep_tweedie_discovery.py:L241` 写死 `inits[ep % len(inits)]`（`n_trials=3`），3-seed 反复跑同一 3/50（6%）个初始态，且确定性策略 `K1_zero` 跨 seed 翻转 21/120 局（环境随机性未锁）。$\pi_{0.5}$ 全 4 方法 vs `K10` 不显著（$p=0.248\text{–}0.572$）；唯一显著涨点全靠 66.67% 低基线 `SmolVLA-v1`（且隐藏的 3-seed 分套件显示 `K2_zero` 在 SmolVLA `LIBERO-10` 仅 43.3%，落后 `K1_mean8` 54.4% 达 −11.1 pp）。`main.tex:L492` 谎称 Table 7 报了 cluster-bootstrap 95% CI，实际表内无 CI 列；补算后 `K1_mean8`（Smol `[-1.94, +12.50]`, `perm_p=0.159`）与 `K1_rand`（`[-1.94, +12.22]`, `perm_p=0.137`）对 `K1_zero` 聚类全部不显著；且在 $\pi_{0.5}$ `LIBERO-10` 上 `K1_zero` 反以 **92.2% 排第一**。
  3. **理论自相矛盾 + 2D 玩具几何 Bug + 工程卫生瑕疵**：Prop.1(a) 称 $\mathbf{x}_1=\mathbf{0}$ 跌入零质量空腔，但 `K2_zero` 第一步走到的 $\mathbf{x}_{0.5}\approx\frac{1}{2}\boldsymbol{\mu}$ 在 $t=0.5$ 同样跌入半径 $0.5\sqrt{D}=20$ 的零质量空腔；Algorithm 1 反而拿 `K1_zero` 当锚点且从未上过任何 VLA。2D 玩具 `exp_multimodal_phase_boundary.py:L63-80` 存在专家直线航点撞障 Bug（`R=0.65` 专家仅 73.57% 合法、`R=0.90` **100% 撞障**），却美称为“Chord Limit”并从 Fig.3(a) 隐藏 `R=0.90`；误差宣称 “0.5%–2%” 隐瞒了同表 −6.3% 及未列出的 +13.9% / +224%。Table 3 `medoid_bon` 跨模型双标权重（$\pi_{0.5}$ 加权 L2 拿 98.33% 第一，SmolVLA 无权跌至 71.88%）；`bid_coh` 去掉了 BID 前向项；Table 1 隔离延迟倒挂（`K3 < K2`, `batch=8 < batch=1`）；Abstract `:L58` 错写 `p ≤ 3.4e-4`（`K1_rand` 实为 `4.45e-4`）；`l40s_3seed_k2zero_*.json` 缺生成脚本。

---

### 2. [Main #2 · VLA-02] `ideas/idea02_adartc/manuscript_icml2027_official/`
- **版面、PDF 视觉与双盲核查**：总 11 页，正文 ~7.50 页（合规）。**双盲泄露**：Page 11 Table 5 标题（`main.tex:L459`）直接印出 `verified_vla02_stats.json`，Table 4（`:L431`）印出未匿名脚本名。120 DPI 目检：Page 8 Fig. 3(b) 箭头直接横穿 `SmolVLA Vanilla` 文字；Table 3 被 `\resizebox` 压至 ~5pt；Table 5 越过 Appendix C 孤悬 Page 11。
- **真实亮点（≤2 条）**：
  1. 67 份 L40S JSON（2,010 轨迹）的 SR / 延迟 / McNemar 数值与主表对齐，且全零饥饿并测了真实 MuJoCo EEF jerk。
  2. 实测排除了显存瓶颈（0/1/10-VJP 峰值显存几乎无差）。
- **核心拒稿铁证**：
  1. **论文描述 vs 实际代码至少 6 处彻底脱节**：
     - Eq. (5) `Ada-Blend`（`main.tex:L169-174` 的 `0.35`/`0.12`）抄自废弃分支 `ada_rtc_v2`（`eval_async_rtc.py:L838-848`），实际运行的 `ada_blend`（`:L898-927`）是 3-chunk ACT Temporal Ensembling + 3 步 cosine ramp + 步 0 RMSE 散度；
     - `Id-Jac`（`main.tex:L378,391`）谎称 *"zero backward graph"*，实跑 `p71_*_svjp1_idjac_f0.json` 为 **`"vjp_steps": 1, "late_zo_gain": 1.0`**（照常跑完整步 0 autograd VJP，实测 +13.5 ms / +54 MB）；
     - Algorithm 1 的 5-call 延迟探针从未实现（`run_p71_fair_pirtc_audit.py:L33-82` 只测多模态散度 $\mathcal{M}$，`verify_vla02_numbers.py:L166` 事后硬编码路由）；
     - LIBERO-Spatial 步数上限宣称 `220`（`main.tex:L212`），实跑全为 **`280`**（按 220 截断 Ours 从 83.3% 骤降 −10.0 pp）；
     - SmolVLA `s_max` 宣称 `14`（`:L182,441`），实跑全为 **`10`**；延迟追踪宣称 `p75`（`:L118`），实跑为 **`p90`**（且对 PI-RTC 用保守 `p90`、对 Ours 用 `d_med`）；Eq. (4) 写线性羽化，代码实为 cosine；`main.tex:L379` 悄悄拿 RTX 5090 `50.0%` (`d=7`) 跨卡对比 L40S `83.3%` (`d=6`)。
  2. **核心物理量 $H-d$ 与 Prop. 3.2 定义颠倒 + Prop. 3.1 数学漏项**：`eval_async_rtc_pi05.py:L597-674` 中每个 chunk 实际执行约 $H$ 步，$H-d$ 实质是 **GPU 到达后干等的空闲步数**；自家 Table 1 全部 4 组中 Flow-Stitch 的 $H-\hat{d}$ 均小于 Vanilla 却反超，直接反证 Prop. 3.2。Prop. 3.1 漏掉了 $\Pi$GDM 权重 $\beta(\tau)\sim 1/\tau$ 与 $\tau$ 相乘为 $O(1)$ 的奇性。
  3. **稻草人基线 + 隐匿反杀自己的 TE + 新颖性过时**：`eval_async_rtc_pi05.py:L7,331` 锁死未编译 eager FP32 硬造 246–581 ms 悬崖；`eff_h = max(d+1, 10)`（`:L458-460`）在 20 Hz 下把 PI-RTC 软过渡窗截成 **1 步**；Vanilla 锁死 `H=10` 而 Ours `H≈8.1` 未控混杂；5090 JSON 中原版 **ACT TE 在 SmolVLA 20 Hz Spatial 63.3% 碾压 `Ada-Blend` 46.7% (+16.6 pp)** 却被主表剔除；漏引 `FreeBar (arXiv:2610.14997)`、`VLASH (2512.01031)`、`2612.10747`、`Legato (2602.12978)`、`AutoHorizon (2602.21445)`、`AAC (2604.04161)`、`VLALagBench (2611.03103)`、`Spin (2603.07860)`。

---

### 3. [Main #3 · W2-07] `experiments/w207_rl_anatomy/manuscript_icml2027/`
- **版面、PDF 视觉与双盲核查**：总 10 页，正文 ~7.80 页（合规）；双盲通过（零内部代号泄露）。瑕疵：Abstract ~400 词过长；Table 2 错将 $\pi_0$ (314.7M) 与 $\pi_{0.5}$ (430.1M) 共标 `427M`；Fig. 2(b) `Scale 11%` 轻碰柱边；References 仅 19 篇。
- **真实亮点（≤2 条）**：
  1. `P92A` 的 **「径向能量海市蜃楼 vs 正交核因果反转」** 极具原创反直觉力：占 92%–97% 能量的 $\mathrm{span}(T_{\text{sft}})$ 让闭环崩至 **17.0%**（$p=3.2\times 10^{-15}$），而仅占 2.7%–8.0% 能量的正交残差 $\Delta T_\perp$ 单独就能拉至 **55%–56%**，合体超加性跃升至 **70%–73%**。
  2. 全部 5,200 局解剖与 4,080 局单卡 RL 为真实 MuJoCo FP32 闭环 rollout（50-task sign test $p=7.3\times 10^{-4}$）。
- **核心拒稿铁证**：
  1. **前半篇核心发现被 `arXiv:2609.34599` 正面抢先且漏引核心文献**：`arXiv:2609.34599`（*The Low-Rank Structure of VLA Reinforcement Learning*, 2026-09, ICLR'27 在审）同样在 $\pi_{0.5}$ 上发现低秩 RL 更新集中在 27.6% Timestep/adaRMS 模块、归因于离散去噪步、证明仅留 Timestep 模块即恢复近全量 RL 且 shift 向量主导。同时漏引母论文 **$\pi_{\text{RL}}$ (`2510.25889`)**、**DSRL (`2506.15799`)**、**DiffFit (`2304.06648`)**、ReinFlow (`2505.22094`)、DPPO (`2409.00588`)、FPO (`2507.21053`)、SimpleVLA-RL (`2509.09674`)、SteeringDiffusion (`2605.01653`)、T-LoRA (`2507.05964`)、RL's Razor (`2509.04259`)。
  2. **稻草人 LoRA + ~800× KL 衰减 Bug + 单种子**：`run_p92b_single_gpu_ttable_rl.py:L209,224-226,681` 给 `Attn+MLP LoRA` 设 `attn_rank=2, mlp_rank=1, lora_alpha=16.0`（$\alpha/r=8/16$），却与 `scale=1.0` 的 `T-Table` 锁死同一 `lr=2e-4` 零调参导致 15 iter 崩盘；`L445` 对 20 动作维用 `.mean(dim=(1,2))` 而非 `.sum()`，把 `approx_kl` 衰减 $20^2=400\times$（叠加 epoch-0 恒 0 再除 2，总计 **~800× 衰减**，并压死 `clip_frac=0.0`），彻底击穿 `main.tex:L213` 论据；仅跑 1 种子、缺 `adaRMS-LoRA` 与 `DSRL`，Very-Hard 仍落后全量 RL 50 pp（10% vs 60%）。
  3. **Table 1 事实错误、参数量幻觉与伪“Unseen OOD”**：`main.tex:L127` 谎称 16/16 `norm_stats.json` SHA 一致，实查 `universal_5bench_audit.json` **ManiSkill 4/4 为 `false`**；`robotwin_pi0 PPO` 有 **80.76%** 全模型能量在 `vlm_ln + vis`（并非 frozen-VLM）；Table 1 “71–88 pp 反转”主要是 37.2× 参数量差（$\pi_0$ 逐参数更新比本就是 `4.15×`），$r_{90}$ 拿 $\pi_{0.5}$ `adaRMS` 比 $\pi_0$ 6 个 `q/o_proj`（$\pi_0$ 自己的 `time_half` $r_{90}$ 本就是 `3–5`）；`H5` 捕获率仅 6%–16% 证伪 Thm 3.1(2)；`ML45-OOD` 全部 5 任务早已包含在 MT50 SFT 基座训练集中（绝非 `completely unseen`），且 100% 失败局撞在 `max_steps=100` 超时线（未排除提速混杂）；`run_p90` vs `run_p91` 混杂本体状态输入；`verify_w207_numbers.py:L255` 存在 `id90` 错跑 `n=100` Bug；LIBERO 试点 `p89` 负结果（−1.67 pp）未披露。

---

### 4. [Main #4 · CA-01] `experiments/ca01_bon_mirage/manuscript_icml2027/`
- **版面、PDF 视觉与双盲核查**：总 12 页，正文 ~7.85 页，但属**未完稿 + 严重双盲泄露**：Page 7 (`main.tex:L288`) 印出 `[Cross-benchmark completion note ... via verify_ca01_numbers.py]`；Table 2 印 `Pending`；Table 4 整列 `--`；Abstract (`:L54`) 留畸形 Markdown 反引号；Fig. 1(a)/3(b) 遮挡且错标不存在的 `Theorem 4`；Table 3 标题与单元格舍入自相矛盾（`+31.2` vs `+31.3`）。
- **真实亮点（≤2 条）**：
  1. 工程回放与 bit-exact 断言扎实（KV cache 与 MuJoCo 复位 `max_abs_diff == 0.0`），真跑了双 3B+ 架构 2,880 局。
  2. `Identical-Clone` 零多样性对照直觉清晰（43.8% → 81.3%, $p=4.9\times 10^{-4}$）。
- **核心拒稿铁证**：
  1. **正面撞车 + 抹掉审稿人思想出处（学术伦理红线）**：`arXiv:2610.37196`（Gao et al., Oct 2026）已实现 bitwise 分支 + CRN + 每候选 17 次重复续演测真 selectable headroom + 真 fail-gated selector；且 `run_0gpu_tts_protocol_audit.py:L49`、`theory_proofs.md:L3`、`experiments/ca01_bon_mirage/references.bib:L9` 明写课题源自 `ICLR 2027 Sub #51955 Reviewer 3bcr`，投稿版却删除出处并把该在审匿名稿当批判靶子。
  2. **所谓 `"Non-Cherry-Picked"` 面板实为 6.4× 翻转率富集挑题**：`run_0gpu_tts_protocol_audit.py:L224-239` 读入 `W2-07` 的 `p90_mw_rl_anatomy_full.json`，按 `(-mixed_sft, -flips)` 排序取每层前 4 名，导致选中 16 任务翻转率 **37.5%** vs 被排除 34 任务仅 **5.9%（6.4× 偏差！）**；样本外 $\pi_0$ 上 $t^*=0$ 单测均 $p=0.0625$ 不显著。Table 1 8 篇审计中 3 篇凑分母，RoboMonkey（离线 Action MSE Oracle）/ DSRL / GPC / AFFECT 4 篇被严重误标。
  3. **零真实 Verifier + 伪相变 + 伪补救 + 配置写错**：全篇围绕 verifier 效率重标定却未测任何 1 个真实 verifier；`t*=20` 相变纯属 5 有效态下 `1W/1L` 噪声抵消（$-50\%/+50\%=0\%, p=1.0$）；`Det-1` 补救仅 $p=0.453$ 且全 50 任务 JSON 显示 $z=0$ 让 $\pi_0$ 掉点 −4.0 pp；`main.tex:L211-212` 将实跑 `max_steps=200` 错写 `T=100`，`:L411` VRAM 错写 `14.8 GiB`（实 `15.26 GiB`）；四大定理全是 1 行恒等式 + PEGASUS (2000) + Double Q-learning (2010)，漏引 `2411.17501`、`2510.04265`、`2510.05197`、`2610.09239`。

---

### 5. [Position #1 · BENCH-01] `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/`
- **版面、PDF 视觉与双盲核查**：总 10 页，正文 ~7.15 页；6 个复现脚本硬编码 `C:\Users\33539\Desktop\auto\auto-research\...` 且含 `SAC/P48/P69/P72`，仓库缺 `data/` 导致“3 秒复现”立刻崩溃；Appendix B.2 (`main.tex:L369`) 拼贴了 `bench02_vpa_pdar` 的 JSON；Fig. 3(b) 缺红柱图例；References 仅 15 篇。
- **真实亮点（≤2 条）**：
  1. 对 `VISER` (`2605.06311`) 单策略跨任务伪相关（`r=0.9988` 仅来自 `{0.2, 0.5}` 两值、0 对跨策略实机）的拆包一针见血。
  2. 五类失效分类树结构清晰，直击 1–2 pp 噪声刷榜痛点。
- **核心拒稿铁证**：
  1. **塞入已知混淆 `stage3` 并隐藏狂胜的 `sim_vis_only_0p` + 绑死已禁用 `RoboDojo`**：`run_stage4_confounder_free_micropert.py:L7` 自己明写 `resolving P69 confounder`，却仍将带 `obs_noise=0.008` 混淆的 `stage3` 放入 Table 4，并整列删除同 JSON 里狂胜的 `sim_vis_only_0p`（`Square Top-10 tau=+0.820, MMRV 22.81→4.38`）；`Square Top-10 p=0.912` 在 JSON 中不存在（重算 `0.9050`）；RoboDojo 2D Ridge 专挑 `alpha=5.0`（`alpha=1.0` 时 `MMRV=4.09` 反超 `Sim-Avg`）；全文 25 次引用仓库自己 `2026-12-13` 刚禁用的 `RoboDojo`。
  2. **FM2 vs FM5 衰减偏差自相矛盾 + 教科书公式错误**：Sec 2.5 自己证明 RoboDojo `Comp-7` 和 SimplerEnv `CokeCan` 实机相邻名次全在噪声内，却在 Sec 2.2 把真值噪声造成的期望 $\tau$ 衰减当成仿真器失效铁证；全篇 $\tau/r$ 零 CI（`Comp-7` 95% CI 约 `[-1.00, +0.41]`）；MDE 漏功效项 $z_{0.80}$ 算错 **51%**（`1.645·SE` 仅 50% 功效）；`bench_selection_audit.py:L37` 错写 Roy–Vetterli `eRank` 为 `S**2/sum(S**2)`（2.864 vs 真值 4.205）且仅实现 3/5 门禁。
  3. **分母凑数 + 事实误读 + 严重漏引**：`/8` 分母塞入 3 篇审计/元分析论文（`BenchmarkAudit 2606.04233`、`Sim-Real Recipe`、`Meta-Analysis Elo`）；把 `LIBERO-Pro2.0` 运行时恢复策略 `Hold/Retry/Reset` 错读成静态扰动；隐去 `RoboInF global_tau=+0.929` 与 `SimplerEnv VM` 3/5 满分任务；RoboDojo 在 `Score/SR` 间偷换口径；漏引 `2605.17273`（ICML'26 Position）、`2604.03244`（OpenEval）、`2510.04354`（SureSim PPI）、`2603.13616`、`2506.18123`（RoboArena）、`2607.16259`、`2409.09491`、`2407.13696`、`rliable (2108.13264)`。

---

### 6. [Position #2 · BENCH-04] `experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/`
- **版面、PDF 视觉与双盲核查（Desk-Reject 风险）**：正文 8.00 页，但**完全缺失 ICML 强制 `Impact Statement`**（`main.tex:L284-294`）；Appendix A (`:L299`, Page 10) 泄露 `run_gateB_16paper_audit.py`；`.gitignore` 忽略 `data/` 无法一键复现。120 DPI 目检：Fig. 4(a) 误差棒突破 `1.005 > 1.0` 且红字压线；`FailureAware*` 星号全文未定义；Table 4 压至 ~5.5pt；正文直印其他论文原始 `\label`；BibTeX 缺花括号全篇小写错乱。
- **真实亮点（≤2 条）**：
  1. 16 篇 2025–2026 arXiv 论文均真实存在，`WorldArena 2.0`（$n=10$ 不可分 + `SFT/Sim-RL` 锚点复制虚增 $r$ `+0.148`）与 `WorldEval` 自举微调泄露的二次挖掘确有价值。
  2. “动作置乱反事实比值 + 世界模型角色正交 + 复合评委试次预算”切口比纯物理仿真器批评更有差异化。
- **核心拒稿铁证**：
  1. **Proposition 1(1) 数学证伪 + 经典理论漏引**：`main.tex:L156,161` 声称 $\Delta_F\to\infty$ 时 $r_{\text{pool}}\to 1$，但 $\mathrm{Var}(J)$ 不含 $\Delta_F$，精确极限严格小于 1（作者算例中 $\Delta_F=10^9$ 上限仅 `0.9433`，宽分布仅 `0.5852`）；Prop.2 漏引 Bross (1954)、Rogan–Gladen (1978) 与 **Dorner et al. (ICLR'25, `2410.13341`)**，还把 `RoboTrustBench` 有序视频 $\tau$ 跨量纲错套二元 Youden $J$。
  2. **14/44 轴极端挑数 + 四重代码 Bug 制造“0/16 认证”**：头条 “14 独立轴中位数 $\tau=+0.024$” 中 10/14 轴来自 5 篇重复切片，且隐去同 JSON 已算出的 30 条高分轴（`RankRight` `+0.962/+0.800`、`WorldEval TaskC` `+0.913/+1.000`、`RoboTrust GPT-5.4` 最高 `+0.905`、`World-in-World AR-Nav` `+0.828`、`WorldGym per-task` `+0.741`、`Ctrl-World` `+0.731`），全 44 轴中位数为 **`+0.360`**（15×）！“0/16”由代码 Bug 制造：`run_evalcard_and_theory.py:L49` 把 `WorldGym` 单格误差 `50.0pp` 误填为 `top1_regret_pp`；`auditor.py:L123` 违背表 3 把 `pools_orthogonal_roles=False` 的 `World-in-World` 判 FAIL；`run_evalcard_and_theory.py:L60,66` 把 `Ctrl-World` 的 `MMRV=0.22` 双重计罚到 `PolaRiS` 头上；漏读 **`dWorldEval (2604.22152)`** 已发表的 $r=0.910\text{–}0.927$ 策略评估却标 `UNREPORTED`；用被批评的旧基线判 `WorldPhy`/`VideoPhy-2` 失败。
  3. **立场过时 + 无视觉混淆 MuJoCo 玩具**：标题在 VAML (2017)、Objective Mismatch (`2002.04523`)、`WorldSimBench (2410.18072)`、`PhyGenBench (2410.05363)`、`World-in-World`、`2609.16697` 之后已成共识，且漏引 `Veo (2512.10675)`、`Tseng et al. (2511.11520)`、`Genie Envisioner (2508.05635)`、`WoVR (2602.13977)`。唯一新实验是零像素 8D 状态 10k-MLP，`FailureAware*` 偷偷改大 2.25× 参数量仍未复现 L1 反而显著打崩 L5（$t=-5.125, p<0.05$），Prop.2 “实证”是合成抛硬币循环验证。

---

## 三、跨篇组合互拆矩阵与 L1 储备黑马结论

1. **四组致命互拆**：`VLA-06 × CA-01`（对 `z=0` 和 `L2-Medoid` 结论完全相反）、`VLA-06 × VLA-02`（1–2 NFE 提速直接抽干 10-NFE 延迟悬崖前提）、`BENCH-01 × BENCH-04`（模板克隆 + 两个互相打架的 MDE 公式）、`W2-07 × CA-01`（跨篇共享 `p90` 面板与同源模版味）。
2. **`L1` 储备池排查**：12 项储备中绝大多数已证伪或撞车；**唯一值得做 1.5h Gate-A1 快筛的遗珠是 `REF-10`（RSS'26 `A2A Flow Matching 2602.07322` 在滑脱/接触回撤时的惯性锁死与先验重置）**，`REF-04`（非对称不可逆悬崖 BC）可留作下一周期种子。但 5 周内最高 ROI 是**先集中算力完成 `W2-07` 止损验证与 `BENCH-01/04` 合体重构**。
