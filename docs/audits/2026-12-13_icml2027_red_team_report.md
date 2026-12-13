# ICML 2027 六篇候选红队审计报告（Reviewer #2 视角）

> **更新（交叉分析后）**：与另一份独立审计交叉核对后，第一、四节的排序和投稿组合已被 [`2026-12-13_icml2027_cross_analysis.md`](2026-12-13_icml2027_cross_analysis.md) 修正（VLA-06 因 `arXiv:2610.30735` 降级；W2-07 有条件升为 Main 主力；两篇 Position 合并）。另更正一处：BENCH-04 的 `data/` 同样被 `.gitignore` 忽略，从仓库本身也无法复现。


- 审计对象：`QLL-CCDD/auto-research` @ `2a261e5`（2026-12-13 16:23 CST），只读克隆，没有改动或运行任何实验脚本。
- 方法：6 篇各派一名独立审计员（不准看仓库里的自评文档），逐项核对 `main.tex` ↔ `run_*.py` ↔ `results/*.json`，用 scipy 重算 p 值和 CI，PDF 用 `pdfinfo`/`pdftotext` 查，查重用 2024–2026 arXiv 联网检索。**每篇最致命的那条指控都由主审本人复核过源码/JSON**（标 ✅）。
- 凡标 “arXiv:xxxx” 的撞车文献都来自联网检索；其中 `2609.34599`、`2610.37196` 两篇由主审本人二次检索确认存在、内容属实，其余由各审计员检索，引用前请再点开核对一遍。

---

## 一、六篇残酷总评排序

| 排名 | ID | 预测分 (1-10) | 分级 | 最致命一句话判词 |
|---|---|---|---|---|
| 1 | VLA-06 (One step > ten) | 4 | 边缘可冲（必须大修） | 显著增益全部来自 0.45B 的 SmolVLA，π0.5 上没有一项 p<0.05；所谓 “3-seed” 每任务只跑了前 3/50 个初始状态，确定性策略换 seed 结果还会翻；标题里的 Adaptive-K 只在 2D 玩具上验证过。 |
| 2 | BENCH-04 (WM evaluator, Position) | 4 | 边缘可冲（需重算核心统计） | “14 轴中位 τ=+0.024 / 0/16 认证”靠挑最差子轴、同篇双计，还把诊断论文算成不及格对象；Prop. 1(1) 的极限 →1 在数学上不成立；PolaRiS 被安上了 Ctrl-World 的 MMRV。 |
| 3 | W2-07 (RL anatomy) | 3.5 | 高危（定位必须重写） | 核心发现被 `arXiv:2609.34599`《The Low-Rank Structure of VLA RL》（2026-09，同一个 π0.5、同样结论是 timestep/adaRMS 低秩、shift 变化最大）抢先，而且没有引用；算法部分只有单 seed，LoRA 基线被 α/r=16 放大步长。 |
| 4 | VLA-02 (Flow-Stitch) | 3 | 高危（建议撤） | 论文写的 Ada-Blend 公式、Id-Jac “零反向图”、Spatial 步数上限 220、SmolVLA s_max=14、p75 追踪器，和实际跑的代码/JSON **至少 6 处对不上**；论文描述的方法根本没被跑过。 |
| 5 | CA-01 (BoN Mirage) | 2.5 | 高危（建议撤或并入） | 被 `arXiv:2610.37196`（2026-10，闭环 BoN + CRN + 重复续演测 selectable headroom）正面抢先；课题源自 ICLR 审稿人 3bcr 的意见，投稿版却抹掉了这一出处；正文还留着 LIBERO 占位符；16 任务 “非挑选” 面板其实是按噪声翻转数排序挑出来的。 |
| 6 | BENCH-01 (rank inversion, Position) | 2.5 | 高危（建议砍或并入 BENCH-04） | 呼吁大家报统计显著性，自己全篇 τ/r 不给 CI（N=4–8 时 CI 接近 [-1,1]）；MDE 少算了功效项；Table 4 隐去了 JSON 里表现最好的 `sim_vis_only` 组；核心证据依赖仓库自己 12-13 刚宣布 “质量不足、禁用” 的 RoboDojo。 |

> 没有一篇能算 “主力稳中”。按现状 6 篇同投，我的期望录取数接近 0–1 篇。

---

## 二、逐篇红队解剖

### 1. VLA-06 — `ideas/idea06_flow_tts/manuscript_icml2027`

**一句话机制（去外壳）**：线性 CFM 在 t=1 处的单步投影 `x1 − v(x1,1)` 就是 `E[x0|o]`，用 1–2 步确定性/均值初始化代替多步采样；再用 t=0.5 的对称探针差决定要不要回退到多步。

**真实亮点**
- 配对 CRN 做得干净：FP32、同初始状态、同噪声库；Table 1/3 共享的 480 条 seed=7 基线也主动披露了，没有重复计数。
- 在两个架构上白盒复现了 “r=0 原点 OOD + r≈0.75 处误差最低的 U 型曲线”（`l40s_whitebox_tweedie_{pi05,smolvla}.json → theorem2_radius_sweep`）。

**Top 3 致命攻击点**
1. ✅ **样本独立性是假的，统计效力被高估**
   - `l40s_kstep_tweedie_discovery.py:L241` 写的是 `env.set_init_state(inits[ep % len(inits)])`，配合 `n_trials=3`（`L283`），`l40s_3seed_zero_vs_ten.py:L41/L61` 直接复用。结果是 “3 个 seed × 3 trials” 每个任务只覆盖前 3 个初始状态（官方有 50 个，只占 6%）。
   - 确定性策略 `K1_zero`（x1≡0）在 libero_10 上，seed 42 对 seed 7 有 7/30 局成败翻转，seed 123 有 4/30（主审复算 `l40s_kstep_discovery_smolvla.json` 对比 `l40s_3seed_zero_vs_ten_smolvla.json`）。说明 “seed 方差” 里混进了没锁住的环境/渲染随机性。
   - `main.tex:L492` 按 “80 簇 × 9 局” 做 cluster bootstrap，实际上每簇里只有 3 个不同的状态。
2. **核心增益只在弱模型上成立**
   - π0.5（n=360）上：`K2_zero` 对 `K10_rand` 是 17W/10L，p=0.248；`K1_mean8` p=0.327。Table 7 的壳层 OOD 检验在 π0.5 上也全部不显著。
   - Table 3 的 π0.5 栏第一名是被批评的 `medoid_bon`（98.33%），`euler_1step` 只有 97.50%（p=0.29）。“排第一” 是靠把 π0.5 的 n=120 和 SmolVLA 的 n=160 不对等混池得出来的。
   - 摘要 `L58` 写 `p ≤ 3.4e-4`，但 `K1_rand` 实测 p=4.45e-4。
3. **方法卖点没在真实场景验证，还有未引用的撞车**
   - Adaptive-K（Algorithm 1，`main.tex:L205-214`）只在 `exp_multimodal_phase_boundary.py` 的 2D MLP 玩具上跑过：障碍半径被直接喂给网络（`L65-71`），探针方向恰好和分岔轴对齐（`L165`）。
   - 算法的单峰分支用的是 Prop. 1 自己判定为 OOD 的 `K1_zero`。
   - 未引用的撞车文献：`arXiv:2606.05737`（One-Step Action Generation for VLA）、`2604.05656`（SnapFlow，同在 π0.5+SmolVLA+LIBERO 上比 1 步和 10 步）、`2605.00941`（Flow Matching 散度 = 后验协方差的闭式恒等式，与 Thm 2(b) 重合）、`2603.12480`、`2603.01469`、`2503.18886`（CFG-Zero*）。

**其余**：Thm 1(a) 是一行条件期望恒等式；Prop 1(a) 的证明先假设了经验结论再求导；`bid_coh` 基线去掉了 BID 的前向对比项（`l40s_pi05_seal_suite.py:L168-174`）；NFE 口径双标（Adaptive-K 把 4 次探针算作 1 次，mean_bon 记为 80 passes）；与 `manuscript_neurips2027` 共用图（MD5 一致）和数据，绝不能两份都投。

**排版**：12 页，正文约 7 页，没超页；用的是 `icml2026.sty`；Algorithm 1 的 `\COMMENT` 带花括号直接印出来了。

**L40S 决定性实验（约 6–8 h）**：先修环境 seeding（确定性策略换 seed 必须逐局一致），再按 `n_trials=20`（或 50）遍历独立初始状态，在 libero_10 和 spatial 上跑 `K10_rand / K2_zero / K1_mean8 / K1_r075`，两个骨干都跑。成立标准：SmolVLA 仍有 ≥+5 pp 且 p<0.01，π0.5 上不劣（非劣效界 2 pp）。如果还有余量，把 Adaptive-K（锚点换成 K2_zero）放到 LIBERO 上实测误触发率。跑不出来就从标题里拿掉 “Phase Gates”。

---

### 2. VLA-02 — `ideas/idea02_adartc/manuscript_icml2027_official`

**一句话机制**：异步 flow 策略只在 τ=1 第一步做 VJP 前缀引导（或干脆不用 VJP，改用块间混合），再按单步散度自适应收缩执行步长 H_t。

**真实亮点**
- 测的是真实 GPU wall-clock，并且量化了全步 VJP 的延迟税：π0.5 从 282→446 ms，SmolVLA 从 246→581 ms。67 份 L40S JSON 全部 `total_starvation_steps=0`。
- 主表的 McNemar/Holm/cluster-bootstrap 数字能从 `results_p71_audit/` 和 `results_4suites_fair/` 精确复现。

**Top 3 致命攻击点**
1. ✅ **论文写的方法 ≠ 实际跑的方法**（主审已逐项复核）
   - Eq. 5 的 `Ada-Blend`（阈值 0.35、衰减 0.12、τ_c）在代码里属于废弃分支 `ada_rtc_v2`（`eval_async_rtc.py:L840/L844`）。真正跑的 `ada_blend` 是 3-chunk 短窗 temporal ensembling 加余弦渐入（`L898-927`，`te_k=0.08, blend_max_chunks=3`）。
   - 步数上限：`main.tex:L212` 写 Spatial 是 220，`results_p71_audit/*.json` 的 `args.max_steps` 是 **280**。按 220 截断后，π0.5 20 Hz 的 SVJP-1 从 83.3% 掉到 73.3%。
   - SmolVLA 的 `s_max`：`main.tex:L182` 写 14，JSON 里是 **10**。
   - 延迟追踪：`main.tex:L118` 写 `ceil(p75)`，代码 `eval_async_rtc.py:L190` 是 `quantile 0.90`。
   - `Id-Jac` 号称 “zero backward graph”（`L378/L391`），实际是 `vjp_steps=1`，延迟和显存都和 SVJP-1 一样。
   - Eq. 4 写线性羽化，代码是余弦羽化。
2. **基线不公平，并混用了跨硬件数据**
   - PI-RTC 用 p90 上界和固定 `H=max(10, d+1)`；而且 `eff_h = d+1` 让 Black et al. 的 `[d, C−s)` 软掩码在 20 Hz 下退化成只有 1 步（`eval_async_rtc.py:L478-480`）。
   - L40S 主实验没跑 TE（temporal ensembling）；旧的 5090 数据显示 TE 在 SmolVLA 多个设置上 ≥ Ada-Blend。
   - `main.tex:L379` 的 “legacy f=2 是 50.0%” 来自 RTX 5090 文件 `results/pi05_sp_wc20hz_sparsevjp1_30.json`（d=7，跨了延迟桶），拿去和 L40S 的 83.3% 比。
   - Appendix C.4 的 3-seed 只报了自己的方法，同组 Vanilla 在 seed 42 上是 93.3%，反超。
3. **增益薄弱 + 撞车**
   - SmolVLA 20 Hz 上 Ada-Blend 对 Vanilla 是 67.5% 对 66.7%（p=1.0）；10 Hz 上 Holm 校正后 p=0.143。全量主实验只有 seed=7、每任务 3 trials。
   - “Simulated 10 Hz” 的物理步仍是 20 Hz，只是把延迟步数减半。
   - 未引用：`arXiv:2610.14997`（FreeBar，零 VJP 异步）、`2512.01031`（VLASH）、`2612.10747`（RTC 平滑度–成功率前沿）、`2603.19199`（FASTER）、`2604.04161`、`2609.00908`（自适应 chunk）。
   - Prop 3.1(2) “τ=1 时达到最大尺度” 只对 Lipschitz 上界成立，对真实 Jacobian 不成立。

**排版**：11 页，正文 8 页没超；Table 5 标题里印出了 `verified_vla02_stats.json`（内部代号）；Fig. 3b 的标签遮挡了数据点。

**处方**：不建议投 ICML 主会。如果非要救：按论文声明的协议（220 步上限、同一追踪器、原版软掩码、PI-RTC 也给可调 H）重跑 p71/p75，补 TE 基线和 3 seeds（约 5–6 h）。但即使全部做完，诚实版的方法就是 “1 步 VJP + 3-chunk TE”，新颖性很难撑过 FreeBar/VLASH。

---

### 3. W2-07 — `experiments/w207_rl_anatomy/manuscript_icml2027`

**一句话机制**：在 adaRMS/FiLM 时间调制的 flow transformer 上，多任务在线 RL 的更新能量 >90% 落进 “与观测无关、秩 ≤K 的时间查找表”；其中占 91.5% 能量的 span(T_sft) 分量反而有害，真正起作用的是只占 2.7–8% 的正交残差。

**真实亮点**
- P92A 的 “径向能量幻觉 vs 正交核因果反转” 是真正新的东西：Span-25 只有 17%，ΔT⊥ 达到 55–56%，p≤1.4e-8（`p92a_ttable_dissection.json`）。
- π0.5（有 adaRMS）对 π0（无 adaRMS）的双分离：交互效应 +48.0±8.7 pp（`p90_mw_rl_anatomy_full.json` 对比 `p91_pi0_mw_rl_anatomy.json`）。

**Top 3 致命攻击点**
1. ✅ **新颖性被正面抢先**：`arXiv:2609.34599`《The Low-Rank Structure of VLA Reinforcement Learning》（2026-09，ICLR 2027 在审）。同样用 π0.5，同样发现 RL 更新低秩并集中在 Timestep Modules（Time MLP + adaRMS），只保留这部分更新与完整 RL 相差 1.6%，shift 变化最大，还能沿 shift 方向做免训练 steering。`references.bib` 没引，`main.tex:L218` 却写 “first mechanistic and causal anatomy”。另外 LLM 侧的先验也全缺：`2505.11711`（RL finetunes small subnetworks）、`2511.08567`、`2602.01599`；直接的 checkpoint 来源 πRL `2510.25889` 也没引。
2. ✅ **事实错误 + 分组不干净**
   - `main.tex:L127` 写 “all 16 pairs cryptographically verifying identical norm_stats.json SHA-256”，但 `results/universal_5bench_audit.json` 里 `norm_stats_sha256_match` 是 **12 true / 4 false**（ManiSkill 的 4 对）。`verify_w207_numbers.py` 只检查了 VLM 权重差。
   - π0 的 `TimeMod` 用子串 `"time_mlp" in k` 匹配，把 `action_time_mlp_in/out` 吞了进来，而这两层 78.7% 的更新能量在动作那一半（`p91_pi0_mw_rl_anatomy.json → pi0_subspace_audit`）。`sde_timemod_only` 还混进了 `state_proj`（`run_p91_pi0_mw_rl_anatomy_pilot.py:L582`），双分离的归因因此不纯。
3. ✅ **算法主张只有 pilot 规模，基线被削弱**
   - P92B 只有 seed=7、一个基准；“4.5× OOD” 是 n=20、7W/0L、p=0.0156。
   - LoRA 用 `lora_alpha=16.0`，attn rank=2、mlp rank=1（`run_p92b_single_gpu_ttable_rl.py:L681`，`scale=alpha/rank`，`L209`），有效步长是 T-Table 的 8–16 倍，又和 T-Table 锁同一个 lr。
   - T-Table RL 最终 61%，比离线 T-Table 上界（73%）低 12 pp，`param_l2` 只有 2.07，远没收敛。
   - Thm 3.1 是 “K 个外积之和秩 ≤K”，Thm 3.2 是 `E[sign(N(μ,σ²))]=erf(...)`，都属于教科书恒等式。

**排版**：10 页，正文刚好 8 页；没有代号残留；`427M` 和 `430.1M` 前后不一致；`r90≈5.7` 漏了 RoboTwin 的 28.59。

**L40S 决定性实验（约 6–8 h）**：LoRA 改成 `alpha=rank`，lr 扫 {2e-5, 5e-5, 2e-4}，3 seeds × {T-Table RL, best LoRA, Span25-RL（代码里已有 `TrainableSpan25Adapter` 但没跑）}，iters 拉到 120。成立标准：T-Table RL ≥68% 且比调好的 LoRA 高 ≥10 pp、p<0.01。同时把全文改写成 “2609.34599 之后的三个增量”：π0/π0.5 双分离、正交核反转、显式 T-Table RL。

---

### 4. CA-01 — `experiments/ca01_bon_mirage/manuscript_icml2027`

**一句话机制**：顺序决策里对 t* 的 N 个候选各配独立的下游随机性再取 max，会把续演的伯努利方差变成虚假的 Pass@N 增益；用 CRN 锁住下游随机数，再加一个 “同一动作克隆 N 次” 的对照，就能把两者分开。

**真实亮点**
- Identical-Clone 对照的冲击力强：π0.5 在 t*=0 上，同一动作重复 8 次就从 43.8% 涨到 81.3%（12W/0L，p=4.9e-4），和 8 个不同候选（84.4%）没有差别。
- 工程断言扎实：prefix KV bit-exact、obs 重放差为 0；MetaWorld 的 96 个状态都能复算。

**Top 3 致命攻击点**
1. ✅ **撞车 + 学术归属风险**
   - `arXiv:2610.37196`《How Much Can Best-of-N Help a World Action Model? Measuring Selectable Headroom…》（2026-10）已经提出 bitwise 可复现分支 + CRN + 每个候选 17 次重复续演，并给出了能提分的 fail-gated selector。比本文的单条 ξ* 更严格。没有引用。
   - `theory_proofs.md:L3` 和 `experiments/ca01_bon_mirage/references.bib:L9` 都写明，课题源自 “ICLR 2027 Sub #51955 Reviewer 3bcr” 的质疑。投稿版 `manuscript_icml2027/references.bib` 删掉了这句，正文还把这篇在审的匿名稿列为 Table 1 的批判靶子。AC 看到会非常敏感。
2. ✅ **“非 cherry-pick” 面板实际是挑出来的；“8 篇审计” 有夸大**
   - `run_0gpu_tts_protocol_audit.py:L230-239` 在每个难度层里按 `(-mixed_sft, -flips)` 降序取前 4 个任务，而 flips 恰好是先验运行中随机采样与零噪声的翻转数，也就是要测的那个效应。`main.tex:L216/L404` 却称 “pre-registered … prevent cherry-picking”。
   - Table 1 的 “5/8 报告独立续演 Oracle” 里：RoboMonkey 测的是离线动作误差，DSRL 是训练期 RL，GPC 是分数组合，AFFECT 自己的审计 JSON（`ca01_0gpu_protocol_audit.json`）都写了没报 ceiling。真正符合的大约只有 1/8，而且就是那篇在审稿。
3. ✅ **稿子没完成就拼装，统计也虚**
   - `main.tex:L288` 印出了 `[Cross-benchmark completion note … auto-populated … via verify_ca01_numbers.py upon completion of the ongoing strict-float32 run.]`；Table 2 写着 “Pending”，Table 4 的 PureZ0 整列是 `--`；`results/` 下没有任何 LIBERO JSON。
   - `main.tex:L211-212` 写 T=100，`p99_*.json` 的 `max_steps` 是 200，有 5 条 Vanilla 成功发生在 100 步以后。
   - Finding 2 的 “t*=20 时 ρ 降到 0%” 是 π0.5 的 −50% 和 π0 的 +50% 相互抵消（各 n=16）。Remedy 1 的 Det-1 +9.4 pp 实际 p=0.45。π0 单独两项都是 p=0.0625。
   - 定理是 1−(1−q)^N 和 Jensen；写着 “prove four theorems”，实际只有 3 个定理加 1 个没证明的 Proposition；图标题的定理编号和正文对不上。

**L40S 处方**：不建议按现状投。如果要救：随机抽 25–50 个任务（禁止按 flips 排序），每个候选做 M=8 次内层续演实测 V*(N)，正面对比 2610.37196，补完 LIBERO（约 6–8 h）。更现实的做法是把 Clone 定律缩成一篇 workshop 短文，或者并进 VLA-06 做一节 “评测协议” 附录，但要先解决下面说的结论冲突。

---

### 5. BENCH-01 — `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position`

**一句话机制**：弱基线托底会让全局相关虚高；去掉弱基线后，竞争区间内的保序性崩溃，邻近名次也无法区分；据此提出 5 门禁报告规范。

**真实亮点**
- 五类失效模式的分类有叙事力（VISER 拿单策略跨任务相关冒充策略选择、RoboInF 的 TR/JR 别名等）。
- 8 篇被审论文都真实存在，大部分抄录数字能对上原文。

**Top 3 致命攻击点**
1. ✅ **隐去了对自己不利的条件，实验有混杂**：`results/stage3_3d_kappa_phase.json` 里有第 3 个条件 `sim_vis_only`（τ=+0.62/+0.58/+0.68，p≤6e-4，明显优于 Raw 和 Probe），`main.tex` 里出现 0 次。Stage 3 的观测噪声混杂，作者自己在 `run_stage4_confounder_free_micropert.py:L7` 已经承认（“resolving P69 confounder”），但 Table 4 仍用旧结果。
2. **自己犯了自己批评的统计错误**
   - 全篇 τ/r/MMRV 不给 CI。RoboDojo Comp-7 的 τ=−0.238，95% CI 约 [−1.00, +0.41]；LIBERO-Pro2.0 的 τ=0 建立在第 1、2 名相差 1.87 pp 上，比它自己算的 MDE 还小。
   - MDE 用的是 `1.645·SE`（`run_eight_bench_forensic_audit.py:L403-404`），只对应 50% 功效；80% 功效下 36.8 应为 55.6–62.6 pp。
   - `bench_selection_audit.py` 声称 5 门禁，实际只实现了 G1/G3/G5；Table 5 的 “x/8 Pass” 没有任何代码或 JSON 产出。
   - 8 篇的 `.tex` 数据源没有入库，脚本路径硬编码成 `C:\Users\33539\...`。
3. **撞车 + 内部自相矛盾**
   - 未引用 rliable（`2108.13264`）、Benchmark Agreement Testing（`2407.13696`）、`2603.13616`（机器人统计比较 + CLD 分档）、`2510.04354`（PPI 结合不完美仿真）。
   - Jiang et al. `2606.04233` 已经做了分层 Wald 检验，本文把它列成 “被审计对象之一”，实际上是借用了它的方法。
   - 全文提到 RoboDojo 25 次、作为核心证据，而仓库 `docs/PLAYBOOK.md §13.4` 和 `docs/handoff/2026-12-13_ban_robodojo_notice.md` 刚以 “质量与审稿认可度不足” 为由全面禁用 RoboDojo。审稿人也会问同一个问题。
   - VISER 的表号写成 Table 2，原文是 Table 5。

**处方**：0 GPU：补齐所有 bootstrap CI，修正 MDE，删掉或换掉 Stage 3 证据。L40S 2–3 h：跑已经写好但没跑的 `run_stage4_confounder_free_micropert.py`，加上 probe 对照。组合层面建议直接砍掉，把它独有的 “组合扰动 / TR-JR 别名” 并进 BENCH-04 作为一节。

---

### 6. BENCH-04 — `experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position`

**一句话机制**：生成式世界模型当策略评估器时会出现动作盲区（action-shuffle 比值）、自举泄漏、角色正交、判别器噪声导致有效样本 ∝κ_J² 等问题，据此提出 5-gate EvalCard。

**真实亮点**
- 16 篇论文都真实存在，从 arXiv 源码抽出的数字和 JSON 逐位一致（dWorldEval 1.006×、WoW regret 38.27 pp、WorldArena 2.0 的 19/20 等）。
- “动作置乱反事实比值” 和 “世界模型角色正交” 是区别于物理仿真器批评的独特切口。

**Top 3 致命攻击点**
1. ✅ **元统计有挑选和错位**
   - `run_evalcard_and_theory.py:L63-69` 给 “PolaRiS (WM Track)” 记的 `unseen_mmrv`，取的是 `polaris_2512_16881.ctrl_world_unseen_scenes_mmrv`。也就是 PolaRiS 用来批评 Ctrl-World 的数字，被判成了 PolaRiS 自己 G2 不及格。
   - 14 轴面板（`run_gateB_16paper_audit.py:L926-941`）只取各论文最差的子轴：WorldEval 只取 Task A（τ=0），丢掉 B/C（+0.67/+0.91）；WorldGym 丢掉 `mean_per_task_tau=0.741`；RoboTrustBench 丢掉 GPT-5.4（最高 +0.90）。10/14 轴来自 5 篇论文的双计。把 JSON 里已经算好的 23 轴全部计入，中位数是 +0.371，不是 +0.024。
   - 诊断性论文（WorldPhy、RoboTrustBench、RankRight、DetectingIsNotChoosing、WorldLeague）也被算进了 “0/16” 的分母。
2. ✅ **Prop. 1(1) 的数学错误**（`main.tex:L154-161`）：J∈[0,1] 不随 Δ_F 放大，Var(J) 有界，所以 Δ_F→∞ 时 r_pool 的极限是 √(m/N)·J̄/√(Var_C(J)+(m/N)J̄²)，严格小于 1。证明里漏了 Var(J)。按作者自己的例子，Δ_F=1e9 时 r≈0.943。另外 Prop. 2 把多档序数 τ 当作二分类的 Youden J 代进 MDE，算出 156,978，量纲不对。
3. **MuJoCo 验证是玩具**：11k 参数的 8 维状态 MLP（`run_mujoco_wm_stress_test.py:L254-341`）。L4 只是在真值标签上按设定概率抛硬币（`L565-575`），正文却称 “empirical confirmation”。L1 没复现出来（AnchorOnly 的 Fail/Shuf=0.37，直接过 G1）。`FailureAware*` 的星号没解释，实际同时改了宽度、epoch 和 lr。

**其余**：**缺少 ICML 必需的 Impact Statement**（主审确认 `main.tex` 中 0 次出现）；正文印出了原始 label，如 `tab:ckpt comparison`、`app table 1`；Appendix 印出 `run_gateB_16paper_audit.py`；未引用 Veo 策略评估（`2512.10675`）、Genie Envisioner（`2508.05635`）、IRASim（`2406.14540`）、EWMBench（`2505.09694`）。正文刚好 8 页，没有余量。

**处方（0 GPU 为主）**：把被审对象和佐证诊断文献分开；面板纳入全部子轴，报告分布和敏感性区间；修正 Prop. 1（改成 m/(K+m)→1 或 Var_C(J)→0 时成立）；MuJoCo 降级为 “机理玩具探针”；补 Impact Statement 和漏引文献。可选 L40S 实验（4–6 h）：用开源动作条件视频世界模型 + 开源 VLM 裁判，实测 Fail/Shuf 和 κ_J，替换掉抛硬币的部分。

---

## 三、组合投递风险（Portfolio Cannibalization）

1. **VLA-06 和 CA-01 在同一模型、同一基准上结论相反**，同一个 AC 看到会直接起疑：
   - **z=0 确定性采样**：VLA-06 的 Prop. 1 说 x1=0 是 OOD 陷阱；CA-01 把 Det-Cont / PureZ0（z≡0）当成 Remedy 1 推荐。
   - **L2-Medoid 在 π0.5 上**：CA-01 说它因为模式平均而退化 −6.2 pp；VLA-06 Table 3 里 π0.5 的 `medoid_bon` 是第一名（98.33%）。
   - 两篇的实验语言几乎一样（π0.5 + LIBERO-10 + L40S FP32 + 配对 CRN + exact McNemar），很容易被认出是同一组作者拆稿。
   - **取舍**：保留 VLA-06。CA-01 要么撤，要么只保留 “Clone 定律 + CRN 协议”、删掉所有采样处方，改投 workshop。
2. **BENCH-01 和 BENCH-04**：被审论文 0 重叠，但模板几乎一样（`Position: … — A Forensic Audit of Eight/Sixteen …`，都是去托底 τ 崩溃 + Wald 不可区分 + MDE + 5 门禁 CLI + Counterarguments）。并投会被看成 salami slicing，而且 BENCH-04 的工程质量明显更高，会把 BENCH-01 衬得更差。**只投 BENCH-04**，把 BENCH-01 独有的组合扰动 / TR-JR 并进去。
3. **VLA-02 和 VLA-06**：同一测试床（π0.5 + SmolVLA + 4 套 LIBERO）。VLA-06 证明 K=1–2 就够、延迟降 1.6–3.4 倍，这会直接削弱 VLA-02 “K=10 下 VJP 撞上 20 Hz 延迟悬崖” 的动机。审稿人会问：为什么不直接用 1 步？
4. W2-07 和其他几篇科学问题正交，组合冲突小；它的问题在外部撞车。

---

## 四、最终投稿组合建议

| 决策 | 篇目 | 条件 |
|---|---|---|
| 投（主力，大修） | **VLA-06** | 完成 50 初始状态 + seeding 修复实验；标题和摘要按 “SmolVLA 显著提升 / π0.5 不劣且提速” 如实写；补引 2606.05737 / 2604.05656 / 2605.00941；Adaptive-K 要么做真实验证，要么降级到附录。 |
| 投（Position 唯一一篇） | **BENCH-04**（吸收 BENCH-01 独有部分） | 重算全子轴面板，修正 Prop. 1 和 PolaRiS 错位，补 Impact Statement，清理 label。 |
| 有条件投 | **W2-07** | 必须正面引用并定位 2609.34599，补 3-seed + 公平 LoRA 实验。做不到就不投，2609.34599 一旦被 ICLR 接收，ICML 审稿人一定会拿出来。 |
| 撤 / 转 workshop | **CA-01** | 撞车 2610.37196 + 审稿人出处问题 + 未完成稿 + 和 VLA-06 结论冲突。 |
| 撤 | **VLA-02** | 论文和代码对不上的地方太多，诚实重写后的贡献撑不过 FreeBar/VLASH/FASTER。 |
| 砍 / 并入 | **BENCH-01** | 并进 BENCH-04。 |

**L1 储备池遗珠**：只有 **REF-10**（A2A 历史动作先验流匹配 `arXiv:2602.07322` 在滑脱/回撤时的惯性锁死 + 双先验重置）值得用 L40S 试，其余 10 项已证伪、目录缺失或撞车严重。
- 1.5 h Gate A1：A2A 在突变回撤工况下比自身标称掉 ≥15 pp，且落后 Gaussian-FM(K=2/10) ≥10 pp、p<0.05，才继续。
- 通过后再花约 5–7 h 跑 3-seed 主表。
- 注意：必须避免和 VLA-06 的 “K2_zero 就够” 结论正面冲突，要切入多模态分岔这个空白。
- REF-07（双臂堵转相位耦合）只能作为条件备选：1.5 h 内打不赢 h=1/3 高频重规划就停。

---

## 五、给审计管线的反馈：这次漏了什么 → 可自动化的门禁

仓库现有的 `verify_*.py` / `lint_repo_hygiene.py` 都在检查 “表格数字 = JSON 数字” 和封版 SHA，这正是这次几乎所有问题都没被拦住的原因：**数字对得上，不代表协议、方法、样本和对比对得上**。另外，“L5 封版 + SHA 锁定” 在独立审计之前就生效，反而把错误锁死了。建议加下面这些门禁：

| # | 门禁 | 自动检查什么 | 本次拦截案例 |
|---|---|---|---|
| G1 | **论文常数 ↔ 运行配置** | 抽出 `main.tex` 里所有协议/超参常数（T、max_steps、step cap、s_max、分位数、seed、n_trials、显存），逐一断言等于结果 JSON 的 `args`/`config`/`preflight`；还要检查 `success && steps > 声明上限` 的条数 | VLA-02 ×6，CA-01 T=100/200 和显存 |
| G2 | **方法名 ↔ 实际执行分支** | 论文 Algorithm/Eq. 里每个方法名，必须映射到 runner 里实际被调用的分支和参数（AST/覆盖率），并标出 “公式常数只出现在废弃分支” 的情况 | VLA-02 Ada-Blend、Id-Jac |
| G3 | **JSON 全字段扫描** | 结果 JSON 里所有 `*_match/*_passed/*_exact/early_stop` 布尔字段，只要有 false，就禁止正文出现 “all/16/16” 这类全称表述 | W2-07 norm_stats 12/16 |
| G4 | **不许省略条件 / 子轴** | JSON 里的条件或子轴集合 ⊇ 论文表格列；被省略的条件必须在正文出现，或附敏感性区间 | BENCH-01 `sim_vis_only`，BENCH-04 Task B/C、GPT-5.4 |
| G5 | **选样排序键审查** | 子集/面板选择代码里，如果 `sorted(key=…)` 引用了结果类指标（flips、差值、τ），正文就禁止写 “pre-registered / non-cherry-picked” | CA-01，BENCH-04 |
| G6 | **样本独立性** | (a) 每个 seed 的 `unique(init_state_idx)` 数量；(b) 确定性策略跨 seed 必须逐局一致，否则报 “环境随机性没锁住” | VLA-06 |
| G7 | **分层显著性** | 凡是 pooled p<0.05，都强制输出每个骨干/套件自己的 n、W/L、p；各层 n 不相等时报警 | VLA-06 Table 3，CA-01 π0 |
| G8 | **基线公平** | 比较等效步长（LoRA α/r × lr 对比直接参数）、追踪分位数/H 的对称性、原论文关键机制是否保留（软掩码、BID 前向项）、同协议下是否漏跑强基线（TE） | W2-07 LoRA，VLA-02 PI-RTC/TE，VLA-06 BID |
| G9 | **算法 ↔ 实验映射** | Algorithm 框里的每个模式，至少要在一张真实基准主表里出现，否则标 Critical Gap | VLA-06 Adaptive-K |
| G10 | **定理健全性** | 对 “X→∞ 时 Y→1” 类命题在 {1e2, 1e4, 1e9} 和宽方差反例上做数值验证；正文写的 “N theorems” 要和实际数量一致；图标题里的定理编号要和正文一致；“定理 = 一行恒等式” 时要求降级为 Remark | BENCH-04 Prop 1，CA-01 编号 |
| G11 | **统计口径** | MDE 必须带功效项 z_{1−β}；N≤10 的 τ/r 必须附 CI 或精确置换 p；std 的 ddof 要标明；多重比较要做 Holm | BENCH-01，VLA-06 |
| G12 | **跨硬件/跨稿混用** | 同一句对比里引用的 JSON，`gpu_name`/机器必须一致；正文引用的每个文件必须在本稿声明的数据目录里 | VLA-02 5090/L40S，BENCH-01 引用 bench02 的 JSON |
| G13 | **编译期占位符扫描** | PDF 文本里出现 `Pending/ongoing/auto-populated`、`*.py`、`verified_*`、原始 label（`tab:`/`app:`）、整列 `--`、缺 Impact Statement、`icml2026` 时，直接拦截 | CA-01，BENCH-04，VLA-02 |
| G14 | **投稿前近 6 个月撞车复检**（加强现有 §13.8） | 立项时查过不够：封版前和截稿前 2 周各重跑一次；用 “本文 headline 结论的通用改写” 加 “同模型名 + 同模块名” 检索 arXiv **和 OpenReview 在审稿**；每篇至少保存 10 条检索日志；结果必须写进 `references.bib` 的对比矩阵 | W2-07 / 2609.34599，CA-01 / 2610.37196，VLA-02 / FreeBar |
| G15 | **思想来源** | 课题源自审稿意见或他人在审稿的，必须在正文致谢或说明；禁止把在审匿名稿当批判靶子 | CA-01 / 3bcr |
| G16 | **组合冲突** | 同一会议的多篇稿件，自动抽取 (骨干, 基准, 算子) 三元组上的结论方向，方向相反就报警；同 Track 稿件做标题/摘要/章节结构相似度检测；论文核心证据如果用了仓库自己禁用的资源，也要报警 | VLA-06×CA-01，BENCH-01×04，RoboDojo |
| G17 | **封版前独立红队** | “L5 封版 / SHA 锁定” 必须在一次**看不到任何自评文档**的独立审计（本次这种流程）通过之后才能执行；自评 agent 和审计 agent 不能共享上下文 | 全部六篇 |

> 根因：管线的自查都由同一套生成流程完成，检查的是 “自洽”（数字 = JSON），不是 “真实”（协议 = 代码，样本 = 独立，对比 = 公平，新颖 = 截稿时仍然成立）。G1–G6 和 G13 都可以写成脚本、零 GPU 跑；G14/G16/G17 需要流程强制。
