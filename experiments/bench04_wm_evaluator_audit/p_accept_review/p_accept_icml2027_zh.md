# P-Accept Evaluation Report: Position: Proxy Policy Evaluators Require Two-Sided, De-Attenuated Statistical Certification — From Simulators to Embodied World Models

> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K=10` `topic_matched` peers · `M=3` permutations · vision `ON` · bidirectional A/B+B/A pairwise `ON` · mean topic similarity `0.162` · Peer sources Local PDF 10

## Executive Verdict & Positioning

### Positioning: **Accept**  |  $P(\text{Accept}) = \mathbf{71.6\%}$ *(90% CI: [49.5%, 89.4%])*  |  Single-Shot Lottery $P_{\text{1-shot}} = \mathbf{55.9\%}$

```text
[ Reject ] ── [ Borderline Reject ] ── [ Borderline Accept ] ── [ ★ ACCEPT ★ ] ── [ Strong Accept ]
```

> **Takeaway:** Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.

| Metric | Value | Interpretation |
| :--- | :--- | :--- |
| **$P(\text{Accept})$ (Oracle Consensus Merit)** | **71.6%** *(90% CI: 49.5%–89.4%)* | **2.66×** the ICML base rate (26.9%) — de-noised probability of clearing the consensus bar ($s^* > \tau^*$, removing committee lottery noise $v_v/m_v$) |
| **Single-Shot Committee Lottery ($P_{\text{1-shot}}$)** | **55.9%** *(90% CI: 42.2%–70.9%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |
| **Positioning Tier** | **Accept** (`+1.92` log-odds lift) | Cutoffs at ICML: Rej `<12%` · B-Rej `<30%` · B-Acc `<59%` · Acc `<77%` · Strong `≥77%` & Stage 2 `>50%` |
| **Target Venue** | **ICML** ($\pi_v = 26.9\%$ · review noise $v=2.85, m=3.5$ ($\gamma_v=0.970$)) | Benchmarked against $K = 10$ prior-year accepted peers ($M = 3$ permutations) |
| **Offline Evaluator** | `host-subagent:subagent` | Host subagent isolated mode (fresh prompt-isolated subagents; no web search) |
| **Signal Breakdown** | Listwise `88.6%` · Direct Pairwise `26.9%` | Fused with pairwise weight $\alpha_{pw} = 0.35$ |

---

## Dimension Standing vs. 10 Accepted ICML Peers

| Dimension | Peer Percentile | Visual Standing | Mean Rank (of 11) | Assessment |
| :--- | :---: | :--- | :---: | :--- |
| **Novelty** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Methodology** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Experiments** | **90.0%** | `███████████░` | 2.00 | Top quartile of accepted |
| **Clarity** | **86.7%** | `██████████░░` | 2.33 | Top quartile of accepted |
| **Veto Resistance** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |
| **Overall** | **80.0%** | `██████████░░` | 3.00 | Top quartile of accepted |

- **Plackett-Luce Latent Margin ($\Delta_{PL}$):** `+2.998`
- **Cohort-Anchored Relative Score Z-Score:** `+1.16` (candidate `6.93` vs. ref mean `4.79`)
- **Permutation Stability ($\sigma_{perm}$):** `0.000`

---

## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)

- **Record vs. Stratified Accepted Anchors (`#2 / #5 / #8`):** **2 / 3 wins** (`67%`, mean dominance margin `+0.67` on $[-3, +3]$) · A/B+B/A swap-consistent `100%`

| Anchor Peer | Outcome | Margin | Verdict Summary |
| :--- | :---: | :---: | :--- |
| `icml2026_r02_proxy_compression_for_language_modeling` | **LOSS** | `-2.0` | Paper_B is clearly stronger because it introduces a genuinely original, broadly applicable representation-learning paradigm validated across 0.5B-14B scales, achieving large gains even over inference-compute-matched pure byte baselines alongside insightful ablations on neural versus gzip proxies. While Paper_A is a well-executed and timely position paper, its technical novelty is primarily a synthesis of established statistical diagnostics and its empirical PPI++ boundary relies on synthetic same-engine perturbations rather than real-world paired rollouts. |
| `icml2026_r29_from_kepler_to_newton_world_models` | **WIN** | `+2.0` | Paper_A is clearly stronger because its core thesis is tightly substantiated by exact verified math, a transparent 37-panel cross-suite meta-audit, and controlled 3D experiments exposing a concrete failure mode of PPI/PPI++ in contact-rich evaluation. In contrast, while Paper_B offers a worthwhile tokenization diagnosis in Section 2, its headline Kepler-versus-Newton discovery claim rests on a simplified fixed-GM two-body toy task with near-tautological linear probing and zero OOD or causal verification. |
| `icml2026_r04_world_models_in_pieces_structural_cert` | **WIN** | `+2.0` | Paper_A clearly outperforms Paper_B because it delivers substantial, well-evidenced scientific impact—combining an unfiltered 37-panel meta-audit with a genuinely surprising empirical demonstration of why contact bifurcations stall PPI++ even at r > 0.95—whereas Paper_B's localized O(1/n) theoretical refinement is heavily weakened by oracle-anchored circular certification, overly stringent multiplicative assumptions on exponentially rare count events, and a near-trivial impossibility proposition. |

---

## Peer-Comparative Diagnostics & Actionable Revisions

- **Champion Defense (`solid`):** A senior PC member evaluating in the Position Paper track could genuinely champion this work as an unusually quantitative, honest, and actionable standard backed by an unfiltered 37-panel cross-suite meta-audit and a sharp empirical diagnosis of small-n failure masking and policy-r vs. trial-rho decoupling. However, its synthesis-heavy mathematical components and synthetic-only PPI++ validation keep it clearly below strong_champion or best_paper_caliber.
- **Veto Risk / Fatal Flaw Audit (`major`):** The strongest PC veto risk combines synthesis-heavy statistical novelty (imported Louis-EB, Rogan-Gladen MDE, and PPI bounds plus an elementary asymptotic Prop. 3.1) with two structural validation gaps: Check 1 ignores finite proxy rollout variance N_u when auditing expensive video world models, and the headline PPI++ scissor gap is tested solely on same-engine MuJoCo perturbations whose target/proxy definitions are omitted from the main text rather than on real-robot or generative world-model paired rollouts.

### Where Your Draft Beats Accepted Peers
- Rigorous, unfiltered 37-panel meta-audit across 5 major suites (SimplerEnv VA/VM, WorldGym, WorldEval, Ctrl-World, WorldArena 2.0) with a transparent four-prior sensitivity ladder, Holm-FWER adjustment, non-nested verification (11/19 vs. 8/19), and strict 9-system vs. 11-ally denominator hygiene (Table 1, Table 2, Fig. 1a, Fig. 3a).
- Sharp, practically consequential empirical diagnosis in Section 5.2 showing both the small-n failure masking paradox (75.9% average masking at n=10 across 13 genuine failures, Fig. 1b) and the policy-r vs. trial-rho scissor gap (policy r up to 0.973 yet rho_trial <= 0.175, causing fixed PPI to lose efficiency in 135/135 configs and PPI++ to stall at 0.92x-1.01x, Fig. 4a-b).
- Unusually balanced, intellectually honest position-paper scholarship: explicitly delimits prior-art attribution, preserves strong positive evaluator axes (e.g., SimplerEnv VM, Ctrl-World, dWorldEval), and substantively engages four strong counter-positions (PPI/PPI++, frontier WM scaling, value-aware ranking, and real A/B / SAVI fallbacks).
- Actionable, low-overhead four-check certification protocol (Fig. 3b, Section 6) that directly addresses real benchmarking pathologies (floor inflation, anchor replication, VLM judge power collapse, and runtime recovery aliasing) in embodied AI.

### Highest-Leverage Gaps & Revision Priorities
1. Noiseless-proxy assumption (N_u = infinity) in Check 1: the forward oracle null simulates only real-trial binomial noise while ignoring finite proxy rollout variance, making the failure threshold anti-conservative for compute-intensive video world models that also use small proxy trial budgets.
2. Synthetic-only and main-text-opaque PPI++ stress test (Section 5.2): the scissor-gap claim is validated solely on same-engine MuJoCo perturbations across 3 simple Franka tasks (no real-robot or actual video-world-model paired rho_trial measurements), and the main text omits exact definitions of the Target vs. 5 proxy regimes—leaving it unclear why ExactPhys itself fails with rho_trial <= 0.159.
3. Modest theoretical and methodological originality: Prop. 3.2 is a classical Rogan-Gladen/Wald MDE formula, the PPI variance condition is known, and Prop. 3.1 is an elementary Delta_F -> infinity limit (plotted at Delta_F = 10^2 in Fig. 2a) that does not reflect realistic bounded [0, 1] success-rate benchmarks where Delta_F <= 1.
4. Small-K Empirical Bayes instability and ad-hoc certification boundary: running fixed-p_tilde Louis-EB deconvolution on K=4 policy subsets (SimplerEnv Top-4, WorldEval NonZero-4) ignores large prior-variance estimation uncertainty, and Check 1's q_0.025 < 0.45 cutoff lacks formal equivalence-testing justification.

### Blind Comparative Standing Notes
1. 位于第一梯队末席，以 37 个无过滤跨基准面板元审计与小样本掩盖/试次相关性剪刀差诊断展现出罕见的定量立场论文严谨度，但核心统计工具以综合现有方法为主，且忽略了有限代理采样方差并将 MuJoCo 扰动定义藏于附录。
2. Solid third-place position-paper accept backed by a rigorous, transparent 37-panel meta-audit and crisp failure-masking/scissor-gap diagnostics, bounded by synthesis-heavy statistical novelty and a synthetic-only, main-text-opaque MuJoCo PPI++ test.
3. Top tier (#3) as an unusually quantitative, intellectually honest position paper anchored by an unfiltered 37-panel meta-audit and sharp empirical diagnostics, though synthesis-heavy prior-art statistics and a synthetic-only PPI++ stress test cap its ceiling.

---

## Reference Pool & Protocol Receipt

| # | Prior-Year Accepted Peer | Pages | Topic Sim | Source |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Beyond the Proxy: Trajectory-Distilled Guidance for Offline GFlowNet Training | 35 | `0.228` | Local PDF |
| 2 | Proxy Compression for Language Modeling | 33 | `0.167` | Local PDF |
| 3 | World Models in Pieces: Structural Certification for General Agents | 30 | `0.144` | Local PDF |
| 4 | MetaOthello: A Controlled Study of Multiple World Models in Transformers | 16 | `0.117` | Local PDF |
| 5 | Invariant Representation Learning for Source-Free Time Series Forecasting with LLM-Centric Proxy Denoising | 21 | `0.179` | Local PDF |
| 6 | Infinite-World: Scaling Interactive World Models to 1000-Frame Horizons via Pose-Free Hierarchical Memory | 14 | `0.196` | Local PDF |
| 7 | Identifiable Token Correspondence for World Models | 20 | `0.098` | Local PDF |
| 8 | SWE-fficiency: Can Language Models Optimize Real-World Repositories on Real Workloads? | 39 | `0.151` | Local PDF |
| 9 | Semi-Supervised Learning with Noisy Proxy Covariates: Generalization Bounds and Distribution Regression | 39 | `0.146` | Local PDF |
| 10 | From Kepler to Newton: Inductive Biases Guide Learned World Models in Transformers | 16 | `0.194` | Local PDF |

---

*Note: Reported $P(\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \tau^*$) while preserving the exact venue base rate $\mathbb{E}[P(\text{Accept})] = \pi_v$. Single-Shot Committee Lottery $P_{\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*
