# BENCH-05 Independent Adversarial Review Packet (ICML 2027 Main Track Candidate)

> **Date**: 2026-12-13  
> **Working Title**: *Models Are Not Independent Examinees: Phylogenetic Collapse of IRT and Bradley–Terry Leaderboards*  
> **Target Venue**: ICML 2027 Main Track (Evaluation & Analysis / Statistical Learning; 8 pages strict; Abstract 2027-01-14 / Full Paper 2027-01-22)  
> **Compute**: 100% 0-GPU (all experiments run in FP64 CPU on real public benchmark response matrices & battle logs)  
> **Status**: Pre-manuscript full empirical verification complete; submitted here for **harsh, cold-blooded independent audit** before freezing the 8-page LaTeX draft.

---

## 1. Core Thesis & Unified Research Story

Modern AI leaderboards borrow two classical psychometric models—**Item Response Theory (IRT)** for item-response matrices and **Bradley–Terry (BT)** for pairwise human preference battles—under the textbook assumption that evaluated models are **statistically independent examinees**. In reality, AI leaderboards are dominated by **phylogenetic clusters** (dozens of fine-tuned, distilled, quantized, or hyperparameter-swept siblings derived from a handful of base model families and shared training recipes).

We argue and empirically audit that this single structural violation (**phylogenetic covariance $\rho_f > 0$, effective independent model count $N_{\mathrm{eff}} \ll N$**) simultaneously breaks **both** pillars of AI evaluation science:

1. **In IRT (Binary Item-Response Matrices)**:
   - **Theorem 1 (The Clone Absorption Paradox)**: When a correlated sibling cluster constitutes fraction $\alpha$ of a leaderboard, equal-weight IRT MLE hijacks item difficulties $\hat{b}_i$ toward the clones' shared errors, mechanically compressing the clones' own IRT residual variance by $(1-\alpha)^2$ and masking their lineage correlation (up to **5× attenuation**). In 2PL IRT, clones further inflate item discrimination $a_i$ on clone-aligned artifacts and corrupt forced-ceiling mislabel audits (e.g., arXiv:2605.30504).
   - **Theorem 2 ($N_{\mathrm{eff}}$ Estimation Floor & Competence–Cloning Confounding)**: Item estimation error is governed by the spectral effective model count $N_{\mathrm{eff}} = \mathrm{tr}(\Sigma)^2 / \|\Sigma\|_F^2 \ll N$. Crucially, naive raw-correlation weighting (e.g., raw degree inverse weighting or raw-matrix GLS) fails via **Competence–Cloning Confounding**: strong models naturally agree on easy items, whereas weak/broken/random models have near-zero raw correlation with everyone and steal excessive weight.
2. **In Bradley–Terry (Pairwise Human Preference Arenas)**:
   - **Theorem 3 (Shared Phylogenetic Utility Noise Breaks Luce's Axiom)**: Under a clustered random utility model $U_m = \theta_m + \sqrt{\rho_f}\, Z_{\mathrm{fam}(m)} + \sqrt{1-\rho_f}\,\varepsilon_m$, the shared family noise $Z_{\mathrm{fam}}$ cancels in within-family matchups, shrinking difference-noise variance by $(1-\rho_f)$ and producing an exact **over-decisiveness slope multiplier**:
     $$\kappa_f = \frac{\beta_{\mathrm{within}}}{\beta_{\mathrm{cross}}} = (1 - \rho_f)^{-1/2} > 1.$$
   - Remarkably, across two completely separate benchmark ecosystems, the empirical within-family correlation measured on RewardBench 2 (**`0.440`**) closely matches the shared-noise correlation implied by our closed-form inversion $\hat{\rho}_f = 1 - 1/\hat{\kappa}_{\mathrm{fam}}^2$ on Chatbot Arena 106k (**`0.416`**).

---

## 2. Proposed Zero-Hyperparameter Constructive Method

### Algorithm 1: `Iter-R²-Kish-IRT` (Black-Box, 0 Family Labels, 0 Tuned Hyperparameters)
To jointly avoid **Competence–Cloning Confounding** (by operating strictly on IRT standardized residuals, not raw correlations), avoid **outlier weight blow-up** (by bounding unnormalized weights in $(0,1]$), avoid **$O(N)$ diffuse weak-correlation drift** (by using predictable variance redundancy $\rho_{ij}^2$ rather than linear $\rho_{ij}$), and **unmask the Clone Absorption Paradox** (via fixed-point iteration):

1. Initialize $\mathbf{w}^{(0)} = \mathbf{1}_N$. Under conditional independence across $M$ items, $\mathbb{E}[\hat{\rho}_{ij}^2] = 1/(M-1)$ and $M \hat{\rho}_{ij}^2 \sim \chi^2_1$; set canonical null threshold $\tau^2 = \chi^2_{1,0.95}/(M-1) = 3.841/(M-1)$.
2. For $t = 0, \dots, T-1$:
   - Fit weighted 1PL IRT $(\hat{\theta}^{(t)}, \hat{b}^{(t)})$ with model weights $\mathbf{w}^{(t)}$.
   - Compute standardized residuals $R_{mi}^{(t)} = (Y_{mi} - \hat{P}_{mi}^{(t)}) / \sqrt{\hat{P}_{mi}^{(t)}(1 - \hat{P}_{mi}^{(t)})}$ and pairwise residual correlation matrix $\hat{\rho}_{ij}^{(t)} = \mathrm{Corr}(R_i^{(t)}, R_j^{(t)})$.
   - Compute unbiased excess predictable redundancy $R^2_{\mathrm{ex}}(i,j) = \mathbf{1}[\hat{\rho}_{ij}^{(t)} > 0] \cdot \max\!\big(0,\, (\hat{\rho}_{ij}^{(t)})^2 - \tau^2\big) / (1 - \tau^2)$ for $i \ne j$.
   - Update Kish cluster-inverse weights with damping $\eta = 0.6$:
     $$\tilde{w}_i = \frac{1}{1 + \sum_{j \ne i} R^2_{\mathrm{ex}}(i, j)} \in (0, 1], \qquad w_i^{(t+1)} \propto (1-\eta) w_i^{(t)} + \eta\,\frac{\tilde{w}_i}{\bar{\tilde{w}}}.$$
3. Fit final 1PL, 2PL, or Forced-Ceiling Mislabel LRT using converged weights $\mathbf{w}^{(T)}$.
4. Pair with a **Marchenko–Pastur Spectral Diagnostic** (counting residual eigenvalues above $\lambda_+ = (1 + \sqrt{N/M})^2$) to flag phylogenetic contamination before running IRT.

---

## 3. Summary of Verified 0-GPU Empirical Evidence (Exact FP64 Numbers)

All raw outputs are included in `results/` and produced deterministically by the scripts in `scripts/`.

### Table 1: Cross-Benchmark Phylogenetic Collapse & Clone Absorption (`results/irt_four_bench_full.json`)

| Real Benchmark | Models $N \times$ Items $M$ | Raw $N_{\mathrm{eff}}$ (% of $N$) | Std-1PL Res $N_{\mathrm{eff}}$% | Std-2PL Res $N_{\mathrm{eff}}$% | MP Spikes | Black-Box Lineage AUROC / NMI |
|---|---:|---:|---:|---:|---:|---:|
| **RewardBench 2** (open + closed incl. GPT-4.1/Claude-4/Gemini-2.5) | `188 × 1,763` | **`6.95` (`3.7%`)** | `24.6%` | `28.4%` | `17–18` | `0.7115` / `0.4776` (ARI +39.6%) |
| **RewardBench 1** (multi-algorithm RM/DPO/KTO pool) | `151 × 2,985` | **`14.76` (`9.8%`)** | `23.8%` | `28.7%` | `14` | `0.5728` / `0.2668` |
| **LiveBench** (57 frontier closed+open general LLMs) | `57 × 418` | **`4.36` (`7.6%`)** | `70.8%` | `72.8%` | `4` | `0.6661` / `0.5667` (ARI 2.62×) |
| **PSN-IRT** (11-benchmark combined suite) | `12 × 41,871` | **`5.79` (`48.2%`)** | `91.1%` | `88.3%` | — | — |

### Table 2: Seven-Method Grand Slam across 1PL, 2PL ($b_i, a_i$), and Forced-Ceiling Mislabel LRT (`results/irt_iter_r2_kish_v3.json`)

Reference ground truth = balanced uncloned core (≤2 canonical models per known family: 19 models on RB2, 18 on RB1, 20 on LiveBench), then evaluated on the **full real benchmark pool**.

| Benchmark & Method | 1PL $b$ MAE | 1PL $\rho$ | 2PL $b$ MAE | 2PL $a$ MAE | 2PL $a$ $\rho$ | Mislabel Top-$K$ Jacc. |
|---|---:|---:|---:|---:|---:|---:|
| **RewardBench 2 (`188` models, `1,763` items)** | | | | | | |
| Standard IRT (equal weight) | `0.9744` | `0.8258` | `1.0990` | `0.8288` | `0.5949` | `0.2579` |
| Raw-Degree Inv-W (1-line baseline) | `0.9129` | `0.8127` | `1.2120` | `1.6198` | `0.4350` | `0.0101` |
| Res-Hard-Dedup ($\rho>0.45$) | `0.7792` | `0.8499` | `0.9370` | `0.7558` | `0.6475` | `0.2903` |
| 1-Step $R^2$-Kish (no iterative unmasking) | `0.7666` | `0.8537` | `0.9292` | `0.7696` | `0.6282` | `0.2821` |
| **Ours: `Iter-R²-Kish` (0-label, 0-hyperparam)** | **`0.6390`** | **`0.8774`** | **`0.8241`** | **`0.7448`** | **`0.6468`** | **`0.2821`** |
| Oracle Family-Inverse (uses true family labels) | `0.3826` | `0.9385` | `0.6909` | `0.6504` | `0.7673` | `0.3333` |
| *Paired $p$-values (Ours vs Std / 1Step / Dedup)* | *$3.99\text{e-}269$ / $9.25\text{e-}201$ / $3.98\text{e-}169$* | | *$3.93\text{e-}83$* | *$1.11\text{e-}36$* | | |
| **RewardBench 1 (`151` models, `2,985` items)** | | | | | | |
| Standard IRT | `0.6790` | `0.8112` | `1.0150` | `1.1819` | `0.3736` | `0.2579` |
| Raw-Degree Inv-W | `1.0171` | `0.6930` | `1.3766` | `1.2368` | `0.4794` | `0.2048` |
| Res-Hard-Dedup ($\rho>0.45$) | `0.5931` | `0.8601` | `0.8052` | `0.9739` | `0.5207` | `0.2739` |
| 1-Step $R^2$-Kish | `0.6240` | `0.8465` | `0.8466` | `0.9983` | `0.4967` | `0.2579` |
| **Ours: `Iter-R²-Kish`** | **`0.6278`** | **`0.8407`** | **`0.8517`** *(beats Oracle!)* | **`1.0095`** *(beats Oracle!)* | **`0.4898`** *(beats Oracle!)* | `0.2579` |
| Oracle Family-Inverse | `0.5461` | `0.8972` | `0.8625` | `1.0850` | `0.4723` | `0.3605` |
| *Paired $p$-values (Ours vs Std)* | *$3.01\text{e-}16$* | | *$1.48\text{e-}34$* | *$1.12\text{e-}33$* | | |
| **LiveBench (`57` frontier LLMs, `418` items)** | | | | | | |
| Standard IRT | `0.6386` | `0.9771` | `0.9448` | `0.7789` | `0.5618` | `0.2576` |
| Raw-Degree Inv-W | `0.6756` | `0.9759` | `0.9917` | `0.7993` | `0.5378` | `0.2576` |
| Res-Hard-Dedup | `0.6301` | `0.9777` | `0.9345` | `0.7704` | `0.5662` | `0.2576` |
| **Ours: `Iter-R²-Kish`** | **`0.6354`** *(no regression)* | **`0.9776`** | `0.9449` | `0.7738` | `0.5609` | **`0.2672`** |
| Oracle Family-Inverse | `0.5015` | `0.9827` | `0.7656` | `0.6641` | `0.6591` | `0.3719` |

### Table 3: Chatbot Arena 106k (`65,418` Decisive Battles, `55` Models; `results/arena_106k_full.json`)

- **Strict 5-Fold OOF Over-Decisiveness Hierarchy**:
  - Cross-Lab ($n=59{,}219$): $\hat{\beta} = 0.975$ (`1.00×`)
  - Same-Lab Diff-Family ($n=3{,}186$): $\hat{\kappa} = 1.1024$ (`[0.9905, 1.2305]`)
  - Same-Lab All ($n=6{,}199$): $\hat{\kappa} = \mathbf{1.1732}$ (`[1.0725, 1.2793]`, $p < 0.001$)
  - **Same-Exact-Family ($n=3{,}013$)**: $\hat{\kappa}_{\mathrm{fam}} = \mathbf{1.3082}$ (`[1.1471, 1.4748]`, $p < 0.001$; **Math domain: `1.4177×`**), implying $\hat{\rho}_f = 1 - 1/\hat{\kappa}_{\mathrm{fam}}^2 = \mathbf{0.4157}$.
- **Style-Controlled Logistic Regression (controlling `d_logtok`, `d_bold`, `d_hdr`, AND `diff × style_sim`)**:
  - Formatting similarity interaction `diff × style_sim`: `coef = -0.081, z = -1.68, p = 0.093` (NOT significant, negative sign!)
  - **Pure lineage interaction `diff × same_family`**: `coef = +0.3429, z = +4.17, p = 3.02e-5`!
- **5-Fold Nested CV NLL Gain (Two-Slope Phylogenetic-BT vs 1D BT)**: positive (`+0.00179` on same-family battles), **honestly reported as non-significant on 106k ($p = 0.162$)** due to $n=3{,}013$ same-family sample size.
- **Top-20 Adversarial Drop Robustness**: At $\epsilon = 0.05\%$ worst-case battle drop, Total Order flips **31/190 (16.3%)** pairs; FWER Safe Partial Order commits **99/190** pairs with **0/99 (0.0%)** flips (at $\epsilon=0.10\%$: 1/99 vs 46/190).

---

## 4. Known Weaknesses We Explicitly Flag for Independent Audit

We intentionally surface our **5 sharpest potential vulnerabilities** so the external reviewer can ruthlessly stress-test them instead of rubber-stamping:

1. **Evaluation Protocol Circularity Concern (Balanced Core as Reference)**: In Table 2, we define ground-truth item difficulty $b_{\mathrm{ref}}$ by fitting equal-weight IRT on a balanced core ($\le 2$ models per known family), then test how well each method on the full pool recovers $b_{\mathrm{ref}}$. Does this unfairly favor family-balancing methods (especially `Oracle_Family_InvW`)? Should we add an **external ground-truth validation** (e.g., predicting held-out unseen new-family models' item accuracies / held-out cross-family log-likelihood, or Writer's human-reviewed mislabel labels in `Writer/IRT-mislabeled-items`)?
2. **Modest / Flat Gain on LiveBench (`0.6386 -> 0.6354`, $p=0.34$)**: On LiveBench (57 frontier LLMs across 15+ labs, no massive single-script clone flood), `Iter-R²-Kish` is statistically flat vs `Standard_IRT` while `Oracle_Family_InvW` improves to `0.5015`. Why does black-box residual weighting capture far less of the Oracle gap on LiveBench ($M=418$)? Is $M=418$ too short to detect moderate family residual correlations ($\rho \approx 0.05$) above $\chi^2_{1,0.95}/(M-1)$?
3. **RB1 1PL vs `Res_Hard_Dedup` (`0.6278` vs `0.5931`, $p=2.23\text{e-}46$)**: On RewardBench 1, `Res_Hard_Dedup` ($\rho > 0.45$) beats `Iter-R²-Kish` on 1PL MAE (`0.5931` vs `0.6278`) and 2PL (`0.8052` vs `0.8517`), whereas on RB2 `Iter-R²-Kish` crushes `Res_Hard_Dedup` (`0.6390` vs `0.7792`, $p=3.98\text{e-}169$). Why is there a split winner between RB1 and RB2?
4. **Track A (Arena 106k) Nested CV NLL Not Significant ($p=0.162$) & Limited Novelty vs `arXiv:2610.19095`**: Since Bakshi et al. (*Similar Models, Broken Odds*, `arXiv:2610.19095`, Oct 2026) already empirically reported 1.12×–1.37× over-decisiveness on 1.8M Arena votes, is our Track A contribution strong enough (closed-form shared-noise derivation + refuting the formatting-similarity hypothesis at $z=+4.17$ vs $z=-1.68$ + unifying with IRT $\rho_f \approx 0.42$), or does Track A feel tacked-on next to Track B?
5. **Nearest-Neighbor Novelty Check**: Check whether any 2025–2026 arXiv / ICLR / ICML / NeurIPS paper (beyond `2607.15190`, `2605.30504`, `2607.25257`, `2610.19095`, `2508.11847`, `2611.33493`) already proved the **Clone Absorption Paradox** or proposed **Iterative $R^2$-Kish / Phylogenetic IRT**.

---

## 5. Packet File Index

- `REVIEW_PACKET.md` — This full audit briefing
- `scripts/run_irt_four_bench_full.py` — 4-benchmark $N_{\mathrm{eff}}$ & 6-method baseline script
- `scripts/run_irt_iter_kish_v2.py` — `Iter-Kish` linear residual + lineage AUROC/NMI/ARI unmasking script
- `scripts/run_irt_r2_kish_v3.py` — Zero-hyperparameter `Iter-R²-Kish` 7-method grand slam script
- `scripts/run_arena_106k_full.py` — Chatbot Arena 106k 5-fold OOF, style-controlled regression & Top-20 drop robustness script
- `scripts/make_icml_figures.py` — Reproducible figure generator
- `results/irt_four_bench_full.json`, `results/irt_iter_kish_grand_slam_v2.json`, `results/irt_iter_r2_kish_v3.json`, `results/arena_106k_full.json`, `results/gateA_clone_absorption_gls.json` — Raw FP64 verified results
- `figures/fig1..fig4.{png,pdf}` — All 4 publication figures
