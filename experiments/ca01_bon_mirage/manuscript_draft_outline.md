# Manuscript Skeleton — C-A1 (ICML 2027 Position / Theory-Forensics Track)

> **Working Title**: *The Best-of-$N$ Mirage in Embodied Test-Time Scaling: Disentangling Exploitable Action Headroom from Continuation-Noise Inflation*  
> **Track Fit**: ICML 2027 Main (Theory + Empirical Forensics) or Position Paper Track  
> **Status**: 0-GPU theory (Theorems 1–4), literature audit (Table 1), analytical CNI envelope (Figure 1), AND **Dual-Backbone Closed-Loop MetaWorld-MT50 Audits (`P99 Pi0.5 3.6B` + `P100 Pi0 3.3B`, total 96 paired 6-arm states, Tables 2–3, Figures 2–3) COMPLETE & VERIFIED**. Cross-benchmark Stage-2 LIBERO-10 (`P103`) queued on `l40s-1` and explicitly marked `[PENDING_L40S_P103]`.

---

## Abstract (Draft Structure)
1. **The Apparent Paradox**: Recent robotics test-time scaling (TTS) evaluations report dramatic Best-of-$N$ "Oracle Headroom" (up to ~50 pp on 3D manipulation benchmarks), yet practical VLM, reward, and world-model verifiers consistently fail to capture most of this gap — prompting a widely accepted narrative that embodied verifiers are fundamentally broken.
2. **Our Forensic Thesis**: We prove that standard single-rollout closed-loop Oracle evaluation systematically confounds step-$t^*$ action quality with **Continuation-Noise Inflation (CNI)**: executing $N$ candidate action chunks under *independent* downstream stochastic rollouts ($\xi^{(1)}, \dots, \xi^{(N)}$) converts downstream Bernoulli outcome variance into phantom headroom that no causal step-$t^*$ verifier can ever exploit.
3. **Formal Results (Theorems 1–4)**:
   - Exact additive Paired-CRN decomposition $\Delta_{\text{obs}}(N) = \Delta_{\text{CRN}}(N) + \Delta_{\text{CNI}}(N)$.
   - Exact closed-form law for the zero-diversity **Identical-Clone control** $\Delta_{\text{clone}}(N) = \mathbb{E}[1 - (1-q)^N - q]$, proving $\Delta_{\text{clone}}(N) \equiv 0$ whenever outcomes are deterministic ($q \in \{0,1\}$) and reaching $+64.9\text{ pp}$ at $q^* \approx 0.257$ for $N=8$.
   - Information-theoretic upper bound $\Delta_{\text{sel}}(N) \le \Delta_{\text{causal}}^*(N) \le \Delta_{\text{CRN}}(N) \le \Delta_{\text{obs}}(N)$, revealing that standard normalized verifier efficiency is systematically biased downward by $(1 - \rho_{\text{mirage}})$.
   - Two-regime phase diagram distinguishing *Action-Selection-Limited* vs. *Continuation-Variance-Limited* tasks.
4. **Empirical Verification**:
   - Literature protocol audit across 8 representative 2025–2026 robotics TTS works: **5/8** report independent-continuation ceilings, while **0/8** lock CRN downstream noise and **0/8** report the Identical-Clone control (Table 1).
   - 0-GPU forensic analysis of `Pi0.5` (3.6B, 43.0% MT50 SR) and `Pi0` (3.3B, 66.0% MT50 SR) confirms 16.0% and 12.0% noise-induced episode flip rates across 12/50 and 11/50 tasks respectively (Figure 1).
   - Closed-loop 6-arm Paired-CRN decomposition on 3D MetaWorld-MT50 across two distinct 3B+ flow-matching VLA architectures (`Pi0.5 3.6B` & `Pi0 3.3B`, full `torch.float32`, $n=64$ initial states $t^*=0$ and $n=32$ mid-contact states $t^*=20$): at $t^*=0$, **68.4%** of reported Best-of-8 headroom ($+29.7\text{ pp}$) is pure Continuation-Noise Inflation (`Naive` vs `CRN-Locked`: 15W/2L, exact McNemar $p=2.35\times 10^{-3}$), and the zero-diversity **Identical-Clone** control alone reproduces **+26.6 pp** (89.5% of reported headroom; 17W/0L vs `Vanilla`, $p=1.53\times 10^{-5}$; statistically indistinguishable from 8 distinct candidates at $p=0.688$). By contrast, at mid-contact $t^*=20$, pooled $\rho_{\text{mirage}}$ drops to **0.0%** (`CRN-Locked` equals `Naive` at 75.0%), directly validating Theorem 4's phase transition. Cross-benchmark LIBERO-10 (`Pi0.5 3.3B`): `[PENDING_L40S_P103]`.
5. **Actionable Standard**: We propose the lightweight **CRN-Locked & Identical-Clone Reporting Standard** (2 extra lines of RNG control, zero extra model parameters) and provide empirical guidance on when to invest test-time compute in step-$t^*$ verifiers vs. mid-episode physical re-entry (`ACRO`) or deterministic continuation.

---

## Section 1: Introduction — Why "Broken Verifiers" May Be a Measurement Artifact
- Contrast LLM Best-of-$N$ (single terminal generation, no multi-step closed-loop stochastic continuation) vs. Embodied VLA Best-of-$N$ (receding-horizon flow matching with $20$–$40$ downstream stochastic replans).
- Cite `OR27-Sub51955` (and Reviewer `3bcr`'s Bernoulli noise warning), `RoboMonkey (2506.17811)`, `DSRL (2506.15799)`, `GPC (2510.01068)`, `AFFECT (2611.25980)`, `ACRO (2610.19677)`, `CoMP (2611.26855)`, and `VLA Physical Reasoning Position (2606.30686)`.
- Present **Table 1** (`tables/table1_protocol_audit.md`) upfront as the community-wide protocol gap.

## Section 2: Formal Theory of Continuation-Noise Inflation (Theorems 1–4)
- Full proofs already formalized in [theory_proofs.md](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/ca01_bon_mirage/theory_proofs.md).
- Include **Figure 1** (`figures/fig1_theorem2_cni_envelope.png`): Exact Theorem 2 concavity envelope + Beta-heterogeneity ($\kappa$) bifurcation for `Pi0.5` ($\bar{p}=0.43$) and `Pi0` ($\bar{p}=0.66$), explicitly addressing Veto-7 (showing $\Delta_{\text{clone}} \equiv 0$ in the $\kappa \to 0$ deterministic limit).

## Section 3: The 6-Arm Paired-CRN Surgical Protocol
- Exact definition of the 6 arms evaluated at identical bit-exact MuJoCo fork states ($t^*=0$ and $t^*=20$ / mid-contact):
  1. `Vanilla-Single (N=1)`
  2. `Naive-Oracle-BoN (N=8)` — distinct candidates + independent downstream $\xi^{(i)}$
  3. `Identical-Clone-BoN (N=8)` — identical candidate $a^{(1)}$ + independent downstream $\xi^{(i)}$ (zero action diversity)
  4. `CRN-Locked-Oracle (N=8)` — distinct candidates + locked downstream $\xi^*$
  5. `ZeroNoise-Cont-Oracle (N=8)` — distinct candidates + deterministic ODE continuation ($z_{>t^*}\equiv 0$)
  6. `Centroid-Medoid Selector (N=8)` — zero-training L2-medoid action consensus evaluated under both CRN and deterministic continuation
- Preflight bit-exactness checks (`crn_reset_diff == 0.0`, `pkv_reuse_diff == 0.0`, full `torch.float32`, zero privileged signals).

## Section 4: Closed-Loop Empirical Evidence on 3B+ Flow-Matching VLAs
- **4.1 MetaWorld-MT50 Stratified-16 Dual-Backbone (`Pi0.5` 3.6B & `Pi0` 3.3B FP32) — COMPLETE**:
  - `Pi0.5` ($t^*=0$, $n=32$): `Van=43.8%`, `Naive=84.4%` ($+40.6\text{ pp}$), `Clone=81.2%` ($+37.5\text{ pp}$, 12W/0L, $p=4.88\times 10^{-4}$), `CRN=59.4%` ($+15.6\text{ pp}$), `Det=75.0%`, $\rho_{\text{mirage}}=61.5\%$, $\gamma_{\text{clone}}=92.3\%$.
  - `Pi0` ($t^*=0$, $n=32$): `Van=53.1%`, `Naive=71.9%` ($+18.8\text{ pp}$), `Clone=68.8%` ($+15.6\text{ pp}$, 5W/0L, $p=0.0625$), `CRN=56.2%` ($+3.1\text{ pp}$), `Det=62.5%`, $\rho_{\text{mirage}}=83.3\%$, $\gamma_{\text{clone}}=83.3\%$.
  - Pooled ($t^*=0$, $n=64$): `Van=48.4%`, `Naive=78.1%` ($+29.7\text{ pp}$), `Clone=75.0%` ($+26.6\text{ pp}$, 17W/0L, $p=1.53\times 10^{-5}$), `CRN=57.8%` ($+9.4\text{ pp}$), $\rho_{\text{mirage}}=68.4\%$, `Naive vs Clone` $p=0.688$.
  - Mid-contact phase transition ($t^*=20$, $n=32$ pooled): `Van=62.5%`, `Naive=75.0%`, `CRN=75.0%` ($\rho_{\text{mirage}}=0.0\%$; on `Pi0.5`, `CRN=75.0%` exceeds `Naive=68.8%` with $\Delta_{\text{clone}}$ collapsing 6× from $+37.5\text{ pp}$ to $+6.2\text{ pp}$).
  - Difficulty-tier Theorem 2 concavity (`tables/table3_tier_and_pooled_analysis.md`): `easy` ($\rho=0\%$), `medium` ($\rho=85.7\%$, $\Delta_{\text{clone}}=+43.8\text{ pp}$), `hard` ($\rho=100.0\%$, $\Delta_{\text{CRN}}=0\text{ pp}$), `very_hard` ($\rho=37.5\%$, $\Delta_{\text{CRN}}=+31.2\text{ pp}$).
  - Auto-generated artifacts: `tables/table2_closed_loop_cni.md`, `tables/table3_tier_and_pooled_analysis.md`, `figures/fig2_closed_loop_passk_mirage.png`, `figures/fig3_phase_diagram_and_efficiency.png`.
- **4.2 Cross-Benchmark Generalization on LIBERO-10 (`Pi0.5` 3.3B FP32)**: `[PENDING_L40S_P103]`
- **4.3 Re-Calibrating Verifier Efficiency ($\eta_{\text{obs}}$ vs. $\eta_{\text{true}}$)**:
  - On `Pi0.5` $t^*=0$ ($n=32$) & `Pi0` $t^*=0$ ($n=32$), `L2-Medoid` consensus fails to beat `Vanilla` under noisy continuation (`37.5%` on `Pi0.5`), whereas switching downstream continuation to zero-noise ODE (`Det-Cont`) raises `Pi0.5` $N=1$ baseline from `43.8%` to `53.4%` (`Pass@1`) and `Pass@8` to `75.0%`, confirming Theorem 4's operational remedy. LIBERO-10 verification: `[PENDING_L40S_P103]`.

## Section 5: Two-Regime Phase Diagram & Practical Guidelines for Embodied TTS
- Classify each task & fork time ($t^*=0$ initial vs. $t^*=20/40$ mid-episode contact) into the $(\rho_{\text{mirage}}, \Delta_{\text{CRN}})$ phase diagram:
  - Where step-$t^*$ verifiers (VLM / World Model / CoMP) genuinely win (`Action-Selection-Limited`).
  - Where only mid-episode physical re-entry (`ACRO`) or downstream variance suppression (`Zero-Noise Continuation`) can unlock gains (`Continuation-Variance-Limited`).
- **Recommended 4-Line Benchmark Reporting Checklist** for NeurIPS / ICLR / CoRL / ICML reviewers & authors.

## Section 6: Limitations & Alternative Interpretations (Anti-Overclaim Guard)
- Explicitly discuss cases where `CRN-Locked-Oracle` itself slightly overestimates Bayes-optimal $\Delta_{\text{causal}}^*$ (Theorem 3 gap: $\Delta_{\text{causal}}^* \le \Delta_{\text{CRN}}$) and where chaotic contact dynamics can decouple trajectories even under shared RNG seeds $\xi^*$ (addressed directly via the `ZeroNoise-Cont-Oracle` arm).
- Explicitly state hardware & precision scope (`torch.float32`, MuJoCo MetaWorld-MT50 & LIBERO-10; physical real-robot stochasticity adds *even more* unobservable continuation variance, making our sim CNI estimates a conservative lower bound on real-world mirage!).
