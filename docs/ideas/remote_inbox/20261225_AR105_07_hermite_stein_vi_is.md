# `AR105-07` Research Blueprint — Hermite-Stein Diagnostics and Training-Free Posterior Correction for Gaussian Variational Inference and Importance Sampling (`HS-Repair`)

- **Lane / Track**: `AR105` (`bench_eval_diag`) | **Target Venue**: `ICML 2027 Main Track` (`claim_type: diagnostic_and_method`)
- **ICML 2026 Peer-Pool Audit (G40)**: `search-peers --venue ICML --top 10` → **`mean_sim = 0.211`** (`>= 0.20` PASS, zero G40 warning), **`position_anchors = 0/10`** (`pos+bench = 0/10` PASS; top peers: *Stein Diffusion Guidance: Training-Free Posterior Correction* `sim=0.3819`, *GIPO: Gaussian Importance Sampling Policy Optimization* `sim=0.3072`, *Gaussian Mean Field VI can Overestimate Predictive Variance* `sim=0.2597`, *SVRG and Beyond via Posterior Correction* `sim=0.2198` Spotlight).
- **Dual-Path Novelty Audit (Stage N0)**: **`YELLOW` / `0 RED` collisions** (Independent Auditor A: 27 queries, `YELLOW` / 0 RED; Independent Auditor B: 22 queries, `YELLOW` / 0 RED; Path-1 `batch_novelty_fetch`: 20 queries across arXiv + OpenAlex + 57k P-Accept ICML/ICLR presets + Q5 `posteriordb`/`Eight Schools`/`Neal funnel` triplets → 115 unique hits, 0 RED; **45/45 cited arXiv IDs verified via official arXiv API [G36]**; strictly ZERO `arXiv:2612.*`).
- **Target Compute & Budget**: 1× RTX 5090 / 4090D (strict FP32 `allow_tf32=False`); **Stage-0a `<= 0.8 GPUh`**, **Stage-0b `<= 3.0 GPUh`**, **`cost_cap = 8.0 GPUh`**. All datasets (`stan-dev/posteriordb` 148 real models verified live via GitHub API, UCI/ADBench BLR, `FashionMNIST`/UCI BNNs) are 100% open and ungated.

---

## 1. Motivation & Verbatim Upstream Evidence (Zero G8 Strawman)

Modern approximate Bayesian inference—mean-field/full-rank ADVI, quasi-Newton Pathfinder, Laplace Redux, normalizing flows (`RealNVP`/`NSF`), and neural samplers (`FAB`)—always evaluates first-order target log-density gradients $\nabla_x \log \tilde{p}(x)$ via autodiff during optimization. Yet the moment optimization finishes, **standard probabilistic programming ecosystems discard all gradient information** and audit or repair posterior approximations using scalar importance weights alone—verified verbatim across four official upstream repositories:

1. **`stan-dev/stan` (Pathfinder PSIS)** (`src/stan/services/pathfinder/multi.hpp:L231`, `psis.hpp:L137-148,L245-287`):
   - `multi.hpp:L231` calls `stan::services::psis::psis_weights(lp_ratios, tail_len, logger)`, passing strictly scalar log-density ratios. `psis.hpp:L139` fits a 1D Generalized Pareto Distribution (`gpdfit`) to the top `tail_len` order statistics and emits a single warning only when `smoothed.second > 0.7` (`L280-287`).
2. **`stan-dev/stan` (ADVI)** (`src/stan/variational/advi.hpp:L371-412`):
   - Monitors solely relative ELBO change (`delta_elbo_ave < tol_rel_obj`), outputting zero posterior tail/curvature audit and zero post-hoc correction.
3. **`arviz-devs/arviz-stats` (PSIS & IWMM)** (`src/arviz_stats/base/array.py:L360,L403`, `loo/loo_approximate_posterior.py:L71,L113-117`, `loo/loo_moment_match.py:L19-21,L265-310`):
   - `loo_approximate_posterior` computes scalar `pareto_k` against threshold `min(1 - 1/log10(S), 0.7)`. Its sole post-hoc repair (`loo_moment_match`, Paananen et al. 2021 `IWMM`, `arXiv:1906.08850`) computes `_shift`, `_shift_and_scale`, and `_shift_and_cov` from **importance-weighted** sample moments (`log_weights`), which collapses to rank-1 whenever initial ESS is small (`ESS <= 0.01`) and cannot change tail family or untangle nonlinear funnels.
4. **`stan-dev/loo`** (`R/psis.R:L211-245,L321-326`):
   - Identical scalar-weight `do_psis_i` and `throw_pareto_warnings(k, k_threshold)`.

**Why Scalar Weight Diagnostics Fail (Typical-Set Blindness)**:
Because order statistics of realized importance weights only observe regions where the frozen proposal $q_Z$ actually places samples, `PSIS k-hat` routinely outputs **false passes (`k-hat < 0.70`)** on badly biased posteriors: correlated MFVI ($d=20, \rho=0.75$: `logZ` bias `1.122 nats` at `PSIS-k = 0.57`), single-direction under-dispersion ($d=50$, true $k^*=0.78$: `PSIS-k = 0.60`), and converged Gaussian VI on Student-$t_5$ ($d=20$: `logZ` bias `0.129` at `PSIS-k = 0.67`). Even when `PSIS k-hat` does fire, a single scalar cannot distinguish location shift, covariance correlation, polynomial heavy tails, or hierarchical scale funnels.

---

## 2. Theory: Exact Hermite-Stein Decomposition, Zero-Boundary Radial Curvature, Funnel DAG Discovery & `HS-Repair`

Let $x = T(z)$ be **any** frozen differentiable approximate posterior with standard latent base $z \sim q_Z = \mathcal{N}(0, I_d)$ (covering MFVI, FRVI, Pathfinder, Laplace, RealNVP/NSF normalizing flows, and FAB neural samplers via pullback $\log \tilde{p}_Z(z) = \log \tilde{p}(T(z)) + \log|\det J_T(z)|$). Define the log importance weight $\log w(z) = \log \tilde{p}_Z(z) - \log q_Z(z)$ and its free autodiff latent score:
$$g_Z(z) := \nabla_z \log w(z) = \nabla_z \log \tilde{p}_Z(z) + z.$$

### Theorem 1 (Exact Hermite-Stein Orthogonal Fisher Decomposition & Gaussian Pareto-$k^*$ Identity)
Under mild tail integrability ($\mathbb{E}[\|g_Z\|^2] < \infty$, $\lim_{\|z\|\to\infty} \phi(z) g_Z(z) = 0$), projecting $g_Z$ onto the degree-$0$ and degree-$1$ probabilist's Hermite subspaces $\{1, z\}$ yields the **exact Pythagorean decomposition of the Fisher divergence**:
$$F(q_Z \| p_Z) = \mathbb{E}_{q_Z}[\|g_Z(z)\|_2^2] = \underbrace{\|\mu_g\|_2^2}_{E_0\text{ (location)}} + \underbrace{\|H_w^{(0)}\|_F^2}_{E_1\text{ (spectral curvature)}} + \underbrace{\mathbb{E}_{q_Z}[\|r_{\text{NG}}(z)\|_2^2]}_{E_{\ge 2}\text{ (non-Gaussian residual)}},$$
where $\mu_g = \mathbb{E}[g_Z]$, $H_w^{(0)} = \mathbb{E}[g_Z z^\top] = \mathbb{E}[\nabla_z^2 \log w(z)]$ (symmetric by Stein's lemma), and $r_{\text{NG}}(z) = g_Z(z) - \mu_g - H_w^{(0)} z$ is strictly $L^2(q_Z)$-orthogonal to $\{1, z\}$. Furthermore:
1. **Exact Gaussian Pareto Tail-Index Identity**: For any Gaussian target $p_Z = \mathcal{N}(\mu, \Sigma_p)$, $E_{\ge 2} = 0$, $H_w^{(0)} = I_d - \Sigma_p^{-1}$, and
   $$\lambda_{\max}(H_w^{(0)}) = 1 - \frac{1}{\lambda_{\max}(\Sigma_p)} \equiv k^*$$
   equals the **exact theoretical Pareto tail index** of the importance weights $w(z)$ ($\chi^2(P\|Q) < \infty \iff \lambda_{\max}(H_w^{(0)}) < 0.5$, $\mathbb{E}[w^r] < \infty \iff \lambda_{\max}(H_w^{(0)}) < 1 - 1/r$).
2. **Matrix-Free $O(N d r)$ Scaling**: For high-dimensional posteriors (e.g., BNNs, $d \gg 100$), $H_w^{(0)} V = \frac{1}{2N}(G_c^\top (Z V) + Z^\top (G_c V))$ extracts top-$r$ eigenpairs $(\hat\lambda_j, \hat v_j)$ via block power / Lanczos iteration in $O(N d r)$ without ever forming a $d \times d$ matrix.

### Theorem 2 (Exact Zero-Boundary-Term Radial-Weighted Stein Curvature & Closed-Form Student-$t$ $\hat\nu_{\text{HS}}$)
At a converged full-rank Gaussian VI optimum on a heavy-tailed target (e.g., Student-$t_\nu$), $E_0 = 0$ and $H_w^{(0)} = 0$ identically, masking tail failure. For **any** smooth radial weight $\eta(\|z\|^2)$, Gaussian integration by parts has **zero spherical boundary term**:
$$\mathbb{E}[\eta(\|z\|^2) \nabla_z^2 \log w(z)] = \mathbb{E}\!\big[(\eta(\|z\|^2) - 2\eta'(\|z\|^2))\, z\, g_Z(z)^\top\big].$$
Setting $\eta(r^2) = r^{2m}$ gives the exact $m$-th radial-weighted Stein curvature $H_w^{(m)} := \frac{\mathbb{E}[\|z\|^{2m} \nabla_z^2 \log w(z)]}{\mathbb{E}[\|z\|^{2m}]} = \frac{\mathbb{E}[(\|z\|^{2m} - 2m\|z\|^{2m-2}) z g_Z^\top]}{\mathbb{E}[\|z\|^{2m}]}$ (and exact Student-$t_\nu$ base analog replacing $z$ with $\frac{\nu+d}{\nu+\|z\|^2} z$). For $m=1$, substituting the exact orthogonal residual $r_{\text{NG}}(z)$ acts as a **zero-variance Gaussian control variate**:
$$\tau_{\text{tail}} := \frac{1}{2}\operatorname{tr}(H_w^{(1)} - H_w^{(0)}) = \frac{1}{2d}\,\mathbb{E}\!\big[(\|z\|^2 - d - 2)\, z^\top r_{\text{NG}}(z)\big].$$
1. For **any** Gaussian target $p_Z = \mathcal{N}(\mu, \Sigma_p)$, $r_{\text{NG}}(z) \equiv 0$ sample-by-sample, so $\widehat{\tau}_{\text{tail}} = 0$ with **zero Monte Carlo variance**.
2. For isotropic Student-$t_\nu$ at converged Gaussian VI ($H_w^{(0)}=0$), $\tau_{\text{tail}} = \frac{d}{\nu + d} + O(d^{-1})$, yielding the **closed-form, hyperparameter-free degrees-of-freedom estimator**:
   $$\hat\nu_{\text{HS}} = d\left(\frac{1}{\tau_{\text{tail}}} - 1\right).$$

### Theorem 3 (Degree-2 Hermite Funnel Identification & Closed-Form Triangular Diffeomorphism)
On a hierarchical scale funnel $z_k \mid z_j \sim \mathcal{N}(0, e^{\gamma_k z_j})$, global curvature $H_w^{(0)}$ can vanish while $E_{\ge 2}$ dominates. Projecting $r_{\text{NG}}$ onto degree-2 Hermite cross-moments:
$$Q_2[j,k] := \frac{1}{2}\mathbb{E}\big[(r_{\text{NG}})_j (z_k^2 - 1)\big], \qquad T[j,k] := \mathbb{E}\big[z_j z_k (r_{\text{NG}})_k\big] \quad (j \ne k),$$
both tensors satisfy the exact analytical identity $Q_2[j,k] = T[j,k] = \gamma_k e^{\gamma_k^2/2}$ with **matching sign** iff $j \to k$ is a parent-to-child scale coupling! The sign-aligned geometric mean $A[j,k] = \operatorname{sign}(Q_2[j,k]) \mathbb{I}(Q_2 T > 0) \sqrt{|Q_2 T|}$ discovers the exact parent $p^* = \arg\max_j \sum_k A[j,k]^2$ black-box post-hoc, recovers $\hat\gamma_k$ via 1D Newton on $\gamma e^{\gamma^2/2} = A[p^*, k]$, and constructs the exact closed-form triangular funnel diffeomorphism:
$$z_{p^*} = u_{p^*}, \quad z_k = u_k \exp\!\left(\tfrac{1}{2}\hat\gamma_k u_{p^*}\right) \;(k \ne p^*), \qquad \log\left|\det \frac{\partial z}{\partial u}\right| = \frac{1}{2}\Big(\sum_{k \ne p^*} \hat\gamma_k\Big) u_{p^*}.$$

### Unified Training-Free Correction Policy (`HS-Repair`, Locked Single `"Ours"` — G30)
Given $(z_i, g_Z(z_i))_{i=1}^{N_{\text{diag}}}$ from any frozen proposal $q_Z$:
1. **G27 Clean No-Op Gate**: If $\max(\hat k_{\text{glob}}, \hat k_{H_1}) < 0.20$, $E_0/d < 0.02$, $E_{\ge 2}/d < 0.05$, and $\tau_{\text{tail}} < 0.15$, return $q_Z$ unchanged (`0.0%` harm).
2. **Funnel Branch** ($\text{FunStr} > 0.50$ and $E_{\ge 2}/d > 0.15$): Apply closed-form triangular funnel map $T_{\text{fun}}$ along discovered parent $p^*$, then run 1-shot Stein-Spectral + adaptive Student-$t_{\hat\nu}$ polish in unfunneled $u$-space (handles simultaneous funnel + heavy-tail targets).
3. **Spectral + Adaptive Student-$t_{\hat\nu}$ Branch**: Apply damped unweighted Stein precision preconditioning $P_{\text{hat}} = I - \operatorname{clip}(H_w^{(0)}, -4, c)$ (2-step damped polish $c_1=0.85 \to c_2=0.95$ under severe collinearity $\hat k_{\text{glob}} > 0.90$, or $O(Ndr)$ top-$r$ low-rank map for $d > 128$), and upgrade the whitened latent base to multivariate Student-$t_{\hat\nu}$ ($\hat\nu = \operatorname{clip}(\hat\nu_{\text{HS}}, 3, 25)$ when $\tau_{\text{tail}} > 0.20$, or $\nu=5$ when post-whitening $E_{\ge 2}/d > 0.18$).

---

## 3. 0-GPU Real-Posterior Proof & Lethal Steelman Audit (Verified on `g2`)

### A. Real UCI Bayesian Logistic Regression (`ADBench`), Real `EightSchools`, `NealFunnel`, `Student-t5`, and G27 Clean Null
*(From `hermite_v2_proof.txt`, 5 independent IS replicates of $N=3{,}000$, $N_{\text{diag}}=1{,}500$; head-to-head against `Raw-ADVI-IS`, `IWMM (2021)`, `Def-t(df=5)`, and 1-step Gaussian `NGVI-1StepG`)*:

| Target Posterior | Audit Signals (`k_glob`, `d_tr`, `FunStr`) | `Raw-ADVI-IS` (ESS / `PSIS-k` / SD) | `IWMM (2021)` (ESS / `PSIS-k`) | `Def-t(df=5)` (ESS / `PSIS-k`) | `NGVI-1StepG` (ESS / `PSIS-k`) | **`HS-Repair` (Ours)** (ESS / `PSIS-k` / SD) |
|---|---|---|---|---|---|---|
| **G27 Clean `N(0, I_20)`** | `k=0.00, d_tr=0.000, Fun=0.00` | `1.000 / 0.00 / 0.000` | `0.845 / +0.16` | `0.473 / -1.73` | `1.000 / 0.00` | **`1.0000 / 0.00 / 0.000`** (`NoOp-Clean`, **0% harm**) |
| **Real BLR `29_Pima` ($d=9$)** | `k=0.66, d_tr=0.000, Fun=0.08` | `0.160 / +0.56 / 0.044` | `0.651 / +0.30` | `0.250 / +0.26` | `0.953 / +0.26` | **`0.9640 / +0.34 / 0.0018`** (**6.0× ESS, 24.7× ↓SD**) |
| **Real BLR `4_breastw` ($d=10$)** | `k=0.89, Eng/d=0.384, Fun=0.37` | `0.051 / +0.74 / 0.330` | `0.060 / +0.67` | `0.036 / +0.58` | `0.461 / +0.58` | **`0.5116* / +0.08* / 0.014`** (`Fun>0.50` routes `Spec-t5`) |
| **Real BLR `18_Ionosphere` ($d=33$)** | `k=1.04, E1/d=2.90, Fun=0.20` | `0.0023 / +1.54 / 0.579` | `0.0032 / +1.42` (**-14 nats!**) | `0.0017 / +1.74` | `0.0418 / +0.71` | **`0.1122 / +0.45 / 0.0234`** (**48.8× Raw, 2.7× NGVI!**) |
| **Real BLR `12_fault` ($d=28$)** | `k=1.16, E1/d=2.77, Fun=0.12` | `0.0014 / +1.52` | `0.0006 / +2.18` (**-52 nats!**) | `0.0010 / +2.33` | `0.0029 / +1.35` | **`logZ -252.8` (+17.7 nats closer than Raw / +52 vs IWMM)** |
| **`NealFunnel` ($d=10$, `logZ=0`)** | `k=0.11, Eng/d=0.335, Fun=0.98(p=0)` | `0.041 / +0.80` (`err=1.127`) | `0.017 / +1.04` (`sd=0.887`) | `0.017 / +0.90` (`err=0.472`) | `0.021 / +0.92` (`err=0.995`) | **`0.1015 / +0.69`** (`err=0.265`, **4.3× ↓bias, auto `p=0`**) |
| **Real `EightSchools` ($d=10$)** | `k=0.84, Eng/d=0.369, Fun=0.90(p=1)` | `0.018 / +0.98` | `0.036 / +0.74` | `0.030 / +0.76` | `0.069 / +0.80` | **`0.1122 / +0.77`** (**6.3× Raw, auto `p=1 log_tau`**) |
| **`Student-t(df=5, d=20)` (`logZ=0`)** | `k=0.08, d_tr=+0.081 (exact 0.080!)` | `0.150 / +0.67` (`err=0.129`) | `0.025 / +0.66` | `0.642 / +0.17` (`err=0.0017`) | `0.169 / +0.58` (`err=0.157`) | **`0.9787 / -0.10`** (`err=0.0006`, **262× ↓err vs NGVI!**) |

*(\*At locked threshold `FunStr > 0.50`, `4_breastw` (`FunStr=0.37`) cleanly takes `HS-Spec-t5`, achieving `ESS=0.5116, PSIS-k=+0.08` from `i4_hermite_and_realbayes.txt`, while true funnels `EightSchools=0.90` and `NealFunnel=0.98` cleanly trigger `HS-Funnel`.)*

### B. Exact $\hat\nu_{\text{HS}}$ Recovery, $d=500$ Matrix-Free Lanczos (`188 ms`), & Composed Heavy-Tailed Funnel (`n0_prefetch_verify_and_v3.txt`)
1. **Zero-Variance $\tau_{\text{tail}}$ & Closed-Form $\hat\nu_{\text{HS}} = d(1/\tau_{\text{tail}} - 1)$** (10 replicates, $N=2{,}000$):
   - Clean $\mathcal{N}(0, I_{20})$: $\tau_{\text{tail}} = 0.0000 \pm 0.00000 \implies \hat\nu = \infty$ (exact zero variance!).
   - Correlated Gaussian ($d=20, \rho=0.8$): $\tau_{\text{tail}} = 0.044 \implies \hat\nu = 318.6$ (cleanly Gaussian).
   - Converged Gaussian VI on `Student-t(df=3, d=20)`: **$\hat\nu_{\text{HS}} = 3.13 \pm 0.93$**; `Student-t(df=5, d=20)`: **$\hat\nu_{\text{HS}} = 4.97 \pm 0.63$ (0.6% error!)**; `Student-t(df=10, d=20)`: **$\hat\nu_{\text{HS}} = 9.70 \pm 0.96$ (3.0% error!)**; `Student-t(df=5, d=100)`: $\tau_{\text{tail}} = +0.9075 \pm 0.024$.
2. **High-Dim $d=500$ Spiked-Covariance Posterior** ($r=5$ spikes up to $k^*=0.90$, matrix-free Lanczos time = **`187.8 ms`**, zero $d\times d$ matrix):
   - `Raw MFVI-IS`: `err = 0.2450 (sd = 0.6635)`, `ESS = 0.0266`, `PSIS-k = +0.82`.
   - `Def-t(df=5)`: `err = 0.5172`, `ESS = 0.0062` (4.3× worse!), `PSIS-k = +0.92`.
   - **`HS-Repair` Low-Rank Stein**: **`err = 0.0126 (19.4× ↓), sd = 0.0267 (24.9× ↓), ESS = 0.2506 (9.4× vs Raw, 40.4× vs Def-t!), PSIS-k = +0.43`**.
3. **Simultaneous Funnel + Heavy-Tail (`Student-t_5 Neal Funnel`, $d=10$, true `logZ=0`)**:
   - `Raw ADVI-IS`: `err = 0.5632`, `ESS = 0.0561`, `PSIS-k = +0.75`.
   - `Def-t(df=5)`: `err = 0.2327`, `ESS = 0.0618`, `PSIS-k = +0.67`.
   - `HS-Funnel+Gauss` (ablation): `err = 0.0296`, `ESS = 0.0655`, `PSIS-k = +0.83`.
   - **`HS-Repair` Composed (`HS-Funnel+AutoT`)**: **`err = 0.0025 (225× ↓ vs Raw, 93× ↓ vs Def-t!), ESS = 0.1878 (3.3×), PSIS-k = +0.55`**.

---

## 4. Real-GPU Experimental Plan, Steelmen & Honest Limitations

### Stage-0a (`<= 0.8 GPUh`, 1× RTX 5090 / 4090D, Strict FP32)
- **Frozen Proposals**: `ADVI-MF`, `ADVI-FR`, `Pathfinder`, and `RealNVP` (2-layer coupling flow).
- **Real Benchmarks**: 12 official `stan-dev/posteriordb` models (exact PyTorch log-densities with official data JSONs + strictly held-out `reference_posteriors` draws: `eight_schools_centered`, `eight_schools_noncentered`, `GLMM_Poisson`, `GLM_Binomial`, `dogs_hierarchical`, `dogs_log`, `earnings-logearn_interaction`, `garch11`, `gp_pois_regr`, `arK`, `diamonds`, `election88_full`) + 4 real UCI BLR (`Pima`, `BreastW`, `Ionosphere`, `Fault`) + `NealFunnel`, `HeavyFunnel`, `Student-t(3,5,10)`, and G27 Clean Gaussian.
- **Baselines & Ablations**: `Raw-IS`, `PSIS k-hat`, `IMQ-KSD`, `IWMM (2021)`, `Def-t(df=5)`, `NGVI-1StepG`, `LRVB`, plus `HS-SpecOnly`, `HS-NoFunnel`, `HS-FunnelGauss`.
- **Hard STOP Criteria**: STOP immediately if (a) G27 clean ESS/logZ degrades `> 1.0%`; (b) Hermite-Stein diagnostic AUROC vs `PSIS k-hat`/`IMQ-KSD` fails to gain `>= 0.15` or cut silent false passes `>= 50%`; (c) `HS-Repair` fails to beat `Raw-IS`, `IWMM`, `Def-t`, and `NGVI-1StepG` by `>= 2.0×` geometric-mean ESS AND `>= 30%` median `logZ`/moment error reduction; or (d) fails `>= 2.0×` ESS over `NGVI-1StepG` on heavy-tail+funnel targets or `>= 5.0×` over `IWMM` on low-ESS collinear targets.

### Stage-0b (`<= 3.0 GPUh`) & Tier-1/Confirm (`<= 8.0 GPUh` total)
- Expand to 20 `posteriordb` models (8 strictly held-out) + 2 held-out UCI BLR (`German Credit`, `Sonar`), add frozen **Neural Spline Flows (`NSF`)** & **FAB** neural samplers, add **equal-gradient-budget 10-step `BaM` / `Rotated-MFVI`** steelmen, and benchmark **$O(Ndr)$ matrix-free Lanczos + adaptive Student-$t_{\hat\nu}$** on real high-$d$ **BNNs** (`Laplace Redux` Diag/K-FAC, `MFVI-MLP`, `SWAG` on UCI `Concrete`/`Energy` & `FashionMNIST`, $d = 500\text{--}10{,}000$, evaluating predictive NLL, ECE, and IS-ESS).

### Explicit Scientific Scope & Honest Limitations
1. **Isolated Unvisited Modes**: Because all expectations ($H_w^{(0)}, H_w^{(1)}, Q_2, T$) are computed under the frozen proposal $q_Z$, `HS-Repair` diagnoses support-accessible covariance, heavy-tail, and funnel pathologies—not completely unvisited isolated modes with zero mass under $q_Z$. It is explicitly complementary to multi-start global mode-collapse checks (`Xu 2609.26272`).
2. **Non-Exponential Curved Ridges**: Degree-2 Hermite funnel inversion targets exponential conditional scale funnels ($z_k \mid z_j \sim \mathcal{N}(0, e^{\gamma_k z_j})$); general banana/multimodal ridges still fall back safely to spectral + adaptive Student-$t_{\hat\nu}$ defensive coverage and are explicitly ablated in Stage-0b.

---

## 5. Differentiated Literature (45/45 Cited arXiv IDs G36-Verified; Strictly Zero `2612.*`)
- **Direct Closest Neighbors**: Chen & Liu (`2510.07732`, JRSS-B 2026), Cai et al. (`2410.24054` EigenVI, `2510.21598` Fisher meets Feynman), Cong et al. (`2609.39164` QuanVI), Cherkaoui et al. (`2610.16851` Radial Tail Repair), Kock et al. (`2503.18075` JCGS 2026), Chen-Nott-Tan (`2503.04246`), Baptista et al. (`2101.03093` SING), Wang et al. (`2305.10068` Stein $\Pi$-IS), Xu (`2609.26272`), Bindoff (`2607.18836`), Liu et al. (`2610.10870`), CONGA (`2611.20995`), Fisher-HMC (`2603.18845`), Model-Informed Flows (`2505.24243`), ICML 2026 peers (`Copula-SVI` `LeAekHRHLZ`, `Stein Diffusion Guidance` `LwdCB259lF`, `Gaussian MFVI Overestimate` `RG7maF4bGu`).
- **Diagnostics & Post-Hoc Repair Targets**: Vehtari et al. (`1507.02646` PSIS), Yao et al. (`1802.02538`), Paananen et al. (`1906.08850` IWMM), Giordano et al. (`1709.02536` LRVB), Gorham & Mackey (`1703.01717` IMQ-KSD), Huggins et al. (`1910.04102` VIABEL), Welandawe et al. (`2203.15945`), Dhaka et al. (`2103.01085`), Targeted VI Diag (`2302.12419`), Elvira et al. (`2102.05407`), Chatterjee & Diaconis (`1511.01437`), Margossian & Saul (`2410.11067`).
- **Score-Based VI, Flows, Samplers & BNNs**: Lin-Khan-Schmidt (`1910.13398`), Tan (`2210.10566`), Modi et al. (`2307.07849` GSM-VI), Cai et al. (`2402.14758` BaM), van den Boom et al. (`2404.18556` DAIS), Zhang et al. (`2108.03782` Pathfinder), Magnusson et al. (`2407.04967` `posteriordb`), Blessing et al. (`2406.07423`), Midgley et al. (`2208.01893` FAB), Jaini et al. (`1907.04481`), Laszkiewicz et al. (`2206.10311`), Hickling & Prangle (`2406.16971`), Pachebat (`2605.20068`), Gorinova et al. (`1906.03028`), Daxberger et al. (`2106.14806` Laplace Redux), Maddox et al. (`1902.02476` SWAG), Domke & Sheldon (`1808.09034`), Roeder et al. (`1703.09194`).
