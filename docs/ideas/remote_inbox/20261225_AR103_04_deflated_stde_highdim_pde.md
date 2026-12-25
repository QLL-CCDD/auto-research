# [Remote Idea Proposal] AR103-04 · Deflated-STDE: Subspace-Deflated Stochastic Taylor Estimators for High-Dimensional Anisotropic PDEs

- **ID**: `AR103-04` (`lane: AR103`, `track: solver_wm_neural_op`)
- **Date**: `2026-12-25`
- **Target Venue**: `ICML 2027 Main Track` (8-page main body; strictly Main Track, `position_anchors=0/10`, **`top-10 mean_sim=0.210 > 0.20` — zero G40 warning!**)
- **Branch**: `remote-exp/AR103-04`
- **Experiment Dir**: `experiments/remote_20261225_AR103_04_deflated_stde_highdim_pde`
- **Novelty Audit Verdict**: `YELLOW` (Dual independent zero-shared-context audit: **91 web queries** across Q1–Q5 + OpenReview + GitHub/JMLR verification + 12-query `g2` P-Accept 5.7w scan, **0 `RED`**, Auditor A = `YELLOW`, Auditor B = `GREEN`; explicitly verified `STDE++` JMLR 2026 `25-1474` does NOT perform `Hutch++`/`XTrace` subspace deflation or `stop_gradient` HVP sketching, and ICML 2026 `ysBZhSRtCM` `arXiv:2605.14643` eliminates 2nd-order AD altogether; 17 arXiv IDs G36 API-verified, `0` concurrent `arXiv:2612.*` citations, `preflight_errors=0`)
- **Compute & Framework**: Single RTX 4090 (48 GB, `autodl-4090-48g-2`) or RTX 5090 (32 GB), **JAX (`jax 0.12.2`, native `jax.experimental.jet` + `jax.jvp(jax.grad(u))` matching official `sail-sg/stde` and `zheyuanhu01/HTE_PINN`)**, strict FP32 (`jax_default_matmul_precision="highest"`, plus FP64 analytic reference verification).

---

## 1. Core Research Question & Structural Pathology

In high dimensions ($d = 50\text{--}1000$), classical grid/FEM/spectral PDE solvers hit the $O(N^d)$ curse of dimensionality, making neural PDE solvers the only viable approach for multi-asset financial PDEs (Black–Scholes–Barenblatt), stochastic optimal control (Hamilton–Jacobi–Bellman), and high-dimensional semilinear elliptic/parabolic equations. Modern amortization frameworks—**`SDGD`** (`arXiv:2307.12306`), **`HTE`** (`arXiv:2312.14499`), **`STDE`** (NeurIPS 2024 Oral / Best Paper, `arXiv:2412.00088`), and **`STDE++`** (JMLR 2026, `25-1474`)—amortize the second-order differential operator $\mathcal{L}_2 u(x) = \operatorname{Tr}\!\big(A(x)\nabla^2 u(x)\big) = \operatorname{Tr}(M(x))$ (where $M(x) = \sigma(x)^\top \nabla^2 u_\theta(x)\sigma(x)$ for $A(x)=\sigma(x)\sigma(x)^\top$) in $O(m)$ forward passes instead of $O(d)$ or $O(d^2)$. Meanwhile, ICML 2026 Spotlight spectral-tensor solvers (**`LoRFS`** `fq3yjso8Tn`, **`Modified SINNs`** `2607.13566`, **`TensorSpectra`** `2610.38087`) bypass AD via axis-aligned low-rank/sparse Fourier expansions.

We expose a **fundamental, unaddressed variance barrier** on **rotated, non-separable, and state-dependent anisotropic diffusion operators** ($A(x) = Q(x)\Lambda(x)Q(x)^\top$ whose eigenvectors rotate with $x$, preventing any global linear whitening $\tilde{x} = A_0^{-1/2} x$ and causing exponential CP-rank blowup in `LoRFS`/`Modified SINNs`):

1. **The Double-Sampling Squared-Residual Gradient Noise Floor (Theorem 1)**:
   Let $\hat{r}^{(1)}(x), \hat{r}^{(2)}(x)$ be two independent unbiased randomized estimates of the PDE residual $r(x) = \mathcal{L}u_\theta(x) - f(x)$ (required to eliminate the squared-residual variance bias $\mathbb{E}[\hat{r}^2] = r^2 + \operatorname{Var}(\xi)$). Even when $\mathbb{E}[\nabla_\theta(\hat{r}^{(1)}\hat{r}^{(2)})] = \nabla_\theta(r^2)$ is strictly unbiased, at the **exact PDE solution** $u_\theta = u^\star$ ($r(x) \equiv 0$), the gradient retains an **irreducible quartic noise floor**:
   $$\operatorname{Var}\!\left(\nabla_\theta \big(\hat{r}^{(1)}(x)\hat{r}^{(2)}(x)\big)\Big|_{r=0}\right) = 2\,\operatorname{Var}(\xi)\,\mathbb{E}\!\left[\|\nabla_\theta \xi\|_2^2\right] = \Omega\!\left(\frac{\|M^\star(x)\|_F^2 \,\|\nabla_\theta M^\star(x)\|_F^2}{m^2}\right).$$
   Under un-deflated `STDE`/`HTE` ($O(1/m)$ trace variance), rotated anisotropic spectra ($\kappa(M^\star) \gg 1$) trap first-order optimizers (`Adam`) at $10^{-2}\text{--}10^{-1}$ relative $L_2$ error and **catastrophically corrupt second-order curvature estimates (`SOAP`, `L-BFGS`, `Residual-SPRING`)** with noise-dominated secants!
2. **Why `SDGD`, `LoRFS`/`SINNs`, and `A(x)`-Only Sketching All Fail**:
   - `SDGD` requires $O(d^2)$ coordinate pairs on rotated non-diagonal $A(x)$ and stalls at $\sim 1\text{--}5\times 10^{-2}$.
   - `LoRFS` / `Modified SINNs` suffer exponential axis-aligned CP/Fourier rank blowup under rotated non-separable solutions.
   - Sketching *only* the diffusion matrix $A(x)$ misses neural Hessian anisotropy whenever $A(x)$ is isotropic/moderate while $\nabla^2 u_\theta(x)$ has rotated coupled structure; conversely, naive `Hutch++` with Householder `qr` (flagged by AISTATS'25 `arXiv:2502.18808`) and naive differentiation through `Q` suffer severe GPU QR overhead and unstable 3rd-order AD backprop through singular values!

---

## 2. Method: `Deflated-STDE` (Subspace-Deflated Stochastic Taylor Estimator with `CholQR2` & Shared-Subspace Double Sampling)

Given a batch of $B$ collocation points $x \in \mathbb{R}^{d}$ and probe budget $(k, r)$ (e.g. $k=8, r=4 \ll d$):

### 2.1 Algorithm (JAX Native, Pure GEMM `CholQR2`, Zero 3rd-Order Sketch AD)
1. **Stage 1 — `stop_gradient` Matrix-Free Coupled Sketch ($k$ `no_grad` HVPs + `CholQR2`)**:
   Sample $S \in \mathbb{R}^{d \times k}$ (Rademacher/Gaussian). Compute $k$ batched matrix-free HVPs of the **coupled operator** $M(x) = \sigma(x)^\top \nabla^2 u_\theta(x) \sigma(x)$ strictly inside **`jax.lax.stop_gradient`** (no 3rd-order AD tape!):
   $$Y = \operatorname{stop\_gradient}\!\Big(\sigma(x)^\top \big(\nabla^2 u_\theta(x)\,(\sigma(x) S)\big)\Big) \in \mathbb{R}^{d \times k}.$$
   Orthonormalize $Y$ into $Q \in \mathbb{R}^{d \times k}$ via **GPU-native `CholQR2`** ($G = Y^\top Y + \epsilon I_k \in \mathbb{R}^{k \times k}$, $R = \operatorname{chol}(G)$, $Q \leftarrow Y R^{-1}$, 2 passes for FP32 machine orthogonality $\|Q^\top Q - I_k\|_F < 10^{-6}$ — pure GEMM + tiny $k\times k$ Cholesky, avoiding batched Householder `qr` stalls!). *(For unfactored $A(x)$ without $\sigma(x)$, use $Y = A(x)\nabla^2 u_\theta(x) S$ + exact polarization / HVP trace identity.)*
2. **Stage 2 — Shared Deterministic Subspace 2-Jets ($k$ differentiable 2-jets, evaluated ONCE!)**:
   Evaluate the exact top-$k$ trace via $k$ parallel `jax.experimental.jet` (`order=2`) pushforwards along $\tilde{q}_j = \sigma(x) q_j$:
   $$\tau_Q(x) = \sum_{j=1}^k \tilde{q}_j^\top \nabla^2 u_\theta(x)\,\tilde{q}_j \equiv \operatorname{Tr}\!\big(Q^\top M(x) Q\big).$$
   Because $\tau_Q(x)$ has **ZERO conditional variance given detached $Q$**, it is **shared identically across both double-sampling copies** $\hat{r}^{(1)}$ and $\hat{r}^{(2)}$ — saving $k$ differentiable 2-jets ($2\times$ cheaper than naive double-sampled `Hutch++`!)!
3. **Stage 3 — Spherically Orthogonalized Remainder 2-Jets on $P_\perp = I_d - QQ^\top$ ($2r$ differentiable 2-jets)**:
   Draw two independent matrices $G^{(1)}, G^{(2)} \in \mathbb{R}^{d \times r}$ (independent of $S$), project $P_\perp G^{(a)} = G^{(a)} - Q(Q^\top G^{(a)})$, and orthonormalize via `CholQR2` into $W^{(a)} \in \mathbb{R}^{d \times r}$ ($a \in \{1, 2\}$). Compute:
   $$\hat{\tau}_\perp^{(a)}(x) = \frac{d - k}{r} \sum_{\ell=1}^r (\sigma(x) w_\ell^{(a)})^\top \nabla^2 u_\theta(x)\,(\sigma(x) w_\ell^{(a)}), \qquad \hat{r}^{(a)}(x) = \tau_Q(x) + \hat{\tau}_\perp^{(a)}(x) + \mathcal{N}(u_\theta) - f(x),$$
   and minimize $\mathcal{L}_{\text{unbiased}} = \frac{1}{B}\sum_{i=1}^B \hat{r}^{(1)}(x_i)\,\hat{r}^{(2)}(x_i)$ (with $k + 2r$ total differentiable 2-jets + $k$ cheap `no_grad` HVPs $\approx \mathbf{1.00\times}$ wall-clock parity with double-sampled `STDE` at $2m = 2(k+r)$!).

### 2.2 Exact Theoretical Guarantees (Zero Hand-Waving)
- **Theorem 2 (Exact Unbiasedness Under `stop_gradient(Q)` & Shared-Subspace Double Sampling)**:
  For **any** detached orthonormal $Q \in \mathbb{R}^{d \times k}$ independent of $(W^{(1)}, W^{(2)})$:
  1. $\mathbb{E}[\hat{\tau}^{(a)} \mid Q] \equiv \operatorname{Tr}(Q^\top M Q) + \operatorname{Tr}(P_\perp M P_\perp) \equiv \operatorname{Tr}(M(x))$ identically;
  2. $\mathbb{E}[\nabla_\theta(\hat{r}^{(1)}\hat{r}^{(2)}) \mid Q] \equiv \nabla_\theta(r(x)^2)$ with **exact zero bias** despite `stop_gradient(Q)` and despite sharing $\tau_Q$ across both copies!
- **Theorem 3 (Quadratic Trace Variance & Quartic Gradient Noise-Floor Collapse + Zero-Variance Isotropic Guardrail)**:
  1. *Spectral-Decay Collapse*: Adapting `Hutch++` range-finder guarantees to $M(x)$ yields $\operatorname{Var}(\hat{\tau} \mid Q) = O(\|M(x) - M_k(x)\|_F^2 / r) = O(\|M(x)\|_*^2 / (k r))$, cutting the double-sampling squared-residual gradient noise floor at $r = 0$ by **fourth-order tail ratio**:
     $$\frac{\operatorname{Var}_{\text{Deflated-STDE}}(\nabla_\theta \mathcal{L}\mid_{r=0})}{\operatorname{Var}_{\text{STDE}}(\nabla_\theta \mathcal{L}\mid_{r=0})} = O\!\left(\left(\frac{\|P_\perp M^\star P_\perp\|_F}{\|M^\star\|_F}\right)^4\right) = O\!\left(\frac{1}{k^4}\right) \text{ under } \sigma_j \sim j^{-\alpha}\;(\alpha > 1).$$
  2. *Exact Zero-Variance Isotropic Guardrail*: Because $W^{(a)}$ is orthonormalized and rescaled by $\sqrt{(d-k)/r}$ inside $\mathcal{S}_\perp$, whenever $M(x) = c(x) I_d$ (flat isotropic spectrum!), $\hat{\tau}^{(a)}(x) = c k + c(d-k) \equiv c d$ **deterministically with EXACT ZERO VARIANCE even for $r=1$**!
  3. *What We Are and Are Not Claiming (Honest Scope Boundary)*: On adversarial **flat-spectrum dense off-diagonal** operators ($\sigma_j \sim j^{-0.25}$ with no low-rank structure), deflation yields only $(1 - k/d)$ variance reduction rather than $O(1/k^2)$; we explicitly map this crossover curve $\alpha \in \{0.25, 0.5, 1.0, 1.5, 2.0\}$ in Stage-0a.

---

## 3. Benchmarks & Baselines ($\le 2$ Mature High-Dim PDE Suites, 0 GB Download, Exact Reference Error)

### 3.1 Two Complementary High-Dimensional PDE Benchmark Suites ($d = 50, 100, 500$)
1. **Suite 1 — Correlated State-Dependent Financial & Control Parabolic PDEs (`Han-Jentzen-E / Raissi / SDGD / STDE` extended to rotating state-dependent $A(x)$)**:
   - **Correlated State-Dependent Black–Scholes–Barenblatt (`BSB-Corr`, $d = 50, 100, 500$)**: Factor-model state-dependent diffusion $A(x) = \operatorname{diag}(x)(B(x)B(x)^\top + D(x))\operatorname{diag}(x)$ paired with **coupled non-isotropic payoff** $g(x) = x^\top P x + \text{nonlinear coupling}$ (explicitly avoiding the scalar $\nabla^2 u = 2cI$ diagonal cancellation pitfall!).
   - **Anisotropic State-Dependent Hamilton–Jacobi–Bellman (`HJB-Aniso`, $d = 50, 100, 500$)**: $\partial_t u + \frac{1}{2}\operatorname{Tr}(A(x)\nabla^2 u) - \|\sigma(x)^\top \nabla u\|^2 = f(t,x)$ with rotating state-dependent $\sigma(x)$ (exact analytical/Cole–Hopf reference), plus standard isotropic `HJB-LQG` ($d=100$) non-degradation guardrail.
2. **Suite 2 — Rotated Non-Separable Anisotropic Semilinear Elliptic & Parabolic PDEs (`STDE` NeurIPS'24 / `HTE` / `LoRFS` ICML'26 extended to rotated state-dependent $A(x)$)**:
   - **Rotated State-Dependent Anisotropic Allen–Cahn & Sine–Gordon / Variable-Coeff Poisson ($d = 50, 100, 500$)**: $A(x) = Q(x)\Lambda(x)Q(x)^\top$ with $x$-dependent orthogonal Givens/Householder rotation $Q(x)$ (zero global whitening $A_0^{-1/2} x$ possible!) and genuinely non-separable multi-body rotated exact analytical solutions $u^\star(x)$ (exact FP64-verified $f(x)$, giving exact relative $L_2$ error to $10^{-7}$ in FP32 and $10^{-15}$ in FP64).

### 3.2 Strong Steelmen & 5 Lethal `Veto-1` Baselines (STRICT Equal-Wall-Clock Parity!)
All arms run in **JAX strict FP32 (`jax_default_matmul_precision="highest"`)** on the identical RTX 4090 / 5090 with identical network architecture, collocation batch size $B$, and **strictly matched wall-clock training budget**:
- **Core Baselines**: `STDE` (double-sampled & single-sampled, NeurIPS'24 Oral `2412.00088`), `STDE++` dense/sparse (`JMLR 2026`), `HTE` (`2312.14499`), `SDGD` (`2307.12306`), `LoRFS` (ICML'26 Spotlight `fq3yjso8Tn`), `Second-Order-Free` (ICML'26 `arXiv:2605.14643` where applicable), `DeepBSDE` (reference on BSB/HJB).
- **`Veto-1A` (`Equal-Wall-Clock High-$m$ Spherically-Orthogonalized STDE`, $k=0$ NO Deflation)**: Isolates whether spherical orthogonalization alone does the work vs true coupled subspace deflation!
- **`Veto-1B` (`A(x)-Only Subspace Deflation`)**: Sketches ONLY the known diffusion matrix $A(x)$ (not the coupled product $M(x) = \sigma(x)^\top \nabla^2 u_\theta(x)\sigma(x)$) — tests whether coupled Hessian-diffusion sketching is genuinely needed (especially on isotropic $A=I_d$ with rotated coupled $u^\star$, and general $A(x)$)!
- **`Veto-1C` (`Constant-A_0 Coordinate Whitening + STDE`)**: Confirms our state-dependent rotating $Q(x)$ benchmarks cannot be bypassed by 2-line input whitening!
- **`Veto-1D` (`Householder QR` vs `CholQR2` + `Naive Differentiable Q` vs `stop_gradient(Q)`)**: Directly verifies wall-clock speedup of `CholQR2` over Householder `qr` (curing AISTATS'25 `2502.18808`'s bottleneck) and verifies `stop_gradient(Q)` avoids 3rd-order AD blowup while preserving exact unbiasedness.
- **`Veto-1E` (`Naive Double-Sampled Hutch++` without shared $\tau_Q$)**: Verifies the $k$-jet compute saving of our shared-subspace double-sampling identity.
- **Downstream Second-Order Unlock Pair**: Compare `{STDE, Veto-1A STDE-Orth, Deflated-STDE}` $\times$ `{Adam, SOAP, Residual-SPRING / L-BFGS}` at equal wall-clock!

---

## 4. Two-Stage Execution Contract & Hard Pass/Stop Gates

### Stage-0a: 5-Min Exact Estimator/Wall-Clock Microscope + 100D `Veto-1` Gauntlet (~0.3–0.5 GPUh)
1. **Part 0a-1 (Exact Trace Variance, Gradient Noise-Floor & GPU Wall-Clock Microscope, ~5 min)**:
   - Measure **real RTX 4090 / 5090 JAX `jit` wall-clock ms/step** of `Deflated-STDE (CholQR2)` vs `Deflated-STDE (Householder QR)` vs `STDE` vs `Veto-1A STDE-Orth` across $d \in \{50, 100, 500\}$, $k \in \{4, 8, 16\}$.
   - Directly verify: (i) unbiasedness to `< 1e-4` (FP32) / `< 1e-12` (FP64) under `stop_gradient(Q)` & shared $\tau_Q$; (ii) **exact zero variance (`< 1e-12`)** on isotropic $M = c I_d$; (iii) empirical spectral-decay crossover curve $\alpha \in \{0.25, 0.5, 1.0, 1.5, 2.0\}$ proving `>= 10x–1000x` trace variance reduction AND `>= 100x` double-sampling gradient noise-floor reduction at $r=0$ under realistic $\alpha \ge 1.0$ at **equal wall-clock**!
   - *Hard Wall-Clock Gate*: If `CholQR2` + $k$ `no_grad` HVPs causes `Deflated-STDE` to lose in **variance-per-second** against `Veto-1A (Equal-Wall-Clock High-$m$ STDE-Orth)` on $d=100$ ($\alpha \ge 1.0$), **IMMEDIATELY `HARD STOP` AT PART 0a-1 (5 min)!**
2. **Part 0a-2 (Real 100D Rotated State-Dependent Anisotropic Allen–Cahn & Correlated BSB, 1 Seed, Equal Wall-Clock)**:
   - Run all core & `Veto-1A..E` arms under both `Adam` and `SOAP`/`Residual-SPRING` at strictly matched wall-clock time.
   - *Hard Promotion Gate*: `Deflated-STDE` MUST achieve **`>= 2.0x` lower final PDE relative $L_2$ error** (or **`>= 3.0x` faster wall-clock to target relative $L_2 \le 10^{-3}$**) than the **best of ALL Veto-1 baselines (`STDE`, `Veto-1A STDE-Orth`, `Veto-1B A(x)-Only`, `Veto-1C Whitening+STDE`, `SDGD`, `HTE`, `LoRFS`)** at strictly equal wall-clock time, with zero degradation on isotropic $d=100$ `HJB-LQG` guardrail!
   - *Hard STOP Rule*: If `Veto-1A (Equal-Wall-Clock STDE-Orth)` or `Veto-1B (A(x)-Only Deflation)` or `Veto-1C (Whitening)` matches or comes within `< 1.5x` of `Deflated-STDE` on final relative $L_2$ error at equal wall-clock, **IMMEDIATELY `HARD STOP` at Stage-0a (~0.4 GPUh)!**

### Stage-0b: Multi-Dimension ($d = 50, 100, 500$) × 3-Seed Full Suite + Second-Order Unlock (~1.5–2.5 GPUh)
- **Hyperparameter Lock**: Lock $(k=8, r=4)$ calibrated ONLY on 100D Anisotropic Allen–Cahn and freeze verbatim across `BSB-Corr`, `HJB-Aniso`, `Sine-Gordon`, and $d \in \{50, 100, 500\}$ (3 seeds) under both `Adam` and `SOAP`/`Residual-SPRING`.

---

## 5. Planned ICML 2027 Main Paper Figure & Table Blueprint (4 Figs + 2 Tables)

1. **Fig. 1 (Hero Double-Sampling Noise-Floor & Equal-Wall-Clock Collapse)**: Left — Exact $O(1/k^2)$ trace variance & $O(1/k^4)$ gradient noise floor at $r=0$ vs `STDE` and `Veto-1A STDE-Orth` at equal GPU wall-clock; Right — Real 100D `BSB-Corr` & `Anisotropic Allen–Cahn` relative $L_2$ vs wall-clock seconds (`Deflated-STDE` breaking straight through `STDE`'s plateau and unlocking `SOAP`/`Residual-SPRING`!).
2. **Fig. 2 (Forensic Spectrum & Boundary Mapping)**: (a) Empirical neural operator singular values $\sigma_j(M(x))$ during training; (b) Spectral-decay crossover curve $\alpha \in [0.25, 2.0]$ honestly mapping the exact gain regime + zero-variance $cI_d$ guardrail; (c) `CholQR2` vs `Householder QR` GPU latency scaling across $d \in [50, 1000]$.
3. **Table 1 (Main High-Dimensional Benchmark Suite, $d \in \{50, 100, 500\}$, 3 Seeds, Equal Wall-Clock)**: `BSB-Corr`, `HJB-Aniso`, `Rotated Anisotropic Allen–Cahn`, `Sine–Gordon`, and isotropic `HJB-LQG` guardrail vs `STDE`, `STDE++`, `HTE`, `SDGD`, `LoRFS`, `Second-Order-Free (ICML'26)`, `Veto-1A..C`, reporting final relative $L_2$ error, time-to-$10^{-3}$, and ms/step.
4. **Table 2 (Mechanism & Veto-1 Dissection on 100D)**: `STDE` vs `Veto-1A STDE-Orth` vs `Veto-1B A(x)-Only` vs `Veto-1E Unshared-Subspace` vs `Householder-QR` vs `Deflated-STDE (CholQR2 + Shared Subspace)` under `Adam` and `SOAP`/`Residual-SPRING`.
5. **Fig. 3 (Second-Order Optimizer Unlock)**: Curvature/gradient cosine & loss trajectory of `L-BFGS` / `SOAP` / `Residual-SPRING` paired with `STDE` (stalling/oscillating on double-sampling noise) vs `Deflated-STDE` (rapid superlinear descent).
6. **Fig. 4 (Dimension Scaling $d = 50 \to 100 \to 500 \to 1000$)**: Confirming $O(1)$-in-$d$ probe budget stability and monotonic margin over `STDE`, `SDGD`, and `LoRFS` as dimension grows.
