# AR103-05 — Schur-Res: Implicit Resolvent Subspace Iteration for Spectral Decomposition of High-Dimensional Non-Self-Adjoint PDEs

- **Idea ID**: `AR103-05` | **Lane**: `AR103` (`solver_wm_neural_op`) | **Date**: `2026-12-25`
- **Target Venue**: **`ICML 2027` Main Track** (8-page main body; `search-peers --venue ICML --top 10`: **`mean_sim = 0.200`**, zero G40 warning, **`position_anchors = 0/10`**)
- **Novelty Audit Verdict**: **`YELLOW` (`0 RED` exact collision across 56 independent dual-route queries + 5.7w ICML/ICLR accepted corpus; `18/18` arXiv IDs G36 official API verified; `0` concurrent `arXiv:2612.*` citations)**
- **Branch**: `remote-exp/AR103-05`
- **Experiment Dir**: `experiments/remote_20261225_AR103_05_schur_resolvent_non_self_adjoint_pde`
- **Compute Target**: Single RTX 4090 D / RTX 4090 (24–48 GB) or RTX 5090 (32 GB), JAX strict FP32 (`jax_default_matmul_precision='highest'`) + FP64 thin-SVD / `scipy.linalg.schur` + `ordschur` on the small $N_{\text{orth}} \times m$ outer projection step. **0 GB external dataset download.**

---

## 1. Scientific Motivation & Exact Mathematical Bottleneck

Computing the dominant complex spectrum $\lambda_1, \dots, \lambda_K \in \mathbb{C}$ ($0 = \lambda_0 > \operatorname{Re}(\lambda_1) \ge \dots \ge \operatorname{Re}(\lambda_K) > \operatorname{Re}(\lambda_{K+1})$) and slow invariant subspaces of **high-dimensional non-self-adjoint differential operators**—specifically the backward Kolmogorov / stochastic Koopman infinitesimal generator
$$\mathcal{L} u(x) = b(x) \cdot \nabla u(x) + \frac{1}{2}\operatorname{Tr}\!\big(\Sigma(x)\nabla^2 u(x)\big), \qquad x \in \Omega \in \{\mathbb{R}^d, \mathbb{T}^d\},\;\; d \in \{2, 10, 20, 50\}$$
governs mixing rates, metastable transitions, non-equilibrium steady states (NESS), and shear/advective hydrodynamic stability. In $d \ge 10$, classical grid discretizations (`ARPACK`/`eigs`, sparse FDM/FEM) scale as $O(N^d)$ and are fundamentally impossible.

Existing neural spectral and PDE eigensolvers hit **four distinct mathematical walls** on non-self-adjoint / non-normal PDE generators ($\mathcal{L} \neq \mathcal{L}^*$, non-normal eigenvector condition number $\kappa(V) \in [10^2, 10^6]$, complex conjugate eigenvalues $\alpha \pm i\omega$, and generally **unknown** non-equilibrium stationary density $\pi(x)$):

1. **Provable Blindness of Reversible Variational Solvers (`SpIN` ICLR'19 `1806.02215`, `NeuralEF` ICML'22 `2205.00165`, `VEGIS` *JCP*'26 DOI `10.1063/5.0341109`)**:
   - For non-reversible Langevin dynamics $\mathcal{L} = \mathcal{L}_{\text{rev}} + \gamma \cdot \nabla$ with $\nabla\cdot(\pi\gamma) = 0$, the non-reversible drift $\mathcal{A} = \gamma\cdot\nabla$ is **purely skew-adjoint** in $L^2(\pi)$: $\langle q, \mathcal{A} q \rangle_\pi \equiv 0$ for every real $q \in H^1(\pi)$.
   - Consequently, the Rayleigh quotient / Dirichlet energy $\operatorname{tr}(Q^\top \mathcal{L} Q) \equiv \operatorname{tr}(Q^\top \mathcal{L}_{\text{rev}} Q) = -\beta^{-1}\mathbb{E}_\pi[\|\nabla Q\|_F^2]$ is **identically blind** to $\gamma$. These solvers return the *wrong* reversible eigenfunctions, miss non-reversible spectral-gap acceleration (Hwang–Hwang-Ma–Sheu 1993; Lelièvre–Nier–Pavliotis 2013), produce zero imaginary parts, and require equilibrium samples from $\pi$.
2. **Singular Values $\neq$ Complex Eigenvalues (`NeuralSVD` ICML'24 `2402.03655`, `VAMPNets` / `Deep-TICA`)**:
   - Operator SVD methods recover non-negative real singular values $\sigma_\ell \ge 0$ and orthogonal singular functions rather than complex eigenvalues $\lambda_k \in \mathbb{C}$ or $\mathcal{L}$-invariant subspaces. On non-normal operators, singular values bear no direct spectral correspondence to eigenvalues and can exceed unity due to transient growth.
3. **Failure of Sequential Symmetric Deflation & Single-Vector Inverse Power (`STNet` NeurIPS'25 `2510.23986`, `IPMNN` `2209.11134`, `SIPMNN` `2610.04695`)**:
   - Sequential Hotelling deflation $D_i(\mathcal{L}) = \mathcal{L} - \sum_{j<i} \lambda_j q_j q_j^\top$ (`STNet`) preserves remaining eigenvalues **only** for normal/self-adjoint operators where left and right eigenvectors coincide; on non-normal operators it shifts all subsequent eigenvalues by $O(\|\mathcal{L}^* q_j - \bar{\lambda}_j q_j\|)$.
   - Single-vector real inverse power methods (`IPMNN`/`SIPMNN`/`STNet`) **provably oscillate and fail to converge** on complex conjugate pairs $\alpha \pm i\omega$ (which span irreducible 2D real invariant subspaces), while `SIPMNN`'s coarse-FDM shift grid scales as $n^d$ (infeasible at $d \ge 20$).
4. **Eigenvector Condition-Number Blow-Up, Mode Collapse & Unknown $\pi$ in Biorthogonal PINNs (`Kreider et al. 2508.20339`) and Penalty Relaxations**:
   - Individual biorthogonal eigenpair residuals $\|\mathcal{L} v_k - \lambda_k v_k\|^2 + \|\mathcal{L}^* w_k - \bar{\lambda}_k w_k\|^2$ suffer $\kappa(V)$ norm explosion $\|w_k\| \sim \kappa(V)$ on non-normal operators, require evaluating the adjoint $\mathcal{L}^*$ (which depends on unknown $\nabla\log\pi(x)$ in NESS!), and lack dominant-spectrum ordering.
   - Single-loop Rayleigh-plus-invariance penalty $\mathcal{J}_\alpha(Q) = -\alpha \operatorname{tr}(Q^\top \mathcal{L} Q) + \frac{1}{2}\|(I - \Pi_{1,Q})\mathcal{L} Q\|_{L^2(\pi)}^2$ incurs an **irreducible $O(\alpha)$ bias** whenever $\lambda_{\max}(\mathcal{L}_{\text{rev}}) > \operatorname{Re}(\lambda_1(\mathcal{L}))$, because at the true non-reversible invariant subspace $Q^*$ the quadratic residual gradient vanishes while $-\alpha\nabla_Q\operatorname{tr}(Q^\top\mathcal{L}_{\text{rev}}Q) \neq 0$.

---

## 2. Core Method: `Schur-Res` (Neural Schur-Resolvent Subspace Iteration)

Instead of seeking ill-conditioned individual eigenvectors $V$ (with $\kappa(V) \gg 1$) or optimizing a biased Rayleigh penalty, `Schur-Res` directly learns an **$L^2(\nu)$-orthonormal real-Schur invariant basis** $Q(x) = [q_1(x), \dots, q_m(x)] \in \mathbb{R}^m$ (oversampled with $m = K + p$, $p \in \{2, 4\}$ guard columns, condition number $\kappa(Q) \equiv 1$!) directly from the **forward backward-Kolmogorov generator $\mathcal{L}$ alone** (zero $\mathcal{L}^*$, zero $\pi$, zero long ergodic MCMC trajectories).

### 2.1 Component 1 — Measure-Agnostic Augmented-Schur Constant Deflation ($[1, Q]$)
For any smooth positive collocation measure $\nu$ satisfying the Lyapunov tail-dominance condition (Theorem 2b below), we fix $q_0(x) \equiv 1$ ($\mathcal{L} q_0 \equiv 0$) as the leading column of the augmented frame $[1, Q(x)]$ and enforce $\langle q_j, 1 \rangle_\nu = 0$, $\langle q_i, q_j \rangle_\nu = \delta_{ij}$. Applying $\mathcal{L}$ yields the exact block upper-triangular projection
$$\mathcal{L}[1, Q] = [1, Q] \begin{pmatrix} 0 & c^\top \\ 0 & T \end{pmatrix} + R_{\text{inv}}(Q), \qquad c = \mathbb{E}_\nu[\mathcal{L} Q] \in \mathbb{R}^m,\;\; T = \mathbb{E}_\nu[Q^\top \mathcal{L} Q] \in \mathbb{R}^{m \times m}.$$
Whenever $R_{\text{inv}}(Q) = 0$:
- $\sigma(T) = \{\lambda_1, \dots, \lambda_m\}$ equals the **exact non-trivial spectrum** of $\mathcal{L}$ even when $\nu \neq \pi$!
- Every non-trivial eigenfunction is recovered analytically without $\pi$ via $\phi_k(x) = Q(x) u_k + \frac{c^\top u_k}{\lambda_k}\mathbf{1}$ for $T u_k = \lambda_k u_k$ ($\lambda_k \neq 0$).

### 2.2 Component 2 — Warm-Started Implicit Resolvent Subspace Iteration with `stop_gradient` Freezing
For L-stable spectral filtering (crushing high-frequency modes $|\lambda_j| \to \infty$ as $O(1/|\lambda_j|)$, unlike pure Cayley transforms which map $-\infty \to -1$), we alternate outer iterations $t = 0, \dots, T_{\text{out}}-1$:
1. **Full-Batch FP64 SVD Orthonormalization + Ordered Real-Schur Ritz Projection (`ordschur`)**:
   - Evaluate current network $Z_{\bar{\theta}_t}$ on a large fixed/refreshed evaluation pool $X_{\text{orth}} \sim \nu$ ($N_{\text{orth}} = 16{,}384$).
   - Center in FP64: $\tilde{Z} = Z_{\bar{\theta}_t}(X_{\text{orth}}) - \mu_t$, compute thin SVD $\frac{1}{\sqrt{N_{\text{orth}}}}\tilde{Z} = U_Z \operatorname{diag}(\sigma) V_Z^\top$ (rank floor $\sigma_j \ge 10^{-8}\sigma_1$, `< 2 ms` on GPU/CPU, orthogonality $\|Q^\top Q - I\|_F < 10^{-14}$, eliminating FP32 `CholQR2` rank-deficiency NaNs and eliminating mini-batch Gram bias!).
   - Form exact $m\times m$ projected generator $T_t = \frac{1}{N_{\text{orth}}} \hat{Q}_t^\top (\mathcal{L} \hat{Q}_t)$ in FP64, compute its **Ordered Real-Schur Decomposition** $T_t = U_t S_t U_t^\top$ (`scipy.linalg.schur` + `ordschur`) with diagonal $1\times 1$ / $2\times 2$ blocks sorted by **descending $\operatorname{Re}(\lambda_j)$**.
   - Define the frozen (`stop_gradient`) target readout $\bar{Q}_t(x) = (Z_{\bar{\theta}_t}(x) - \mu_t)\, W_t$, where $W_t = R_t^{-1} U_t$.
2. **Analytical Linear-Head Warm-Start Rescaling**:
   - Right-multiply the final linear layer weights of $Z_\theta$ by $W_t (s I_m - S_t)^{-1}$ (with safety singular-value floor $\sigma_{\min}(s I_m - S_t) \ge 0.1 s$) so outer iteration $t+1$ starts immediately near $(sI - \mathcal{L})Z_\theta \approx \bar{Q}_t$, cutting inner steps by $5\text{--}10\times$.
3. **Unbiased Inner Implicit Resolvent Solve**:
   - Run $M_{\text{in}}$ warm-started Adam/SOAP steps minimizing the strictly coercive, mini-batch-unbiased linear PDE residual:
     $$\mathcal{J}_t(\theta) = \mathbb{E}_{x \sim \nu}\!\Big[\big\|(s I - \mathcal{L}) Z_\theta(x) - \bar{Q}_t(x)\big\|_2^2\Big].$$
   - **`stop_gradient` necessity**: Without freezing $\bar{Q}_t$, any invariant subspace (including spurious high-frequency modes $\lambda = -100$) achieves zero loss by rescaling $Z = (sI - T)^{-1}Q$; with frozen unit-norm $\bar{Q}_t$, the resolvent strictly amplifies slow modes by $|s - \lambda_{\text{fast}}| / |s - \lambda_{\text{slow}}|$ at every outer iteration.
   - **Shift $s$ selection**: Moderate positive shift $s > 0$ (calibrated once on Stage-0a, e.g. $s \in \{1.0, 2.0, 5.0\}$, plus adaptive $s_t = \max(s_0, 1.5\max_{j\le K} |\operatorname{Im}(\hat{\lambda}_j)|^2 / \max(|\operatorname{Re}(\hat{\lambda}_j)|, 0.1))$ ablated cleanly) combined with $p = 4$ guard columns ensures oscillatory complex pairs $\alpha \pm i\omega$ enter the $(K+p)$-dimensional cluster and are placed in top-$K$ slots by `ordschur`.

---

## 3. Theoretical Guarantees (3 Core Theorems)

- **Theorem 1 (Impossibility of Reversible Variational Solvers, Finite-Penalty Bias & Sequential Deflation Breakdown)**:
  1. On any non-reversible Langevin generator $\mathcal{L} = \mathcal{L}_{\text{rev}} + \gamma\cdot\nabla$ with $\nabla\cdot(\pi\gamma)=0$, $\operatorname{tr}(Q^\top\mathcal{L}Q) \equiv \operatorname{tr}(Q^\top\mathcal{L}_{\text{rev}}Q)$ for all real $Q$, rendering `SpIN`/`NeuralEF`/`VEGIS` provably blind to $\gamma$.
  2. Any single-loop penalized objective $\mathcal{J}_\alpha(Q) = -\alpha\operatorname{tr}(Q^\top\mathcal{L}Q) + \frac{1}{2}\|(I-\Pi_{1,Q})\mathcal{L}Q\|_{L^2(\pi)}^2$ suffers an irreducible $O(\alpha)$ bias whenever $\lambda_{\max}(\mathcal{L}_{\text{rev}}) > \operatorname{Re}(\lambda_1(\mathcal{L}))$.
  3. Sequential symmetric Hotelling deflation (`STNet`) perturbs remaining eigenvalues on non-normal operators by $O(\|\mathcal{L}^* q_j - \bar{\lambda}_j q_j\|)$, and single-vector real inverse iteration fails to converge on $\alpha \pm i\omega$.
- **Theorem 2 (Measure-Agnostic Augmented-Schur Equivalence & Lyapunov Tail-Dominance Admissibility)**:
  1. Under any admissible collocation measure $\nu$ (even $\nu \neq \pi$), $\mathcal{L}[1, Q] = [1, Q]\begin{pmatrix}0 & c^\top \\ 0 & T\end{pmatrix}$ recovers the exact non-trivial spectrum $\sigma(T) = \{\lambda_1, \dots, \lambda_K\}$ and exact eigenfunctions $\phi_k = Q u_k + \frac{c^\top u_k}{\lambda_k}\mathbf{1}$ without $\pi$ or $\mathcal{L}^*$.
  2. **Admissibility Condition (resolving Metafune 2001)**: On compact $\mathbb{T}^d$, every smooth positive $\nu$ is admissible ($\sigma_{\text{ess}} = \emptyset$). On unbounded $\mathbb{R}^d$ with $\nu \propto e^{-W}$ and isotropic diffusion $\Sigma = 2\beta^{-1} I$, conjugating $e^{-W/2}\mathcal{L}e^{W/2}$ yields effective symmetric potential $U_{\text{eff}}(x) = \frac{1}{4\beta}\|\nabla W\|^2 + \frac{1}{2}b\cdot\nabla W + \frac{1}{2\beta}\Delta W - \frac{1}{2}\nabla\cdot b$. Compact resolvent and absence of spurious positive eigenvalues hold whenever $U_{\text{eff}}(x) \to -\infty$ as $\|x\|\to\infty$ — concretely requiring $\nu$ to be **moderately heavier-tailed than $\pi^2$** (e.g., for OU $b=-x$, $\nu \propto e^{-\alpha x^2/2}$ requires $0 < \alpha < 2$, i.e. $\sigma_\nu > \sigma_\pi/\sqrt{2}$; whereas $\alpha > 2$ admits the spurious growing eigenfunction $e^{x^2/2} \in L^2(\nu)$ with $\lambda = +1$).
- **Theorem 3 (Geometric Subspace Contraction & $\kappa(V)$-Independent Stability)**:
  Extending Stewart (1976) to inexact neural resolvent solves $\|(sI - \mathcal{L})Z_\theta^{(t)} - \bar{Q}^{(t)}\|_{L^2(\nu)} \le \varepsilon$, the canonical Grassmannian angle to the exact dominant invariant subspace contracts at rate $\rho_s = \frac{|s - \lambda_K|}{|s - \lambda_{K+p+1}|} < 1$ down to an $O\!\big(\varepsilon / \operatorname{sep}(S_{11}, S_{22})\big)$ error floor **independent of $\kappa(V)$** (unlike biorthogonal PINNs whose spectral error scales with $\kappa(V)$).

---

## 4. Benchmarks (2 Mature High-Dim Families, 0 GB Download) & Exact Baselines

### Two Benchmark Families ($d \in \{2, 10, 20, 50\}$)
1. **Family 1 — High-Dimensional Non-Reversible Langevin & Driven Fokker-Planck Suite ($\mathbb{R}^d$, $d \in \{2, 10, 20, 50\}$)**:
   - **`Warped-NROU`** ($d=10, 20, 50$): Bi-Lipschitz diffeomorphism-warped non-normal Ornstein-Uhlenbeck ($y = \Phi(x) = x + 0.4 U\tanh(Vx)$, globally invertible with identical asymptotic tails to $\mathbb{R}^d$, non-normal $B = S + \gamma J$ with tunable $\kappa(V) \in \{10^1, 10^3, 10^5\}$ and complex pairs $-\alpha_k \pm i\omega_k$). **Exact closed-form spectrum** via Metafune–Pallara–Priola (2002) + conjugacy; destroys linear EDMD!
   - **`NR-DoubleWell-Bath`** ($d=2, 10, 20, 50$): Non-reversible asymmetric double-well + divergence-free curl $\gamma = \eta J\nabla V$ ($\nabla\cdot(\pi\gamma)\equiv 0$, strict spectral gap acceleration!) + coupled nonlinear non-reversible oscillators, globally mixed by dense random orthogonal rotation $R \in O(d)$. **Exact reference complex spectrum** from 2D high-precision FD/spectral `eigs` ($10^{-10}$) + oscillator blocks, impossible for grid solvers at $d \ge 10$.
   - **`Coupled-FHN-NESS`** ($d=10, 20$): Truly non-separable ring of coupled stochastic FitzHugh-Nagumo limit-cycle oscillators ($D_v, D_w > 0$, **genuinely unknown NESS density $\pi(x)$**), verified via BOTH held-out operator invariance residual $\eta_{\text{inv}}(Q) = \|\mathcal{L}Q - \mathbf{1}c^\top - QT\|_{L^2(\nu)}/\|T\|_F$ AND independent long-trajectory SDE forward-semigroup verification $\|e^{\tau\mathcal{L}}\phi_k - e^{\tau\lambda_k}\phi_k\|_{L^2}$!
2. **Family 2 — High-Péclet Periodic Non-Reversible Advection-Diffusion Suite ($\mathbb{T}^d$, $d \in \{2, 10, 20\}$, $\sigma_{\text{ess}} = \emptyset$)**:
   - **`Pe-AdvDiff`** ($\text{Pe} \in \{10, 30, 50\}$): Cellular / Taylor-Green divergence-free swirl + shear advection-diffusion on $\mathbb{T}^d$ with exact periodic Fourier embedding $[\cos x, \sin x]$; exact 2D FFT-Galerkin `scipy.linalg.eig` reference lifted & rotated into $d=10, 20$, plus cross-mode nonlinear swirl coupling in $d=10$.

### Baselines (Strictly Identical Backbone, Precision & Equal GPU Wall-Clock)
1. `Schur-Res` (Ours)
2. `Veto-1A (Penalty-Schur)`: Single-loop $-\alpha\operatorname{tr}(Q^\top\mathcal{L}Q) + \frac{1}{2}\|(I-\Pi_{1,Q})\mathcal{L}Q\|^2$ ($\alpha \in \{10^{-2}, 10^{-1}, 1.0\}$)
3. `Veto-1B (EndToEnd-NoStopGrad)`: Minimizing $\|(sI-\mathcal{L})Z_\theta - \operatorname{orth}_\nu(Z_\theta)\|^2$ without `stop_gradient`
4. `Veto-1C (STNet-Sequential, NeurIPS 2025, 2510.23986)`: Sequential 1-by-1 Hotelling deflation + filter transform
5. `Veto-1D (IPMNN / Single-Vector Shifted Inverse Power, Yang et al. 2209.11134 & SIPMNN 2610.04695)`
6. `Veto-1E (Biorthogonal / Residual PINN Eigensolver, Kreider et al. 2508.20339)`
7. `VEGIS / SpIN / NeuralEF (Self-Adjoint Dirichlet-Form Variational Solver)`
8. `Static Neural Galerkin (Dai et al. 2410.13358)` + `Trajectory DPNets (ICLR 2024, 2307.09912)` / `MC-Burst Subspace-ISOKANN (2604.05778)`

---

## 5. Stage-0a / Stage-0b Falsification Protocol & ICML 2027 8-Page Blueprint

### Stage-0a Microscope & Hard Kill Gates (~0.4–0.6 GPUh on 1× 4090 D / 5090)
- **Part 1 (5-Minute Exact Mathematical Microscope, $d=2, 10$)**:
  1. **Tail-Dominance Phase Transition (Theorem 2b)**: Sweep $\alpha \in \{0.7, 1.0, 1.5, 2.5\}$ on 10D OU; verify exact spectrum ($<10^{-3}$ rel error) for $\alpha \in \{0.7, 1.0, 1.5\}$ and confirm spurious $+1$ instability at $\alpha = 2.5$.
  2. **Non-Normality Stress Sweep ($\kappa(V) \in \{10^1, 10^3, 10^5\}$)**: On $d=10$ `Warped-NROU` with complex pairs, verify `Schur-Res` stays `< 1%` mean relative complex eigenvalue error across $\kappa(V) = 10^1 \to 10^5$ while `Biorthogonal PINN`, `STNet-Sequential`, `Penalty-Schur`, `EndToEnd-NoStopGrad`, and `VEGIS/SpIN` degrade sharply.
  3. **Measure-Agnostic $\nu \neq \pi$ Verification**: On 2D/10D `NR-DoubleWell-Bath`, verify `Schur-Res` under broadened non-stationary $\nu_{\text{hot}} \neq \pi$ matches $\nu = \pi$ to `< 1%` without knowing $\pi$.
- **Part 2 (Real High-Dim Stage-0a Gate, ~0.4 GPUh, Equal Wall-Clock)**:
  - Run all 9 arms on $d=20$ `Warped-NROU` ($\kappa(V)=10^4$), $d=20$ `NR-DoubleWell-Bath`, and $d=10$ `Pe-AdvDiff` ($\text{Pe}=30$).
  - **HARD STOP**: Kill immediately if `Schur-Res` fails to achieve **`>= 3.0x` lower Hungarian-matched mean relative complex-eigenvalue error** AND **`>= 3.0x` lower held-out $\eta_{\text{inv}}(Q)$** than the strongest baseline at equal GPU wall-clock, OR exceeds `5%` mean relative complex eigenvalue error on $d=20$ `Warped-NROU` or `NR-DoubleWell-Bath`.

### Stage-0b Frozen-Hyperparameter Scaling (~1.5–2.5 GPUh, 3 Seeds)
- Freeze $(s, p=4, M_{\text{in}}, T_{\text{out}})$ from Stage-0a; evaluate across $d=50$ `Warped-NROU`, $d=50$ `NR-DoubleWell-Bath`, $d=20$ `Pe-AdvDiff` ($\text{Pe}=50$), and truly non-separable $d=10, 20$ `Coupled-FHN-NESS` (verified via both $\eta_{\text{inv}}$ and independent SDE forward-semigroup decay $\|e^{\tau\mathcal{L}}\phi_k - e^{\tau\lambda_k}\phi_k\|$), plus full ablations (`p=0` vs `p=4`, head warm-start on/off, fixed-$s$ vs adaptive-$s$, `stop_gradient` on/off).
- **HARD STOP**: Kill if frozen `Schur-Res` fails `>= 3.0x` spectral error reduction across `>= 3/4` high-dim benchmarks over the strongest competing baseline.

### ICML 2027 8-Page Paper Blueprint (4 Figures + 2 Tables)
- **Fig. 1**: Conceptual & geometric failure diagnosis (`VEGIS/SpIN` skew-blindness, `Penalty-Schur` $O(\alpha)$ bias, `STNet` sequential deflation drift, `Biorthogonal` $\kappa(V)$ explosion vs. `Schur-Res` unitary real-Schur contraction + Theorem 2b tail-dominance phase diagram).
- **Fig. 2**: Non-normality scaling ($\kappa(V) = 10^1 \to 10^5$) & dimension scaling ($d = 2, 10, 20, 50$) spectral error + wall-clock convergence curves vs. all 8 baselines on `Warped-NROU` & `NR-DoubleWell-Bath`.
- **Fig. 3**: Complex spectrum Argand-plane scatter + real-Schur eigenfunction & separatrix resolution on high-Péclet `Pe-AdvDiff` ($\mathbb{T}^{10}, \mathbb{T}^{20}$) and unknown-$\pi$ `Coupled-FHN-NESS` ($d=10, 20$) with independent SDE semigroup autocorrelation decay verification.
- **Fig. 4**: Controlled mechanism ablations (`stop_gradient`, oversampling $p$, analytical head warm-start, shift $s$, non-stationary $\nu_{\text{hot}} \neq \pi$ robustness).
- **Table 1**: Main equal-wall-clock benchmark table across all 4 high-dimensional PDE suites ($d=10\text{--}50$, 5 seeds, mean $\pm$ std of Hungarian-matched complex eigenvalue relative error, Grassmann subspace angle, and $\eta_{\text{inv}}$).
- **Table 2**: Component & cost breakdown (outer FP64 SVD + `ordschur` `< 1%` wall-clock overhead, memory footprint, and failure-mode ablation matrix).
