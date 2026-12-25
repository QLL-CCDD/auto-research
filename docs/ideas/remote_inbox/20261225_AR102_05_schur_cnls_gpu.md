# AR102-05: SchurCNLS-GPU — Matrix-Free GPU Active-Set Semismooth Newton Solver for Large-Scale Multivariate Convex Regression

- **Topic ID**: `AR102-05` (Lane `AR102`, track `solver_rl_opt`)
- **Target Venue**: **ICML 2027 Main Track** (`run_p_accept_gate.py search-peers --venue ICML --top 10`: `mean_sim = 0.211`, `position_anchors = 0/10`, `0` G40 warnings)
- **Branch**: `remote-exp/AR102-05`
- **Experiment Directory**: `experiments/remote_20261225_AR102_05_schur_cnls_gpu`
- **Novelty Audit Verdict**: **`YELLOW`** (`0 RED`, 2 independent zero-shared-context `research` `flash` auditors including direct LaTeX/code inspection of `arXiv:2012.04862`, `2005.11588`, `2111.01348`, `2611.01744`; 20 logged Q1–Q5 union queries across 36 executed searches; 17/17 pre-2026-12 arXiv IDs G36 API-verified; zero `2612.*` citations; zero local tombstones)
- **Hard-Guard Compliance**: Pure native **FP64** exact global KKT solver (`1e-6`, FP64-immune), **single-loop / exact convex QP** (zero bilevel training, zero neural critic Hessian inversion, zero fixed low-dim linear subspace approximations), **100% non-navigation** public datasets, strictly orthogonal to all 62 active remote topics (including `AR107-06 TropMET`, `AR107-09 TriSOS`, `AR107-02..05/07`, `AR102-01..04`).

---

## 1. Problem Statement & The Undeniable $O(n^2)$ Constraint Wall

Multivariate shape-constrained convex regression (`CNLS`, Seijo & Sen 2011; Mazumder et al., *JASA* 2019, `arXiv:1509.08165`; Lin, Sun, & Toh, *MPC* 2022, `arXiv:2012.04862`) fits an exact nonparametric convex (and optionally component-wise monotone or $L$-Lipschitz) function over $n$ observations $\{(x_i, y_i)\}_{i=1}^n \subset \mathbb{R}^d \times \mathbb{R}$ by solving the strictly structured convex quadratic program:
$$\min_{\theta \in \mathbb{R}^n,\; \Xi \in \mathbb{R}^{n \times d}} \; \frac{1}{2}\|\theta - y\|_2^2 + \frac{\rho}{2}\|\Xi\|_F^2 + \sum_{j=1}^n \iota_{\mathcal{K}}(\xi_j) \quad \text{s.t.} \quad \theta_j - \theta_i + \xi_j^\top(x_i - x_j) \le 0 \;\;\forall (i,j) \in \mathcal{E},$$
where $\mathcal{E} = \{(i,j): i \neq j\}$ contains **$n(n-1)$ linear subgradient inequalities** ($\rho \ge 0$, and $\mathcal{K} \in \{\mathbb{R}^d,\; \mathbb{R}_{\ge 0}^d,\; B_2(0, L)\}$). Exact $10^{-6}$ global KKT certification (and accurate subgradient sensitivities $\xi_j$) is critical in **convex value-function / cost-to-go fitting for dynamic programming & SDDP**, **no-arbitrage convex option pricing surfaces**, **production-efficiency frontiers (StoNED/DEA)**, and **certifiable shape-constrained tabular ML**—domains where nonconvex ICNNs fail global optimality/convexity certification.

### Why Every Existing Solver Hits a Hard Memory, Fill-In, or Precision Wall at $n = 2\times 10^4\text{--}10^5$
1. **Materialized GPU/CPU QP & Conic Solvers (`Gurobi`, `MOSEK`, `CuClarabel` `2412.19027`, `cuPDQPx` `2610.38706`, `PDHCG-CQP` `2608.09159`, `HPR-QP` `2507.02470`, `cuPDLPx` `2507.14051`)**: Materializing $n(n-1)$ constraints ($10^8\text{--}10^{10}$ rows) requires $>134\text{ GB}$ CSR already at $(n,d)=(2\times 10^4, 20)$ and $>1.6\text{ TB}$ at $(10^5, 20)$ $\implies$ **instant OOM**. Even when wrapped with an outer cutting-plane oracle, active CNLS cut graphs in $d \ge 8$ form high-treewidth $d$-clique networks where direct sparse $\text{LDL}^T$ (`CuClarabel` / `cuDSS`) suffers catastrophic Cholesky fill-in, while first-order GPU PDHG (`cuPDQPx` / `PDHCG-CQP`) slows severely on unregularized ($\rho=0$) or small-$\rho$ ($\le 10^{-5}$) rank-deficient $\Xi$-Hessians at $10^{-6}$ KKT.
2. **Existing GPU Convex Regression (`Siahkamari et al., ICML 2022`, `2111.01348`)**: Stores full $n \times n$ dense slack/dual tensors in GPU VRAM ($20\text{ GB}$ per FP64 matrix at $n=5\times 10^4$, $80\text{ GB}$ at $10^5$) $\implies$ **hard OOM** at $n \gtrsim 2\times 10^4$ and $O(1/\varepsilon)$ first-order tailing.
3. **Approximate Constraint Sparsification (`Senapati & Blanchet, Nov 2026`, `2611.01744`)**: $K$-NN localized relaxation requires $K_n = \widetilde{O}(n^{\frac{2(d-1)}{2d-1}})$ neighbors theoretically ($28{,}291$ neighbors/point = $1.41\times 10^9$ constraints at $n=50\text{k}, d=10$); small-$K$ heuristics leave $10^{-2}\text{--}10^{-1}$ global convexity violations uncertified.
4. **CPU Cutting-Plane & Semismooth Newton SOTA**:
   - **Lin, Sun, & Toh (`arXiv:2012.04862`, *MPC* 2022; `2002.11410`)** introduced CPU `proxALM + SSN + CGM` and observed that $B^\top \text{Diag}(\bar{w}) B$ is $n$-block $d \times d$ block-diagonal, **but** solved the **coupled $(n+nd) \times (n+nd)$ linear system** via sparse Cholesky / QMR on CPU MATLAB without $\Xi$-Schur elimination, without cut pruning, and without GPU acceleration (~27 min at $n=10^5$ stopping at $10^{-4}$ KKT).
   - **Chen & Mazumder (`arXiv:2005.11588`, *SIOPT* 2024)** solve a dual QP requiring strictly $\rho > 0$ (divides by $\rho$) on CPU Julia to low relative objective precision ($5\times 10^{-2}$) without shape constraints $\mathcal{K}$.
   - **Bertsimas & Mundru (*INFORMS JOC* 2021)** rely on CPU `Gurobi` QP per cutting-plane round (minutes at $10^4$, hours at $10^5$ at loose tolerance $0.05$).

---

## 2. Core Method: `SchurCNLS-GPU` (Honest Attribution + Exact Mathematical Mechanics)

We explicitly build upon the outer proximal augmented Lagrangian + semismooth Newton + constraint generation (`proxALM + SSN + CGM`) framework and block-diagonal second-order sparsity of **Lin, Sun, & Toh (`2012.04862`)** and relative-inexact stopping of **`ripALM` (`2411.13267`)**, introducing **three GPU-native algebraic and algorithmic mechanisms**:

### 2.1 Exact Primal Block-Diagonal $\Xi$-Schur Elimination via Batched $d \times d$ GPU Cholesky
Over an active working set $\mathcal{S} \subseteq \mathcal{E}$ ($|\mathcal{S}| \ll n^2$), with Moreau-Yosida ALM splitting $\tilde{\Xi} = \Xi$ for separable shape constraints $\mathcal{K} \in \{\mathbb{R}^d, \mathbb{R}_{\ge 0}^d, B_2(0, L)\}$ and finite proximal parameters $\tau_\theta, \tau_\xi < \infty$ (mandatory when $\rho = 0$), the primal proxALM subproblem $\min_{\theta,\Xi} \Phi_k(\theta,\Xi)$ is $C^1$-smooth with piecewise-linear generalized Hessian over the strictly active cut set $\mathcal{J}^+ = \{e \in \mathcal{S}: \lambda_e^k + \sigma (\mathcal{A}_{\mathcal{S}}(\theta,\Xi))_e > 0\}$:
$$H = \begin{pmatrix} H_{\theta\theta} & H_{\theta\Xi} \\ H_{\theta\Xi}^\top & H_{\Xi\Xi} \end{pmatrix}, \qquad H_{\theta\theta} = \Big(1 + \frac{1}{\tau_\theta}\Big)I_n + \sigma L_{\mathcal{J}^+}, \qquad H_{\Xi\Xi} = \operatorname{block\_diag}(M_1, \dots, M_n),$$
where **no two subgradients $\xi_j, \xi_{j'}$ ($j \neq j'$) ever co-occur in the same constraint**, making every $M_j \in \mathbb{S}_{++}^d$ strictly independent and SPD:
$$M_j = \Big(\rho + \frac{1}{\tau_\xi}\Big) I_d + Q_j + \sigma \sum_{e=(i,j) \in \mathcal{J}_j^+} (x_i - x_j)(x_i - x_j)^\top \;\succ\; 0,$$
with closed-form separable Clarke Jacobian $Q_j = \sigma_{\mathcal{K}}(I_d - J_{\Pi_{\mathcal{K}}}(\xi_j + \mu_j/\sigma_{\mathcal{K}})) \succeq 0$ ($Q_j = 0$ for $\mathbb{R}^d$; diagonal $\{0,1\}$ for monotone $\mathbb{R}_{\ge 0}^d$; rank-1 ball-projection Jacobian for $L$-Lipschitz $B_2(0,L)$).

**Exact $\Xi$-Schur Reduction (Zero Fill-In, $(d+1)\times$ Smaller CG Space)**:
Factor all $n$ tiny $d \times d$ blocks $M_j = L_j L_j^\top$ simultaneously via **batched FP64 GPU Cholesky** (`torch.linalg.cholesky` on `(n, d, d)`), eliminating all $nd$ subgradient unknowns $\Delta\Xi = -H_{\Xi\Xi}^{-1}(r_\Xi + H_{\theta\Xi}^\top \Delta\theta)$ in closed form! Every SSN step reduces to an **$n \times n$ strictly positive-definite Schur-complement system**:
$$S \Delta\theta = -r_{\text{schur}}, \qquad S = H_{\theta\theta} - H_{\theta\Xi} H_{\Xi\Xi}^{-1} H_{\theta\Xi}^\top \;\succeq\; \Big(1 + \frac{1}{\tau_\theta}\Big) I_n \;\succ\; 0,$$
solved **matrix-free** on GPU without assembling $S$ (avoiding $O(n^2)$ 2-hop Schur fill-in and `cuDSS` OOM!).

### 2.2 $(d+1)$-Dimensional Exact Affine-Nullspace Deflation + Diagonal-Jacobi PCG + Moderate-$\tau$ `ripALM`
Our pre-GPU spectral audit proved that every global affine function $(\theta_i = c^\top x_i + \alpha,\; \xi_j = c)$ lies identically in $\ker(\mathcal{A}_{\mathcal{J}^+}, \mathcal{B}_{\mathcal{J}^+})$, causing $S V_{\text{aff}} = (1 + 1/\tau_\theta) V_{\text{aff}}$ on $V_{\text{aff}} = [\mathbf{1}_n, X] \in \mathbb{R}^{n \times (d+1)}$ while stiff nullspace modes sit at $\Theta(\sigma \cdot \deg_{\max})$. Standard diagonal Jacobi normalizes node degrees but cannot compress these global affine/low-frequency modes when $\sigma$ grows large!
- **Exact $(d+1)$-Dim Coarse Deflation**: Project out $V_{\text{aff}}$ via one tiny $(d+1) \times (d+1)$ SPD solve $P_{\text{def}} = V_{\text{aff}}(V_{\text{aff}}^\top S V_{\text{aff}})^{-1} V_{\text{aff}}^\top$ inside exact-diagonal Jacobi-preconditioned CG (exact $\text{diag}(S)$ computed in $O(|\mathcal{J}^+| d^2)$ via $L_j^{-1}$).
- **Relative-Inexact `ripALM` Control (`2411.13267`)**: Keep proximal weights $\tau_\theta, \tau_\xi$ moderate with relative-inexact stopping to prevent unnecessary $\sigma \to 10^5$ penalty blowup while preserving superlinear outer SSN convergence to exact $10^{-6}$ KKT.

### 2.3 IO-Aware Tiled FP64 Exact Cut-Pricing Oracle & Active-Set Pruning
- Evaluates exact global subgradient violations $V_{ij} = (\theta_j - \xi_j^\top x_j) + x_i^\top \xi_j - \theta_i$ across all $n(n-1)$ pairs in **$O(nd)$ VRAM** (zero $n \times n$ HBM materialization!) by streaming tiles $B \times B$, inserting top-$k$ maximally violated cuts per point and pruning strictly inactive zero-multiplier cuts ($\lambda_e = 0$, margin $< -\epsilon_{\text{prune}}$) to keep $|\mathcal{S}| = O(nd)$.
- **Exact Hardware & FLOP Accounting (Anti-`AR102-02` Discipline)**:
  - **SSN Setup**: $O(|\mathcal{J}^+| d^2 + n d^3)$ FLOPs ($M_j$ assembly + batched $d \times d$ Cholesky; at $n=50\text{k}, d=20$, $M_j$ VRAM $= 160\text{ MB}$ FP64, batched Cholesky $< 1\text{ ms}$ on A100).
  - **Schur-PCG Matvec**: $O(|\mathcal{J}^+| d + n d^2)$ FLOPs (strictly matrix-free).
  - **Exact Pricing Pass**: $2 n^2 d$ FLOPs. On **A100-80GB** (19.5 TFLOPS native FP64 Tensor Cores): `2.5 ms` at $(50\text{k}, 10)$, `5.1 ms` at $(50\text{k}, 20)$, `20.5 ms` at $(100\text{k}, 20)$ vs `29–118 ms` chunked HBM `DGEMM` ($4\text{--}10\times$ pricing speedup). On **RTX 4090D** (~1.15 TFLOPS FP64, ~73 TFLOPS FP32): optional FP32 tiled prefilter + **mandatory final exact FP64 certification pass** (`87 ms` at $50\text{k}, 20$) so zero $10^{-6}$ violator can be missed.
  - **Honest Bottleneck Attribution**: Because 15 rounds of even 10-line chunked `DGEMM` pricing take $< 0.5\text{ s}$ on A100, **end-to-end speedup is explicitly anchored in our $\Xi$-Schur-reduced affine-deflated SSN-PCG inner solver beating first-order `cuPDQPx` and unreduced SSN-CG at exact $10^{-6}$ KKT!**

---

## 3. Benchmarks (100% Free, Public, Non-Navigation, Statistically Sound Protocol)

> **High-$d$ Statistical Guard**: Because continuous point clouds in $d \ge 15$ place nearly 100% of samples on $\operatorname{conv}(X)$ (making unregularized $\rho=0, \mathcal{K}=\mathbb{R}^d$ interpolate noise with 0 active cuts), we enforce **unregularized ($\rho=0$) + monotone/Lipschitz CNLS at $d \le 8$**, and **$\rho \in \{10^{-5}, 10^{-3}\}$ subgradient-regularized or $L$-Lipschitz $\mathcal{K} = B_2(0, L)$ at $d \ge 10$**.

1. **Suite 1 — Ground-Truth Exact Convex Physical/Control Surfaces ($10^{-6}$ KKT & Exact Subgradient Sensitivities $\xi_i$ Critical)**:
   - **Multi-Stage Convex Value-Function / Cost-to-Go Fitting (LQ-MPC / SDDP Envelopes)**: $n \in \{2\times 10^4, 5\times 10^4, 10^5\}$, $d \in \{4, 6, 8, 12\}$ ($\rho \in \{0, 10^{-5}\}$).
   - **No-Arbitrage Black-Scholes Multi-Asset Basket Call Option Surfaces**: Provably convex & monotone in underlying strikes/prices, $n \in \{2\times 10^4, 5\times 10^4, 10^5\}$, $d \in \{4, 6, 8\}$ (evaluating exact global convexity violation & Delta/Greek subgradient accuracy).
2. **Suite 2 — Free Public Real-World Tabular / Energy / Robotics Benchmarks (Zero Paywall, 1-Line Download)**:
   - **`Combined Cycle Power Plant` (`ucimlrepo` id=294, `Siahkamari ICML'22`)**: $n = 9{,}568, d = 4$ ($\rho \in \{0, 10^{-5}\}$, convex/Lipschitz).
   - **`California Housing` (`sklearn`)**: $n = 20{,}640, d = 8$ ($\rho \in \{0, 10^{-5}\}$, Lipschitz-convex).
   - **`Diamonds` (`openml` 42225)**: $n = 53{,}940, d = 6$ ($\rho = 0$, **monotone-convex** pricing in carat/dimensions).
   - **`Gas Turbine CO & NOx` (`ucimlrepo` id=551, `Chen & Mazumder SIOPT'24`)**: $n = 36{,}733, d = 10$ ($\rho \in \{10^{-5}, 10^{-3}\}$, monotone/Lipschitz).
   - **`Sarcos` (`openml` 44976, 7-DoF Robot Arm Inverse Dynamics)**: $n = 44{,}484, d = 21$ ($\rho \in \{10^{-5}, 10^{-3}\}$, Lipschitz-convex).
   - **`Beijing Multi-Site Air-Quality` (`ucimlrepo` id=501, `Chen & Mazumder SIOPT'24`)**: $n = 50{,}000\text{--}100{,}000, d = 11$ ($\rho \in \{10^{-5}, 10^{-3}\}$).
   - **`Superconductivity` (`ucimlrepo` id=464)**: $n = 21{,}263, d = 81$ (high-$d$ $n d^3$ stress test with $\rho = 10^{-3}$).

---

## 4. Complete Baseline & Deadly Steelman Lineup (Same Hardware, Pure FP64, $10^{-6}$ Global KKT)

All GPU active-set arms share the exact same cut-pricing budget & global $n(n-1)$ FP64 KKT verifier:
1. **`Veto-1a` (`Tiled FP64 DGEMM Pricing + GPU Restarted Halpern PDHG / cuPDQPx` `2610.38706`)**: Deadliest first-order GPU steelman, tested across $\rho \in \{0, 10^{-5}, 10^{-3}\}$.
2. **`Veto-1b` (`Tiled FP64 DGEMM Pricing + CuClarabel (cuDSS)` `2412.19027` / `Clarabel` / `HiGHS`)**: Direct sparse IPM / simplex active-set master baselines.
3. **`Veto-1c` (`Tiled FP64 DGEMM Pricing + Unreduced Full n(d+1) Block-Jacobi SSN-CG`)**: Identical outer `ripALM` + active cuts, NO $\Xi$-Schur elimination & NO affine deflation (cleanly isolates Schur + deflation gain!).
4. **`Veto-1d` (`Tiled FP64 DGEMM Pricing + GPU ALM + L-BFGS`)**: Quasi-Newton GPU baseline.
5. **`B0` (Published SOTA)**: Exact CPU `Lin-Sun-Toh (2012.04862)` `CGM+proxALM`, CPU `Chen-Mazumder (2005.11588)` (on $\rho > 0$), GPU `Siahkamari (2111.01348)` ($O(n^2)$ OOM boundary), and `Senapati-Blanchet (2611.01744)` $K$-NN relaxation (reporting true global convexity violation gap).
6. **Ablations**: `w/o Affine Deflation` (pure Diagonal-Jacobi Schur-PCG), `w/o Cut Pruning`, `Chunked DGEMM vs SRAM-Tiled Pricing`, `A100 Native FP64 vs 4090D FP32-Prefilter+FP64-Cert`.

---

## 5. Pre-Registered Staged Falsification Gates

- **Stage-0a (48-Hour Kill-Gate Microscope, ≤ 0.5 GPUh on A100-80GB / 4090D, Pure FP64)**:
  1. **Exactness & Zero-Leakage Check**: Match exact `Clarabel`/`HiGHS` reference solution at $n \in \{500, 2{,}000\}$ to `< 1e-6` primal/dual/objective residual; verify exact `S V_aff = (1 + 1/tau_theta) V_aff` (`err < 1e-12`), exact $M_j$ SPD & Moreau splitting for monotone/Lipschitz, and exact global $n(n-1)$ KKT verifier (`max_viol <= 1e-6`).
  2. **Head-to-Head Steelman Duel** on `California Housing` ($n=20.6\text{k}, d=8, \rho \in \{0, 10^{-5}\}$), `Gas Turbine` ($n=36.7\text{k}, d=10, \rho=10^{-5}$), `Diamonds` ($n=53.9\text{k}, d=6$ monotone, $\rho=0$), and synthetic $d=2, n=50\text{k}, \rho=0$ (high-$\sigma$ CG stress test!) to exact **$10^{-6}$ global KKT**:
     - **Hard STOP** if `SchurCNLS-GPU` fails to beat `Veto-1a` (`Tiled DGEMM + cuPDQPx/PDHG`) by **`>= 3.0×`** end-to-end wall-clock on $\rho \in \{0, 10^{-5}\}$ (and **`>= 5.0×`** on unregularized $\rho = 0$), OR fails to beat `Veto-1c` (unreduced full-$n(d+1)$ block-Jacobi SSN-CG) by **`>= 2.0×`** end-to-end wall-clock, OR fails to beat CPU `Lin-Sun-Toh` by **`>= 20×`**, OR stalls in PCG (`> 500` CG iters/step at $\rho = 0, d = 2$).
- **Tier-1 / Confirm (≤ 8 GPUh total)**: Full scaling curves up to $n = 100{,}000$ across all Suite 1 & Suite 2 datasets (convex, monotone-convex, $L$-Lipschitz-convex), OOM boundaries for `Siahkamari`/`CuClarabel`/`Gurobi`/`cuPDQPx`, out-of-sample test MSE & subgradient accuracy vs `ICNN` and `Senapati-Blanchet` $K$-NN.
