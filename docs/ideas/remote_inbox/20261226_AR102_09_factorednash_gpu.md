# FactoredNash-GPU: Second-Order Woodbury-Danskin Policy Iteration and Batched SPD-Schur Interior-Point Solvers for Zero-Sum Markov Games and Coupled Robust MDPs

- **Topic ID**: `AR102-09`
- **Lane**: `AR102` (`solver_rl_opt`)
- **Target Venue**: **ICML 2027 Main Track** (`track=main`, `8` pages main body)
- **Claim Type**: `method` (Native-FP64 Matrix-Free Second-Order GPU Solver)
- **Status**: `scoping` (0-GPU dual zero-shared-context novelty audit `YELLOW / 0 RED` across 71,674 accepted papers + live arXiv; `32/32` G36 arXiv API verified pre-2026-12; `ICML 2026 mean_sim = 0.258`, `0/10 position`; 0-GPU FP64 mathematical & steelman prototypes verified on `g2`)

---

## Abstract

Computing high-accuracy Nash equilibria of large-scale low-rank factored two-player zero-sum Markov games (exact and KL-regularized) and optimal policies of coupled non-rectangular $r$-rectangular robust Markov decision processes (RMDPs) faces an $O(|S|^3)$ dense tabular policy-iteration memory wall, $O(1/(1-\gamma))$ first-order value-iteration and Anderson-acceleration stalling on slow-mixing chains as $\gamma$ approaches $1$, Filar-Tolwinski cycling under naive simultaneous policy updates, and $O(1/\varepsilon)$ inner extragradient or optimistic multiplicative-weights (`OMWU`) breakdown on unregularized matrix games. We present **`FactoredNash-GPU`**, a native-FP64 matrix-free GPU second-order solver combining three mechanisms: (1) exact $r$-dimensional Woodbury-Danskin compression of the minimax Bellman fixed point whose generalized Jacobian assembles via a single compute-bound FP64 Tensor-Core `DGEMM` and solves an $r \times r$ linear system (supporting both dense and action-factored transition representations); (2) a dual-monotone hybrid safeguard pairing simultaneous Woodbury-Newton trial steps with exact Factored Hoffman-Karp monotone updates (using classical single-player Woodbury policy iteration as an inner best-response subroutine), provably eliminating Filar-Tolwinski cycling while preserving local quadratic convergence under equilibrium strict complementarity or KL regularization; and (3) a Charnes-shifted batched strictly-SPD Schur-complement Mehrotra interior-point solver with closed-form strictly-interior zero-residual initialization and scale-aware Cholesky regularization across thousands of simultaneous stage games, paired with exact batched GPU factor-ball projections for TV/$L_1$, $L_2$, and KL $r$-rectangular RMDPs. Across structured slow-mixing factored zero-sum Markov games and coupled $r$-rectangular RMDPs up to $|S|=65{,}536$ states, `FactoredNash-GPU` attains $10^{-10}\text{--}10^{-12}$ Bellman and exploitability accuracy while delineating exact crossover regimes against Anderson acceleration on rapid-mixing chains and batched `OMWU` at loose tolerances.

---

## 1. Problem Formulation & Why Existing Solvers Fail

### 1.1 Two Unified Minimax / Coupled-Adversarial Problem Classes

We target two canonical infinite-horizon discounted ($\gamma \in [0.99, 0.9995]$) dynamic-programming fixed-point problems with **low-rank transition factorization** (explicitly distinct from Dynamic Bayesian Network state-variable factored MDPs `arXiv:2508.00707`):

1. **Class 1 — Large-Scale Low-Rank Factored Two-Player Zero-Sum Markov Games ($\tau = 0$ Exact & $\tau > 0$ KL-Regularized)**:
   Given finite state space $S$, action sets $A, B$, rewards $R \in \mathbb{R}^{|S|\times A\times B}$, and exact or nonnegative row-stochastic factored transition kernel $P(s' \mid s, a, b) = \phi(s, a, b)^\top \psi(s')$ ($\Phi \in \mathbb{R}^{|S|AB \times r}$, $\Psi \in \mathbb{R}^{|S| \times r}$ with $r \ll |S|$), find the unique Nash value vector $v^* \in \mathbb{R}^{|S|}$ and stationary equilibrium policies $(\pi^*, \mu^*)$ satisfying for every state $s \in S$:
   $$v_s^* = \max_{x \in \Delta_A} \min_{y \in \Delta_B} \Big[ x^\top \big( R_s + \gamma (\Phi \Psi^\top v^*)_s \big) y - \tau \operatorname{KL}(x \| x_0) + \tau \operatorname{KL}(y \| y_0) \Big].$$
   To avoid the $O(|S| A B r)$ VRAM wall at large action spaces ($64\text{ GiB}$ at $|S|=16384, A=B=64, r=128$; $256\text{ GiB}$ at $|S|=65536$), `FactoredNash-GPU` supports both general dense $\Phi$ and **action-factored / additive representations** $\phi(s,a,b) = \phi^{(A)}(s,a) + \phi^{(B)}(s,b)$ (reducing VRAM by $32\times$, from $256\text{ GiB} \to 8.0\text{ GiB}$, and cutting payoff-synthesis HBM traffic by $16\times\text{--}32\times$).

2. **Class 2 — Large-Scale Coupled Non-Rectangular $r$-Rectangular Robust MDPs (`Goyal & Grand-Clément`, *Math. OR* 2023 / `arXiv:1811.00215`)**:
   Given nonnegative factor loadings $\Phi \in \mathbb{R}_+^{|S|A \times r}$ ($\phi(s,a) \in \Delta_r$, strictly $\Phi \ge 0$) and $r$ shared factor transition distributions $q_k \in \mathcal{U}_k \subset \Delta_{|S|}$ ($k = 1, \dots, r$) bounded by TV/$L_1$, $L_2$, or KL divergence balls around nominal factors $\bar{q}_k$, the transition uncertainty couples **all** $|S|$ states simultaneously through $P(s'|s,a) = \sum_{k=1}^r \phi_k(s,a) q_k(s')$ (breaking both $(s,a)$- and $s$-rectangularity). By `arXiv:1811.00215`, the worst-case robust transition kernel $P^*(v) = \Phi Q^*(v)^\top$ is **natively exact rank-$r$** with zero approximation error:
   $$v_s^* = \max_{a \in A} \Big( R_{s,a} + \gamma \phi(s,a)^\top w^* \Big), \qquad w_k^* = \min_{q_k \in \mathcal{U}_k} q_k^\top v^* \quad (k = 1, \dots, r).$$

### 1.2 Quantitative Failure Modes of Existing Solvers & Prior-Art Boundaries

| Solver Family | Pre-2026-12 Prior Art | Exact Failure Mode / Boundary vs. `FactoredNash-GPU` |
| :--- | :--- | :--- |
| **Dense Tabular Markov-Game PI** | `RCPI` (`2508.06661`), `Winnicki & Srikant` (`2303.09716`), `Bertsekas` (`2107.10406`), `Symmetric PI` (`2610.39328`) | Forms dense $|S|\times |S|$ linear systems ($O(|S|^2)$ RAM $= 8.6\text{ GB}$ at $|S|=32768$, OOM at $|S|=100\text{k}$; $O(|S|^3)$ FLOPs/iter) and solves stage LPs sequentially on CPU; naive Filar-Tolwinski cycles indefinitely (`2508.06661`). |
| **Single-Player Woodbury-PI** | Classical linear/factored MDP evaluation (explicitly conceded prior art) | Applies only to single-player $\max$ MDPs (unconditionally monotone Howard PI). Fails on two-player minimax saddles (cycling) and coupled $r$-rectangular adversaries; we embed single-player Woodbury-PI **strictly as an inner subroutine** inside our Factored Hoffman-Karp safeguard. |
| **First-Order VI & Robust MDP FOMs** | `Goyal & Grand-Clément` (`1811.00215`), `Grand-Clément & Kroer` (`2005.05434`), `2104.10677`, `2611.06672`, `2604.21177` | Converge at slow $O(\frac{1}{1-\gamma}\log(1/\varepsilon))$ rate; stall completely at $\gamma \in \{0.999, 0.9995\}$. General non-rectangular PSD lacks subgradient dominance (`2604.21177`). |
| **Anderson Acceleration (`AA-m`)** | `Geist & Scherrer` (`1809.09501`) — **`Veto-1b` Steelman** | Matches/beats Newton on **rapid-mixing dense chains** with few slow eigenvalues, but stalls on **slow-mixing / metastable / inventory / queueing chains** where $\ge m$ eigenvalues approach $1$ ($m \ll r$) at $\gamma \ge 0.999$. |
| **First-Order Optimistic / Extragradient** | `Cen et al.` (`2210.01050`), `Yang & Ma` (`2209.12430`), `2510.13060`, `2605.13025` — **`Veto-1c` Steelman** | Fast at loose accuracy ($\varepsilon \approx 10^{-2}$), but stalls at $O(1/T)$ for unregularized games; at $\gamma = 0.999$, inner error $\delta$ amplifies by $\frac{1}{1-\gamma} = 1000\times$, preventing $10^{-6}\text{--}10^{-10}$ equilibrium certification. |
| **Static Second-Order Game Solver** | `DR-SSN` (`2512.12910`, ICML 2026 `jn7gGAya5h`) | Solves a **single static** normal-form matrix game via Douglas-Rachford SSN; no multi-state Bellman fixed point, no Woodbury compression, no GPU batching. |
| **GPU LP / Batched QP / MCP Solvers** | `cuPDLPx` (`2507.14051`, `2603.03150`), `CuPIQP` (`2610.41021`), `SPO-GPU` (`2611.34590`), `MCP.jl` (`2608.00959`), `1802.08557`, `2602.05179` (ICLR 2026) | Simultaneous zero-sum MGs are non-LP minimax fixed points; `cuPDLPx` stalls at high precision (`2603.03150`); general batched QP/MCP solvers do not exploit Charnes positivity-shift SPD reduction or outer Woodbury-Danskin Newton; `2602.05179` targets integer combinatorial SAA recourse. |

---

## 2. Method: `FactoredNash-GPU`

### Mechanism 1: Exact $r$-Dimensional Woodbury-Danskin Bellman Compression & Honest A100 Roofline

For any exact or nonnegative row-stochastic factored kernel $P = \Phi \Psi^\top$ (and strictly $\Phi \ge 0$ for $r$-rectangular RMDPs), the $|S|$-dimensional Bellman fixed point compresses with **zero approximation error** into $w \in \mathbb{R}^r$:
- **Zero-Sum Markov Games**: define $v_s(w) := \operatorname{val}_\tau(R_s + \gamma (\Phi w)_s)$ and reduced residual $F(w) := w - \Psi^\top v(w) = 0$.
- **$r$-Rectangular Robust MDPs**: define $v_s(w) := \max_a (R_{s,a} + \gamma \phi(s,a)^\top w)$, worst-case factor distributions $Q^*(v) = [q_1^*(v), \dots, q_r^*(v)]^\top \in \mathbb{R}^{r \times |S|}$, and reduced residual $F(w) := w - Q^*(v(w)) v(w) = 0$.

**Theorem 1 (Exact Woodbury-Danskin Jacobian & Differentiability Regimes)**:
1. Under either (a) KL regularization $\tau > 0$ (strictly unique inner saddle $(\pi_s^*, \mu_s^*)$ everywhere) or (b) $\tau = 0$ with unique primal-dual optimal strategies satisfying strict complementarity at every state $s$ (respectively unique optimal actions and smooth interior KL/$L_2$ factor projections for RMDPs), $F(w)$ is **Fréchet differentiable** in a neighborhood of $w$ and its **exact Fréchet Jacobian** is:
   $$J_F(w) = I_r - \gamma \Psi^\top \Phi_{\pi^*(w), \mu^*(w)} \in \mathbb{R}^{r \times r} \quad (\text{MGs}), \qquad J_F(w) = I_r - \gamma Q^*(v(w)) \Phi_{\pi^*(w)} \in \mathbb{R}^{r \times r} \quad (\text{RMDPs}).$$
   By Danskin's envelope theorem, derivatives of $(\pi^*, \mu^*)$ and $Q^*(v)$ vanish identically along feasible tangent directions.
2. At degenerate $\tau = 0$ equilibria or polyhedral TV/$L_1$ vertices with ties, $F(w)$ is semismooth and $J_F(w)$ evaluated at the Charnes-IPM analytic center $(\pi_{\text{ac}}^*, \mu_{\text{ac}}^*)$ serves as a generalized Jacobian selection (safeguarded by Mechanism 2 whenever degeneracy degrades Newton decrease).
3. **Exact Linear-Algebraic Parity**: By Sylvester's determinant identity, $\det(I_r - \gamma \Psi^\top \Phi_{\pi,\mu}) = \det(I_{|S|} - \gamma P_{\pi,\mu}) \ne 0$, so solving $J_F(w)\Delta w = -F(w)$ in $O(r^3)$ is algebraically identical to a full $|S|\times |S|$ Newton/policy-iteration step without ever forming an $|S|\times |S|$ matrix.
4. **Honest A100-80GB FP64 Roofline**: Assembling $\Psi^\top \Phi_{\pi^*,\mu^*}$ ($(r \times |S|) \cdot (|S| \times r)$) is a genuine compute-bound FP64 Tensor-Core **`DGEMM`** (arithmetic intensity $\approx r/8$, exceeding A100's $9.56\text{ FLOP/B}$ DMMA ridge point for $r \ge 80$), whereas payoff synthesis $\Phi w$ is HBM bandwidth-bound **`DGEMV`** (`0.25 FLOP/B`), explicitly mitigated via action-factored $\Phi(s,a,b) = \Phi^{(A)}(s,a) + \Phi^{(B)}(s,b)$ where applicable.

### Mechanism 2: Dual-Monotone Hybrid Safeguard (Cached Woodbury-Newton + Factored Hoffman-Karp)

Naive simultaneous Newton / Filar-Tolwinski policy iteration cycles indefinitely on certain zero-sum Markov games (`arXiv:2508.06661`), and naive merit-only switching to Hoffman-Karp can still oscillate if an accepted Newton step worsens $v^{\pi_k}$ while lowering $\|F(w)\|$. `FactoredNash-GPU` resolves both flaws via a **Dual-Monotone Hybrid Safeguard**:
- Maintain both the best reduced residual $F_{\text{best}}$ and a strictly monotone Hoffman-Karp anchor $(\pi_{\text{hk}}, w_{\text{hk}}, v_{\text{hk}})$ where $v_{\text{hk}} = \min_\mu v^{\pi_{\text{hk}}, \mu}$.
- **Fast Trial Path (Cached Evaluation)**: Compute $w_{\text{try}} = w_k + J_F(w_k)^{-1}(-F(w_k))$ (subject to $\kappa(J_F) \le \kappa_{\max}$) and evaluate $(g(w_{\text{try}}), v_{\text{try}}, \pi_{\text{try}}, \mu_{\text{try}})$ **once**. If $\|F(w_{\text{try}})\|_\infty \le \theta F_{\text{best}}$ ($\theta = 0.90$), accept $w_{k+1} = w_{\text{try}}$, **reuse** the cached evaluation directly on iteration $k+1$ (zero redundant stage-game solves!), and set $F_{\text{best}} \leftarrow \min(F_{\text{best}}, \|F(w_{\text{try}})\|_\infty)$.
- **Guaranteed Monotone Fallback (Factored Hoffman-Karp)**: Whenever Newton fails sufficient decrease or $J_F$ is ill-conditioned, compute Player 2's exact best response $v^{\pi_k} = \min_\mu v^{\pi_k, \mu}$ in $O(|S|ABr + |S|Br + |S|r^2 + r^3)$ via classical single-player Woodbury-PI; promote $(\pi_k, v^{\pi_k})$ to the anchor only if $v^{\pi_k} \ge v_{\text{hk}}$ componentwise, then take one exact Factored Hoffman-Karp policy improvement step from $\pi_{\text{hk}}$.
- **Theorem 2 (Global Convergence + Local Quadratic Rate)**: For any exact or nonnegative row-stochastic factored zero-sum Markov game, every accepted Newton step contracts $F_{\text{best}}$ by $\theta < 1$ and every HK fallback contracts $\|v^* - v_{\text{hk}}\|_\infty$ strictly by $\gamma < 1$, yielding global convergence from any initialization (zero cycling) while attaining local quadratic convergence whenever strict complementarity or $\tau > 0$ holds.

### Mechanism 3: Charnes-Shifted Batched Strictly-SPD Schur-Complement Mehrotra IPM & GPU Factor-Ball Oracles

To solve $|S| \in [1024, 65536]$ simultaneous $A \times B$ exact ($\tau = 0$) zero-sum matrix games to $10^{-11}\text{--}10^{-12}$ duality gap in native FP64:
1. **Per-State Affine Normalization & Constant-Game Fast-Path**: If $\operatorname{span}(M_s) = \max M_s - \min M_s \le 10^{-12}$, exit immediately with uniform $(\mathbf{1}/A, \mathbf{1}/B)$ and $v_s = m_{\min,s}$. Otherwise normalize $\widetilde{M}_s = 1 + (M_s - m_{\min,s})/\operatorname{span}(M_s) \in [1, 2]^{A\times B}$, guaranteeing game value $\tilde{v}_s^* \in [1, 2]$ and bounded conditioning; transpose whenever $A < B$ so the reduced Schur dimension is always $d_{\min} = \min(A, B)$.
2. **Charnes Positivity-Shift Elimination & Closed-Form Strictly-Interior Start**: Setting $\tilde{x} = x/\tilde{v}, \tilde{y} = y/\tilde{v}$ eliminates the scalar game value and simplex equality constraints completely:
   $$\min_{\tilde{x}, s \ge 0} \mathbf{1}_A^\top \tilde{x} \;\text{ s.t. }\; \widetilde{M}_s^\top \tilde{x} - s = \mathbf{1}_B, \qquad \max_{\tilde{y}, z \ge 0} \mathbf{1}_B^\top \tilde{y} \;\text{ s.t. }\; \widetilde{M}_s \tilde{y} + z = \mathbf{1}_A.$$
   Initializing $\tilde{x}_0 = \frac{1.3}{A}\mathbf{1}_A, \tilde{y}_0 = \frac{0.35}{B}\mathbf{1}_B$ yields $s_0 = \widetilde{M}_s^\top \tilde{x}_0 - \mathbf{1}_B \in [0.3, 1.6]$ and $z_0 = \mathbf{1}_A - \widetilde{M}_s \tilde{y}_0 \in [0.3, 0.65]$ — an **exact, closed-form, strictly-interior, zero-residual ($r_p = 0, r_d = 0$) starting point** for every state!
3. **Unconditionally SPD Schur Complement + Scale-Aware FP64 Ridge**: Eliminating $(\Delta \tilde{x}, \Delta s, \Delta z)$ yields a strictly SPD $d_{\min} \times d_{\min}$ normal equation at every Mehrotra predictor-corrector step (reusing the same Cholesky factor $L_s$ for predictor and corrector):
   $$H_s = \widetilde{M}_s^\top \operatorname{diag}(\tilde{x}_s / z_s) \widetilde{M}_s + \operatorname{diag}(s_s / \tilde{y}_s) + \max\!\big(10^{-12}, 10^{-13}\max_j (H_s)_{jj}\big)\, I_{d_{\min}} \succ 0.$$
   The scale-aware relative ridge ($500\times$ above FP64 ulp) prevents Cholesky breakdown even on rank-1 identical-column or duplicate-row games (where fixed $10^{-12}$ fails when $\tilde{x}/z \sim 10^{13}$). Termination checks the **unnormalized** Nash duality gap $\operatorname{span}(M_s) \cdot (\max_i (\widetilde{M}_s \hat{y})_i - \min_j (\widetilde{M}_s^\top \hat{x})_j) \le \varepsilon_{\text{stage}}$, masking converged states out of active batches.
4. **Hybrid GPU Dispatch (SMEM vs. cuBLAS/cuSOLVER)**: For $d_{\min} \le 32$, each game fits in `5–20 KB` of A100 shared memory (`164 KB/SM` max), enabling a single fused SMEM-resident Triton/CUDA Mehrotra kernel with zero inter-iteration HBM traffic; for $d_{\min} \ge 64$ (`~66–70 KB/game`), dispatch automatically switches to batched cuBLAS FP64 `bmm` + cuSOLVER `cholesky` (head-to-head crossover ablated explicitly in Stage-0a).
5. **Coupled $r$-Rectangular RMDP Factor-Ball Oracles**: Exact batched GPU water-filling for TV/$L_1$ ($O(r|S|\log|S|)$ via one shared sort of $v$), batched 1D Newton/bisection for KL and $\chi^2$ ($O(r|S|K_{\text{1D}})$), and batched dual simplex-ball bisection for $L_2$ ($O(r|S|\log|S| \cdot K_{\text{1D}})$).

---

## 3. 0-GPU FP64 Verification Already Completed on `g2` (0.00 GPUh)

Every algebraic and numerical mechanism was verified in native FP64 on `g2` before requesting GPU time:

1. **Batched Charnes SPD-Schur Mehrotra IPM vs. `Veto-1c` Batched `OMWU` (`scale = 100`)**:
   - `512 × (16×16)`: `Charnes-IPM` achieves **`med_gap = 5.99e-12`**, `p99 = 5.85e-10`, `max_gap = 5.12e-9` (`0.336s` on 1 CPU core) vs. `OMWU (1000 iters)` stalling at `med_gap = 30.2`, `max_gap = 118.0` (`avg max_gap = 5.66`, `0.725s`).
   - `256 × (32×32)`: `Charnes-IPM` achieves **`med_gap = 9.26e-12`**, `max_gap = 3.02e-9`; `64 × (64×64)`: `med_gap = 3.31e-10`, `max_gap = 7.11e-9`.
   - **Degenerate Stress Test** (constant `span=0`, 8 identical columns, 8 identical rows, duplicate row+col): **`DEGENERATE_STRESS_OK`**, `0` Cholesky failures, `gaps = [0.0, 2.60e-13, 8.56e-12, 8.13e-12]` (`max_gap = 8.56e-12`).
2. **Structured Slow-Mixing Exact ($\tau=0$) Factored Zero-Sum Markov Game (`|S|=512, A=B=8, r=64`)**:
   - $\gamma = 0.99$: `VI (cap 120)` stalls at `2.61e-1` (`9.35s`); `AA-10 (cap 120)` stalls at `5.66e-7` (`10.39s`); `AA-25 (cap 120)` reaches `2.31e-9` (`11.05s`) vs. **Dual-Monotone Cached `FactoredNash-GPU`**: **`6` iters (`8` total stage evals, `hk_fb=1`)**, **`res = 3.41e-13`** (`full_|S|_res = 4.50e-12`), **`0.670s`** (**`15.5×` faster than `AA-10`**, **`16.5×` faster than `AA-25`**).
   - $\gamma = 0.999$: `VI` stalls at `7.69e-1` (`8.35s`); `AA-10` stalls at `2.70e-4` (`11.52s`); `AA-25` reaches `3.61e-9` (`8.85s`) vs. **Dual-Monotone Cached `FactoredNash-GPU`**: **`6` iters (`8` total stage evals, `hk_fb=1`)**, **`res = 4.55e-13`** (`full_|S|_res = 4.66e-12`), **`0.905s`** (**`12.7×` faster than `AA-10`**, **`9.8×` faster than `AA-25`** while 4–9 orders more accurate!).
   - Sparse discrete-reward anti-cycling stress (25 games, $\gamma=0.99$): `25/25` solved to `< 1e-10` (`max_iters = 8`, zero cycling).
3. **Coupled $r$-Rectangular Robust MDPs (KL & TV/$L_1$ Balls, `|S|=2048, |A|=12, r=96..128`)**:
   - **KL ball** ($r=96, \gamma=0.9995$): `VI` fails (`6.37e-1`); `AA-10` stalls (`1.45e-7`); `AA-25` reaches `1.91e-9` (`11.96s`) vs. **`Woodbury-SSN`**: **`6` iters**, **`res = 4.55e-13`**, **`0.167s`** (**`71.7×` faster than `AA-25`**!).
   - **Structured Slow-Mixing TV/$L_1$ ball** ($r=128, \gamma=0.9995$): `VI` stalls (`3.26e-1`, `4.29s`); `AA-10` stalls (`2.73e-9`, `3.90s`); `AA-25/50` take `42–43` iters (`7.38e-10`, `0.536s`) vs. **`Woodbury-SSN`**: **`6` iters**, **`res = 4.55e-13`**, **`0.175s`** (`22.3×` vs `AA-10`, `3.1×` uncach. / `~6×` cached vs `AA-25/50`), with exact dense $|S|\times|S|$ policy-eval parity `max_diff = 1.48e-10`.

---

## 4. Steelman Baseline Matrix (`Veto-1a`–`Veto-1f`) & Public Non-Spatial Benchmarks

### 4.1 Complete 6-Arm Steelman & Ablation Protocol (Identical A100-80GB FP64 Hardware & Stopping Criteria)
- **`Veto-1a` (Reduced-Space Value Iteration)**: 15-line PyTorch FP64 exact VI in $w \in \mathbb{R}^r$.
- **`Veto-1b` (Anderson Acceleration `AA-10`, `AA-25`, `AA-50`, `arXiv:1809.09501`)**: 25-line PyTorch FP64 reduced-space AA tested on **both** rapid-mixing dense Garnet (honest regime where `AA-m` ties/wins!) and slow-mixing/metastable/inventory/queueing chains (where `FactoredNash-GPU` dominates).
- **`Veto-1c` (Batched `OMWU` / Optimistic Extragradient & Inexact `OMWU-VI`, `2210.01050`, `2209.12430`)**: 20-line PyTorch FP64 first-order baseline swept across $\varepsilon \in \{10^{-2}, 10^{-4}, 10^{-6}, 10^{-8}, 10^{-10}\}$ to expose the exact loose-vs-tight tolerance crossover.
- **`Veto-1d` (Unfused PyTorch `bmm+cholesky` Charnes-IPM vs. Fused SMEM Charnes-IPM + Batched `DR-SSN` `2512.12910`)**: Isolates the exact SMEM $B \le 32$ vs. cuBLAS $B \ge 64$ hardware crossover and benchmarks per-state matrix solves against batched Douglas-Rachford SSN.
- **`Veto-1e` (CPU `HiGHS`/`Clarabel` Per-State LP & Dense Tabular `RCPI` `2508.06661`)**: Exactness oracle at $|S| \le 1024$; documents the $O(|S|^3)$ OOM/timeout wall at $|S| \ge 8192$.
- **`Veto-1f` (General GPU Batched QP / LP Solvers)**: `CuPIQP` (`2610.41021`) / `cuPDLPx` (`2507.14051`) on single-controller / RMDP LP reductions.

### 4.2 Auth-Free Public Benchmarks (Strictly Zero Spatial-Routing Benchmarks)
- **Suite 1 (Factored Zero-Sum Markov Games, $\tau \in \{0, 0.05\}$, $|S| = 1024\text{--}65536$, $A, B \in \{8, 16, 32, 64\}$, $r \in \{32, 64, 128, 256\}$)**:
  1. **Parameterized Factored Garnet Zero-Sum MGs**: both *rapid-mixing dense* (honest `AA-m` crossover) and *metastable multi-cluster slow-mixing* regimes.
  2. **Multi-Stage Moving Target Defense (MTD) Cyber-Security Markov Games** (`arXiv:1811.00651`, `arXiv:1812.09660`): defender reconfigurations vs. attacker exploits over host states factored into $r$ vulnerability regimes.
  3. **Dynamic Colonel Blotto Multi-Front Resource Allocation MGs**: discrete resource allocations across $K$ contested fronts/servers ($A, B \in \{16, 32, 64\}$).
  4. **Adversarial Multi-Product Supply-Chain / Competitive Inventory MGs**: slow-mixing inventory/backlog chains with low-rank demand-factor transitions.
- **Suite 2 (Coupled Non-Rectangular $r$-Rectangular Robust MDPs, TV/$L_1$, $L_2$, KL Balls, $|S| = 2048\text{--}65536$, $A \in \{12, 32\}$, $r \in \{64, 128, 256\}$, $\gamma \in \{0.99, 0.999, 0.9995\}$)**:
  1. **Factored Garnet $r$-Rectangular RMDPs** (rapid-mixing & metastable variants).
  2. **Multi-Product Inventory Management under Coupled Demand-Factor Uncertainty** (`Goyal & Grand-Clément 2023` / `arXiv:1811.00215`).
  3. **Epidemic / Healthcare Treatment Allocation under Coupled Model Uncertainty** (`arXiv:1811.00215`, `arXiv:2005.05434`).
  4. **Heavy-Traffic Multi-Class Queueing Admission Control & Dynamic Portfolio Factor-Regime Hedging**.

---

## 5. Pre-Registered *Where It Fails* Boundaries & Stage-0a Falsification Gates

### 5.1 Explicit Scope Concessions (Zero Overclaiming)
1. **Rapid-Mixing Dense Expanders**: When $P$ has only a handful of slow eigenvalues ($\ll m$), `Veto-1b` (`AA-10/25`) matches or beats `Woodbury-Newton`; our advantage concentrates on slow-mixing, metastable, inventory, queueing, and high-$\gamma$ ($\ge 0.99$) chains.
2. **Loose Accuracy ($\varepsilon \approx 10^{-2}$)**: `Veto-1c` (`Batched OMWU-VI`) beats `Charnes-IPM` when coarse accuracy suffices; `FactoredNash-GPU` dominates high-precision certification ($\varepsilon \le 10^{-6}$) and $\gamma \ge 0.999$.
3. **Hardware Crossover ($B \ge 64$) & Rank/Action Walls**: Fused SMEM Charnes-IPM loses occupancy above $B = 32$ (handled via cuBLAS/cuSOLVER dispatch at $B \ge 64$); high rank $r \gtrsim 2000$ or $A, B \gg 256$ hits $O(r^3)$ / $O(|S|B^3)$ walls where first-order or `DR-SSN` wins.
4. **Factorization Domain & Precision**: Factored HK monotonicity requires exact or nonnegative row-stochastic $P = \Phi \Psi^\top$ (approximate truncated SVD with negative entries can diverge); $r$-rectangular RMDPs strictly require $\Phi \ge 0$; FP32 fails Cholesky near $10^{-6}$ gap (native FP64 is mandatory).

### 5.2 Hard Stage-0a Falsification Gates (A100-80GB FP64, Part-0 $\le 0.40\text{ GPUh}$, Full Stage-0a $\le 1.00\text{ GPUh}$)
1. **Exactness Parity Gate**: Batched Charnes-IPM hits $\le 10^{-10}$ median / $\le 10^{-8}$ max true Nash duality gap across `1024×(16×16)`, `512×(32×32)`, `256×(64×64)` + degenerate games and matches `HiGHS`/`Clarabel` to $\le 10^{-9}$; end-to-end `FactoredNash-GPU` matches dense $|S|\times|S|$ `RCPI` to $\le 10^{-9}$ at $|S| \in \{64, 256, 512\}$.
2. **Zero-Cycling Gate**: Dual-Monotone `FactoredNash-GPU` solves `100%` of Filar-Tolwinski cycling stress instances to $\le 10^{-9}$ residual.
3. **End-to-End Speedup Gate**: $\ge 5.0\times$ wall-clock speedup (target $\ge 20\times$) at certified $\le 10^{-8}$ full-$|S|$ Bellman & exploitability residual over **every** baseline (`VI`, `AA-10/25/50`, `Batched OMWU-VI`, CPU `HiGHS`, dense `RCPI`) on slow-mixing/metastable/inventory/queueing/MTD suites at $\gamma \in \{0.99, 0.999\}$ and $|S| \in \{4096, 16384, 65536\}$.
4. **SMEM Dispatch Honesty Gate**: Retain fused SMEM kernel claim for $B \le 32$ only if it achieves $\ge 2.0\times$ stage-solve speedup over PyTorch `bmm+cholesky` at $B \in \{8, 16\}$; otherwise drop the custom SMEM claim cleanly and retain pure PyTorch cuBLAS/cuSOLVER iff algorithmic speedup alone meets $\ge 5.0\times$.
