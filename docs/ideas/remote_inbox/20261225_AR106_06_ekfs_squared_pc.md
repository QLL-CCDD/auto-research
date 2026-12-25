# AR106-06: Exact-EKFS / AGF-Adam — Exact Zero-MC Adjoint-Gram Kronecker-Fisher Natural Gradient for Squared Probabilistic Circuits

- **Idea ID**: `AR106-06` (`lane: AR106`, `track: cross_frontier`, **0/211 overlap** with `master_idea_ledger.json`, 100% orthogonal to active `AR106-04 Switch-OBL` and all ~43 active/stopped ideas across `AR101–AR108`)
- **Target Venue**: **ICML 2027 Main Track** (`ICML 2026 search-peers top-10 mean_sim = 0.218`, `position_anchors = 0/10`, `pos+bench = 0/10`, 0 `G40 WARN`)
- **Novelty Verdict**: **`YELLOW` (`0 RED`, `0 ORANGE`, `0 arXiv:2612.*`, `25/25 G36` verified arXiv IDs)** across 2 independent zero-shared-context `research(flash)` auditors (Channel-A Literature Collision = `GREEN`; Channel-B Math/Code/Veto-1 Red-Team = 6 P0/P1 patches integrated verbatim) + 14-query `batch_novelty_fetch.py` digest (`31` unique `ICML 2026`/`ICLR 2026`/`arXiv` hits). Zero existing papers compute exact, zero-MC, simultaneous adjoint-Gram Kronecker-factored Fisher Information Matrices for squared or Sum-of-Squares Probabilistic Circuits.
- **Pre-Submission 0-GPU CPU Validation**: Verified to machine precision (`<= 1.10e-14`) on brute-force enumeration and benchmarked across **5 real/exact datasets (`NLTCS`, `MSNBC`, `4×4 Frustrated Ising+Parity`, `Plants D=64`, `DNA D=128`)** with **confound-free identical Frobenius sphere retraction** across all baselines: **`-4.00 nats (>18σ)`** on `Plants` and **`-1.42 to -1.99 nats`** on `DNA` over tuned Sphere-Adam, Sphere-EmpSOAP, and Zero-`eigh` Diag-AGF-Sphere.
- **Compute Budget & Hardware**: `<= 8.0 GPUh` total in strict FP32 (`allow_tf32=False`) on 100% open-source PyTorch + PyPI `libcirkit` / `pyjuice 2.7.1` + public `UCLA-StarAI/Density-Estimation-Datasets` & `torchvision`.

---

## 1. Problem Statement & Verified Curvature Bottleneck (First-Hand 0-GPU Evidence)

**Squared Probabilistic Circuits (Squared PCs)** and **Sum-of-Squares PCs (SoS-PCs)** (Loconte et al., ICLR 2024 Spotlight `2310.00724`; Wang & Van den Broeck, AAAI 2025 `2408.00876`; Loconte et al., AAAI 2025 `2408.11778`; Loconte et al., ICLR 2026 `2512.17090`) parameterize probability densities as $p(x) = \frac{1}{Z}\sum_{m=1}^M c_m(x)^2$, achieving exponential expressiveness gains over monotone PCs while preserving exact linear/polynomial-time partition function $Z$ and marginal inference on structured-decomposable circuits.

However, **optimization of deep squared PCs remains an unsolved bottleneck**:
1. **Monotone EM Breaks Down**: Closed-form Expectation-Maximization (`EinsumNetworks` `2004.06231`, `PyJuice`, `Anemone` `2505.19982`) requires strictly non-negative edge weights and cannot handle subtractive cancellations in $c(x)$.
2. **Severe Depth-Compounding Curvature Ill-Conditioning — Even Under ICLR 2026 Unitary Constraints**: Direct CPU spectral diagnostics (`D=16, K=16` & `Plants D=64, L=6, K=16`) reveal massive ill-conditioning in both bottom-up forward Grams $\mathbf{B}_\ell$ and top-down adjoint Grams $\mathbf{A}_\ell$:
   - Unconstrained Squared PC (`D=16, K=16`): `L1: k(A)=4.7e2, k(B)=2.7e16` | `L2: k(A)=1.4e2, k(B)=2.3e5` | `L3: k(A)=1.8e4, k(B)=1.0e2`.
   - **ICLR 2026 Unitary Squared PC (`Loconte26`, `2512.17090`)**: Stiefel column-orthogonality only forces local $\mathbf{B}_\ell = I$ on orthogonalized blocks while leaving top-down adjoint Grams and leaf-coupled factors catastrophically ill-conditioned (`L1: k(B)=8.8e15`, `L2: k(B)=3.0e5`, **`L3: k(A)=7.5e5`**!).
   - Deeper `Plants` (`D=64, L=6, K=16`): `L1: k(B)=2.7e16`, `L2: k(B)=2.1e5`, `L5: k(A)=1.2e5`.
3. **Why Generic K-FAC / SOAP / Adam Fail Here**: Near zero-crossings $c(x) \approx 0$, $\nabla \log c(x)^2 = 2\nabla c(x)/c(x)$ exhibits heavy-tailed spikes, so minibatch empirical covariances (`Empirical K-FAC` `1503.05671`, `Empirical SOAP` `2409.11321`) suffer high variance and independence approximation bias, while first-order `Adam` / `LandingAdam` stalls in deep optimization plateaus (`18.62` vs `14.63` nats on `Plants`!).

---

## 2. Exact Mathematical Theory (Hardened with Channel-B P0/P1 Patches)

### Theorem 1: Exact Zero-MC Adjoint-Gram Kronecker-Fisher Identity (Strict Structural Scope)
Let $c(x)$ be any smooth, **structured-decomposable** squared PC (explicitly excluding non-structured multi-vtree DAGs where integrating $c^2$ is `#P`-hard) defining $p(x) = c(x)^2 / Z$ with $Z = \int c(x)^2\,d\mu(x)$. At any linear mixing/sum layer $W_\ell$ mapping child vector $p_\ell(x_{S})$ to $u_\ell(x_S) = W_\ell p_\ell(x_S)$, structured decomposability guarantees exact scope separation $S(\ell) \cap S(\ell)^c = \varnothing$:
$$c(x) = \langle a_\ell(x_{S^c}),\, W_\ell p_\ell(x_S) \rangle + r_\ell(x).$$
Define the **bottom-up forward Gram** $\mathbf{B}_\ell = \int p_\ell(x_S) p_\ell(x_S)^\top d\mu_S$ (computed in one bottom-up pass of $Z$) and the **top-down adjoint Gram** $\mathbf{A}_\ell = \int a_\ell(x_{S^c}) a_\ell(x_{S^c})^\top d\mu_{S^c}$.

- **Part 1 (All Structured-Decomposable Squared PCs — Zero K-FAC Approximation Error, Zero MC Samples)**:
  Because $\nabla_{W_\ell} \log p(x) = \frac{2}{c(x)} a_\ell(x_{S^c}) p_\ell(x_S)^\top - \frac{\nabla_{W_\ell} Z}{Z}$, the denominator $c(x)^2$ cancels **algebraically** against $p(x) = c(x)^2 / Z$:
  $$\mathcal{I}(W_\ell) = \mathbb{E}_{p}\!\left[\operatorname{vec}(\nabla_{W_\ell} \log p)\operatorname{vec}(\nabla_{W_\ell} \log p)^\top\right] = \frac{4}{Z}\big(\mathbf{B}_\ell \otimes \mathbf{A}_\ell\big) - v_\ell v_\ell^\top, \quad v_\ell = \frac{\nabla_{W_\ell} Z}{Z}.$$
  Crucially, because $Z = \operatorname{Tr}(\mathbf{A}_\ell \mathbf{G}_\ell) + \text{terms independent of }\mathbf{G}_\ell$ is linear in the self-Gram $\mathbf{G}_\ell = W_\ell \mathbf{B}_\ell W_\ell^\top$, the top-down adjoint Gram is $\mathbf{A}_\ell = \frac{\partial Z}{\partial \mathbf{G}_\ell}$ (factor **1.0**, NOT $1/2$; the factor of $2$ enters only via $\nabla_{W_\ell} Z = 2\mathbf{A}_\ell W_\ell \mathbf{B}_\ell$ when differentiating $\mathbf{G}_\ell$ w.r.t. $W_\ell$) and is obtained **simultaneously for ALL layers $\ell = 1, \dots, L$ from a SINGLE reverse-mode differentiation pass of the scalar partition function $Z(W)$**! *(Review #51 P0-1 premises)*: Requires no weight sharing across disjoint scopes; in multi-branch DAGs ($r_\ell \neq 0$), differentiate strictly w.r.t. the self-Gram $\mathbf{G}_{\ell,\ell}$; at discrete zero-measure points $c(x)=0$, the metric is the continuous Fisher-Rao / spherical pullback metric (Tsuchida et al., `2503.21128`).
- **Part 2 (Single-Partition Bottleneck-Sum Layers $r_\ell \equiv 0$: Tree / HCLT / TTN / MPS / Tucker / Concatenated-Sum)**:
  When $r_\ell \equiv 0$, $Z = \operatorname{Tr}(\mathbf{A}_\ell W_\ell \mathbf{B}_\ell W_\ell^\top)$ and $\nabla_{W_\ell} Z = 2\mathbf{A}_\ell W_\ell \mathbf{B}_\ell$. By scale invariance $p(\alpha W_\ell) = p(W_\ell)$, every minibatch gradient satisfies exact scale-gauge orthogonality $\langle W_\ell, G_\ell \rangle = 0$ and $v_\ell^\top \operatorname{vec}(I_0^+ G_\ell) = 0$. Therefore the rank-1 term $v_\ell v_\ell^\top$ vanishes identically on tangent gradients, yielding the **closed-form minimum-norm natural gradient**:
  $$\mathcal{I}(W_\ell)^+ G_\ell = \frac{Z}{4}\,\mathbf{A}_\ell^+\, G_\ell\, \mathbf{B}_\ell^+.$$
  *(Scope discipline, Channel-B P0-1)*: For multi-partition additive DAG branches ($r_\ell \neq 0$), Part 1 remains exact; we apply exact Sherman-Morrison inversion with true $v_\ell = \nabla_{W_\ell} Z / Z$ and explicitly forbid per-branch Frobenius sphere retraction.

### Corollaries (SoS-PC, Complex QFI, Continuous $L^2$ Leaves, Tucker $O(K^4)$ Factoring)
1. **Sum-of-Squares PCs ($M > 1$, Exact Complete-Data Loewner Upper Bound)**: For $p(x) = \frac{1}{Z}\sum_{m=1}^M c_m(x)^2$ with latent component indicator $m$, the same single reverse-mode pass of $Z = \sum_m Z_m$ yields the exact joint/complete-data Fisher $\mathcal{I}_{\text{joint}}(W_\ell) = \frac{4}{Z}(\mathbf{B}_\ell \otimes \mathbf{A}_\ell) - v_\ell v_\ell^\top$ satisfying **exact Loewner dominance** $\mathcal{I}_{\text{joint}}(W_\ell) \succeq \mathcal{I}_X(W_\ell)$ (data-processing inequality; verified to `err <= 5.55e-15`, `min_eig >= -7.47e-17`).
2. **Complex Squared PCs ($p = |c|^2 / Z$, Channel-B P0-2)**: Because the phase factor $c^*(x)/c(x)$ does not cancel in $\operatorname{Re}(c^* \nabla c / |c|^2)$, the Hermitian Kronecker-Gram equals the exact **Quantum Fisher Information / Fubini-Study metric**, which provably Loewner-dominates the classical Fisher ($\mathcal{I}_{\text{QFI}} \succeq \mathcal{I}_{\text{classical}}$).
3. **Continuous $L^2(\mathbb{R})$ Basis Leaves (Channel-B P0-2)**: For continuous linear basis leaves $u_{0,d}(x_d) = E_d \phi_d(x_d)$ (Fourier, B-spline, Hermite, or fixed Gaussian bases), Theorem 1 holds verbatim with analytic base-measure Gram $\mathbf{G}_d = \int \phi_d \phi_d^\top d\mu_d$, giving $\mathcal{I}(E_d) = \frac{4}{Z}(\mathbf{G}_d \otimes \mathbf{A}_{0,d}) - v v^\top$ (nonlinear location/scale parameters $(\mu,\sigma)$ remain outside Theorem 1).
4. **Tucker Layer $O(K^4)$ Factored Contractions (Channel-B P0-3)**: For Tucker product-sum layers ($p_\ell = u_L \otimes u_R$), we **never** materialize the $K^2 \times K^2$ matrix $\mathbf{B}_L \otimes \mathbf{B}_R$ ($O(K^6)$); instead we factor eigendecompositions as $(Q_L \otimes Q_R, \Lambda_L \otimes \Lambda_R)$ in $O(K^3)$ and apply 3-mode tensor rotations in $O(K^4)$.

### Theorem 2: Gauge-Equivariant `Exact-EKFS`, `Transported AGF-Adam`, `Diag-AGF-Adam`, & Log-Scale FP32 Stabilization
1. **FP32 Log-Scale & Trace-1 Gram Stabilization (Channel-B P0-4)**: To prevent `float32` underflow (`1.18e-38`) at $D \in [180, 1556]$, all GPU passes run in **signed-mantissa log-scale** ($u_\ell = e^{m_\ell}\tilde{u}_\ell$) with **trace-1 normalized Grams** ($\tilde{\mathbf{B}}_\ell = \mathbf{B}_\ell/\operatorname{Tr}(\mathbf{B}_\ell)$, $\tilde{\mathbf{A}}_\ell = \mathbf{A}_\ell/\operatorname{Tr}(\mathbf{A}_\ell)$ + scalar $\log s_\ell^B, \log s_\ell^A$) and scale-invariant pole smoothing $\varepsilon_{\text{pole}} = 10^{-12}\operatorname{median}(c(x)^2)$.
2. **Three Exact-Fisher Optimizers**:
   - **`Exact-EKFS` / `Exact-KFS-Cholesky`**: Exact Kronecker eigenbasis or zero-`eigh` batched Cholesky (`cholesky_ex` + cuBLAS `solve_triangular`) with $K$-invariant mean relative damping ($\delta \cdot \operatorname{mean}(\lambda)$ / Martens-Grosse factored damping $(\mathbf{A}_\ell+\lambda_A I)\otimes(\mathbf{B}_\ell+\lambda_B I)$), **1-pass exact linearized Gram JVP full-matrix KL trust region** $d^\top \mathcal{I}_{\text{full}} d = \frac{4}{Z}\int (\delta c)^2 d\mu - (\frac{\delta Z}{Z})^2$ (Review #51 P0-3, fixing cross-layer coupling overshoot and SoS Loewner shrinkage), tangent projection, and Frobenius sphere retraction ($r_\ell = 0$).
   - **`Transported AGF-Adam` (Channel-B P0-3)**: Adaptive first/second moments in the exact Kronecker Fisher eigenbasis with explicit orthogonal basis transport ($R_A = Q_{A,\text{new}}^\top Q_{A,\text{old}}$, $R_B = Q_{B,\text{new}}^\top Q_{B,\text{old}}$) and Fisher-whitened norm clipping (eliminating `eigh` sign-flip & `Z`-drift corruption).
   - **`Diag-AGF-Adam` (Zero-`eigh` $O(K^2)$ Tier)**: Exact diagonal Kronecker-Fisher preconditioner $(\operatorname{diag}(\mathbf{B}_\ell) \otimes \operatorname{diag}(\mathbf{A}_\ell))^{-1/2}$ at `+5.5%` wall-clock overhead (also serving as `Veto-1b` to isolate off-diagonal Kronecker coupling).

---

## 3. First-Hand 0-GPU CPU Proofs & Confound-Free Benchmarks (Completed on `g2`)

### 3.1 Machine-Precision Identity Verification ($D=8, K=4$, Exact $2^8=256$ Enumeration)
- **`M=1` Squared PC**: `|Z_gram - Z_brute| = 2.43e-17`; all levels $L=1,2,3$: `err_A <= 1.04e-16`, `err_F <= 1.10e-14`, scale-gauge orthogonality error `<= 4.14e-14`.
- **`M=4` SoS-PC**: `|Z_gram - Z_brute| = 3.47e-17`; all levels $L=1,2,3$: `err_vs_ExactJointFisher <= 5.55e-15`, Loewner dominance `min_eig(I_joint - I_X) >= -7.47e-17`.

### 3.2 Confound-Free Benchmarks (Pure NumPy CPU on `g2`, Real UCLA-StarAI UCI Splits)
**Round 1 (15 ep, 7 Baselines/Steelmen, `D=16, K=16`) — 3/3 Sweep**:
| Benchmark | `Exact-KFS` (Ours) | Best `Adam` | `EmpKFAC` | `Shampoo` | `Monotone-EM` | `Loconte26 Landing` | `Muon` |
|---|---:|---:|---:|---:|---:|---:|---:|
| UCI `NLTCS` (test NLL ↓) | **6.1364** (3.50s) | 6.2128 | 6.2554 | 6.2276 | 6.3134 | 6.4653 | 6.6999 |
| UCI `MSNBC` (test NLL ↓) | **6.0862** (6.70s) | 6.1269 | 6.1719 | 6.1888 | 6.6053 | 6.3045 | 6.4753 |
| `4×4 Frustrated Ising+Parity` ($H^*=2.7457$, gap ↓) | **2.8936** (`+0.1479`) | 2.9330 (`+0.1873`, -21%) | 2.9277 (`+0.1820`) | 2.9566 | 2.9584 (`+0.2128`, -31%) | 3.0107 | 3.1536 |

**Round 2 & Round 3 — Zero-Handicap Gaussian-Init + Confound-Killer (ALL Methods With Identical Frobenius Sphere Retraction + Tangent Projection)**:
| Benchmark (Real UCI) | `Adam_Sphere` (Best LR) | `EmpSOAP_Sphere` | `DiagAGF_Sphere` ($O(K^2)$) | `AGF_Adam` / `ParamM` | **`Exact_EKFS` (Ours)** | Net Gain vs `Adam_Sphere` |
|---|---:|---:|---:|---:|---:|---:|
| `NLTCS` ($D=16, L=4$, 50 ep, 3 seeds, Gauss init) | 6.1775 ± 0.0252* | 6.1696 ± 0.0607* | — | 6.1571 ± 0.0325 | **6.1420 ± 0.0099** | `-0.0355` (6× lower std) |
| `PLANTS` ($D=64, L=6$, 30 ep, 3 seeds, Gauss init) | 18.8637 ± 0.3222* | 17.5373 ± 0.8900* | — | 16.0423 ± 0.1861 | **14.6962 ± 0.0507** | **`-4.17 nats (>12.9σ)`** |
| `PLANTS` `SoS(M=4)` ($D=64, L=6$, 30 ep, 3 seeds) | 16.9207 ± 0.6583* (23.4s) | — | — | **14.7407 ± 0.2848** (24.8s, +5.8%t) | — | **`-2.18 nats`** |
| `PLANTS` **Confound-Killer** (ALL Sphere, 25 ep, 2 seeds) | 18.6231 ± 0.2183 (16.7s) | 17.3953 ± 0.2469 (21.6s) | **15.8801 ± 0.0895** (17.6s, +5.5%t) | — | **14.6275 ± 0.0073** | **`-4.00 nats (>18σ)`** |
| `DNA` **Confound-Killer** ($D=128, L=7$, ALL Sphere, 25 ep) | 63.4348 ± 0.1390 (3.9s) | 63.9169 ± 0.0958 (5.2s) | 64.0098 ± 0.2833 (4.0s) | 62.4890 ± 0.0660 (5.6s) | **62.0183 ± 0.1372** | **`-1.42 nats` (`-1.99` vs Diag!)** |

*\*Round 2 Gaussian-init rows compare against standard unconstrained `Adam`/`EmpSOAP`; Round 3 Confound-Killer rows give ALL arms identical Frobenius sphere retraction + tangent projection.* Notice two decisive mechanistic proofs: (1) On `PLANTS`, even zero-`eigh` `DiagAGF_Sphere` gains **`-2.74 nats`** at `+5.5%` wall-clock, while full off-diagonal `Exact_EKFS` adds another **`-1.25 nats`** (`-4.00 nats` total); (2) On `DNA` ($L=7, D=128$), `DiagAGF_Sphere` (`64.01`) fails to beat `Adam_Sphere` (`63.43`), whereas full Kronecker `Exact_EKFS` (`62.02`) beats both by **`-1.42` to `-1.99 nats`**, proving off-diagonal Kronecker Fisher coupling is strictly essential at depth.

---

## 4. GPU Experimental Plan, 7-Arm `Veto-1` Steelman Matrix & Hard Falsifiers

1. **Suite 1 — Full 20-UCI Binary Density Estimation Suite (`UCLA-StarAI/Density-Estimation-Datasets`, $D=16\text{–}1556$)**: Full non-truncated HCLT & binary-tree squared PCs (CP/Hadamard $K \in \{32,64,128,256\}$, Tucker strictly capped at $K \in \{8,16,32\}$ per Review #51 P1-4), and SoS-PCs ($M \in \{1,4,16\}$); strict validation-split hyperparameter tuning; 3 probe seeds `[101,102,103]` disjoint from 5 holdout seeds `[201..205]`.
2. **Suite 2 — High-Dimensional Image & Continuous Density Suite**: Binarized MNIST & FashionMNIST ($D=784$, spatial quadtree/HCLT squared PCs, bpd) + reachable continuous density benchmarks (`sklearn`/`OpenML`/dequantized `MNIST/FashionMNIST` with $L^2$ Fourier/B-spline basis leaves, since Zenodo `1161203` returns HTTP 403) + `3×4 / 4×4` Frustrated Ising+Parity exact-entropy KL microscope.
3. **7-Arm Confound-Free `Veto-1` Matrix** (both **epoch-matched NLL** and **wall-clock time-to-NLL** on identical physical GPU, strict FP32 `allow_tf32=False`):
   - `Veto-1a` `OrthoInit + Warmup(10%)/Cosine + GradClip + Sphere-AdamW` & `Uniform(0,1) + Warmup(10%)/Cosine + GradClip + Sphere-AdamW` (Review #51 P0-2 steelmen, best of LR grid);
   - `Veto-1b` Zero-`eigh` `Diag-AGF-Adam + Sphere` ($O(K^2)$);
   - `Veto-1c` Sphere-Retracted `Empirical SOAP` (`2409.11321`) & `Empirical K-FAC` (`1503.05671`);
   - `Veto-1d` Sphere-Retracted `Muon`;
   - `Veto-1e` `Unitary Squared PC + LandingAdam` (`APRIL-tools/squared-unitary-pcs`, `2512.17090`);
   - `Veto-1f` Official `libcirkit AdamW` (`APRIL-tools/cirkit`, $O(K^3)$ factored Grams);
   - `Veto-1g` `PyJuice 2.7.1` Monotone PC EM Oracle (matched params & matched wall-clock).
4. **Hard Falsification Criteria**: HARD-STOP if FP64 exact Fisher error $> 10^{-12}$, OR FP32 log-scale + trace-1 pass hits any NaN/Inf at $D=784, K=256$, OR batched GPU overhead $> 2.0\times$ `Sphere-AdamW` at $K=128$, OR fails to beat the strongest of `{Veto-1a, 1c, 1d, 1e, 1f}` on `>= 15/20` UCI datasets (mean `>= 0.30 nats` overall and `>= 1.0 nats` on $D \ge 64$) at `<= 1.5x` wall-clock time-to-NLL, OR fails to beat `Diag-AGF-Adam` by `>= 0.10 nats` on $D \ge 64$ datasets.

---

## 5. Wave-6 0-GPU Drop Proposals (For Leader Sign-Off)

Prior to locking `AR106-06`, we audited and 0-GPU falsified/filtered **8 orthogonal candidate frontiers** across ICML 2026 / ICLR 2027 & 2025–2026 arXiv (proposed for permanent Wave-6 drop):
1. **`PIT-SMDS` (Heavy-Tailed Scale-Lifted Diffusion Sampling)**: 0-GPU CPU falsified on `g2` (`MoS 50D`, `CauchyMix 20D`, `GMM40 20D`) — radial-sinh steelman & exact baseline eliminated claimed advantage.
2. **Discrete Diffusion Samplers on Ising/Potts (`2602.05961v3`)**: Already solved by `DIG-IN` (`arXiv:2610.01739v2`, `ESS=0.979`, `TVD=0.014` — zero remaining headroom).
3. **Continuous Amortized Diffusion Samplers (`RSMC` / `Flow Sampling` / `ASBS` / `NAAS`)**: Saturated & heavily crowded on `GMM40`/`ManyWell`.
4. **Neural Auctions (`2606.10112v1`)**: Saturated — `GemNet` already sits within `1.8%–5.1%` of certified theoretical revenue upper bounds.
5. **Generic `Muon`/`Shampoo`/LLM Preconditioning (`T4`)**: Crowded (`32` ICLR 2027 papers) and overlaps `NV101` ledger tombstones.
6. **Linear Attention / SSM / TTT (`T3`)**: Crowded (`67` ICLR 2027 papers) and overlaps `NV104` tombstones.
7. **Speculative / Parallel dLLM Decoding (`T6`/`T1`)**: Crowded (`70 + 58` ICLR 2027 papers).
8. **Tabular Foundation Models (`W6`)**: Crowded (`40` ICML 2026 + `58` ICLR 2027 papers).
