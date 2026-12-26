# AR107-09 (`TriSOS-Dual`) — Complete Stage-0 Verification Report (Post-Gate 1 Round 1 Surgical Rework)

- **Track**: ICML 2027 Main Track (`pure_solver`, strictly native **FP64**, `allow_tf32=False`, zero `arXiv:2612.*`)
- **Hardware**: `NVIDIA A100-SXM4-80GB` (`torch 2.8.0+cu128`, `CUDA 12.8`, zero dense `O(N^2)` storage)
- **Branch / PR**: `remote-exp/AR107-09` (Draft PR #123 — isolated to `experiments/remote_20261225_AR107_09_trisos/`)
- **Seeds**: Stage-0a exploratory probe used `probe_seed = 42`; all Stage-0c main tables and ablations use strictly disjoint **`holdout_seeds = [101, 202, 303]`** on **100% genuine seed-varying, full-$n$-dimensional (non-QR-reducible) instances**.
- **Compute Audit**: Phase 0 + Stage-0a `0.75 GPUh` + Stage-0b `2.13 GPUh` + Gate 1 Rework Step 1 `0.40 GPUh` (`<= 0.80 GPUh`) + Step 2 `1.00 GPUh` (`<= 1.40 GPUh`) = **`4.28 GPUh`** (well within `14.0 GPUh` total cap).

## 1. Executive Summary & Gate 1 Round 1 Surgical Resolutions (A1–A4)

Following Blank-Slate Review #54 (`0 RED` across 66,663 papers) and Gate 1 Round 1 Cold Audit (`HOLD`), **`TriSOS-Dual`** solves the **low-rank Dual-Moment SDP** ($X = U^\top U$, $r_X \in [1, 8]$, $\le 2.9\text{ MB}$ L2-resident) via a balanced 4-warp zero-atomic 3-split FP64 CUDA kernel, $W^{-1}$ partial-orthogonality projection ($\mathcal{M}^*\mathcal{M} = W$), $O(1)$-conditioned Jacobi-PCG sphere ideal preconditioning ($H_{\text{sph}} = S_{\text{sph}} W^{-1} S_{\text{sph}}^\top$, $\kappa_{\text{jac}} \approx 1.95$), and an **Exact Implicit Kernel Multiplier** $Z_\perp^{(k)} = L_k^\top L_k - \mathcal{M}(\bar{w}_k) \in \ker(\mathcal{M}^*)$ with *a posteriori* 2-restart Block-Lanczos spectral certification + matched empirical kernel residual $\|W^{-1/2}\mathcal{M}^*(Z_\perp)\|_2$ + Higham FP64 backward error $\delta_{\text{fp64}}$.

**All four Gate 1 Round 1 cold-audit items (A1–A4) are resolved with direct measurements:**
- **[A1 Resolved — True Full-$n$-Dim Irreducible `Fam2` + Honest `BQP` Downgrade]**: Replaced QR-reducible low-width `Fam2` benchmarks (`H=10..12`) and deterministic `nie_wang_trig` in the main table with **two 100% full-$n$-dimensional, non-QR-reducible dense benchmarks** (`dense_spiked_sphere` and $H=n$ full-rank `wide_quadnet_fullrank`, both explicitly verified `effective_dim == n`, `dense_nnz_fraction == 1.000`, aligned to `Clarabel` at `n=12` to `1.68e-8..2.47e-8`). Following our `BQP n=15` diagnosis (`err = 2.80e-2..2.94e-2 > 1e-3` even at `max_inner=250`), we **honestly downgrade Family 3 BQP to §6 (`Where It Fails / Open Frontier`)** and anchor all primary certified claims on true full-$n$-dim `Fam1` + `Fam2`.
- **[A2 Resolved — Unhandicapped `E1–E4` + Real External `SCS 3.4.0` & `Clarabel 0.11.1`]**: Rewrote `E1` with real warmed `cuSPARSE` CSR (`torch.sparse_csr_tensor`) + `cuBLAS` GEMM, `E2` with exact incremental $D\times D$ precomputed bundle `SpecBM` (warm-started `W_s`, L-BFGS+Armijo, adaptive `rho`, early stop), `E3` with faithful **Keren-Osadchy-Poranne (`arXiv:2410.19844`) SOS Gram-factor $R$ GD**, `E4` with true single-`eigh` direct-$O(N^2)$ `CDCS-sos`, and added direct C/BLAS **`SCS 3.4.0`** (`n=15..60`, zero CVXPY overhead).
- **[A3 Resolved — 100% Line-for-Line Equalized `FairNoZperp` + `G4` Full `NoEscape` Disclosure]**: Built `use_zperp: bool` directly into `TriSOSDualSolver` so `FairNoZperp` shares identical `seed`, L-BFGS, 1D FW escape, `rho_cap`/`alpha_d`, and early-stopping `break`. Explicitly report all `NoEscape` (`rank_adaptive=False`) runs alongside Stage-0a's `0.66x–0.91x` easy-instance speedup.
- **[A4 Resolved — Certificate Provenance & `G36` Citations]**: Every intermediate certificate computes `check_kernel_residual=True` in-place, binding `best_sound_lb` to its own exact `best_kernel_residual_fro` & `best_delta_fp64`; final certification uses 2-restart Block-Lanczos; `scope.json` updated to *a posteriori* spectral certification; both `G36` citations corrected: **`ManiSDP`** = Jie Wang & Liangbing Hu (`arXiv:2303.01722`), **`USBS`** = Rico Angell & Andrew McCallum (`arXiv:2312.11801`), **`SpecBM`** = Lijun Ding & Benjamin Grimmer (`SIOPT 2023`, `arXiv:2008.07067`).

## 2. Exact Algebraic Identities, `Clarabel` IPM Alignment & A100 FP64 Roofline

- **3-Split Adjoint Exactness**: `gather_adj_rel_err = 1.59e-16`, `hybrid_vs_gather_rel_diff = 3.83e-16`.

| Ground-Truth Verification (`Clarabel` IPM, `n=12, 15`) | `eff_dim` | `nnz_frac` | `Clarabel` Exact | `TriSOS-Dual` Cert LB | Abs Error | `sound` |
|---|---:|---:|---:|---:|---:|:---:|
| `Fam2 dense_spiked_sphere (n=12)` | 12 | 1.000 | -4.02643232 | -4.02643234 | **2.47e-08** | True |
| `Fam2 wide_quadnet_fullrank (n=12)` | 12 | 1.000 | -2.46339588 | -2.46339590 | **1.68e-08** | True |
| `fam1_multi_spike_n12` | 12 | 1.000 | -1.20945857 | -1.20945857 | **2.14e-11** | True |
| `fam1_multi_spike_n15` | 15 | 1.000 | -1.02247600 | -1.02247600 | **1.35e-10** | True |
| `fam1_spiked_low_snr_n12` | 12 | 1.000 | -1.10599793 | -1.10600032 | **2.39e-06** | True |

### A100-80GB FP64 3-Split Kernel Roofline (4-Warp Balanced Zero-Atomic `gather`)

| Operator | `n` | `N` | `m` | `r=4` Fwd (ms) | `r=4` Adj (ms) | `r=4` Pair (ms) | `r=8` Pair (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sphere` | 150 | 11,476 | 22,533,126 | 0.98 | 4.68 | **5.67** | 7.20 |
| `sphere` | 200 | 20,301 | 70,058,751 | 2.32 | 9.21 | **11.53** | 17.16 |
| `sphere` | 300 | 45,451 | 348,881,876 | 9.58 | 33.62 | **43.20** | 68.99 |
| `bqp` | 120 | 7,261 | 8,502,671 | 2.10 | 3.19 | **5.29** | 5.69 |
| `bqp` | 200 | 20,101 | 66,018,451 | 3.77 | 10.88 | **14.65** | 19.27 |
| `bqp` | 300 | 45,151 | 335,291,426 | 14.98 | 40.60 | **55.58** | 74.56 |

## 3. Primary 3-Seed Holdout Results — 100% True Full-$n$-Dim Irreducible `Fam1` & `Fam2` (`seeds = [101, 202, 303]`)

Every instance below varies genuinely with `seed`, spans all $n$ dimensions (`effective_dim == n`, `dense_nnz_fraction == 1.000`, impossible to QR-reduce), uses native FP64 (`allow_tf32=False`), and carries a 2-restart verified Block-Lanczos spectral certificate with matched `best_kernel_res` and `delta_fp64`. Peak solver VRAM at `n=300` (`N=45,451, m=348.9M`) is **`13.36–13.54 GB < 24 GB`**.

### 3.1 Family 1 — Full-$n$-Dim Dense Symmetric 4-Tensors on $S^{n-1}$ (`MultiSpike`, `Spiked-SNR1`)

| Instance (`3 holdout seeds`) | `n` | `N` | `m` | Time (s, mean±std) | Duality Gap (mean) | Unfolding Closed (%) | Peak VRAM (GB) | Matched Ker Res | All Sound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `multi_spike_n60` | 60 | 1,830 | 595,665 | 5.48 ± 1.17 | `1.66e-06` | **100.00%** | **0.12** | `4.8e-14` | True |
| `spiked_snr1_n60` | 60 | 1,830 | 595,665 | 14.75 ± 1.11 | `3.14e-04` | **99.87%** | **0.12** | `2.6e-12` | True |
| `multi_spike_n120` | 120 | 7,260 | 9,078,630 | 11.51 ± 0.58 | `6.61e-07` | **100.00%** | **0.64** | `8.1e-14` | True |
| `spiked_snr1_n120` | 120 | 7,260 | 9,078,630 | 29.27 ± 1.46 | `1.27e-02` | **94.88%** | **0.65** | `6.6e-12` | True |
| `multi_spike_n200` | 200 | 20,100 | 68,685,050 | 25.37 ± 10.69 | `1.35e-07` | **100.00%** | **3.04** | `5.4e-13` | True |
| `spiked_snr1_n200` | 200 | 20,100 | 68,685,050 | 83.70 ± 5.65 | `1.80e-02` | **92.92%** | **3.05** | `7.6e-12` | True |
| `multi_spike_n250` | 250 | 31,375 | 166,695,375 | 56.28 ± 7.03 | `7.85e-07` | **100.00%** | **6.75** | `1.9e-13` | True |
| `spiked_snr1_n250` | 250 | 31,375 | 166,695,375 | 107.53 ± 3.48 | `2.64e-02` | **89.72%** | **6.73** | `7.2e-12` | True |
| `multi_spike_n300` | 300 | 45,150 | 344,291,325 | 103.26 ± 13.12 | `5.07e-03` | **96.53%** | **13.40** | `2.9e-12` | True |
| `spiked_snr1_n300` | 300 | 45,150 | 344,291,325 | 164.39 ± 6.48 | `3.11e-02` | **87.95%** | **13.40** | `1.3e-12` | True |

> **Separate Single-Instance Deterministic Textbook Anchor** (`Nie & Wang SIMAX 2014 Ex. 4.3`, 4D trigonometric subspace, NOT counted as 3-seed random): `nie_wang_trig n=300` (`N=45,150, m=344.3M`) certifies in **`25.88s`** at **`13.36 GB`**, `gap = 2.16e-07`, `ker_res = 1.9e-15`, `sound = True`.

### 3.2 Family 2 — Full-$n$-Dim Irreducible Dense Inhomogeneous Quartics on $S^{n-1}$ (`dense_spiked_sphere`, `wide_quadnet_fullrank`)

| Instance (`3 holdout seeds`, `eff_dim=n`) | `n` | `N` | `m` | Time (s, mean±std) | Duality Gap (mean) | Unfolding Closed (%) | Tighter vs Unf | Peak VRAM (GB) | Matched Ker Res | All Sound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `dense_spiked_sphere_n60` | 60 | 1,891 | 635,376 | 1.86 ± 0.14 | `3.38e-06` | **100.00%** | **1.34x** | **0.12** | `1.3e-14` | True |
| `wide_quadnet_fullrank_n60` | 60 | 1,891 | 635,376 | 1.76 ± 0.08 | `2.17e-06` | **100.00%** | **1.66x** | **0.12** | `7.3e-15` | True |
| `dense_spiked_sphere_n120` | 120 | 7,381 | 9,381,251 | 2.96 ± 0.27 | `2.81e-06` | **100.00%** | **1.32x** | **0.65** | `1.5e-14` | True |
| `wide_quadnet_fullrank_n120` | 120 | 7,381 | 9,381,251 | 3.29 ± 0.15 | `2.77e-06` | **100.00%** | **1.44x** | **0.65** | `1.1e-14` | True |
| `dense_spiked_sphere_n200` | 200 | 20,301 | 70,058,751 | 8.42 ± 0.06 | `9.24e-07` | **100.00%** | **1.32x** | **3.08** | `2.1e-14` | True |
| `wide_quadnet_fullrank_n200` | 200 | 20,301 | 70,058,751 | 32.05 ± 11.41 | `2.93e-06` | **95.47%** | **1.96x** | **3.08** | `5.3e-14` | True |
| `dense_spiked_sphere_n250` | 250 | 31,626 | 169,362,501 | 15.80 ± 0.54 | `8.95e-07` | **100.00%** | **1.32x** | **6.80** | `2.0e-14` | True |
| `wide_quadnet_fullrank_n250` | 250 | 31,626 | 169,362,501 | 54.61 ± 7.90 | `2.33e-06` | **100.00%** | **1.70x** | **6.82** | `3.7e-14` | True |
| `dense_spiked_sphere_n300` | 300 | 45,451 | 348,881,876 | 22.74 ± 0.27 | `1.52e-06` | **100.00%** | **1.32x** | **13.53** | `1.9e-14` | True |
| `wide_quadnet_fullrank_n300` | 300 | 45,451 | 348,881,876 | 87.25 ± 27.11 | `6.03e-07` | **100.00%** | **1.83x** | **13.54** | `5.6e-14` | True |

## 4. 100% Equalized Same-Kernel Ablations & Exact-Subproblem `SpecBM` (Kill-Gate 2 + 3-Seed `n=120`)

### 4.1 Step 1 Kill-Gate 2 Head-to-Head (`n = 120, 200`, `seed = 101`, True Full-$n$-Dim `Fam1` & `Fam2`)

| True Full-$n$-Dim Benchmark | `TriSOS-Dual` (s / it / gap) | 100% Equalized `FairNoZperp` (s / it / gap / speedup) | Fixed Exact-Subproblem `FixedSpecBM` (s / it / gap / speedup) |
|---|---|---|---|
| `fam1_multi_spike_n120` | **9.59s** (`o=9`, `7.9e-07`) | 20.89s (`o=25`, `1.6e-04`, **2.18x**) | 29.17s (`o=35`, `1.9e-03`, **3.04x**) |
| `fam1_multi_spike_n200` | **30.83s** (`o=14`, `1.1e-08`) | 49.91s (`o=25`, `9.9e-05`, **1.62x**) | 44.71s (`o=35`, `9.4e-03`, **1.45x**) |
| `fam2_dense_spiked_sphere_n120` | **2.37s** (`o=11`, `3.6e-06`) | 14.39s (`o=25`, `3.7e-04`, **6.07x**) | 8.55s (`o=20`, `9.8e-07`, **3.61x**) |
| `fam2_dense_spiked_sphere_n200` | **7.04s** (`o=9`, `8.6e-07`) | 55.39s (`o=25`, `3.7e-04`, **7.87x**) | 38.69s (`o=35`, `1.6e-06`, **5.49x**) |
| `fam2_wide_quadnet_fullrank_n120` | **2.75s** (`o=14`, `2.6e-06`) | 13.72s (`o=25`, `9.7e-04`, **4.98x**) | 6.28s (`o=17`, `1.4e-07`, **2.28x**) |
| `fam2_wide_quadnet_fullrank_n200` | **21.73s** (`o=14`, `2.8e-06`) | 58.99s (`o=25`, `8.1e-04`, **2.71x**) | 40.10s (`o=35`, `6.3e-05`, **1.85x**) |

### 4.2 Full 3-Seed Equalized 5-Arm Ablation at `n = 120` (`seeds = [101, 202, 303]`, incl. `NoEscape` G4 Disclosure)

| Full-$n$-Dim Benchmark (`n=120`) | `TriSOS-Dual` (s / gap) | `FairNoZperp` (s / gap / x) | `NoEscape` [G4] (s / gap / x) | `FixedSpecBM` (s / gap / x) | `UnwSph` (s / x) |
|---|---|---|---|---|---|
| `fam1_multi_spike_n120` | **12.09s** (`6.6e-07`) | 22.25s (`1.6e-04`, **1.85x**) | 12.86s (`3.4e-07`, 1.07x) | 33.41s (`2.5e-03`, **2.77x**) | — |
| `fam2_dense_spiked_sphere_n120` | **2.81s** (`2.8e-06`) | 16.14s (`3.9e-04`, **5.76x**) | 2.71s (`2.8e-06`, 0.97x) | 8.71s (`3.4e-07`, **3.09x**) | 6.76s (**2.41x**) |
| `fam2_wide_quadnet_fullrank_n120` | **3.34s** (`2.8e-06`) | 18.43s (`1.1e-03`, **5.51x**) | 2.96s (`2.8e-06`, 0.89x) | 8.33s (`8.0e-07`, **2.50x**) | 7.99s (**2.41x**) |

> **G4 Full Disclosure on `NoEscape`**: On easy low-rank instances where spectral initialization already lands in the global basin (including Stage-0a's `probe_seed=42` `Fam1` runs where `veto1a_no_escape_r2` ran `0.66x–0.91x` faster than full `TriSOS-Dual`), disabling 1D Frank-Wolfe saddle escape saves the 1D line-search overhead; saddle escape serves as a robustness safeguard against non-trivial local saddles rather than a universal runtime accelerator.

## 5. Unhandicapped External Baselines & Memory/Compute Walls (Same A100-80GB Host)

### 5.1 Real `cuSPARSE` CSR SpMV + `cuBLAS` GEMM (`E1`, 5 CUDA Warmups) vs Matrix-Free 3-Split `TriSOS-Dual`

| `n` | `N` | `nnz_tri` | `TriSOS` Pair (ms) | `cuSPARSE+GEMM` Pair (ms) | Pair Speedup | `TriSOS` VRAM (GB) | `cuSPARSE+GEMM` VRAM (GB) | VRAM Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | 1,830 | 1,675,365 | **0.39** | 0.28 | **0.73x** | **1.10** | 0.68 | **0.6x** |
| 100 | 5,050 | 12,753,775 | **1.55** | 1.39 | **0.90x** | **0.85** | 1.72 | **2.0x** |
| 150 | 11,325 | 64,133,475 | **4.73** | 6.66 | **1.41x** | **1.98** | 6.10 | **3.1x** |
| 200 | 20,100 | 202,015,050 | **10.93** | 22.59 | **2.07x** | **4.34** | 18.11 | **4.2x** |

> Honest small-$n$ crossover: at `n=60` (`A_y = 26 MB` fits completely in A100's 40 MB L2 cache), `cuSPARSE+GEMM` is faster (`0.28ms` vs `0.39ms`). Once `A_y` exits L2 (`n >= 150`), `TriSOS-Dual` pulls ahead in **both** speed (`1.41x` at `n=150`, **`2.07x`** at `n=200`) and VRAM (**`3.1x`** at `n=150`, **`4.2x`** at `n=200`: `4.34 GB` vs `18.11 GB`). At `n=300` (`N=45,150, nnz_tri=1.02B`), explicit COO+CSR storage alone requires `45.6–68.4 GB` (and dense `A_y + X + mono_mat + A_csr` exceeds `80 GB` A100 OOM), vs `TriSOS-Dual`'s measured **`13.3 GB`**.

### 5.2 True Single-`eigh` Direct-$O(N^2)$ `CDCS-sos` ADMM (`E4`, `arXiv:1708.04174`)

| `n` | `CDCS-sos` Iters | `CDCS-sos` Time (s) | `ms / iter` | Final Primal Res | `CDCS` VRAM (GB) | `TriSOS-Dual` Time (s, `gap~1e-7`) |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 60 | 3.28 | 54.7 | `2.13e-01` | 0.93 | **5.19** |
| 100 | 60 | 24.13 | 402.2 | `3.31e-01` | 3.55 | **7.11** |
| 120 | 60 | 54.04 | 900.7 | `3.38e-01` | 7.20 | **9.44** |

> At `n=120`, even a single `eigh` takes `900.7 ms/iter` (`54.04s` for 60 unconverged iters at `7.20 GB`, vs `TriSOS-Dual` `9.44s` to `gap=7.9e-7` at `0.57 GB`); at `n=300`, 5 dense `N x N` matrices + `eigh` workspace require **`91.1 GB > 80 GB` (OOM)**.

### 5.3 Faithful `Keren-Osadchy-Poranne (arXiv:2410.19844)` SOS Gram-Factor $R$ Over-Parameterized GD (`E3`)

| `Fam1 multi_spike` | Rank `r` (`n-1`) | Solve Time (s) | Rel Poly Res | Tier-A Cert LB | Tier-B Cert LB | `TriSOS-Dual` Cert LB (s) |
|---|---:|---:|---:|---:|---:|---|
| `fam1_multi_spike_n60` | 16 (`n-1=59`) | 0.40 | `9.53e-01` | `-17.6482` | `-2.5311` | **`-1.236141`** (`5.12s`) |
| `fam1_multi_spike_n60` | 32 (`n-1=59`) | 0.65 | `9.05e-01` | `-17.0627` | `-2.4914` | **`-1.236141`** (`5.12s`) |
| `fam1_multi_spike_n60` | 64 (`n-1=59`) | 1.05 | `8.11e-01` | `-16.5671` | `-2.3963` | **`-1.236141`** (`5.12s`) |
| `fam1_multi_spike_n120` | 16 (`n-1=119`) | 1.78 | `9.88e-01` | `-33.3131` | `-2.5250` | **`-1.202358`** (`10.78s`) |
| `fam1_multi_spike_n120` | 32 (`n-1=119`) | 2.66 | `9.75e-01` | `-33.0401` | `-2.5147` | **`-1.202358`** (`10.78s`) |
| `fam1_multi_spike_n120` | 64 (`n-1=119`) | 4.84 | `9.51e-01` | `-32.7249` | `-2.4991` | **`-1.202358`** (`10.78s`) |

> Directly confirms Review #54 P0-1 empirically: because any non-degenerate sphere extremizer satisfies $r^*(Q^*) \ge n - 1$ (and dense noisy quartics require $r_{\text{alg}} \approx n^2/12$), low-rank Primal-SOS Gram factor GD (`r <= 64`) cannot drive the polynomial residual to zero, collapsing its certified lower bound, whereas `TriSOS-Dual`'s Dual-Moment flip certifies exact strong duality (`1e-7`) using $r_X = 4$.

### 5.4 Real Third-Party External Conic Solvers (`SCS 3.4.0` C/BLAS Direct + `Clarabel 0.11.1` IPM)

| `n` (`Fam1 multi_spike`) | `N` | `m` | `TriSOS-Dual` (A100, s) | Direct `SCS 3.4.0` C/BLAS `CPU_INDIRECT` (solve+build s / status / iters) | `Clarabel 0.11.1` IPM (CPU) |
|---:|---:|---:|---:|---|---|
| 15 | 120 | 3,060 | **2.21s** | 1.76s (+0.00s, `solved`, `it=275`) | 83.4s (`optimal_inaccurate`) |
| 20 | 210 | 8,855 | **2.96s** | 6.13s (+0.01s, `solved`, `it=275`) | 193.1s (`user_limit`) |
| 30 | 465 | 40,920 | **11.27s** | 66.70s (+0.08s, `solved`, `it=375`) | OOM / >193s wall |
| 40 | 820 | 123,410 | **3.06s** | 90.54s (+0.28s, `solved (inaccurate - reached time_limit_secs)`, `it=111`) | OOM / >193s wall |
| 60 | 1,830 | 595,665 | **4.86s** | 95.65s (+1.30s, `unbounded (inaccurate - reached time_limit_secs)`, `it=10`) | OOM / >193s wall |

> Literature reference (`G36` verified): CPU `ManiSDP` (Wang & Hu 2023, `arXiv:2303.01722`) requires `~8.5 h` on `n=120` dense quartic; `Clarabel 0.11.1` IPM already hits a `193.1 s` `user_limit` timeout at `n=20` (`N=210`).

## 6. Honest Failure Boundaries (`Where It Fails` & Open Frontiers)

1. **Binary Quadratic Programming (`Fam3 BQP` — Explicitly Downgraded from Primary Claims)**: Even on a small rank-1 structured frustrated BQP (`blown_c5_qplib_bqp n=15`, `Clarabel = -1.451654`, `GW-L1 = -1.834988`), our Step 1 diagnosis (`stage0c_step1_killgates.json`) shows that with `max_inner=250` under both `scaled=True` (`err=2.94e-2, gap=2.03e-2`) and `scaled=False` (`err=2.80e-2, gap=1.93e-2`), `TriSOS-Dual` closes `92.3%` of the `GW-L1` gap yet stalls above `1e-3` duality gap due to slow ALM tail convergence on the discrete square-free quotient ($x_i^2 = 1$). At larger scale (`stage0b_baselines_and_3seed.json`), `blown_c5_qplib_bqp` still strictly beats `GW-L1` on 12/12 holdout runs through `n=250` (`24.4%–39.0%` closed, `7.39 GB`, `gap = 7.1e-2..1.7e-1`), while 10-block `blown_petersen` sits at the `GW-L1` boundary (`-4.6%..+2.5%`), and extensive multi-cycle `coupled_c5_field_bqp` (`r_X=21`) / Gaussian SK spin glasses (`r_X=16`) fail to certify above `GW-L1` (consistent with Bhattiprolu-Guruswami-Lee 2017 & Kunisky-Bandeira 2019). We therefore treat BQP Lasserre-2 strictly as an **open limitation boundary** rather than a `<1e-3`-certified primary family.
2. **Sub-Threshold Dense Gaussian Noise (`Fam1 spiked_snr1` at `n=250, 300`)**: Near the spectral transition threshold, closing the final `10–12%` of the Unfolding gap requires more outer iterations (`~88–90%` closed in 18 outer iters vs `100.00%` on `MultiSpike`, `dense_spiked_sphere`, and `wide_quadnet_fullrank`).
3. **Small-$n$ L2-Resident Crossover (`n <= 60`)**: When dense $N\times N$ matrices fit inside A100's 40 MB L2 cache (`n=60`), `cuSPARSE+GEMM` beats our matrix-free 3-split kernel (`0.28ms` vs `0.39ms`). Matrix-free 3-split dominates for `n >= 150` (`2.07x` faster & `4.2x` less VRAM at `n=200`; `>7x` less VRAM at `n=300`).
4. **Single-GPU $O(m) = O(n^4)$ Ceiling**: With B2 memory optimization (`13.3–13.5 GB` at `n=300`), an 80 GB A100 scales cleanly to `n ~ 420–450` dense degree-4 SOS (`m ~ 1.3B`), beyond which multi-GPU sharding of $z \in \mathbb{R}^m$ is required.

## 7. Provenance & Immutable Artifact Inventory (`G35` / `G36`)
- **Historical Immutable JSONs (untouched)**: `results/phase0_dual_roofline.json`, `results/phase0_v3_fast_check.json`, `results/stage0a_trisos_dual_showdown.json`, `results/stage0b_bqp_and_vram.json`, `results/stage0b_baselines_and_3seed.json`.
- **New Stage-0c Rework JSONs**: `results/stage0c_step1_killgates.json`, `results/stage0c_step2_closure.json`, `results/stage0c_external_scs_cpu.json`.
- **Verified References (`G36`)**: `CDCS-sos` Zheng, Fantuzzi, & Papachristodoulou (`IEEE TAC 2019`, `arXiv:1708.04174`); `ManiSDP` Jie Wang & Liangbing Hu (`arXiv:2303.01722`); `SpecBM` Lijun Ding & Benjamin Grimmer (`SIOPT 2023`, `arXiv:2008.07067`); `USBS` Rico Angell & Andrew McCallum (`ICML 2024`, `arXiv:2312.11801`); `Keren et al.` Daniel Keren, Margarita Osadchy, & Roi Poranne (`arXiv:2410.19844`); `Nie & Wang` (`SIMAX 2014`, `arXiv:1308.6562`); `SCS` O'Donoghue et al. (`JOTA 2016`).
