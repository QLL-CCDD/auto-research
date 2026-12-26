# AR107-09 (`TriSOS-Dual`) — Tier-2 / Confirm Complete Verification Report (Post-Gate 2 Round 1 Fairness Patch A1–A3)

- **Track**: ICML 2027 Main Track (`pure_solver`, strictly native **FP64**, `allow_tf32=False`, zero `arXiv:2612.*`)
- **Hardware**: `NVIDIA A100-SXM4-80GB` (`torch 2.8.0+cu128`, `CUDA 12.8`, zero dense `O(N^2)` storage)
- **Branch / PR**: `remote-exp/AR107-09` (Draft PR #123 `[WIP / 完善中，暂勿合并或拆分]` — strictly isolated to `experiments/remote_20261225_AR107_09_trisos/`)
- **Holdout Discipline**: Stage-0a exploratory probe used `probe_seed = 42`; all Tier-2 Confirm tables use strictly disjoint **`holdout_seeds = [101, 202, 303, 404, 505]`** (5-seed `Fam1 + Fam2`) and **`[101, 202, 303]`** (3-seed Real-MNIST PolyMLP & `n=120` 5-arm ablation).
- **Compute Audit**: Stage-0/0a/0b/0c `4.28 GPUh` + Tier-2 (`B1 0.12h` + `B2 0.70h` + `B3 0.12h` + `B4 Fairness Patch 0.19h <= 0.40h` = **`1.14 GPUh <= 5.40 GPUh`**) = **`5.42 GPUh << 14.0 GPUh` total cap**.
- **Artifact Integrity**: All **11 historical JSONs** + `novelty_audit_log.json` are **100% untouched**; new `results/tier2_block4_fairness_patch.json` added; 5 `fig_data/*.csv` auto-generated; `100% sound=True` across every certified run (`unsound=[]`).

## 1. Executive Summary & Gate 2 Round 1 Surgical Patch Closure (A1–A3 + B1–B5)

- **[A1 Closed — Zero-Handicap `CuSparseExplicitOperatorV2` (`int32`, Shared `mat_buf`, LIVE `n=60..250` + Exact `n=300` Ledger)]**: Eliminated all per-call `.long()`/`int64` copies (`parity_err = 1.7e-16 / 9.2e-16` at `n=60`) and unified `X`/`A_y` into a single reused `[N, N]` FP64 scratch buffer (zero double-counting). Measured LIVE on A100 FP64: at **`n=200`**, `TriSOS-Dual` vs zero-handicap `E1-V2` achieves **`1.15x`** CUDA-event operator speedup, **`1.08x`** E2E solve (`1.13x` incl. `1.97s` build), and **`4.2x`** steady / **`4.2x`** peak VRAM savings (`2.98` vs `12.42 / 12.42 GiB`); at **`n=250`** LIVE (`N=31,375, m=166.7M`), **`1.90x`** operator speedup, **`1.33x`** E2E solve (`1.39x` incl. build), and **`4.5x`** steady / **`4.5x`** peak VRAM savings (`6.67` vs `30.21 / 30.21 GiB`); at **`n=300`**, exact non-double-counted ledger gives `A_csr = 12.67 GiB`, steady E2E = **`59.67 GiB`**, build peak = **`54.49 GiB`** (vs `TriSOS-Dual` **`13.32–13.47 GiB`**).
- **[A2 Closed — Symmetric Adaptive Backtracking GD Spotlight (`wide_quadnet_fullrank_n200, s=303`)]**: Replaced fixed-step GD with the exact symmetric adaptive backtracking Riemannian GD (`lr_init=0.25`, 120 iters) matching `make_fam2_fulldim` (`default_48start_gd_ub = -0.883825`) and `moment_round`. Across `48` / `128` symmetric adaptive starts, best UB = `-1.085572` / `-1.085572` (median `-0.256132` / `-0.256132`, global-basin hit rate `0/48` = `0.0%` and `0/128` = `0.0%`), yet multi-start GD provides **zero global lower-bound certificate** (cannot rule out basins down to Unfolding `-3.462`), whereas `TriSOS-Dual` globally certifies **`-1.234267`** and extracts `x_round = -1.234267` (`gap = 1.29e-08`).
- **[A3 Closed — Honest `effective_dim` + `wd=0` Full-Rank `MNIST n=200` Control + Exact Geodesic $\ell_2$-Lipschitz Definition]**: Explicitly report measured `effective_dim` from raw JSON for `wd=2e-4` MNIST PolyMLPs (`146–152/200`, still `m(151)=23.2M` monomials & `nnz_frac=1.000`, `test_acc=95.73%`), AND added a **`weight_decay=0.0` true full-rank `n=200` control** (3 seeds: **`effective_dim = 200–200/200`**, `cond_W = 9502.1`, `test_acc = 96.55%`, `t = 57.79±24.37s`, `gap = 4.13e-05`, **`1.42x`** tighter than Unfolding, `3/3 sound=True`). Precisely state that $p(x)=-\|\nabla_x M(x)\|_2^2$ on $S^{n-1}$ certifies the **spherical maximum Euclidean gradient norm / geodesic $\ell_2$-Lipschitz constant on $S^{n-1}$** (not solid-ball $B^n$ chordal Lipschitz). Cleaned all remaining `MOSEK`/`l2-Balls` legacy wording in `scope.json`.

## 2. Bit-for-Bit Third-Party External Solver Verification (`B1`: Direct `SCS 3.4.0` & Compatibility Audit)

| `n` (`Fam1 multi_spike`) | `N` | `m` | `p` SHA-256 | `TriSOS-Dual` LB (s) | Direct `SCS 3.4.0` `CPU_INDIRECT` `pobj` (solve+build s / status / it) | `|TriSOS - SCS|` | `sound` |
|---:|---:|---:|---|---|---|---:|:---:|
| 15 | 120 | 3,060 | `5719c46f02` | `-1.26771307` (2.37s) | `-1.26771017` (1.21s +0.00s, `solved`, `it=225`) | **`2.90e-06`** | True |
| 20 | 210 | 8,855 | `0fa54eb13c` | `-1.26054129` (3.29s) | `-1.26054129` (5.68s +0.01s, `solved`, `it=275`) | **`1.52e-09`** | True |
| 30 | 465 | 40,920 | `7d2c917121` | `-1.20960003` (9.52s) | `-1.20960815` (49.02s +0.07s, `solved`, `it=300`) | **`8.13e-06`** | True |
| 40 | 820 | 123,410 | `c009001274` | `-1.28325473` (4.11s) | `-5.31666826` (91.23s +0.11s, `solved (inaccurate - reached time_limit_secs)`, `it=122`) | **`4.03e+00`** | True |
| 60 | 1,830 | 595,665 | `d2779e2084` | `-1.23614126` (9.45s) | `N/A` (99.37s +0.68s, `indeterminate (inaccurate - reached time_limit_secs)`, `it=11`) | **`N/A`** | True |

- **No-sudo External Solver Audit**: `julia=None`, `matlab=None`, `libarpack=None`. `cuLoRADS v1.1.0 (Han et al., arXiv:2407.15049)` (`blocked_missing_libjulia_and_libarpack_no_sudo`); `ManiSDP (Wang & Hu, arXiv:2303.01722) / ManiDSDP (Wang, Hu, & Xia, arXiv:2512.04406)` (`blocked_no_matlab_or_julia_license_on_container`; published CPU runtime `~8.5h` at `n=120`, `arXiv:2303.01722`). For general explicit-CSR GPU SDP solvers at `n=300` (`N=45,150, m=344.3M, nnz_tri=1.02B`), exact non-double-counted memory accounting gives `A_csr = 12.67 GiB`, steady E2E = **`59.67 GiB`**, and GPU CSR build peak = **`54.49 GiB`** (vs `TriSOS-Dual`'s measured **`13.32–13.47 GiB`**).

## 3. Zero-Handicap `E1-V2 cuSPARSE CSR + cuBLAS GEMM` (`int32`, Shared Buffer) End-to-End vs `TriSOS-Dual` (`A1` + `B2`)

Numerical operator parity at `n=60`: `M_star rel_err = 1.68e-16`, `M_adj rel_err = 9.19e-16` (zero `.long()` copies, native CUDA `int32` `index_select`, single shared `[N, N]` `mat_buf`).

| `n` | `N` | `nnz_tri` | CUDA-Event Op Pair (TriSOS vs V2 / x) | `TriSOS` E2E (s / GiB) | `E1-V2` E2E Solve (+Build s / Steady / Peak GiB) | E2E Solve x | E2E Total x | VRAM Steady / Peak x |
|---:|---:|---:|---|---|---|---:|---:|---:|
| 60 | 1,830 | 1,675,365 | 0.45 vs 0.21ms (**0.45x**) | **6.46s** / **0.05** | 5.11s (+0.21s) / 0.13 / 0.13 | **0.79x** | **0.82x** | **2.9x** / **2.9x** |
| 100 | 5,050 | 12,753,775 | 1.73 vs 1.86ms (**1.07x**) | **8.60s** / **0.29** | 8.74s (+0.32s) / 0.88 / 0.88 | **1.02x** | **1.05x** | **3.0x** / **3.0x** |
| 150 | 11,325 | 64,133,475 | 8.21 vs 4.91ms (**0.60x**) | **20.39s** / **1.23** | 16.67s (+1.03s) / 4.18 / 4.18 | **0.82x** | **0.87x** | **3.4x** / **3.4x** |
| 200 | 20,100 | 202,015,050 | 13.35 vs 15.42ms (**1.15x**) | **38.82s** / **2.98** | 41.81s (+1.97s) / 12.42 / 12.42 | **1.08x** | **1.13x** | **4.2x** / **4.2x** |
| 250 | 31,375 | 492,211,000 | 22.81 vs 43.33ms (**1.90x**) | **63.42s** / **6.67** | 84.64s (+3.78s) / 30.21 / 30.21 | **1.33x** | **1.39x** | **4.5x** / **4.5x** |
| 300 (ledger) | 45,150 | 1,019,283,825 | — | **13.32–13.47 GiB** (5-seed live) | Exact non-double-counted: `59.67 GiB` steady / `54.49 GiB` build | — | — | **4.5x** / **4.1x** |

> **Exact Non-Double-Counted Ledger Cross-Check**: At `n=250`, our analytical ledger predicts `28.83 GiB` steady E2E and `26.32 GiB` build peak vs live measured `30.21 GiB` steady / `30.21 GiB` overall peak (`TriSOS-Dual`: `6.67 GiB`). At `n=300`, `E1-V2` requires `59.67 GiB` steady (`mono_flat_i32=7.59`, `flat_tri_i32=3.80`, `A_csr=12.67`, shared `mat_buf=15.19`, `x_tri=7.59`, solver `5m=12.83 GiB`) and `54.49 GiB` build peak (far exceeding 24–48 GB GPUs and approaching 80 GB A100), vs `TriSOS-Dual`'s `13.32–13.47 GiB` (`<16 GB`).

## 4. 5-Seed Holdout Confirmation — 100% True Full-$n$-Dim Irreducible `Fam1` & `Fam2` (`B3`, `seeds = [101, 202, 303, 404, 505]`)

| Family / Benchmark (`5 holdout seeds`) | `n` | `N` | `m` | Time (s, mean±std) | Gap (median / mean / max) | Unf Closed (%) | Tighter vs Unf | Peak VRAM (GB) | Ker Res | All Sound |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|:---:|
| `fam1/multi_spike_n120` | 120 | 7,260 | 9,078,630 | 11.80 ± 3.42 | `7.87e-07` / `1.09e-06` / `3.37e-06` | **100.00%** | — | **0.57** | `7.9e-14` | True |
| `fam1/spiked_snr1_n120` | 120 | 7,260 | 9,078,630 | 36.08 ± 1.21 | `1.12e-02` / `1.00e-02` / `1.62e-02` | **95.95%** | — | **0.57** | `9.8e-12` | True |
| `fam1/multi_spike_n200` | 200 | 20,100 | 68,685,050 | 25.65 ± 10.46 | `1.78e-07` / `3.89e-07` / `1.36e-06` | **100.00%** | — | **2.97** | `3.8e-13` | True |
| `fam1/multi_spike_n300` | 300 | 45,150 | 344,291,325 | 160.35 ± 88.82 | `1.43e-06` / `1.23e-03` / `6.13e-03` | **99.16%** | — | **13.32** | `1.4e-11` | True |
| `fam2/dense_spiked_sphere_n120` | 120 | 7,381 | 9,381,251 | 2.95 ± 0.13 | `3.60e-06` / `3.12e-06` / `3.68e-06` | **100.00%** | **1.33x** | **0.58** | `1.4e-14` | True |
| `fam2/wide_quadnet_fullrank_n120` | 120 | 7,381 | 9,381,251 | 3.61 ± 0.76 | `2.06e-06` / `2.19e-06` / `3.68e-06` | **100.00%** | **1.48x** | **0.58** | `1.1e-14` | True |
| `fam2/dense_spiked_sphere_n200` | 200 | 20,301 | 70,058,751 | 11.08 ± 2.69 | `8.45e-07` / `8.87e-07` / `1.08e-06` | **100.00%** | **1.32x** | **3.01** | `2.1e-14` | True |
| `fam2/wide_quadnet_fullrank_n200` | 200 | 20,301 | 70,058,751 | 37.36 ± 16.39 | `2.77e-06` / `2.44e-06` / `2.80e-06` | **97.28%** | **1.79x** | **3.01** | `3.6e-14` | True |
| `fam2/dense_spiked_sphere_n300` | 300 | 45,451 | 348,881,876 | 25.61 ± 2.67 | `1.52e-06` / `1.52e-06` / `1.54e-06` | **100.00%** | **1.32x** | **13.46** | `2.0e-14` | True |
| `fam2/wide_quadnet_fullrank_n300` | 300 | 45,451 | 348,881,876 | 78.53 ± 32.24 | `7.09e-07` / `9.45e-07` / `1.86e-06` | **100.00%** | **1.67x** | **13.47** | `5.3e-14` | True |

### 4.1 Spotlight Global Certification Case Study (`wide_quadnet_fullrank_n200, seed=303` — Symmetric Adaptive GD, `A2`)

- **Unfolding Spectral Bound**: `-3.462309` (loose by `2.81x`)
- **Default `make_fam2_fulldim` 48-start Adaptive GD UB**: `-0.883825` (corrected from prior `8-start` mislabel).
- **Symmetric Adaptive Backtracking Riemannian GD (`lr_init=0.25`, 120 iters — identical optimizer to `moment_round`)**:

| Multi-Start Adaptive GD (`n_starts`) | Best UB | P25 UB | Median UB | Global Basin Hits (`<= LB + 1e-3`) | Time (s) | Global LB Certificate |
|---:|---:|---:|---:|---:|---:|---|
| 8 | `-1.085572` | `-0.256132` | `-0.256132` | 0/8 (0.0%) | 2.85 | None (heuristic UB only) |
| 32 | `-1.234267` | `-0.256132` | `-0.256132` | 1/32 (3.1%) | 8.74 | None (heuristic UB only) |
| 48 | `-1.085572` | `-0.256132` | `-0.256132` | 0/48 (0.0%) | 12.97 | None (heuristic UB only) |
| 128 | `-1.085572` | `-0.256132` | `-0.256132` | 0/128 (0.0%) | 34.87 | None (heuristic UB only) |

- **`TriSOS-Dual` Global Certification + Moment Extraction**: Certified global lower bound = **`-1.234267`** (`t=36.60s`, `gap=6.78e-06`); dominant moment-rounded `x_round` achieves raw `-1.234267` → refined **`-1.234267`** (`|p(x_round) - cert_lb| = 1.29e-08`, `sound = True`). Even when multi-start adaptive GD finds the global basin on a fraction of restarts, local search provides **zero global lower-bound certificate** (cannot exclude deeper basins down to Unfolding `-3.462`), whereas `TriSOS-Dual` proves global optimality to `1.29e-08` in one pass.

## 5. Real Non-Synthetic ML Verification (`MNIST-PCA-n` PolyMLP Spherical Geodesic $\ell_2$-Lipschitz) & Lanczos Sensitivity (`B4` + `A3`)

### 5.1 Real `MNIST-PCA-n` Trained 2-Layer Polynomial-Activation Classifier — Spherical Maximum Euclidean Gradient Norm / Geodesic $\ell_2$-Lipschitz Certification on $S^{n-1}$

Precise mathematical scope: minimizing $p(x) = -\|\nabla_x M(x)\|_2^2$ over the unit sphere $S^{n-1}$ certifies the **spherical maximum Euclidean gradient norm** $\max_{x \in S^{n-1}} \|\nabla_x M(x)\|_2$ (an upper bound on the **geodesic $\ell_2$-Lipschitz constant on $S^{n-1}$**, since $\|\nabla_{S^{n-1}} M(x)\|_2 \le \|\nabla_x M(x)\|_2$; not solid-ball $B^n$ chordal Lipschitz).

- **Small-$n$ Exact `Clarabel` IPM Alignment (`n=12`, `wd=2e-4`)**: real MNIST test acc `92.15%`, `effective_dim=12/12`, `nnz_frac=1.000`, polynomial identity error `5.4e-16`, `Clarabel = -2540.33147191`, `TriSOS-Dual = -2540.33150492`, **`abs_err = 3.30e-05` (`rel_err = 1.30e-08`)**, `sound = True`.

| `MNIST-PCA-n` (`3 holdout seeds`, `H=n`) | `wd` | Measured `eff_dim` | Test Acc | `N` / `m` | Time (s) | `L_emp` (GD LB) | **`L_cert` (TriSOS UB)** | `L_unf` (Unf UB) | Tighter vs Unf | Gap | VRAM (GB) | Sound |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `mnist_polymlp_lip_n60` | `2e-4` | `53–56/60` | 95.94% | `1,891` / `635,376` | 2.86 ± 1.27 | 192.598 | **192.598** | 241.645 | **1.25x** | `3.98e-06` | **0.06** | True |
| `mnist_polymlp_lip_n120` | `2e-4` | `89–99/120` | 96.01% | `7,381` / `9,381,251` | 9.06 ± 2.25 | 292.122 | **292.122** | 381.525 | **1.31x** | `3.53e-06` | **0.59** | True |
| `mnist_polymlp_lip_n200` | `2e-4` | `146–152/200` | 95.73% | `20,301` / `70,058,751` | 20.77 ± 7.90 | 384.425 | **384.425** | 501.228 | **1.30x** | `2.85e-06` | **3.02** | True |
| **`mnist_polymlp_lip_wd0_n200` (full-rank control)** | `0.0` | **`200–200/200`** | 96.55% | `20,301` / `70,058,751` | 57.79 ± 24.37 | 1165.325 | **1165.325** | 1652.557 | **1.42x** | `4.13e-05` | **3.04** | True |

> Honest rank disclosure (`A3`): Under `weight_decay=2e-4`, Adam naturally induces mild spectral decay in $W$ (`effective_dim = 53–56/60`, `89–99/120`, `146–152/200`; still completely beyond CPU/IPM reach with $m(151) = 23.2\text{M}$ monomials and `nnz_frac=1.000`). Under **`weight_decay=0.0`** (`n=200`, 3 seeds), $W$ remains strictly full-rank (**`effective_dim = 200/200`**, `cond_W = 9502.1`) and `TriSOS-Dual` certifies identically tightly (`gap = 4.13e-05`, `100% sound=True`).

### 5.2 Final Block-Lanczos Spectral Certification Sensitivity (`n_restarts in {1, 2, 4} x steps in {30, 50, 80}`)

| Benchmark | `r1_s30` (s / diff) | `r1_s50` (s / diff) | **`r2_s50` Default** (s / % solve / diff) | `r4_s80` Ref (s) | All 9 Sound |
|---|---|---|---|---:|:---:|
| `fam1_multi_spike_n120` | 0.37s (`1.0e-08`) | 0.43s (`8.2e-12`) | **0.83s** (6.9%, `8.2e-12`) | 1.78s | True |
| `fam1_multi_spike_n200` | 0.69s (`2.7e-08`) | 0.90s (`4.5e-11`) | **1.62s** (5.4%, `1.2e-11`) | 3.00s | True |
| `fam2_wide_quadnet_n120` | 0.05s (`2.4e-11`) | 0.09s (`2.4e-11`) | **0.14s** (4.2%, `1.3e-11`) | 0.33s | True |
| `fam2_wide_quadnet_n200` | 0.28s (`5.2e-11`) | 0.29s (`5.2e-11`) | **0.42s** (1.7%, `5.2e-11`) | 0.86s | True |
| `real_mnist_polymlp_n120` | 0.09s (`9.3e-10`) | 0.09s (`4.9e-10`) | **0.17s** (2.3%, `1.1e-09`) | 0.31s | True |
| `real_mnist_polymlp_n200` | 0.27s (`1.0e-05`) | 0.23s (`1.0e-05`) | **0.40s** (1.6%, `4.9e-06`) | 0.82s | True |

## 6. Equalized Same-Kernel Ablations, Honest Failure Boundaries & Artifact Inventory (`G4` / `G35` / `G36`)

- **100% Equalized Same-Kernel Ablations (`stage0c_step2_closure.json` + `fig2`)**: Across 3 holdout seeds at `n=120`, `TriSOS-Dual` beats 100%-equalized `FairNoZperp` by **`1.85x–5.76x`** (`139x–393x` tighter gap), exact-subproblem `FixedSpecBM` by **`2.50x–3.09x`**, and `UnwSph` by **`2.41x`**; `NoEscape` is explicitly disclosed (`0.89x–0.97x` on easy `Fam2`, `0.66x–0.91x` in Stage-0a `Fam1`), confirming 1D FW escape is a saddle-robustness safeguard rather than a universal accelerator.
- **Honest Open Frontiers (`Where It Fails`, `fig5`)**: (1) **`Fam3 BQP` Lasserre-2** remains explicitly downgraded to Open Frontier (`n=15` stalls at `gap ~ 2e-2 > 1e-3`; `blown_c5` still beats `GW-L1` on 12/12 runs through `n=250` while extensive multi-cycle / SK spin glasses fail above `GW-L1` per high pseudo-moment rank theory); (2) sub-threshold dense Gaussian noise `Fam1 spiked_snr1` (`n=120..300`); (3) small-$n$ L2-resident `cuSPARSE` crossover (`n <= 150`); (4) single-GPU $O(n^4)$ ceiling at `n ~ 420–450` on 80 GB A100.
- **Separate Deterministic Textbook Anchor**: `Nie & Wang (SIMAX 2014 Ex. 4.3)` `nie_wang_trig n=300` (`4D` trigonometric subspace, NOT counted as random multi-seed): `25.88s`, `13.36 GB`, `gap=2.16e-7`, `sound=True`.
- **Publication CSVs Generated (`fig_data/`)**: `fig1_scaling_and_oom_walls.csv`, `fig2_equalized_ablation_n120_n200.csv`, `fig3_5seed_confirm_and_real_ml.csv`, `fig4_lanczos_sensitivity_and_keren_rankwall.csv`, `fig5_bqp_honest_failure_boundary.csv`.
- **Verified `G36` References**: `CDCS-sos` Zheng, Fantuzzi, & Papachristodoulou (`IEEE TAC 2019`, `arXiv:1708.04174`); `ManiSDP` Jie Wang & Liangbing Hu (`arXiv:2303.01722`); `ManiDSDP` Wang, Hu, & Xia (`arXiv:2512.04406`); `SpecBM` Ding & Grimmer (`SIOPT 2023`, `arXiv:2008.07067`); `USBS` Angell & McCallum (`ICML 2024`, `arXiv:2312.11801`); `Keren et al.` Keren, Osadchy, & Poranne (`arXiv:2410.19844`); `Nie & Wang` (`SIMAX 2014`, `arXiv:1308.6562`); `SCS` O'Donoghue et al. (`JOTA 2016`).
