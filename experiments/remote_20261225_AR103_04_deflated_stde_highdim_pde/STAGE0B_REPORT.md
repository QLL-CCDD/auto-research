# Stage-0b Complete Report & Gate 1 Surgical Rework (`STOP` Proposal) · `AR103-04` (`Deflated-STDE`)

- **ID**: `AR103-04` (`lane: AR103`, `track: solver_wm_neural_op`, `target_venue: ICML 2027 Main Track`)
- **Branch**: `remote-exp/AR103-04`
- **Status Recommendation**: **HONEST `STOP` PROPOSAL** (triggered deterministically by the pre-registered Gate 1 Rework A1/A2 falsification gate; full raw evidence preserved in `stage0b_gate1_rework_fp64.json` and `stage0b_gate1_rework.json`; ALL 13 prior JSONs preserved completely untouched).
- **Hardware & Precision (`G12`)**: Stage-0a/0b main suite on single RTX 4090 48GB (`autodl-4090-48g-1`, `autodl4090a-gpu0`); Gate 1 Surgical Rework (`A1–A3`) on single RTX 4090 48GB (`autodl-4090-48g-2`, `autodl4090b-gpu0`, because `autodl4090a-gpu0` was at 95% util), all scheduled via `a2r.pipelines.task_factory launch`, **JAX 0.12.2 strict FP32 (`jax_default_matmul_precision="highest"`)**, FP64 used strictly for exact analytical references & numerical certificates.
- **GPU Budget**: Stage-0a + Proposal B + Stage-0b = `4.96 GPUh`; Gate 1 Surgical Rework = `0.98 GPUh` (`3513.35s` conclusive 4-block 3-seed suite) + `~0.16 GPUh` diagnostic probes = **`~1.14 GPUh <= 1.20 GPUh`** hard cap.
- **Frozen Hyperparameters**: `Deflated-STDE` locked verbatim at **`k=8, r=4`** (`Shifted-CholQR3 + k×k eigh` effective-rank $r_{\text{eff}}$ truncation, $(d-r_{\text{eff}})/r$ remainder scaling, locked i.i.d. Gaussian $G^{(a)}$, asymmetric half-backprop `2*sg(r1)*r2`) across ALL benchmarks, `probe_seeds=[0, 1, 2]`, `d in {100, 500}`.
- **Disjoint Evaluation (`G5`)**: 10,000 fixed held-out test points per `(pde, d)` drawn from disjoint PRNG key `999999 + d`, never seen during training.

---

## Gate 1 Surgical Rework (A1–A4) · Conclusive `STOP` Evidence (`stage0b_gate1_rework.py`, `stage0b_gate1_rework_fp64.json`, `stage0b_gate1_rework.json`)

Following Gate 1 Cold Audit (`HOLD`, `chat:c-a1132b0493`), we executed a bounded 1-round surgical rework (`<= 1.20 GPUh`, 3 seeds `[0, 1, 2]`) closing all four Grade-A blockers (`A1–A4`). **The rework unambiguously falsified the core end-to-end training claim of `Deflated-STDE`**, revealing a clean structural **PINN Learnability vs. Subspace-Rank Catch-22**:

### 1. A1.1 & A2: On ALL 3 Fixed-12D Benchmarks (`d=500`), 0-HVP `Veto-1H (Batch-Grad-SVD)` & Wall-Clock-LR `STDE` Beat `Deflated-STDE`
- **FP64 Phase Diagram (`stage0b_gate1_rework_fp64.json`)**: All three prior winning benchmarks (`pde1_iso`, `pde4_multipeak_sg`, `pde5_minimal_surface`) have low global gradient rank `r_eff(G_batch) = 2.42–7.96` (`d=100`) and `2.50–7.78` (`d=500`), allowing a **0-HVP, 0-batched-QR global basis `Batch-Grad-SVD` (`k=8`)** to capture **`86.9%–95.1%`** of trace-free Hessian energy (`Adv(top8 - batchSVD) = +0.036 to +0.116`).
- **3-Seed Wall-Clock-Synchronized Cosine LR Results (`d=500`, `B=128`, `seeds=[0, 1, 2]`, `stage0b_gate1_rework.json`)**:
  - **`d=500 pde1_iso` (`35.0s`, WC-LR)**:
    - **`stde_asym_m20` (official `sail-sg/stde`, 0 HVP)**: **`0.087055 ± 0.017757`** (`1.470 ms/st`, seeds `[0.104428, 0.062665, 0.094072]`) — **#1 OVERALL** (once A2 fixed the step-count `est_steps` LR bug that had prematurely annealed faster `STDE`/`SDGD` arms!).
    - **`veto1h_batch_grad_svd` (`k=8, r=4`, 0 HVP, 0 batched QR)**: **`0.093077 ± 0.021684`** (`1.772 ms/st`, seeds `[0.066848, 0.092431, 0.119951]`) — **#2 OVERALL**.
    - **`deflated_asym_T1` (`k=8, r=4`)**: **`0.104124 ± 0.016604`** (`2.014 ms/st`, seeds `[0.088162, 0.127020, 0.097191]`) — **#3 (LOST to both `STDE(m=20)` [`0.84×`] and `Batch-Grad-SVD` [`0.89×`])**.
    - `stde_asym_m28`: `0.110800 ± 0.007903` (`1.868 ms/st`); `sdgd_asym_m28`: `0.125508 ± 0.000493` (`1.824 ms/st`); `veto1g_grad1_deflate`: `0.136300 ± 0.002197` (`2.606 ms/st`).
    - *(Cross-check under isolated GPU load in `probe_truth.py`, `seed=0`, `1.188 ms/st`: `veto1h_bsvd(k=8) = 0.035465` STILL beat `deflated_asym_T1 = 0.038674`, while `stde_asym_m28` closed to `0.063414`.)*
  - **`d=500 pde4_multipeak_sg` (`40.0s`, WC-LR)**:
    - **`veto1h_batch_grad_svd` (0 HVP)**: **`0.144940 ± 0.009217`** (`1.777 ms/st`, seeds `[0.149470, 0.132090, 0.153261]`) — **beats `deflated_asym_T1` (`0.192755 ± 0.003219`, `2.010 ms/st`) by `1.33×`** and `stde_asym_eq(m=28)` (`0.211489 ± 0.004433`, `1.866 ms/st`) by `1.46×`!
  - **`d=500 pde5_minimal_surface` (`40.0s`, WC-LR)**:
    - **`veto1h_batch_grad_svd` (0 HVP)**: **`0.435154 ± 0.004599`** (`2.155 ms/st`, seeds `[0.428780, 0.437223, 0.439460]`) — **beats both `deflated_asym_T1` (`0.462267 ± 0.028884`, `2.448 ms/st`) and `stde_asym_eq(m=28)` (`0.463026 ± 0.015175`, `2.331 ms/st`)**!
  - **Bottom Line (A1.1)**: 0-HVP `Batch-Grad-SVD` beat `Deflated-STDE` on **3/3 (`100%`)** fixed-12D benchmarks at `d=500`.

### 2. A1.2: True Full-$d$ Pointwise-Rotating PDEs — Exact $r=0$ Variance Proof vs. End-to-End Training Catch-22
- We constructed two brand-new, FP64-verified (`rot_ortho_err <= 1.19e-15`, `pde7_abs_err = 0.0`, `pde8_abs_err <= 3.55e-15`) full-$d$ pointwise-rotating non-`tanh` nonlinear PDEs that simultaneously break BOTH `Batch-Grad-SVD` and `Grad-1-Deflation`:
  - **`pde7_rot_quasilinear_ms`** (Quasilinear Minimal Surface + algebraic Lorentzian shells across $K=6$ Householder-rotated full-$d$ blocks): `r_eff(G) = 35.99` (`d=100`) / `62.69` (`d=500`), `dev_batch_svd_capture = 0.154`, `dev_grad1_capture = 0.142`, **`Adv(vs_grad1) = +0.545`, `Adv(vs_bSVD) = +0.533`**.
  - **`pde8_rot_sparse_ridge_lor`** (Full-$d$ Sparse-Localized Rotated Multi-Ridge Sine-Gordon, $M = d$ Lorentzian ridges): `r_eff(G) = 33.56` (`d=100`) / `80.24` (`d=500`), `r_eff(M_dev) = 6.71`, `top8 = 0.857`, `dev_grad1_capture = 0.145`, `dev_batch_svd_capture = 0.165`, **`Adv(vs_grad1) = +0.713`, `Adv(vs_bSVD) = +0.692`**.
- **Direct $r=0$ Variance-Floor Proof at Exact $u^*$ (`pde8_rot_sparse_ridge_lor`, `d=100`, 32 pts × 64 MC, `stage0b_gate1_rework_fp64.json`)**:
  - `Deflated-STDE (k=8, r=4)`: **`34.92`** vs `Grad-1 (r=15)`: `86.52` (**`2.48×`**) vs `STDE (m=16)`: `109.30` (**`3.13×`**) vs `Batch-Grad-SVD (k=8, r=4)`: `319.79` (**`9.16×`**) — proving **zero implementation bugs** and confirming the mathematical $r=0$ variance-reduction theorem holds strictly on full-$d$ rotating Hessians.
- **End-to-End Training Failure — The PINN Learnability vs. Subspace-Rank Catch-22 (`d=100`, `30.0s`, WC-LR, 3 seeds, `stage0b_gate1_rework.json`)**:
  - **`d=100 pde7_rot_quasilinear_ms` (SiLU MLP)**: `stde_asym_eq` **`0.710512 ± 0.005810`** (#1), `sdgd_asym_eq` `0.739162 ± 0.013478` (#2), `veto1h_batch_grad_svd` `0.740087 ± 0.012484` (#3), `veto1g_grad1_deflate` `0.768370 ± 0.006434` (#4), `veto1a_orth_asym_eq` `0.768882 ± 0.005400` (#5), `exact_factor_steelman` `0.774820 ± 0.003741` (#6), **`deflated_asym_T1` `0.778861 ± 0.004556` (#7/7 — DEAD LAST, `0.91×` vs `STDE`)**!
  - **`d=100 pde8_rot_sparse_ridge_lor` (tanh MLP)**: `sdgd_asym_eq` **`0.743781 ± 0.002253`** (#1), `veto1h_batch_grad_svd` `0.744086 ± 0.002286` (#2), **`deflated_asym_T1` `0.744846 ± 0.001149` (#3 — `1.00×` tie)**, `veto1g_grad1_deflate` `0.744876 ± 0.001555` (#4), `stde_asym_eq` `0.745116 ± 0.001089` (#5), `veto1a_orth_asym_eq` `0.747518 ± 0.000703` (#6).
  - **Root Cause**: Whenever sharp curvature genuinely rotates across $r_{\text{eff}}(G_{\text{batch}}) \gg k$ global directions in $\mathbb{R}^d$, standard PINN MLPs (both `tanh` and `SiLU`) stall in the high-residual optimization/capacity regime (`rel_l2 = 0.71–0.78`), where squared PDE residual $r(x)^2$ completely swamps the $r=0$ trace-estimation noise floor. Conversely, whenever a standard MLP *does* reach the low-residual $r \to 0$ regime (`rel_l2 < 0.05`), the target either lies in a low-rank global subspace (where 0-HVP `Batch-Grad-SVD` beats `Deflated-STDE`) or has a flat/isotropic Hessian (like `lit_official_elliptic` / `guardrail_smooth`, where `STDE`/`SDGD` matches `Deflated-STDE`).

### 3. A3: `T=5` De-Confounding & Honest `SOAP` Core Claim Withdrawal
- **`T=5` De-Confounding (`d=500 pde1_iso`, `35.0s`, WC-LR, 3 seeds)**:
  - `deflated_asym_T1` (fresh batch, fresh $Q$): `0.104124 ± 0.016604` (`2.014 ms/st`)
  - `deflated_T1_reuse5` (reuse batch ×5, **fresh $Q$**): **`0.548235 ± 0.004978`** (`1.977 ms/st`)
  - `deflated_T5_reuse5` (reuse batch ×5, **cached $Q$**): **`0.576884 ± 0.017691`** (`1.514 ms/st`)
  - **Conclusion**: **94%** of the previously reported `T=5` degradation (`0.104 → 0.577`) was caused by 5× collocation-batch reuse overfitting (`0.104 → 0.548`), NOT stale-$Q$ drift (`0.548 → 0.577`, only `1.05×`).
- **Honest `SOAP` Withdrawal**: We formally withdraw the "unlocks second-order `SOAP`" core claim (`Adam` beats `SOAP` at both `d=100` [`0.01188 vs 0.01423`] and `d=500` [`0.04169@40s vs 0.08766@90s`]); `SOAP` is downgraded to a secondary optimizer-stability observation (`d=100` `2.32×`, `d=500` `1.19–1.23×` mean / `3.3–5.2×` std reduction).

### 4. Rework Summary Tables (Directly from `stage0b_gate1_rework_fp64.json` & `stage0b_gate1_rework.json`)

| PDE (`d=100` Phase Diagram, `B=128`) | `r_eff(G_batch)` (`d=100` / `d=500`) | `r_eff(M_dev)` | `top8_E` | `grad1_E` | `batchSVD_E` | `Adv(vs_g1)` | `Adv(vs_bSVD)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pde1_iso` (fixed 12D) | `2.42` / `2.50` | `2.257` | `0.9886` | `0.5013` | **`0.9505`** | `+0.4873` | `+0.0381` |
| `pde4_multipeak_sg` (fixed 12D) | `6.98` / `6.80` | `3.854` | `0.9788` | `0.2238` | **`0.9432`** | `+0.7551` | `+0.0357` |
| `pde5_minimal_surface` (fixed 12D) | `7.96` / `7.78` | `3.209` | `0.9846` | `0.1129` | **`0.8689`** | `+0.8716` | `+0.1157` |
| **`pde7_rot_quasilinear_ms` (full-$d$ rot)** | **`35.99` / `62.69`** | `12.396` | `0.6872` | `0.1421` | **`0.1540`** | `+0.5452` | **`+0.5333`** |
| **`pde8_rot_sparse_ridge_lor` (full-$d$ rot)** | **`33.56` / `80.24`** | `6.710` | `0.8571` | `0.1445` | **`0.1647`** | `+0.7126` | **`+0.6924`** |

| Block & Benchmark (`seeds=[0,1,2]`, WC-LR) | `Deflated-STDE (T=1)` | `Veto-1H (Batch-Grad-SVD)` | `STDE` (official) | `SDGD` | `Veto-1G (Grad-1)` | Winner |
|---|---:|---:|---:|---:|---:|---|
| **B1** `d=500 pde1_iso` (35s) | `0.104124 ± 0.016604` | `0.093077 ± 0.021684` | **`0.087055 ± 0.017757`** (`m=20`) / `0.110800` (`m=28`) | `0.125508 ± 0.000493` | `0.136300 ± 0.002197` | **`STDE(m=20)` > `Batch-Grad-SVD` > `Deflated`** |
| **B2a** `d=500 pde4_multipeak_sg` (40s) | `0.192755 ± 0.003219` | **`0.144940 ± 0.009217`** | `0.211489 ± 0.004433` (`m=28`) | — | — | **`Batch-Grad-SVD` (`1.33×` over `Deflated`)** |
| **B2b** `d=500 pde5_minimal_surface` (40s) | `0.462267 ± 0.028884` | **`0.435154 ± 0.004599`** | `0.463026 ± 0.015175` (`m=28`) | — | — | **`Batch-Grad-SVD` (`1.06×` over `Deflated`)** |
| **B3** `d=100 pde7_rot_quasilinear_ms` (30s, SiLU) | `0.778861 ± 0.004556` | `0.740087 ± 0.012484` | **`0.710512 ± 0.005810`** (`m=16`) | `0.739162 ± 0.013478` | `0.768370 ± 0.006434` | **`STDE` (#1); `Deflated` #7/7 (`0.91×`)** |
| **B4** `d=100 pde8_rot_sparse_ridge_lor` (30s, tanh) | `0.744846 ± 0.001149` | `0.744086 ± 0.002286` | `0.745116 ± 0.001089` (`m=16`) | **`0.743781 ± 0.002253`** | `0.744876 ± 0.001555` | **Tie (`1.00×`, high-residual floor)** |

---

## Historical Stage-0b Archive (Pre-Rework, Preserved Verbatim Without Modification)

*(Note: Historical tables below used step-count LR `est_steps = max(int(budget_s * 600), 5000)` and pre-dated `Veto-1H Batch-Grad-SVD`; all 13 raw JSON files remain completely untouched for audit provenance.)*

### 《冷水四问》Historical Top-Line Summary (Superseded by Gate 1 Rework Addendum Above)

- **Q1 ($\Delta_{\text{net}}$ — Equal-Wall-Clock Final Relative $L_2$ Error, 3 Seeds `mean ± std`)**:
  - Across **ALL 3 core multi-directional PDEs** (`pde1_iso`, `pde4_multipeak_sg`, `pde5_minimal_surface`) × **BOTH dimensions (`d=100`, `d=500`)** × **ALL 3 seeds** (`18/18` seed-benchmark pairs), `Deflated-STDE (T=1, Adam)` achieves **100% #1 rank** against every non-oracle baseline:
    - **`d=100` (35s × 3 seeds)**:
      - `pde1_iso`: **`0.01188 ± 0.00046`** vs `Grad-1-Deflate 0.01832` (**`1.54×`**, and **`1.69×`** at 45s), `T=5 0.01949` (**`1.64×`**), `Veto-1A 0.02282` (**`1.92×`**), `STDE 0.02290` (**`1.93×`**), `SDGD 0.02391` (**`2.01×`**), `ExactFull 0.06231` (**`5.24×`**); **`SOAP (precond_freq=50)`**: **`0.01423 ± 0.00020`** vs `STDE+SOAP 0.03295` (**`2.32×`**) vs `SDGD+SOAP 0.03310` (**`2.33×`**).
      - `pde4_multipeak_sg` (non-`tanh`): **`0.02486 ± 0.00153`** vs `Grad-1 0.04542` (**`1.83×`**), `Veto-1A 0.04616` (**`1.86×`**), `STDE 0.04677` (**`1.88×`**), `SDGD 0.04901` (**`1.97×`**), `T=5 0.981` (**`39.5×`**).
      - `pde5_minimal_surface` (non-`tanh`, quasilinear): **`0.02682 ± 0.00004`** vs `Grad-1 0.04403` (**`1.64×`**), `Veto-1A 0.04530` (**`1.69×`**), `ExactFactor(∇u) 0.04680` (**`1.74×`**), `STDE 0.04780` (**`1.78×`**), `SDGD 0.04955` (**`1.85×`**), `T=5 0.992` (**`37.0×`**).
    - **`d=500` (40s × 3 seeds, `B=128`)**:
      - `pde1_iso`: **`0.04169 ± 0.00375`** vs `STDE 0.06853 ± 0.01586` (**`1.64×`**, `4.2×` tighter std), `Grad-1 0.07066` (**`1.70×`**), `Veto-1A 0.07355` (**`1.76×`**), `SDGD 0.07703` (**`1.85×`**), **`Householder-Deflated 0.31211` (`7.49×` end-to-end L2 win, `11.75×` faster/step)**, `T=5 0.51210` (**`12.28×`**).
      - `pde4_multipeak_sg`: **`0.09675 ± 0.00040`** vs `STDE 0.17174 ± 0.02310` (**`1.78×`**, **`58×` tighter std!**), `Grad-1 0.17822` (**`1.84×`**), `Veto-1A 0.18629` (**`1.93×`**), `SDGD 0.19447` (**`2.01×`**), **`Householder-Deflated 0.71634` (`7.40×` end-to-end L2 win)**, `T=5 0.99910` (**`10.33×`**).
      - `pde5_minimal_surface`: at 40s early transient (`stage0b_d500.json`), **`0.31502 ± 0.04151`** (`1.16×–1.32×`); **once converged past the transient at 100s (`stage0b_d500_converged.json`, 3 seeds)**: **`0.033638 ± 0.001801`** (`1.200 ms/st`) vs `Grad-1 0.073556 ± 0.002304` (**`2.19×`**), `STDE 0.079961 ± 0.007617` (**`2.38×`**), `ExactFactor(∇u)+Veto1A 0.083012 ± 0.004462` (**`2.47×`**), `Veto-1A 0.087712 ± 0.009608` (**`2.61×`**) — **confirming `adv_idx = 0.859` delivers `>= 2.19×` across ALL steelmen at `d=500`!**
      - `d=500 pde1_iso SOAP(freq=50)` (`stage0b_d500_converged.json`, 90s × 3 seeds): **`Deflated+SOAP 0.087657 ± 0.004665`** (`2.484 ms/st`) vs `STDE+SOAP 0.104070 ± 0.024479` (**`1.19×`**, **`5.2×` tighter seed std**) vs `SDGD+SOAP 0.107906 ± 0.015462` (**`1.23×`**, **`3.3×` tighter seed std**). Honest boundary note: at `d=500`, `SOAP`'s `2.48 ms/st` step overhead (`500×500` Kronecker `eigh`) is `2.15×` slower than `Adam` (`1.15 ms/st`, which reaches `0.04169` in 40s), yielding a modest `1.19×–1.23×` mean win (with strong `3.3×–5.2×` variance stabilization) compared to `d=100` where `SOAP` converged deeply (`0.01423` vs `0.03295`, **`2.32×`**).
- **Q2 (Main Evidence Zone vs Guardrail & Literature Zone)**:
  - **Main Evidence Zone**: Multi-directional solution-driven Hessian anisotropy ($r_{\text{eff}}(M_{\text{dev}}) \ge 2$, `Adv(top8 - grad1) >= 0.40`): `pde1_iso`, `pde4_multipeak_sg`, `pde5_minimal_surface`, plus `d=500` `Shifted-CholQR3+eigh` `11.75×–13.40×` step speedup / `7.40×–7.49×` end-to-end error reduction over `Householder-Deflated` and `11.65×` step speedup over `Exact-Full-Laplacian`.
  - **Official Literature Benchmark (`lit_official_elliptic` = verbatim `sail-sg/stde` `SineGordonTwobody`, `equations.py:535-615,953-983`, FP64 cert `<1e-12`)**: Phase diagram reveals **`iso_E = 0.957`** (95.7% pure isotropic) + high-rank tridiagonal tail (`r_eff_dev = 12.24 > k = 8`). Consistently: at `d=100`, `Deflated` (`0.00366`) beats official `STDE` (`0.00455`, **`1.25×`**), ties `SDGD` (`0.00368`), and trails `Grad-1`/`Veto-1A` slightly (`0.00316/0.00333`, `0.86×–0.91×`); at **`d=500`**, **`Deflated` ranks #1 of all 6 arms (`0.001243 ± 0.000004` vs `SDGD 0.001252`, `Veto-1A 0.001253`, `Grad-1 0.001272`, `T=5 0.001322`, `STDE 0.001465` [`1.18×`])**.
  - **Guardrail (`guardrail_smooth`, `d=100`, 3 seeds)**: `Deflated` **`0.00827 ± 0.00033`** vs `SDGD 0.00822 ± 0.00051` (statistically tied #1; beats `Grad-1 0.00835`, `STDE 0.00971`, `Veto-1A 0.00991` — zero degradation).
- **Q3 (`Where It Fails` / Explicit Negative-Domain Phase Diagram — All Prior JSONs Preserved Verbatim)**:
  1. **Rank-1 $\nabla u$-Spiked Quasilinear PDE (`pde2_quasi`, 120s, `proposalB_verify_seed0.json`)**: $r_{\text{eff}}(M_{\text{dev}}) = 1.19$, **`grad1_E = 0.972`**, `Adv(top8 - grad1) = +0.020` → 1-line 0-HVP `Grad-1-Deflation` (`0.00387`) ties `Deflated-STDE` (`0.00390`, `0.99×`) and `ExactFactor(∇u)+Veto1A` (`0.00459`, `1.18×`), though `Deflated` still beats `Veto-1A / STDE / SDGD` by `2.41×–2.62×`.
  2. **Explicitly Known Eigen-Factored Diffusion $A(x)$ (`pde3_aniso`, 45s, `part2_pde3g_seed0.json`)**: 0-HVP `ExactFactor(8)+ImpSparse(4)` (`0.01309`, `0.880 ms/st`) ties `Deflated-STDE` (`0.01339`, best `0.01059`, `1.289 ms/st`), though `Deflated` beats all general AD baselines by `1.98×–48.7×`.
  3. **Linear-Diffusion Parabolic Suite 1 (`bsb_corr`, `hjb_lqg`, 45s, `part2_suite1_seed0.json`)**: Zero-2nd-order-AD `Un-EM-BSDE` (`arXiv:2605.14643`) matches or edges out 2nd-order AD estimators (`0.01035` vs `0.00999` on `bsb_corr`; `#1` `0.2935` vs `0.3003` on `hjb_lqg`).
  4. **Flat-Spectrum Operators ($\alpha \le 0.5$, `part1_fp32.json`) & `d=500 SOAP` Overhead (`stage0b_d500_converged.json`)**: On $\alpha=0.25$ flat spectra, `Veto-1A` wins (`0.43×` Var×Time). On `d=500 pde1_iso`, `SOAP(freq=50)` (`2.48 ms/st` vs `Adam` `1.15 ms/st`) yields a modest `1.19×–1.23×` mean improvement (`0.08766` vs `0.10407 / 0.10791` in 90s, with `3.3×–5.2×` tighter seed std) rather than `d=100`'s `2.32×` gain (`0.01423` vs `0.03295`).
  5. **Exact Comparison vs Stage-0b Target Cutoffs**: At `d=500`, `pde5_minimal_surface` (100s converged, `stage0b_d500_converged.json`) clears **`2.19×–2.61×`** (`>= 2.0×`) across all 4 steelmen; at 40s (`stage0b_d500.json`), `pde1_iso` reaches `1.64×–1.85×` (`seed_0: 2.12×–2.34×`) and `pde4_multipeak_sg` reaches `1.78×–2.01×` (`7.40×–7.49×` over `Householder-Deflated`); at `d=100` (35s, `stage0b_d100.json`), 3-seed ratios vs strongest single steelman (`Grad-1`) are `1.54×` (`pde1_iso`, `1.69×` at 45s), `1.83×` (`pde4`), `1.64×` (`pde5`, `2.01×` at 45s), with 100% (`18/18` + `3/3` converged `d=500 pde5` = **`21/21`**) seed dominance.
- **Q4 (Independent Sample Sizes & Raw Evidence Files)**:
  - `stage0b_phase_diagram.py` → `stage0b_phase_diagram.json` (32 interior points/PDE, FP64 exact Hessians + `lit_official_elliptic` `<1e-12` cert).
  - `stage0b_main_suite.py` → `stage0b_d100.json` (5 PDEs × 3 seeds × 10,000 test points), `stage0b_d500.json` (4 PDEs × 3 seeds × 10,000 test points).
  - `stage0b_d500_converged.py` → `stage0b_d500_converged.json` (`d=500 pde5_minimal_surface` 100s × 5 arms × 3 seeds + `d=500 pde1_iso SOAP(freq=50)` 90s × 3 arms × 3 seeds, 10,000 disjoint test points).
  - Prior Stage-0a & Proposal B raw JSONs preserved untouched: `part1_fp64.json`, `part1_fp32.json`, `part1_v2_fp64.json`, `part1_v2_fp32.json`, `part2_pde12_seed0.json`, `part2_pde3g_seed0.json`, `part2_suite1_seed0.json`, `proposalB_fp64_certs.json`, `proposalB_verify_seed0.json`.

---

## Quantitative Regime Phase Diagram (`stage0b_phase_diagram.json`, `d=100`)

Let $M_{\text{dev}}(x) = M(x) - \frac{\operatorname{Tr}(M(x))}{d} I_d$ be the trace-free anisotropic component (since spherical orthogonalization already eliminates the isotropic component with exact zero variance).

| PDE (`d=100`) | $r_{\text{eff}}(M_{\text{dev}})$ | `iso_E` | `top8_E(M_dev)` | `grad1_E(M_dev)` | **Advantage `top8 - grad1`** | Empirical `Deflated` vs `Grad-1` (3-seed / Proposal B) | Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| **`pde5_minimal_surface`** | **`3.06`** | `0.005` | `0.986` | `0.127` | **`+0.859`** | **`1.64×` (35s) / `2.01×` (45s)** | **Multi-Dir Win** |
| **`pde4_multipeak_sg`** | **`3.77`** | `0.007` | `0.980` | `0.230` | **`+0.749`** | **`1.83×` (35s) / `2.07×` (45s)** | **Multi-Dir Win** |
| **`pde1_iso`** | **`2.08`** | `0.008` | `0.990` | `0.586` | **`+0.404`** | **`1.54×` (35s) / `1.69×` (45s)** | **Multi-Dir Win** |
| **`lit_official_elliptic`** (`SineGordonTwobody`) | **`12.24`** | **`0.957`** | `0.713` | `0.435` | **`+0.277`** | `0.86×` (`d=100`) / **`1.02×` (#1, `d=500`)** | **Isotropic + High-Rank Tail** |
| **`pde2_quasi`** (Rank-1 $\gamma=25$) | **`1.19`** | `0.008` | `0.993` | **`0.972`** | **`+0.020`** | **`0.99×` (120s tie)** | **Negative Boundary: Rank-1 $\nabla u$** |
| **`guardrail_smooth`** | **`1.03`** | `0.076` | `0.991` | **`0.976`** | **`+0.014`** | **`1.01×` (#1 tie)** | **Smooth Guardrail** |

---

## Main Multi-Dimension × 3-Seed Results Table (`stage0b_d100.json`, `stage0b_d500.json`)

### Table 1A: `d=100` (`B=256`, strictly equal `35.0s` GPU wall-clock, `seeds=[0, 1, 2]`, `mean ± std`)

| Arm | `pde1_iso` | `pde4_multipeak_sg` | `pde5_minimal_surface` | `lit_official_elliptic` | `guardrail_smooth` |
|---|---:|---:|---:|---:|---:|
| **`Deflated-STDE (T=1, Adam)`** | **`0.01188 ± 0.00046`** | **`0.02486 ± 0.00153`** | **`0.02682 ± 0.00004`** | `0.00366 ± 0.00012` | **`0.00827 ± 0.00033`** |
| `Veto-1G (Grad-1-Deflate, Adam)` | `0.01832 ± 0.00048` (`1.54×`) | `0.04542 ± 0.00082` (`1.83×`) | `0.04403 ± 0.00044` (`1.64×`) | **`0.00316 ± 0.00010`** (`0.86×`) | `0.00835 ± 0.00018` (`1.01×`) |
| `Veto-1A (Orth STDE, Adam)` | `0.02282 ± 0.00119` (`1.92×`) | `0.04616 ± 0.00087` (`1.86×`) | `0.04530 ± 0.00082` (`1.69×`) | `0.00333 ± 0.00011` (`0.91×`) | `0.00991 ± 0.00055` (`1.20×`) |
| `STDE (official sg(r1)*r2, Adam)` | `0.02290 ± 0.00059` (`1.93×`) | `0.04677 ± 0.00154` (`1.88×`) | `0.04780 ± 0.00077` (`1.78×`) | `0.00455 ± 0.00011` (`1.25×`) | `0.00971 ± 0.00073` (`1.17×`) |
| `SDGD (Adam)` | `0.02391 ± 0.00065` (`2.01×`) | `0.04901 ± 0.00103` (`1.97×`) | `0.04955 ± 0.00208` (`1.85×`) | `0.00368 ± 0.00007` (`1.01×`) | `0.00822 ± 0.00051` (`0.99×`) |
| `Deflated-STDE (T=5 cached Q)` | `0.01949 ± 0.00036` (`1.64×`) | `0.98114 ± 0.00445` (`39.5×`) | `0.99191 ± 0.00225` (`37.0×`) | `0.00454 ± 0.00014` (`1.24×`) | — |
| `ExactFactor(∇u)+Veto1A (Adam)` | — | — | `0.04680 ± 0.00095` (`1.74×`) | — | — |
| `Exact-Full-Laplacian (d=100)` | `0.06231` (`5.24×`, `4.50ms/st`) | — | — | — | — |
| **`Deflated-STDE + SOAP(f=50)`** | **`0.01423 ± 0.00020`** | — | — | — | — |
| `STDE + SOAP(f=50)` | `0.03295 ± 0.00232` (**`2.32×`**) | — | — | — | — |
| `SDGD + SOAP(f=50)` | `0.03310 ± 0.00066` (**`2.33×`**) | — | — | — | — |

### Table 1B: `d=500` (`B=128`, strictly equal `40.0s` GPU wall-clock, `seeds=[0, 1, 2]`, `mean ± std`)

| Arm | `pde1_iso` | `pde4_multipeak_sg` | `pde5_minimal_surface` | `lit_official_elliptic` |
|---|---:|---:|---:|---:|
| **`Deflated-STDE (Shifted-CholQR3, T=1)`** | **`0.04169 ± 0.00375`** (`1.15ms`) | **`0.09675 ± 0.00040`** (`1.18ms`) | **`0.31502 ± 0.04151`** (`1.25ms`) | **`0.001243 ± 0.000004`** (`1.15ms`) |
| `Veto-1G (Grad-1-Deflate, r=19)` | `0.07066 ± 0.01335` (`1.70×`) | `0.17822 ± 0.01518` (`1.84×`) | `0.38031 ± 0.03258` (`1.21×`) | `0.001272 ± 0.000041` (`1.02×`) |
| `Veto-1A (Orth STDE, m=20)` | `0.07355 ± 0.01041` (`1.76×`) | `0.18629 ± 0.00511` (`1.93×`) | `0.36474 ± 0.01288` (`1.16×`) | `0.001253 ± 0.000008` (`1.01×`) |
| `STDE (official sg(r1)*r2, m=20)` | `0.06853 ± 0.01586` (`1.64×`) | `0.17174 ± 0.02310` (`1.78×`) | `0.38580 ± 0.03352` (`1.22×`) | `0.001465 ± 0.000107` (`1.18×`) |
| `SDGD (m=20)` | `0.07703 ± 0.01200` (`1.85×`) | `0.19447 ± 0.00857` (`2.01×`) | `0.41505 ± 0.01151` (`1.32×`) | `0.001252 ± 0.000005` (`1.01×`) |
| `Deflated-STDE (T=5 cached Q)` | `0.51210 ± 0.01564` (`12.28×`) | `0.99910 ± 0.00343` (`10.33×`) | `0.99354 ± 0.00313` (`3.15×`) | `0.001322 ± 0.000028` (`1.06×`) |
| **`Householder-Deflated (Ablation)`** | **`0.31211 ± 0.00393` (`7.49×`, `13.53ms`)** | **`0.71634 ± 0.04541` (`7.40×`, `13.38ms`)** | — | — |
| `ExactFactor(∇u)+Veto1A (m=20)` | — | — | `0.39432 ± 0.02507` (`1.25×`) | — |
| `Deflated / STDE / SDGD + SOAP(f=50)` | `0.1567 / 0.1539 / 0.1448` (`2.5ms`, 40s transient; see Table 1C for 90s) | — | — | — |

### Table 1C: `d=500` Converged Surgical Verification (`stage0b_d500_converged.json`, `B=128`, `seeds=[0, 1, 2]`, `mean ± std`)

| Benchmark & Budget | Arm | `mean_final_rel_l2 ± std` | Per-Seed `[0, 1, 2]` | `ms/step` | Ratio vs `Deflated` |
|---|---|---:|---|---:|---:|
| **`d=500 pde5_minimal_surface`** (`100.0s`, Adam) | **`Deflated-STDE (T=1)`** | **`0.033638 ± 0.001801`** | `[0.031570, 0.035959, 0.033384]` | **`1.200`** | **`1.00×`** |
| **`d=500 pde5_minimal_surface`** (`100.0s`, Adam) | `Veto-1G (Grad-1-Deflate, r=19)` | `0.073556 ± 0.002304` | `[0.076109, 0.070526, 0.074033]` | `1.463` | **`2.19×`** |
| **`d=500 pde5_minimal_surface`** (`100.0s`, Adam) | `STDE (official 2*sg(r1)*r2, m=20)` | `0.079961 ± 0.007617` | `[0.076201, 0.090583, 0.073100]` | `1.226` | **`2.38×`** |
| **`d=500 pde5_minimal_surface`** (`100.0s`, Adam) | `ExactFactor(∇u)+Veto1A (m=20)` | `0.083012 ± 0.004462` | `[0.086515, 0.085806, 0.076715]` | `1.461` | **`2.47×`** |
| **`d=500 pde5_minimal_surface`** (`100.0s`, Adam) | `Veto-1A (Orth STDE, m=20)` | `0.087712 ± 0.009608` | `[0.083301, 0.101047, 0.078788]` | `1.483` | **`2.61×`** |
| **`d=500 pde1_iso SOAP(f=50)`** (`90.0s`) | **`Deflated-STDE + SOAP`** | **`0.087657 ± 0.004665`** | `[0.092897, 0.081565, 0.088508]` | `2.484` | **`1.00×`** |
| **`d=500 pde1_iso SOAP(f=50)`** (`90.0s`) | `STDE + SOAP` | `0.104070 ± 0.024479` | `[0.095923, 0.137282, 0.079005]` | `2.446` | `1.19×` (`5.2×` std) |
| **`d=500 pde1_iso SOAP(f=50)`** (`90.0s`) | `SDGD + SOAP` | `0.107906 ± 0.015462` | `[0.087975, 0.110082, 0.125660]` | `2.421` | `1.23×` (`3.3×` std) |
