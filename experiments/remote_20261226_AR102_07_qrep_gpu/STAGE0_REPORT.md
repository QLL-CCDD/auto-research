# AR102-07 (`QREP-GPU`) Stage-0 & Gate-1 Rework Complete Empirical Report

- **Idea ID / Branch / PR**: `AR102-07` · `remote-exp/AR102-07` · Draft PR `#147` (`[WIP]`, `main` & `MASTER_IDEA_LEDGER.md` untouched)
- **Hardware & Precision**: `NVIDIA A100-SXM4-80GB`, strict native `torch.float64` / `torch.complex128`, `allow_tf32=False`, official CPU oracle `qics 1.1.3`, launched via `a2r.pipelines.task_factory` per-GPU queue (`--job_class other`).
- **Frozen Historical Provenance Chain** (0 bytes altered on any prior JSON):
  1. `results/part0_qrep_checks.json` (33 KB, `b326aa0`) — Thm 1 DK `2.3e-16` vs Stieltjes `Q=64` Schur SPD loss (`-1348`), QICS parity, honest Fixed-$Y$ Dual-LBFGS concession.
  2. `results/stage0a_step1_killgate.json` (27 KB, `531c21d`, `0.4291 GPUh`) — Step 1 `Gate=False`, 3 solver bugs identified.
  3. `results/stage0a_step1b_bugfix_final_gate.json` (17 KB, `07ad7bc`, `0.2559 GPUh`) — Step 1b `Gate=True` (`step1b_suites_passing_d64_d128_1e8 = ["Suite2_Irreducible_REE_PPT", "Suite3_Irreducible_RightMLE_Box"]`; Suite 1 QKD also hit `<1e-8` at `d=64, 128` with `rel_err_vs_qics = 5.27e-8` at `d=64` and `8.71e-5` vs unfinished `near_optimal` QICS at `d=128`).
  4. `results/stage0a_step2_full.json` (72 KB, `55b60f3`, `0.9292 GPUh`) — 3-seed Step 2 (`21/21` `<1e-8` on Step-2 suites, sent to Gate 1 Round 1 -> `HOLD` for A1/A2/A3).
  5. **`results/stage0a_gate1_rework.json` (89 KB, THIS REWORK)**: Complete A1/A2/A3 closure (`probe_seeds=[1001, 1002, 1003]`, `holdout_seeds=[101, 202, 303]` untouched). Total script wall = **`5170.2 s` (`1.4362 h`)**, composed of **`3596.5 s` (`0.9990 GPUh <= 1.20 GPUh`)** pure GPU execution + **`1573.7 s` (`0.4371 h`)** CPU `QICS 1.1.3` external oracle runs (including `639.3s` on BB84 `d=64` and `165.7s` on `REE d=128` timeout probe).

---

## 1. Cold-Water Four Questions & Core Scientific Verdict

- **Q1 (Net Gain $\Delta_{\text{net}}$ — Sharp Split Between QKD Moat vs. Falsified 2nd-Order DK Suites)**:
  - **Suite 1 (`QKD`: Authentic BB84 & Truly Diverse Multi-Basis QKD, `d=16..256`) — IRONCLAD VERIFIED MOAT**:
    - **10/10 (100%)** certified `kkt <= 1e-8` with `100%` weak duality;
    - Authentic multi-mode BB84 vs official `CPU QICS 1.1.3`: `d=16, p=20` **`5.50s` vs `86.86s` (`15.8x`, err `3.74e-8`)**, `d=32, p=40` **`11.23s` vs `201.31s` (`17.9x`, err `2.07e-7`)**, **`d=64, p=80` `19.32s` vs `639.26s` (`33.1x` speedup, err `2.02e-7`)**;
    - Truly diverse multi-basis QKD (3 distinct QBERs `0.02/0.07/0.14`, `p_obj = 1.2186 / 0.8875 / 0.6059`, spread `0.613`): `d=64` **`13.83s` vs QICS `81.96s` (`5.93x`)**, `d=128` **`29.49s`** (QICS fails `unknown` under 45s cap), **`d=256` `30.09s` (`0.160 GB` HBM)** (QICS `137 GB` OOM);
    - **Causal Isolation (`L_S-only` vs `M_inv + L_S`)**: Removing only `M_inv` causes **0/6 complete collapse (`kkt = 1.00`)**; uncapped equal-wall `Veto-1d` Winick stalls **0/7** (`primal_rel_err` up to `1.15e-2`, `kkt = 1.45e-3..1.78e-2`).
  - **CRITICAL HONEST FINDING — ALL THREE 2nd-ORDER DK SUITES ARE FALSIFIED UNDER NON-DEGENERATE / UNCAPPED TESTING**:
    - Suite 1 QKD uses only **1st-order** `log_dd1_matrix` + Theorem 2 pinching cross-term preconditioning (NOT Theorem 1 2nd-order Daleckii-Krein HVP!).
    - **Suite 2 (`Non-Isotropic Diverse REE PPT`, `fp64 d=64..512` & `complex128 d=64, 128`)**: **0/13** reach `<1e-8` in `45s–120s` (`kkt = 2.36e-3..7.38e-1`; still beats `L_S-only` `10x–180x` and upgraded `Veto-1d` `10x–500x`, and `CPU QICS d=128` hits `HARD_TIMEOUT_KILLED` at `165.7s / 1.69 GB RSS`), confirming Step 2's 9/9 REE pass was an **isotropic 2-eigenvalue degeneracy artifact**!
    - **Suite 3 (`Real Public MNIST Right-MLE Spectral-Box`, `d=128, 256, 512`)**: External `CPU QICS` parity is exact (`2.33e-10 / 4.86e-10` at `d=16, 32`). However, once A2 removed `Veto-1d`'s hardcoded 18-round ALM cap, **uncapped equal-wall `Veto-1d` FISTA-ALM reaches `kkt = 1.06e-8..2.96e-8` on ALL 7/7 real MNIST runs** (beating `QREP-GPU` on 4/7 runs — `d=128 s1001` & all 3 `d=256` seeds — where `QREP-GPU` exited early at `11.8–29.2s, kkt ~ 1e-2` under active box constraints, while `QREP-GPU` won `15.3–16.1s` vs `45s` on 2/3 `d=128` seeds and `72.71s, kkt=1.39e-9, 0.739 GB` vs `120.1s, kkt=2.20e-8` at `d=512`). Because the scalar box $lI \preceq Y \preceq uI$ bounds $\lambda_{\min}(Y) \ge l > 0$, first-order FISTA-ALM avoids the $1/\lambda_{\min}$ boundary singularity!
    - **Suite 4 (`Coupled (X,Y) QREP`)**: Already known Limitation (`0/6` reach `1e-8` in 45s).
- **Q2 (Moat vs. Honest Concessions & Falsifications)**: Only **Suite 1 (Pinched QKD)** survives as a verified `1e-8` KKT moat (`10/10`, `5.9x–33.1x` vs QICS, `L_S-only` 0/6, uncapped `Veto-1d` 0/7). Fixed-$Y$ projection, Non-isotropic REE, Scalar-box MNIST Right-MLE, and Coupled `(X,Y)` QREP are all honestly conceded/falsified.
- **Q3 (Where It Fails — Root Causes)**:
  1. Non-isotropic REE: scalar `ppt_mean_d` cannot precondition the anisotropic non-commuting PPT barrier Hessian $H_{\text{PPT}}(\Delta\sigma) = ((\sigma^\Gamma)^{-1}\Delta\sigma^\Gamma(\sigma^\Gamma)^{-1})^\Gamma$ -> Krylov explodes to `5,400–7,300` iters.
  2. Real MNIST Right-MLE Box: scalar spectral box eliminates the $1/\lambda_{\min}$ singularity so uncapped GPU FISTA-ALM converges linearly to `~1e-8`, while IPM hits step-size stalling on 4/7 tightly active box instances.
  3. Triton DK `d=1024` trails cuBLAS DMMA Stieltjes (`0.39x–0.60x`); verified Triton DK gains are restricted to `d=64–128` end-to-end speedup (`1.22x–1.79x`), `3.3e-16` precision, and $u\le 10^{-8}$ Schur SPD preservation (`part0_qrep_checks.json`).
  4. `No-DualConeGuard` on QKD acts only as a zero-overhead safety belt under full-rank Dikin ellipsoid (`prox <= 0.85`).
- **Q4 (Sample Size)**: 3 disjoint probe seeds `[1001, 1002, 1003]` (`holdout_seeds = [101, 202, 303]` untouched): 5 external QICS oracles + 13 non-isotropic REE (`fp64` & `complex128`) + 7 diverse QKD + 7 real MNIST Right-MLE + 15 paired `M_inv+L_S` vs `L_S-only` causal ablations + Peak HBM VRAM on every GPU run.

---

## 2. Gate-1 Rework Full Verbatim Tables (`results/stage0a_gate1_rework.json`)

### Table A: External `CPU QICS 1.1.3` Exact Oracle Parity (Sec 1)

| Benchmark | `QREP-GPU` Wall / KKT / HBM | `CPU QICS 1.1.3` Status / Wall | Speedup vs QICS | Relative Obj Error |
|---|---|---|---|---|
| **Real MNIST Right-MLE `d=16, p=8`** | `9.71s` / `<1e-9` / `0.008 GB` | `optimal` `33.06s` | `3.40x` | **`2.33e-10`** |
| **Real MNIST Right-MLE `d=32, p=12`** | `7.39s` / `<1e-9` / `0.009 GB` | `optimal` `21.10s` | `2.86x` | **`4.86e-10`** |
| **Authentic BB84 `d=16, p=20`** | `5.50s` / `8.23e-9` / `0.009 GB` | `optimal` `86.86s` | **`15.8x`** | `3.74e-8` |
| **Authentic BB84 `d=32, p=40`** | `11.23s` / `2.15e-9` / `0.011 GB` | `optimal` `201.31s` | **`17.9x`** | `2.07e-7` |
| **Authentic BB84 `d=64, p=80`** | **`19.32s`** / `4.17e-9` / `0.023 GB` | `optimal` `639.26s` | **`33.1x`** | `2.02e-7` |

### Table B: Non-Degenerate Diverse Suites, Causal Isolation (`L_S-only`), Upgraded Equal-Wall `Veto-1d` & Peak HBM (Secs 2–4)

| Suite / Case (`p_obj` spread) | `QREP-GPU` Full (Conv / Wall / Med KKT / HBM) | `L_S-only` (No `M_inv`) | Uncapped `Veto-1d` (Wall / Med `p_err` / Med KKT) | `CPU QICS 1.1.3` |
|---|---|---|---|---|
| **Diverse QKD `d=64`** (`0.61–1.22`) | **3/3** `13.83s` `7.02e-9` (`0.017 GB`) | **0/3** (`kkt=1.00`) | 0/3 `43.27s` `p_err=3.5e-4` `kkt=4.20e-3` | 3/3 `optimal` `81.96s` (**`5.93x` slower**) |
| **Diverse QKD `d=128`** (`0.61–1.22`) | **3/3** `29.49s` `4.14e-9` (`0.046 GB`) | **0/3** (`kkt=1.00`) | 0/3 `43.85s` `p_err=1.2e-3` `kkt=8.48e-3` | `unknown` (`51.4s`, `err=0.78`) |
| **Diverse QKD `d=256`** (`0.888`) | **1/1** **`30.09s`** `5.18e-9` (`0.160 GB`) | skip | 0/1 `86.08s` `p_err=1.1e-2` `kkt=7.78e-3` | `137 GB` OOM |
| **NonIso REE fp64 `d=64`** (`0.43–1.27`) | **0/3** `46.95s` `3.92e-3` (`0.017 GB`) | 0/3 (`4.45e-1`) | 0/3 `45.00s` `p_err=4.7e-2` `kkt=4.12e-1` | `optimal` `129.1s` (s1001) |
| **NonIso REE fp64 `d=128`** (`0.53–1.54`) | **0/3** `45.78s` `9.55e-2` (`0.042 GB`) | 0/1 (`1.03e+0`) | 0/3 `45.03s` `p_err=1.6e-1` `kkt=1.20e+0` | **`HARD_TIMEOUT_KILLED`** (`165.7s, 1.69GB RSS`) |
| **NonIso REE fp64 `d=256`** (`0.80–1.93`) | **0/3** `61.03s` `1.67e-1` (`0.145 GB`) | skip | 0/3 `60.04s` `p_err=5.7e-2` `kkt=8.92e-1` | `137 GB` OOM |
| **NonIso REE fp64 `d=512`** (`1.708`) | **0/1** `122.0s` `7.38e-1` (`0.553 GB`) | skip | 0/1 `120.0s` `p_err=2.0e-2` `kkt=1.95e+0` | OOM |
| **NonIso REE `c128 d=64`** (`0.99–1.27`) | **0/2** `45.53s` `1.45e-2` (`0.026 GB`) | 0/1 (`2.76e-1`) | 0/2 `45.03s` `p_err=5.5e-2` `kkt=4.07e-1` | — |
| **NonIso REE `c128 d=128`** (`0.888`) | **0/1** `61.73s` `6.11e-2` (`0.077 GB`) | skip | 0/1 `60.01s` `p_err=2.0e-1` `kkt=1.30e+0` | — |
| **Real MNIST RightMLE `d=128`** (`3.93–4.14`) | **2/3** `14.39s` `8.63e-9` (`0.056 GB`; s1001 `8.5e-2`) | 0/3 (`3.66e-1`) | 0/3 `45.02s` `p_err=2.2e-9` **`kkt=2.46e-8`** | — |
| **Real MNIST RightMLE `d=256`** (`4.59–4.63`) | **0/3** `22.12s` `1.19e-2` (`0.199 GB`) | 0/1 (`1.47e+0`) | 0/3 `60.04s` `p_err=5.1e-3` **`kkt=1.45e-8`** | — |
| **Real MNIST RightMLE `d=512`** (`5.247`) | **1/1** `72.71s` `1.39e-9` (`0.739 GB`) | skip | 0/1 `120.1s` `p_err=6.9e-10` **`kkt=2.20e-8`** | — |

---

## 3. Honest Recommendation to Leader

1. **Proposal A (`STOP_FALSIFIED` — Recommended clean stop for unified `QREP-GPU`)**: Once isotropic degeneracy and `Veto-1d` iteration caps are eliminated, **all 3 suites relying on Theorem 1's 2nd-order Daleckii-Krein HVP kernel (`Non-Isotropic REE`, `Real MNIST Right-MLE Box`, `Coupled QREP`) fail the Stage-0a falsification criteria**, leaving only Suite 1 QKD (which does not use Theorem 1 DK). Cleanly archiving `AR102-07` as `STOP_FALSIFIED` preserves `~4.8 GPUh` of budget and documents a rigorous negative result.
2. **Proposal B (Narrow Rescope to `QKD-GPU` Only)**: Only if the leader judges that a standalone matrix-free GPU QKD solver (1st-order `log_dd1_matrix` + Theorem 2 pinching cross-term preconditioner + Theorem 3 equilibrated MINRES, achieving `33.1x` over `QICS` on BB84 `d=64` and `30s / 0.16 GB` at `d=256`, with `L_S-only` 0/6 and uncapped `Veto-1d` 0/7) merits a separate ICML 2027 paper after formally dropping Theorem 1 DK, REE, Right-MLE, and Coupled QREP.
