# AR102-07 (`QREP-GPU`) Stage-0 Complete Empirical Report (Gate-1 Ready)

- **Idea ID / Branch / PR**: `AR102-07` · `remote-exp/AR102-07` · Draft PR `#147` (`[WIP]`, `main` & `MASTER_IDEA_LEDGER.md` untouched)
- **Hardware & Precision**: `NVIDIA A100-SXM4-80GB`, strict native `torch.float64` / `torch.complex128`, `allow_tf32=False`, official CPU oracle `qics 1.1.3`, launched via `a2r.pipelines.task_factory` per-GPU queue (`--job_class other`).
- **Frozen Historical Provenance Chain** (zero bytes altered on any prior JSON):
  1. **Part 0** (`results/part0_qrep_checks.json`, 33 KB, SHA `b326aa0`): Kernel accuracy (`2.3e-16` vs Stieltjes `Q=64` Schur SPD loss $\lambda_{\min}=-1348$ at $u=10^{-8}$), 7/7 `<9.3e-10` parity vs `QICS 1.1.3`, P0-2 cross-term `1.75e-13`, P0-3 symmetric balanced MINRES (`18–170` iters), and honest Fixed-$Y$ concession to 20-line GPU `Dual-LBFGS` (`0.10–0.49s`).
  2. **Stage-0a Step 1** (`results/stage0a_step1_killgate.json`, 27 KB, `0.4291 GPUh`, SHA `531c21d`): `Gate=False`; exposed 3 exact solver bugs (`REE` $I/d$ init `rd_S` explosion, `QKD` `rank_cap=24` dual-cone escape, `RightMLE` Phase-2 early break) while already proving `REE d=32` `4.91x` and `QKD d=32` `3.27x` vs `QICS`.
  3. **Stage-0a Step 1b** (`results/stage0a_step1b_bugfix_final_gate.json`, 17 KB, `0.2559 GPUh`, SHA `07ad7bc`): **`step1b_final_gate_passed = true`**. Verbatim JSON alignment: `meta.step1b_suites_passing_d64_d128_1e8` recorded `["Suite2_Irreducible_REE_PPT", "Suite3_Irreducible_RightMLE_Box"]`; `Suite 1` (`QKD`) also converged to `<1e-8` at both `d=64` (`13.57s, kkt=6.76e-9, rel_err_vs_qics=5.27e-8`, `3.42x` faster than QICS `optimal`) and `d=128` (`22.81s, kkt=8.06e-9, wd=True`), excluded from the script's auto-list solely because CPU `QICS` timed out at `50.37s` (`near_optimal`), yielding `rel_err_vs_qics=8.71e-5 > 1e-6`.
  4. **Stage-0a Step 2 (This Final Deliverable)** (`results/stage0a_step2_full.json`, 72 KB, **`3345.1s = 0.9292 GPUh <= 1.80 GPUh`**): Full 3-seed (`probe_seeds=[1001, 1002, 1003]`, disjoint from `holdout_seeds=[101, 202, 303]`) evaluation across Suites 1–4 + `REE d=256` (`max_outer=100`) closure + 3 key ablations (`No-Precond`, `Stieltjes64`, `No-DualConeGuard`).

---

## 1. Cold-Water Four Questions

- **Q1 (Net Gain $\Delta_{\text{net}}$)**: Across all **21/21 (100%)** primary irreducible 3-seed runs (`QKD d=64, 128`, `REE PPT d=64, 128, 256`, `Right-MLE Box d=64, 128`), `QREP-GPU` certifies **`kkt <= 1e-8` with `100%` weak duality (`d_obj <= p_obj`)**, whereas under identical equal wall-clock caps (`45s` for `d<=128`, `60s` for `REE d=256`), `Veto-1c` (`No-Precond`) certifies **`0/18 (0%)`** and fair equal-wall `Veto-1d` certifies **`0/21 (0%)`**. Against official CPU `QICS 1.1.3`:
  - `REE 8x8 (d=64)`: `9.72s` mean (`11.94s` seed 1001) vs `QICS 137.21s optimal` (**`11.49x`** matched-seed speedup, **`14.12x`** vs 3-seed mean; parity `4.5e-8`);
  - `REE 8x16 (d=128)` & `REE 16x16 (d=256)`: **`17.13s`** (`kkt=4.95e-9`) & **`29.49s`** (`kkt=7.68e-9`, **3/3 seeds closed `<1e-8`**!) where CPU `QICS` hits the $O(d^6)$ / 137 GB OOM wall;
  - `QKD d=64, p=16`: **`14.99s`** mean (`kkt=6.62e-9..9.38e-9`) vs `QICS 35.95s optimal` (**`2.39x`** faster, parity `5.4e-8..1.2e-7`);
  - `QKD d=128, p=32`: **`23.16s`** mean (`kkt=6.09e-9..7.50e-9`) vs `QICS 49.36s` (3/3 timeout `near_optimal`, **`2.13x`** faster and strictly converged);
  - `Right-MLE Box d=64, 128`: **`15.73s / 24.20s`** mean (`kkt=1.71e-9..6.38e-9`), **`1.79x / 1.73x`** faster than `Stieltjes64` and **`3,620x / 76,867x`** tighter KKT than fixed equal-wall `Veto-1d`.
- **Q2 (Primary Moat vs. Honest Scope Concessions)**:
  - **Primary Moat**: Irreducible right-argument and coupled-cone QRE optimization (`REE over PPT cone`, `Non-degenerate multi-basis QKD`, `Right-MLE spectral-box`), where no unconstrained exponential-family dual reduction exists and first-order / CPU `QICS` fail to certify `1e-8` KKT or exhaust memory.
  - **Honest Scope Concessions**: (i) Fixed-$Y$ linear-equality von Neumann projection is solved in `0.10–0.49s` (`<9e-9` KKT) by 20-line GPU Dual Smooth L-BFGS (explicitly removed from main claims in Part 0); (ii) dense general constraints $p > 256$ hit the $O(p d^3)$ dual-Schur assembly wall (`34.4 GB / 4.06s/iter` at `d=1024, p=2048` in Part 0); (iii) non-aligned adversarial low-rank supports ($\operatorname{supp}(X^*)\not\subseteq\operatorname{supp}(Y^*)$) fail uniformly across all preconditioners.
- **Q3 (Where It Fails & Honest Diagnostic Findings)**:
  1. **Suite 4 (`General Coupled (X,Y) Non-Commuting QREP`) under `45s` cap**: Reaches `kkt = 1.33e-7 .. 3.64e-6` at `d=64` (`45.37s`, `1,576x` tighter than `V1d`, `0.97x` vs CPU `QICS 44.39s optimal`) and `1.44e-5 .. 3.20e-5` at `d=128` (`46.06s`, `42.8x` tighter than `V1d` while `QICS` hits 8.6 GB wall), not yet certifying `1e-8` within `45s` (`~3,500` Krylov steps).
  2. **Triton DK Kernel at `d=1024` vs cuBLAS DMMA Stieltjes**: Unblocked Triton Half-Sum (`57.0 / 74.9ms` in Step 1) trails cuBLAS FP64 Tensor Core Stieltjes (`22.4 / 44.8ms`). Direct DK's verified strengths are: (a) **`1.22x–1.79x` end-to-end solver speedup at `d=64–128`**, (b) `3.3e-16` machine precision, and (c) preserving Schur-complement SPD at $u\le 10^{-8}$ (`part0_qrep_checks.json`: `Direct_DK` $\lambda_{\min}(S_Y)=+8.072$ vs `Stieltjes64` $\lambda_{\min}(S_Y)=-1348$; note that raw $H_{YY}$ alone stays positive in Step 2's 3-seed check while already showing up to `31.6%` spectral distortion on seed 1003: `2.37e7` vs `3.47e7`).
  3. **`No-DualConeGuard` Mechanistic Finding**: With exact full-rank Dikin ellipsoid (`prox <= 0.85`) and `y[0] = -d*mu`, `QKD` stays strictly inside $\mathcal{Z}(S_\rho)\succ 0$ on 6/6 runs even when the explicit guard is disabled — honestly showing that Step 1's dual escape was caused by `rank_cap=24` proximity truncation, while the explicit guard serves as a zero-overhead safety belt.
- **Q4 (Sample Size & Seed Hygiene)**: 3 independent deterministic probe seeds `[1001, 1002, 1003]` strictly disjoint from `holdout_seeds = [101, 202, 303]`; 27 `QREP-GPU` runs + 19 `No-Precond` + 27 `Veto-1d` + 12 `Stieltjes64` + 6 `No-DualConeGuard` + 8 `CPU QICS` + 3 SPD checks (`0.9292 GPUh`).

---

## 2. Main 3-Seed Equal-Wall Benchmark Table (`results/stage0a_step2_full.json`)

All `d=64, 128` arms share `cap_s = 45.0s`; `REE d=256` shares `cap_s = 60.0s` across all GPU arms. All `QREP-GPU` runs satisfy `weak_duality_ok = true` (`100%`).

| Suite / Dimension | `QREP-GPU` Conv | `QREP-GPU` Wall (mean±std) | `QREP-GPU` KKT (med / max) | `Veto-1c` No-Precond Conv (KKT) | `Veto-1d` Fair Conv (med KKT / ratio) | Official CPU `QICS 1.1.3` |
|---|---|---|---|---|---|---|
| **Suite 1: QKD `d=64, p=16`** | **3/3 (100%)** | **`14.99 ± 0.77s`** | `7.44e-9 / 9.38e-9` | 0/3 (`~1.00`) | 0/3 (`7.72e-3` / **`9.97e5x`**) | 3/3 `optimal` `35.95s` (**`2.39x` slower**, err `5.4e-8..1.2e-7`) |
| **Suite 1: QKD `d=128, p=32`** | **3/3 (100%)** | **`23.16 ± 0.50s`** | `7.32e-9 / 7.50e-9` | 0/3 (`~1.01`) | 0/3 (`1.11e-2` / **`1.49e6x`**) | 0/3 (`near_optimal` timeout `49.36s`, **`2.13x` slower**) |
| **Suite 2: REE `8x8 (d=64)`** | **3/3 (100%)** | **`9.72 ± 1.99s`** | `2.00e-9 / 2.01e-9` | 0/3 (`0.091`) | 0/3 (`7.27e-1` / **`3.63e8x`**) | `optimal` `137.21s` (s1001, **`11.49x` slower**, err `4.5e-8`) |
| **Suite 2: REE `8x16 (d=128)`** | **3/3 (100%)** | **`17.13 ± 1.66s`** | `4.95e-9 / 4.95e-9` | 0/3 (`0.168`) | 0/3 (`7.61e-1` / **`1.54e8x`**) | $O(d^6)$ wall |
| **Suite 2: REE `16x16 (d=256)`** | **3/3 (100%)** | **`29.49 ± 0.84s`** | `7.68e-9 / 7.68e-9` | skipped | 0/3 (`7.73e-1` / **`1.01e8x`**) | `137 GB` / $O(d^6)$ OOM wall |
| **Suite 3: RightMLE `d=64, p=24`** | **3/3 (100%)** | **`15.73 ± 2.32s`** | `4.15e-9 / 5.25e-9` | 0/3 (`0.031`) | 0/3 (`1.50e-5` / **`3,620x`**) | — |
| **Suite 3: RightMLE `d=128, p=32`** | **3/3 (100%)** | **`24.20 ± 1.27s`** | `5.56e-9 / 6.38e-9` | 0/3 (`0.056`) | 0/3 (`4.66e-4` / **`76,867x`**) | — |
| **Suite 4 (Boundary): Coupled `d=64`** | 0/3 (45s cap) | `45.37 ± 0.30s` | `4.91e-7 / 3.64e-6` | 0/1 | 0/3 (`7.74e-4` / `1,576x`) | `optimal` `44.39s` (s1001, `0.97x` — boundary) |
| **Suite 4 (Boundary): Coupled `d=128`** | 0/3 (45s cap) | `46.06 ± 0.61s` | `1.56e-5 / 3.20e-5` | skipped | 0/3 (`7.39e-4` / `42.8x`) | `8.6 GB` $O(d^6)$ wall |

---

## 3. Key Ablation Summary (3-Seed `results/stage0a_step2_full.json`)

| Ablation | Scope | Full `QREP-GPU` | Ablated Arm | Causal Takeaway |
|---|---|---|---|---|
| **No-Precond (`Veto-1c`)** | Suites 1–3 `d=64, 128` (18 runs) | **18/18 (100%)** `<1e-8` | **0/18 (0%)** (`kkt 0.03–1.01`) | Eigenbasis Schur + balanced dual-Schur preconditioning is strictly indispensable. |
| **Stieltjes `Q=64` (No-DirectDK)** | `REE d=64, 128` & `RightMLE d=64, 128` (12 runs) | `9.72 / 17.13 / 15.73 / 24.20s` | `11.55 / 24.09 / 28.24 / 41.82s` | Direct Fused DK delivers **`1.22x / 1.43x / 1.79x / 1.73x`** end-to-end speedup at `d=64–128`, avoids up to `31.6%` $H_{YY}$ spectral error (Step 2) and Schur SPD collapse `-1348` at $u=10^{-8}$ (`part0_qrep_checks.json`). |
| **No-DualConeGuard** | `QKD d=64, 128` (6 runs) | 6/6 (`100%` `dc=True`) | 6/6 (`100%` `dc=True`, identical KKT) | Honest finding: exact full-rank Dikin ellipsoid (`prox<=0.85`) + `y[0]=-d*mu` naturally enforces $\mathcal{Z}(S_\rho)\succ 0$; Step 1 escape was driven by `rank_cap=24` proximity truncation. |
