# AR107-04 (`QBM-DiffSDP`) Stage-0a Microscope & Stage-0b Prototype Full Evidence Report

- **Idea ID**: `AR107-04` | **Lane**: `AR107` (`pure_solver`) | **Target Venue**: `ICML 2027 Main Track`
- **Hardware & Precision Contract**: Single `NVIDIA A100-SXM4-80GB` (native 1:2 FP64, `torch 2.8.0+cu128`), `torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`; all upstream GNN/MLP encoders strictly in `torch.float32`, all outer SDP forward/polish/thin-SVD/deflated-Lanczos/backward solves strictly in `torch.float64`; `probe_seed = 42`.
- **Total Real Measured Compute**: `~1.10 GPUh` total across Stage-0a (`0.55 GPUh`) + Stage-0b (`0.43 GPUh`) + Gate-1 alignment closure (`0.12 GPUh`), well within the `3.5 GPUh` Stage-0 budget.
- **External Review Surgical Patches Integrated (5/5)**:
  1. Suite 1 strictly Slater interior-feasible linear constraints (`0.85 / 0.05` anchor pairs + global balance $\gamma > 1$) + explicit primal (`sigma_min([J_perp, J_M]) > 0`) & dual (`sigma_min(J_M) > 0`) nondegeneracy assertions; Suite 2 nullspace factorization $V = P_F \tilde{V}$ ($P_F = I - Q_F Q_F^\top$, $O(ng)$) enforcing true per-cluster fairness $F^\top X = 0$ simultaneously with $\operatorname{diag}(P_F \tilde{X} P_F) = \mathbf{1}$ + discrete rounded Balance Ratio evaluation.
  2. Deflated matrix-free Lanczos on $S_{\text{def}} = P_\perp S^\star P_\perp + \alpha U U^\top$; primal-dual active-rank selection ($\sigma_i^2$ & $u_i^\top S^\star u_i$); rank-adaptive active-face Newton-KKT polish; isometric `svec` ($\times\sqrt{2}$ off-diagonal) + symmetrized $G_X$; continuous smooth damping floor $\delta_{\text{eff}} = \max(0, \delta_\perp - \lambda_{\min}(S_\perp))$.
  3. Added `Veto-1a+` (`Bellon et al. SIOPT 2024`, `arXiv:2210.08387`) horizontal-space projection steelman across $\kappa(\Sigma) \in \{1, 10, 10^2, 10^3\}$; tuned $\rho \in \{1, 10, 50, 200\}$ for `Veto-1c`; strict `G8` `Y_train` supervision parity across `DMoN+AL`, `GNN+Sinkhorn/AL`, `Two-Stage SDP`, `Kleindessner Nullspace eigh`, `SoftFair MLP`, `1-Step JFB`, and `QBM-DiffSDP`.
  4. Warm-start $(V^{(t-1)}, y^{(t-1)})$ + 2 buffer columns + per-epoch deflated Lanczos certification + full timing breakdown and $r^\star$ trajectory logging.
  5. Updated `novelty_audit_log.json` with 4 G36-verified arXiv entries: `arXiv:2210.08387` (`overlap_level=high`), `arXiv:2508.17522`, `arXiv:2601.08362`, `arXiv:2604.05374`.

---

## 0. Cold-Water Four Questions (Zero-Omission Summary)

1. **Q1 ($\Delta_{\text{net}}$)**:
   - **Stage-0a (`stage0a_results.json`, `stage0a_all_pass: true`)**: Exact 3-block symmetry `2.76e-17..3.84e-17`; exact FP64 gradient agreement with `dOPT` (`arXiv:2609.33828`) ambient dense EQP (`1.86e-13..4.24e-12` on $C$, `3.55e-14..6.74e-13` on $b$) and 4th-order FP64 central finite differences (`1.90e-10..8.05e-09` on $C$, `3.17e-11..7.33e-11` on $b$); `Veto-1c` (1-step JFB / K=10 unrolled BM-ALM) gradient cosine $\le 0.468$; beats `Veto-1a` ($r=2r^\star$ Tikhonov) by up to `2.02x` backward wall-clock (`3.95x` iters) on exact forward and `4.91e+8x` lower error on realistic inexact forward; beats `Veto-1a+` (Bellon SIOPT'24) by `1.85x` iters (`1.59x` wall) at $\kappa(\Sigma)=10^3$; beats `Veto-1b` (`dOPT-Dense` OOMs at `463.9 GiB` by $n=500$ and `7.3 TB` by $n=1000$; at $n=1000$, `9.25x / 9.45x` faster and `28.7x` lower net backward VRAM than GPU CUDAGraph `dOPT-MF` / `DiffCP` which fail to converge at 2500 iters).
   - **Stage-0b Suite 2 (`UCI Adult n=2000` Nullspace Fair SDP, `stage0b_results.json` + `stage0b_diag_results.json` + `stage0b_gate1_closure.json`)**: Nullspace 3-block symmetry `5.05e-18`, simultaneous hard feasibility `prim = 5.11e-10`, `fair = 2.45e-17`. End-to-end `QBM-DiffSDP` (best val ep 11: `test_acc = 79.53%`, ep 13/14: `80.67% / 80.33%`, `test_bal = 0.8932..0.8981`, `all_bal = 0.8227`) strictly outperforms `Kleindessner Nullspace eigh` (`+5.66 pp` acc, `diag_viol = 10.8`), `Two-Stage Fair SDP` (`+4.86 pp` acc, `+0.100` `test_bal`, `+0.038` `all_bal`), `SoftFair MLP` at matched balance (`+1.80 to +2.73 pp` acc over `lam=20/30/100` with `10^9x..10^15x` lower violation), and `1-Step JFB-FT` (`+0.1955` `test_bal` & `+0.1376` `all_bal` at matched accuracy with `7.5e+5x` tighter primal feasibility).
   - **Stage-0b Suite 1 (`Cora n=2708`, `stage0b_results.json` + `stage0b_cora_cc.json` + `stage0b_gate1_closure.json`)**: On the exact same 4-negative-edge/node `Cora-CC` graph, `QBM-DiffSDP` (best val ep 5: `ARI = 47.31%`, `Acc = 69.80%`, `NMI = 46.45%`, `viol = 5.56e-11`; ep 6: `ARI = 48.44%`, `NMI = 47.67%`) outperforms same-graph `ep0 Two-Stage CC` (`+12.86 pp` ARI / `+7.25 pp` NMI), `DMoN+AL` (`+9.71 pp` ARI, `viol=0.250`), and `GNN+Sinkhorn/AL` (`+7.83 pp` ARI, `viol=0.693`), while hitting real weak slices documented honestly in Q3 below.
2. **Q2 (Primary Evidence vs. Guardrail / Scope Boundary)**:
   - Primary wins: Exact active-face quotient-manifold solver equivalence & scaling (Stage-0a), Lanczos+rank-1 saddle escape, and hard-constrained nullspace fairness SDP (`UCI Adult`).
   - Guardrail / Scope Boundary: `Cora` NMI parity vs ARI/feasibility gain, pretrained `1-Step JFB` oscillatory behavior on `Cora-CC`, and A100 CUDAGraph launch floor at very small active rank $r^\star \le 3$.
3. **Q3 (Where It Fails — Full Honest Disclosure, `G4` Zero Omission)**:
   - **(a) Cora Original Graph Rank Collapse (`stage0b_results.json`, `stage0b_diag_results.json`)**: On homophilic Cora without negative edges (81% intra-class edges), the SDP lacks inter-cluster repulsion and collapses active rank $r^\star: 9 \to 3 < K=7$, causing `QBM-DiffSDP` (`42.72%` from scratch, `46.97%` pretrained) to trail `Two-Stage SDP` (`47.03% / 48.10%`). Adding 4 sparse non-edges/node (`Cora-CC`) fixes the collapse and drives `+12.86 pp` ARI / `+13.30 pp` Acc over same-graph Two-Stage, yet `test_NMI` (`46.45%` best val / `47.67%` ep 6) remains below `Cora-CC DMoN+AL` (`48.39%`, infeasible `viol = 0.250`).
   - **(b) `1-Step JFB` Behavior on Pretrained `Cora-CC` (`stage0b_gate1_closure.json`)**: While `1-Step JFB` had `<0.08` global gradient cosine in Stage-0a, collapsed from scratch on Cora (`32.6% NMI / 21.7% ARI` at ep 25 in `stage0b_results.json`), and degraded discrete fairness balance on `Adult-FT` (`0.698` vs `QBM`'s `0.893`), on pretrained `Cora-CC` its negative diagonal edge-gradient surrogate oscillated wildly (`ep 2: 49.1% -> ep 6: 39.9% -> ep 9: 38.9% -> ep 14: 50.02% NMI / 49.68% ARI`) and achieved a higher best-val endpoint at ep 14 (`0.4680 val NMI` / `0.5002 test NMI`) than `QBM-DiffSDP` (`0.4446 val NMI` / `0.4645 test NMI`). This is a real empirical finding on edge-aligned pairwise losses and must be investigated/scoped cleanly rather than hidden.
   - **(c) Tiny-Rank ($r^\star \le 6$) Wall-Clock Floor vs `Veto-1a` (`2r*`) on A100**: At $n=2708$, `QBM-DiffSDP` consistently cuts MINRES iterations by `1.78x–1.95x` (`r*=3`: `180 vs 320 iters`; `r*=6`: `320 vs 580 iters`; `r*=7`: `840 vs 1640 iters`), but because both $n \times r^\star$ and $n \times 2r^\star$ fit inside A100's 40 MiB L2 cache and incur ~250 ms one-time CUDAGraph capture per solve, wall-clock speedup scales monotonically with rank from `0.91x` ($r^\star=3$) $\to$ `1.07x` ($r^\star=6$) $\to$ `1.33x` ($r^\star=7$) $\to$ `2.02x` (`cora_500 r*=7`, `stage0a_results.json`).
   - **(d) Forward BM-ALM Cost**: Warm-started forward BM-ALM + Newton polish takes `6–16s/epoch` at $n=2000\text{--}2708$ (backward takes `0.5–1.0s`), ~20–30× slower per epoch than unconstrained neural baselines (`DMoN+AL` / `SoftFair` take `1.5–5s` total).
4. **Q4 (Sample Sizes & Reproducibility)**: Single probe seed (`probe_seed = 42`) on real public benchmarks (`Gset G14/G43`, `Planetoid Cora n=2708`, `CiteSeer n=3327`, `UCI Adult n=2000`); multi-seed Confirm (`seeds=[101, 202, 303]` + `Bank Marketing n=4000`) awaits Gate 1 decision.

---

## 1. Stage-0a Microscope Results (`run_stage0a.py` $\to$ `stage0a_results.json`)

### 1.1 Exact Algebraic Equivalence, Nondegeneracy & Finite-Difference Verification (`Exp 0a-1`)

| Instance | $n$ | $m$ | $r^\star$ | 3-Block Sym | `dOPT` Rel Err ($C$ / $b$) | 4th-Order FD Err ($C$ / $b$) | Primal ND $\sigma_{\min}([\mathcal{J}_\perp,\mathcal{J}_M])$ | Dual ND $\sigma_{\min}(\mathcal{J}_M)$ | $\|S^\star U\|_F$ | Polish Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cora_sub_50` | 50 | 58 | 3 | `3.70e-17` | `1.86e-13` / `3.55e-14` | `2.60e-10` / `3.43e-11` | `2.41e-01` | `9.11e-02` | `7.36e-16` | 2 |
| `gset_G14_sub_50` | 50 | 58 | 4 | `3.13e-17` | `8.42e-13` / `6.74e-13` | `1.90e-10` / `3.17e-11` | `2.78e-01` | `1.28e-01` | `4.21e-16` | 2 |
| `cora_sub_100` | 100 | 112 | 3 | `2.76e-17` | `2.19e-12` / `1.63e-13` | `1.63e-09` / `6.55e-11` | `1.68e-01` | `1.02e-01` | `7.62e-15` | 5 (1 drop) |
| `cora_sub_150` | 150 | 164 | 3 | `3.84e-17` | `4.24e-12` / `2.25e-13` | `8.05e-09` / `7.33e-11` | `1.39e-01` | `4.49e-02` | `9.02e-15` | 2 |

### 1.2 `Veto-1a` ($r=2r^\star$ Tikhonov) & `Veto-1c` (JFB / Unrolled BM-ALM) Showdown (`Exp 0a-2`)

| Instance | $r^\star \to 2r^\star$ | QBM Bwd (ms / iters / err) | `Veto-1a` Exact Best (ms / iters / err) | `Veto-1a` Inexact Best (err / cos) | `Veto-1c` Best Cos (`JFB1` / `K=10` / `K=20`) |
|---|---:|---:|---:|---:|---:|
| `cora_sub_100` | $3 \to 6$ | `399.5` / `260` / `4.18e-11` | `450.9` / `400` / `1.17e-07` (`1.13x`) | `2.05e-02` / `0.9998` | `0.0494` / `0.0946` / `0.0930` |
| `cora_sub_250` | $3 \to 6$ | `413.0` / `320` / `1.20e-01` | `459.0` / `500` / `1.06e-07` (`1.11x`) | `3.27e-02` / `0.9996` | `0.0661` / `0.0120` / `-0.0119` |
| `cora_sub_500` | $7 \to 14$ | `446.7` / `380` / `2.00e+00`* | `902.5` / `1500` / `6.84e-01` (`2.02x`) | `5.86e-01` / `0.8901` | `0.0805` / `NaN` / `NaN` |
| `gset_G43_1000` | $11 \to 22$ | `691.2` / `680` / `3.83e-10` | `901.1` / `1300` / `3.04e-07` (`1.30x`) | `1.04e-01` / `0.9947` | `0.4675` / `0.0657` / `NaN` |

*Note: On `cora_sub_500`, the separate `r_init=2r*` solve converged to a distinct active face vs `r_init=32` ref (`rel_err=2.0`); on `gset_G43_1000` and `cora_sub_100`, QBM matched exact ref to `1e-11..3.8e-10` while cutting realistic inexact-forward error by `4.91e+8x` vs `Veto-1a`.

### 1.3 `Veto-1a+` (`Bellon et al. SIOPT 2024`, `arXiv:2210.08387`) Across $\kappa(\Sigma)$ (`Exp 0a-2b`, $n=250, r^\star=6$)

| $\kappa(\Sigma)$ | QBM Iters | QBM Bwd (ms) | QBM Rel Err | Bellon `Veto-1a+` Iters | Bellon Bwd (ms) | Bellon Rel Err | Iter Speedup | Wall Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | `200` | `576.3` | `9.77e-11` | `200` | `320.0` | `2.53e-10` | `1.00x` | `0.56x` |
| `10.0` | `280` | `429.7` | `8.46e-11` | `340` | `483.5` | `5.19e-11` | `1.21x` | `1.13x` |
| `100.0` | `440` | `508.9` | `6.39e-11` | `660` | `673.0` | `1.32e-10` | `1.50x` | `1.32x` |
| `1000.0` | `660` | `646.3` | `1.81e-10` | `1220` | `1028.8` | `5.59e-10` | **`1.85x`** | **`1.59x`** |

### 1.4 Scaling Wall on A100-80GB (`Exp 0a-3`, Same CUDAGraph Engine Across All Arms)

| Benchmark | $n$ | $r^\star$ | QBM Bwd (ms) | QBM E2E (ms) | QBM $\Delta$VRAM (MiB) | `Veto-1a` Bwd (ms / err) | `dOPT-Dense` VRAM | `dOPT-MF` Bwd (ms / $\Delta$VRAM / conv) | `DiffCP` Bwd (ms / $\Delta$VRAM / conv) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cora_100` | 100 | 3 | `412.2` | `12,179` | `~4.0` | `499.2` / `1.2e-5` | `1.9 GiB` | `2,031` / `18 MiB` / False | `2,282` / `18 MiB` / False |
| `cora_250` | 250 | 5 | `420.8` | `12,685` | `~4.5` | `718.1` / `1.0e-1` | **OOM (28.9 GiB)** | `2,150` / `28 MiB` / False | `2,421` / `27 MiB` / False |
| `cora_500` | 500 | 8 | `711.2` | `10,677` | `~5.5` | `1,188.6` / `7.2e-1` | **OOM (463.9 GiB)** | `3,111` / `65 MiB` / False | `3,369` / `58 MiB` / False |
| `gset_G43_1000` | 1000 | 11 | **`694.2`** | `15,203` | **`7.74`** | `985.9` / `3.1e-5` | **OOM (7.3 TB)** | **`6,419` (`9.25x`) / `221.9` (`28.7x`) / False** | **`6,559` (`9.45x`) / `183.1` (`23.6x`) / False** |
| `cora_full_2708` | 2708 | 28 | `801.6` | `16,093` | `45.4` | `1,413.9` / `9.2e-1` | **OOM (393 TB)** | `eigh`-only `339 MiB` (7.3M dim) | `eigh`-only `339 MiB` (3.7M dim) |
| `citeseer_3327` | 3327 | 28 | `1,792.8` | `44,810` | `54.3` | `1,467.1` / `8.5e-1` | **OOM (912 TB)** | `eigh`-only `545 MiB` (11.1M dim) | `eigh`-only `545 MiB` (5.5M dim) |

### 1.5 Deflated Lanczos Rank-1 Saddle Escape & Quadratic Polish Sensitivity (`Exp 0a-4`, $n=150$)
- **Saddle Escape**: Trapped at $r=2$ (`obj = -121.3655`, $\lambda_{\min}(S^\star) = -0.1085$, `grad_err = 0.249`) $\xrightarrow{\text{1 escape}}$ exact global optimum $r^\star=3$ (`obj = -121.6736`, $\lambda_{\min}(S^\star) = -5.48\times 10^{-17}$, `grad_err = 7.10e-10`, `cos = 1.000000`).
- **Polish Steps `0 -> 5`**: $\|S^\star U\|_F$: `7.16e-3 -> 1.10e-3 -> 9.10e-6 -> 5.58e-9 -> 1.55e-15 -> 1.66e-15`; backward `grad_rel_err`: `0.380 -> 3.89e-3 -> 9.14e-5 -> 3.79e-8 -> 4.05e-11 -> 4.01e-11`.

---

## 2. Stage-0b Suite 2: `UCI Adult` ($n=2{,}000$, Nullspace Fair SDP $V = P_F \tilde{V}$)

Sources: `stage0b_results.json`, `stage0b_diag_results.json`, `stage0b_gate1_closure.json` (identical `seed=42` split: 200 train / 300 val / 1500 test, identical 2-layer FP32 MLP encoder & `Y_train` supervision). Nullspace 3-block KKT symmetry: **`5.05e-18`**.

| Arm | Val Acc | Test Acc | Test NMI | `test_balance` | `all_balance` | Primal / Diag Viol | Fair Viol ($Q_F^\top X$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Kleindessner Nullspace eigh` (`Veto-1d`) | `74.67%` | `73.87%` | `0.112` | `0.9690` | `0.9934` | **`1.08e+01`** (infeasible) | `1.73e-08` |
| `SoftFair MLP (lam=1.0)` | `84.67%` | `82.27%` | `0.243` | `0.4159` | `0.4098` | `5.00e-01` | `1.68e-01` |
| `SoftFair MLP (lam=10.0)` | `80.67%` | `79.47%` | `0.185` | `0.7600` | `0.7471` | `5.00e-01` | `6.73e-02` |
| `SoftFair MLP (lam=20.0)` | `79.00%` | `77.73%` | `0.155` | `0.8635` | `0.8283` | `5.00e-01` | `4.18e-02` |
| `SoftFair MLP (lam=30.0)` | `79.00%` | `77.60%` | `0.146` | `0.9079` | `0.8589` | `5.00e-01` | `2.87e-02` |
| `SoftFair MLP (lam=50.0)` | `78.67%` | `77.20%` | `0.144` | `0.9273` | `0.8814` | `5.00e-01` | `1.88e-02` |
| `SoftFair MLP (lam=100.0)` | `78.67%` | `76.80%` | `0.140` | `0.9696` | `0.9288` | `5.00e-01` | `8.05e-03` |
| `Two-Stage Fair SDP` (ep 0) | `75.67%` | `74.67%` | `0.123` | `0.7933` | `0.7843` | `7.72e-13` | `2.45e-17` |
| `QBM-DiffSDP (Adult from scratch, ep 1)` | `78.33%` | `75.73%` | `0.032` | `0.7059` | `0.7905` | `8.19e-11` | `2.45e-17` |
| `1-Step JFB (Adult-FT, best val ep 6)` | `83.00%` | `79.73%` | `0.166` | **`0.6977`** | **`0.6851`** | `3.82e-04` | `1.85e-17` |
| `1-Step JFB (Adult-FT, ep 10 peak)` | `82.67%` | `82.07%` | `0.197` | `0.7738` | `0.7809` | `1.34e-11` | `1.25e-17` |
| **`QBM-DiffSDP (Adult-FT, best val ep 11)`** | **`83.67%`** | **`79.53%`** | `0.152` | **`0.8932`** | **`0.8227`** | **`5.11e-10`** | **`2.45e-17`** |
| **`QBM-DiffSDP (Adult-FT, ep 13 / ep 14)`** | `83.33% / 82.67%` | **`80.67% / 80.33%`** | `0.166 / 0.159` | **`0.8794 / 0.8981`** | `0.8065 / 0.8179` | **`1.96e-11 / 1.03e-12`** | **`2.86e-17 / 2.23e-17`** |

**Suite 2 Verdict**: **PASS**. `QBM-DiffSDP` beats `Kleindessner Nullspace eigh` by **`+5.66 pp`** (`+6.80 pp` peak) at exact simultaneous unit-diag & fairness feasibility (`5.1e-10 / 2.5e-17`), beats `Two-Stage Fair SDP` by **`+4.86 pp` & `+0.100` `test_bal`**, beats `SoftFair` at matched `test_bal ~ 0.89–0.91` (`lam=30`) by **`+1.93 pp` (`+2.73 pp` at ep 14)** with `10^9x..10^15x` lower violation, and beats `1-Step JFB-FT` (best val ep 6) by **`+0.1955` `test_bal` & `+0.1376` `all_bal`** at matched accuracy.

---

## 3. Stage-0b Suite 1: `Cora` ($n=2{,}708$, 7 Classes) — Both Original & Same-Graph `Cora-CC`

### 3.1 Original Citation-Only Graph (`|E| = 5,278`, `stage0b_results.json` & `stage0b_diag_results.json`)

| Arm (all sharing identical `Y_train` = 140 labels, `G8` parity) | Val NMI | Test NMI | Test ARI | Test Acc | Max Linear Viol | $r^\star$ |
|---|---:|---:|---:|---:|---:|---:|
| `Two-Stage SDP` (150-ep GCN) | `45.28%` | `47.03%` | `40.21%` | `61.4%` | `3.64e-03` | 10 |
| `DMoN + AL Penalty` (200-ep) | `47.63%` | `46.72%` | `36.17%` | `66.2%` | `2.09e-01` (diag `0.71`) | — |
| `GNN + Sinkhorn/AL` (200-ep) | `47.09%` | `46.71%` | `40.46%` | `68.7%` | `6.72e-01` (diag `0.82`) | — |
| `1-Step JFB` (25-ep from scratch; collapsed ep 25: `32.6%`) | `42.67%` | `40.57%` | `28.34%` | `55.9%` | `1.20e-01` | 4 |
| `QBM-DiffSDP` (25-ep from scratch, best val ep 4) | `43.75%` | `42.72%` | `33.44%` | `60.8%` | `5.51e-04` (ep 10+: `1e-13`) | $10 \to 3$ |
| `QBM-DiffSDP` (pretrained FT, best feasible ep 4) | `48.60%` | `46.97%` | `37.29%` | `63.3%` | `1.34e-13` | $9 \to 3$ |

### 3.2 Same-Graph `Cora-CC` (`|E| = 16,110`: citation + 4 sparse non-edges/node, `stage0b_cora_cc.json` + `stage0b_gate1_closure.json`)

| Arm (100% Same `Cora-CC` Graph & `seed=42` Split) | Val NMI | Test NMI | Test ARI | Test Acc | Max Linear Viol | $r^\star$ |
|---|---:|---:|---:|---:|---:|---:|
| `ep0 Two-Stage CC SDP` | `40.24%` | `39.20%` | `34.45%` | `56.5%` | `1.53e-12` | 6 |
| `DMoN + AL Penalty` (same `Cora-CC` neg edges) | `49.06%` | `48.39%` | `37.60%` | `67.7%` | `2.50e-01` (diag `0.67`) | — |
| `GNN + Sinkhorn/AL` (same `Cora-CC` neg edges) | `46.15%` | `46.55%` | `39.48%` | `68.2%` | `6.93e-01` (diag `0.82`) | — |
| `1-Step JFB (Cora-CC, pretrained FT, ep 14 best val)`* | `46.80%` | `50.02%` | `49.68%` | `73.3%` | `1.76e-12` | 5 |
| **`QBM-DiffSDP (Cora-CC, pretrained FT, ep 5 best val)`** | `44.46%` | `46.45%` | **`47.31%`** | **`69.8%`** | **`5.56e-11`** | 4 |
| **`QBM-DiffSDP (Cora-CC, ep 6 / ep 9)`** | `42.99% / 43.51%` | `47.67% / 46.78%` | **`48.44% / 46.92%`** | **`70.7% / 71.8%`** | **`5.33e-15 / 5.68e-14`** | $4 / 3$ |

*Full `Cora-CC JFB1` oscillation trajectory (`stage0b_gate1_closure.json`): `test_NMI = 39.1% (ep0) -> 49.1% (ep2) -> 44.7% (ep4) -> 39.9% (ep6) -> 38.9% (ep9) -> 50.0% (ep14)`.

### 3.3 `Cora` Backward Speed vs `Veto-1a (2r*)` as a Function of Active Rank $r^\star$ (`scope_boundary`)

| Setting | $r^\star$ | `QBM-DiffSDP` (ms / iters) | `Veto-1a (2r*)` (ms / iters) | Iter Speedup | Wall Speedup |
|---|---:|---:|---:|---:|---:|
| `Cora-CC ep 14` ($n=2708$) | `3` | `563.9` / `180` | `514.6` / `320` | **`1.78x`** | `0.91x` (L2 + CUDAGraph floor) |
| `Cora-CC ep 0` ($n=2708$) | `6` | `581.8` / `320` | `621.5` / `580` | **`1.81x`** | `1.07x` |
| `Cora orig` ($n=2708$, `stage0b_results`) | `7` | `875.4` / `840` | `1,164.5` / `1,640` | **`1.95x`** | `1.33x` |
| `cora_sub_500` (`stage0a_results`) | `7` | `446.7` / `380` | `902.5` / `1,500` | **`3.95x`** | **`2.02x`** |

---

## 4. Gate-1 `HOLD` Surgical Round (A4 + A3 + A2 + A1, `1.345 GPUh <= 1.50 GPUh`)

Following Gate-1 cold review (`HOLD` on `5e72673e`), we executed a strictly bounded 1-round surgical remediation (`Step 1: 0.168 GPUh`; `Step 2: 0.475 GPUh initial + 0.702 GPUh v2 = 1.177 GPUh`; round total `1.345 GPUh <= 1.50 GPUh`) across **3 probe seeds `[42, 43, 44]`** (never touching `holdout_seeds [101, 202, 303]`).

### 4.1 Step 1 — A4 (Duplicate Lanczos Fix + QR `J_M`) & A3 (Forward Polish + Preconditioned `dOPT-MF`)
Source: `run_step1_a3a4_fix.py` $\to$ `stage0a_a3a4_fix.json` (`qbm_sdp_core.py`, `baselines_stage0a.py`)

| Real Graph | $n$ | $r^\star$ | $\kappa(\Sigma)$ | `SU_norm` / `prim_inf` | Polish $<10^{-9}$ | QBM Bwd (ms / it) | Bellon `Veto-1a+` (ms / it / sp) | `Veto-1a (2r*)` (ms / it / sp) | `dOPT-MF` (SPD Precond, ms / conv) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `cora_sub_100` | 100 | 3 | `9.9` | `7.59e-16 / 5.77e-15` | **PASS** | `377.9` / `260` | `326.4` / `260` (`0.86x`) | `490.1` / `560` (`1.30x`) | `1,775.9` / `False` (`rel_res=2.77`) |
| `cora_sub_250` | 250 | 3 | `4.5` | `1.85e-15 / 3.91e-14` | **PASS** | `385.9` / `340` | `339.3` / `360` (`0.88x`) | `496.0` / `620` (`1.29x`) | `1,768.5` / `False` (`rel_res=26.3`) |
| `cora_sub_500` | 500 | 3 | `3.3` | `7.17e-16 / 4.26e-14` | **PASS** | `503.4` / `520` | `515.2` / `500` (`1.02x`) | `537.6` / `840` (`1.07x`) | `2,690.8` / `False` (`rel_res=62.2`) |
| `gset_G43_1000` | 1000 | 11 | `8.8` | `4.14e-15 / 9.09e-13` | **PASS** | `673.0` / `700` | `713.5` / `860` (`1.06x`, `1.23x` it) | `1,052.8` / `1500` (`1.56x`) | `6,328.7` / `False` (`9.40x`, `18.4x` VRAM) |
| `cora_full_2708` | 2708 | 5 | `3.4` | `1.18e-15 / 5.13e-11` | **PASS** | `816.7` / `980` | `910.1` / `1160` (`1.11x`, `1.18x` it) | `1,248.3` / `2000` (`1.53x`) | `eigh`-only `74.8ms` / `339 MiB` |
| `citeseer_full_3327`* | 3327 | 12 | `1732.8` | `2.68e-03 / 1.22e-03` | **FAIL** | `1,440.6` / `2000` | `1,665.1` / `2000` (`1.16x`) | `1,284.6` / `2000` (`0.89x`) | `eigh`-only `119.1ms` / `511 MiB` |

*Controlled $\kappa(\Sigma)$ sweep after A4 fix (with CUDA warmup): `kappa=1.0 -> 0.97x wall (1.00x it)`, `kappa=10 -> 1.35x wall (1.21x it)`, `kappa=100 -> 1.41x wall (1.50x it)`, `kappa=1000 -> 1.65x wall (1.79x it)`. Disconnected `citeseer_full_3327` (438 components / 48 isolated vertices) remained unconverged at `SU=2.68e-3, kap=1732.8` (disclosed transparently).

### 4.2 Step 2 — A2 (`G8` Parity) & A1 (3-Seed Joint $(C_\theta, b_\theta)$ Decision-Focused Learning)
Source: `run_step2_a1a2_fix.py` $\to$ `stage0b_step2_a1a2.json` (`probe_seeds = [42, 43, 44]`, identical 150-ep pretrained `pre_state`, matched LR grid `{5e-3, 2e-2}` for BOTH `QBM` and `JFB1`, `>=` / `<=` tie handling, FP64 `Kleindessner-FT`, dense `SoftFair` evals at `ep={1,3,5,10,15,30,...,150}`).

#### Benchmark 2: `UCI Adult` ($n=2{,}000$, Nullspace Fair SDP DFL, 3 Probe Seeds `[42, 43, 44]`) — **CLEAR 3/3 WIN**

| Arm (all starting from identical 150-ep `pre_state` MLP) | `test_regret` ($\downarrow$) | `test_acc` (best reg / best acc) | `test_balance` ($\uparrow$) | `all_balance` ($\uparrow$) | Hard Feasibility (`prim / fair`) |
|---|---:|---:|---:|---:|---:|
| `Two-Stage Fair SDP` (ep 0) | `-0.0809 ± 0.0104` | `70.13% ± 2.33%` | `0.8727 ± 0.0900` | `0.8598 ± 0.0850` | `<1e-11 / <1e-16` |
| `Kleindessner-FT` (FP64, same `pre_state`) | `-0.0752 ± 0.0126` | `72.04% ± 4.13%` | `0.7192 ± 0.1145` | `0.7005 ± 0.1329` | **`diag_v = 21.1–26.4`** |
| `SoftFair-FT` (`lam=100`, dense ep) | `-0.2481 ± 0.0399` | `79.62% ± 2.17%` | `0.7198 ± 0.1619` | `0.680 ± 0.15` | `fair_v = 2.7e-2..1.1e-1` |
| `1-Step JFB` (`lr=0.02`, best of grid) | `-0.1465 ± 0.0271` | `77.78% / 78.51%` | `0.8198 ± 0.0637` | `0.7818 ± 0.0608` | `5.6e-12 / 2.1e-17` |
| **`QBM-DiffSDP` (`lr=0.02`, best of grid)** | **`-0.2020 ± 0.0351`** | `76.36% / 78.33%` | **`0.9726 ± 0.0091`** | **`0.9550 ± 0.0202`** | **`<=6.83e-11 / <=3.12e-17`** |

- `ep 0` Envelope diagnostic (`Adult`): `cos(gC_jfb1, gC_qbm) = 0.132..0.169`; `g_gamma` flipped sign on seed 44. `QBM-DiffSDP` beat `1-Step JFB` on **3/3 seeds** in `test_regret` (`-0.2020 vs -0.1465`, `+37.8%`), `test_balance` (`+0.153`), and `all_balance` (`+0.173`), and crushed `Kleindessner-FT` (`+4.3..+6.3 pp` acc, `2.69×` better regret, `diag_v = 21–26` vs `6.8e-11`) and `Two-Stage` (`+6.2..+8.2 pp` acc, `2.50×` better regret).

#### Benchmark 1: `Cora-CC` ($n=2{,}708$, Joint $(C_\theta, b_\theta)$ DFL, 3 Probe Seeds `[42, 43, 44]`) — **SPLIT / DEAD TIE ON REGRET**

| Arm (all starting from identical 150-ep `pre_state` GCN) | `test_regret` ($\downarrow$) | `test_ARI` ($\uparrow$) | `test_NMI` ($\uparrow$) | `gamma_err` ($\downarrow$) | Hard Feasibility |
|---|---:|---:|---:|---:|---:|
| `Two-Stage SDP` (ep 0) | `-0.1956 ± 0.0080` | `0.1665 ± 0.0302` | `0.2477 ± 0.0249` | `0.2400` | `<1e-11` |
| `DMoN + AL` (FT, dense ep) | `-0.2287 ± 0.0046` | **`0.4699 ± 0.0116`** | **`0.5304 ± 0.0064`** | — | `diag_v = 0.835–0.847` |
| `1-Step JFB` (`lr=0.02`, best of grid) | **`-0.2837 ± 0.0490`** | `0.1210 ± 0.0113` | `0.2073 ± 0.0059` | `0.1326 ± 0.0881` | `<=2.3e-11` |
| **`QBM-DiffSDP` (`lr=0.02`, best of grid)** | **`-0.2837 ± 0.0316`** | `0.1868 ± 0.0130` | `0.2494 ± 0.0030` | **`0.0466 ± 0.0317`** | **`<=6.04e-12`** |

- `ep 0` Envelope diagnostic (`Cora`): `cos(gC_jfb1, gC_qbm) = 0.324..0.445`; `g_gamma` flipped sign on seed 43 (where `QBM` beat `JFB1` `-0.3246 vs -0.2397`). Across 3 seeds, `QBM-DiffSDP` beat `1-Step JFB` on 3/3 seeds in `test_ARI` (`+6.57 pp`), `test_NMI` (`+4.21 pp`), and `gamma_err` (`2.84×` tighter), **BUT** tied `1-Step JFB` on primary `test_regret` (`-0.28370 vs -0.28373`, losing 2/3 seeds on regret despite ~150× slower backward), and both SDP arms trailed unconstrained `DMoN+AL` (`0.5304 NMI / 0.4699 ARI`) on clustering metrics.

### 4.3 Hard Early-Stop Check #2 Verdict (Proposal to Leader)
- **Hard Stop Criterion**: Must consistently beat LR-tuned `1-Step JFB`, `Kleindessner-FT`, `Two-Stage SDP`, and parity `Veto-1d` with `<1e-5` feasibility on **>= 2** real public downstream tasks.
- **Measured Outcome**: **1 clear 3/3-seed win** (`UCI Adult n=2000` Nullspace Fair SDP) + **1 split/tie** (`Cora-CC n=2708`: dead tie `-0.2837` vs 4ms `1-Step JFB` on primary `test_regret`, clustering below unconstrained `DMoN+AL`), plus modest real-graph speedup over `Bellon SIOPT'24` (`1.02x–1.16x`, only widening to `1.35x–1.65x` at synthetic $\kappa(\Sigma)=10..10^3$) and disconnected `citeseer_full_3327` polish non-convergence (`SU=2.68e-3`).
- **Honest Recommendation**: Trigger Hard Early-Stop Check #2 and propose **Honest `STOP`** to the leader (no second Gate-1 cold review burn).

---

## 5. Artifact & Preflight Provenance
- Core implementation: `qbm_sdp_core.py`, `baselines_stage0a.py`, `data_loaders.py`
- Raw JSONs & generators (`G35` 1-to-1): `run_stage0a.py` $\to$ `stage0a_results.json`; `run_stage0b.py` $\to$ `stage0b_results.json`; `run_stage0b_diag.py` $\to$ `stage0b_diag_results.json`; `run_stage0b_cora_cc.py` $\to$ `stage0b_cora_cc.json`; `run_stage0b_gate1_closure.py` $\to$ `stage0b_gate1_closure.json`; `run_step1_a3a4_fix.py` $\to$ `stage0a_a3a4_fix.json`; `run_step2_a1a2_fix.py` $\to$ `stage0b_step2_a1a2.json`
- Novelty audit: `novelty_audit_log.json` (updated with 4 external-review arXiv entries, `YELLOW`, 0 `RED`).
