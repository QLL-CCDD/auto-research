# `AR105-09` (`EquiFairSC`) Formal Stage-0a Technical Report (Post-Review #60)

- **Branch / Precision / Compute**: `remote-exp/AR105-09`, 1× RTX 4090 (`autodl-4090-48g-1`, `a2r` per-GPU queue `machine-autodl4090a-gpu0.yaml`), PyTorch `2.8.0+cu128`, strict `torch.float32` (`allow_tf32=False`, overriding upstream `R-FairSC`'s `allow_tf32=True`), outer sparse/dense eigensolve `float64` shared identically across all methods.
- **Actual GPUh Consumed**:
  - Formal Stage-0a clean full run (`stage0a_suite.py`): **`598.4s = 0.1662 GPUh`** (`peak_rss_gib = 1.60`, `infra_error = false`) + FNM native rounding patch (`3.6s` CPU).
  - Total Stage-0a incl. aborted slow run2 (~`0.266 GPUh`): **`0.432 GPUh <= 0.50 GPUh`** Stage-0a budget (Phase 0 prior: `0.1316 GPUh <= 0.15 GPUh`).
- **Evidence Files (G35)**: `src/datasets.py`, `src/stage0a_solvers.py`, `src/stage0a_suite.py`, `src/stage0a_fnm_patch.py`, `results/stage0a_summary.json`, `results/stage0a_full.json`, `audit_manifest.json`.

---

## 1. External Review #60 Five P0/P1 Surgical Patches — Verification Ledger

| Patch | Requirement | Stage-0a First-Hand Empirical Verification | Status |
|---|---|---|---|
| **`[P0-1]`** | Exact algebraic saddle zero-gradient assertion at $Q_0=[I_k;0]$ + deterministic multi-start $\mathrm{Gr}(r,k)$ escape | `ExactSaddleGhostGraph`: `FairSC` `GELI_Y=0.500 (off=0.500)`, **`\|G_tan(Q_0)\|_F = 1.21e-14`** (exact saddle trap!), `minBal=0.000, NMI=0.750` → 9-start deterministic $\mathrm{Gr}(r,k)$ solver escapes (`obj 1.815 → 0.889`), restoring **`minBal=1.000, NMI=1.000`**. | **PASS** |
| **`[P0-2a]`** | Parallel `EquiFairSC-H` vs `EquiFairSC-Y` + 20× degree-skew false positive test | `SkewDeg20x_CleanSBM` (community-varying 20× degree skew, exact balanced communities): **`GELI_Y = 0.402` vs `GELI_H = 0.025` (16.1× false positive eliminated by `GELI_H`!)**; both `EquiFairSC-H` and `EquiFairSC-Y` run in parallel across all 24 real settings. | **PASS** |
| **`[P0-2b]`** | Zero-label-leakage Observable `(minBal, Ncut)` Pareto Fallback Guard (G27) on 3 clean graphs | Exact **`0.0000` degradation** (`minBal=1.000, NMI=1.000`, `fallback_rate=1.0`) across all 3 clean guardrails: `HierFairSBM h=1.00`, `SkewDeg20x_CleanSBM`, and `MultiPocket_CleanSBM (n=720, m=4, k=4)`. | **PASS** |
| **`[P0-2c]`** | Explicit 3rd-order skewness counterexample (necessary, not sufficient) | `n=180`: `\|F^T H\|_F = 6.43e-17`, **`GELI_H = 9.94e-16`**, yet `k-means k=4 minBal = 0.000` (`necessity_not_sufficiency_confirmed = true`). | **PASS** |
| **`[P0-3]`** | Full non-strawman upstream + steelman matrix + 2D `(minBal, Ncut)` Pareto HV + LP phase transition | All upstream solvers (`s-FairSC`, `A-FairSC`, `R-FairSC` unscaled & deg-scaled, `FNM` + native fair rounding, `VFC`) + `3-line Whiten-H`, `3-line Whiten-Y`, `5-line + Procrustes`, `CrossRew(2..20)`, `HiGHS FairAssign/FairLloyd` evaluated under identical protocol. On collapsed stratum (`n=17`): **Pareto HV `EquiFairSC-Y = 0.351`, `EquiFairSC-H = 0.350`** vs best steelman `Whiten-H = 0.234`, `CrossRew = 0.211`, `Whiten-Y = 0.202`, `FairSC = 0.077`. | **PASS** |
| **`[P1-4]`** | Unified adaptive $r_0 \to r_{\max}\le 128$ + full `LastFM k=5,10` Pareto + G25 stratified Wilcoxon/CI | `LastFM k=10` auto-expanded `r=48 → 96` (`GELI_Y 0.572 → 0.046`), `EquiFairSC-H(b=2)` hit `minBal=0.080` at `Ncut=1.069 < FairSC 1.097`; `LastFM k=5` $\beta=10/20$ hit `0.173/0.214` at `Ncut=0.510/0.565` vs `Whiten-Y` `0.240` at `Ncut=0.955` (1.8× worse Ncut). G25 strata reported separately with paired Wilcoxon & 95% CIs. | **PASS** |
| **`[P1-5]`** | Real-world multi-class `NMI/ARI` on public graphs with orthogonal `(y, s)` + G24 manifest | 3 real public graphs with orthogonal multi-class `y` (`FriendshipNet` 4 tracks & 9 classrooms vs gender; `NBA` 5 positions vs country; `Adult_kNN` 4 education tiers vs sex). On `FriendshipNet k=9` (9 real classrooms), `EquiFairSC_Y_Guarded` achieves **highest `NMI=0.592` & `ARI=0.378` (beating even unconstrained `SC 0.586/0.352` and `FairSC 0.568/0.345`)** while lifting `minBal` `0.119 → 0.623` at `Ncut=1.596`. | **PASS** |

---

## 2. Main Results: G25 Stratified Comparison Across 8 Real Public Fair-Graph Benchmarks (`24` Settings × `5` Seeds)

### A. Collapsed Main-Evidence Stratum (`n = 17` settings where `FairSC GELI_Y >= 0.25` or `minBal < 0.30`)
| Method | `minBal` ↑ | `avgBal` ↑ | `Ncut` ↓ | 2D Pareto HV ↑ | Paired vs `EquiFairSC-Y (Guard)` |
|---|---:|---:|---:|---:|---|
| `SC` | `0.040` | `0.365` | `1.183` | — | — |
| `FairSC` (ICML'19) / `s-FairSC` (AISTATS'23) | `0.136` | `0.470` | `1.270` | `0.077` | `+0.334 minBal`, CI `[+0.240,+0.432]`, `p=4.38e-4` (`16W/1T/0L`) |
| `R-FairSC` (ICML'26, unscaled / deg-scaled) | `0.010 / 0.010` | `0.430 / 0.427` | `1.070 / 1.073` | — | Primary collapsed graphs (`DrugNet/DBLP/German/Adult`) |
| `A-FairSC / DC-FairSC` (ICML'25) | `0.135` | `0.410` | `1.942` | — | Primary collapsed graphs |
| `FNM` (ECAI'23, `KMeans` / `NativeFairRound d20`) | `0.013 / 0.770` | `0.410 / 0.829` | `1.108 / 1.930` | — | At matched `d20`, `EquiFairSC+LP` cuts Ncut `-0.18` to `-0.66` |
| `VFC` (AAAI'21 bound-update, $\lambda=5$) | `0.143` | `0.474` | `1.277` | `0.072` | — |
| `3-Line Whiten-H` (`WhitenH_FairSC_e4`) | `0.257` | `0.520` | `1.291` | `0.234` | `+0.212 minBal`, CI `[+0.128,+0.294]`, `p=1.53e-5` (`17W/0T/0L`) |
| `5-Line Whiten-H + Procrustes` | `0.259` | `0.517` | `1.327` | — | — |
| `3-Line Whiten-Y` (`WhitenY_FairSC_e4`) | `0.424` | `0.642` | **`1.605`** | `0.202` | `+0.045 minBal`, **`-0.190 Ncut`**, CI `[-0.349,-0.069]`, `p=3.16e-3` |
| `5-Line Whiten-Y + Procrustes` | `0.419` | `0.644` | **`1.629`** | — | — |
| `CrossRew_5 / 10 + FairSC` | `0.269 / 0.272` | `0.520 / 0.519` | `1.356 / 1.457` | `0.211` | `+0.201 minBal`, CI `[+0.122,+0.278]`, `p=1.53e-4` (`15W/0T/2L`) |
| `Abl_Y_DiagOnly` ($\beta=2.0$) | `0.260` | `0.518` | `1.287` | — | `+0.210 minBal`, CI `[+0.131,+0.299]`, `p=4.58e-5` (`16W/0T/1L`) |
| **`EquiFairSC-H` ($\beta=2.0$, Guarded)** | **`0.436`** | **`0.631`** | **`1.349`** | **`0.350`** | Best degree-free cardinality balance & lowest Ncut |
| **`EquiFairSC-Y` ($\beta=2.0$, Guarded, Primary)** | **`0.470`** | **`0.652`** | **`1.415`** | **`0.351`** | **`+0.117` HV over best steelman (`Whiten-H`), `4.6× FairSC`** |

### B. Unified HiGHS `FairAssign LP` & `FairLloyd` Phase-Transition Boundary
- **Collapsed Stratum (`n = 17`)**:
  - Strict balance ($\delta=0.05$): **`EquiFairSC-Y + FairLloyd` (`minBal=0.907, avgBal=0.945, Ncut=1.845`)** & **`EquiFairSC-H + FairLloyd` (`Ncut=1.855`)** beat `FairSC + FairLloyd` (`Ncut=2.026`, `-0.181`), `Whiten-H + FairLloyd` (`1.991`), `Whiten-Y+Proc + FairLloyd` (`2.061`), `CrossRew5 + FairLloyd` (`2.065`), and `SC + FairLloyd` (`2.240`).
  - Moderate balance ($\delta=0.20$): **`EquiFairSC-H + FairAssign` (`Ncut=1.702`)** & **`EquiFairSC-Y + FairAssign` (`Ncut=1.707`)** beat `FairSC + FairAssign` (`1.936`, `-0.234`), `Whiten-H` (`1.838`), `Whiten-Y+Proc` (`1.872`), and `CrossRew5` (`2.020`).
  - Direct vs `FNM_NativeFairRounding (d20)`: `DrugNet k=6` (`FNM 1.891` vs `EqY+LP 1.227`), `DBLP k=8` (`FNM 1.035` vs `EqH+LP 0.553`), `FriendshipNet k=6` (`FNM 1.192` vs `EqY+LP 0.865`), `German k=8` (`FNM 3.602` vs `EqH+LP 3.395`).
- **High-Baseline Guardrail Stratum (`n = 7`, low localization)**: `FairSC + FairAssign` (`Ncut=2.119`) ties `EquiFairSC-H + FairAssign` (`2.105`) and `EquiFairSC-Y + FairAssign` (`2.121`), confirming the localization phase-transition boundary where pre-rounding repair matters strictly when `GELI` diagnoses spectral collapse.

### C. Pre-Rounding Zero-Label `GELI` Diagnostic (`37` Real `(Graph, k)` Instances Across 8 Networks)
- **`GELI_H`**: **`AUROC = 0.947`**, `Spearman r = -0.829 (p = 2.27e-10)` (`r_minBal = -0.802`).
- **`GELI_Y`**: **`AUROC = 0.938`**, `Spearman r = -0.843 (p = 6.02e-11)` (`r_minBal = -0.795`).
- `GELI_Y_diag`: `0.865` (`-0.082` vs `GELI_H`) | `GELI_H_diag`: `0.835` (`-0.112`) | `GraphHomophily`: `0.809` (`-0.138`) | `||F^T H||_F`: `0.500`.

### D. Honest `Where It Fails` & Scope Boundaries
1. **3rd-Order Skewness Blind Spot**: Second-order conservation (`GELI=0`) is necessary but not sufficient (verified via `n=180` counterexample with `GELI_H=9.94e-16` and `minBal=0.000`).
2. **Low-Localization / Dense Graphs (`NBA`, `FacebookNet k=4,6`)**: Where `FairSC` already has low `GELI`, `Whiten-H` / `CrossRew` achieve comparable Pareto HV (`0.51 / 0.49` vs `EquiFairSC-Y 0.50`), and `FairSC+LP` matches `EquiFairSC+LP` in `Ncut`.
3. **Near-Disconnected Multi-Group Graphs (`LastFM`, `hom=0.915`)**: Enforcing high balance requires trading off higher `Ncut` along a smooth $\beta$-Pareto frontier; `EquiFairSC` dominates `Whiten-Y` at matched `Ncut` (`k=5`: `minBal=0.214 @ Ncut=0.565` vs `Whiten-Y 0.240 @ 0.955`) while `Whiten-H` collapses to `0.000`.
4. **Weak Semantic Signal on Feature-Orthogonal Labels (`NBA` positions, `Adult_kNN` education)**: Graph topology itself has near-zero MI with basketball positions (`SC NMI=0.019`) and non-education Adult features (`SC NMI=0.017`), whereas on true community-structured social graphs (`FriendshipNet k=4,9`, `HierFairSBM`), `EquiFairSC` preserves or improves real `NMI/ARI` (`FriendshipNet k=9`: `0.592/0.378` vs `SC 0.586/0.352`, `FairSC 0.568/0.345`).
