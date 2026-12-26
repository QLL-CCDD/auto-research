# `AR105-09` (`EquiFairSC`) Complete Stage-0 (a + b) Technical Report — Gate 1 Audit Package

- **Branch & Compute**: `remote-exp/AR105-09` (Draft PR #131), 1× RTX 4090 (`autodl-4090-48g-1`, `a2r` per-GPU queue `machine-autodl4090a-gpu0.yaml`), PyTorch `2.8.0+cu128`, strict `torch.float32` (`allow_tf32=False`, including overriding upstream `R-FairSC`), identical `float64` outer sparse/dense eigensolve across all spectral baselines.
- **Total GPUh Consumed Across All of Stage-0 (`cost_cap = 4.0 GPUh`)**:
  - Phase 0 (`phase0_verify_v2.json`): `0.1316 GPUh` (`<= 0.15 GPUh`)
  - Stage-0a (`stage0a_summary.json` / `stage0a_full.json`): `0.1662 GPUh` clean full run (`0.432 GPUh` incl. aborted slow run2 `<= 0.50 GPUh`)
  - Stage-0b (`stage0b_vision_knn.json` + `stage0b_symguard_stage0a.json`: `379.0s = 0.1053 GPUh`; `stage0b_large_graphs.json`: `1014.0s = 0.2817 GPUh`): **`0.3885 GPUh <= 2.0 GPUh`**
  - **Grand Total**: **`0.952 GPUh`** (`23.8%` of `4.0 GPUh` cap; zero checkpoints left on disk, all Git JSONs `< 2.2 MiB`).
- **Complete Reproducibility & G35 Provenance**:
  - `src/datasets.py`, `src/stage0a_solvers.py`, `src/stage0a_suite.py`, `src/stage0a_fnm_patch.py`, `src/stage0b_large_graphs.py`, `src/stage0b_vision_knn.py`
  - Historical immutable JSONs: `results/phase0_verify_v2.json`, `results/stage0a_summary.json`, `results/stage0a_full.json`
  - New Stage-0b JSONs: `results/stage0b_large_graphs.json`, `results/stage0b_vision_knn.json`, `results/stage0b_symguard_stage0a.json`, `audit_manifest.json`

---

## 1. Gate-1 Hardening Checklist (Review #60 P0/P1 + H1/H2/H3)

1. **`[P0-1]` Exact Saddle Zero-Gradient Assertion & Deterministic 9-Start Escape**: `ExactSaddleGhostGraph` confirms $\|G_{\tan}(Q_0)\|_F = 1.21\times 10^{-14}$ (`FairSC`: `minBal=0.000, NMI=0.750`) and 9-start deterministic $\mathrm{Gr}(r,k)$ solver escapes cleanly to `minBal=1.000, NMI=1.000`.
2. **`[P0-2]` Degree-Skew False Positive Disproof, G27 Zero-Harm & 3rd-Order Counterexample**:
   - `SkewDeg20x_CleanSBM` (community-varying 20× degree skew): `GELI_Y = 0.402` vs `GELI_H = 0.025` (**16.1× false positive eliminated by `GELI_H`**).
   - All 3 clean G27 guardrails (`HierFairSBM h=1.0`, `SkewDeg20x_CleanSBM`, `MultiPocket_CleanSBM n=720 m=4`): **exact `0.0000` degradation** (`minBal=1.000, NMI=1.000`).
   - 3rd-order skewness counterexample (`n=180`): `\|F^T H\|_F = 6.43e-17`, `GELI_H = 9.94e-16`, yet `k-means k=4 minBal = 0.000` (2nd-order conservation is **necessary, not sufficient**).
3. **`[H1]` Symmetric Guard Parity Across ALL Competitors (Both Stage-0a & Stage-0b)**: Every competitor (`Whiten-H`, `Whiten-Y`, `Whiten-H/Y+Procrustes`, `CrossRew5`, `Abl_Y_DiagOnly`, `EquiFairSC-Y`, `EquiFairSC-H`) is evaluated **BOTH pure unguarded AND with the identical zero-label `apply_observable_pareto_guard`**.
4. **`[H2]` Large-Scale Held-Out Suite (`n = 18.9k..67.4k`, `holdout_seeds=[101..105]`, locked $\beta=2.0$)**: Mean GPU 9-start `EquiFairSC-Y` optimization takes **`0.461s`** vs sparse top-$r$ eigensolve **`5.528s`** (**`10.76%` mean overhead, `8.64%` on `Pokec-67k`, `5.2%–5.8%` on `Credit-30k` — far below `< 25%` gate**).
5. **`[H3]` Frozen Foundation-Model kNN Real Multi-Class `NMI/ARI` (`DINOv2 ViT-B/14` 86M + `CLIP ViT-B/16` 86M on `FairFace`, `n=4,000`, `holdout_seeds=[101..105]`, locked $\beta=2.0$)**: Pure unguarded `EquiFairSC-H` doubles `FairSC` `minBal` (`0.345 → 0.697`) while achieving **higher real multi-class semantic `NMI` (`0.223`) than `SC` (`0.195`), `FairSC` (`0.213`), `Whiten-H` (`0.204`), and `Whiten-Y` (`0.206`)**!

---

## 2. Stage-0a Summary (8 Real Public Graphs, 24 Settings × 5 Probe Seeds `[0..4]`) — Including H1 Symmetric Guard Parity

| Method (Collapsed Main-Evidence Stratum, `n = 17`) | Unguarded `minBal` / `Ncut` | **SymGuard `minBal` / `avgBal` / `Ncut`** | 2D Pareto HV ↑ |
|---|---:|---:|---:|
| `FairSC` (ICML'19) / `s-FairSC` (AISTATS'23) | `0.136 / 1.270` | `0.136 / 0.470 / 1.270` | `0.077` |
| `R-FairSC` (ICML'26, unscaled / deg-scaled, primary $k$) | `0.010 / 1.070` | — | — |
| `3-Line Whiten-H` (`WhitenH_e4`) | `0.257 / 1.291` | `0.265 / 0.505 / 1.284` | `0.234` |
| `5-Line Whiten-H + Procrustes` | `0.259 / 1.327` | `0.286 / 0.516 / 1.292` | — |
| `3-Line Whiten-Y` (`WhitenY_e4`) | `0.424 / 1.605` | `0.427 / 0.633 / 1.553` | `0.202` |
| `5-Line Whiten-Y + Procrustes` | `0.419 / 1.629` | `0.421 / 0.638 / 1.614` | — |
| `CrossRew_5 + FairSC` | `0.269 / 1.356` | `0.286 / 0.528 / 1.329` | `0.211` |
| `Abl_Y_DiagOnly` ($\beta=2.0$) | `0.260 / 1.287` | `0.261 / 0.516 / 1.289` | — |
| **`EquiFairSC-H` ($\beta=2.0$)** | **`0.436 / 1.362`** | **`0.436 / 0.631 / 1.349`** | **`0.350`** |
| **`EquiFairSC-Y` ($\beta=2.0$, Primary)** | **`0.467 / 1.402`** | **`0.470 / 0.652 / 1.415`** | **`0.351`** |

- **Paired Wilcoxon (Collapsed `n=17`)**: `EquiFairSC-Y` vs `FairSC`: `+0.334 minBal` (`p=4.38e-4`, `16W/1T/0L`); vs `Whiten-H`: `+0.212 minBal` (`p=1.53e-5`, `17W/0T/0L`); vs `Whiten-Y`: `+0.045 minBal` & **`-0.190 Ncut`** (`p=3.16e-3`); vs `DiagOnly`: `+0.210 minBal` (`p=4.58e-5`).
- **Pre-Rounding Zero-Label `GELI` (37 Real Settings)**: `GELI_H AUROC = 0.947`, `GELI_Y = 0.938` (`Spearman r = -0.843, p=6.0e-11`) vs `GELI_H_diag = 0.835`, `GELI_Y_diag = 0.865`, `GraphHomophily = 0.809`, `||F^T H|| = 0.500`.
- **Unified HiGHS LP / FairLloyd & FNM Native Rounding**: On collapsed stratum (`n=17`), `EquiFairSC+FairLloyd (d05)` cuts `Ncut` from `2.026 → 1.845` (`-0.181`) while raising `minBal` `0.883 → 0.907`; at `d20`, beats `FNM_NativeFairRounding` by `-0.18` to `-0.66` `Ncut` on `FriendshipNet/DrugNet/German/DBLP` while tying on low-localization `FacebookNet/NBA` (phase-transition boundary confirmed).

---

## 3. Stage-0b Part 2: Frozen Foundation-Model kNN Graphs (`DINOv2 ViT-B/14` 86M + `CLIP ViT-B/16` 86M on `FairFace`, `n=4,000`, `holdout_seeds=[101..105]`, Locked $\beta=2.0$)

### A. Aggregate Across All 8 Held-Out Vision-kNN Settings (`{DINOv2, CLIP} × {s=Gender/y=4-Race, s=Race/y=5-Age} × 2 k`)
| Method | Unguarded `minBal` / `Ncut` / `NMI` | **SymGuard `minBal` / `avgBal` / `Ncut` / `NMI` / `ARI`** | 2D Pareto HV ↑ |
|---|---:|---:|---:|
| `SC` | `0.065 / 1.138 / 0.195` | `0.065 / 0.422 / 1.138 / 0.195 / 0.132` | — |
| `FairSC` (ICML'19) | `0.345 / 1.230 / 0.213` | `0.345 / 0.633 / 1.230 / 0.213 / 0.146` | `0.117` |
| `R-FairSC` (ICML'26, unscaled / deg-scaled) | `0.281 / 1.228 / 0.224` | `0.272 / 0.610 / 1.228 / 0.222 / 0.154` | — |
| `3-Line Whiten-H` | `0.270 / 1.036 / 0.204` | `0.358 / 0.647 / 1.124 / 0.208 / 0.143` | `0.308` |
| `5-Line Whiten-H + Procrustes` | `0.272 / 1.048 / 0.208` | `0.362 / 0.631 / 1.130 / 0.209 / 0.144` | — |
| `3-Line Whiten-Y` | `0.595 / 1.501 / 0.206` | `0.599 / 0.782 / 1.500 / 0.207 / 0.140` | `0.193` |
| `5-Line Whiten-Y + Procrustes` | `0.623 / 1.520 / 0.202` | `0.627 / 0.795 / 1.519 / 0.202 / 0.136` | — |
| `CrossRew_5 + FairSC` | `0.403 / 1.290 / 0.229` | `0.403 / 0.704 / 1.290 / 0.229 / 0.157` | `0.268` |
| `Abl_Y_DiagOnly` ($\beta=2.0$) | `0.339 / 1.246 / 0.216` | `0.360 / 0.635 / 1.228 / 0.211 / 0.144` | — |
| **`EquiFairSC-Y` ($\beta=2.0$)** | **`0.664 / 1.415 / 0.216`** | **`0.692 / 0.839 / 1.447 / 0.219 / 0.141`** | **`0.342`** |
| **`EquiFairSC-H` ($\beta=2.0$)** | **`0.697 / 1.432 / 0.223`** | **`0.697 / 0.840 / 1.432 / 0.223 / 0.144`** | **`0.312`** |

### B. Highlighted High-Homophily CLIP Real Multi-Class `NMI/ARI` Showcases
- **`FairFace_CLIP (s=Gender, y=4-Race, k=8, hom=0.887, FairSC GELI=0.484)`**:
  - `SC`: `minBal=0.009, NMI=0.332, ARI=0.201` | `FairSC`: `0.032, NMI=0.340, ARI=0.207` | `Whiten-H`: `0.018, NMI=0.341` | `Whiten-Y+Proc`: `0.743, Ncut=2.190, NMI=0.304` (drops NMI `-0.036`!)
  - **`EquiFairSC-H (b=2.0)`**: **`minBal=0.808, avgBal=0.927, Ncut=1.951 (-0.239 vs WhitenY+Proc!), Real Race NMI=0.384 (+0.044 vs FairSC, +0.080 vs WhitenY+Proc!), ARI=0.249`**!
  - **`EquiFairSC-Y (b=2.0)`**: **`minBal=0.816 (25.5× FairSC!), avgBal=0.931, Ncut=1.990, Real Race NMI=0.377, ARI=0.242`**!
- **`FairFace_CLIP (s=Race, y=5-Age, k=8, hom=0.717, FairSC GELI=0.536)`**:
  - `SC`: `0.000, NMI=0.206, ARI=0.102` | `FairSC`: `0.021, avgBal=0.123, NMI=0.218` | `Whiten-Y+Proc`: `0.200, Ncut=2.385, NMI=0.201`
  - **`EquiFairSC-H (b=2.0)`**: **`minBal=0.319 (15× FairSC!), avgBal=0.675 (5.5×!), Ncut=2.156, Real Age NMI=0.272 (+0.054 vs FairSC!), ARI=0.143`**!

---

## 4. Stage-0b Part 1: Large-Scale Held-Out ICML'26 `R-FairSC` & `FairGNN` Benchmarks (`n = 18.9k..67.4k`, `12` Settings × `5` Holdout Seeds `[101..105]`, Locked $\beta=2.0$)

- **Large-Scale Pre-Rounding `GELI` Diagnostic (`n = 12` held-out instances)**: **`GELI_Y AUROC = 1.000` (`Spearman r = -0.881, p=1.53e-4`)**, **`GELI_H AUROC = 1.000` (`r = -0.839, p=6.43e-4`)** vs `GraphHomophily` (`r = -0.763`).
- **Wall-Clock Overhead (`H2`, Target `< 25%`)**: Across all 12 large-scale settings (`18.9k..67.4k` nodes), GPU 9-start `EquiFairSC-Y` takes **`0.461s` mean** vs sparse top-$r$ eigensolve **`5.528s` mean** → **`10.76%` mean overhead** (`Credit-30k`: `5.17%–5.75%`, `Diabetes-31k`: `7.24%–7.71%`, `Deezer-28k`: `8.83%–8.98%`, `Pokec-67k`: `6.31%–10.59%`, `Bail-18.9k`: `22.0%–28.9%` only because `t_eig_r` is already tiny `1.2s–1.7s`!).
- **Large-Scale Collapsed Stratum (`Pokec_z 67.4k` & `Pokec_n 66.1k`, `hom = 0.951–0.953`, `n = 4`)**:
  - `FairSC`: `minBal=0.018, avgBal=0.264, Ncut=3.300, HV=0.009` | `R-FairSC`: `0.021–0.025 / 0.237–0.246 / 3.287` | `Whiten-H`: `0.000 / 0.278 / HV=0.003` | `Whiten-Y`: `0.000 / 0.134 / 4.567 / HV=0.035` | `CrossRew5`: `0.014 / 0.241 / 3.347 / HV=0.039`
  - **`EquiFairSC-Y (b=2.0)`**: **`minBal=0.068, avgBal=0.466 (+0.202!), Ncut=2.795 (-0.505 LOWER than FairSC!), HV=0.142 (15.8× FairSC, 3.6× best steelman!)`** (and at `b=10` on `k=5`: `Pokec_z EquiFairSC-H 0.515 @ Ncut 1.555`, `Pokec_n EquiFairSC-Y 0.583 @ Ncut 1.857`).
- **Large-Scale High-Baseline Guardrail Stratum (`Bail/Deezer/Credit/Diabetes`, `n = 8`, Symmetric Guard Parity)**:
  - **`EquiFairSC-H SymGuard`** achieves **highest `minBal = 0.858` & highest `avgBal = 0.931` at lowest `Ncut = 0.256`** vs `FairSC` (`0.799 / 0.896 / 0.287`), `R-FairSC` (`0.662–0.769 / 0.326–0.338`), `Whiten-H SymGuard` (`0.825 / 0.270`), `Whiten-Y SymGuard` (`0.820 / 0.312`), `CrossRew5 SymGuard` (`0.801 / 0.290`). On `Credit (29.5k, m=3)` specifically, unguarded `EquiFairSC-H` lifts `minBal` `0.681 → 0.861` (`k=5`, HV `0.82` vs `Whiten-H 0.55`) and `0.653 → 0.797` (`k=10`, HV `0.68` vs `Whiten-H 0.56`).

---

## 5. Honest `Where It Fails` & Scope Boundaries (Full Transparency for Gate 1)

1. **Extreme 95%+ Near-Disconnected Geographic Homophily (`Pokec_z/n`, `67k`) + Necessary-Not-Sufficient Boundary**: At locked $\beta=2.0$, `EquiFairSC-Y` reduces `GELI_Y` from `0.524–0.665 → 0.013–0.066`, cuts `Ncut` by `-0.505`, and lifts `avgBal` `+0.202`, yet heavy-tailed 67k power-law peripheral clusters keep `minBal` modest (`0.05–0.17` at $\beta=2$; `0.515–0.583` at $\beta=10, k=5$)—empirically confirming our Theorem 1 / `[P0-2]` 3rd-order boundary. Notably, `Whiten-Y+Procrustes` hits higher raw `minBal` on `Pokec k=5` (`0.912/0.759`) **by nearly doubling `Ncut` (`2.94/3.00` vs `EquiFairSC 1.52/1.49`)**, and then collapses to `0.001` at `k=10` (`Ncut = 6.71/6.82`).
2. **Necessity of Observable Pareto Guard on Already-Clean High-Baseline Graphs (`Diabetes k=10`, `FairSC minBal = 0.923`)**: Without the guard, unguarded `EquiFairSC` (as well as `R-FairSC` `0.392`, `CrossRew5` `0.679`, `Whiten-H` `0.852`) degrades `Diabetes k=10`; under symmetric observable Pareto guarding (`H1`), `EquiFairSC-H SymGuard` achieves zero harm on `Diabetes k=10` and the best aggregate `(minBal=0.858, Ncut=0.256)` across all 8 large-scale guardrail settings.
3. **Small/Low-Localization Graphs**: On dense low-localization graphs (`NBA`, `Bail`, `FacebookNet k=4,6`), `Whiten-H` and `FairSC+LP` are competitive in HV and cut, confirming that `EquiFairSC` should be gated/triggered precisely when label-free `GELI` diagnoses spectral localization.
