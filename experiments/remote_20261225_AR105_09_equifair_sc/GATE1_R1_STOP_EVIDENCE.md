# `AR105-09` (`EquiFairSC`) Gate 1 Round 1 Step-1 (A1 + A2) Hard-Stop Evidence Summary

- **Verdict Triggered**: **Step 1 Fail-Fast Hard Stop Gate FIRED** → **Honest STOP Proposal** submitted to Idea Manager (Step 2 A3/A4 aborted immediately; zero additional GPUh spent).
- **Source & Raw JSON Provenance (Immutable Historical Stage-0a/0b JSONs Untouched)**:
  - Script: `src/stage0b_gate1_rework.py` (`--phase a1a2`, strict `torch.float32`, `allow_tf32=False`, FP64 outer eigensolve)
  - Raw JSON: `results/stage0b_gate1_r1_a1a2.json` (`2.2 MiB`, containing all 24 Stage-0a settings × 5 probe seeds `[0..4]`, all 8 held-out FairFace DINOv2/CLIP Vision kNN settings × 5 holdout seeds `[101..105]`, analytic `EquiFairSC-H` gradient verification, and `Credit-29k` / `Pokec_z-67k` scale checks).

---

## 1. Root-Cause Fixes Verified (A1 & A2)

1. **`[A1]` Scale-Invariant `Whiten-H` / `Whiten-H+Procrustes`**:
   - Replaced absolute `eps=1e-4` (which swamped $O(1/(n\bar d))$ covariance in `H`-space) with unit-column normalization + relative ridge `eps_eff = eps * trace(cov) / max(k-1, 1)`.
   - Verified `GELI_H(e4/e6)`: Stage-0a (`n=24`) `<= 0.0154 / <= 0.00019`; FairFace (`n=8`) `<= 0.00071 / <= 0.00001`; `Credit-29k` `0.1361 -> 0.000034 / 0.000000`; `Pokec_z-67k` `0.5210 -> 0.2839 / 0.1346` (residual due to genuinely near-rank-deficient single-group ghost mode).
2. **`[A2]` Official `VFC` (`imtiazziko/Variational-Fair-Clustering`, AAAI 2021) + Symmetric 6-Point 2D Pareto HV**:
   - Removed the cancelling `L_lip = 2 * bound_lambda`; implemented both `VFC-KMeans` (fixed `L=2.0`, `bound_lambda = c * n/k`, `c in {0.05, 0.25, 1.0, 4.0, 16.0}`) and direct-graph `VFC-NCut` (`KernelBound_k`, fixed `L_eff = 20*k/n`, `bound_lambda in {0.1, 0.5, 2.0, 10.0, 40.0}`).
   - Every method family evaluated with **exact 6 points** (`FairSC` anchor + 5 sweep parameters) under identical `(minBal, Ncut)` 2D Pareto Hypervolume (`HV6`).
3. **Analytic `EquiFairSC-H` Gradient Check**: Verified exact match against autograd (`max_abs = 1.192e-7`, `rel_err = 1.619e-7`).

---

## 2. Step-1 Hard-Stop Empirical Results (`results/stage0b_gate1_r1_a1a2.json`)

### A. Symmetric 6-Point 2D Pareto Hypervolume (`HV6` ↑)
| Method Family (Exact 6 pts = `FairSC` + 5 params) | Stage-0a Collapsed (`n=17`) | Stage-0a All (`n=24`) | FairFace Vision (`n=8`) |
|---|---:|---:|---:|
| `FairSC` (single anchor) | `0.0812` | `0.1693` | `0.1323` |
| `CrossRew_6pt` | `0.2195` | `0.2887` | `0.3241` |
| `WhitenY_SI_6pt` / `WhitenY_SI_Proc_6pt` | `0.2606 / 0.2555` | `0.3195 / 0.3166` | `0.3365 / 0.3383` |
| `WhitenH_SI_6pt` (fixed A1) | `0.2868` | `0.3379` | `0.3404` |
| `WhitenH_SI_Proc_6pt` (fixed A1) | `0.2666` | `0.3229` | `0.3483` |
| **`VFC_KMeans_6pt` (fixed A2, AAAI'21)** | **`0.4070`** | **`0.4406`** | `0.3370` |
| **`VFC_NCut_6pt` (fixed A2, AAAI'21)** | `0.3851` | **`0.4616`** | **`0.6298`** |
| `EquiFairSC_Y_6pt` | `0.3946` | `0.4162` | `0.3982` |
| `EquiFairSC_H_6pt` | `0.3895` | `0.3985` | `0.3605` |

### B. Paired Wilcoxon Tests (`EquiFairSC_H_6pt` vs Key Fixed Baselines)
- **Stage-0a Collapsed (`n=17`)**:
  - vs `WhitenH_SI_6pt`: `diff = +0.1027` (`12W/0T/5L, p = 1.74e-2`) — still ahead of `WhitenH_SI`, though single-arm `minBal` gap narrowed (`0.436` vs `0.400 / SymGuard 0.414`).
  - vs **`VFC_KMeans_6pt`**: **`diff = -0.0174` (`9W/0T/8L, p = 0.712`)** — `VFC_KMeans` outperforms both `EquiFairSC-H` and `EquiFairSC-Y`.
  - vs **`VFC_NCut_6pt`**: **`diff = +0.0044` (`10W/0T/7L, p = 0.782`)** — dead tie.
- **Stage-0a All (`n=24`)**:
  - vs `VFC_KMeans_6pt`: **`diff = -0.0420` (`9W/0T/15L, p = 0.069`)**.
  - vs `VFC_NCut_6pt`: **`diff = -0.0631` (`10W/0T/14L, p = 0.128`)**.
  - vs `WhitenH_SI_6pt`: `diff = +0.0607` (`13W/0T/11L, p = 0.128`, non-significant).
- **FairFace Frozen Vision kNN (`n=8`, Held-Out Seeds `[101..105]`)**:
  - vs **`VFC_NCut_6pt`**: **`diff = -0.2693` (`0W/0T/8L, p = 7.81e-3`)** — `VFC_NCut` wins **8 out of 8** settings! Single default arm `VFC_NCut_l2p0` achieves `minBal=0.764, avgBal=0.885, Ncut=1.290, NMI=0.217` (and `VFC_NCut_l10p0`: `minBal=0.922, Ncut=1.367`), strictly dominating both `EquiFairSC_H_b2p0` (`minBal=0.697, Ncut=1.432, NMI=0.223`) and `EquiFairSC_Y_b2p0` (`minBal=0.663, Ncut=1.415, NMI=0.216`) in `(minBal, Ncut)` simultaneously!
  - vs `WhitenH_SI_Proc_6pt`: `diff = +0.0121` (`6W/0T/2L, p = 0.3125`, non-significant; single-arm `WhitenH_SI_Proc` jumped from `0.272 -> 0.627 minBal`).

---

## 3. Why STOP Is the Right Scientific Call (And Reusable Takeaways)
- **What broke the paper's core Pareto claim**: Once the AAAI'21 `VFC` baseline (`VFC-NCut` and `VFC-KMeans`) is implemented without the cancelling `L_lip` bug and evaluated with symmetric 6-point HV alongside scale-invariant `Whiten-H`, `EquiFairSC`'s Riemannian Grassmannian subspace rotation fails to beat already-published `VFC` on both Stage-0a (`n=17` & `n=24`) and held-out FairFace Vision kNN (`0W/0T/8L` vs `VFC-NCut`), while its margin over 3-line scale-invariant `Whiten-H+Procrustes` becomes statistically non-significant on FairFace (`p=0.3125`) and Stage-0a All (`p=0.128`).
- **What remains valid for future ledger memory**: The 2nd-order conservation law (`Theorem 1`) and pre-rounding label-free `GELI` spectral-collapse diagnostic (`AUROC = 0.947 / 1.000`) genuinely explain why `FairSC / s-FairSC / R-FairSC` collapse under k-means rounding, and the scale-invariance trap of absolute ridge `eps` in $H$-space whitening (`O(1/(n d_bar))`) is a concrete engineering pitfall worth preserving in tombstone lessons.
