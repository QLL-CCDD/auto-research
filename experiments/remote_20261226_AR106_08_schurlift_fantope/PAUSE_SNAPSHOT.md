# AR106-08 (`SchurLift-Fantope`) Pause & Archival Snapshot

- **Timestamp (UTC)**: `2026-12-26T07:41Z`
- **Branch / Draft PR**: `remote-exp/AR106-08` (Draft PR `#145`, untouched; `main` and `MASTER_IDEA_LEDGER.md` untouched)
- **Status**: Stage-0a **Part 0 COMPLETE (frozen)** + Stage-0a **Part 1 A100 FP64 GPU Pass 100% COMPLETE (`0.9235 GPUh < 1.00 GPUh`)** + **0-GPUh Unthrottled 32-Core Xeon CPU Backfill** completed for all of Block A (`p=1k..16k` + `StdCorr p=2k..8k`), all of Block B (`p=10k..100k`), and Block C `RCV1_Raw`; paused cleanly per emergency pause directive before finishing the remaining Block C CPU-only rows.

---

## 1. Zero-Residual & Artifact Hygiene Verification
- **GPU & CPU processes**: Zero processes of `AR106-08` running or queued on `a100-4cards` (`ZERO_AR106_PROCS_CONFIRMED`, `ZERO_QUEUE_ENTRIES_CONFIRMED`) and `autodl-ql-2` (`QL2_ZERO_PROCS_OK`).
- **Trained weights / Hugging Face inventory**: **None** (`AR106-08` is a deterministic FP64 convex Fantope SDP solver with zero neural weights or `.pt`/`.ckpt` files).
- **Remote disk cleanup**: Deleted `588 MB` of replaceable public sklearn/OpenML/10x dataset caches (`data/`) and backup JSON on `a100-4cards:/home/ma-user/work/qll/ar-exp/AR106-08`, retaining only lightweight logs (`60 KB`), results (`108 KB`), source (`364 KB`), and `pydeps` (`3.0 MB`).
- **Frozen Part 0 integrity**: `results/part0_schurlift_checks.json` (`98 KB`) is zero-byte untouched from SHA `2aab25969b16ae94dc247d83c4101cdab2d22063`.

---

## 2. Archived Code & Raw JSON Inventory (All `< 110 KB`)
- `schurlift_core.py` (`103 KB`): Theorem 1 batched SSN `SchurLift` + Pre-Lanczos KKT pricing, Theorem 2 $O(s^2 R)$ Daleckii-Krein Clarke-Jacobian `Proximal-SSNAL` / Hybrid `SSNAL -> rHPDHG` engine, Theorem 3 tiled Cauchy-Schwarz CSR / streaming SpMV + Tier-1 deterministic Gershgorin+Schur & Tier-2 multi-start FP64 Block-Lanczos (`which='LA'`), Sparse CCA dilation solver, timeout shape-safety fix.
- `run_part0_schurlift_checks.py` (`54 KB`) + `results/part0_schurlift_checks.json` (`98 KB`, frozen): Check 1–4 exactness, FD checks, `Veto-1a/1j/AltProj3/1k`, `Proximal-SSNAL` vs `ADMM`/`rHPDHG` (`s=120..1500`), initial real-data probe.
- `run_part1_schurlift_main.py` (`48 KB`, imports `tier1_harness`) + `results/part1_schurlift_main.json` (`104 KB`): Full A100-SXM4-80GB native FP64 (`torch.float64`, `allow_tf32=False`) Blocks A–D + unthrottled 32-core Xeon CPU backfill.

---

## 3. Verified Part 1 Key Results (`NVIDIA A100-SXM4-80GB`, Strict FP64, `0.9235 GPUh`)

### Block A — Iron Law #1 Dense A100 FP64 Roofline (3-Column Transparent Wall-Clock, seed `101`)
All 12 standard rows (`p=1k..16k`, 3 seeds) and all 3 `StdCorr OffDiag` (`0%` static screening) rows achieved **Tier-1 deterministic Gershgorin+Schur certification (`rel_gap = 7.2e-12..6.9e-9`)**:

| Setting | Pure A100 GPU | Hybrid (`CPU s<=96`) | Unthrottled 32-Core Xeon CPU | Dense A100 `rHPDHG` (gap, conv) | Pure A100 vs Dense / CPU32 | Peak HBM (Ours vs Dense) |
|---|---:|---:|---:|---:|---:|---:|
| Std `p=1,000` | `1.84s` | `0.50s` | `3.22s` | `17.77s` (`3.3e-7`, T) | `9.6×` / `1.75×` | `53 MB` vs `160 MB` |
| Std `p=4,000` | `2.24s` | `0.79s` | `6.35s` | `48.48s` (`7.7e-4`, F) | **`>21.6×`** / `2.84×` | `695 MB` vs `2.47 GB` |
| Std `p=8,000` | `2.29s` | `0.90s` | `7.90s` | `50.53s` (`1.5e-3`, F) | **`>22.1×`** / `3.45×` | `1.46 GB` vs `9.82 GB` |
| Std `p=12,000` | `2.79s` | `1.11s` | `11.69s` | `65.25s` (`2.4e-3`, F) | **`>23.4×`** / `4.18×` | `3.37 GB` vs `22.90 GB` |
| Std `p=16,000` | **`1.80s`** | **`0.79s`** | `15.00s` | `137.23s` (`1.9e-3`, F) | **`>76.1×`** / **`8.32×`** | **`5.25 GB`** vs **`40.38 GB`** |
| `StdCorr OffDiag p=2k` (`0%` scr) | `5.10s` | `3.90s` | `>76.80s` | `25.41s` (`3.8e-7`, T) | `5.0×` / **`>15.0×`** | `gap=1.6e-11` |
| `StdCorr OffDiag p=4k` (`0%` scr) | `1.26s` | `0.66s` | `37.29s` | `43.66s` (`1.1e-4`, F) | **`>34.5×`** / **`29.5×`** | `gap=9.9e-11` |
| `StdCorr OffDiag p=8k` (`0%` scr) | **`1.01s`** | **`0.51s`** | `>90.09s` | `48.68s` (`2.1e-4`, F) | **`>48.3×`** / **`>89.4×`** | `gap=1.4e-10` |

### Block B — Ultra-High-Dim Scaling (`p=10k..100k`, 5/5 Tier-1 Deterministic Certified)
- **`Synth_p100k_N1000_k4` (`p=100,000`, dense `74.5 GB` OOM)**: `Pure A100 = 6.67s` vs `CPU32 > 60.54s` (**`>9.07×`**), `|S*|=40 (fin=41)`, **`gap = 5.7e-10`**, peak HBM **`3.20 GB`**.
- `Synth_p20k`: `5.63s` vs `CPU32 > 69.20s` (`>12.3×`, `gap=6.9e-9`, `1.28 GB`); `Synth_p50k`: `16.29s` vs `>60.74s` (`>3.7×`, `gap=1.9e-7`, `2.02 GB`).
- `StdCorr_OffDiag p=10k` (`0%` static screening): **`1.99s`** vs `CPU32 > 66.90s` (**`>33.7×`**), `gap=4.5e-10`, `1.03 GB`.
- `LargeS_s400` (`|S*|=210`): `29.83s` vs `CPU32 > 224.61s` (`>7.53×`), `gap=2.4e-8`, `1.08 GB`.

### Block C — Real High-Dim Public Benchmarks (6 Datasets, `p = 10k..130.1k`)
- **`RCV1_Corr_OffDiag` (`p=13,845`, `0%` static screening, `0%` tile skip)**: **4/4 converged to Tier-1 deterministic certification (`gap = 2.5e-10..5.6e-9`, `1.64–1.74 GB`)** and dramatically outperformed matched-cardinality `TPower`:
  - `lam=0.75` (`|S*|=374`): `Pure A100 = 2.17s`, **`83.7%` vs `TPower 23.5%`**;
  - `lam=0.65` (`|S*|=460`): `33.00s`, **`86.4%` vs `39.8%`**;
  - `lam=0.55` (`|S*|=505`): `34.07s`, **`90.7%` vs `43.2%`**;
  - `lam=0.45` (`|S*|=526`): `23.77s`, **`92.7%` vs `35.8%`**.
- **`RCV1_Raw` (`p=47,236`)**: `lam=1.8` certified to `gap=4.3e-9` in `6.97s` (`75.4%` vs `TPower 68.7%`, `3.06 GB`); `lam=5.0/3.0` beat `CPU32` **`>3.0×`** (`39.2s/37.9s` vs `>117.5s/>114.0s`).
- **`PBMC3k_Raw` (`p=13,714`)**: `lam=9.5/5.5/2.9` certified to `7.5e-7 / 9.0e-8 / 3.4e-9` (`Hyb = 7.44s–20.88s`, `1.44–1.73 GB`); `lam=1.6` hit 35s inner wall cap.
- **`PBMC3k_Corr_OffDiag` (`0%` static screening)**: `lam=0.55` certified to `gap=6.7e-9` (`Hyb = 22.14s`, **`11.9%` vs `TPower 6.6%`**); `lam=0.45/0.38` hit 35s cap (honest boundary).
- **`Arcene_Calibrated` (`N=100, p=10k`)**: `lam=8.0` reached `gap=6.8e-5` (`|S*|=163`, `16.3%` vs `TPower 13.5%`); `lam<=5.0` hit 35s inner cap (large-support boundary).
- **`20Newsgroups_Raw` (`p=130,107`, `135 GB` dense OOM)**: `lam=25.0` reached `gap=9.2e-5` (`|S*|=77`, `92.3%` PCA var, `ext=0.09s`, `skip=99.8%`, `6.92 GB HBM`); `lam=12.0/6.0` hit 35s inner cap (`95.1%–96.7%` var).

### Block D — Sparse CCA (`Veto-1i`, `p=4,000`, `0%` Static Screening)
- `SchurLift = 3.62s` (`|S_fin|=64`, **`gap = 2.6e-9`**, **`175 MB`**) vs `Dense A100 rHPDHG = 26.58s` (stalled at `gap = 1.3e-2`, `2,258 MB`) → **`>7.3×` speedup, `12.9×` HBM reduction**.

---

## 4. Resume Instructions (When Unpaused)
1. Optional (~5 min, `0.000 GPUh`): complete the remaining Block C rows (`RCV1_Corr_OffDiag`, `PBMC3k`, `Arcene`, `20Newsgroups`) of `--cpu-only` backfill on `a100-4cards`.
2. Next scientific step (pending leader review): relax `gpu_wall_limit_s` from `35s` to `90s` on `20Newsgroups lam=12/6` & `PBMC3k_Corr lam=0.45`, optimize inner `Hybrid` convergence at `s=100..250`, and proceed to Stage-0b / Gate 1 cold audit.
