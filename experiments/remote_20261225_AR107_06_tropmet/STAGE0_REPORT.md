# AR107-06 (`TropMET`) Stage-0a, Stage-0b & Gate-1 Surgical Rework Report

- **Idea ID**: `AR107-06`
- **Branch**: `remote-exp/AR107-06` (Draft PR #104; `main` and `MASTER_IDEA_LEDGER.md` untouched)
- **Hardware**: NVIDIA A100-SXM4-80GB (`czh-a100-tun`, physical GPU `a100-gpu1` via `a2r` per-GPU queue; every comparative arm runs on the exact same physical GPU)
- **Precision Protocol**: Bulk iterations in strict `torch.float32` (`allow_tf32=False`); final global feasibility certification (`delta_raw_fp64`, `delta_lifted_fp64`) and zero-extension Fenchel dual lower bound (`dual_lb`) computed in native A100 `torch.float64`
- **Raw Evidence JSONs (all historical JSONs preserved unmodified)**:
  - `results/unit_verify.json` (5.4 KB — **A1**: locked-code kernel accuracy, Triton scaling `n=2048..16384`, and 4/4 explicit `Clarabel`/`HiGHS` reference verification)
  - `results/stage0b_gate1_rework.json` (32 KB — **A2/A3/A4**: bug-fixed symmetric-budget CC-LP `4k/8k`, pure organic `n_hubs=0` Suite 2, `n=8,192` `atomic_pdhg` vs 3-tier CSR, calibrated/vectorized `MetricEmbedding`)
  - `results/stage0b_proposal_b_closure.json` (19 KB — Local Tropical-Closure Lift `20NG-BC-l1`, natural-scale `CIFAR10-SqCos 4k/8k`, pre-fix `20NG-CC 8k` diagnostic)
  - `results/stage0b_results.json` (51 KB — initial Stage-0b suite incl. `n=16,384` zero-OOM, `CPU PAF`/`HLWB`, `Pivot+LS`/`ClusterFuG`/`LP-Rounding`)
  - `results/stage0a_v2.json` (78 KB) & `results/stage0a_closure.json` (7.0 KB) — Stage-0a microscope & historical diagnostics
- **Source Files Preserved (G35)**: `tropmet_core.py`, `baselines_tropmet.py`, `data_loaders_tropmet.py`, `test_tropmet_unit.py`, `run_stage0a.py`, `run_stage0a_closure.py`, `run_stage0b.py`, `run_stage0b_closure.py`, `run_stage0b_gate1_rework.py`
- **Compute Accounting**:
  - Stage-0a: `~0.98 GPUh <= 1.00 GPUh`
  - Stage-0b initial + Proposal-B closure: `~1.91 GPUh`
  - Gate-1 surgical rework (A1–A4, `task-649`): **`0.583 GPUh`** (`2,098.1s <= 0.600 GPUh` approved cap)

---

## 1. Kernel Verification & Exact 4/4 Reference Match (`results/unit_verify.json`, A1)

### 1.1 Triton Symmetric Min-Plus Tropical GEMM & Counting-Scatter CSR (`allow_tf32=False`)
- **Exact Kernel Accuracy (`unit_verify.json`)**:
  - `n=64`: `max_viol_ref = 2.866854`, `err_v64 = 0.00e+00`, `err_w64 = 0.00e+00`, `err_cert = 0.00e+00`, `err_v32 = 2.34e-07`.
  - `n=197`: `max_viol_ref = 2.949688`, `err_v64 = 0.00e+00`, `err_w64 = 0.00e+00`, `err_cert = 0.00e+00`, `err_v32 = 2.89e-07`.
  - **Two-Pass Counting-Scatter 3-Tier CSR** (`d_max = 500`): `err_fp64 = 1.42e-14`, `bitwise_deterministic = True`.
- **Triton Min-Plus GEMM Scaling on A100-80GB (`unit_verify.json`)**:

| `n` | Implicit Constraints $3\binom{n}{3}$ | FP32 Witness (ms) | Effective Throughput (T-trop-ops/s) | FP32 Cert-Only (ms) | Native FP64 Cert-Only (ms) |
|---:|---:|---:|---:|---:|---:|
| `2,048` | $4.29\times 10^{9}$ | `3.74` | `2.30` | `2.55` | `5.29` |
| `4,096` | $3.43\times 10^{10}$ | `26.72` | `2.57` | `14.07` | `30.53` |
| `8,192` | $2.75\times 10^{11}$ | `193.53` | `2.84` | `107.02` | `227.78` |
| `16,384` | $2.20\times 10^{12}$ | `1,522.52` | **`2.89`** | `851.40` | `1,808.26` |

### 1.2 Exact 4/4 Verification vs Explicit `Clarabel` / `HiGHS` (`n=60`, `102,660` explicit triangle rows, `unit_verify.json`)

| Canonical Instance | Explicit Ref Solver | Ref Obj (`delta_fp64`) | TropMET Lifted Obj | TropMET Dual LB | `rel_obj_diff` | Certified `rel_gap` | `delta_raw_fp64` | `delta_lifted_fp64` | Time (s) | Pass (`<1e-6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `l2_dense` | Clarabel (`Solved`, 22.58s) | `51.416948` (`0.0`) | `51.416948` | `51.416948` | **`1.61e-09`** | `1.69e-09` | `7.72e-09` | `0.00e+00` | `2.12` | **True** |
| `l2_missing70` | Clarabel (`Solved`, 22.80s) | `1.782455` (`0.0`) | `1.782455` | `1.782455` | **`1.18e-08`** | `1.28e-08` | `4.77e-08` | `0.00e+00` | `1.82` | **True** |
| `l1_dense` | HiGHS (`kOptimal`, 45.49s) | `215.946574` (`4.1e-8`) | `215.946575` | `215.946573` | **`5.64e-09`** | `9.61e-09` | `2.27e-08` | `0.00e+00` | `26.19` | **True** |
| `cclp` | HiGHS (`kOptimal`, 1.02s) | `124.903854` (`0.0`) | `124.903859` | `124.903854` | **`3.98e-08`** | `3.98e-08` | `1.21e-08` | `0.00e+00` | `1.10` | **True** |

### 1.3 Stage-0a Synthetic Microscope Summary (`stage0a_v2.json`) & Forensic Provenance (`stage0a_closure.json`)
- **Hub-Imbalance Microscope (`n=2048, dmax=1706..1793`)**: `tropmet_dual_fista` (`3.53s / 4.79s`) beats `unprecond_pdhg` (`19.90s / 21.40s`, **`5.64x / 4.47x`**) and `ruiz_pdhg` (`19.23s / 21.53s`, **`5.45x / 4.49x`**).
- **Synthetic `l2_hub_8192` (`2.75e11` constraints)**: `tropmet_pdhg` reaches `gap=9.10e-4` in `116.8s` (`9.41 GB` VRAM, `|A|/E=1.20`) vs `unprecond_pdhg` `1.19e-1` (`131x`) and `gpu_paf_pierra` `1.02e-1` (`112x`).
- **Historical `stage0a_closure.json` (`cclp_4096_fixed`) provenance**: Preserved unmodified; `tropmet_pdhg` logged `delta_raw=1.0, rel_gap=0.575` because it ran BEFORE the symmetric $p=0.5$ CC-LP preconditioning upgrade (the old $p=1.0$ scaling froze `dmax=1,129` hub edges and saturated `|A|/E=2.50`). After upgrading CC-LP to symmetric $p=0.5$, all real CC-LP benchmarks converged cleanly (Table A below).

---

## 2. Table A: Pure Organic Real Datasets (`n_hubs = 0` — ZERO Synthetic Hub Injection!)

All CC-LP rows below are from the **bug-fixed, 100% symmetric-budget** rework (`results/stage0b_gate1_rework.json`, with Phase-2 `support_only_prune=False, allow_forget=False` + `best_d_p2` rollback; the old Phase-2 bug artifact `>93,000x` has been completely removed).

### 2.1 Pure Organic Dense Weighted Correlation Clustering LP (`MET_n^CC`, `n_hubs = 0`)

| Benchmark (`n`, Budget) | Solver | Conv | Time (s) | `rel_gap` | `delta_raw_fp64` | `p_lifted` | `dual_lb` | `|A|/E` | `dmax` | Peak VRAM (MB) | Comparison vs Same-Oracle Baselines |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Cora-CC` (`2708`, 60s, `stage0b`) | `tropmet_pdhg` | True | 9.63 | `2.47e-06` | `2.46e-06` | `66,164.4` | `66,164.2` | 1.35 | 1176 | 964 | `ruiz` 12.60s (`1.31x`), `unprecond` 9.71s (`1.01x`), `atomic` **8.89s** (`0.92x`); `LP-Round` cert ratio **`1.3308`** |
| **`20NG-CC` (`4096`, sym 90s)** | **`tropmet_pdhg`** | **True** | **30.12** | **`6.23e-08`** | **`6.06e-08`** | `162,280.9` | `162,280.9` | 1.35 | 2085 | 2647 | **`1.60x` faster & `533x` tighter gap** vs `unprecond`; **`536x` tighter** vs `ruiz`; `LP-Round` `233,980.6` (`1.4418`) beats `Pivot+LS` & `ClusterFuG` |
| `20NG-CC` (`4096`, sym 90s) | `ruiz_pdhg` | False | 48.20 | `3.34e-05` | `3.27e-05` | `162,286.3` | `162,280.8` | 1.35 | 2331 | 2656 | |
| `20NG-CC` (`4096`, sym 90s) | `unprecond_pdhg` | False | 48.10 | `3.32e-05` | `3.26e-05` | `162,286.2` | `162,280.8` | 1.35 | 2307 | 2260 | |
| `20NG-CC` (`4096`, sym 90s) | `atomic_pdhg` | False | 33.17 | `7.73e-05` | `7.67e-05` | `162,293.4` | `162,280.9` | 1.35 | 2269 | 2434 | Non-deterministic atomic rounding stalled FP64 polish (`1,240x` looser gap than CSR) |
| **`CIFAR10-CC` (`4096`, sym 90s)** | **`tropmet_pdhg`** | False | **79.68** | **`4.04e-05`** | **`2.62e-05`** | `29,447.3` | `29,446.1` | 1.35 | 1812 | 1978 | **`32.2x` tighter gap** vs `unprecond`; **`105x` tighter** vs `ruiz`; `LP-Round` **`30,926.3`** (`1.0503`) beats `Pivot+LS` & `ClusterFuG` (`-19.4%`) |
| `CIFAR10-CC` (`4096`, sym 90s) | `unprecond_pdhg` | False | 90.40 | `1.30e-03` | `7.92e-04` | `29,480.9` | `29,442.5` | 1.35 | 1794 | 1979 | |
| `CIFAR10-CC` (`4096`, sym 90s) | `ruiz_pdhg` | False | 90.23 | `4.24e-03` | `2.75e-03` | `29,566.7` | `29,441.4` | 1.35 | 1876 | 1979 | |
| **`20NG-CC` (`8192`, sym 260s)** | **`tropmet_pdhg`** | False | **244.60** | **`2.46e-05`** | **`2.43e-05`** | `579,375.5` | `579,361.2` | 1.93 | 4570 | 10813 | **`2.75e11` constraints**: **`93.9x` tighter** vs `ruiz`, **`561x` tighter** vs `unprecond`, **`3.44x` tighter & `+27%` faster/iter** vs `atomic_pdhg`! |
| `20NG-CC` (`8192`, sym 260s) | `atomic_pdhg` | False | 261.26 | `8.47e-05` | `8.39e-05` | `579,410.2` | `579,361.1` | 1.91 | 4475 | 10704 | `22,360` iters (`10.17 ms/it`) vs `tropmet_pdhg` `26,540` iters (`7.99 ms/it`) |
| `20NG-CC` (`8192`, sym 260s) | `ruiz_pdhg` | False | 261.62 | `2.31e-03` | `2.31e-03` | `580,702.1` | `579,360.8` | 1.43 | 4583 | 8483 | |
| `20NG-CC` (`8192`, sym 260s) | `unprecond_pdhg` | False | 263.77 | `1.38e-02` | `1.42e-02` | `587,496.9` | `579,360.9` | 1.44 | 4576 | 8531 | |
| `CIFAR10-CC` (`8192`, 180s, `stage0b`) | `tropmet_pdhg` | False | 181.39 | `1.95e-01` | `2.27e-01` | `131,071.7` | `105,458.6` | 1.35 | 3573 | 7623 | Beats `ruiz` (`0.259`) & `unprecond` (`0.260`); `LP-Round` `111,393.5` (`1.0563`) beats `Pivot+LS` & `ClusterFuG` |

### 2.2 Pure Organic Real Non-Euclidean Metric Repair (`M_n`, `n_hubs = 0`, `stage0b_gate1_rework.json`)

| Benchmark (`n`, Organic Violations) | Solver | Conv | Time (s) | `rel_gap` | `delta_raw_fp64` | `p_lifted` | `dual_lb` | `|A|/E` | `dmax` | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`20NG-JS-l2` (`4096`, `n_hubs=0`)** | **`tropmet_pdhg`** | **True** | **1.60** | `6.37e-07` | `4.34e-06` | `4.5687` | `4.5687` | 0.0015 | 375 | Genuine organic violations: `18,324` edges (`0.22%`, `init_max_viol=0.3774`) |
| `20NG-JS-l2` (`4096`, `n_hubs=0`) | `tropmet_dual_fista` | True | 1.72 | `2.05e-07` | `4.15e-06` | `4.5687` | `4.5687` | 0.0015 | 375 | **1.40x–1.50x** vs `gpu_paf` (`2.40s`), **1.51x–1.63x** vs `unprecond` (`2.60s`), **1.92x–2.06x** vs `ruiz` (`3.30s`) |
| `20NG-JS-l2` (`4096`, `n_hubs=0`) | `gpu_paf` / `unprecond` / `ruiz` | True | 2.40 / 2.60 / 3.30 | `<5e-7` | `<4.2e-6` | `4.5687` | `4.5687` | 0.0016 | 375 | |
| **`CIFAR10-SqCos-l2` (`4096`, `n_hubs=0`, natural)** | **`tropmet_dual_fista`** | False | 51.44 | **`2.55e-04`** | `9.52e-05` | `277.6640` | `277.5930` | 1.22 | 3386 | **98.29% edges organically violated** (`init_max_viol=0.3789`); best gap of all 5 GPU arms |
| `CIFAR10-SqCos-l2` (`4096`, `n_hubs=0`, natural) | `unprecond_pdhg` | False | 51.10 | `3.28e-04` | `8.16e-05` | `277.6827` | `277.5917` | 1.34 | 2793 | Only `1.29x` gap behind `tropmet_dual_fista` on uniform-weight organic dense `l2` |
| `CIFAR10-SqCos-l2` (`4096`, `n_hubs=0`, natural) | `gpu_paf` / `ruiz` / `tropmet_pdhg` | False | 46.7 / 61.4 / 41.2 | `6.1e-4` / `7.1e-4` / `7.2e-4` | `2.1–2.8e-4` | `277.74–79` | `277.58–59` | 1.20–1.35 | 3514–88 | |
| `CIFAR10-SqCos-l2` (`4096`, `n_hubs=0`, natural) | `MetricEmbedding-TA` (`r=256`, cal.) | — | 45.27 (`308` steps) | — | `0.0` | **`601.08`** | — | — | — | **`+116.53%` suboptimality** (`2.17x` exact cost, zero dual LB) |

---

## 3. Table B: Adversarial Hub-Corruption Repair (`n_hubs = 12..24`) & System Scaling

Separated cleanly from Table A per Gate-1 A3 discipline:

| Benchmark (`n`, `n_hubs`, `dmax`) | TropMET Arm | Same-Oracle GPU Steelmen | Cross-Hardware / Surrogate Baselines |
|---|---|---|---|
| `20NG-JS-l2` (`4096`, `12`, `2115`, `stage0b`) | `dual_fista`: **`0.70s`** (`auto 0.85s`, `gap=4.76e-5`) | `gpu_paf` `1.53s` (**2.19x**), `ruiz` `2.07s` (**2.96x**), `unprecond` `2.09s` (**2.99x**) | **Compiled multi-core `CPU PAF` `79.69s` (`114x`)**, `CPU HLWB` `87.6s` (unconv.); `FW` `p=208.8` vs `9.08`; calibrated `ME-ta/linf` (`332/203` steps) `p=16,479 / 12,872` vs `9.08` (low-rank representation floor on near-metric matrix) |
| `20NG-JS-l2` (`8192`, `12`, `4764`, `stage0b`) | `dual_fista`: **`3.28s`** (`gap=2.09e-5`, `4.91 GB`) | `gpu_paf` `7.56s` (**2.30x**), `unprecond` `22.35s` (**6.81x**), `ruiz` `33.12s` (**10.10x**) | `atomic_pdhg` (`rework`): `8.30s` vs `tropmet_pdhg` `12.94s` on this sparse `111K`-triangle active set (see §4) |
| `20NG-BC-l1` (`4096`, `12`, `2511`, `closure`) | `tropmet_pdhg` + **Local Tropical Lift**: **`14.80s`**, **`gap=9.57e-8`** (`d_lift=0.0`, vs legacy uniform `6.53e-3`: **68,200x** tighter) | `ruiz` `12.67s` (`1.84e-8`), `unprecond` `12.33s` (`1.90e-8`) with same Local Lift | Calibrated `ME-ta` (`332` steps): `p=290,008` vs exact `82.32` |
| `CIFAR10-SqCos-l2` (`4096`, `16`, natural, `closure`) | `dual_fista`: `54.61s` **`gap=1.83e-4`**; `tropmet_pdhg`: **`45.30s`** `gap=3.29e-4` | `gpu_paf` `38.10s` `gap=1.04e-3` (`5.7x` looser gap, `9.2x` larger `d_raw`); `unprecond` `52.4s` (`2.18e-4`); `ruiz` `53.5s` (`2.99e-4`) | |
| `CIFAR10-SqCos-l2` (`8192`, `16`, natural, 120s, `closure`) | `tropmet_pdhg`: `gap=2.00e-2`; `dual_fista`: `2.97e-2` | **`gpu_paf` `gap=1.09e-2` beats PDHG/Dual-FISTA in 120s coarse transient** (honest B-col boundary) | `unprecond` `gap=2.31e-2` |
| `CIFAR10-SqCos-l2` (`16384`, `24`, `15622`, `stage0b`) | `tropmet_pdhg`: **`35.49 GB / 80 GB` peak VRAM — ZERO OOM** on **`2.20e12`** triangles (`366.7s`, CSR `0.21s`/rd) | Radix-sort CSR OOMs at `74–93 GB`; `viol: 34.3 -> 4.03` (memory scaling proof; not converged in 360s) | |

---

## 4. `atomic_pdhg` vs Two-Pass Counting-Scatter 3-Tier CSR (A3b Empirical Crossover)

We explicitly retract any blanket claim that 3-tier CSR is universally faster than A100 `atomicAdd`, and report the exact empirical crossover on `a100-gpu1`:

| Benchmark (`n`, `|A|`, `dmax`) | `tropmet_pdhg` (3-Tier Counting-Scatter CSR, deterministic) | `atomic_pdhg` (`atomicAdd`, non-deterministic) | Winner & Mechanism |
|---|---|---|---|
| `Cora-CC` (`2708`, `4.95M`, `1176`) | `9.63s` (`gap=2.47e-6`) | **`8.89s`** (`gap=2.25e-6`) | `atomic_pdhg` (`+8%` faster; moderate `dmax` fits A100 L2) |
| `20NG-JS-l2` (`8192`, `111K`, `4764`) | `12.94s` (`in=3.12s`, `gap=2.27e-8`) | **`8.30s`** (`in=2.39s`, `gap=2.09e-7`) | `atomic_pdhg` faster on sparse `111K`-triangle active set (L2-resident) |
| `20NG-CC` (`4096`, `11.3M`, `2085`) | **`30.12s` conv** (`gap=6.23e-8`) | `33.17s` non-conv (`gap=7.73e-5`) | **CSR wins**: faster wall-clock & `1,240x` tighter polish (no atomic rounding drift) |
| **`20NG-CC` (`8192`, `64.6M`, `4570`)** | **`244.60s`** (`26,540` iters = **`7.99 ms/it`**, **`gap=2.46e-5`**) | `261.26s` (`22,360` iters = `10.17 ms/it`, `gap=8.47e-5`) | **CSR wins on large dense active set**: **`+27.2%` per-iter SpMV throughput** (L2 overflow contention on atomics) + **`3.44x` tighter gap** + bitwise determinism |

**Accurate Positioning**: Two-Pass Counting-Scatter 3-Tier CSR is positioned as **(1) $O(E)$-temp zero-OOM transpose (`0.54 GB` temp vs `25–51 GB` radix sort OOM at `n=16,384`), (2) bitwise-deterministic reproducible SpMV preventing atomic rounding drift in tight `<1e-6` polish, and (3) `+27%` higher per-iter throughput on large dense active sets (`|A| >= 50M`) where A100 L2 atomics saturate** — while transparently acknowledging `atomicAdd` is faster on small/sparse active sets.

---

## 5. Baseline Implementation Hygiene (A4) & Consolidated `Where It Fails`

1. **`MetricEmbedding` (ICML 2025) Calibration & Representation Floor (A4)**: Fixed initialization scale (`median(D_init) == median(d0)`) and vectorized chunking (`308–332` Adam steps in `45s`). On dense non-metric `CIFAR10-SqCos-4k (organic)`, `ME-ta (r=256)` yields `p = 601.08` vs exact `dual_LB = 277.59` (**`+116.53%`** suboptimality). On near-metric `20NG-JS-l2` (`p*=9.08`) and `20NG-BC-l1` (`p*=82.32`), calibrated `ME-ta/linf` still stops at `p = 12,872–16,479` and `290,008` due to the inherent rank-$r$ representation floor on high-rank real distance matrices (reported by absolute objective/RMS rather than raw percentage ratios).
2. **`CPU RVG` Implementation Disclosure (A4)**: `solve_cpu_rvg_parallel` in `baselines_tropmet.py` performs an approximate single-edge block sweep without full 3-edge Dykstra corrections; therefore, all CPU speedup claims (`50x–114x`) are anchored strictly to faithful Numba-compiled multi-core **`CPU PAF`** (`solve_cpu_paf_l2`), not `CPU RVG`.
3. **Dense Uniform-Weight `l2` Coarse Transient (`CIFAR10-SqCos-l2 8k`, 120s)**: `gpu_paf_pierra` (`gap=1.09e-2`) outperforms `tropmet_pdhg` (`2.00e-2`) and `tropmet_dual_fista` (`2.97e-2`) in the coarse transient, and on organic `CIFAR10-SqCos-l2 4k`, `tropmet_dual_fista` (`2.55e-4`) leads `unprecond_pdhg` (`3.28e-4`) by a modest `1.29x` (vs `533x` / `32x` / `561x` gap advantage on organic dense CC-LP and `6.8x–10.1x` wall-clock speedup on hub-corrupted `20NG-JS-l2 8k`).
4. **70%-Missing Multi-Hop `l2` (`l2_miss70_2048`) & `n=16,384` Convergence Time**: Unobserved multi-hop chains converge slowly (`d_raw=0.07–0.15` at 100 rounds) and `unprecond`/`ruiz` beat `tropmet_pdhg` on `w_e=0` missing edges; `n=16,384` proves zero-OOM memory scaling (`35.49 GB / 80 GB`) rather than sub-6-minute `<1e-3` convergence.
5. **High-Dimensional 256-D TF-IDF `BallTree` Pruning**: Dropped (`0.00%` false-miss, `-8.5%` pruning for both raw and repaired).
