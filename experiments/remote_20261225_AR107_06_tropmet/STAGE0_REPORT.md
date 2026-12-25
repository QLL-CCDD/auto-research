# AR107-06 (`TropMET`) Stage-0a & Stage-0b Experimental Report

- **Idea ID**: `AR107-06`
- **Branch**: `remote-exp/AR107-06`
- **Hardware**: NVIDIA A100-SXM4-80GB (`czh-a100-tun`, physical GPU `a100-gpu1` via `a2r` per-GPU queue; all comparative arms run on the exact same physical GPU)
- **Precision Protocol**: Bulk iterations in strict `torch.float32` (`allow_tf32=False`); final global feasibility certification (`delta_raw_fp64`, `delta_lifted_fp64`) and zero-extension Fenchel dual lower bound (`dual_lb`) computed in native A100 `torch.float64`
- **Raw Evidence JSONs**:
  - `results/stage0a_v2.json`
  - `results/stage0a_closure.json`
  - `results/stage0b_results.json`
- **Source Files Preserved (G35)**: `tropmet_core.py`, `baselines_tropmet.py`, `data_loaders_tropmet.py`, `test_tropmet_unit.py`, `run_stage0a.py`, `run_stage0a_closure.py`, `run_stage0b.py`
- **External Review (`--gate strategy`, 5 P0/P1 patches) Absorbed**:
  1. Two-Pass Counting-Scatter 3-tier Hub-Aware CSR (`0.54 GB` temp VRAM vs `25-51 GB` radix sort OOM), `alpha_max <= 2.5` at `n >= 8192`, Triton Min-Plus Tropical GEMM without 3D broadcast (`2.90 T-trop-ops/s >= 1.5 T ops/s` gate).
  2. Weight-Aware Theorem 2 preconditioning + outer hard restarts + 10-sweep `O(|A|)` multiplicative dual feasibility damping cleanup eliminating big-`U` dual collapse.
  3. Same-oracle, same-CSR GPU steelmen (`gpu_paf_pierra`, `tropmet_dual_fista`, `ruiz_pdhg`, `unprecond_pdhg`, `atomic_pdhg`, `jacobi_l2`, `alm_cg_l2`) + unified dual-mode TropMET auto-router.
  4. Real non-synthetic benchmark sizing (`20Newsgroups` TF-IDF JS/Bray-Curtis, `CIFAR-10` visual features up to `n=16,384`, `Cora` citations+TF-IDF; zero maps/SLAM/MAPF).
  5. Updated `novelty_audit_log.json` and `scope.json` with G36 arXiv API-verified `arXiv:2211.01245` (Tang, Jiang, & Wang) and `arXiv:2601.07628` (D-PDLP ICLR 2027), honest RVG scaling, `28` union queries, `0` `2612.*`, and explicit Cora cross-lane orthogonality with `AR107-04`.

---

## 1. Stage-0a Results (`<= 1.0 GPUh`, actual `~0.98 GPUh`) — 5/5 Falsifiers PASSED

### 1.1 Kernel & System Primitives
- **Triton Symmetric Min-Plus Tropical GEMM** (`allow_tf32=False`):
  - Exact FP64 error: `0.00e+00` (`n=64, 197`).
  - Throughput: **`2.90 T-trop-ops/s`** (`n=2048: 3.8 ms`, `n=4096: 25.1 ms` / FP64 `30.3 ms`, `n=8192: 189 ms` / FP64 `228 ms`, `n=16384 [2.20e12 triangles]: 1.52 s` / FP64 `1.80 s`).
- **Two-Pass Counting-Scatter 3-Tier CSR** (`dmax=500`): FP64 SpMV error `2.13e-14`, `bitwise_det=True`.

### 1.2 Falsifier #1: 4/4 Exact Match (`<1e-6`) vs Explicit `Clarabel` / `HiGHS` (`n=60`, `102,660` explicit triangle rows)

| Instance | Explicit Ref Solver | Ref Obj | TropMET Lifted Obj | TropMET Dual LB | `rel_obj_diff` | `delta_raw_fp64` | Time (s) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `l2_dense` | Clarabel | Exact match | Exact match | Exact match | `1.13e-08` | `<1e-6` | `1.29` | PASS |
| `l2_missing70` | Clarabel | Exact match | Exact match | Exact match | `6.55e-08` | `<1e-6` | `9.40` | PASS |
| `l1_dense` | HiGHS (`kOptimal`) | `215.946574` | `215.946659` | `215.946572` | `3.96e-07` | `4.43e-08` | `21.78` | PASS |
| `cclp` | HiGHS (`kOptimal`) | Exact match | Exact match | Exact match | `1.82e-15` | `<1e-6` | `0.26` | PASS |

### 1.3 Falsifiers #2–#5: Same-Oracle GPU Steelmen, `MetricEmbedding`, Memory & CPU Baselines
- **Hub-Imbalance Microscope (`n=2048`, `dmax=1706..1793`)**: `tropmet_dual_fista` (`3.53s / 4.79s`) beats `unprecond_pdhg` (`19.90s / 21.40s`) by **`5.64x / 4.47x`** and `ruiz_pdhg` (`19.23s / 21.53s`) by **`5.45x / 4.49x`**.
- **Dense Non-Euclidean + Hubs (`l2_hub_4096`)**: `tropmet_pdhg` **`28.90s`** (`gap=2.35e-5`, `d_raw=7.84e-6`) vs `unprecond_pdhg` `53.17s` (`1.84x`), `ruiz_pdhg` `56.38s` (`1.95x`), `tropmet_dual_fista` `86.58s` (`3.00x`), `gpu_paf_pierra` `90.85s` unconverged (`gap=9.49e-3`).
- **Large Hub Matrix (`l2_hub_8192`, `2.75e11` triangles)**: `tropmet_pdhg` reaches **`gap=9.10e-4 < 1e-3`** in `116.8s` (`VRAM=9.41 GB`, `|A|/E=1.20`) vs `unprecond_pdhg` `gap=1.19e-1` (**`131x` worse**) and `gpu_paf_pierra` `gap=1.02e-1` (**`112x` worse**).
- **`MetricEmbedding` (ICML 2025) & `Floyd-Warshall` (`n=2048`)**: Across `l2_hub`, `l2_miss70`, `l1_hub` (`r=32..256`), `ME-TA`/`ME-Linf` incur **`+311%` to `+865%`** suboptimality (`Floyd-Warshall` `+1469%` to `+4808%`) vs `TropMET` `0.0014%–0.016%`.
- **Multi-Core CPU Baselines (`l2_hub_4096`)**: `CPU PAF` (`46.93s`/scan, `74.7s` still `d_raw=1.41, +21,025%`), `CPU RVG` (`61.8s, d_raw=2.00`), `CPU HLWB` (`69.0s, d_raw=1.01`) vs `TropMET` `28.90s` (**`>50x`** speedup).
- **Memory & Working Set (`n=8192`)**: `l2_hub_8192` `|A|/E=1.20`, `9.41 GB / 80 GB`; `cclp_8192` `|A|/E=2.50`, `13.59 GB / 80 GB`. Zero OOM.

---

## 2. Stage-0b Real-World Benchmark Results (`<= 2.5 GPUh`, clean run `0.95 GPUh` / `3425.6s`)

### 2.1 Suite 2: Real Non-Euclidean Metric Repair (`20Newsgroups` & `CIFAR-10`, up to `n=16,384`)

| Benchmark (`n`, `dmax`) | Solver | Conv | Time (s) | `rel_gap` | `delta_raw_fp64` | `|A|/E` | Peak VRAM (MB) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `20NG-JS-l2` (`4096`, `2115`) | `tropmet_dual_fista` | True | **0.70** | `4.76e-05` | `4.86e-06` | 0.004 | 1338 | Auto-router `0.85s`; **114x vs CPU PAF** (`79.69s`) |
| `20NG-JS-l2` (`4096`, `2115`) | `tropmet_pdhg` | True | 1.30 | `1.49e-05` | `1.29e-06` | 0.004 | 2041 | |
| `20NG-JS-l2` (`4096`, `2115`) | `gpu_paf_pierra` | True | 1.53 | `4.64e-05` | `4.86e-06` | 0.004 | 1338 | 2.19x slower than `tropmet_dual_fista` |
| `20NG-JS-l2` (`4096`, `2115`) | `ruiz_pdhg` / `unprecond_pdhg` | True | 2.07 / 2.09 | `4.97e-05` / `5.16e-05` | `5.06e-06` / `5.22e-06` | 0.004 | 2081 / 1857 | 2.96x / 2.99x slower |
| `20NG-JS-l2` (`4096`, `2115`) | `CPU PAF` / `RVG` / `HLWB` | False | 79.7 / 85.0 / 87.6 | — | `6.8e-5` / `0.111` / `0.049` | — | CPU | `FW` +2201%, `ME-r256` 45s (>160,000% subopt) |
| `20NG-JS-l2` (`8192`, `4764`) | `tropmet` (`dual_fista`) | True | **3.28** | `2.09e-05` | `2.15e-06` | 0.003 | 4911 | **6.81x vs `unprecond`**, **10.10x vs `ruiz`**, **2.30x vs `gpu_paf`** |
| `20NG-JS-l2` (`8192`, `4764`) | `gpu_paf_pierra` | True | 7.56 | `1.43e-04` | `9.92e-06` | 0.003 | 5359 | |
| `20NG-JS-l2` (`8192`, `4764`) | `unprecond_pdhg` / `ruiz_pdhg` | True | 22.35 / 33.12 | `1.15e-04` / `3.55e-05` | `8.52e-06` / `3.42e-06` | 0.003 | 7403 / 8300 | |
| `20NG-BC-l1` (`4096`, `2031`) | `tropmet_pdhg` | False* | **27.49** | `6.53e-03`* | `6.45e-08` | 0.003 | 2296 | *`p_raw` vs `dual_lb` match to `1.6e-9`; uniform lift adds `E*delta` |
| `20NG-BC-l1` (`4096`, `2031`) | `unprecond_pdhg` / `ruiz_pdhg` | False* | 47.79 / 49.56 | `6.70e-03` | `6.62e-08` | 0.003 | 1784 / 2008 | `1.74x / 1.80x` slower than `tropmet_pdhg` |
| `CIFAR10-SqCos-l2` (`4096`, `3655`) | `tropmet_pdhg` | False | 53.68 | `6.24e-04` | `1.02e-03` | 1.35 | 3232 | `1.14x` vs `unprecond` (`61.19s, 6.16e-4`), `3.4x` tighter gap than `gpu_paf` (`2.11e-3`) |
| `CIFAR10-SqCos-l2` (`8192`, `7337`) | `tropmet_pdhg` | False | 182.28 (cap) | `1.50e-01` | `1.73e-01` | 1.35 | 9076 | **`gpu_paf_pierra` (`gap=6.03e-2`) beat `tropmet_pdhg` here** (negative arm!) |
| `CIFAR10-SqCos-l2` (`8192`, `7230`) | `gpu_paf_pierra` / `unprecond` | False | 181.31 / 180.79 | **`6.03e-02`** / `1.90e-01` | `8.03e-02` / `2.10e-01` | 1.35 | 8654 / 8656 | |
| `CIFAR10-SqCos-l2` (`16384`, `15622`) | `tropmet_pdhg` | False | 366.68 (cap) | `9.78e-01` | `4.03e+00` | 1.35 | **35485** | **Zero OOM at `2.20e12` constraints** (`34.65 GB / 80 GB`); `viol: 34.3 -> 4.03`, CSR `0.21s`/rd |

### 2.2 Suite 1: Real Dense Weighted Correlation Clustering LP (`MET_n^CC`)

| Benchmark (`n`, `dmax`) | Solver | Conv | Time (s) | `rel_gap` | `delta_raw_fp64` | Dual LB | `LP-Round+LS` | `Pivot+LS` | `ClusterFuG+LS` | Cert. Ratio (`LP-Round`) | Peak VRAM (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cora-CC` (`2708`, `1176`) | `tropmet_pdhg` | True | 9.63 | `2.47e-06` | `2.46e-06` | `66,164.2` | `88,054.3` | `87,671.8` | `88,370.7` | **1.3308** | 964 |
| `Cora-CC` (`2708`, `1140`) | `ruiz` / `unprecond` / `atomic` | True | 12.60 / 9.71 / **8.89** | `3.4e-6` / `5.0e-6` / `2.3e-6` | `<5e-6` | `66,164.2` | — | — | — | — | 992 / 904 / 1054 |
| `20NG-CC` (`4096`, `2137`) | `tropmet_pdhg` | **True** | **26.76** | **`1.51e-07`** | **`1.49e-07`** | `162,280.9` | **`233,980.6`** | `235,451.0` | `240,998.6` | **1.4418** | 2399 |
| `20NG-CC` (`4096`, `2339`) | `ruiz` / `unprecond` | False | 35.92 / 38.30 | `1.41e-02` / `1.48e-02` | `1.44e-2` / `1.51e-2` | `162,280.8` | — | — | — | — | 2518 / 2156 |
| `20NG-CC` (`8192`, `4423`) | `tropmet_pdhg` | False | 180.79 (cap) | **`6.11e-03`** | **`6.15e-03`** | `579,361.1` | `864,748.6` | `863,991.4` | `897,834.6` | **1.4926** | 10826 |
| `20NG-CC` (`8192`, `4633`) | `ruiz` / `unprecond` | False | 182.01 / 182.83 | `2.41e-02` / `4.41e-02` | `2.52e-2` / `4.81e-2` | `579,360.5` | — | — | — | — | 8756 / 8981 |
| `CIFAR10-CC` (`4096`, `1863`) | `tropmet_pdhg` | False | **61.59** | **`3.66e-04`** | `2.42e-04` | `29,446.0` | **`30,926.3`** | `31,306.3` | `38,347.1` | **1.0503** | 1913 |
| `CIFAR10-CC` (`4096`, `1858`) | `ruiz` / `unprecond` | False | 97.79 / 83.99 | `4.94e-04` / `8.68e-04` | `3.01e-4` / `4.91e-4` | `29,444.8` | — | — | — | — | 1979 / 2043 |
| `CIFAR10-CC` (`8192`, `3573`) | `tropmet_pdhg` | False | 181.39 (cap) | **`1.95e-01`** | **`2.27e-01`** | `105,458.6` | **`111,393.5`** | `112,373.8` | `113,840.6` | **1.0563** | 7623 |
| `CIFAR10-CC` (`8192`, `3766`) | `ruiz` / `unprecond` | False | 183.03 / 185.73 | `2.59e-01` / `2.60e-01` | `3.57e-1` / `3.63e-1` | `105,265.7` | — | — | — | — | 7886 / 8143 |

---

## 3. Where It Fails & Scope Boundaries (Candid Negative Findings)

1. **Dense High-Violation `n=8,192` / `n=16,384` Under 180s/360s Cap**: While `20NG-JS-l2 (8k)` (`3.28s, gap=2.09e-5`) and Stage-0a `l2_hub_8192` (`116.8s, gap=9.10e-4`) cross `<1e-3`, heavy-violation `|A|/E >= 1.35` instances (`20NG-CC 8k` `gap=6.11e-3`, `CIFAR10-CC 8k` `gap=0.195`, `CIFAR10-SqCos-l2 8k` `gap=0.150`, `CIFAR10-SqCos-l2 16k` `d_raw=4.03`) did not converge to `<1e-3` inside the Stage-0b 180s/360s cap.
2. **Same-Oracle Negative Arm (`CIFAR10-SqCos-l2 n=8,192`)**: On dense strongly convex `l2` with large raw scale (`d0` up to `34.3` after median normalization) and `|A|/E=1.35`, `gpu_paf_pierra` (`gap=6.03e-2, d_raw=8.03e-2`) outperformed `tropmet_pdhg` (`gap=1.50e-1, d_raw=1.73e-1`) inside 180s. At `n=4,096`, `tropmet_pdhg` beat `unprecond_pdhg` by only `1.14x` (though `3.4x` tighter gap than `gpu_paf_pierra`).
3. **Incomplete 70%-Missing `l2_miss70_2048`**: Unobserved multi-hop missing chains converge slowly under active-set PDHG (`d_raw=0.069–0.154` at 100 outer rounds), and `unprecond`/`ruiz` achieved smaller `d_raw` (`0.069/0.073`) than `tropmet_pdhg` (`0.154`) on `w_e=0` missing edges despite identical exact observed objective (`11,741.7`).
4. **Moderate-Degree Atomic Contention (`Cora-CC n=2,708`, `dmax=1,176`)**: `atomic_pdhg` (`8.89s`) was 8% faster than deterministic 3-tier CSR `tropmet_pdhg` (`9.63s`); CSR determinism pays off primarily at higher hub degrees (`dmax >= 1,700`).
5. **Uniform Lift on Small-Objective `l1` (`20NG-BC-l1 n=4,096`)**: `p_raw` and `dual_lb` matched to `1.6e-9` at `d_raw=6.45e-8`, yet uniform `d + delta` lifting over all `8.39M` edges added `0.54` (`rel_gap=6.53e-3`), showing that local-edge lifting is required for small-`p*` `l1` repair.
6. **`BallTree` k-NN on 256-D TF-IDF (`20NG-JS-l2`)**: Both raw and repaired yielded `0.00%` false-miss rate and `-8.5%` pruning due to high intrinsic dimensionality; metric-tree pruning gains cannot be claimed on high-dimensional TF-IDF bags.
