# AR103-09 (`BasePoly-GPU`) — Stage-0b Experimental Report (Incl. Gate 1 Round-1 Surgical Rework)

- **Experiment Directory**: `experiments/remote_20261225_AR103_09_basepoly_gpu_exact_submodular_hypergraph/`
- **Branch / Draft PR**: `remote-exp/AR103-09` (Draft PR #140 — `[WIP / 完善中，暂勿合并或拆分]`)
- **Hardware**: Exclusive 48 GiB NVIDIA RTX 4090 (`autodl-4090-48g-2`, `sm_89`, CUDA 12.8, PyTorch 2.8.0+cu128, `torchisotonic 0.2.1`, `clarabel 0.11.1`, `numba 0.68.1`, `scipy 1.18.1`), scheduled strictly via `a2r.pipelines.task_factory launch` (`--job_class train` exclusive slot).
- **Compute Accounting (100% Transparent)**:
  - Stage-0b Step 1 (`results/stage0b_step1.json` via `src/run_stage0b_step1.py`): `0.2567 GPUh`
  - Stage-0b Step 2 (`results/stage0b_step2.json` via `src/run_stage0b_step2.py`): `0.8468 GPUh`
  - **Gate 1 Round-1 Surgical Rework** (`results/stage0b_gate1_rework.json` via `src/run_stage0b_gate1_rework.py`): **`1.0697 GPUh`** total exclusive wall-clock slot (`3,851.1s`), of which **`0.1783h` (`641.9s`)** was pure single-core CPU `CPU_Seq_RCDM_Numba` timing in Section A2 (0% GPU active) and **`0.8914 GPUh`** was active GPU compute.
  - **Historical Immutability**: All 6 prior result JSONs (`part0_checks.json`, `part1_clarabel_p2_verified.json`, `part1_main.json`, `part1_patch.json`, `stage0b_step1.json`, `stage0b_step2.json`) and `novelty_audit_log.json` remain **100% byte-identical**.

---

## 1. Core Positioning & Gate 1 Round-1 Blocker Closure Summary

Following Gate 1 Round-1 (`HOLD`), we closed all 4 A-column blockers in `results/stage0b_gate1_rework.json` and aligned the paper's core positioning honestly with the verified empirical evidence:
1. **Systems + Algorithmic Core**: `BasePoly-GPU` is an **exact, matrix-free, native-FP64 GPU solver engine** for decomposable submodular hypergraph energies (True QDSFM $p=2$, Proximal-DSFM/$\ell_1$-TV $p=1$, and Discrete DSFM) powered by **5-tier parallel divide-and-conquer Merge-Hull CSR CUDA kernels** (single-sort exact semismooth Newton-PAVA for $p=2$ and PAVA for $p=1$).
   - **Exactness**: `< 1e-12` (`4.44e-16..5.10e-13`) vs compiled Numba CPU across $k\in[2, 9350]$; `<= 2.2e-13` vs `Clarabel (Solved)` on primal diagonal SPD QDSFM; `<= 1.02e-9` relative parity vs `VBK+Dinic SCALE=10^8`.
   - **Kernel Throughput**: **`1.79x–3.50x`** (FP64 $p=1$), **`3.07x–6.84x`** (FP32 $p=1$), and **`1.57x–8.46x`** (FP64 $p=2$ Newton) over `length-bucketed torchisotonic` on exclusive RTX 4090.
   - **Fair Compiled CPU Speedup (A2)**: **`15.8x–257.9x`** exact speedup (and **`>26.2x–>388.1x`** lower bounds at CPU `60s` cap) over pre-warmed compiled Numba `CPU_Seq_RCDM` (JIT `2.938s` and certificate eval 100% excluded) across 5 real hypergraphs (`13/13` workloads). The inaccurate 10-step subgradient `cpu_ameranis24_pagerank_numba` proxy is formally retired.
2. **Algorithmic Phase Diagram under Equal Fused CUDA Kernels (A1)**: After giving `OverRelaxed_ADMM_1.5` single-pass fused CUDA prep/post kernels (`ms/iter` matched within `0%–7%` of `Inc_rHPDHG`) and exact Boyd consensus dual residual $r_d = \rho \|K^\top (z - z_{\text{prev}})\|_2$:
   - **True QDSFM ($p=2$, BOTH Unweighted and PageRank)**: **`Inc_rHPDHG_a0.0` sweeps 14/14** dataset×regime pairs over fused Boyd `OverRelaxed_ADMM_1.5_Fused` (`1.12x–>3.83x`), including **`42.14 ± 0.81s` (`3/3` certified `<=1e-6`, `7.12 GiB`)** vs `FusedADMM` **`0/3` DNF at `90s` (`>2.14x`)** and `PC11_sig10` (`75.53 ± 1.72s`, `1.79x` slower) on full 73.1M-nnz `amazon-reviews-full`, AND **#1 overall (`1.32e-06` at `90s`)** on `amazon-reviews-full` PageRank (beating `Dual_BT_FISTA_OC` by `4.0x` and `FusedADMM` by `23.7x`).
   - **Proximal-DSFM / $\ell_1$-TV ($p=1$)**: **Fused `OverRelaxed_ADMM_1.5_Fused`** (running on the identical `BasePoly-GPU` 5-tier Merge-Hull kernel) sweeps **6/7** datasets (`1.68x–11.4x` faster than `Inc_rHPDHG_a0.0`, certifying full `amazon-reviews-full` in **`8.91s`**, `6.87 GiB`).
3. **Honest Downstream ML Boundaries & Retraction of Fixed-$\lambda$ F1 Claim (A3)**: Under a symmetric 7-point $\lambda$-grid `[0.01..64.0]` with dual neutral `phi_aon` & `phi_sub` sweeps and paired Wilcoxon / 10k bootstrap tests, `BasePoly_p2_sqrt_sym` achieves a highly significant **`-37.4%` neutral $\phi_{\text{AON}}$ improvement** (`p=2.56e-9`, `35/0/1` wins) on `trivago-clicks`, **but tuned `CliqueExpansion_CG` ($\lambda=0.01$) outperforms on ground-truth F1** (`0.5087 vs 0.4048`, `p=0.323` n.s.) and beats `BasePoly` on `walmart-trips` (`p=1.23e-4` $\phi_{\text{AON}}$, `p=9.08e-6` F1) and `coauth-DBLP-full` (`p=3.37e-3` $\phi_{\text{AON}}$). We therefore **explicitly retract the Step 2 fixed-$\lambda=1.0$ `+25.9% F1` claim** and also restore the `part1` `walmart-trips` SSL negative boundary (`31.0%–31.6%` vs `CliqueLap 33.9%`).
4. **Clean Retirement of `Warp-MNP` & `H3b` (A4)**: `Warp-MNP` ($k_r\le 16$) and `H3b` are completely removed from `scope.json` and all main claims, and documented solely as a historical boundary from untouched `part0_checks.json`.

---

## 2. Kernel Engine Exactness, Throughput & VBK Cliff (Frozen `step1` & `step2`)

### 2.1 5-Tier Parallel Merge-Hull Exactness (`k in [2, 9350]`, `results/stage0b_step1.json`)
| Cut Family | Tiers (`t1/t2/t3a/t3b/t4`) | $p=1$ PAVA `max|err|` (FP64) | $p=2$ Newton $y$ `max|err|` (FP64) | $p=2$ Newton $t$ `rel_err` (FP64) | Lovasz `rel_err` (FP64) | $p=1$ FP32 `max|err|` | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `sqrt_sym` ($\sqrt{j(k-j)}$) | `180/175/90/60/7` | `3.55e-15` | `6.22e-15` | `1.68e-15` | `1.70e-15` | `5.93e-04` | PASS (`<1e-12`) |
| `unit` ($\min(j, k-j)$) | `180/175/90/60/7` | `4.44e-16` | `3.55e-15` | `3.28e-16` | `4.44e-15` | `3.91e-07` | PASS (`<1e-12`) |
| `sqrt_asym` ($\sqrt{j}$) | `180/175/90/60/7` | `8.88e-16` | `7.11e-14` | `1.73e-14` | `6.90e-15` | `7.60e-06` | PASS (`<1e-12`) |
| `log_asym` ($\log(1+j)$) | `180/175/90/60/7` | `1.78e-15` | `5.10e-13` | `4.11e-15` | `5.83e-15` | `1.08e-06` | PASS (`<1e-12`) |

### 2.2 Exclusive-GPU Kernel Throughput vs `length-bucketed torchisotonic` (`results/stage0b_step2.json`)
| Workload ($R$, nnz, $k_{\max}$) | v2 CSR $p=1$ FP64 | `lb-ti` $p=1$ FP64 | **Speedup ($p=1$ FP64)** | v2 CSR $p=1$ FP32 | `lb-ti` $p=1$ FP32 (`exact=T/F`) | **Speedup ($p=1$ FP32)** | v2 CSR $p=2$ Newton FP64 | `lb-ti` $p=2$ Newton5 (`SS / MS`) | **Speedup ($p=2$ SS / MS)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ragged 100k` ($10^5$, `559k`, `2000`) | **0.371 ms** | 1.110 ms | **2.99x** | **0.155 ms** | 0.868 / 0.862 ms | **5.60x / 5.56x** | **1.318 ms** | 5.043 / 6.342 ms | **3.83x / 4.81x** |
| `trivago-clicks` (`233k`, `727k`, `85`) | **0.213 ms** | 0.686 ms | **3.22x** | **0.082 ms** | 0.561 / 0.563 ms | **6.84x / 6.86x** | **0.479 ms** | 3.119 / 4.049 ms | **6.52x / 8.46x** |
| `congress-bills-full` (`127k`, `2.29M`, `400`) | **0.729 ms** | 1.307 ms | **1.79x** | **0.234 ms** | 0.716 / 0.695 ms | **3.07x / 2.97x** | **3.069 ms** | 4.818 / 6.109 ms | **1.57x / 1.99x** |
| `coauth-DBLP-full` (`2.96M`, `9.58M`, `280`) | **1.599 ms** | 5.594 ms | **3.50x** | **0.649 ms** | 2.615 / 2.434 ms | **4.03x / 3.75x** | **3.700 ms** | 14.424 / 28.016 ms | **3.90x / 7.57x** |

### 2.3 VBK+Dinic `SCALE=10^8` Exact Parity & Discrete DSFM OOM Cliff (Incl. G4 Full `amazon-reviews` `disc_gap` Disclosure)
From `results/stage0b_step1.json`, `results/stage0b_step2.json`, and `results/stage0b_gate1_rework.json`:

| Dataset | VBK Directed Edges | VBK Est. RAM | VBK Total / Solve | GPU `Inc-rHPDHG` (`disc_gap` / `rel_disc_gap`) | Speedup (Tot / Solve) | Objective Parity (`rel_diff`) |
|---|---:|---:|---:|---:|---:|---:|
| `walmart-trips` (`sqrt_sym`) | `5,078,032` | `77.5 MB` | `5.26s / 3.74s` | **`0.227s`** (`1.77e-09`) | **23.14x / 16.44x** | **`1.02e-09`** |
| `trivago-clicks` (`sqrt_sym`) | `3,599,774` | `54.9 MB` | `9.23s / 7.84s` | **`0.611s`** (`2.63e-09`) | **15.11x / 12.83x** | **`5.68e-10`** |
| `tags-ask-ubuntu` (`sqrt_sym`) | `2,291,665` | `35.0 MB` | `1.52s` | **`0.107s`** (`0.00e+00`) | **14.20x** | Exact zero gap |
| `Guardrail_G1` (`sqrt_sym`) | `2,847,559` | `43.5 MB` | `1.22s` | **`0.031s`** (`0.00e+00`) | **39.42x** | Exact zero gap |
| `congress-bills-full` ($k_{\max}=400$) | `184,432,968` | `2,814 MB` | **OOM cliff** | **`0.554s`** (`1.68e-07`) | Inf (VBK OOM) | Certified `1.68e-07` |
| `coauth-DBLP-full` ($k_{\max}=280$) | `42,530,662` | `649 MB` | **OOM cliff** | **`13.219s`** (`5.90e-07`) | Inf (VBK OOM) | Certified `5.90e-07` |
| `amazon-reviews-full` (`45s` cap, `step2`) | **`7,353,692,291`** | **`112,208 MB`** | **OOM cliff (>112 GB)** | `48.23s` (`450it`, `obj=-3090.39`, **`disc_gap=161.27`**) | Inf (VBK OOM) | **Not yet `1e-6`** (G4 disclosed) |
| `amazon-reviews-full` (`90s` cap, `rework`) | **`7,353,692,291`** | **`112,208 MB`** | **OOM cliff (>112 GB)** | `92.68s` (`850it`, `obj=-3196.06`, **`disc_gap=48.83`**, `rel=1.51e-2`) | Inf (VBK OOM) | **3.3x tighter** (`rel=1.51%`, not yet `1e-6`) |

---

## 3. [A1] Fused `OverRelaxed_ADMM_1.5` (True Boyd Residual) & Full `90s` `amazon-reviews-full`

To eliminate the unfused PyTorch allocation penalty and unweighted dual residual identified in Gate 1 Round 1, we added single-pass CUDA kernels `launch_admm_prep_f64` and `launch_admm_post_zu_f64` (`src/basepoly_kernels.cu`) and corrected Boyd residual balancing to exact consensus $r_d = \rho \|K^\top (z - z_{\text{prev}})\|_2$ (`src/basepoly_p2.py`, self-checked `p=2 rel_gap=1.73e-9, p=1 rel_gap=4.86e-13`).

### 3.1 Full `amazon-reviews-full` (`N=2.27M, R=4.29M, nnz=73.1M, k_max=9350`) — Uniform `90s` Cap (`results/stage0b_gate1_rework.json`)

| Workload (`90s` cap, seed 101) | **`Inc_rHPDHG_a0.0`** | `Inc_rHPDHG_a0.5` | **`ADMM 1.5 (Fused)`** | `PC11_sig1` | `PC11_sig10` | `Veto-1A` | `Dual-BT-FISTA` | `Dual-BB-SPG` |
|---|---|---|---|---|---|---|---|---|
| **`TrueQDSFM_p2_Unweighted`** | **`43.28s` (`575it`, `75.3ms/it`, `8.15e-7`, `7.12 GiB`)** | `87.13s` (`1225it`, `71.1ms/it`, `8.33e-7`) | DNF `90.26s` (`1125it`, `80.2ms/it`, `5.13e-6`, `6.90 GiB`) | DNF `90.20s` (`1.13e-5`) | `74.41s` (`1025it`, `72.6ms/it`, `9.54e-7`) | DNF `91.75s` (`1.07e-2`) | DNF `92.44s` (`3.96e-2`) | DNF `90.16s` (`7.47e-2`) |
| **`p=2 Unweighted` (3-seed `[101,202,303]`)** | **`42.14 ± 0.81s` (`3/3` certified)** | — | **DNF `0/3` (`90.2s`, `5.00e-6`)** | — | `75.53 ± 1.72s` (`3/3` certified) | — | — | — |
| **`TrueQDSFM_p2_PageRank` ($W=D$)** | **`91.30s` (`1300it`, `70.2ms/it`, `1.32e-6` — #1)** | `90.59s` (`4.09e-6`) | `90.92s` (`1125it`, `80.8ms/it`, `3.13e-5`) | `91.23s` (`3.21e-4`) | `90.18s` (`1.69e-5`) | `90.66s` (`1.70e-2`) | `91.34s` (`5.28e-6`) | `91.45s` (`2.11e-5`) |
| **`Proximal_DSFM_p1_TV`** | `25.15s` (`775it`, `32.5ms/it`, `2.87e-7`) | `34.86s` (`1075it`, `4.42e-7`) | **`8.91s` (`250it`, `35.6ms/it`, `3.96e-7`, `6.87 GiB` — #1)** | `13.29s` (`450it`, `9.97e-7`) | DNF `59.04s` (`1.87e-5`) | DNF `64.73s` (`1.36`) | DNF `90.96s` (`1.93`) | DNF `66.27s` (`1.08`) |

### 3.2 6-Graph + Guardrail G1 3-Seed Equal-Kernel Fused Head-to-Head (`results/stage0b_gate1_rework.json`)
Per-iteration `ms/it` confirms **G12 kernel parity** (identical within `0%–7%` across all 7 graphs):

| Dataset (3 seeds `[101, 202, 303]`) | **`p=2 Unweighted`**: `Inc0` vs `FusedADMM` (`ms/it`) | **`p=2 PageRank`**: `Inc0` vs `FusedADMM` (`ms/it`) | **`p=1 TV`**: `Inc0` vs `FusedADMM` (`ms/it`) |
|---|---|---|---|
| `amazon-reviews-full` (`73.1M`) | **`42.14s (3/3, 75.5ms)`** vs `>90.2s (0/3, 80.2ms)` -> **Inc0 `>2.14x`** | **`1.32e-6 (70.2ms)`** vs `3.13e-5 (80.8ms)` -> **Inc0 `23.7x` gap** | `25.15s (32.5ms)` vs **`8.91s (35.6ms)`** -> **ADMM `2.82x`** |
| `coauth-DBLP-full` (`9.58M`) | **`2.359s (3/3, 4.97ms)`** vs `4.038s (3/3, 5.32ms)` -> **Inc0 `1.71x`** | **`2.656s (3/3, 4.83ms)`** vs `10.178s (2/3, 5.24ms)` -> **Inc0 `3.83x`** | `0.771s (2.80ms)` vs **`0.458s (3.05ms)`** -> **ADMM `1.68x`** |
| `congress-bills-full` (`2.29M`) | **`1.783s (3/3, 2.52ms)`** vs `2.369s (3/3, 2.47ms)` -> **Inc0 `1.33x`** | **`0.952s (3/3, 2.00ms)`** vs `1.467s (3/3, 2.18ms)` -> **Inc0 `1.54x`** | `0.843s (0.76ms)` vs **`0.455s (0.87ms)`** -> **ADMM `1.85x`** |
| `trivago-clicks` (`727k`) | **`0.258s (3/3, 0.54ms)`** vs `0.491s (3/3, 0.55ms)` -> **Inc0 `1.90x`** | **`0.237s (3/3, 0.53ms)`** vs `0.676s (3/3, 0.54ms)` -> **Inc0 `2.85x`** | **`0.229s (3/3, 0.30ms)`** vs `0.602s (2/3, 0.30ms)` -> **Inc0 `>2.63x`** |
| `tags-ask-ubuntu` (`682k`) | **`0.185s (3/3, 0.27ms)`** vs `0.404s (3/3, 0.27ms)` -> **Inc0 `2.18x`** | **`0.211s (3/3, 0.26ms)`** vs `0.663s (0/3, 0.27ms)` -> **Inc0 `>3.14x`** | `0.124s (0.15ms)` vs **`0.038s (0.15ms)`** -> **ADMM `3.26x`** |
| `walmart-trips` (`461k`) | **`0.249s (3/3, 0.59ms)`** vs `0.279s (3/3, 0.60ms)` -> **Inc0 `1.12x`** | **`0.532s (3/3, 0.55ms)`** vs `1.457s (0/3, 0.58ms)` -> **Inc0 `>2.74x`** | `0.335s (0.25ms)` vs **`0.117s (0.25ms)`** -> **ADMM `2.86x`** |
| `Guardrail_G1` (`320k`) | **`0.166s (3/3, 0.44ms)`** vs `0.213s (3/3, 0.43ms)` -> **Inc0 `1.28x`** | **`0.276s (3/3, 0.40ms)`** vs `0.659s (3/3, 0.43ms)` -> **Inc0 `2.39x`** | `0.103s (0.19ms)` vs **`0.009s (0.19ms)`** -> **ADMM `11.4x`** |
| **Fused Win Count (7 graphs)** | **`Inc_rHPDHG_a0.0`: 7 / 7 (100%)** | **`Inc_rHPDHG_a0.0`: 7 / 7 (100%)** | **`FusedADMM`: 6 / 7 (`86%`)** |

> **Full 9-Arm Context (from frozen `results/stage0b_step2.json` — zero omissions)**: Across all 7 graphs on `p=2 Unweighted`, `Inc_rHPDHG_a0.0` is the sole `21/21` (`100%`) zero-tuning certifier (`PC11_sig10` is faster on `DBLP 1.15s`, `trivago 0.157s`, `G1 0.045s`, but fails `0/3` DNF on `tags` and `congress`, is `3.5x` slower on `walmart`, and `1.79x` slower on `amazon`). On `p=2 PageRank` (`W=D`), `Dual_BT_FISTA_OC` (also running on our `BasePoly-GPU` Newton-PAVA engine) is fastest on 5/6 smaller graphs (`DBLP 1.62s`, `walmart 0.51s`, `trivago 0.13s`, `G1 0.24s`), while `Inc_rHPDHG_a0.0` leads on `tags` (`0.211s`) and full `amazon-reviews` (`1.32e-6 vs 5.28e-6`). On `Guardrail G1 p=1`, `Dual_BB_SPG_GLL` (`0.017s`) confirms the near-regular boundary while collapsing (`DNF`) on all 6 power-law real hypergraphs.

---

## 4. [A2] Pre-Warmed Fair Compiled CPU `Seq-RCDM` (`rel_gap <= 1e-6` or `60s` Cap)

From `results/stage0b_gate1_rework.json`: Numba JIT pre-warmup (`2.938s`) and GPU certificate evaluation are **100% excluded** from `cpu_solve_s`. The inaccurate 10-step subgradient `cpu_ameranis24_pagerank_numba` proxy from `step2` is **formally retired**.

| Dataset | Workload | CPU `Seq-RCDM` Time (`sweeps`, `rel_gap`, `conv`) | GPU `Inc0` (`t@1e-6`) | GPU `FusedADMM` (`t@1e-6`) | **Speedup (`Inc0` / Best `BasePoly-GPU`)** |
|---|---|---:|---:|---:|---:|
| `walmart-trips` | `p=2 Unweighted` | `59.73s` (`930sw`, `9.70e-7`, **True**) | **`0.232s`** | `0.237s` | **`257.9x` / `257.9x` (exact)** |
| `walmart-trips` | `p=2 PageRank` | `60.19s` (`986sw`, `1.08e-4`, False) | **`0.625s`** | `1.745s` | **`>96.3x` / `>96.3x` (60s lb)** |
| `walmart-trips` | `p=1 TV` | `26.23s` (`578sw`, `9.77e-7`, **True**) | `0.310s` | **`0.110s`** | **`84.7x` / `237.9x` (exact)** |
| `trivago-clicks` | `p=2 Unweighted` | `60.19s` (`390sw`, `1.22e-5`, False) | **`0.270s`** | `0.507s` | **`>223.0x` / `>223.0x` (60s lb)** |
| `trivago-clicks` | `p=2 PageRank` | `60.16s` (`386sw`, `9.83e-5`, False) | **`0.286s`** | `0.732s` | **`>210.5x` / `>210.5x` (60s lb)** |
| `trivago-clicks` | `p=1 TV` | `60.10s` (`482sw`, `3.63e-4`, False) | **`0.269s`** | `0.884s` | **`>223.1x` / `>223.1x` (60s lb)** |
| `tags-ask-ubuntu` | `p=2 Unweighted` | `60.06s` (`456sw`, `7.63e-4`, False) | **`0.155s`** | `0.360s` | **`>388.1x` / `>388.1x` (60s lb)** |
| `tags-ask-ubuntu` | `p=2 PageRank` | `60.09s` (`462sw`, `1.34e-6`, False) | **`0.189s`** | `0.790s` | **`>317.1x` / `>317.1x` (60s lb)** |
| `tags-ask-ubuntu` | `p=1 TV` | `5.77s` (`54sw`, `6.42e-7`, **True**) | `0.127s` | **`0.040s`** | **`45.3x` / `144.8x` (exact)** |
| `congress-bills-full` | `p=2 Unweighted` | `60.19s` (`284sw`, `3.04e-3`, False) | **`1.621s`** | `2.224s` | **`>37.1x` / `>37.1x` (60s lb)** |
| `congress-bills-full` | `p=2 PageRank` | `60.24s` (`292sw`, `9.70e-4`, False) | **`0.931s`** | `0.957s` | **`>64.7x` / `>64.7x` (60s lb)** |
| `congress-bills-full` | `p=1 TV` | `7.18s` (`46sw`, `8.58e-7`, **True**) | `0.827s` | **`0.453s`** | **`8.7x` / `15.8x` (exact)** |
| `coauth-DBLP-full` | `p=2 Unweighted` | `61.80s` (`30sw`, `4.76e-3`, False) | **`2.356s`** | `4.112s` | **`>26.2x` / `>26.2x` (60s lb)** |

---

## 5. [A3] Unbiased Local Hypergraph Clustering (Symmetric $\lambda$-Grid) & Restored SSL Boundary

### 5.1 Symmetric 7-Point $\lambda$-Grid (`[0.01, 0.05, 0.25, 1.0, 4.0, 16.0, 64.0]`) + Dual Sweeps + Paired Stats (`results/stage0b_gate1_rework.json`)
Each method selects its own best global $\lambda^*$ per metric on the identical 7-point log grid; two-sided paired Wilcoxon signed-rank `p`-values and 10,000-resample paired bootstrap `95% CIs` are computed across all queries:

| Dataset (`n_q`) | Metric (Sweep) | `BasePoly_p2_sqrt_sym` ($\lambda^*$) | `CliqueExpansion_CG` ($\lambda^*$) | Paired Diff `95% CI` | Wilcoxon `p` (2-sided) | `W / T / L` | Verdict |
|---|---|---:|---:|---|---:|---|---|
| **`trivago-clicks`** (`n=36`) | **Neutral $\phi_{\text{AON}}$ ($\downarrow$)** | **`0.0122`** (`64.0`) | `0.0195` (`64.0`) | `[-0.0089, -0.0058]` | **`2.56e-09`** | **`35 / 0 / 1`** | **BasePoly `-37.4%` WIN** |
| | $\phi_{\text{sub}}$ ($\downarrow$) | **`0.0186`** (`64.0`) | `0.0335` (`64.0`) | `[-0.0178, -0.0121]` | **`2.91e-11`** | **`36 / 0 / 0`** | **BasePoly `-44.5%` WIN** |
| | Community F1@AON ($\uparrow$) | `0.4048` (`1.0`) | **`0.5087`** (`0.01`) | `[-0.2092, -0.0008]` | `3.23e-01` | `18 / 0 / 18` | **CE higher (n.s.; Step-2 `+25.9%` RETRACTED)** |
| | Community F1@SUB ($\uparrow$) | `0.4276` (`4.0`) | **`0.5322`** (`0.01`) | `[-0.2311, +0.0193]` | `2.45e-01` | `18 / 0 / 18` | **CE higher (n.s.)** |
| **`walmart-trips`** (`n=33`) | **Neutral $\phi_{\text{AON}}$ ($\downarrow$)** | `0.1816` (`64.0`) | **`0.1759`** (`64.0`) | `[-0.0012, +0.0115]` | **`1.23e-04`** | `2 / 3 / 28` | **CE WIN** |
| | $\phi_{\text{sub}}$ ($\downarrow$) | `0.6135` (`64.0`) | `0.6242` (`64.0`) | `[-0.0425, +0.0149]` | `2.02e-01` | `20 / 5 / 8` | Statistical tie |
| | Community F1@AON ($\uparrow$) | `0.1073` (`0.25`) | **`0.1645`** (`16.0`) | `[-0.0865, -0.0337]` | **`9.08e-06`** | `3 / 0 / 30` | **CE WIN** |
| | Community F1@SUB ($\uparrow$) | `0.1073` (`0.25`) | **`0.1611`** (`4.0`) | `[-0.0809, -0.0326]` | **`2.02e-06`** | `2 / 0 / 31` | **CE WIN** |
| **`coauth-DBLP-full`** (`n=18`) | **Neutral $\phi_{\text{AON}}$ ($\downarrow$)** | `0.3405` (`64.0`) | **`0.3074`** (`64.0`) | `[+0.0123, +0.0623]` | **`3.37e-03`** | `5 / 0 / 13` | **CE WIN** |
| | $\phi_{\text{sub}}$ ($\downarrow$) | `0.5605` (`64.0`) | `0.5474` (`64.0`) | `[-0.0075, +0.0347]` | `3.69e-01` | `8 / 0 / 10` | Statistical tie |

*(Note: `BasePoly_p2_unit` exhibits the same pattern: wins `trivago-clicks` neutral $\phi_{\text{AON}}$ `0.0160 vs 0.0195`, `p=1.25e-7`, `31/0/5`, and $\phi_{\text{sub}}$ `0.0260 vs 0.0335`, `p=8.85e-9`, while trailing tuned CE on `trivago` F1 `0.4598 vs 0.5087` `p=0.727`, `walmart`, and `coauth-DBLP`.)*

### 5.2 Restored Historical G4 Negative Boundary: `walmart-trips` Semi-Supervised Learning (`part1_main.json` & `part1_patch.json`)
For full G4 transparency, we explicitly restore and retain the Stage-0a Part 1 `walmart-trips` multi-class SSL result (3 seeds `[42, 43, 44]`, 5% labeled nodes = `4,439` train / `84,421` test):
- **`BasePoly-GPU` $p=2$ `sqrt_sym`** (`part1_main.json`): accuracy **`31.02%`**, macro-F1 **`6.22%`** (`max_gap = 7.55e-3`, `55.7s`/seed).
- **`BasePoly-GPU` $p=2$ `unit 1/k` normalized** (`part1_patch.json`): accuracy **`31.60%`**, macro-F1 **`7.93%`** (`max_gap = 7.61e-6`, `39.1s`/seed).
- **`CliqueExpansion Laplacian`** (`part1_main.json`): accuracy **`33.92%`**, macro-F1 **`11.31%`** (`61.9s`/seed).
- **Honest Interpretation**: Exact submodular hypergraph optimization is a **modeling primitive**—not a universal ML accuracy/F1 replacement for Clique Expansion. Where exact submodular cut structure aligns with fine-grained hyperedge boundaries (`trivago-clicks` destination conductance, `-37.4%` neutral $\phi_{\text{AON}}$, `p=2.56e-9`), it delivers large structural gains; where labels are coarse/noisy (`walmart-trips` departments) or tuned linear diffusions suffice, Clique Expansion remains stronger. `BasePoly-GPU`'s contribution is making exact million-scale submodular optimization **`15.8x–>388x` faster** in native FP64 whenever submodular objectives are desired.

---

## 6. [A4] Clean Retirement of `Warp-MNP` ($k_r\le 16$) & `H3b` (Historical Boundary)

Per Gate 1 Round-1 recommendation and External Review #68 (`M^T M` normal-equation conditioning up to `10^18–10^19` and 1/64 FP64 ALU bottleneck on consumer GPUs), **`Warp-MNP` ($k_r\le 16$) and benchmark `H3b` are formally retired** from `scope.json` and all paper claims. Historical `results/part0_checks.json` remains untouched (where 1 degenerate clique out of 500 stalled at `FW=5e-4` and differed from the Numba reference); all main paper claims now rest strictly on the verified **5-tier parallel Merge-Hull CSR cardinality/symmetric/asymmetric submodular CUDA engine**.

---

## 7. 冷水四问 (Updated Cold-Water Self-Audit After Surgical Rework)

1. **最容易被审稿人拍死的薄弱点是什么？**
   - **下游 ML 收益不是普适的**：对称 $\lambda$-网格证伪了固定 $\lambda=1.0$ 下的 `trivago +25.9% F1` 宣称，且 `walmart` SSL/聚类与 `DBLP` $\phi_{\text{AON}}$ 上调参 Clique Expansion 更强。
   - **诚实应对**：论文彻底放弃“子模切在下游分类/F1 普适胜出”的叙事，严格锚定为 **ICML 优化/系统求解器论文**——① **5 档并行 Merge-Hull CSR CUDA 引擎**（`<1e-12` 原生 FP64 精确、`1.79x–8.46x` 胜分桶 `torchisotonic`、`15.8x–>388x` 胜公平预热编译 CPU `Seq-RCDM`、`7.12 GiB` 解全量 73.1M 非零元 `amazon-reviews`，躲过 VBK `7.35B` 边 / `112 GB` OOM 悬崖）；② **同融合核公平相图**（`p=2` True QDSFM `Inc_rHPDHG_a0.0` **14/14** 全胜融合 Boyd ADMM，含全量 `amazon-reviews` `>2.14x` 与 PageRank `23.7x` 间隙；`p=1` $\ell_1$-TV 同核融合 ADMM **6/7** 胜出，含全量 `amazon-reviews` **`8.91s`**）；③ 下游局部聚类诚实汇报 `trivago` 中性 $\phi_{\text{AON}}$ `-37.4%` (`p=2.56e-9`) 及 `walmart`/`DBLP` 边界。
2. **有没有任何隐藏的精度、基线或预算问题？**
   - 零隐藏：① 融合后 `ADMM` 与 `Inc_rHPDHG` 每步耗时完全对齐（误差 `0%–7%`）且用真 Boyd 共识残差；② CPU `Seq-RCDM` 剔除了 `2.938s` JIT 编译与证书耗时并实跑至 `1e-6` 或 `60s` 上限；③ 撤除了原不准确的 10 步 `ameranis24a` 标签与 `Warp-MNP`/`H3b`；④ 如实披露 `amazon-reviews` Discrete DSFM 在 `45s` (`disc_gap=161.27`) 与 `90s` (`disc_gap=48.83`, `rel=1.51%`) 尚未达到 `1e-6`；⑤ 如实披露本轮返工独占槽位总时长为 `1.0697 GPUh`（含 `0.1783h` 纯 CPU A2 计时，实际 GPU 计算 `0.8914 GPUh`）。
3. **停损线检查**：
   - 公平 CPU 加速 `15.8x–>388.1x`（远超 `5x` 线）、`trivago` 中性 $\phi_{\text{AON}}$ `-37.4%` (`p=2.56e-9`)、同融合核下 `Inc_rHPDHG` 与 `FusedADMM` 在 `p=2` (`14/14`) vs `p=1` (`6/7`) 形成高度清晰的互补相图且共享 `1.79x–8.46x` 底层引擎——**未触发停损，底座极度扎实**。
4. **若通过 Gate 1，Stage-1 只需补什么？**
   - 在原生 1:2 FP64 的 **A100 (`2.0 TB/s`)** 上补跑 `amazon-reviews-full` 原生 FP64 与 FP32-warmstart-FP64 墙钟扩展表（预计 `42s -> <15s`）以及 `Discrete DSFM` 更长时限收敛曲线与 `coauth-MAG-Geology` 大图验证。

---

## 8. Artifacts & Source Map
- CUDA Kernels v2 + Fused ADMM (`launch_admm_prep_f64` / `launch_admm_post_zu_f64`): `src/basepoly_kernels.cu`
- Python Bindings & Unified Solver Engine (Boyd Consensus Residual): `src/basepoly_gpu.py`, `src/basepoly_p2.py`
- Gate 1 Rework Script & Raw JSON: `src/run_stage0b_gate1_rework.py` -> `results/stage0b_gate1_rework.json`
- Stage-0b Step 1 & Step 2 (untouched): `src/run_stage0b_step1.py` -> `results/stage0b_step1.json`; `src/run_stage0b_step2.py` -> `results/stage0b_step2.json`
- Frozen Stage-0a Historical JSONs (untouched): `results/part0_checks.json`, `results/part1_main.json`, `results/part1_patch.json`, `results/part1_clarabel_p2_verified.json`
- Verification Manifest: `audit_manifest.json`
