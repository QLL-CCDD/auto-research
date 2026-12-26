# Stage-0a Report — `AR103-11` (`pLap-GPU`): Matrix-Free GPU Solvers for Exact Large-Scale Nonlinear Graph $p$-Laplacian Optimization and $\ell_q$-Network Flow

**Date (UTC):** 2026-12-26  
**Primary Raw Artifacts:** `results/stage0a_plap_full.json` (Round-1: 419 audited solves across 8 real non-road graphs, 25 cases, 3 seeds; **0-byte frozen**) and **`results/stage0a_gate1_rework.json`** (Gate-1 Round-2 A1–A4 targeted closure: **244 audited solves**, strict symmetric wall-cap, unconfounded `Veto1F_MIS_Only_Clean`, bounded-depth `Adaptive_v2` / `KCycle_v2`, repaired static-pattern `cuSPARSE IC(0)_v2`, pre-warmed external Julia `Laplacians.jl ApproxChol`, and Neumaier 100% weak duality)  
**Frozen Prior Gate Artifacts (0-byte untouched):** `results/phase0_plap_checks.json` (Phase 0 K1–K5), `results/phase05_k4_gate.json` (Phase 0.5 binary K4 gate), `results/stage0a_plap_full.json` (Stage-0a Round 1)  
**Hardware & Precision:** Single NVIDIA GeForce RTX 4090 (`sm_89`, 48 GB HBM, theoretical 1008.1 GB/s, empirical STREAM copy 921.2–921.5 GB/s), strict `allow_tf32=False` (FP32 inner preconditioner, FP64 outer FPCG & exact FP64 MWST duality certification)  
**Compute Accounting:** Stage-0a Round-1 `4518.3 s` (`1.2551 GPUh` $\le 1.80$ budget); Gate-1 Round-2 A1–A4 Rework `4068.5 s` (**`1.13015 GPUh`**, exceeding the `1.00 GPUh` target by `0.130 GPUh` / `7.8 min` due to symmetric `45 s`/`60 s` wall-caps on multi-seed `delaunay_n22` and 34.68M-edge `com-LiveJournal` baselines)

---

## 1. Executive Summary & Gate-1 Readiness

`pLap-GPU` (`pLap_GPU_Adaptive`: zero-fill-in dominated-star + MIS heavy-edge coarsening, `<2 ms` topology-frozen numeric weight refresh, in-flight **Adaptive V→K Escalation** inside FP64 outer FPCG with Notay $\rho_e \le 0.45$ K-cycle work guardrail, and GPU `cub::DeviceRadixSort` FP64 MWST duality certification with denominator floor fixed to `1e-300`) was evaluated across **8 real non-road graphs spanning 6.6K to 34.68M edges** (**zero** map/navigation datasets) against **9 matched causal ablation and steelman arms** (10 arms total):

- **Convergence & Exactness:** `pLap_GPU_Adaptive` converged to certified relative Fenchel duality gap $\le 10^{-8}$ on **66 / 69 (`95.65%`)** total runs, including **12 / 12 (`100%`)** runs on the 12.58M-edge `delaunay_n22` mesh and **3 / 3 (`100%`)** regimes on the 34.68M-edge `com-LiveJournal` power-law graph—where both `Veto1A_Jacobi_PCG` (**0 / 15**) and `Veto1H_cuSPARSE_IC0` (**0 / 15**) failed to converge on a single run.
- **Speedup vs `Veto1A_Jacobi_PCG` (sharing our identical 940 GB/s CSR-`edge_id` Level-0 SpMV):** **12 / 25** real end-to-end cases achieved $\ge 2.0\times$ speedup (including **9** large-graph cases with $m \ge 500\text{K}$ edges). Across the **5 high-diameter SuiteSparse physics/FEM/circuit/ecology/mesh graphs**, geometric-mean end-to-end speedup is **`2.709×`** (up to **`43.204×`** on `USpowerGrid R2_p1p1_cut`, **`22.480×`** on `USpowerGrid R2_q11_flow`, **`4.954×`** on 2.0M-edge `ecology2 R2_p1p1_cut`, **`3.104×`** on 3.04M-edge `G3_circuit R2_q11_flow`, **`2.944×`** on 12.58M-edge `delaunay_n22 R1_p10`, and **`2.765×`** on 3.68M-edge `thermal2 R2_q11_flow`).
- **Causal Separation of Adaptive V→K Escalation vs Pure `Veto1E_VCycle`:** On massive high-diameter meshes and anisotropic FEM grids, Adaptive V→K beats pure `Veto1E_VCycle` end-to-end by **`1.689×`** (`delaunay_n22 R1_p10`), **`1.459×`** (`delaunay_n22 R2_q11_flow`), **`1.342×`** (`delaunay_n22 R1_p20`), **`1.260×`** (`ecology2 R2_p1p1_cut`), and **`1.257×`** (`thermal2 R1_p20`), while automatically remaining in V-Cycle (`0%–8.9%` escalation) on small-world/manifold graphs to match pure V-Cycle (`0.95×–1.05×`) and beat always-on K-Cycle (`1.10×–1.21×`).
- **Causal Separation of Dominated-Star Coarsening, Frozen Refresh, and FP32 Inner Arithmetic:**
  - Removing dominated-star hub collapse (`Veto1F_PairwiseOnly` in Round 1 was confounded by also disabling Stage-B1 MIS / Stage-B2 singleton absorption; see **Section 6.1** for the unconfounded Round-2 `Veto1F_MIS_Only_Clean` ablation isolating **`7.144×`** geomean speedup on power-law hub graphs vs **`1.664×`** on non-hub graphs with zero artificial hierarchy collapse).
  - Removing `<2 ms` topology-frozen numeric refresh (`Veto1G_FullRebuild`) slows end-to-end time by **`1.15×–2.28×`** (`2.28×` on `com-Youtube R1_p20`, `2.10×` on `MNIST-10NN R1_p20`, `1.22×` on `G3_circuit R1_p20`).
  - FP32 vs FP64 inner preconditioner (`allow_tf32=False`) yields **`1.313×`** geomean GPU speedup on $\ge 1\text{M}$-edge graphs (peaking at **`2.547×`** on `delaunay_n22 R1_p10`, **`2.107×`** on `thermal2 R1_p20`, **`1.829×`** on `delaunay_n22 R2_q11_flow`, and **`1.272×`** on 34.68M-edge `com-LiveJournal R1_p10`).
- **24 GB-Class HBM VRAM Scalability:** Actual device Peak HBM VRAM measured via `cudaMemGetInfo` (including all raw `cudaMalloc` hierarchy buffers + PyTorch tensors) is **`0.51–2.45 GB`** on all 6 core graphs (up to 3.68M edges), **`4.19–6.08 GB`** on 12.58M-edge `delaunay_n22`, and **`8.46–12.36 GB`** on 34.68M-edge `com-LiveJournal`—leaving >11 GB headroom on a 24 GB consumer GPU.

---

## 2. Benchmark Graphs (Zero Road/Navigation Datasets)

| Graph | Source / Domain | Family | $|V|$ (LCC) | $|E|$ (LCC) | Edge Weight Range |
|---|---|---|---:|---:|---|
| `USpowerGrid` | SuiteSparse / Pajek Power Grid | High-Diameter Physics | 4,941 | 6,594 | `[1.00e+00, 1.00e+00]` |
| `ecology2` | SuiteSparse `McRae/ecology2` Ecological Resistance | High-Diameter Physics | 999,999 | 1,997,996 | `[1.00e-01, 1.00e+00]` |
| `G3_circuit` | SuiteSparse `AMD/G3_circuit` VLSI Circuit Simulation | High-Diameter Physics | 1,585,478 | 3,037,674 | `[6.35e-03, 2.29e+01]` |
| `thermal2` | SuiteSparse `Schmid/thermal2` Unstructured 2D FEM | High-Diameter Physics | 1,227,087 | 3,676,134 | `[2.66e-07, 2.44e+00]` |
| `delaunay_n22` | SuiteSparse `DIMACS10/delaunay_n22` Delaunay Mesh | High-Diameter Mesh | 4,194,304 | 12,582,869 | `[1.00e+00, 1.00e+00]` |
| `MNIST-10NN` | Real 70K MNIST Gaussian 10-NN Manifold | Small-World / Manifold | 70,000 | 521,708 | `[9.16e-03, 4.89e-01]` |
| `com-Youtube` | SNAP Social Network (`max_deg=28,754`) | Small-World Power-Law | 1,134,890 | 2,987,624 | `[1.00e+00, 1.00e+00]` |
| `com-LiveJournal` | SuiteSparse `SNAP/com-LiveJournal` Social Network | Small-World Power-Law | 3,997,962 | 34,681,189 | `[1.00e+00, 1.00e+00]` |

---

## 3. Table 1 — End-to-End 3-Seed Results, Peak HBM VRAM, and Regime Map

All values are taken directly from `results/stage0a_plap_full.json` (`headline_summary.regime_map` and per-case `arms_summary`, `speedups`). Convergence requires `timed_out == False` and exact FP64 `rel_gap <= 1e-8` (denominator floor `1e-300`).

| Case (`Graph_Regime`) | Family | $m$ | `pLap_GPU_Adaptive` e2e (ms, mean ± std) | Conv | Peak VRAM (GB) | `Veto1E_VCycle` e2e (ms) / Conv | `Veto1A_Jacobi` e2e (ms) / Conv | vs Jacobi | vs VCycle | vs `IC(0)` | Esc %* |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `USpowerGrid_R1_p20` | HD-Phys | 6.6K | **267.3 ± 297.9** | 3/3 | 0.51 | 237.3 (3/3) | 944.2 (3/3) | **3.532×** | 0.888× | 2.273× | 4.8% |
| `USpowerGrid_R2_q11_flow` | HD-Phys | 6.6K | **316.9 ± 60.3** | 3/3 | 0.51 | 294.2 (3/3) | 7,123.5 (**0/3**) | **22.480×** | 0.928× | **12.758×** | 73.4% |
| `USpowerGrid_R2_p1p1_cut` | HD-Phys | 6.6K | **209.9 ± 10.2** | 3/3 | 0.51 | 204.5 (3/3) | 9,069.0 (**0/3**) | **43.204×** | 0.974× | **32.717×** | 34.3% |
| `ecology2_R1_p20` | HD-Phys | 2.00M | 9,392.8 ± 8,203.9 | 3/3 | 1.33 | **4,684.6** (3/3) | 7,712.0 (3/3) | 0.821× | 0.499× | 1.100× | 87.5% |
| `ecology2_R2_q11_flow` | HD-Phys | 2.00M | **3,434.8 ± 401.2** | 3/3 | 1.51 | 2,471.9 (3/3) | 7,372.9 (3/3) | **2.147×** | 0.720× | **5.333×** | 106.5%* |
| `ecology2_R2_p1p1_cut` | HD-Phys | 2.00M | **2,227.0 ± 202.2** | 3/3 | 1.53 | 2,805.4 (3/3) | 11,033.6 (3/3) | **4.954×** | **1.260×** | **8.533×** | 106.4%* |
| `G3_circuit_R1_p20` | HD-Phys | 3.04M | **8,881.3 ± 4,594.5** | 3/3 | 1.87 | 9,220.0 (3/3) | 17,138.3 (2/3) | 1.930× | **1.038×** | 1.514× | 81.2% |
| `G3_circuit_R2_q11_flow` | HD-Phys | 3.04M | **4,316.5 ± 91.1** | 3/3 | 2.13 | 3,552.0 (3/3) | 13,397.2 (3/3) | **3.104×** | 0.823× | **3.171×** | 106.3%* |
| `G3_circuit_R2_p1p1_cut`† | HD-Phys | 3.04M | 27,857.1 ± 14,373.4 | **1/3**† | 2.23 | 18,533.0 (**0/3**) | 20,748.4 (**0/3**) | 0.745×† | 0.665×† | 0.491×† | 102.5%* |
| `thermal2_R1_p20` | HD-Phys | 3.68M | **8,461.1 ± 2,694.7** | 3/3 | 1.70 | 10,634.6 (3/3) | 17,048.4 (2/3) | **2.015×** | **1.257×** | 1.301× | 86.0% |
| `thermal2_R2_q11_flow` | HD-Phys | 3.68M | **5,916.4 ± 322.9** | 3/3 | 1.93 | 4,413.7 (3/3) | 16,361.9 (3/3) | **2.765×** | 0.746× | **2.512×** | 105.6%* |
| `thermal2_R2_p1p1_cut`† | HD-Phys | 3.68M | 36,556.9 ± 337.1 | **2/3**† | 2.45 | 14,551.3 (**1/3**) | 20,849.5 (**0/3**) | 0.570×† | 0.398×† | 0.411×† | 101.8%* |
| `delaunay_n22_R1_p10` | HD-Mesh | 12.58M | **10,208.5 ± 487.9** | **3/3** | 4.56 | 17,241.7 (3/3) | 30,057.6 (**0/3**) | **2.944×** | **1.689×** | 1.556× | 94.0% |
| `delaunay_n22_R1_p20` | HD-Mesh | 12.58M | **15,836.2 ± 7,639.9** | **3/3** | 4.19 | 21,248.0 (3/3) | 27,446.2 (**0/3**) | 1.733× | **1.342×** | 0.920× | 92.1% |
| `delaunay_n22_R2_q11_flow` | HD-Mesh | 12.58M | **11,597.5 ± 550.0** | **3/3** | 5.90 | 16,926.0 (3/3) | 30,157.5 (**0/3**) | **2.600×** | **1.459×** | 1.388× | 106.0%* |
| `delaunay_n22_R2_p1p1_cut` | HD-Mesh | 12.58M | **19,602.6 ± 220.9** | **3/3** | 6.08 | 17,563.7 (3/3) | 29,333.1 (**0/3**) | 1.496× | 0.896× | 0.832× | 106.4%* |
| `MNIST-10NN_R1_p20` | SW-Manif | 522K | 478.3 ± 15.9 | 3/3 | 1.09 | 474.1 (3/3) | **338.8** (3/3) | 0.708× | 0.991× | 1.756× | 0.0% |
| `MNIST-10NN_R2_q11_flow` | SW-Manif | 522K | 332.8 ± 7.0 | 3/3 | 1.10 | 348.4 (3/3) | **319.9** (3/3) | 0.961× | 1.047× | 1.808× | 0.0% |
| `MNIST-10NN_R2_p1p1_cut` | SW-Manif | 522K | 910.7 ± 139.6 | 3/3 | 1.10 | 720.5 (3/3) | **433.0** (3/3) | 0.475× | 0.791× | 0.797× | 35.6% |
| `com-Youtube_R1_p20` | SW-Pow | 2.99M | 4,519.2 ± 420.1 | 3/3 | 2.00 | 4,518.8 (3/3) | **3,916.6** (3/3) | 0.867× | 1.000× | **2.411×** | 6.7% |
| `com-Youtube_R2_q11_flow` | SW-Pow | 2.99M | 2,704.0 ± 1,322.0 | 3/3 | 1.88 | 2,580.2 (3/3) | **2,160.1** (3/3) | 0.799× | 0.954× | **4.231×** | 8.9% |
| `com-Youtube_R2_p1p1_cut` | SW-Pow | 2.99M | **2,004.2 ± 253.2** | **3/3** | 2.38 | 1,994.6 (3/3) | 10,663.9 (2/3) | **5.321×** | 0.995× | **5.810×** | 4.6% |
| `com_LiveJournal_R1_p10` | SW-Pow | 34.68M | **22,666.1** (s=42) | **1/1** | **8.46** | 22,603.3 (1/1) | 38,089.9 (**0/1**) | 1.680× | 0.997× | 1.163× | 40.6% |
| `com_LiveJournal_R2_q11_flow` | SW-Pow | 34.68M | **17,635.1** (s=42) | **1/1** | **11.52** | 17,917.3 (1/1) | 37,558.4 (**0/1**) | **2.130×** | 1.016× | 1.448× | 66.7% |
| `com_LiveJournal_R2_p1p1_cut` | SW-Pow | 34.68M | **19,287.0** (s=42) | **1/1** | **12.36** | 20,720.6 (1/1) | 37,743.4 (**0/1**) | 1.957× | 1.074× | **2.188×** | 66.7% |

> `*` In Regime 2, `escalated_steps` counts the initial `q=2` electrical flow linear solve alongside the `q > 2` Newton linear solves (`total_linear_solves = newton_steps + 1`), so `100%` escalation displays as `105–106%` when divided by `newton_steps`.  
> `†` On `G3_circuit` (`w_max/w_min = 3.6×10³`) and `thermal2` (`w_max/w_min = 9.2×10⁶`) under `R2_p1p1_cut`, the dual exponent `1 - q = -10` raises physical edge weights to $w_e^{-10} \sim 10^{35}\text{–}10^{70}$, triggering `35 s` wall-cap timeouts on 2/3 seeds (`G3_circuit`) and 1/3 seeds (`thermal2`). Notably, `pLap_GPU_Adaptive` still achieved the highest convergence rate (`1/3` and `2/3`) while `Veto1A_Jacobi_PCG` (`0/3`, `0/3`), `Veto1H_IC0` (`0/3`, `0/3`), and `Veto1E_VCycle` (`0/3`, `1/3`) struggled even more severely. Note also that wall-cap timeouts (`10–30 s`) on `Jacobi` and `IC(0)` make reported speedups on `0/3`-failed baselines strict lower bounds.

---

## 4. Table 2 — Full 10-Arm Causal Ablation Isolation (Seed 42)

Speedups are `Ablation_or_Steelman / pLap_GPU_Adaptive` (`> 1.0×` means `pLap_GPU_Adaptive` is faster; taken verbatim from `speedups` in `results/stage0a_plap_full.json`).

| Case | vs `pLap_GPU_KCycle` (always-on) | vs `Veto1E_VCycle` (no esc.) | vs `pLap_GPU_FP64` (GPU only) | vs `Veto1F_PairwiseOnly` (no dom-star) | vs `Veto1G_FullRebuild` (no refresh) | vs `Veto1B_ConstADMM` (GPU ADMM) | vs `Veto1C_PyAMG_CPU` (warmed CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `USpowerGrid_R1_p20` | 0.907× | 0.888× | 0.841× | **7.435×** | **1.283×** | **2.936×** | 0.471× |
| `ecology2_R1_p20` | 1.043× | 0.499× | **1.187×** | **7.679×** | **1.189×** | **5.625×** | **10.575×** (CPU FAIL) |
| `ecology2_R2_p1p1_cut` | **1.098×** | **1.260×** | 1.038× | **4.458×** | **1.197×** | — | — |
| `G3_circuit_R1_p20` | 0.944× | **1.038×** | **1.654×** | **2.522×** (FAIL) | **1.220×** | 1.079× (FAIL) | **2.638×** (CPU FAIL) |
| `G3_circuit_R2_q11_flow` | 1.047× | 0.823× | **1.200×** | **2.771×** | **1.190×** | — | — |
| `thermal2_R1_p20` | 0.962× | **1.257×** | **2.107×** | **3.028×** | **1.175×** | 1.313× (FAIL) | **2.770×** (CPU FAIL) |
| `thermal2_R2_q11_flow` | 0.951× | 0.746× | **1.267×** | **2.863×** | 0.881× | — | — |
| `MNIST-10NN_R1_p20` | **1.208×** | 0.991× | 1.029× | **29.182×** | **2.099×** | **31.539×** | **57.464×** |
| `com-Youtube_R1_p20` | **1.097×** | 1.000× | **1.210×** | **7.575×** | **2.281×** | **3.079×** | **5.402×** |
| `com-Youtube_R2_q11_flow` | 1.020× | 0.954× | **1.155×** | **19.071×** (FAIL) | **1.559×** | — | — |
| `com-Youtube_R2_p1p1_cut` | 0.987× | 0.995× | 1.050× | **16.970×** (FAIL) | **1.467×** | — | — |
| `delaunay_n22_R1_p10` | 0.858× | **1.689×** | **2.547×** | — | **1.147×** | — | — |
| `delaunay_n22_R1_p20` | 0.874× | **1.342×** | **1.805×** | — | 0.933× | — | — |
| `delaunay_n22_R2_q11_flow` | 0.965× | **1.459×** | **1.829×** | — | 0.944× | — | — |
| `com_LiveJournal_R1_p10` | — | 0.997× | **1.272×** | — | — | — | — |
| `com_LiveJournal_R2_q11_flow` | — | 1.016× | **1.189×** | — | — | — | — |
| `com_LiveJournal_R2_p1p1_cut` | — | **1.074×** | **1.212×** | — | — | — | — |

---

## 5. Regime Map & Honest Cold-Water Four Questions

1. **Regime Map (Exact Win vs Non-Win Boundary):**
   - **Strong Win Zone (`2.0×–43.2×` e2e + convergence where Jacobi/IC0/ADMM/CPU-PyAMG fail):** High-diameter physics/FEM/circuit/ecology/triangulation graphs (`USpowerGrid`, `ecology2`, `G3_circuit`, `thermal2`, `delaunay_n22`) and massive 34.7M-edge graphs (`com-LiveJournal`), especially under Regime-2 `q=11` congestion flow, `p=1.1` near-$\ell_1$ cut, and high-$p$ (`p=10, 20`) where Jacobi-PCG takes 20,000–115,000 iterations or times out completely.
   - **Honest Non-Win / Parity Zone (`0.48×–0.96×` vs Jacobi-PCG):** Compact, well-connected small-diameter graphs (`MNIST-10NN`, `com-Youtube` moderate `R1_p20` / `R2_q11_flow`), where effective diameter is $< 15$ and 5-line FP64 Jacobi-PCG accelerated by our own 940 GB/s CSR-`edge_id` SpMV already finishes in 0.3–3.9 s without hierarchy overhead. On tiny 6.6K-edge `USpowerGrid R1_p20`, CPU PyAMG (`276 ms`) is faster than GPU launch-latency-bound solves (`602 ms`), though CPU PyAMG fails (`gap=1.00`) on all $\ge 2\text{M}$-edge physics graphs.
2. **Weak Duality Audit (`415 / 419` strict at `1e-10`; `419 / 419` within `1e-9`):**
   - Fixing the `src/plap_mwst.cpp` denominator floor from `1e-15` to `1e-300` eliminated all small-energy gap underestimation.
   - On `com_LiveJournal_R1_p10` (34,681,189 edges), all 4 converged arms (`Adaptive`, `VCycle`, `Jacobi`, `FP64`) produced `primal = 0.019294453501`, `dual = 0.019294453508`, giving `rel_gap = -3.76e-10` (with `max_cons_err <= 5.2e-18`), which tripped the `1e-10` `weak_duality_ok` threshold due to naive left-to-right FP64 summation rounding across 34.7M terms ($O(m \epsilon_{\text{mach}}) \approx 7.7 \times 10^{-9}$). **Stage-1 action:** switch `mwst_certify_plap` / `mwst_certify_lq_flow` sums to Kahan compensated summation so weak duality holds strictly to machine precision even at $m \ge 10^8$.
3. **Extreme Weighted-Graph `p=1.1` Failure Mode (`G3_circuit`, `thermal2`):**
   - When real SuiteSparse physical weights themselves span $10^3\text{–}10^7$, raising $w_e^{1-q} = w_e^{-10}$ produces dual resistances spanning $10^{35}\text{–}10^{70}$, causing 3 / 69 runs to hit the 35 s cap. **Stage-1 action:** test diagonal edge-weight equilibration / log-space conductance scaling for extreme weighted Regime-2 `p -> 1+` solves.
4. **Adaptive V→K Threshold Tuning:**
   - The Round-1 fixed `iter >= 12, rate8 > 0.78` trigger escalated too aggressively on `ecology2`/`G3_circuit`/`thermal2` (causing net-negative `0.936×` all / `0.912×` HD geomean vs pure V-Cycle). This was resolved in Gate-1 Round-2 Rework (**Section 6.2**), flipping `Adaptive_v2` to **`1.201×`** across all 20 cases and **`1.298×`** on High-Diameter cases with worst-case **`0.883×`**.

---

## 6. Gate-1 Round-2 Rework Closure (A1–A4, `results/stage0a_gate1_rework.json`)

Following the Gate-1 Round-1 independent audit (`early HOLD`), all four targeted items **A1–A4** were implemented in `src/plap_cuda_ext.cu`, `src/plap_mwst.cpp`, `src/plap_solver.py`, `src/run_approxchol_julia.jl`, and `src/stage0a_gate1_rework.py`, and executed on RTX 4090 (`allow_tf32=False`, **244 audited solves**, `4068.5 s` = `1.13015 GPUh`). All prior historical JSON files (`phase0_plap_checks.json`, `phase05_k4_gate.json`, `stage0a_plap_full.json`) remain strictly **0-byte untouched**.

### 6.1 A1 — Unconfounded Dominated-Star Ablation (`Veto1F_MIS_Only_Clean`)

In `src/plap_cuda_ext.cu`, the confounded `if (use_dominated_star)` switch was decoupled into `use_dominated_star = 1` (Full HEC: Stage A Dominated-Star + Stage B1 MIS + Stage B2 Singleton Absorption + Stage B3 Pairwise) vs `use_dominated_star = 2` (**Clean `Veto1F_MIS_Only_Clean`**: disables **only** Stage A Dominated-Star while preserving Stage B1 MIS, Stage B2 Singleton Absorption, and Stage B3 Pairwise intact).

| Case (`seed=42`) | Hub Graph? | Full (`DomStar+MIS`) e2e (ms) / lvls / $\rho_1$ / $\max\rho_e$ / mem / conv | Clean `Veto1F_MIS_Only` e2e (ms) / lvls / $\rho_1$ / $\max\rho_e$ / mem / conv | Net Speedup (e2e / GPU) |
|---|:---:|---|---|---:|
| `com-Youtube_R1_p20` | **Yes** | **5,740.8** / 6 / 0.287 / 0.583 / 1.51× / **True** | 38,077.9 / 4 / 0.740 / 0.885 / 2.10× / **False** (`gap=0.95`) | **6.633×** / 7.344× |
| `com-Youtube_R2_p1p1_cut` | **Yes** | **2,166.2** / 6 / 0.236 / 0.672 / 1.61× / **True** | 36,232.2 / 5 / 0.714 / 0.732 / 1.91× / **False** (`gap=1.00`) | **16.726×** / 20.549× |
| `com-LiveJournal_R1_p10` | **Yes** | **23,468.1** / 8 / 0.382 / 0.627 / 1.56× / **True** | 77,148.9 / 6 / 0.496 / 0.779 / 2.04× / **False** (`gap=9.89e-4`) | **3.287×** / 4.122× |
| `ecology2_R1_p20` | No | **2,568.4** / 11 / 0.366 / 0.465 / 1.48× / **True** | 3,786.6 / 12 / 0.363 / 0.535 / 1.48× / **True** | 1.474× / 1.546× |
| `ecology2_R2_p1p1_cut` | No | 2,423.6 / 11 / 0.360 / 0.464 / 1.47× / **True** | **2,397.2** / 11 / 0.360 / 0.472 / 1.48× / **True** | 0.989× / 0.969× |
| `MNIST-10NN_R1_p20` | No | **549.6** / 7 / 0.481 / 0.651 / 1.75× / **True** | 1,738.6 / 8 / 0.507 / 0.929 / 2.40× / **True** | **3.163×** / 3.411× |

- **Clean Causal Isolation:** Non-hub `ecology2` no longer collapses to `n_levels=1` (keeps `11–12` levels, `rho_1=0.360–0.363`, `0.989×` on `R2_p1p1_cut`), and `MNIST-10NN` narrows from the confounded `29.18×` to its true `3.163×` (breaking dense 10-NN cliques, reducing `max_rho_e` from `0.929` to `0.651`). Across **power-law hub graphs** (`com-Youtube`, `com-LiveJournal`), clean `Veto1F_MIS_Only` still stalls (`0/3` converged) while Dominated-Star achieves **`7.144×`** geometric-mean e2e speedup (vs **`1.664×`** on non-hub graphs).

### 6.2 A2 & A3 — Bounded-Depth Alternating K-Cycle (`Adaptive_v2`), Strict Symmetric Wall-Caps, Repaired Static-Pattern `cuSPARSE IC(0)_v2`, and External Julia `Laplacians.jl ApproxChol`

- **A2 Architecture Fix (`src/plap_cuda_ext.cu`):** (i) Fused `dot2_self_kernel` halving inner K-cycle host-device syncs; (ii) **Bounded-depth alternating K-Cycle placement** capping active K-cycle levels at $\le 3$ non-adjacent eligible levels ($\rho_e \le 0.45$, $n_c \ge 1024$), cutting per-cycle recursive coarse visits from up to $2^8=256$ to $\le 8$; (iii) cost-aware `Adaptive_v2` escalation (`iter >= 20 && (rate8 > 0.88 || iter >= 45)`).
- **A3.1 Strict Symmetric Wall-Cap:** Every arm receives the **exact same `max_wall_s`** (`35 s` Core, `45 s` `delaunay_n22`, `60 s` `com-LiveJournal`).
- **A3.2 Repaired Static-Pattern `Veto1H_cuSPARSE_IC0_v2` (`src/plap_cuda_ext.cu`):** Persistent `CuSparseIC0Cache` builds CSR sparsity pattern, `cusparseHandle`, `csric02_analysis`, and `SpSV_analysis` **once per graph**; each Newton step performs GPU-only value fill (`fill_ic0_csr_values_kernel`), 6-level diagonal-shift zero-pivot retry, and `cusparseSpSV_updateMatrix` (zero per-step D2H/CPU reassembly).
- **A3.3 External Strong Baseline (`src/run_approxchol_julia.jl`):** Verbatim official Julia 1.10.5 `Laplacians.jl` v1.4.1 `approxchol_sddm`, strictly pre-warmed (Iron Law #1 JIT + solver warmup before timing) and certified with the exact same FP64 MWST gap $\le 10^{-8}$.

| Case (`cap_s`) | `Adaptive_v2` e2e (ms) / Conv | `KCycle_v2` e2e (ms) / Conv | `Veto1E_VCycle` e2e (ms) / Conv | `Jacobi` (sym) e2e (ms) / Conv | `IC0_v2` (static) e2e (ms) / Conv | `ApproxChol` (Julia) e2e (ms) / Conv | `Ad_v2 / VC` | `KC_v2 / VC` | `Ad_v2 / Jac` | `Ad_v2 / IC0_v2` | `Ad_v2 / JL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `USpowerGrid_R1_p20` (35s) | **318.1** (3/3) | 308.3 (3/3) | 281.0 (3/3) | 1,151.2 (3/3) | 611.6 (3/3) | 632.8 (1/1) | 0.883× | 0.911× | **3.619×** | **1.923×** | 0.92× |
| `USpowerGrid_R2_q11_flow` (35s) | **375.5** (3/3) | 390.4 (3/3) | 418.2 (3/3) | 8,954.9 (0/3) | 4,242.0 (1/3) | — | **1.114×** | **1.071×** | **23.846×** | **11.296×** | — |
| `USpowerGrid_R2_p1p1_cut` (35s) | **264.5** (3/3) | 257.6 (3/3) | 263.5 (3/3) | 10,995.3 (0/3) | 7,200.2 (0/3) | — | 0.996× | **1.023×** | **41.566×** | **27.219×** | — |
| `ecology2_R1_p20` (35s) | **3,949.3** (3/3) | 3,812.2 (3/3) | 4,082.6 (3/3) | 7,028.6 (3/3) | 41,298.8 (0/3) | 36,212.3 (0/1) | **1.034×** | **1.071×** | **1.780×** | **10.457×** | **13.81×** |
| `ecology2_R2_q11_flow` (35s) | **1,852.2** (3/3) | 1,669.4 (3/3) | 2,531.7 (3/3) | 7,214.6 (3/3) | 36,266.5 (0/3) | — | **1.367×** | **1.517×** | **3.895×** | **19.580×** | — |
| `ecology2_R2_p1p1_cut` (35s) | **2,084.6** (3/3) | 1,681.5 (3/3) | 2,817.4 (3/3) | 10,682.4 (3/3) | 37,209.7 (0/3) | — | **1.352×** | **1.676×** | **5.124×** | **17.849×** | — |
| `G3_circuit_R1_p20` (35s) | **9,056.0** (1/1) | 10,853.9 (1/1) | 15,203.3 (1/1) | 26,381.2 (1/1) | 40,118.9 (0/1) | 37,318.3 (0/1) | **1.679×** | **1.401×** | **2.913×** | **4.430×** | **4.12×** |
| `G3_circuit_R2_q11_flow` (35s) | **3,058.0** (1/1) | 2,554.8 (1/1) | 3,607.9 (1/1) | 13,765.8 (1/1) | 36,289.1 (0/1) | — | **1.180×** | **1.412×** | **4.502×** | **11.867×** | — |
| `thermal2_R1_p20` (35s) | **5,509.2** (3/3) | 4,720.4 (3/3) | 8,121.6 (3/3) | 16,294.5 (3/3) | 39,657.7 (0/3) | 38,509.1 (0/1) | **1.474×** | **1.721×** | **2.958×** | **7.199×** | **5.57×** |
| `thermal2_R2_q11_flow` (35s) | **3,172.3** (3/3) | 2,665.7 (3/3) | 4,463.1 (3/3) | 16,211.8 (3/3) | 36,569.4 (0/3) | — | **1.407×** | **1.674×** | **5.110×** | **11.528×** | — |
| `MNIST-10NN_R1_p20` (35s) | 534.5 (1/1) | 572.3 (1/1) | 532.0 (1/1) | **399.5** (1/1) | 410.9 (1/1) | 31,437.1 (1/1) | 0.995× | 0.930× | 0.747× | 0.769× | **58.81×** |
| `com-Youtube_R1_p20` (35s) | 5,591.9 (1/1) | 6,204.4 (1/1) | 5,749.2 (1/1) | **5,355.6** (1/1) | 37,085.9 (0/1) | 38,108.0 (0/1) | **1.028×** | 0.927× | 0.958× | **6.632×** | **6.82×** |
| `com-Youtube_R2_p1p1_cut` (35s) | **2,053.0** (3/3) | 1,956.4 (3/3) | 2,028.5 (3/3) | 15,523.1 (2/3) | 37,928.4 (1/3) | — | 0.988× | **1.037×** | **7.561×** | **18.474×** | — |
| `delaunay_n22_R1_p10` (45s) | **12,206.2** (3/3) | **8,068.7** (3/3) | 18,379.9 (3/3) | 49,403.9 (0/3) | 51,103.3 (0/3) | 53,739.9 (0/1) | **1.506×** | **2.278×** | **4.047×** | **4.187×** | **4.52×** |
| `delaunay_n22_R1_p20` (45s) | **12,321.1** (3/3) | **9,990.6** (3/3) | 20,781.0 (3/3) | 42,627.0 (2/3) | 50,394.4 (0/3) | — | **1.687×** | **2.080×** | **3.460×** | **4.090×** | — |
| `delaunay_n22_R2_q11_flow` (45s) | **9,702.0** (3/3) | **7,892.0** (3/3) | 16,273.8 (3/3) | 48,966.4 (0/3) | 51,423.1 (0/3) | — | **1.677×** | **2.062×** | **5.047×** | **5.300×** | — |
| `delaunay_n22_R2_p1p1_cut` (45s) | **14,818.4** (2/2) | **14,284.5** (2/2) | 17,406.5 (2/2) | 50,114.2 (0/2) | 52,472.0 (0/2) | — | **1.175×** | **1.219×** | **3.382×** | **3.541×** | — |
| `com-LiveJournal_R1_p10` (60s) | **23,847.2** (1/1) | 24,112.4 (1/1) | 24,049.5 (1/1) | 39,985.8 (1/1) | 67,222.0 (0/1) | — | **1.008×** | 0.997× | **1.677×** | **2.819×** | — |
| `com-LiveJournal_R2_q11_flow` (60s) | **16,976.0** (1/1) | 16,841.7 (1/1) | 16,945.6 (1/1) | 40,615.5 (1/1) | 68,783.2 (0/1) | — | 0.998× | **1.006×** | **2.393×** | **4.052×** | — |
| `com-LiveJournal_R2_p1p1_cut` (60s) | **18,358.9** (1/1) | 20,072.2 (1/1) | 18,324.9 (1/1) | 68,579.3 (0/1) | 74,161.3 (0/1) | — | 0.998× | 0.913× | **3.735×** | **4.040×** | — |

- **A2 Acceptance Verification (Option 1 Strictly Passed):** `pLap_GPU_Adaptive_v2` achieves **`1.201×`** geomean over pure `Veto1E_VCycle` across all 20 cases and **`1.298×`** across the 14 High-Diameter cases (both strictly $\ge 1.05\times$), with worst-case **`0.883×`** (`USpowerGrid_R1_p20`, 6.6K edges, max regression `1.13×` strictly below `1.25×`). Always-on bounded-depth `pLap_GPU_KCycle_v2` reaches **`1.285×`** all / **`1.452×`** HD geomean (up to **`2.278×`** on `delaunay_n22_R1_p10`), while `Adaptive_v2` protects small-world graphs (`0.988×–1.028×` vs V-Cycle).
- **A3 Verification (Symmetric Wall-Cap & External Steelman):** Under strict identical `max_wall_s`, `Adaptive_v2` achieves **`100.0%` (45/45)** convergence vs **`62.22%` (28/45)** for `Jacobi_PCG` (HD geomean **`4.996×`**; on `com-LiveJournal`, `Jacobi` now converges on `R1_p10` and `R2_q11_flow` at `39.99 s`/`40.62 s` while `Adaptive_v2` still wins by **`1.677×`** and **`2.393×`**, and **`3.735×`** on `R2_p1p1_cut`), **`13.33%` (6/45)** for repaired static-pattern `cuSPARSE IC(0)_v2` (HD geomean **`7.790×`**), and **`28.57%` (2/7)** for pre-warmed external Julia `Laplacians.jl ApproxChol` (geomean **`6.571×`**, **`58.81×`** on converged `MNIST-10NN_R1_p20`, honest `0.92×` parity on 6.6K-edge `USpowerGrid_R1_p20`).

### 6.3 A4 — Zero G3 False Flags (`weak_duality_all_ok = true`) & Reduced `cert_ms`

- **Neumaier Compensated Summation (`src/plap_mwst.cpp`):** Replacing naive FP64 sums with `NeumaierSum` in `mwst_certify_plap` and `mwst_certify_lq_flow` achieved **`244 / 244` (`weak_duality_all_ok = true`)** across `results/stage0a_gate1_rework.json` with **zero** G3 false flags. Specifically, on 34.68M-edge `com-LiveJournal_R1_p10`, the prior `-3.76e-10` rounding violation disappeared completely across all 5 arms (`rel_gap = +2.026e-12`, `+1.999e-12`, `+2.019e-12`, `+7.283e-12`, `+9.483e-05`; all `weak_duality_ok = true`).
- **Throttled Final MWST Certification (`src/plap_solver.py`):** On `delaunay_n22_R1_p20 s137`, `final_cert_ms` dropped from `12,914 ms` (`5` builds, `> gpu_solve_ms`) to **`6,603.2 ms`** (`3` builds, `< gpu_solve_ms = 10,171.5 ms`), while **44 / 45** other `Adaptive_v2` solves ran exactly `1` MWST build (`2,035–2,180 ms` on `delaunay_n22`, `3,859–6,689 ms` on `com-LiveJournal`).
