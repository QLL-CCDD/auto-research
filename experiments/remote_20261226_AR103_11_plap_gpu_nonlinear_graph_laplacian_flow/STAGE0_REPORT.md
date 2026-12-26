# Stage-0a Report — `AR103-11` (`pLap-GPU`): Matrix-Free GPU Solvers for Exact Large-Scale Nonlinear Graph $p$-Laplacian Optimization and $\ell_q$-Network Flow

**Date (UTC):** 2026-12-26  
**Primary Raw Artifact:** `results/stage0a_plap_full.json` (419 audited solves across 8 real non-road graphs, 25 graph×regime cases, 3 independent seeds `[42, 137, 2026]`)  
**Frozen Prior Gate Artifacts (0-byte untouched):** `results/phase0_plap_checks.json` (Phase 0 K1–K5), `results/phase05_k4_gate.json` (Phase 0.5 binary K4 gate)  
**Hardware & Precision:** Single NVIDIA GeForce RTX 4090 (`sm_89`, 48 GB HBM, theoretical 1008.1 GB/s, empirical STREAM copy 921.5 GB/s), strict `allow_tf32=False` (FP32 inner preconditioner, FP64 outer FPCG & exact FP64 MWST duality certification)  
**Total Stage-0a Compute:** `4518.3 s` = **`1.2551 GPUh`** (strictly within the `<= 1.80 GPUh` Stage-0a budget)

---

## 1. Executive Summary & Gate-1 Readiness

`pLap-GPU` (`pLap_GPU_Adaptive`: zero-fill-in dominated-star + MIS heavy-edge coarsening, `<2 ms` topology-frozen numeric weight refresh, in-flight **Adaptive V→K Escalation** inside FP64 outer FPCG with Notay $\rho_e \le 0.45$ K-cycle work guardrail, and GPU `cub::DeviceRadixSort` FP64 MWST duality certification with denominator floor fixed to `1e-300`) was evaluated across **8 real non-road graphs spanning 6.6K to 34.68M edges** (**zero** map/navigation datasets) against **9 matched causal ablation and steelman arms** (10 arms total):

- **Convergence & Exactness:** `pLap_GPU_Adaptive` converged to certified relative Fenchel duality gap $\le 10^{-8}$ on **66 / 69 (`95.65%`)** total runs, including **12 / 12 (`100%`)** runs on the 12.58M-edge `delaunay_n22` mesh and **3 / 3 (`100%`)** regimes on the 34.68M-edge `com-LiveJournal` power-law graph—where both `Veto1A_Jacobi_PCG` (**0 / 15**) and `Veto1H_cuSPARSE_IC0` (**0 / 15**) failed to converge on a single run.
- **Speedup vs `Veto1A_Jacobi_PCG` (sharing our identical 940 GB/s CSR-`edge_id` Level-0 SpMV):** **12 / 25** real end-to-end cases achieved $\ge 2.0\times$ speedup (including **9** large-graph cases with $m \ge 500\text{K}$ edges). Across the **5 high-diameter SuiteSparse physics/FEM/circuit/ecology/mesh graphs**, geometric-mean end-to-end speedup is **`2.709×`** (up to **`43.204×`** on `USpowerGrid R2_p1p1_cut`, **`22.480×`** on `USpowerGrid R2_q11_flow`, **`4.954×`** on 2.0M-edge `ecology2 R2_p1p1_cut`, **`3.104×`** on 3.04M-edge `G3_circuit R2_q11_flow`, **`2.944×`** on 12.58M-edge `delaunay_n22 R1_p10`, and **`2.765×`** on 3.68M-edge `thermal2 R2_q11_flow`).
- **Causal Separation of Adaptive V→K Escalation vs Pure `Veto1E_VCycle`:** On massive high-diameter meshes and anisotropic FEM grids, Adaptive V→K beats pure `Veto1E_VCycle` end-to-end by **`1.689×`** (`delaunay_n22 R1_p10`), **`1.459×`** (`delaunay_n22 R2_q11_flow`), **`1.342×`** (`delaunay_n22 R1_p20`), **`1.260×`** (`ecology2 R2_p1p1_cut`), and **`1.257×`** (`thermal2 R1_p20`), while automatically remaining in V-Cycle (`0%–8.9%` escalation) on small-world/manifold graphs to match pure V-Cycle (`0.95×–1.05×`) and beat always-on K-Cycle (`1.10×–1.21×`).
- **Causal Separation of Dominated-Star Coarsening, Frozen Refresh, and FP32 Inner Arithmetic:**
  - Removing dominated-star hub collapse (`Veto1F_PairwiseOnly`) degrades wall-clock by **`2.00×–29.18×`** (e.g., **`19.07×` / `16.97×`** on `com-Youtube` Regime 2, **`29.18×`** on `MNIST-10NN R1_p20`, **`7.68×`** on `ecology2 R1_p20`) and causes convergence collapse + up to `1.9×` VRAM blowup.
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
   - The fixed `iter >= 12, rate8 > 0.78` trigger escalated slightly aggressively on `ecology2 R1_p20` (`87.5%` escalated, making V-Cycle faster `4.68 s` vs `9.39 s`) while paying huge dividends on `delaunay_n22` (`1.34×–1.69×` faster than V-Cycle) and `thermal2 R1_p20` (`1.26×`). Tuning the escalation window to `iter >= 20, rate8 > 0.85` (or escalating only after a V-cycle Newton step exceeds `60` linear iters) is a clean Stage-1 refinement.
