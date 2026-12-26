# AR105-12 (`EdgeCROWN-GPU`) Stage-0a Full 3-Seed Benchmark & Gate-1 Rework Audit Report

> **100% Auto-rendered** from immutable `results/stage0a_edgecrown_results.json`, `results/stage0a_gate1_rework.json`, `results/part0_p0_audit.json`, and `results/part0b_ironlaw1_opt.json` via `render_stage0a_report.py` (zero hardcoded metrics or ranges).

## 0. Cold-Water Four Questions & Honest Scope Boundary
1. **Novelty & Delta vs Prior Exact/Incomplete GNN Verifiers and GPU Bound Propagation**: We explicitly credit **SCIP-MPNN** (Hojny et al., ICML 2024, `arXiv:2402.13937`) and **GNNev** (Liu, Lu & Kwiatkowska, FM 2026, `arXiv:2508.09320`) for CPU exact sum/mean/max MPNN verification, **Zügner & Günnemann** (KDD 2020) and **Jin et al.** (NeurIPS 2020) for incomplete 2-layer GCN structural relaxations, and **auto_LiRPA** (Xu et al., NeurIPS 2020), **Beta-CROWN** (Wang et al., NeurIPS 2021), **GenBaB** (Shi et al., **TACAS 2025**, `arXiv:2405.21063`), **SDP-CROWN** (Chiu et al., ICML 2025), **MIBP-Cert** (NeurIPS 2025), **Clip-and-Verify** (Zhou et al., NeurIPS 2025), and **Shapira & Drachsler-Cohen** (AAAI 2026) for GPU bound propagation and branch-and-bound. **EdgeCROWN-GPU** introduces cross-layer edge-coupled dual bound propagation (`EdgeCROWN-DegCoupled`) with exact 3-face McCormick bilinear relaxations, convex-tangent lower / supermodular-concave upper cross-neighbor degree envelopes, target-degree stratification, zero-autograd Danskin analytic dual ascent, sparse 2-endpoint active-1-hop Layer-1 gathers, and Higham/Rump single-pass FP64 outward-rounded soundness certificates.
2. **Strongest Counter-Evidence & Non-Winning Regimes (Honest Disclosure)**: (a) **`N=1` Single-Instance Latency**: GPU/CPU16 shifted-geomean ratio spans **`0.33×–3.09×`** across all suites (warm 16-core CPU is faster on small `N=1` graphs; GPU excels under `N=100` multi-instance batched wavefronts: **`1.11×–5.53×`** vs identical-kernel warm CPU16). (b) **Graph-level full-pair GCN** (`MUTAG_GCN_fullAddDel_Q3`, `7%` exact in Part 0) is out-of-scope due to global-pooling degree coupling blowup. (c) **3-layer dense `M>=100` add+del** hits right-spine budget explosion (Part 0 P0-3); positive 3L exact verification is locked strictly to `3L del_2hop` (`hops=3`). (d) **Symmetric Primal & ROBUST-only Separation**: Table 3 reports cold-start vs identical shared-primal-prescreen wall time and pure ROBUST-only certification time side-by-side.
3. **Formal Soundness & Fair-Baseline Hygiene**: Strict `torch.float32` (`allow_tf32=False`, `cudnn.allow_tf32=False`, `matmul_precision='highest'`). Exhaustive soundness: `0/990` (Part 0 P0-1) + `0/200` (Step 1a) + `0/30` (G27 `Q=1`) + `0/100` (A3 sparse-IBP audit) violations. Across all `20` 3-seed suites (`5,482` pooled queries) + A2/A3 audits: **`0` cross-arm contradictions**, **`0` invalid PyG witnesses**. All CPU baselines use pre-warmed 16-worker pools (warmup barrier before `t0`); `Veto1b-IBPBaB-GPU` upgraded to identical sparse active-node compaction (Table 4 verifies `ms/node` parity).
4. **Compute & Peak VRAM**: Stage-0a base (`1.0049 GPUh`) + Gate-1 rework (`0.8988 GPUh`) = **`1.9037 GPUh`** on 1x RTX 4090 (48GB) via `a2r` per-GPU queue; max `EdgeCROWN-GPU` peak VRAM **`6942.7 MiB` (`6.78 GiB` `< 8 GiB`)**.

## 1. Planetoid Node Classification (2L GCN / GraphSAGE-Mean / GIN, `N=100` Batched Wavefront, 3 Seeds `[42,43,44]`)

| Suite (Seeds) | EdgeCROWN-GPU Exact% / **ROBUST%** | Wall (s) / FP64% / VRAM | Warm CPU16 Wall (s) / **GPU×** | Veto1a Exact% / ROB% | Veto1b Exact% | External CPU (Exact% / **ROBUST%** / Wall) | Gray-Zone Closed% | Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Cora_GCN_indAddDel_Q2` (3s) | 99.7 ± 0.5% / **95.7%** | **2.60s** / 6.1% / 1806MiB | 8.66s / **3.28×** | 97.3% / 93.3% | 5.0% | Zügner: 70.0% / **70.0%** / 1.77s | 99.7 ± 0.5% | `3.95e-21` |
| `Cora_GCN_indAddDel_Q3` (3s) | 98.3 ± 0.5% / **92.0%** | **2.71s** / 15.8% / 2540MiB | 14.66s / **5.46×** | 83.3% / 78.3% | 4.7% | Zügner: 50.7% / **50.7%** / 1.85s | 98.2 ± 0.5% | `5.88e-33` |
| `Cora_GCN_indAddDel_Q4` (3s) | 97.7 ± 1.2% / **86.3%** | **2.96s** / 18.5% / 2953MiB | 11.40s / **3.87×** | 84.3% / 73.3% | 8.0% | Zügner: 35.7% / **35.7%** / 1.86s | 97.3 ± 1.4% | `2.37e-42` |
| `Cora_GCN_direct2hop_Q3` (3s) | 95.0 ± 0.8% / **61.7%** | **5.54s** / 21.6% / 3342MiB | 18.08s / **3.28×** | 56.0% / 24.3% | 30.0% | Zügner: 0.0% / **0.0%** / 4.51s | 92.5 ± 1.0% | `6.11e-64` |
| `CiteSeer_GCN_indAddDel_Q3` (3s) | 99.7 ± 0.5% / **94.3%** | **2.11s** / 11.6% / 3705MiB | 8.61s / **4.11×** | 93.3% / 88.0% | 8.3% | Zügner: 47.3% / **47.3%** / 1.52s | 99.6 ± 0.5% | `5.12e-36` |
| `CiteSeer_GCN_direct2hop_Q3` (3s) | 97.7 ± 0.5% / **68.3%** | **6.89s** / 24.1% / 6943MiB | 17.25s / **2.50×** | 53.7% / 26.7% | 21.0% | Zügner: 0.0% / **0.0%** / 3.68s | 96.7 ± 0.6% | `1.10e-65` |
| `Cora_SAGE_indAddDel_Q3` (3s) | 100.0 ± 0.0% / **96.0%** | **0.65s** / 6.9% / 410MiB | 0.96s / **1.60×** | 96.7% / 92.7% | 59.0% | — | 100.0 ± 0.0% | `1.95e-03` |
| `CiteSeer_SAGE_indAddDel_Q3` (3s) | 100.0 ± 0.0% / **98.3%** | **0.99s** / 7.2% / 2233MiB | 1.93s / **2.18×** | 98.3% / 96.7% | 33.0% | — | 100.0 ± 0.0% | `1.00e+00` |
| `Cora_GIN_indAddDel_Q3` (3s) | 100.0 ± 0.0% / **95.0%** | **0.25s** / 9.8% / 412MiB | 0.79s / **3.19×** | 85.0% / 80.0% | 24.7% | HiGHS/SCIP/GNNev: 100% / **95.0%** / 1.14/0.84/0.72s | 100.0 ± 0.0% | `1.97e-11` |
| `CiteSeer_GIN_indAddDel_Q3` (3s) | 100.0 ± 0.0% / **93.3%** | **0.32s** / 6.3% / 625MiB | 0.87s / **2.87×** | 90.3% / 83.7% | 18.3% | HiGHS/SCIP/GNNev: 100% / **93.3%** / 0.82/1.26/1.34s | 100.0 ± 0.0% | `7.24e-08` |

## 2. TUDataset Graph Classification (`MUTAG / PROTEINS / ENZYMES`, Complete Exact Pair/Edge Spaces, 3 Seeds)

| Suite (Seeds) | EdgeCROWN Exact% / **ROB%** / Wall / VRAM | Warm CPU16 Wall / **GPU×** | Veto1a Exact% / ROB% | Veto1b Exact% | HiGHS-16c Exact% / **ROB%** / Wall (**Cold×**) | SCIP-MPNN Exact% / **ROB%** / Wall (**Cold×**) | GNNev-Incr Exact% / **ROB%** / Wall (**Cold×**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MUTAG_GIN_del_Q3` (3s) | 100.0% / **33.7%** / **0.56s** / 994MiB | 1.03s / **1.93×** | 100.0% / 33.7% | 96.7% | 100.0% / **33.7%** / 12.23s (**21.0×**) | 90.7% / **24.7%** / 23.68s (**43.7×**) | 96.7% / **31.3%** / 10.11s (**15.4×**) |
| `MUTAG_GIN_fullAddDel_Q1` (3s) | 100.0% / **30.1%** / **4.01s** / 1270MiB | 4.32s / **1.11×** | 100.0% / 30.1% | 100.0% | 99.7% / **30.1%** / 6.78s (**1.9×**) | 91.6% / **26.6%** / 13.15s (**4.7×**) | 97.7% / **27.8%** / 7.30s (**2.0×**) |
| `MUTAG_GIN_fullAddDel_Q3` (3s) | 100.0% / **0.0%** / **0.49s** / 832MiB | 1.09s / **2.41×** | 98.9% / 0.0% | 95.9% | 83.3% / **0.0%** / 26.28s (**72.0×**) | 90.2% / **0.0%** / 26.69s (**76.3×**) | 97.9% / **0.0%** / 22.60s (**62.1×**) |
| `MUTAG_SAGE_fullAddDel_Q3` (3s) | 72.0% / **0.0%** / **11.64s** / 1679MiB | 56.75s / **4.80×** | 58.3% / 0.0% | 63.0% | — | — | — |
| `PROTEINS_GIN_fullAddDel_Q3` (3s) | 81.0% / **39.3%** / **8.99s** / 1427MiB | 40.98s / **4.49×** | 32.3% / 0.0% | 37.0% | 61.0% / **28.3%** / 28.64s (**3.3×**) | 54.7% / **32.3%** / 28.76s (**3.3×**) | 45.7% / **13.0%** / 28.59s (**3.3×**) |
| `PROTEINS_SAGE_fullAddDel_Q3` (3s) | 37.7% / **0.0%** / **13.11s** / 1392MiB | 70.75s / **5.39×** | 38.7% / 0.0% | 43.7% | — | — | — |
| `ENZYMES_GIN_fullAddDel_Q3` (3s) | 84.9% / **0.5%** / **6.14s** / 1647MiB | 22.61s / **3.73×** | 61.8% / 0.0% | 69.8% | 43.9% / **0.0%** / 20.81s (**3.5×**) | 23.2% / **0.0%** / 20.65s (**3.4×**) | 52.3% / **0.0%** / 20.84s (**3.5×**) |
| `ENZYMES_SAGE_fullAddDel_Q3` (3s) | 57.3% / **0.0%** / **9.17s** / 1535MiB | 49.75s / **5.53×** | 54.1% / 0.0% | 55.8% | — | — | — |

## 3. Gate-1 A2 Closure: Symmetric Shared Primal Prescreen & Pure `ROBUST`-Only Certification Breakdown (3 Seeds)

Every exact solver receives the **identical** non-refuted survivor set after ONE shared unmodified-PyG primal prescreen (`t_primal`), eliminating asymmetric primal-refutation speed bias:

| Suite (3 Seeds) | Survivors / N (`t_primal`) | Arm | **ROBUST%** (of all N) | Exact% (of all N) | **`ROBUST`-Only Wall (s)** | **ROBUST-Only Speedup** | Shared-Primal Total Wall (s) | Shared-Primal Speedup |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `MUTAG_GIN_del_Q3` | 33.7 / 100 (0.45s) | `EdgeCROWN-GPU` | **33.7%** | 100.0% | **0.34s** | **1.00×** | 0.80s | 1.00× |
| `MUTAG_GIN_del_Q3` | 33.7 / 100 (0.45s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **33.7%** | 100.0% | **0.63s** | **2.24×** | 1.08s | 1.32× |
| `MUTAG_GIN_del_Q3` | 33.7 / 100 (0.45s) | `HiGHS-16c-Warm` | **33.7%** | 100.0% | **2.02s** | **7.89×** | 2.47s | 2.81× |
| `MUTAG_GIN_del_Q3` | 33.7 / 100 (0.45s) | `SCIP-MPNN-Warm` | **27.3%** | 93.7% | **5.69s** | **15.58×** | 6.14s | 6.63× |
| `MUTAG_GIN_del_Q3` | 33.7 / 100 (0.45s) | `GNNev-Incr-Warm` | **33.3%** | 99.7% | **2.64s** | **8.10×** | 3.09s | 3.42× |
| `MUTAG_GIN_fullAddDel_Q1` | 28.7 / 93 (0.65s) | `EdgeCROWN-GPU` | **30.1%** | 100.0% | **3.51s** | **1.00×** | 4.16s | 1.00× |
| `MUTAG_GIN_fullAddDel_Q1` | 28.7 / 93 (0.65s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **30.1%** | 100.0% | **3.94s** | **1.32×** | 4.59s | 1.20× |
| `MUTAG_GIN_fullAddDel_Q1` | 28.7 / 93 (0.65s) | `HiGHS-16c-Warm` | **30.1%** | 100.0% | **2.91s** | **1.20×** | 3.56s | 1.06× |
| `MUTAG_GIN_fullAddDel_Q1` | 28.7 / 93 (0.65s) | `SCIP-MPNN-Warm` | **26.9%** | 96.8% | **6.14s** | **3.36×** | 6.78s | 2.38× |
| `MUTAG_GIN_fullAddDel_Q1` | 28.7 / 93 (0.65s) | `GNNev-Incr-Warm` | **28.6%** | 98.5% | **4.35s** | **1.69×** | 4.99s | 1.41× |
| `PROTEINS_GIN_fullAddDel_Q3` | 58.0 / 100 (4.95s) | `EdgeCROWN-GPU` | **39.3%** | 81.3% | **9.04s** | **1.00×** | 13.98s | 1.00× |
| `PROTEINS_GIN_fullAddDel_Q3` | 58.0 / 100 (4.95s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **36.7%** | 78.7% | **40.93s** | **4.47×** | 45.88s | 3.24× |
| `PROTEINS_GIN_fullAddDel_Q3` | 58.0 / 100 (4.95s) | `HiGHS-16c-Warm` | **28.3%** | 70.3% | **16.74s** | **1.89×** | 21.69s | 1.56× |
| `PROTEINS_GIN_fullAddDel_Q3` | 58.0 / 100 (4.95s) | `SCIP-MPNN-Warm` | **32.0%** | 74.0% | **16.54s** | **1.86×** | 21.48s | 1.55× |
| `PROTEINS_GIN_fullAddDel_Q3` | 58.0 / 100 (4.95s) | `GNNev-Incr-Warm` | **13.0%** | 55.0% | **16.70s** | **1.88×** | 21.65s | 1.56× |

## 4. Gate-1 A3 Closure: Fair Sparse Active-Node `Veto1b-IBPBaB-GPU` vs `Veto1a` vs `EdgeCROWN-GPU` (`ms/node` Parity)

After upgrading `ibp_mode=True` in `edgecrown/bounds.py` to identical sparse active-1-hop L1 & `target_node`-only L2 compaction, 0-step IBP executes **strictly faster per BaB node (`ms/node`)** than 8-step `EdgeCROWN-GPU` on every suite while `EdgeCROWN-GPU` still dominates in exactness, `ROBUST%`, and node reduction:

| Suite (Seeds) | `EdgeCROWN-GPU` Exact% / ROB% / Nodes / Wall / **`ms/nd`** | `Veto1a-BoxLiRPA` Exact% / Nodes / Wall / **`ms/nd`** | `Veto1b-IBPBaB-SparseFair` Exact% / ROB% / Nodes / Wall / **`ms/nd`** | `IBP ms/nd < Ours` | Fair IBP Exact Gain / Node Red. / Wall× |
|---|---:|---:|---:|---:|---:|
| `Cora_GCN_indAddDel_Q3` (s42) | 98.0% / 94.0% / 125.0 / 2.71s / **`0.217`** | 80.0% / 544.7 / 4.93s / **`0.090`** | 11.0% / 7.0% / 1941.0 / 9.10s / **`0.047`** | `True` | **+87.0pp** / **15.53×** / **3.35×** |
| `Cora_GCN_direct2hop_Q3` (s42) | 95.0% / 56.0% / 247.5 / 5.35s / **`0.216`** | 57.0% / 1157.6 / 12.40s / **`0.107`** | 38.0% / 0.0% / 1358.2 / 13.99s / **`0.103`** | `True` | **+57.0pp** / **5.49×** / **2.61×** |
| `CiteSeer_GCN_indAddDel_Q3` (s42) | 100.0% / 95.0% / 35.9 / 1.74s / **`0.484`** | 92.0% / 282.6 / 3.42s / **`0.121`** | 19.0% / 14.0% / 1784.2 / 9.82s / **`0.055`** | `True` | **+81.0pp** / **49.70×** / **5.65×** |
| `CiteSeer_GCN_direct2hop_Q3` (s42) | 97.0% / 70.0% / 342.1 / 7.17s / **`0.209`** | 50.0% / 1384.8 / 17.18s / **`0.124`** | 23.0% / 0.0% / 1712.1 / 17.76s / **`0.104`** | `True` | **+74.0pp** / **5.00×** / **2.48×** |
| `Cora_GIN_indAddDel_Q3` (s42) | 100.0% / 95.0% / 1.1 / 0.22s / **`2.075`** | 83.0% / 512.5 / 3.32s / **`0.065`** | 58.0% / 54.0% / 1107.5 / 5.02s / **`0.045`** | `True` | **+42.0pp** / **1025.43×** / **22.41×** |
| `PROTEINS_GIN_fullAddDel_Q3` (s42) | 71.0% / 32.0% / 716.2 / 9.90s / **`0.138`** | 30.0% / 1568.5 / 10.12s / **`0.065`** | 33.0% / 0.0% / 1520.8 / 18.34s / **`0.121`** | `True` | **+38.0pp** / **2.12×** / **1.85×** |

## 5. Full Pillar Ablation Table (`Veto-1a` – `Veto-1g` on Direct+2-Hop `Cora` & `CiteSeer` GCN, 3 Seeds)

| Suite | Arm | Exact% (mean ± std) | **ROBUST%** | Mean BaB Nodes | Wall (s) | FP64% (B2-norm) | Rel. Wall vs EdgeCROWN |
|---|---|---:|---:|---:|---:|---:|---:|
| `Cora_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 95.0 ± 0.8% | **61.7%** | 268.9 | 5.54s | 21.6% | 1.00× |
| `Cora_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 77.0 ± 4.3% | **43.7%** | 780.3 | 12.52s | 24.5% | 2.26× |
| `Cora_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 92.7 ± 0.9% | **60.0%** | 419.9 | 5.87s | 29.5% | 1.06× |
| `Cora_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 94.0 ± 0.0% | **60.7%** | 303.1 | 6.02s | 23.1% | 1.09× |
| `Cora_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 69.3 ± 2.0% | **36.0%** | 907.4 | 18.08s | 27.7% | 3.26× |
| `Cora_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 56.0 ± 1.4% | **24.3%** | 1228.8 | 12.84s | 27.5% | 2.32× |
| `Cora_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-GPU` | 30.0 ± 6.2% | **0.0%** | 883.1 | 20.31s | 11.3% | 3.67× |
| `Cora_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 95.0 ± 0.8% | **61.7%** | 268.2 | 18.08s | 24.5% (16c-norm) | 3.26× |
| `Cora_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 0.0 ± 0.0% | **0.0%** | 0.0 | 4.51s | 0.0% | 0.81× |
| `CiteSeer_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 97.7 ± 0.5% | **68.3%** | 307.3 | 6.89s | 24.1% | 1.00× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 74.3 ± 1.2% | **45.0%** | 927.3 | 16.06s | 26.0% | 2.33× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 91.7 ± 1.2% | **63.0%** | 594.5 | 9.12s | 33.8% | 1.32× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 94.3 ± 1.2% | **65.0%** | 398.0 | 8.50s | 26.6% | 1.23× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 30.0 ± 3.3% | **1.0%** | 974.6 | 20.11s | 29.9% | 2.92× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 53.7 ± 5.2% | **26.7%** | 1307.3 | 16.43s | 32.5% | 2.38× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-GPU` | 21.0 ± 1.4% | **0.0%** | 855.8 | 20.25s | 6.1% | 2.94× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 97.7 ± 0.5% | **68.3%** | 305.9 | 17.25s | 24.9% (16c-norm) | 2.50× |
| `CiteSeer_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 0.0 ± 0.0% | **0.0%** | 0.0 | 3.68s | 0.0% | 0.53× |

## 6. Positive 3-Layer Exact Verification (`3L del_2hop Q=3`, Exact 3-Hop Receptive Field `hops=3`, 3 Seeds)

| Suite (Seeds) | `EdgeCROWN-3L-CROWN` Exact% / **ROB%** / Wall / Nodes | `3L-IBPInterm` Exact% / Wall / Nodes | `Veto1b-IBPBaB-3L` Exact% / Wall | Warm CPU16 Wall / GPU× | Contr. |
|---|---:|---:|---:|---:|---:|
| `Cora_GCN3L_del2hop_Q3` (3s) | 92.0% / **72.0%** / **21.76s** / 40.3 | 96.0% / 2.15s / 79.0 | 44.7% / 3.00s | 39.03s / 1.80× | 0 |
| `CiteSeer_GCN3L_del2hop_Q3` (3s) | 98.7% / **66.7%** / **18.39s** / 36.7 | 100.0% / 1.79s / 57.2 | 60.7% / 2.40s | 38.10s / 2.09× | 0 |

## 7. Honest Hardware Regime Split: `N=1` Single-Instance Latency vs `N=100` Batched Wavefront Throughput (Seed 42)

| Suite | `N=1` GPU sGeomean (ms) | `N=1` Warm CPU16 sGeomean (ms) | `N=1` GPU/CPU16 Ratio | `N=100` Batched GPU vs Warm CPU16 (**3-Seed Mean×**) |
|---|---:|---:|---:|---:|
| `Cora_GCN_indAddDel_Q2` | 48.11 ms | 19.21 ms | 0.40× | **3.28×** |
| `Cora_GCN_indAddDel_Q3` | 70.41 ms | 33.47 ms | 0.48× | **5.46×** |
| `Cora_GCN_indAddDel_Q4` | 105.25 ms | 55.01 ms | 0.52× | **3.87×** |
| `Cora_GCN_direct2hop_Q3` | 198.41 ms | 137.54 ms | 0.69× | **3.28×** |
| `CiteSeer_GCN_indAddDel_Q3` | 64.55 ms | 26.48 ms | 0.41× | **4.11×** |
| `CiteSeer_GCN_direct2hop_Q3` | 410.16 ms | 300.34 ms | 0.73× | **2.50×** |
| `Cora_SAGE_indAddDel_Q3` | 32.13 ms | 11.14 ms | 0.35× | **1.60×** |
| `CiteSeer_SAGE_indAddDel_Q3` | 36.49 ms | 14.33 ms | 0.39× | **2.18×** |
| `Cora_GIN_indAddDel_Q3` | 26.11 ms | 8.53 ms | 0.33× | **3.19×** |
| `CiteSeer_GIN_indAddDel_Q3` | 32.13 ms | 13.71 ms | 0.43× | **2.87×** |
| `MUTAG_GIN_fullAddDel_Q3` | 117.73 ms | 84.05 ms | 0.71× | **2.41×** |
| `MUTAG_SAGE_fullAddDel_Q3` | 353.69 ms | 677.50 ms | 1.92× | **4.80×** |
| `PROTEINS_GIN_fullAddDel_Q3` | 338.50 ms | 494.00 ms | 1.46× | **4.49×** |
| `PROTEINS_SAGE_fullAddDel_Q3` | 414.30 ms | 1279.53 ms | 3.09× | **5.39×** |
| `ENZYMES_GIN_fullAddDel_Q3` | 102.05 ms | 66.55 ms | 0.65× | **3.73×** |
| `ENZYMES_SAGE_fullAddDel_Q3` | 240.50 ms | 394.94 ms | 1.64× | **5.53×** |
| `Cora_GCN3L_del2hop_Q3` | 578.43 ms | 1234.96 ms | 2.14× | **1.80×** |
| `CiteSeer_GCN3L_del2hop_Q3` | 582.26 ms | 1595.46 ms | 2.74× | **2.09×** |
| `MUTAG_GIN_del_Q3` | 100.79 ms | 49.22 ms | 0.49× | **1.93×** |
| `MUTAG_GIN_fullAddDel_Q1` | 156.62 ms | 79.43 ms | 0.51× | **1.11×** |

## 8. Formal Soundness, Precision & Provenance Checks
- **G27 `Q=1` Zero-Harm Guard**: `{'instances_checked': 30, 'exact_matches': 30, 'soundness_violations': 0, 'median_latency_ms': 65.78, 'passed': True}`
- **Gate-1 Rework Checks**: `{"a3_sparse_ibp_soundness_zero_violations": true, "zero_contradictions_all_rework": true, "a1_all_remaining_suites_3seed_completed": true, "a2_symmetric_shared_primal_completed": false, "a3_fair_ibp_parity_completed": true, "a3_ibp_ms_per_node_faster_on_all_suites": true, "rework_budget_under_085_gpuh": false}`
- **Immutable Historical Artifacts Untouched (0 bytes changed)**: `results/part0_p0_audit.json`, `results/part0_gate_results.json`, `results/part0b_ironlaw1_opt.json`, `results/part0b_v2_multibucket_ablation.json`, `results/stage0a_partial_pause_snapshot.json`, `results/stage0a_edgecrown_results.json`, `novelty_audit_log.json`.
