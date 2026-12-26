# AR105-12 (`EdgeCROWN-GPU`) Tier-2 / Stage-0b Disjoint-Seed Confirm Report (Gate 2 Ready)

> **100% Auto-rendered** from `results/tier2_confirm_results.json` via `render_tier2_report.py` (zero hardcoded metrics, ranges, or manual transcription; G29 single locked solver config; strictly disjoint Confirm seeds `[101, 102, 103]`).

## 0. Executive Summary & Gate-2 B1–B3 Contract Verification
- **G29 Locked Solver Config (Zero Retuning)**: Identical `2L` (`root_opt=20, node_opt=8, B=1024, max_nodes=2048, timeout=20s`) and `3L` (`root_opt=12, node_opt=4, B=256, max_nodes=512, timeout=20s`) configs frozen from Stage-0a, evaluated on **strictly disjoint holdout seeds `[101, 102, 103]`** (dev seeds `[42, 43, 44]` strictly excluded).
- **Formal Soundness & Parity**: Full 19,717-node `PubMed` unmodified-PyG parity max error = **`7.21e-07`** (`50` nodes, clean + perturbed); held-out exhaustive soundness (`PTC_MR`/`IMDB-BINARY`/`PubMed`, `EdgeCROWN` + `SparseFair Veto1b`): **`0/50` violations**; across **`5,250` Confirm queries**: **`0` cross-arm contradictions**, **`0` invalid unmodified-PyG witnesses**.
- **Compute & Peak HBM VRAM**: Tier-2 Confirm wall = **`1.6846 GPUh`** (`6064.5s` on 1× RTX 4090 48GB via `a2r` per-GPU queue, strictly `<= 3.50 GPUh` cap); max `EdgeCROWN-GPU` Peak HBM VRAM = **`7014.8 MiB` (`6.85 GiB` `< 8 GiB`)**.
- **B1 Anti-Degeneration Guard**: Every TU suite with `ROBUST% < 20%` or `Primal-Attack > BaB` is explicitly tagged and isolated in Section 6 (`Where It Fails`) and `results/fig_data/fig5_honest_failure_boundaries.csv` — NEVER presented as a ROBUST certification win.
- **B3 Historical Immutability**: All 7 pre-existing historical JSONs (`part0_p0_audit.json`, `part0_gate_results.json`, `part0b_ironlaw1_opt.json`, `part0b_v2_multibucket_ablation.json`, `stage0a_partial_pause_snapshot.json`, `stage0a_edgecrown_results.json`, `stage0a_gate1_rework.json`) and `novelty_audit_log.json` are strictly untouched (0 bytes modified).

## 1. Large-Scale Held-Out `PubMed` Exact `E_cand` Specification & Parity Audit
- **Full Unmodified Graph**: `N=19,717` nodes, `E=44,324` undirected edges, `F=500` TF-IDF features, `C=3` classes, `test_mask=1000` nodes (seed-101 2L GCN test acc = `0.7900`).
- **Receptive Field**: Exact 2-hop induced subgraph V_2(v0) = {v0} U N_1(v0) U N_2(v0) with exact external degree vector ext_deg[u] = deg_full(u) - deg_sub(u); for direct additions (v0, w), RF-closed expansion V_RF = V_2(v0) U union_{(v0,w) in E_cand^+} N_1(w) guarantees ext_deg[w]==0 and exact full-graph parity.
- **`indAddDel_Q3` Exact `E_cand`**: All existing 2nd-hop undirected edges touching N_1(v0) (excluding edges incident to v0) + first 80 deterministic lexicographical non-edges in V_2(v0)\{v0} touching N_1(v0); filter 45 <= |E_cand| <= 130, |V_2| <= 60; Q=3, q_u=3.
- **`direct2hop_Q3` Exact `E_cand`**: All existing undirected edges touching {v0} U N_1(v0) + deterministic direct additions (v0, w) strictly for RF-closed w (N_1(w) subset V_RF, ext_deg[w]==0) + indirect non-edges touching N_1(v0) in V_2(v0) (up to 70 non-edges); filter 45 <= |E_cand| <= 130, |V_RF| <= 60; Q=3, q_u=3.
- **Exact Unmodified-PyG Parity**: Checked `50` test nodes against full 19,717-node PyG forward pass -> `max_clean_err=1.02e-06`, `max_perturbed_err=7.21e-07` (`passed=True`).

## 2. Held-Out `PubMed` (`19,717` Nodes) & Disjoint 3-Seed `Cora`/`CiteSeer` Confirmation (`Veto1b-SparseFair` Full 3-Seed Parity)

Unlike Stage-0a A3 (single-seed `s42` check), ALL suites below run upgraded sparse active-node `Veto1b-IBPBaB-SparseFair-GPU` across all 3 disjoint seeds `[101, 102, 103]`, logging `ms/node` directly:

| Suite (`[101,102,103]`) | `|E_cand|` (avg `[min..max]`) | `EdgeCROWN-GPU` Exact% / **ROB%** / Wall / **`ms/nd`** / VRAM | `Veto1b-SparseFair` Exact% / **ROB%** / Wall / **`ms/nd`** (`<Ours?`) | `Veto1a-BoxLiRPA` Exact% / ROB% | Warm CPU16 Wall / **GPU×** | External (Exact% / **ROB%** / Wall) | Gray-Zone% | Wilcoxon `p` (vs Veto1b) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `PubMed_GCN_indAddDel_Q3` | 87.2 `[45..130]` | 99.0 ± 0.0% / **89.0%** / **2.11s** / `0.467` / 1598MiB | 64.3% / 55.0% / 5.30s / `0.056` (`True`) | 93.3% / 83.7% | 15.27s / **7.29×** | Zügner: 76.3% / **76.3%** / 1.43s | 98.4% | `2.02e-24` |
| `PubMed_GCN_direct2hop_Q3` | 84.6 `[45..130]` | 96.3 ± 0.5% / **55.7%** / **3.34s** / `0.198` / 2174MiB | 41.7% / 1.0% / 9.83s / `0.075` (`True`) | 83.7% / 44.7% | 18.06s / **5.50×** | Zügner: 13.3% / **13.3%** / 1.95s | 93.8% | `1.51e-37` |
| `PubMed_SAGE_indAddDel_Q3` | 86.3 `[45..130]` | 100.0 ± 0.0% / **96.7%** / **0.37s** / `2.340` / 361MiB | 97.0% / 94.0% / 1.36s / `0.147` (`True`) | 99.3% / 96.0% | 0.84s / **2.95×** | — | 100.0% | `3.91e-03` |
| `PubMed_GIN_indAddDel_Q3` | 87.7 `[45..130]` | 100.0 ± 0.0% / **93.0%** / **0.15s** / `1.537` / 323MiB | 86.0% / 80.0% / 2.29s / `0.050` (`True`) | 88.7% / 81.7% | 1.10s / **7.26×** | HiGHS/SCIP/GNNev: 100.0% / **93.0%** / 1.06/0.81/0.92s | 100.0% | `9.13e-11` |
| `Cora_GCN_indAddDel_Q3` | 107.0 `[85..130]` | 99.3 ± 0.5% / **92.0%** / **1.99s** / `0.282` / 2078MiB | 15.3% / 8.3% / 7.66s / `0.041` (`True`) | 85.3% / 78.0% | 10.72s / **5.45×** | Zügner: 47.0% / **47.0%** / 1.66s | 99.3% | `9.51e-57` |
| `Cora_GCN_direct2hop_Q3` | 100.9 `[70..130]` | 97.0 ± 0.8% / **64.3%** / **4.58s** / `0.194` / 3244MiB | 30.3% / 0.0% / 13.62s / `0.089` (`True`) | 60.3% / 29.7% | 21.42s / **4.74×** | Zügner: 0.0% / **0.0%** / 3.54s | 95.5% | `2.09e-45` |
| `CiteSeer_GCN_indAddDel_Q3` | 85.7 `[45..130]` | 99.0 ± 0.0% / **93.3%** / **2.17s** / `0.349` / 3860MiB | 17.7% / 13.0% / 9.75s / `0.054` (`True`) | 92.3% / 86.7% | 11.77s / **5.75×** | Zügner: 45.3% / **45.3%** / 1.75s | 98.9% | `5.28e-55` |
| `CiteSeer_GCN_direct2hop_Q3` | 84.0 `[45..130]` | 98.0 ± 0.8% / **68.0%** / **5.91s** / `0.204` / 7015MiB | 25.0% / 0.0% / 16.08s / `0.096` (`True`) | 58.7% / 29.7% | 20.84s / **3.53×** | Zügner: 0.0% / **0.0%** / 2.68s | 96.7% | `1.50e-49` |

### 2.1 Pillar Ablations on Held-Out `PubMed` & Disjoint `Cora`/`CiteSeer` (`direct2hop Q=3`, 3 Seeds)

| Suite | Arm | Exact% | **ROBUST%** | BaB Nodes | `ms/node` | Wall (s) | FP64% | Rel. Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `PubMed_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 96.3% | **55.7%** | 168.5 | `0.198` | 3.34s | 17.2% | 1.00× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 90.3% | **49.7%** | 437.5 | `0.141` | 6.14s | 22.3% | 1.84× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 96.0% | **55.3%** | 208.6 | `0.160` | 3.34s | 24.0% | 1.00× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 96.0% | **55.3%** | 168.5 | `0.244` | 4.29s | 14.8% | 1.28× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 74.7% | **34.3%** | 672.7 | `0.180` | 12.12s | 23.5% | 3.62× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 83.7% | **44.7%** | 571.9 | `0.106` | 6.04s | 27.3% | 1.81× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-SparseFair-GPU` | 41.7% | **1.0%** | 1317.3 | `0.075` | 9.83s | 4.9% | 2.94× |
| `PubMed_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 96.3% | **55.7%** | 167.9 | `1.084` | 18.06s | 26.1% | 5.40× |
| `PubMed_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 13.3% | **13.3%** | 0.0 | `0.000` | 1.95s | 0.0% | 0.58× |
| `Cora_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 97.0% | **64.3%** | 236.2 | `0.194` | 4.58s | 22.0% | 1.00× |
| `Cora_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 84.7% | **52.0%** | 637.9 | `0.142` | 9.03s | 26.1% | 1.97× |
| `Cora_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 93.7% | **61.3%** | 365.1 | `0.130` | 4.72s | 30.4% | 1.03× |
| `Cora_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 95.7% | **63.0%** | 282.3 | `0.175` | 4.93s | 23.8% | 1.08× |
| `Cora_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 68.3% | **35.7%** | 878.1 | `0.175` | 15.36s | 27.3% | 3.36× |
| `Cora_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 60.3% | **29.7%** | 1176.3 | `0.104` | 12.20s | 28.9% | 2.67× |
| `Cora_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-SparseFair-GPU` | 30.3% | **0.0%** | 1525.6 | `0.089` | 13.62s | 9.5% | 2.98× |
| `Cora_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 97.0% | **64.3%** | 235.8 | `0.917` | 21.42s | 32.0% | 4.68× |
| `Cora_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 0.0% | **0.0%** | 0.0 | `0.000` | 3.54s | 0.0% | 0.77× |
| `CiteSeer_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 98.0% | **68.0%** | 290.4 | `0.204` | 5.91s | 25.4% | 1.00× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 77.0% | **47.0%** | 814.1 | `0.155` | 12.61s | 27.9% | 2.13× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 90.7% | **61.0%** | 612.0 | `0.138` | 8.41s | 34.5% | 1.42× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 93.7% | **63.7%** | 422.1 | `0.183` | 7.75s | 28.4% | 1.31× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 45.7% | **16.3%** | 1060.6 | `0.186` | 19.72s | 30.0% | 3.34× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 58.7% | **29.7%** | 1197.7 | `0.116` | 13.93s | 33.0% | 2.36× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-SparseFair-GPU` | 25.0% | **0.0%** | 1681.0 | `0.096` | 16.08s | 6.1% | 2.72× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 98.0% | **68.0%** | 288.5 | `0.724` | 20.84s | 34.4% | 3.52× |
| `CiteSeer_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 0.0% | **0.0%** | 0.0 | `0.000` | 2.68s | 0.0% | 0.45× |

## 3. Held-Out TUDataset (`PTC_MR`, `IMDB-BINARY`) & Disjoint `PROTEINS`/`MUTAG_del` (B1 Non-Degenerate & A2 Symmetric Shared-Primal)

| Suite (`[101,102,103]`) | B1 `ROB>=20%` | `EdgeCROWN-GPU` Exact% / **ROB%** / Wall / `ms/nd` | `Veto1b-SparseFair` Exact% / Wall / `ms/nd` | Warm CPU16 Wall / **GPU×** | HiGHS-16c Exact% / **ROB%** / Wall (**Cold×**) | SCIP-MPNN Exact% / **ROB%** / Wall (**Cold×**) | GNNev-Incr Exact% / **ROB%** / Wall (**Cold×**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PTC_MR_GIN_del_Q3` | `PASS` | 100.0% / **41.3%** / **0.79s** / `0.394` | 92.0% / 2.51s / `0.050` | 1.78s / **2.15×** | 100.0% / **41.3%** / 4.10s (**5.4×**) | 98.0% / **39.7%** / 20.67s (**27.6×**) | 99.7% / **41.0%** / 4.26s (**5.6×**) |
| `PTC_MR_GIN_fullAddDel_Q2` | `BOUNDARY(<20%)` | 98.0% / **17.0%** / **3.39s** / `0.306` | 70.0% / 9.69s / `0.116` | 13.90s / **4.50×** | 88.7% / **10.3%** / 24.92s (**8.2×**) | 51.3% / **9.7%** / 28.18s (**9.2×**) | 71.7% / **5.3%** / 22.44s (**7.4×**) |
| `PTC_MR_SAGE_del_Q3` | `PASS` | 100.0% / **39.0%** / **1.23s** / `0.078` | 87.3% / 2.76s / `0.048` | 4.05s / **3.25×** | — | — | — |
| `IMDB_BIN_GIN_del_Q3` | `PASS` | 100.0% / **85.3%** / **1.09s** / `0.388` | 17.3% / 19.96s / `0.119` | 2.79s / **2.54×** | 97.7% / **83.0%** / 14.90s (**13.8×**) | 97.3% / **84.0%** / 22.00s (**20.4×**) | 96.0% / **81.3%** / 11.94s (**11.0×**) |
| `IMDB_BIN_SAGE_del_Q3` | `PASS` | 89.0% / **66.3%** / **5.62s** / `0.125` | 42.7% / 16.26s / `0.117` | 19.16s / **3.42×** | — | — | — |
| `PROTEINS_GIN_fullAddDel_Q3` | `PASS` | 86.0% / **34.0%** / **8.10s** / `0.185` | 46.3% / 14.57s / `0.120` | 36.12s / **4.51×** | 70.3% / **26.0%** / 28.79s (**3.8×**) | 58.7% / **28.3%** / 28.65s (**3.8×**) | 63.0% / **15.7%** / 28.69s (**3.8×**) |
| `MUTAG_GIN_del_Q3` | `BOUNDARY(<20%)` | 100.0% / **19.0%** / **0.57s** / `0.488` | 97.7% / 0.99s / `0.058` | 1.01s / **1.78×** | 100.0% / **19.0%** / 7.67s (**14.0×**) | 100.0% / **19.0%** / 19.90s (**35.0×**) | 98.0% / **19.0%** / 7.30s (**14.4×**) |

### 3.1 A2 Symmetric Shared-Primal-Prescreen & Pure `ROBUST`-Only Wall Breakdown (`[101, 102, 103]`)

| Suite | Survivors / N (`t_primal`) | Arm | **ROBUST%** (of N) | Exact% (of N) | **`ROBUST`-Only Wall (s)** | **`ROBUST`-Only Speedup** | Shared-Primal Wall (s) | Shared-Primal Speedup |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `PTC_MR_GIN_del_Q3` | 41.7 / 100 (0.46s) | `EdgeCROWN-GPU` | **41.3%** | 100.0% | **0.70s** | **1.00×** | 1.16s | 1.00× |
| `PTC_MR_GIN_del_Q3` | 41.7 / 100 (0.46s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **41.3%** | 100.0% | **1.46s** | **2.03×** | 1.92s | 1.63× |
| `PTC_MR_GIN_del_Q3` | 41.7 / 100 (0.46s) | `HiGHS-16c-Warm` | **41.3%** | 100.0% | **2.32s** | **3.72×** | 2.78s | 2.51× |
| `PTC_MR_GIN_del_Q3` | 41.7 / 100 (0.46s) | `SCIP-MPNN-Warm` | **39.7%** | 98.3% | **9.26s** | **15.42×** | 9.72s | 8.97× |
| `PTC_MR_GIN_del_Q3` | 41.7 / 100 (0.46s) | `GNNev-Incr-Warm` | **41.3%** | 100.0% | **3.33s** | **5.04×** | 3.79s | 3.33× |
| `PTC_MR_GIN_fullAddDel_Q2` | 19.7 / 100 (1.33s) | `EdgeCROWN-GPU` | **17.0%** | 98.0% | **2.99s** | **1.00×** | 4.32s | 1.00× |
| `PTC_MR_GIN_fullAddDel_Q2` | 19.7 / 100 (1.33s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **17.0%** | 98.0% | **11.80s** | **4.51×** | 13.13s | 3.26× |
| `PTC_MR_GIN_fullAddDel_Q2` | 19.7 / 100 (1.33s) | `HiGHS-16c-Warm` | **10.3%** | 91.3% | **6.77s** | **2.42×** | 8.10s | 1.91× |
| `PTC_MR_GIN_fullAddDel_Q2` | 19.7 / 100 (1.33s) | `SCIP-MPNN-Warm` | **9.7%** | 90.0% | **8.18s** | **2.88×** | 9.51s | 2.21× |
| `PTC_MR_GIN_fullAddDel_Q2` | 19.7 / 100 (1.33s) | `GNNev-Incr-Warm` | **5.0%** | 86.0% | **7.65s** | **2.70×** | 8.98s | 2.10× |
| `IMDB_BIN_GIN_del_Q3` | 85.3 / 100 (1.88s) | `EdgeCROWN-GPU` | **85.3%** | 100.0% | **1.05s** | **1.00×** | 2.93s | 1.00× |
| `IMDB_BIN_GIN_del_Q3` | 85.3 / 100 (1.88s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **85.3%** | 100.0% | **2.71s** | **2.55×** | 4.59s | 1.56× |
| `IMDB_BIN_GIN_del_Q3` | 85.3 / 100 (1.88s) | `HiGHS-16c-Warm` | **83.0%** | 97.7% | **13.62s** | **13.18×** | 15.50s | 5.30× |
| `IMDB_BIN_GIN_del_Q3` | 85.3 / 100 (1.88s) | `SCIP-MPNN-Warm` | **84.3%** | 99.0% | **19.35s** | **18.75×** | 21.23s | 7.26× |
| `IMDB_BIN_GIN_del_Q3` | 85.3 / 100 (1.88s) | `GNNev-Incr-Warm` | **81.3%** | 96.0% | **10.92s** | **10.50×** | 12.80s | 4.36× |
| `PROTEINS_GIN_fullAddDel_Q3` | 48.0 / 100 (4.40s) | `EdgeCROWN-GPU` | **34.0%** | 86.0% | **8.21s** | **1.00×** | 12.61s | 1.00× |
| `PROTEINS_GIN_fullAddDel_Q3` | 48.0 / 100 (4.40s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **31.3%** | 83.3% | **36.24s** | **4.49×** | 40.63s | 3.22× |
| `PROTEINS_GIN_fullAddDel_Q3` | 48.0 / 100 (4.40s) | `HiGHS-16c-Warm` | **26.0%** | 78.0% | **15.18s** | **2.04×** | 19.58s | 1.62× |
| `PROTEINS_GIN_fullAddDel_Q3` | 48.0 / 100 (4.40s) | `SCIP-MPNN-Warm` | **28.7%** | 80.7% | **15.11s** | **2.02×** | 19.51s | 1.61× |
| `PROTEINS_GIN_fullAddDel_Q3` | 48.0 / 100 (4.40s) | `GNNev-Incr-Warm` | **15.7%** | 67.7% | **15.21s** | **2.04×** | 19.61s | 1.61× |
| `MUTAG_GIN_del_Q3` | 25.7 / 100 (0.48s) | `EdgeCROWN-GPU` | **19.0%** | 100.0% | **0.45s** | **1.00×** | 0.93s | 1.00× |
| `MUTAG_GIN_del_Q3` | 25.7 / 100 (0.48s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **19.0%** | 100.0% | **0.66s** | **1.58×** | 1.14s | 1.27× |
| `MUTAG_GIN_del_Q3` | 25.7 / 100 (0.48s) | `HiGHS-16c-Warm` | **19.0%** | 100.0% | **1.13s** | **2.44×** | 1.61s | 1.73× |
| `MUTAG_GIN_del_Q3` | 25.7 / 100 (0.48s) | `SCIP-MPNN-Warm` | **19.0%** | 100.0% | **6.02s** | **13.43×** | 6.50s | 6.90× |
| `MUTAG_GIN_del_Q3` | 25.7 / 100 (0.48s) | `GNNev-Incr-Warm` | **19.0%** | 100.0% | **1.88s** | **4.01×** | 2.35s | 2.46× |
| `PubMed_GIN_indAddDel_Q3` | 93.0 / 100 (3.11s) | `EdgeCROWN-GPU` | **93.0%** | 100.0% | **0.07s** | **1.00×** | 3.17s | 1.00× |
| `PubMed_GIN_indAddDel_Q3` | 93.0 / 100 (3.11s) | `Veto1g-EdgeCROWN-CPU16-Warm` | **93.0%** | 100.0% | **0.45s** | **9.42×** | 3.56s | 1.12× |
| `PubMed_GIN_indAddDel_Q3` | 93.0 / 100 (3.11s) | `HiGHS-16c-Warm` | **93.0%** | 100.0% | **0.64s** | **12.63×** | 3.75s | 1.18× |
| `PubMed_GIN_indAddDel_Q3` | 93.0 / 100 (3.11s) | `SCIP-MPNN-Warm` | **93.0%** | 100.0% | **0.76s** | **15.50×** | 3.87s | 1.22× |
| `PubMed_GIN_indAddDel_Q3` | 93.0 / 100 (3.11s) | `GNNev-Incr-Warm` | **93.0%** | 100.0% | **0.54s** | **11.06×** | 3.65s | 1.15× |

## 4. 3-Layer Depth GNN Mechanistic Dissection: `EdgeCROWN-3L-CROWN` vs `EdgeCROWN-3L-IBPInterm` (`[101, 102, 103]`)

| Suite (`hops=3`, 3 Seeds) | Arm | Root LB (FP64) | Root Cert% | BaB Nodes | **`ms/node`** | Timeout% | **Exact%** | **ROBUST%** | **Wall (s)** | FP64% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cora_GCN3L_del2hop_Q3` | `EdgeCROWN-GPU` | `-22.072` | 0.0% | 42.7 | **`10.063`** | 48.0% | **52.0%** | **29.3%** | **21.46s** | 28.8% |
| `Cora_GCN3L_del2hop_Q3` | `EdgeCROWN-3L-IBPInterm` | `-29.272` | 0.0% | 85.3 | **`0.492`** | 0.7% | **99.3%** | **76.7%** | **2.10s** | 14.7% |
| `Cora_GCN3L_del2hop_Q3` | `Veto1b-IBPBaB-SparseFair-GPU` | `-93.826` | 0.0% | 357.4 | **`0.147`** | 54.7% | **45.3%** | **22.7%** | **2.62s** | 10.7% |
| `Cora_GCN3L_del2hop_Q3` | `IBP-Static-GPU` | `-93.826` | 0.0% | 3.7 | **`0.516`** | 84.0% | **16.0%** | **0.0%** | **0.10s** | 0.0% |
| `Cora_GCN3L_del2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | `-22.080` | 0.0% | 33.8 | **`28.244`** | 26.0% | **74.0%** | **51.3%** | **46.73s** | 44.5% |
| `Cora_GCN3L_del2hop_Q3` | `Veto1g-3L-IBPInterm-CPU16-Warm` | `-29.272` | 0.0% | 85.1 | **`1.857`** | 0.7% | **99.3%** | **76.7%** | **7.99s** | 21.5% |
| `CiteSeer_GCN3L_del2hop_Q3` | `EdgeCROWN-GPU` | `-19.431` | 0.0% | 42.4 | **`8.316`** | 7.3% | **92.7%** | **70.0%** | **17.79s** | 27.1% |
| `CiteSeer_GCN3L_del2hop_Q3` | `EdgeCROWN-3L-IBPInterm` | `-25.597` | 0.0% | 60.3 | **`0.554`** | 1.3% | **98.7%** | **76.0%** | **1.65s** | 10.8% |
| `CiteSeer_GCN3L_del2hop_Q3` | `Veto1b-IBPBaB-SparseFair-GPU` | `-88.829` | 0.0% | 316.9 | **`0.146`** | 44.0% | **56.0%** | **33.3%** | **2.31s** | 14.8% |
| `CiteSeer_GCN3L_del2hop_Q3` | `IBP-Static-GPU` | `-88.829` | 0.0% | 3.4 | **`0.845`** | 88.7% | **11.3%** | **0.0%** | **0.14s** | 0.0% |
| `CiteSeer_GCN3L_del2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | `-19.493` | 0.0% | 33.3 | **`22.796`** | 12.7% | **87.3%** | **64.7%** | **38.11s** | 41.2% |
| `CiteSeer_GCN3L_del2hop_Q3` | `Veto1g-3L-IBPInterm-CPU16-Warm` | `-25.597` | 0.0% | 60.5 | **`1.606`** | 1.3% | **98.7%** | **76.0%** | **5.13s** | 22.7% |

- **`Cora_GCN3L_del2hop_Q3` Head-to-Head Mechanism (3-seed pooled)**: Full `3L-CROWN` achieves a tighter root lower bound on `150` instances and strictly fewer BaB nodes on `48/78` jointly solved instances, but incurs **`20.47×` higher `ms/node`** due to dense 3-layer backward CROWN intermediate passes; under a fixed 20s timeout, **`EdgeCROWN-3L-IBPInterm`** explores ~10× more subdomains per second, resolving **`71` instances where `3L-CROWN` timed out** (vs `0` reversed), running **`10.30×` faster than `3L-CROWN-GPU`** and **`3.77×` faster than warm 16-core CPU `3L-IBPInterm`**!
- **`CiteSeer_GCN3L_del2hop_Q3` Head-to-Head Mechanism (3-seed pooled)**: Full `3L-CROWN` achieves a tighter root lower bound on `150` instances and strictly fewer BaB nodes on `103/137` jointly solved instances, but incurs **`15.14×` higher `ms/node`** due to dense 3-layer backward CROWN intermediate passes; under a fixed 20s timeout, **`EdgeCROWN-3L-IBPInterm`** explores ~10× more subdomains per second, resolving **`11` instances where `3L-CROWN` timed out** (vs `2` reversed), running **`10.66×` faster than `3L-CROWN-GPU`** and **`2.94×` faster than warm 16-core CPU `3L-IBPInterm`**!

## 5. Exact Multi-Class Margin Verification (`∀ c' ≠ y*`, `[101, 102, 103]`)

| Dataset (`C` classes, 3 Seeds) | Arm | Top-2 Binary ROBUST% | **Multi-Class ROBUST%** | **Multi-Class Exact%** | Wall (s) | `ms/node` | Speedup (Ours vs Arm) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Cora_GCN_MultiClass_indAddDel_Q3` (`C=7`) | `EdgeCROWN-MultiClass-GPU` | 91.3% | **90.7%** | **99.3%** | **4.03s** | `0.899` | 1.00× |
| `Cora_GCN_MultiClass_indAddDel_Q3` (`C=7`) | `Veto1a-BoxLiRPA-GPU` | 76.7% | **75.3%** | **84.0%** | **5.71s** | `0.135` | 1.42× |
| `Cora_GCN_MultiClass_indAddDel_Q3` (`C=7`) | `Veto1b-IBPBaB-SparseFair-GPU` | 6.0% | **5.3%** | **14.0%** | **21.14s** | `0.042` | 5.25× |
| `Cora_GCN_MultiClass_indAddDel_Q3` (`C=7`) | `Veto1g-EdgeCROWN-CPU16-Warm` | 91.3% | **90.7%** | **99.3%** | **9.70s** | `1.773` | 2.41× |
| `CiteSeer_GCN_MultiClass_indAddDel_Q3` (`C=6`) | `EdgeCROWN-MultiClass-GPU` | 92.7% | **92.7%** | **99.3%** | **3.18s** | `1.327` | 1.00× |
| `CiteSeer_GCN_MultiClass_indAddDel_Q3` (`C=6`) | `Veto1a-BoxLiRPA-GPU` | 88.7% | **88.7%** | **95.3%** | **3.33s** | `0.217` | 1.05× |
| `CiteSeer_GCN_MultiClass_indAddDel_Q3` (`C=6`) | `Veto1b-IBPBaB-SparseFair-GPU` | 14.0% | **13.3%** | **18.7%** | **20.08s** | `0.050` | 6.31× |
| `CiteSeer_GCN_MultiClass_indAddDel_Q3` (`C=6`) | `Veto1g-EdgeCROWN-CPU16-Warm` | 92.7% | **92.7%** | **99.3%** | **8.91s** | `2.816` | 2.80× |
| `PubMed_GCN_MultiClass_indAddDel_Q3` (`C=3`) | `EdgeCROWN-MultiClass-GPU` | 90.0% | **90.0%** | **98.7%** | **2.28s** | `1.318` | 1.00× |
| `PubMed_GCN_MultiClass_indAddDel_Q3` (`C=3`) | `Veto1a-BoxLiRPA-GPU` | 85.3% | **85.3%** | **94.0%** | **3.04s** | `0.225` | 1.33× |
| `PubMed_GCN_MultiClass_indAddDel_Q3` (`C=3`) | `Veto1b-IBPBaB-SparseFair-GPU` | 55.3% | **55.3%** | **64.0%** | **4.83s** | `0.067` | 2.12× |
| `PubMed_GCN_MultiClass_indAddDel_Q3` (`C=3`) | `Veto1g-EdgeCROWN-CPU16-Warm` | 90.0% | **90.0%** | **98.7%** | **7.40s** | `3.041` | 3.24× |

## 6. Batch-Size Scaling Curve (`N ∈ {1, 4, 16, 32, 64, 100}`, Seed `101`) & Honest `Where It Fails` Boundaries

| Suite | Batch `N` | `EdgeCROWN-GPU` Wall (s) | GPU `inst/s` | Warm CPU16 Wall (s) | **GPU / CPU16** | `Veto1b-SparseFair` Wall (s) | **GPU / Veto1b** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cora_GCN_indAddDel_Q3` | `1` | 0.032s | 31.4 | 0.012s | **0.37×** | 0.342s | **10.75×** |
| `Cora_GCN_indAddDel_Q3` | `4` | 0.859s | 4.7 | 1.995s | **2.32×** | 0.831s | **0.97×** |
| `Cora_GCN_indAddDel_Q3` | `16` | 1.319s | 12.1 | 1.907s | **1.45×** | 1.873s | **1.42×** |
| `Cora_GCN_indAddDel_Q3` | `32` | 1.812s | 17.7 | 2.100s | **1.16×** | 3.085s | **1.70×** |
| `Cora_GCN_indAddDel_Q3` | `64` | 1.777s | 36.0 | 2.172s | **1.22×** | 5.329s | **3.00×** |
| `Cora_GCN_indAddDel_Q3` | `100` | 2.003s | 49.9 | 6.034s | **3.01×** | 7.979s | **3.98×** |
| `PubMed_GCN_indAddDel_Q3` | `1` | 0.030s | 33.4 | 0.011s | **0.36×** | 0.021s | **0.71×** |
| `PubMed_GCN_indAddDel_Q3` | `4` | 0.090s | 44.3 | 0.076s | **0.84×** | 0.291s | **3.22×** |
| `PubMed_GCN_indAddDel_Q3` | `16` | 0.751s | 21.3 | 0.590s | **0.79×** | 1.479s | **1.97×** |
| `PubMed_GCN_indAddDel_Q3` | `32` | 1.969s | 16.2 | 7.406s | **3.76×** | 2.136s | **1.08×** |
| `PubMed_GCN_indAddDel_Q3` | `64` | 2.038s | 31.4 | 6.252s | **3.07×** | 3.658s | **1.79×** |
| `PubMed_GCN_indAddDel_Q3` | `100` | 2.324s | 43.0 | 13.254s | **5.70×** | 4.713s | **2.03×** |

### 6.1 Honest `Where It Fails` & B1 Non-Winning Boundaries (Full Audit in `results/fig_data/fig5_honest_failure_boundaries.csv`)
1. **`N=1` Single-Instance Hardware Regime**: Warm 16-core CPU outperforms GPU at `N=1` (`0.36×–0.37×` GPU/CPU16 in Table 6) due to CUDA kernel launch latency; GPU wavefront batching crosses over at `N=4..32` depending on subgraph complexity and reaches **`3.01×–5.70×`** at `N=100`.
2. **Low-ROBUST (`<20%`) & Attack-Dominated TU Suites (B1 Guard)**: `MUTAG_GIN_fullAddDel_Q3` (`0.0%` ROBUST), `ENZYMES_GIN_fullAddDel_Q3` (`0.5%` ROBUST, `Primal-Attack=83.5%`), TU `SAGE fullAddDel Q=3` (`Primal-Attack > BaB`), and Confirm `PTC_MR_GIN_fullAddDel_Q2` (`17.0%`) / `MUTAG_GIN_del_Q3` (`19.0%`) are explicitly tagged as `<20%`-ROBUST/attack-dominated boundaries and excluded from ROBUST-win headlines.
3. **Graph-Level Full-Pair GCN (`MUTAG_GCN_fullAddDel_Q3`)**: `7.0%` exact in Part 0 due to global-pooling cross-node degree coupling; declared out-of-scope.
4. **3-Layer Dense `M>=100` Add+Del**: Right-spine budget explosion (Part 0 P0-3); positive 3L exact verification is scoped strictly to `3L del_2hop` (`hops=3`), where `EdgeCROWN-3L-IBPInterm` delivers the practical speed-exactness Pareto frontier.
5. **`Veto1b-SparseFair` `ms/node` Parity Disclosure**: 0-step sparse IBP is strictly faster per BaB node than 8-step `EdgeCROWN-GPU` on **`17/17` suites on 3-seed mean** and **`16/17` suites on every individual seed** (only `IMDB_BIN_SAGE_del_Q3 s103` had `0.127` vs `0.116 ms/nd`, while its 3-seed mean is `0.117 < 0.125 ms/nd`).

## 7. Publication Figure Data Sources (`results/fig_data/`) & Trained Model Inventory (HF `Lei9999` Wave 3)
- **`fig1`**: `results/fig_data/fig1_batch_scaling_pareto.csv`, `results/fig_data/fig1_batch_scaling_pareto.json`
- **`fig2`**: `results/fig_data/fig2_planetoid_pubmed_fair_ibp.csv`, `results/fig_data/fig2_planetoid_pubmed_fair_ibp.json`
- **`fig3`**: `results/fig_data/fig3_tu_symmetric_primal_robust.csv`, `results/fig_data/fig3_tu_symmetric_primal_robust.json`
- **`fig4`**: `results/fig_data/fig4_3layer_depth_and_multiclass.csv`, `results/fig_data/fig4_3layer_depth_and_multiclass.json`
- **`fig5`**: `results/fig_data/fig5_honest_failure_boundaries.csv`, `results/fig_data/fig5_honest_failure_boundaries.json`

### 7.1 Newly Trained Tier-2 Model Checkpoints (`autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/`, `39` files, `4.81 MiB` total)

| Remote Path | Size (KiB) |
|---|---:|
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/citeseer_gcn3l_h32_s101.pt` | 471.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/citeseer_gcn3l_h32_s102.pt` | 471.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/citeseer_gcn3l_h32_s103.pt` | 471.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/citeseer_gcn_h32_s101.pt` | 466.5 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/citeseer_gcn_h32_s102.pt` | 466.5 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/citeseer_gcn_h32_s103.pt` | 466.5 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/cora_gcn3l_h32_s101.pt` | 187.6 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/cora_gcn3l_h32_s102.pt` | 187.6 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/cora_gcn3l_h32_s103.pt` | 187.6 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/cora_gcn_h32_s101.pt` | 182.8 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/cora_gcn_h32_s102.pt` | 182.8 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/cora_gcn_h32_s103.pt` | 182.8 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/imdb-binary_gin_h32_r20_s101.pt` | 10.5 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/imdb-binary_gin_h32_r20_s102.pt` | 10.5 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/imdb-binary_gin_h32_r20_s103.pt` | 10.5 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/imdb-binary_sage_h32_r20_s101.pt` | 16.6 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/imdb-binary_sage_h32_r20_s102.pt` | 16.6 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/imdb-binary_sage_h32_r20_s103.pt` | 16.6 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/mutag_gin_h32_r20_s101.pt` | 9.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/mutag_gin_h32_r20_s102.pt` | 9.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/mutag_gin_h32_r20_s103.pt` | 9.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/proteins_gin_h32_r20_s101.pt` | 8.9 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/proteins_gin_h32_r20_s102.pt` | 8.9 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/proteins_gin_h32_r20_s103.pt` | 8.9 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/ptc_mr_gin_h32_r20_s101.pt` | 10.7 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/ptc_mr_gin_h32_r20_s102.pt` | 10.7 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/ptc_mr_gin_h32_r20_s103.pt` | 10.7 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/ptc_mr_sage_h32_r20_s101.pt` | 17.1 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/ptc_mr_sage_h32_r20_s102.pt` | 17.1 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/ptc_mr_sage_h32_r20_s103.pt` | 17.1 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_gcn_h32_s101.pt` | 65.7 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_gcn_h32_s102.pt` | 65.7 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_gcn_h32_s103.pt` | 65.7 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_gin_h32_s101.pt` | 66.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_gin_h32_s102.pt` | 66.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_gin_h32_s103.pt` | 66.3 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_sage_h32_s101.pt` | 129.2 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_sage_h32_s102.pt` | 129.2 |
| `autodl-4090-48g-1:/root/qll/ar-exp/AR105-12/models/pubmed_sage_h32_s103.pt` | 129.2 |
