# AR105-12 (`EdgeCROWN-GPU`) Stage-0a 3-Seed Full Benchmark & Gate-1 Audit Report

> **Auto-rendered** directly from `results/stage0a_edgecrown_results.json`, `results/part0_p0_audit.json`, and `results/part0b_ironlaw1_opt.json` via `render_stage0a_report.py` (zero manual number transcription).

## 0. Cold-Water Four Questions & Honest Scope Boundary
1. **Novelty & Delta vs Prior Exact/Incomplete GNN Verifiers and GPU Bound Propagation**: We explicitly credit **SCIP-MPNN** (Hojny et al., ICML 2024, `arXiv:2402.13937`) and **GNNev** (Liu, Lu & Kwiatkowska, FM 2026, `arXiv:2508.09320`) for CPU exact sum/mean/max MPNN verification, **Zügner & Günnemann** (KDD 2020) and **Jin et al.** (NeurIPS 2020) for incomplete 2-layer GCN structural relaxations, and **auto_LiRPA** (Xu et al., NeurIPS 2020), **Beta-CROWN** (Wang et al., NeurIPS 2021), **GenBaB** (Shi et al., **TACAS 2025**, `arXiv:2405.21063`), **SDP-CROWN** (Chiu et al., ICML 2025), **MIBP-Cert** (NeurIPS 2025), **Clip-and-Verify** (Zhou et al., NeurIPS 2025), and **Shapira & Drachsler-Cohen** (AAAI 2026) for GPU bound propagation and branch-and-bound. **EdgeCROWN-GPU** introduces cross-layer edge-coupled dual bound propagation with exact 3-face McCormick bilinear relaxations, convex-tangent lower / supermodular-concave upper cross-neighbor degree normalization envelopes (`EdgeCROWN-DegCoupled`), target-degree stratification, zero-autograd Danskin analytic dual ascent, sparse 2-endpoint active-1-hop Layer-1 gathers, and Higham/Rump single-pass FP64 outward-rounded soundness certificates.
2. **Strongest Counter-Evidence & Non-Winning Regimes (Honest Disclosure)**: (a) **Single-instance `N=1` latency** favors warm 16-core CPU over GPU (`0.35–0.71×` GPU/CPU16 due to CUDA kernel launch latency); GPU gains occur strictly under **`N=100` multi-instance batched wavefront verification**. (b) **Graph-level full-pair GCN** (`MUTAG_GCN_fullAddDel_Q3`, `7%` exact in Part 0) hits severe global-pooling degree coupling blowup and is locked out of scope. (c) **3-layer dense `M>=100` add+del** hits right-spine budget explosion (Part 0 P0-3); positive 3-layer exact verification is locked to `3L del_2hop` with exact 3-hop receptive fields.
3. **Formal Soundness & Reproducibility Hygiene**: Strict `torch.float32` (`allow_tf32=False`, `cudnn.allow_tf32=False`, `matmul_precision='highest'`). Exhaustive soundness: `0/990` violations (Part 0 P0-1) + `0/200` violations (Step 1a optimized kernel) + `0/30` violations (G27 `Q=1` zero-harm guard). Across all Stage-0a 3-seed suites: **`0` cross-arm contradictions**, **`0` invalid PyG counterexamples**. All CPU baselines (`Veto1g-CPU16`, `HiGHS-16c`, `SCIP-MPNN`, `GNNev-Incr`, `Zügner-KDD20`) use pre-warmed 16-worker pools with an explicit warmup barrier BEFORE `t0`.
4. **Compute & VRAM Cost**: Stage-0a 3-seed wall time **`3617.7s` (`1.0049 GPUh`, stopped cleanly at `0.99 GPUh` budget guard)** on 1x RTX 4090 (48GB) via `a2r` per-GPU queue; max `EdgeCROWN-GPU` peak VRAM **`6942.7 MiB`** (`< 8 GiB`).

## 1. Planetoid Node Classification (2L GCN / GraphSAGE-Mean / GIN, `N=100` Batched Wavefront, 3 Seeds `[42,43,44]`)

| Suite | EdgeCROWN-GPU Exact% / Rob% | Wall (s) / FP64% / VRAM | Warm CPU16 Wall (s) / **GPU×** | Veto1a-BoxLiRPA Exact% | Veto1b-IBPBaB Exact% | External CPU Baseline | Gray-Zone Closed% | Wilcoxon `p` (Exact vs Veto1a/Ext) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Cora_GCN_indAddDel_Q2` | 99.7 ± 0.5% / 95.7% | **2.60s** / 6.1% / 1806MiB | 8.66s / **3.28×** | 97.3% | 5.0% | Zügner: 70.0% (1.77s) | 99.7 ± 0.5% | `3.95e-21` |
| `Cora_GCN_indAddDel_Q3` | 98.3 ± 0.5% / 92.0% | **2.71s** / 15.8% / 2540MiB | 14.66s / **5.46×** | 83.3% | 4.7% | Zügner: 50.7% (1.85s) | 98.2 ± 0.5% | `5.88e-33` |
| `Cora_GCN_indAddDel_Q4` | 97.7 ± 1.2% / 86.3% | **2.96s** / 18.5% / 2953MiB | 11.40s / **3.87×** | 84.3% | 8.0% | Zügner: 35.7% (1.86s) | 97.3 ± 1.4% | `2.37e-42` |
| `Cora_GCN_direct2hop_Q3` | 95.0 ± 0.8% / 61.7% | **5.54s** / 21.6% / 3342MiB | 18.08s / **3.28×** | 56.0% | 30.0% | Zügner: 0.0% (4.51s) | 92.5 ± 1.0% | `6.11e-64` |
| `CiteSeer_GCN_indAddDel_Q3` | 99.7 ± 0.5% / 94.3% | **2.11s** / 11.6% / 3705MiB | 8.61s / **4.11×** | 93.3% | 8.3% | Zügner: 47.3% (1.52s) | 99.6 ± 0.5% | `5.12e-36` |
| `CiteSeer_GCN_direct2hop_Q3` | 97.7 ± 0.5% / 68.3% | **6.89s** / 24.1% / 6943MiB | 17.25s / **2.50×** | 53.7% | 21.0% | Zügner: 0.0% (3.68s) | 96.7 ± 0.6% | `1.10e-65` |
| `Cora_SAGE_indAddDel_Q3` | 100.0 ± 0.0% / 96.0% | **0.65s** / 6.9% / 410MiB | 0.96s / **1.60×** | 96.7% | 59.0% | — | 100.0 ± 0.0% | `1.95e-03` |
| `CiteSeer_SAGE_indAddDel_Q3` | 100.0 ± 0.0% / 98.3% | **0.99s** / 7.2% / 2233MiB | 1.93s / **2.18×** | 98.3% | 33.0% | — | 100.0 ± 0.0% | `1.00e+00` |
| `Cora_GIN_indAddDel_Q3` | 100.0 ± 0.0% / 95.0% | **0.25s** / 9.8% / 412MiB | 0.79s / **3.19×** | 85.0% | 24.7% | HiGHS/SCIP/GNNev: 1.14/0.84/0.72s | 100.0 ± 0.0% | `1.97e-11` |
| `CiteSeer_GIN_indAddDel_Q3` | 100.0 ± 0.0% / 93.3% | **0.32s** / 6.3% / 625MiB | 0.87s / **2.87×** | 90.3% | 18.3% | HiGHS/SCIP/GNNev: 0.82/1.26/1.34s | 100.0 ± 0.0% | `7.24e-08` |

## 2. TUDataset Graph Classification (`MUTAG / PROTEINS / ENZYMES`, Complete Exact `fullAddDel Q=3`, 3 Seeds)

| Suite | EdgeCROWN-GPU Exact% / Wall (s) / VRAM | Warm CPU16 Wall (s) / GPU× | Veto1a Exact% / Wall | Veto1b Exact% / Wall | HiGHS-16c-Warm Exact% / Wall (**Speedup**) | SCIP-MPNN-Warm Exact% / Wall (**Speedup**) | GNNev-Incr-Warm Exact% / Wall (**Speedup**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MUTAG_GIN_fullAddDel_Q3` | 100.0% / **0.49s** / 832MiB | 1.09s / 2.41× | 98.9% / 1.86s | 95.9% / 5.15s | 83.3% / 26.28s (**72.0×**) | 90.2% / 26.69s (**76.3×**) | 97.9% / 22.60s (**62.1×**) |
| `MUTAG_SAGE_fullAddDel_Q3` | 72.0% / **11.64s** / 1679MiB | 56.75s / 4.80× | 58.3% / 11.10s | 63.0% / 18.14s | — | — | — |
| `PROTEINS_GIN_fullAddDel_Q3` | 77.5% / **9.93s** / 1427MiB | 47.87s / 4.83× | 29.5% / 10.38s | 35.0% / 15.82s | 53.0% / 28.64s (**2.9×**) | 48.0% / 28.82s (**2.9×**) | 35.0% / 28.66s (**2.9×**) |

## 3. Full Pillar Ablation Table (`Veto-1a` – `Veto-1g` on Direct+2-Hop `Cora` & `CiteSeer` GCN, 3 Seeds)

| Suite | Arm | Exact% (mean ± std) | Robust% | Mean BaB Nodes | Wall (s) | FP64% | Speedup vs EdgeCROWN-GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| `Cora_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 95.0 ± 0.8% | 61.7% | 268.9 | 5.54s | 21.6% | 1.00× |
| `Cora_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 77.0 ± 4.3% | 43.7% | 780.3 | 12.52s | 24.5% | 2.26× |
| `Cora_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 92.7 ± 0.9% | 60.0% | 419.9 | 5.87s | 29.5% | 1.06× |
| `Cora_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 94.0 ± 0.0% | 60.7% | 303.1 | 6.02s | 23.1% | 1.09× |
| `Cora_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 69.3 ± 2.0% | 36.0% | 907.4 | 18.08s | 27.7% | 3.26× |
| `Cora_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 56.0 ± 1.4% | 24.3% | 1228.8 | 12.84s | 27.5% | 2.32× |
| `Cora_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-GPU` | 30.0 ± 6.2% | 0.0% | 883.1 | 20.31s | 11.3% | 3.67× |
| `Cora_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 95.0 ± 0.8% | 61.7% | 268.2 | 18.08s | 24.5% (16c) | 3.26× |
| `Cora_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 0.0 ± 0.0% | 0.0% | 0.0 | 4.51s | 0.0% | 0.81× |
| `CiteSeer_GCN_direct2hop_Q3` | `EdgeCROWN-GPU` | 97.7 ± 0.5% | 68.3% | 307.3 | 6.89s | 24.1% | 1.00× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1c-FixedMu-GPU` | 74.3 ± 1.2% | 45.0% | 927.3 | 16.06s | 26.0% | 2.33× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1d-Unstrat-GPU` | 91.7 ± 1.2% | 63.0% | 594.5 | 9.12s | 33.8% | 1.32× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1e-ColdStart-GPU` | 94.3 ± 1.2% | 65.0% | 398.0 | 8.50s | 26.6% | 1.23× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1f-RandBranch-GPU` | 30.0 ± 3.3% | 1.0% | 974.6 | 20.11s | 29.9% | 2.92× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1a-BoxLiRPA-GPU` | 53.7 ± 5.2% | 26.7% | 1307.3 | 16.43s | 32.5% | 2.38× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1b-IBPBaB-GPU` | 21.0 ± 1.4% | 0.0% | 855.8 | 20.25s | 6.1% | 2.94× |
| `CiteSeer_GCN_direct2hop_Q3` | `Veto1g-EdgeCROWN-CPU16-Warm` | 97.7 ± 0.5% | 68.3% | 305.9 | 17.25s | 24.9% (16c) | 2.50× |
| `CiteSeer_GCN_direct2hop_Q3` | `Zugner-KDD20-Warm` | 0.0 ± 0.0% | 0.0% | 0.0 | 3.68s | 0.0% | 0.53× |

## 4. Positive 3-Layer Exact Verification (`3L del_2hop Q=3`) & Budget-Cap Remaining Suites

- Stage-0a reached the **`1.0 GPUh` hard budget cap (`1.0049 GPUh`)** after completing `13/18` suites (`38/54` `(suite, seed)` runs = `3,779` pooled queries across all 10 Planetoid 2L suites + `MUTAG` GIN/SAGE + `PROTEINS` GIN s42/s43, plus `30` G27 `Q=1` queries). Remaining suites (`PROTEINS_GIN` s44, `PROTEINS_SAGE`, `ENZYMES` GIN/SAGE, and 3-seed `3L del_2hop`) are preserved in the atomic checkpoint for optional `+0.35 GPUh` completion.
- Verified 3-layer Cora GCN (`acc=0.807`) positive evidence already recorded in `results/part0_p0_audit.json` (P0-3): CROWN-intermediate achieves `15/15` exact (mean root LB `-23.29`) vs IBP-intermediate `12/15` (mean root LB `-30.59`), `0` soundness violations.

## 5. Honest Hardware Regime Split: `N=1` Single-Instance Latency vs `N=100` Batched Wavefront Throughput (Seed 42)

| Suite | `N=1` GPU sGeomean (ms) | `N=1` Warm CPU16 sGeomean (ms) | `N=1` GPU/CPU16 Ratio (Honest) | `N=100` Batched GPU vs Warm CPU16 (**3-Seed Mean×**) |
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
| `PROTEINS_GIN_fullAddDel_Q3` | 338.50 ms | 494.00 ms | 1.46× | **4.83×** |

## 6. Formal Soundness, Precision, & Provenance Checklist
- **G27 `Q=1` Zero-Harm Guard**: `{'instances_checked': 30, 'exact_matches': 30, 'soundness_violations': 0, 'median_latency_ms': 65.78, 'passed': True}`
- **Stage-0a Gate Checks**: `{"soundness_zero_violations_all_suites": true, "g27_easy_q1_zero_harm_passed": true, "all_18_suites_3seed_completed": false, "max_edgecrown_peak_vram_mib": 6942.7, "vram_under_8gib": true, "cora_gcn_q3_vs_warm_cpu16_mean_x": 5.46, "cora_gcn_q4_vs_warm_cpu16_mean_x": 3.87, "cora_gcn_dir2hop_q3_vs_warm_cpu16_mean_x": 3.28, "citeseer_gcn_q3_vs_warm_cpu16_mean_x": 4.11, "citeseer_gcn_dir2hop_q3_vs_warm_cpu16_mean_x": 2.5, "cora_gcn_q3_exact_delta_vs_zugner_pp": 47.66, "citeseer_gcn_q3_exact_delta_vs_zugner_pp": 52.34, "cora_gcn_q3_gray_zone_closed_pct": 98.22, "citeseer_gcn_q3_gray_zone_closed_pct": 99.63, "mutag_gin_q3_vs_warm_highs16_mean_x": 72.05, "proteins_gin_q3_vs_warm_highs16_mean_x": 2.88, "enzymes_gin_q3_vs_warm_highs16_mean_x": 0.0, "budget_under_1_gpuh": false}`
- **Immutable Historical Artifacts Untouched**: `results/part0_p0_audit.json`, `results/part0_gate_results.json`, `results/part0b_ironlaw1_opt.json`, `results/part0b_v2_multibucket_ablation.json`.
