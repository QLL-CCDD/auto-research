# AR105-12 (`EdgeCROWN-GPU`) Pause Snapshot (2026-12-26 07:40 UTC)

> **Status**: Safely paused per Qian Lei's 2026-12-26 07:37 UTC directive. All AR105-12 remote GPU processes on `autodl-4090-48g-1` terminated cleanly by exact PID (`ZERO_RESIDUAL_AR105_12_PROCS`), `a2r` GPU queue slot released, and atomic Stage-0a checkpoint preserved on `autodl-4090-48g-1` for 1-command resume.

## 1. Completed Milestones & Archived Artifacts (`remote-exp/AR105-12`, Draft PR `#156`)

| Stage | Artifact (`results/...`) | GPUh | Key Verified Results |
|---|---|---:|---|
| **Part 0 P0-1~P0-6 Audit** | `results/part0_p0_audit.json` (9.8 KB, immutable) | `0.1770` | `990/990` exhaustive soundness (`79,383` graphs, `492` pruned subdomains) **`0` violations**, `max_pyg_err = 2.88e-6`; Higham FP64 envelope `0/200` dot / `0/2025` rsqrt violations; `M=500, Q=5` VRAM `2.26 GiB < 8 GiB`. |
| **Part 0 Gate Benchmark** | `results/part0_gate_results.json` (83 KB, immutable) | `0.3989` | Initial non-exhaustible benchmark across Cora GCN/GIN & MUTAG GIN/GCN (`0` contradictions); locked honest `scope_boundary` (`MUTAG_GCN_fullAddDel` & `3L dense M>=100`). |
| **Step 1 Iron Law #1 Gate (PASS)** | `results/part0b_ironlaw1_opt.json` (12 KB, immutable) + `results/part0b_v2_multibucket_ablation.json` (33 KB, immutable) | `0.2994` (v1+v2+v3) | `200/200` optimized-kernel exhaustive soundness **`0` violations**; against **warm zero-spawn 16-core CPU (identical kernel)**: `Cora_GCN Q3 = 5.18×`, `Q4 = 4.60×`, `direct2hop Q3 = 3.49×` (`Veto1d` nodes `-37.7%`); `MUTAG_GIN Q3` vs warm `HiGHS-16c`/`SCIP-MPNN` = **`46.18× / 46.87×`**; `fp64_overhead_pct` accurately logged. |
| **Stage-0a Partial Snapshot (29/54 runs)** | `results/stage0a_partial_pause_snapshot.json` (261 KB) | `0.5990` | **G27 `Q=1` Zero-Harm Guard**: `30/30` exact, `0` violations; **9 complete 3-seed Planetoid suites + `CiteSeer_GIN` (2/3 seeds)** = `2,900` pooled node queries, **`0` contradictions**, **`0` invalid witnesses**, max peak VRAM `6,942.7 MiB` (`< 8 GiB`). |

## 2. Stage-0a Completed 3-Seed Results (`results/stage0a_partial_pause_snapshot.json`)

All runs strictly enforced `allow_tf32=False`, `cudnn.allow_tf32=False`, `matmul_precision="highest"`, Higham FP64 outward-rounded pruning certificates, unmodified PyG counterexample verification, and pre-warmed zero-spawn 16-worker CPU pools.

| Suite (`N=100`/seed, 3 Seeds `[42,43,44]`) | EdgeCROWN-GPU Exact% / Rob% | Gray-Zone Closed% | Wall (s) / FP64% / Max VRAM | vs Warm CPU16 (`N=100`) | vs `Veto1b-IBPBaB` |
|---|---:|---:|---:|---:|---:|
| `Cora_GCN_indAddDel_Q2` (3 seeds) | `99.7 ± 0.5%` / `95.7%` | `99.7%` | `2.60s` / `6.1%` / `1.76 GiB` | **`3.28×`** | `7.84×` |
| `Cora_GCN_indAddDel_Q3` (3 seeds) | `98.3 ± 0.5%` / `92.0%` | `98.2%` | `2.71s` / `15.8%` / `2.48 GiB` | **`5.46×`** | `7.46×` |
| `Cora_GCN_indAddDel_Q4` (3 seeds) | `97.7 ± 1.2%` / `86.3%` | `97.3%` | `2.96s` / `18.5%` / `2.88 GiB` | **`3.87×`** | `6.93×` |
| `Cora_GCN_direct2hop_Q3` (3 seeds, full `Veto1c..1f`) | `95.0 ± 0.8%` / `61.7%` | `92.5%` | `5.54s` / `21.6%` / `3.26 GiB` | **`3.28×`** | `3.67×` |
| `CiteSeer_GCN_indAddDel_Q3` (3 seeds) | `99.7 ± 0.5%` / `94.3%` | `99.6%` | `2.11s` / `11.6%` / `3.62 GiB` | **`4.11×`** | `9.68×` |
| `CiteSeer_GCN_direct2hop_Q3` (3 seeds, full `Veto1c..1f`) | `97.7 ± 0.5%` / `68.3%` | `96.7%` | `6.89s` / `24.1%` / `6.78 GiB` | **`2.50×`** | `2.95×` |
| `Cora_SAGE_indAddDel_Q3` (3 seeds) | `100.0 ± 0.0%` / `96.0%` | `100.0%` | `0.65s` / `6.9%` / `0.40 GiB` | `1.60×` | **`41.85×`** |
| `CiteSeer_SAGE_indAddDel_Q3` (3 seeds) | `100.0 ± 0.0%` / `98.3%` | `100.0%` | `0.99s` / `7.2%` / `2.18 GiB` | `2.18×` | **`31.50×`** |
| `Cora_GIN_indAddDel_Q3` (3 seeds) | `100.0 ± 0.0%` / `95.0%` | `100.0%` | `0.25s` / `9.8%` / `0.40 GiB` | **`3.19×`** | **`81.21×`** |
| `CiteSeer_GIN_indAddDel_Q3` (2/3 seeds: `42, 43`) | `100.0 ± 0.0%` / `94.0%` | `100.0%` | `0.35s` / `6.8%` / `0.61 GiB` | `2.75×` | **`61.16×`** |

- **Honest `N=1` Single-Instance Latency Split**: Across all completed suites (seed 42), warm 16-core CPU remains faster at `N=1` (`GPU/CPU16 = 0.33–0.73×`); GPU advantage holds specifically for `N=100` multi-instance batched wavefronts.
- **Pillar Ablations (`Veto1c..1f` on `CiteSeer_GCN_direct2hop_Q3` / `Cora_GCN_direct2hop_Q3`)**: All 4 pillars confirmed across 3 seeds (`Veto1c-FixedMu` `2.13–2.37×` slower / `-14 to -24 pp`; `Veto1d-Unstrat` `1.02–1.37×` slower / `+60–89%` nodes; `Veto1e-ColdStart` `1.04–1.25×` slower; `Veto1f-RandBranch` `2.74–3.52×` slower / collapse on CiteSeer).

## 3. Remote Model Weight Inventory (Ready for Hugging Face Backup)

- **Host**: `autodl-4090-48g-1` (`westd:50646`)
- **Directory**: `/root/qll/ar-exp/AR105-12/models/` (**22 PyTorch `.pt` checkpoints, total `7.9 MiB`**):
  - `CiteSeer` (9 files, `5.5 MiB`): `citeseer_{gcn,gin,sage}_h32_s{42,43,44}.pt` (`467–931 KB` each)
  - `Cora` (10 files, `2.3 MiB`): `cora_{gcn,gin,sage}_h32_s{42,43,44}.pt` + `cora_gcn3l_h32_s42.pt` (`183–364 KB` each)
  - `MUTAG` (3 files, `33 KB`): `mutag_{gcn,gin,sage}_h32_r20_s42.pt` (`8.7–15 KB` each)
- **Resumable Atomic Checkpoint**: `/root/qll/ar-exp/AR105-12/stage0a_edgecrown_results.ckpt.json` (`1.7 MiB`, 29/54 runs saved).

## 4. Exact 1-Command Resume Plan (When Unpaused)

Remaining: `CiteSeer_GIN_indAddDel_Q3` (seed `44`), 6 TUDataset `fullAddDel Q=3` suites (`MUTAG / PROTEINS / ENZYMES` × `GIN / SAGE` × 3 seeds), and 2 3-layer `del_2hop` suites (`Cora / CiteSeer` `3L GCN` × 3 seeds) — estimated remaining `~0.35 GPUh` (total `~0.95 GPUh <= 1.0 GPUh`).

```bash
cd /root/a2r-gpu-queue/a2r-status && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/root/miniconda3/bin/python -m a2r.pipelines.task_factory launch \
  --machine configs/machine-autodl4090a-gpu0.yaml --owner qll-AR105-12 --job_class other \
  --vram_mib 12000 --rss_gib 20 --log /root/qll/ar-exp/AR105-12/logs/stage0a_resume.log -- \
  /root/qll/ar-exp/AR105-12/.venv/bin/python \
  /root/qll/ar-exp/AR105-12/src/experiments/remote_20261226_AR105_12_edgecrown_gpu_gnn_verif/run_stage0a_benchmark.py \
  --out /root/qll/ar-exp/AR105-12/stage0a_edgecrown_results.json --max-gpuh 0.98 --resume
```
Then run `render_stage0a_report.py` to auto-generate `STAGE0A_REPORT.md` and `audit_manifest.json` before Gate 1 cold review.
