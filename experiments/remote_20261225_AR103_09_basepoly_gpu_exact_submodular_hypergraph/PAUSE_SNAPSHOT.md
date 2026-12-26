# AR103-09 (`BasePoly-GPU`) — Tier-2 / Confirm Pause & Archive Snapshot

- **Pause Timestamp (UTC)**: `2026-12-26T07:40Z` (per QLL / Orchestrator pipeline pause directive)
- **Branch / Draft PR**: `remote-exp/AR103-09` (Draft PR `#140`, kept Draft; `main` & `MASTER_IDEA_LEDGER.md` untouched)
- **Stage Status**: Gate 1 Round 2 **`PASS`** (`2963f7ea060ffe2e74733e46f7e60243e99f33aa`) → **Tier-2 / Confirm (~90% complete)**
- **Cumulative GPU Budget**: `2.87 GPUh` (through Gate 1) + `1.61 GPUh` (Tier-2 exclusive RTX 4090) + `0.16 GPUh` (Tier-2 A100-SXM4-80GB) = **`4.64 / 10.0 GPUh`** (Tier-2 spent `1.77 / 3.50 GPUh`).

---

## 1. Completed & Archived Tier-2 Artifacts (Committed on `remote-exp/AR103-09`)

All 7 frozen historical JSONs (`part0_checks.json`, `part1_clarabel_p2_verified.json`, `part1_main.json`, `part1_patch.json`, `stage0b_step1.json`, `stage0b_step2.json`, `stage0b_gate1_rework.json`) and `novelty_audit_log.json` remain **0-byte modified**.

1. **Pure-FP32 Merge-Hull Newton-PAVA + Fused Halpern + Fused ADMM CUDA Kernels**:
   - `src/basepoly_kernels.cu`, `src/basepoly_gpu.py`, `src/basepoly_p2.py`: templated `newton_pava_tier{1..4}<T, AccT>` (eliminating all internal FP64 ops in `_f32`), warm-start state init, and `solve_fp32_warmstart_fp64_polish` (exact FP64 `rel_gap <= 1e-6` certification with cast overhead included). Compiled & verified on both `sm_89` (RTX 4090) and `sm_80` (A100).
2. **RTX 4090 Exclusive Tier-2 Confirm Suite — 100% Complete (`results/tier2_4090_confirm.json`, `1.61 GPUh`, `src/run_tier2_4090.py`)**:
   - **B1-4090 (FP32-WS → Native FP64 Exact Polish on 1:64 RTX 4090)**:
     - `p=2` Newton kernel `3.81×–5.17×` faster (`amazon-reviews-full`: `92.12 ms -> 18.54 ms`, `4.97×`).
     - End-to-end exact FP64 certification (`<= 1e-6`): `amazon-reviews-full` `p=2 Unweighted` **`43.26s -> 18.87s` (`2.29×`, `gap=5.25e-07`)**; `p=2 PageRank` PureFP64 DNF `91.24s (1.32e-6)` → **`45.91s` CERTIFIED (`8.77e-07`, `>1.99×`)**; `p=1 TV` `8.88s -> 7.02s` (`1.26×`). Across `congress-bills`, `coauth-DBLP`, `coauth-MAG-Geology`: `1.77×–3.11×` (`p=2`) and `1.28×–1.62×` (`p=1`).
   - **B2 (7 Unclipped Real Hypergraphs + Guardrail G1 × 5 Holdout Seeds `[101, 202, 303, 404, 505]`)**:
     - Added official 7th real hypergraph `coauth-MAG-Geology` (`N=1,087,111, R=1,044,631, nnz=3,873,180, k_max=25, skew=314.4`; XGI GitLab SHA256 `c55f6f3556d75db83f429bcd749ca60823eb076037eed498487446487dbc848b`).
     - `p=2 Unweighted`: `Inc_rHPDHG_a0.0` sweeps **`8/8` graphs (`40/40` seeds certified)** vs `FusedADMM` (`35/40`); `amazon-reviews-full` `42.313±0.827s` (`5/5`) vs `90.305s` (`0/5` DNF, `>2.13×`).
     - `p=2 PageRank`: `Inc_rHPDHG_a0.0` beats `FusedADMM` on **`8/8` graphs** (`39/40` vs `21/40` certified); `Dual_BT_FISTA_OC` is fastest on smaller degree-weighted graphs while DNF on `amazon-reviews-full` (`0/5`, `91.77s`).
     - `p=1 TV`: `OverRelaxed_ADMM_1.5_Fused` wins **`7/8` graphs** (`amazon-reviews-full` `8.892±0.567s` vs `26.436s`, `2.97×`), `Inc_rHPDHG_a0.0` wins `trivago-clicks` (`0.219s` `5/5` vs `0.564s` `4/5`).
   - **B3 (Pre-Warmed Compiled 32-Thread Parallel CPU `Inc-rHPDHG` vs 1-Thread `Seq-RCDM` & Single RTX 4090)**:
     - Intel Xeon Platinum 8470Q (`1T -> 32T` verified `261.95 -> 57.13 ms/iter = 4.59×` true multicore scaling on `congress-bills-full`).
     - All `12/12` workloads across 6 real hypergraphs converged to `rel_gap <= 1e-6` on 32T CPU; single RTX 4090 achieves **`12.2×–166.2×`** vs 32T Xeon Platinum and **`15.5×–>388.5×`** vs 1T `Seq-RCDM`.
   - **B4 (Extended 11-Point Symmetric $\lambda$-Grid `[1e-4..1024.0]` Local Clustering)**:
     - `trivago-clicks` (`n=36`): BasePoly wins neutral `phi_AON` (`0.0087` vs `0.0098`, `p=4.27e-3`, `23/1/12`) & `phi_sub` (`0.0139` vs `0.0168`, `p=3.34e-7`, `31/1/4`); tuned CE wins `F1@AON` (`0.5489` vs `0.4048`, `p=0.0668`).
     - `walmart-trips` (`n=33`) & `coauth-DBLP-full` (`n=18`): tuned CE wins `phi_AON` (`p=3.79e-6` & `p=4.20e-4`) — honest negative boundaries preserved.
3. **A100-SXM4-80GB (1:2 FP64) Scaling Suite — 4/4 Large Graphs Complete (`results/tier2_a100_scaling.json`, `0.16 GPUh`, `src/run_tier2_a100.py`)**:
   - Executed under `a2r` `a100-gpu0 --job_class other` (MPS co-scheduled with ~23% FP32 background util — conservative lower bound on exclusive A100 speed).
   - Full `73.1M-nnz amazon-reviews-full`: `p=2` Newton kernel **`36.84 ms`** (`2.50×` vs 4090 `92.12 ms`); `p=2 Unweighted` PureFP64 **`22.20s`** (`1.95×` vs 4090) & `WS32->FP64` **`14.90s`** (`2.90×` vs 4090 FP64, exact `5.25e-07`); `p=2 PageRank` PureFP64 **`50.89s` CERTIFIED** & `WS32->FP64` **`32.21s` CERTIFIED** (`8.77e-07`, `>2.83×` vs 4090 FP64); `p=1 TV` `6.99s` FP64 / `6.31s` `WS32->FP64`.
   - `congress-bills-full`, `coauth-DBLP-full`, `coauth-MAG-Geology` all 3 workloads complete and certified `<= 1e-6`.
4. **5 Structured Publication Figure Datasets (`results/fig_data/fig{1..5}_*.{csv,json}`, `src/export_tier2_figures.py`)**:
   - All 5 CSV + JSON pairs exported cleanly (`192 KB` total).

---

## 2. Exact Pause Point & Resume Entry

Only **~0.14 GPUh (~8 min)** of A100 compute + final documentation/preflight remain before Gate 2 (`WRITE_CANDIDATE`):
1. **Remaining A100 sub-items** (`amazon_reviews_3seed_a100` & `amazon_reviews_discrete_dsfm_300s` in `src/run_tier2_a100.py`, ~8 min on `czh-a100-tun`; optionally re-time 4-graph scaling under exclusive `--job_class train` once an A100 card is free):
   - Entry on `czh-a100-tun` (`/home/ma-user/work/qll/AR103-09`): all 4 datasets (including SHA256-verified `amazon-reviews` and `coauth-MAG-Geology.json`) are already staged under `/home/ma-user/work/qll/AR103-09/data/`. Run via `a2r.pipelines.task_factory launch --machine configs/machine-a100-gpu*.yaml --owner qll-AR103-09-a100 --job_class train --vram_mib 24000 --rss_gib 32 -- env PYTHONPATH=/home/ma-user/work/qll/AR103-09/src TORCH_CUDA_ARCH_LIST=8.0 /opt/venv/bin/python3 -u /home/ma-user/work/qll/AR103-09/src/run_tier2_a100.py`.
2. **Re-run `python3 src/export_tier2_figures.py`** to populate `amazon_reviews_3seed_a100` and `amazon_reviews_discrete_dsfm_300s` into `results/fig_data/fig3_*.json`.
3. **Update `audit_manifest.json`** (fix historical headline #11 `trivago_symmetric_grid_phi_aon_wilcoxon_p` naming and add Tier-2 headlines from `tier2_4090_confirm.json` & `tier2_a100_scaling.json`), write **`TIER2_CONFIRM_REPORT.md`**, push to `remote-exp/AR103-09`, and run `audit_preflight.py --strict --stage confirm` on `g2` (`0 ERROR`).

---

## 3. Weight / Checkpoint Inventory & Remote Host State

- **Trained Neural Network Weights / Checkpoints**: **NONE (`0` files)** — `BasePoly-GPU` is a deterministic, exact convex/combinatorial CUDA solver with zero trained model parameters (nothing requires Hugging Face weight upload).
- **Remote Host Process & Disk Audit (2026-12-26 07:40 UTC)**:
  - `czh-a100-tun` (`/home/ma-user/work/qll/AR103-09`): **0 leftover processes** (PID `2503494`/`2502904` stopped cleanly, `a100-gpu0` queue slot released); `921 MiB` staged public datasets (`amazon-reviews`, `coauth-MAG-Geology`, `coauth-DBLP`, `congress-bills`) on 8.8 TiB free volume (`0` weight files).
  - `autodl-4090-48g-2` (`/root/qll/ar-exp/AR103-09`): **0 leftover processes**; `1.3 GiB` total (`908 MiB` public datasets + `365 MiB` venv) on 148 GiB free volume (`0` weight files).
  - `autodl-czh-2` (Part 0/1 host): offline/unreachable (`stale` on fleet board); had 0 leftover jobs after Part 1 completion (`0` weight files).
