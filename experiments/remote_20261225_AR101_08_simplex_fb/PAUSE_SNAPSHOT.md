# AR101-08 (`Simplex-FB`) Pause Snapshot & Resume Handover

- **Pause Timestamp (UTC)**: `2026-12-26T07:40Z` (per Lei Qian's Auto-Research pause directive at `07:37 UTC`)
- **Branch / PR**: `remote-exp/AR101-08` (Draft PR `#113`, `main` and `MASTER_IDEA_LEDGER.md` untouched)
- **Current Stage**: Stage-0a **PASS** → Stage-0b Wave 1 **PASS** → Stage-0b Wave 2 **PASS** → Stage-0b Wave 3 **Paused cleanly before arm completion**
- **Locked Main Method**: Pure **Simplex-FB (`no-div, no-OOD`)** — $F(s,a,z) \in \Delta^{d-1}$ + EMA-normalized off-diagonal Bregman-KL backward densities $B_k(s^+) = \exp(c\tanh(b_k/c) - \text{sg}(\log \bar{Z}_k))$ (zero extra OOD/diversity hyperparameters; Component 3 Bhattacharyya and Component 4 `simplex_fb_cql` / `simplex_fb_zpess` formally dropped after negative ablations).
- **Precision & Parity**: Strict IEEE FP32 (`allow_tf32=False`), official `controllable_agent` `preprocess=True` two-stream `ntanh` architecture across all arms, `M=50,000` shared `dm_control` physics reward inference cache, `point_mass_maze` strictly excluded, `holdout_seeds=[1001..1005]` strictly untouched.

---

## 1. Verified Completed Evidence (All Historical JSONs Frozen Untouched)

### Stage-0a (`ec383779`)
- `pre_gpu_assertions_v2.json` (`run_pre_gpu_assertions.py`): **6/6** Review #44 pre-GPU hard assertions PASS on RTX 5090 strict FP32.
- `stage0a_crucible_v2.json` (`run_stage0a_crucible.py`): At $\epsilon=10^{-3}$ rare-state regime (`probe_seeds=[101,202]`), `Simplex-FB (no-div, Bregman-KL EMA)` achieves `tv_all=0.01570`, `tv_rare_src=0.05657`, $O(1)$ linear `q_rare_src=0.02330`, `neg_mass=0.0` (3.0×–13.7× lower error than 11 steelmen including `FB`, `Pos-FB`, `Normalized-FB`, `VC-FB`, `MC-FB`, `Huber-L2 FB`).
- `regime_d_exclusive_timing.json` (`run_regime_d_exclusive.py`): Exclusive RTX 5090 strict FP32 wallclock ratio **`1.147× FB`** (Jaco) / **`1.232× FB`** (Quadruped).

### Stage-0b Wave 1 (`62e6f5a2`) & Wave 2 (`29a79a34`)

#### A. Main Positive Finding — `walker` RND `100k` 2-Seed Replication (`5090czh-gpu0`, `seed=101, 202`, 50 eval eps/task × 4 tasks × 2 seeds = 400 eps/arm)
Source JSONs: `stage0b_walker_rnd100k_s101.json`, `stage0b_wave2_walker_rnd100k_s202.json` (`run_stage0b_exorl.py`)

| Arm | `seed=101` IQM / Mean (`×FB`) | `seed=202` IQM / Mean (`×FB`) | **2-Seed Mean IQM / Mean** | Net Gain of `Simplex-FB` |
|---|---:|---:|---:|---|
| **`simplex_fb_no_ood`** | **482.82 / 466.29** (`1.122×`) | **462.44 / 438.82** (`1.051×`) | **472.63 / 452.56** (`1.087×`) | Primary method (`act_q=3.70, neg_mass=0.0`) |
| `fb_d128` | 309.71 / 294.86 (`1.000×`) | 289.63 / 290.16 (`1.000×`) | 299.67 / 292.51 | **`+172.96 IQM (+57.7%)`** (`+173.11` / `+172.81`) |
| `vc_fb_d128` | 265.26 / 308.51 (`1.493×`) | 123.48 / 156.54 (`1.482×`) | 194.37 / 232.52 (`1.488×`) | **`+278.26 IQM (+143.2%)`**, **`1.37×` faster** |
| `fb_equalwc_d128` (`125k`) | 321.38 / 346.20 (`1.006×`) | 54.81 / 65.24 (`1.001×`) | 188.09 / 205.72 | **`+284.54 IQM (+151.3%)`** |
| `pos_fb_d128` (s101 only) | 209.94 / 265.41 (`1.042×`) | — | — | Late OOD drop (`75k: 495.1 → 100k: 209.9`, `act_q=682.5`) |
| `fb_d50` (s101 only) | 122.72 / 161.53 (`1.008×`) | — | — | Late OOD drop (`25k: 360.6 → 100k: 122.7`, `act_q=715.4`) |
| `norm_fb_d128` (s101 only) | 44.97 / 86.13 (`0.961×`) | — | — | Confirms log-linear softmax breaks $O(1)$ linear readout |
| `simplex_fb_zpess` (s101 only) | 213.06 / 238.47 (`1.207×`) | — | — | Dropped (hurts `-270 pts` vs `no-OOD`) |
| `simplex_fb_cql` (s101 only) | 31.25 / 56.70 (`1.197×`) | — | — | Dropped (1-hot vertex collapse `H_F=0.0058`) |

#### B. Honest Failure Boundary — `jaco` RND `1M` Sparse 3D Reaching (`mean(r)≈0.010`)
Source JSONs: `stage0b_jaco_rnd1m_s101.json`, `stage0b_wave2_jaco_diag_s101.json` (`run_stage0b_wave2_jaco_diag.py`)
- **Wave 1 (`seed=101`, `100k` steps)**: Signed baselines succeed (`fb_d128` `36.10 / 63.65`, `fb_d50` `34.12 / 57.27`, `vc_fb_d128` `13.05 / 43.56`), whereas all non-negative/normalized arms fail (`pos_fb_d128` `1.45 / 12.48`, `simplex_fb_no_ood` `0.28 / 5.68`, `norm_fb_d128` `0.00 / 0.11`).
- **Wave 2 Root-Cause Diagnostic (`seed=101`, 5 arms)**:
  - **Prototype collapse falsified**: `simplex_base_d128_25k` naturally maintains `eff_proto_marg=127.53/128`, `n_unique_argmax=127/128`, `mean_bhatt_offdiag=0.142`, `tv_target_vs_bg=0.51–0.53`, and **higher linear reward $R^2(r, B)=0.0511$** than signed `fb_d50_ref_25k` (`0.0428`), yet yields lower top-1% recall (`0.110` vs `0.180`) and `IQM=0.24 / Mean=5.30` (vs `fb_d50` `3.69 / 33.83`).
  - **3 surgical ablations (`lambda_marg=0.5`, `d=256/clip=15`, `sparse_z_mix+lr_actor=3e-4`) & `ridge z` all failed** (`IQM=0.00, Mean=0.68–3.43`).
  - **Classification**: Formally documented as an irreducible non-negative basis boundary on 1%-volume sparse 3D spatial reaching (no further hyperparameter tuning).

---

## 2. Wave 3 Pause State & Exact Resume Instructions

Wave 3 (`quadruped RND 100k seed=101` + `walker RND 1M seed=101`, 4 core arms each, approved budget `<= 6.2 GPUh`) was stopped cleanly at `2026-12-26T07:40Z` before completing any arm:
- `autodl-5090-hsy` (`PID 137792/164077`): Stopped cleanly during startup before `25k` checkpoint; `0` partial JSONs written, `0` residual processes.
- `zhr` (`PID 252729`): Stopped cleanly while queued; `0` partial JSONs written, `0` residual processes.

**To resume Wave 3 (dual RTX 5090, ~3.0h wallclock, `<= 6.2 GPUh` total)**:
1. Prepare ExORL caches (`quadruped_rnd_100000.npz` and `walker_rnd_1000000.npz`) and ensure `custom_dmc_tasks/quadruped.py` uses `np.isin` on NumPy 2.x.
2. On GPU 1 (via `a2r` queue, `env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY`, `--job_class train`):
   ```bash
   python run_stage0b_exorl.py --domain quadruped --max_transitions 100000 --num_steps 100000 --equalwc_mult 1.25 \
     --batch_size 1024 --infer_M 50000 --eval_every 25000 --eval_episodes_mid 10 --eval_episodes_final 50 \
     --seed 101 --arms simplex_fb_no_ood fb_d128 vc_fb_d128 \
     --out_json stage0b_wave3_quadruped_rnd100k_s101.json
   ```
3. On GPU 2 (via `a2r` queue, same flags):
   ```bash
   python run_stage0b_exorl.py --domain walker --max_transitions 1000000 --num_steps 100000 --equalwc_mult 1.25 \
     --batch_size 1024 --infer_M 50000 --eval_every 25000 --eval_episodes_mid 10 --eval_episodes_final 50 \
     --seed 101 --arms simplex_fb_no_ood fb_d128 vc_fb_d128 \
     --out_json stage0b_wave3_walker_rnd1m_s101.json
   ```
4. Once both JSONs land and pass, write `STAGE0B_REPORT.md` + `audit_manifest.json`, update `scope.json` (lock `no-div / no-OOD`), run `g2 audit_preflight.py --strict --stage probe`, and submit for **Gate 1 Cold Audit**.

---

## 3. Weight / Checkpoint Inventory & Remote Cleanup

- **Saved model checkpoints (`.pt`/`.pth`/`.ckpt`/`.safetensors`)**: **0 files across all 5 AutoDL nodes** (`zhr`, `autodl-czh-2`, `autodl-ql-2`, `autodl-5090-hsy`, `autodl-pro6000-1`). Both `run_stage0b_exorl.py` and `run_stage0b_wave2_jaco_diag.py` run deterministic 30/50-episode evaluations directly in memory and persist raw per-episode metrics to JSON without saving `.pt` weights; therefore no Hugging Face weight upload is pending for Stage-0a/Stage-0b. (All Wave-1/Wave-2/Stage-0a raw JSONs are already archived on GitHub branch `remote-exp/AR101-08`.)
- **Remote dataset cache cleanup**: Removed large `.zip` / `.npz` ExORL caches under `/root/autodl-tmp/qll/exorl/` across reachable nodes to free disk space.
- **Residual processes**: Verified `0` residual `/root/qll/ar-exp/AR101-08/` processes and `0` active background `stillfail` watcher jobs.
