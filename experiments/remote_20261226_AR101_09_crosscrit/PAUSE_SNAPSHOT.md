# AR101-09 (`CrossCrit`) Pause Snapshot (2026-12-26 07:40 UTC)

- **Branch / Draft PR**: `remote-exp/AR101-09` (Draft PR `#160`, title `[WIP / 完善中，暂勿合并或拆分]`, `main` untouched)
- **Previous Verified Commit**: `6c82b40f88b6ed76f45809b6844a1ff3a54a581a` (`g2 audit_preflight --strict --stage probe`: `0 ERROR / 1 WARN [G3]`)
- **Status at Pause**: All GPU processes cleanly exited and queue slots released (`0` running/queued jobs for `qll-AR101-09`). Ready for immediate resume on Plan A (`Procgen-Unlimited bossfight` 15M IMPALA-ResNet) upon coordinator budget approval.

---

## 1. Completed & Frozen Deliverables in Repo
All 3 Part 0 raw JSON artifacts are **frozen (0-byte untouched since `6c82b40`)**:
1. `results/part0a_math_and_controls.json` (`0.109 GPUh`, RTX PRO 6000, strict FP32 `allow_tf32=False`):
   - **A1 (P0-2 PG Unbiasedness & Paired `AdvNorm` Leak Audit)**: Exact PG bias `7.65e-08` (vs `Same-Ep-Retro` `89.95%` collapse); 40k-batch PPO `AdvNorm` audit reproduced External Audit #87's paired-MB leak (`B=4`: `90.3σ`, `B=16`: `37.7σ`) and verified `LaggedEMAScaler` seals it (`B=4`: `1.34σ`, `B=16`: `0.12σ`, `abs_bias=9.85e-5`; `no_sib_act`: `0.37σ`).
   - **A2 (P0-1/P0-3 Delayed-Reveal Crucible & Cache Drift Audit)**: `RawSiblingRingBuffer` live re-encoding eliminates `20.2×` post-MLP stale-cache rotation MSE blowup (`0.0` drift); `max_abs_delta_u = 0.0`; at `t_hide=25/40`, `CrossCrit-Ideal` reaches `90.1% / 88.0%` Oracle MSE reduction, `Concurrent-Trunc` drops to `63.1% / 40.5%`, and **`Lagged-Full` Twin-2 recovers to `81.1% / 78.5%`** vs `Veto-1c Causal-GRU (24.6% / 24.0%)` and 6-line `Veto-1b+ LOO-Affine (48.4% / 21.3%)`.
   - **A3 (Zero-Step Fallback & CartPole Controls)**: Step-0 zero-init & `n_s=0` fallback error `0.0`; `CartPole g=(10,10)` zero-mismatch regression `0.00%` (`CrossCrit-Lagged-Full 497.43` vs `B0 494.5`, `||u||_2=0.17`); `CartPole-Continuous-Gravity g~LogUniform[5,60]` saturated at `464–495`.
   - **A4 (P0-1 Honest Variable-Length Pool Telemetry)**: `Concurrent-FIFO` `T=256` worker switch rate `44.15%`, `n_s>0` coverage `99.99%`, `mean_lag=3.41` (P95 `11.0`), `pre_reveal(<80)_rate=23.05%`, `0` self-pair violations; `Lagged-Full` Twin-2 coverage `100.0%`, `mean_ns=484.0`.
2. `results/part0b_bw_wave1.json` (`0.355 GPUh`, `BipedalWalker-Unlimited 10/90`, `6.4M` steps, `seed=101`, 200 disjoint unseen terrains `seed_offset=10^8`):
   - `b0_vanilla (G=1)`: `-36.5` (`norm=259.4, hc=-69.4`), `oracle_multihead_pinned (L=100)`: `-30.5` (`norm=274.1, hc=-64.4`), `mode_oracle_1bit`: `-39.4` (`norm=278.1, hc=-74.7`), `crosscrit_concurrent`: `-43.3` (`norm=280.2, hc=-79.3`, wall `0.916× b0_vanilla`).
   - Root causes identified: (i) `6.4M` steps is too early for Hardcore (`oracle_multihead_pinned` only `+6.0 pts` ahead of `b0_vanilla`); (ii) `lambda_u=1e-2 * sum(u^2)` over-shrunk `||u||_2` to `0.102`.
3. `results/part0_procgen_smoke.json` (P0-5): Zero-`sudo` user-space build of `minqi/procgen@c5f19e9d` verified `4/4` non-navigation games (`bossfight`, `starpilot`, `bigfish`, `climber`) with `twin_t0_max_abs_diff = 0.0` and `info["level_seed"] == 424242`.
4. `novelty_audit_log.json` (P0-4: 36/36 G36-verified hits, `POISE` upgraded to NeurIPS 2026 `high` overlap) & `audit_manifest.json`.
5. `run_part0c_procgen_bossfight.py` (Plan A — ready to run):
   - Verified in a `1.024M`-step strict-FP32 smoke test on `autodl-pro6000-1` (`0.169 GPUh`, log `/root/qll/ar-exp/AR101-09/logs/part0c_smoke_1m_v2.log`):
     - `lambda_u = 1e-4 * u.pow(2).mean()` restored healthy latent norm: `crosscrit_concurrent` `||u||_2 = 1.178`, `crosscrit_lagged_full` `||u||_2 = 1.048`;
     - Wall-clock overhead on 626k IMPALA-ResNet (`--arch large`, `reset_at_index(i)` + `step_async` + `channels_last` strict FP32): `crosscrit_concurrent` **`1.009×`** (`193.6s` vs `b0_twin 191.9s`), `crosscrit_lagged_full` **`1.103×`** (`211.7s`), peak VRAM `~10.1 GiB`, peak RSS `2.70 GiB`;
     - Measured throughput under 3-job MPS sharing: `5,290–5,337 sps` -> projected `~0.78–0.86 GPUh` per 15M arm (`~5.6 GPUh` for all 7 arms; ~`2.2–2.8 GPUh` for Wave 1 4-arm gate).

## 2. Remote Environment & Weight Inventory (`autodl-pro6000-1`)
- **Checkpoints / Weights**: **None** (Part 0 & 1M smoke scripts evaluated online without saving model `.pt`/`.tar` checkpoints -> `0` weight files requiring Hugging Face upload).
- **Reusable Zero-`sudo` Remote Environments** (kept intact for instant resume):
  - `/root/qll/ar-exp/AR101-09/venv` (Python 3.12 + `torch 2.8.0+cu128` + `box2d-py` + `cffi` + `gym==0.26.2`)
  - `/root/qll/ar-exp/AR101-09/procgen_env` (conda Qt5 5.15 + `libstdc++.so.6` for `LD_PRELOAD`)
  - `/root/qll/ar-exp/AR101-09/procgen_build/minqi-procgen` (pre-compiled `libenv.so`)

## 3. Exact Resume Command (Once Coordinator Approves Wave 1 Budget)
```bash
export PYTHONPATH=/root/a2r-gpu-queue/a2r-reaper
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH=/root/qll/ar-exp/AR101-09/procgen_env/lib:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/root/qll/ar-exp/AR101-09/procgen_env/lib/libstdc++.so.6
/root/miniconda3/bin/python /root/qll/ar-exp/AR101-09/launch_via_queue.py launch \
  --machine configs/machine-pro6000-gpu0.yaml --owner qll-AR101-09 --job_class other \
  --vram_mib 12000 --rss_gib 10 --log /root/qll/ar-exp/AR101-09/logs/part0c_wave1.log \
  -- /root/qll/ar-exp/AR101-09/venv/bin/python -u \
     /root/qll/ar-exp/AR101-09/experiments/remote_20261226_AR101_09_crosscrit/run_part0c_procgen_bossfight.py \
     --out /root/qll/ar-exp/AR101-09/experiments/remote_20261226_AR101_09_crosscrit/results/part0c_procgen_bossfight_15m.json \
     --env-name bossfight --seed 101 --num-env-steps 15000000 --eval-every-steps 3000000 --lambda-u 1e-4 \
     --arms b0_vanilla oracle_multihead_pinned crosscrit_lagged_full crosscrit_concurrent
```
