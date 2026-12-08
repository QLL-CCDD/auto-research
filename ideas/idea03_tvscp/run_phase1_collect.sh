#!/usr/bin/env bash
set -euo pipefail

# Phase 1A (qianlei-1 / 4090_first_use): libero_10 (10 tasks x 8 trials = 80 eps, fast 1-step vel probe only)
# + TV-SCP offline evaluation + held-out calibrator export (ep_idx < 4).
SHARED="/root/autodl-tmp/vla_shared"
EXP_DIR="${SHARED}/exp_d3_conformal"
DATA_DIR="${EXP_DIR}/data"
mkdir -p "${DATA_DIR}"

echo "=== [Phase 1A.1] Collecting libero_10 (10 tasks x 8 trials, replan=10, 256x256, FP32, vel1 probe) ==="
bash "${EXP_DIR}/run_d3_job.sh" collect_trajectories.py \
  --suite libero_10 \
  --num-trials 8 \
  --max-tasks 10 \
  --replan-steps 10 \
  --n-probe 5 \
  --no-compute-ode-probe \
  --seed 7 \
  --out-dir "${DATA_DIR}" \
  --tag libero10_t8_r10

echo "=== [Phase 1A.2] Offline TV-SCP evaluation & calibrator export on libero_10 ==="
bash "${EXP_DIR}/run_d3_job.sh" conformal_eval.py \
  --data-json "${DATA_DIR}/libero10_t8_r10.json" \
  --n-splits 20 \
  --cal-frac 0.5 \
  --n-bins 5 \
  --ema-beta 0.35 \
  --min-k 3 \
  --cal-ep-idx-lt 4 \
  --export-cal-json "${DATA_DIR}/cal_libero10.json"

echo "=== [Phase 1A DONE] ==="
