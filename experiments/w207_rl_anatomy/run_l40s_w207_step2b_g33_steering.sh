#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

WORK_DIR=/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy
PY=/root/gpufree-data/vla_flow_tts/venv_mw/bin/python
OUT_JSON="${WORK_DIR}/results/w207_step2b_g33_steering_sweep.json"
mkdir -p "${WORK_DIR}/results"

echo "[W2-07 STEP 2B G33+2611 SWEEP] Step 0: 0-GPU Unit Tests (U1-U9)"
"${PY}" -u "${WORK_DIR}/run_w207_step2_3_fair_rl.py" --unit_test

echo "[W2-07 STEP 2B G33+2611 SWEEP] Step 1: Strict FP32 (TF32=OFF, cuDNN deterministic) 200-step 6-Arm Sweep (G33 RMS-Span25 x3 + arXiv:2611.26627 BlockSteering x3)"
"${PY}" -u "${WORK_DIR}/run_w207_step2_3_fair_rl.py" \
  --stage step2b_g33_steering_sweep \
  --max_steps 200 \
  --eval_max_steps 200 \
  --replan_steps 5 \
  --num_steps 5 \
  --num_iters 15 \
  --tasks_per_iter 6 \
  --eval_every 15 \
  --lr_schedule adaptive_kl \
  --seed 7 \
  --span25_sweep_lrs "5e-5,2e-4,8e-4" \
  --steering_sweep_lrs "2e-4,1e-3,5e-3" \
  --resume \
  --out_json "${OUT_JSON}"
