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
OUT_JSON="${WORK_DIR}/results/w207_step2_lr_sweep.json"
mkdir -p "${WORK_DIR}/results"

echo "[W2-07 STEP 2 LR-SWEEP] Step 0: 0-GPU Unit Tests (U1-U7)"
"${PY}" -u "${WORK_DIR}/run_w207_step2_3_fair_rl.py" --unit_test

echo "[W2-07 STEP 2 LR-SWEEP] Step 1: Strict FP32 (TF32=OFF) Fair LR Sweep (8 arms x 15 iters x 24 rollouts, MT50 n=100 blind eval)"
"${PY}" -u "${WORK_DIR}/run_w207_step2_3_fair_rl.py" \
  --stage step2_lr_sweep \
  --max_steps 100 \
  --eval_max_steps 100 \
  --replan_steps 5 \
  --num_steps 5 \
  --num_iters 15 \
  --tasks_per_iter 6 \
  --eval_every 15 \
  --seed 7 \
  --sweep_lrs "2e-5,5e-5,2e-4" \
  --span25_sweep_lrs "2e-3,2e-2" \
  --resume \
  --out_json "${OUT_JSON}"
