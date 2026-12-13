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
OUT_JSON="${WORK_DIR}/results/w207_step1_gateW1_maxsteps200.json"
mkdir -p "${WORK_DIR}/results"

echo "[W2-07 STEP 1 GATE-W1] Step 0: 0-GPU Unit Tests (U1-U5)"
"${PY}" -u "${WORK_DIR}/run_w207_step1_gateW1_maxsteps200.py" --unit_test

echo "[W2-07 STEP 1 GATE-W1] Step 1: Strict FP32 MT50 max_steps=200 5-Arm Anti-Timeout-Mirage Audit"
"${PY}" -u "${WORK_DIR}/run_w207_step1_gateW1_maxsteps200.py" \
  --max_steps 200 \
  --replan_steps 5 \
  --num_steps 5 \
  --trials_per_task 2 \
  --seed 7 \
  --resume \
  --out_json "${OUT_JSON}"
