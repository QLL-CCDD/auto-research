#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/root/gpufree-data/hf_cache
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BACKBONE="${1:-pi0}"
WORK_DIR=/root/gpufree-data/contrarian_2026/ca03_latent_momentum
OUT_JSON="${WORK_DIR}/results/p100_ca03_momentum_${BACKBONE}.json"
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/venv_mw/bin/python

echo "[C-A3 P100 ${BACKBONE}] Step 1: 0-GPU SAC Unit Tests"
"${PY}" -u "${WORK_DIR}/run_p100_ca03_momentum_pilot.py" --unit_test

echo "[C-A3 P100 ${BACKBONE}] Step 2: Strict FP32 MetaWorld Multimodal-16 7-Arm Veto-1 Showdown"
"${PY}" -u "${WORK_DIR}/run_p100_ca03_momentum_pilot.py" \
  --backbone "${BACKBONE}" \
  --task_set multimodal16 \
  --trials_per_task 2 \
  --replan_steps 2 \
  --max_steps 200 \
  --seed 7 \
  --resume \
  --out_json "${OUT_JSON}"
