#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/root/gpufree-data/hf_cache
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BACKBONE="${1:-pi05}"
WORK_DIR=/root/gpufree-data/contrarian_2026/ca01_bon_mirage
OUT_JSON="${WORK_DIR}/results/p99_ca01_bon_mirage_${BACKBONE}.json"
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/venv_mw/bin/python

echo "[C-A1 P99 ${BACKBONE}] Step 1: 0-GPU SAC Unit Tests (U1-U6)"
"${PY}" -u "${WORK_DIR}/run_p99_ca01_bon_mirage_pilot.py" --unit_test

echo "[C-A1 P99 ${BACKBONE}] Step 2: Strict FP32 MetaWorld-MT50 Stratified-16 N=8 Audit (t*=0 & t*=20)"
"${PY}" -u "${WORK_DIR}/run_p99_ca01_bon_mirage_pilot.py" \
  --backbone "${BACKBONE}" \
  --task_set stratified16 \
  --trials_per_task 2 \
  --n_cand 8 \
  --fork_indices "0,4" \
  --mid_trials_per_task 1 \
  --gate_a_states 16 \
  --max_steps 200 \
  --replan_steps 5 \
  --seed 7 \
  --resume \
  --out_json "${OUT_JSON}"
