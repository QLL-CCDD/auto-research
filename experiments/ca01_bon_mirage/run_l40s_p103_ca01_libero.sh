#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/root/gpufree-data/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

SUITE="${1:-libero_10}"
WORK_DIR=/root/gpufree-data/contrarian_2026/ca01_bon_mirage
OUT_JSON="${WORK_DIR}/results/p104_ca01_bon_mirage_${SUITE}_pi05.json"
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/env312/bin/python

echo "[C-A1 P104 ${SUITE}] Step 1: 0-GPU SAC Unit Tests (U1-U5)"
"${PY}" -u "${WORK_DIR}/run_p103_ca01_bon_mirage_libero.py" --unit_test

echo "[C-A1 P104 ${SUITE}] Step 2: Strict FP32 LIBERO Cross-Benchmark N=8 Mirage Audit (Pi0.5 3.3B)"
"${PY}" -u "${WORK_DIR}/run_p103_ca01_bon_mirage_libero.py" \
  --suite "${SUITE}" \
  --trials_per_task 2 \
  --n_cand 8 \
  --fork_indices "0,4" \
  --mid_trials_per_task 1 \
  --gate_a_states 10 \
  --max_steps 400 \
  --replan_steps 10 \
  --seed 7 \
  --resume \
  --out_json "${OUT_JSON}"
