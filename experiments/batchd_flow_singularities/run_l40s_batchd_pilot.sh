#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

WORK_DIR=/root/gpufree-data/contrarian_2026/batchd_flow_singularities
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/venv_mw/bin/python

echo "[BATCH-D] Step 1: 0-GPU Mathematical & Veto-3 Firewall Unit Tests (U1-U8)"
"${PY}" "${WORK_DIR}/run_batchd_flow_singularities_pilot.py" --unit_test

echo "[BATCH-D] Step 2: 3.6B Pi0.5-MetaWorld-SFT Strict-FP32 Gate A (n=32) -> Full MT50 (n=150)"
"${PY}" "${WORK_DIR}/run_batchd_flow_singularities_pilot.py" \
  --arch pi05 \
  --out_json "${WORK_DIR}/results/p99_batchd_pi05_mt50_fp32.json" \
  --seed 7 \
  --gate_a_trials 2 \
  --full_trials 2

echo "[BATCH-D] Step 3: 3.3B Pi0-MetaWorld-SFT Cross-Architecture Strict-FP32 Gate A (n=32) -> Full MT50 (n=150)"
"${PY}" "${WORK_DIR}/run_batchd_flow_singularities_pilot.py" \
  --arch pi0 \
  --out_json "${WORK_DIR}/results/p99_batchd_pi0_mt50_fp32.json" \
  --seed 7 \
  --gate_a_trials 2 \
  --full_trials 2
