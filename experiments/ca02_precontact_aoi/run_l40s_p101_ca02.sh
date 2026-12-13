#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/root/gpufree-data/hf_cache
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

WORK_DIR=/root/gpufree-data/contrarian_2026/ca02_precontact_aoi
OUT_JSON="${WORK_DIR}/results/p101_ca02_aoi_libero_pi05.json"
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/env312/bin/python

echo "[C-A2 P101] Step 1: 0-GPU SAC Unit Tests"
"${PY}" -u "${WORK_DIR}/run_p101_ca02_aoi_pilot.py" --unit_test

echo "[C-A2 P101] Step 2: Strict FP32 LIBERO-10 + LIBERO-Object Burst-Latency 6-Arm Showdown (Pi0.5 3.3B)"
"${PY}" -u "${WORK_DIR}/run_p101_ca02_aoi_pilot.py" \
  --suites "libero_10,libero_object" \
  --trials_per_task 2 \
  --max_steps 350 \
  --seed 7 \
  --resume \
  --out_json "${OUT_JSON}"
