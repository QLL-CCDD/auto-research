#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH=/root/gpufree-data/vla_flow_tts/VLA-CF:/root/gpufree-data/vla_flow_tts/exp_d3_conformal:${PYTHONPATH:-}

WORK_DIR=/root/gpufree-data/contrarian_2026/w206_sec_clock
OUT_JSON="${WORK_DIR}/results/p94_w206_sec_pilot.json"
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/env312/bin/python

echo "[W2-06 SEC] Step 1: 0-GPU Physics & Redline Unit Tests"
"${PY}" "${WORK_DIR}/run_w206_sec_pilot.py" --unit_test

# Step 2 (--smoke) skipped per SAC audit note: Step 3 Arm 1 (nominal__vanilla_timeclock)
# runs the identical FP32 sanity check without paying an extra ~50s 3.3B model reload.

echo "[W2-06 SEC] Step 2: Gate A (5-Min Dual Early-Stop) + Part 2 Full Pilot"
"${PY}" "${WORK_DIR}/run_w206_sec_pilot.py" --out_json "${OUT_JSON}" --seed 7 --horizon 10
