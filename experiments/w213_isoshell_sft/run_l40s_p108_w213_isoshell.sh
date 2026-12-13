#!/usr/bin/env bash
set -euo pipefail

# W2-13 (P108): ISO-SHELL SFT Tier-1 Pilot Launcher on l40s-1
# Hard-locks the ONLY interpreter with lerobot + metaworld + mujoco EGL: venv_mw/bin/python
PYTHON_BIN="/root/gpufree-data/vla_flow_tts/venv_mw/bin/python"
WORK_DIR="/root/gpufree-data/vla_flow_tts/exp_w213_isoshell_sft"
SCRIPT_PATH="${WORK_DIR}/run_p108_w213_isoshell_sft_pilot.py"
OUT_JSON="${WORK_DIR}/results/p108_w213_isoshell_sft_pilot.json"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "${WORK_DIR}/results"

echo "[P108 LAUNCH] $(date '+%Y-%m-%d %H:%M:%S %Z') | python=${PYTHON_BIN}"
sha256sum "${SCRIPT_PATH}"

"${PYTHON_BIN}" "${SCRIPT_PATH}" --unit_test
"${PYTHON_BIN}" "${SCRIPT_PATH}" --mw_preflight_only
"${PYTHON_BIN}" "${SCRIPT_PATH}" --resume --out_json "${OUT_JSON}" "$@"
