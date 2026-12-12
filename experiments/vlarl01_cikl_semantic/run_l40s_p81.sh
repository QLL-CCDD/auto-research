#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export PYTHONPATH=/root/gpufree-data/vla_flow_tts/VLA-CF:/root/gpufree-data/vla_flow_tts/exp_d3_conformal:${PYTHONPATH:-}
export TOKENIZERS_PARALLELISM=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

WORK=/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic
PY=/root/gpufree-data/vla_flow_tts/env312/bin/python

echo "[$(date '+%F %T')] Checking checkpoints..."
if [ ! -f "${WORK}/checkpoints/DOWNLOAD_DONE" ]; then
    echo "[ERROR] Missing ${WORK}/checkpoints/DOWNLOAD_DONE"
    exit 1
fi

echo "[$(date '+%F %T')] Checkpoints ready. Running P81 smoke verification first..."
${PY} "${WORK}/run_p81_vlarl_cf.py" \
    --smoke \
    --out_json "${WORK}/results/p81_smoke.json"

echo "[$(date '+%F %T')] Smoke PASSED. Launching full P81 (n=30 standard + n=90 LIBERO-CF paired CRN)..."
${PY} "${WORK}/run_p81_vlarl_cf.py" \
    --out_json "${WORK}/results/p81_frontier03_vlarl_cf.json"

echo "[$(date '+%F %T')] P81 COMPLETED."
