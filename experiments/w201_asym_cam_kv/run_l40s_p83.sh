#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export PYTHONPATH=/root/gpufree-data/vla_flow_tts/VLA-CF:${PYTHONPATH:-}
export TOKENIZERS_PARALLELISM=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

WORK=/root/gpufree-data/contrarian_2026/w201_asym_cam_kv
PY=/root/gpufree-data/vla_flow_tts/env312/bin/python

echo "[$(date '+%F %T')] Running P83 smoke + 60s Amdahl micro-benchmark..."
${PY} "${WORK}/run_p83_asym_cam_kv.py" \
    --smoke \
    --out_json "${WORK}/results/p83_smoke.json"

echo "[$(date '+%F %T')] Smoke PASSED. Launching full P83 (LIBERO 4 suites, n=24 paired CRN x 10 methods)..."
${PY} "${WORK}/run_p83_asym_cam_kv.py" \
    --out_json "${WORK}/results/p83_w201_asym_cam_kv.json"

echo "[$(date '+%F %T')] P83 COMPLETED."
