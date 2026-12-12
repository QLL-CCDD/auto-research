#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/root/gpufree-data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=/root/gpufree-data/vla_flow_tts/VLA-CF:${PYTHONPATH:-}
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/contrarian_2026/geo01_kms_gl
mkdir -p results logs
/root/gpufree-data/vla_flow_tts/env312/bin/python run_stage3_libero.py \
  --out_json results/geo01_stage3_libero_main.json \
  2>&1 | tee logs/geo01_stage3_libero.log
