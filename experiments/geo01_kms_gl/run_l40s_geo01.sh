#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/root/gpufree-data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/contrarian_2026/geo01_kms_gl
mkdir -p results logs
/opt/conda/bin/python run_pilot.py \
  --models depth-anything/Depth-Anything-V2-Small-hf,depth-anything/Depth-Anything-V2-Base-hf \
  --out_json results/geo01_kms_gl_fp32_pilot.json \
  --seeds 0,1,2 \
  --episodes_per_cell 6 \
  --tolerances_mm 24,14,8 \
  2>&1 | tee logs/geo01_pilot.log
