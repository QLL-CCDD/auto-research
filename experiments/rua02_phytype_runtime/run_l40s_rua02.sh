#!/usr/bin/env bash
set -euo pipefail
export MODELSCOPE_CACHE=/root/gpufree-data/ms_cache
export HF_HOME=/root/gpufree-data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/rua_research/rua02_phytype_runtime
mkdir -p results logs
/opt/conda/bin/python run_pilot.py \
  --out_json results/rua02_qwen3_4b_fp32_pilot.json \
  --episodes_per_cell 10 \
  --seeds 0,1,2 \
  --noise_scales 0.25,0.8,1.6 \
  2>&1 | tee logs/rua02_pilot.log
