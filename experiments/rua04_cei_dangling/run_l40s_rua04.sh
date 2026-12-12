#!/usr/bin/env bash
set -euo pipefail
export MODELSCOPE_CACHE=/root/gpufree-data/ms_cache
export HF_HOME=/root/gpufree-data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/contrarian_2026/rua04_cei_dangling
mkdir -p results logs
/opt/conda/bin/python run_pilot.py \
  --model_path /root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master \
  --out_json results/rua04_cei_qwen3_4b_fp32_pilot.json \
  --seeds 0,1,2 \
  --episodes_per_cell 4 \
  --frictions 0.16,0.28,0.45 \
  --max_turns 5 \
  2>&1 | tee logs/rua04_pilot.log
