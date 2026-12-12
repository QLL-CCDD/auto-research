#!/usr/bin/env bash
set -euo pipefail
export MODELSCOPE_CACHE=/root/gpufree-data/ms_cache
export HF_HOME=/root/gpufree-data/hf_cache
export MUJOCO_GL=osmesa
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/rua_research/rua02_phytype_runtime
mkdir -p results logs
/opt/conda/bin/python run_stage3_clean.py \
  --model_path /root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master \
  --model_tag Qwen3-4B \
  --out_json results/rua02_stage3_clean_4b_fp32.json \
  --episodes_per_task_seed 12 \
  --seeds 0,1,2 \
  2>&1 | tee logs/rua02_stage3_4b.log
