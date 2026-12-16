#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/nv1_54:/root/gpufree-data/pydeps:${PYTHONPATH:-}"
export MUJOCO_GL="egl"
export OMP_NUM_THREADS=4
mkdir -p /workspace/nv1_54/results
/opt/conda/bin/python -u /workspace/nv1_54/stage0a_probe.py \
  --probe-seed 0 \
  --sac-steps 48000 \
  --ppo-steps 96000 \
  --eval-episodes 50 \
  --out /workspace/nv1_54/results/stage0a_probe_results.json
