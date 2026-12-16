#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/nv1_56:/root/gpufree-data/pydeps:${PYTHONPATH:-}"
export MUJOCO_GL="egl"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p /workspace/nv1_56/results
/opt/conda/bin/python -u /workspace/nv1_56/stage0a_probe.py \
  --probe-seed 0 \
  --train-steps 120000 \
  --eval-episodes 50 \
  --n-workers 8 \
  --fast4 \
  --out /workspace/nv1_56/results/stage0a_v2_results.json
