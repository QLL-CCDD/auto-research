#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace/nv1_58:/root/gpufree-data/pydeps:${PYTHONPATH:-}"
export MUJOCO_GL="egl"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p /workspace/nv1_58/results
/opt/conda/bin/python -u /workspace/nv1_58/stage0a_probe.py \
  --probe-seed 0 \
  --train-steps 288000 \
  --eval-episodes 50 \
  --n-workers 8 \
  --out /workspace/nv1_58/results/stage0a_probe_results.json
