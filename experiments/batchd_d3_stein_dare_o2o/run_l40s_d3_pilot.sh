#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

WORK_DIR=/root/gpufree-data/contrarian_2026/batchd_d3_stein_dare_o2o
mkdir -p "${WORK_DIR}/results"

PY=/opt/conda/bin/python

echo "[BATCH-D D3] Step 1: 0-GPU Mathematical & 0-BPTT Unit Tests (T1-T6)"
CUDA_VISIBLE_DEVICES="" "${PY}" "${WORK_DIR}/run_d3_stein_dare_3d_pilot.py" --unit_test

echo "[BATCH-D D3] Step 2: 7-DoF Franka Panda 3D RoboMimic Sparse 0/1 O2O RL (Gate-A Seed0 Fuse -> 3-Seed Square + Can)"
"${PY}" "${WORK_DIR}/run_d3_stein_dare_3d_pilot.py" \
  --data_dir /root/gpufree-data/robomimic_data \
  --tasks square can \
  --seeds 0 1 2 \
  --total_chunks 6000 \
  --utd 8 \
  --n_workers 16 \
  --out_json "${WORK_DIR}/results/p100_batchd_d3_stein_dare_3d.json"
