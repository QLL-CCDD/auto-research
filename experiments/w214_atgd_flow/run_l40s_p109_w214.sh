#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUTF8=1

WORKDIR="/root/gpufree-data/contrarian_2026/w214_atgd_flow"
PY="/root/gpufree-data/vla_flow_tts/env312/bin/python"
mkdir -p "${WORKDIR}/results"

# Pre-flight self-checks (SAC P1-3)
"${PY}" -u "${WORKDIR}/run_p109_w214_atgd_pilot.py" --unit_test
"${PY}" -u "${WORKDIR}/run_p109_w214_atgd_pilot.py" --env_smoke --gl osmesa

# Main Strict-FP32 Tier-1 Training + Paired CRN 3D Closed-Loop Probe
"${PY}" -u "${WORKDIR}/run_p109_w214_atgd_pilot.py" \
  --img_hdf5 "/root/gpufree-data/robomimic_data/can_ph_image_84.hdf5" \
  --lowdim_hdf5 "/root/gpufree-data/robomimic_data/can_ph_low_dim_v141.hdf5" \
  --n_train_demos 50 \
  --n_val_demos 30 \
  --total_steps 4000 \
  --eval_steps "2000,4000" \
  --batch_size 128 \
  --lr 1.5e-4 \
  --weight_decay 1e-4 \
  --ema_decay 0.995 \
  --atgd_sigma2 0.01 \
  --min_snr_gamma 5.0 \
  --n_eval 50 \
  --n_workers 8 \
  --gl osmesa \
  --seed 0 \
  --fuse1_min_gain_pp 10.0 \
  --fuse2_min_primary_margin_pp 5.0 \
  --resume \
  --out_json "${WORKDIR}/results/p109_w214_atgd_pilot.json"
