#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/root/gpufree-data/vla_flow_tts/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export PYTHONPATH=/root/gpufree-data/vla_flow_tts/VLA-CF:/root/gpufree-data/vla_flow_tts/VLA-CF/eval:/root/gpufree-data/vla_flow_tts/packages/openpi-client/src:/root/gpufree-data/vla_flow_tts/exp_d3_conformal
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/rua_research/wave2_action_doppler
mkdir -p results logs
/root/gpufree-data/vla_flow_tts/env312/bin/python -u run_p88_action_doppler_pilot.py \
  --out_dir /root/gpufree-data/rua_research/wave2_action_doppler/results \
  --seed 7 \
  --n_trials 2 \
  --speed_mps 0.045 \
  2>&1 | tee logs/p88_action_doppler.log
