#!/usr/bin/env bash
set -euo pipefail

PY=/root/autodl-tmp/vla_shared/venv_libero/bin/python
DIR=/root/autodl-tmp/vla_shared/exp_d2_rtc

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HOME=/root/autodl-tmp/vla_shared/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export LIBERO_CONFIG_PATH=/root/autodl-tmp/vla_shared/VLA-CF/.libero

echo ">>> [Wave2 1/4] Ada-RTC v2 (Pure Flow-Stitch + Localized Rho + Adaptive-H) on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc_v2 --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --rho-base 0.55 --rho-decay 2.0 --stitch-gain 3.0 --stitch-t-release 0.35 \
  --s-min 7 --s-max 13 --div-tau 0.65 --feather-steps 2 --consensus-blend 0.0 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w2_burst_adartc_v2_30 --out-json "${DIR}/w2_burst_adartc_v2_30.json"

echo ">>> [Wave2 2/4] Ada-RTC v2 + Mode-Locked 2-Chunk Consensus on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc_v2 --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --rho-base 0.55 --rho-decay 2.0 --stitch-gain 3.0 --stitch-t-release 0.35 \
  --s-min 7 --s-max 13 --div-tau 0.65 --feather-steps 2 --consensus-blend 0.35 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w2_burst_adartc_v2c_30 --out-json "${DIR}/w2_burst_adartc_v2c_30.json"

echo ">>> [Wave2 3/4] Sync Upper-Bound (d=0) Vanilla on 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method vanilla --latency-mode fixed --delay-steps 0 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w2_sync_vanilla_30 --out-json "${DIR}/w2_sync_vanilla_30.json"

echo ">>> [Wave2 4/4] Ablation: Ada-RTC v2 w/o Latent Noise Coupling (rho=0) on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc_v2 --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --rho-base 0.0 --stitch-gain 3.0 --stitch-t-release 0.35 \
  --s-min 7 --s-max 13 --div-tau 0.65 --feather-steps 2 --consensus-blend 0.35 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w2_burst_ablation_norho_30 --out-json "${DIR}/w2_burst_ablation_norho_30.json"

echo "=== WAVE2 DONE ==="
