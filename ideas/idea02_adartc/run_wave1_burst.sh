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

echo ">>> [Wave1-Burst 10x3=30eps | 1/4] Vanilla Async <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method vanilla --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w1_burst_vanilla_30 --out-json "${DIR}/w1_burst_vanilla_30.json"

echo ">>> [Wave1-Burst 10x3=30eps | 2/4] Ada-RTC (Ours) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w1_burst_adartc_30 --out-json "${DIR}/w1_burst_adartc_30.json"

echo ">>> [Wave1-Burst 10x3=30eps | 3/4] Temporal Ensemble <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method te --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w1_burst_te_30 --out-json "${DIR}/w1_burst_te_30.json"

echo ">>> [Wave1-Burst 10x3=30eps | 4/4] Exact PI-RTC <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method pi_rtc --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w1_burst_pirtc_30 --out-json "${DIR}/w1_burst_pirtc_30.json"

echo "=== WAVE1 BURST 4-WAY DONE ==="
