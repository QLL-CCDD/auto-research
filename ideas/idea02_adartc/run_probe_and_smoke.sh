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

echo ">>> [1/5] Timing & LeRobot RTC Bug Audit <<<"
"${PY}" "${DIR}/probe_smolvla_rtc.py"

echo ">>> [2/5] Smoke d=0 Sync Vanilla (tasks 0-2 x 3) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method vanilla --latency-mode fixed --delay-steps 0 --exec-horizon 10 \
  --task-ids 0,1,2 --num-trials 3 \
  --tag smoke_sync_vanilla --out-json "${DIR}/smoke_sync_vanilla.json"

echo ">>> [3/5] Smoke burst-latency Vanilla (tasks 0-2 x 3) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method vanilla --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2 --num-trials 3 \
  --tag smoke_burst_vanilla --out-json "${DIR}/smoke_burst_vanilla.json"

echo ">>> [4/5] Smoke burst-latency Exact PI-RTC (tasks 0-2 x 3) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method pi_rtc --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2 --num-trials 3 \
  --tag smoke_burst_pirtc --out-json "${DIR}/smoke_burst_pirtc.json"

echo ">>> [5/5] Smoke burst-latency Ada-RTC (tasks 0-2 x 3) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2 --num-trials 3 \
  --tag smoke_burst_adartc --out-json "${DIR}/smoke_burst_adartc.json"

echo "=== ALL SMOKE STEPS DONE ==="
