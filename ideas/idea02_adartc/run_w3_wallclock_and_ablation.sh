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

# Real wall-clock coupled control at 10 Hz (ctrl_dt_ms = 100ms):
#   Ada-RTC (~335ms)       -> real d = 4 steps
#   Exact PI-RTC (~1060ms) -> real d = 11 steps!
echo ">>> [Wave3 1/4] Real Wall-Clock 10Hz: Ada-RTC v2+C (10x3=30eps) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc_v2 --latency-mode wallclock --ctrl-dt-ms 100.0 --delay-steps 4 --exec-horizon 10 \
  --rho-base 0.55 --rho-decay 2.0 --stitch-gain 3.0 --stitch-t-release 0.35 \
  --s-min 7 --s-max 13 --div-tau 0.65 --feather-steps 2 --consensus-blend 0.35 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w3_wc10hz_adartc_v2c_30 --out-json "${DIR}/w3_wc10hz_adartc_v2c_30.json"

echo ">>> [Wave3 2/4] Real Wall-Clock 10Hz: Exact PI-RTC (10x3=30eps) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method pi_rtc --latency-mode wallclock --ctrl-dt-ms 100.0 --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w3_wc10hz_pirtc_30 --out-json "${DIR}/w3_wc10hz_pirtc_30.json"

echo ">>> [Wave3 3/4] Fixed Extreme Delay d=6: Vanilla Async (10x3=30eps) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method vanilla --latency-mode fixed --delay-steps 6 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w3_fixed6_vanilla_30 --out-json "${DIR}/w3_fixed6_vanilla_30.json"

echo ">>> [Wave3 4/4] Fixed Extreme Delay d=6: Ada-RTC v2+C (10x3=30eps) <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_rtc_v2 --latency-mode fixed --delay-steps 6 --exec-horizon 10 \
  --rho-base 0.55 --rho-decay 2.0 --stitch-gain 3.0 --stitch-t-release 0.35 \
  --s-min 8 --s-max 14 --div-tau 0.65 --feather-steps 2 --consensus-blend 0.35 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w3_fixed6_adartc_v2c_30 --out-json "${DIR}/w3_fixed6_adartc_v2c_30.json"

echo "=== WAVE3 DONE ==="
