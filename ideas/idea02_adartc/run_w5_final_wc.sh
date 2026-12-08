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

echo ">>> [Wave5 1/3] Ultimate Combo: Ada-RTC Sparse-VJP-1 + Div-Gated Blend on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method sparse_vjp_blend --vjp-steps 1 --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --te-k 0.08 --blend-max-chunks 3 --blend-div-boost 1.5 --blend-ramp-steps 3 \
  --s-min 6 --s-max 10 --div-tau 0.65 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w5_burst_svjp1_blend_30 --out-json "${DIR}/w5_burst_svjp1_blend_30.json"

echo ">>> [Wave5 2/3] Real Wall-Clock 10Hz: Ada-RTC Sparse-VJP-1 (445ms -> d=5 vs PI-RTC d=11!) on 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method sparse_vjp --vjp-steps 1 --latency-mode wallclock --ctrl-dt-ms 100.0 --delay-steps 4 --exec-horizon 10 \
  --s-min 6 --s-max 10 --div-tau 0.65 --feather-steps 2 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w5_wc10hz_sparsevjp1_30 --out-json "${DIR}/w5_wc10hz_sparsevjp1_30.json"

echo ">>> [Wave5 3/3] Real Wall-Clock 10Hz: Vanilla Async (355ms -> d=4) on 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method vanilla --latency-mode wallclock --ctrl-dt-ms 100.0 --delay-steps 4 --exec-horizon 10 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w5_wc10hz_vanilla_30 --out-json "${DIR}/w5_wc10hz_vanilla_30.json"

echo "=== WAVE5 FINAL DONE ==="
