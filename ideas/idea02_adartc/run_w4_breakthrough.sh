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

echo ">>> [Wave4 1/4] Ada-Flow-Blend (0-Backprop, Div-Gated Short-Window + Cosine Ramp + Adaptive H[6,10]) on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_blend --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --te-k 0.08 --blend-max-chunks 3 --blend-div-boost 1.5 --blend-ramp-steps 3 \
  --s-min 6 --s-max 10 --div-tau 0.65 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w4_burst_adablend_30 --out-json "${DIR}/w4_burst_adablend_30.json"

echo ">>> [Wave4 2/4] Ada-RTC Sparse-VJP-1 (1-Step High-Noise VJP + 9 No-Grad + Adaptive H[6,10] + Feather) on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method sparse_vjp --vjp-steps 1 --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --s-min 6 --s-max 10 --div-tau 0.65 --feather-steps 2 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w4_burst_sparsevjp1_30 --out-json "${DIR}/w4_burst_sparsevjp1_30.json"

echo ">>> [Wave4 3/4] Ada-RTC Sparse-VJP-2 (2-Step High-Noise VJP + 8 No-Grad + Adaptive H[6,10] + Feather) on Burst 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method sparse_vjp --vjp-steps 2 --latency-mode burst --delay-steps 4 --exec-horizon 10 \
  --s-min 6 --s-max 10 --div-tau 0.65 --feather-steps 2 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w4_burst_sparsevjp2_30 --out-json "${DIR}/w4_burst_sparsevjp2_30.json"

echo ">>> [Wave4 4/4] Real Wall-Clock 10Hz: Ada-Flow-Blend (0-Backprop, ~350ms -> d=4 vs PI-RTC d=11!) on 10x3 <<<"
"${PY}" "${DIR}/eval_async_rtc.py" \
  --method ada_blend --latency-mode wallclock --ctrl-dt-ms 100.0 --delay-steps 4 --exec-horizon 10 \
  --te-k 0.08 --blend-max-chunks 3 --blend-div-boost 1.5 --blend-ramp-steps 3 \
  --s-min 6 --s-max 10 --div-tau 0.65 \
  --task-ids 0,1,2,3,4,5,6,7,8,9 --num-trials 3 \
  --tag w4_wc10hz_adablend_30 --out-json "${DIR}/w4_wc10hz_adablend_30.json"

echo "=== WAVE4 BREAKTHROUGH DONE ==="
