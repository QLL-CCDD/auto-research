#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/root/gpufree-data/vla_flow_tts/VLA-CF/.libero
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HOME=/root/gpufree-data/hf_cache
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH=/root/gpufree-data/vla_flow_tts/VLA-CF:/root/gpufree-data/vla_flow_tts/exp_d3_conformal:${PYTHONPATH:-}

WORK_DIR=/root/gpufree-data/contrarian_2026/w208_time_arrow
OUT_JSON="${WORK_DIR}/results/p102_w208_timearrow_v2.json"
mkdir -p "${WORK_DIR}/results"

PY=/root/gpufree-data/vla_flow_tts/env312/bin/python

echo "[W2-08 TIME-ARROW] Step 1: 0-GPU Mathematical & SAC P0 Unit Tests"
"${PY}" "${WORK_DIR}/run_w208_timearrow_pilot.py" --unit_test

echo "[W2-08 TIME-ARROW] Step 2: Step-0 VLM Preflight + Gate A + Part 2 Closed-Loop BoN (Strict FP32)"
"${PY}" "${WORK_DIR}/run_w208_timearrow_pilot.py" \
  --model_id "Qwen/Qwen3-VL-8B-Instruct" \
  --backbone "both" \
  --out_json "${OUT_JSON}" \
  --gate_a_tasks_per_suite 3 \
  --part2_tasks_per_suite 10 \
  --n_candidates 4 \
  --frame_stride 16 \
  --max_frames 28 \
  --num_prefixes 6 \
  --uniform_m 6 \
  --seed 7
