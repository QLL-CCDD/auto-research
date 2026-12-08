#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   run_viewtta_exp.sh <tag> <port> <mode> <presets> <num_trials> [extra serve args...]

TAG="${1:?tag required}"
PORT="${2:?port required}"
MODE="${3:?mode required}"
PRESETS="${4:?presets required}"
NUM_TRIALS="${5:?num_trials required}"
shift 5
EXTRA_SERVE_ARGS=("$@")

SHARED="/root/autodl-tmp/vla_shared"
EXP_DIR="${SHARED}/exp_d4_viewtta"
PY_VENV="${SHARED}/venv_libero/bin/python"
mkdir -p "${EXP_DIR}/logs" "${EXP_DIR}/results" "${EXP_DIR}/samples"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HOME="${SHARED}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LIBERO_CONFIG_PATH="${SHARED}/VLA-CF/.libero"
export PYTHONPATH="${SHARED}/VLA-CF:${SHARED}/VLA-CF/eval:${SHARED}/VLA-CF/packages/openpi-client/src:${EXP_DIR}/scripts:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

SERVER_LOG="${EXP_DIR}/logs/${TAG}_server.log"
OUT_JSON="${EXP_DIR}/results/${TAG}.json"
SAMPLE_DIR="${SAVE_SAMPLES_DIR:-}"

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    sleep 1
    kill -9 "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "=== [${TAG}] Starting ViewTTA server on port ${PORT} (mode=${MODE}) ==="
"${PY_VENV}" "${EXP_DIR}/scripts/serve_viewtta.py" \
  --model-path "${SHARED}/models/smolvla_libero" \
  --mode "${MODE}" \
  --port "${PORT}" \
  "${EXTRA_SERVE_ARGS[@]}" > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

READY=0
for i in $(seq 1 180); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: Policy server died early! Log:"
    tail -n 60 "${SERVER_LOG}" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
    READY=1
    echo "=== [${TAG}] Server READY in ${i}s ==="
    break
  fi
  sleep 1
done

if [ "${READY}" -ne 1 ]; then
  echo "ERROR: Server timed out waiting for /healthz! Log:"
  tail -n 60 "${SERVER_LOG}" || true
  exit 1
fi

EXTRA_EVAL_ARGS=()
if [ -n "${SAMPLE_DIR}" ]; then
  EXTRA_EVAL_ARGS+=(--save-sample-imgs-dir "${SAMPLE_DIR}")
fi

echo "=== [${TAG}] Running eval_viewtta.py (presets=${PRESETS}, trials=${NUM_TRIALS}) ==="
"${PY_VENV}" "${EXP_DIR}/scripts/eval_viewtta.py" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --task-suite-name libero_spatial \
  --num-trials-per-task "${NUM_TRIALS}" \
  --max-tasks "${MAX_TASKS:-10}" \
  --shift-presets "${PRESETS}" \
  --replan-steps "${REPLAN_STEPS:-10}" \
  --resize-size "${RESIZE_SIZE:-256}" \
  --tag "${TAG}" \
  --out-json "${OUT_JSON}" \
  "${EXTRA_EVAL_ARGS[@]}"

echo "=== [${TAG}] DONE -> ${OUT_JSON} ==="
