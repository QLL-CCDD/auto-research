#!/usr/bin/env bash
set -euo pipefail
TAG="${1:?tag}"
PORT="${2:?port}"
SUITE="${3:?suite}"
NUM_TRIALS="${4:?trials}"
MODE="${5:?mode}"
W="${6:?w}"
shift 6
EXTRA_SERVE_ARGS=("$@")

SHARED="/root/autodl-tmp/vla_shared"
PY="${SHARED}/venv_libero/bin/python"
RUN_DIR="${SHARED}/exp_d1_cf/runs"
mkdir -p "${RUN_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HOME="${SHARED}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="${SHARED}/VLA-CF/.libero"
export PYTHONPATH="${SHARED}/VLA-CF:${SHARED}/VLA-CF/eval:${SHARED}/VLA-CF/packages/openpi-client/src:${PYTHONPATH:-}"

SERVER_LOG="${RUN_DIR}/${TAG}_server.log"
OUT_JSON="${RUN_DIR}/${TAG}.json"
SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

"${PY}" "${SHARED}/serve_lerobot_vfg.py" \
  --model-path "${SHARED}/models/smolvla_libero" \
  --mode "${MODE}" \
  --guidance-scale "${W}" \
  --port "${PORT}" \
  "${EXTRA_SERVE_ARGS[@]}" > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

for i in $(seq 1 120); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Server died early:"; tail -n 40 "${SERVER_LOG}" || true; exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
    echo "[${TAG}] Server ready in ${i}s"
    break
  fi
  sleep 1
done

"${PY}" "${SHARED}/eval_cf_fast.py" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --task-suite-name "${SUITE}" \
  --num-trials-per-task "${NUM_TRIALS}" \
  --max-tasks "${MAX_TASKS:-100}" \
  --replan-steps "${REPLAN_STEPS:-10}" \
  --resize-size "${RESIZE_SIZE:-256}" \
  --tag "${TAG}" \
  --out-json "${OUT_JSON}"

tail -n 10 "${SERVER_LOG}" || true
