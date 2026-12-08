#!/usr/bin/env bash
set -euo pipefail
TAG="$1"
PORT="$2"
SUITE="$3"
TRIALS="$4"
RESIZE="$5"
REPLAN="$6"
shift 6
SERVER_ARGS=("$@")

SHARED="/root/autodl-tmp/vla_shared"
PY="${SHARED}/venv_libero/bin/python"
RUN_DIR="${SHARED}/exp_d1_cf/runs"
mkdir -p "$RUN_DIR"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME="${SHARED}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export LIBERO_CONFIG_PATH="${SHARED}/VLA-CF/.libero"
export PYTHONPATH="${SHARED}/VLA-CF:${SHARED}/VLA-CF/eval:${SHARED}/VLA-CF/packages/openpi-client/src:${PYTHONPATH:-}"

SERVER_LOG="$RUN_DIR/${TAG}_server.log"
OUT_JSON="$RUN_DIR/${TAG}.json"

$PY "${SHARED}/exp_d1_cf/serve_d1_vfg.py" \
  --port "$PORT" "${SERVER_ARGS[@]}" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

READY=0
for i in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "SERVER DIED EARLY:"
    tail -n 40 "$SERVER_LOG"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
    READY=1
    echo "[${TAG}] Server ready in ${i}s"
    break
  fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then
  echo "SERVER TIMEOUT:"
  tail -n 40 "$SERVER_LOG"
  exit 1
fi

$PY "${SHARED}/eval_cf_fast.py" \
  --host 127.0.0.1 --port "$PORT" \
  --task-suite-name "$SUITE" \
  --num-trials-per-task "$TRIALS" \
  --max-tasks "${MAX_TASKS:-100}" \
  --resize-size "$RESIZE" \
  --replan-steps "$REPLAN" \
  --seed 7 \
  --tag "$TAG" \
  --out-json "$OUT_JSON"

tail -n 10 "$SERVER_LOG" || true
