#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   run_vla_cf_exp.sh <tag> <port> <suite> <num_trials> <mode> <guidance_scale> [extra serve args...]
#
# Designed to run INSIDE qll_gpu_queue.py submit --mode mps.
# Starts serve_lerobot_vfg.py on localhost:<port>, waits for /healthz,
# runs eval_cf_fast.py, and guarantees clean teardown on exit.

TAG="${1:?tag required}"
PORT="${2:?port required}"
SUITE="${3:?suite required}"
NUM_TRIALS="${4:?num_trials required}"
MODE="${5:?mode required}"
W="${6:?guidance_scale required}"
shift 6
EXTRA_SERVE_ARGS=("$@")

SHARED="/root/autodl-tmp/vla_shared"
PY_VENV="${SHARED}/venv_libero/bin/python"
RUN_DIR="${SHARED}/runs"
mkdir -p "${RUN_DIR}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HOME="${SHARED}/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export LIBERO_CONFIG_PATH="${SHARED}/VLA-CF/.libero"
export PYTHONPATH="${SHARED}/VLA-CF:${SHARED}/VLA-CF/eval:${SHARED}/VLA-CF/packages/openpi-client/src:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL}}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Ensure .libero config points to our shared VLA-CF assets
mkdir -p "${LIBERO_CONFIG_PATH}"
cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${SHARED}/VLA-CF/libero/libero
bddl_files: ${SHARED}/VLA-CF/libero/libero/bddl_files
init_states: ${SHARED}/VLA-CF/libero/libero/init_files
datasets: ${SHARED}/VLA-CF/datasets
assets: ${SHARED}/VLA-CF/libero/libero/assets
conditions: ${SHARED}/VLA-CF/libero/libero/conditions
EOF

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

echo "=== [${TAG}] Starting policy server on port ${PORT} (mode=${MODE}, w=${W}) ==="
"${PY_VENV}" "${SHARED}/serve_lerobot_vfg.py" \
  --model-path "${SHARED}/models/smolvla_libero" \
  --mode "${MODE}" \
  --guidance-scale "${W}" \
  --port "${PORT}" \
  "${EXTRA_SERVE_ARGS[@]}" > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

# Wait up to 180s for /healthz
READY=0
for i in $(seq 1 180); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: Policy server died early! Log:"
    tail -n 60 "${SERVER_LOG}" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/healthz" >/dev/null 2>&1; then
    READY=1
    echo "=== [${TAG}] Policy server READY in ${i}s ==="
    break
  fi
  sleep 1
done

if [ "${READY}" -ne 1 ]; then
  echo "ERROR: Policy server timed out waiting for /healthz! Log:"
  tail -n 60 "${SERVER_LOG}" || true
  exit 1
fi

echo "=== [${TAG}] Running eval_cf_fast.py (suite=${SUITE}, trials=${NUM_TRIALS}, MUJOCO_GL=${MUJOCO_GL}) ==="
"${PY_VENV}" "${SHARED}/eval_cf_fast.py" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --task-suite-name "${SUITE}" \
  --num-trials-per-task "${NUM_TRIALS}" \
  --max-tasks "${MAX_TASKS:-100}" \
  --replan-steps 5 \
  --resize-size 224 \
  --tag "${TAG}" \
  --out-json "${OUT_JSON}"

echo "=== [${TAG}] Server stats tail ==="
tail -n 10 "${SERVER_LOG}" || true
echo "=== [${TAG}] DONE -> ${OUT_JSON} ==="
