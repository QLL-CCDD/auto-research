#!/usr/bin/env bash
set -euo pipefail

# Dedicated wrapper for Idea 3 (Conformal-Recovery) inside /root/autodl-tmp/vla_shared/exp_d3_conformal/
# Never touches /root/autodl-tmp/vla_shared/ root scripts. Guarantees zero orphan children via trap.

SHARED="/root/autodl-tmp/vla_shared"
EXP_DIR="${SHARED}/exp_d3_conformal"
PY_VENV="${SHARED}/venv_libero/bin/python"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HOME="${SHARED}/hf_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export LIBERO_CONFIG_PATH="${EXP_DIR}/.libero"
export PYTHONPATH="${EXP_DIR}:${SHARED}/VLA-CF:${SHARED}/VLA-CF/eval:${SHARED}/VLA-CF/packages/openpi-client/src:${PYTHONPATH:-}"

# Maintain isolated .libero config inside exp_d3_conformal (never modifies shared .libero)
mkdir -p "${LIBERO_CONFIG_PATH}"
cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${SHARED}/VLA-CF/libero/libero
bddl_files: ${SHARED}/VLA-CF/libero/libero/bddl_files
init_states: ${SHARED}/VLA-CF/libero/libero/init_files
datasets: ${SHARED}/VLA-CF/datasets
assets: ${SHARED}/VLA-CF/libero/libero/assets
conditions: ${SHARED}/VLA-CF/libero/libero/conditions
EOF

CHILD_PID=""
cleanup() {
  if [ -n "${CHILD_PID}" ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

SCRIPT="${1:?script name required}"
shift

"${PY_VENV}" "${EXP_DIR}/${SCRIPT}" "$@" &
CHILD_PID=$!
wait "${CHILD_PID}"
