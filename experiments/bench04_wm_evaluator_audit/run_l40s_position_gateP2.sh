#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

WORK_DIR=/root/gpufree-data/auto_bench_pilots/position_gateP2
OUT_JSON="${WORK_DIR}/position_gateP2_confounder_free_ppi.json"
mkdir -p "${WORK_DIR}"

# Pick the Python with robosuite + torch + h5py (prefers /opt/conda/bin/python)
PY=/opt/conda/bin/python
if ! "${PY}" -c "import robosuite, torch, h5py" >/dev/null 2>&1; then
  for cand in /root/gpufree-data/vla_flow_tts/venv_mw/bin/python /opt/conda/envs/*/bin/python; do
    if [ -x "${cand}" ] && "${cand}" -c "import robosuite, torch, h5py" >/dev/null 2>&1; then
      PY="${cand}"
      break
    fi
  done
fi
echo "[POSITION GATE P2] Using PY=${PY}"

echo "[POSITION GATE P2] Step 0: 0-GPU Unit Tests (U1-U5)"
"${PY}" -u "${WORK_DIR}/run_position_gateP2_confounder_free_ppi.py" --unit_test

echo "[POSITION GATE P2] Step 1: Confounder-Free 24-Policy x 5-Proxy + SureSim PPI/PPI++ Phase Boundary (square,can,lift, n_paired=128, n_unlab_draw=256, Strict FP32)"
"${PY}" -u "${WORK_DIR}/run_position_gateP2_confounder_free_ppi.py" \
  --tasks square,can,lift \
  --n_paired 128 \
  --n_unlab_draw 256 \
  --n_ppi_mc 1000 \
  --n_workers 16 \
  --out_json "${OUT_JSON}"
