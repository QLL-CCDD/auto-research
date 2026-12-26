#!/bin/bash
set -euo pipefail
# Phase 0 K1-K5 Runner for AR103-11 (pLap-GPU) on autodl-pro6000-1
# Must be invoked via a2r.pipelines.task_factory launch (--job_class other)
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
export PYTHONPATH="/root/qll/ar-exp/AR103-11/src:${PYTHONPATH:-}"

BASE="/root/qll/ar-exp/AR103-11"
"$BASE/venv/bin/python" -u "$BASE/src/phase0_plap_checks.py" \
  --data-dir "$BASE/data" \
  --build-dir "$BASE/build" \
  --out "$BASE/results/phase0_plap_checks.json"
