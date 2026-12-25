#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
BASE="$HOME/qll/ar-exp/AR105-05"
export PYTHONPATH="$BASE/pydeps:$BASE/code:${PYTHONPATH:-}"
"$HOME/a2r-env-1444/py/bin/python" -u \
  "$BASE/code/experiments/remote_20261225_AR105_05_tta_marginal_shortcut_anovabn/run_stage0a.py" \
  --base-dir "$BASE" \
  --out "$BASE/results/stage0a_results.json" \
  --batch-size-c10 100 \
  --batch-size-c100 50 \
  --n-per-seed-c10 2000 \
  --n-per-seed-c100 5000 \
  --seeds 0 1 \
  --datasets cifar10 cifar100
