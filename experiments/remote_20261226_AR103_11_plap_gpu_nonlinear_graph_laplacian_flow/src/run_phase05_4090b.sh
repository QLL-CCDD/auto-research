#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

BASE="/root/qll/ar-exp/AR103-11"
SRC="$BASE/src"
BUILD="$BASE/build"
DATA="$BASE/data"
RESULTS="$BASE/results"
VENV="$BASE/venv"

mkdir -p "$BUILD" "$DATA" "$RESULTS" "$BASE/logs"

echo "=== [1/3] Compiling libplap_mwst.so & libplap_cuda.so (sm_89, Phase 0.5) ==="
g++ -O3 -march=native -shared -fPIC "$SRC/plap_mwst.cpp" -o "$BUILD/libplap_mwst.so"
nvcc -O3 -arch=sm_89 -shared -Xcompiler -fPIC "$SRC/plap_cuda_ext.cu" -o "$BUILD/libplap_cuda.so" -lcusparse
ls -lh "$BUILD/libplap_mwst.so" "$BUILD/libplap_cuda.so"

echo "=== [2/3] Running Phase 0.5 Binary Hard-Gate Benchmark (<= 0.12 GPUh) ==="
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
"$VENV/bin/python" -u "$SRC/phase05_k4_gate.py" \
  --data-dir "$DATA" \
  --build-dir "$BUILD" \
  --out-json "$RESULTS/phase05_k4_gate.json"

echo "=== [3/3] Phase 0.5 Done ==="
ls -lh "$RESULTS/phase05_k4_gate.json"
