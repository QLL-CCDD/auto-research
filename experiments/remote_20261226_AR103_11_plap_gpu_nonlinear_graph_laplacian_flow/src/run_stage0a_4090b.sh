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

echo "=== [1/3] Compiling libplap_mwst.so & libplap_cuda.so (sm_89, Stage-0a) ==="
g++ -O3 -march=native -shared -fPIC "$SRC/plap_mwst.cpp" -o "$BUILD/libplap_mwst.so"
nvcc -O3 -arch=sm_89 -shared -Xcompiler -fPIC "$SRC/plap_cuda_ext.cu" -o "$BUILD/libplap_cuda.so" -lcusparse
ls -lh "$BUILD/libplap_mwst.so" "$BUILD/libplap_cuda.so"

echo "=== [2/3] Running Stage-0a Full 10-Arm Causal & Massive-Scale Benchmark (<= 1.80 GPUh) ==="
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
"$VENV/bin/python" -u "$SRC/stage0a_plap_full.py" \
  --data-dir "$DATA" \
  --build-dir "$BUILD" \
  --out-json "$RESULTS/stage0a_plap_full.json"

echo "=== [3/3] Stage-0a Done ==="
ls -lh "$RESULTS/stage0a_plap_full.json"
