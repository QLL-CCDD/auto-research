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

echo "=== [1/3] Compiling libplap_mwst.so (Neumaier) & libplap_cuda.so (A1/A2/A3 sm_89) ==="
g++ -O3 -march=native -shared -fPIC "$SRC/plap_mwst.cpp" -o "$BUILD/libplap_mwst.so"
nvcc -O3 -arch=sm_89 -shared -Xcompiler -fPIC "$SRC/plap_cuda_ext.cu" -o "$BUILD/libplap_cuda.so" -lcusparse
ls -lh "$BUILD/libplap_mwst.so" "$BUILD/libplap_cuda.so"

echo "=== [2/3] Running Gate-1 Round-2 Targeted Rework Suite (<= 1.00 GPUh) ==="
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
"$VENV/bin/python" -u "$SRC/stage0a_gate1_rework.py" \
  --data-dir "$DATA" \
  --build-dir "$BUILD" \
  --julia-bin "$BASE/tools/julia-1.10.5/bin/julia" \
  --julia-depot "$BASE/tools/julia_depot" \
  --out-json "$RESULTS/stage0a_gate1_rework.json"

echo "=== [3/3] Gate-1 Round-2 Rework Done ==="
ls -lh "$RESULTS/stage0a_gate1_rework.json"
