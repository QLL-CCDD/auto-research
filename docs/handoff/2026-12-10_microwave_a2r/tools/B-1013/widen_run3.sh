#!/usr/bin/env bash
# CPU-only scan, 8 single-thread processes
D=/root/autodl-tmp/qll/issue1013; O=$D/runs/widen3; mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for i in 0 1 2 3 4 5 6 7; do nice /root/miniconda3/envs/sim311/bin/python $D/widen_scan3.py $D/a2r $O/part$i.npz $i 8 > $O/part$i.log 2>&1 & done
wait
echo done > $O/done
