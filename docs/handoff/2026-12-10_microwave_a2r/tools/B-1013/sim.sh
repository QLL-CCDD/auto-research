#!/usr/bin/env bash
source /root/autodl-tmp/env_westc.sh >/dev/null 2>&1 || true
export A2R_ROOT=/root/autodl-tmp/qll/issue1013/a2r
export PYTHONPATH="$A2R_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $A2R_ROOT && exec /root/miniconda3/envs/sim311/bin/python "$@"
