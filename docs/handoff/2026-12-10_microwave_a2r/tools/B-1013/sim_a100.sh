#!/usr/bin/env bash
Q=/home/ma-user/work/qll
export HOME=$Q/fakehome CONTACT_RL_ROOT=$Q/fakehome/contact_rl
export A2R_ROOT=$Q/issue1013/a2r
export ISAACLAB_ROOT=/home/ma-user/work/a2r-m4-hongru/robodojo/third_party/IsaacLab
export ISAACLAB_PATH=$ISAACLAB_ROOT
export LD_LIBRARY_PATH=/home/ma-user/work/system/nvidia-580.126.20/runtime/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$A2R_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
cd $A2R_ROOT && exec /home/ma-user/work/a2r-m4-hongru/venv-sim/bin/python -u "$@"
