#!/usr/bin/env bash
# expert traces (seed 101, a wide-door and a mid-door env) + camera probe stills
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/render1; mkdir -p $R
source /root/autodl-tmp/env_westc.sh >/dev/null 2>&1 || true
export ISAACLAB_ROOT=${ISAACLAB_ROOT:-/root/autodl-tmp/IsaacLab}
export CONTACT_RL_ROOT=/root/contact_rl ROBODOJO_ASSETS_ROOT=/root/contact_rl OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$D/a2r:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
(cd $D/a2r && /root/miniconda3/envs/sim311/bin/python -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 16 --seed 101 --envs 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --trace 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --out $R/h > $R/h.log 2>&1)
bash $D/run_render_1013.sh $R/h/trace.pt $R/probe --pick 0,1,2 --probe > $R/probe.log 2>&1
echo done > $R/done
