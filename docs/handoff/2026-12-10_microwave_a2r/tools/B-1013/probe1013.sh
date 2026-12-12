#!/usr/bin/env bash
D=/root/autodl-tmp/qll/issue1013; R=$D/runs; mkdir -p $R
A=$D/a2r_probe/a2r
Y=$A/a2r/benchmark/bimanual_rl/configs/tasks/cooperative/close_microwave_door.yaml
sed -i -e 's/^placement: .*/placement: {pivot: oven, scene_se2: {x: [-0.12, 0.12], y: [-0.18, 0.18], yaw_rad: [-0.2618, 0.2618]}}/' \
       -e 's/^  oven: {x: 0.84.*/  oven: {x: 0.68, y: -0.38, z: 0.001, yaw_rad: -2.2166}/' $Y
grep -E "^placement|^  oven: " $Y
export A2R_ROOT=$A CONTACT_RL_ROOT=/root/contact_rl ROBODOJO_ASSETS_ROOT=/root/contact_rl
export ISAACLAB_ROOT=/root/autodl-tmp/IsaacLab
export PYTHONPATH="$A2R_ROOT:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $A2R_ROOT
/root/miniconda3/envs/sim311/bin/python -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 128 --out $R/probeA > $R/probeA.log 2>&1
echo $? > $R/probeA.done
