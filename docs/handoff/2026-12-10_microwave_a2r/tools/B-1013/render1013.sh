#!/usr/bin/env bash
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/render2; mkdir -p $R
A=$D/a2r_probe/a2r
Y=$A/a2r/benchmark/bimanual_rl/configs/tasks/cooperative/close_microwave_door.yaml
sed -i -e 's/^placement: .*/placement: {pivot: oven, scene_se2: {x: [-0.06, 0.06], y: [-0.24, 0.24], yaw_rad: [-0.3142, 0.3142]}}/' \
       -e 's/^  oven: {x: 0.68.*/  oven: {x: 0.84, y: -0.32, z: 0.001, yaw_rad: -1.5708}/' $Y
grep -E "^placement|^  oven: " $Y
export CONTACT_RL_ROOT=/root/contact_rl ROBODOJO_ASSETS_ROOT=/root/contact_rl OMNI_KIT_ACCEPT_EULA=YES PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export ISAACLAB_ROOT=/root/autodl-tmp/IsaacLab
export PYTHONPATH="$A:$ISAACLAB_ROOT/source/isaaclab:$ISAACLAB_ROOT/source/isaaclab_assets:$ISAACLAB_ROOT/source/isaaclab_tasks:$ISAACLAB_ROOT/source/isaaclab_rl:${PYTHONPATH:-}"
(cd $A && /root/miniconda3/envs/sim311/bin/python -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 16 --seed 101 --envs 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --trace 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --out $R/h > $R/h.log 2>&1)
sed 's#\$D/a2r#$D/a2r_probe/a2r#g; s#A2R_ROOT=[^ ]*#A2R_ROOT='$A'#' $D/run_render_1013.sh > $D/run_render_probe.sh
bash $D/run_render_probe.sh $R/h/trace.pt $R/vid --pick 0,1,2 > $R/vid.log 2>&1
echo done > $R/done
