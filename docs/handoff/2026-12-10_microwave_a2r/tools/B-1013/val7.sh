#!/usr/bin/env bash
D=/root/autodl-tmp/qll/issue1013; R=$D/runs; mkdir -p $R
rm -rf $D/a2r_near && cp -r $D/a2r $D/a2r_near
Y=$D/a2r_near/a2r/benchmark/bimanual_rl/configs/tasks/cooperative/close_microwave_door.yaml
sed -i -e 's/^placement: .*/placement: {pivot: oven, scene_se2: {x: [-0.10, 0.10], y: [-0.16, 0.16], yaw_rad: [-0.3142, 0.3142]}}/' \
       -e 's/^  oven: {x: 0.84.*/  oven: {x: 0.76, y: -0.44, z: 0.001, yaw_rad: -1.9548}/' $Y
grep -E "^placement|^  oven: " $Y
sed 's#A2R_ROOT=.*#A2R_ROOT='$D'/a2r_near#' $D/sim.sh > $D/sim_near.sh; chmod +x $D/sim_near.sh
$D/sim_near.sh scripts/bimanual_rl.py validate --spec cooperative/close_microwave_door --out $R/val7 --no_videos > $R/val7.log 2>&1
echo $? > $R/val7.done
