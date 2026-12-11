#!/usr/bin/env bash
# probe a superset of oven poses in sim: x 0.64..0.84, y -0.24..-0.12, yaw -126..-72
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/w1; mkdir -p $R
rm -rf $D/a2r_wide && cp -r $D/a2r $D/a2r_wide
Y=$D/a2r_wide/a2r/benchmark/bimanual_rl/configs/tasks/cooperative/close_microwave_door.yaml
sed -i -e 's/^placement: .*/placement: {pivot: oven, scene_se2: {x: [-0.10, 0.10], y: [-0.06, 0.06], yaw_rad: [-0.4712, 0.4712]}}/' \
       -e 's/^  oven: {x: 0.69.*/  oven: {x: 0.74, y: -0.18, z: 0.001, yaw_rad: -1.7279}/' $Y
grep -E "^placement|^  oven: " $Y
for s in 101 102; do
  sed 's#A2R_ROOT=.*#A2R_ROOT='$D'/a2r_wide#' $D/sim.sh > $R/sim.sh
  bash $R/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 128 --seed $s --out $R/s$s > $R/s$s.log 2>&1
done
echo done > $R/done
