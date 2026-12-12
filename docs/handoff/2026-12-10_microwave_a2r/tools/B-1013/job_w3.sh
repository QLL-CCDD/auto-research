#!/usr/bin/env bash
# probe x 0.72..0.90, y -0.52..-0.08, yaw -108..-66
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/w3; mkdir -p $R
rm -rf $D/a2r_wide && cp -r $D/a2r $D/a2r_wide
Y=$D/a2r_wide/a2r/benchmark/bimanual_rl/configs/tasks/cooperative/close_microwave_door.yaml
sed -i -e 's/^placement: .*/placement: {pivot: oven, scene_se2: {x: [-0.09, 0.09], y: [-0.22, 0.22], yaw_rad: [-0.3665, 0.3665]}}/' \
       -e 's/^  oven: {x: 0.69.*/  oven: {x: 0.81, y: -0.30, z: 0.001, yaw_rad: -1.5184}/' $Y
grep -E "^placement|^  oven: " $Y
for s in 101 102; do
  sed 's#A2R_ROOT=.*#A2R_ROOT='$D'/a2r_wide#' $D/sim.sh > $R/sim.sh
  bash $R/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 128 --seed $s --out $R/s$s > $R/s$s.log 2>&1
done
echo done > $R/done
