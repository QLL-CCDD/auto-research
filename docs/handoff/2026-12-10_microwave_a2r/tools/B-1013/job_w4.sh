#!/usr/bin/env bash
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/w4; mkdir -p $R
for s in 101 102 103; do
  $D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 128 --seed $s --out $R/s$s > $R/s$s.log 2>&1
done
echo done > $R/done
