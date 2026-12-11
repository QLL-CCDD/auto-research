#!/usr/bin/env bash
# expert nominal (door at mid range) and 16-env wide smoke
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/job2; mkdir -p $R
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 1 --nominal --trace 0 --out $R/nom1 > $R/nom1.log 2>&1
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 16 --seed 1 --trace 0 --out $R/s16 > $R/s16.log 2>&1
echo done > $R/done
