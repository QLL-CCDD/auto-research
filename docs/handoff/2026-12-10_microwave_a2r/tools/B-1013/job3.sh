#!/usr/bin/env bash
# expert 64-env wide dev run
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/job3; mkdir -p $R
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 64 --seed 1 --trace 0 --out $R/s64 > $R/s64.log 2>&1
echo done > $R/done
