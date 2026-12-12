#!/usr/bin/env bash
# debug: transit of four wide-door envs
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/job8; mkdir -p $R
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 32 --seed 1 --envs 0,2,6,11 --until sweep_door --trace 0 --out $R/s4 > $R/s4.log 2>&1
echo done > $R/done
