#!/usr/bin/env bash
D=/home/ma-user/work/qll/issue1013; R=$D/runs/job11; mkdir -p $R
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 64 --seed 101 --out $R/s64 > $R/s64.log 2>&1
$D/sim.sh $D/summ.py $R/s64 > $R/summary.txt 2>&1
echo done > $R/done
