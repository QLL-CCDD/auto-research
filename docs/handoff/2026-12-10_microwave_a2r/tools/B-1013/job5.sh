#!/usr/bin/env bash
# expert 32-env dev run (same seed as job3)
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/job5; mkdir -p $R
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 32 --seed 1 --trace 0 --out $R/s32 > $R/s32.log 2>&1
$D/sim.sh $D/summ.py $R/s32 > $R/summary.txt 2>&1
echo done > $R/done
