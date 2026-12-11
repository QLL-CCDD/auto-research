#!/usr/bin/env bash
# bench (240 / 480 Hz), then nominal and 8-env expert smoke
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/job1; mkdir -p $R
$D/sim.sh $D/close_bench.py --out $R/bench_240.json > $R/bench_240.log 2>&1
$D/sim.sh $D/close_bench.py --substeps 2 --out $R/bench_480.json > $R/bench_480.log 2>&1
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 1 --nominal --trace 0 --out $R/nom1 > $R/nom1.log 2>&1
$D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/close_microwave_door --num_envs 16 --seed 1 --trace 0 1 2 3 --out $R/s16 > $R/s16.log 2>&1
echo done > $R/done
