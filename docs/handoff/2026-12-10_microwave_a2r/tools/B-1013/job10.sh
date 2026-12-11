#!/usr/bin/env bash
D=/home/ma-user/work/qll/issue1013; mkdir -p $D/runs
$D/sim.sh $D/reset_probe.py > $D/runs/reset_probe.log 2>&1
echo done > $D/runs/reset_probe.done
