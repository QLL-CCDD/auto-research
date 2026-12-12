#!/usr/bin/env bash
D=/root/autodl-tmp/qll/issue1013; mkdir -p $D/runs
$D/sim.sh scripts/bimanual_rl.py validate --spec cooperative/close_microwave_door --out $D/runs/val5 --no_videos > $D/runs/val5.log 2>&1
echo $? > $D/runs/val5.done
