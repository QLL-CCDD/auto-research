#!/usr/bin/env bash
# Gate 2: full validate without videos (videos are rendered separately on autodl-ql-2)
D=/root/autodl-tmp/qll/issue1013; R=$D/runs/val1; mkdir -p $D/runs
$D/sim.sh scripts/bimanual_rl.py validate --spec cooperative/close_microwave_door --out $R --no_videos > $D/runs/val1.log 2>&1
echo $? > $D/runs/val1.done
