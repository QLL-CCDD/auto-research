#!/usr/bin/env bash
# Gate 2: full validate without videos (videos are rendered separately on autodl-ql-2)
D=/home/ma-user/work/qll/issue1013; mkdir -p $D/runs
$D/sim.sh scripts/bimanual_rl.py validate --spec cooperative/close_microwave_door --out $D/runs/val2 --no_videos > $D/runs/val2.log 2>&1
echo $? > $D/runs/val2.done
