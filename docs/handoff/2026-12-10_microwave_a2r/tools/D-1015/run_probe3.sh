#!/usr/bin/env bash
# one queue job: nominal-spec probe, then the door-open forbidden case (dev variant, not committed)
set -e
D=/root/autodl-tmp/qll/issue1015
S=$D/a2r/a2r/benchmark/bimanual_rl/configs/tasks/cooperative
sed -e 's/^name: press_microwave_start$/name: press_microwave_start_dooropen_probe/' -e 's/init_deg: 0.7,/init_deg: 10.0,/' \
  $S/press_microwave_start.yaml > $S/press_microwave_start_dooropen_probe.yaml
E=$D/a2r/a2r/benchmark/bimanual_rl/experts/cooperative
cp $E/press_microwave_start.py $E/press_microwave_start_dooropen_probe.py
bash $D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/press_microwave_start --expert $D/probe_expert.py \
  --num_envs 64 --seed 101 --echo_envs 0 --trace 0,1 --out $D/runs/probe4
bash $D/sim.sh -m a2r.benchmark.bimanual_rl.harness.run --spec cooperative/press_microwave_start_dooropen_probe \
  --expert $D/probe_expert.py --num_envs 16 --seed 101 --echo_envs 0 --out $D/runs/probe4_dooropen || true
