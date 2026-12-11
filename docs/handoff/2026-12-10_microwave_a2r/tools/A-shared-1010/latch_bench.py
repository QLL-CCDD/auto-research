"""Latch signature bench of the shared microwave: joint efforts on the free oven, 64 envs. Writes JSON."""
import argparse
import json
import math
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--spec", default="cooperative/open_microwave_door")
ap.add_argument("--out", required=True)
args = ap.parse_args()
app = AppLauncher(headless=True).app

import torch

from a2r.benchmark.bimanual_rl.harness import session as S

env = S.make_env(args.spec, args.n, seed=3)
n, dev = args.n, env.device
art = env.articulated["oven"]
asset = art.asset
latch = [x for x in env.implementations if type(x).__name__ == "LatchInterlockPlugin"][0]
dt = float(env.cfg.sim.dt * env.cfg.decimation)
res = {"control_dt": dt, "joints": list(asset.joint_names), "bodies": list(asset.body_names)}
zero = torch.zeros(n, 14, device=dev)
D, B = art.dof["door"], art.dof["release"]
deg = lambda x: x * 180.0 / math.pi


def reset():
    S.reset_home(env, 3)
    asset.set_joint_effort_target(torch.zeros(n, asset.num_joints, device=dev))
    return asset.data.root_pos_w.clone()


def run(seconds, door=None, button=None, actions=None, track=None):
    eff = torch.zeros(n, asset.num_joints, device=dev)
    if door is not None:
        eff[:, D] = door
    if button is not None:
        eff[:, B] = button
    asset.set_joint_effort_target(eff)
    for _ in range(int(round(seconds / dt))):
        env.step(zero if actions is None else actions())
        if track is not None:
            track()


def stats(t):
    return {"min": round(float(t.min()), 4), "max": round(float(t.max()), 4), "mean": round(float(t.float().mean()), 4)}


q = lambda j: asset.data.joint_pos[:, j]
moved = lambda p0: (asset.data.root_pos_w - p0).norm(dim=-1)

# T0 zero action
p0 = reset()
q0 = deg(q(D)).clone()
run(14.0)
res["zero_action_14s"] = {"door_deg": stats(deg(q(D))), "door_drift_deg": stats((deg(q(D)) - q0).abs()),
                          "button_mm": stats(1000 * q(B)), "base_mm": stats(1000 * moved(p0)),
                          "unlocked_envs": int(latch.unlocked.sum())}
print("T0", res["zero_action_14s"], flush=True)

# T1 locked pull
p0 = reset()
run(0.5)
levels = torch.linspace(0.5, 12.0, n, device=dev)
mx = [torch.zeros(n, device=dev), torch.zeros(n, device=dev)]


def peak():
    mx[0] = torch.maximum(mx[0], deg(q(D)))
    mx[1] = torch.maximum(mx[1], moved(p0))


run(2.0, door=levels, track=peak)
res["locked_pull_0.5_12Nm"] = {"door_deg_max": stats(mx[0]), "base_mm_max": stats(1000 * mx[1]),
                               "unlocked_envs": int(latch.unlocked.sum())}
print("T1", res["locked_pull_0.5_12Nm"], flush=True)

# T2 button force dose-response, then pop
p0 = reset()
run(0.5)
forces = torch.linspace(3.0, 11.0, n, device=dev)
travel = torch.zeros(n, device=dev)


def tr():
    global travel
    travel = torch.maximum(travel, q(B))


run(0.6, button=forces, track=tr)
unl = latch.unlocked.clone()
first = forces[unl].min() if bool(unl.any()) else torch.tensor(float("nan"))
last = forces[~unl].max() if bool((~unl).any()) else torch.tensor(float("nan"))
res["button"] = {"min_force_unlock_N": round(float(first), 3), "max_force_locked_N": round(float(last), 3),
                 "travel_mm_unlocked_min": round(float(1000 * travel[unl].min()), 3) if bool(unl.any()) else None,
                 "travel_mm_locked_max": round(float(1000 * travel[~unl].max()), 3) if bool((~unl).any()) else None}
print("T2", res["button"], flush=True)
p0 = reset()
run(0.5)
trace = []
run(0.4, button=12.0)
run(3.0, track=lambda: trace.append(deg(q(D)).mean().item()))
res["pop"] = {"door_deg": stats(deg(q(D))), "overshoot_deg": round(max(trace), 2),
              "deg_at_0.2_0.5_1.0s": [round(trace[min(len(trace) - 1, int(t / dt))], 2) for t in (0.2, 0.5, 1.0)],
              "base_mm": stats(1000 * moved(p0))}
print("pop", res["pop"], flush=True)

# T3 closing torque dose-response from the popped position
closing = torch.linspace(0.3, 4.0, n, device=dev)
p1 = asset.data.root_pos_w.clone()
run(2.0, door=-closing)
run(1.0)
locked = ~latch.unlocked
res["close"] = {"min_torque_latch_Nm": round(float(closing[locked].min()), 3) if bool(locked.any()) else None,
                "max_torque_unlatched_Nm": round(float(closing[~locked].max()), 3) if bool((~locked).any()) else None,
                "latched_door_deg": stats(deg(q(D))[locked]) if bool(locked.any()) else None,
                "unlatched_door_deg": stats(deg(q(D))[~locked]) if bool((~locked).any()) else None,
                "base_mm": stats(1000 * moved(p1))}
print("T3", res["close"], flush=True)
p2 = asset.data.root_pos_w.clone()
mx = [torch.zeros(n, device=dev)]
run(1.5, door=8.0, track=lambda: mx.__setitem__(0, torch.maximum(mx[0], deg(q(D)))))
res["relatched_pull_8Nm"] = {"door_deg_max_latched": stats(mx[0][locked]) if bool(locked.any()) else None}
print("T4", res["relatched_pull_8Nm"], flush=True)

# T5 pull fully open and let go
p0 = reset()
run(0.5)
run(0.4, button=12.0)
run(1.0)
run(1.5, door=2.0)
a = deg(q(D)).clone()
run(3.0)
res["full_open"] = {"door_deg_at_release": stats(a), "door_deg_3s_later": stats(deg(q(D))), "base_mm": stats(1000 * moved(p0))}
print("T5", res["full_open"], flush=True)
# opening torque dose-response while ajar (hinge friction + damping)
p0 = reset()
run(0.5)
run(0.4, button=12.0)
run(1.5)
a = deg(q(D)).clone()
levels = torch.linspace(0.02, 1.0, n, device=dev)
run(1.0, door=levels)
d = deg(q(D)) - a
res["hinge_drag"] = {"min_torque_moves_Nm": round(float(levels[d > 2.0].min()), 3) if bool((d > 2.0).any()) else None}
print("hinge", res["hinge_drag"], flush=True)

# T6 random actions
p0 = reset()
gen = torch.Generator(device=dev).manual_seed(0)
ever = torch.zeros(n, dtype=torch.bool, device=dev)
mxd = [torch.zeros(n, device=dev)]


def rnd():
    ever.logical_or_(latch.unlocked)
    mxd[0] = torch.maximum(mxd[0], deg(q(D)))


run(15.0, actions=lambda: torch.rand(n, 14, generator=gen, device=dev) * 2 - 1, track=rnd)
res["random_actions_15s"] = {"envs_ever_unlocked": int(ever.sum()), "door_deg_max": stats(mxd[0])}
print("T6", res["random_actions_15s"], flush=True)

# T7 observation point cloud sanity
reset()
out = env.step(zero)[0]


def walk(x, key="obs"):
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, f"{key}.{k}")
    elif torch.is_tensor(x) and "point" in key:
        res.setdefault("points_absmax", {})[key] = round(float(x[..., :3].abs().max()), 3)


walk(out)
res["env_spacing_extent_m"] = round(float((env.scene.env_origins.max(0).values - env.scene.env_origins.min(0).values).max()), 2)
print("T7", res.get("points_absmax"), res["env_spacing_extent_m"], flush=True)
json.dump(res, open(args.out, "w"), indent=1)
print("BENCH_DONE", flush=True)
sys.stdout.flush()
import os

os._exit(0)
