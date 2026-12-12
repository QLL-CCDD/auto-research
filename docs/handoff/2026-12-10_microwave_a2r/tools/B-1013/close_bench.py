"""#1013 closing-side latch signature bench: joint efforts / staged door states on the shared microwave, 64 envs."""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--substeps", type=int, default=1, help="2 = half physics dt, twice the decimation")
ap.add_argument("--out", required=True)
args = ap.parse_args()
app = AppLauncher(headless=True).app

import torch

from a2r.benchmark.bimanual_rl.harness import session as S

SPEC = "cooperative/close_microwave_door"
over = {"sim.dt": 1.0 / (240 * args.substeps), "decimation": 8 * args.substeps} if args.substeps > 1 else {}
env = S.make_env(SPEC, args.n, seed=3, **over)
n, dev = args.n, env.device
art = env.articulated["oven"]
asset = art.asset
latch = [x for x in env.implementations if type(x).__name__ == "LatchInterlockPlugin"][0]
latch.check_every_substeps = 2 * args.substeps
dt = float(env.cfg.sim.dt * env.cfg.decimation)
zero = torch.zeros(n, 14, device=dev)
D = art.dof["door"]
ids = torch.arange(n, device=dev)
res = {"control_dt": dt, "physics_dt": float(env.cfg.sim.dt)}
deg = lambda x: x * 180.0 / math.pi
rad = lambda x: x * math.pi / 180.0
door = lambda: deg(asset.data.joint_pos[:, D])


def effort(t=None):
    eff = torch.zeros(n, asset.num_joints, device=dev)
    if t is not None:
        eff[:, D] = t
    asset.set_joint_effort_target(eff)


def stage(angle_deg, vel=None):
    """Home, then put the door at ``angle_deg`` (bench staging) and let the latch read it."""
    S.reset_home(env, 3)
    effort()
    q = rad(torch.as_tensor(angle_deg, dtype=torch.float32, device=dev).expand(n))[:, None]
    v = torch.zeros(n, 1, device=dev) if vel is None else vel[:, None]
    asset.write_joint_state_to_sim(q.clone(), v, joint_ids=[D])
    asset.set_joint_position_target(torch.maximum(q, torch.full_like(q, rad(10.0))), joint_ids=[D])
    latch.reset(ids)
    return asset.data.root_pos_w.clone()


def run(seconds, track=None):
    for _ in range(int(round(seconds / dt))):
        env.step(zero)
        if track is not None:
            track()


def table(x, y, **extra):
    return [dict(level=round(float(x[i]), 3), locked=bool(y[i]), **{k: round(float(v[i]), 3) for k, v in extra.items()})
            for i in range(n)]


def threshold(x, locked):
    return {"min_latched": round(float(x[locked].min()), 3) if bool(locked.any()) else None,
            "max_unlatched": round(float(x[~locked].max()), 3) if bool((~locked).any()) else None,
            "n_latched": int(locked.sum()), "n": n}


# C1 closing torque from a popped door (10 deg), held 2 s, then released 2 s
tau = torch.linspace(0.3, 2.0, n, device=dev)
p0 = stage(10.0)
lowest = door().clone()
effort(-tau)
run(2.0, lambda: lowest.copy_(torch.minimum(lowest, door())))
effort()
run(2.0)
locked = ~latch.unlocked
res["torque_close"] = dict(threshold(tau, locked), rows=table(tau, locked, lowest_deg=lowest, final_deg=door()),
                           base_mm=float(1000 * (asset.data.root_pos_w - p0).norm(dim=-1).max()))
print("C1", threshold(tau, locked), flush=True)

# C3 door resting near closed without a push: it must not count as latched
rest = torch.linspace(1.3, 9.5, n, device=dev)
stage(rest)
ever_locked = torch.zeros(n, dtype=torch.bool, device=dev)
run(4.0, lambda: ever_locked.logical_or_(~latch.unlocked))
res["small_angle_rest"] = {"n_ever_latched": int(ever_locked.sum()), "final_deg_min": float(door().min()),
                           "final_deg_max": float(door().max())}
print("C3", res["small_angle_rest"], flush=True)

# C4 swung shut and let go: closing speed dose-response from 40 deg
speed = torch.linspace(0.5, 8.0, n, device=dev)
stage(40.0, vel=-speed)
lowest = door().clone()
run(3.0, lambda: lowest.copy_(torch.minimum(lowest, door())))
locked = ~latch.unlocked
res["speed_close"] = dict(threshold(speed, locked), rows=table(speed, locked, lowest_deg=lowest, final_deg=door()))
print("C4", threshold(speed, locked), flush=True)

# C6 policy observation points stay near the scene
stage(70.0)
out = env.step(zero)[0]


def walk(x, key="obs"):
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, f"{key}.{k}")
    elif torch.is_tensor(x) and "point" in key:
        res.setdefault("points_absmax", {})[key] = round(float(x[..., :3].abs().max()), 3)


walk(out)
print("C6", res.get("points_absmax"), flush=True)
json.dump(res, open(args.out, "w"), indent=1)
print("BENCH_DONE", flush=True)
sys.stdout.flush()
os._exit(0)
