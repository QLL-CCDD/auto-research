"""#1013: does a reset after a latched episode reopen the door?"""
import math, os, sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
import torch
from a2r.benchmark.bimanual_rl.harness import session as S

n = 16
env = S.make_env("cooperative/close_microwave_door", n, seed=3)
art = env.articulated["oven"]
asset = art.asset
latch = [x for x in env.implementations if type(x).__name__ == "LatchInterlockPlugin"][0]
D = art.dof["door"]
ids = torch.arange(n, device=env.device)


def show(tag):
    q = asset.data.joint_pos[:, D] * 180 / math.pi
    lim = asset.data.joint_pos_limits[:, D, 1] * 180 / math.pi
    px = asset.root_physx_view.get_dof_positions()[:, D] * 180 / math.pi
    print(f"PROBE {tag}: q[min {q.min():.1f} max {q.max():.1f}] physx[min {px.min():.1f} max {px.max():.1f}] "
          f"unlocked {int(latch.unlocked.sum())}/{n} upper_lim[min {lim.min():.1f} max {lim.max():.1f}]", flush=True)


def lock_all():
    asset.write_joint_state_to_sim(torch.zeros(n, 1, device=env.device), torch.zeros(n, 1, device=env.device), joint_ids=[D])
    asset.set_joint_position_target(torch.full((n, 1), math.radians(10.0), device=env.device), joint_ids=[D])
    latch.reset(ids)
    zero = torch.zeros(n, 14, device=env.device)
    for _ in range(10):
        env.step(zero)


for k, seed in enumerate((101, 102, 103, 104)):
    torch.manual_seed(seed)
    env.reset_to_home(settle_steps=20, apply_keyframe_filter=True)
    show(f"reset{k} seed{seed}")
    lock_all()
    show(f"locked{k}")
sys.stdout.flush()
os._exit(0)
