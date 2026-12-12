"""One-off #1098 self-check: farthest point of the first-frame point cloud across parallel envs."""
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from a2r.benchmark.bimanual_rl.harness import session as H

env = H.make_env("carry/place_bowl_in_microwave", 64)
H.reset_home(env, 0)
p = env._get_observations()["points"]
print("points", tuple(p.shape), "max_norm_m", float(p.norm(dim=-1).max()), "max_abs_m", float(p.abs().max()), flush=True)
env.close()
app.close()
