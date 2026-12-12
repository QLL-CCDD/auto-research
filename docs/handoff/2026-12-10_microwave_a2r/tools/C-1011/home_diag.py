import sys, json, math, argparse
from isaaclab.app import AppLauncher
app = AppLauncher(argparse.Namespace(headless=True, enable_cameras=False)).app
import torch
from a2r.benchmark.bimanual_rl.factory.spec_env import BimanualSpecEnv, make_bimanual_cfg
spec = "carry/place_bowl_in_microwave"
cfg = make_bimanual_cfg(spec); cfg.scene.num_envs = 384; cfg.nominal_mode = False; cfg.eval_mode = True
env = BimanualSpecEnv(cfg)
torch.manual_seed(101)
wh = env.reset_to_home(settle_steps=20, apply_keyframe_filter=True)
why = (wh.get("keyframe_result") or {}).get("why")
mg = (wh.get("keyframe_result") or {}).get("min_margin_right")
b = env.scene["bowl"].data.root_pos_w - env.scene.env_origins
rows = []
for i in range(384):
    rows.append(dict(i=i, bx=float(b[i,0]), by=float(b[i,1]), ok=bool(wh["feasible"][i]), why=why[i] if why is not None else None, mg=float(mg[i]) if mg is not None else None))
json.dump(rows, open(sys.argv[1], "w"))
print("done", sum(r["ok"] for r in rows), len(rows))

import os; os._exit(0)
