"""Render the microwave keypad panel and the whole front in Isaac (texture mapping check)."""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
app = AppLauncher(headless=True, enable_cameras=True).app

import isaaclab.sim as sim_utils
import torch
from isaaclab.sensors import Camera, CameraCfg
from PIL import Image

os.makedirs(args.out, exist_ok=False)
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cpu", gravity=(0.0, 0.0, 0.0)))
sim_utils.DomeLightCfg(intensity=1200.0).func("/World/light", sim_utils.DomeLightCfg(intensity=1200.0))
cfg = sim_utils.UsdFileCfg(usd_path=args.usd)
cfg.func("/World/oven", cfg)
cam = Camera(CameraCfg(prim_path="/World/cam", width=960, height=960, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=50.0, clipping_range=(0.02, 20.0))))
sim.reset()
for name, eye, at in (("panel", (0.188, -0.46, 0.197), (0.188, -0.18, 0.197)),
                      ("front", (0.35, -1.15, 0.45), (0.0, -0.1, 0.13))):
    cam.set_world_poses_from_view(torch.tensor([eye]), torch.tensor([at]))
    for _ in range(40):
        sim.step()
        cam.update(sim.get_physics_dt())
    Image.fromarray(cam.data.output["rgb"][0, ..., :3].cpu().numpy()).save(f"{args.out}/{name}.png")
    print("SAVED", name, flush=True)
sys.stdout.flush()
os._exit(0)
