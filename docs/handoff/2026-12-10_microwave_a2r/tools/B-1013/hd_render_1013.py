"""Report videos (not committed): replay saved traces with two close cameras following each episode's oven pose,
960x720 per view, PathTracing 24 spp, brown backdrop, one H.264 pass at crf 17."""
import argparse
import json
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--traces", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pick", default="0,1")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--probe", action="store_true", help="render one still per picked trace only (camera check)")
args = ap.parse_args()

from isaaclab.app import AppLauncher

lp = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(lp)
la = lp.parse_args([])
la.headless, la.enable_cameras, la.device = True, True, "cuda:0"
app = AppLauncher(la).app

import numpy as np
import torch
from PIL import Image

from a2r.benchmark.bimanual_rl.factory import rtx_render
from a2r.benchmark.bimanual_rl.factory.spec_env import BimanualSpecEnv, make_bimanual_cfg

spec = "cooperative/close_microwave_door"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=False)
traces = torch.load(args.traces, weights_only=False)
print("traces", [(i, t.get("name"), t.get("outcome"), len(t.get("frames") or [])) for i, t in enumerate(traces)])
cfg = make_bimanual_cfg(spec)
cfg.scene.num_envs = 1
cfg.keep_visuals = True
cfg.enable_render_cameras = True
cfg.render_width, cfg.render_height = 960, 720
rtx_render.configure_render_cfg(cfg, "pathtracing", pt_spp=24)
env = BimanualSpecEnv(cfg, render_mode="rgb_array")
print(rtx_render.apply_rtx_settings("pathtracing", pt_spp=24))
env.reset()
ids = torch.tensor([0], device=env.device)
UP = np.array([0, 0, 1.0])
report = []
for i in [int(v) for v in args.pick.split(",")]:
    ep = traces[i]
    snaps = ep["frames"]
    root = snaps[0]["extra/art/oven/root"].detach().cpu().float().reshape(-1)
    p, (w, x, y, z) = root[:3].numpy(), root[3:7].tolist()
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    key = p + R @ np.array([-0.10, -0.28, 0.15])     # the swinging door's area
    n, t = R @ np.array([0.0, -1.0, 0.0]), R @ np.array([1.0, 0.0, 0.0])
    # the hand works on the hinge-side (-t) face of the open door
    cams = {"front_3q": (key - 0.66 * t + 0.52 * n + 0.48 * UP, key),
            "side": (key - 0.02 * t + 0.30 * n + 1.02 * UP, key + 0.01 * n)}
    for name, (eye, at) in cams.items():
        env.set_render_camera_pose(name, eye.tolist(), at.tolist(), env_id=0)
    sample = list(range(0, len(snaps), args.stride))
    if sample[-1] != len(snaps) - 1:
        sample.append(len(snaps) - 1)
    if args.probe:
        sample = [0, int(len(snaps) * 0.36), int(len(snaps) * 0.55), len(snaps) - 1]
    frames = []
    for k, s in enumerate(sample):
        env.restore_render({kk: v.unsqueeze(0).to(env.device) for kk, v in snaps[s].items() if torch.is_tensor(v)}, ids)
        env.sim.forward()
        for _ in range(8 if (k == 0 or args.probe) else 2):
            env.sim.render()
        views = env.render_all_views(env_id=0)
        frames.append(np.concatenate([np.asarray(views[c])[..., :3] for c in cams], axis=1).astype(np.uint8))
    name = f"ep{i}_{ep.get('name')}_{ep.get('outcome')}"
    if not args.probe:
        frames += [frames[-1]] * 20
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{frames[0].shape[1]}x{frames[0].shape[0]}", "-r", str(30 / args.stride * 0.75), "-i",
                                 "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags",
                                 "+faststart", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        proc.wait()
    marks = range(len(frames)) if args.probe else [0, int(len(sample) * 0.36), int(len(sample) * 0.55), len(sample) - 1]
    strip = np.concatenate([np.asarray(Image.fromarray(frames[m]).resize((960, 360))) for m in marks], axis=0)
    Image.fromarray(strip).save(out / f"{name}_strip.png")
    report.append({"i": i, "name": ep.get("name"), "outcome": ep.get("outcome"), "frames": len(frames),
                   "rgb_std": float(np.std(frames[0]))})
    print(report[-1], flush=True)
(out / "report.json").write_text(json.dumps(report, indent=1))
import os

os._exit(0)
