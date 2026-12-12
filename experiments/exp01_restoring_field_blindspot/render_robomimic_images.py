#!/usr/bin/env python3
"""
VAL-01 Stage 4a: Render Official Dual-Camera 84x84 RGB Images from Official RoboMimic v141 States
=================================================================================================
Zero shortcuts: replays exact `model_file` + MuJoCo `states[t]` from official
`{can,square,lift}_ph_low_dim_v141.hdf5` using `robosuite 1.4.1` offscreen rendering
(`agentview` + `robot0_eye_in_hand`, 84x84 uint8 RGB) across parallel workers.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


def _render_chunk(args: Tuple[str, List[str], int, str, str]) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    hdf5_path, demo_keys, img_size, robosuite_deps, gl_backend = args
    os.environ["MUJOCO_GL"] = gl_backend
    if robosuite_deps and robosuite_deps not in sys.path:
        sys.path.insert(0, robosuite_deps)
    import robosuite

    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        env_name = env_args["env_name"]
        kw = dict(env_args["env_kwargs"])
        kw.update(
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            use_object_obs=False,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=img_size,
            camera_widths=img_size,
            hard_reset=False,
        )
        env = robosuite.make(env_name, **kw)
        out = []
        try:
            for dk in demo_keys:
                ep = f["data"][dk]
                model_xml = ep.attrs["model_file"]
                states = ep["states"][:]
                env.reset()
                xml = env.edit_model_xml(model_xml)
                env.reset_from_xml_string(xml)
                T = states.shape[0]
                av = np.empty((T, img_size, img_size, 3), dtype=np.uint8)
                eih = np.empty((T, img_size, img_size, 3), dtype=np.uint8)
                for t in range(T):
                    env.sim.set_state_from_flattened(states[t])
                    env.sim.forward()
                    # Flip vertically to standard top-down RGB image convention
                    av[t] = env.sim.render(width=img_size, height=img_size, camera_name="agentview")[::-1]
                    eih[t] = env.sim.render(width=img_size, height=img_size, camera_name="robot0_eye_in_hand")[::-1]
                out.append((dk, av, eih))
        finally:
            env.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_hdf5", required=True)
    ap.add_argument("--dst_hdf5", required=True)
    ap.add_argument("--img_size", type=int, default=84)
    ap.add_argument("--n_workers", type=int, default=8)
    ap.add_argument("--gl", default="osmesa")
    ap.add_argument("--robosuite_deps", default="")
    args = ap.parse_args()

    t0 = time.time()
    with h5py.File(args.src_hdf5, "r") as f:
        demos = sorted(list(f["data"].keys()))
        env_args_str = f["data"].attrs["env_args"]

    chunks: List[List[str]] = [[] for _ in range(max(1, args.n_workers))]
    for i, dk in enumerate(demos):
        chunks[i % len(chunks)].append(dk)
    work = [(args.src_hdf5, ch, args.img_size, args.robosuite_deps, args.gl) for ch in chunks if ch]

    print(f"[render_robomimic_images] Rendering {len(demos)} demos @ {args.img_size}x{args.img_size} ({len(work)} workers, GL={args.gl})...", flush=True)
    ctx = mp.get_context("spawn")
    rendered: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with ctx.Pool(len(work)) as pool:
        for res_list in pool.imap_unordered(_render_chunk, work):
            for dk, av, eih in res_list:
                rendered[dk] = (av, eih)
            print(f"  progress: {len(rendered)}/{len(demos)} demos ({time.time() - t0:.1f}s)", flush=True)

    Path(args.dst_hdf5).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.src_hdf5, "r") as fsrc, h5py.File(args.dst_hdf5, "w") as fdst:
        gdata = fdst.create_group("data")
        gdata.attrs["env_args"] = env_args_str
        for dk in demos:
            esrc = fsrc["data"][dk]
            edst = gdata.create_group(dk)
            for k, v in esrc.attrs.items():
                edst.attrs[k] = v
            edst.create_dataset("actions", data=esrc["actions"][:])
            edst.create_dataset("states", data=esrc["states"][:])
            obs_dst = edst.create_group("obs")
            for k in ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]:
                obs_dst.create_dataset(k, data=esrc["obs"][k][:])
            av, eih = rendered[dk]
            obs_dst.create_dataset("agentview_image", data=av, compression="gzip", compression_opts=1)
            obs_dst.create_dataset("robot0_eye_in_hand_image", data=eih, compression="gzip", compression_opts=1)

    print(f"[render_robomimic_images] DONE -> {args.dst_hdf5} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
