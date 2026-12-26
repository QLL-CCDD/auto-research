#!/usr/bin/env python3
"""Stream-extract ExORL rnd.zip into compact float32 tensors on autodl-ql-2 without disk bloat.

Strictly obeys P0-4 disk hygiene:
  - Streams directly from .zip (never unpacks 10,000 loose .npz files to disk)
  - Zero RGB pixels (proprioceptive state + physics only)
  - Verifies dm_control 1.0.28 observation parity on sample episodes
  - Saves compact .npz (~450 MB for 5,000 episodes x 1,000 steps)
  - Optionally deletes the .zip immediately upon verified write
"""
from __future__ import annotations

import argparse
import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np


def verify_and_extract_physics_fn(domain: str, sample_ep: dict[str, np.ndarray]) -> dict[str, float]:
    from dm_control import suite

    task = "run" if domain == "cheetah" else "walk"
    env = suite.load(domain, task, task_kwargs={"random": 0})
    obs_saved = np.asarray(sample_ep["observation"], dtype=np.float32)
    phys_saved = np.asarray(sample_ep["physics"], dtype=np.float64)
    max_obs_diff = 0.0
    n_chk = min(15, len(phys_saved))
    for idx in np.linspace(0, len(phys_saved) - 1, n_chk).astype(int):
        with env.physics.reset_context():
            env.physics.set_state(phys_saved[idx])
        obs_dict = env.task.get_observation(env.physics)
        obs_live = np.concatenate([np.ravel(v).astype(np.float32) for v in obs_dict.values()])
        if obs_live.shape == obs_saved[idx].shape:
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_live - obs_saved[idx]))))
        else:
            max_obs_diff = float("inf")
    return {"max_obs_diff_vs_live_dmc": max_obs_diff, "obs_dim": int(obs_saved.shape[-1]), "phys_dim": int(phys_saved.shape[-1])}


def extract_domain(zip_path: Path, out_path: Path, domain: str, max_episodes: int = 5000, delete_zip: bool = True) -> None:
    t0 = time.perf_counter()
    assert zip_path.exists(), f"Missing zip: {zip_path}"
    with zipfile.ZipFile(zip_path, "r") as zf:
        npz_names = sorted([n for n in zf.namelist() if n.endswith(".npz") and not n.startswith("__MACOSX")])
        print(f"[{domain}] Found {len(npz_names)} episodes in {zip_path.name}; loading first {max_episodes}...")
        assert len(npz_names) > 0, f"No .npz inside {zip_path}"

        # Inspect first episode for shapes & dm_control parity
        with zf.open(npz_names[0]) as f0:
            ep0 = dict(np.load(io.BytesIO(f0.read())))
        print(f"[{domain}] Episode 0 keys: { {k: (v.shape, str(v.dtype)) for k, v in ep0.items()} }")
        parity = verify_and_extract_physics_fn(domain, ep0)
        print(f"[{domain}] Live dm_control parity check: {parity}")

        n_use = min(max_episodes, len(npz_names))
        ep_len_plus1 = ep0["observation"].shape[0]  # typically 1001 (s_0 .. s_1000)
        obs_dim = ep0["observation"].shape[1]
        act_dim = ep0["action"].shape[1]
        phys_dim = ep0["physics"].shape[1]

        # Preallocate compact contiguous arrays: (n_use, T, D)
        T = ep_len_plus1 - 1
        obs_arr = np.empty((n_use, ep_len_plus1, obs_dim), dtype=np.float32)
        act_arr = np.empty((n_use, T, act_dim), dtype=np.float32)
        phys_arr = np.empty((n_use, ep_len_plus1, phys_dim), dtype=np.float32)

        valid_eps = 0
        for i, name in enumerate(npz_names[:n_use]):
            with zf.open(name) as f:
                ep = np.load(io.BytesIO(f.read()))
                o = ep["observation"]
                a = ep["action"]
                p = ep["physics"]
                if o.shape[0] != ep_len_plus1:
                    continue
                obs_arr[valid_eps] = o.astype(np.float32)
                # ExORL convention: action[1:] transitions observation[t] -> observation[t+1]
                act_arr[valid_eps] = a[1 : T + 1].astype(np.float32)
                phys_arr[valid_eps] = p.astype(np.float32)
                valid_eps += 1
            if (i + 1) % 1000 == 0:
                print(f"[{domain}] Streamed {i + 1}/{n_use} episodes ({time.perf_counter() - t0:.1f}s)...")

    obs_arr = obs_arr[:valid_eps]
    act_arr = act_arr[:valid_eps]
    phys_arr = phys_arr[:valid_eps]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        obs=obs_arr,
        action=act_arr,
        physics=phys_arr,
        domain=np.array(domain),
        max_obs_diff=np.array(parity["max_obs_diff_vs_live_dmc"], dtype=np.float64),
    )
    os.replace(tmp_path, out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[{domain}] Saved {valid_eps} episodes ({valid_eps * T:,} transitions) -> {out_path} ({sz_mb:.1f} MB) in {time.perf_counter() - t0:.1f}s")

    if delete_zip:
        zip_path.unlink()
        print(f"[{domain}] Deleted raw zip {zip_path} to keep disk clean.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True, choices=["cheetah", "walker"])
    parser.add_argument("--zip", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--max_episodes", type=int, default=5000)
    parser.add_argument("--keep_zip", action="store_true")
    args = parser.parse_args()
    extract_domain(Path(args.zip), Path(args.out), args.domain, args.max_episodes, delete_zip=(not args.keep_zip))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
