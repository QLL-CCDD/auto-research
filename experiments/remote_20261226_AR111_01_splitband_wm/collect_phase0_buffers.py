#!/usr/bin/env python3
"""
AR111-01 SplitBand-WM Phase-0.0 CPU-only Dataset Collector (0 GPUh).

Collects strictly disjoint train/val episode buffers for P0-3 fixed-camera benchmarks:
  1. ALE/Breakout-v5 (sticky=0.25, frameskip=4, 64x64 RGB)
  2. DMC-Vision reacher/hard (fixed overhead camera, action_repeat=2, 64x64 RGB + physics state + stationary red target)

Zero external checkpoints, zero GPU usage (run with CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _resize_64(frame: np.ndarray) -> np.ndarray:
    if frame.shape[0] == 64 and frame.shape[1] == 64:
        return frame.astype(np.uint8, copy=False)
    img = Image.fromarray(frame)
    return np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)


def _collect_dmc_episode(task_args: tuple[str, str, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    domain, task, ep_len, action_repeat, ep_seed = task_args
    from dm_control import suite

    rng = np.random.default_rng(ep_seed)
    env = suite.load(domain, task, task_kwargs={"random": ep_seed})
    spec = env.action_spec()
    act_dim = int(spec.shape[0])
    env.reset()
    img0 = env.physics.render(height=64, width=64, camera_id=0)
    st0 = env.physics.get_state().astype(np.float32)
    ep_frames = [img0.astype(np.uint8)]
    ep_actions = []
    ep_states = [st0]

    # Mix of slow-velocity segments (stress-testing tau=0.06!) and medium/fast segments
    ou = np.zeros(act_dim, dtype=np.float32)
    freq = rng.uniform(0.05, 0.22, size=act_dim).astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=act_dim).astype(np.float32)
    amp = rng.uniform(0.20, 0.85, size=act_dim).astype(np.float32)

    for t in range(ep_len):
        # Periodically include low-amplitude slow segments to ensure rich slow-20% frames
        speed_scale = 0.25 if ((t // 25) % 3 == 1) else 1.0
        ou = 0.72 * ou + 0.40 * rng.normal(0.0, 1.0, size=act_dim).astype(np.float32)
        act = np.clip(speed_scale * (0.55 * amp * np.sin(freq * t + phase) + 0.45 * ou), -1.0, 1.0).astype(np.float32)
        for _ in range(action_repeat):
            env.step(act)
        img = env.physics.render(height=64, width=64, camera_id=0)
        st = env.physics.get_state().astype(np.float32)
        ep_actions.append(act)
        ep_frames.append(img.astype(np.uint8))
        ep_states.append(st)

    return (
        np.stack(ep_frames, axis=0),
        np.stack(ep_actions, axis=0),
        np.stack(ep_states, axis=0),
        ep_seed,
    )


def _collect_dmc_env_parallel(
    domain: str,
    task: str,
    n_train_eps: int,
    n_val_eps: int,
    ep_len: int,
    action_repeat: int,
    seed_base: int,
    workers: int = 8,
) -> dict[str, Any]:
    tr_jobs = [(domain, task, ep_len, action_repeat, seed_base + i) for i in range(n_train_eps)]
    va_jobs = [(domain, task, ep_len, action_repeat, seed_base + 10_000 + i) for i in range(n_val_eps)]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        tr_res = pool.map(_collect_dmc_episode, tr_jobs)
        va_res = pool.map(_collect_dmc_episode, va_jobs)

    tr_f = np.stack([r[0] for r in tr_res], axis=0)
    tr_a = np.stack([r[1] for r in tr_res], axis=0)
    tr_s = np.stack([r[2] for r in tr_res], axis=0)
    tr_seeds = [r[3] for r in tr_res]

    va_f = np.stack([r[0] for r in va_res], axis=0)
    va_a = np.stack([r[1] for r in va_res], axis=0)
    va_s = np.stack([r[2] for r in va_res], axis=0)
    va_seeds = [r[3] for r in va_res]

    assert len(set(tr_seeds) & set(va_seeds)) == 0, "train/val episode seed overlap!"

    va_norm = (va_f.astype(np.float32) / 127.5) - 1.0
    per_ep_std = np.std(va_norm, axis=1)
    static_frac = float(np.mean(np.max(per_ep_std, axis=-1) < 0.02))
    mot_l1 = float(np.mean(np.abs(va_norm[:, 1:] - va_norm[:, :-1])))

    return {
        "env_name": f"dmc_{domain}_{task}",
        "action_type": "continuous",
        "action_dim": int(tr_a.shape[-1]),
        "train_frames": tr_f,
        "train_actions": tr_a,
        "train_states": tr_s,
        "val_frames": va_f,
        "val_actions": va_a,
        "val_states": va_s,
        "meta": {
            "env_id": f"dmc/{domain}_{task}",
            "action_repeat": action_repeat,
            "state_dim": int(tr_s.shape[-1]),
            "n_train_eps": n_train_eps,
            "n_val_eps": n_val_eps,
            "ep_len": ep_len,
            "train_frames_total": int(n_train_eps * (ep_len + 1)),
            "val_frames_total": int(n_val_eps * (ep_len + 1)),
            "static_pixel_fraction": round(static_frac, 4),
            "mean_step_motion_l1": round(mot_l1, 5),
            "train_ep_seeds": tr_seeds,
            "val_ep_seeds": va_seeds,
        },
    }


def _collect_atari_env(
    env_id: str,
    n_train_eps: int,
    n_val_eps: int,
    ep_len: int,
    sticky: float,
    seed_base: int,
) -> dict[str, Any]:
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    env = gym.make(env_id, repeat_action_probability=sticky, frameskip=4)
    n_actions = int(env.action_space.n)

    def _run_episodes(n_eps: int, offset: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
        frames_all = []
        actions_all = []
        ep_seeds = []
        for ep_idx in range(n_eps):
            ep_seed = int(seed_base + offset + ep_idx)
            ep_seeds.append(ep_seed)
            rng = np.random.default_rng(ep_seed)
            obs, _ = env.reset(seed=ep_seed)
            for _ in range(4):
                obs, _, term, trunc, _ = env.step(1 if n_actions > 1 else 0)
                if term or trunc:
                    obs, _ = env.reset(seed=ep_seed + 9999)
            ep_frames = [_resize_64(obs)]
            ep_actions = []
            cur_act = int(rng.integers(0, n_actions))
            hold = 0
            for t in range(ep_len):
                if hold <= 0:
                    if "Breakout" in env_id and (t % 12 == 0 or rng.random() < 0.20):
                        cur_act = 1
                        hold = 1
                    else:
                        cur_act = int(rng.integers(0, n_actions))
                        hold = int(rng.integers(1, 5))
                hold -= 1
                obs, _, term, trunc, _ = env.step(cur_act)
                ep_actions.append(cur_act)
                ep_frames.append(_resize_64(obs))
                if term or trunc:
                    obs, _ = env.reset(seed=ep_seed + 50_000 + t)
                    for _ in range(2):
                        obs, _, _, _, _ = env.step(1 if n_actions > 1 else 0)
            frames_all.append(np.stack(ep_frames, axis=0))
            actions_all.append(np.asarray(ep_actions, dtype=np.int64))
        return np.stack(frames_all, axis=0), np.stack(actions_all, axis=0), ep_seeds

    tr_f, tr_a, tr_seeds = _run_episodes(n_train_eps, offset=0)
    va_f, va_a, va_seeds = _run_episodes(n_val_eps, offset=10_000)
    env.close()
    assert len(set(tr_seeds) & set(va_seeds)) == 0, "train/val episode seed overlap!"

    va_norm = (va_f.astype(np.float32) / 127.5) - 1.0
    per_ep_std = np.std(va_norm, axis=1)
    static_frac = float(np.mean(np.max(per_ep_std, axis=-1) < 0.02))
    mot_l1 = float(np.mean(np.abs(va_norm[:, 1:] - va_norm[:, :-1])))

    return {
        "env_name": env_id,
        "action_type": "discrete",
        "action_dim": n_actions,
        "train_frames": tr_f,
        "train_actions": tr_a,
        "train_states": np.zeros((n_train_eps, ep_len + 1, 1), dtype=np.float32),
        "val_frames": va_f,
        "val_actions": va_a,
        "val_states": np.zeros((n_val_eps, ep_len + 1, 1), dtype=np.float32),
        "meta": {
            "env_id": env_id,
            "sticky": sticky,
            "n_train_eps": n_train_eps,
            "n_val_eps": n_val_eps,
            "ep_len": ep_len,
            "train_frames_total": int(n_train_eps * (ep_len + 1)),
            "val_frames_total": int(n_val_eps * (ep_len + 1)),
            "static_pixel_fraction": round(static_frac, 4),
            "mean_step_motion_l1": round(mot_l1, 5),
            "train_ep_seeds": tr_seeds,
            "val_ep_seeds": va_seeds,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--envs", type=str, default="atari_breakout,dmc_reacher_hard")
    ap.add_argument("--n_train_eps", type=int, default=48)
    ap.add_argument("--n_val_eps", type=int, default=16)
    ap.add_argument("--ep_len", type=int, default=140)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    wanted = [e.strip() for e in args.envs.split(",") if e.strip()]
    registry = {
        "atari_breakout": lambda: _collect_atari_env("ALE/Breakout-v5", args.n_train_eps, args.n_val_eps, args.ep_len, 0.25, 11000),
        "dmc_reacher_hard": lambda: _collect_dmc_env_parallel("reacher", "hard", args.n_train_eps, args.n_val_eps, args.ep_len, 2, 55000, workers=args.workers),
        "dmc_ball_in_cup_catch": lambda: _collect_dmc_env_parallel("ball_in_cup", "catch", args.n_train_eps, args.n_val_eps, args.ep_len, 4, 33000, workers=args.workers),
    }

    summary: dict[str, Any] = {}
    for key in wanted:
        npz_path = out_dir / f"{key}.npz"
        if args.skip_existing and npz_path.exists():
            print(f"[collect] {key}: skipping existing {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)", flush=True)
            continue
        ts = time.perf_counter()
        data = registry[key]()
        np.savez_compressed(
            npz_path,
            train_frames=data["train_frames"],
            train_actions=data["train_actions"],
            train_states=data["train_states"],
            val_frames=data["val_frames"],
            val_actions=data["val_actions"],
            val_states=data["val_states"],
            action_type=np.array(data["action_type"]),
            action_dim=np.array(data["action_dim"], dtype=np.int64),
        )
        dt = time.perf_counter() - ts
        data["meta"]["collect_s"] = round(dt, 2)
        data["meta"]["file_mb"] = round(npz_path.stat().st_size / (1024 * 1024), 2)
        summary[key] = data["meta"]
        print(
            f"[collect] {key}: train={data['train_frames'].shape} val={data['val_frames'].shape} "
            f"static_frac={data['meta']['static_pixel_fraction']:.3f} mot_l1={data['meta']['mean_step_motion_l1']:.4f} "
            f"size={data['meta']['file_mb']}MB time={dt:.1f}s",
            flush=True,
        )

    meta_path = out_dir / "dataset_meta.json"
    meta_path.write_text(json.dumps({"total_collect_s": round(time.perf_counter() - t0, 2), "envs": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"[collect] DONE in {time.perf_counter() - t0:.1f}s -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
