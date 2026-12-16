#!/usr/bin/env python3
"""
Shared RoboMimic 3D MuJoCo 7-DoF Franka Panda Data Loader & Vectorized Subproc Evaluator
(供 VAL-01 Stage 3 与 VAL-02 Stage 3 共同复用，100% 官方对齐 robosuite 1.4.1 + v141 HDF5)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch


OBS_KEYS_ORDER = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
LIVE_KEY_MAP = {
    "object": "object-state",
    "robot0_eef_pos": "robot0_eef_pos",
    "robot0_eef_quat": "robot0_eef_quat",
    "robot0_gripper_qpos": "robot0_gripper_qpos",
}


def extract_live_obs(obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(obs_dict[LIVE_KEY_MAP[k]], dtype=np.float32).reshape(-1) for k in OBS_KEYS_ORDER],
        axis=-1,
    )


def load_robomimic_split(
    hdf5_path: str,
    n_train_demos: int = 150,
    n_val_demos: int = 50,
    obs_horizon: int = 1,
    seed: int = 0,
) -> Dict:
    """
    严格按轨迹切分 train/val（零同轨迹帧泄露），支持 obs_horizon=1 (原版无历史) 或 2 (标准 2 步堆叠历史)。
    """
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        demos = sorted(list(f["data"].keys()))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(demos))
        n_tr = min(n_train_demos, len(demos) - 10)
        n_va = min(n_val_demos, len(demos) - n_tr)
        tr_keys = [demos[i] for i in perm[:n_tr]]
        va_keys = [demos[i] for i in perm[n_tr : n_tr + n_va]]

        def read_subset(keys: List[str]):
            trajs_raw, trajs_obs, trajs_a = [], [], []
            for dk in keys:
                ep = f["data"][dk]
                raw = np.concatenate(
                    [ep["obs"][k][:].astype(np.float32) for k in OBS_KEYS_ORDER], axis=-1
                )
                act = ep["actions"][:].astype(np.float32)
                if obs_horizon == 1:
                    o_stack = raw
                else:
                    L = raw.shape[0]
                    frames = []
                    for h in range(obs_horizon - 1, -1, -1):
                        idxs = np.clip(np.arange(L) - h, 0, L - 1)
                        frames.append(raw[idxs])
                    o_stack = np.concatenate(frames, axis=-1)
                trajs_raw.append(raw)
                trajs_obs.append(o_stack)
                trajs_a.append(act)
            return trajs_raw, trajs_obs, trajs_a

        tr_raw, tr_obs, tr_a = read_subset(tr_keys)
        va_raw, va_obs, va_a = read_subset(va_keys)

    all_tr_raw = np.concatenate(tr_raw, axis=0)
    all_tr_obs = np.concatenate(tr_obs, axis=0)
    all_tr_a = np.concatenate(tr_a, axis=0)

    raw_mean = all_tr_raw.mean(axis=0).astype(np.float32)
    raw_std = np.clip(all_tr_raw.std(axis=0), 1e-3, None).astype(np.float32)
    obs_mean = all_tr_obs.mean(axis=0).astype(np.float32)
    obs_std = np.clip(all_tr_obs.std(axis=0), 1e-3, None).astype(np.float32)
    act_mean = all_tr_a.mean(axis=0).astype(np.float32)
    act_std = np.clip(all_tr_a.std(axis=0), 1e-2, None).astype(np.float32)

    return {
        "env_name": env_args["env_name"],
        "env_kwargs": env_args["env_kwargs"],
        "obs_horizon": obs_horizon,
        "raw_dim": int(all_tr_raw.shape[-1]),
        "obs_dim": int(all_tr_obs.shape[-1]),
        "act_dim": int(all_tr_a.shape[-1]),
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "act_mean": act_mean,
        "act_std": act_std,
        "train": {"trajs_raw": tr_raw, "trajs_obs": tr_obs, "trajs_a": tr_a},
        "val": {"trajs_raw": va_raw, "trajs_obs": va_obs, "trajs_a": va_a},
    }


def _robosuite_worker(conn, env_name: str, env_kwargs: Dict, robosuite_deps: str, worker_idx: int = 0):
    import sys, time

    if worker_idx > 0:
        time.sleep(0.08 * worker_idx)
    os.environ.setdefault("MUJOCO_GL", "egl")
    if robosuite_deps and robosuite_deps not in sys.path:
        sys.path.insert(0, robosuite_deps)
    import robosuite

    kw = dict(env_kwargs)
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(env_name, **kw)
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                break
            cmd = msg[0]
            if cmd == "reset":
                np.random.seed(int(msg[1]))
                obs = env.reset()
                conn.send(extract_live_obs(obs))
            elif cmd == "step":
                obs, rew, done, _ = env.step(msg[1])
                suc = bool(env._check_success())
                conn.send((extract_live_obs(obs), float(rew), bool(done), suc))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class SubprocRobosuiteVecEnv:
    """
    轻量多进程常驻 3D MuJoCo 向量化评测器（worker 不导入 PyTorch/CUDA，0 额外显存）。
    """

    def __init__(
        self,
        env_name: str,
        env_kwargs: Dict,
        n_workers: int = 16,
        robosuite_deps: str = "/home/zhaobo/qll_auto_research/robosuite_deps",
    ):
        self.n_workers = n_workers
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for w_i in range(n_workers):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_robosuite_worker, args=(child_c, env_name, env_kwargs, robosuite_deps, w_i))
            p.daemon = True
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def reset_all(self, seeds: List[int]) -> np.ndarray:
        for c, s in zip(self.conns, seeds):
            c.send(("reset", int(s)))
        return np.stack([c.recv() for c in self.conns], axis=0)

    def step_active(self, actions: np.ndarray, active_mask: np.ndarray):
        for i, c in enumerate(self.conns):
            if active_mask[i]:
                c.send(("step", actions[i]))
        obs_out = [None] * self.n_workers
        suc_out = np.zeros(self.n_workers, dtype=bool)
        for i, c in enumerate(self.conns):
            if active_mask[i]:
                o, _, _, suc = c.recv()
                obs_out[i] = o
                suc_out[i] = suc
        return obs_out, suc_out

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


@torch.no_grad()
def evaluate_policy_robomimic(
    vec_env: SubprocRobosuiteVecEnv,
    policy: torch.nn.Module,
    stats: Dict,
    kind: str,
    n_episodes: int = 48,
    max_steps: int = 400,
    exec_k: int = 4,
    seed_base: int = 10000,
    act_noise_std: float = 0.0,
    gust_prob: float = 0.0,
    gust_scale: float = 0.0,
    device: torch.device = torch.device("cuda"),
) -> float:
    """
    在真实 3D MuJoCo 7-DoF Franka Panda 上并行评估 n_episodes 条独立随机初始位姿闭环回合。
    """
    policy.eval()
    W = vec_env.n_workers
    H_obs = stats["obs_horizon"]
    obs_mean = torch.from_numpy(stats["obs_mean"]).to(device)
    obs_std = torch.from_numpy(stats["obs_std"]).to(device)
    act_mean = stats["act_mean"]
    act_std = stats["act_std"]
    act_dim = stats["act_dim"]

    rng = np.random.default_rng(seed_base + 777)
    g_torch = torch.Generator(device=device).manual_seed(seed_base + 888)
    n_batches = (n_episodes + W - 1) // W
    all_success: List[float] = []

    for b in range(n_batches):
        cur_n = min(W, n_episodes - b * W)
        seeds = [seed_base + b * W + i for i in range(W)]
        raw_obs = vec_env.reset_all(seeds)  # (W, raw_dim)

        hist = [raw_obs.copy() for _ in range(H_obs)]
        active = np.zeros(W, dtype=bool)
        active[:cur_n] = True
        succeeded = np.zeros(W, dtype=bool)
        chunk_buf: Optional[np.ndarray] = None

        for t in range(max_steps):
            if not active.any():
                break
            if kind == "mlp" or (t % exec_k == 0) or (chunk_buf is None):
                stacked = np.concatenate(hist, axis=-1) if H_obs > 1 else hist[-1]
                obs_t = (torch.from_numpy(stacked).to(device) - obs_mean) / obs_std
                if kind == "mlp":
                    act_norm = policy(obs_t).cpu().numpy()
                elif kind == "chunk":
                    chunk_buf = policy(obs_t).cpu().numpy()  # (W, H, 7)
                    act_norm = chunk_buf[:, 0, :]
                elif kind == "flow":
                    z = torch.randn(W, policy.out_dim, device=device, generator=g_torch)
                    pred_flat = policy.sample(obs_t, z=z).cpu().numpy()
                    chunk_buf = pred_flat.reshape(W, policy.chunk_h, act_dim)
                    act_norm = chunk_buf[:, 0, :]
                else:
                    raise ValueError(kind)
            else:
                act_norm = chunk_buf[:, t % exec_k, :]

            act_phys = act_norm * act_std + act_mean
            if act_noise_std > 0.0:
                noise = rng.normal(0.0, act_noise_std, size=act_phys.shape).astype(np.float32)
                noise[:, -1] = 0.0
                act_phys = act_phys + noise
            if gust_prob > 0.0 and gust_scale > 0.0:
                gm = rng.random(W) < gust_prob
                if gm.any():
                    gvec = rng.normal(0.0, gust_scale, size=(int(gm.sum()), 6)).astype(np.float32)
                    act_phys[gm, :6] += gvec
            act_phys = np.clip(act_phys, -1.0, 1.0)

            next_obs_list, suc_step = vec_env.step_active(act_phys, active)
            next_raw = hist[-1].copy()
            for i in range(cur_n):
                if active[i]:
                    if suc_step[i]:
                        succeeded[i] = True
                        active[i] = False
                    else:
                        next_raw[i] = next_obs_list[i]
            if H_obs > 1:
                hist = hist[1:] + [next_raw]
            else:
                hist[0] = next_raw

        all_success.extend(succeeded[:cur_n].astype(np.float32).tolist())

    return float(np.mean(all_success))
