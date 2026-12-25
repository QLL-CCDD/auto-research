#!/usr/bin/env python3
"""
Clean Python 3.12+ / dm_control 1.0+ ExORL dataset loader and zero-shot evaluator
for AR101-08: Simplex-FB.

Strictly excludes point_mass_maze navigation. Supports:
  - jaco: reach_top_left, reach_top_right, reach_bottom_left, reach_bottom_right (obs=42, act=9, H=250)
  - quadruped: stand, walk, run, jump (obs=78, act=12, H=1000)
  - walker: stand, walk, run, flip (obs=24, act=6, H=1000)
  - cheetah: walk, walk_backward, run, run_backward (obs=17, act=6, H=1000)

Uses official ExORL .zip episode buffers (dl.fbaipublicfiles.com/exorl/<domain>/<algo>.zip)
and official dm_control / custom_dmc_tasks physics reward relabeling.
"""
from __future__ import annotations

import io
import os
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "disabled")

DOMAIN_TASKS: Dict[str, List[str]] = {
    "jaco": [
        "jaco_reach_top_left",
        "jaco_reach_top_right",
        "jaco_reach_bottom_left",
        "jaco_reach_bottom_right",
    ],
    "quadruped": [
        "quadruped_stand",
        "quadruped_walk",
        "quadruped_run",
        "quadruped_jump",
    ],
    "walker": [
        "walker_stand",
        "walker_walk",
        "walker_run",
        "walker_flip",
    ],
    "cheetah": [
        "cheetah_walk",
        "cheetah_walk_backward",
        "cheetah_run",
        "cheetah_run_backward",
    ],
}

FORBIDDEN_DOMAINS = {"point_mass_maze"}


def _ensure_custom_dmc_importable(refs_dir: str = "/root/qll/ar-exp/AR101-08/refs/controllable_agent") -> None:
    if refs_dir not in sys.path and Path(refs_dir).is_dir():
        sys.path.insert(0, refs_dir)


def _flatten_obs(obs_dict) -> np.ndarray:
    if isinstance(obs_dict, np.ndarray):
        return obs_dict.astype(np.float32)
    if "observations" in obs_dict:
        return np.asarray(obs_dict["observations"], dtype=np.float32).ravel()
    parts = [np.atleast_1d(np.asarray(v, dtype=np.float32)).ravel() for v in obs_dict.values()]
    return np.concatenate(parts, axis=0)


class ExORLEnv:
    """Thin, Python-3.12-safe wrapper over official dm_control / custom_dmc_tasks."""

    def __init__(self, task_name: str, seed: int = 101, action_repeat: int = 1) -> None:
        _ensure_custom_dmc_importable()
        from dm_control import suite
        from url_benchmark import custom_dmc_tasks as cdmc

        domain, task = task_name.split("_", 1)
        if domain in FORBIDDEN_DOMAINS:
            raise ValueError(f"Domain {domain!r} is strictly excluded by AR101-08 contract.")

        self.task_name = task_name
        self.domain = domain
        self.task = task
        self.action_repeat = int(action_repeat)

        if domain == "jaco":
            self._env = cdmc.make_jaco(task, "states", seed)
        elif (domain, task) in suite.ALL_TASKS:
            self._env = suite.load(
                domain, task,
                task_kwargs={"random": seed},
                environment_kwargs={"flat_observation": True},
            )
        else:
            self._env = cdmc.make(
                domain, task,
                task_kwargs={"random": seed},
                environment_kwargs={"flat_observation": True},
            )

        spec = self._env.action_spec()
        self.action_dim = int(spec.shape[0])
        self._act_min = np.asarray(spec.minimum, dtype=np.float32)
        self._act_max = np.asarray(spec.maximum, dtype=np.float32)
        ts = self._env.reset()
        self.obs_dim = int(_flatten_obs(ts.observation).shape[0])

    def reset(self) -> np.ndarray:
        ts = self._env.reset()
        return _flatten_obs(ts.observation)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        # Rescale from [-1, 1] to native env action bounds (matches dm_control action_scale.Wrapper)
        a_scaled = self._act_min + 0.5 * (a + 1.0) * (self._act_max - self._act_min)
        total_r = 0.0
        done = False
        ts = None
        for _ in range(self.action_repeat):
            ts = self._env.step(a_scaled)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        return _flatten_obs(ts.observation), total_r, done

    def reward_from_physics(self, physics_vec: np.ndarray) -> float:
        with self._env.physics.reset_context():
            self._env.physics.set_state(physics_vec)
        return float(self._env.task.get_reward(self._env.physics))


class ExORLReplayBuffer:
    """Compact contiguous float32 offline transition buffer for ExORL (zero-copy GPU batching)."""

    def __init__(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        discount: np.ndarray,
        next_physics: np.ndarray,
        domain: str,
        algo: str,
        num_episodes: int,
    ) -> None:
        self.obs = np.ascontiguousarray(obs, dtype=np.float32)
        self.action = np.ascontiguousarray(action, dtype=np.float32)
        self.next_obs = np.ascontiguousarray(next_obs, dtype=np.float32)
        self.discount = np.ascontiguousarray(discount, dtype=np.float32)
        self.next_physics = np.ascontiguousarray(next_physics, dtype=np.float64)
        self.domain = domain
        self.algo = algo
        self.num_episodes = int(num_episodes)
        self.size = int(self.obs.shape[0])
        self.obs_dim = int(self.obs.shape[1])
        self.act_dim = int(self.action.shape[1])

    @classmethod
    def load_or_build_cache(
        cls,
        domain: str,
        algo: str = "rnd",
        max_transitions: int = 1_000_000,
        exorl_dir: str = "/root/autodl-tmp/qll/exorl",
    ) -> "ExORLReplayBuffer":
        if domain in FORBIDDEN_DOMAINS:
            raise ValueError(f"Domain {domain!r} is strictly excluded.")
        root = Path(exorl_dir)
        cache_path = root / f"{domain}_{algo}_{max_transitions}.npz"
        if cache_path.exists():
            d = np.load(cache_path)
            return cls(
                obs=d["obs"], action=d["action"], next_obs=d["next_obs"],
                discount=d["discount"], next_physics=d["next_physics"],
                domain=domain, algo=algo, num_episodes=int(d["num_episodes"]),
            )

        zip_path = root / f"{domain}_{algo}.zip"
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing ExORL archive: {zip_path}")

        obs_list, act_list, nobs_list, disc_list, phys_list = [], [], [], [], []
        total = 0
        n_eps = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            npz_names = sorted(n for n in zf.namelist() if n.endswith(".npz"))
            for name in npz_names:
                ep = np.load(io.BytesIO(zf.read(name)))
                o = ep["observation"]
                a = ep["action"]
                disc = ep["discount"]
                phy = ep["physics"]
                T = o.shape[0] - 1
                if T <= 0:
                    continue
                obs_list.append(o[:-1].astype(np.float32))
                act_list.append(a[1:].astype(np.float32))
                nobs_list.append(o[1:].astype(np.float32))
                disc_list.append(disc[1:].reshape(-1).astype(np.float32))
                phys_list.append(phy[1:].astype(np.float64))
                total += T
                n_eps += 1
                if total >= max_transitions:
                    break

        obs = np.concatenate(obs_list, axis=0)[:max_transitions]
        action = np.concatenate(act_list, axis=0)[:max_transitions]
        next_obs = np.concatenate(nobs_list, axis=0)[:max_transitions]
        discount = np.concatenate(disc_list, axis=0)[:max_transitions]
        next_physics = np.concatenate(phys_list, axis=0)[:max_transitions]

        tmp_path = cache_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_path,
            obs=obs, action=action, next_obs=next_obs,
            discount=discount, next_physics=next_physics,
            num_episodes=np.array(n_eps, dtype=np.int64),
        )
        os.replace(tmp_path, cache_path)
        return cls(obs, action, next_obs, discount, next_physics, domain, algo, n_eps)

    def label_inference_batch(
        self, task_name: str, num_states: int = 10_000, seed: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample M=10,000 unlabeled next states and compute exact task rewards via dm_control physics."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.size, size=min(num_states, self.size), replace=False)
        env = ExORLEnv(task_name, seed=seed)
        obs_M = self.next_obs[idx]
        phys_M = self.next_physics[idx]
        rewards_M = np.empty((obs_M.shape[0],), dtype=np.float32)
        for i in range(obs_M.shape[0]):
            rewards_M[i] = env.reward_from_physics(phys_M[i])
        return obs_M, rewards_M

    def to_gpu_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        """Pin full transition arrays on RTX 5090 32GB VRAM for maximum steps/s throughput."""
        return {
            "obs": torch.from_numpy(self.obs).to(device=device, dtype=torch.float32),
            "action": torch.from_numpy(self.action).to(device=device, dtype=torch.float32),
            "next_obs": torch.from_numpy(self.next_obs).to(device=device, dtype=torch.float32),
            "discount": torch.from_numpy(self.discount).to(device=device, dtype=torch.float32),
        }
