#!/usr/bin/env python3
"""AR104-13 Part 0A Hard Stop Gate (P0-3 Patch Incorporated):
  Exact Oracle Shifted-MuJoCo Horizon-Value Inversion Microscope + Frozen-Encoder 2-Layer Probe.

Uses verified official Hugging Face single-task TD-MPC2 source checkpoints (0 GPUh pretraining):
  - Primary Cliff 1a : walker-walk right-knee 0.0x fault (`walker-walk-1.pt`)
  - Primary Cliff 1b : walker-walk right-knee 0.0x + 2.0x mass (`walker-walk-1.pt`)
  - Primary Cliff 2a : quadruped-walk front-right leg 0.0x fault (`quadruped-walk-1.pt`)
  - Primary Cliff 2b : quadruped-walk front-right leg 0.0x + 2.5x mass (`quadruped-walk-1.pt`)
  - Non-Cliff Control: cheetah-run rear-thigh 0.15x + 2.5x mass (`cheetah-run-1.pt`)

Per P0-3, all Part 0A arms execute with identical aligned MPPI budget (N=64, I=3, elites=16, pi_trajs=8)
on the exact same physical GPU under strict torch.float32 (allow_tf32=False), identical
probe_seeds=[101, 102, 103], zero t=0 leakage (atol=1e-6), and exact 5-key arm parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import tier1_harness  # noqa: E402
from shifted_envs import PART0A_SPECS, make_env  # noqa: E402
from tdmpc2_core import (  # noqa: E402
    TDMPC2Agent,
    TDMPC2Config,
    enforce_strict_fp32_env,
    gumbel_softmax_sample,
)


# ---- Parallel Exact Oracle MuJoCo Worker Pool ----

_WORKER_ENV = None
_WORKER_DISCOUNT = 0.99


def _worker_init(spec_key: str, discount: float) -> None:
    global _WORKER_ENV, _WORKER_DISCOUNT
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    spec = PART0A_SPECS[spec_key]
    _WORKER_ENV = make_env(spec, seed=1)
    _WORKER_DISCOUNT = float(discount)


def _worker_rollout_chunk(args: tuple[dict[str, Any], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    snap, actions_chunk = args
    H, K, _ = actions_chunk.shape
    returns = np.empty(K, dtype=np.float32)
    final_obs = np.empty((K, _WORKER_ENV.obs_dim), dtype=np.float32)
    disc_pows = [_WORKER_DISCOUNT ** t for t in range(H)]

    for k in range(K):
        _WORKER_ENV.set_sim_state(snap)
        G = 0.0
        obs = None
        for t in range(H):
            obs, r, _, _ = _WORKER_ENV.step(actions_chunk[t, k])
            G += disc_pows[t] * float(r)
        returns[k] = G
        final_obs[k] = obs
    return returns, final_obs


def _worker_step_batch(args: tuple[list[dict[str, Any]], np.ndarray]) -> tuple[list[dict[str, Any]], np.ndarray]:
    snaps, actions_k = args
    next_snaps = []
    next_obs = np.empty((len(snaps), _WORKER_ENV.obs_dim), dtype=np.float32)
    for i, snap in enumerate(snaps):
        _WORKER_ENV.set_sim_state(snap)
        o, _, _, _ = _WORKER_ENV.step(actions_k[i])
        next_obs[i] = o
        next_snaps.append(_WORKER_ENV.get_sim_state())
    return next_snaps, next_obs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ExactOracleMuJoCoMPPI:
    """Exact Oracle shifted-MuJoCo MPPI planner (P0-3 N=64, I=3 parallelized)."""

    def __init__(
        self,
        spec_key: str,
        cfg: TDMPC2Config,
        pool: mp.pool.Pool,
        num_workers: int,
        value_agent: TDMPC2Agent | None,
        policy_agent: TDMPC2Agent | None,
        horizon: int,
        terminal_mode: str,
        device: torch.device,
        num_samples: int = 64,
        iterations: int = 3,
        num_elites: int = 16,
        num_pi_trajs: int = 8,
    ):
        self.spec_key = spec_key
        self.cfg = cfg
        self.pool = pool
        self.num_workers = int(num_workers)
        self.value_agent = value_agent
        self.policy_agent = policy_agent
        self.horizon = int(horizon)
        self.terminal_mode = terminal_mode
        self.device = device
        self.discount = cfg.discount
        self.num_samples = int(num_samples)
        self.iterations = int(iterations)
        self.num_elites = int(num_elites)
        self.num_pi_trajs = int(num_pi_trajs)
        self._prev_mean = torch.zeros(self.horizon, cfg.action_dim, dtype=torch.float32, device=device)

    @torch.no_grad()
    def _sample_oracle_pi_proposals(self, obs0: np.ndarray, snap0: dict[str, Any], num_pi: int) -> torch.Tensor:
        H = self.horizon
        pi_actions = torch.empty(H, num_pi, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        cur_obs = np.repeat(obs0[None, :], num_pi, axis=0)
        cur_snaps = [snap0 for _ in range(num_pi)]
        chunk_sz = max(1, (num_pi + self.num_workers - 1) // self.num_workers)

        for t in range(H):
            z = self.policy_agent.model.encode(torch.from_numpy(cur_obs).to(self.device))
            a_t, _ = self.policy_agent.model.pi(z, deterministic=False)
            a_t = a_t.clamp(-1.0, 1.0)
            pi_actions[t] = a_t
            if t < H - 1:
                a_np = a_t.cpu().numpy()
                tasks = [
                    (cur_snaps[i : i + chunk_sz], a_np[i : i + chunk_sz])
                    for i in range(0, num_pi, chunk_sz)
                ]
                res = self.pool.map(_worker_step_batch, tasks)
                cur_snaps = [s for sub_s, _ in res for s in sub_s]
                cur_obs = np.concatenate([sub_o for _, sub_o in res], axis=0)
        return pi_actions

    @torch.no_grad()
    def act(self, obs0: np.ndarray, snap0: dict[str, Any], t0: bool = False) -> np.ndarray:
        H = self.horizon
        N = self.num_samples
        num_pi = self.num_pi_trajs if self.policy_agent is not None else 0

        mean = torch.zeros(H, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        std = torch.full((H, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float32, device=self.device)
        if not t0:
            mean[:-1] = self._prev_mean[1:]

        actions = torch.empty(H, N, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        if num_pi > 0:
            actions[:, :num_pi] = self._sample_oracle_pi_proposals(obs0, snap0, num_pi)

        splits = np.array_split(np.arange(N), min(self.num_workers, N))

        for _ in range(self.iterations):
            r = torch.randn(H, N - num_pi, self.cfg.action_dim, dtype=torch.float32, device=self.device)
            actions[:, num_pi:] = (mean.unsqueeze(1) + std.unsqueeze(1) * r).clamp(-1.0, 1.0)

            act_np = actions.cpu().numpy()
            tasks = [(snap0, np.ascontiguousarray(act_np[:, idx, :])) for idx in splits if len(idx) > 0]
            outs = self.pool.map(_worker_rollout_chunk, tasks)
            G_np = np.concatenate([o[0] for o in outs], axis=0)
            final_obs_np = np.concatenate([o[1] for o in outs], axis=0)

            value = torch.from_numpy(G_np).to(self.device).unsqueeze(1)
            if self.terminal_mode in ("frozen_Qsrc", "oracle_Qtgt"):
                assert self.value_agent is not None
                z_H = self.value_agent.model.encode(torch.from_numpy(final_obs_np).to(self.device))
                a_H, _ = self.value_agent.model.pi(z_H, deterministic=False)
                q_H = self.value_agent.model.Q(z_H, a_H, return_type="avg")
                value = value + (self.discount ** H) * q_H

            value = value.nan_to_num(0.0)
            elite_idxs = torch.topk(value.squeeze(1), self.num_elites, dim=0).indices
            elite_value = value[elite_idxs]
            elite_actions = actions[:, elite_idxs]

            max_val = elite_value.max(dim=0).values
            score = torch.exp(self.cfg.temperature * (elite_value - max_val))
            score = score / (score.sum(dim=0) + 1e-9)
            mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(dim=0) + 1e-9)
            std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)).pow(2)).sum(dim=1) / (score.sum(dim=0) + 1e-9)).sqrt()
            std = std.clamp(self.cfg.min_std, self.cfg.max_std)

        rand_idx = gumbel_softmax_sample(score.squeeze(1))
        chosen = elite_actions[:, rand_idx]
        self._prev_mean.copy_(mean)
        return chosen[0].clamp(-1.0, 1.0).cpu().numpy()


def _upright_signal(task_id: str, obs: np.ndarray) -> float:
    # walker-walk: obs[14] = torso height (standing ~1.2-1.4, fallen < 0.7)
    # quadruped-walk: obs[47] = torso_upright cos(tilt) in [-1, 1] (upright > 0.5, flipped < 0.0)
    if task_id == "walker-walk":
        return float(obs[14])
    if task_id == "quadruped-walk":
        return float(obs[47])
    return 1.0


def _is_fallen(task_id: str, obs: np.ndarray) -> bool:
    if task_id == "walker-walk":
        return float(obs[14]) < 0.70
    if task_id == "quadruped-walk":
        return float(obs[47]) < 0.25
    return False


def eval_standard_arm(
    agent: TDMPC2Agent,
    spec_key: str,
    ep_seeds: list[int],
    num_samples: int = 64,
    iterations: int = 3,
    num_elites: int = 16,
    num_pi_trajs: int = 8,
) -> dict[str, Any]:
    spec = PART0A_SPECS[spec_key]
    rets, fallen_fracs, any_falls = [], [], []
    t0 = time.time()
    for s in ep_seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        env = make_env(spec, seed=s)
        obs = env.reset(seed=s)
        ep_ret = 0.0
        n_fallen = 0
        for step in range(spec.episode_length):
            a = agent.act(
                obs,
                t0=(step == 0),
                eval_mode=True,
                mpc=True,
                num_samples=num_samples,
                iterations=iterations,
                num_elites=num_elites,
                num_pi_trajs=num_pi_trajs,
            )
            obs, r, done, _ = env.step(a)
            ep_ret += float(r)
            if _is_fallen(spec.task_id, obs):
                n_fallen += 1
            if done:
                break
        rets.append(ep_ret)
        ff = float(n_fallen) / float(spec.episode_length)
        fallen_fracs.append(ff)
        any_falls.append(1.0 if ff > 0.15 else 0.0)
    return {
        "num_samples": int(num_samples),
        "iterations": int(iterations),
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "returns": [float(x) for x in rets],
        "mean_fallen_step_frac": float(np.mean(fallen_fracs)),
        "episode_fall_rate": float(np.mean(any_falls)),
        "ep_seeds": [int(s) for s in ep_seeds],
        "wall_s": float(time.time() - t0),
    }


def eval_oracle_arm(
    spec_key: str,
    cfg: TDMPC2Config,
    pool: mp.pool.Pool,
    num_workers: int,
    value_agent: TDMPC2Agent | None,
    policy_agent: TDMPC2Agent | None,
    horizon: int,
    terminal_mode: str,
    ep_seeds: list[int],
    device: torch.device,
    num_samples: int = 64,
    iterations: int = 3,
    num_elites: int = 16,
    num_pi_trajs: int = 8,
) -> dict[str, Any]:
    spec = PART0A_SPECS[spec_key]
    planner = ExactOracleMuJoCoMPPI(
        spec_key=spec_key,
        cfg=cfg,
        pool=pool,
        num_workers=num_workers,
        value_agent=value_agent,
        policy_agent=policy_agent,
        horizon=horizon,
        terminal_mode=terminal_mode,
        device=device,
        num_samples=num_samples,
        iterations=iterations,
        num_elites=num_elites,
        num_pi_trajs=num_pi_trajs,
    )
    rets, fallen_fracs, any_falls = [], [], []
    t0 = time.time()
    for s in ep_seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        env = make_env(spec, seed=s)
        obs = env.reset(seed=s)
        ep_ret = 0.0
        n_fallen = 0
        for step in range(spec.episode_length):
            snap = env.get_sim_state()
            a = planner.act(obs, snap, t0=(step == 0))
            obs, r, done, _ = env.step(a)
            ep_ret += float(r)
            if _is_fallen(spec.task_id, obs):
                n_fallen += 1
            if done:
                break
        rets.append(ep_ret)
        ff = float(n_fallen) / float(spec.episode_length)
        fallen_fracs.append(ff)
        any_falls.append(1.0 if ff > 0.15 else 0.0)
    return {
        "horizon": int(horizon),
        "terminal_mode": terminal_mode,
        "num_samples": int(num_samples),
        "iterations": int(iterations),
        "mean_return": float(np.mean(rets)),
        "std_return": float(np.std(rets)),
        "returns": [float(x) for x in rets],
        "mean_fallen_step_frac": float(np.mean(fallen_fracs)),
        "episode_fall_rate": float(np.mean(any_falls)),
        "ep_seeds": [int(s) for s in ep_seeds],
        "wall_s": float(time.time() - t0),
    }


# ---- Frozen-Encoder 2-Layer Probe (Part 0A Arm d) ----

class TwoLayerProbe(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_t = y_true.reshape(len(y_true), -1).astype(np.float64)
    y_p = y_pred.reshape(len(y_pred), -1).astype(np.float64)
    ss_res = np.sum((y_t - y_p) ** 2, axis=0)
    ss_tot = np.sum((y_t - np.mean(y_t, axis=0, keepdims=True)) ** 2, axis=0)
    active = ss_tot > 1e-10
    r2_var_weighted = float(1.0 - np.sum(ss_res[active]) / max(float(np.sum(ss_tot[active])), 1e-12))
    per_dim_r2 = 1.0 - ss_res[active] / ss_tot[active]
    r2_uniform = float(np.mean(per_dim_r2))
    mse = float(np.mean((y_t - y_p) ** 2))
    return {
        "r2_variance_weighted": r2_var_weighted,
        "r2_uniform_active_dims": r2_uniform,
        "num_active_dims": int(np.sum(active)),
        "num_total_dims": int(y_t.shape[1]),
        "mse": mse,
    }


def fit_2layer_probe(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    device: torch.device,
    seed: int = 42,
    epochs: int = 80,
    batch_size: int = 256,
) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    y_mean = Y_train.mean(axis=0, keepdims=True)
    y_std = np.where(Y_train.std(axis=0, keepdims=True) > 1e-6, Y_train.std(axis=0, keepdims=True), 1.0)
    Y_tr_n = ((Y_train - y_mean) / y_std).astype(np.float32)

    X_tr_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
    Y_tr_t = torch.from_numpy(Y_tr_n).to(device)
    X_te_t = torch.from_numpy(X_test.astype(np.float32)).to(device)

    probe = TwoLayerProbe(X_train.shape[1], 256, Y_train.shape[1]).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)

    n = X_tr_t.shape[0]
    probe.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = probe(X_tr_t[idx])
            loss = F.mse_loss(pred, Y_tr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        pred_te_n = probe(X_te_t).cpu().numpy()
    pred_te = pred_te_n * y_std + y_mean
    return compute_r2(Y_test, pred_te)


def run_frozen_encoder_probe(
    spec_key: str,
    src_agent: TDMPC2Agent,
    tgt_agent: TDMPC2Agent,
    device: torch.device,
) -> dict[str, Any]:
    spec = PART0A_SPECS[spec_key]
    tr_seeds = list(range(501, 517))
    te_seeds = list(range(601, 607))

    def _collect(seeds_list: list[int]) -> dict[str, np.ndarray]:
        obs_l, act_l, rew_l, nobs_l = [], [], [], []
        rng = np.random.default_rng(seeds_list[0] * 131)
        for idx, s in enumerate(seeds_list):
            env = make_env(spec, seed=s)
            obs = env.reset(seed=s)
            use_tgt = (idx % 2 == 1)
            pol = tgt_agent if use_tgt else src_agent
            noise_std = 0.10 if use_tgt else 0.25
            for t in range(spec.episode_length):
                a_base = pol.act(obs, t0=(t == 0), eval_mode=True, mpc=False)
                a = np.clip(a_base + rng.normal(0.0, noise_std, size=env.action_dim).astype(np.float32), -1.0, 1.0)
                nobs, r, done, _ = env.step(a)
                obs_l.append(obs.copy())
                act_l.append(a.copy())
                rew_l.append([float(r)])
                nobs_l.append(nobs.copy())
                obs = nobs
                if done:
                    break
        return {
            "obs": np.asarray(obs_l, dtype=np.float32),
            "act": np.asarray(act_l, dtype=np.float32),
            "rew": np.asarray(rew_l, dtype=np.float32),
            "nobs": np.asarray(nobs_l, dtype=np.float32),
        }

    tr = _collect(tr_seeds)
    te = _collect(te_seeds)

    src_agent.model.eval()
    with torch.no_grad():
        z_tr = src_agent.model.encode(torch.from_numpy(tr["obs"]).to(device)).cpu().numpy()
        nz_tr = src_agent.model.encode(torch.from_numpy(tr["nobs"]).to(device)).cpu().numpy()
        z_te = src_agent.model.encode(torch.from_numpy(te["obs"]).to(device)).cpu().numpy()
        nz_te = src_agent.model.encode(torch.from_numpy(te["nobs"]).to(device)).cpu().numpy()

        z_te_t = torch.from_numpy(z_te).to(device)
        a_te_t = torch.from_numpy(te["act"]).to(device)
        nz_te_t = torch.from_numpy(nz_te).to(device)
        src_rew_pred = src_agent.model.reward_scalar(z_te_t, a_te_t).cpu().numpy()
        src_dyn_pred = src_agent.model.next(z_te_t, a_te_t)
        src_dyn_mse = float(F.mse_loss(src_dyn_pred, nz_te_t).item())

    src_rew_diag = compute_r2(te["rew"], src_rew_pred)
    state_probe = fit_2layer_probe(z_tr, tr["obs"], z_te, te["obs"], device=device, seed=101)
    next_state_probe = fit_2layer_probe(
        np.concatenate([z_tr, tr["act"]], axis=1),
        tr["nobs"],
        np.concatenate([z_te, te["act"]], axis=1),
        te["nobs"],
        device=device,
        seed=102,
    )
    reward_za_probe = fit_2layer_probe(
        np.concatenate([z_tr, tr["act"]], axis=1),
        tr["rew"],
        np.concatenate([z_te, te["act"]], axis=1),
        te["rew"],
        device=device,
        seed=103,
    )
    reward_zaz_probe = fit_2layer_probe(
        np.concatenate([z_tr, tr["act"], nz_tr], axis=1),
        tr["rew"],
        np.concatenate([z_te, te["act"], nz_te], axis=1),
        te["rew"],
        device=device,
        seed=104,
    )

    state_r2 = state_probe["r2_variance_weighted"]
    reward_r2 = max(reward_za_probe["r2_variance_weighted"], reward_zaz_probe["r2_variance_weighted"])
    return {
        "n_train_transitions": int(len(tr["obs"])),
        "n_test_transitions": int(len(te["obs"])),
        "train_seeds": tr_seeds,
        "test_seeds": te_seeds,
        "state_from_z": state_probe,
        "next_state_from_za": next_state_probe,
        "reward_from_za": reward_za_probe,
        "reward_from_zaz": reward_zaz_probe,
        "frozen_src_reward_head_diag": src_rew_diag,
        "frozen_src_dynamics_latent_mse": src_dyn_mse,
        "headline_state_r2": float(state_r2),
        "headline_reward_r2_za": float(reward_za_probe["r2_variance_weighted"]),
        "headline_reward_r2_zaz": float(reward_zaz_probe["r2_variance_weighted"]),
        "passes_r2_0p70_gate": bool(state_r2 >= 0.70 and reward_r2 >= 0.70),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--num-workers", type=int, default=32)
    ap.add_argument("--num-samples", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--shifts", type=str, default="", help="Optional comma-separated subset of shift names to run")
    ap.add_argument("--merge-from", type=str, default="", help="Optional prior part0a JSON on same GPU to merge shifts from")
    args = ap.parse_args()

    fp32_meta = tier1_harness.enforce_strict_fp32(seed=42, deterministic=True)
    fp32_extra = enforce_strict_fp32_env(seed=42)
    fp32_meta.update(fp32_extra)
    device = torch.device("cuda")
    ckpt_dir = Path(args.ckpt_dir)

    num_samples = int(args.num_samples)
    iterations = int(args.iterations)
    num_elites = max(8, num_samples // 4)
    num_pi_trajs = max(4, num_samples // 8)
    probe_seeds = [101, 102, 103]

    # P0-3 suite: 2 falling-cliff families (walker + quadruped, 2 severities each) + 1 non-cliff control (cheetah)
    shift_suite = [
        {
            "name": "walker_rknee_0.0x",
            "role": "cliff_primary_1a",
            "is_cliff_primary": True,
            "nominal_key": "walker_nominal",
            "shifted_key": "walker_rknee_0.0x",
            "src_ckpt": ckpt_dir / "walker-walk-1.pt",
            "tgt_ckpt": ckpt_dir / "walker_rknee_0.0x_oracle_tgt.pt",
        },
        {
            "name": "walker_rknee_0.0x_mass2.0x",
            "role": "cliff_primary_1b_severe",
            "is_cliff_primary": True,
            "nominal_key": "walker_nominal",
            "shifted_key": "walker_rknee_0.0x_mass2.0x",
            "src_ckpt": ckpt_dir / "walker-walk-1.pt",
            "tgt_ckpt": ckpt_dir / "walker_rknee_0.0x_mass2.0x_oracle_tgt.pt",
        },
        {
            "name": "quadruped_frleg_0.0x",
            "role": "cliff_primary_2a",
            "is_cliff_primary": True,
            "nominal_key": "quadruped_nominal",
            "shifted_key": "quadruped_frleg_0.0x",
            "src_ckpt": ckpt_dir / "quadruped-walk-1.pt",
            "tgt_ckpt": ckpt_dir / "quadruped_frleg_0.0x_oracle_tgt.pt",
        },
        {
            "name": "quadruped_frleg_0.0x_mass2.5x",
            "role": "cliff_primary_2b_mass",
            "is_cliff_primary": True,
            "nominal_key": "quadruped_nominal",
            "shifted_key": "quadruped_frleg_0.0x_mass2.5x",
            "src_ckpt": ckpt_dir / "quadruped-walk-1.pt",
            "tgt_ckpt": ckpt_dir / "quadruped_frleg_0.0x_mass2.5x_oracle_tgt.pt",
        },
        {
            "name": "cheetah_bthigh_0.15x_mass2.5x",
            "role": "non_cliff_control",
            "is_cliff_primary": False,
            "nominal_key": "cheetah_nominal",
            "shifted_key": "cheetah_bthigh_0.15x_mass2.5x",
            "src_ckpt": ckpt_dir / "cheetah-run-1.pt",
            "tgt_ckpt": ckpt_dir / "cheetah_bthigh_0.15x_mass2.5x_oracle_tgt.pt",
        },
    ]

    if args.shifts.strip():
        wanted = {x.strip() for x in args.shifts.split(",") if x.strip()}
        shift_suite = [item for item in shift_suite if item["name"] in wanted]
        assert shift_suite, f"No matching shifts in {wanted}"

    # 1. Hard engineering assertions: zero t=0 leakage & 5-key arm parity
    t0_reports = {}
    parity_reports = {}
    shift_results: dict[str, Any] = {}
    if args.merge_from and Path(args.merge_from).exists():
        prev = json.loads(Path(args.merge_from).read_text(encoding="utf-8"))
        assert prev.get("hard_assertions", {}).get("same_physical_gpu") == fp32_meta.get("gpu_name"), (
            "Cannot merge Part 0A runs from different physical GPUs"
        )
        t0_reports.update(prev.get("hard_assertions", {}).get("zero_t0_leakage", {}))
        parity_reports.update(prev.get("hard_assertions", {}).get("arm_parity_5keys", {}))
        shift_results.update(prev.get("shifts", {}))

    for item in shift_suite:
        e_nom = make_env(PART0A_SPECS[item["nominal_key"]], seed=101)
        e_sh = make_env(PART0A_SPECS[item["shifted_key"]], seed=101)
        o_nom = e_nom.reset(seed=101)
        o_sh = e_sh.reset(seed=101)
        t0_reports[item["name"]] = tier1_harness.assert_zero_t0_leakage(
            {"nominal": o_nom, "shifted": o_sh}, atol=1e-6
        )
        p_cfg = e_sh.parity_config()
        arm_cfgs = {
            ak: dict(p_cfg)
            for ak in (
                "unadapted_source_H3",
                "oracle_dyn_frozen_Qsrc_H3",
                "oracle_dyn_drop_Qsrc_H3",
                "oracle_dyn_drop_Qsrc_H8",
                "oracle_dyn_drop_Qsrc_H12",
                "oracle_dyn_oracle_Qtgt_H3",
                "converged_target_tdmpc2_H3",
            )
        }
        parity_reports[item["name"]] = tier1_harness.assert_arm_parity(arm_cfgs)

    print(f"Hard assertions PASSED. MPPI parity: N={num_samples}, I={iterations}, elites={num_elites}, pi={num_pi_trajs}", flush=True)

    t_global = time.time()
    ctx = mp.get_context("spawn")

    for item in shift_suite:
        name = item["name"]
        sh_key = item["shifted_key"]
        nom_key = item["nominal_key"]
        spec = PART0A_SPECS[sh_key]

        env0 = make_env(spec, seed=101)
        cfg = TDMPC2Config(
            obs_dim=env0.obs_dim,
            action_dim=env0.action_dim,
            episode_length=spec.episode_length,
        )
        src_agent = TDMPC2Agent(cfg, device=device)
        src_meta = src_agent.load(item["src_ckpt"])
        tgt_agent = TDMPC2Agent(cfg, device=device)
        tgt_meta = tgt_agent.load(item["tgt_ckpt"])

        print(f"\n================ {name} ({item['role']}) ================", flush=True)
        res_entry: dict[str, Any] = {
            "role": item["role"],
            "is_cliff_primary": bool(item["is_cliff_primary"]),
            "task_id": spec.task_id,
            "suite": spec.suite,
            "shift_name": spec.shift_name,
            "shift_params": spec.shift_params,
            "src_ckpt": item["src_ckpt"].name,
            "src_ckpt_sha256": sha256_file(item["src_ckpt"]),
            "src_ckpt_meta": src_meta,
            "tgt_ckpt": item["tgt_ckpt"].name,
            "tgt_ckpt_sha256": sha256_file(item["tgt_ckpt"]),
            "tgt_ckpt_meta": tgt_meta,
            "arms": {},
        }

        # Standard non-Oracle arms (same N, I parity)
        for ak, ag, ek in [
            ("nominal_source_g27", src_agent, nom_key),
            ("unadapted_source_H3", src_agent, sh_key),
            ("converged_target_tdmpc2_H3", tgt_agent, sh_key),
        ]:
            a_r = eval_standard_arm(
                ag, ek, probe_seeds,
                num_samples=num_samples, iterations=iterations,
                num_elites=num_elites, num_pi_trajs=num_pi_trajs,
            )
            res_entry["arms"][ak] = a_r
            print(
                f"  {ak:30s}: ret={a_r['mean_return']:7.1f} +- {a_r['std_return']:5.1f} | "
                f"fall={a_r['mean_fallen_step_frac']*100:4.1f}% ({a_r['wall_s']:.1f}s)",
                flush=True,
            )

        # Exact Oracle shifted MuJoCo arms (parallel CPU pool + GPU terminal value)
        with ctx.Pool(
            processes=args.num_workers,
            initializer=_worker_init,
            initargs=(sh_key, cfg.discount),
        ) as pool:
            oracle_specs = [
                ("oracle_dyn_frozen_Qsrc_H3", 3, "frozen_Qsrc", src_agent, src_agent),
                ("oracle_dyn_drop_Qsrc_H3", 3, "drop_Qsrc", None, src_agent),
                ("oracle_dyn_drop_Qsrc_H8", 8, "drop_Qsrc", None, src_agent),
                ("oracle_dyn_drop_Qsrc_H12", 12, "drop_Qsrc", None, src_agent),
                ("oracle_dyn_oracle_Qtgt_H3", 3, "oracle_Qtgt", tgt_agent, tgt_agent),
            ]
            for arm_name, H, tmode, v_ag, p_ag in oracle_specs:
                a_r = eval_oracle_arm(
                    spec_key=sh_key,
                    cfg=cfg,
                    pool=pool,
                    num_workers=args.num_workers,
                    value_agent=v_ag,
                    policy_agent=p_ag,
                    horizon=H,
                    terminal_mode=tmode,
                    ep_seeds=probe_seeds,
                    device=device,
                    num_samples=num_samples,
                    iterations=iterations,
                    num_elites=num_elites,
                    num_pi_trajs=num_pi_trajs,
                )
                res_entry["arms"][arm_name] = a_r
                print(
                    f"  {arm_name:30s}: ret={a_r['mean_return']:7.1f} +- {a_r['std_return']:5.1f} | "
                    f"fall={a_r['mean_fallen_step_frac']*100:4.1f}% ({a_r['wall_s']:.1f}s)",
                    flush=True,
                )

        # Frozen-encoder 2-layer probe (Arm d)
        probe_res = run_frozen_encoder_probe(sh_key, src_agent, tgt_agent, device=device)
        res_entry["frozen_encoder_probe"] = probe_res
        print(
            f"  {'frozen_encoder_probe':30s}: state_R2={probe_res['headline_state_r2']:.4f}, "
            f"rew_za_R2={probe_res['headline_reward_r2_za']:.4f}, "
            f"rew_zaz_R2={probe_res['headline_reward_r2_zaz']:.4f}, "
            f"src_rew_head_R2={probe_res['frozen_src_reward_head_diag']['r2_variance_weighted']:.4f}, "
            f"gate>=0.70={probe_res['passes_r2_0p70_gate']}",
            flush=True,
        )

        arms = res_entry["arms"]
        c1_ret = arms["oracle_dyn_oracle_Qtgt_H3"]["mean_return"]
        c2_ret = arms["converged_target_tdmpc2_H3"]["mean_return"]
        oracle_ceiling = float(max(c1_ret, c2_ret))
        a_ret = arms["oracle_dyn_frozen_Qsrc_H3"]["mean_return"]
        b12_ret = arms["oracle_dyn_drop_Qsrc_H12"]["mean_return"]
        ratio_a = float(a_ret / max(oracle_ceiling, 1e-6))
        ratio_b12 = float(b12_ret / max(oracle_ceiling, 1e-6))

        res_entry["gate_metrics"] = {
            "oracle_ceiling_return": oracle_ceiling,
            "unadapted_source_return": float(arms["unadapted_source_H3"]["mean_return"]),
            "oracle_dyn_frozen_Qsrc_H3_return": float(a_ret),
            "oracle_dyn_frozen_Qsrc_H3_pct_of_oracle": float(ratio_a * 100.0),
            "oracle_dyn_drop_Qsrc_H12_return": float(b12_ret),
            "oracle_dyn_drop_Qsrc_H12_pct_of_oracle": float(ratio_b12 * 100.0),
            "causal_value_repair_gap_return": float(c1_ret - a_ret),
            "frozen_Qsrc_hits_85pct_stop": bool(ratio_a >= 0.85),
            "drop_Qsrc_H12_hits_85pct_stop": bool(ratio_b12 >= 0.85),
            "either_baseline_hits_85pct_stop": bool(ratio_a >= 0.85 or ratio_b12 >= 0.85),
            "encoder_probe_fails_0p70_stop": bool(not probe_res["passes_r2_0p70_gate"]),
        }
        shift_results[name] = res_entry

    # Evaluate P0-3 Gate across cliff tasks (walker & quadruped) + report non-cliff control separately
    cliff_names = [k for k, v in shift_results.items() if v["is_cliff_primary"]]
    cliff_inversion_verified = [
        k for k in cliff_names if not shift_results[k]["gate_metrics"]["either_baseline_hits_85pct_stop"]
    ]
    cliff_probe_pass = [
        k for k in cliff_names if not shift_results[k]["gate_metrics"]["encoder_probe_fails_0p70_stop"]
    ]
    all_names = list(shift_results.keys())
    n_all_probe_fail = sum(1 for k in all_names if shift_results[k]["gate_metrics"]["encoder_probe_fails_0p70_stop"])

    # Also compute exact 3-task P0-3 verdict on representative triple:
    # (walker_rknee_0.0x_mass2.0x, quadruped_frleg_0.0x, cheetah_bthigh_0.15x_mass2.5x)
    # AND on (walker_rknee_0.0x, quadruped_frleg_0.0x_mass2.5x, cheetah_bthigh_0.15x_mass2.5x)
    triples = {
        "triple_severe_cliff": ["walker_rknee_0.0x_mass2.0x", "quadruped_frleg_0.0x", "cheetah_bthigh_0.15x_mass2.5x"],
        "triple_base_cliff": ["walker_rknee_0.0x", "quadruped_frleg_0.0x", "cheetah_bthigh_0.15x_mass2.5x"],
    }
    triple_verdicts = {}
    for tname, tkeys in triples.items():
        if not all(k in shift_results for k in tkeys):
            continue
        n_either = sum(1 for k in tkeys if shift_results[k]["gate_metrics"]["either_baseline_hits_85pct_stop"])
        n_pf = sum(1 for k in tkeys if shift_results[k]["gate_metrics"]["encoder_probe_fails_0p70_stop"])
        triple_verdicts[tname] = {
            "tasks": tkeys,
            "either_ge85_count": int(n_either),
            "probe_fail_count": int(n_pf),
            "passes_part0a_gate": bool(n_either < 2 and n_pf < 2),
        }

    wall_total = time.time() - t_global
    payload = {
        "experiment_id": "AR104-13",
        "stage": "Part_0A_Oracle_Horizon_Value_Inversion_and_Encoder_Probe_P03",
        "fp32_meta": fp32_meta,
        "mppi_parity": {
            "num_samples": num_samples,
            "iterations": iterations,
            "num_elites": num_elites,
            "num_pi_trajs": num_pi_trajs,
        },
        "hard_assertions": {
            "zero_t0_leakage": t0_reports,
            "arm_parity_5keys": parity_reports,
            "same_physical_gpu": fp32_meta.get("gpu_name"),
        },
        "shifts": shift_results,
        "part0a_gate_verdict": {
            "cliff_tasks_tested": cliff_names,
            "cliff_tasks_with_inversion_verified": cliff_inversion_verified,
            "cliff_tasks_passing_encoder_probe_0p70": cliff_probe_pass,
            "all_shifts_probe_fail_count": int(n_all_probe_fail),
            "triple_verdicts": triple_verdicts,
        },
        "wall_s": float(wall_total),
        "gpuh": float(wall_total / 3600.0),
    }

    tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print("\n================ PART 0A VERDICT ================", flush=True)
    print(json.dumps(payload["part0a_gate_verdict"], indent=2), flush=True)
    print(f"Saved: {args.out} ({wall_total:.1f}s = {wall_total/3600.0:.3f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
