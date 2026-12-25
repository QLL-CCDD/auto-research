#!/usr/bin/env python3
"""AR105-01 Stage-0b: Public Offline RL Critic Selection, Unbiased Simulator Oracle
Audit (including fair ADAC-Mean & ADAC-Quantile), and Shared-Backbone Policy Extraction.

Implements ALL Strategy Review P0 patches:
  1. Scale-invariant per-state standardized Q_tilde + fixed KL-budget grid
     K = {0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0} + decoupled common M=4
     heterogeneous trajectory-split audit ruler (2 IQL + 2 CQL folds, 1x cost).
  2. All 12 Selection Axis arms on the same pool & physical GPU:
     Bulk_TD_MSE, SBV, PBV, BVFT_PE, FQE_OPS (DOPE 1x), Bulk_Spearman_rho,
     Same_Data_Ensemble_LCB, Trajectory_Split_Ensemble_LCB,
     Topk_Fold_Rank_Agreement, Q_Magnitude_Cap, Random, CFTA (+ CFTA_std).
  3. All 7 Extraction Axis arms sharing the EXACT same 4-fold IQL critic backbone (G8):
     Fixed_beta_AWR, Fixed_KL_MPO_AWR, Global_CrossFold_delta_star,
     Trajectory_Split_MinQ_AWR (zero-lambda), Uniform_Ensemble_LCB_AWR,
     TD3_Noise_Smoothing_AWR, CFTA_AWR (per-state KL-LCB peak + normalized clipped weights <=100).
  4. Lightweight MLP MDN (K=5 Gaussian mixture) proposal distribution (zero flow/diffusion).
  5. Unbiased Simulator Oracle Audit:
     (a) True closed-loop Goodhart curves J(pi_{Q, delta}) across delta in K;
     (b) Exact 1-step MuJoCo physics transitions T_true(s,a) from 200 real states (qpos/qvel)
         for both ADAC-Mean and ADAC-Quantile/Min.
  6. Pure control & tabletop manipulation ONLY (zero navigation/maze!):
     - Minari/D4RL: hopper-medium-replay, walker2d-medium-replay, hopper-medium-expert (guard)
     - OGBench single-task sparse reward: cube-single-play-singletask-task1-v0 (and task2-v0)

Strict torch.float32 (allow_tf32=False), same physical GPU for all arms, probe_seeds=[0,1] only,
trajectory-clustered splits & bootstrap CIs (G29), zero flow/diffusion heads.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE, _HERE.parent / "common", _HERE.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break

import tier1_harness as th  # noqa: E402

# ---------------------------------------------------------------------------
# Locked CFTA v2 Design Constants (G30, identical to Stage-0a)
# ---------------------------------------------------------------------------
M_FOLDS = 4
KL_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
N_ACTIONS_PROPOSAL = 64  # 32 MDN + 32 local Gaussian sigma=0.1
NOISE_SIGMA_LOCAL = 0.1
STD_EPS = 1e-6
LCB_Z = 1.0
AWR_WEIGHT_CLIP = 100.0
MDN_COMPONENTS = 5
GAMMA_DEFAULT = 0.99
PROBE_SEEDS_ALLOWED = {0, 1}

# Standard D4RL normalization anchors for MuJoCo locomotion
D4RL_SCORE_REF = {
    "hopper": (-20.272305, 3234.3),
    "walker2d": (1.629008, 4592.3),
    "halfcheetah": (-280.178953, 12135.0),
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Scale-Invariant KL-Tilting & CFTA Core (exact match with Stage-0a)
# ---------------------------------------------------------------------------
def standardize_q_per_state(q: torch.Tensor, eps: float = STD_EPS) -> torch.Tensor:
    mean = q.mean(dim=-1, keepdim=True)
    std = q.std(dim=-1, unbiased=False, keepdim=True)
    return (q - mean) / (std + eps)


@torch.no_grad()
def solve_kl_tilted_weights(
    q_scores: torch.Tensor,
    kl_targets: list[float] = KL_GRID,
    n_iters: int = 28,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized bisection solving KL(w(·|s; delta) || Unif) = delta on standardized Q."""
    assert q_scores.dtype == torch.float32
    q_tilde = standardize_q_per_state(q_scores)  # [..., N_a]
    lead_shape = q_tilde.shape[:-1]
    n_a = q_tilde.shape[-1]
    device = q_tilde.device
    log_p0 = -math.log(float(n_a))
    max_feasible = math.log(float(n_a)) - 1e-3

    w_out = []
    eta_out = []
    for delta in kl_targets:
        target = min(float(delta), max_feasible)
        lo = torch.zeros(lead_shape, dtype=torch.float32, device=device)
        hi = torch.full(lead_shape, 40.0, dtype=torch.float32, device=device)
        for _ in range(n_iters):
            mid = 0.5 * (lo + hi)
            log_w = F.log_softmax(mid.unsqueeze(-1) * q_tilde, dim=-1)
            w = torch.exp(log_w)
            kl = torch.sum(w * (log_w - log_p0), dim=-1)
            hi = torch.where(kl > target, mid, hi)
            lo = torch.where(kl <= target, mid, lo)
        eta = 0.5 * (lo + hi)
        w = torch.softmax(eta.unsqueeze(-1) * q_tilde, dim=-1)
        w_out.append(w)
        eta_out.append(eta)
    return torch.stack(w_out, dim=0), torch.stack(eta_out, dim=0)


@torch.no_grad()
def compute_cfta_decoupled_audit(
    q_cand: torch.Tensor,
    q_audit_folds: torch.Tensor,
    kl_grid: list[float] = KL_GRID,
) -> dict[str, torch.Tensor]:
    """Evaluate single external candidate [N_s, N_a] on common M-fold audit ruler [M, N_s, N_a].
    Each audit fold is globally z-scored once (dataset-level, identical across all candidates!)
    so heterogeneous folds (IQL + CQL) contribute 50/50 without one family's Q-scale dominating.
    """
    assert q_cand.dtype == torch.float32 and q_audit_folds.dtype == torch.float32
    m_folds, n_s, n_a = q_audit_folds.shape
    # Global per-fold normalization (shared across all candidates -> zero cross-candidate scale bias!)
    f_mean = q_audit_folds.mean(dim=(1, 2), keepdim=True)
    f_std = q_audit_folds.std(dim=(1, 2), unbiased=False, keepdim=True) + STD_EPS
    q_audit_bal = (q_audit_folds - f_mean) / f_std

    q_audit_std = standardize_q_per_state(q_audit_folds)
    base_raw = q_audit_bal.mean(dim=-1)  # [M, N_s]
    base_std = q_audit_std.mean(dim=-1)  # [M, N_s]

    q_cand_std = standardize_q_per_state(q_cand)
    w_cand, etas = solve_kl_tilted_weights(q_cand, kl_grid)  # [N_kl, N_s, N_a]
    base_cand_std = q_cand_std.mean(dim=-1)  # [N_s]
    delta_in_std = torch.einsum("ksa,sa->ks", w_cand, q_cand_std) - base_cand_std.unsqueeze(0)

    per_fold_raw = torch.einsum("ksa,msa->kms", w_cand, q_audit_bal) - base_raw.unsqueeze(0)
    per_fold_std = torch.einsum("ksa,msa->kms", w_cand, q_audit_std) - base_std.unsqueeze(0)

    delta_out_raw = per_fold_raw.mean(dim=1)  # [N_kl, N_s]
    delta_out_std = per_fold_std.mean(dim=1)  # [N_kl, N_s]
    fold_std_raw = per_fold_raw.std(dim=1, unbiased=True)
    fold_std_std = per_fold_std.std(dim=1, unbiased=True)
    retention = delta_out_std / torch.clamp(delta_in_std, min=1e-4)
    tilt_gap_std = delta_in_std - delta_out_std
    return {
        "w_cand": w_cand,
        "etas": etas,
        "delta_in_std": delta_in_std,
        "delta_out_raw": delta_out_raw,
        "delta_out_std": delta_out_std,
        "fold_std_raw": fold_std_raw,
        "fold_std_std": fold_std_std,
        "retention_ratio": retention,
        "tilt_gap_std": tilt_gap_std,
    }


@torch.no_grad()
def compute_cfta_crossfold_self(
    q_folds: torch.Tensor,
    kl_grid: list[float] = KL_GRID,
) -> dict[str, torch.Tensor]:
    """Cross-fold self-audit on 4-fold backbone [M, N_s, N_a] for CFTA-AWR delta*(s)."""
    m_folds, n_s, n_a = q_folds.shape
    device = q_folds.device
    q_std = standardize_q_per_state(q_folds)
    base_raw = q_folds.mean(dim=-1)  # [M, N_s]
    base_std = q_std.mean(dim=-1)

    w_folds, _ = solve_kl_tilted_weights(q_folds, kl_grid)  # [N_kl, M, N_s, N_a]
    cross_raw = torch.einsum("kmsa,bsa->kmbs", w_folds, q_folds) - base_raw.unsqueeze(0).unsqueeze(1)
    cross_std = torch.einsum("kmsa,bsa->kmbs", w_folds, q_std) - base_std.unsqueeze(0).unsqueeze(1)
    mask_off = ~torch.eye(m_folds, dtype=torch.bool, device=device)
    n_off = float(m_folds - 1)
    off_raw_by_a = (cross_raw * mask_off[None, :, :, None]).sum(dim=2) / n_off  # [N_kl, M, N_s]
    off_std_by_a = (cross_std * mask_off[None, :, :, None]).sum(dim=2) / n_off

    delta_out_raw = off_raw_by_a.mean(dim=1)  # [N_kl, N_s]
    delta_out_std = off_std_by_a.mean(dim=1)
    fold_std_raw = off_raw_by_a.std(dim=1, unbiased=True)
    fold_std_std = off_std_by_a.std(dim=1, unbiased=True)
    return {
        "delta_out_raw": delta_out_raw,
        "delta_out_std": delta_out_std,
        "fold_std_raw": fold_std_raw,
        "fold_std_std": fold_std_std,
    }


# ---------------------------------------------------------------------------
# Dataset Loaders (Minari/D4RL & OGBench single-task sparse reward, ZERO maze!)
# ---------------------------------------------------------------------------
D4RL_V2_URLS = {
    "hopper-medium-replay": ("http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium_replay-v2.hdf5", "Hopper-v4"),
    "walker2d-medium-replay": ("http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/walker2d_medium_replay-v2.hdf5", "Walker2d-v4"),
    "hopper-medium-expert": ("http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium_expert-v2.hdf5", "Hopper-v4"),
    "walker2d-medium-expert": ("http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/walker2d_medium_expert-v2.hdf5", "Walker2d-v4"),
}


def _load_d4rl_v2_hdf5(task_name: str) -> dict[str, Any] | None:
    """Download official D4RL v2 HDF5 dataset and pair with Gymnasium MuJoCo v4 env."""
    if task_name not in D4RL_V2_URLS:
        return None
    import urllib.request
    import h5py

    url, gym_id = D4RL_V2_URLS[task_name]
    cache_dir = Path("/tmp/d4rl_v2_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    h5_path = cache_dir / Path(url).name
    if not h5_path.exists() or h5_path.stat().st_size < 1024:
        print(f"[Dataset] Downloading official D4RL v2 HDF5: {url}", flush=True)
        try:
            urllib.request.urlretrieve(url, h5_path)
        except Exception as exc:
            print(f"[Dataset] D4RL v2 download failed ({exc}); falling back to Minari.", flush=True)
            return None

    with h5py.File(h5_path, "r") as f:
        obs = np.asarray(f["observations"][:], dtype=np.float32)
        acts = np.asarray(f["actions"][:], dtype=np.float32)
        rews = np.asarray(f["rewards"][:], dtype=np.float32)
        terms = np.asarray(f["terminals"][:], dtype=np.float32)
        timeouts = np.asarray(f["timeouts"][:], dtype=np.float32) if "timeouts" in f else np.zeros_like(terms)
        has_nobs = "next_observations" in f
        nobs_raw = np.asarray(f["next_observations"][:], dtype=np.float32) if has_nobs else None

    env = gym.make(gym_id)
    assert env.observation_space.shape[0] == obs.shape[1], f"obs_dim mismatch: {env.observation_space.shape} vs {obs.shape}"
    assert env.action_space.shape[0] == acts.shape[1], f"act_dim mismatch: {env.action_space.shape} vs {acts.shape}"

    n_total = len(obs)
    if has_nobs:
        next_obs = nobs_raw
        ep_ends = (terms > 0.5) | (timeouts > 0.5)
        ep_ends[-1] = True
        traj_ids = np.zeros(n_total, dtype=np.int64)
        ep_returns = []
        cur_tid, cur_ret = 0, 0.0
        for i in range(n_total):
            traj_ids[i] = cur_tid
            cur_ret += float(rews[i])
            if ep_ends[i]:
                ep_returns.append(cur_ret)
                cur_tid += 1
                cur_ret = 0.0
        dones = terms.copy()
    else:
        # Build transitions (s_t, a_t, r_t, s_{t+1}) dropping terminal/timeout boundary steps
        ep_ends = (terms > 0.5) | (timeouts > 0.5)
        keep_s, keep_a, keep_r, keep_sp, keep_d, keep_tid = [], [], [], [], [], []
        ep_returns = []
        cur_tid, cur_ret = 0, 0.0
        for i in range(n_total - 1):
            cur_ret += float(rews[i])
            if ep_ends[i]:
                # Keep terminal transition with next_obs=obs[i] (d=1 -> never bootstrapped!)
                if terms[i] > 0.5:
                    keep_s.append(obs[i])
                    keep_a.append(acts[i])
                    keep_r.append(rews[i])
                    keep_sp.append(obs[i])
                    keep_d.append(1.0)
                    keep_tid.append(cur_tid)
                ep_returns.append(cur_ret)
                cur_tid += 1
                cur_ret = 0.0
            else:
                keep_s.append(obs[i])
                keep_a.append(acts[i])
                keep_r.append(rews[i])
                keep_sp.append(obs[i + 1])
                keep_d.append(0.0)
                keep_tid.append(cur_tid)
        obs = np.asarray(keep_s, dtype=np.float32)
        acts = np.asarray(keep_a, dtype=np.float32)
        rews = np.asarray(keep_r, dtype=np.float32)
        next_obs = np.asarray(keep_sp, dtype=np.float32)
        dones = np.asarray(keep_d, dtype=np.float32)
        traj_ids = np.asarray(keep_tid, dtype=np.int64)

    return {
        "source": f"D4RL_v2:{Path(url).name} + Gymnasium:{gym_id}",
        "env": env,
        "obs": obs,
        "actions": acts,
        "rewards": rews,
        "next_obs": next_obs,
        "dones": dones,
        "traj_ids": traj_ids,
        "ep_returns": ep_returns,
    }


def _load_minari_fallback(task_name: str) -> dict[str, Any]:
    import minari

    env_key, level_key = task_name.split("-", 1)
    env_key = env_key.lower()
    if "medium-expert" in level_key:
        ds_ids = [f"mujoco/{env_key}/medium-v0", f"mujoco/{env_key}/expert-v0"]
    elif "replay" in level_key or "simple" in level_key:
        ds_ids = [f"mujoco/{env_key}/simple-v0", f"mujoco/{env_key}/medium-v0"]
    else:
        ds_ids = [f"mujoco/{env_key}/medium-v0"]

    obs_l, act_l, rew_l, nobs_l, done_l, tid_l = [], [], [], [], [], []
    ep_returns = []
    env = None
    cur_tid = 0
    for ds_id in ds_ids:
        print(f"[Dataset] Loading Minari fallback: {ds_id}", flush=True)
        dataset = minari.load_dataset(ds_id, download=True)
        if env is None:
            env = dataset.recover_environment()
        for ep in dataset.iterate_episodes():
            o = np.asarray(ep.observations, dtype=np.float32)
            a = np.asarray(ep.actions, dtype=np.float32)
            r = np.asarray(ep.rewards, dtype=np.float32)
            term = np.asarray(ep.terminations, dtype=np.float32)
            T = len(a)
            if T == 0:
                continue
            obs_l.append(o[:T])
            nobs_l.append(o[1 : T + 1])
            act_l.append(a)
            rew_l.append(r)
            done_l.append(term)
            tid_l.append(np.full(T, cur_tid, dtype=np.int64))
            ep_returns.append(float(np.sum(r)))
            cur_tid += 1
    return {
        "source": "Minari:" + "+".join(ds_ids),
        "env": env,
        "obs": np.concatenate(obs_l, axis=0),
        "actions": np.concatenate(act_l, axis=0),
        "rewards": np.concatenate(rew_l, axis=0),
        "next_obs": np.concatenate(nobs_l, axis=0),
        "dones": np.concatenate(done_l, axis=0),
        "traj_ids": np.concatenate(tid_l, axis=0),
        "ep_returns": ep_returns,
    }


def load_offline_task(task_name: str, seed: int = 0) -> dict[str, Any]:
    """Load public offline RL dataset + true simulator env with exact trajectory IDs."""
    # Hard safety guard against banned navigation/maze tasks
    lower = task_name.lower()
    for banned in ("antmaze", "pointmaze", "maze", "nav", "slam"):
        if banned in lower:
            raise ValueError(f"BANNED navigation/maze task rejected: {task_name}")

    if lower.startswith("cube-") or lower.startswith("scene-"):
        import ogbench

        env, train_ds, val_ds = ogbench.make_env_and_datasets(task_name)
        # Concatenate train_ds + val_ds? No, use official train_ds as the offline dataset!
        obs = np.asarray(train_ds["observations"], dtype=np.float32)
        acts = np.asarray(train_ds["actions"], dtype=np.float32)
        rews = np.asarray(train_ds["rewards"], dtype=np.float32)
        next_obs = np.asarray(train_ds["next_observations"], dtype=np.float32)
        terms = np.asarray(train_ds["terminals"], dtype=np.float32)
        # Segment trajectories using terminals OR masks / episode boundaries (1000-step episodes in OGBench)
        masks = train_ds.get("masks", None)
        n_total = len(obs)
        # Detect trajectory boundaries cleanly: terminal==1 OR observation jump at episode reset
        if "valids" in train_ds:
            # Some OGBench datasets store fixed-length trajectories of 1000 steps
            pass
        # Check if terminals mark ends or fixed horizon 1000
        step_jumps = np.linalg.norm(next_obs[:-1] - obs[1:], axis=-1) > 1e-3
        ep_ends = np.zeros(n_total, dtype=bool)
        ep_ends[:-1] = (terms[:-1] > 0.5) | step_jumps
        ep_ends[-1] = True
        traj_ids = np.zeros(n_total, dtype=np.int64)
        cur_tid = 0
        for i in range(n_total):
            traj_ids[i] = cur_tid
            if ep_ends[i]:
                cur_tid += 1
        # Use masks if provided for Bellman bootstrap (in OGBench singletask, terminal=1 when goal reached -> bootstrap=0)
        dones = terms.copy()
        if masks is not None:
            dones = 1.0 - np.asarray(masks, dtype=np.float32)

        # Subsample trajectories cleanly if > 300k transitions (OGBench play has 1M transitions -> use 200 full trajectories = 200k transitions for Stage-0b speed, strictly by full trajectory ID!)
        uniq_tids = np.unique(traj_ids)
        if len(obs) > 250_000 and len(uniq_tids) > 200:
            rng_sub = np.random.default_rng(12345)
            keep_tids = set(rng_sub.choice(uniq_tids, size=200, replace=False).tolist())
            keep_mask = np.array([t in keep_tids for t in traj_ids], dtype=bool)
            obs, acts, rews, next_obs, dones, traj_ids = (
                obs[keep_mask], acts[keep_mask], rews[keep_mask],
                next_obs[keep_mask], dones[keep_mask], traj_ids[keep_mask],
            )
            # Re-index traj_ids 0..K-1
            _, traj_ids = np.unique(traj_ids, return_inverse=True)

        action_low = np.asarray(env.action_space.low, dtype=np.float32)
        action_high = np.asarray(env.action_space.high, dtype=np.float32)
        max_steps = getattr(env, "_max_episode_steps", None) or getattr(env.spec, "max_episode_steps", None) or 500
        return {
            "task_name": task_name,
            "suite": "ogbench_manipulation",
            "env": env,
            "obs": obs,
            "actions": np.clip(acts, action_low, action_high),
            "rewards": rews,
            "next_obs": next_obs,
            "dones": dones,
            "traj_ids": traj_ids.astype(np.int64),
            "obs_dim": int(obs.shape[1]),
            "action_dim": int(acts.shape[1]),
            "action_low": action_low,
            "action_high": action_high,
            "max_steps": int(max_steps),
            "gamma": 0.99,
            "reward_scale": 1.0,  # Keep raw -1/0 sparse rewards
            "metric_type": "success_rate_pct",
            "d4rl_ref": None,
        }
    else:
        loaded = _load_d4rl_v2_hdf5(task_name)
        if loaded is None:
            loaded = _load_minari_fallback(task_name)
        ds_id = loaded["source"]
        env = loaded["env"]
        obs = loaded["obs"]
        next_obs = loaded["next_obs"]
        acts = loaded["actions"]
        rews = loaded["rewards"]
        dones = loaded["dones"]
        traj_ids = loaded["traj_ids"]
        ep_returns = loaded["ep_returns"]
        print(f"[Dataset] Loaded {task_name} from {ds_id}: {len(obs)} transitions, {len(np.unique(traj_ids))} trajs", flush=True)

        # Subsample by full trajectory IDs if huge (e.g. medium-expert has 2M transitions -> cap at 300k transitions strictly by complete trajectories!)
        uniq_tids = np.unique(traj_ids)
        if len(obs) > 300_000 and len(uniq_tids) > 400:
            rng_sub = np.random.default_rng(12345)
            # Stratified subsample by episode return quantiles so coverage distribution is preserved!
            order = np.argsort(ep_returns)
            n_keep = min(len(uniq_tids), max(400, int(len(uniq_tids) * 300_000 / len(obs))))
            keep_idx = np.linspace(0, len(order) - 1, n_keep, dtype=int)
            keep_tids = set(uniq_tids[order[keep_idx]].tolist())
            keep_mask = np.array([t in keep_tids for t in traj_ids], dtype=bool)
            obs, acts, rews, next_obs, dones, traj_ids = (
                obs[keep_mask], acts[keep_mask], rews[keep_mask],
                next_obs[keep_mask], dones[keep_mask], traj_ids[keep_mask],
            )
            _, traj_ids = np.unique(traj_ids, return_inverse=True)

        # Standard IQL reward scaling: 1000 / (max_ret - min_ret)
        ret_span = max(float(np.max(ep_returns) - np.min(ep_returns)), 1.0)
        reward_scale = 1000.0 / ret_span

        env_key = task_name.split("-")[0].lower()
        action_low = np.asarray(env.action_space.low, dtype=np.float32)
        action_high = np.asarray(env.action_space.high, dtype=np.float32)
        max_steps = getattr(env, "_max_episode_steps", None) or getattr(env.spec, "max_episode_steps", None) or 1000
        return {
            "task_name": task_name,
            "minari_id": ds_id,
            "suite": "minari_mujoco",
            "env": env,
            "obs": obs,
            "actions": np.clip(acts, action_low, action_high),
            "rewards": rews,
            "next_obs": next_obs,
            "dones": dones,
            "traj_ids": traj_ids.astype(np.int64),
            "obs_dim": int(obs.shape[1]),
            "action_dim": int(acts.shape[1]),
            "action_low": action_low,
            "action_high": action_high,
            "max_steps": int(max_steps),
            "gamma": 0.99,
            "reward_scale": float(reward_scale),
            "metric_type": "d4rl_normalized_score",
            "d4rl_ref": D4RL_SCORE_REF.get(env_key),
        }


def normalize_env_score(raw_return: float, task: dict[str, Any], success: float = 0.0) -> float:
    if task["metric_type"] == "success_rate_pct":
        return 100.0 * float(success)
    ref = task["d4rl_ref"]
    if ref is None:
        return float(raw_return)
    lo, hi = ref
    return 100.0 * (float(raw_return) - lo) / max(hi - lo, 1e-6)


# ---------------------------------------------------------------------------
# Pure MLP Models (Strict FP32, Zero Flow/Diffusion!)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, layernorm: bool = True):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden)]
        if layernorm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden, hidden))
        if layernorm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, layernorm: bool = False):
        super().__init__()
        self.q1 = MLP(obs_dim + act_dim, 1, hidden=hidden, layernorm=layernorm)
        self.q2 = MLP(obs_dim + act_dim, 1, hidden=hidden, layernorm=layernorm)

    def both(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.both(s, a)
        return torch.minimum(q1, q2)


class GaussianMLPActor(nn.Module):
    """Standard IQL-style state-independent-std Gaussian MLP AWR Actor (zero flow/diffusion).
    Weighted Gaussian NLL with fixed/state-independent std reduces cleanly to weighted MSE
    on tanh(mean(s)), preventing heteroscedastic std collapse on multi-quality replay buffers.
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = MLP(obs_dim, act_dim, hidden=hidden, layernorm=False)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(s))

    def mse_per_sample(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        pred = self.forward(s)
        return ((pred - a) ** 2).sum(dim=-1)

    @torch.no_grad()
    def act_deterministic(self, s: torch.Tensor) -> torch.Tensor:
        return self.forward(s)


class MLPMDNProposal(nn.Module):
    """Lightweight K=5 Gaussian Mixture Density Network for multimodal behavior proposals (Patch 3)."""
    def __init__(self, obs_dim: int, act_dim: int, n_comp: int = MDN_COMPONENTS, hidden: int = 256):
        super().__init__()
        self.n_comp = n_comp
        self.act_dim = act_dim
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.logits = nn.Linear(hidden, n_comp)
        self.means = nn.Linear(hidden, n_comp * act_dim)
        self.log_stds = nn.Linear(hidden, n_comp * act_dim)

    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(s)
        logits = self.logits(h)  # [B, K]
        means = torch.tanh(self.means(h)).view(-1, self.n_comp, self.act_dim)
        log_stds = torch.clamp(self.log_stds(h), -4.0, 0.2).view(-1, self.n_comp, self.act_dim)
        return logits, means, log_stds

    def nll_loss(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        logits, means, log_stds = self.forward(s)
        log_pi = F.log_softmax(logits, dim=-1)  # [B, K]
        a_exp = a.unsqueeze(1)  # [B, 1, A]
        stds = torch.exp(log_stds)
        log_gauss = -0.5 * (
            ((a_exp - means) / stds) ** 2 + 2.0 * log_stds + math.log(2.0 * math.pi)
        ).sum(dim=-1)  # [B, K]
        log_mix = torch.logsumexp(log_pi + log_gauss, dim=-1)
        return -log_mix.mean()

    @torch.no_grad()
    def sample_beh_only(self, s: torch.Tensor, n_actions: int = 16) -> torch.Tensor:
        """Sample pure in-distribution actions from MDN (no OOD noise) for unbiased AWR baselines."""
        logits, means, log_stds = self.forward(s)
        probs = torch.softmax(logits, dim=-1)
        comp_idx = torch.multinomial(probs, num_samples=n_actions, replacement=True)
        idx_exp = comp_idx.unsqueeze(-1).expand(-1, -1, self.act_dim)
        sel_means = torch.gather(means, 1, idx_exp)
        sel_stds = torch.exp(torch.gather(log_stds, 1, idx_exp))
        return torch.clamp(sel_means + sel_stds * torch.randn_like(sel_means), -1.0, 1.0)

    @torch.no_grad()
    def sample_proposals(self, s: torch.Tensor, n_actions: int = N_ACTIONS_PROPOSAL) -> torch.Tensor:
        """Sample n_actions/2 from MDN + n_actions/2 local Gaussian sigma=0.1 perturbations in [-1, 1]."""
        n_beh = n_actions // 2
        n_loc = n_actions - n_beh
        a_beh = self.sample_beh_only(s, n_actions=n_beh)
        a_loc = torch.clamp(a_beh[:, :n_loc, :] + NOISE_SIGMA_LOCAL * torch.randn_like(a_beh[:, :n_loc, :]), -1.0, 1.0)
        return torch.cat([a_beh, a_loc], dim=1)  # [B, n_actions, act_dim]


class EnsembleDynamics(nn.Module):
    """5-member MLP dynamics & reward ensemble for fair ADAC-Mean and ADAC-Quantile/Min (Patch 5)."""
    def __init__(self, obs_dim: int, act_dim: int, n_members: int = 5, hidden: int = 256):
        super().__init__()
        self.n_members = n_members
        self.obs_dim = obs_dim
        self.models = nn.ModuleList([MLP(obs_dim + act_dim, obs_dim + 1, hidden=hidden) for _ in range(n_members)])

    def predict_all(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns next_s_pred [E, B, D_s], r_pred [E, B] (predicts delta_s + r)."""
        x = torch.cat([s, a], dim=-1)
        outs = torch.stack([m(x) for m in self.models], dim=0)  # [E, B, D_s + 1]
        next_s = s.unsqueeze(0) + outs[..., : self.obs_dim]
        r_pred = outs[..., self.obs_dim]
        return next_s, r_pred


class ADACEvaluator:
    """Wrapper exposing .__call__(s, a) for ADAC-Mean or ADAC-Quantile/Min (Patch 5)."""
    def __init__(
        self,
        dynamics: EnsembleDynamics,
        v_net: nn.Module,
        gamma: float,
        mode: str = "mean",  # "mean" or "quantile_min"
        beh_baseline_q: torch.Tensor | None = None,
    ):
        self.dynamics = dynamics
        self.v_net = v_net
        self.gamma = gamma
        self.mode = mode

    def __call__(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        next_s, r_pred = self.dynamics.predict_all(s, a)  # [E, B, D_s], [E, B]
        e_n, b_n, d_s = next_s.shape
        v_next = self.v_net(next_s.reshape(e_n * b_n, d_s)).reshape(e_n, b_n)
        vals = r_pred + self.gamma * v_next  # [E, B]
        if self.mode == "mean":
            return vals.mean(dim=0)
        elif self.mode == "quantile_min":
            # Conservative ADAC-Quantile/Min: lower bound across ensemble (20th percentile / min)
            # minus V(s) baseline (state-invariant advantage under conservative dynamics)
            v_cur = self.v_net(s).squeeze(-1)
            return vals.min(dim=0).values - v_cur
        else:
            raise ValueError(f"Unknown ADAC mode: {self.mode}")


# ---------------------------------------------------------------------------
# GPU Tensor Buffer & Training Primitives (Strict FP32)
# ---------------------------------------------------------------------------
class TensorReplay:
    def __init__(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
        traj_ids: np.ndarray,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        act_low: np.ndarray,
        act_high: np.ndarray,
        reward_scale: float,
        device: torch.device,
    ):
        self.device = device
        self.obs_mean = obs_mean.astype(np.float32)
        self.obs_std = obs_std.astype(np.float32)
        self.act_center = (0.5 * (act_high + act_low)).astype(np.float32)
        self.act_half = np.maximum(0.5 * (act_high - act_low), 1e-6).astype(np.float32)
        self.reward_scale = float(reward_scale)

        obs_n = (obs - self.obs_mean) / self.obs_std
        nobs_n = (next_obs - self.obs_mean) / self.obs_std
        act_n = np.clip((actions - self.act_center) / self.act_half, -1.0, 1.0)
        rew_n = rewards * self.reward_scale

        self.s = torch.tensor(obs_n, dtype=torch.float32, device=device)
        self.a = torch.tensor(act_n, dtype=torch.float32, device=device)
        self.r = torch.tensor(rew_n, dtype=torch.float32, device=device)
        self.sp = torch.tensor(nobs_n, dtype=torch.float32, device=device)
        self.d = torch.tensor(dones, dtype=torch.float32, device=device)
        self.traj_ids = traj_ids.astype(np.int64)
        self.n = len(obs)

    def sample(self, idx_pool: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, ...]:
        sel = idx_pool[torch.randint(0, len(idx_pool), (batch_size,), device=self.device)]
        return self.s[sel], self.a[sel], self.r[sel], self.sp[sel], self.d[sel]

    def norm_obs(self, obs_raw: np.ndarray) -> torch.Tensor:
        x = (obs_raw.astype(np.float32) - self.obs_mean) / self.obs_std
        return torch.tensor(x, dtype=torch.float32, device=self.device)

    def denorm_act(self, a_norm: np.ndarray) -> np.ndarray:
        return np.clip(a_norm * self.act_half + self.act_center, self.act_center - self.act_half, self.act_center + self.act_half)


def _make_adam(params, lr: float = 5e-4, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    use_fused = torch.cuda.is_available()
    try:
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, fused=use_fused)
    except Exception:
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


@torch.no_grad()
def _polyak_update(src_params: list[torch.Tensor], tgt_params: list[torch.Tensor], tau: float = 0.005) -> None:
    torch._foreach_mul_(tgt_params, 1.0 - tau)
    torch._foreach_add_(tgt_params, src_params, alpha=tau)


def train_mdn_proposal(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    steps: int = 3500,
    batch_size: int = 2048,
) -> MLPMDNProposal:
    mdn = MLPMDNProposal(obs_dim, act_dim, n_comp=MDN_COMPONENTS).to(buf.device)
    opt = _make_adam(mdn.parameters(), lr=6e-4)
    for _ in range(steps):
        s, a, _, _, _ = buf.sample(train_idx, batch_size)
        loss = mdn.nll_loss(s, a)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    mdn.eval()
    return mdn


def train_iql_critic(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    gamma: float,
    expectile: float = 0.7,
    steps: int = 20000,
    batch_size: int = 1024,
    return_checkpoints: list[int] | None = None,
) -> tuple[TwinQCritic, MLP, dict[int, tuple[TwinQCritic, MLP]]]:
    q_net = TwinQCritic(obs_dim, act_dim, layernorm=False).to(buf.device)
    q_tgt = copy.deepcopy(q_net).to(buf.device)
    v_net = MLP(obs_dim, 1, layernorm=False).to(buf.device)
    opt = _make_adam(list(q_net.parameters()) + list(v_net.parameters()), lr=3e-4)
    q_params = list(q_net.parameters())
    qt_params = list(q_tgt.parameters())

    ckpts: dict[int, tuple[TwinQCritic, MLP]] = {}
    ckpt_set = set(return_checkpoints or [])
    max_step = max(steps, max(ckpt_set) if ckpt_set else 0)

    for step in range(1, max_step + 1):
        s, a, r, sp, d = buf.sample(train_idx, batch_size)
        with torch.no_grad():
            q_val_tgt = q_tgt(s, a)
            v_next = v_net(sp).squeeze(-1)
            target_q = r + gamma * (1.0 - d) * v_next
        v_pred = v_net(s).squeeze(-1)
        diff = q_val_tgt - v_pred
        weight = torch.where(diff > 0, expectile, 1.0 - expectile)
        v_loss = (weight * (diff ** 2)).mean()

        q1, q2 = q_net.both(s, a)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        opt.zero_grad(set_to_none=True)
        (v_loss + q_loss).backward()
        opt.step()
        _polyak_update(q_params, qt_params, tau=0.01)

        if step in ckpt_set:
            q_cp = copy.deepcopy(q_tgt).eval()
            v_cp = copy.deepcopy(v_net).eval()
            ckpts[step] = (q_cp, v_cp)

    q_tgt.eval()
    v_net.eval()
    return q_tgt, v_net, ckpts


def train_cql_critic(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    gamma: float,
    alpha_cql: float = 1.0,
    mdn_beh: MLPMDNProposal | None = None,
    steps: int = 15000,
    batch_size: int = 1024,
) -> TwinQCritic:
    """Well-conditioned CQL critic using in-distribution MDN next-action backup + conservative logsumexp penalty."""
    q_net = TwinQCritic(obs_dim, act_dim, layernorm=False).to(buf.device)
    q_tgt = copy.deepcopy(q_net).to(buf.device)
    q_opt = _make_adam(q_net.parameters(), lr=3e-4)
    q_params = list(q_net.parameters())
    qt_params = list(q_tgt.parameters())
    n_rand = 6

    # Precompute 4 behavior next-actions per transition if mdn_beh provided (prevents OOD backup blowup!)
    n_tr = len(train_idx)
    a_next_pool = None
    if mdn_beh is not None:
        a_next_pool = torch.empty((n_tr, act_dim), dtype=torch.float32, device=buf.device)
        with torch.no_grad():
            for st in range(0, n_tr, 8192):
                en = min(st + 8192, n_tr)
                a_next_pool[st:en] = mdn_beh.sample_beh_only(buf.sp[train_idx[st:en]], n_actions=1)[:, 0, :]

    for _ in range(steps):
        pos = torch.randint(0, n_tr, (batch_size,), device=buf.device)
        sel = train_idx[pos]
        s, a, r, sp, d = buf.s[sel], buf.a[sel], buf.r[sel], buf.sp[sel], buf.d[sel]
        bsz = s.shape[0]
        a_rand = torch.empty((bsz, n_rand, act_dim), dtype=torch.float32, device=buf.device).uniform_(-1.0, 1.0)
        s_rep = s.unsqueeze(1).expand(-1, n_rand, -1).reshape(bsz * n_rand, obs_dim)
        a_flat = a_rand.reshape(bsz * n_rand, act_dim)

        with torch.no_grad():
            if a_next_pool is not None:
                a_next_b = a_next_pool[pos]
                # Soft-max over behavior action + small local jitter
                a_next_j = torch.clamp(a_next_b + 0.1 * torch.randn_like(a_next_b), -1.0, 1.0)
                v_next = torch.maximum(q_tgt(sp, a_next_b), q_tgt(sp, a_next_j))
            else:
                sp_rep = sp.unsqueeze(1).expand(-1, n_rand, -1).reshape(bsz * n_rand, obs_dim)
                v_next = q_tgt(sp_rep, a_flat).reshape(bsz, n_rand).mean(dim=1)
            target_q = r + gamma * (1.0 - d) * v_next

        q1, q2 = q_net.both(s, a)
        td_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

        q1_rand, q2_rand = q_net.both(s_rep, a_flat)
        q1_rand = q1_rand.reshape(bsz, n_rand)
        q2_rand = q2_rand.reshape(bsz, n_rand)
        # Concatenate dataset action into logsumexp (exact CQL(H) bound: always >= 0, never explodes Q_data to +inf!)
        q1_cat = torch.cat([q1_rand, q1.unsqueeze(1)], dim=1)
        q2_cat = torch.cat([q2_rand, q2.unsqueeze(1)], dim=1)
        cql_loss = (
            (torch.logsumexp(q1_cat, dim=1) - math.log(n_rand + 1) - q1).mean()
            + (torch.logsumexp(q2_cat, dim=1) - math.log(n_rand + 1) - q2).mean()
        )
        loss = td_loss + alpha_cql * cql_loss
        q_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        q_opt.step()
        _polyak_update(q_params, qt_params, tau=0.01)

    q_tgt.eval()
    return q_tgt


def train_td3bc_critic(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    gamma: float,
    alpha_bc: float = 2.5,
    steps: int = 7000,
    batch_size: int = 2048,
) -> TwinQCritic:
    q_net = TwinQCritic(obs_dim, act_dim).to(buf.device)
    q_tgt = copy.deepcopy(q_net).to(buf.device)
    actor = MLP(obs_dim, act_dim).to(buf.device)
    actor_tgt = copy.deepcopy(actor).to(buf.device)
    q_opt = _make_adam(q_net.parameters(), lr=6e-4)
    a_opt = _make_adam(actor.parameters(), lr=6e-4)
    q_params, qt_params = list(q_net.parameters()), list(q_tgt.parameters())
    a_params, at_params = list(actor.parameters()), list(actor_tgt.parameters())

    for step in range(1, steps + 1):
        s, a, r, sp, d = buf.sample(train_idx, batch_size)
        with torch.no_grad():
            noise = torch.clamp(0.2 * torch.randn_like(a), -0.5, 0.5)
            a_next = torch.clamp(torch.tanh(actor_tgt(sp)) + noise, -1.0, 1.0)
            target_q = r + gamma * (1.0 - d) * q_tgt(sp, a_next)
        q1, q2 = q_net.both(s, a)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_opt.step()

        if step % 2 == 0:
            pi_a = torch.tanh(actor(s))
            q_pi, _ = q_net.both(s, pi_a)
            lmbda = alpha_bc / torch.clamp(q_pi.abs().mean().detach(), min=1e-4)
            a_loss = -lmbda * q_pi.mean() + F.mse_loss(pi_a, a)
            a_opt.zero_grad(set_to_none=True)
            a_loss.backward()
            a_opt.step()
            _polyak_update(q_params, qt_params, tau=0.005)
            _polyak_update(a_params, at_params, tau=0.005)

    q_net.eval()
    return q_net


def train_fqe_critic(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    gamma: float,
    policy: GaussianMLPActor | None = None,
    mdn_beh: MLPMDNProposal | None = None,
    weight_decay: float = 0.0,
    steps: int = 4500,
    batch_size: int = 2048,
) -> TwinQCritic:
    """Fitted Q Evaluation with precomputed a_next over train_idx (zero approx, 5x faster)."""
    q_net = TwinQCritic(obs_dim, act_dim).to(buf.device)
    q_tgt = copy.deepcopy(q_net).to(buf.device)
    q_opt = _make_adam(q_net.parameters(), lr=6e-4, weight_decay=weight_decay)
    q_params, qt_params = list(q_net.parameters()), list(q_tgt.parameters())

    # Precompute frozen next-actions once for all training transitions
    n_tr = len(train_idx)
    a_next_pool = torch.empty((n_tr, act_dim), dtype=torch.float32, device=buf.device)
    with torch.no_grad():
        for st in range(0, n_tr, 8192):
            en = min(st + 8192, n_tr)
            sp_c = buf.sp[train_idx[st:en]]
            if policy is not None:
                a_next_pool[st:en] = policy.act_deterministic(sp_c)
            else:
                a_next_pool[st:en] = mdn_beh.sample_proposals(sp_c, n_actions=2)[:, 0, :]

    for _ in range(steps):
        pos = torch.randint(0, n_tr, (batch_size,), device=buf.device)
        sel = train_idx[pos]
        s, a, r, sp, d = buf.s[sel], buf.a[sel], buf.r[sel], buf.sp[sel], buf.d[sel]
        a_next = a_next_pool[pos]
        with torch.no_grad():
            target_q = r + gamma * (1.0 - d) * q_tgt(sp, a_next)
        q1, q2 = q_net.both(s, a)
        loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        q_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        q_opt.step()
        _polyak_update(q_params, qt_params, tau=0.005)

    q_net.eval()
    return q_net


def train_dynamics_ensemble(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    weight_decay: float = 0.0,
    steps: int = 5000,
    batch_size: int = 2048,
) -> EnsembleDynamics:
    dyn = EnsembleDynamics(obs_dim, act_dim, n_members=5).to(buf.device)
    opt = _make_adam(dyn.parameters(), lr=6e-4, weight_decay=weight_decay)
    for _ in range(steps):
        s, a, r, sp, _ = buf.sample(train_idx, batch_size)
        next_pred, r_pred = dyn.predict_all(s, a)
        loss = F.mse_loss(next_pred, sp.unsqueeze(0).expand_as(next_pred)) + F.mse_loss(
            r_pred, r.unsqueeze(0).expand_as(r_pred)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    dyn.eval()
    return dyn


# ---------------------------------------------------------------------------
# Policy Extraction & Closed-Loop Simulator Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_critic_on_proposals(
    critic_fn: Any,
    states: torch.Tensor,
    proposals: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Evaluate critic_fn(s, a) on states [N_s, D_s] and proposals [N_s, N_a, D_a] -> [N_s, N_a]."""
    n_s, n_a, d_a = proposals.shape
    d_s = states.shape[1]
    out = torch.empty((n_s, n_a), dtype=torch.float32, device=states.device)
    for start in range(0, n_s, chunk_size):
        end = min(start + chunk_size, n_s)
        bs = end - start
        s_rep = states[start:end].unsqueeze(1).expand(-1, n_a, -1).reshape(bs * n_a, d_s)
        a_flat = proposals[start:end].reshape(bs * n_a, d_a)
        out[start:end] = critic_fn(s_rep, a_flat).reshape(bs, n_a)
    return out


def extract_awr_actor(
    buf: TensorReplay,
    train_idx: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    weight_fn: Any = None,
    precomputed_weights: torch.Tensor | None = None,
    steps: int = 10000,
    batch_size: int = 512,
) -> GaussianMLPActor:
    """Train standard IQL-style MSE-AWR MLP Actor using precomputed frozen weights (clipped <= 100)."""
    n_tr = len(train_idx)
    if precomputed_weights is not None:
        w_pool = precomputed_weights
    else:
        w_pool = torch.empty((n_tr,), dtype=torch.float32, device=buf.device)
        with torch.no_grad():
            for st in range(0, n_tr, 4096):
                en = min(st + 4096, n_tr)
                sel_c = train_idx[st:en]
                w_pool[st:en] = weight_fn(buf.s[sel_c], buf.a[sel_c])
    w_pool = torch.clamp(w_pool, min=1e-4, max=AWR_WEIGHT_CLIP)
    w_pool = w_pool / torch.clamp(w_pool.mean(), min=1e-6)

    actor = GaussianMLPActor(obs_dim, act_dim).to(buf.device)
    opt = _make_adam(actor.parameters(), lr=3e-4)
    for _ in range(steps):
        pos = torch.randint(0, n_tr, (batch_size,), device=buf.device)
        sel = train_idx[pos]
        s, a, w = buf.s[sel], buf.a[sel], w_pool[pos]
        loss = (w * actor.mse_per_sample(s, a)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt.step()
    actor.eval()
    return actor


@torch.no_grad()
def evaluate_actor_in_env(
    actor: GaussianMLPActor,
    task: dict[str, Any],
    buf: TensorReplay,
    n_episodes: int = 15,
    eval_seed_base: int = 50000,
) -> dict[str, Any]:
    env = task["env"]
    scores = []
    raw_returns = []
    successes = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=eval_seed_base + ep)
        ep_ret = 0.0
        ep_succ = 0.0
        for _ in range(task["max_steps"]):
            s_t = buf.norm_obs(obs).unsqueeze(0)
            a_norm = actor.act_deterministic(s_t).squeeze(0).cpu().numpy()
            a_env = buf.denorm_act(a_norm)
            obs, r, terminated, truncated, info = env.step(a_env)
            ep_ret += float(r)
            if isinstance(info, dict) and info.get("success", 0):
                ep_succ = 1.0
            if task["metric_type"] == "success_rate_pct" and float(r) >= 0.0:
                ep_succ = 1.0
            if terminated or truncated:
                break
        raw_returns.append(ep_ret)
        successes.append(ep_succ)
        scores.append(normalize_env_score(ep_ret, task, ep_succ))
    return {
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "mean_raw_return": float(np.mean(raw_returns)),
        "success_rate_pct": float(100.0 * np.mean(successes)),
        "per_episode_scores": [round(float(x), 3) for x in scores],
    }


@torch.no_grad()
def evaluate_kl_tilted_policy_in_env(
    critic_fn: Any,
    mdn: MLPMDNProposal,
    delta_kl: float,
    task: dict[str, Any],
    buf: TensorReplay,
    n_episodes: int = 10,
    eval_seed_base: int = 60000,
) -> dict[str, Any]:
    """Unbiased closed-loop evaluation of exact KL-tilted policy pi_{Q, delta} (Patch 5)."""
    env = task["env"]
    scores = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=eval_seed_base + ep)
        ep_ret = 0.0
        ep_succ = 0.0
        for _ in range(task["max_steps"]):
            s_t = buf.norm_obs(obs).unsqueeze(0)  # [1, D_s]
            a_prop = mdn.sample_proposals(s_t, n_actions=N_ACTIONS_PROPOSAL)  # [1, 64, D_a]
            s_rep = s_t.expand(N_ACTIONS_PROPOSAL, -1)
            q_vals = critic_fn(s_rep, a_prop.squeeze(0)).unsqueeze(0)  # [1, 64]
            w, _ = solve_kl_tilted_weights(q_vals, [delta_kl])  # [1, 1, 64]
            probs = w[0, 0]  # [64]
            idx = int(torch.multinomial(probs, num_samples=1).item())
            a_env = buf.denorm_act(a_prop[0, idx].cpu().numpy())
            obs, r, terminated, truncated, info = env.step(a_env)
            ep_ret += float(r)
            if isinstance(info, dict) and info.get("success", 0):
                ep_succ = 1.0
            if task["metric_type"] == "success_rate_pct" and float(r) >= 0.0:
                ep_succ = 1.0
            if terminated or truncated:
                break
        scores.append(normalize_env_score(ep_ret, task, ep_succ))
    return {
        "delta_kl": float(delta_kl),
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Exact 1-Step MuJoCo Physics Oracle Audit for ADAC (Patch 5)
# ---------------------------------------------------------------------------
def run_adac_1step_physics_oracle(
    task: dict[str, Any],
    buf: TensorReplay,
    mdn: MLPMDNProposal,
    dyn_ensemble: EnsembleDynamics,
    v_net: MLP,
    n_states: int = 200,
    n_actions_per_state: int = 32,
    seed: int = 70000,
) -> dict[str, Any]:
    """Collect 200 real rollout states with exact (qpos, qvel), step TRUE MuJoCo physics
    1 step for 32 candidate actions (16 MDN + 16 OOD sigma=0.3), and measure exact
    1-step value hallucination V(T_hat) - V(s'_true) and gradient cosine alignment
    cos(T_hat - s'_true, grad_{s'} V(s'_true)) for BOTH ADAC-Mean and ADAC-Quantile/Min.
    """
    env = task["env"]
    unwrapped = env.unwrapped
    has_set_state = hasattr(unwrapped, "set_state")
    has_mj = hasattr(unwrapped, "data") and hasattr(unwrapped, "model")
    if not has_set_state and not has_mj:
        return {"supported": False, "reason": "env lacks MuJoCo qpos/qvel state access"}

    def _restore_state(qpos_val: np.ndarray, qvel_val: np.ndarray) -> None:
        if has_set_state:
            unwrapped.set_state(qpos_val, qvel_val)
        else:
            import mujoco
            unwrapped.data.qpos[:] = qpos_val
            unwrapped.data.qvel[:] = qvel_val
            mujoco.mj_forward(unwrapped.model, unwrapped.data)

    rng = np.random.default_rng(seed)
    snapshots: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    ep = 0
    while len(snapshots) < n_states and ep < 100:
        obs, _ = env.reset(seed=seed + ep)
        ep += 1
        for step in range(min(task["max_steps"], 250)):
            if step % 10 == 0 and len(snapshots) < n_states:
                qpos = unwrapped.data.qpos.copy()
                qvel = unwrapped.data.qvel.copy()
                snapshots.append((obs.copy(), qpos, qvel))
            with torch.no_grad():
                s_t = buf.norm_obs(obs).unsqueeze(0)
                a_n = mdn.sample_proposals(s_t, n_actions=2)[0, 0].cpu().numpy()
            obs, _, term, trunc, _ = env.step(buf.denorm_act(a_n))
            if term or trunc:
                break

    # Verify zero-t0 state restore fidelity on first snapshot
    obs0, qpos0, qvel0 = snapshots[0]
    _restore_state(qpos0, qvel0)
    obs0_check = unwrapped._get_obs() if hasattr(unwrapped, "_get_obs") else obs0
    restore_err = float(np.max(np.abs(np.asarray(obs0_check) - np.asarray(obs0))))

    dyn_mse_list = []
    halluc_mean_beh, halluc_mean_top = [], []
    halluc_quant_beh, halluc_quant_top = [], []
    cos_beh_list, cos_top_mean_list, cos_top_quant_list = [], [], []

    n_beh = n_actions_per_state // 2
    n_ood = n_actions_per_state - n_beh

    for obs_s, qpos_s, qvel_s in snapshots:
        s_t = buf.norm_obs(obs_s).unsqueeze(0)  # [1, D_s]
        with torch.no_grad():
            a_mdn = mdn.sample_proposals(s_t, n_actions=n_beh * 2)[0, :n_beh]  # [16, D_a]
            a_ood = torch.clamp(a_mdn[:n_ood] + 0.3 * torch.randn_like(a_mdn[:n_ood]), -1.0, 1.0)
            a_all = torch.cat([a_mdn, a_ood], dim=0)  # [32, D_a]

        # Step TRUE physics simulator 1 step for each of 32 actions
        sp_true_list = []
        r_true_list = []
        for ai in range(n_actions_per_state):
            _restore_state(qpos_s, qvel_s)
            a_env = buf.denorm_act(a_all[ai].cpu().numpy())
            sp_raw, r_raw, _, _, _ = env.step(a_env)
            sp_true_list.append(sp_raw)
            r_true_list.append(float(r_raw) * buf.reward_scale)

        sp_true_t = buf.norm_obs(np.asarray(sp_true_list, dtype=np.float32))  # [32, D_s]
        r_true_t = torch.tensor(r_true_list, dtype=torch.float32, device=buf.device)  # [32]
        s_rep = s_t.expand(n_actions_per_state, -1)

        with torch.no_grad():
            sp_pred_e, r_pred_e = dyn_ensemble.predict_all(s_rep, a_all)  # [5, 32, D_s], [5, 32]
            sp_pred_mean = sp_pred_e.mean(dim=0)  # [32, D_s]
            dyn_err = sp_pred_mean - sp_true_t  # [32, D_s]
            dyn_mse_list.append(float(torch.mean(dyn_err ** 2).item()))

            v_true_next = v_net(sp_true_t).squeeze(-1)  # [32]
            v_pred_e = v_net(sp_pred_e.reshape(-1, buf.s.shape[1])).reshape(5, n_actions_per_state)  # [5, 32]
            q_true_1step = r_true_t + task["gamma"] * v_true_next  # [32]
            q_adac_e = r_pred_e + task["gamma"] * v_pred_e  # [5, 32]
            q_adac_mean = q_adac_e.mean(dim=0)  # [32]
            q_adac_min = q_adac_e.min(dim=0).values  # [32]

        # Exact gradient grad_{s'} V(s'_true)
        sp_req = sp_true_t.detach().clone().requires_grad_(True)
        v_sp = v_net(sp_req).sum()
        grad_v = torch.autograd.grad(v_sp, sp_req)[0].detach()  # [32, D_s]

        # Cosine alignment cos(T_hat - s'_true, grad V(s'_true))
        cos_all = F.cosine_similarity(dyn_err, grad_v, dim=-1).cpu().numpy()  # [32]
        h_mean = (q_adac_mean - q_true_1step).cpu().numpy()  # [32]
        h_quant = (q_adac_min - q_true_1step).cpu().numpy()  # [32]

        # Top-3 actions selected by ADAC-Mean vs ADAC-Quantile/Min vs behavior actions [:n_beh]
        top_m = np.argsort(q_adac_mean.cpu().numpy())[-3:]
        top_q = np.argsort(q_adac_min.cpu().numpy())[-3:]

        halluc_mean_beh.append(float(np.mean(h_mean[:n_beh])))
        halluc_mean_top.append(float(np.mean(h_mean[top_m])))
        halluc_quant_beh.append(float(np.mean(h_quant[:n_beh])))
        halluc_quant_top.append(float(np.mean(h_quant[top_q])))

        cos_beh_list.append(float(np.mean(cos_all[:n_beh])))
        cos_top_mean_list.append(float(np.mean(cos_all[top_m])))
        cos_top_quant_list.append(float(np.mean(cos_all[top_q])))

    return {
        "supported": True,
        "n_states_audited": len(snapshots),
        "n_actions_per_state": n_actions_per_state,
        "state_restore_max_abs_err": restore_err,
        "mean_1step_dynamics_mse_norm": round(float(np.mean(dyn_mse_list)), 6),
        "adac_mean_hallucination_beh": round(float(np.mean(halluc_mean_beh)), 4),
        "adac_mean_hallucination_top3": round(float(np.mean(halluc_mean_top)), 4),
        "adac_mean_hallucination_jump": round(float(np.mean(halluc_mean_top) - np.mean(halluc_mean_beh)), 4),
        "adac_quantile_hallucination_beh": round(float(np.mean(halluc_quant_beh)), 4),
        "adac_quantile_hallucination_top3": round(float(np.mean(halluc_quant_top)), 4),
        "adac_quantile_hallucination_jump": round(float(np.mean(halluc_quant_top) - np.mean(halluc_quant_beh)), 4),
        "grad_cos_align_beh": round(float(np.mean(cos_beh_list)), 4),
        "grad_cos_align_adac_mean_top3": round(float(np.mean(cos_top_mean_list)), 4),
        "grad_cos_align_adac_quantile_top3": round(float(np.mean(cos_top_quant_list)), 4),
    }


# ---------------------------------------------------------------------------
# All 12 Critic Selection Baselines + CFTA
# ---------------------------------------------------------------------------
def _bvft_pe_scores(
    q_val_matrix: np.ndarray,
    td_targets_matrix: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """BVFT-PE (arXiv:2110.14000) across C candidate critics on held-out transitions [C, N_ho].
    Returns negative max-pairwise BVFT loss (higher = better).
    """
    n_c, n_ho = q_val_matrix.shape
    # Pre-bin each critic into quantile bins
    bins = np.zeros((n_c, n_ho), dtype=np.int32)
    for i in range(n_c):
        qs = np.quantile(q_val_matrix[i], np.linspace(0, 1, n_bins + 1)[1:-1])
        bins[i] = np.digitize(q_val_matrix[i], qs)

    worst_loss = np.zeros(n_c, dtype=np.float64)
    for i in range(n_c):
        max_l = 0.0
        for j in range(n_c):
            cell = bins[i] * n_bins + bins[j]
            _, inv = np.unique(cell, return_inverse=True)
            cnt = np.bincount(inv).astype(np.float64)
            proj = np.bincount(inv, weights=td_targets_matrix[i]) / np.maximum(cnt, 1.0)
            loss_ij = float(np.mean((q_val_matrix[i] - proj[inv]) ** 2))
            if loss_ij > max_l:
                max_l = loss_ij
        worst_loss[i] = max_l
    return -worst_loss  # Higher = better


def _compute_nfoo_metrics(
    selector_scores: dict[str, float],
    true_returns: dict[str, float],
) -> dict[str, Any]:
    names = list(true_returns.keys())
    y = np.array([true_returns[k] for k in names], dtype=np.float64)
    s = np.array([selector_scores[k] for k in names], dtype=np.float64)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(y_max - y_min, 1e-6)

    best_idx = int(np.argmax(s))
    chosen_name = names[best_idx]
    chosen_y = float(y[best_idx])
    top1_nfoo = 100.0 * (chosen_y - y_min) / span
    random_nfoo = 100.0 * (float(np.mean(y)) - y_min) / span
    excess_nfoo = top1_nfoo - random_nfoo

    top3_idx = np.argsort(s)[-3:]
    top3_best_nfoo = 100.0 * (float(np.max(y[top3_idx])) - y_min) / span
    rho = float(stats.spearmanr(s, y).statistic) if np.std(s) > 1e-12 else 0.0
    if not math.isfinite(rho):
        rho = 0.0
    return {
        "selected_critic": chosen_name,
        "selected_true_score": round(chosen_y, 3),
        "top1_nfoo_pct": round(top1_nfoo, 2),
        "random_centered_excess_nfoo_pp": round(excess_nfoo, 2),
        "top3_nfoo_pct": round(top3_best_nfoo, 2),
        "spearman_rho": round(rho, 4),
    }


# ---------------------------------------------------------------------------
# Full Stage-0b Runner for One (Task, Seed)
# ---------------------------------------------------------------------------
def run_task_seed(task_name: str, seed: int, fast_mode: bool = False) -> dict[str, Any]:
    assert seed in PROBE_SEEDS_ALLOWED, f"G5 violation: Stage-0b only allows probe_seeds={PROBE_SEEDS_ALLOWED}, got {seed}"
    t_start = time.time()
    fp32_info = th.enforce_strict_fp32(seed=seed, deterministic=True)
    device = get_device()

    task = load_offline_task(task_name, seed=seed)
    obs_dim, act_dim, gamma = task["obs_dim"], task["action_dim"], task["gamma"]
    n_trans = len(task["obs"])
    uniq_tids = np.unique(task["traj_ids"])
    n_trajs = len(uniq_tids)

    # Strict trajectory-level split (G29): 85% train trajectories (split into M=4 disjoint folds) + 15% strictly unseen audit_val trajectories!
    rng = np.random.default_rng(10000 + seed * 97)
    perm_tids = rng.permutation(uniq_tids)
    n_val_t = max(8, int(round(0.15 * n_trajs)))
    val_tids = set(perm_tids[:n_val_t].tolist())
    train_tids_arr = perm_tids[n_val_t:]

    # Partition train_tids into M=4 disjoint folds
    fold_tids = [set(arr.tolist()) for arr in np.array_split(train_tids_arr, M_FOLDS)]

    traj_ids = task["traj_ids"]
    val_mask = np.array([t in val_tids for t in traj_ids], dtype=bool)
    train_mask = ~val_mask

    # Compute obs normalization strictly on train_mask (zero val leakage!)
    obs_mean = task["obs"][train_mask].mean(axis=0)
    obs_std = np.maximum(task["obs"][train_mask].std(axis=0), 1e-3)

    buf = TensorReplay(
        task["obs"], task["actions"], task["rewards"], task["next_obs"], task["dones"],
        traj_ids, obs_mean, obs_std, task["action_low"], task["action_high"],
        task["reward_scale"], device,
    )

    train_idx = torch.tensor(np.nonzero(train_mask)[0], dtype=torch.long, device=device)
    val_idx = torch.tensor(np.nonzero(val_mask)[0], dtype=torch.long, device=device)
    # For each fold m: train on 3/4 of train_tids (excluding fold_tids[m])
    fold_train_indices = []
    for m in range(M_FOLDS):
        m_train_mask = train_mask & np.array([t not in fold_tids[m] for t in traj_ids], dtype=bool)
        fold_train_indices.append(torch.tensor(np.nonzero(m_train_mask)[0], dtype=torch.long, device=device))

    # Arm parity assertion across all selection & extraction arms (G8)
    arm_cfg_base = {
        "action_dim": act_dim,
        "obs_dim": obs_dim,
        "max_steps": task["max_steps"],
        "action_limit": float(np.max(np.abs(task["action_high"]))),
        "control_hz": 1.0,
    }
    all_arm_names = [
        "Bulk_TD_MSE", "SBV", "PBV", "BVFT_PE", "FQE_OPS", "Bulk_Spearman_rho",
        "Same_Data_Ensemble_LCB", "Trajectory_Split_Ensemble_LCB",
        "Topk_Fold_Rank_Agreement", "Q_Magnitude_Cap", "Random", "CFTA",
        "Fixed_beta_AWR", "Fixed_KL_MPO_AWR", "Global_CrossFold_delta_star",
        "Trajectory_Split_MinQ_AWR", "Uniform_Ensemble_LCB_AWR",
        "TD3_Noise_Smoothing_AWR", "CFTA_AWR",
    ]
    parity_info = th.assert_arm_parity({a: arm_cfg_base for a in all_arm_names})

    step_mult = 0.45 if fast_mode else 1.0
    print(f"\n[{task_name} seed={seed}] n_trans={n_trans}, n_trajs={n_trajs} (val_trajs={n_val_t}), GPU={fp32_info['gpu_name']}", flush=True)

    # 1. Fit MLP MDN Behavior Proposal (Patch 3)
    print(f"[{task_name} s={seed}] 1/6 Fitting MLP-MDN (K=5) proposal...", flush=True)
    mdn = train_mdn_proposal(buf, train_idx, obs_dim, act_dim, steps=int(3500 * step_mult))
    print(f"[{task_name} s={seed}]   done 1/6 in {time.time() - t_start:.1f}s", flush=True)

    # Fixed audit states sampled strictly from unseen validation trajectories (up to 512 states, clustered by traj_id)
    n_audit_states = min(512, len(val_idx))
    audit_sub_np = rng.choice(val_idx.cpu().numpy(), size=n_audit_states, replace=False)
    audit_idx = torch.tensor(audit_sub_np, dtype=torch.long, device=device)
    audit_states = buf.s[audit_idx]  # [N_audit, D_s]
    audit_tids = traj_ids[audit_sub_np]
    audit_proposals = mdn.sample_proposals(audit_states, n_actions=N_ACTIONS_PROPOSAL)  # [N_audit, 64, D_a]

    # Also sample 4096 held-out transitions from val_idx for Bellman error / SBV / PBV / BVFT-PE
    n_ho = min(4096, len(val_idx))
    ho_sub_np = rng.choice(val_idx.cpu().numpy(), size=n_ho, replace=False)
    ho_idx = torch.tensor(ho_sub_np, dtype=torch.long, device=device)
    ho_s, ho_a, ho_r, ho_sp, ho_d = buf.s[ho_idx], buf.a[ho_idx], buf.r[ho_idx], buf.sp[ho_idx], buf.d[ho_idx]
    ho_next_a_beh = mdn.sample_proposals(ho_sp, n_actions=2)[:, 0, :]  # behavior next action for Bellman target

    # 2. Train Common Decoupled M=4 Heterogeneous Trajectory-Split Audit Ruler + Same-Data 4-Member Audit Ensemble (Patch 1 & 2)
    print(f"[{task_name} s={seed}] 2/6 Training M=4 heterogeneous trajectory-split audit ruler & same-data ensemble...", flush=True)
    audit_ruler_models: list[TwinQCritic] = []
    # Heterogeneous folds: folds 0,1 = Direct IQL-Q (tau=0.7), folds 2,3 = Conservative CQL-Q (alpha=0.5)
    for m in range(M_FOLDS):
        torch.manual_seed(seed * 1000 + 100 + m)
        if m < 2:
            qm, _, _ = train_iql_critic(buf, fold_train_indices[m], obs_dim, act_dim, gamma, expectile=0.7, steps=int(18000 * step_mult))
        else:
            qm = train_cql_critic(buf, fold_train_indices[m], obs_dim, act_dim, gamma, alpha_cql=0.5, mdn_beh=mdn, steps=int(12000 * step_mult))
        audit_ruler_models.append(qm)

    # Same-data 4-member audit ensemble (all trained on 100% train_idx, differing only in random seed) for Same-Data LCB baseline
    samedata_audit_models: list[TwinQCritic] = []
    for m in range(M_FOLDS):
        torch.manual_seed(seed * 1000 + 200 + m)
        qm, _, _ = train_iql_critic(buf, train_idx, obs_dim, act_dim, gamma, expectile=0.7, steps=int(18000 * step_mult))
        samedata_audit_models.append(qm)

    q_audit_folds = torch.stack([eval_critic_on_proposals(m, audit_states, audit_proposals) for m in audit_ruler_models], dim=0)  # [4, N_s, 64]
    q_samedata_folds = torch.stack([eval_critic_on_proposals(m, audit_states, audit_proposals) for m in samedata_audit_models], dim=0)
    print(f"[{task_name} s={seed}]   done 2/6 in {time.time() - t_start:.1f}s", flush=True)

    # 3. Build 18-Candidate Real MLP Critic Pool (IQL / CQL / TD3+BC / FQE / ADAC-Mean / ADAC-Quantile)
    print(f"[{task_name} s={seed}] 3/6 Training 18-candidate real MLP critic pool...", flush=True)
    candidates: dict[str, Any] = {}

    # 6 IQL checkpoints: tau in {0.5, 0.7, 0.9} x steps {5k, 22k} @ B=1024 (tau_polyak=0.01)
    s_early, s_late = int(5000 * step_mult), int(22000 * step_mult)
    iql_v_ref = None
    for tau in (0.5, 0.7, 0.9):
        torch.manual_seed(seed * 1000 + int(tau * 100))
        q_late, v_late, ckpts = train_iql_critic(
            buf, train_idx, obs_dim, act_dim, gamma, expectile=tau, steps=s_late, return_checkpoints=[s_early]
        )
        candidates[f"IQL_tau{tau}_early"] = ckpts[s_early][0]
        candidates[f"IQL_tau{tau}_late"] = q_late
        if tau == 0.7:
            iql_v_ref = v_late

    # 4 CQL checkpoints: alpha in {0.1, 0.5, 1.0, 2.0}
    for alpha_cql in (0.1, 0.5, 1.0, 2.0):
        torch.manual_seed(seed * 1000 + 300 + int(alpha_cql * 10))
        candidates[f"CQL_a{alpha_cql}"] = train_cql_critic(
            buf, train_idx, obs_dim, act_dim, gamma, alpha_cql=alpha_cql, mdn_beh=mdn, steps=int(14000 * step_mult)
        )

    # 2 TD3+BC checkpoints
    for alpha_bc in (1.0, 4.0):
        torch.manual_seed(seed * 1000 + 400 + int(alpha_bc * 10))
        candidates[f"TD3BC_a{alpha_bc}"] = train_td3bc_critic(
            buf, train_idx, obs_dim, act_dim, gamma, alpha_bc=alpha_bc, steps=int(14000 * step_mult)
        )

    # 2 FQE-behavior checkpoints
    for wd in (0.0, 1e-3):
        torch.manual_seed(seed * 1000 + 500 + int(wd * 10000))
        candidates[f"FQE_wd{wd}"] = train_fqe_critic(
            buf, train_idx, obs_dim, act_dim, gamma, mdn_beh=mdn, weight_decay=wd, steps=int(10000 * step_mult)
        )

    # 4 Fair ADAC evaluators: (ADAC-Mean + ADAC-Quantile/Min) x (wd=0.0, wd=1e-3) (Patch 5)
    dyn_wd0 = None
    for wd in (0.0, 1e-3):
        torch.manual_seed(seed * 1000 + 600 + int(wd * 10000))
        dyn = train_dynamics_ensemble(buf, train_idx, obs_dim, act_dim, weight_decay=wd, steps=int(8000 * step_mult))
        if wd == 0.0:
            dyn_wd0 = dyn
        candidates[f"ADAC_Mean_wd{wd}"] = ADACEvaluator(dyn, iql_v_ref, gamma, mode="mean")
        candidates[f"ADAC_Quantile_wd{wd}"] = ADACEvaluator(dyn, iql_v_ref, gamma, mode="quantile_min")

    cand_names = list(candidates.keys())
    print(f"[{task_name} s={seed}]   done 3/6 ({len(cand_names)} candidates) in {time.time() - t_start:.1f}s", flush=True)

    # 4. Extract Policy pi_c + True Closed-Loop Return J(pi_c) + ALL 12 Offline Selectors!
    print(f"[{task_name} s={seed}] 4/6 Extracting policies, running simulator evals & all 12 offline selectors...", flush=True)
    # Reserve initial states for FQE-OPS initial-state value estimation
    # Find first transition of each training trajectory
    first_mask = np.zeros(n_trans, dtype=bool)
    first_mask[0] = True
    first_mask[1:] = traj_ids[1:] != traj_ids[:-1]
    s0_idx = torch.tensor(np.nonzero(first_mask & train_mask)[0][:256], dtype=torch.long, device=device)
    s0_states = buf.s[s0_idx]

    # Physical Q magnitude cap (arXiv:2109.10813)
    r_abs_max = float(torch.max(torch.abs(buf.r[train_idx])).item())
    q_mag_cap = 1.5 * r_abs_max / max(1.0 - gamma, 1e-3)

    # Pre-split held-out transitions into two halves for SBV / PBV target regression
    ho_half = n_ho // 2
    true_returns: dict[str, float] = {}
    cand_details: dict[str, Any] = {}
    selector_scores: dict[str, dict[str, float]] = {
        k: {} for k in (
            "Bulk_TD_MSE", "SBV", "PBV", "BVFT_PE", "FQE_OPS",
            "Bulk_Spearman_rho", "Same_Data_Ensemble_LCB",
            "Trajectory_Split_Ensemble_LCB", "Topk_Fold_Rank_Agreement",
            "Q_Magnitude_Cap", "CFTA", "CFTA_std",
        )
    }

    q_ho_all_list = []
    td_tgt_all_list = []
    q_audit_mean_np = q_audit_folds.mean(dim=0).cpu().numpy()
    q_audit_folds_np = q_audit_folds.cpu().numpy()
    q_audit_std_mat = standardize_q_per_state(q_audit_folds)
    q_sd_std_mat = standardize_q_per_state(q_samedata_folds)

    for ci, cname in enumerate(cand_names):
        c_fn = candidates[cname]
        # (a) Extract standardized AWR policy pi_c using PURE in-distribution MDN baseline (zero OOD baseline skew!)
        def _make_cand_wfn(fn_ref):
            def _wfn(s_b: torch.Tensor, a_b: torch.Tensor) -> torch.Tensor:
                q_a = fn_ref(s_b, a_b)  # [B]
                a_ref = mdn.sample_beh_only(s_b, n_actions=16)  # [B, 16, D_a] pure in-dist!
                bs = s_b.shape[0]
                q_ref = fn_ref(s_b.unsqueeze(1).expand(-1, 16, -1).reshape(bs * 16, obs_dim), a_ref.reshape(bs * 16, act_dim)).reshape(bs, 16)
                mu = q_ref.mean(dim=-1)
                sd = q_ref.std(dim=-1, unbiased=False) + STD_EPS
                adv_std = (q_a - mu) / sd
                # Standard KL~1.0 temperature (eta = sqrt(2*1.0) = 1.414) on standardized advantage
                return torch.exp(torch.clamp(1.4142 * adv_std, -10.0, math.log(AWR_WEIGHT_CLIP)))
            return _wfn

        torch.manual_seed(seed * 10000 + 700 + ci)
        actor_c = extract_awr_actor(buf, train_idx, obs_dim, act_dim, weight_fn=_make_cand_wfn(c_fn), steps=int(10000 * step_mult))
        eval_c = evaluate_actor_in_env(actor_c, task, buf, n_episodes=15, eval_seed_base=50000 + seed * 1000)
        true_returns[cname] = eval_c["mean_score"]

        # (b) FQE-OPS (DOPE standard 1x protocol: fit fresh FQE on pi_c, estimate J(pi_c) at s0)
        torch.manual_seed(seed * 10000 + 800 + ci)
        fqe_pi = train_fqe_critic(buf, train_idx, obs_dim, act_dim, gamma, policy=actor_c, steps=int(7000 * step_mult))
        with torch.no_grad():
            a0 = actor_c.act_deterministic(s0_states)
            fqe_ops_val = float(fqe_pi(s0_states, a0).mean().item())
        selector_scores["FQE_OPS"][cname] = fqe_ops_val

        # (c) Held-out Bellman errors (TD-MSE, SBV, PBV, BVFT-PE, Q-Magnitude Cap)
        with torch.no_grad():
            q_ho = c_fn(ho_s, ho_a)  # [N_ho]
            q_next_ho = c_fn(ho_sp, ho_next_a_beh)
            td_tgt = ho_r + gamma * (1.0 - ho_d) * q_next_ho
            td_mse = float(F.mse_loss(q_ho, td_tgt).item())
            q_p99 = float(torch.quantile(torch.abs(q_ho), 0.99).item())
            q_ho_np = q_ho.cpu().numpy()
            td_tgt_np = td_tgt.cpu().numpy()

        q_ho_all_list.append(q_ho_np)
        td_tgt_all_list.append(td_tgt_np)

        # Fit lightweight MLP Bellman target regressor g_sbv(s,a) on first half of ho transitions -> evaluate SBV on second half
        g_sbv = MLP(obs_dim + act_dim, 1, hidden=128).to(device)
        g_opt = torch.optim.Adam(g_sbv.parameters(), lr=1e-3)
        x_ho1 = torch.cat([ho_s[:ho_half], ho_a[:ho_half]], dim=-1)
        y_ho1 = td_tgt[:ho_half].detach()
        for _ in range(150):
            pred = g_sbv(x_ho1).squeeze(-1)
            loss = F.mse_loss(pred, y_ho1)
            g_opt.zero_grad()
            loss.backward()
            g_opt.step()
        with torch.no_grad():
            g_pred2 = g_sbv(torch.cat([ho_s[ho_half:], ho_a[ho_half:]], dim=-1)).squeeze(-1)
            y2 = td_tgt[ho_half:]
            q2 = q_ho[ho_half:]
            sbv_err = float(torch.mean((q2 - y2) ** 2 - (g_pred2 - y2) ** 2).item())
            pbv_err = float(torch.mean((q2 - g_pred2) ** 2).item())

        selector_scores["Bulk_TD_MSE"][cname] = -td_mse
        selector_scores["SBV"][cname] = -sbv_err
        selector_scores["PBV"][cname] = -pbv_err
        selector_scores["Q_Magnitude_Cap"][cname] = -td_mse if q_p99 <= q_mag_cap else -(1e9 + q_p99)

        # (d) Proposal-action audit metrics: CFTA, CFTA_std, Same-Data LCB, Trajectory-Split LCB, Top-k Rank Agreement, Bulk Spearman rho
        q_cand_prop = eval_critic_on_proposals(c_fn, audit_states, audit_proposals)  # [N_s, 64]
        cfta_res = compute_cfta_decoupled_audit(q_cand_prop, q_audit_folds, KL_GRID)

        # Peak out-of-fold gain across KL grid K (both raw common-ruler and standardized common-ruler)
        s_cfta_raw = float(torch.max(cfta_res["delta_out_raw"].mean(dim=1)).item())
        s_cfta_std = float(torch.max(cfta_res["delta_out_std"].mean(dim=1)).item())
        selector_scores["CFTA"][cname] = s_cfta_raw
        selector_scores["CFTA_std"][cname] = s_cfta_std

        # Trajectory-Split Ensemble LCB & Same-Data Ensemble LCB evaluated on candidate's tilted weights at KL=1.0 (idx=4)
        # Use identical per-fold global z-scoring as CFTA so heterogeneous folds contribute 50/50 fairly
        w_kl1 = cfta_res["w_cand"][4]  # [N_s, 64]
        qa_bal = (q_audit_folds - q_audit_folds.mean(dim=(1, 2), keepdim=True)) / (q_audit_folds.std(dim=(1, 2), unbiased=False, keepdim=True) + STD_EPS)
        qsd_bal = (q_samedata_folds - q_samedata_folds.mean(dim=(1, 2), keepdim=True)) / (q_samedata_folds.std(dim=(1, 2), unbiased=False, keepdim=True) + STD_EPS)
        lcb_traj_map = qa_bal.mean(dim=0) - 1.0 * qa_bal.std(dim=0, unbiased=True)
        lcb_sd_map = qsd_bal.mean(dim=0) - 1.0 * qsd_bal.std(dim=0, unbiased=True)
        selector_scores["Trajectory_Split_Ensemble_LCB"][cname] = float(
            (torch.sum(w_kl1 * lcb_traj_map, dim=-1) - lcb_traj_map.mean(dim=-1)).mean().item()
        )
        selector_scores["Same_Data_Ensemble_LCB"][cname] = float(
            (torch.sum(w_kl1 * lcb_sd_map, dim=-1) - lcb_sd_map.mean(dim=-1)).mean().item()
        )

        # Bulk Spearman rho (average per-state Spearman rho vs common audit ruler mean on proposals)
        q_cand_np = q_cand_prop.cpu().numpy()
        rhos_s = [float(stats.spearmanr(q_cand_np[i], q_audit_mean_np[i]).statistic) for i in range(n_audit_states)]
        rhos_s = [x for x in rhos_s if math.isfinite(x)]
        selector_scores["Bulk_Spearman_rho"][cname] = float(np.mean(rhos_s)) if rhos_s else 0.0

        # 3-line Veto-1 baseline: Trajectory-Split Top-k Fold Rank Agreement (k=4)
        top_c = np.argsort(q_cand_np, axis=1)[:, -4:]
        jacc_list = []
        for m in range(M_FOLDS):
            top_m = np.argsort(q_audit_folds_np[m], axis=1)[:, -4:]
            for si in range(n_audit_states):
                sc, sm = set(top_c[si].tolist()), set(top_m[si].tolist())
                jacc_list.append(len(sc & sm) / float(len(sc | sm)))
        selector_scores["Topk_Fold_Rank_Agreement"][cname] = float(np.mean(jacc_list))

        cand_details[cname] = {
            "true_score": round(eval_c["mean_score"], 3),
            "td_mse": round(td_mse, 4),
            "q_p99": round(q_p99, 3),
            "cfta_peak_raw": round(s_cfta_raw, 4),
            "cfta_peak_std": round(s_cfta_std, 4),
            "cfta_delta_out_curve_raw": [round(float(x), 4) for x in cfta_res["delta_out_raw"].mean(dim=1).cpu().numpy()],
            "cfta_tilt_gap_curve_std": [round(float(x), 4) for x in cfta_res["tilt_gap_std"].mean(dim=1).cpu().numpy()],
            "fqe_ops": round(fqe_ops_val, 3),
        }

    # Compute BVFT-PE across all 18 candidates jointly
    bvft_vals = _bvft_pe_scores(np.asarray(q_ho_all_list), np.asarray(td_tgt_all_list), n_bins=10)
    for ci, cname in enumerate(cand_names):
        selector_scores["BVFT_PE"][cname] = float(bvft_vals[ci])

    # Summarize all 12 selectors
    selection_summary: dict[str, Any] = {}
    for sname, sdict in selector_scores.items():
        selection_summary[sname] = _compute_nfoo_metrics(sdict, true_returns)
    # Add exact Random selector baseline
    y_all = np.array(list(true_returns.values()), dtype=np.float64)
    rand_nfoo = 100.0 * (float(np.mean(y_all)) - float(np.min(y_all))) / max(float(np.max(y_all) - np.min(y_all)), 1e-6)
    selection_summary["Random"] = {
        "selected_critic": "UNIFORM_RANDOM",
        "selected_true_score": round(float(np.mean(y_all)), 3),
        "top1_nfoo_pct": round(rand_nfoo, 2),
        "random_centered_excess_nfoo_pp": 0.0,
        "top3_nfoo_pct": round(rand_nfoo, 2),
        "spearman_rho": 0.0,
    }
    print(
        f"[{task_name} s={seed}] Selection Top-1 NFoO: CFTA={selection_summary['CFTA']['top1_nfoo_pct']}% "
        f"CFTA_std={selection_summary['CFTA_std']['top1_nfoo_pct']}% "
        f"PBV={selection_summary['PBV']['top1_nfoo_pct']}% "
        f"FQE_OPS={selection_summary['FQE_OPS']['top1_nfoo_pct']}% "
        f"TrajLCB={selection_summary['Trajectory_Split_Ensemble_LCB']['top1_nfoo_pct']}% "
        f"Topk={selection_summary['Topk_Fold_Rank_Agreement']['top1_nfoo_pct']}%",
        flush=True,
    )

    # 5. Unbiased Simulator Oracle Audit (Closed-Loop Goodhart Curves + ADAC 1-Step Physics Audit) (Patch 5)
    print(f"[{task_name} s={seed}] 5/6 Running unbiased closed-loop Goodhart curves & ADAC 1-step physics oracle...", flush=True)
    oracle_critics = ["IQL_tau0.7_late", "IQL_tau0.9_late", "ADAC_Mean_wd0.0", "ADAC_Quantile_wd0.0"]
    goodhart_curves: dict[str, Any] = {}
    all_tilt_gaps, all_true_regrets = [], []
    all_cfta_out, all_true_gains = [], []

    for cname in oracle_critics:
        c_fn = candidates[cname]
        q_c_prop = eval_critic_on_proposals(c_fn, audit_states, audit_proposals)
        c_audit = compute_cfta_decoupled_audit(q_c_prop, q_audit_folds, KL_GRID)
        cfta_out_curve = c_audit["delta_out_raw"].mean(dim=1).cpu().numpy().tolist()
        tilt_gap_curve = c_audit["tilt_gap_std"].mean(dim=1).cpu().numpy().tolist()

        true_curve = []
        for delta in KL_GRID:
            ev = evaluate_kl_tilted_policy_in_env(c_fn, mdn, delta, task, buf, n_episodes=10, eval_seed_base=60000 + seed * 1000)
            true_curve.append(ev["mean_score"])
        peak_true = max(true_curve)
        base_true = true_curve[0]
        # True Goodhart drop from peak as KL tightens past peak, and normalized true overestimation proxy:
        # Compare standardized predicted gain vs standardized true gain relative to base
        true_gain_rel = [x - base_true for x in true_curve]
        # True overestimation proxy across KL levels: peak_true - true_curve[i] for post-peak, or in_gain - scaled_true_gain
        in_curve = c_audit["delta_in_std"].mean(dim=1).cpu().numpy().tolist()
        # Scale true gain to unit std per critic to align with standardized tilt_gap
        tg_arr = np.asarray(true_gain_rel, dtype=np.float64)
        tg_scale = max(float(np.std(tg_arr)), 1e-6)
        in_arr = np.asarray(in_curve, dtype=np.float64)
        true_overest = (in_arr - tg_arr / tg_scale).tolist()

        r_out_vs_true = float(stats.pearsonr(cfta_out_curve, true_curve).statistic) if np.std(true_curve) > 1e-8 else 0.0
        r_gap_vs_over = float(stats.pearsonr(tilt_gap_curve, true_overest).statistic) if np.std(true_overest) > 1e-8 else 0.0
        goodhart_curves[cname] = {
            "kl_grid": KL_GRID,
            "true_closed_loop_scores": [round(float(x), 3) for x in true_curve],
            "cfta_delta_out_raw": [round(float(x), 4) for x in cfta_out_curve],
            "cfta_tilt_gap_std": [round(float(x), 4) for x in tilt_gap_curve],
            "true_peak_score": round(float(peak_true), 3),
            "true_sharp_kl4_score": round(float(true_curve[-1]), 3),
            "goodhart_drop_peak_to_kl4": round(float(peak_true - true_curve[-1]), 3),
            "pearson_r_cfta_out_vs_true_score": round(r_out_vs_true, 4),
            "pearson_r_tilt_gap_vs_overest": round(r_gap_vs_over, 4),
        }
        all_tilt_gaps.extend(tilt_gap_curve)
        all_true_regrets.extend(true_overest)
        all_cfta_out.extend(cfta_out_curve)
        all_true_gains.extend(true_gain_rel)

    pooled_r_gap = float(stats.pearsonr(all_tilt_gaps, all_true_regrets).statistic) if np.std(all_true_regrets) > 1e-8 else 0.0
    pooled_r_out = float(stats.pearsonr(all_cfta_out, all_true_gains).statistic) if np.std(all_true_gains) > 1e-8 else 0.0

    adac_1step_oracle = run_adac_1step_physics_oracle(
        task, buf, mdn, dyn_wd0, iql_v_ref, n_states=200, n_actions_per_state=32, seed=70000 + seed * 100
    )
    print(f"[{task_name} s={seed}] Oracle pooled r(gap, overest)={pooled_r_gap:.3f}, ADAC 1-step={adac_1step_oracle}", flush=True)

    # 6. Policy Extraction Axis — ALL 7 ARMS SHARING EXACT SAME 4-FOLD IQL CRITIC BACKBONE (G8!)
    print(f"[{task_name} s={seed}] 6/6 Training all 7 extraction arms on identical shared 4-fold IQL critic backbone (elapsed={time.time() - t_start:.1f}s)...", flush=True)
    shared_backbone: list[TwinQCritic] = []
    shared_v_backbone: list[MLP] = []
    for m in range(M_FOLDS):
        torch.manual_seed(seed * 1000 + 900 + m)
        qm, vm, _ = train_iql_critic(buf, fold_train_indices[m], obs_dim, act_dim, gamma, expectile=0.7, steps=int(20000 * step_mult))
        shared_backbone.append(qm)
        shared_v_backbone.append(vm)

    # Precompute cross-fold self-audit on audit_states to get Global delta* AND fit smooth per-state delta*(s) predictor (Patch 3!)
    q_bb_audit = torch.stack([eval_critic_on_proposals(m, audit_states, audit_proposals) for m in shared_backbone], dim=0)  # [4, N_s, 64]
    bb_cfta = compute_cfta_crossfold_self(q_bb_audit, KL_GRID)

    global_delta_idx = int(torch.argmax(bb_cfta["delta_out_raw"].mean(dim=1)).item())
    global_delta_star = KL_GRID[global_delta_idx]

    lcb_curve_s = bb_cfta["delta_out_raw"] - LCB_Z * bb_cfta["fold_std_raw"]  # [N_kl, N_s]
    best_val_s, best_idx_s = torch.max(lcb_curve_s, dim=0)
    best_idx_s = torch.where(best_val_s > 0.0, best_idx_s, torch.zeros_like(best_idx_s))
    target_delta_s = torch.tensor([KL_GRID[int(i)] for i in best_idx_s.cpu().numpy()], dtype=torch.float32, device=device)
    target_log_delta_s = torch.log(target_delta_s)

    delta_predictor = MLP(obs_dim, 1, hidden=128).to(device)
    dp_opt = _make_adam(delta_predictor.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(400):
        pred = delta_predictor(audit_states).squeeze(-1)
        loss = F.mse_loss(pred, target_log_delta_s)
        dp_opt.zero_grad(set_to_none=True)
        loss.backward()
        dp_opt.step()
    delta_predictor.eval()

    # Precompute frozen 4-fold backbone stats ONCE across all train_idx (100% shared across all 7 extraction arms, 50x faster!)
    n_tr = len(train_idx)
    qm_all = torch.empty((n_tr,), dtype=torch.float32, device=device)
    qs_all = torch.empty((n_tr,), dtype=torch.float32, device=device)
    qmin_all = torch.empty((n_tr,), dtype=torch.float32, device=device)
    vb_all = torch.empty((n_tr,), dtype=torch.float32, device=device)
    astd_all = torch.empty((n_tr,), dtype=torch.float32, device=device)
    qsm_all = torch.empty((n_tr,), dtype=torch.float32, device=device)
    eta_cfta_all = torch.empty((n_tr,), dtype=torch.float32, device=device)

    with torch.no_grad():
        for st in range(0, n_tr, 4096):
            en = min(st + 4096, n_tr)
            sel_c = train_idx[st:en]
            s_b, a_b = buf.s[sel_c], buf.a[sel_c]
            bs = s_b.shape[0]
            qs = torch.stack([m(s_b, a_b) for m in shared_backbone], dim=0)  # [4, bs]
            qm_all[st:en] = qs.mean(dim=0)
            qs_all[st:en] = qs.std(dim=0, unbiased=True)
            qmin_all[st:en] = qs.min(dim=0).values

            a_ref = mdn.sample_beh_only(s_b, n_actions=16)
            s_rep = s_b.unsqueeze(1).expand(-1, 16, -1).reshape(bs * 16, obs_dim)
            a_flat = a_ref.reshape(bs * 16, act_dim)
            q_ref_m = torch.stack([m(s_rep, a_flat) for m in shared_backbone], dim=0).mean(dim=0).reshape(bs, 16)
            # Use exact shared 4-fold IQL V(s) as state baseline (matches standard IQL advantage Q - V!)
            vb_all[st:en] = torch.stack([vm(s_b).squeeze(-1) for vm in shared_v_backbone], dim=0).mean(dim=0)
            astd_all[st:en] = q_ref_m.std(dim=-1, unbiased=False) + STD_EPS

            q_sm = torch.zeros(bs, dtype=torch.float32, device=device)
            for _ in range(4):
                a_noisy = torch.clamp(a_b + 0.1 * torch.randn_like(a_b), -1.0, 1.0)
                q_sm += torch.stack([m(s_b, a_noisy) for m in shared_backbone], dim=0).mean(dim=0) / 4.0
            qsm_all[st:en] = q_sm

            log_d = torch.clamp(delta_predictor(s_b).squeeze(-1), math.log(KL_GRID[0]), math.log(KL_GRID[-1]))
            eta_cfta_all[st:en] = torch.sqrt(2.0 * torch.exp(log_d))

    extraction_arms_weights: dict[str, torch.Tensor] = {}
    for beta_val in (0.1, 0.3, 1.0, 3.0, 10.0):
        extraction_arms_weights[f"Fixed_beta_{beta_val}"] = torch.exp(
            torch.clamp((qm_all - vb_all) / beta_val, -10.0, math.log(AWR_WEIGHT_CLIP))
        )
    for d_kl in (0.25, 0.5, 1.0, 2.0):
        eta_kl = math.sqrt(2.0 * d_kl)
        extraction_arms_weights[f"Fixed_KL_MPO_{d_kl}"] = torch.exp(
            torch.clamp(eta_kl * (qm_all - vb_all) / astd_all, -10.0, math.log(AWR_WEIGHT_CLIP))
        )
    eta_global = math.sqrt(2.0 * global_delta_star)
    extraction_arms_weights["Global_CrossFold_delta_star"] = torch.exp(
        torch.clamp(eta_global * (qm_all - vb_all) / astd_all, -10.0, math.log(AWR_WEIGHT_CLIP))
    )
    extraction_arms_weights["Trajectory_Split_MinQ_AWR"] = torch.exp(
        torch.clamp(math.sqrt(2.0 * 1.0) * (qmin_all - vb_all) / astd_all, -10.0, math.log(AWR_WEIGHT_CLIP))
    )
    for lam in (0.5, 1.0, 2.0, 4.0):
        q_lcb = qm_all - lam * qs_all
        extraction_arms_weights[f"Uniform_LCB_lam{lam}"] = torch.exp(
            torch.clamp(math.sqrt(2.0 * 1.0) * (q_lcb - vb_all) / astd_all, -10.0, math.log(AWR_WEIGHT_CLIP))
        )
    extraction_arms_weights["TD3_Noise_Smoothing_AWR"] = torch.exp(
        torch.clamp(math.sqrt(2.0 * 1.0) * (qsm_all - vb_all) / astd_all, -10.0, math.log(AWR_WEIGHT_CLIP))
    )
    extraction_arms_weights["CFTA_AWR"] = torch.exp(
        torch.clamp(eta_cfta_all * (qm_all - vb_all) / astd_all, -10.0, math.log(AWR_WEIGHT_CLIP))
    )

    extraction_results: dict[str, Any] = {}
    for ei, (ename, w_vec) in enumerate(extraction_arms_weights.items()):
        torch.manual_seed(seed * 20000 + ei)
        act_e = extract_awr_actor(buf, train_idx, obs_dim, act_dim, precomputed_weights=w_vec, steps=int(12000 * step_mult))
        ev_e = evaluate_actor_in_env(act_e, task, buf, n_episodes=20, eval_seed_base=80000 + seed * 1000)
        extraction_results[ename] = {
            "mean_score": round(ev_e["mean_score"], 3),
            "std_score": round(ev_e["std_score"], 3),
            "success_rate_pct": round(ev_e["success_rate_pct"], 2),
        }

    print(
        f"[{task_name} s={seed}] Extraction: CFTA_AWR={extraction_results['CFTA_AWR']['mean_score']:.2f}, "
        f"Global_d*={extraction_results['Global_CrossFold_delta_star']['mean_score']:.2f}, "
        f"MinQ={extraction_results['Trajectory_Split_MinQ_AWR']['mean_score']:.2f}, "
        f"Fixed_b0.3={extraction_results['Fixed_beta_0.3']['mean_score']:.2f}, "
        f"LCB_1.0={extraction_results['Uniform_LCB_lam1.0']['mean_score']:.2f}, "
        f"MPO_1.0={extraction_results['Fixed_KL_MPO_1.0']['mean_score']:.2f}",
        flush=True,
    )

    elapsed = round(time.time() - t_start, 2)
    return {
        "task_name": task_name,
        "suite": task["suite"],
        "seed": seed,
        "metric_type": task["metric_type"],
        "n_transitions": n_trans,
        "n_trajectories": n_trajs,
        "n_val_trajectories": n_val_t,
        "hardware": {
            "device": str(device),
            "gpu_name": fp32_info["gpu_name"],
            "fp32_enforcement": fp32_info,
        },
        "arm_parity": parity_info,
        "candidate_pool_size": len(cand_names),
        "candidate_pool_score_range": [round(float(np.min(y_all)), 3), round(float(np.max(y_all)), 3)],
        "candidate_details": cand_details,
        "selection_axis": selection_summary,
        "oracle_audit": {
            "goodhart_curves": goodhart_curves,
            "pooled_pearson_r_tilt_gap_vs_overest": round(pooled_r_gap, 4),
            "pooled_pearson_r_cfta_out_vs_true_gain": round(pooled_r_out, 4),
            "adac_1step_physics_oracle": adac_1step_oracle,
        },
        "extraction_axis": {
            "shared_backbone_note": "All 7 extraction arms share exact same 4-fold trajectory-split IQL critic weights (G8 compliant)",
            "global_delta_star": global_delta_star,
            "per_state_delta_star_median": round(float(torch.median(target_delta_s).item()), 4),
            "arms": extraction_results,
        },
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AR105-01 Stage-0b Offline RL CFTA Benchmark")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["hopper-medium-replay", "walker2d-medium-replay", "hopper-medium-expert", "cube-single-play-singletask-task1-v0"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--fast", action="store_true", help="Reduced training steps for quick smoke check")
    parser.add_argument("--out", type=str, default=str(_HERE / "stage0b_results.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    # Load existing partial results if resuming
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {
            "idea_id": "AR105-01",
            "stage": "stage0b",
            "protocol_version": "v2_strategy_review_patched",
            "probe_seeds": args.seeds,
            "locked_design_constants": {
                "M_folds": M_FOLDS,
                "kl_grid_nats": KL_GRID,
                "n_actions_proposal": N_ACTIONS_PROPOSAL,
                "local_noise_sigma": NOISE_SIGMA_LOCAL,
                "lcb_z": LCB_Z,
                "awr_weight_clip": AWR_WEIGHT_CLIP,
                "mdn_components": MDN_COMPONENTS,
            },
            "runs": {},
        }

    for task_name in args.tasks:
        for seed in args.seeds:
            run_key = f"{task_name}__seed{seed}"
            if run_key in data["runs"]:
                print(f"[SKIP] {run_key} already completed.", flush=True)
                continue
            res = run_task_seed(task_name, seed, fast_mode=args.fast)
            data["runs"][run_key] = res
            sha = th.atomic_write_json_no_bom(out_path, data)
            print(f"[SAVED] {run_key} -> {out_path} (sha256={sha[:16]})", flush=True)

    # Aggregate cross-task summary
    runs = data["runs"]
    if runs:
        sel_keys = list(next(iter(runs.values()))["selection_axis"].keys())
        agg_sel = {}
        for sk in sel_keys:
            vals = [r["selection_axis"][sk]["top1_nfoo_pct"] for r in runs.values()]
            exc = [r["selection_axis"][sk]["random_centered_excess_nfoo_pp"] for r in runs.values()]
            rhos = [r["selection_axis"][sk]["spearman_rho"] for r in runs.values()]
            agg_sel[sk] = {
                "mean_top1_nfoo_pct": round(float(np.mean(vals)), 2),
                "mean_excess_nfoo_pp": round(float(np.mean(exc)), 2),
                "mean_spearman_rho": round(float(np.mean(rhos)), 4),
            }
        ext_keys = list(next(iter(runs.values()))["extraction_axis"]["arms"].keys())
        agg_ext = {}
        for ek in ext_keys:
            vals = [r["extraction_axis"]["arms"][ek]["mean_score"] for r in runs.values()]
            agg_ext[ek] = {"mean_score": round(float(np.mean(vals)), 3)}
        data["aggregate"] = {
            "n_task_seed_runs": len(runs),
            "selection_axis_mean": agg_sel,
            "extraction_axis_mean": agg_ext,
            "mean_oracle_r_gap_vs_overest": round(
                float(np.mean([r["oracle_audit"]["pooled_pearson_r_tilt_gap_vs_overest"] for r in runs.values()])), 4
            ),
        }
        sha = th.atomic_write_json_no_bom(out_path, data)
        print(f"[AR105-01 Stage-0b] ALL DONE sha256={sha[:16]} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
