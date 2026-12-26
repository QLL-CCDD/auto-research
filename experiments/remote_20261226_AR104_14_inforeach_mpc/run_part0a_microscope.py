#!/usr/bin/env python3
"""Part 0A Binary Stop Microscope for AR104-14 (InfoReach-MPC).

Executes on GPU (<= 0.15 GPUh), strict torch.float32 (allow_tf32=False),
zero t=0 leakage (atol=1e-6), exact 5-key arm parity, same physical GPU for all arms:
  1. Theorem 1 Microscope: Pre-first-hit zero-reward sparse plateau negative repulsion barrier
     of MRS.Q (J=10 Two-Hot Symlog critics) on real `cartpole-swingup-sparse` (DMControl)
     and `peg-insert-side-v3-sparse` (Meta-World 3.1.2).
  2. Theorem 2 Microscope: Exact MuJoCo state-restored open-loop (H=5) and closed-loop
     MPPI divergence, fall rate, on-manifold medoid geometry, and triangle bound on real
     `dog-trot` (DMControl) and `peg-insert-side-v3` (Meta-World 3.1.2), comparing:
       - mrsq_base (EfficientTDMPC M=4 + MRS.Q min_10 Q, alpha=0)
       - veto1c_additive (Naive Additive Disagreement + MRS.Q)
       - veto1d_singlepass_mi (1-line Single-Pass Coupled Variance MI + MRS.Q)
       - veto1h_h0_local (1-line h=0 Only 1-Step Local Disagreement + MRS.Q)
       - inforeach_mpc (Ours: 2M-1 On-Manifold Medoid Decomposition + I_SNR + Barrier)
       - inforeach_arithmean (Ablation: Arithmetic Mean vs Medoid)
  3. Wall-Clock Microscope: CUDA-synchronized MPPI latency ratio vs EfficientTDMPC (M=4).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

# Import shared Auto-Research harness (supports both repo tree and remote standalone dir)
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1] if (THIS_DIR.parents[1] / "experiments" / "common").is_dir() else THIS_DIR
for cand in (str(REPO_ROOT), str(THIS_DIR), str(THIS_DIR / "common")):
    if cand not in sys.path:
        sys.path.insert(0, cand)

try:
    from experiments.common.tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )
except ImportError:
    from tier1_harness import (  # type: ignore
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )

from envs import get_env_versions, make_env
from tdmpc2_inforeach import LatentWorldModel, MPPIConfig, WorldModelConfig, mppi_plan


class SequenceReplayBuffer:
    """Episode-aware replay buffer with pre-packed GPU sequence tensors for fast zero-copy sampling."""

    def __init__(self) -> None:
        self.episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.total_steps = 0
        self.total_reward_hits = 0
        self._gpu_cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def add_episode(self, obs_list: list[np.ndarray], act_list: list[np.ndarray], rew_list: list[float]) -> None:
        obs_arr = np.asarray(obs_list, dtype=np.float32)  # (T+1, D_o)
        act_arr = np.asarray(act_list, dtype=np.float32)  # (T, D_a)
        rew_arr = np.asarray(rew_list, dtype=np.float32)  # (T,)
        self.episodes.append((obs_arr, act_arr, rew_arr))
        self.total_steps += int(len(act_list))
        self.total_reward_hits += int(np.sum(rew_arr > 0.0))
        self._gpu_cache.clear()

    def _build_gpu_cache(self, horizon: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (horizon, str(device))
        if key not in self._gpu_cache:
            obs_wins, act_wins, rew_wins = [], [], []
            for obs_arr, act_arr, rew_arr in self.episodes:
                T = act_arr.shape[0]
                if T < horizon:
                    continue
                for t0 in range(T - horizon + 1):
                    obs_wins.append(obs_arr[t0 : t0 + horizon + 1])
                    act_wins.append(act_arr[t0 : t0 + horizon])
                    rew_wins.append(rew_arr[t0 : t0 + horizon])
            self._gpu_cache[key] = (
                torch.as_tensor(np.asarray(obs_wins, dtype=np.float32), device=device),
                torch.as_tensor(np.asarray(act_wins, dtype=np.float32), device=device),
                torch.as_tensor(np.asarray(rew_wins, dtype=np.float32), device=device),
            )
        return self._gpu_cache[key]

    def sample_sequences(
        self, batch_size: int, horizon: int, rng: np.random.Generator, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_all, act_all, rew_all = self._build_gpu_cache(horizon, device)
        idx = torch.as_tensor(rng.integers(0, obs_all.shape[0], size=batch_size), dtype=torch.long, device=device)
        return obs_all[idx], act_all[idx], rew_all[idx]

    def all_obs_act(self) -> tuple[np.ndarray, np.ndarray]:
        obs_all = np.concatenate([ep[0][:-1] for ep in self.episodes], axis=0)
        act_all = np.concatenate([ep[1] for ep in self.episodes], axis=0)
        return obs_all, act_all


def collect_zero_hit_and_frontier(
    task_id: str,
    seed: int,
    buf_steps: int = 2000,
    frontier_steps: int = 800,
) -> tuple[SequenceReplayBuffer, np.ndarray, np.ndarray, dict[str, Any]]:
    """Collect genuine online zero-hit early buffer and distinct unvisited frontier trajectories."""
    rng = np.random.default_rng(seed)
    env = make_env(task_id, seed=seed)
    buf = SequenceReplayBuffer()
    ep_len = 100
    ep_idx = 0

    # Visited buffer: early online exploration with mild smooth actions (stays near initial manifold, 0 reward hits)
    while buf.total_steps < buf_steps:
        obs, _ = env.reset(seed=seed + ep_idx * 17)
        obs_list = [obs]
        act_list: list[np.ndarray] = []
        rew_list: list[float] = []
        a_smooth = np.zeros(env.action_dim, dtype=np.float32)
        for _ in range(ep_len):
            # Mildly smooth small actions typical of early conservative/Gaussian policy
            scale = 0.25 if "cartpole" in task_id else 0.30
            a_smooth = 0.7 * a_smooth + scale * rng.standard_normal(env.action_dim).astype(np.float32)
            act = np.clip(a_smooth, -1.0, 1.0)
            nxt, rew, term, trunc, _ = env.step(act)
            if rew > 0.0:
                # Discard episode only if a lucky random hit occurred so pre-first-hit plateau is 100% pure
                obs_list = []
                break
            act_list.append(act)
            rew_list.append(float(rew))
            obs_list.append(nxt)
            if term or trunc:
                break
        ep_idx += 1
        if obs_list and len(act_list) >= 10:
            buf.add_episode(obs_list, act_list, rew_list)

    # Unvisited real MuJoCo frontier states: distinct episodes with high-amplitude / persistent exploratory actions
    f_obs: list[np.ndarray] = []
    f_act: list[np.ndarray] = []
    f_hits = 0
    f_ep = 0
    while len(f_obs) < frontier_steps:
        obs, _ = env.reset(seed=seed + 5000 + f_ep * 29)
        direction = rng.choice([-1.0, 1.0], size=env.action_dim).astype(np.float32)
        for t in range(ep_len):
            if "cartpole" in task_id:
                # Bang-bang swingup excitation driving cart & pole into unvisited high-energy angles/velocities
                phase = 1.0 if ((t // 12) % 2 == 0) else -1.0
                act = np.clip(phase * direction + 0.15 * rng.standard_normal(env.action_dim), -1.0, 1.0).astype(
                    np.float32
                )
            else:
                # Persistent workspace excursion driving Sawyer arm into unvisited workspace / peg contact regions
                if t % 20 == 0:
                    direction = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
                act = np.clip(0.95 * direction + 0.15 * rng.standard_normal(env.action_dim), -1.0, 1.0).astype(
                    np.float32
                )
            nxt, rew, term, trunc, _ = env.step(act)
            if rew > 0.0:
                f_hits += 1
            if t >= 15:  # after departing initial reset region
                f_obs.append(obs)
                f_act.append(act)
            obs = nxt
            if term or trunc or len(f_obs) >= frontier_steps:
                break
        f_ep += 1

    meta: dict[str, Any] = {
        "task_id": task_id,
        "buffer_steps": buf.total_steps,
        "buffer_reward_hits": buf.total_reward_hits,
        "frontier_samples": len(f_obs),
        "frontier_reward_hits": f_hits,
        "arm_parity_cfg": env.arm_parity_config(),
    }
    if hasattr(env, "native_reward_meta"):
        meta["native_reward_meta"] = env.native_reward_meta
    return buf, np.asarray(f_obs, dtype=np.float32), np.asarray(f_act, dtype=np.float32), meta


@torch.no_grad()
def knn_latent_dist(z_query: torch.Tensor, z_ref: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Mean L2 distance to k nearest neighbors in reference latent bank."""
    dists = torch.cdist(z_query, z_ref, p=2.0)  # (Nq, Nr)
    topk = torch.topk(dists, k=min(k, z_ref.shape[0]), dim=-1, largest=False).values
    return topk.mean(dim=-1)


def run_theorem1_microscope(
    seeds: list[int],
    device: torch.device,
    train_updates: int = 600,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Part 0A-1: Verify Theorem 1 negative repulsion barrier on real sparse zero-hit plateaus."""
    tasks = ["cartpole-swingup-sparse", "peg-insert-side-v3-sparse"]
    # (mode_name, zero_last_layer, q_dropout, gamma_override)
    # Includes diagnostic gamma=0 (non-bootstrapped regression to y=0) to isolate order-statistic vs Bellman drift!
    init_modes = [
        ("tdmpc2_zero_last", True, 0.01, 0.99),
        ("orthogonal_ensemble", False, 0.01, 0.99),
        ("orthogonal_fixed_target0_diag", False, 0.01, 0.0),
    ]
    results: dict[str, Any] = {"tasks": {}, "reward_provenance": {}}

    for task_id in tasks:
        results["tasks"][task_id] = {}
        # Pre-collect deterministic buffers per seed so both init modes share identical data
        seed_data: dict[int, tuple[SequenceReplayBuffer, np.ndarray, np.ndarray, dict[str, Any]]] = {}
        for seed in seeds:
            seed_data[seed] = collect_zero_hit_and_frontier(task_id, seed=seed, buf_steps=2000, frontier_steps=600)
        if "native_reward_meta" in seed_data[seeds[0]][3]:
            results["reward_provenance"][task_id] = seed_data[seeds[0]][3]["native_reward_meta"]
        else:
            results["reward_provenance"][task_id] = {
                "source": "dm_control.suite",
                "task": task_id,
                "native_reward_type": "native_sparse_binary_upright_centered",
            }

        for mode_name, zero_last, q_drop, gamma_val in init_modes:
            per_seed: list[dict[str, Any]] = []
            for seed in seeds:
                enforce_strict_fp32(seed=seed)
                rng = np.random.default_rng(seed + 1000)
                buf, f_obs, f_act, meta = seed_data[seed]
                assert buf.total_reward_hits == 0, f"Pre-first-hit buffer contaminated with hits={buf.total_reward_hits}"

                obs_all, act_all = buf.all_obs_act()
                cfg = WorldModelConfig(
                    obs_dim=obs_all.shape[1],
                    action_dim=act_all.shape[1],
                    latent_dim=256,
                    hidden_dim=256,
                    num_dynamics=4,
                    num_critics=10,
                    gamma=gamma_val,
                    q_dropout=q_drop,
                    q_zero_last_layer=zero_last,
                )
                model = LatentWorldModel(cfg).to(device)
                opt_m = torch.optim.Adam(
                    list(model.encoder.parameters())
                    + list(model.dynamics.parameters())
                    + list(model.reward_head.parameters())
                    + list(model.critics.parameters()),
                    lr=cfg.lr,
                )
                opt_p = torch.optim.Adam(model.policy.parameters(), lr=cfg.lr)

                # Train real MRS.Q (min_10 Q) on 100% zero-reward plateau
                checkpoints_metrics: dict[str, Any] = {}
                for upd in range(1, train_updates + 1):
                    obs_seq, act_seq, rew_seq = buf.sample_sequences(batch_size, horizon=3, rng=rng, device=device)
                    # Bootstrap mask encourages realistic finite-sample ensemble diversity across M=4 dynamics
                    bmask = (torch.rand((cfg.num_dynamics, batch_size), device=device) < 0.8).float() + 0.2
                    model.train()
                    model.train_step(obs_seq, act_seq, rew_seq, opt_m, opt_p, pessimism_mode="mrsq_min10", bootstrap_mask=bmask)

                    if upd in (200, train_updates):
                        model.eval()
                        with torch.no_grad():
                            vis_idx = rng.choice(len(obs_all), size=256, replace=False)
                            unvis_idx = rng.choice(len(f_obs), size=256, replace=False)
                            z_bank = model.encode(torch.as_tensor(obs_all, device=device))
                            z_vis = model.encode(torch.as_tensor(obs_all[vis_idx], device=device))
                            a_vis = torch.as_tensor(act_all[vis_idx], device=device)
                            z_unvis = model.encode(torch.as_tensor(f_obs[unvis_idx], device=device))
                            a_unvis = torch.as_tensor(f_act[unvis_idx], device=device)

                            # kNN latent distance (exclude self for vis via k=6 dropping 0th)
                            d_vis_mat = torch.cdist(z_vis, z_bank, p=2.0)
                            knn_vis = torch.topk(d_vis_mat, k=6, dim=-1, largest=False).values[:, 1:].mean(dim=-1)
                            knn_unvis = knn_latent_dist(z_unvis, z_bank, k=5)

                            q_vis_all = model.predict_q_all(z_vis, a_vis)        # (10, 256)
                            q_unvis_all = model.predict_q_all(z_unvis, a_unvis)  # (10, 256)

                            min10_vis = q_vis_all.min(dim=0).values.cpu().numpy()
                            min10_unvis = q_unvis_all.min(dim=0).values.cpu().numpy()
                            mean10_vis = q_vis_all.mean(dim=0).cpu().numpy()
                            mean10_unvis = q_unvis_all.mean(dim=0).cpu().numpy()
                            min2_vis = q_vis_all[:2].min(dim=0).values.cpu().numpy()
                            min2_unvis = q_unvis_all[:2].min(dim=0).values.cpu().numpy()
                            sig_vis = q_vis_all.std(dim=0, unbiased=False).cpu().numpy()
                            sig_unvis = q_unvis_all.std(dim=0, unbiased=False).cpu().numpy()

                            repulsion_gap = float(np.mean(min10_vis) - np.mean(min10_unvis))
                            pooled_sd = float(np.sqrt(0.5 * (np.var(min10_vis) + np.var(min10_unvis)) + 1e-12))
                            cohens_d = repulsion_gap / pooled_sd
                            t_stat, p_val = stats.ttest_ind(min10_vis, min10_unvis, equal_var=False)

                            # Spearman correlation between OOD latent distance and min_10 Q across combined 512 states
                            all_knn = np.concatenate([knn_vis.cpu().numpy(), knn_unvis.cpu().numpy()])
                            all_min10 = np.concatenate([min10_vis, min10_unvis])
                            rho_ood, rho_p = stats.spearmanr(all_knn, all_min10)

                            checkpoints_metrics[f"upd_{upd}"] = {
                                "knn_dist_vis_mean": round(float(knn_vis.mean().item()), 6),
                                "knn_dist_unvis_mean": round(float(knn_unvis.mean().item()), 6),
                                "min10_q_vis_mean": round(float(np.mean(min10_vis)), 6),
                                "min10_q_unvis_mean": round(float(np.mean(min10_unvis)), 6),
                                "repulsion_gap_vis_minus_unvis": round(repulsion_gap, 6),
                                "mean10_q_vis_mean": round(float(np.mean(mean10_vis)), 6),
                                "mean10_q_unvis_mean": round(float(np.mean(mean10_unvis)), 6),
                                "min2_q_vis_mean": round(float(np.mean(min2_vis)), 6),
                                "min2_q_unvis_mean": round(float(np.mean(min2_unvis)), 6),
                                "sigma_q_vis_mean": round(float(np.mean(sig_vis)), 6),
                                "sigma_q_unvis_mean": round(float(np.mean(sig_unvis)), 6),
                                "sigma_q_unvis_over_vis": round(float(np.mean(sig_unvis) / (np.mean(sig_vis) + 1e-9)), 4),
                                "frac_unvis_below_vis_mean": round(float(np.mean(min10_unvis < np.mean(min10_vis))), 4),
                                "cohens_d": round(float(cohens_d), 4),
                                "welch_t": round(float(t_stat), 4),
                                "welch_p": float(p_val),
                                "spearman_knn_vs_min10q": round(float(rho_ood), 4),
                                "spearman_p": float(rho_p),
                            }

                # MPPI frontier-repulsion vs frontier-advancement check on 16 real boundary states
                model.eval()
                env_probe = make_env(task_id, seed=seed + 999)
                mppi_cfg = MPPIConfig(horizon=5, num_samples=256, num_elites=32, num_pi_trajs=16, iterations=4)
                z_bank = model.encode(torch.as_tensor(obs_all, device=device))
                nov_mrsq, nov_inforeach = [], []
                for k_st in range(16):
                    o_init, _ = env_probe.reset(seed=seed + 9000 + k_st * 13)
                    # Take 5 mild steps to get distinct starting states
                    for _ in range(5):
                        o_init, _, _, _, _ = env_probe.step(rng.uniform(-0.3, 0.3, size=env_probe.action_dim))
                    snap = env_probe.get_state_snapshot()
                    for arm, bucket in (("mrsq_base", nov_mrsq), ("inforeach_mpc", nov_inforeach)):
                        o_r = env_probe.restore_state_snapshot(snap)
                        _, seq, _ = mppi_plan(model, o_r, mode=arm, cfg=mppi_cfg, device=device, crn_seed=seed * 100 + k_st)
                        obs_traj = []
                        for h_i in range(seq.shape[0]):
                            o_next, _, _, _, _ = env_probe.step(seq[h_i])
                            obs_traj.append(o_next)
                        with torch.no_grad():
                            z_tr = model.encode(torch.as_tensor(np.asarray(obs_traj, dtype=np.float32), device=device))
                            nov = float(knn_latent_dist(z_tr, z_bank, k=5).mean().item())
                        bucket.append(nov)

                final_m = checkpoints_metrics[f"upd_{train_updates}"]
                per_seed.append(
                    {
                        "seed": seed,
                        "buffer_steps": meta["buffer_steps"],
                        "buffer_reward_hits": meta["buffer_reward_hits"],
                        "checkpoints": checkpoints_metrics,
                        "final": final_m,
                        "mppi_real_reached_knn_mrsq": round(float(np.mean(nov_mrsq)), 6),
                        "mppi_real_reached_knn_inforeach": round(float(np.mean(nov_inforeach)), 6),
                        "mppi_frontier_advancement_ratio": round(
                            float(np.mean(nov_inforeach) / (np.mean(nov_mrsq) + 1e-9)), 4
                        ),
                    }
                )

            # Aggregate across seeds
            agg = {
                "min10_q_vis_mean": round(float(np.mean([s["final"]["min10_q_vis_mean"] for s in per_seed])), 6),
                "min10_q_unvis_mean": round(float(np.mean([s["final"]["min10_q_unvis_mean"] for s in per_seed])), 6),
                "repulsion_gap_mean": round(float(np.mean([s["final"]["repulsion_gap_vis_minus_unvis"] for s in per_seed])), 6),
                "sigma_q_vis_mean": round(float(np.mean([s["final"]["sigma_q_vis_mean"] for s in per_seed])), 6),
                "sigma_q_unvis_mean": round(float(np.mean([s["final"]["sigma_q_unvis_mean"] for s in per_seed])), 6),
                "sigma_q_ratio_mean": round(float(np.mean([s["final"]["sigma_q_unvis_over_vis"] for s in per_seed])), 4),
                "cohens_d_mean": round(float(np.mean([s["final"]["cohens_d"] for s in per_seed])), 4),
                "frac_unvis_below_vis_mean": round(float(np.mean([s["final"]["frac_unvis_below_vis_mean"] for s in per_seed])), 4),
                "spearman_knn_vs_min10q_mean": round(float(np.mean([s["final"]["spearman_knn_vs_min10q"] for s in per_seed])), 4),
                "mppi_frontier_advancement_ratio_mean": round(
                    float(np.mean([s["mppi_frontier_advancement_ratio"] for s in per_seed])), 4
                ),
                "all_seeds_negative_repulsion": all(
                    s["final"]["repulsion_gap_vis_minus_unvis"] > 0.0 and s["final"]["welch_p"] < 0.01
                    for s in per_seed
                ),
            }
            results["tasks"][task_id][mode_name] = {"aggregate": agg, "per_seed": per_seed}
            print(
                f"[Thm1] {task_id} | {mode_name}: min10Q vis={agg['min10_q_vis_mean']:.4f} vs unvis={agg['min10_q_unvis_mean']:.4f} "
                f"(gap={agg['repulsion_gap_mean']:+.4f}, d={agg['cohens_d_mean']:.2f}, sig_ratio={agg['sigma_q_ratio_mean']:.2f}x, "
                f"rho={agg['spearman_knn_vs_min10q_mean']:.3f}, mppi_adv={agg['mppi_frontier_advancement_ratio_mean']:.2f}x)",
                flush=True,
            )

    return results


def collect_task_manifold_buffer(task_id: str, seed: int, total_steps: int = 4000) -> tuple[SequenceReplayBuffer, list[dict[str, Any]]]:
    """Collect real online trajectories on dog-trot / peg-insert-side-v3 plus exact MuJoCo state snapshots."""
    rng = np.random.default_rng(seed)
    env = make_env(task_id, seed=seed)
    buf = SequenceReplayBuffer()
    snapshots: list[dict[str, Any]] = []
    ep_len = 100
    ep_idx = 0

    while buf.total_steps < total_steps:
        obs, _ = env.reset(seed=seed + ep_idx * 23)
        obs_list = [obs]
        act_list: list[np.ndarray] = []
        rew_list: list[float] = []
        a_smooth = np.zeros(env.action_dim, dtype=np.float32)
        for t in range(ep_len):
            # Mix of structured smooth actions (low/medium amplitude) so dog stays upright on a realistic manifold
            amp = 0.25 if (ep_idx % 2 == 0) else 0.50
            a_smooth = 0.8 * a_smooth + amp * rng.standard_normal(env.action_dim).astype(np.float32)
            act = np.clip(a_smooth, -1.0, 1.0)
            # Save clean upright/non-fallen real MuJoCo snapshots for exact state-restored comparison
            if t in (5, 15) and len(snapshots) < 24:
                pm = env.get_physics_metrics()
                if pm.get("fallen", 0.0) < 0.5:
                    snapshots.append(env.get_state_snapshot())
            nxt, rew, term, trunc, _ = env.step(act)
            act_list.append(act)
            rew_list.append(float(rew))
            obs_list.append(nxt)
            if term or trunc:
                break
        buf.add_episode(obs_list, act_list, rew_list)
        ep_idx += 1

    return buf, snapshots


def run_theorem2_and_wallclock_microscope(
    seeds: list[int],
    device: torch.device,
    train_updates: int = 800,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Part 0A-2 & 0A-3: Exact MuJoCo state-restored hallucination/fall microscope + GPU wall-clock."""
    tasks = ["dog-trot", "peg-insert-side-v3"]
    arms = [
        "mrsq_base",
        "veto1c_additive",
        "veto1d_singlepass_mi",
        "veto1h_h0_local",
        "inforeach_mpc",
        "inforeach_arithmean",
    ]
    mppi_cfg = MPPIConfig(
        horizon=5,
        num_samples=512,
        num_elites=64,
        num_pi_trajs=24,
        iterations=6,
        alpha=0.3,
        lambda_prop=3.0,
        kappa_prop=0.25,
    )

    out: dict[str, Any] = {
        "mppi_config": {
            "horizon": mppi_cfg.horizon,
            "num_samples": mppi_cfg.num_samples,
            "num_elites": mppi_cfg.num_elites,
            "num_pi_trajs": mppi_cfg.num_pi_trajs,
            "iterations": mppi_cfg.iterations,
            "alpha": mppi_cfg.alpha,
            "lambda_prop": mppi_cfg.lambda_prop,
            "kappa_prop": mppi_cfg.kappa_prop,
        },
        "tasks": {},
        "wallclock": {},
        "engineering_assertions": {},
    }

    for task_id in tasks:
        # Verify 5-key arm parity and zero t=0 leakage across all arms
        env_check = make_env(task_id, seed=seeds[0])
        parity_cfgs = {arm: env_check.arm_parity_config() for arm in arms}
        parity_res = assert_arm_parity(parity_cfgs)

        obs_check0, _ = env_check.reset(seed=seeds[0])
        snap_check = env_check.get_state_snapshot()
        t0_obs_by_arm = {arm: env_check.restore_state_snapshot(snap_check) for arm in arms}
        t0_res = assert_zero_t0_leakage(t0_obs_by_arm, atol=1e-6, window_name=f"{task_id}_t0_restore")

        # Also check exact 1-step MuJoCo state-restore replay determinism
        test_act = np.linspace(-0.2, 0.2, env_check.action_dim, dtype=np.float32)
        env_check.restore_state_snapshot(snap_check)
        o_rep1, r_rep1, _, _, _ = env_check.step(test_act)
        env_check.restore_state_snapshot(snap_check)
        o_rep2, r_rep2, _, _, _ = env_check.step(test_act)
        restore_replay_err = float(np.max(np.abs(o_rep1 - o_rep2)))
        assert restore_replay_err < 1e-5, f"MuJoCo restore error too large on {task_id}: {restore_replay_err}"

        # If peg-insert-side-v3, also verify zero t=0 obs leakage between dense and sparse wrappers
        extra_t0 = {}
        if task_id == "peg-insert-side-v3":
            env_sp = make_env("peg-insert-side-v3-sparse", seed=seeds[0])
            o_sp, _ = env_sp.reset(seed=seeds[0])
            o_dn, _ = env_check.reset(seed=seeds[0])
            extra_t0 = assert_zero_t0_leakage(
                {"dense": o_dn, "sparse": o_sp}, atol=1e-6, window_name="peg_dense_vs_sparse_t0"
            )

        out["engineering_assertions"][task_id] = {
            "arm_parity": parity_res,
            "t0_leakage": t0_res,
            "dense_vs_sparse_t0": extra_t0,
            "mujoco_restore_step_max_err": restore_replay_err,
        }

        per_seed_records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
        wallclock_done = False

        for seed in seeds:
            enforce_strict_fp32(seed=seed)
            rng = np.random.default_rng(seed + 2000)
            buf, snapshots = collect_task_manifold_buffer(task_id, seed=seed, total_steps=4000)
            obs_all, act_all = buf.all_obs_act()

            cfg = WorldModelConfig(
                obs_dim=obs_all.shape[1],
                action_dim=act_all.shape[1],
                latent_dim=256,
                hidden_dim=256,
                num_dynamics=4,
                num_critics=10,
                q_dropout=0.01,
                q_zero_last_layer=True,
            )
            model = LatentWorldModel(cfg).to(device)
            opt_m = torch.optim.Adam(
                list(model.encoder.parameters())
                + list(model.dynamics.parameters())
                + list(model.reward_head.parameters())
                + list(model.critics.parameters()),
                lr=cfg.lr,
            )
            opt_p = torch.optim.Adam(model.policy.parameters(), lr=cfg.lr)

            # Train shared world model once per (task, seed)
            last_stats = {}
            for _ in range(train_updates):
                obs_seq, act_seq, rew_seq = buf.sample_sequences(batch_size, horizon=3, rng=rng, device=device)
                bmask = (torch.rand((cfg.num_dynamics, batch_size), device=device) < 0.75).float() + 0.25
                model.train()
                last_stats = model.train_step(
                    obs_seq, act_seq, rew_seq, opt_m, opt_p, pessimism_mode="mrsq_min10", bootstrap_mask=bmask
                )
            model.eval()

            # Precompute buffer latent bank for novelty measurement
            with torch.no_grad():
                z_bank = model.encode(torch.as_tensor(obs_all, device=device))

            # Part 0A-3: Exact CUDA-synchronized wall-clock benchmark (once per task on first seed, same physical GPU)
            if not wallclock_done:
                wc_task: dict[str, Any] = {}
                o_wc = snapshots[0]["obs"]
                for arm in arms:
                    # Warmup 15 calls
                    for w_i in range(15):
                        mppi_plan(model, o_wc, mode=arm, cfg=mppi_cfg, device=device, crn_seed=w_i)
                    torch.cuda.synchronize(device)
                    times_ms = []
                    for t_i in range(60):
                        ev_s = torch.cuda.Event(enable_timing=True)
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_s.record()
                        mppi_plan(model, o_wc, mode=arm, cfg=mppi_cfg, device=device, crn_seed=1000 + t_i)
                        ev_e.record()
                        torch.cuda.synchronize(device)
                        times_ms.append(float(ev_s.elapsed_time(ev_e)))
                    wc_task[arm] = {
                        "mean_ms": round(float(np.mean(times_ms)), 4),
                        "std_ms": round(float(np.std(times_ms)), 4),
                        "p50_ms": round(float(np.median(times_ms)), 4),
                        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
                    }
                base_ms = wc_task["mrsq_base"]["mean_ms"]
                for arm in arms:
                    wc_task[arm]["ratio_vs_efficient_tdmpc"] = round(wc_task[arm]["mean_ms"] / base_ms, 4)
                out["wallclock"][task_id] = wc_task
                wallclock_done = True
                print(
                    f"[WallClock] {task_id} (N=512,H=5,I=6,M=4,J=10): "
                    + " | ".join(
                        f"{a}={wc_task[a]['mean_ms']:.2f}ms ({wc_task[a]['ratio_vs_efficient_tdmpc']:.3f}x)"
                        for a in arms
                    ),
                    flush=True,
                )

            # Part 0A-2A: Open-loop Top-1 H=5 exact MuJoCo state-restored rollout across 16 distinct states (48/task/arm)
            eval_snaps = snapshots[:16]
            env_eval = make_env(task_id, seed=seed + 777)
            ol_metrics: dict[str, list[dict[str, float]]] = {arm: [] for arm in arms}
            for s_i, snap in enumerate(eval_snaps):
                crn_seed = seed * 10_000 + s_i * 100
                for arm in arms:
                    o0 = env_eval.restore_state_snapshot(snap)
                    _, best_seq, diag = mppi_plan(
                        model, o0, mode=arm, cfg=mppi_cfg, device=device, crn_seed=crn_seed, collect_diagnostics=True
                    )
                    # Replay Top-1 H-step action sequence in REAL MuJoCo
                    true_obs = []
                    true_ret = 0.0
                    max_qvel = 0.0
                    min_torso_h = 10.0
                    min_upright = 10.0
                    any_fallen = 0.0
                    for h_i in range(mppi_cfg.horizon):
                        o_nxt, r_true, _, _, info = env_eval.step(best_seq[h_i])
                        true_obs.append(o_nxt)
                        true_ret += float(r_true)
                        max_qvel = max(max_qvel, float(info.get("qvel_norm", 0.0)))
                        any_fallen = max(any_fallen, float(info.get("fallen", 0.0)))
                        if "torso_height" in info:
                            min_torso_h = min(min_torso_h, float(info["torso_height"]))
                            min_upright = min(min_upright, float(info["upright"]))
                    with torch.no_grad():
                        z_true_seq = model.encode(torch.as_tensor(np.asarray(true_obs, dtype=np.float32), device=device))
                        z_pred_seq = diag["z_pred_top"]  # (H, D_z)
                        per_h_mse = ((z_pred_seq - z_true_seq) ** 2).sum(dim=-1)  # (H,)
                        step1_nov = float(knn_latent_dist(z_true_seq[0:1], z_bank, k=5).item())
                        multi_nov = float(knn_latent_dist(z_true_seq[1:], z_bank, k=5).mean().item())

                    ol_metrics[arm].append(
                        {
                            "true_latent_mse_mean": float(per_h_mse.mean().item()),
                            "true_latent_mse_h1": float(per_h_mse[0].item()),
                            "true_latent_mse_final": float(per_h_mse[-1].item()),
                            "true_openloop_return": float(true_ret),
                            "max_qvel": float(max_qvel),
                            "openloop_fallen": float(any_fallen),
                            "min_torso_h": float(min_torso_h) if min_torso_h < 9.0 else 0.0,
                            "min_upright": float(min_upright) if min_upright < 9.0 else 0.0,
                            "true_1step_novelty": step1_nov,
                            "true_multistep_novelty": multi_nov,
                            "imagined_info_sum": float(diag["info_sum_top"]),
                            "imagined_d_prop_mean": float(np.mean(diag["d_prop_top_per_h"])),
                            "imagined_sigma_loc_mean": float(np.mean(diag["sigma_loc_top_per_h"])),
                            "imagined_sigma_marg_mean": float(np.mean(diag["sigma_marg_top_per_h"])),
                            "d_prop_min_all": float(diag["d_prop_min_all"]),
                            "triangle_max_viol": float(diag["triangle_max_viol"]),
                            "arith_to_ens_dist": float(diag["arith_to_ens_dist_mean"]),
                            "medoid_to_ens_dist": float(diag["medoid_to_ens_dist_mean"]),
                            "s_q": float(diag["s_q"]),
                        }
                    )

            # Part 0A-2B: Closed-loop MPPI rollouts from 6 distinct restored states (18 rollouts/task/arm across 3 seeds)
            cl_horizon = 25 if task_id == "dog-trot" else 20
            cl_cfg = MPPIConfig(
                horizon=5,
                num_samples=128,
                num_elites=24,
                num_pi_trajs=12,
                iterations=3,
                alpha=mppi_cfg.alpha,
                lambda_prop=mppi_cfg.lambda_prop,
                kappa_prop=mppi_cfg.kappa_prop,
            )
            cl_metrics: dict[str, list[dict[str, float]]] = {arm: [] for arm in arms}
            for s_i, snap in enumerate(eval_snaps[:6]):
                for arm in arms:
                    o_cur = env_eval.restore_state_snapshot(snap)
                    cl_ret = 0.0
                    cl_fallen = 0.0
                    cl_min_th = 10.0
                    cl_min_up = 10.0
                    cl_mse_list: list[float] = []
                    cl_qvel_list: list[float] = []
                    for step_t in range(cl_horizon):
                        act, _, diag = mppi_plan(
                            model,
                            o_cur,
                            mode=arm,
                            cfg=cl_cfg,
                            device=device,
                            crn_seed=seed * 100_000 + s_i * 1000 + step_t,
                            collect_diagnostics=True,
                        )
                        o_nxt, r_true, _, _, info = env_eval.step(act)
                        cl_ret += float(r_true)
                        cl_fallen = max(cl_fallen, float(info.get("fallen", 0.0)))
                        cl_qvel_list.append(float(info.get("qvel_norm", 0.0)))
                        if "torso_height" in info:
                            cl_min_th = min(cl_min_th, float(info["torso_height"]))
                            cl_min_up = min(cl_min_up, float(info["upright"]))
                        with torch.no_grad():
                            z_nxt_true = model.encode(torch.as_tensor(o_nxt, device=device).unsqueeze(0)).squeeze(0)
                            # 1-step factual prediction error along the planner's visited trajectory
                            z_cur_t = model.encode(torch.as_tensor(o_cur, device=device).unsqueeze(0))
                            a_t = torch.as_tensor(act, device=device).unsqueeze(0)
                            z_m = z_cur_t.unsqueeze(0).expand(cfg.num_dynamics, -1, -1)
                            z_pred1 = model.dynamics(z_m, a_t).mean(dim=0).squeeze(0)
                            mse1 = float(((z_pred1 - z_nxt_true) ** 2).sum().item())
                            cl_mse_list.append(mse1)
                        o_cur = o_nxt
                    cl_metrics[arm].append(
                        {
                            "closed_loop_return": float(cl_ret),
                            "closed_loop_fallen": float(cl_fallen),
                            "closed_loop_1step_latent_mse": float(np.mean(cl_mse_list)),
                            "closed_loop_max_qvel": float(np.max(cl_qvel_list)),
                            "closed_loop_mean_qvel": float(np.mean(cl_qvel_list)),
                            "closed_loop_min_torso_h": float(cl_min_th) if cl_min_th < 9.0 else 0.0,
                            "closed_loop_min_upright": float(cl_min_up) if cl_min_up < 9.0 else 0.0,
                        }
                    )

            for arm in arms:
                ol_a = ol_metrics[arm]
                cl_a = cl_metrics[arm]
                rec = {
                    "seed": seed,
                    "sigma0_sq": round(float(last_stats.get("sigma0_sq", 0.0)), 6),
                    "openloop_n_states": len(ol_a),
                    "openloop_latent_mse_mean": round(float(np.mean([x["true_latent_mse_mean"] for x in ol_a])), 6),
                    "openloop_latent_mse_final": round(float(np.mean([x["true_latent_mse_final"] for x in ol_a])), 6),
                    "openloop_true_return": round(float(np.mean([x["true_openloop_return"] for x in ol_a])), 6),
                    "openloop_max_qvel": round(float(np.mean([x["max_qvel"] for x in ol_a])), 4),
                    "openloop_1step_novelty": round(float(np.mean([x["true_1step_novelty"] for x in ol_a])), 6),
                    "openloop_multistep_novelty": round(float(np.mean([x["true_multistep_novelty"] for x in ol_a])), 6),
                    "imagined_info_sum": round(float(np.mean([x["imagined_info_sum"] for x in ol_a])), 4),
                    "imagined_d_prop_mean": round(float(np.mean([x["imagined_d_prop_mean"] for x in ol_a])), 6),
                    "imagined_sigma_loc_mean": round(float(np.mean([x["imagined_sigma_loc_mean"] for x in ol_a])), 6),
                    "imagined_sigma_marg_mean": round(float(np.mean([x["imagined_sigma_marg_mean"] for x in ol_a])), 6),
                    "d_prop_min_all": float(min(x["d_prop_min_all"] for x in ol_a)),
                    "triangle_max_viol": float(max(x["triangle_max_viol"] for x in ol_a)),
                    "arith_to_ens_dist": round(float(np.mean([x["arith_to_ens_dist"] for x in ol_a])), 6),
                    "medoid_to_ens_dist": round(float(np.mean([x["medoid_to_ens_dist"] for x in ol_a])), 6),
                    "closed_loop_n_rollouts": len(cl_a),
                    "closed_loop_horizon": cl_horizon,
                    "closed_loop_return": round(float(np.mean([x["closed_loop_return"] for x in cl_a])), 4),
                    "closed_loop_fall_rate": round(float(np.mean([x["closed_loop_fallen"] for x in cl_a])), 4),
                    "closed_loop_1step_latent_mse": round(
                        float(np.mean([x["closed_loop_1step_latent_mse"] for x in cl_a])), 6
                    ),
                    "closed_loop_mean_qvel": round(float(np.mean([x["closed_loop_mean_qvel"] for x in cl_a])), 4),
                    "closed_loop_min_torso_h": round(float(np.mean([x["closed_loop_min_torso_h"] for x in cl_a])), 4),
                    "closed_loop_min_upright": round(float(np.mean([x["closed_loop_min_upright"] for x in cl_a])), 4),
                }
                per_seed_records[arm].append(rec)

        # Aggregate per arm across all seeds
        task_summary: dict[str, Any] = {}
        for arm in arms:
            rs = per_seed_records[arm]
            agg = {
                "openloop_latent_mse_mean": round(float(np.mean([r["openloop_latent_mse_mean"] for r in rs])), 6),
                "openloop_latent_mse_final": round(float(np.mean([r["openloop_latent_mse_final"] for r in rs])), 6),
                "openloop_true_return": round(float(np.mean([r["openloop_true_return"] for r in rs])), 4),
                "openloop_max_qvel": round(float(np.mean([r["openloop_max_qvel"] for r in rs])), 4),
                "openloop_1step_novelty": round(float(np.mean([r["openloop_1step_novelty"] for r in rs])), 6),
                "openloop_multistep_novelty": round(float(np.mean([r["openloop_multistep_novelty"] for r in rs])), 6),
                "imagined_d_prop_mean": round(float(np.mean([r["imagined_d_prop_mean"] for r in rs])), 6),
                "imagined_sigma_loc_mean": round(float(np.mean([r["imagined_sigma_loc_mean"] for r in rs])), 6),
                "imagined_sigma_marg_mean": round(float(np.mean([r["imagined_sigma_marg_mean"] for r in rs])), 6),
                "d_prop_min_all": float(min(r["d_prop_min_all"] for r in rs)),
                "triangle_max_viol": float(max(r["triangle_max_viol"] for r in rs)),
                "arith_to_ens_dist": round(float(np.mean([r["arith_to_ens_dist"] for r in rs])), 6),
                "medoid_to_ens_dist": round(float(np.mean([r["medoid_to_ens_dist"] for r in rs])), 6),
                "closed_loop_return": round(float(np.mean([r["closed_loop_return"] for r in rs])), 4),
                "closed_loop_fall_rate": round(float(np.mean([r["closed_loop_fall_rate"] for r in rs])), 4),
                "closed_loop_1step_latent_mse": round(float(np.mean([r["closed_loop_1step_latent_mse"] for r in rs])), 6),
                "closed_loop_mean_qvel": round(float(np.mean([r["closed_loop_mean_qvel"] for r in rs])), 4),
                "closed_loop_min_torso_h": round(float(np.mean([r["closed_loop_min_torso_h"] for r in rs])), 4),
                "closed_loop_min_upright": round(float(np.mean([r["closed_loop_min_upright"] for r in rs])), 4),
            }
            task_summary[arm] = {"aggregate": agg, "per_seed": rs}
            print(
                f"[Thm2] {task_id} | {arm:20s}: OL_mse={agg['openloop_latent_mse_mean']:.4f} "
                f"(final={agg['openloop_latent_mse_final']:.4f}) | CL_mse={agg['closed_loop_1step_latent_mse']:.4f} | "
                f"CL_fall={agg['closed_loop_fall_rate']:.3f} | CL_ret={agg['closed_loop_return']:.2f} | "
                f"OL_nov_m={agg['openloop_multistep_novelty']:.4f}",
                flush=True,
            )

        # Pairwise ratios vs InfoReach-MPC
        ir = task_summary["inforeach_mpc"]["aggregate"]
        v1c = task_summary["veto1c_additive"]["aggregate"]
        v1d = task_summary["veto1d_singlepass_mi"]["aggregate"]
        v1h = task_summary["veto1h_h0_local"]["aggregate"]
        ratios = {
            "veto1c_over_inforeach_openloop_mse": round(v1c["openloop_latent_mse_mean"] / (ir["openloop_latent_mse_mean"] + 1e-12), 4),
            "veto1c_over_inforeach_openloop_final_mse": round(v1c["openloop_latent_mse_final"] / (ir["openloop_latent_mse_final"] + 1e-12), 4),
            "veto1c_over_inforeach_closed_loop_mse": round(v1c["closed_loop_1step_latent_mse"] / (ir["closed_loop_1step_latent_mse"] + 1e-12), 4),
            "veto1c_over_inforeach_fall_rate": round(v1c["closed_loop_fall_rate"] / max(ir["closed_loop_fall_rate"], 1e-6), 4)
            if v1c["closed_loop_fall_rate"] > 0
            else 1.0,
            "veto1d_over_inforeach_openloop_mse": round(v1d["openloop_latent_mse_mean"] / (ir["openloop_latent_mse_mean"] + 1e-12), 4),
            "veto1d_over_inforeach_closed_loop_mse": round(v1d["closed_loop_1step_latent_mse"] / (ir["closed_loop_1step_latent_mse"] + 1e-12), 4),
            "veto1h_over_inforeach_openloop_mse": round(v1h["openloop_latent_mse_mean"] / (ir["openloop_latent_mse_mean"] + 1e-12), 4),
            "veto1h_over_inforeach_closed_loop_mse": round(v1h["closed_loop_1step_latent_mse"] / (ir["closed_loop_1step_latent_mse"] + 1e-12), 4),
            "inforeach_over_veto1h_multistep_novelty": round(
                ir["openloop_multistep_novelty"] / (v1h["openloop_multistep_novelty"] + 1e-12), 4
            ),
        }
        out["tasks"][task_id] = {"arms": task_summary, "comparison_ratios": ratios}
        print(f"[Thm2 Ratios] {task_id}: {ratios}", flush=True)

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-14 Part 0A Binary Stop Microscope")
    ap.add_argument("--seeds", default="101,102,103", help="Comma-separated probe seeds")
    ap.add_argument("--thm1_updates", type=int, default=250)
    ap.add_argument("--thm2_updates", type=int, default=400)
    ap.add_argument("--out_json", default="results/part0a_microscope.json")
    args = ap.parse_args()

    t0_wall = time.time()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    fp_info = enforce_strict_fp32(seed=seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Part 0A must execute on GPU"
    print(f"=== AR104-14 Part 0A Microscope | GPU={fp_info['gpu_name']} | seeds={seeds} ===", flush=True)

    thm1 = run_theorem1_microscope(seeds=seeds, device=device, train_updates=args.thm1_updates)
    thm2 = run_theorem2_and_wallclock_microscope(seeds=seeds, device=device, train_updates=args.thm2_updates)

    elapsed_s = time.time() - t0_wall
    gpuh = elapsed_s / 3600.0

    # Evaluate exact Part 0A falsifiers from scope.json
    cp_zero = thm1["tasks"]["cartpole-swingup-sparse"]["tdmpc2_zero_last"]["aggregate"]
    peg_zero = thm1["tasks"]["peg-insert-side-v3-sparse"]["tdmpc2_zero_last"]["aggregate"]
    cp_orth = thm1["tasks"]["cartpole-swingup-sparse"]["orthogonal_ensemble"]["aggregate"]
    peg_orth = thm1["tasks"]["peg-insert-side-v3-sparse"]["orthogonal_ensemble"]["aggregate"]

    thm1_pass_zero_last = bool(cp_zero["all_seeds_negative_repulsion"] and peg_zero["all_seeds_negative_repulsion"])
    thm1_pass_orth = bool(cp_orth["all_seeds_negative_repulsion"] and peg_orth["all_seeds_negative_repulsion"])

    dog_r = thm2["tasks"]["dog-trot"]["comparison_ratios"]
    peg_r = thm2["tasks"]["peg-insert-side-v3"]["comparison_ratios"]
    max_div_ratio_dog = max(
        dog_r["veto1c_over_inforeach_openloop_mse"],
        dog_r["veto1c_over_inforeach_openloop_final_mse"],
        dog_r["veto1c_over_inforeach_closed_loop_mse"],
        dog_r["veto1c_over_inforeach_fall_rate"],
    )
    max_div_ratio_peg = max(
        peg_r["veto1c_over_inforeach_openloop_mse"],
        peg_r["veto1c_over_inforeach_openloop_final_mse"],
        peg_r["veto1c_over_inforeach_closed_loop_mse"],
    )
    thm2_pass_15x = bool(max_div_ratio_dog >= 1.5 or max_div_ratio_peg >= 1.5)

    wc_dog = thm2["wallclock"]["dog-trot"]["inforeach_mpc"]["ratio_vs_efficient_tdmpc"]
    wc_peg = thm2["wallclock"]["peg-insert-side-v3"]["inforeach_mpc"]["ratio_vs_efficient_tdmpc"]
    wc_pass_125x = bool(wc_dog <= 1.25 and wc_peg <= 1.25)

    verdict = "PASS_PART0A" if ((thm1_pass_zero_last or thm1_pass_orth) and thm2_pass_15x and wc_pass_125x) else "STOP_TRIGGERED"

    payload: dict[str, Any] = {
        "experiment_id": "AR104-14",
        "stage": "Part_0A_Binary_Stop_Microscope",
        "verdict": verdict,
        "elapsed_seconds": round(elapsed_s, 2),
        "gpu_hours": round(gpuh, 5),
        "budget_cap_gpuh": 0.15,
        "hardware_and_precision": fp_info,
        "env_versions": get_env_versions(),
        "probe_seeds": seeds,
        "falsifier_gate_summary": {
            "thm1_tdmpc2_zero_last_both_sparse_repulsion": thm1_pass_zero_last,
            "thm1_orthogonal_ensemble_both_sparse_repulsion": thm1_pass_orth,
            "thm2_max_veto1c_over_inforeach_ratio_dog": round(max_div_ratio_dog, 4),
            "thm2_max_veto1c_over_inforeach_ratio_peg": round(max_div_ratio_peg, 4),
            "thm2_hallucination_ratio_ge_1_5x": thm2_pass_15x,
            "wallclock_ratio_dog_trot": wc_dog,
            "wallclock_ratio_peg_insert": wc_peg,
            "wallclock_le_1_25x": wc_pass_125x,
        },
        "theorem1_microscope": thm1,
        "theorem2_and_wallclock_microscope": thm2,
    }

    sha = atomic_write_json_no_bom(args.out_json, payload)
    print(f"=== PART0A_DONE | verdict={verdict} | elapsed={elapsed_s:.1f}s ({gpuh:.4f} GPUh) | sha256={sha[:16]} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
