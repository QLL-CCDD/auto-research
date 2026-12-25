#!/usr/bin/env python3
"""Stage-0a Part 1 & Stage-0b Prototype Duel on MetaWorld (P0 Blind-Review Revised).

Strict compliance with G4-G12, G20, G35, and all 4 blind-review P0 directives:
  1. Faithful HiRE (Veto0e_HiRE_Faithful): B+ = G+, B- = ONLY G_fail_term (§4.2 of 2609.27068v1).
  2. Mandatory Veto-1a Steelman: Veto0b (50/50 Stratified) + 10-line Terminal BCE Classifier.
  3. Uniform sigma_d ScaleNorm across ALL quasimetric arms (computed purely on D_succ).
  4. Drops Soft-min; uses Pessimistic UCB d_pess = mu_d + beta_unc*|d1-d2| + hard min_g, plus
     bounded low-margin terminal push + forward failure-absorption risk.
  5. Mandatory 5-minute anti-0%-floor health check (--stage health) BEFORE full matrix; supports
     RLPD-style online replay demo mixing (--rlpd-demo-frac, identical across ALL arms incl. Sparse_SAC)
     if pure online SAC floors at 0%.
  6. Explicit PBRS-only absorbing-terminal assertion: Phi(s_done)=0 and done=1.0 ONLY on true success;
     timeout truncation NEVER zeros Phi(s_next) and keeps done=0.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import tier1_harness as th  # noqa: E402
from experiments.remote_20261225_AR106_02_sc_qrm.qrm_core import (  # noqa: E402
    HiRERewardModel,
    QRMTrainConfig,
    QuasimetricPotential,
    ReplayBuffer,
    SACAgent,
    StratifiedPlusTermBCEPotential,
    build_goal_bank,
    calibrate_sigma_d,
    enforce_fp32_strict,
    train_quasimetric_arm,
)


# ---------------------------------------------------------------------------
# 1. MetaWorld Environment Wrapper + PBRS Absorbing-Terminal Assertion (P0-3)
# ---------------------------------------------------------------------------
def _resolve_metaworld_env_name(task_base: str) -> tuple[Any, str]:
    import metaworld

    for suffix in ("-v3", "-v2", ""):
        cand = f"{task_base}{suffix}"
        try:
            mt1 = metaworld.MT1(cand, seed=42)
            return mt1, cand
        except Exception:
            continue
    raise RuntimeError(f"Could not instantiate MetaWorld MT1 for task_base={task_base}")


class MetaWorldSingleTaskEnv:
    def __init__(self, task_base: str, max_steps: int = 200, task_index: int = 0):
        mt1, resolved_name = _resolve_metaworld_env_name(task_base)
        self.task_base = task_base
        self.resolved_name = resolved_name
        self.mt1 = mt1
        self.max_steps = int(max_steps)
        self.tasks = list(mt1.train_tasks)
        self.env = mt1.train_classes[resolved_name]()
        self.task_index = int(task_index) % len(self.tasks)
        self.env.set_task(self.tasks[self.task_index])
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.act_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.control_hz = 12.5
        self._steps = 0

    def reset(self, seed: int | None = None, task_idx: int | None = None) -> np.ndarray:
        if task_idx is not None:
            self.env.set_task(self.tasks[int(task_idx) % len(self.tasks)])
        else:
            self.env.set_task(self.tasks[self.task_index])
        self._steps = 0
        try:
            out = self.env.reset(seed=seed)
        except TypeError:
            if seed is not None:
                np.random.seed(seed)
            out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        return np.asarray(obs, dtype=np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        out = self.env.step(act)
        if len(out) == 5:
            obs, rew, terminated, truncated, info = out
        else:
            obs, rew, done, info = out
            terminated, truncated = False, bool(done)
        self._steps += 1
        if self._steps >= self.max_steps:
            truncated = True
        success = bool(float(info.get("success", 0.0)) > 0.5)
        info_out = {"success": success, "dense_reward": float(rew)}
        return np.asarray(obs, dtype=np.float32), float(rew), bool(terminated), bool(truncated), info_out


def compute_pbrs_step(
    phi_cur: float,
    phi_next_raw: float,
    success: bool,
    truncated: bool,
    gamma: float,
    pbrs_scale: float,
) -> tuple[float, float, float]:
    """P0-3 verified PBRS transition:
      - True absorbing success: Phi(s_done) = 0.0 and done_bootstrap = 1.0
      - Timeout truncation (not success): Phi(s_next) NOT zeroed, done_bootstrap = 0.0
      - Ordinary step: Phi(s_next) = phi_next_raw, done_bootstrap = 0.0
    Returns (r_pbrs, done_bootstrap, phi_next_used).
    """
    if success:
        phi_next_used = 0.0
        done_bootstrap = 1.0
    else:
        phi_next_used = float(phi_next_raw)
        done_bootstrap = 0.0
    r_pbrs = float(pbrs_scale * (gamma * phi_next_used - phi_cur))
    return r_pbrs, done_bootstrap, phi_next_used


def assert_pbrs_absorbing_terminal() -> dict[str, Any]:
    """Explicit unit assertion verifying P0-3 PBRS absorbing-terminal vs timeout-truncation semantics."""
    r_succ, d_succ, p_succ = compute_pbrs_step(-2.0, -0.3, success=True, truncated=False, gamma=0.99, pbrs_scale=1.0)
    assert abs(p_succ - 0.0) < 1e-8 and d_succ == 1.0 and abs(r_succ - 2.0) < 1e-6
    r_to, d_to, p_to = compute_pbrs_step(-2.0, -1.9, success=False, truncated=True, gamma=0.99, pbrs_scale=1.0)
    assert abs(p_to - (-1.9)) < 1e-8 and d_to == 0.0 and abs(r_to - (0.99 * (-1.9) - (-2.0))) < 1e-6
    return {"pbrs_absorbing_terminal_verified": True, "success_done_phi": p_succ, "timeout_trunc_done_bootstrap": d_to}


def _get_scripted_policy(task_base: str) -> Any:
    mapping = {
        "peg-insert-side": [
            ("metaworld.policies.sawyer_peg_insertion_side_v2_policy", "SawyerPegInsertionSideV2Policy"),
            ("metaworld.policies.sawyer_peg_insertion_side_v3_policy", "SawyerPegInsertionSideV3Policy"),
        ],
        "bin-picking": [
            ("metaworld.policies.sawyer_bin_picking_v2_policy", "SawyerBinPickingV2Policy"),
            ("metaworld.policies.sawyer_bin_picking_v3_policy", "SawyerBinPickingV3Policy"),
        ],
        "door-open": [
            ("metaworld.policies.sawyer_door_open_v2_policy", "SawyerDoorOpenV2Policy"),
            ("metaworld.policies.sawyer_door_open_v3_policy", "SawyerDoorOpenV3Policy"),
        ],
        "drawer-open": [
            ("metaworld.policies.sawyer_drawer_open_v2_policy", "SawyerDrawerOpenV2Policy"),
            ("metaworld.policies.sawyer_drawer_open_v3_policy", "SawyerDrawerOpenV3Policy"),
        ],
        "pick-place": [
            ("metaworld.policies.sawyer_pick_place_v2_policy", "SawyerPickPlaceV2Policy"),
            ("metaworld.policies.sawyer_pick_place_v3_policy", "SawyerPickPlaceV3Policy"),
        ],
    }
    if task_base not in mapping:
        raise ValueError(f"No scripted policy registered for {task_base}")
    import importlib
    last_err = None
    for mod_name, cls_name in mapping[task_base]:
        try:
            mod = importlib.import_module(mod_name)
            return getattr(mod, cls_name)()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not load scripted policy for {task_base}: {last_err}")


def _fingerprint_obs(obs: np.ndarray) -> str:
    arr = np.round(np.asarray(obs, dtype=np.float32), 6)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


# ---------------------------------------------------------------------------
# 2. Real Trajectory Collection (Official Closed-Loop Demos + Real Suboptimal SAC Failures)
# ---------------------------------------------------------------------------
def collect_or_load_real_dataset(
    task_base: str,
    cache_dir: Path,
    n_succ_train: int = 5,
    max_k: int = 50,
    n_succ_eval: int = 15,
    n_fail_eval: int = 40,
    max_steps: int = 200,
    subopt_sac_steps: int = 40000,
    n_task_variants: int = 10,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{task_base}_real_trajs_N{n_succ_train}_K{max_k}_V{n_task_variants}.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        return {
            "succ_train": [np.asarray(x, dtype=np.float32) for x in data["succ_train"]],
            "succ_train_actions": [np.asarray(x, dtype=np.float32) for x in data["succ_train_actions"]],
            "succ_train_flags": [np.asarray(x, dtype=np.bool_) for x in data["succ_train_flags"]] if "succ_train_flags" in data else None,
            "fail_train": [np.asarray(x, dtype=np.float32) for x in data["fail_train"]],
            "succ_eval": [np.asarray(x, dtype=np.float32) for x in data["succ_eval"]],
            "fail_eval": [np.asarray(x, dtype=np.float32) for x in data["fail_eval"]],
            "fail_meta": data["fail_meta"].item(),
        }

    print(f"[DataCollect:{task_base}] Collecting real demos + real suboptimal SAC failures...", flush=True)
    enforce_fp32_strict(777)
    rng = np.random.default_rng(777)

    env = MetaWorldSingleTaskEnv(task_base, max_steps=max_steps, task_index=0)
    scripted = _get_scripted_policy(task_base)

    # 2A. Collect real successful demos (include 15 post-success hold steps so demo transitions show goal holding & G+ is pure goal states)
    succ_obs_all: list[np.ndarray] = []
    succ_act_all: list[np.ndarray] = []
    succ_flag_all: list[np.ndarray] = []
    need_succ = n_succ_train + n_succ_eval
    ep_idx = 0
    while len(succ_obs_all) < need_succ and ep_idx < 400:
        t_idx = ep_idx % n_task_variants
        obs = env.reset(seed=5000 + ep_idx, task_idx=t_idx)
        obs_traj = [obs]
        act_traj = []
        succ_traj = []
        achieved = False
        post_succ_steps = 0
        noise_scale = 0.04 if ep_idx % 2 == 0 else 0.07
        for _ in range(max_steps):
            act = np.clip(
                scripted.get_action(obs) + rng.normal(0.0, noise_scale, size=env.act_dim).astype(np.float32),
                -env.action_limit, env.action_limit,
            )
            obs, _, term, trunc, info = env.step(act)
            obs_traj.append(obs)
            act_traj.append(act)
            succ_traj.append(bool(info["success"]))
            if info["success"]:
                achieved = True
            if achieved:
                post_succ_steps += 1
                if post_succ_steps >= 15:
                    break
            if term or trunc:
                break
        if achieved:
            succ_obs_all.append(np.stack(obs_traj, axis=0).astype(np.float32))
            succ_act_all.append(np.stack(act_traj, axis=0).astype(np.float32))
            succ_flag_all.append(np.array(succ_traj, dtype=np.bool_))
        ep_idx += 1

    if len(succ_obs_all) < need_succ:
        raise RuntimeError(f"Only collected {len(succ_obs_all)}/{need_succ} real successes on {task_base}")

    succ_train = succ_obs_all[:n_succ_train]
    succ_train_actions = succ_act_all[:n_succ_train]
    succ_train_flags = succ_flag_all[:n_succ_train]
    succ_eval = succ_obs_all[n_succ_train : n_succ_train + n_succ_eval]
    print(f"[DataCollect:{task_base}] Collected {len(succ_train)} train + {len(succ_eval)} eval real successes (mean len={np.mean([len(t) for t in succ_train]):.1f}).", flush=True)

    # 2B. Train real dense-reward SAC & harvest authentic failed rollouts from intermediate checkpoints
    n_fail_needed = n_succ_train * max_k + n_fail_eval
    sac = SACAgent(env.obs_dim, env.act_dim, action_limit=env.action_limit, hidden_dim=256, lr=3e-4, gamma=0.99, device=device)
    rb = ReplayBuffer(env.obs_dim, env.act_dim, capacity=subopt_sac_steps + 5000, device=device)

    checkpoints_at = {5000, 12000, 22000, 32000, subopt_sac_steps}
    fail_pool: list[np.ndarray] = []
    fail_sources: dict[str, int] = {}

    obs = env.reset(seed=9000, task_idx=0)
    ep_count = 0
    for step in range(1, subopt_sac_steps + 1):
        act = rng.uniform(-env.action_limit, env.action_limit, size=env.act_dim).astype(np.float32) if step < 2000 else sac.select_action(obs, deterministic=False)
        next_obs, dense_r, term, trunc, info = env.step(act)
        rb.add(obs, act, dense_r, next_obs, 0.0)
        obs = next_obs
        if term or trunc:
            ep_count += 1
            obs = env.reset(seed=9000 + ep_count, task_idx=ep_count % n_task_variants)
        if step >= 1000 and step % 2 == 0:
            sac.update(rb.sample(256, device, rng))

        if step in checkpoints_at:
            per_ckpt = max(1, (n_fail_needed // len(checkpoints_at)) + 10)
            got, tries = 0, 0
            while got < per_ckpt and tries < per_ckpt * 4:
                t_idx = (step + tries) % n_task_variants
                o = env.reset(seed=20000 + step + tries, task_idx=t_idx)
                tr = [o]
                ok = False
                for _ in range(max_steps):
                    a = sac.select_action(o, deterministic=(tries % 3 == 0))
                    if tries % 3 == 0:
                        a = a + rng.normal(0.0, 0.05, size=env.act_dim).astype(np.float32)
                    o, _, tm, trc, inf = env.step(a)
                    tr.append(o)
                    if inf["success"]:
                        ok = True
                        break
                    if tm or trc:
                        break
                tries += 1
                if not ok:
                    fail_pool.append(np.stack(tr, axis=0).astype(np.float32))
                    got += 1
            fail_sources[f"dense_sac_{step//1000}k"] = got
            print(f"[DataCollect:{task_base}] ckpt {step//1000}k: {got}/{tries} real failures.", flush=True)

    # Also mix ~30% real closed-loop near-miss failures (authentic shared prefix + genuine MuJoCo drop/rim-stall!)
    nm_target = max(60, n_fail_needed // 3)
    nm_got, nm_tries = 0, 0
    while nm_got < nm_target and nm_tries < nm_target * 5:
        t_idx = nm_tries % n_task_variants
        o = env.reset(seed=80000 + nm_tries, task_idx=t_idx)
        tr = [o]
        ok = False
        diverge_t = int(rng.integers(25, 85))
        bias_vec = rng.normal(0.0, 0.35, size=env.act_dim).astype(np.float32)
        for t in range(max_steps):
            a = scripted.get_action(o)
            if t >= diverge_t:
                a = 0.35 * a + bias_vec + rng.normal(0.0, 0.15, size=env.act_dim).astype(np.float32)
            else:
                a = a + rng.normal(0.0, 0.05, size=env.act_dim).astype(np.float32)
            o, _, tm, trc, inf = env.step(a)
            tr.append(o)
            if inf["success"]:
                ok = True
                break
            if tm or trc:
                break
        nm_tries += 1
        if not ok:
            fail_pool.append(np.stack(tr, axis=0).astype(np.float32))
            nm_got += 1
    fail_sources["subopt_closed_loop_nearmiss"] = nm_got

    perm = rng.permutation(len(fail_pool))
    fail_pool = [fail_pool[i] for i in perm]
    if len(fail_pool) < n_fail_needed:
        raise RuntimeError(f"Only collected {len(fail_pool)}/{n_fail_needed} real failures on {task_base}")

    fail_train = fail_pool[: n_succ_train * max_k]
    fail_eval = fail_pool[n_succ_train * max_k : n_succ_train * max_k + n_fail_eval]
    fail_meta = {
        "sources": fail_sources,
        "total_fail_pool": len(fail_pool),
        "n_succ_train": len(succ_train),
        "n_fail_train": len(fail_train),
        "n_succ_eval": len(succ_eval),
        "n_fail_eval": len(fail_eval),
        "n_task_variants": n_task_variants,
        "resolved_env_name": env.resolved_name,
    }
    np.savez_compressed(
        cache_path,
        succ_train=np.array(succ_train, dtype=object),
        succ_train_actions=np.array(succ_train_actions, dtype=object),
        succ_train_flags=np.array(succ_train_flags, dtype=object),
        fail_train=np.array(fail_train, dtype=object),
        succ_eval=np.array(succ_eval, dtype=object),
        fail_eval=np.array(fail_eval, dtype=object),
        fail_meta=np.array(fail_meta, dtype=object),
    )
    return {
        "succ_train": succ_train,
        "succ_train_actions": succ_train_actions,
        "succ_train_flags": succ_train_flags,
        "fail_train": fail_train,
        "succ_eval": succ_eval,
        "fail_eval": fail_eval,
        "fail_meta": fail_meta,
    }


# ---------------------------------------------------------------------------
# 3. Reward Geometry Diagnostics
# ---------------------------------------------------------------------------
def evaluate_reward_geometry(pot: Any, succ_eval: list[np.ndarray], fail_eval: list[np.ndarray]) -> dict[str, float]:
    mid_states = np.concatenate([tr[int(0.4 * len(tr)) : int(0.6 * len(tr)) + 1] for tr in succ_eval], axis=0)
    late_states = np.concatenate([tr[int(0.85 * len(tr)) :] for tr in succ_eval], axis=0)
    fail_terms = np.stack([tr[-1] for tr in fail_eval], axis=0)
    fail_late = np.concatenate([tr[int(0.85 * len(tr)) :] for tr in fail_eval], axis=0)

    phi_mid = np.asarray(pot.potential(mid_states), dtype=np.float32)
    phi_late = np.asarray(pot.potential(late_states), dtype=np.float32)
    phi_fterm = np.asarray(pot.potential(fail_terms), dtype=np.float32)
    phi_flate = np.asarray(pot.potential(fail_late), dtype=np.float32)

    mid_ref = float(np.median(phi_mid))
    false_peak_term = float(np.mean(phi_fterm > mid_ref))
    false_peak_late = float(np.mean(phi_flate > mid_ref))
    rim_margin = float(np.mean(phi_late) - mid_ref)

    pos = phi_late[:, None]
    neg = phi_fterm[None, :]
    auroc = float(np.mean((pos > neg).astype(np.float32) + 0.5 * (pos == neg).astype(np.float32)))

    prefix_rhos, succ_rhos = [], []
    for tr in fail_eval:
        p_len = max(10, int(0.30 * len(tr)))
        rho = float(spearmanr(np.asarray(pot.potential(tr[:p_len]), dtype=np.float32), np.arange(p_len, dtype=np.float32)).statistic)
        if np.isfinite(rho):
            prefix_rhos.append(rho)
    for tr in succ_eval:
        rho = float(spearmanr(np.asarray(pot.potential(tr), dtype=np.float32), np.arange(len(tr), dtype=np.float32)).statistic)
        if np.isfinite(rho):
            succ_rhos.append(rho)

    return {
        "near_miss_term_false_peak_rate": round(false_peak_term, 4),
        "near_miss_late_false_peak_rate": round(false_peak_late, 4),
        "late_succ_vs_fail_term_auroc": round(auroc, 4),
        "rim_margin_late_minus_mid": round(rim_margin, 4),
        "prefix_stitching_spearman_rho": round(float(np.mean(prefix_rhos)) if prefix_rhos else 0.0, 4),
        "succ_progress_spearman_rho": round(float(np.mean(succ_rhos)) if succ_rhos else 0.0, 4),
        "margin_mid_minus_fterm": round(float(mid_ref - np.mean(phi_fterm)), 4),
    }


# ---------------------------------------------------------------------------
# 4. Downstream Online SAC (with Optional Identical-Across-All-Arms RLPD Demo Mixing)
# ---------------------------------------------------------------------------
def run_downstream_sac(
    task_base: str,
    pot: Any | None,
    reward_mode: str,
    seed: int,
    total_steps: int = 100000,
    max_steps: int = 200,
    eval_every: int = 20000,
    eval_episodes: int = 20,
    pbrs_scale: float = 5.0,
    gamma: float = 0.99,
    update_every: int = 4,
    n_task_variants: int = 5,
    rlpd_demo_frac: float = 0.0,
    demo_obs_trajs: list[np.ndarray] | None = None,
    demo_act_trajs: list[np.ndarray] | None = None,
    demo_flag_trajs: list[np.ndarray] | None = None,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    if reward_mode not in ("sparse_only", "pbrs_only", "sparse_plus_pbrs", "qrm_direct"):
        raise ValueError(f"Unknown reward_mode={reward_mode}")
    enforce_fp32_strict(seed)
    rng = np.random.default_rng(seed)

    env = MetaWorldSingleTaskEnv(task_base, max_steps=max_steps, task_index=0)
    eval_env = MetaWorldSingleTaskEnv(task_base, max_steps=max_steps, task_index=0)

    sac = SACAgent(env.obs_dim, env.act_dim, action_limit=env.action_limit, hidden_dim=256, lr=3e-4, gamma=gamma, device=device)
    rb = ReplayBuffer(env.obs_dim, env.act_dim, capacity=total_steps + 2000, device=device)

    # Optional RLPD-style scarce-demo buffer (strictly IDENTICAL transitions across all arms incl. Sparse_SAC!)
    demo_rb = None
    if rlpd_demo_frac > 0.0 and demo_obs_trajs and demo_act_trajs:
        n_demo_trans = sum(len(a) for a in demo_act_trajs)
        demo_rb = ReplayBuffer(env.obs_dim, env.act_dim, capacity=max(n_demo_trans + 16, 128), device=device)
        for j_tr, (obs_tr, act_tr) in enumerate(zip(demo_obs_trajs, demo_act_trajs)):
            phis = np.asarray(pot.potential(obs_tr), dtype=np.float32) if (pot is not None and reward_mode != "sparse_only") else np.zeros(len(obs_tr), dtype=np.float32)
            fl_tr = demo_flag_trajs[j_tr] if demo_flag_trajs is not None else None
            for t in range(len(act_tr)):
                is_succ_step = bool(fl_tr[t]) if fl_tr is not None else (t == len(act_tr) - 1)
                r_sp = 1.0 if is_succ_step else 0.0
                if reward_mode == "sparse_only":
                    r_tot, done_b = r_sp, 0.0
                elif reward_mode == "qrm_direct":
                    # Zero sparse reward (QRM ICLR'27 direct dense potential reward r_t = Phi(s'))
                    r_tot, done_b = float(phis[t + 1]), 0.0
                elif reward_mode == "pbrs_only":
                    r_pb, done_b, _ = compute_pbrs_step(float(phis[t]), float(phis[t + 1]), success=is_succ_step, truncated=False, gamma=gamma, pbrs_scale=pbrs_scale)
                    r_tot = r_pb
                else:
                    # Standard MetaWorld non-terminating Sparse + PBRS (zero early-termination entropy penalty!)
                    r_pb = float(pbrs_scale * (gamma * float(phis[t + 1]) - float(phis[t])))
                    r_tot, done_b = r_sp + r_pb, 0.0
                demo_rb.add(obs_tr[t], act_tr[t], r_tot, obs_tr[t + 1], done_b)

    def _eval_policy() -> float:
        succs = 0
        for e in range(eval_episodes):
            o = eval_env.reset(seed=seed * 1000 + e, task_idx=e % n_task_variants)
            ok = False
            for _ in range(max_steps):
                a = sac.select_action(o, deterministic=True)
                o, _, tm, trc, inf = eval_env.step(a)
                if inf["success"]:
                    ok = True
                    break
                if tm or trc:
                    break
            if ok:
                succs += 1
        return float(succs) / float(eval_episodes)

    ep_idx = 0
    obs = env.reset(seed=seed * 10000 + ep_idx, task_idx=ep_idx % n_task_variants)

    sr_curve: list[dict[str, Any]] = []
    t0 = time.time()
    n_demo_bs = int(round(256 * rlpd_demo_frac)) if demo_rb is not None else 0
    n_onl_bs = 256 - n_demo_bs

    ep_obs_buf: list[np.ndarray] = [obs]
    ep_act_buf: list[np.ndarray] = []
    ep_succ_buf: list[bool] = []
    ep_trunc_buf: list[bool] = []

    def _flush_episode() -> None:
        if not ep_act_buf:
            return
        obs_arr = np.stack(ep_obs_buf, axis=0).astype(np.float32)
        act_arr = np.stack(ep_act_buf, axis=0).astype(np.float32)
        if pot is not None and reward_mode != "sparse_only":
            phis = np.asarray(pot.potential(obs_arr), dtype=np.float32)
        else:
            phis = None
        L = len(ep_act_buf)
        r_arr = np.zeros(L, dtype=np.float32)
        d_arr = np.zeros(L, dtype=np.float32)
        for idx_t in range(L):
            is_s = ep_succ_buf[idx_t]
            is_tr = ep_trunc_buf[idx_t]
            r_sp = 1.0 if is_s else 0.0
            if reward_mode == "sparse_only":
                r_arr[idx_t] = r_sp
                d_arr[idx_t] = 0.0
            elif reward_mode == "qrm_direct":
                r_arr[idx_t] = float(phis[idx_t + 1]) if phis is not None else 0.0
                d_arr[idx_t] = 0.0
            elif reward_mode == "pbrs_only":
                r_pb, d_boot, _ = compute_pbrs_step(
                    float(phis[idx_t]), float(phis[idx_t + 1]),
                    success=is_s, truncated=is_tr, gamma=gamma, pbrs_scale=pbrs_scale,
                )
                r_arr[idx_t] = r_pb
                d_arr[idx_t] = d_boot
            else:
                r_pb = float(pbrs_scale * (gamma * float(phis[idx_t + 1]) - float(phis[idx_t]))) if phis is not None else 0.0
                r_arr[idx_t] = r_sp + r_pb
                d_arr[idx_t] = 0.0
        rb.add_batch(obs_arr[:-1], act_arr, r_arr, obs_arr[1:], d_arr)

    terminate_on_succ = (reward_mode == "pbrs_only")
    for step in range(1, total_steps + 1):
        if step <= 2000:
            act = rng.uniform(-env.action_limit, env.action_limit, size=env.act_dim).astype(np.float32)
        else:
            act = sac.select_action(obs, deterministic=False)

        next_obs, _, term, trunc, info = env.step(act)
        is_succ = bool(info["success"])
        ep_obs_buf.append(next_obs)
        ep_act_buf.append(act)
        ep_succ_buf.append(is_succ)
        ep_trunc_buf.append(bool(trunc))
        obs = next_obs

        if (terminate_on_succ and is_succ) or term or trunc or len(ep_act_buf) >= max_steps:
            _flush_episode()
            ep_idx += 1
            obs = env.reset(seed=seed * 10000 + ep_idx, task_idx=ep_idx % n_task_variants)
            ep_obs_buf = [obs]
            ep_act_buf = []
            ep_succ_buf = []
            ep_trunc_buf = []

        if step >= 1000 and rb.size >= 256 and step % update_every == 0:
            if demo_rb is not None and n_demo_bs > 0:
                b1 = rb.sample(n_onl_bs, device, rng)
                b2 = demo_rb.sample(n_demo_bs, device, rng)
                batch = tuple(torch.cat([x1, x2], dim=0) for x1, x2 in zip(b1, b2))
            else:
                batch = rb.sample(256, device, rng)
            sac.update(batch)

        if step % eval_every == 0 or step == total_steps:
            sr = _eval_policy()
            sr_curve.append({"step": step, "sr": round(sr, 4)})

    final_sr = sr_curve[-1]["sr"] if sr_curve else 0.0
    auc_sr = float(np.mean([pt["sr"] for pt in sr_curve])) if sr_curve else 0.0
    return {
        "seed": seed,
        "reward_mode": reward_mode,
        "rlpd_demo_frac": rlpd_demo_frac,
        "final_sr": round(final_sr, 4),
        "auc_sr": round(auc_sr, 4),
        "curve": sr_curve,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def serialize_potential(pot: Any | None, fail_term_bank: np.ndarray | None = None) -> dict[str, Any]:
    if pot is None:
        return {"kind": "none"}
    if isinstance(pot, QuasimetricPotential):
        net = pot.net
        return {
            "kind": "qrm",
            "obs_dim": net.obs_dim,
            "hidden_dim": net.hidden_dim,
            "latent_dim": net.latent_dim,
            "num_components": net.num_components,
            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "goal_bank": pot.goal_bank_t.detach().cpu().numpy(),
            "agg": pot.agg,
            "beta_unc": pot.beta_unc,
            "tau": pot.tau,
            "sigma_d": pot.sigma_d,
            "fail_term_bank": fail_term_bank,
            "abs_alpha": pot.abs_alpha,
            "abs_tau": pot.abs_tau,
        }
    if isinstance(pot, HiRERewardModel):
        return {
            "kind": "hire",
            "mean": pot.mean,
            "std": pot.std,
            "kappa": pot.kappa,
            "sigma": pot.sigma,
            "goal_offset": pot.goal_offset,
            "b_pos_u": pot.b_pos_u.detach().cpu().numpy(),
            "b_neg_u": pot.b_neg_u.detach().cpu().numpy() if pot.b_neg_u is not None else None,
        }
    if isinstance(pot, StratifiedPlusTermBCEPotential):
        return {
            "kind": "veto1a",
            "base": serialize_potential(pot.base_pot),
            "cls_weight": pot.cls_weight,
            "has_cls": pot.has_cls,
            "cls_state": {k: v.detach().cpu() for k, v in pot.cls.state_dict().items()} if pot.cls is not None else None,
            "obs_dim": int(pot.mean.shape[0]),
        }
    raise TypeError(f"Unsupported potential type: {type(pot)}")


def deserialize_potential(blob: dict[str, Any], device: torch.device) -> Any | None:
    from experiments.remote_20261225_AR106_02_sc_qrm.qrm_core import TwinIQENet
    import torch.nn as nn

    kind = blob["kind"]
    if kind == "none":
        return None
    if kind == "qrm":
        net = TwinIQENet(
            obs_dim=blob["obs_dim"],
            hidden_dim=blob["hidden_dim"],
            latent_dim=blob["latent_dim"],
            num_components=blob["num_components"],
        ).to(device)
        net.load_state_dict(blob["state_dict"])
        net.eval()
        return QuasimetricPotential(
            net=net,
            goal_bank=blob["goal_bank"],
            agg=blob["agg"],
            beta_unc=blob["beta_unc"],
            tau=blob["tau"],
            sigma_d=blob["sigma_d"],
            fail_term_bank=blob["fail_term_bank"],
            abs_alpha=blob["abs_alpha"],
            abs_tau=blob["abs_tau"],
            device=device,
        )
    if kind == "hire":
        obj = object.__new__(HiRERewardModel)
        obj.device = device
        obj.kappa = blob["kappa"]
        obj.mean = blob["mean"]
        obj.std = blob["std"]
        obj.sigma = blob["sigma"]
        obj.goal_offset = blob["goal_offset"]
        obj.b_pos_u = torch.as_tensor(blob["b_pos_u"], dtype=torch.float32, device=device)
        obj.b_neg_u = torch.as_tensor(blob["b_neg_u"], dtype=torch.float32, device=device) if blob["b_neg_u"] is not None else None
        return obj
    if kind == "veto1a":
        base_pot = deserialize_potential(blob["base"], device)
        obj = object.__new__(StratifiedPlusTermBCEPotential)
        obj.base_pot = base_pot
        obj.cls_weight = blob["cls_weight"]
        obj.device = device
        obj.mean = base_pot.net.obs_mean.detach().clone()
        obj.std = base_pot.net.obs_std.detach().clone()
        obj.has_cls = blob["has_cls"]
        if obj.has_cls and blob["cls_state"] is not None:
            obj.cls = nn.Sequential(
                nn.Linear(blob["obs_dim"], 128), nn.ReLU(),
                nn.Linear(128, 128), nn.ReLU(),
                nn.Linear(128, 1),
            ).to(device)
            obj.cls.load_state_dict(blob["cls_state"])
            obj.cls.eval()
        else:
            obj.cls = None
        return obj
    raise ValueError(f"Unknown serialized kind={kind}")


def _sac_worker_entry(job: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enforce_fp32_strict(int(job["seed"]))
    pot = deserialize_potential(job["pot_blob"], device)
    res = run_downstream_sac(
        task_base=job["task_base"],
        pot=pot,
        reward_mode=job["reward_mode"],
        seed=int(job["seed"]),
        total_steps=int(job["total_steps"]),
        max_steps=int(job["max_steps"]),
        eval_every=int(job["eval_every"]),
        eval_episodes=int(job["eval_episodes"]),
        pbrs_scale=float(job["pbrs_scale"]),
        gamma=float(job["gamma"]),
        update_every=int(job["update_every"]),
        n_task_variants=int(job["n_task_variants"]),
        rlpd_demo_frac=float(job["rlpd_demo_frac"]),
        demo_obs_trajs=job["demo_obs_trajs"],
        demo_act_trajs=job["demo_act_trajs"],
        demo_flag_trajs=job.get("demo_flag_trajs"),
        device=device,
    )
    return job["tag"], res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["health", "stage0a", "stage0b", "stage0_duel"], required=True)
    ap.add_argument("--tasks", nargs="+", default=["peg-insert-side", "bin-picking"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    ap.add_argument("--k-values", nargs="+", type=int, default=[0, 1, 10, 50])
    ap.add_argument("--rl-k-full-arms", nargs="+", type=int, default=[10, 50])
    ap.add_argument("--reward-modes", nargs="+", default=["sparse_plus_pbrs", "pbrs_only"])
    ap.add_argument("--n-succ", type=int, default=5)
    ap.add_argument("--n-task-variants", type=int, default=10)
    ap.add_argument("--rlpd-demo-frac", type=float, default=0.0)
    ap.add_argument("--qrm-steps", type=int, default=2000)
    ap.add_argument("--sac-steps", type=int, default=100000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--sac-workers", type=int, default=8)
    ap.add_argument("--latent-dim", type=int, default=2048)
    ap.add_argument("--num-components", type=int, default=64)
    ap.add_argument("--cache-dir", default="cache_metaworld_real_v2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t_global = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32_receipt = enforce_fp32_strict(args.seeds[0])
    pbrs_receipt = assert_pbrs_absorbing_terminal()
    holdout_seeds = [201, 202, 203, 204, 205]
    assert not (set(args.seeds) & set(holdout_seeds)), "G5 violation: probe_seeds overlap holdout_seeds"

    cfg = QRMTrainConfig(
        hidden_dim=512,
        latent_dim=args.latent_dim,
        num_components=args.num_components,
        batch_size=256,
        train_steps=args.qrm_steps,
        lr=3e-4,
        lam_lr=1e-2,
        init_lam=0.05,
        lam_max=50.0,
        eps=0.25,
        c_off=50.0,
        term_margin=15.0,
        softplus_beta=0.15,
        eta=0.25,
        beta_unc=1.5,
        tau=2.0,
        abs_alpha=0.5,
        abs_tau=12.0,
        max_multistep=1,
    )

    # P0-3 Mandatory 5-minute Anti-0%-Floor Health Check
    if args.stage == "health":
        health_out: dict[str, Any] = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "pbrs_receipt": pbrs_receipt, "checks": {}}
        for task in args.tasks:
            ds = collect_or_load_real_dataset(
                task, Path(args.cache_dir), n_succ_train=args.n_succ, max_k=max(args.k_values),
                n_task_variants=args.n_task_variants, device=device,
            )
            gb = build_goal_bank(ds["succ_train"], tail_k=3)
            fail_k10 = ds["fail_train"][: args.n_succ * 10]
            t0 = time.time()
            pot_v0a, m_v0a = train_quasimetric_arm("Veto0a_SuccessOnly_QRM", ds["succ_train"], [], gb, cfg, seed=101, device=device)
            qrm_sec = time.time() - t0
            pot_van, m_van = train_quasimetric_arm("Vanilla_QRM_All", ds["succ_train"], fail_k10, gb, cfg, seed=101, device=device)
            geom_v0a = evaluate_reward_geometry(pot_v0a, ds["succ_eval"], ds["fail_eval"])
            geom_van = evaluate_reward_geometry(pot_van, ds["succ_eval"], ds["fail_eval"])
            print(f"[HEALTH:{task}] QRM={qrm_sec:.1f}s | geom_Veto0a={geom_v0a} | geom_VanillaK10={geom_van}", flush=True)

            task_checks: dict[str, Any] = {
                "qrm_train_sec": round(qrm_sec, 2),
                "geom_Veto0a": geom_v0a,
                "geom_VanillaK10": geom_van,
                "rl_runs": {},
            }
            blob_v0a = serialize_potential(pot_v0a)
            blob_van = serialize_potential(pot_van)
            blob_sp = serialize_potential(None)
            jobs = []
            for rlpd_f in (0.0, 0.5):
                for rm in ("sparse_plus_pbrs", "qrm_direct"):
                    key = f"rlpd{int(rlpd_f*100)}_{rm}"
                    jobs.append({
                        "tag": (key, "Veto0a"), "task_base": task, "pot_blob": blob_v0a, "reward_mode": rm,
                        "seed": 101, "total_steps": args.sac_steps, "max_steps": 200, "eval_every": 25000,
                        "eval_episodes": args.eval_episodes, "pbrs_scale": 5.0, "gamma": 0.99, "update_every": 4,
                        "n_task_variants": args.n_task_variants, "rlpd_demo_frac": rlpd_f,
                        "demo_obs_trajs": ds["succ_train"], "demo_act_trajs": ds["succ_train_actions"],
                        "demo_flag_trajs": ds.get("succ_train_flags"),
                    })
                    jobs.append({
                        "tag": (key, "VanillaK10"), "task_base": task, "pot_blob": blob_van, "reward_mode": rm,
                        "seed": 101, "total_steps": args.sac_steps, "max_steps": 200, "eval_every": 25000,
                        "eval_episodes": args.eval_episodes, "pbrs_scale": 5.0, "gamma": 0.99, "update_every": 4,
                        "n_task_variants": args.n_task_variants, "rlpd_demo_frac": rlpd_f,
                        "demo_obs_trajs": ds["succ_train"], "demo_act_trajs": ds["succ_train_actions"],
                        "demo_flag_trajs": ds.get("succ_train_flags"),
                    })
                    if rm == "sparse_plus_pbrs":
                        jobs.append({
                            "tag": (key, "Sparse"), "task_base": task, "pot_blob": blob_sp, "reward_mode": "sparse_only",
                            "seed": 101, "total_steps": args.sac_steps, "max_steps": 200, "eval_every": 25000,
                            "eval_episodes": args.eval_episodes, "pbrs_scale": 5.0, "gamma": 0.99, "update_every": 4,
                            "n_task_variants": args.n_task_variants, "rlpd_demo_frac": rlpd_f,
                            "demo_obs_trajs": ds["succ_train"], "demo_act_trajs": ds["succ_train_actions"],
                            "demo_flag_trajs": ds.get("succ_train_flags"),
                        })
            ctx = mp.get_context("spawn")
            got_map: dict[tuple[str, str], dict[str, Any]] = {}
            with ProcessPoolExecutor(max_workers=min(args.sac_workers, len(jobs)), mp_context=ctx) as ex:
                futs = [ex.submit(_sac_worker_entry, jb) for jb in jobs]
                for fu in as_completed(futs):
                    tag, r_out = fu.result()
                    got_map[tag] = r_out
                    print(f"[HEALTH:{task} {tag[0]} {tag[1]}] SR={r_out['final_sr']*100:.1f}% AUC={r_out['auc_sr']*100:.1f}% ({r_out['elapsed_sec']:.1f}s)", flush=True)
            for rlpd_f in (0.0, 0.5):
                for rm in ("sparse_plus_pbrs", "qrm_direct"):
                    key = f"rlpd{int(rlpd_f*100)}_{rm}"
                    r_v0a = got_map[(key, "Veto0a")]
                    r_van = got_map[(key, "VanillaK10")]
                    r_sp = got_map.get((key, "Sparse"))
                    task_checks["rl_runs"][key] = {
                        "Veto0a_SR_pct": round(r_v0a["final_sr"] * 100.0, 1),
                        "VanillaK10_SR_pct": round(r_van["final_sr"] * 100.0, 1),
                        "Sparse_SR_pct": round(r_sp["final_sr"] * 100.0, 1) if r_sp else None,
                        "sac_sec": r_v0a["elapsed_sec"],
                    }
            health_out["checks"][task] = task_checks
        health_out["elapsed_sec"] = round(time.time() - t_global, 2)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        th.atomic_write_json_no_bom(out_path, health_out)
        print(f"Saved health check to {out_path} in {health_out['elapsed_sec']}s", flush=True)
        return 0

    if args.stage == "stage0a":
        target_arms = [
            "Vanilla_QRM_All",
            "Veto0a_SuccessOnly_QRM",
            "Veto0f_SuccessOnly_PessUCB",
            "Veto0b_Stratified5050_QRM",
            "Veto1a_Stratified_TermBCE",
            "Veto0c_QRM_PessUCBOnly",
            "Veto0d_UniformFailPush",
            "Veto0e_HiRE_Faithful",
            "Sparse_SAC",
        ]
    elif args.stage == "stage0_duel":
        target_arms = [
            "Vanilla_QRM_All",
            "Veto0a_SuccessOnly_QRM",
            "Veto0f_SuccessOnly_PessUCB",
            "Veto0b_Stratified5050_QRM",
            "Veto1a_Stratified_TermBCE",
            "Veto0c_QRM_PessUCBOnly",
            "Veto0d_UniformFailPush",
            "Veto0e_HiRE_Faithful",
            "Sparse_SAC",
            "Ours_SC_QRM",
        ]
    else:
        target_arms = [
            "Ours_SC_QRM",
            "Abl1_NoTermOrAbsRisk",
            "Abl2_NoPessUCB",
            "Abl3_SingleLagrange",
            "Abl4_NoForwardAbsRisk",
        ]

    probe_env = MetaWorldSingleTaskEnv(args.tasks[0], max_steps=200, task_index=0)
    arm_parity = th.assert_arm_parity(
        {
            a: {
                "action_dim": probe_env.act_dim,
                "obs_dim": probe_env.obs_dim,
                "max_steps": probe_env.max_steps,
                "action_limit": probe_env.action_limit,
                "control_hz": probe_env.control_hz,
            }
            for a in target_arms
        }
    )
    o_r1 = probe_env.reset(seed=101, task_idx=0)
    o_r2 = probe_env.reset(seed=101, task_idx=0)
    t0_receipt = th.assert_zero_t0_leakage({"arm_regime_a": o_r1, "arm_regime_b": o_r2}, atol=1e-6)
    probe_fps = [_fingerprint_obs(probe_env.reset(seed=s, task_idx=i)) for i, s in enumerate(args.seeds)]
    holdout_fps = [_fingerprint_obs(probe_env.reset(seed=s, task_idx=len(args.seeds) + i)) for i, s in enumerate(holdout_seeds)]
    assert len(set(probe_fps) & set(holdout_fps)) == 0, "G5/G6 violation: probe and holdout share initial state!"

    results_by_task: dict[str, Any] = {}
    for task in args.tasks:
        ds = collect_or_load_real_dataset(
            task, Path(args.cache_dir), n_succ_train=args.n_succ, max_k=max(args.k_values),
            n_task_variants=args.n_task_variants, device=device,
        )
        gb = build_goal_bank(ds["succ_train"], tail_k=3)
        succ_states = np.concatenate(ds["succ_train"], axis=0)

        task_res: dict[str, Any] = {
            "fail_meta": ds["fail_meta"],
            "n_goal_bank": int(len(gb)),
            "geometry_by_K": {},
            "rl_by_K": {},
        }
        k_invariant_pot: dict[tuple[str, int], tuple[Any, dict[str, Any], dict[str, float]]] = {}
        k_invariant_rl: dict[tuple[str, str, int], dict[str, Any]] = {}

        for K in args.k_values:
            fail_k = ds["fail_train"][: args.n_succ * K]
            fail_terms_k = np.stack([tr[-1] for tr in fail_k], axis=0) if fail_k else np.zeros((0, probe_env.obs_dim), dtype=np.float32)

            geom_k: dict[str, list[dict[str, Any]]] = {a: [] for a in target_arms if a != "Sparse_SAC"}
            rl_k: dict[str, dict[str, list[dict[str, Any]]]] = {rm: {a: [] for a in target_arms} for rm in args.reward_modes}

            if K in args.rl_k_full_arms:
                rl_arms_this_k = list(target_arms)
            elif args.stage == "stage0_duel":
                rl_arms_this_k = [a for a in ("Vanilla_QRM_All", "Ours_SC_QRM", "Veto0b_Stratified5050_QRM") if a in target_arms] if K > 0 else [a for a in ("Veto0a_SuccessOnly_QRM", "Veto0f_SuccessOnly_PessUCB", "Sparse_SAC") if a in target_arms]
            elif args.stage == "stage0a":
                rl_arms_this_k = [a for a in ("Vanilla_QRM_All", "Veto0a_SuccessOnly_QRM", "Veto0f_SuccessOnly_PessUCB", "Sparse_SAC") if a in target_arms]
            else:
                rl_arms_this_k = ["Ours_SC_QRM"]

            for seed in args.seeds:
                trained_nets: dict[str, tuple[QuasimetricPotential, dict[str, Any]]] = {}
                pots_for_seed: dict[str, Any] = {}

                for arm in target_arms:
                    if arm == "Sparse_SAC":
                        pots_for_seed[arm] = None
                        continue

                    if arm in ("Veto0a_SuccessOnly_QRM", "Veto0f_SuccessOnly_PessUCB") and (arm, seed) in k_invariant_pot:
                        pot, meta, g_m = k_invariant_pot[(arm, seed)]
                        pots_for_seed[arm] = pot
                        geom_k[arm].append({"seed": seed, **g_m, "final_viol_succ": meta["final_viol_succ"]})
                        continue

                    if arm == "Veto0e_HiRE_Faithful":
                        # Faithful HiRE (§4.2): B+ = G+, B- = ONLY G_fail_term!
                        pot = HiRERewardModel(succ_states, gb, fail_terms_k, kappa=15.0, device=device)
                        g_m = evaluate_reward_geometry(pot, ds["succ_eval"], ds["fail_eval"])
                        pots_for_seed[arm] = pot
                        geom_k[arm].append({"seed": seed, **g_m})
                        continue

                    if arm == "Veto1a_Stratified_TermBCE":
                        base_pot, _ = trained_nets["Veto0b_Stratified5050_QRM"]
                        pot = StratifiedPlusTermBCEPotential(
                            base_pot=base_pot,
                            goal_bank=gb,
                            fail_term_states=fail_terms_k,
                            succ_states_for_norm=succ_states,
                            cls_weight=0.5,
                            seed=seed,
                            device=device,
                        )
                        g_m = evaluate_reward_geometry(pot, ds["succ_eval"], ds["fail_eval"])
                        pots_for_seed[arm] = pot
                        geom_k[arm].append({"seed": seed, **g_m})
                        continue

                    if arm == "Veto0c_QRM_PessUCBOnly" and "Vanilla_QRM_All" in trained_nets:
                        b_pot, b_meta = trained_nets["Vanilla_QRM_All"]
                        sig = calibrate_sigma_d(b_pot.net, succ_states, gb, "pess_ucb", cfg.beta_unc, cfg.tau, device)
                        pot = QuasimetricPotential(b_pot.net, gb, agg="pess_ucb", beta_unc=cfg.beta_unc, sigma_d=sig, device=device)
                        meta = {**b_meta, "arm": arm, "sigma_d": sig}
                    elif arm == "Veto0f_SuccessOnly_PessUCB" and "Veto0a_SuccessOnly_QRM" in trained_nets:
                        b_pot, b_meta = trained_nets["Veto0a_SuccessOnly_QRM"]
                        sig = calibrate_sigma_d(b_pot.net, succ_states, gb, "pess_ucb", cfg.beta_unc, cfg.tau, device)
                        pot = QuasimetricPotential(b_pot.net, gb, agg="pess_ucb", beta_unc=cfg.beta_unc, sigma_d=sig, device=device)
                        meta = {**b_meta, "arm": arm, "sigma_d": sig}
                    else:
                        pot, meta = train_quasimetric_arm(arm, ds["succ_train"], fail_k, gb, cfg, seed=seed, device=device)
                        trained_nets[arm] = (pot, meta)

                    g_m = evaluate_reward_geometry(pot, ds["succ_eval"], ds["fail_eval"])
                    pots_for_seed[arm] = pot
                    geom_k[arm].append(
                        {
                            "seed": seed,
                            **g_m,
                            "final_viol_succ": round(float(meta["final_viol_succ"]), 5),
                            "final_viol_fail": round(float(meta["final_viol_fail"]), 5),
                            "final_lam_s": round(float(meta["final_lam_s"]), 4),
                            "final_lam_f": round(float(meta["final_lam_f"]), 4),
                        }
                    )
                    if arm in ("Veto0a_SuccessOnly_QRM", "Veto0f_SuccessOnly_PessUCB"):
                        k_invariant_pot[(arm, seed)] = (pot, meta, g_m)

                # Parallelize downstream SAC runs across workers on the SAME physical GPU (G12 strict parity!)
                sac_jobs = []
                for rm in args.reward_modes:
                    for arm in rl_arms_this_k:
                        eff_rm = "sparse_only" if arm == "Sparse_SAC" else rm
                        if arm == "Sparse_SAC" and rm == "pbrs_only":
                            if ("Sparse_SAC", "sparse_only", seed) in k_invariant_rl:
                                rl_k[rm][arm].append(k_invariant_rl[("Sparse_SAC", "sparse_only", seed)])
                                continue
                            # Will be mirrored right after sparse_only finishes below
                            continue
                        if arm in ("Sparse_SAC", "Veto0a_SuccessOnly_QRM", "Veto0f_SuccessOnly_PessUCB") and (arm, eff_rm, seed) in k_invariant_rl:
                            rl_k[rm][arm].append(k_invariant_rl[(arm, eff_rm, seed)])
                            continue
                        sac_jobs.append({
                            "tag": (rm, arm, eff_rm),
                            "task_base": task,
                            "pot_blob": serialize_potential(pots_for_seed[arm], fail_term_bank=fail_terms_k),
                            "reward_mode": eff_rm,
                            "seed": seed,
                            "total_steps": args.sac_steps,
                            "max_steps": 200,
                            "eval_every": max(20000, args.sac_steps // 5),
                            "eval_episodes": args.eval_episodes,
                            "pbrs_scale": 5.0,
                            "gamma": 0.99,
                            "update_every": 4,
                            "n_task_variants": args.n_task_variants,
                            "rlpd_demo_frac": args.rlpd_demo_frac,
                            "demo_obs_trajs": ds["succ_train"],
                            "demo_act_trajs": ds["succ_train_actions"],
                            "demo_flag_trajs": ds.get("succ_train_flags"),
                        })
                if sac_jobs:
                    ctx = mp.get_context("spawn")
                    with ProcessPoolExecutor(max_workers=min(args.sac_workers, len(sac_jobs)), mp_context=ctx) as ex:
                        futs = [ex.submit(_sac_worker_entry, jb) for jb in sac_jobs]
                        for fu in as_completed(futs):
                            (rm, arm, eff_rm), res = fu.result()
                            rl_k[rm][arm].append(res)
                            if arm in ("Sparse_SAC", "Veto0a_SuccessOnly_QRM", "Veto0f_SuccessOnly_PessUCB"):
                                k_invariant_rl[(arm, eff_rm, seed)] = res
                            print(
                                f"[{args.stage}:{task} K={K:2d} rm={rm:16s} seed={seed}] {arm:28s} "
                                f"SR={res['final_sr']*100:5.1f}% AUC={res['auc_sr']*100:5.1f}% ({res['elapsed_sec']:.1f}s)",
                                flush=True,
                            )
                if "pbrs_only" in args.reward_modes and "Sparse_SAC" in rl_arms_this_k:
                    if len(rl_k["pbrs_only"]["Sparse_SAC"]) < len(rl_k["sparse_plus_pbrs"]["Sparse_SAC"]):
                        rl_k["pbrs_only"]["Sparse_SAC"].append(k_invariant_rl[("Sparse_SAC", "sparse_only", seed)])

            geom_summary: dict[str, Any] = {}
            for arm, rows in geom_k.items():
                if not rows:
                    continue
                geom_summary[arm] = {
                    k: round(float(np.mean([r[k] for r in rows])), 4)
                    for k in (
                        "near_miss_term_false_peak_rate",
                        "near_miss_late_false_peak_rate",
                        "late_succ_vs_fail_term_auroc",
                        "rim_margin_late_minus_mid",
                        "prefix_stitching_spearman_rho",
                        "succ_progress_spearman_rho",
                        "margin_mid_minus_fterm",
                    )
                }
                if "final_viol_succ" in rows[0]:
                    geom_summary[arm]["final_viol_succ"] = round(float(np.mean([r["final_viol_succ"] for r in rows])), 5)
                geom_summary[arm]["per_seed"] = rows
            task_res["geometry_by_K"][f"K={K}"] = geom_summary

            rl_summary: dict[str, Any] = {}
            for rm in args.reward_modes:
                rl_summary[rm] = {}
                for arm, rows in rl_k[rm].items():
                    if not rows:
                        continue
                    srs = [r["final_sr"] for r in rows]
                    aucs = [r["auc_sr"] for r in rows]
                    rl_summary[rm][arm] = {
                        "sr_mean_pct": round(float(np.mean(srs)) * 100.0, 2),
                        "sr_std_pct": round(float(np.std(srs)) * 100.0, 2),
                        "auc_mean_pct": round(float(np.mean(aucs)) * 100.0, 2),
                        "auc_std_pct": round(float(np.std(aucs)) * 100.0, 2),
                        "per_seed": rows,
                    }
            task_res["rl_by_K"][f"K={K}"] = rl_summary

        results_by_task[task] = task_res

    payload = {
        "experiment": f"AR106-02_{args.stage}_MetaWorld_P0Revised",
        "stage": args.stage,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fp32_receipt": fp32_receipt,
        "pbrs_receipt": pbrs_receipt,
        "t0_leakage_receipt": t0_receipt,
        "arm_parity_receipt": arm_parity,
        "probe_seeds": args.seeds,
        "holdout_seeds_reserved": holdout_seeds,
        "probe_init_fingerprints": probe_fps,
        "holdout_init_fingerprints": holdout_fps,
        "config": {
            "tasks": args.tasks,
            "k_values": args.k_values,
            "rl_k_full_arms": args.rl_k_full_arms,
            "reward_modes": args.reward_modes,
            "n_succ": args.n_succ,
            "n_task_variants": args.n_task_variants,
            "rlpd_demo_frac": args.rlpd_demo_frac,
            "qrm_steps": args.qrm_steps,
            "sac_steps": args.sac_steps,
            "eval_episodes": args.eval_episodes,
            "latent_dim": args.latent_dim,
            "num_components": args.num_components,
            "num_critics": 2,
            "max_steps": 200,
        },
        "tasks": results_by_task,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"Saved {args.stage} MetaWorld results to {out_path} in {payload['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
