"""AR112-01 (IsoGauge-WM) Phase-0.0a: Pure World-Model Isolation Binary Hard-Kill Gate
(with full external red-team P0-1..P0-5 surgical patches).

STRICTLY ZERO Actor/Critic components.
- Carriers: Real Continual World CW4 (Meta-World/MT1: hammer-v3 -> push-wall-v3 ->
  faucet-close-v3 -> push-back-v3) and Non-Stationary DMControl DMC4 (walker 4-stage
  real MuJoCo mass/friction/gravity/task shift).
- Backbones: Authentic R2-Dreamer (BlockLinear G=8 + RMSNorm eps=1e-4 + _dyn_gru gauge-locked
  + OneHotDist unimix=0.01 + LaProp) and TD-MPC2 (NormedLinear with LayerNorm before SimNorm V=8
  + Mish + Adam 0.3x encoder LR).
- Strict FP32 (allow_tf32=False, cudnn.allow_tf32=False), identical physical GPU,
  pre-collected real trajectories, identical vectorized CRN minibatch streams across all arms.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR, _THIS_DIR.parent, _THIS_DIR.parent.parent):
    if (_cand / "experiments" / "common" / "tier1_harness.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from experiments.common import tier1_harness as th  # noqa: E402
import isogauge_ops as ig  # noqa: E402


CW4_TASKS = [
    ("hammer-v3", "SawyerHammerV3Policy"),
    ("push-wall-v3", "SawyerPushWallV3Policy"),
    ("faucet-close-v3", "SawyerFaucetCloseV3Policy"),
    ("push-back-v3", "SawyerPushBackV3Policy"),
]

DMC4_STAGES = [
    {"name": "walker_walk_nom", "domain": "walker", "task": "walk", "mass": 1.0, "fric": 1.0, "grav": 1.0},
    {"name": "walker_run_heavy_slip", "domain": "walker", "task": "run", "mass": 2.2, "fric": 0.35, "grav": 1.0},
    {"name": "walker_stand_light_grip", "domain": "walker", "task": "stand", "mass": 0.45, "fric": 2.2, "grav": 0.8},
    {"name": "walker_walk_heavy_grav", "domain": "walker", "task": "walk", "mass": 3.0, "fric": 0.25, "grav": 1.4},
]

P0_1_ARMS = [
    "Oracle_FreshInit_T3",
    "Oracle_FreshInit_T4",
    "B0_Vanilla",
    "Veto1_WeightDecay",
    "Veto1a_GroupLN_LogitCap",
    "Veto1b_NaP_AdamW",
    "Veto1c_AdamW_wd1e-4_plus_Parseval",
]

P0_2_ARMS = [
    "Veto1_FIRE_NS10",
    "Veto1_FIRE_SVD",
    "Veto1b_FIRE_SVD_plus_50StepReplayAnchor",
    "Veto1a_R3_Centered_BiasLock_Orth_g002",
    "Veto1a_R3_Centered_BiasLock_Orth_g020",
    "Veto1_Naive_R3_plus_FIRE",
    "Veto1_SP",
    "IsoGauge_NoBiasLock",
    "Abl_RandomOrth_IsoGauge",
    "IsoGauge_WM_Full",
    "IsoGauge_WM_g020",
]


# ---------------------------------------------------------------------------
# Real Trajectory Collection (Zero Actor/Critic, Cached Deterministically)
# ---------------------------------------------------------------------------

def _collect_cw4_dataset(cache_path: Path, seed: int, n_train_eps: int = 30, n_val_eps: int = 10, ep_len: int = 150) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    import gymnasium as gym
    import metaworld  # noqa: F401
    from metaworld import policies as mw_policies

    tasks_data = []
    for t_idx, (env_name, pol_name) in enumerate(CW4_TASKS):
        env = gym.make("Meta-World/MT1", env_name=env_name)
        pol_cls = getattr(mw_policies, pol_name)
        policy = pol_cls()

        def _rollout_split(n_eps: int, seed_offset: int) -> Dict[str, np.ndarray]:
            obs_arr = np.zeros((n_eps, ep_len + 1, 39), dtype=np.float32)
            act_arr = np.zeros((n_eps, ep_len, 4), dtype=np.float32)
            rew_arr = np.zeros((n_eps, ep_len), dtype=np.float32)
            for ep in range(n_eps):
                ep_seed = seed * 10000 + t_idx * 1000 + seed_offset + ep
                rng = np.random.default_rng(ep_seed)
                obs, _ = env.reset(seed=int(ep_seed))
                obs_arr[ep, 0] = np.asarray(obs, dtype=np.float32)
                frac = float(ep) / float(max(1, n_eps))
                mode = "script_low" if frac < 0.4 else ("script_high" if frac < 0.7 else "smooth_rand")
                prev_a = np.zeros(4, dtype=np.float32)
                for step in range(ep_len):
                    if mode == "script_low":
                        a = np.asarray(policy.get_action(obs), dtype=np.float32) + rng.normal(0.0, 0.15, size=4).astype(np.float32)
                    elif mode == "script_high":
                        a = np.asarray(policy.get_action(obs), dtype=np.float32) + rng.normal(0.0, 0.45, size=4).astype(np.float32)
                    else:
                        prev_a = 0.7 * prev_a + 0.6 * rng.normal(0.0, 1.0, size=4).astype(np.float32)
                        a = prev_a
                    a = np.clip(a, -1.0, 1.0)
                    next_obs, r, term, trunc, _ = env.step(a)
                    act_arr[ep, step] = a
                    rew_arr[ep, step] = float(r)
                    obs_arr[ep, step + 1] = np.asarray(next_obs, dtype=np.float32)
                    obs = next_obs
                    if term or trunc:
                        obs, _ = env.reset(seed=int(ep_seed + 777 + step))
            return {"obs": obs_arr, "act": act_arr, "rew": rew_arr}

        tr = _rollout_split(n_train_eps, seed_offset=0)
        va = _rollout_split(n_val_eps, seed_offset=500)
        env.close()
        tasks_data.append({"name": env_name, "train": tr, "val": va})

    payload = {"suite": "CW4", "obs_dim": 39, "act_dim": 4, "ep_len": ep_len, "tasks": tasks_data}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


def _flatten_dmc_obs(obs_dict: Dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in sorted(obs_dict.keys())], axis=0)


def _collect_dmc4_dataset(cache_path: Path, seed: int, n_train_eps: int = 30, n_val_eps: int = 10, ep_len: int = 150) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    from dm_control import suite as dmc_suite

    tasks_data = []
    for t_idx, cfg in enumerate(DMC4_STAGES):
        def _rollout_split(n_eps: int, seed_offset: int) -> Dict[str, np.ndarray]:
            env = dmc_suite.load(cfg["domain"], cfg["task"], task_kwargs={"random": seed * 100 + t_idx * 10 + seed_offset})
            env.physics.model.body_mass[:] *= cfg["mass"]
            env.physics.model.geom_friction[:] *= cfg["fric"]
            env.physics.model.opt.gravity[2] *= cfg["grav"]
            act_dim = int(env.action_spec().shape[0])
            ts0 = env.reset()
            obs_dim = int(_flatten_dmc_obs(ts0.observation).shape[0])

            obs_arr = np.zeros((n_eps, ep_len + 1, obs_dim), dtype=np.float32)
            act_arr = np.zeros((n_eps, ep_len, act_dim), dtype=np.float32)
            rew_arr = np.zeros((n_eps, ep_len), dtype=np.float32)

            for ep in range(n_eps):
                ep_seed = seed * 20000 + t_idx * 1000 + seed_offset + ep
                rng = np.random.default_rng(ep_seed)
                ts = env.reset()
                obs_arr[ep, 0] = _flatten_dmc_obs(ts.observation)
                freqs = rng.uniform(0.05, 0.35, size=act_dim).astype(np.float32)
                phases = rng.uniform(0.0, 2.0 * math.pi, size=act_dim).astype(np.float32)
                amps = rng.uniform(0.4, 1.0, size=act_dim).astype(np.float32)
                prev_a = np.zeros(act_dim, dtype=np.float32)
                use_osc = (ep % 3) != 2
                for step in range(ep_len):
                    if use_osc:
                        a = amps * np.sin(freqs * float(step) + phases) + rng.normal(0.0, 0.25, size=act_dim).astype(np.float32)
                    else:
                        prev_a = 0.75 * prev_a + 0.55 * rng.normal(0.0, 1.0, size=act_dim).astype(np.float32)
                        a = prev_a
                    a = np.clip(a, -1.0, 1.0)
                    ts = env.step(a)
                    act_arr[ep, step] = a
                    rew_arr[ep, step] = float(ts.reward or 0.0)
                    obs_arr[ep, step + 1] = _flatten_dmc_obs(ts.observation)
            return {"obs": obs_arr, "act": act_arr, "rew": rew_arr}

        tr = _rollout_split(n_train_eps, seed_offset=0)
        va = _rollout_split(n_val_eps, seed_offset=500)
        tasks_data.append({"name": cfg["name"], "train": tr, "val": va})

    payload = {
        "suite": "DMC4",
        "obs_dim": int(tasks_data[0]["train"]["obs"].shape[-1]),
        "act_dim": int(tasks_data[0]["train"]["act"].shape[-1]),
        "ep_len": ep_len,
        "tasks": tasks_data,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


# ---------------------------------------------------------------------------
# Vectorized GPU Tensor Preparation & CRN Batch Streams
# ---------------------------------------------------------------------------

def _prepare_gpu_tensors(dataset: Dict[str, Any], device: torch.device) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    gpu_tasks = []
    tr_obs_all, tr_act_all, tr_rew_all = [], [], []
    for td in dataset["tasks"]:
        item = {"name": td["name"]}
        for split in ("train", "val"):
            item[split] = {
                "obs": torch.tensor(td[split]["obs"], dtype=torch.float32, device=device),
                "act": torch.tensor(td[split]["act"], dtype=torch.float32, device=device),
                "rew": torch.tensor(td[split]["rew"], dtype=torch.float32, device=device),
            }
        gpu_tasks.append(item)
        tr_obs_all.append(item["train"]["obs"])
        tr_act_all.append(item["train"]["act"])
        tr_rew_all.append(item["train"]["rew"])
    # Stacked [T_tasks, E, L(+1), D] for single-op vectorized GPU indexing!
    stacked_train = {
        "obs": torch.stack(tr_obs_all, dim=0),
        "act": torch.stack(tr_act_all, dim=0),
        "rew": torch.stack(tr_rew_all, dim=0),
    }
    return gpu_tasks, stacked_train


def _build_val_windows(split_dict: Dict[str, torch.Tensor], seq_len: int = 16, n_windows: int = 64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obs_all, act_all, rew_all = split_dict["obs"], split_dict["act"], split_dict["rew"]
    n_eps, ep_len, _ = act_all.shape
    max_start = ep_len - seq_len
    obs_w, act_w, rew_w = [], [], []
    per_ep = max(1, (n_windows + n_eps - 1) // n_eps)
    starts = np.linspace(0, max_start, num=per_ep, dtype=int)
    for ep in range(n_eps):
        for st in starts:
            if len(obs_w) >= n_windows:
                break
            obs_w.append(obs_all[ep, st : st + seq_len])
            act_w.append(act_all[ep, st : st + seq_len])
            rew_w.append(rew_all[ep, st : st + seq_len])
    return torch.stack(obs_w, dim=0), torch.stack(act_w, dim=0), torch.stack(rew_w, dim=0)


def _precompute_crn_indices(
    n_eps: int,
    ep_len: int,
    task_idx: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    replay_frac: float,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-generate exact CRN (task_ids, ep_ids, start_ids) on GPU once per task for 100x faster batching."""
    rng = np.random.default_rng(seed)
    n_past = 0 if (task_idx == 0 or replay_frac <= 0.0) else max(1, int(round(batch_size * replay_frac)))
    n_cur = batch_size - n_past

    t_ids = np.full((steps, batch_size), task_idx, dtype=np.int64)
    if n_past > 0:
        t_ids[:, n_cur:] = rng.integers(0, task_idx, size=(steps, n_past), dtype=np.int64)
    e_ids = rng.integers(0, n_eps, size=(steps, batch_size), dtype=np.int64)
    s_ids = rng.integers(0, ep_len - seq_len, size=(steps, batch_size), dtype=np.int64)

    return (
        torch.tensor(t_ids, dtype=torch.long, device=device),
        torch.tensor(e_ids, dtype=torch.long, device=device),
        torch.tensor(s_ids, dtype=torch.long, device=device),
    )


def _gather_batch_vec(
    stacked_train: Dict[str, torch.Tensor],
    t_row: torch.Tensor,
    e_row: torch.Tensor,
    s_row: torch.Tensor,
    arange_seq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_t = t_row.unsqueeze(1)
    idx_e = e_row.unsqueeze(1)
    idx_s = s_row.unsqueeze(1) + arange_seq.unsqueeze(0)
    return (
        stacked_train["obs"][idx_t, idx_e, idx_s],
        stacked_train["act"][idx_t, idx_e, idx_s],
        stacked_train["rew"][idx_t, idx_e, idx_s],
    )


def _sample_past_replay_pool(
    stacked_train: Dict[str, torch.Tensor],
    up_to_task_inclusive: int,
    n_seqs: int,
    seq_len: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    n_eps = stacked_train["act"].shape[1]
    ep_len = stacked_train["act"].shape[2]
    t_ids = np.array([i % (up_to_task_inclusive + 1) for i in range(n_seqs)], dtype=np.int64)
    e_ids = rng.integers(0, n_eps, size=n_seqs, dtype=np.int64)
    s_ids = rng.integers(0, ep_len - seq_len, size=n_seqs, dtype=np.int64)
    arange_seq = torch.arange(seq_len, device=device, dtype=torch.long)
    return _gather_batch_vec(
        stacked_train,
        torch.tensor(t_ids, device=device, dtype=torch.long),
        torch.tensor(e_ids, device=device, dtype=torch.long),
        torch.tensor(s_ids, device=device, dtype=torch.long),
        arange_seq,
    )


@torch.no_grad()
def evaluate_task_windows(
    model: nn.Module,
    val_obs: torch.Tensor,
    val_act: torch.Tensor,
    val_rew: torch.Tensor,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
    model.eval()
    roll = model.open_loop_rollout(val_obs, val_act, val_rew)
    obs_pred = roll["obs_preds"]
    rew_pred = roll["rew_preds"]

    obs_mse_1 = float(torch.mean((obs_pred[:, 1] - val_obs[:, 1]) ** 2).item())
    obs_mse_15 = float(torch.mean((obs_pred[:, 1:] - val_obs[:, 1:]) ** 2).item())
    obs_sym_mse_15 = float(torch.mean((ig.symlog(obs_pred[:, 1:]) - ig.symlog(val_obs[:, 1:])) ** 2).item())
    rew_mse_1 = float(torch.mean((rew_pred[:, 0] - val_rew[:, 0]) ** 2).item())
    rew_mse_15 = float(torch.mean((rew_pred[:, 1:] - val_rew[:, 1:]) ** 2).item())
    rew_sym_mse_15 = float(torch.mean((ig.symlog(rew_pred[:, 1:]) - ig.symlog(val_rew[:, 1:])) ** 2).item())

    if isinstance(model, ig.R2DreamerWM):
        val_loss, _ = model.compute_loss(val_obs, val_act, val_rew)
    else:
        val_loss, _ = model.compute_loss(val_obs, val_act, val_rew, horizon=5)
    model.train()

    return {
        "obs_mse_1step": obs_mse_1,
        "obs_mse_15step": obs_mse_15,
        "obs_sym_mse_15step": obs_sym_mse_15,
        "rew_mse_1step": rew_mse_1,
        "rew_mse_15step": rew_mse_15,
        "rew_sym_mse_15step": rew_sym_mse_15,
        "val_wm_loss": float(val_loss.item()),
    }, roll


# ---------------------------------------------------------------------------
# Single-Arm Runner
# ---------------------------------------------------------------------------

def _build_model_and_opt(
    arch: str,
    obs_dim: int,
    act_dim: int,
    arm: str,
    seed: int,
    device: torch.device,
) -> Tuple[nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logit_cap = arm == "Veto1a_GroupLN_LogitCap"
    wd = 1e-4 if arm in ("Veto1_WeightDecay", "Veto1b_NaP_AdamW", "Veto1c_AdamW_wd1e-4_plus_Parseval") else 0.0

    if arch == "r2dreamer":
        model = ig.R2DreamerWM(obs_dim=obs_dim, act_dim=act_dim, logit_cap=logit_cap).to(device=device, dtype=torch.float32)
        opt = ig.LaProp(model.parameters(), lr=4e-4, betas=(0.9, 0.99), eps=1e-12, weight_decay=wd)
    elif arch == "tdmpc2":
        model = ig.TDMPC2WM(obs_dim=obs_dim, act_dim=act_dim, logit_cap=logit_cap).to(device=device, dtype=torch.float32)
        param_groups = [
            {"params": model.encoder_params(), "lr": 3e-4 * 0.3},
            {"params": model.non_encoder_params(), "lr": 3e-4},
        ]
        if wd > 0.0:
            opt = torch.optim.AdamW(param_groups, weight_decay=wd)
        else:
            opt = torch.optim.Adam(param_groups, weight_decay=0.0)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return model, opt


def run_single_arm(
    arch: str,
    arm: str,
    gpu_tasks: List[Dict[str, Any]],
    stacked_train: Dict[str, torch.Tensor],
    crn_indices_by_task: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    val_windows: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    obs_dim: int,
    act_dim: int,
    steps_per_task: int,
    batch_size: int,
    seq_len: int,
    gamma: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    model, opt = _build_model_and_opt(arch, obs_dim, act_dim, arm, seed=seed, device=device)
    init_norms = ig.capture_initial_norms(model) if arm == "Veto1b_NaP_AdamW" else None
    use_parseval = arm == "Veto1c_AdamW_wd1e-4_plus_Parseval"

    is_oracle_t3 = arm == "Oracle_FreshInit_T3"
    is_oracle_t4 = arm == "Oracle_FreshInit_T4"
    task_indices = [2] if is_oracle_t3 else ([3] if is_oracle_t4 else [0, 1, 2, 3])
    is_rejuv_arm = arm in P0_2_ARMS
    arange_seq = torch.arange(seq_len, device=device, dtype=torch.long)

    torch.cuda.synchronize(device)
    t_arm_start = time.perf_counter()

    per_task_records: Dict[str, Any] = {}
    boundary_shocks: List[Dict[str, Any]] = []
    total_rejuv_s = 0.0
    total_warmup_s = 0.0
    has_any_nan = False

    for t_idx in task_indices:
        t_ids, e_ids, s_ids = crn_indices_by_task[t_idx]
        model.train()
        loss_trace = []
        first50_grad_norms: List[float] = []

        for step in range(steps_per_task):
            ob, ac, rw = _gather_batch_vec(stacked_train, t_ids[step], e_ids[step], s_ids[step], arange_seq)
            opt.zero_grad(set_to_none=True)
            if arch == "r2dreamer":
                loss, _ = model.compute_loss(ob, ac, rw, return_info=False)
            else:
                loss, _ = model.compute_loss(ob, ac, rw, horizon=5, return_info=False)
            if use_parseval:
                loss = loss + 0.01 * ig.parseval_reg_loss(model)
            loss.backward()
            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
            opt.step()
            if init_norms is not None:
                ig.apply_nap_projection(model, init_norms)
            # Only synchronize CPU-GPU on first 50 post-reset steps or checkpoints (avoids 7x/step sync stall!)
            if step < 50:
                first50_grad_norms.append(float(gnorm_t.item()))
                if not torch.isfinite(loss):
                    has_any_nan = True
                    break
            elif step in (steps_per_task // 2, steps_per_task - 1):
                if not torch.isfinite(loss):
                    has_any_nan = True
                    break
            if step in (0, steps_per_task // 2, steps_per_task - 1):
                loss_trace.append({"step": step, "loss": float(loss.item())})

        cur_metrics, _ = evaluate_task_windows(model, *val_windows[t_idx])
        past_evals = {}
        for prev_id in range(t_idx):
            pm, _ = evaluate_task_windows(model, *val_windows[prev_id])
            past_evals[f"T{prev_id + 1}"] = pm
        forensics = ig.compute_plasticity_forensics(model, *val_windows[t_idx])

        per_task_records[f"T{t_idx + 1}"] = {
            "task_name": gpu_tasks[t_idx]["name"],
            "cur_val": cur_metrics,
            "past_val_obs_mse_15step_mean": float(np.mean([v["obs_mse_15step"] for v in past_evals.values()])) if past_evals else None,
            "past_val_obs_sym_mse_15step_mean": float(np.mean([v["obs_sym_mse_15step"] for v in past_evals.values()])) if past_evals else None,
            "forensics": forensics,
            "loss_trace": loss_trace,
            "first50_grad_norm_max": float(max(first50_grad_norms)) if first50_grad_norms else 0.0,
            "first50_grad_norm_mean": float(np.mean(first50_grad_norms)) if first50_grad_norms else 0.0,
        }

        if (not is_oracle_t3) and (not is_oracle_t4) and t_idx < 3 and is_rejuv_arm:
            pre_rolls, pre_past_mse15, pre_past_sym15 = [], [], []
            for pid in range(t_idx + 1):
                pm, pr = evaluate_task_windows(model, *val_windows[pid])
                pre_rolls.append(pr)
                pre_past_mse15.append(pm["obs_mse_15step"])
                pre_past_sym15.append(pm["obs_sym_mse_15step"])
            pre_w_erank = forensics["weight_erank_mean"]
            pre_cov_frac = forensics["cov_erank_frac_mean"]

            rep_obs, rep_act, rep_rew = _sample_past_replay_pool(
                stacked_train, up_to_task_inclusive=t_idx, n_seqs=128, seq_len=seq_len, seed=seed * 500 + t_idx, device=device
            )
            torch.cuda.synchronize(device)
            rejuv_info = ig.apply_rejuvenation(
                method=arm,
                model=model,
                optimizer=opt,
                replay_obs=rep_obs,
                replay_act=rep_act,
                replay_rew=rep_rew,
                gamma=gamma,
            )
            torch.cuda.synchronize(device)
            total_rejuv_s += rejuv_info["rejuv_time_s"]

            z0_shocks, z15_shocks, obs15_shocks, post_past_mse15, post_past_sym15 = [], [], [], [], []
            for pid in range(t_idx + 1):
                pm_post, pr_post = evaluate_task_windows(model, *val_windows[pid])
                pr_pre = pre_rolls[pid]
                z0_shocks.append(float(torch.linalg.norm(pr_post["latents"][:, 0] - pr_pre["latents"][:, 0], dim=-1).mean().item()))
                z15_shocks.append(float(torch.linalg.norm(pr_post["latents"][:, -1] - pr_pre["latents"][:, -1], dim=-1).mean().item()))
                obs15_shocks.append(float(torch.linalg.norm(pr_post["obs_preds"][:, -1] - pr_pre["obs_preds"][:, -1], dim=-1).mean().item()))
                post_past_mse15.append(pm_post["obs_mse_15step"])
                post_past_sym15.append(pm_post["obs_sym_mse_15step"])

            pre_m, post_m = float(np.mean(pre_past_mse15)), float(np.mean(post_past_mse15))
            pre_s, post_s = float(np.mean(pre_past_sym15)), float(np.mean(post_past_sym15))

            shock_rec: Dict[str, Any] = {
                "boundary": f"T{t_idx + 1}->T{t_idx + 2}",
                "z0_shock": float(np.mean(z0_shocks)),
                "z15_shock": float(np.mean(z15_shocks)),
                "obs15_shock": float(np.mean(obs15_shocks)),
                "past_mse15_pre": pre_m,
                "past_mse15_post": post_m,
                "past_mse15_spike_ratio": float(post_m / max(pre_m, 1e-12)),
                "past_sym15_pre": pre_s,
                "past_sym15_post": post_s,
                "past_sym15_spike_ratio": float(post_s / max(pre_s, 1e-12)),
                "pre_reset_weight_erank": pre_w_erank,
                "pre_reset_cov_erank_frac": pre_cov_frac,
                **rejuv_info,
            }

            # P0-5 Steelman: Veto1b_FIRE_SVD_plus_50StepReplayAnchor
            if arm == "Veto1b_FIRE_SVD_plus_50StepReplayAnchor":
                t_w0 = time.perf_counter()
                wt_i, we_i, ws_i = _precompute_crn_indices(
                    stacked_train["act"].shape[1],
                    stacked_train["act"].shape[2],
                    t_idx,
                    steps=50,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    replay_frac=0.5 if t_idx > 0 else 0.0,
                    seed=seed * 900 + t_idx,
                    device=device,
                )
                model.train()
                for wstep in range(50):
                    wob, wac, wrw = _gather_batch_vec(stacked_train, wt_i[wstep], we_i[wstep], ws_i[wstep], arange_seq)
                    opt.zero_grad(set_to_none=True)
                    if arch == "r2dreamer":
                        wloss, _ = model.compute_loss(wob, wac, wrw)
                    else:
                        wloss, _ = model.compute_loss(wob, wac, wrw, horizon=5)
                    wloss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
                    opt.step()
                torch.cuda.synchronize(device)
                total_warmup_s += time.perf_counter() - t_w0
                pw_z15, pw_mse15 = [], []
                for pid in range(t_idx + 1):
                    pm_w, pr_w = evaluate_task_windows(model, *val_windows[pid])
                    pw_z15.append(float(torch.linalg.norm(pr_w["latents"][:, -1] - pre_rolls[pid]["latents"][:, -1], dim=-1).mean().item()))
                    pw_mse15.append(pm_w["obs_mse_15step"])
                shock_rec["post_anchor50_z15_shock"] = float(np.mean(pw_z15))
                shock_rec["post_anchor50_past_mse15_spike_ratio"] = float(np.mean(pw_mse15) / max(pre_m, 1e-12))

            post_fo = ig.compute_plasticity_forensics(model, *val_windows[t_idx + 1])
            shock_rec["post_reset_weight_erank"] = post_fo["weight_erank_mean"]
            shock_rec["post_reset_act_erank_incoming"] = post_fo["act_erank_mean"]
            shock_rec["post_reset_logit_jacobian"] = post_fo["logit_jacobian_norm"]
            boundary_shocks.append(shock_rec)

    torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_arm_start

    summary: Dict[str, Any] = {
        "arm": arm,
        "arch": arch,
        "has_any_nan": has_any_nan,
        "wall_clock_s": float(wall_s),
        "total_rejuv_s": float(total_rejuv_s),
        "total_warmup_s": float(total_warmup_s),
        "tasks": per_task_records,
        "boundary_shocks": boundary_shocks,
    }
    if boundary_shocks:
        summary["mean_z0_shock"] = float(np.mean([b["z0_shock"] for b in boundary_shocks]))
        summary["mean_z15_shock"] = float(np.mean([b["z15_shock"] for b in boundary_shocks]))
        summary["mean_obs15_shock"] = float(np.mean([b["obs15_shock"] for b in boundary_shocks]))
        summary["mean_past_mse15_spike_ratio"] = float(np.mean([b["past_mse15_spike_ratio"] for b in boundary_shocks]))
        summary["mean_past_sym15_spike_ratio"] = float(np.mean([b["past_sym15_spike_ratio"] for b in boundary_shocks]))
        summary["mean_post_reset_weight_erank"] = float(np.mean([b["post_reset_weight_erank"] for b in boundary_shocks]))
    return summary


# ---------------------------------------------------------------------------
# Gate P0-1 Summary
# ---------------------------------------------------------------------------

def summarize_p0_1(arm_results: Dict[str, Any]) -> Dict[str, Any]:
    o3 = arm_results["Oracle_FreshInit_T3"]["tasks"]["T3"]
    o4 = arm_results["Oracle_FreshInit_T4"]["tasks"]["T4"]
    out: Dict[str, Any] = {
        "oracle_T3": o3["cur_val"],
        "oracle_T4": o4["cur_val"],
        "oracle_T3_forensics": {k: v for k, v in o3["forensics"].items() if not isinstance(v, dict)},
        "oracle_T4_forensics": {k: v for k, v in o4["forensics"].items() if not isinstance(v, dict)},
        "arms": {},
    }
    for arm_name in (
        "B0_Vanilla",
        "Veto1_WeightDecay",
        "Veto1a_GroupLN_LogitCap",
        "Veto1b_NaP_AdamW",
        "Veto1c_AdamW_wd1e-4_plus_Parseval",
    ):
        if arm_name not in arm_results:
            continue
        t3 = arm_results[arm_name]["tasks"]["T3"]
        t4 = arm_results[arm_name]["tasks"]["T4"]

        def _deg(cur_v: float, orc_v: float) -> float:
            return 100.0 * (cur_v - orc_v) / max(orc_v, 1e-12)

        def _drop(cur_v: float, orc_v: float) -> float:
            return 100.0 * (orc_v - cur_v) / max(orc_v, 1e-12)

        rec = {
            "T3_obs15_deg_pct": _deg(t3["cur_val"]["obs_mse_15step"], o3["cur_val"]["obs_mse_15step"]),
            "T4_obs15_deg_pct": _deg(t4["cur_val"]["obs_mse_15step"], o4["cur_val"]["obs_mse_15step"]),
            "T3_obs_sym15_deg_pct": _deg(t3["cur_val"]["obs_sym_mse_15step"], o3["cur_val"]["obs_sym_mse_15step"]),
            "T4_obs_sym15_deg_pct": _deg(t4["cur_val"]["obs_sym_mse_15step"], o4["cur_val"]["obs_sym_mse_15step"]),
            "T3_rew15_deg_pct": _deg(t3["cur_val"]["rew_mse_15step"], o3["cur_val"]["rew_mse_15step"]),
            "T4_rew15_deg_pct": _deg(t4["cur_val"]["rew_mse_15step"], o4["cur_val"]["rew_mse_15step"]),
            "T3_wmloss_deg_pct": _deg(t3["cur_val"]["val_wm_loss"], o3["cur_val"]["val_wm_loss"]),
            "T4_wmloss_deg_pct": _deg(t4["cur_val"]["val_wm_loss"], o4["cur_val"]["val_wm_loss"]),
            "T4_weight_erank_drop_pct": _drop(t4["forensics"]["weight_erank_mean"], o4["forensics"]["weight_erank_mean"]),
            "T4_act_erank_drop_pct": _drop(t4["forensics"]["act_erank_mean"], o4["forensics"]["act_erank_mean"]),
            "T4_logit_jac_drop_pct": _drop(t4["forensics"]["logit_jacobian_norm"], o4["forensics"]["logit_jacobian_norm"]),
            "T4_cov_erank_frac_mean": t4["forensics"]["cov_erank_frac_mean"],
        }
        max_mse_deg = max(
            rec["T3_obs15_deg_pct"], rec["T4_obs15_deg_pct"],
            rec["T3_obs_sym15_deg_pct"], rec["T4_obs_sym15_deg_pct"],
            rec["T3_rew15_deg_pct"], rec["T4_rew15_deg_pct"],
        )
        max_struct_drop = max(
            rec["T4_weight_erank_drop_pct"], rec["T4_act_erank_drop_pct"], rec["T4_logit_jac_drop_pct"]
        )
        rec["max_mse_deg_pct"] = float(max_mse_deg)
        rec["max_struct_drop_pct"] = float(max_struct_drop)
        rec["exceeds_p0_1_threshold"] = bool(max_mse_deg >= 15.0 or max_struct_drop >= 25.0)
        out["arms"][arm_name] = rec

    b0_p = out["arms"]["B0_Vanilla"]["exceeds_p0_1_threshold"]
    gln_p = out["arms"]["Veto1a_GroupLN_LogitCap"]["exceeds_p0_1_threshold"]
    nap_p = out["arms"]["Veto1b_NaP_AdamW"]["exceeds_p0_1_threshold"]
    wd_p = out["arms"]["Veto1_WeightDecay"]["exceeds_p0_1_threshold"]
    out["p0_1_persists_beyond_groupln_nap"] = bool(b0_p and gln_p and nap_p)
    out["p0_1_persists_beyond_wd_too"] = bool(b0_p and gln_p and nap_p and wd_p)
    return out


def summarize_p0_2(arm_results: Dict[str, Any]) -> Dict[str, Any]:
    """Compare IsoGauge-WM against all Veto-1 steelmen & ablations per scope.json Gate P0-2 and P0-5."""
    out: Dict[str, Any] = {"arms": {}}
    for arm, rec in arm_results.items():
        if arm.startswith("Oracle_"):
            continue
        t3 = rec["tasks"]["T3"]
        t4 = rec["tasks"]["T4"]
        mean_t34_obs15 = 0.5 * (t3["cur_val"]["obs_mse_15step"] + t4["cur_val"]["obs_mse_15step"])
        mean_t34_sym15 = 0.5 * (t3["cur_val"]["obs_sym_mse_15step"] + t4["cur_val"]["obs_sym_mse_15step"])
        mean_t34_rew15 = 0.5 * (t3["cur_val"]["rew_mse_15step"] + t4["cur_val"]["rew_mse_15step"])
        out["arms"][arm] = {
            "T3_obs15": t3["cur_val"]["obs_mse_15step"],
            "T4_obs15": t4["cur_val"]["obs_mse_15step"],
            "mean_T34_obs15": float(mean_t34_obs15),
            "mean_T34_sym15": float(mean_t34_sym15),
            "mean_T34_rew15": float(mean_t34_rew15),
            "T4_past_obs15": t4["past_val_obs_mse_15step_mean"],
            "T4_past_sym15": t4["past_val_obs_sym_mse_15step_mean"],
            "T4_weight_erank": t4["forensics"]["weight_erank_mean"],
            "T4_act_erank": t4["forensics"]["act_erank_mean"],
            "T4_cov_erank_frac": t4["forensics"]["cov_erank_frac_mean"],
            "T4_logit_jac": t4["forensics"]["logit_jacobian_norm"],
            "T4_first50_grad_max": t4["first50_grad_norm_max"],
            "mean_z15_shock": rec.get("mean_z15_shock"),
            "mean_past_mse15_spike_ratio": rec.get("mean_past_mse15_spike_ratio"),
            "wall_clock_s": rec["wall_clock_s"],
            "wall_clock_ratio_vs_b0": rec.get("wall_clock_ratio_vs_b0"),
            "has_any_nan": rec.get("has_any_nan", False),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="AR112-01 Phase-0.0a Pure-WM Isolation Gate (P0-1..P0-5 patched)")
    ap.add_argument("--phase", choices=("p0_1", "p0_2", "all", "auto", "p0_1_minimal"), default="auto")
    ap.add_argument("--suites", nargs="+", default=["CW4", "DMC4"], choices=("CW4", "DMC4"))
    ap.add_argument("--archs", nargs="+", default=["tdmpc2", "r2dreamer"], choices=("r2dreamer", "tdmpc2"))
    ap.add_argument("--steps_per_task", type=int, default=600)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=16)
    ap.add_argument("--replay_frac", type=float, default=0.15)
    ap.add_argument("--gamma", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max_wall_s", type=float, default=385.0)
    ap.add_argument("--cache_dir", type=str, default="cache_phase0a")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    # Strict FP32 enforcement (G12)
    th.enforce_strict_fp32(seed=args.seed, deterministic=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_default_dtype() == torch.float32
    assert torch.cuda.is_available(), "CUDA GPU required!"

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    p0_unit = ig.verify_fp64_kkt_and_p0_patches()
    print(f"FP64 P0-1..P0-5 unit assertions PASSED: {p0_unit}", flush=True)

    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_total_start = time.perf_counter()

    datasets: Dict[str, Dict[str, Any]] = {}
    if "CW4" in args.suites:
        datasets["CW4"] = _collect_cw4_dataset(cache_dir / f"cw4_seed{args.seed}.pt", seed=args.seed)
    if "DMC4" in args.suites:
        datasets["DMC4"] = _collect_dmc4_dataset(cache_dir / f"dmc4_seed{args.seed}.pt", seed=args.seed)

    results: Dict[str, Any] = {
        "idea_id": "AR112-01",
        "phase": f"phase0_0a_{args.phase}_p0_patched",
        "zero_actor_critic": True,
        "p0_patches_applied": [
            "P0-1_nonneg_v_prop",
            "P0-2_wide_nullspace_orth",
            "P0-3_upstream_norm_tags",
            "P0-4_tight_jac_bound",
            "P0-5_r3_orth_steelmen_and_cov_erank",
        ],
        "strict_fp32": {
            "dtype": str(torch.get_default_dtype()),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "gpu_name": gpu_name,
        },
        "fp64_p0_assertions": p0_unit,
        "config": {
            "suites": args.suites,
            "archs": args.archs,
            "steps_per_task": args.steps_per_task,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "replay_frac": args.replay_frac,
            "gamma": args.gamma,
            "seed": args.seed,
            "max_wall_s": args.max_wall_s,
            "probe_seeds": [args.seed],
            "holdout_seeds": [201, 202, 203, 204, 205],
        },
        "runs": {},
        "p0_1_gate": {},
        "p0_2_summary": {},
        "budget_truncated": False,
    }

    # Pre-prepare GPU tensors and CRN indices for every suite
    suite_state: Dict[str, Any] = {}
    for suite_name in args.suites:
        ds = datasets[suite_name]
        gpu_tasks, stacked_train = _prepare_gpu_tensors(ds, device)
        val_windows = [_build_val_windows(t["val"], seq_len=args.seq_len, n_windows=64) for t in gpu_tasks]
        n_eps = int(stacked_train["act"].shape[1])
        ep_len = int(stacked_train["act"].shape[2])
        crn_indices_by_task = [
            _precompute_crn_indices(
                n_eps, ep_len, tid, args.steps_per_task, args.batch_size, args.seq_len, args.replay_frac, args.seed * 100 + tid * 17 + 7, device
            )
            for tid in range(4)
        ]
        all_possible_arms = list(P0_1_ARMS) + list(P0_2_ARMS)
        th.assert_arm_parity(
            {a: {"action_dim": ds["act_dim"], "obs_dim": ds["obs_dim"], "max_steps": ds["ep_len"], "action_limit": 1.0, "control_hz": 20} for a in all_possible_arms}
        )
        suite_state[suite_name] = {
            "ds": ds,
            "gpu_tasks": gpu_tasks,
            "stacked_train": stacked_train,
            "val_windows": val_windows,
            "crn_indices_by_task": crn_indices_by_task,
        }

    def _run_arms_for_pair(suite_name: str, arch: str, arm_list: List[str]) -> None:
        st = suite_state[suite_name]
        ds = st["ds"]
        run_key = f"{suite_name}__{arch}"
        results["runs"].setdefault(run_key, {})
        print(f"\n========== [{run_key}] (+{len(arm_list)} arms, {args.steps_per_task} steps/task, bs={args.batch_size}) ==========", flush=True)
        for arm in arm_list:
            if arm in results["runs"][run_key]:
                continue
            elapsed = time.perf_counter() - t_total_start
            if elapsed >= args.max_wall_s:
                results["budget_truncated"] = True
                print(f"  [BUDGET GUARD] Stopping cleanly before {arm} at {elapsed:.1f}s >= {args.max_wall_s:.1f}s", flush=True)
                return
            res = run_single_arm(
                arch=arch,
                arm=arm,
                gpu_tasks=st["gpu_tasks"],
                stacked_train=st["stacked_train"],
                crn_indices_by_task=st["crn_indices_by_task"],
                val_windows=st["val_windows"],
                obs_dim=ds["obs_dim"],
                act_dim=ds["act_dim"],
                steps_per_task=args.steps_per_task,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                gamma=args.gamma,
                seed=args.seed,
                device=device,
            )
            results["runs"][run_key][arm] = res
            t_last = "T3" if arm == "Oracle_FreshInit_T3" else "T4"
            cv = res["tasks"][t_last]["cur_val"]
            fo = res["tasks"][t_last]["forensics"]
            shk = f" z15={res['mean_z15_shock']:.5f} spk={res['mean_past_mse15_spike_ratio']:.2f}x" if "mean_z15_shock" in res else ""
            print(
                f"  {arm:38s} | {t_last} obs15={cv['obs_mse_15step']:.5f} sym15={cv['obs_sym_mse_15step']:.5f} "
                f"rew15={cv['rew_mse_15step']:.5f} | wR={fo['weight_erank_mean']:.1f} aR={fo['act_erank_mean']:.1f} "
                f"cF={fo['cov_erank_frac_mean']:.2f} J={fo['logit_jacobian_norm']:.4f} | {res['wall_clock_s']:.1f}s{shk}",
                flush=True,
            )
            # Incremental per-arm flush so a hard timeout never loses completed arms
            results["total_wall_clock_s"] = float(time.perf_counter() - t_total_start)
            results["total_gpuh"] = float(results["total_wall_clock_s"] / 3600.0)
            th.atomic_write_json_no_bom(out_path, results)

        if "B0_Vanilla" in results["runs"][run_key]:
            b0_s = results["runs"][run_key]["B0_Vanilla"]["wall_clock_s"]
            for arm, rec in results["runs"][run_key].items():
                rec["wall_clock_ratio_vs_b0"] = float(rec["wall_clock_s"] / max(b0_s, 1e-8))

        if all(a in results["runs"][run_key] for a in P0_1_ARMS):
            p01 = summarize_p0_1(results["runs"][run_key])
            results["p0_1_gate"][run_key] = p01
            print(
                f"  --> P0-1 [{run_key}]: beyond_GroupLN_NaP={p01['p0_1_persists_beyond_groupln_nap']} "
                f"beyond_WD={p01['p0_1_persists_beyond_wd_too']}",
                flush=True,
            )
            for an, av in p01["arms"].items():
                print(
                    f"      {an:34s}: obs15=({av['T3_obs15_deg_pct']:+.1f}%,{av['T4_obs15_deg_pct']:+.1f}%) "
                    f"sym15=({av['T3_obs_sym15_deg_pct']:+.1f}%,{av['T4_obs_sym15_deg_pct']:+.1f}%) "
                    f"rew15=({av['T3_rew15_deg_pct']:+.1f}%,{av['T4_rew15_deg_pct']:+.1f}%) "
                    f"wRdrop={av['T4_weight_erank_drop_pct']:+.1f}% aRdrop={av['T4_act_erank_drop_pct']:+.1f}% "
                    f"Jdrop={av['T4_logit_jac_drop_pct']:+.1f}%",
                    flush=True,
                )

        if any(a in results["runs"][run_key] for a in P0_2_ARMS):
            results["p0_2_summary"][run_key] = summarize_p0_2(results["runs"][run_key])

        # Incremental flush after every block
        results["total_wall_clock_s"] = float(time.perf_counter() - t_total_start)
        results["total_gpuh"] = float(results["total_wall_clock_s"] / 3600.0)
        th.atomic_write_json_no_bom(out_path, results)

    # Order pairs: fast TD-MPC2 first, then R2-Dreamer
    pairs = [(s, a) for a in args.archs for s in args.suites]

    if args.phase == "p0_1_minimal":
        min_pairs = [("DMC4", "tdmpc2"), ("DMC4", "r2dreamer"), ("CW4", "r2dreamer")]
        min_arms = ["Oracle_FreshInit_T4", "B0_Vanilla"]
        results["p0_1_minimal_summary"] = {}
        for s, a in min_pairs:
            if s not in args.suites or a not in args.archs:
                continue
            _run_arms_for_pair(s, a, min_arms)
            rk = f"{s}__{a}"
            if "Oracle_FreshInit_T4" in results["runs"].get(rk, {}) and "B0_Vanilla" in results["runs"].get(rk, {}):
                o4 = results["runs"][rk]["Oracle_FreshInit_T4"]["tasks"]["T4"]
                b0 = results["runs"][rk]["B0_Vanilla"]["tasks"]["T4"]
                def _deg(c_v: float, o_v: float) -> float:
                    return 100.0 * (c_v - o_v) / max(o_v, 1e-12)
                def _drp(c_v: float, o_v: float) -> float:
                    return 100.0 * (o_v - c_v) / max(o_v, 1e-12)
                srec = {
                    "T4_obs15_deg_pct": round(_deg(b0["cur_val"]["obs_mse_15step"], o4["cur_val"]["obs_mse_15step"]), 2),
                    "T4_sym15_deg_pct": round(_deg(b0["cur_val"]["obs_sym_mse_15step"], o4["cur_val"]["obs_sym_mse_15step"]), 2),
                    "T4_rew15_deg_pct": round(_deg(b0["cur_val"]["rew_mse_15step"], o4["cur_val"]["rew_mse_15step"]), 2),
                    "T4_wmloss_deg_pct": round(_deg(b0["cur_val"]["val_wm_loss"], o4["cur_val"]["val_wm_loss"]), 2),
                    "T4_weight_erank_drop_pct": round(_drp(b0["forensics"]["weight_erank_mean"], o4["forensics"]["weight_erank_mean"]), 2),
                    "T4_act_erank_drop_pct": round(_drp(b0["forensics"]["act_erank_mean"], o4["forensics"]["act_erank_mean"]), 2),
                    "T4_logit_jac_drop_pct": round(_drp(b0["forensics"]["logit_jacobian_norm"], o4["forensics"]["logit_jacobian_norm"]), 2),
                    "T4_cov_erank_frac_mean": round(b0["forensics"]["cov_erank_frac_mean"], 4),
                    "oracle_T4_obs15": o4["cur_val"]["obs_mse_15step"],
                    "b0_T4_obs15": b0["cur_val"]["obs_mse_15step"],
                    "oracle_T4_rew15": o4["cur_val"]["rew_mse_15step"],
                    "b0_T4_rew15": b0["cur_val"]["rew_mse_15step"],
                    "oracle_T4_logit_jac": o4["forensics"]["logit_jacobian_norm"],
                    "b0_T4_logit_jac": b0["forensics"]["logit_jacobian_norm"],
                    "oracle_T4_logit_margin": o4["forensics"]["logit_margin_mean"],
                    "b0_T4_logit_margin": b0["forensics"]["logit_margin_mean"],
                }
                max_mse = max(srec["T4_obs15_deg_pct"], srec["T4_sym15_deg_pct"], srec["T4_rew15_deg_pct"])
                max_str = max(srec["T4_weight_erank_drop_pct"], srec["T4_act_erank_drop_pct"], srec["T4_logit_jac_drop_pct"])
                srec["max_mse_deg_pct"] = max_mse
                srec["max_struct_drop_pct"] = max_str
                srec["p0_1_threshold_triggered"] = bool(max_mse >= 15.0 or max_str >= 25.0)
                results["p0_1_minimal_summary"][rk] = srec
                print(
                    f"  ==> P0-1 MINIMAL [{rk}]: triggered={srec['p0_1_threshold_triggered']} | "
                    f"obs15={srec['T4_obs15_deg_pct']:+.1f}% sym15={srec['T4_sym15_deg_pct']:+.1f}% "
                    f"rew15={srec['T4_rew15_deg_pct']:+.1f}% | wRdrop={srec['T4_weight_erank_drop_pct']:+.1f}% "
                    f"aRdrop={srec['T4_act_erank_drop_pct']:+.1f}% Jdrop={srec['T4_logit_jac_drop_pct']:+.1f}% "
                    f"(margin {srec['oracle_T4_logit_margin']:.2f}->{srec['b0_T4_logit_margin']:.2f})",
                    flush=True,
                )
                results["total_wall_clock_s"] = float(time.perf_counter() - t_total_start)
                results["total_gpuh"] = float(results["total_wall_clock_s"] / 3600.0)
                th.atomic_write_json_no_bom(out_path, results)
            if results["budget_truncated"]:
                break
    elif args.phase == "p0_1":
        for s, a in pairs:
            _run_arms_for_pair(s, a, list(P0_1_ARMS))
    elif args.phase == "p0_2":
        for s, a in pairs:
            _run_arms_for_pair(s, a, ["B0_Vanilla"] + list(P0_2_ARMS))
    elif args.phase == "all":
        for s, a in pairs:
            _run_arms_for_pair(s, a, list(P0_1_ARMS) + list(P0_2_ARMS))
    elif args.phase == "auto":
        # Step 1: Run P0-1 across all (suite, arch) pairs
        for s, a in pairs:
            _run_arms_for_pair(s, a, list(P0_1_ARMS))
            if results["budget_truncated"]:
                break

        # Decide which pairs passed P0-1
        passing_pairs = []
        for s, a in pairs:
            rk = f"{s}__{a}"
            g = results["p0_1_gate"].get(rk)
            if g and g.get("p0_1_persists_beyond_groupln_nap"):
                passing_pairs.append((s, a))

        results["p0_1_passing_pairs"] = [f"{s}__{a}" for s, a in passing_pairs]
        if not passing_pairs:
            results["auto_gate_decision"] = "STOP_FALSIFIED_P0_1"
            print("\n=== AUTO GATE DECISION: STOP_FALSIFIED_P0_1 (no (suite, arch) passed P0-1) ===", flush=True)
        else:
            results["auto_gate_decision"] = "PROCEED_P0_2"
            print(f"\n=== AUTO GATE: P0-1 PASSED on {results['p0_1_passing_pairs']} -> launching P0-2 steelmen ===", flush=True)
            for s, a in passing_pairs:
                _run_arms_for_pair(s, a, list(P0_2_ARMS))
                if results["budget_truncated"]:
                    break

    total_s = time.perf_counter() - t_total_start
    results["total_wall_clock_s"] = float(total_s)
    results["total_gpuh"] = float(total_s / 3600.0)
    th.atomic_write_json_no_bom(out_path, results)
    print(f"\nSaved final Phase-0.0a JSON to {out_path} ({total_s:.1f}s = {total_s / 3600.0:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
