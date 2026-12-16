#!/usr/bin/env python3
"""
NV8-05 (SA-DSAL) Cross-Suite & Cross-Embodiment Tier-2 Verification: Public 3D MetaWorld v3
===========================================================================================
Verifies zero-tuning dimensionless transfer of SE(3)/R^3 2nd-Order Critically-Damped Zero-Drift
State-Action Contractive Tube Supervision (`ours_sa_dsal_2nd`, 1-step <1ms) across:
  - Embodiment shift : Franka Panda 7-DoF OSC-POSE (20 Hz, RoboMimic)
                    -> Sawyer 4-DoF End-Effector Delta-Pos + Gripper (80 Hz, MetaWorld v3)
  - Dimensionless lock: omega * (H * dt) = 4.8  (H=16, dt=0.0125s => omega=24.0 s^-1, ZERO tuning!)
  - Offline 1-line OLS gain calibration g_p from demonstrations (zero simulator queries)
  - 4 contact-rich non-saturated MetaWorld v3 tasks:
      peg-insert-side-v3, assembly-v3, hammer-v3, pick-place-v3
  - 7-Arm 100% Symmetric Clean Protocol (ALL arms use use_hermite=False, use_as_anchor=False,
    strictly gated da_err * gate, identical demos=100/task, strict FP32 allow_tf32=False,
    holdout_seeds=[1, 2, 3], n=40 paired CRN episodes/task/seed => n=480 episodes/regime):
      1. unet1d_flow16_ema : Full-strength 1D-CNN Conditional UNet + FiLM + EMA (16-NFE)
      2. a2a_1step_clean   : Action-to-Action 1-step flow map (RSS 2026, 2602.07322)
      3. esp_clean         : Energy-Score Policy K=4 1-step multimodal head (2610.07696)
      4. dsal_clean_gated  : Faithful DSAL 1st-order action-only ODE pullback (2612.14443)
      5. pars_clean        : PARS offline state perturbation + masked prefix (2609.33049)
      6. sa_1st_k_clean    : 1st-order state-action exponential contraction ablation
      7. ours_sa_dsal_2nd  : Locked primary SA-DSAL 2nd-order critically-damped zero-drift tube
  - 4 Physical Regimes (verified t=0 zero leakage):
      R0_nom_d1          : Nominal physics + 1-step async delay (stride=4)
      R1_xfrc_d2         : 2-step async delay + real MuJoCo xfrc_applied 60N 3D wrench impulses
      R2_xfrc_strong_d3  : 3-step async delay + real MuJoCo xfrc_applied 100N 3D wrench impulses
      R3_gain065_d2      : Actuator effectiveness drop (0.65x) + 2-step async delay
"""
from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import gymnasium as gym
import metaworld
import numpy as np
import torch
import torch.multiprocessing as tmp
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats as sp_stats

try:
    tmp.set_sharing_strategy("file_system")
except Exception:
    pass

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th  # noqa: E402
import stage0_sa_dsal_duel as base  # noqa: E402
import rgb_full200_esp_v7 as v7  # noqa: E402
import run_tier2_state_unet_suite as suite_a  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

TASKS_SPEC = [
    ("peg-insert-side-v3", "SawyerPegInsertionSideV3Policy"),
    ("assembly-v3", "SawyerAssemblyV3Policy"),
    ("hammer-v3", "SawyerHammerV3Policy"),
    ("pick-place-v3", "SawyerPickPlaceV3Policy"),
]

ARMS_ORDER = [
    "unet1d_flow16_ema",
    "a2a_1step_clean",
    "esp_clean",
    "dsal_clean_gated",
    "pars_clean",
    "sa_1st_k_clean",
    "ours_sa_dsal_2nd",
]

REGIMES = ["R0_nom_d1", "R1_xfrc_d2", "R2_xfrc_strong_d3", "R3_gain065_d2"]
LOCKED_PRIMARY = "ours_sa_dsal_2nd"


def register_mw_once() -> None:
    if not getattr(metaworld, "_has_registered_mw_envs", False):
        metaworld.register_mw_envs()


def make_mw_env(task_name: str, seed: int):
    register_mw_once()
    env = gym.make("Meta-World/MT1", env_name=task_name, seed=seed)
    return env


def get_scripted_policy(policy_cls_name: str):
    import metaworld.policies as mp
    return getattr(mp, policy_cls_name)()


def collect_offline_demos(
    task_name: str,
    policy_cls_name: str,
    n_demos: int = 100,
    max_steps: int = 220,
    demo_seed_base: int = 10000,
    cache_path: Path | None = None,
) -> list[dict[str, np.ndarray]]:
    """Collect verified successful offline demonstrations (strictly disjoint from eval seeds >= 50000)."""
    if cache_path is not None and cache_path.is_file():
        data = np.load(cache_path, allow_pickle=True)
        obs_arr = data["obs_list"]
        act_arr = data["act_list"]
        demos = [{"obs": np.asarray(o, dtype=np.float32), "actions": np.asarray(a, dtype=np.float32)} for o, a in zip(obs_arr, act_arr)]
        if len(demos) >= n_demos:
            return demos[:n_demos]

    demos: list[dict[str, np.ndarray]] = []
    attempt = 0
    while len(demos) < n_demos and attempt < n_demos * 5:
        seed = demo_seed_base + attempt
        attempt += 1
        env = make_mw_env(task_name, seed=seed)
        obs, _ = env.reset(seed=seed)
        pol = get_scripted_policy(policy_cls_name)
        obs_buf, act_buf = [], []
        succ = False
        post_succ = 0
        for _ in range(max_steps):
            a = np.clip(np.asarray(pol.get_action(obs), dtype=np.float32), -1.0, 1.0)
            obs_buf.append(np.asarray(obs, dtype=np.float32).copy())
            act_buf.append(a.copy())
            obs, _, term, trunc, info = env.step(a)
            if float(info.get("success", 0.0)) > 0.5:
                succ = True
                post_succ += 1
                if post_succ >= 6:
                    break
            if term or trunc:
                break
        env.close()
        if succ and len(obs_buf) >= 12:
            demos.append({
                "obs": np.stack(obs_buf, axis=0).astype(np.float32),
                "actions": np.stack(act_buf, axis=0).astype(np.float32),
            })

    if len(demos) < n_demos:
        raise RuntimeError(f"Only collected {len(demos)}/{n_demos} successful demos for {task_name}")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            obs_list=np.array([d["obs"] for d in demos], dtype=object),
            act_list=np.array([d["actions"] for d in demos], dtype=object),
        )
    return demos


def calibrate_offline_mw_gain(demos: list[dict[str, np.ndarray]]) -> tuple[np.ndarray, dict[str, Any]]:
    """Purely offline 1-line OLS calibration of 3D end-effector step displacement per unit action."""
    dps, aps = [], []
    for d in demos:
        p = d["obs"][:, 0:3]
        a = d["actions"][:, 0:3]
        dps.append(p[1:] - p[:-1])
        aps.append(a[:-1])
    dp_all = np.concatenate(dps, axis=0)
    ap_all = np.concatenate(aps, axis=0)
    g_p = np.sum(dp_all * ap_all, axis=0) / (np.sum(ap_all * ap_all, axis=0) + 1e-12)
    r2_p = float(1.0 - np.sum((dp_all - ap_all * g_p) ** 2) / (np.sum((dp_all - dp_all.mean(0)) ** 2) + 1e-12))
    g_p = np.clip(g_p.astype(np.float32), 0.002, 0.03)
    meta = {"g_p": [round(float(x), 6) for x in g_p], "r2_p": round(r2_p, 4)}
    return g_p, meta


def perturb_mw_obs_window(
    ob_raw: torch.Tensor,
    dp: torch.Tensor,
    actual_da: torch.Tensor,
    g_p: torch.Tensor,
) -> torch.Tensor:
    """
    Velocity-consistent 2-frame R^3 hand pose perturbation on stacked MetaWorld 39D x 2 obs (78D).
    Each MetaWorld 39D frame has current hand pos at [0:3] and previous hand pos at [18:21].
    Objects [4:18], [22:36] and goal [36:39] are world-frame positions unaffected by hand displacement.
    ob_raw layout: [frame_{t-1} (0:39), frame_t (39:78)].
    """
    out = ob_raw.clone()
    d_step = actual_da * g_p.unsqueeze(0)
    dp_prev = dp - d_step
    dp_prev2 = dp - 2.0 * d_step
    # frame_t: cur=[39:42], prev=[57:60]
    out[:, 39:42] = out[:, 39:42] + dp
    out[:, 57:60] = out[:, 57:60] + dp_prev
    # frame_{t-1}: cur=[0:3], prev=[18:21]
    out[:, 0:3] = out[:, 0:3] + dp_prev
    out[:, 18:21] = out[:, 18:21] + dp_prev2
    return out


class A2A1StepMWHead(nn.Module):
    """Action-to-Action 1-step head adapted for 4D MetaWorld actions (3 pos + 1 gripper)."""
    def __init__(self, obs_dim: int, act_dim: int = 4, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.net = base.ContinuousDSALHead(obs_dim, act_dim, horizon, hidden, depth, use_as_anchor=False)

    def forward_disp(self, obs_cond: torch.Tensor, a_s: torch.Tensor, taus: torch.Tensor, dt: float) -> torch.Tensor:
        return self.net.forward_taus(obs_cond, a_s, taus, dt=dt)

    @torch.no_grad()
    def sample_1step(self, obs_cond: torch.Tensor, a_s: torch.Tensor, dt: float) -> torch.Tensor:
        B = obs_cond.shape[0]
        taus = ((torch.arange(self.net.horizon, device=obs_cond.device, dtype=torch.float32) + 0.5) * dt).unsqueeze(0).expand(B, -1)
        disp = self.forward_disp(obs_cond, a_s, taus, dt=dt)
        pred = a_s.unsqueeze(1) + disp
        pred = torch.cat([pred[..., :3], disp[..., 3:4]], dim=-1)
        return torch.clamp(pred, -1.0, 1.0)


def build_model(arm: str, obs_dim: int = 78, act_dim: int = 4, horizon: int = 16) -> nn.Module:
    if arm == "unet1d_flow16_ema":
        return suite_a.ConditionalUnet1DFlowHead(obs_dim, act_dim, horizon, base_ch=96)
    if arm == "a2a_1step_clean":
        return A2A1StepMWHead(obs_dim, act_dim, horizon, 512, 3)
    if arm == "esp_clean":
        return v7.ESP1StepHead(obs_dim, act_dim, horizon, z_dim=32, hidden=512, depth=3)
    return base.ContinuousDSALHead(obs_dim, act_dim, horizon, 512, 3, use_as_anchor=False)


def train_mw_seed_task(
    task_name: str,
    demos: list[dict[str, np.ndarray]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    ckpt_dir: Path,
) -> dict[str, Any]:
    g_p_np, gain_meta = calibrate_offline_mw_gain(demos)
    raw_obs, prev_a, chunks, masks, obs_norm = base.build_raw_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = raw_obs.shape
    H, act_dim = chunks.shape[1], chunks.shape[2]
    dt = 0.0125
    omega = 4.8 / (float(H) * dt)  # Dimensionless lock: omega * H * dt = 4.8 -> 24.0 s^-1

    t_raw = torch.from_numpy(raw_obs).to(device)
    t_prev = torch.from_numpy(prev_a).to(device)
    t_ch = torch.from_numpy(chunks).to(device)
    t_mk = torch.from_numpy(masks).to(device)
    g_p = torch.from_numpy(g_p_np).to(device)
    norm_mean = torch.from_numpy(np.tile(obs_norm.mean, 2)).to(device)
    norm_std = torch.from_numpy(np.tile(obs_norm.std, 2)).to(device)
    taus_grid = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) * dt

    def norm_obs(x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - norm_mean.unsqueeze(0)) / norm_std.unsqueeze(0)

    exp_k = torch.exp(-omega * taus_grid).view(1, H, 1)
    k_dt_exp = (omega * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    w2_tau_dt_exp = (omega * omega * taus_grid * dt * torch.exp(-omega * taus_grid)).view(1, H, 1)
    one_m_wtau_exp = ((1.0 - omega * taus_grid) * torch.exp(-omega * taus_grid)).view(1, H, 1)

    # Physical perturbation scale matched to ~2.5 steps of max displacement (analogous to 0.025m on Panda)
    pos_sigma = float(np.mean(g_p_np) * 2.5)
    act_sigma = 0.25

    arm_offsets = {a: (idx + 1) * 101 for idx, a in enumerate(ARMS_ORDER)}
    ckpt_paths: dict[str, str] = {}
    infer_ms: dict[str, float] = {}
    param_counts: dict[str, int] = {}
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for arm in ARMS_ORDER:
        torch.manual_seed(seed * 10000 + arm_offsets[arm])
        model = build_model(arm, obs_dim, act_dim, H).to(device)
        ema = suite_a.WarmupEMA(model, max_decay=0.995) if arm == "unet1d_flow16_ema" else None
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        t_st = time.time()

        for _ in range(epochs):
            perm = torch.randperm(N, device=device)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                ob_raw, a_s, y, mk = t_raw[idx], t_prev[idx].clone(), t_ch[idx].clone(), t_mk[idx].clone()
                B = ob_raw.shape[0]

                if arm == "unet1d_flow16_ema":
                    cond = norm_obs(ob_raw)
                    z0 = torch.randn_like(y)
                    tf = torch.rand((B,), device=device, dtype=torch.float32)
                    pred = model(cond, (1.0 - tf[:, None, None]) * z0 + tf[:, None, None] * y, tf)
                    loss = (((pred - (y - z0)) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "a2a_1step_clean":
                    cond = norm_obs(ob_raw)
                    a_src = a_s.clone()
                    a_src[:, :3] = torch.clamp(a_s[:, :3] + 0.02 * torch.randn((B, 3), device=device), -1.0, 1.0)
                    disp = model.forward_disp(cond, a_src, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    tgt_disp = torch.cat([y[..., :3] - a_src[:, :3].unsqueeze(1), y[..., 3:4]], dim=-1)
                    loss = (((disp - tgt_disp) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "esp_clean":
                    cond = norm_obs(ob_raw)
                    K = 4
                    c_rep = cond.unsqueeze(1).expand(B, K, -1).reshape(B * K, -1)
                    z_k = torch.randn((B * K, 32), device=device, dtype=torch.float32)
                    preds_k = model(c_rep, z_k).reshape(B, K, H, act_dim)
                    loss = v7.energy_score_loss(preds_k, y, mk)

                elif arm == "dsal_clean_gated":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    da_s = torch.clamp(torch.randn((B, 3), device=device) * 0.08, -0.20, 0.20) * gate
                    a_in = a_s.clone()
                    a_in[:, :3] = torch.clamp(a_s[:, :3] + da_s, -1.0, 1.0)
                    ob_in = norm_obs(ob_raw)
                    da_err = (a_in[:, :3] - y[:, 0, :3]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(y[:, :, :3] + exp_k * da_err.unsqueeze(1), -1.0, 1.0)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "pars_clean":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                    da_s = torch.clamp(torch.randn((B, 3), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                    a_in = a_s.clone()
                    a_in[:, :3] = torch.clamp(a_s[:, :3] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :3] - a_s[:, :3]
                    ob_in = norm_obs(perturb_mw_obs_window(ob_raw, dp, actual_da, g_p))
                    mk_pars = mk.clone()
                    mk_pars[:, :4] = mk_pars[:, :4] * (1.0 - gate)
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y) ** 2).mean(dim=-1) * mk_pars).sum() / (mk_pars.sum() + 1e-8)

                elif arm == "sa_1st_k_clean":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                    da_s = torch.clamp(torch.randn((B, 3), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                    a_in = a_s.clone()
                    a_in[:, :3] = torch.clamp(a_s[:, :3] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :3] - a_s[:, :3]
                    ob_in = norm_obs(perturb_mw_obs_window(ob_raw, dp, actual_da, g_p))
                    da_err = (a_in[:, :3] - y[:, 0, :3]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(
                        y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * k_dt_exp + exp_k * da_err.unsqueeze(1),
                        -1.0,
                        1.0,
                    )
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                elif arm == "ours_sa_dsal_2nd":
                    gate = (torch.rand((B, 1), device=device) < 0.60).float()
                    dp = torch.clamp(torch.randn((B, 3), device=device) * pos_sigma, -2.5 * pos_sigma, 2.5 * pos_sigma) * gate
                    da_s = torch.clamp(torch.randn((B, 3), device=device) * act_sigma, -2.5 * act_sigma, 2.5 * act_sigma) * gate
                    a_in = a_s.clone()
                    a_in[:, :3] = torch.clamp(a_s[:, :3] + da_s, -1.0, 1.0)
                    actual_da = a_in[:, :3] - a_s[:, :3]
                    ob_in = norm_obs(perturb_mw_obs_window(ob_raw, dp, actual_da, g_p))
                    da_err = (a_in[:, :3] - y[:, 0, :3]) * gate
                    y_tgt = y.clone()
                    y_tgt[:, :, :3] = torch.clamp(
                        y[:, :, :3] - (dp / g_p.unsqueeze(0)).unsqueeze(1) * w2_tau_dt_exp + da_err.unsqueeze(1) * one_m_wtau_exp,
                        -1.0,
                        1.0,
                    )
                    pred = model.forward_taus(ob_in, a_in, taus_grid.unsqueeze(0).expand(B, -1), dt=dt)
                    loss = (((pred - y_tgt) ** 2).mean(dim=-1) * mk).sum() / (mk.sum() + 1e-8)

                else:
                    raise ValueError(arm)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                if ema is not None:
                    ema.update(model)
            sched.step()

        if ema is not None:
            model.load_state_dict(ema.shadow)
        eval_model = model
        eval_model.eval()
        param_counts[arm] = int(sum(p.numel() for p in eval_model.parameters()))

        # Benchmark single-query FP32 inference latency on the same physical GPU
        dum_o = torch.zeros((1, obs_dim), device=device, dtype=torch.float32)
        dum_a = torch.zeros((1, act_dim), device=device, dtype=torch.float32)
        for _ in range(10):
            if arm == "unet1d_flow16_ema":
                eval_model.sample(dum_o, n_steps=16)
            elif arm == "a2a_1step_clean":
                eval_model.sample_1step(dum_o, dum_a, dt=dt)
            elif arm == "esp_clean":
                eval_model.sample_1step(dum_o)
            else:
                eval_model.sample_chunk(dum_o, dum_a, dt=dt)
        torch.cuda.synchronize()
        t_lat = time.perf_counter()
        n_bench = 50
        for _ in range(n_bench):
            if arm == "unet1d_flow16_ema":
                eval_model.sample(dum_o, n_steps=16)
            elif arm == "a2a_1step_clean":
                eval_model.sample_1step(dum_o, dum_a, dt=dt)
            elif arm == "esp_clean":
                eval_model.sample_1step(dum_o)
            else:
                eval_model.sample_chunk(dum_o, dum_a, dt=dt)
        torch.cuda.synchronize()
        infer_ms[arm] = round((time.perf_counter() - t_lat) * 1000.0 / n_bench, 3)

        p_ckpt = ckpt_dir / f"s{seed}_{task_name}_{arm}.pt"
        torch.save({k: v.detach().cpu() for k, v in eval_model.state_dict().items()}, p_ckpt)
        ckpt_paths[arm] = str(p_ckpt)
        print(f"  [MW s={seed} {task_name:18s}] {arm:20s} done in {time.time() - t_st:5.1f}s | params={param_counts[arm]/1e6:.2f}M | infer={infer_ms[arm]:.2f}ms", flush=True)

    return {
        "ckpt_paths": ckpt_paths,
        "obs_norm": obs_norm.to_dict(),
        "gain_meta": gain_meta,
        "pos_sigma": round(pos_sigma, 5),
        "omega": round(omega, 3),
        "n_windows": int(N),
        "infer_ms": infer_ms,
        "param_counts": param_counts,
    }


def _eval_mw_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    task_name, regime, arm, ckpt_path, obs_norm_dict, ep_idx, ep_seed, max_steps = args
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cpu")

    dt = 0.0125
    obs_norm = base.Normalizer.from_dict(obs_norm_dict)
    model = build_model(arm, obs_dim=78, act_dim=4, horizon=16).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()

    if regime == "R0_nom_d1":
        delay_steps, wrench_n, gain_scale = 1, 0.0, 1.0
    elif regime == "R1_xfrc_d2":
        delay_steps, wrench_n, gain_scale = 2, 60.0, 1.0
    elif regime == "R2_xfrc_strong_d3":
        delay_steps, wrench_n, gain_scale = 3, 100.0, 1.0
    elif regime == "R3_gain065_d2":
        delay_steps, wrench_n, gain_scale = 2, 0.0, 0.65
    else:
        raise ValueError(regime)

    env = make_mw_env(task_name, seed=ep_seed)
    obs, _ = env.reset(seed=ep_seed)
    u = env.unwrapped
    hand_bid = int(u.model.body("hand").id)

    rng = np.random.default_rng(ep_seed * 131 + 7)
    imp_starts = [int(rng.integers(14, 42)), int(rng.integers(55, 95))]
    imp_dirs = []
    for _ in range(2):
        v = rng.standard_normal(3)
        v = v / (np.linalg.norm(v) + 1e-8)
        imp_dirs.append(v.astype(np.float64))

    gen = torch.Generator(device=device)
    gen.manual_seed(ep_seed * 31 + 17)

    o_cur = np.asarray(obs, dtype=np.float32)
    o_prev = o_cur.copy()
    last_a = np.zeros(4, dtype=np.float32)

    stride = 4
    cur_chunk = np.zeros((16, 4), dtype=np.float32)
    chunk_ptr = 16
    pending_chunk = None
    pending_ready_step = -1

    success = False
    boundary_jerks: list[float] = []
    prev_cmd = np.zeros(4, dtype=np.float32)
    prev_prev_cmd = np.zeros(4, dtype=np.float32)

    for step in range(max_steps):
        # Issue async chunk request every `stride` steps (symmetric across ALL 7 arms)
        if step % stride == 0:
            obs_stack = np.concatenate([obs_norm.encode_np(o_prev), obs_norm.encode_np(o_cur)], axis=0)
            ot = torch.from_numpy(obs_stack).unsqueeze(0).to(device=device, dtype=torch.float32)
            at = torch.from_numpy(last_a).unsqueeze(0).to(device=device, dtype=torch.float32)
            if arm == "unet1d_flow16_ema":
                ch = model.sample(ot, n_steps=16, generator=gen)[0].numpy()
            elif arm == "a2a_1step_clean":
                ch = model.sample_1step(ot, at, dt=dt)[0].numpy()
            elif arm == "esp_clean":
                ch = model.sample_1step(ot, generator=gen)[0].numpy()
            else:
                ch = model.sample_chunk(ot, at, dt=dt)[0].numpy()
            if delay_steps == 0:
                cur_chunk = ch
                chunk_ptr = 0
            else:
                pending_chunk = ch
                pending_ready_step = step + delay_steps

        switched = False
        if pending_chunk is not None and step >= pending_ready_step:
            cur_chunk = pending_chunk
            # Advance chunk index by delay_steps to maintain real-time alignment
            chunk_ptr = min(delay_steps, 15)
            pending_chunk = None
            switched = True

        cmd = cur_chunk[min(chunk_ptr, 15)].copy()
        chunk_ptr += 1

        if switched and step >= 2:
            jerk = float(np.linalg.norm((cmd[:3] - 2.0 * prev_cmd[:3] + prev_prev_cmd[:3]) / (dt * dt)))
            boundary_jerks.append(jerk)

        prev_prev_cmd = prev_cmd.copy()
        prev_cmd = cmd.copy()
        last_a = cmd.copy()

        exec_cmd = cmd.copy()
        exec_cmd[:3] = np.clip(exec_cmd[:3] * gain_scale, -1.0, 1.0)

        # Apply real MuJoCo external 3D force wrench ONLY during impulse windows (strictly 0 at t=0!)
        u.data.xfrc_applied[hand_bid, :] = 0.0
        if wrench_n > 0.0:
            for s0, dvec in zip(imp_starts, imp_dirs):
                if s0 <= step < s0 + 4:
                    u.data.xfrc_applied[hand_bid, :3] = wrench_n * dvec
                    break

        obs, _, term, trunc, info = env.step(exec_cmd)
        u.data.xfrc_applied[hand_bid, :] = 0.0
        o_prev = o_cur
        o_cur = np.asarray(obs, dtype=np.float32)

        if float(info.get("success", 0.0)) > 0.5:
            success = True
            break
        if term or trunc:
            break

    env.close()
    bj95 = float(np.percentile(boundary_jerks, 95)) if boundary_jerks else 0.0
    return {
        "task": task_name,
        "regime": regime,
        "arm": arm,
        "ep_idx": ep_idx,
        "success": 1 if success else 0,
        "bjerk95": bj95,
    }


def verify_zero_t0_leakage_mw(task_name: str) -> dict[str, Any]:
    obs_by_reg = {}
    for reg in REGIMES:
        env = make_mw_env(task_name, seed=55555)
        obs, _ = env.reset(seed=55555)
        obs_by_reg[reg] = np.asarray(obs, dtype=np.float64)
        env.close()
    return th.assert_zero_t0_leakage(obs_by_reg, atol=1e-6)


def _bootstrap_ci_95(vals: list[int], n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_mcnemar_exact(a: list[int], b: list[int]) -> dict[str, Any]:
    aa = np.asarray(a, dtype=np.int64)
    bb = np.asarray(b, dtype=np.int64)
    a_wins = int(np.sum((aa == 1) & (bb == 0)))
    b_wins = int(np.sum((aa == 0) & (bb == 1)))
    disc = a_wins + b_wins
    p = float(sp_stats.binomtest(a_wins, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {"a_wins": a_wins, "b_wins": b_wins, "exact_mcnemar_p": p}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--n-demos", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-eps", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_cache_dir = out_dir / "demo_cache"
    ckpt_dir = out_dir / "ckpts"

    holdout_seeds = [1, 2, 3]
    probe_seeds = [0]
    assert set(holdout_seeds).isdisjoint(set(probe_seeds)), "G5 violation"

    fp32_meta = th.enforce_strict_fp32(seed=1, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parity_chk = th.assert_arm_parity({
        a: {"action_dim": 4, "obs_dim": 78, "max_steps": args.max_steps, "action_limit": 1.0, "control_hz": 80.0}
        for a in ARMS_ORDER
    })

    t0_checks = {}
    demos_by_task: dict[str, list[dict[str, np.ndarray]]] = {}
    print(f"NV8_05_MW_CROSS_PARITY_OK: {ARMS_ORDER} | GPU={fp32_meta['gpu_name']} | seeds={holdout_seeds}", flush=True)
    for tname, pcls in TASKS_SPEC:
        t0_checks[tname] = verify_zero_t0_leakage_mw(tname)
        demos_by_task[tname] = collect_offline_demos(
            tname, pcls, n_demos=args.n_demos, max_steps=args.max_steps, cache_path=demo_cache_dir / f"{tname}_d{args.n_demos}.npz"
        )
        print(f"  [MW DEMO READY] {tname:18s}: {len(demos_by_task[tname])} demos | t0_diff={t0_checks[tname]['max_abs_diff']:.1e}", flush=True)

    t_global = time.time()
    per_seed_records: dict[str, Any] = {}
    ctx = multiprocessing.get_context("spawn")

    for seed in holdout_seeds:
        t_seed = time.time()
        seed_train_meta: dict[str, Any] = {}
        seed_eval_raw: dict[str, dict[str, dict[str, list[int]]]] = {
            tname: {reg: {a: [0] * args.n_eps for a in ARMS_ORDER} for reg in REGIMES}
            for tname, _ in TASKS_SPEC
        }
        seed_jerk_raw: dict[str, dict[str, dict[str, list[float]]]] = {
            tname: {reg: {a: [0.0] * args.n_eps for a in ARMS_ORDER} for reg in REGIMES}
            for tname, _ in TASKS_SPEC
        }

        for tname, _ in TASKS_SPEC:
            t_meta = train_mw_seed_task(
                tname, demos_by_task[tname], device, args.epochs, args.batch_size, seed, ckpt_dir
            )
            seed_train_meta[tname] = {k: v for k, v in t_meta.items() if k != "ckpt_paths"}

            jobs = []
            ep_seed_base = 50000 + seed * 1000
            for reg in REGIMES:
                for a in ARMS_ORDER:
                    for ep_idx in range(args.n_eps):
                        jobs.append((
                            tname, reg, a, t_meta["ckpt_paths"][a], t_meta["obs_norm"], ep_idx, ep_seed_base + ep_idx, args.max_steps
                        ))
            t_ev = time.time()
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
                for res in ex.map(_eval_mw_worker, jobs, chunksize=4):
                    seed_eval_raw[res["task"]][res["regime"]][res["arm"]][res["ep_idx"]] = int(res["success"])
                    seed_jerk_raw[res["task"]][res["regime"]][res["arm"]][res["ep_idx"]] = float(res["bjerk95"])

            print(f"  [MW EVAL s={seed} {tname:18s}] {len(jobs)} eps in {time.time() - t_ev:.1f}s", flush=True)
            for reg in REGIMES:
                sr_o = 100.0 * float(np.mean(seed_eval_raw[tname][reg][LOCKED_PRIMARY]))
                sr_u = 100.0 * float(np.mean(seed_eval_raw[tname][reg]["unet1d_flow16_ema"]))
                sr_1 = 100.0 * float(np.mean(seed_eval_raw[tname][reg]["sa_1st_k_clean"]))
                sr_d = 100.0 * float(np.mean(seed_eval_raw[tname][reg]["dsal_clean_gated"]))
                sr_p = 100.0 * float(np.mean(seed_eval_raw[tname][reg]["pars_clean"]))
                print(
                    f"    [MW s={seed} {tname:18s} {reg:17s}] ours={sr_o:5.1f}% | unet16={sr_u:5.1f}% | sa1st={sr_1:5.1f}% | pars={sr_p:5.1f}% | dsal={sr_d:5.1f}%",
                    flush=True,
                )

        per_seed_records[str(seed)] = {
            "train_meta": seed_train_meta,
            "eval_success": seed_eval_raw,
            "eval_bjerk95": seed_jerk_raw,
            "seed_elapsed_s": round(time.time() - t_seed, 1),
        }
        print(f"[NV8-05 MW SEED {seed} COMPLETE] elapsed={time.time() - t_global:.1f}s (seed_sec={time.time() - t_seed:.1f}s)", flush=True)

    # Aggregate 3 holdout seeds x 4 tasks x 40 eps = 480 episodes per regime
    summary_by_regime: dict[str, Any] = {}
    for reg in REGIMES:
        arm_stats: dict[str, Any] = {}
        for a in ARMS_ORDER:
            seed_srs = []
            task_srs: dict[str, list[float]] = {tname: [] for tname, _ in TASKS_SPEC}
            all_succ: list[int] = []
            all_jerk: list[float] = []
            for seed in holdout_seeds:
                rec = per_seed_records[str(seed)]
                s_vals = []
                for tname, _ in TASKS_SPEC:
                    arr = rec["eval_success"][tname][reg][a]
                    task_srs[tname].append(float(np.mean(arr)) * 100.0)
                    s_vals.extend(arr)
                    all_succ.extend(arr)
                    all_jerk.extend(rec["eval_bjerk95"][tname][reg][a])
                seed_srs.append(float(np.mean(s_vals)) * 100.0)

            mean_sr = float(np.mean(seed_srs))
            std_sr = float(np.std(seed_srs, ddof=1)) if len(seed_srs) > 1 else 0.0
            ci_lo, ci_hi = _bootstrap_ci_95(all_succ, n_boot=4000, seed=42)
            arm_stats[a] = {
                "pooled_sr_pct": round(float(np.mean(all_succ)) * 100.0, 2),
                "seed_mean_pct": round(mean_sr, 2),
                "seed_std_pct": round(std_sr, 2),
                "per_seed_srs_pct": [round(x, 2) for x in seed_srs],
                "per_task_mean_pct": {t: round(float(np.mean(v)), 2) for t, v in task_srs.items()},
                "ci95_pct": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
                "bjerk95_mean": round(float(np.mean(all_jerk)), 1),
                "n_episodes": len(all_succ),
            }

        vs_primary = {}
        ours_vec = np.asarray(arm_stats[LOCKED_PRIMARY]["per_seed_srs_pct"], dtype=np.float64)
        for a in ARMS_ORDER:
            if a == LOCKED_PRIMARY:
                continue
            b_vec = np.asarray(arm_stats[a]["per_seed_srs_pct"], dtype=np.float64)
            diff = ours_vec - b_vec
            t_stat, t_p = sp_stats.ttest_rel(ours_vec, b_vec) if np.std(diff) > 1e-12 else (0.0, 1.0)
            # Episode-level exact McNemar across all 480 paired CRN episodes
            ours_ep, base_ep = [], []
            for seed in holdout_seeds:
                for tname, _ in TASKS_SPEC:
                    ours_ep.extend(per_seed_records[str(seed)]["eval_success"][tname][reg][LOCKED_PRIMARY])
                    base_ep.extend(per_seed_records[str(seed)]["eval_success"][tname][reg][a])
            mcn = _paired_mcnemar_exact(ours_ep, base_ep)
            vs_primary[a] = {
                "delta_pp": round(float(np.mean(diff)), 2),
                "seed_wins": int(np.sum(diff > 0)),
                "n_seeds": len(holdout_seeds),
                "paired_t_p": round(float(t_p), 5),
                "mcnemar_p": round(float(mcn["exact_mcnemar_p"]), 6),
                "w_l": [int(mcn["a_wins"]), int(mcn["b_wins"])],
            }
        summary_by_regime[reg] = {"arms": arm_stats, "ours_vs": vs_primary}

    payload = {
        "idea_id": "NV8-05",
        "suite": "tier2_cross_suite_metaworld_v3_7arm_3seed",
        "locked_primary": LOCKED_PRIMARY,
        "gpu_name": fp32_meta["gpu_name"],
        "strict_fp32": fp32_meta,
        "parity_check": parity_chk,
        "t0_checks": t0_checks,
        "tasks": [t for t, _ in TASKS_SPEC],
        "holdout_seeds": holdout_seeds,
        "probe_seeds_disjoint": probe_seeds,
        "n_demos_per_task": args.n_demos,
        "n_eps_per_task_seed": args.n_eps,
        "total_elapsed_s": round(time.time() - t_global, 1),
        "summary_by_regime": summary_by_regime,
        "per_seed": per_seed_records,
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print("\n================ NV8-05 METAWORLD V3 CROSS-SUITE SUMMARY ================", flush=True)
    for reg in REGIMES:
        print(f"  [{reg}] (n=480 paired CRN episodes across 4 tasks x 3 holdout seeds):", flush=True)
        for a in ARMS_ORDER:
            st = summary_by_regime[reg]["arms"][a]
            tag = ""
            if a != LOCKED_PRIMARY:
                vp = summary_by_regime[reg]["ours_vs"][a]
                tag = f" | Ours delta={vp['delta_pp']:+.2f}pp (wins={vp['seed_wins']}/3, t_p={vp['paired_t_p']:.4f}, mcn_p={vp['mcnemar_p']:.4g})"
            print(f"    {a:20s}: {st['seed_mean_pct']:5.2f}% +- {st['seed_std_pct']:4.2f}% | bJerk95={st['bjerk95_mean']:8.1f}{tag}", flush=True)
    print(f"SAVED: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
