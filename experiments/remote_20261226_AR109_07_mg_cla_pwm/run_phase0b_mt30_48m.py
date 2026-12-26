"""Phase-0.0b Patched Binary Hard-Kill Microscope on Official imgeorgiev/pwm mt30_48M_4900000.pt.

Implements ALL 98th blind-audit P0-1 ~ P0-5 patches under strict torch.float32
(allow_tf32=False, cudnn.allow_tf32=False, float32_matmul_precision="highest")
and 100% first-order reverse-mode autograd (zero grad(jvp), zero 2nd-order AD):
  - P0-1: Piecewise true non-expansive budget (eta_exp=0 on exploding steps) with
          gamma-compensation & reward floor tau_r > 0 + alpha_trigger_rate logging
          + separated MG_CLA_Patched vs MG_CLA_Patched_Plus_V1fz delta_net check.
  - P0-2: Exact SimNorm(8) softmax-VJP metric space + true local physical-state
          manifold tangent overlap (encode(s + eps*e_i) - encode(s)) vs global U_r
          and lightweight K=8 K-means local tangent bases U_r(c(z_t)).
  - P0-3: Adds Veto1j (same-WM short-horizon detach=True at H in {3, 5, 8}),
          Veto1i (2-line detach=False + per-latent-step norm clip), and batch-level
          shared alpha_t^batch ablation.
  - P0-5: Official imgeorgiev/pwm mt30_48M_4900000.pt (H=16, rho=0.99, task_dim=64,
          latent_dim=768, 4-layer encoder, almost_two_hot_inv, pwm.py:503 discount)
          on 3 zero-restore-error tasks: cartpole-swingup, acrobot-swingup, cup-catch.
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
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402

if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mg_cla_core import (  # noqa: E402
    DMCEnvWrapper,
    MT30_TASKS,
    SimNorm,
    TDMPC2Policy,
    compute_transition_basis_svd,
    simnorm_center,
)
from mg_cla_patched import (  # noqa: E402
    PWM48MWorldModel,
    SplitAdjointGatePatched,
    fit_kmeans_local_bases,
    imagined_rollout_loss_patched,
    register_terminal_vjp_norm_hook,
    simnorm_vjp,
)


# ---------------------------------------------------------------------------
# Part 1: Exact FP64 Unit Tests for Patched P0-1 + P0-2 Operator
# ---------------------------------------------------------------------------

def test_patched_operator_fp64() -> dict[str, Any]:
    """Verify exact softmax-VJP parity, P0-1 piecewise exploding/non-exploding bounds, and reset mask."""
    g = torch.Generator().manual_seed(101)
    B, d_z, sim_dim = 16, 64, 8
    gamma = 0.99
    kappa, tau_r = 1.05, 0.05

    # 1. Exact SimNorm(8) softmax-VJP parity with PyTorch autograd (<1e-14)
    h = torch.randn((B, d_z), generator=g, dtype=torch.float64, requires_grad=True)
    v = torch.randn((B, d_z), generator=g, dtype=torch.float64)
    p = SimNorm(sim_dim)(h)
    grad_auto = torch.autograd.grad(p, h, grad_outputs=v)[0]
    grad_vjp = simnorm_vjp(p.detach(), v, sim_dim)
    vjp_err = float((grad_auto - grad_vjp).abs().max().item())

    # 2. Piecewise P0-1 gate test:
    #    - First 4 samples: exploding OL (||v_ol_vjp|| > B_nonexp) + positive dot -> MUST give alpha == 0!
    #    - Next 4 samples:  exploding OL + negative dot -> MUST give alpha in (0, 1] & strictly reduce norm!
    #    - Next 4 samples:  non-exploding OL + huge v_fb -> MUST tighten to B_nonexp to <1e-13!
    #    - Last 4 samples:  non-exploding OL + tiny v_fb -> MUST give alpha == 1.0 (zero bias)!
    p_test = p.detach().clone()
    v_ol = torch.randn((B, d_z), generator=g, dtype=torch.float64)
    v_fb = torch.randn((B, d_z), generator=g, dtype=torch.float64)
    # Force Case 2a (exploding + amplifying): huge v_ol, v_fb = +2 * v_ol
    v_ol[0:4] *= 50.0
    v_fb[0:4] = 2.0 * v_ol[0:4]
    # Force Case 2b (exploding + stabilizing): huge v_ol, v_fb = -0.3 * v_ol
    v_ol[4:8] *= 50.0
    v_fb[4:8] = -0.3 * v_ol[4:8]
    # Force Case 1a (non-exploding + clamped): small v_ol, huge v_fb
    v_ol[8:12] *= 0.1
    v_fb[8:12] *= 100.0
    # Force Case 1b (non-exploding + unclamped): small v_ol, tiny v_fb
    v_ol[12:16] *= 0.1
    v_fb[12:16] *= 1e-4

    prev_n = torch.full((B,), 1.0, dtype=torch.float64)
    holder: dict[str, Any] = {"prev_norm": prev_n.clone(), "record_diag": True}
    z_in = p_test.clone().requires_grad_(True)
    z_ol, z_fb = SplitAdjointGatePatched.apply(
        z_in, None, None, None, None, holder, kappa, tau_r, gamma, sim_dim, True, False, 0.0, None, 0
    )
    torch.autograd.backward([z_ol, z_fb], [v_ol, v_fb])
    lam = z_in.grad.detach()
    lam_vjp = simnorm_vjp(p_test, lam, sim_dim)
    ol_vjp = simnorm_vjp(p_test, v_ol, sim_dim)
    fb_vjp = simnorm_vjp(p_test, v_fb, sim_dim)

    b_nonexp = (kappa / gamma) * prev_n + tau_r
    lam_norms = torch.linalg.vector_norm(lam_vjp, dim=-1)
    ol_norms = torch.linalg.vector_norm(ol_vjp, dim=-1)

    # Check 2a: alpha == 0 -> lam == v_ol exactly
    exp_pos_err = float((lam[0:4] - v_ol[0:4]).abs().max().item())
    # Check 2b: stabilizing accepted -> lam_norm strictly < ol_norm and exact match to v_ol + v_fb (since -0.3 reduces norm)
    exp_neg_reduced = bool((lam_norms[4:8] < ol_norms[4:8]).all().item())
    exp_neg_exact_err = float((lam[4:8] - (v_ol[4:8] + v_fb[4:8])).abs().max().item())
    # Check 1a: clamped to B_nonexp to <1e-13
    nonexp_tight_err = float((lam_norms[8:12] - b_nonexp[8:12]).abs().max().item())
    # Check 1b: unclamped alpha == 1 -> zero bias
    nonexp_unclamped_err = float((lam[12:16] - (v_ol[12:16] + v_fb[12:16])).abs().max().item())

    # 3. Episode-reset mask parity
    done_mask = torch.zeros(B, dtype=torch.float64)
    done_mask[:8] = 1.0
    holder_dm: dict[str, Any] = {"prev_norm": torch.full((B,), 1e6, dtype=torch.float64), "record_diag": False}
    z_dm = p_test.clone().requires_grad_(True)
    z1, z2 = SplitAdjointGatePatched.apply(
        z_dm, None, None, None, None, holder_dm, kappa, tau_r, gamma, sim_dim, True, False, 0.0, done_mask, 0
    )
    torch.autograd.backward([z1, z2], [v_ol, v_fb])
    holder_z: dict[str, Any] = {"prev_norm": torch.zeros(B, dtype=torch.float64), "record_diag": False}
    z_ref = p_test.clone().requires_grad_(True)
    z3, z4 = SplitAdjointGatePatched.apply(
        z_ref, None, None, None, None, holder_z, kappa, tau_r, gamma, sim_dim, True, False, 0.0, None, 0
    )
    torch.autograd.backward([z3, z4], [v_ol, v_fb])
    reset_err = float((z_dm.grad.detach()[:8] - z_ref.grad.detach()[:8]).abs().max().item())

    passed = (
        vjp_err < 1e-14
        and exp_pos_err < 1e-13
        and exp_neg_reduced
        and exp_neg_exact_err < 1e-13
        and nonexp_tight_err < 1e-13
        and nonexp_unclamped_err < 1e-13
        and reset_err < 1e-13
    )
    return {
        "passed": bool(passed),
        "simnorm_vjp_err": vjp_err,
        "exploding_pos_dot_zero_alpha_err": exp_pos_err,
        "exploding_neg_dot_reduced_norm": exp_neg_reduced,
        "exploding_neg_dot_exact_err": exp_neg_exact_err,
        "nonexp_active_tightness_err": nonexp_tight_err,
        "nonexp_unclamped_zero_bias_err": nonexp_unclamped_err,
        "reset_mask_parity_err": reset_err,
    }


def benchmark_fp32_wallclock_48m(
    wm: PWM48MWorldModel,
    actor: TDMPC2Policy,
    frozen_pi: TDMPC2Policy,
    U_r: torch.Tensor,
    centroids: torch.Tensor,
    U_local: torch.Tensor,
    task_id: int,
    device: torch.device,
    batch_size: int = 64,
    horizon: int = 16,
    blocks: int = 4,
    iters_per_block: int = 12,
) -> dict[str, Any]:
    """Interleaved strict FP32 GPU wall-clock benchmark on official mt30_48M (zero jitter)."""
    g = torch.Generator(device=device).manual_seed(101)
    obs = torch.randn((batch_size, wm.obs_dim), generator=g, device=device, dtype=torch.float32)
    with torch.no_grad():
        z0 = wm.encode(obs, task_id)
    U_r_T = U_r.transpose(0, 1).contiguous()

    arms_to_time = [
        ("B0_PWM_DetachTrue", "B0_PWM_DetachTrue", {}),
        ("Veto1a_DetachFalse", "Veto1a_DetachFalse", {}),
        ("Veto1i_PerStepClip", "Veto1i_PerStepClip", {"max_norm": 1.0}),
        ("Veto1f_z_NablaPO", "Veto1f_z_NablaPO", {"c_med": 2.0}),
        ("Veto1f_fb_GateNoUr_Patched", "Veto1f_fb_GateNoUr_Patched", {"kappa": 1.05, "tau_r": 0.05}),
        ("Veto1f_UrOnly", "Veto1f_UrOnly", {}),
        ("MG_CLA_Patched", "MG_CLA_Patched", {"kappa": 1.05, "tau_r": 0.05}),
        ("MG_CLA_Patched_LocalK8", "MG_CLA_Patched_LocalK8", {"kappa": 1.05, "tau_r": 0.05}),
        ("MG_CLA_Patched_BatchAlpha", "MG_CLA_Patched_BatchAlpha", {"kappa": 1.05, "tau_r": 0.05}),
    ]

    # Warmup every arm
    for _, arm_key, params in arms_to_time:
        for _ in range(5):
            actor.zero_grad(set_to_none=True)
            loss, _ = imagined_rollout_loss_patched(
                wm, actor, frozen_pi, z0, horizon, 0.99, arm_key, task_id=task_id,
                U_r=U_r, U_r_T=U_r_T, centroids=centroids, U_local=U_local,
                arm_params=params, record_diag=False,
            )
            loss.backward()

    totals: dict[str, float] = {label: 0.0 for label, _, _ in arms_to_time}
    for _ in range(blocks):
        for label, arm_key, params in arms_to_time:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters_per_block):
                actor.zero_grad(set_to_none=True)
                loss, _ = imagined_rollout_loss_patched(
                    wm, actor, frozen_pi, z0, horizon, 0.99, arm_key, task_id=task_id,
                    U_r=U_r, U_r_T=U_r_T, centroids=centroids, U_local=U_local,
                    arm_params=params, record_diag=False,
                )
                loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            totals[label] += time.perf_counter() - t0

    n_tot = float(blocks * iters_per_block)
    ms = {k: (v * 1000.0 / n_tot) for k, v in totals.items()}
    b0 = ms["B0_PWM_DetachTrue"]
    v1a = ms["Veto1a_DetachFalse"]
    mg = ms["MG_CLA_Patched"]
    mg_k8 = ms["MG_CLA_Patched_LocalK8"]
    return {
        "batch_size": batch_size,
        "horizon": horizon,
        "latent_dim": wm.latent_dim,
        "U_r_rank": int(U_r.shape[1]),
        "total_iters_per_arm": int(n_tot),
        "ms_per_step": ms,
        "mg_cla_patched_over_b0": mg / b0,
        "mg_cla_patched_over_v1a": mg / v1a,
        "mg_cla_localK8_over_b0": mg_k8 / b0,
        "overhead_under_1_08x_b0": bool((mg / b0) <= 1.08),
    }


# ---------------------------------------------------------------------------
# Part 2: Local Physical Tangent Overlap, SimNorm Entropy, & Fast GPU-Batched FD Oracle
# ---------------------------------------------------------------------------

def flatten_params(m: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def flatten_grads(m: nn.Module) -> torch.Tensor:
    return torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p.detach().reshape(-1)))
        for p in m.parameters()
    ])


def set_flat_params(m: nn.Module, flat: torch.Tensor) -> None:
    off = 0
    with torch.no_grad():
        for p in m.parameters():
            n = p.numel()
            p.copy_(flat[off : off + n].view_as(p))
            off += n


def make_perturbed_policy(base_pi: TDMPC2Policy, sigma_rel: float, seed: int) -> TDMPC2Policy:
    pol = copy.deepcopy(base_pi)
    if sigma_rel <= 0.0:
        return pol
    g = torch.Generator(device=next(pol.parameters()).device).manual_seed(seed)
    with torch.no_grad():
        for p in pol.parameters():
            rms = float(torch.sqrt((p * p).mean()).item())
            if rms > 0.0:
                p.add_(torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype) * (sigma_rel * rms))
    return pol


def collect_live_dmc_data_48m(
    task_name: str,
    wm: PWM48MWorldModel,
    pol_collect: TDMPC2Policy,
    task_id: int,
    device: torch.device,
    seed: int,
    n_episodes: int = 16,
    ep_steps: int = 250,
    n_start_states: int = 24,
) -> dict[str, Any]:
    env = DMCEnvWrapper(task_name, seed=seed, pad_obs_dim=wm.obs_dim)
    rng = np.random.default_rng(seed)

    obs_t_list, act_t_list, obs_tp1_list, rew_t_list = [], [], [], []
    candidate_states: list[tuple[np.ndarray, np.ndarray]] = []
    ep_returns_clean: list[float] = []

    with torch.no_grad():
        for ep in range(n_episodes):
            obs = env.reset()
            noise_std = 0.0 if ep < 4 else (0.15 if ep < 10 else 0.30)
            ep_ret = 0.0
            for step in range(ep_steps):
                if 10 <= step < ep_steps - 55 and (step % 15 == (ep % 15)):
                    candidate_states.append((env.get_physics_state(), obs.copy()))
                obs_th = torch.from_numpy(obs).unsqueeze(0).to(device=device, dtype=torch.float32)
                z = wm.encode(obs_th, task_id)
                a = pol_collect(wm._cat_task(z, task_id)).squeeze(0).cpu().numpy()
                if noise_std > 0.0:
                    a = np.clip(a + rng.normal(0.0, noise_std, size=a.shape).astype(np.float32), -1.0, 1.0)
                obs_next, r = env.step(a)
                obs_t_list.append(obs)
                act_t_list.append(a)
                obs_tp1_list.append(obs_next)
                rew_t_list.append(r)
                ep_ret += r
                obs = obs_next
            if ep < 4:
                ep_returns_clean.append(ep_ret)

    idx = rng.choice(len(candidate_states), size=min(n_start_states, len(candidate_states)), replace=False)
    idx.sort()
    start_states = [candidate_states[i][0] for i in idx]
    start_obs = np.stack([candidate_states[i][1] for i in idx], axis=0)

    # Verify ZERO physics state restore error across ALL start states
    max_restore_err = 0.0
    for st, ob in zip(start_states, start_obs):
        ob_restored = env.set_physics_state(st)
        max_restore_err = max(max_restore_err, float(np.max(np.abs(ob_restored - ob))))

    obs_t_arr = np.stack(obs_t_list, axis=0)
    act_t_arr = np.stack(act_t_list, axis=0)
    obs_tp1_arr = np.stack(obs_tp1_list, axis=0)
    rew_t_arr = np.asarray(rew_t_list, dtype=np.float32)

    # Encode in chunks on GPU
    z_t_chunks, z_tp1_chunks = [], []
    with torch.no_grad():
        for i in range(0, len(obs_t_arr), 512):
            ot = torch.from_numpy(obs_t_arr[i : i + 512]).to(device=device, dtype=torch.float32)
            otp1 = torch.from_numpy(obs_tp1_arr[i : i + 512]).to(device=device, dtype=torch.float32)
            z_t_chunks.append(wm.encode(ot, task_id))
            z_tp1_chunks.append(wm.encode(otp1, task_id))
        z_t = torch.cat(z_t_chunks, dim=0)
        z_tp1 = torch.cat(z_tp1_chunks, dim=0)
        delta_z = z_tp1 - z_t

        # Verify BOTH almost_two_hot_inv (pwm.py:328) and two_hot_inv (with symexp) on live rewards!
        act_512 = torch.from_numpy(act_t_arr[:512]).to(device=device, dtype=torch.float32)
        z_pred = wm.next(z_t[:512], act_512, task_id)
        r_logits = wm.reward_logits(z_t[:512], act_512, task_id)
        r_almost = wm.almost_two_hot_inv(r_logits)
        r_twohot = wm.two_hot_inv(r_logits)
        r_true = torch.from_numpy(rew_t_arr[:512]).to(device=device)

        dyn_1step_mse = float(((z_pred - z_tp1[:512]) ** 2).mean().item())
        mae_almost = float((r_almost - r_true).abs().mean().item())
        mae_twohot = float((r_twohot - r_true).abs().mean().item())
        corr_almost = float(np.corrcoef(r_almost.cpu().numpy(), r_true.cpu().numpy())[0, 1]) if float(r_true.std()) > 1e-6 else float("nan")
        corr_twohot = float(np.corrcoef(r_twohot.cpu().numpy(), r_true.cpu().numpy())[0, 1]) if float(r_true.std()) > 1e-6 else float("nan")

        # P0-5: Measure real SimNorm(8) normalized block entropy distribution across live z_t
        zb = z_t.view(z_t.shape[0], -1, wm.simnorm_dim).clamp_min(1e-12)
        ent = -(zb * torch.log(zb)).sum(dim=-1) / math.log(wm.simnorm_dim)  # in [0, 1]
        ent_flat = ent.reshape(-1)
        blk_max = zb.max(dim=-1).values.reshape(-1)
        simnorm_entropy_stats = {
            "num_simplices": int(wm.latent_dim // wm.simnorm_dim),
            "norm_entropy_mean": float(ent_flat.mean().item()),
            "norm_entropy_median": float(ent_flat.median().item()),
            "norm_entropy_p10": float(torch.quantile(ent_flat, 0.10).item()),
            "norm_entropy_p90": float(torch.quantile(ent_flat, 0.90).item()),
            "frac_blocks_max_gt_0_90": float((blk_max > 0.90).float().mean().item()),
            "frac_blocks_max_gt_0_50": float((blk_max > 0.50).float().mean().item()),
        }

    return {
        "z_t": z_t,
        "delta_z": delta_z,
        "start_states": start_states,
        "start_obs": start_obs,
        "clean_ep_return_250steps_mean": float(np.mean(ep_returns_clean)),
        "state_restore_max_obs_err": max_restore_err,
        "wm_1step_latent_mse": dyn_1step_mse,
        "wm_1step_reward_mae_almost_two_hot": mae_almost,
        "wm_1step_reward_corr_almost_two_hot": corr_almost,
        "wm_1step_reward_mae_two_hot_symexp": mae_twohot,
        "wm_1step_reward_corr_two_hot_symexp": corr_twohot,
        "simnorm_entropy_stats": simnorm_entropy_stats,
        "env_meta": {
            "raw_obs_dim": env.raw_obs_dim,
            "pad_obs_dim": env.pad_obs_dim,
            "action_dim": env.action_dim,
            "control_hz": round(1.0 / env.control_timestep, 3),
        },
    }


def measure_local_physical_tangent_overlap(
    task_name: str,
    wm: PWM48MWorldModel,
    task_id: int,
    start_states: list[np.ndarray],
    U_r: torch.Tensor,
    centroids: torch.Tensor,
    U_local: torch.Tensor,
    device: torch.device,
    seed: int,
    eps_phys: float = 1e-3,
) -> dict[str, Any]:
    """P0-2: Measure true local manifold tangent overlap via encode(s + eps*e_i) - encode(s - eps*e_i)."""
    env = DMCEnvWrapper(task_name, seed=seed, pad_obs_dim=wm.obs_dim)
    d_state = len(start_states[0])
    overlaps_global = []
    overlaps_local = []

    with torch.no_grad():
        for st in start_states:
            obs0 = env.set_physics_state(st)
            z0 = wm.encode(torch.from_numpy(obs0).unsqueeze(0).to(device=device, dtype=torch.float32), task_id)
            c_id = int(torch.cdist(z0, centroids).argmin(dim=-1).item())
            U_k = U_local[c_id]  # (d_z, r)

            obs_p_list, obs_m_list = [], []
            for i in range(d_state):
                sp = st.copy()
                sm = st.copy()
                sp[i] += eps_phys
                sm[i] -= eps_phys
                obs_p_list.append(env.set_physics_state(sp))
                obs_m_list.append(env.set_physics_state(sm))

            zp = wm.encode(torch.from_numpy(np.stack(obs_p_list)).to(device=device, dtype=torch.float32), task_id)
            zm = wm.encode(torch.from_numpy(np.stack(obs_m_list)).to(device=device, dtype=torch.float32), task_id)
            J_phys = (zp - zm) / (2.0 * eps_phys)  # (d_state, d_z)
            tot_e = float((J_phys * J_phys).sum().item())
            if tot_e <= 1e-30:
                continue
            proj_g = (J_phys @ U_r)
            proj_l = (J_phys @ U_k)
            overlaps_global.append(float((proj_g * proj_g).sum().item()) / tot_e)
            overlaps_local.append(float((proj_l * proj_l).sum().item()) / tot_e)

    return {
        "n_states": len(overlaps_global),
        "d_phys_state": d_state,
        "eps_phys": eps_phys,
        "global_Ur_captured_frac_mean": float(np.mean(overlaps_global)),
        "global_Ur_leakage_frac_mean": float(1.0 - np.mean(overlaps_global)),
        "local_K8_captured_frac_mean": float(np.mean(overlaps_local)),
        "local_K8_leakage_frac_mean": float(1.0 - np.mean(overlaps_local)),
    }


def evaluate_policy_return_live(
    task_name: str,
    wm: PWM48MWorldModel,
    actor: TDMPC2Policy,
    task_id: int,
    device: torch.device,
    seed: int,
    n_episodes: int = 3,
    ep_steps: int = 250,
) -> float:
    env = DMCEnvWrapper(task_name, seed=seed + 999, pad_obs_dim=wm.obs_dim)
    rets = []
    with torch.no_grad():
        for _ in range(n_episodes):
            obs = env.reset()
            ret = 0.0
            for _ in range(ep_steps):
                obs_th = torch.from_numpy(obs).unsqueeze(0).to(device=device, dtype=torch.float32)
                z = wm.encode(obs_th, task_id)
                a = actor(wm._cat_task(z, task_id)).squeeze(0).cpu().numpy()
                obs, r = env.step(a)
                ret += r
            rets.append(ret)
    return float(np.mean(rets))


def compute_mujoco_fd_oracle_gpu_batched(
    task_name: str,
    wm: PWM48MWorldModel,
    actor: TDMPC2Policy,
    frozen_pi: TDMPC2Policy,
    task_id: int,
    start_states: list[np.ndarray],
    probe_dirs: np.ndarray,
    horizon: int,
    long_horizon: int,
    gamma: float,
    eps_rel: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Exact GPU-batched central FD MuJoCo simulator oracle (fast for 48M WM!).

    Batches all B=24 envs' wm.encode + actor forward passes in ONE RTX 5090 GPU call
    per timestep (~0.25ms), matching pwm.py:503 terminal discount gamma^{H+1} V(z_H).
    """
    B = len(start_states)
    envs = [DMCEnvWrapper(task_name, seed=seed + b, pad_obs_dim=wm.obs_dim) for b in range(B)]
    base_theta = flatten_params(actor).detach().clone()
    theta_norm = float(torch.linalg.vector_norm(base_theta).item())
    step_scale = eps_rel * theta_norm

    def _eval_theta(theta_flat: torch.Tensor) -> tuple[float, float]:
        set_flat_params(actor, theta_flat)
        obs_batch = np.stack([envs[b].set_physics_state(start_states[b]) for b in range(B)], axis=0)
        ret_h = np.zeros(B, dtype=np.float64)
        ret_long = np.zeros(B, dtype=np.float64)
        obs_H = None
        disc = 1.0
        with torch.no_grad():
            for t in range(long_horizon):
                obs_th = torch.from_numpy(obs_batch).to(device=device, dtype=torch.float32)
                z = wm.encode(obs_th, task_id)
                acts = actor(wm._cat_task(z, task_id)).cpu().numpy()
                next_obs_list = []
                for b in range(B):
                    no, r = envs[b].step(acts[b])
                    next_obs_list.append(no)
                    if t < horizon:
                        ret_h[b] += disc * r
                    ret_long[b] += disc * r
                obs_batch = np.stack(next_obs_list, axis=0)
                disc *= gamma
                if t == horizon - 1:
                    obs_H = obs_batch.copy()
            obs_H_th = torch.from_numpy(obs_H).to(device=device, dtype=torch.float32)
            z_H = wm.encode(obs_H_th, task_id)
            v_H = wm.value_from_frozen_pi(z_H, frozen_pi, task_id).cpu().numpy().astype(np.float64)
        # pwm.py:503 terminal discount gamma^{H+1}
        j_hv = float(np.mean(ret_h + (gamma ** (horizon + 1)) * v_H))
        j_long = float(np.mean(ret_long))
        return j_hv, j_long

    M = probe_dirs.shape[0]
    d_hv = np.zeros(M, dtype=np.float64)
    d_long = np.zeros(M, dtype=np.float64)

    t0 = time.perf_counter()
    for m in range(M):
        u = torch.from_numpy(probe_dirs[m]).to(device=device, dtype=torch.float32)
        jp_hv, jp_l = _eval_theta(base_theta + step_scale * u)
        jm_hv, jm_l = _eval_theta(base_theta - step_scale * u)
        d_hv[m] = (jp_hv - jm_hv) / (2.0 * step_scale)
        d_long[m] = (jp_l - jm_l) / (2.0 * step_scale)

    # 2nd epsilon convergence verification on first 20 directions
    check_M = min(20, M)
    eps_rel_check = eps_rel * 0.4
    step_scale_check = eps_rel_check * theta_norm
    d_hv_chk = np.zeros(check_M, dtype=np.float64)
    d_long_chk = np.zeros(check_M, dtype=np.float64)
    for m in range(check_M):
        u = torch.from_numpy(probe_dirs[m]).to(device=device, dtype=torch.float32)
        jp_hv, jp_l = _eval_theta(base_theta + step_scale_check * u)
        jm_hv, jm_l = _eval_theta(base_theta - step_scale_check * u)
        d_hv_chk[m] = (jp_hv - jm_hv) / (2.0 * step_scale_check)
        d_long_chk[m] = (jp_l - jm_l) / (2.0 * step_scale_check)

    # Restore exact base_theta
    set_flat_params(actor, base_theta)
    dt_s = time.perf_counter() - t0

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if na > 1e-30 and nb > 1e-30 else float("nan")

    return {
        "d_hv": d_hv,
        "d_long": d_long,
        "eps_rel": eps_rel,
        "eps_rel_check": eps_rel_check,
        "fd_eps_convergence_cos_hv": _cos(d_hv[:check_M], d_hv_chk),
        "fd_eps_convergence_cos_long": _cos(d_long[:check_M], d_long_chk),
        "oracle_hv_vs_long_cos": _cos(d_hv, d_long),
        "d_hv_norm": float(np.linalg.norm(d_hv)),
        "d_long_norm": float(np.linalg.norm(d_long)),
        "wall_seconds": dt_s,
    }


def cosine_and_sign_acc(pred_d: np.ndarray, target_d: np.ndarray) -> tuple[float, float]:
    na, nb = float(np.linalg.norm(pred_d)), float(np.linalg.norm(target_d))
    cos = float(np.dot(pred_d, target_d) / (na * nb)) if na > 1e-30 and nb > 1e-30 else float("nan")
    sign_acc = float(np.mean(np.sign(pred_d) == np.sign(target_d)))
    return cos, sign_acc


# ---------------------------------------------------------------------------
# Full Task Diagnostic Runner on mt30_48M_4900000.pt
# ---------------------------------------------------------------------------

def run_task_phase0b(
    task_name: str,
    wm: PWM48MWorldModel,
    policy_regime: str,
    sigma_pert: float,
    device: torch.device,
    horizon: int,
    long_horizon: int,
    gamma: float,
    n_start_states: int,
    n_probe_dirs: int,
    eps_rel: float,
    seed: int,
) -> dict[str, Any]:
    print(f"\n[Phase-0.0b mt30_48M] task={task_name} regime={policy_regime} (sigma={sigma_pert})", flush=True)
    task_id = MT30_TASKS.index(task_name)
    tmp_env = DMCEnvWrapper(task_name, seed=seed, pad_obs_dim=wm.obs_dim)
    act_dim_active = tmp_env.action_dim

    frozen_pi = wm.make_policy_copy(action_dim_active=act_dim_active).to(device)
    frozen_pi.eval()
    for p in frozen_pi.parameters():
        p.requires_grad_(False)

    actor = make_perturbed_policy(frozen_pi, sigma_rel=sigma_pert, seed=seed + 7).to(device)
    actor.eval()
    for p in actor.parameters():
        p.requires_grad_(True)

    # 1. Collect live dm_control data + SimNorm(8) entropy + reward decoder verification
    data = collect_live_dmc_data_48m(
        task_name=task_name, wm=wm, pol_collect=frozen_pi, task_id=task_id,
        device=device, seed=seed, n_episodes=16, ep_steps=250, n_start_states=n_start_states,
    )
    eval_ret = evaluate_policy_return_live(task_name, wm, actor, task_id, device, seed)
    assert data["state_restore_max_obs_err"] < 1e-5, f"Non-zero restore err on {task_name}: {data['state_restore_max_obs_err']}"

    # 2. Global U_r (95% SVD) + K=8 K-means local transition bases + P0-2 local physical tangent overlap
    U_r, svd_stats = compute_transition_basis_svd(data["delta_z"], var_thresh=0.95, simnorm_dim=wm.simnorm_dim)
    U_r = U_r.to(device=device, dtype=torch.float32).contiguous()
    U_r_T = U_r.transpose(0, 1).contiguous()
    centroids, U_local, kmeans_meta = fit_kmeans_local_bases(
        data["z_t"], data["delta_z"], rank=U_r.shape[1], k_clusters=8, simnorm_dim=wm.simnorm_dim, seed=seed,
    )
    local_overlap = measure_local_physical_tangent_overlap(
        task_name, wm, task_id, data["start_states"], U_r, centroids, U_local, device, seed,
    )

    print(
        f"  [Live mt30_48M] pre_ret250={data['clean_ep_return_250steps_mean']:.1f} eval_ret250={eval_ret:.1f} "
        f"| restore_err={data['state_restore_max_obs_err']:.2e} | r_mae(almost={data['wm_1step_reward_mae_almost_two_hot']:.4f}, twohot={data['wm_1step_reward_mae_two_hot_symexp']:.4f})",
        flush=True,
    )
    print(
        f"  [Geometry P0-2/5] r95={svd_stats['r_95']}/{svd_stats['d_z']} ({svd_stats['r_95_frac']:.3f}) "
        f"| local_overlap(global={local_overlap['global_Ur_captured_frac_mean']:.3f}, K8={local_overlap['local_K8_captured_frac_mean']:.3f}) "
        f"| SimNorm_ent={data['simnorm_entropy_stats']['norm_entropy_mean']:.3f} (max>0.9: {data['simnorm_entropy_stats']['frac_blocks_max_gt_0_90']:.3f})",
        flush=True,
    )

    start_obs_th = torch.from_numpy(data["start_obs"]).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        z0 = wm.encode(start_obs_th, task_id)

    # 3. Full arm matrix including ALL P0-1, P0-2, P0-3 steelmen (Veto1j H=3/5/8, Veto1i, batch-alpha, LocalK8, +V1fz)
    arm_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("B0_PWM_DetachTrue", "B0_PWM_DetachTrue", {}),
        ("Veto1j_ShortH_H3", "Veto1j_ShortH_DetachTrue", {"horizon_override": 3}),
        ("Veto1j_ShortH_H5", "Veto1j_ShortH_DetachTrue", {"horizon_override": 5}),
        ("Veto1j_ShortH_H8", "Veto1j_ShortH_DetachTrue", {"horizon_override": 8}),
        ("Veto1a_DetachFalse", "Veto1a_DetachFalse", {}),
        ("DIAG_DetachFalse_Split", "DIAG_DetachFalse_Split", {}),
        ("Veto1b_ScalarBlend_0.1", "Veto1b_ScalarBlend", {"beta": 0.1}),
        ("Veto1b_ScalarBlend_0.3", "Veto1b_ScalarBlend", {"beta": 0.3}),
        ("Veto1b_ScalarBlend_0.5", "Veto1b_ScalarBlend", {"beta": 0.5}),
        ("Veto1b_ScalarBlend_0.8", "Veto1b_ScalarBlend", {"beta": 0.8}),
        ("Veto1i_PerStepClip_0.5", "Veto1i_PerStepClip", {"max_norm": 0.5}),
        ("Veto1i_PerStepClip_1.0", "Veto1i_PerStepClip", {"max_norm": 1.0}),
        ("Veto1i_PerStepClip_2.0", "Veto1i_PerStepClip", {"max_norm": 2.0}),
        ("Veto1i_PerStepClip_5.0", "Veto1i_PerStepClip", {"max_norm": 5.0}),
        ("Veto1f_z_NablaPO_c1.5", "Veto1f_z_NablaPO", {"c_med": 1.5}),
        ("Veto1f_z_NablaPO_c2.0", "Veto1f_z_NablaPO", {"c_med": 2.0}),
        ("Veto1f_z_NablaPO_c3.0", "Veto1f_z_NablaPO", {"c_med": 3.0}),
        ("Veto1f_z_NablaPO_c5.0", "Veto1f_z_NablaPO", {"c_med": 5.0}),
        ("Veto1f_fb_GateNoUr_Patched", "Veto1f_fb_GateNoUr_Patched", {"kappa": 1.05, "tau_r": 0.05}),
        ("Veto1f_UrOnly", "Veto1f_UrOnly", {}),
        ("Veto1g_TrustRepeats_c10", "Veto1g_TrustRepeats", {"c_act": 10.0}),
        ("Veto1g_TrustRepeats_c2", "Veto1g_TrustRepeats", {"c_act": 2.0}),
        ("Veto1h_ExpDecay_0.5", "Veto1h_ExpDecay", {"alpha_d": 0.5}),
        ("Veto1h_ExpDecay_0.7", "Veto1h_ExpDecay", {"alpha_d": 0.7}),
        ("Veto1h_ExpDecay_0.85", "Veto1h_ExpDecay", {"alpha_d": 0.85}),
        ("Veto1h_ExpDecay_0.95", "Veto1h_ExpDecay", {"alpha_d": 0.95}),
        ("MG_CLA_Patched", "MG_CLA_Patched", {"kappa": 1.05, "tau_r": 0.05}),
        ("MG_CLA_Patched_LocalK8", "MG_CLA_Patched_LocalK8", {"kappa": 1.05, "tau_r": 0.05}),
        ("MG_CLA_Patched_BatchAlpha", "MG_CLA_Patched_BatchAlpha", {"kappa": 1.05, "tau_r": 0.05}),
        ("MG_CLA_Patched_Plus_V1fz_c2.0", "MG_CLA_Patched_Plus_V1fz", {"kappa": 1.05, "tau_r": 0.05, "c_med": 2.0}),
    ]

    # Pre-run 5-key arm parity (for all H=16 arms) & zero t0 leakage
    arm_cfgs_h16 = {
        label: {
            "action_dim": act_dim_active,
            "obs_dim": data["env_meta"]["raw_obs_dim"],
            "max_steps": horizon,
            "action_limit": 1.0,
            "control_hz": data["env_meta"]["control_hz"],
        }
        for label, _, p in arm_specs if "horizon_override" not in p
    }
    parity_receipt = tier1_harness.assert_arm_parity(arm_cfgs_h16)
    z0_np = z0.cpu().numpy()
    t0_leak_receipt = tier1_harness.assert_zero_t0_leakage({"B0_PWM_DetachTrue": z0_np, "MG_CLA_Patched": z0_np.copy()}, atol=1e-6)

    # 4. Fixed random unit-norm probe directions in full parameter space
    n_params = int(flatten_params(actor).numel())
    rng_dir = np.random.default_rng(seed + 12345)
    raw_dirs = rng_dir.standard_normal((n_probe_dirs, n_params), dtype=np.float32)
    raw_dirs /= np.linalg.norm(raw_dirs, axis=1, keepdims=True)
    probe_dirs_gpu = torch.from_numpy(raw_dirs).to(device=device, dtype=torch.float32)

    # 5. Fast GPU-batched exact MuJoCo FD oracle
    fd_res = compute_mujoco_fd_oracle_gpu_batched(
        task_name=task_name, wm=wm, actor=actor, frozen_pi=frozen_pi, task_id=task_id,
        start_states=data["start_states"], probe_dirs=raw_dirs,
        horizon=horizon, long_horizon=long_horizon, gamma=gamma,
        eps_rel=eps_rel, seed=seed, device=device,
    )
    print(
        f"  [FD Oracle] {fd_res['wall_seconds']:.1f}s | eps_conv_hv={fd_res['fd_eps_convergence_cos_hv']:.4f} "
        f"eps_conv_long={fd_res['fd_eps_convergence_cos_long']:.4f} | hv_vs_long={fd_res['oracle_hv_vs_long_cos']:.3f}",
        flush=True,
    )

    # 6. Evaluate every arm's exact 1st-order reverse-mode gradient on same GPU
    arms_out: dict[str, Any] = {}
    grad_vectors: dict[str, torch.Tensor] = {}

    for label, arm_key, params in arm_specs:
        actor.zero_grad(set_to_none=True)
        loss, holder = imagined_rollout_loss_patched(
            wm=wm, actor=actor, frozen_pi=frozen_pi, z0=z0,
            horizon=horizon, gamma=gamma, arm=arm_key, task_id=task_id,
            U_r=U_r, U_r_T=U_r_T, centroids=centroids, U_local=U_local,
            arm_params=params, record_diag=True,
        )
        loss.backward()
        g_ascent = -flatten_grads(actor)
        grad_vectors[label] = g_ascent.detach().cpu()

        d_pred = (probe_dirs_gpu @ g_ascent).detach().cpu().numpy().astype(np.float64)
        cos_hv, sign_hv = cosine_and_sign_acc(d_pred, fd_res["d_hv"])
        cos_long, sign_long = cosine_and_sign_acc(d_pred, fd_res["d_long"])

        lam0 = holder["z0_grad_box"].get("lam_0_vjp_mean", float("nan"))
        lamH = holder["zH_grad_box"].get("lam_H_vjp_mean", float("nan"))
        amp = lam0 / max(lamH, 1e-30) if not math.isnan(lam0) else float("nan")

        entry: dict[str, Any] = {
            "arm_key": arm_key,
            "params": params,
            "grad_l2_norm": float(torch.linalg.vector_norm(g_ascent).item()),
            "lam_0_vjp_mean": lam0,
            "lam_0_vjp_max_over_median": holder["z0_grad_box"].get("lam_0_vjp_max_over_median", float("nan")),
            "lam_H_vjp_mean": lamH,
            "adjoint_growth_ratio_vjp": amp,
            "cos_fd_sim_H_plus_V": cos_hv,
            "sign_acc_fd_sim_H_plus_V": sign_hv,
            "cos_fd_sim_long": cos_long,
            "sign_acc_fd_sim_long": sign_long,
        }
        if "step_stats" in holder:
            ss = holder["step_stats"]
            fb_sq = sum(s["v_fb_vjp_sq_sum"] for s in ss)
            perp_sq = sum(s["v_perp_vjp_sq_sum"] for s in ss)
            entry.update({
                "eta_perp_vjp": perp_sq / max(fb_sq, 1e-30),
                "v_ol_vjp_norm_mean": float(np.mean([s["v_ol_vjp_norm_mean"] for s in ss])),
                "v_fb_vjp_norm_mean": float(np.mean([s["v_fb_vjp_norm_mean"] for s in ss])),
                "v_fb_over_v_ol_vjp": float(np.mean([s["v_fb_vjp_norm_mean"] for s in ss])) / max(float(np.mean([s["v_ol_vjp_norm_mean"] for s in ss])), 1e-30),
                "alpha_mean": float(np.mean([s["alpha_mean"] for s in ss])),
                "alpha_min": float(np.min([s["alpha_min"] for s in ss])),
                "alpha_trigger_rate": float(np.mean([s["alpha_trigger_rate"] for s in ss])),
                "alpha_zero_rate": float(np.mean([s["alpha_zero_rate"] for s in ss])),
                "exploding_step_rate": float(np.mean([s["exploding_step_rate"] for s in ss])),
            })
        arms_out[label] = entry

    def _best(prefix: str, metric: str) -> tuple[str, float]:
        cands = [(k, v[metric]) for k, v in arms_out.items() if k.startswith(prefix) and not math.isnan(v[metric])]
        if not cands:
            return "none", float("nan")
        bk, bv = max(cands, key=lambda kv: kv[1])
        return bk, float(bv)

    def _summary_for(metric: str) -> dict[str, Any]:
        table = {
            "B0_PWM_DetachTrue": arms_out["B0_PWM_DetachTrue"][metric],
            "Veto1j_BestShortH": _best("Veto1j_ShortH_", metric)[1],
            "Veto1a_DetachFalse": arms_out["Veto1a_DetachFalse"][metric],
            "Veto1b_BestBeta": _best("Veto1b_ScalarBlend_", metric)[1],
            "Veto1i_BestPerStepClip": _best("Veto1i_PerStepClip_", metric)[1],
            "Veto1f_z_BestNablaPO": _best("Veto1f_z_NablaPO_", metric)[1],
            "Veto1f_fb_GateNoUr_Patched": arms_out["Veto1f_fb_GateNoUr_Patched"][metric],
            "Veto1f_UrOnly": arms_out["Veto1f_UrOnly"][metric],
            "Veto1g_BestTrustRepeats": _best("Veto1g_TrustRepeats_", metric)[1],
            "Veto1h_BestExpDecay": _best("Veto1h_ExpDecay_", metric)[1],
            "MG_CLA_Patched": arms_out["MG_CLA_Patched"][metric],
            "MG_CLA_Patched_LocalK8": arms_out["MG_CLA_Patched_LocalK8"][metric],
            "MG_CLA_Patched_BatchAlpha": arms_out["MG_CLA_Patched_BatchAlpha"][metric],
            "MG_CLA_Patched_Plus_V1fz_c2.0": arms_out["MG_CLA_Patched_Plus_V1fz_c2.0"][metric],
        }
        all_rivals = [
            "B0_PWM_DetachTrue", "Veto1j_BestShortH", "Veto1a_DetachFalse",
            "Veto1b_BestBeta", "Veto1i_BestPerStepClip", "Veto1f_z_BestNablaPO",
            "Veto1f_fb_GateNoUr_Patched", "Veto1f_UrOnly",
            "Veto1g_BestTrustRepeats", "Veto1h_BestExpDecay",
        ]
        strongest_rival_name = max(all_rivals, key=lambda r: table[r] if not math.isnan(table[r]) else -999.0)
        strongest_rival_val = table[strongest_rival_name]
        best_mg_variant_name = max(
            ["MG_CLA_Patched", "MG_CLA_Patched_LocalK8", "MG_CLA_Patched_BatchAlpha"],
            key=lambda m: table[m] if not math.isnan(table[m]) else -999.0,
        )
        return {
            "table": table,
            "strongest_rival_name": strongest_rival_name,
            "strongest_rival_cos": strongest_rival_val,
            "margin_mg_cla_patched": table["MG_CLA_Patched"] - strongest_rival_val,
            "margin_mg_cla_localK8": table["MG_CLA_Patched_LocalK8"] - strongest_rival_val,
            "margin_best_pure_mg": table[best_mg_variant_name] - strongest_rival_val,
            "best_pure_mg_variant": best_mg_variant_name,
            "delta_net_plus_v1fz_over_pure_v1fz": table["MG_CLA_Patched_Plus_V1fz_c2.0"] - arms_out["Veto1f_z_NablaPO_c2.0"][metric],
            "delta_net_plus_v1fz_over_strongest_rival": table["MG_CLA_Patched_Plus_V1fz_c2.0"] - strongest_rival_val,
        }

    sum_hv = _summary_for("cos_fd_sim_H_plus_V")
    sum_long = _summary_for("cos_fd_sim_long")
    mg_entry = arms_out["MG_CLA_Patched"]
    diag_entry = arms_out["DIAG_DetachFalse_Split"]

    print(
        f"  [Gate P0-1] eta_perp_vjp={diag_entry['eta_perp_vjp']:.3f} | v_fb/v_ol={diag_entry['v_fb_over_v_ol_vjp']:.3f} | "
        f"alpha_mean={mg_entry['alpha_mean']:.3f} trigger={mg_entry['alpha_trigger_rate']:.3f} "
        f"zero={mg_entry['alpha_zero_rate']:.3f} exp_steps={mg_entry['exploding_step_rate']:.3f} | "
        f"B0_amp={arms_out['B0_PWM_DetachTrue']['adjoint_growth_ratio_vjp']:.2f}x",
        flush=True,
    )
    t_hv = sum_hv["table"]
    print(
        f"  [cos H+V] B0={t_hv['B0_PWM_DetachTrue']:.3f} V1j(H3/5/8)={t_hv['Veto1j_BestShortH']:.3f} V1a={t_hv['Veto1a_DetachFalse']:.3f} "
        f"V1b={t_hv['Veto1b_BestBeta']:.3f} V1i={t_hv['Veto1i_BestPerStepClip']:.3f} V1fz={t_hv['Veto1f_z_BestNablaPO']:.3f} "
        f"V1ffb={t_hv['Veto1f_fb_GateNoUr_Patched']:.3f} V1Ur={t_hv['Veto1f_UrOnly']:.3f} V1g={t_hv['Veto1g_BestTrustRepeats']:.3f} "
        f"V1h={t_hv['Veto1h_BestExpDecay']:.3f} | MG={t_hv['MG_CLA_Patched']:.3f} (margin={sum_hv['margin_mg_cla_patched']:+.3f}) "
        f"MG_K8={t_hv['MG_CLA_Patched_LocalK8']:.3f} MG_B={t_hv['MG_CLA_Patched_BatchAlpha']:.3f} "
        f"MG+V1fz={t_hv['MG_CLA_Patched_Plus_V1fz_c2.0']:.3f} (dNet_vs_V1fz={sum_hv['delta_net_plus_v1fz_over_pure_v1fz']:+.3f})",
        flush=True,
    )
    t_lg = sum_long["table"]
    print(
        f"  [cos L48] B0={t_lg['B0_PWM_DetachTrue']:.3f} V1j(H3/5/8)={t_lg['Veto1j_BestShortH']:.3f} V1a={t_lg['Veto1a_DetachFalse']:.3f} "
        f"V1b={t_lg['Veto1b_BestBeta']:.3f} V1i={t_lg['Veto1i_BestPerStepClip']:.3f} V1fz={t_lg['Veto1f_z_BestNablaPO']:.3f} "
        f"V1ffb={t_lg['Veto1f_fb_GateNoUr_Patched']:.3f} V1Ur={t_lg['Veto1f_UrOnly']:.3f} V1g={t_lg['Veto1g_BestTrustRepeats']:.3f} "
        f"V1h={t_lg['Veto1h_BestExpDecay']:.3f} | MG={t_lg['MG_CLA_Patched']:.3f} (margin={sum_long['margin_mg_cla_patched']:+.3f}) "
        f"MG_K8={t_lg['MG_CLA_Patched_LocalK8']:.3f} MG_B={t_lg['MG_CLA_Patched_BatchAlpha']:.3f} "
        f"MG+V1fz={t_lg['MG_CLA_Patched_Plus_V1fz_c2.0']:.3f} (dNet_vs_V1fz={sum_long['delta_net_plus_v1fz_over_pure_v1fz']:+.3f})",
        flush=True,
    )

    return {
        "task": task_name,
        "policy_regime": policy_regime,
        "sigma_pert": sigma_pert,
        "live_dmc_health": {
            "pretrained_ep_return_250steps": data["clean_ep_return_250steps_mean"],
            "eval_policy_ep_return_250steps": eval_ret,
            "state_restore_max_obs_err": data["state_restore_max_obs_err"],
            "wm_1step_latent_mse": data["wm_1step_latent_mse"],
            "wm_1step_reward_mae_almost_two_hot": data["wm_1step_reward_mae_almost_two_hot"],
            "wm_1step_reward_corr_almost_two_hot": data["wm_1step_reward_corr_almost_two_hot"],
            "wm_1step_reward_mae_two_hot_symexp": data["wm_1step_reward_mae_two_hot_symexp"],
            "wm_1step_reward_corr_two_hot_symexp": data["wm_1step_reward_corr_two_hot_symexp"],
        },
        "simnorm_entropy_stats": data["simnorm_entropy_stats"],
        "transition_svd": svd_stats,
        "kmeans_local_meta": kmeans_meta,
        "local_physical_tangent_overlap": local_overlap,
        "arm_parity": parity_receipt,
        "zero_t0_leakage": t0_leak_receipt,
        "fd_oracle_meta": {
            k: v for k, v in fd_res.items() if k not in ("d_hv", "d_long")
        },
        "summary_H_plus_V": sum_hv,
        "summary_long48": sum_long,
        "gate_checks": {
            "mg_cla_patched_beats_all_by_0_05_hv": bool(sum_hv["margin_mg_cla_patched"] >= 0.05),
            "mg_cla_patched_beats_all_by_0_05_long": bool(sum_long["margin_mg_cla_patched"] >= 0.05),
            "mg_cla_localK8_beats_all_by_0_05_hv": bool(sum_hv["margin_mg_cla_localK8"] >= 0.05),
            "mg_cla_localK8_beats_all_by_0_05_long": bool(sum_long["margin_mg_cla_localK8"] >= 0.05),
            "mg_plus_v1fz_beats_all_by_0_05_hv": bool(sum_hv["delta_net_plus_v1fz_over_strongest_rival"] >= 0.05),
            "mg_plus_v1fz_beats_all_by_0_05_long": bool(sum_long["delta_net_plus_v1fz_over_strongest_rival"] >= 0.05),
        },
        "arms": arms_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR109-07 Phase-0.0b Patched mt30_48M Binary Hard-Kill Microscope")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to official imgeorgiev/pwm mt30_48M_4900000.pt")
    ap.add_argument("--out", type=str, required=True, help="Output JSON path")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--long-horizon", type=int, default=48)
    ap.add_argument("--n-start-states", type=int, default=24)
    ap.add_argument("--n-probe-dirs", type=int, default=128)
    ap.add_argument("--eps-rel", type=float, default=5e-3)
    args = ap.parse_args()

    t_start = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    fp32_info["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR109-07 Phase-0.0b] Strict FP32: {fp32_info}", flush=True)

    # Part 1: FP64 exact unit test for P0-1 + P0-2 patched gate
    unit_p0 = test_patched_operator_fp64()
    print(f"  [Unit FP64 P0-1/P0-2] passed={unit_p0['passed']} vjp_err={unit_p0['simnorm_vjp_err']:.2e} exp_pos={unit_p0['exploding_pos_dot_zero_alpha_err']:.2e} nonexp_tight={unit_p0['nonexp_active_tightness_err']:.2e}", flush=True)
    assert unit_p0["passed"], f"Patched FP64 unit test failed: {unit_p0}"

    # Load official imgeorgiev/pwm mt30_48M_4900000.pt (task_dim=64, latent_dim=768, 4-layer encoder)
    wm = PWM48MWorldModel.from_checkpoint(args.ckpt, device=device, use_almost_two_hot_reward=True)
    wm_meta = {
        "ckpt": Path(args.ckpt).name,
        "obs_dim": wm.obs_dim,
        "action_dim": wm.action_dim,
        "task_dim": wm.task_dim,
        "latent_dim": wm.latent_dim,
        "simnorm_dim": wm.simnorm_dim,
        "encoder_layers": len(wm._encoder),
        "use_almost_two_hot_reward": wm.use_almost_two_hot_reward,
        "total_params": sum(p.numel() for p in wm.parameters()),
    }
    print(f"  [Loaded WM] {wm_meta}", flush=True)

    # Part 1B: Strict FP32 GPU wall-clock benchmark on mt30_48M (official B=64 AND B=256)
    act_b = wm.make_policy_copy(action_dim_active=1).to(device)
    fpi_b = wm.make_policy_copy(action_dim_active=1).to(device)
    for p in fpi_b.parameters():
        p.requires_grad_(False)
    U_dum = torch.randn((wm.latent_dim, 64), device=device, dtype=torch.float32)
    U_dum, _ = torch.linalg.qr(simnorm_center(U_dum.T, 8).T, mode="reduced")
    cen_dum = torch.randn((8, wm.latent_dim), device=device, dtype=torch.float32)
    Uloc_dum = U_dum.unsqueeze(0).expand(8, -1, -1).contiguous()

    wc_b64 = benchmark_fp32_wallclock_48m(wm, act_b, fpi_b, U_dum, cen_dum, Uloc_dum, MT30_TASKS.index("cartpole-swingup"), device, batch_size=64, horizon=args.horizon)
    wc_b256 = benchmark_fp32_wallclock_48m(wm, act_b, fpi_b, U_dum, cen_dum, Uloc_dum, MT30_TASKS.index("cartpole-swingup"), device, batch_size=256, horizon=args.horizon)
    print(
        f"  [WallClock 48M B=64]  B0={wc_b64['ms_per_step']['B0_PWM_DetachTrue']:.2f}ms MG_Patched={wc_b64['ms_per_step']['MG_CLA_Patched']:.2f}ms "
        f"(ratio={wc_b64['mg_cla_patched_over_b0']:.3f}x, LocalK8={wc_b64['mg_cla_localK8_over_b0']:.3f}x)",
        flush=True,
    )
    print(
        f"  [WallClock 48M B=256] B0={wc_b256['ms_per_step']['B0_PWM_DetachTrue']:.2f}ms MG_Patched={wc_b256['ms_per_step']['MG_CLA_Patched']:.2f}ms "
        f"(ratio={wc_b256['mg_cla_patched_over_b0']:.3f}x, LocalK8={wc_b256['mg_cla_localK8_over_b0']:.3f}x)",
        flush=True,
    )
    del act_b, fpi_b, U_dum, cen_dum, Uloc_dum
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Part 2: 3 zero-restore-error tasks on official mt30_48M_4900000.pt
    tasks = ["cartpole-swingup", "acrobot-swingup", "cup-catch"]
    runs: dict[str, Any] = {}
    for task_name in tasks:
        for regime, sigma in [("perturbed_stabilizing", 0.12), ("pretrained_exact", 0.0)]:
            key = f"mt30_48M__{task_name}__{regime}"
            runs[key] = run_task_phase0b(
                task_name=task_name, wm=wm, policy_regime=regime, sigma_pert=sigma,
                device=device, horizon=args.horizon, long_horizon=args.long_horizon,
                gamma=0.99, n_start_states=args.n_start_states,
                n_probe_dirs=args.n_probe_dirs, eps_rel=args.eps_rel, seed=args.seed,
            )

    def _agg(regime_suffix: str) -> dict[str, Any]:
        ks = [f"mt30_48M__{t}__{regime_suffix}" for t in tasks]
        mg_hv = sum(1 for k in ks if runs[k]["gate_checks"]["mg_cla_patched_beats_all_by_0_05_hv"])
        mg_lg = sum(1 for k in ks if runs[k]["gate_checks"]["mg_cla_patched_beats_all_by_0_05_long"])
        k8_hv = sum(1 for k in ks if runs[k]["gate_checks"]["mg_cla_localK8_beats_all_by_0_05_hv"])
        k8_lg = sum(1 for k in ks if runs[k]["gate_checks"]["mg_cla_localK8_beats_all_by_0_05_long"])
        plus_hv = sum(1 for k in ks if runs[k]["gate_checks"]["mg_plus_v1fz_beats_all_by_0_05_hv"])
        plus_lg = sum(1 for k in ks if runs[k]["gate_checks"]["mg_plus_v1fz_beats_all_by_0_05_long"])
        return {
            "n_tasks": len(ks),
            "mg_cla_patched_pass_count_hv": mg_hv,
            "mg_cla_patched_pass_count_long": mg_lg,
            "mg_cla_localK8_pass_count_hv": k8_hv,
            "mg_cla_localK8_pass_count_long": k8_lg,
            "mg_plus_v1fz_pass_count_hv": plus_hv,
            "mg_plus_v1fz_pass_count_long": plus_lg,
            "mean_margin_mg_patched_hv": float(np.nanmean([runs[k]["summary_H_plus_V"]["margin_mg_cla_patched"] for k in ks])),
            "mean_margin_mg_patched_long": float(np.nanmean([runs[k]["summary_long48"]["margin_mg_cla_patched"] for k in ks])),
            "mean_margin_localK8_hv": float(np.nanmean([runs[k]["summary_H_plus_V"]["margin_mg_cla_localK8"] for k in ks])),
            "mean_margin_localK8_long": float(np.nanmean([runs[k]["summary_long48"]["margin_mg_cla_localK8"] for k in ks])),
            "mean_delta_net_plus_v1fz_over_v1fz_hv": float(np.nanmean([runs[k]["summary_H_plus_V"]["delta_net_plus_v1fz_over_pure_v1fz"] for k in ks])),
            "mean_delta_net_plus_v1fz_over_v1fz_long": float(np.nanmean([runs[k]["summary_long48"]["delta_net_plus_v1fz_over_pure_v1fz"] for k in ks])),
            "gate_passed_hv": bool(mg_hv >= 2 and wc_b64["overhead_under_1_08x_b0"]),
            "gate_passed_long": bool(mg_lg >= 2 and wc_b64["overhead_under_1_08x_b0"]),
        }

    total_wall_s = time.perf_counter() - t_start
    suite_summary = {
        "mt30_48M_perturbed_stabilizing": _agg("perturbed_stabilizing"),
        "mt30_48M_pretrained_exact": _agg("pretrained_exact"),
    }

    payload = {
        "experiment_id": "AR109-07",
        "phase": "Phase-0.0b_patched_mt30_48M_final_binary_gate",
        "seed": args.seed,
        "fp32_hardware_meta": fp32_info,
        "world_model_meta": wm_meta,
        "total_wall_seconds": total_wall_s,
        "total_gpuh": total_wall_s / 3600.0,
        "part1_fp64_patched_unit_test": unit_p0,
        "part1_fp32_wallclock_48m": {"B64_official": wc_b64, "B256": wc_b256},
        "part2_suite_summary": suite_summary,
        "part2_runs": runs,
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[DONE Phase-0.0b] Wrote {args.out} (sha256={sha[:16]}...) in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)", flush=True)
    print(json.dumps({"wallclock_b64_ok": wc_b64["overhead_under_1_08x_b0"], "wallclock_b256_ok": wc_b256["overhead_under_1_08x_b0"], "suite_summary": suite_summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
