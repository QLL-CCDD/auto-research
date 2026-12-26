"""Phase-0.0 Binary Hard-Kill Diagnostic Microscope for AR109-07 (MG-CLA).

Executes under strict torch.float32 (allow_tf32=False, cudnn.allow_tf32=False,
cudnn.benchmark=False, float32_matmul_precision="highest") and 100% first-order
reverse-mode autograd (zero grad(jvp), zero 2nd-order AD):

  Part 1: Exact FP64 unit tests (<1e-13) for Theorem 1 (LQR open-loop vs closed-loop
          costate discrepancy & asymmetric error propagation), Theorem 2 (SimNorm(8)
          block-tangent centering nullspace invariance), and Theorem 3 (SplitAdjointGate
          exactness, reverse-order backward parity, episode-reset masking, strict FP32
          wall-clock <=1.05x B0).
  Part 2: Live dm_control + MuJoCo Forensic Microscope on acrobot-swingup, hopper-hop,
          cup-catch (H=16, official TD-MPC2 mt30-5M and single-task 5M SimNorm WMs):
          - Real transition displacement Delta z_t = z_{t+1} - z_t SVD spectrum (r_95%/d_z)
            and streaming subspace iteration verification.
          - Off-manifold policy-feedback energy eta_perp under unmodified detach=False.
          - Adjoint growth ratios ||lambda_0|| / ||lambda_H|| across all arms.
          - Exact central finite-difference MuJoCo simulator policy gradient Oracle
            cos(g_method, g_FD_sim) and directional sign accuracy against ALL Veto-1
            steelmen (B0, Veto1a, Veto1b, Veto1f_z Nabla-PO, Veto1f_fb GateNoUr,
            Veto1f_UrOnly, Veto1g TrustRepeats, Veto1h ExpDecay, and MG_CLA).
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

# Import repo-standard tier1_harness (AGENTS.md Knife 4)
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
    SplitAdjointGate,
    TDMPC2Policy,
    TDMPC2WorldModel,
    compute_transition_basis_svd,
    imagined_rollout_loss,
    register_terminal_norm_hook,
    simnorm_center,
    streaming_subspace_iteration,
)


# ---------------------------------------------------------------------------
# Part 1: Exact FP64 Algebraic & Autograd Unit Tests
# ---------------------------------------------------------------------------

def test_theorem1_lqr_fp64() -> dict[str, Any]:
    """Verify Theorem 1 exact open-loop vs closed-loop discrepancy and error growth in FP64."""
    dtype = torch.float64
    device = torch.device("cpu")
    gamma = 0.99
    H = 16

    # 2D open-loop unstable linear system: rho(A) = 1.25 > 1/gamma = 1.0101
    A = torch.tensor([[1.25, 0.15], [0.0, 0.90]], dtype=dtype, device=device)
    B = torch.tensor([[1.0], [0.2]], dtype=dtype, device=device)
    Q = torch.tensor([[1.0, 0.0], [0.0, 0.5]], dtype=dtype, device=device)
    R = torch.tensor([[0.1]], dtype=dtype, device=device)

    # Stabilizing suboptimal feedback policy K_sub: rho(A + B K_sub) < 1/gamma
    K = torch.tensor([[-0.50, -0.10]], dtype=dtype, device=device)
    M = A + B @ K
    rho_A = float(torch.linalg.eigvals(A).abs().max().item())
    rho_M = float(torch.linalg.eigvals(M).abs().max().item())
    assert rho_A > 1.0 / gamma and rho_M < 1.0 / gamma

    # Exact linear value gradient P_pi solving discrete Lyapunov:
    # P = Q + K^T R K + gamma M^T P M (exact oracle critic for policy K)
    P_oracle = torch.zeros((2, 2), dtype=dtype, device=device)
    Q_cl = Q + K.T @ R @ K
    for _ in range(500):
        P_oracle = Q_cl + gamma * M.T @ P_oracle @ M
    lyap_res = float((P_oracle - (Q_cl + gamma * M.T @ P_oracle @ M)).abs().max().item())
    assert lyap_res < 1e-14

    def _run_lqr_adjoints(z0_val: torch.Tensor, P_term: torch.Tensor, eps_H: torch.Tensor, detach_actor: bool):
        z_list = []
        z = z0_val.clone().detach().requires_grad_(True)
        z_list.append(z)
        total = torch.tensor(0.0, dtype=dtype, device=device)
        disc = 1.0
        for _ in range(H):
            z_in = z.detach() if detach_actor else z
            a = z_in @ K.T
            r = -(0.5 * (z * (z @ Q)).sum() + 0.5 * (a * (a @ R)).sum())
            total = total + disc * r
            disc *= gamma
            z = z @ A.T + a @ B.T
            z.retain_grad()
            z_list.append(z)
        v_H = -0.5 * (z * (z @ P_term)).sum() + (z * eps_H).sum()
        total = total + disc * v_H
        # Gradient of total return J w.r.t. z_t (positive costate lambda_t = dJ/dz_t)
        total.backward()
        lams = [zt.grad.detach().clone() for zt in z_list]
        return lams, [zt.detach().clone() for zt in z_list]

    z0 = torch.tensor([[1.3, -0.7]], dtype=dtype, device=device)
    zero_eps = torch.zeros_like(z0)
    eps_H = torch.tensor([[0.25, -0.15]], dtype=dtype, device=device)

    # 1. Exact oracle critic (eps_H = 0), non-optimal policy K != K^*
    lam_cl_0, z_traj = _run_lqr_adjoints(z0, P_oracle, zero_eps, detach_actor=False)
    lam_ol_0, _ = _run_lqr_adjoints(z0, P_oracle, zero_eps, detach_actor=True)

    # Closed-form Theorem 1 formula for delta_t = lambda_t^CL - lambda_t^OL
    # Note: autograd computes discounted costate g_t = gamma^t lambda_t, so rescale by gamma^{-t}
    lam_cl_undisc = [lam_cl_0[t].squeeze(0) / (gamma ** t) for t in range(H + 1)]
    lam_ol_undisc = [lam_ol_0[t].squeeze(0) / (gamma ** t) for t in range(H + 1)]
    max_delta_err = 0.0
    for t in range(H):
        delta_formula = torch.zeros(2, dtype=dtype, device=device)
        A_pow = torch.eye(2, dtype=dtype, device=device)
        for s in range(t, H):
            a_s = (z_traj[s] @ K.T).squeeze(0)
            q_s_cl = -(R @ a_s) + gamma * (B.T @ lam_cl_undisc[s + 1])
            delta_formula = delta_formula + (gamma ** (s - t)) * (A_pow @ (K.T @ q_s_cl))
            A_pow = A_pow @ A.T
        err = float((lam_cl_undisc[t] - lam_ol_undisc[t] - delta_formula).abs().max().item())
        max_delta_err = max(max_delta_err, err)

    # 2. Terminal critic error propagation: eps_H != 0 vs eps_H = 0
    lam_cl_e, _ = _run_lqr_adjoints(z0, P_oracle, eps_H, detach_actor=False)
    lam_ol_e, _ = _run_lqr_adjoints(z0, P_oracle, eps_H, detach_actor=True)
    dlam_cl_0 = (lam_cl_e[0] - lam_cl_0[0]).squeeze(0)
    dlam_ol_0 = (lam_ol_e[0] - lam_ol_0[0]).squeeze(0)

    # Exact analytical error propagation at t=0
    dlam_cl_exact = (gamma ** H) * (torch.linalg.matrix_power(M.T, H) @ eps_H.squeeze(0))
    dlam_ol_exact = (gamma ** H) * (torch.linalg.matrix_power(A.T, H) @ eps_H.squeeze(0))
    err_cl_prop = float((dlam_cl_0 - dlam_cl_exact).abs().max().item())
    err_ol_prop = float((dlam_ol_0 - dlam_ol_exact).abs().max().item())

    norm_dlam_cl = float(torch.linalg.vector_norm(dlam_cl_0).item())
    norm_dlam_ol = float(torch.linalg.vector_norm(dlam_ol_0).item())
    norm_eps_H = float(torch.linalg.vector_norm(eps_H).item())
    ol_to_cl_error_ratio = norm_dlam_ol / max(norm_dlam_cl, 1e-30)

    passed = (max_delta_err < 1e-13) and (err_cl_prop < 1e-13) and (err_ol_prop < 1e-13) and (ol_to_cl_error_ratio > 100.0)
    return {
        "passed": bool(passed),
        "rho_A": rho_A,
        "rho_A_plus_BK": rho_M,
        "gamma": gamma,
        "H": H,
        "lyapunov_residual": lyap_res,
        "max_theorem1_delta_formula_err": max_delta_err,
        "max_cl_critic_err_prop_err": err_cl_prop,
        "max_ol_critic_err_prop_err": err_ol_prop,
        "oracle_critic_nonoptimal_policy_ol_bias_norm": float(torch.linalg.vector_norm(lam_cl_undisc[0] - lam_ol_undisc[0]).item()),
        "terminal_err_norm_eps_H": norm_eps_H,
        "terminal_err_prop_norm_cl_t0": norm_dlam_cl,
        "terminal_err_prop_norm_ol_t0": norm_dlam_ol,
        "ol_to_cl_terminal_error_ratio_H16": ol_to_cl_error_ratio,
    }


def test_theorem2_simnorm_centering_fp64() -> dict[str, Any]:
    """Verify Theorem 2 exact SimNorm(8) block-tangent centering nullspace invariance (<1e-13)."""
    g = torch.Generator().manual_seed(101)
    B, d_z, sim_dim = 32, 512, 8
    h = torch.randn((B, d_z), generator=g, dtype=torch.float64, requires_grad=True)
    v = torch.randn((B, d_z), generator=g, dtype=torch.float64)
    # Test 2A: unit-scale span(1_8) shift (absolute error < 1e-13)
    ones_shift_unit = torch.randn((B, d_z // sim_dim, 1), generator=g, dtype=torch.float64)
    v_unit = v + ones_shift_unit.expand(B, d_z // sim_dim, sim_dim).reshape(B, d_z)
    v_unit_c = simnorm_center(v_unit, sim_dim)

    # Test 2B: massive 1e3-scale span(1_8) shift (relative error < 1e-13)
    ones_shift_big = ones_shift_unit * 1e3
    v_corrupted = v + ones_shift_big.expand(B, d_z // sim_dim, sim_dim).reshape(B, d_z)
    v_centered = simnorm_center(v_corrupted, sim_dim)

    sn = SimNorm(sim_dim)
    z = sn(h)
    grad_raw_unit = torch.autograd.grad(z, h, grad_outputs=v_unit, retain_graph=True)[0]
    grad_cen_unit = torch.autograd.grad(z, h, grad_outputs=v_unit_c, retain_graph=True)[0]
    grad_raw_big = torch.autograd.grad(z, h, grad_outputs=v_corrupted, retain_graph=True)[0]
    grad_cen_big = torch.autograd.grad(z, h, grad_outputs=v_centered, retain_graph=False)[0]

    max_diff_unit = float((grad_raw_unit - grad_cen_unit).abs().max().item())
    max_diff_big = float((grad_raw_big - grad_cen_big).abs().max().item())
    rel_diff_big = max_diff_big / max(float(v_corrupted.abs().max().item()), 1e-30)
    blk_sum_after_center = float(v_unit_c.view(B, -1, sim_dim).sum(dim=-1).abs().max().item())

    # Also verify real displacement Delta z = SimNorm(h2) - SimNorm(h1) has 0 block sum
    h2 = torch.randn((B, d_z), generator=g, dtype=torch.float64)
    dz = sn(h2) - z.detach()
    dz_blk_sum = float(dz.view(B, -1, sim_dim).sum(dim=-1).abs().max().item())

    passed = (max_diff_unit < 1e-13) and (rel_diff_big < 1e-13) and (blk_sum_after_center < 1e-13) and (dz_blk_sum < 1e-14)
    return {
        "passed": bool(passed),
        "max_downstream_grad_diff_unit_shift": max_diff_unit,
        "max_downstream_grad_diff_1e3_shift": max_diff_big,
        "rel_downstream_grad_diff_1e3_shift": rel_diff_big,
        "centered_block_sum_max_abs": blk_sum_after_center,
        "delta_z_block_sum_max_abs": dz_blk_sum,
    }


def test_theorem3_split_adjoint_gate_fp64() -> dict[str, Any]:
    """Verify SplitAdjointGate exactness, quadratic optimality, reverse order, and reset masking in FP64."""
    g = torch.Generator().manual_seed(101)
    B, d_z, d_a, H, sim_dim = 16, 64, 4, 8, 8

    W_dyn = torch.randn((d_z + d_a, d_z), generator=g, dtype=torch.float64) * 0.25
    W_rew = torch.randn((d_z + d_a, 1), generator=g, dtype=torch.float64) * 0.3
    W_act = (torch.randn((d_z, d_a), generator=g, dtype=torch.float64) * 0.4).requires_grad_(True)
    W_val = torch.randn((d_z, 1), generator=g, dtype=torch.float64) * 0.5
    sn = SimNorm(sim_dim)
    h0 = torch.randn((B, d_z), generator=g, dtype=torch.float64)

    # Random orthonormal U_r in SimNorm tangent plane (rank 16)
    U_raw = torch.randn((d_z, 16), generator=g, dtype=torch.float64)
    U_raw = simnorm_center(U_raw.T, sim_dim).T
    U_r, _ = torch.linalg.qr(U_raw, mode="reduced")

    # 3A: Parity with exact detach=False when U_r=None and use_gate=False (or huge eta)
    def _rollout(mode: str, eta: float = 0.25, kappa: float = 1.05, done_masks: Optional[list[torch.Tensor]] = None):
        W_a = W_act.detach().clone().requires_grad_(True)
        h = h0.detach().clone().requires_grad_(True)
        z = sn(h)
        holder: dict[str, Any] = {"record_diag": True}
        ret = torch.zeros(B, dtype=torch.float64)
        for t in range(H):
            if mode == "detach_false":
                z_ol, z_fb = z, z
            elif mode == "gate_identity":
                z_ol, z_fb = SplitAdjointGate.apply(z, None, holder, 1e9, 1e9, sim_dim, True, None, t)
            elif mode == "mg_cla":
                dm = done_masks[t] if done_masks is not None else None
                z_ol, z_fb = SplitAdjointGate.apply(z, U_r, holder, eta, kappa, sim_dim, True, dm, t)
            else:
                raise ValueError(mode)
            a = torch.tanh(z_fb @ W_a)
            za = torch.cat([z_ol, a], dim=-1)
            rew = (za @ W_rew).squeeze(-1)
            ret = ret + (0.99 ** t) * rew
            z = sn(za @ W_dyn)
        if mode != "detach_false":
            register_terminal_norm_hook(z, holder, sim_dim)
        ret = ret + (0.99 ** H) * (z @ W_val).squeeze(-1)
        (-ret.mean()).backward()
        return W_a.grad.detach().clone(), h.grad.detach().clone(), holder

    gW_ref, gh_ref, _ = _rollout("detach_false")
    gW_id, gh_id, holder_id = _rollout("gate_identity")
    parity_gW_err = float((gW_ref - gW_id).abs().max().item())
    parity_gh_err = float((gh_ref - gh_id).abs().max().item())
    expected_order = list(range(H - 1, -1, -1))
    reverse_order_ok = holder_id["backward_order"] == expected_order

    # 3B: Direct single-step quadratic optimality & strict alpha > 0 even when <v_ol, v_fb> > 0
    v_ol_test = simnorm_center(torch.randn((B, d_z), generator=g, dtype=torch.float64), sim_dim)
    # Construct v_fb with positive inner product AND large norm to force active clamping
    v_fb_raw = v_ol_test * 3.0 + simnorm_center(torch.randn((B, d_z), generator=g, dtype=torch.float64) * 2.0, sim_dim)
    v_fb_test = (v_fb_raw @ U_r) @ U_r.T
    # Make first half huge (clamped) and second half tiny (unclamped alpha=1)
    v_fb_test[B // 2 :] *= 1e-3
    eta_t, kappa_t = 0.25, 1.05
    prev_n = torch.full((B,), 0.01, dtype=torch.float64)
    holder_q: dict[str, Any] = {"prev_norm": prev_n.clone(), "record_diag": False}
    z_in = torch.randn((B, d_z), generator=g, dtype=torch.float64, requires_grad=True)
    z_ol, z_fb = SplitAdjointGate.apply(z_in, U_r, holder_q, eta_t, kappa_t, sim_dim, True, None, 0)
    torch.autograd.backward([z_ol, z_fb], [v_ol_test, v_fb_test])
    lam_out = z_in.grad.detach()

    B_budget = torch.maximum((1.0 + eta_t) * torch.linalg.vector_norm(v_ol_test, dim=-1), kappa_t * prev_n)
    lam_norms = torch.linalg.vector_norm(lam_out, dim=-1)
    # Active samples (first half): norm must equal B_budget to <1e-13, and alpha > 0 strictly
    unconstrained_norms = torch.linalg.vector_norm(v_ol_test + v_fb_test, dim=-1)
    clamped_mask = unconstrained_norms > B_budget
    unclamped_mask = ~clamped_mask
    max_bound_violation = float((lam_norms - B_budget).clamp(min=0.0).max().item())
    max_active_tightness_err = float((lam_norms[clamped_mask] - B_budget[clamped_mask]).abs().max().item())
    max_unclamped_bias = float((lam_out[unclamped_mask] - (v_ol_test + v_fb_test)[unclamped_mask]).abs().max().item())
    # Recover exact alpha on clamped samples via projection onto v_fb_test
    diff_clamped = lam_out[clamped_mask] - v_ol_test[clamped_mask]
    alpha_rec = (diff_clamped * v_fb_test[clamped_mask]).sum(dim=-1) / (v_fb_test[clamped_mask] ** 2).sum(dim=-1)
    min_clamped_alpha = float(alpha_rec.min().item())

    # 3C: Episode-reset masking parity: done_mask=1 zeroes prev_norm so budget=(1+eta)||v_ol||
    done_mask = torch.zeros(B, dtype=torch.float64)
    done_mask[: B // 2] = 1.0
    prev_huge = torch.full((B,), 1e6, dtype=torch.float64)
    holder_dm: dict[str, Any] = {"prev_norm": prev_huge.clone(), "record_diag": False}
    z_in2 = torch.randn((B, d_z), generator=g, dtype=torch.float64, requires_grad=True)
    z_ol2, z_fb2 = SplitAdjointGate.apply(z_in2, U_r, holder_dm, eta_t, kappa_t, sim_dim, True, done_mask, 0)
    torch.autograd.backward([z_ol2, z_fb2], [v_ol_test, v_fb_test])
    lam_dm = z_in2.grad.detach()
    # For done=1 (first half), huge prev_norm must be masked out -> exact match with prev_n=0
    holder_zero: dict[str, Any] = {"prev_norm": torch.zeros(B, dtype=torch.float64), "record_diag": False}
    z_in3 = z_in2.detach().clone().requires_grad_(True)
    z_ol3, z_fb3 = SplitAdjointGate.apply(z_in3, U_r, holder_zero, eta_t, kappa_t, sim_dim, True, None, 0)
    torch.autograd.backward([z_ol3, z_fb3], [v_ol_test, v_fb_test])
    reset_mask_parity_err = float((lam_dm[: B // 2] - z_in3.grad.detach()[: B // 2]).abs().max().item())
    # For done=0 (second half), huge prev_norm allows alpha=1 -> exact match with v_ol + v_fb
    non_reset_parity_err = float((lam_dm[B // 2 :] - (v_ol_test + v_fb_test)[B // 2 :]).abs().max().item())

    passed = (
        parity_gW_err < 1e-13
        and parity_gh_err < 1e-13
        and reverse_order_ok
        and max_bound_violation < 1e-13
        and max_active_tightness_err < 1e-13
        and max_unclamped_bias < 1e-13
        and min_clamped_alpha > 0.0
        and reset_mask_parity_err < 1e-13
        and non_reset_parity_err < 1e-13
    )
    return {
        "passed": bool(passed),
        "identity_parity_gW_err": parity_gW_err,
        "identity_parity_gh_err": parity_gh_err,
        "reverse_order_ok": bool(reverse_order_ok),
        "backward_order": holder_id["backward_order"],
        "max_bound_violation": max_bound_violation,
        "max_active_tightness_err": max_active_tightness_err,
        "max_unclamped_zero_bias_err": max_unclamped_bias,
        "min_clamped_alpha_positive_dot": min_clamped_alpha,
        "reset_mask_parity_err": reset_mask_parity_err,
        "non_reset_parity_err": non_reset_parity_err,
    }


def benchmark_fp32_wallclock(
    wm: TDMPC2WorldModel,
    actor: TDMPC2Policy,
    frozen_pi: TDMPC2Policy,
    U_r: torch.Tensor,
    task_id: Optional[int],
    device: torch.device,
    batch_size: int = 256,
    horizon: int = 16,
    warmup: int = 20,
    iters: int = 80,
) -> dict[str, Any]:
    """Strict FP32 GPU wall-clock benchmark across all arms (same GPU, CUDA sync)."""
    g = torch.Generator(device=device).manual_seed(101)
    obs = torch.randn((batch_size, wm.obs_dim), generator=g, device=device, dtype=torch.float32)
    with torch.no_grad():
        z0 = wm.encode(obs, task_id)

    arms_to_time = [
        ("B0_PWM_DetachTrue", "B0_PWM_DetachTrue", {}),
        ("Veto1a_DetachFalse", "Veto1a_DetachFalse", {}),
        ("Veto1b_ScalarBlend_0.5", "Veto1b_ScalarBlend", {"beta": 0.5}),
        ("Veto1f_z_NablaPO", "Veto1f_z_NablaPO", {"c_med": 2.0}),
        ("Veto1f_fb_GateNoUr", "Veto1f_fb_GateNoUr", {"eta": 0.25, "kappa": 1.05}),
        ("Veto1f_UrOnly", "Veto1f_UrOnly", {}),
        ("Veto1g_TrustRepeats", "Veto1g_TrustRepeats", {"c_act": 10.0}),
        ("Veto1h_ExpDecay_0.85", "Veto1h_ExpDecay", {"alpha_d": 0.85}),
        ("MG_CLA", "MG_CLA", {"eta": 0.25, "kappa": 1.05}),
    ]

    timings_ms: dict[str, float] = {}
    for label, arm_key, params in arms_to_time:
        for _ in range(warmup):
            actor.zero_grad(set_to_none=True)
            loss, _ = imagined_rollout_loss(
                wm, actor, frozen_pi, z0, horizon, 0.99, arm_key, task_id=task_id,
                U_r=U_r, arm_params=params, record_diag=False,
            )
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            actor.zero_grad(set_to_none=True)
            loss, _ = imagined_rollout_loss(
                wm, actor, frozen_pi, z0, horizon, 0.99, arm_key, task_id=task_id,
                U_r=U_r, arm_params=params, record_diag=False,
            )
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
        timings_ms[label] = dt_ms

    b0_ms = timings_ms["B0_PWM_DetachTrue"]
    v1a_ms = timings_ms["Veto1a_DetachFalse"]
    mg_ms = timings_ms["MG_CLA"]
    return {
        "batch_size": batch_size,
        "horizon": horizon,
        "U_r_rank": int(U_r.shape[1]),
        "iters": iters,
        "ms_per_step": timings_ms,
        "mg_cla_over_b0_ratio": mg_ms / b0_ms,
        "mg_cla_over_veto1a_ratio": mg_ms / v1a_ms,
        "overhead_under_1_05x_b0": bool((mg_ms / b0_ms) <= 1.05),
    }


# ---------------------------------------------------------------------------
# Part 2: Live dm_control Data Collection & Parallel Exact MuJoCo FD Oracle
# ---------------------------------------------------------------------------

def flatten_params(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def flatten_grads(module: nn.Module) -> torch.Tensor:
    return torch.cat([
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p.detach().reshape(-1)))
        for p in module.parameters()
    ])


def set_flat_params(module: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in module.parameters():
            n = p.numel()
            p.copy_(flat[offset : offset + n].view_as(p))
            offset += n


def make_perturbed_policy(base_pi: TDMPC2Policy, sigma_rel: float, seed: int) -> TDMPC2Policy:
    """Create a stabilizing non-optimal policy by adding layer-RMS-scaled noise (sigma_rel=0 -> exact copy)."""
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


def collect_live_dmc_data(
    task_name: str,
    wm: TDMPC2WorldModel,
    pol_collect: TDMPC2Policy,
    task_id: Optional[int],
    device: torch.device,
    seed: int,
    n_episodes: int = 16,
    ep_steps: int = 250,
    n_start_states: int = 24,
) -> dict[str, Any]:
    """Roll out live dm_control (action_repeat=2) to collect real transitions & saved MuJoCo start states."""
    env = DMCEnvWrapper(task_name, seed=seed, pad_obs_dim=wm.obs_dim)
    rng = np.random.default_rng(seed)

    obs_t_list: list[np.ndarray] = []
    act_t_list: list[np.ndarray] = []
    obs_tp1_list: list[np.ndarray] = []
    rew_t_list: list[float] = []
    candidate_states: list[tuple[np.ndarray, np.ndarray]] = []
    ep_returns_clean: list[float] = []

    with torch.no_grad():
        for ep in range(n_episodes):
            obs = env.reset()
            # First 4 episodes clean (for return measurement & on-policy states), rest with mild noise for manifold coverage
            noise_std = 0.0 if ep < 4 else (0.15 if ep < 10 else 0.30)
            ep_ret = 0.0
            for step in range(ep_steps):
                if step >= 10 and step < ep_steps - 55 and (step % 15 == (ep % 15)):
                    candidate_states.append((env.get_physics_state(), obs.copy()))
                obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device=device, dtype=torch.float32)
                z = wm.encode(obs_tensor, task_id)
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

    # Deterministically select n_start_states diverse physics states
    idx = rng.choice(len(candidate_states), size=min(n_start_states, len(candidate_states)), replace=False)
    idx.sort()
    start_states = [candidate_states[i][0] for i in idx]
    start_obs = np.stack([candidate_states[i][1] for i in idx], axis=0)

    # Verify bit-exact state restore
    max_restore_err = 0.0
    for st, ob in zip(start_states[:5], start_obs[:5]):
        ob_restored = env.set_physics_state(st)
        max_restore_err = max(max_restore_err, float(np.max(np.abs(ob_restored - ob))))

    obs_t_arr = np.stack(obs_t_list, axis=0)
    act_t_arr = np.stack(act_t_list, axis=0)
    obs_tp1_arr = np.stack(obs_tp1_list, axis=0)
    rew_t_arr = np.asarray(rew_t_list, dtype=np.float32)

    # Encode real transitions in strict FP32 and verify WM 1-step dynamics/reward quality
    with torch.no_grad():
        obs_t_th = torch.from_numpy(obs_t_arr).to(device=device, dtype=torch.float32)
        act_t_th = torch.from_numpy(act_t_arr).to(device=device, dtype=torch.float32)
        obs_tp1_th = torch.from_numpy(obs_tp1_arr).to(device=device, dtype=torch.float32)
        z_t = wm.encode(obs_t_th, task_id)
        z_tp1 = wm.encode(obs_tp1_th, task_id)
        delta_z = z_tp1 - z_t

        z_pred, r_pred = wm.step(z_t[:512], act_t_th[:512], task_id)
        r_true = torch.from_numpy(rew_t_arr[:512]).to(device=device)
        dyn_1step_mse = float(((z_pred - z_tp1[:512]) ** 2).mean().item())
        rew_1step_mae = float((r_pred - r_true).abs().mean().item())
        rew_1step_corr = float(np.corrcoef(r_pred.cpu().numpy(), r_true.cpu().numpy())[0, 1]) if float(r_true.std()) > 1e-6 else float("nan")

    return {
        "delta_z": delta_z,
        "start_states": start_states,
        "start_obs": start_obs,
        "clean_ep_return_250steps_mean": float(np.mean(ep_returns_clean)),
        "state_restore_max_obs_err": max_restore_err,
        "wm_1step_latent_mse": dyn_1step_mse,
        "wm_1step_reward_mae": rew_1step_mae,
        "wm_1step_reward_corr": rew_1step_corr,
        "env_meta": {
            "raw_obs_dim": env.raw_obs_dim,
            "pad_obs_dim": env.pad_obs_dim,
            "action_dim": env.action_dim,
            "control_hz": round(1.0 / env.control_timestep, 3),
        },
    }


def evaluate_policy_return_live(
    task_name: str,
    wm: TDMPC2WorldModel,
    actor: TDMPC2Policy,
    task_id: Optional[int],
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


# Global worker state for multiprocessing MuJoCo FD oracle (zero GPU contention)
_WORKER_CTX: dict[str, Any] = {}


def _init_fd_worker(
    task_name: str,
    ckpt_path: str,
    task_id: Optional[int],
    action_dim_active: int,
    base_theta_np: np.ndarray,
    frozen_pi_state: dict[str, torch.Tensor],
    start_states: list[np.ndarray],
    horizon: int,
    long_horizon: int,
    gamma: float,
    seed: int,
) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    cpu = torch.device("cpu")
    wm = TDMPC2WorldModel.from_checkpoint(ckpt_path, device=cpu)
    actor = wm.make_policy_copy(action_dim_active=action_dim_active).to(cpu)
    actor.eval()
    frozen_pi = wm.make_policy_copy(action_dim_active=action_dim_active).to(cpu)
    frozen_pi.load_state_dict(frozen_pi_state)
    frozen_pi.eval()
    env = DMCEnvWrapper(task_name, seed=seed, pad_obs_dim=wm.obs_dim)
    _WORKER_CTX.update({
        "wm": wm,
        "actor": actor,
        "frozen_pi": frozen_pi,
        "env": env,
        "task_id": task_id,
        "base_theta": torch.from_numpy(base_theta_np).to(dtype=torch.float32),
        "start_states": start_states,
        "horizon": horizon,
        "long_horizon": long_horizon,
        "gamma": gamma,
    })


def _eval_sim_objective_for_theta(theta_flat: torch.Tensor) -> tuple[float, float]:
    ctx = _WORKER_CTX
    wm: TDMPC2WorldModel = ctx["wm"]
    actor: TDMPC2Policy = ctx["actor"]
    frozen_pi: TDMPC2Policy = ctx["frozen_pi"]
    env: DMCEnvWrapper = ctx["env"]
    task_id = ctx["task_id"]
    H = ctx["horizon"]
    T_long = ctx["long_horizon"]
    gamma = ctx["gamma"]

    set_flat_params(actor, theta_flat)
    j_hv_sum = 0.0
    j_long_sum = 0.0
    B = len(ctx["start_states"])

    with torch.no_grad():
        for st in ctx["start_states"]:
            obs = env.set_physics_state(st)
            disc = 1.0
            ret_h = 0.0
            ret_long = 0.0
            obs_H = None
            for t in range(T_long):
                obs_th = torch.from_numpy(obs).unsqueeze(0)
                z = wm.encode(obs_th, task_id)
                a = actor(wm._cat_task(z, task_id)).squeeze(0).numpy()
                obs, r = env.step(a)
                if t < H:
                    ret_h += disc * r
                ret_long += disc * r
                disc *= gamma
                if t == H - 1:
                    obs_H = obs
            obs_H_th = torch.from_numpy(obs_H).unsqueeze(0)
            z_H = wm.encode(obs_H_th, task_id)
            v_H = float(wm.value_from_frozen_pi(z_H, frozen_pi, task_id).item())
            j_hv_sum += ret_h + (gamma ** H) * v_H
            j_long_sum += ret_long

    return j_hv_sum / float(B), j_long_sum / float(B)


def _fd_direction_task(args: tuple[int, np.ndarray, float]) -> tuple[int, float, float]:
    m_idx, u_np, step_scale = args
    base_theta = _WORKER_CTX["base_theta"]
    u = torch.from_numpy(u_np).to(dtype=torch.float32)
    j_hv_p, j_long_p = _eval_sim_objective_for_theta(base_theta + step_scale * u)
    j_hv_m, j_long_m = _eval_sim_objective_for_theta(base_theta - step_scale * u)
    d_hv = (j_hv_p - j_hv_m) / (2.0 * step_scale)
    d_long = (j_long_p - j_long_m) / (2.0 * step_scale)
    return m_idx, d_hv, d_long


def compute_mujoco_fd_oracle(
    task_name: str,
    ckpt_path: str,
    task_id: Optional[int],
    action_dim_active: int,
    actor: TDMPC2Policy,
    frozen_pi: TDMPC2Policy,
    start_states: list[np.ndarray],
    probe_dirs: np.ndarray,
    horizon: int,
    long_horizon: int,
    gamma: float,
    eps_rel: float,
    seed: int,
    num_workers: int,
) -> dict[str, Any]:
    """Compute exact central finite-difference directional derivatives in real MuJoCo."""
    base_theta_np = flatten_params(actor).cpu().numpy().astype(np.float32)
    theta_norm = float(np.linalg.norm(base_theta_np))
    step_scale = eps_rel * theta_norm
    frozen_sd_cpu = {k: v.detach().cpu() for k, v in frozen_pi.state_dict().items()}

    M = probe_dirs.shape[0]
    tasks = [(m, probe_dirs[m], step_scale) for m in range(M)]
    d_hv = np.zeros(M, dtype=np.float64)
    d_long = np.zeros(M, dtype=np.float64)

    # Also test 2nd epsilon on first 24 directions to verify FD convergence
    eps_rel_check = eps_rel * 0.4
    step_scale_check = eps_rel_check * theta_norm
    check_M = min(24, M)
    tasks_check = [(m, probe_dirs[m], step_scale_check) for m in range(check_M)]
    d_hv_check = np.zeros(check_M, dtype=np.float64)
    d_long_check = np.zeros(check_M, dtype=np.float64)

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_fd_worker,
        initargs=(
            task_name, ckpt_path, task_id, action_dim_active,
            base_theta_np, frozen_sd_cpu, start_states,
            horizon, long_horizon, gamma, seed,
        ),
    ) as pool:
        for m_idx, v_hv, v_long in pool.map(_fd_direction_task, tasks, chunksize=max(1, M // (num_workers * 2))):
            d_hv[m_idx] = v_hv
            d_long[m_idx] = v_long
        for m_idx, v_hv, v_long in pool.map(_fd_direction_task, tasks_check, chunksize=1):
            d_hv_check[m_idx] = v_hv
            d_long_check[m_idx] = v_long
    dt_s = time.perf_counter() - t0

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if na > 1e-30 and nb > 1e-30 else float("nan")

    return {
        "d_hv": d_hv,
        "d_long": d_long,
        "eps_rel": eps_rel,
        "eps_rel_check": eps_rel_check,
        "step_scale": step_scale,
        "fd_eps_convergence_cos_hv": _cos(d_hv[:check_M], d_hv_check),
        "fd_eps_convergence_cos_long": _cos(d_long[:check_M], d_long_check),
        "d_hv_norm": float(np.linalg.norm(d_hv)),
        "d_long_norm": float(np.linalg.norm(d_long)),
        "oracle_hv_vs_long_cos": _cos(d_hv, d_long),
        "wall_seconds": dt_s,
    }


def cosine_and_sign_acc(pred_d: np.ndarray, target_d: np.ndarray) -> tuple[float, float]:
    na, nb = float(np.linalg.norm(pred_d)), float(np.linalg.norm(target_d))
    cos = float(np.dot(pred_d, target_d) / (na * nb)) if na > 1e-30 and nb > 1e-30 else float("nan")
    sign_acc = float(np.mean(np.sign(pred_d) == np.sign(target_d)))
    return cos, sign_acc


# ---------------------------------------------------------------------------
# Full Task Diagnostic Runner
# ---------------------------------------------------------------------------

def run_task_forensic_microscope(
    task_name: str,
    wm_label: str,
    ckpt_path: str,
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
    num_workers: int,
) -> dict[str, Any]:
    """Run complete Phase-0.0 Forensic Microscope on one (WM, task, policy_regime)."""
    print(f"\n[Microscope] wm={wm_label} task={task_name} regime={policy_regime} (sigma={sigma_pert})", flush=True)
    wm = TDMPC2WorldModel.from_checkpoint(ckpt_path, device=device)
    task_id = MT30_TASKS.index(task_name) if wm.multitask else None

    # Temporary env just to read true active action_dim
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

    # 1. Collect live dm_control real transitions & start states
    data = collect_live_dmc_data(
        task_name=task_name, wm=wm, pol_collect=frozen_pi, task_id=task_id,
        device=device, seed=seed, n_episodes=16, ep_steps=250, n_start_states=n_start_states,
    )
    perturbed_ret = evaluate_policy_return_live(
        task_name=task_name, wm=wm, actor=actor, task_id=task_id, device=device, seed=seed,
    )

    # 2. Real latent transition-displacement SVD spectrum & U_r basis
    U_r, svd_stats = compute_transition_basis_svd(data["delta_z"], var_thresh=0.95, simnorm_dim=wm.simnorm_dim)
    U_r = U_r.to(device=device, dtype=torch.float32)

    # Verify streaming subspace/Oja iteration recovers the transition subspace
    U_oja = streaming_subspace_iteration(
        data["delta_z"], rank=U_r.shape[1], n_passes=4, batch_size=256, lr=0.5,
        simnorm_dim=wm.simnorm_dim, seed=seed,
    )
    # Captured variance ratio of streaming Oja vs exact SVD
    dz_c = simnorm_center(data["delta_z"], wm.simnorm_dim)
    tot_dz_e = float((dz_c ** 2).sum().item())
    svd_e = float(((dz_c @ U_r) ** 2).sum().item()) / max(tot_dz_e, 1e-30)
    oja_e = float(((dz_c @ U_oja) ** 2).sum().item()) / max(tot_dz_e, 1e-30)

    # Encode saved MuJoCo start states identically for ALL arms
    start_obs_th = torch.from_numpy(data["start_obs"]).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        z0 = wm.encode(start_obs_th, task_id)

    # 3. Pre-run assertions (AGENTS.md §2: zero t0 leakage + 5-key arm parity)
    arm_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("B0_PWM_DetachTrue", "B0_PWM_DetachTrue", {}),
        ("Veto1a_DetachFalse", "Veto1a_DetachFalse", {}),
        ("DIAG_DetachFalse_Split", "DIAG_DetachFalse_Split", {}),
        ("Veto1b_ScalarBlend_0.1", "Veto1b_ScalarBlend", {"beta": 0.1}),
        ("Veto1b_ScalarBlend_0.3", "Veto1b_ScalarBlend", {"beta": 0.3}),
        ("Veto1b_ScalarBlend_0.5", "Veto1b_ScalarBlend", {"beta": 0.5}),
        ("Veto1b_ScalarBlend_0.8", "Veto1b_ScalarBlend", {"beta": 0.8}),
        ("Veto1f_z_NablaPO_c1.5", "Veto1f_z_NablaPO", {"c_med": 1.5}),
        ("Veto1f_z_NablaPO_c2.0", "Veto1f_z_NablaPO", {"c_med": 2.0}),
        ("Veto1f_z_NablaPO_c3.0", "Veto1f_z_NablaPO", {"c_med": 3.0}),
        ("Veto1f_z_NablaPO_c5.0", "Veto1f_z_NablaPO", {"c_med": 5.0}),
        ("Veto1f_fb_GateNoUr", "Veto1f_fb_GateNoUr", {"eta": 0.25, "kappa": 1.05}),
        ("Veto1f_UrOnly", "Veto1f_UrOnly", {}),
        ("Veto1g_TrustRepeats_c10", "Veto1g_TrustRepeats", {"c_act": 10.0}),
        ("Veto1g_TrustRepeats_c2", "Veto1g_TrustRepeats", {"c_act": 2.0}),
        ("Veto1h_ExpDecay_0.5", "Veto1h_ExpDecay", {"alpha_d": 0.5}),
        ("Veto1h_ExpDecay_0.7", "Veto1h_ExpDecay", {"alpha_d": 0.7}),
        ("Veto1h_ExpDecay_0.85", "Veto1h_ExpDecay", {"alpha_d": 0.85}),
        ("Veto1h_ExpDecay_0.95", "Veto1h_ExpDecay", {"alpha_d": 0.95}),
        ("MG_CLA", "MG_CLA", {"eta": 0.25, "kappa": 1.05}),
    ]

    arm_cfgs_parity = {
        label: {
            "action_dim": act_dim_active,
            "obs_dim": data["env_meta"]["raw_obs_dim"],
            "max_steps": horizon,
            "action_limit": 1.0,
            "control_hz": data["env_meta"]["control_hz"],
        }
        for label, _, _ in arm_specs
    }
    parity_receipt = tier1_harness.assert_arm_parity(arm_cfgs_parity)
    z0_np = z0.cpu().numpy()
    t0_leak_receipt = tier1_harness.assert_zero_t0_leakage({"B0_PWM_DetachTrue": z0_np, "MG_CLA": z0_np.copy()}, atol=1e-6)

    # 4. Fixed random unit-norm probe directions in full parameter space (shared across ALL arms)
    n_params = int(flatten_params(actor).numel())
    rng_dir = np.random.default_rng(seed + 12345)
    raw_dirs = rng_dir.standard_normal((n_probe_dirs, n_params), dtype=np.float32)
    raw_dirs /= np.linalg.norm(raw_dirs, axis=1, keepdims=True)
    probe_dirs_gpu = torch.from_numpy(raw_dirs).to(device=device, dtype=torch.float32)

    # 5. Exact MuJoCo Finite-Difference Simulator Policy Gradient Oracle (parallel CPU)
    fd_res = compute_mujoco_fd_oracle(
        task_name=task_name, ckpt_path=ckpt_path, task_id=task_id,
        action_dim_active=act_dim_active, actor=actor, frozen_pi=frozen_pi,
        start_states=data["start_states"], probe_dirs=raw_dirs,
        horizon=horizon, long_horizon=long_horizon, gamma=gamma,
        eps_rel=eps_rel, seed=seed, num_workers=num_workers,
    )
    print(
        f"  [Live DMC] pre_ret250={data['clean_ep_return_250steps_mean']:.1f} eval_ret250={perturbed_ret:.1f} "
        f"| wm_r_corr={data['wm_1step_reward_corr']:.3f} wm_z_mse={data['wm_1step_latent_mse']:.5f} "
        f"| restore_err={data['state_restore_max_obs_err']:.2e}",
        flush=True,
    )
    print(
        f"  [FD Oracle] {fd_res['wall_seconds']:.1f}s | eps_conv_hv={fd_res['fd_eps_convergence_cos_hv']:.4f} "
        f"eps_conv_long={fd_res['fd_eps_convergence_cos_long']:.4f} | r95={svd_stats['r_95']}/{svd_stats['d_z']} ({svd_stats['r_95_frac']:.3f})",
        flush=True,
    )

    # 6. Evaluate EVERY arm's exact first-order reverse-mode gradient on the same physical GPU
    arms_out: dict[str, Any] = {}
    grad_vectors: dict[str, torch.Tensor] = {}
    imagined_returns: dict[str, float] = {}

    for label, arm_key, params in arm_specs:
        actor.zero_grad(set_to_none=True)
        loss, holder = imagined_rollout_loss(
            wm=wm, actor=actor, frozen_pi=frozen_pi, z0=z0,
            horizon=horizon, gamma=gamma, arm=arm_key, task_id=task_id,
            U_r=U_r, arm_params=params, record_diag=True,
        )
        loss.backward()
        # Note: loss = -J, so policy ascent gradient g = -d(loss)/d(theta) = +dJ/d(theta)
        g_ascent = -flatten_grads(actor)
        grad_vectors[label] = g_ascent.detach().cpu()
        imagined_returns[label] = holder["mean_imagined_return"]

        # Exact directional projections <g_method, u_m>
        d_pred = (probe_dirs_gpu @ g_ascent).detach().cpu().numpy().astype(np.float64)
        cos_hv, sign_hv = cosine_and_sign_acc(d_pred, fd_res["d_hv"])
        cos_long, sign_long = cosine_and_sign_acc(d_pred, fd_res["d_long"])

        lam_0_norm = holder["z0_grad_box"].get("lam_0_norm_mean", float("nan"))
        lam_H_norm = holder["zH_grad_box"].get("lam_H_norm_mean", float("nan"))
        adjoint_amp = lam_0_norm / max(lam_H_norm, 1e-30) if not math.isnan(lam_0_norm) else float("nan")

        arm_entry: dict[str, Any] = {
            "arm_key": arm_key,
            "params": params,
            "grad_l2_norm": float(torch.linalg.vector_norm(g_ascent).item()),
            "lam_0_norm_mean": lam_0_norm,
            "lam_0_norm_median": holder["z0_grad_box"].get("lam_0_norm_median", float("nan")),
            "lam_0_norm_max": holder["z0_grad_box"].get("lam_0_norm_max", float("nan")),
            "lam_0_max_over_median": holder["z0_grad_box"].get("lam_0_max_over_median", float("nan")),
            "lam_H_norm_mean": lam_H_norm,
            "adjoint_growth_ratio_lam0_over_lamH": adjoint_amp,
            "cos_fd_sim_H_plus_V": cos_hv,
            "sign_acc_fd_sim_H_plus_V": sign_hv,
            "cos_fd_sim_long": cos_long,
            "sign_acc_fd_sim_long": sign_long,
        }

        if "step_stats" in holder:
            ss = holder["step_stats"]
            fb_sq_tot = sum(s["v_fb_c_sq_sum"] for s in ss)
            perp_sq_tot = sum(s["v_perp_sq_sum"] for s in ss)
            ol_dead = sum(s["ol_dead_sq_sum"] for s in ss)
            ol_tot = sum(s["ol_tot_sq_sum"] for s in ss)
            fb_dead = sum(s["fb_dead_sq_sum"] for s in ss)
            fb_tot = sum(s["fb_tot_sq_sum"] for s in ss)
            arm_entry.update({
                "eta_perp_off_manifold": perp_sq_tot / max(fb_sq_tot, 1e-30),
                "simnorm_dead_energy_frac_ol": ol_dead / max(ol_tot, 1e-30),
                "simnorm_dead_energy_frac_fb": fb_dead / max(fb_tot, 1e-30),
                "v_ol_norm_mean_over_steps": float(np.mean([s["v_ol_norm_mean"] for s in ss])),
                "v_fb_c_norm_mean_over_steps": float(np.mean([s["v_fb_c_norm_mean"] for s in ss])),
                "v_fb_proj_norm_mean_over_steps": float(np.mean([s["v_fb_proj_norm_mean"] for s in ss])),
                "v_fb_over_v_ol_ratio": float(np.mean([s["v_fb_c_norm_mean"] for s in ss])) / max(float(np.mean([s["v_ol_norm_mean"] for s in ss])), 1e-30),
                "alpha_mean": float(np.mean([s["alpha_mean"] for s in ss])),
                "alpha_min": float(np.min([s["alpha_min"] for s in ss])),
                "alpha_frac_lt1_mean": float(np.mean([s["alpha_frac_lt1"] for s in ss])),
                "backward_order_exact": bool(holder.get("backward_order", []) == list(range(horizon - 1, -1, -1))),
            })
        arms_out[label] = arm_entry

    # Verify forward return identity across ALL arms (zero forward discrepancy)
    ret_vals = list(imagined_returns.values())
    max_forward_ret_diff = float(max(ret_vals) - min(ret_vals))
    # Verify DIAG_DetachFalse_Split matches Veto1a_DetachFalse gradient identically
    diag_vs_v1a_rel_err = float(
        torch.linalg.vector_norm(grad_vectors["DIAG_DetachFalse_Split"] - grad_vectors["Veto1a_DetachFalse"]).item()
        / max(torch.linalg.vector_norm(grad_vectors["Veto1a_DetachFalse"]).item(), 1e-30)
    )
    # Cosine between B0 (open-loop) and Veto1a (naive closed-loop) and MG_CLA
    def _tcos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(torch.linalg.vector_norm(a).item()), float(torch.linalg.vector_norm(b).item())
        return float(torch.dot(a, b).item() / (na * nb)) if na > 1e-30 and nb > 1e-30 else float("nan")

    # Best-of-sweep steelman summaries for Veto1b, Veto1f_z, Veto1g, Veto1h
    def _best_arm(prefix: str, metric: str) -> tuple[str, float]:
        cands = [(k, v[metric]) for k, v in arms_out.items() if k.startswith(prefix) and not math.isnan(v[metric])]
        if not cands:
            return "none", float("nan")
        best_k, best_v = max(cands, key=lambda kv: kv[1])
        return best_k, float(best_v)

    best_hv = {
        "B0_PWM_DetachTrue": arms_out["B0_PWM_DetachTrue"]["cos_fd_sim_H_plus_V"],
        "Veto1a_DetachFalse": arms_out["Veto1a_DetachFalse"]["cos_fd_sim_H_plus_V"],
        "Veto1b_BestBeta": _best_arm("Veto1b_ScalarBlend_", "cos_fd_sim_H_plus_V")[1],
        "Veto1f_z_BestNablaPO": _best_arm("Veto1f_z_NablaPO_", "cos_fd_sim_H_plus_V")[1],
        "Veto1f_fb_GateNoUr": arms_out["Veto1f_fb_GateNoUr"]["cos_fd_sim_H_plus_V"],
        "Veto1f_UrOnly": arms_out["Veto1f_UrOnly"]["cos_fd_sim_H_plus_V"],
        "Veto1g_BestTrustRepeats": _best_arm("Veto1g_TrustRepeats_", "cos_fd_sim_H_plus_V")[1],
        "Veto1h_BestExpDecay": _best_arm("Veto1h_ExpDecay_", "cos_fd_sim_H_plus_V")[1],
        "MG_CLA": arms_out["MG_CLA"]["cos_fd_sim_H_plus_V"],
    }
    best_long = {
        "B0_PWM_DetachTrue": arms_out["B0_PWM_DetachTrue"]["cos_fd_sim_long"],
        "Veto1a_DetachFalse": arms_out["Veto1a_DetachFalse"]["cos_fd_sim_long"],
        "Veto1b_BestBeta": _best_arm("Veto1b_ScalarBlend_", "cos_fd_sim_long")[1],
        "Veto1f_z_BestNablaPO": _best_arm("Veto1f_z_NablaPO_", "cos_fd_sim_long")[1],
        "Veto1f_fb_GateNoUr": arms_out["Veto1f_fb_GateNoUr"]["cos_fd_sim_long"],
        "Veto1f_UrOnly": arms_out["Veto1f_UrOnly"]["cos_fd_sim_long"],
        "Veto1g_BestTrustRepeats": _best_arm("Veto1g_TrustRepeats_", "cos_fd_sim_long")[1],
        "Veto1h_BestExpDecay": _best_arm("Veto1h_ExpDecay_", "cos_fd_sim_long")[1],
        "MG_CLA": arms_out["MG_CLA"]["cos_fd_sim_long"],
    }

    mandatory_rivals = [
        "B0_PWM_DetachTrue",
        "Veto1a_DetachFalse",
        "Veto1b_BestBeta",
        "Veto1f_z_BestNablaPO",
        "Veto1f_fb_GateNoUr",
    ]
    def _safe_max(vals: list[float]) -> float:
        finite = [v for v in vals if not math.isnan(v)]
        return max(finite) if finite else float("nan")

    strongest_rival_hv = _safe_max([best_hv[r] for r in mandatory_rivals])
    strongest_rival_long = _safe_max([best_long[r] for r in mandatory_rivals])
    margin_hv = best_hv["MG_CLA"] - strongest_rival_hv if (not math.isnan(best_hv["MG_CLA"]) and not math.isnan(strongest_rival_hv)) else float("nan")
    margin_long = best_long["MG_CLA"] - strongest_rival_long if (not math.isnan(best_long["MG_CLA"]) and not math.isnan(strongest_rival_long)) else float("nan")

    eta_perp_raw = arms_out["DIAG_DetachFalse_Split"]["eta_perp_off_manifold"]
    v_fb_ratio = arms_out["DIAG_DetachFalse_Split"]["v_fb_over_v_ol_ratio"]
    mg_alpha_mean = arms_out["MG_CLA"]["alpha_mean"]
    mg_alpha_lt1 = arms_out["MG_CLA"]["alpha_frac_lt1_mean"]
    b0_amp = arms_out["B0_PWM_DetachTrue"]["adjoint_growth_ratio_lam0_over_lamH"]
    b0_cos_hv = best_hv["B0_PWM_DetachTrue"]
    b0_cos_long = best_long["B0_PWM_DetachTrue"]

    print(
        f"  [Result] eta_perp={eta_perp_raw:.3f} | ||v_fb||/||v_ol||={v_fb_ratio:.3f} | "
        f"MG_alpha={mg_alpha_mean:.3f} (lt1={mg_alpha_lt1:.3f}) | B0_amp={b0_amp:.2f}x",
        flush=True,
    )
    print(
        f"  [Result] cos(H+V): B0={best_hv['B0_PWM_DetachTrue']:.3f}, V1a={best_hv['Veto1a_DetachFalse']:.3f}, "
        f"V1b={best_hv['Veto1b_BestBeta']:.3f}, V1fz={best_hv['Veto1f_z_BestNablaPO']:.3f}, "
        f"V1ffb={best_hv['Veto1f_fb_GateNoUr']:.3f}, V1Ur={best_hv['Veto1f_UrOnly']:.3f}, "
        f"V1g={best_hv['Veto1g_BestTrustRepeats']:.3f}, V1h={best_hv['Veto1h_BestExpDecay']:.3f}, "
        f"MG_CLA={best_hv['MG_CLA']:.3f} (margin={margin_hv:+.3f})",
        flush=True,
    )
    print(
        f"  [Result] cos(Long48): B0={best_long['B0_PWM_DetachTrue']:.3f}, V1a={best_long['Veto1a_DetachFalse']:.3f}, "
        f"V1b={best_long['Veto1b_BestBeta']:.3f}, V1fz={best_long['Veto1f_z_BestNablaPO']:.3f}, "
        f"V1ffb={best_long['Veto1f_fb_GateNoUr']:.3f}, V1Ur={best_long['Veto1f_UrOnly']:.3f}, "
        f"V1g={best_long['Veto1g_BestTrustRepeats']:.3f}, V1h={best_long['Veto1h_BestExpDecay']:.3f}, "
        f"MG_CLA={best_long['MG_CLA']:.3f} (margin={margin_long:+.3f})",
        flush=True,
    )

    return {
        "task": task_name,
        "wm_label": wm_label,
        "policy_regime": policy_regime,
        "sigma_pert": sigma_pert,
        "live_dmc_health": {
            "pretrained_ep_return_250steps": data["clean_ep_return_250steps_mean"],
            "eval_policy_ep_return_250steps": perturbed_ret,
            "state_restore_max_obs_err": data["state_restore_max_obs_err"],
            "wm_1step_latent_mse": data["wm_1step_latent_mse"],
            "wm_1step_reward_mae": data["wm_1step_reward_mae"],
            "wm_1step_reward_corr": data["wm_1step_reward_corr"],
            "max_forward_return_diff_across_arms": max_forward_ret_diff,
            "diag_split_vs_veto1a_grad_rel_err": diag_vs_v1a_rel_err,
        },
        "arm_parity": parity_receipt,
        "zero_t0_leakage": t0_leak_receipt,
        "transition_svd": svd_stats,
        "streaming_oja_check": {
            "svd_var_explained": svd_e,
            "oja_var_explained": oja_e,
            "oja_over_svd_ratio": oja_e / max(svd_e, 1e-30),
        },
        "fd_oracle_meta": {
            "n_start_states": len(data["start_states"]),
            "n_probe_dirs": n_probe_dirs,
            "horizon": horizon,
            "long_horizon": long_horizon,
            "eps_rel": fd_res["eps_rel"],
            "eps_rel_check": fd_res["eps_rel_check"],
            "fd_eps_convergence_cos_hv": fd_res["fd_eps_convergence_cos_hv"],
            "fd_eps_convergence_cos_long": fd_res["fd_eps_convergence_cos_long"],
            "oracle_hv_vs_long_cos": fd_res["oracle_hv_vs_long_cos"],
            "d_hv_norm": fd_res["d_hv_norm"],
            "d_long_norm": fd_res["d_long_norm"],
            "wall_seconds": fd_res["wall_seconds"],
        },
        "pairwise_method_grad_cos": {
            "cos_B0_vs_Veto1a": _tcos(grad_vectors["B0_PWM_DetachTrue"], grad_vectors["Veto1a_DetachFalse"]),
            "cos_B0_vs_MG_CLA": _tcos(grad_vectors["B0_PWM_DetachTrue"], grad_vectors["MG_CLA"]),
            "cos_Veto1a_vs_MG_CLA": _tcos(grad_vectors["Veto1a_DetachFalse"], grad_vectors["MG_CLA"]),
            "cos_Veto1f_fb_vs_MG_CLA": _tcos(grad_vectors["Veto1f_fb_GateNoUr"], grad_vectors["MG_CLA"]),
        },
        "eta_perp_raw_detach_false": eta_perp_raw,
        "best_cos_H_plus_V": best_hv,
        "best_cos_long48": best_long,
        "mg_cla_margin_vs_all_mandatory_rivals_hv": margin_hv,
        "mg_cla_margin_vs_all_mandatory_rivals_long48": margin_long,
        "gate_checks": {
            "r95_le_0_50_dz": bool(svd_stats["r_95_frac"] <= 0.50),
            "eta_perp_ge_0_25": bool(eta_perp_raw >= 0.25),
            "b0_unstable_amp_ge_3x_or_cos_le_0_45_hv": bool((b0_amp >= 3.0) or (b0_cos_hv <= 0.45)),
            "b0_unstable_amp_ge_3x_or_cos_le_0_45_long": bool((b0_amp >= 3.0) or (b0_cos_long <= 0.45)),
            "mg_cla_beats_all_by_0_05_hv": bool(margin_hv >= 0.05),
            "mg_cla_beats_all_by_0_05_long": bool(margin_long >= 0.05),
        },
        "arms": arms_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR109-07 MG-CLA Phase-0.0 Binary Hard-Kill Microscope")
    ap.add_argument("--ckpt-dir", type=str, required=True, help="Directory with mt30-5M.pt & single-task .pt checkpoints")
    ap.add_argument("--out", type=str, required=True, help="Output raw JSON path")
    ap.add_argument("--seed", type=int, default=101, help="Disjoint probe seed (default: 101)")
    ap.add_argument("--horizon", type=int, default=16, help="Imagined rollout horizon H (default: 16)")
    ap.add_argument("--long-horizon", type=int, default=48, help="True MuJoCo long-horizon return steps (default: 48)")
    ap.add_argument("--n-start-states", type=int, default=24, help="Saved MuJoCo start states per task")
    ap.add_argument("--n-probe-dirs", type=int, default=128, help="Exact FD directional probes in full param space")
    ap.add_argument("--eps-rel", type=float, default=5e-3, help="Relative FD step size eps * ||theta||_2")
    ap.add_argument("--num-workers", type=int, default=16, help="Parallel CPU workers for MuJoCo FD oracle")
    args = ap.parse_args()

    t_start = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    fp32_info["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR109-07 Phase-0.0] Strict FP32 enforced: {fp32_info}", flush=True)

    # ---- Part 1: Exact FP64 Algebraic & Autograd Unit Tests ----
    print("\n=== Part 1: Exact FP64 Unit Tests ===", flush=True)
    t1 = test_theorem1_lqr_fp64()
    t2 = test_theorem2_simnorm_centering_fp64()
    t3 = test_theorem3_split_adjoint_gate_fp64()
    print(f"  Theorem 1 LQR FP64:      passed={t1['passed']} max_err={t1['max_theorem1_delta_formula_err']:.2e} OL/CL_ratio={t1['ol_to_cl_terminal_error_ratio_H16']:.1f}x", flush=True)
    print(f"  Theorem 2 SimNorm FP64:  passed={t2['passed']} unit_err={t2['max_downstream_grad_diff_unit_shift']:.2e} rel_1e3={t2['rel_downstream_grad_diff_1e3_shift']:.2e}", flush=True)
    print(f"  Theorem 3 Gate FP64:     passed={t3['passed']} parity={t3['identity_parity_gW_err']:.2e} tight={t3['max_active_tightness_err']:.2e} reset={t3['reset_mask_parity_err']:.2e}", flush=True)

    # Strict FP32 wall-clock overhead benchmark on official mt30-5M WM (d_z=512, B=256, H=16)
    ckpt_dir = Path(args.ckpt_dir)
    mt30_ckpt = str(ckpt_dir / "mt30-5M.pt")
    wm_bench = TDMPC2WorldModel.from_checkpoint(mt30_ckpt, device=device)
    act_bench = wm_bench.make_policy_copy(action_dim_active=4).to(device)
    fpi_bench = wm_bench.make_policy_copy(action_dim_active=4).to(device)
    for p in fpi_bench.parameters():
        p.requires_grad_(False)
    U_dummy = torch.randn((wm_bench.latent_dim, 64), device=device, dtype=torch.float32)
    U_dummy, _ = torch.linalg.qr(simnorm_center(U_dummy.T, 8).T, mode="reduced")
    wallclock_bench = benchmark_fp32_wallclock(
        wm_bench, act_bench, fpi_bench, U_dummy, task_id=MT30_TASKS.index("hopper-hop"),
        device=device, batch_size=256, horizon=args.horizon,
    )
    print(
        f"  FP32 Wall-Clock (B=256,H={args.horizon}): B0={wallclock_bench['ms_per_step']['B0_PWM_DetachTrue']:.2f}ms, "
        f"V1a={wallclock_bench['ms_per_step']['Veto1a_DetachFalse']:.2f}ms, "
        f"MG_CLA={wallclock_bench['ms_per_step']['MG_CLA']:.2f}ms "
        f"(MG_CLA/B0={wallclock_bench['mg_cla_over_b0_ratio']:.3f}x, MG_CLA/V1a={wallclock_bench['mg_cla_over_veto1a_ratio']:.3f}x)",
        flush=True,
    )
    del wm_bench, act_bench, fpi_bench, U_dummy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Part 2: Live Latent-Space Forensic Microscope & MuJoCo FD Oracle ----
    print("\n=== Part 2: Live Latent-Space Forensic Microscope & MuJoCo FD Oracle ===", flush=True)
    tasks = ["acrobot-swingup", "hopper-hop", "cup-catch"]
    runs: dict[str, Any] = {}

    # Primary suite (scope.json): official mt30-5M pretrained WM on all 3 tasks (both perturbed-stabilizing & exact pretrained)
    for task_name in tasks:
        for regime, sigma in [("perturbed_stabilizing", 0.12), ("pretrained_exact", 0.0)]:
            key = f"mt30_5M__{task_name}__{regime}"
            runs[key] = run_task_forensic_microscope(
                task_name=task_name, wm_label="mt30-5M", ckpt_path=mt30_ckpt,
                policy_regime=regime, sigma_pert=sigma, device=device,
                horizon=args.horizon, long_horizon=args.long_horizon, gamma=0.99,
                n_start_states=args.n_start_states, n_probe_dirs=args.n_probe_dirs,
                eps_rel=args.eps_rel, seed=args.seed, num_workers=args.num_workers,
            )

    # Secondary cross-check: official single-task dmcontrol/*-1.pt 5M WMs (perturbed_stabilizing)
    for task_name in tasks:
        st_ckpt = ckpt_dir / f"{task_name}-1.pt"
        if st_ckpt.exists():
            key = f"singletask_5M__{task_name}__perturbed_stabilizing"
            runs[key] = run_task_forensic_microscope(
                task_name=task_name, wm_label=f"singletask-{task_name}-1", ckpt_path=str(st_ckpt),
                policy_regime="perturbed_stabilizing", sigma_pert=0.12, device=device,
                horizon=args.horizon, long_horizon=args.long_horizon, gamma=0.99,
                n_start_states=args.n_start_states, n_probe_dirs=args.n_probe_dirs,
                eps_rel=args.eps_rel, seed=args.seed, num_workers=args.num_workers,
            )

    # ---- Aggregate Binary Hard-Kill Evaluation (verbatim scope.json criteria) ----
    def _eval_suite(prefix: str, regime_suffix: str) -> dict[str, Any]:
        suite_keys = [f"{prefix}__{t}__{regime_suffix}" for t in tasks if f"{prefix}__{t}__{regime_suffix}" in runs]
        r95_pass_count = sum(1 for k in suite_keys if runs[k]["gate_checks"]["r95_le_0_50_dz"])
        eta_pass_count = sum(1 for k in suite_keys if runs[k]["gate_checks"]["eta_perp_ge_0_25"])
        b0_unstable_hv = sum(1 for k in suite_keys if runs[k]["gate_checks"]["b0_unstable_amp_ge_3x_or_cos_le_0_45_hv"])
        b0_unstable_long = sum(1 for k in suite_keys if runs[k]["gate_checks"]["b0_unstable_amp_ge_3x_or_cos_le_0_45_long"])
        mg_beat_hv = sum(1 for k in suite_keys if runs[k]["gate_checks"]["mg_cla_beats_all_by_0_05_hv"])
        mg_beat_long = sum(1 for k in suite_keys if runs[k]["gate_checks"]["mg_cla_beats_all_by_0_05_long"])
        mean_margin_hv = float(np.nanmean([runs[k]["mg_cla_margin_vs_all_mandatory_rivals_hv"] for k in suite_keys]))
        mean_margin_long = float(np.nanmean([runs[k]["mg_cla_margin_vs_all_mandatory_rivals_long48"] for k in suite_keys]))
        return {
            "n_tasks": len(suite_keys),
            "r95_le_0_50_count": r95_pass_count,
            "eta_perp_ge_0_25_count": eta_pass_count,
            "b0_unstable_count_hv": b0_unstable_hv,
            "b0_unstable_count_long": b0_unstable_long,
            "mg_cla_beats_all_by_0_05_count_hv": mg_beat_hv,
            "mg_cla_beats_all_by_0_05_count_long": mg_beat_long,
            "mean_margin_vs_strongest_rival_hv": mean_margin_hv,
            "mean_margin_vs_strongest_rival_long": mean_margin_long,
            "all_hard_kill_gates_passed_hv": bool(
                r95_pass_count == len(suite_keys)
                and eta_pass_count == len(suite_keys)
                and b0_unstable_hv >= 2
                and mg_beat_hv >= 2
            ),
            "all_hard_kill_gates_passed_long": bool(
                r95_pass_count == len(suite_keys)
                and eta_pass_count == len(suite_keys)
                and b0_unstable_long >= 2
                and mg_beat_long >= 2
            ),
        }

    total_wall_s = time.perf_counter() - t_start
    unit_tests_ok = bool(t1["passed"] and t2["passed"] and t3["passed"])
    wallclock_ok = bool(wallclock_bench["overhead_under_1_05x_b0"])

    suite_summary = {
        "mt30_5M_perturbed_stabilizing": _eval_suite("mt30_5M", "perturbed_stabilizing"),
        "mt30_5M_pretrained_exact": _eval_suite("mt30_5M", "pretrained_exact"),
        "singletask_5M_perturbed_stabilizing": _eval_suite("singletask_5M", "perturbed_stabilizing"),
    }

    payload = {
        "experiment_id": "AR109-07",
        "phase": "Phase-0.0_binary_hard_kill_microscope",
        "seed": args.seed,
        "fp32_hardware_meta": fp32_info,
        "total_wall_seconds": total_wall_s,
        "total_gpuh": total_wall_s / 3600.0,
        "part1_fp64_unit_tests": {
            "all_passed": unit_tests_ok,
            "theorem1_lqr": t1,
            "theorem2_simnorm_centering": t2,
            "theorem3_split_adjoint_gate": t3,
        },
        "part1_fp32_wallclock": wallclock_bench,
        "part2_suite_summary": suite_summary,
        "part2_runs": runs,
    }

    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[DONE] Wrote {args.out} (sha256={sha[:16]}...) in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)", flush=True)
    print(json.dumps({"unit_tests_ok": unit_tests_ok, "wallclock_ok": wallclock_ok, "suite_summary": suite_summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
