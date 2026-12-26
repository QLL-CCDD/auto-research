#!/usr/bin/env python3
"""
Phase-0.0 Self-Contained Binary Existence & Hard-Stop Probe for AR108-14 (TreePrior-WM)
with ALL 6 Audit #95 P0 Surgical Patches (P0-1 through P0-6) Integrated.

Audit #95 P0 Patches Verified:
  - P0-1: Zero-variance exact analytic mixture upper bound for Veto1b_AnalyticMix_M4/M8 &
          Veto1d_MixturePrior_ActionRouted, plus Veto1g_ProdMix_4x4 (4 groups x M=4).
  - P0-2: Capacity-matched detached marginal head (>= B0 MLP), Veto1e_SaturatedFactorizedMLP
          (3x1024 LN+SiLU) as Delta_KL reference, ALE cloneState() counterfactual same-state
          N=16 true TC audit, and sticky=0.25 vs sticky=0.0 lift check.
  - P0-3: Strict trajectory-level split-half (B//2 vs B//2 disjoint trajectories, zero
          temporal frame leakage) and full 32x32 (G=8) scores (NO JL8!).
  - P0-4: Parent-hub collapse suppression (rep_parent_mode='detach' default + 'norm'/'full'
          verified), explicit root argmax_i sum_j max(S_ij, 0), and deg_out <= 6.
  - P0-5: Non-saddle full-amplitude zero-shock init g = 1 + W_g h + b_g (W_g=0, b_g=0), U=0,
          plus TreePrior_WM_R4_LowRank (R=4, inner rank r=8, +0.4% params).
  - P0-6: Chunked-K (chunk_k=8) exact O(KC^2) KL, frac(KL_total <= 1.0) audit,
          Veto1c_FixedBalancedTree, and multi-factor E=4 DMC/quadruped_walk cell.

Outputs:
  results/phase00_treeprior_probe.json
"""
from __future__ import annotations

import itertools
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import experiments.common.tier1_harness as tier1_harness  # noqa: E402
from r2_dreamer_lite import (  # noqa: E402
    AtariEnvWrapper,
    DMCVisionWrapper,
    R2DreamerAgent,
    SequenceReplayBuffer,
    evaluate_open_loop_h15_and_chimera,
    make_prior_arm,
    resize_rgb_64,
)
from treeprior_modules import (  # noqa: E402
    LatentMixturePrior,
    TreePriorWM,
    build_depth_bounded_prim_tree,
    compute_offline_bucketed_split_half_scores,
    log_unimix_probs,
    unimix_probs,
)


ALL_PRIOR_ARMS = [
    "B0_Factorized",
    "Veto1e_SaturatedFactorizedMLP",
    "TreePrior_WM_R1",
    "TreePrior_WM_R4_LowRank",
    "TreePrior_WM_R4_Full",
    "TreePrior_Unconstrained_CL",
    "Veto1c_FixedBalancedTree",
    "Veto1c_FixedRandTree",
    "Veto1c_FixedChain",
    "Veto1c_FixedStar",
    "Veto1b_AnalyticMix_M4",
    "Veto1b_AnalyticMix_M8",
    "Veto1g_ProdMix_4x4",
    "Veto1d_MixturePrior_ActionRouted",
    "Veto1a_4BlockAR",
    "Veto1f_2BlockAR",
]

ONLINE_HEAD2HEAD_ARMS = [
    "B0_Factorized",
    "TreePrior_WM_R1",
    "TreePrior_WM_R4_LowRank",
    "Veto1c_FixedBalancedTree",
    "Veto1b_AnalyticMix_M8",
    "Veto1g_ProdMix_4x4",
    "Veto1a_4BlockAR",
]


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def verify_t0_and_parity() -> dict[str, Any]:
    """Run G8 arm-parity and zero t=0 leakage checks across Atari & DMC regimes."""
    t0_reports: dict[str, Any] = {}
    for game in ("Frostbite", "Seaquest"):
        e0 = AtariEnvWrapper(game, sticky=0.0, seed=101)
        e1 = AtariEnvWrapper(game, sticky=0.25, seed=101)
        o0 = e0.reset(seed=101).astype(np.float64)
        o1 = e1.reset(seed=101).astype(np.float64)
        e0.close()
        e1.close()
        t0_reports[f"Atari/{game}"] = tier1_harness.assert_zero_t0_leakage(
            {"sticky_0.0": o0, "sticky_0.25": o1}, atol=1e-6, window_name=f"{game}_t=0"
        )

    d0 = DMCVisionWrapper("walker", "walk", sticky=0.0, actuator_noise=0.0, seed=101)
    d1 = DMCVisionWrapper("walker", "walk", sticky=0.25, actuator_noise=0.05, seed=101)
    t0_reports["DMC/walker_walk"] = tier1_harness.assert_zero_t0_leakage(
        {"clean": d0.reset(seed=101).astype(np.float64), "sticky_0.25": d1.reset(seed=101).astype(np.float64)},
        atol=1e-6,
        window_name="walker_walk_t=0",
    )

    q0 = DMCVisionWrapper("quadruped", "walk", sticky=0.0, actuator_noise=0.0, per_group_factors=1, seed=101)
    q1 = DMCVisionWrapper("quadruped", "walk", sticky=0.25, actuator_noise=0.15, per_group_factors=4, seed=101)
    t0_reports["DMC/quadruped_walk"] = tier1_harness.assert_zero_t0_leakage(
        {"clean": q0.reset(seed=101).astype(np.float64), "multi_factor_E4": q1.reset(seed=101).astype(np.float64)},
        atol=1e-6,
        window_name="quadruped_walk_t=0",
    )

    arm_cfgs_atari = {
        arm: {"action_dim": 18, "obs_dim": (3, 64, 64), "max_steps": 27000, "action_limit": 1.0, "control_hz": 15.0}
        for arm in ALL_PRIOR_ARMS
    }
    arm_cfgs_dmc = {
        arm: {"action_dim": 12, "obs_dim": (3, 64, 64), "max_steps": 500, "action_limit": 1.0, "control_hz": 20.0}
        for arm in ALL_PRIOR_ARMS
    }
    return {
        "zero_t0_leakage": t0_reports,
        "arm_parity_atari": tier1_harness.assert_arm_parity(arm_cfgs_atari),
        "arm_parity_dmc": tier1_harness.assert_arm_parity(arm_cfgs_dmc),
    }


# ---------------------------------------------------------------------------
# Check 1: Algebraic Exactness, Analytic Gradients, P0-5 Zero-Shock Swap & Wall-Clock
# ---------------------------------------------------------------------------

def run_check1_algebra_and_wallclock(device: torch.device) -> dict[str, Any]:
    print("[Check 1] Running algebraic exactness, P0-4/P0-5 grad/swap & strict FP32 wall-clock audit...", flush=True)
    torch.manual_seed(2027)

    # 1a. Exactness of chunked O(K C^2) analytic KL vs exact brute-force enumeration (4^4 = 256 states) & N=1e6 MC
    k_small, c_small, d_h_small = 4, 4, 32
    root_s = 1
    parents_s = [1, 1, 0, 2]
    tp_small = TreePriorWM(
        d_h=d_h_small,
        k_slots=k_small,
        c_classes=c_small,
        hidden_dim=64,
        rank=2,
        max_depth=3,
        unimix=0.01,
        fixed_topology=(root_s, parents_s),
        rep_parent_mode="full",
        chunk_k=2,
        seed=7,
    ).to(device)
    with torch.no_grad():
        tp_small.gate_out.weight.normal_(0.0, 0.5)
        tp_small.gate_out.bias.normal_(0.0, 0.3)
        tp_small.U.normal_(0.0, 1.2)

    bsz_s = 8
    h_s = torch.randn(bsz_s, d_h_small, device=device, dtype=torch.float32)
    q_logits_s = torch.randn(bsz_s, k_small, c_small, device=device, dtype=torch.float32) * 1.5
    q_probs_s = unimix_probs(q_logits_s, unimix=0.01)

    kl_analytic = tp_small.eval_exact_kl(h_s, q_probs_s)
    log_p_base_s, log_p_cond_s = tp_small.conditional_log_probs(h_s)

    all_states = torch.tensor(list(itertools.product(range(c_small), repeat=k_small)), dtype=torch.long, device=device)
    kl_enum = torch.zeros(bsz_s, dtype=torch.float64, device=device)
    q64 = q_probs_s.to(torch.float64)
    lpb64 = log_p_base_s.to(torch.float64)
    lpc64 = log_p_cond_s.to(torch.float64)
    for b in range(bsz_s):
        q_joint = torch.ones(all_states.shape[0], dtype=torch.float64, device=device)
        log_p_joint = torch.zeros(all_states.shape[0], dtype=torch.float64, device=device)
        for i in range(k_small):
            zi = all_states[:, i]
            q_joint = q_joint * q64[b, i, zi]
            if i == root_s:
                log_p_joint = log_p_joint + lpb64[b, i, zi]
            else:
                log_p_joint = log_p_joint + lpc64[b, i, all_states[:, parents_s[i]], zi]
        kl_enum[b] = (q_joint * (torch.log(q_joint.clamp(min=1e-30)) - log_p_joint)).sum()

    max_abs_err_fp32 = float(torch.max(torch.abs(kl_analytic.to(torch.float64) - kl_enum)).item())
    with torch.no_grad():
        log_q64 = torch.log(q64.clamp(min=1e-30))
        q_pa64 = q64.index_select(dim=-2, index=tp_small.parent_idx)
        cross_cond64 = torch.einsum("bkp,bkq,bkpq->bk", q_pa64, q64, lpc64)
        cross_base64 = (q64 * lpb64).sum(dim=-1)
        m64 = tp_small.nonroot_mask.to(torch.float64).unsqueeze(0)
        kl_analytic_fp64 = ((q64 * log_q64).sum(dim=-1) - (m64 * cross_cond64 + (1.0 - m64) * cross_base64)).sum(dim=-1)
    max_abs_err_fp64 = float(torch.max(torch.abs(kl_analytic_fp64 - kl_enum)).item())

    # N = 1,000,000 Monte Carlo verification on sample b=0
    n_mc_big, chunk = 1_000_000, 100_000
    mc_sum = 0.0
    q0, lpb0, lpc0 = q_probs_s[0], log_p_base_s[0], log_p_cond_s[0]
    log_q0 = torch.log(q0.clamp(min=1e-12))
    for _ in range(n_mc_big // chunk):
        zs = torch.stack([torch.multinomial(q0[i], num_samples=chunk, replacement=True) for i in range(k_small)], dim=1)
        lq = sum(log_q0[i, zs[:, i]] for i in range(k_small))
        lp = lpb0[root_s, zs[:, root_s]]
        for i in range(k_small):
            if i != root_s:
                lp = lp + lpc0[i, zs[:, parents_s[i]], zs[:, i]]
        mc_sum += float((lq - lp).sum().item())
    abs_err_mc_1e6 = abs(float(kl_analytic[0].item()) - (mc_sum / float(n_mc_big)))

    # 1b. Exact rep_loss gradients w.r.t. BOTH child q_i and parent q_{pa(i)} (full mode) + verify P0-4 detach/norm modes
    q_logits_req = q_logits_s[:2].detach().clone().requires_grad_(True)
    q_p_req = unimix_probs(q_logits_req, unimix=0.01)
    _, rep_vec = tp_small.kl_dyn_and_rep(h_s[:2], q_p_req)
    grad_auto = torch.autograd.grad(rep_vec.sum(), q_logits_req)[0].detach()

    with torch.no_grad():
        lpb_det, lpc_det = tp_small.conditional_log_probs(h_s[:2])
        q_det = q_p_req.detach()
        log_q_det = torch.log(q_det.clamp(min=1e-12))
        dkl_dq = torch.zeros_like(q_det)
        children_map = {i: [k for k in range(k_small) if k != root_s and parents_s[k] == i] for i in range(k_small)}
        parent_cross_norms = []
        for i in range(k_small):
            if i == root_s:
                d_self = (1.0 + log_q_det[:, i, :]) - lpb_det[:, i, :]
            else:
                exp_lp = torch.einsum("bp,bpq->bq", q_det[:, parents_s[i], :], lpc_det[:, i, :, :])
                d_self = (1.0 + log_q_det[:, i, :]) - exp_lp
            d_ch = torch.zeros_like(d_self)
            for ch in children_map[i]:
                d_ch = d_ch - torch.einsum("bq,bpq->bp", q_det[:, ch, :], lpc_det[:, ch, :, :])
            if children_map[i]:
                parent_cross_norms.append(float(d_ch.norm().item()))
            dkl_dq[:, i, :] = d_self + d_ch
        s_soft = F.softmax(q_logits_req.detach(), dim=-1)
        grad_analytic = (1.0 - 0.01) * s_soft * (dkl_dq - (dkl_dq * s_soft).sum(dim=-1, keepdim=True))
    max_grad_err_analytic = float(torch.max(torch.abs(grad_auto - grad_analytic)).item())

    # Verify P0-4 detach mode zeroes parent cross-gradient while preserving exact forward KL
    tp_small.rep_parent_mode = "detach"
    ql_det = q_logits_s[:2].detach().clone().requires_grad_(True)
    _, rep_det = tp_small.kl_dyn_and_rep(h_s[:2], unimix_probs(ql_det, 0.01))
    grad_detach = torch.autograd.grad(rep_det.sum(), ql_det)[0].detach()
    p04_forward_match_err = float(torch.max(torch.abs(rep_det.detach() - rep_vec.detach())).item())
    p04_root_grad_reduction_ratio = float(grad_detach[:, root_s].norm().item() / max(grad_auto[:, root_s].norm().item(), 1e-12))

    # 1c. P0-5 Non-saddle full-amplitude zero-shock init (g=1, U=0) & parent swap verification
    tp_swap = TreePriorWM(
        d_h=64, k_slots=8, c_classes=8, hidden_dim=64, rank=1, max_depth=4, unimix=0.01, seed=11
    ).to(device)
    h_sw = torch.randn(16, 64, device=device, dtype=torch.float32)
    q_sw = unimix_probs(torch.randn(16, 8, 8, device=device, dtype=torch.float32), 0.01)
    with torch.no_grad():
        lpb_0, lpc_0 = tp_swap.conditional_log_probs(h_sw)
        init_logit_jump = float(torch.max(torch.abs(lpc_0 - lpb_0.unsqueeze(-2))).item())
        kl_base_0 = (q_sw * (torch.log(q_sw.clamp(min=1e-12)) - lpb_0)).sum(dim=(-2, -1))
        init_kl_jump = float(torch.max(torch.abs(tp_swap.eval_exact_kl(h_sw, q_sw) - kl_base_0)).item())
        init_gate_mean = float(tp_swap._compute_gates(h_sw)[:, 1:].mean().item())  # should be exact 1.0

    # Step-1 gradient into U must be full-amplitude non-zero (P0-5: g=1, U=0 -> non-saddle!)
    dyn0, _ = tp_swap.kl_dyn_and_rep(h_sw, q_sw)
    dyn0.mean().backward()
    init_u_grad_norm = float(tp_swap.U.grad.norm().item())

    opt_sw = torch.optim.Adam(tp_swap.parameters(), lr=1e-2)
    for _ in range(15):
        opt_sw.zero_grad(set_to_none=True)
        d_l, _ = tp_swap.kl_dyn_and_rep(h_sw, q_sw)
        d_l.mean().backward()
        opt_sw.step()

    pre_swap_u_norm = float(tp_swap.U.norm().item())
    new_parents = list(tp_swap.parents_list)
    new_parents[3] = 1
    new_parents[5] = 2
    swapped_ids = tp_swap.apply_topology_update(tp_swap.root, new_parents, optimizer=opt_sw, seed=99)
    with torch.no_grad():
        lpb_1, lpc_1 = tp_swap.conditional_log_probs(h_sw)
        swapped_logit_jump = max(
            float(torch.max(torch.abs(lpc_1[:, nid] - lpb_1[:, nid].unsqueeze(-2))).item()) for nid in swapped_ids
        )
        log_q_sw = torch.log(q_sw.clamp(min=1e-12))
        swapped_kl_jump = 0.0
        for nid in swapped_ids:
            kl_b = (q_sw[:, nid] * (log_q_sw[:, nid] - lpb_1[:, nid])).sum(dim=-1)
            q_pa_n = q_sw[:, new_parents[nid]]
            kl_c = (q_sw[:, nid] * log_q_sw[:, nid]).sum(dim=-1) - torch.einsum(
                "bp,bq,bpq->b", q_pa_n, q_sw[:, nid], lpc_1[:, nid]
            )
            swapped_kl_jump = max(swapped_kl_jump, float(torch.max(torch.abs(kl_c - kl_b)).item()))
        max_moment_after_swap = 0.0
        for nid in swapped_ids:
            for p_param, sl in (
                (tp_swap.gate_out.weight, slice(nid, nid + 1)),
                (tp_swap.gate_out.bias, slice(nid, nid + 1)),
                (tp_swap.U, nid),
            ):
                st = opt_sw.state.get(p_param, {})
                for kbuf in ("exp_avg", "exp_avg_sq"):
                    if kbuf in st:
                        max_moment_after_swap = max(max_moment_after_swap, float(st[kbuf][sl].abs().max().item()))

    # 1d. Strict FP32 Wall-Clock Microbenchmark (K=32, C=32, B=16, T=64 full R2-Dreamer train step + H=15 imag + test act)
    bench_arms = [
        "B0_Factorized",
        "Veto1e_SaturatedFactorizedMLP",
        "TreePrior_WM_R1",
        "TreePrior_WM_R4_LowRank",
        "TreePrior_Unconstrained_CL",
        "Veto1c_FixedBalancedTree",
        "Veto1b_AnalyticMix_M8",
        "Veto1g_ProdMix_4x4",
        "Veto1d_MixturePrior_ActionRouted",
        "Veto1a_4BlockAR",
        "Veto1f_2BlockAR",
    ]
    bsz_b, t_b = 16, 64
    fake_batch = {
        "obs": torch.randn(bsz_b, t_b, 3, 64, 64, device=device, dtype=torch.float32),
        "actions": F.one_hot(torch.randint(0, 18, (bsz_b, t_b), device=device), num_classes=18).to(torch.float32),
        "rewards": torch.randn(bsz_b, t_b, device=device, dtype=torch.float32),
        "dones": torch.zeros(bsz_b, t_b, device=device, dtype=torch.float32),
        "is_first": torch.zeros(bsz_b, t_b, device=device, dtype=torch.float32),
    }
    fake_obs_np = np.zeros((64, 64, 3), dtype=np.uint8)
    wallclock: dict[str, Any] = {}
    b0_train_ms = b0_test_ms = b0_params = None

    for arm in bench_arms:
        ag = R2DreamerAgent(action_dim=18, is_discrete=True, prior_arm_name=arm, seed=101).to(device)
        if arm == "TreePrior_Unconstrained_CL":
            ag.prior.apply_topology_update(0, [0] + [i - 1 for i in range(1, 32)], seed=101)
        opt_w = torch.optim.Adam(
            [p for n, p in ag.named_parameters() if not n.startswith(("actor.", "critic."))], lr=3e-4
        )
        opt_a = torch.optim.Adam(list(ag.actor.parameters()) + list(ag.critic.parameters()), lr=1e-4)

        for step_i in range(6):
            ag.world_model_step(fake_batch, opt_w, opt_a, grad_step=step_i + 1, tree_update_interval=9999)
        torch.cuda.synchronize()
        t_times = []
        for step_i in range(25):
            t0 = time.perf_counter()
            ag.world_model_step(fake_batch, opt_w, opt_a, grad_step=step_i + 10, tree_update_interval=9999)
            torch.cuda.synchronize()
            t_times.append((time.perf_counter() - t0) * 1000.0)

        h_im = torch.randn(64, 512, device=device, dtype=torch.float32)
        a_im = fake_batch["actions"][:1, :1].expand(64, 1, 18).squeeze(1)
        for _ in range(8):
            ag.prior.sample(h_im, prev_action=a_im)
        torch.cuda.synchronize()
        im_times = []
        for _ in range(30):
            t0 = time.perf_counter()
            for _h in range(15):
                ag.prior.sample(h_im, prev_action=a_im)
            torch.cuda.synchronize()
            im_times.append((time.perf_counter() - t0) * 1000.0)

        h_act, z_act = ag.init_state(1, device)
        a_act = torch.zeros(1, 18, device=device, dtype=torch.float32)
        for _ in range(15):
            _, h_act, z_act, a_act = ag.act(fake_obs_np, h_act, z_act, a_act, False, device, explore=False)
        torch.cuda.synchronize()
        act_times = []
        for _ in range(60):
            t0 = time.perf_counter()
            _, h_act, z_act, a_act = ag.act(fake_obs_np, h_act, z_act, a_act, False, device, explore=False)
            torch.cuda.synchronize()
            act_times.append((time.perf_counter() - t0) * 1000.0)

        tr_med = float(np.median(t_times))
        im_med = float(np.median(im_times))
        act_med = float(np.median(act_times))
        n_params = count_params(ag)
        prior_params = count_params(ag.prior)
        if arm == "B0_Factorized":
            b0_train_ms, b0_test_ms, b0_params = tr_med, act_med, n_params

        wallclock[arm] = {
            "total_params": n_params,
            "prior_params": prior_params,
            "param_overhead_pct": round(100.0 * (n_params - b0_params) / b0_params, 4),
            "train_step_median_ms": round(tr_med, 3),
            "train_step_ratio_vs_B0": round(tr_med / b0_train_ms, 4),
            "h15_prior_sample_median_ms": round(im_med, 3),
            "test_act_median_ms": round(act_med, 4),
            "test_act_ratio_vs_B0": round(act_med / b0_test_ms, 4),
        }
        del ag, opt_w, opt_a
        torch.cuda.empty_cache()

    c1_out = {
        "exact_kl_k4c4_max_abs_err_vs_enum_fp64": max_abs_err_fp64,
        "exact_kl_k4c4_max_abs_err_vs_enum_fp32": max_abs_err_fp32,
        "exact_kl_k4c4_abs_err_vs_mc_1e6": abs_err_mc_1e6,
        "exact_kl_k4c4_verified": bool(max_abs_err_fp64 < 1e-12 and max_abs_err_fp32 < 1e-5),
        "rep_loss_grad_max_err_vs_analytic": max_grad_err_analytic,
        "rep_loss_parent_cross_term_norms": parent_cross_norms,
        "p04_detach_forward_match_err": p04_forward_match_err,
        "p04_detach_root_grad_ratio": round(p04_root_grad_reduction_ratio, 4),
        "rep_loss_grad_verified": bool(max_grad_err_analytic < 1e-5 and min(parent_cross_norms) > 0.0 and p04_forward_match_err < 1e-6),
        "p05_init_gate_mean": init_gate_mean,
        "p05_init_logit_jump_max": init_logit_jump,
        "p05_init_kl_jump_max": init_kl_jump,
        "p05_init_u_grad_norm_nonsaddle": init_u_grad_norm,
        "pre_swap_u_norm": pre_swap_u_norm,
        "swapped_node_ids": swapped_ids,
        "swapped_logit_jump_max": swapped_logit_jump,
        "swapped_kl_jump_max": swapped_kl_jump,
        "swapped_adam_moment_max": max_moment_after_swap,
        "zero_shock_nonsaddle_verified": bool(
            abs(init_gate_mean - 1.0) < 1e-6
            and init_logit_jump < 1e-7
            and init_kl_jump < 1e-6
            and init_u_grad_norm > 1e-4
            and swapped_logit_jump < 1e-7
            and swapped_kl_jump < 1e-6
            and max_moment_after_swap == 0.0
        ),
        "fp32_wallclock_k32c32_b16t64": wallclock,
        "treeprior_r1_train_ratio": wallclock["TreePrior_WM_R1"]["train_step_ratio_vs_B0"],
        "treeprior_r1_test_ratio": wallclock["TreePrior_WM_R1"]["test_act_ratio_vs_B0"],
        "analytic_mix_m8_train_ratio": wallclock["Veto1b_AnalyticMix_M8"]["train_step_ratio_vs_B0"],
        "prodmix_4x4_train_ratio": wallclock["Veto1g_ProdMix_4x4"]["train_step_ratio_vs_B0"],
    }
    print(
        f"[Check 1 DONE] fp64_err={max_abs_err_fp64:.2e}, grad_err={max_grad_err_analytic:.2e}, "
        f"init_U_grad={init_u_grad_norm:.3f}, swap_kl_jump={swapped_kl_jump:.2e} | "
        f"Train ratios: TreeR1={c1_out['treeprior_r1_train_ratio']:.3f}x, "
        f"TreeR4LR={wallclock['TreePrior_WM_R4_LowRank']['train_step_ratio_vs_B0']:.3f}x, "
        f"AnalyticMixM8={c1_out['analytic_mix_m8_train_ratio']:.3f}x, "
        f"ProdMix4x4={c1_out['prodmix_4x4_train_ratio']:.3f}x, "
        f"4BlockAR={wallclock['Veto1a_4BlockAR']['train_step_ratio_vs_B0']:.3f}x",
        flush=True,
    )
    return c1_out


# ---------------------------------------------------------------------------
# P0-2 Counterfactual Same-State Multi-Sampling True TC Audit on ALE
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_ale_counterfactual_tc_audit(
    agent: R2DreamerAgent,
    game: str,
    sticky: float,
    device: torch.device,
    n_states: int = 24,
    n_draws: int = 16,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    P0-2 Counterfactual Same-State Multi-Sampling Audit:
    From identical ALE hardware state (s_t, a_cmd) via cloneState()/restoreState(),
    sample N=16 independent counterfactual o_{t+1} transitions using exact per-frame
    ALE sticky-action coin p=sticky across frameskip=4 frames.
    Directly measures true conditional Total Correlation TC_cf(Z_{t+1} | h_{t+1})
    with ZERO marginal-head approximation error!
    """
    import ale_py
    import gymnasium as gym

    gym.register_envs(ale_py)
    agent.eval()
    rng = np.random.default_rng(seed)

    # frameskip=1 env so we execute exact 4-frame per-frame sticky coin flips identically to ALE C++
    env = gym.make(f"ALE/{game}-v5", repeat_action_probability=0.0, frameskip=1, full_action_space=False)
    ale = env.unwrapped.ale
    action_set = ale.getMinimalActionSet()
    obs_raw, _ = env.reset(seed=seed)
    obs = resize_rgb_64(obs_raw)

    h, z = agent.init_state(1, device)
    a_prev_t = torch.zeros(1, agent.action_dim, device=device, dtype=torch.float32)
    prev_act_idx = 0
    is_first = True

    tc_vals = []
    mi_pair_max_vals = []
    pixel_diff_fracs = []
    collected = 0

    for step in range(400):
        act_vec, h, z, a_cmd_t = agent.act(obs, h, z, a_prev_t, is_first, device, explore=True)
        cmd_idx = int(np.argmax(act_vec))
        is_first = False

        # Collect counterfactuals after warmup (step >= 35) whenever cmd != prev_act (or every 10 steps)
        if step >= 35 and collected < n_states and (cmd_idx != prev_act_idx or step % 10 == 0):
            # Advance GRU to h_{t+1} (identical for all N counterfactual draws!)
            h_next = agent.rss_step(h, z, a_cmd_t)
            st_clone = ale.cloneState()

            frames_cf = []
            for _ in range(n_draws):
                ale.restoreState(st_clone)
                cur_prev = prev_act_idx
                last_rgb = None
                for _f in range(4):
                    exec_idx = cur_prev if (sticky > 0.0 and float(rng.random()) < sticky) else cmd_idx
                    ale.act(action_set[exec_idx])
                    cur_prev = exec_idx
                    last_rgb = ale.getScreenRGB()
                frames_cf.append(resize_rgb_64(last_rgb))

            # Restore state before continuing main rollout
            ale.restoreState(st_clone)

            frames_np = np.stack(frames_cf, axis=0)  # (N_draws, 64, 64, 3)
            px_diff = float(np.mean(np.abs(frames_np.astype(np.float32) - frames_np[:1].astype(np.float32)) > 0.5))
            pixel_diff_fracs.append(px_diff)

            obs_batch = torch.from_numpy(frames_np).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.5
            emb_cf = agent.encoder(obs_batch)  # (N_draws, d_embed)
            h_rep = h_next.expand(n_draws, -1)
            q_cf = agent.posterior_probs(h_rep, emb_cf)  # (N_draws, K, C)

            # Aggregate posterior q_bar(z) = (1/N) sum_{r=1}^N prod_i q_i^{(r)}(z_i)
            q_bar_marg = q_cf.mean(dim=0)  # (K, C)
            sum_h_marg = float((-(q_bar_marg * torch.log(q_bar_marg.clamp(min=1e-12))).sum(dim=-1)).sum().item())

            # Exact MC estimate of H(q_bar) = E_{z ~ q_bar}[-log ( (1/N) sum_r prod_i q_i^{(r)}(z_i) )]
            # Draw 64 samples from each component r (16*64 = 1024 exact draws from q_bar)
            log_q_cf = torch.log(q_cf.clamp(min=1e-12))  # (N_draws, K, C)
            n_s = 64
            q_flat = q_cf.reshape(n_draws * agent.k_slots, agent.c_classes)
            z_idx = torch.multinomial(q_flat, num_samples=n_s, replacement=True)  # (N*K, n_s)
            z_idx = z_idx.reshape(n_draws, agent.k_slots, n_s).permute(0, 2, 1).reshape(-1, agent.k_slots)  # (M, K)
            # Compute log prod_i q_i^{(r)}(z_m) for all m and all r -> (M, N_draws)
            m_tot = z_idx.shape[0]
            # log_q_cf: (N_draws, K, C), gather z_idx: (M, K)
            z_exp = z_idx.unsqueeze(1).unsqueeze(-1).expand(m_tot, n_draws, agent.k_slots, 1)
            lq_exp = log_q_cf.unsqueeze(0).expand(m_tot, n_draws, agent.k_slots, agent.c_classes)
            comp_lp = lq_exp.gather(-1, z_exp).squeeze(-1).sum(dim=-1)  # (M, N_draws)
            log_qbar_z = torch.logsumexp(comp_lp - math.log(float(n_draws)), dim=-1)  # (M,)
            h_joint = float((-log_qbar_z).mean().item())
            tc_cf = max(0.0, sum_h_marg - h_joint)
            tc_vals.append(tc_cf)

            # Also exact pairwise mutual information max_{i<j} I(Z_i; Z_j | h_{t+1}) from q_cf
            # joint_{ij}(c1, c2) = (1/N) sum_r q_{r,i,c1} q_{r,j,c2}
            q_np = q_cf.cpu().numpy().astype(np.float64)
            qb_np = q_bar_marg.cpu().numpy().astype(np.float64)
            max_pmi = 0.0
            for i in range(agent.k_slots):
                for j in range(i + 1, agent.k_slots):
                    jnt = np.einsum("rc,rd->cd", q_np[:, i, :], q_np[:, j, :]) / float(n_draws)
                    prod = np.outer(qb_np[i], qb_np[j])
                    mask = (jnt > 1e-12) & (prod > 1e-12)
                    pmi = float((jnt[mask] * np.log(jnt[mask] / prod[mask])).sum())
                    if pmi > max_pmi:
                        max_pmi = pmi
            mi_pair_max_vals.append(max_pmi)
            collected += 1

        # Step main trajectory by 4 frames
        cur_prev = prev_act_idx
        last_rgb = None
        for _f in range(4):
            exec_idx = cur_prev if (sticky > 0.0 and float(rng.random()) < sticky) else cmd_idx
            ale.act(action_set[exec_idx])
            cur_prev = exec_idx
            last_rgb = ale.getScreenRGB()
        prev_act_idx = cur_prev
        a_prev_t = a_cmd_t
        obs = resize_rgb_64(last_rgb)
        if ale.game_over():
            obs_raw, _ = env.reset(seed=seed + step + 1)
            obs = resize_rgb_64(obs_raw)
            h, z = agent.init_state(1, device)
            a_prev_t.zero_()
            prev_act_idx = 0
            is_first = True

    env.close()
    return {
        "n_states": len(tc_vals),
        "n_draws_per_state": n_draws,
        "mean_pixel_diff_frac": round(float(np.mean(pixel_diff_fracs)) if pixel_diff_fracs else 0.0, 5),
        "true_counterfactual_tc_mean_nats": round(float(np.mean(tc_vals)) if tc_vals else 0.0, 5),
        "true_counterfactual_tc_max_nats": round(float(np.max(tc_vals)) if tc_vals else 0.0, 5),
        "true_counterfactual_max_pair_mi_mean_nats": round(float(np.mean(mi_pair_max_vals)) if mi_pair_max_vals else 0.0, 5),
    }


# ---------------------------------------------------------------------------
# Check 2a: Real 25k-Step R2-Dreamer Existence Audit + 16-Arm Microscope
# ---------------------------------------------------------------------------

def make_env_for_cell(cell: dict[str, Any], seed: int):
    if cell["suite"] == "Atari":
        return AtariEnvWrapper(cell["task"], sticky=cell["sticky"], seed=seed)
    return DMCVisionWrapper(
        cell["domain"],
        cell["task"],
        sticky=cell["sticky"],
        actuator_noise=cell["actuator_noise"],
        per_group_factors=cell.get("per_group_factors", 1),
        action_repeat=2,
        seed=seed,
    )


def train_online_r2_dreamer(
    cell: dict[str, Any],
    prior_arm_name: str,
    device: torch.device,
    env_steps: int = 25000,
    grad_steps: int = 450,
    n_envs: int = 8,
    seed: int = 101,
    eval_episodes: int = 8,
) -> tuple[R2DreamerAgent, SequenceReplayBuffer, dict[str, Any]]:
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    envs = [make_env_for_cell(cell, seed=seed + e * 37) for e in range(n_envs)]
    action_dim = envs[0].action_dim
    is_discrete = envs[0].is_discrete
    agent = R2DreamerAgent(
        action_dim=action_dim,
        is_discrete=is_discrete,
        prior_arm_name=prior_arm_name,
        seed=seed,
    ).to(device)

    steps_per_env = (env_steps + n_envs - 1) // n_envs
    buf = SequenceReplayBuffer(n_envs=n_envs, cap_per_env=steps_per_env + 16, action_dim=action_dim)

    opt_wm = torch.optim.Adam(
        [p for n, p in agent.named_parameters() if not n.startswith(("actor.", "critic."))], lr=3e-4
    )
    opt_ac = torch.optim.Adam(list(agent.actor.parameters()) + list(agent.critic.parameters()), lr=1e-4)

    obs_n = np.stack([e.reset() for e in envs], axis=0)
    is_first_n = np.ones(n_envs, dtype=np.float32)
    h_st, z_st = agent.init_state(n_envs, device)
    a_st = torch.zeros(n_envs, action_dim, device=device, dtype=torch.float32)

    warmup_rounds = max(64, 1500 // n_envs)
    total_rounds = steps_per_env
    train_rounds = max(1, total_rounds - warmup_rounds)
    updates_per_round_float = float(grad_steps) / float(train_rounds)
    update_budget = 0.0
    done_grad = 0

    ep_rets = np.zeros(n_envs, dtype=np.float64)
    train_ep_returns: list[float] = []
    kl_trace: list[float] = []
    bt_trace: list[float] = []

    for rnd in range(total_rounds):
        if rnd < warmup_rounds:
            if is_discrete:
                a_idx = rng.integers(0, action_dim, size=n_envs)
                act_n = np.zeros((n_envs, action_dim), dtype=np.float32)
                act_n[np.arange(n_envs), a_idx] = 1.0
            else:
                act_n = rng.uniform(-1.0, 1.0, size=(n_envs, action_dim)).astype(np.float32)
        else:
            agent.eval()
            act_n, h_st, z_st, a_st = agent.act_batch(obs_n, h_st, z_st, a_st, is_first_n, device, explore=True)

        next_obs_list = []
        rew_n = np.zeros(n_envs, dtype=np.float32)
        done_n = np.zeros(n_envs, dtype=np.float32)
        next_first_n = np.zeros(n_envs, dtype=np.float32)
        for i, env in enumerate(envs):
            no, r, d = env.step(act_n[i])
            rew_n[i] = r
            done_n[i] = 1.0 if d else 0.0
            ep_rets[i] += r
            if d:
                train_ep_returns.append(float(ep_rets[i]))
                ep_rets[i] = 0.0
                next_obs_list.append(env.reset())
                next_first_n[i] = 1.0
            else:
                next_obs_list.append(no)
                next_first_n[i] = 0.0

        buf.add_batch(obs_n, act_n, rew_n, done_n, is_first_n)
        obs_n = np.stack(next_obs_list, axis=0)
        is_first_n = next_first_n

        if rnd >= warmup_rounds and buf.steps_per_env >= 64 and done_grad < grad_steps:
            update_budget += updates_per_round_float
            n_up = int(update_budget)
            if n_up > 0:
                update_budget -= n_up
                agent.train()
                for _ in range(min(n_up, grad_steps - done_grad)):
                    batch = buf.sample_sequences(batch_size=32, seq_len=32, rng=rng, device=device)
                    stats = agent.world_model_step(batch, opt_wm, opt_ac, grad_step=done_grad + 1, tree_update_interval=150)
                    done_grad += 1
                    if done_grad > grad_steps - 60:
                        kl_trace.append(stats["kl_raw"])
                        bt_trace.append(stats["bt_loss"])

    for env in envs:
        env.close()

    eval_rets: list[float] = []
    if eval_episodes > 0:
        agent.eval()
        eval_envs = [make_env_for_cell(cell, seed=5000 + i) for i in range(eval_episodes)]
        obs_e = np.stack([e.reset(seed=5000 + i) for i, e in enumerate(eval_envs)], axis=0)
        h_e, z_e = agent.init_state(eval_episodes, device)
        a_e = torch.zeros(eval_episodes, action_dim, device=device, dtype=torch.float32)
        first_e = np.ones(eval_episodes, dtype=np.float32)
        alive = np.ones(eval_episodes, dtype=bool)
        rets_e = np.zeros(eval_episodes, dtype=np.float64)
        max_eval_steps = 600 if cell["suite"] == "Atari" else 500
        for _ in range(max_eval_steps):
            if not alive.any():
                break
            act_e, h_e, z_e, a_e = agent.act_batch(obs_e, h_e, z_e, a_e, first_e, device, explore=False)
            first_e[:] = 0.0
            for i, e in enumerate(eval_envs):
                if not alive[i]:
                    continue
                no, r, d = e.step(act_e[i])
                obs_e[i] = no
                rets_e[i] += r
                if d:
                    alive[i] = False
        for e in eval_envs:
            e.close()
        eval_rets = [float(x) for x in rets_e]

    wall_s = time.perf_counter() - t_start
    meta = {
        "env_steps": int(total_rounds * n_envs),
        "grad_steps": done_grad,
        "wall_s": round(wall_s, 2),
        "final_kl_raw_mean": round(float(np.mean(kl_trace)) if kl_trace else 0.0, 4),
        "final_bt_loss_mean": round(float(np.mean(bt_trace)) if bt_trace else 0.0, 4),
        "train_episodes_completed": len(train_ep_returns),
        "train_last5_return_mean": round(float(np.mean(train_ep_returns[-5:])) if train_ep_returns else 0.0, 3),
        "eval_returns": [round(x, 3) for x in eval_rets],
        "eval_return_mean": round(float(np.mean(eval_rets)) if eval_rets else 0.0, 3),
        "eval_return_std": round(float(np.std(eval_rets)) if eval_rets else 0.0, 3),
    }
    return agent, buf, meta


def measure_rep_loss_grad_variance(
    prior: nn.Module, h_mb: torch.Tensor, q_logits_mb: torch.Tensor, a_mb: torch.Tensor, n_reps: int = 16
) -> float:
    """Measure Monte Carlo variance of d rep_loss / d q_logits on the exact same fixed minibatch."""
    grads = []
    for _ in range(n_reps):
        ql = q_logits_mb.detach().clone().requires_grad_(True)
        qp = unimix_probs(ql, 0.01)
        _, rep = prior.kl_dyn_and_rep(h_mb, qp, prev_action=a_mb)
        g = torch.autograd.grad(rep.mean(), ql)[0].detach()
        grads.append(g)
    stacked = torch.stack(grads, dim=0)
    return float(stacked.var(dim=0, unbiased=True).mean().item())


def compute_empirical_top_pairs(q_val: torch.Tensor, top_k: int = 10) -> tuple[list[tuple[int, int]], float]:
    n_tot, k_slots, c_classes = q_val.shape
    q_np = q_val.detach().cpu().numpy().astype(np.float64)
    rng = np.random.default_rng(2027)
    cdf = np.cumsum(q_np, axis=-1)
    u = rng.random((n_tot, k_slots, 1))
    tok = (u > cdf).sum(axis=-1).clip(0, c_classes - 1)

    mi_mat = np.zeros((k_slots, k_slots), dtype=np.float64)
    for i in range(k_slots):
        pi = np.bincount(tok[:, i], minlength=c_classes).astype(np.float64) / float(n_tot)
        for j in range(i + 1, k_slots):
            pj = np.bincount(tok[:, j], minlength=c_classes).astype(np.float64) / float(n_tot)
            joint = np.zeros((c_classes, c_classes), dtype=np.float64)
            np.add.at(joint, (tok[:, i], tok[:, j]), 1.0)
            joint /= float(n_tot)
            denom = np.outer(pi, pj)
            mask = (joint > 0) & (denom > 0)
            mi = float((joint[mask] * np.log(joint[mask] / denom[mask])).sum())
            mi_mat[i, j] = mi
            mi_mat[j, i] = mi

    tri_i, tri_j = np.triu_indices(k_slots, k=1)
    vals = mi_mat[tri_i, tri_j]
    order = np.argsort(vals)[::-1]
    top_pairs = [(int(tri_i[idx]), int(tri_j[idx])) for idx in order[:top_k]]
    return top_pairs, float(vals[order[:31]].sum())


def run_cell_microscope(cell: dict[str, Any], device: torch.device, seed: int = 101) -> dict[str, Any]:
    cell_id = cell["id"]
    print(f"\n[Check 2a] Cell={cell_id}: training 25k-step strict-FP32 R2-Dreamer...", flush=True)
    agent, buf, train_meta = train_online_r2_dreamer(
        cell,
        prior_arm_name="B0_Factorized",
        device=device,
        env_steps=25000,
        grad_steps=450,
        n_envs=8,
        seed=seed,
        eval_episodes=8,
    )

    # P0-2 Counterfactual ALE same-state multi-sampling true TC audit (for Atari cells)
    cf_audit = None
    if cell["suite"] == "Atari":
        cf_audit = run_ale_counterfactual_tc_audit(
            agent, game=cell["task"], sticky=cell["sticky"], device=device, n_states=24, n_draws=16, seed=seed + 55
        )

    # Disjoint train (first 75% of each env track) vs val (last 25% of each env track)
    split_pt = int(buf.steps_per_env * 0.75)
    rng_ext = np.random.default_rng(seed + 777)
    train_traj = agent.extract_posterior_trajectories(
        buf, n_seqs=128, seq_len=32, step_lo=0, step_hi=split_pt, rng=rng_ext, device=device
    )
    val_traj = agent.extract_posterior_trajectories(
        buf, n_seqs=128, seq_len=32, step_lo=split_pt, step_hi=buf.steps_per_env, rng=rng_ext, device=device
    )

    h_tr_seq, q_tr_seq = train_traj["h"], train_traj["q"]
    h_va_seq, q_va_seq = val_traj["h"], val_traj["q"]
    h_tr = h_tr_seq.reshape(-1, agent.d_h)
    q_tr = q_tr_seq.reshape(-1, agent.k_slots, agent.c_classes)
    a_tr = train_traj["prev_actions"].reshape(-1, agent.action_dim)
    h_va = h_va_seq.reshape(-1, agent.d_h)
    q_va = q_va_seq.reshape(-1, agent.k_slots, agent.c_classes)
    a_va = val_traj["prev_actions"].reshape(-1, agent.action_dim)

    with torch.no_grad():
        q_bar_marg = q_va.mean(dim=0)
        z_marg_ent = float((-(q_bar_marg * torch.log(q_bar_marg.clamp(min=1e-12))).sum(dim=-1)).mean().item())
        z_cond_ent = float((-(q_va * torch.log(q_va.clamp(min=1e-12))).sum(dim=-1)).mean().item())
        enc_std = float(val_traj["embeds"].std(dim=(0, 1)).mean().item())
        b0_online_kl_val = agent.prior.eval_exact_kl(h_va, q_va, prev_action=a_va)
        frac_le_fb = float((b0_online_kl_val <= 1.0).float().mean().item())

    # P0-2: Capacity-matched detached marginal head (>= B0 prior MLP: 2x512 LN+SiLU) trained on TRAIN split only
    marg_net = nn.Sequential(
        nn.Linear(agent.d_h, 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Linear(512, 512),
        nn.LayerNorm(512),
        nn.SiLU(),
        nn.Linear(512, agent.k_slots * agent.c_classes),
    ).to(device)
    opt_m = torch.optim.Adam(marg_net.parameters(), lr=3e-3)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=300, eta_min=3e-4)
    rng_fit = np.random.default_rng(seed + 999)
    n_tr = h_tr.shape[0]
    for _ in range(300):
        idx = torch.from_numpy(rng_fit.integers(0, n_tr, size=256)).to(device)
        lm = marg_net(h_tr[idx]).reshape(-1, agent.k_slots, agent.c_classes)
        loss_m = -(q_tr[idx] * log_unimix_probs(lm, 0.01)).sum(dim=(-2, -1)).mean()
        opt_m.zero_grad(set_to_none=True)
        loss_m.backward()
        opt_m.step()
        sched_m.step()

    with torch.no_grad():
        p_marg_tr_seq = unimix_probs(marg_net(h_tr_seq).reshape_as(q_tr_seq), 0.01)
        p_marg_va_seq = unimix_probs(marg_net(h_va_seq).reshape_as(q_va_seq), 0.01)

    # P0-3: Exact full 32x32 (NO JL8!) trajectory-level (B//2 vs B//2) split-half S_ij (G=8 buckets)
    dep_train_full = compute_offline_bucketed_split_half_scores(
        h_tr_seq, q_tr_seq, p_marg_tr_seq, n_buckets=8, n_perm_null=4, seed=seed + 1
    )
    dep_val_full = compute_offline_bucketed_split_half_scores(
        h_va_seq, q_va_seq, p_marg_va_seq, n_buckets=8, n_perm_null=4, seed=seed + 2
    )

    # P0-4: Discover depth-<=4, deg_out<=6 Prim tree & unconstrained CL strictly on TRAIN split (G5 clean!)
    tree_d4 = build_depth_bounded_prim_tree(dep_train_full["s_bucket_matrix"], max_depth=4, max_out_degree=6)
    tree_cl = build_depth_bounded_prim_tree(
        dep_train_full["s_bucket_matrix"], max_depth=agent.k_slots - 1, max_out_degree=agent.k_slots
    )

    top_pairs, top31_emp_mi = compute_empirical_top_pairs(q_va, top_k=10)

    # 16-arm microscope on identical TRAIN split -> DISJOINT VAL split
    arm_results: dict[str, Any] = {}
    b0_val_kl = None
    veto1e_val_kl = None
    h_gv, a_gv = h_va[:64].detach(), a_va[:64].detach()
    q_logits_gv = torch.log(q_va[:64].detach().clamp(min=1e-6))

    for arm_name in ALL_PRIOR_ARMS:
        torch.manual_seed(seed + 31)
        prior = make_prior_arm(
            arm_name,
            d_h=agent.d_h,
            action_dim=agent.action_dim,
            k_slots=agent.k_slots,
            c_classes=agent.c_classes,
            unimix=0.01,
            seed=seed + 31,
        ).to(device)
        if arm_name in ("TreePrior_WM_R1", "TreePrior_WM_R4_LowRank", "TreePrior_WM_R4_Full"):
            prior.apply_topology_update(tree_d4["root"], tree_d4["parents"], seed=seed + 31)
        elif arm_name == "TreePrior_Unconstrained_CL":
            prior.apply_topology_update(tree_cl["root"], tree_cl["parents"], seed=seed + 31)

        # Give Veto1e_SaturatedFactorizedMLP full 450 steps to guarantee saturation (P0-2)
        fit_steps = 450 if arm_name == "Veto1e_SaturatedFactorizedMLP" else 300
        opt_p = torch.optim.Adam(prior.parameters(), lr=3e-3)
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=fit_steps, eta_min=3e-4)
        rng_arm = np.random.default_rng(seed + 1001)
        t_fit0 = time.perf_counter()
        prior.train()
        for _ in range(fit_steps):
            idx = torch.from_numpy(rng_arm.integers(0, n_tr, size=256)).to(device)
            dyn, _ = prior.kl_dyn_and_rep(h_tr[idx], q_tr[idx], prev_action=a_tr[idx])
            aux = prior.extra_aux_loss(h_tr[idx], q_tr[idx])
            loss = dyn.mean() + aux
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(prior.parameters(), 100.0)
            opt_p.step()
            sched_p.step()
        fit_s = time.perf_counter() - t_fit0

        prior.eval()
        with torch.no_grad():
            val_kl_vec = prior.eval_exact_kl(h_va, q_va, prev_action=a_va, n_mc=16)
            tr_kl_vec = prior.eval_exact_kl(h_tr[:1024], q_tr[:1024], prev_action=a_tr[:1024], n_mc=16)
            val_kl = float(val_kl_vec.mean().item())
            val_kl_se = float(val_kl_vec.std().item() / math.sqrt(val_kl_vec.numel()))
            tr_kl = float(tr_kl_vec.mean().item())
            extra_tight = {}
            if arm_name == "Veto1b_AnalyticMix_M8" and isinstance(prior, LatentMixturePrior):
                mc_kl = float(prior.eval_mc_kl(h_va[:512], q_va[:512], n_mc=24).mean().item())
                an_kl = float(prior.eval_exact_kl(h_va[:512], q_va[:512]).mean().item())
                extra_tight["analytic_upper_minus_mc_gap_nats"] = round(an_kl - mc_kl, 5)
        if arm_name == "B0_Factorized":
            b0_val_kl = val_kl
        if arm_name == "Veto1e_SaturatedFactorizedMLP":
            veto1e_val_kl = val_kl

        h15_metrics = evaluate_open_loop_h15_and_chimera(agent, prior, val_traj, top_pairs=top_pairs, horizon=15)
        rep_grad_var = measure_rep_loss_grad_variance(prior, h_gv, q_logits_gv, a_gv, n_reps=16)

        arm_results[arm_name] = {
            "prior_params": count_params(prior),
            "fit_s": round(fit_s, 2),
            "train_kl_nats": round(tr_kl, 4),
            "val_kl_nats": round(val_kl, 4),
            "val_kl_se": round(val_kl_se, 4),
            "delta_kl_vs_B0_nats": round(b0_val_kl - val_kl, 4),
            "delta_kl_vs_Veto1e_nats": round((veto1e_val_kl if veto1e_val_kl is not None else b0_val_kl) - val_kl, 4),
            "rep_loss_grad_var": rep_grad_var,
            **extra_tight,
            **{k: round(v, 5) for k, v in h15_metrics.items()},
        }
        del prior, opt_p

    # Backfill delta_kl_vs_Veto1e_nats for B0
    arm_results["B0_Factorized"]["delta_kl_vs_Veto1e_nats"] = round(veto1e_val_kl - b0_val_kl, 4)

    cf_str = f"CF_TC={cf_audit['true_counterfactual_tc_mean_nats']:.4f}" if cf_audit else "CF_TC=N/A"
    print(
        f"[Check 2a DONE] {cell_id}: online_KL={float(b0_online_kl_val.mean()):.2f} (<=fb={frac_le_fb:.1%}), "
        f"{cf_str}, SNR_max={dep_val_full['snr_max_vs_null_max']:.2f}x | "
        f"vs Veto1e: B0={arm_results['B0_Factorized']['delta_kl_vs_Veto1e_nats']:+.3f}, "
        f"TreeR1={arm_results['TreePrior_WM_R1']['delta_kl_vs_Veto1e_nats']:+.3f}, "
        f"TreeR4LR={arm_results['TreePrior_WM_R4_LowRank']['delta_kl_vs_Veto1e_nats']:+.3f}, "
        f"FixBal={arm_results['Veto1c_FixedBalancedTree']['delta_kl_vs_Veto1e_nats']:+.3f}, "
        f"MixM8={arm_results['Veto1b_AnalyticMix_M8']['delta_kl_vs_Veto1e_nats']:+.3f}, "
        f"Prod4x4={arm_results['Veto1g_ProdMix_4x4']['delta_kl_vs_Veto1e_nats']:+.3f}, "
        f"4BlkAR={arm_results['Veto1a_4BlockAR']['delta_kl_vs_Veto1e_nats']:+.3f}",
        flush=True,
    )

    return {
        "cell": cell,
        "online_b0_train": train_meta,
        "counterfactual_ale_tc_audit": cf_audit,
        "representation_health": {
            "z_marginal_entropy_nats": round(z_marg_ent, 4),
            "z_posterior_cond_entropy_nats": round(z_cond_ent, 4),
            "z_max_entropy_nats": round(math.log(32.0), 4),
            "enc_embed_std_mean": round(enc_std, 4),
            "val_b0_online_kl_nats": round(float(b0_online_kl_val.mean().item()), 4),
            "frac_val_kl_le_free_bits_1nat": round(frac_le_fb, 4),
            "frac_val_kl_above_free_bits_1nat": round(1.0 - frac_le_fb, 4),
            "top31_empirical_marginal_mi_nats": round(top31_emp_mi, 4),
        },
        "dependence_audit_val_full_32x32_traj_split": {
            k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in dep_val_full.items()
            if not k.endswith("_matrix")
        },
        "discovered_tree_d4_deg6": {
            "root": tree_d4["root"],
            "max_depth_actual": tree_d4["max_depth_actual"],
            "max_out_degree_actual": tree_d4["max_out_degree_actual"],
            "edge_weight_sum": round(tree_d4["edge_weight_sum"], 5),
        },
        "discovered_tree_unconstrained_cl": {
            "root": tree_cl["root"],
            "max_depth_actual": tree_cl["max_depth_actual"],
            "max_out_degree_actual": tree_cl["max_out_degree_actual"],
            "edge_weight_sum": round(tree_cl["edge_weight_sum"], 5),
        },
        "arms": arm_results,
    }


# ---------------------------------------------------------------------------
# Check 2b: Online 25k-Step End-to-End RL Return Head-to-Head
# ---------------------------------------------------------------------------

def run_online_25k_head2head(
    cells: list[dict[str, Any]],
    check2a: dict[str, Any],
    device: torch.device,
    seed: int = 101,
) -> dict[str, Any]:
    print("\n[Check 2b] Running online 25k-step end-to-end R2-Dreamer head-to-head...", flush=True)
    out: dict[str, Any] = {}
    for cell in cells:
        cid = cell["id"]
        out[cid] = {}
        for arm in ONLINE_HEAD2HEAD_ARMS:
            if arm == "B0_Factorized" and cid in check2a:
                meta = check2a[cid]["online_b0_train"]
                out[cid][arm] = meta
                print(
                    f"  [2b] {cid} | {arm:24s} | eval_ret={meta['eval_return_mean']:7.2f} +/- {meta['eval_return_std']:5.2f} "
                    f"| kl={meta['final_kl_raw_mean']:5.2f} | wall={meta['wall_s']:5.1f}s (reused Check 2a)",
                    flush=True,
                )
                continue
            agent, _, meta = train_online_r2_dreamer(
                cell,
                prior_arm_name=arm,
                device=device,
                env_steps=25000,
                grad_steps=450,
                n_envs=8,
                seed=seed,
                eval_episodes=8,
            )
            out[cid][arm] = meta
            del agent
            torch.cuda.empty_cache()
            print(
                f"  [2b] {cid} | {arm:24s} | eval_ret={meta['eval_return_mean']:7.2f} +/- {meta['eval_return_std']:5.2f} "
                f"| kl={meta['final_kl_raw_mean']:5.2f} | wall={meta['wall_s']:5.1f}s",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Gate Evaluation (scope.json + Audit #95 P0-1..P0-6 Hard-Stop Gates)
# ---------------------------------------------------------------------------

def evaluate_phase00_gates(check1: dict[str, Any], check2a: dict[str, Any]) -> dict[str, Any]:
    atari_ids = [cid for cid in check2a if cid.startswith("Atari/")]
    all_ids = list(check2a.keys())

    # P0-2: Net KL drop relative to Veto1e_SaturatedFactorizedMLP
    best_atari_dkl_r1_vs_v1e = max(check2a[cid]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"] for cid in atari_ids)
    best_atari_dkl_r4lr_vs_v1e = max(check2a[cid]["arms"]["TreePrior_WM_R4_LowRank"]["delta_kl_vs_Veto1e_nats"] for cid in atari_ids)
    best_all_dkl_r1_vs_v1e = max(check2a[cid]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids)
    best_all_dkl_r4lr_vs_v1e = max(check2a[cid]["arms"]["TreePrior_WM_R4_LowRank"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids)

    best_atari_snr = max(
        check2a[cid]["dependence_audit_val_full_32x32_traj_split"]["snr_max_vs_null_max"] for cid in atari_ids
    )

    # P0-2: sticky=0.25 vs sticky=0.0 Delta_KL lift
    sticky_lift_frost = (
        check2a["Atari/Frostbite_s0.25"]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"]
        - check2a["Atari/Frostbite_s0.0"]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"]
    )
    sticky_lift_seaq = (
        check2a["Atari/Seaquest_s0.25"]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"]
        - check2a["Atari/Seaquest_s0.0"]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"]
    )

    beats_fixed_bal_cells = [
        cid for cid in all_ids
        if check2a[cid]["arms"]["TreePrior_WM_R1"]["val_kl_nats"] < check2a[cid]["arms"]["Veto1c_FixedBalancedTree"]["val_kl_nats"]
    ]
    beats_fixed_rand_cells = [
        cid for cid in all_ids
        if check2a[cid]["arms"]["TreePrior_WM_R1"]["val_kl_nats"] < check2a[cid]["arms"]["Veto1c_FixedRandTree"]["val_kl_nats"]
    ]

    # P0-1: Direct comparison vs Veto1b_AnalyticMix_M8 & Veto1g_ProdMix_4x4 (BOTH are zero-variance analytic!)
    mean_v1e_r1 = float(np.mean([check2a[cid]["arms"]["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids]))
    mean_v1e_r4lr = float(np.mean([check2a[cid]["arms"]["TreePrior_WM_R4_LowRank"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids]))
    mean_v1e_m8 = float(np.mean([check2a[cid]["arms"]["Veto1b_AnalyticMix_M8"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids]))
    mean_v1e_pm44 = float(np.mean([check2a[cid]["arms"]["Veto1g_ProdMix_4x4"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids]))
    mean_v1e_ar4 = float(np.mean([check2a[cid]["arms"]["Veto1a_4BlockAR"]["delta_kl_vs_Veto1e_nats"] for cid in all_ids]))

    r1_tr = check1["treeprior_r1_train_ratio"]
    m8_tr = check1["analytic_mix_m8_train_ratio"]
    pm_tr = check1["prodmix_4x4_train_ratio"]

    # Dominance check: if a zero-variance analytic steelman (M8 or ProdMix_4x4) beats BOTH TreeR1 and TreeR4_LowRank
    # on held-out KL AND is faster (or equal) in strict FP32 wall-clock (and also zero grad variance!), TreePrior is dominated!
    best_tree_mean = max(mean_v1e_r1, mean_v1e_r4lr)
    m8_dominates = (mean_v1e_m8 > best_tree_mean) and (m8_tr <= r1_tr)
    pm44_dominates = (mean_v1e_pm44 > best_tree_mean) and (pm_tr <= r1_tr)

    # Check multi-factor E=4 DMC quadruped cell specifically (P0-6)
    quad_arms = check2a["DMC/quadruped_walk_E4_multi"]["arms"]
    quad_tree_beats_mix = max(
        quad_arms["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"],
        quad_arms["TreePrior_WM_R4_LowRank"]["delta_kl_vs_Veto1e_nats"],
    ) > max(
        quad_arms["Veto1b_AnalyticMix_M8"]["delta_kl_vs_Veto1e_nats"],
        quad_arms["Veto1g_ProdMix_4x4"]["delta_kl_vs_Veto1e_nats"],
    )

    gates = {
        "G1_check1_algebra_grad_swap": {
            "status": "PASS"
            if (check1["exact_kl_k4c4_verified"] and check1["rep_loss_grad_verified"] and check1["zero_shock_nonsaddle_verified"])
            else "FAIL",
            "detail": f"fp64_err={check1['exact_kl_k4c4_max_abs_err_vs_enum_fp64']:.2e}, grad_err={check1['rep_loss_grad_max_err_vs_analytic']:.2e}, init_U_grad={check1['p05_init_u_grad_norm_nonsaddle']:.3f}, swap_kl_jump={check1['swapped_kl_jump_max']:.2e}",
        },
        "G2_wallclock_fp32": {
            "status": "PASS" if (r1_tr <= 1.15 and check1["treeprior_r1_test_ratio"] <= 1.02) else "FAIL",
            "strict_1_08_status": "PASS" if r1_tr <= 1.08 else "FAIL",
            "train_ratio_TreeR1": r1_tr,
            "train_ratio_AnalyticMixM8": m8_tr,
            "train_ratio_ProdMix4x4": pm_tr,
            "test_ratio_TreeR1": check1["treeprior_r1_test_ratio"],
        },
        "G3_p02_delta_kl_ge_0_30_vs_Veto1e_saturated": {
            "status": "PASS" if max(best_atari_dkl_r1_vs_v1e, best_atari_dkl_r4lr_vs_v1e) >= 0.30 else "FAIL",
            "best_atari_TreeR1_vs_Veto1e": round(best_atari_dkl_r1_vs_v1e, 4),
            "best_atari_TreeR4LR_vs_Veto1e": round(best_atari_dkl_r4lr_vs_v1e, 4),
            "best_all7_TreeR1_vs_Veto1e": round(best_all_dkl_r1_vs_v1e, 4),
            "best_all7_TreeR4LR_vs_Veto1e": round(best_all_dkl_r4lr_vs_v1e, 4),
            "sticky_lift_Frostbite": round(sticky_lift_frost, 4),
            "sticky_lift_Seaquest": round(sticky_lift_seaq, 4),
            "threshold_nats": 0.30,
        },
        "G4_p03_traj_split_max_s_ij_ge_3x_null": {
            "status": "PASS" if best_atari_snr >= 3.0 else "FAIL",
            "best_atari_snr_vs_null_max": round(best_atari_snr, 4),
            "threshold_ratio": 3.0,
        },
        "G5_p06_beats_fixed_balanced_and_rand_tree": {
            "status": "PASS" if (len(beats_fixed_bal_cells) > 0 and len(beats_fixed_rand_cells) > 0) else "FAIL",
            "winning_vs_FixedBalancedTree": beats_fixed_bal_cells,
            "winning_vs_FixedRandTree": beats_fixed_rand_cells,
        },
        "G6_p01_not_dominated_by_AnalyticMixM8_or_ProdMix4x4": {
            "status": "PASS" if (not m8_dominates and not pm44_dominates) else "FAIL",
            "mean_7cell_delta_kl_vs_Veto1e": {
                "TreeR1": round(mean_v1e_r1, 4),
                "TreeR4LR": round(mean_v1e_r4lr, 4),
                "AnalyticMixM8": round(mean_v1e_m8, 4),
                "ProdMix4x4": round(mean_v1e_pm44, 4),
                "4BlockAR": round(mean_v1e_ar4, 4),
            },
            "quadruped_E4_tree_beats_mix": quad_tree_beats_mix,
            "quadruped_E4_delta_kl_vs_Veto1e": {
                "TreeR1": quad_arms["TreePrior_WM_R1"]["delta_kl_vs_Veto1e_nats"],
                "TreeR4LR": quad_arms["TreePrior_WM_R4_LowRank"]["delta_kl_vs_Veto1e_nats"],
                "AnalyticMixM8": quad_arms["Veto1b_AnalyticMix_M8"]["delta_kl_vs_Veto1e_nats"],
                "ProdMix4x4": quad_arms["Veto1g_ProdMix_4x4"]["delta_kl_vs_Veto1e_nats"],
            },
            "m8_dominates_tree": m8_dominates,
            "prodmix4x4_dominates_tree": pm44_dominates,
        },
    }
    all_pass = all(g["status"] == "PASS" for g in gates.values())
    return {
        "overall_phase00_verdict": "PROCEED_STAGE0A" if all_pass else "STOP_FALSIFIED",
        "gates": gates,
    }


def main() -> int:
    t_total0 = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR108-14 Phase-0.0 P0-Patched] Strict FP32 locked on {fp32_info['gpu_name']} (torch {fp32_info.get('torch_version')})", flush=True)

    preflight_assertions = verify_t0_and_parity()
    check1 = run_check1_algebra_and_wallclock(device)

    cells = [
        {"id": "Atari/Frostbite_s0.0", "suite": "Atari", "task": "Frostbite", "sticky": 0.0, "actuator_noise": 0.0},
        {"id": "Atari/Frostbite_s0.25", "suite": "Atari", "task": "Frostbite", "sticky": 0.25, "actuator_noise": 0.0},
        {"id": "Atari/Seaquest_s0.0", "suite": "Atari", "task": "Seaquest", "sticky": 0.0, "actuator_noise": 0.0},
        {"id": "Atari/Seaquest_s0.25", "suite": "Atari", "task": "Seaquest", "sticky": 0.25, "actuator_noise": 0.0},
        {"id": "DMC/walker_walk_clean", "suite": "DMC", "domain": "walker", "task": "walk", "sticky": 0.0, "actuator_noise": 0.0, "per_group_factors": 1},
        {"id": "DMC/walker_walk_s0.25", "suite": "DMC", "domain": "walker", "task": "walk", "sticky": 0.25, "actuator_noise": 0.05, "per_group_factors": 1},
        {"id": "DMC/quadruped_walk_E4_multi", "suite": "DMC", "domain": "quadruped", "task": "walk", "sticky": 0.25, "actuator_noise": 0.15, "per_group_factors": 4},
    ]

    check2a: dict[str, Any] = {}
    for cell in cells:
        check2a[cell["id"]] = run_cell_microscope(cell, device=device, seed=101)

    head2head_cells = [
        cells[1],  # Atari/Frostbite_s0.25
        cells[6],  # DMC/quadruped_walk_E4_multi
    ]
    check2b = run_online_25k_head2head(head2head_cells, check2a=check2a, device=device, seed=101)

    gate_summary = evaluate_phase00_gates(check1, check2a)
    total_wall_s = time.perf_counter() - t_total0
    total_gpuh = total_wall_s / 3600.0

    payload = {
        "idea_id": "AR108-14",
        "title": "TreePrior-WM: Exact-KL Spanning-Tree Transition Priors for Latent World Models",
        "stage": "Phase-0.0_Audit95_P0_Patched",
        "audit95_p0_patches_integrated": ["P0-1", "P0-2", "P0-3", "P0-4", "P0-5", "P0-6"],
        "hardware_and_precision": fp32_info,
        "total_wall_s": round(total_wall_s, 2),
        "total_gpuh": round(total_gpuh, 5),
        "preflight_assertions": preflight_assertions,
        "check1_algebra_and_wallclock": check1,
        "check2a_microscope_7cells": check2a,
        "check2b_online_25k_head2head": check2b,
        "gate_evaluation": gate_summary,
    }

    out_path = SCRIPT_DIR / "results" / "phase00_treeprior_probe.json"
    sha = tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(
        f"\n[AR108-14 Phase-0.0 P0-PATCHED COMPLETE] verdict={gate_summary['overall_phase00_verdict']} "
        f"| wall={total_wall_s:.1f}s ({total_gpuh:.4f} GPUh) | sha256={sha[:12]} | saved={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
