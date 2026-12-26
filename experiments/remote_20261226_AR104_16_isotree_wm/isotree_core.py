#!/usr/bin/env python3
"""
Core mathematical operators for AR104-16 IsoTree-WM (with External Review #93 P0-1 & P0-2 patches):
  1. P0-1: Upper-Bounded Epistemic-Drift Precision Fusion (replaces c_pol & C_01 cliff):
       v_acc_vis(u) = sum_{a in S} pi_hat_S(a) * (v_step^epi(u,a) + gamma^2 * v_acc_post(u'))
       w_self*(u)   = v_acc_vis(u) / (v_acc_vis(u) + sigma_V^2(u) + eps_0)
       mu_post_vis  = w_self*(u) * mu_V(u) + (1 - w_self*(u)) * mu_vis(u)
       tau_eff^2    = w_self*^2 * (sigma_V^2 + eps_0) + (1 - w_self*)^2 * tau_vis^2
       tau_post_vis^2 = min(sigma_V^2 + eps_0, max(tau_eff^2, min(sigma_V^2 + eps_0, tau_vis^2)))
       tau_post^2   = (1 - p_vis) * (sigma_V^2 + eps_0) + p_vis * tau_post_vis^2
       Guarantees:
         (a) Exact depth non-penalization: tau_Q^(d) <= tau_Q^(1) algebraically (0% violations);
         (b) Zero search paralysis & zero lethal-trap blindness when v_step^epi == 0 (w_self* == 0);
         (c) Immunity to arbitrary positive hallucinated drift +b_c = kappa * sqrt(v) (w_self* -> 1);
         (d) Exact partial-expansion upper bound with zero double-counting at p_vis = 1.
  2. P0-2: Anchor-Max Robust-Span Gumbel Q-Normalization in [-3.0, 0.0] with identical affine
     transform + clip applied to pessimism-matched V_mix^iso(u) (prevents [-2.0] all-action
     collapse and outlier mu_Q compression).
  3. Legacy `isotree_written_legacy_backup` & `legacy_gumbel_norm` kept strictly for P1-1
     head-to-head ablation verification against the unpatched 19d31b21 design.

Strict torch.float32 throughout (no bf16/fp16/TF32).
"""
from __future__ import annotations

import math
import torch


def isotree_epistemic_drift_backup(
    mu_v: torch.Tensor,
    var_v: torch.Tensor,
    mu_vis: torch.Tensor,
    tau_vis: torch.Tensor,
    v_acc_vis: torch.Tensor,
    p_vis: torch.Tensor | float = 1.0,
    eps_0: float = 1e-4,
    *,
    use_upper_bound_floor: bool = True,
    pure_drift_gate_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    P0-1: Upper-Bounded Epistemic-Drift Precision Fusion at node u.

    Args:
        mu_v: Self-critic mean mu_V(u).
        var_v: Self-critic epistemic variance sigma_V^2(u) (>= 0).
        mu_vis: Normalized visited-children backup mean sum_{a in S} pi_hat_S(a) * mu_Q(u,a).
        tau_vis: Conservative visited-children std sum_{a in S} pi_hat_S(a) * tau_Q(u,a).
        v_acc_vis: Accumulated epistemic transition drift variance sum_{a in S} pi_hat_S(a) * (v_step^epi + gamma^2 v_acc_post).
        p_vis: Visited policy mass in (0, 1] for partial-expansion fusion (no double counting at p_vis=1).
        eps_0: Positive numerical floor applied at leaves and internal nodes.
        use_upper_bound_floor: If True, enforce min(v0, max(tau_eff^2, min(v0, tau_vis^2))) preventing 1/sqrt(d) collapse.
        pure_drift_gate_only: 2-line killer steelman (`Pure Epistemic-Drift Gate`) using w_self* mean shrinkage only.

    Returns:
        (mu_post, var_post, v_acc_post, w_self)
    """
    v0 = torch.clamp(var_v, min=0.0) + eps_0
    v_acc = torch.clamp(v_acc_vis, min=0.0)
    tau_vis_safe = torch.clamp(tau_vis, min=math.sqrt(eps_0))
    v1 = tau_vis_safe * tau_vis_safe

    if not isinstance(p_vis, torch.Tensor):
        p_vis_t = torch.full_like(v0, float(p_vis))
    else:
        p_vis_t = p_vis.to(dtype=v0.dtype, device=v0.device)
    p_vis_t = torch.clamp(p_vis_t, min=0.0, max=1.0)

    # Pure accumulated epistemic-drift gate: w_self* in [0, 1]
    # Zero dependence on (mu_vis - mu_v) -> immune to +b_c hallucination AND exact 0 when v_acc == 0!
    w_self = v_acc / (v_acc + v0)

    mu_post_vis = w_self * mu_v + (1.0 - w_self) * mu_vis
    mu_post = (1.0 - p_vis_t) * mu_v + p_vis_t * mu_post_vis

    # Residual accumulated drift variance propagated upward
    v_acc_post = p_vis_t * ((1.0 - w_self) * (1.0 - w_self)) * v_acc

    if pure_drift_gate_only:
        # Pure Epistemic-Drift Gate does not propagate pessimistic uncertainty bounds (returns leaf/self var v0)
        var_post = v0
        return mu_post, var_post, v_acc_post, w_self

    # Effective variance of the convex combination + conservative floor, strictly upper-bounded by v0
    tau_eff_sq = (w_self * w_self) * v0 + ((1.0 - w_self) * (1.0 - w_self)) * v1
    if use_upper_bound_floor:
        var_post_vis = torch.minimum(v0, torch.maximum(tau_eff_sq, torch.minimum(v0, v1)))
    else:
        var_post_vis = torch.minimum(v0, torch.clamp(tau_eff_sq, min=eps_0))

    # Partial-expansion exact convex combination (at p_vis=1, var_post == var_post_vis, zero double counting)
    var_post = (1.0 - p_vis_t) * v0 + p_vis_t * var_post_vis
    return mu_post, var_post, v_acc_post, w_self


def isotree_gumbel_normalize_p02(
    q_iso_visited: torch.Tensor,
    visited_mask: torch.Tensor,
    v_mix_iso: torch.Tensor,
    s_min: float = 0.1,
    clip_low: float = -3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    P0-2: Translation-invariant anchor-max robust-span Gumbel Q-normalization in [-3.0, 0.0].
    Applies the EXACT SAME affine transform and [-3.0, 0.0] clip to unvisited V_mix^iso(u).

    Args:
        q_iso_visited: (..., A) pessimistic Q_iso values (valid where visited_mask is True).
        visited_mask: (..., A) bool mask of visited actions S.
        v_mix_iso: (...) pessimism-matched V_mix^iso(u) for unvisited actions.
        s_min: Minimum robust scale floor.
        clip_low: Lower clip bound (-3.0 per P0-2).

    Returns:
        (q_completed_norm, s_rob) where q_completed_norm is in [clip_low, 0.0].
    """
    A = q_iso_visited.shape[-1]
    neg_inf = torch.full_like(q_iso_visited, -1e9)
    q_masked = torch.where(visited_mask, q_iso_visited, neg_inf)

    has_any = visited_mask.any(dim=-1, keepdim=True)  # (..., 1)
    q_max_vis = q_masked.max(dim=-1, keepdim=True).values
    q_anchor = torch.where(has_any, q_max_vis, v_mix_iso.unsqueeze(-1))

    # Robust scale: span of top-ceil(|S|/2) visited Q_iso values (at least top-2 when |S| >= 2)
    sorted_q, _ = torch.sort(q_masked, dim=-1, descending=True)
    n_vis = visited_mask.sum(dim=-1, keepdim=True)  # (..., 1)
    k_top = torch.clamp((n_vis + 1) // 2, min=2)
    k_idx = torch.clamp(torch.minimum(k_top, n_vis) - 1, min=0, max=A - 1).long()
    q_kth = torch.gather(sorted_q, dim=-1, index=k_idx)
    raw_span = torch.where(n_vis >= 2, q_max_vis - q_kth, torch.zeros_like(q_max_vis))
    s_rob = torch.clamp(raw_span, min=s_min)

    # Identical affine transform + [-3.0, 0.0] clip for visited Q_iso and unvisited V_mix^iso
    q_vis_norm = torch.clamp((q_iso_visited - q_anchor) / s_rob, min=clip_low, max=0.0)
    v_mix_norm = torch.clamp((v_mix_iso.unsqueeze(-1) - q_anchor) / s_rob, min=clip_low, max=0.0)
    q_completed_norm = torch.where(visited_mask, q_vis_norm, v_mix_norm)
    return q_completed_norm, s_rob.squeeze(-1)


def compute_pessimism_matched_vmix(
    prior_probs: torch.Tensor,
    visit_counts: torch.Tensor,
    q_pess: torch.Tensor,
    mu_v_root: torch.Tensor,
    sigma_v_root: torch.Tensor,
    beta_eval: float,
    matched: bool = True,
) -> torch.Tensor:
    """
    Gumbel MuZero v_mix completion value at root/internal node.
    When `matched=True`, uses V_pess = mu_v - beta_eval * sigma_v so visited and unvisited
    actions share the exact same pessimism baseline.
    """
    visited = visit_counts > 0
    sum_n = visit_counts.sum(dim=-1).float()
    v_root = (mu_v_root - beta_eval * sigma_v_root) if matched else mu_v_root

    pi_visited = torch.where(visited, prior_probs, torch.zeros_like(prior_probs))
    pi_vis_sum = pi_visited.sum(dim=-1)
    weighted_q = (pi_visited * q_pess).sum(dim=-1)
    has_vis = pi_vis_sum > 1e-8

    v_mix = torch.where(
        has_vis,
        (v_root + (sum_n / torch.clamp(pi_vis_sum, min=1e-8)) * weighted_q) / (1.0 + sum_n),
        v_root,
    )
    return v_mix


# ---------------------------------------------------------------------------
# Legacy unpatched (19d31b21) operators kept ONLY for P1-1 Regime 4 ablation
# ---------------------------------------------------------------------------
def isotree_written_legacy_backup(
    mu_v: torch.Tensor,
    var_v: torch.Tensor,
    mu_vis: torch.Tensor,
    tau_vis: torch.Tensor,
    tau_post_bar: torch.Tensor,
    gamma: float,
    rho_v: float = 0.5,
    c_pol: float = 0.5,
    eps_0: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpatched 19d31b21 backup with one-sided c_pol + C_01 cliff (for P1-1 diagnostic contrast only)."""
    v0 = torch.clamp(var_v, min=0.0) + eps_0
    sigma_v = torch.sqrt(v0)
    v1 = torch.clamp(tau_vis, min=math.sqrt(eps_0)) ** 2
    # Legacy one-sided c_pol on raw (mu_vis - mu_v)+ -> vulnerable to +b_c hallucination AND blind to -10 traps!
    delta_pos = torch.clamp(mu_vis - mu_v, min=0.0)
    v0_eff = v0 + c_pol * (delta_pos * delta_pos)
    c01 = rho_v * sigma_v * (gamma * torch.clamp(tau_post_bar, min=0.0))
    denom = torch.clamp(v0_eff + v1 - 2.0 * c01, min=1e-8)
    w_self = torch.clamp((v1 - c01) / denom, min=0.0, max=1.0)
    mu_post = w_self * mu_v + (1.0 - w_self) * mu_vis
    # Legacy variance without hard v0 cap using v0_eff -> violates tau_post^2 <= sigma_V^2!
    var_post = (w_self * w_self) * v0_eff + ((1.0 - w_self) * (1.0 - w_self)) * v1 + 2.0 * w_self * (1.0 - w_self) * c01
    return mu_post, var_post, w_self


def legacy_gumbel_norm_19d31b21(
    mu_q: torch.Tensor,
    tau_q: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Unpatched 19d31b21 normalization clip_{[-2,1]}((mu_Q - min mu_Q - beta*tau_Q)/range(mu_Q))."""
    mu_min = mu_q.min(dim=-1, keepdim=True).values
    mu_max = mu_q.max(dim=-1, keepdim=True).values
    s = torch.clamp(mu_max - mu_min, min=1e-3)
    return torch.clamp((mu_q - mu_min - beta * tau_q) / s, min=-2.0, max=1.0)
