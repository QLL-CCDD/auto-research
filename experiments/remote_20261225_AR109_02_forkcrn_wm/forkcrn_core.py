"""Core ForkCRN-WM utilities: exact unimix Gumbel-Max CRN sampling and 2-fold cross-fitted control variate.

All computations strictly use torch.float32 (G12) with TF32 disabled.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def enforce_strict_fp32() -> None:
    """Enforce G12 strict FP32 numerical policy (no TF32, no bf16/fp16)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass


def patch_r2dreamer_fp32(dreamer_module) -> None:
    """Override NM512/r2dreamer COMPUTE_DTYPE from bfloat16 to float32."""
    enforce_strict_fp32()
    dreamer_module.COMPUTE_DTYPE = torch.float32


def sample_gumbel(shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Sample exact standard Gumbel(0, 1) via -log(Exp(1)) to avoid 1-u float32 precision loss."""
    # E ~ Exp(1), clamped away from exact 0 to prevent log(0) = -inf
    exp1 = torch.empty(shape, device=device, dtype=dtype).exponential_()
    exp1 = exp1.clamp_min(1e-30)
    return -torch.log(exp1)


def unimix_log_probs(logits: torch.Tensor, unimix_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact match to NM512/r2dreamer/distributions.py:unimix_logits."""
    logits_f32 = logits.to(torch.float32)
    probs = F.softmax(logits_f32, dim=-1)
    if unimix_ratio > 0.0:
        probs = probs * (1.0 - unimix_ratio) + (unimix_ratio / probs.shape[-1])
    log_probs = torch.log(probs)
    return log_probs, probs


def sample_onehot_gumbel_crn(
    logits: torch.Tensor,
    unimix_ratio: float,
    gumbel_noise: torch.Tensor,
) -> torch.Tensor:
    """Straight-through categorical draw with exact unimix=0.01 marginal using supplied Gumbel(0,1) noise.

    Args:
        logits: (..., K) raw unnormalized logits.
        unimix_ratio: uniform mixture weight (default 0.01).
        gumbel_noise: (..., K) broadcastable standard Gumbel(0,1) tensor.
    Returns:
        (..., K) one-hot float32 tensor with straight-through gradient wrt probs.
    """
    log_probs, probs = unimix_log_probs(logits, unimix_ratio)
    idx = torch.argmax(log_probs + gumbel_noise, dim=-1)
    value = F.one_hot(idx, logits.shape[-1]).to(probs.dtype)
    return value.detach() + (probs - probs.detach())


@torch.no_grad()
def imagine_forked(
    agent,
    start_stoch: torch.Tensor,
    start_deter: torch.Tensor,
    imag_horizon: int,
    num_branches: int = 2,
    use_crn: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out G sibling trajectories per root from M posterior roots.

    Args:
        agent: NM512/r2dreamer Dreamer instance.
        start_stoch: (M, S, K)
        start_deter: (M, D)
        imag_horizon: T_imag (= config.imag_horizon + 1, typically 16)
        num_branches: G >= 1
        use_crn: If True and G > 1, share Gumbel(0,1) noise across sibling transitions.
    Returns:
        feats: (M, G, T_imag, F)
        actions: (M, G, T_imag, A)
        stochs: (M, G, T_imag, S, K)
    """
    M, S, K = start_stoch.shape
    D = start_deter.shape[-1]
    G = int(num_branches)
    device = start_stoch.device
    unimix = float(agent._frozen_rssm._unimix_ratio)

    # Expand roots to (M*G, ...)
    stoch = start_stoch.unsqueeze(1).expand(M, G, S, K).reshape(M * G, S, K)
    deter = start_deter.unsqueeze(1).expand(M, G, D).reshape(M * G, D)

    feats = []
    actions = []
    stochs = []
    for step in range(imag_horizon):
        feat = agent._frozen_rssm.get_feat(stoch, deter)
        # Strictly independent policy RNG across all M*G branches
        action = agent._frozen_actor(feat).rsample()
        feats.append(feat)
        actions.append(action)
        stochs.append(stoch)

        if step < imag_horizon - 1:
            deter = agent._frozen_rssm._deter_net(stoch, deter, action)
            prior_logit = agent._frozen_rssm._img_net(deter)  # (M*G, S, K)
            if use_crn and G > 1:
                g = sample_gumbel((M, 1, S, K), device=device, dtype=torch.float32)
                g = g.expand(M, G, S, K).reshape(M * G, S, K)
                stoch = sample_onehot_gumbel_crn(prior_logit, unimix, g)
            else:
                stoch = agent._frozen_rssm.get_dist(prior_logit).rsample()

    feats = torch.stack(feats, dim=1).reshape(M, G, imag_horizon, -1)
    actions = torch.stack(actions, dim=1).reshape(M, G, imag_horizon, -1)
    stochs = torch.stack(stochs, dim=1).reshape(M, G, imag_horizon, S, K)
    return feats, actions, stochs


@torch.no_grad()
def compute_analytic_score_norm_sq(policy) -> torch.Tensor:
    """Compute exact state-only analytic score norm E[||grad_logits/mu log pi(a|s)||^2 | s] (P0-2).

    Strictly depends ONLY on s_t (zero dependence on sampled action a_t), zero backprop,
    preserving Theorem 1 exact finite-sample unbiasedness.
      - Continuous bounded_normal (Independent(Normal)): sum_d 1 / sigma_d(s_t)^2
      - Discrete OneHotDist: 1 - sum_k p_k(s_t)^2
    """
    if hasattr(policy, "base_dist") and hasattr(policy.base_dist, "stddev"):
        std = policy.base_dist.stddev.to(torch.float32)
        return (1.0 / (std * std + 1e-8)).sum(dim=-1)
    if hasattr(policy, "logits"):
        probs = F.softmax(policy.logits.to(torch.float32), dim=-1)
        return (1.0 - (probs * probs).sum(dim=-1)).clamp_min(1e-6)
    if hasattr(policy, "onehots"):
        total = None
        for d in policy.onehots:
            p = F.softmax(d.logits.to(torch.float32), dim=-1)
            s = (1.0 - (p * p).sum(dim=-1)).clamp_min(1e-6)
            total = s if total is None else (total + s)
        return total
    raise TypeError(f"Unsupported policy distribution type for analytic score norm: {type(policy)}")


def compute_cross_fitted_beta(
    delta: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2-fold cross-fitted per-horizon optimal control variate beta_t^cf.

    Args:
        delta: (M, G, H) critic-centered advantages Delta_t^(m,j) = R_t^lambda - v_psi(s_t)
        weights: Optional (M, G, H) non-negative state-only weights w_eff(s_t) = weight_t^2 * E[||grad log pi||^2 | s_t]
                 (P0-2). If None, uses unweighted uniform weights = 1.
    Returns:
        beta_per_root: (M, 1, H) cross-fitted beta assigned to each root m
        loo_mean: (M, G, H) leave-one-out sibling mean bar_Delta_t^(m,-j)
        rho_hat: (H,) full-batch estimated sibling correlation energy E[w * Delta * bar_Delta] / E[w * Delta^2]
        beta_folds: (2, H) the two fold estimates [beta_for_fold0, beta_for_fold1]
    """
    M, G, H = delta.shape
    assert G >= 2, f"Need G >= 2 for LOO control variate, got G={G}"
    assert M >= 4, f"Need M >= 4 for 2-fold cross-fitting, got M={M}"

    # Leave-one-out sibling average: (sum_k Delta^(k) - Delta^(j)) / (G - 1)
    sum_delta = delta.sum(dim=1, keepdim=True)  # (M, 1, H)
    loo_mean = (sum_delta - delta) / float(G - 1)  # (M, G, H)

    w = torch.ones_like(delta) if weights is None else weights.to(delta.dtype).clamp_min(0.0)
    # Normalize weights for numerical stability (scale-invariant in ratio)
    w = w / (w.mean(dim=(0, 1), keepdim=True) + eps)

    # Full-batch empirical weighted rho_t = E[w * Delta * bar_Delta] / (E[w * Delta^2] + eps)
    num_all = (w * delta * loo_mean).mean(dim=(0, 1))  # (H,)
    den_delta_all = (w * delta * delta).mean(dim=(0, 1)) + eps  # (H,)
    rho_hat = num_all / den_delta_all  # (H,)

    # 2-fold deterministic partition along dim=0 (aligns with disjoint episodes when flattened (B, T) -> (B*T))
    half = M // 2
    d0, l0, w0 = delta[:half], loo_mean[:half], w[:half]
    d1, l1, w1 = delta[half:], loo_mean[half:], w[half:]

    # Beta for fold 0 is estimated strictly from fold 1, and vice versa
    beta_for_0 = ((w1 * d1 * l1).mean(dim=(0, 1)) / ((w1 * l1 * l1).mean(dim=(0, 1)) + eps)).clamp(clip_min, clip_max)
    beta_for_1 = ((w0 * d0 * l0).mean(dim=(0, 1)) / ((w0 * l0 * l0).mean(dim=(0, 1)) + eps)).clamp(clip_min, clip_max)

    beta_per_root = torch.empty((M, 1, H), device=delta.device, dtype=delta.dtype)
    beta_per_root[:half] = beta_for_0.view(1, 1, H)
    beta_per_root[half:] = beta_for_1.view(1, 1, H)
    beta_folds = torch.stack([beta_for_0, beta_for_1], dim=0)  # (2, H)
    return beta_per_root, loo_mean, rho_hat, beta_folds


def assert_zero_t0_leakage(obs_by_regime: Dict[str, torch.Tensor], atol: float = 1e-6) -> None:
    """Assert t=0 initial observations across compared arms under same seed are bit-identical within atol."""
    keys = list(obs_by_regime.keys())
    if len(keys) < 2:
        return
    ref_k = keys[0]
    ref = obs_by_regime[ref_k].to(torch.float32)
    for k in keys[1:]:
        cur = obs_by_regime[k].to(torch.float32)
        diff = (ref - cur).abs().max().item()
        assert diff <= atol, f"t=0 leakage detected between {ref_k} and {k}: max abs diff={diff:.3e} > {atol}"


def assert_arm_parity(arm_configs: Dict[str, Dict[str, object]]) -> None:
    """Assert exact 5-key parity across all arms (G8)."""
    required_keys = ("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz")
    names = list(arm_configs.keys())
    assert len(names) >= 1
    ref = arm_configs[names[0]]
    for k in required_keys:
        assert k in ref, f"Missing required parity key {k} in {names[0]}"
    for name in names[1:]:
        cur = arm_configs[name]
        for k in required_keys:
            assert k in cur, f"Missing required parity key {k} in {name}"
            assert cur[k] == ref[k], f"Arm parity mismatch on {k}: {names[0]}={ref[k]} vs {name}={cur[k]}"
