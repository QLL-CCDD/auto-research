"""Zero-Retraining Closed-Form Model Merging Library for NV104-04 (PoleGauge-Merge).

Implements strictly fair FP32 merging operators (H2-inspired frozen-gate approximation
for Selective Diagonal SSM and simplified Gated DeltaNet), including:
  Stage-0a Standard Baselines (all tunable methods capped at <=9 val configs):
    - linear_avg             : 0.5 * theta_L + 0.5 * theta_S (default)
    - tuned_linear           : (1-lam) * theta_L + lam * theta_S (9-grid on val)
    - task_arithmetic        : theta_0 + alpha * (d_L + d_S) (9-grid on val)
    - asymmetric_ta          : theta_0 + alpha_L * d_L + alpha_S * d_S (3x3 on val)
    - ties_merging           : global top-k trim + sign election + disjoint mean (3x3 on val)
    - dare_ta                : random drop p + rescale + Task Arithmetic (3x3 on val, optional all-param)
    - polar_residual_avg     : polar orthogonal + residual average (honestly named; non-W0)
    - orthomerge_w0          : W0-anchored Procrustes/Polar orthogonal-residual merge (ICML 2026)
    - regmean                : ICLR 2023 closed-form Gram-weighted linear merge (64 cal seqs)
  Stage-0a Bidirectional Zero-Retraining Causal Transplants (P0-6):
    - lin_plus_expL_{logA_only, dt_only, full_decay, ffn_head, BC}
    - expL_plus_lin_{logA_only, dt_only, full_decay}
    - lin_plus_expS_{logA_only, full_decay, ffn_head, BC}, expS_plus_lin_full_decay
  Stage-0b Lethal Veto-1 + 2x2 Ablation + Same-Routing Controls (P0-5 & 04:20 steer):
    - veto1_{freeze_decay, max_pole, long_decay_copy, decay_only_interp,
             log_pole_avg, timeconst_arith_avg, channel_energy_routing,
             gauge_max_pole, gauge_timeconst_avg, cal_max_pole, cal_timeconst_avg}
    - regmean_ffn_{linear_mixer, max_pole}
    - 2x2 no-route grid: linear_avg, ablation_gauge_only, ablation_h2_pole_only,
      ablation_gauge_plus_h2_noroute
    - Same-routing controls (decoupling routing from H2 poles):
      ablation_gauge_route_{linear_pole, max_pole} & calibrated equivalents
    - Pre-registered PRIMARY method: polegauge_cal_linffn (auxiliary: polegauge_datafree, polegauge_cal_regffn)
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from models import (
    GatedDeltaNetMixer,
    PoleGaugeSequenceModel,
    SelectiveDiagSSMMixer,
    assert_model_device_dtype,
)


def _logit(p: torch.Tensor) -> torch.Tensor:
    pc = p.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(pc / (1.0 - pc))


def _solve_h2_optimal_pole(
    a1: torch.Tensor,
    a2: torch.Tensor,
    E1: torch.Tensor,
    E2: torch.Tensor,
    E12: torch.Tensor,
    lam: float = 0.5,
    n_grid: int = 128,
    n_refine: int = 12,
    a_min: float = 1e-4,
    a_max: float = 1.0 - 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized global maximization of H2-inspired frozen-gate projection energy:

        Phi(a) = (1 - a^2) * [ w1^2 E1 / (1 - a*a1)^2
                             + w2^2 E2 / (1 - a*a2)^2
                             + 2*w1*w2*E12 / ((1 - a*a1)*(1 - a*a2)) ]

    P0-3 fixes:
      1. Enforces PSD Gram bound |E12| <= sqrt(max(E1 * E2, 0)).
      2. Searches the ENTIRE stable interval [a_min, a_max] (not just [min(a1,a2), max(a1,a2)])
         so negative cross-terms (E12 < 0) find the true global optimum outside [a1, a2].
      3. Handles boundary lam=0/1, zero-energy, and identical-pole edge cases cleanly.
    """
    a1 = a1.clamp(a_min, a_max)
    a2 = a2.clamp(a_min, a_max)
    w1, w2 = 1.0 - float(lam), float(lam)

    E1_c = E1.clamp_min(0.0)
    E2_c = E2.clamp_min(0.0)
    bound = torch.sqrt((E1_c * E2_c).clamp_min(0.0))
    E12_c = torch.maximum(torch.minimum(E12, bound), -bound)

    if w1 <= 1e-9:
        a_star = a2.clone()
        rho1 = torch.sqrt(((1.0 - a_star * a_star) * (1.0 - a1 * a1)).clamp_min(1e-12)) / (1.0 - a_star * a1).clamp_min(1e-6)
        return a_star, rho1.clamp(0.0, 1.0), torch.ones_like(a_star)
    if w2 <= 1e-9:
        a_star = a1.clone()
        rho2 = torch.sqrt(((1.0 - a_star * a_star) * (1.0 - a2 * a2)).clamp_min(1e-12)) / (1.0 - a_star * a2).clamp_min(1e-6)
        return a_star, torch.ones_like(a_star), rho2.clamp(0.0, 1.0)

    c1 = (w1 * w1) * E1_c
    c2 = (w2 * w2) * E2_c
    c12 = (w1 * w2) * E12_c
    zero_energy = (c1 + c2) <= 1e-18

    # Global log(1-a) grid over FULL [a_min, a_max] + refined local grid over [min(a1,a2), max(a1,a2)]
    log_d_global = torch.linspace(
        math.log(1.0 - a_max),
        math.log(1.0 - a_min),
        steps=n_grid,
        device=a1.device,
        dtype=torch.float32,
    ).unsqueeze(0).expand(a1.shape[0], -1)  # (N, G)

    lo = torch.minimum(a1, a2)
    hi = torch.maximum(a1, a2)
    log_d_lo = torch.log((1.0 - hi).clamp_min(1.0 - a_max))
    log_d_hi = torch.log((1.0 - lo).clamp_min(1.0 - a_max))
    t_loc = torch.linspace(0.0, 1.0, steps=max(32, n_grid // 2), device=a1.device, dtype=torch.float32)
    log_d_loc = log_d_lo.unsqueeze(-1) + (log_d_hi - log_d_lo).unsqueeze(-1) * t_loc.unsqueeze(0)

    log_d, _ = torch.sort(torch.cat([log_d_global, log_d_loc], dim=1), dim=1)  # ascending in log(1-a)
    cand = (1.0 - torch.exp(log_d)).clamp(a_min, a_max)
    G_tot = cand.shape[1]

    def _phi(a_val: torch.Tensor) -> torch.Tensor:
        d1 = (1.0 - a_val * a1.unsqueeze(-1)).clamp_min(1e-6)
        d2 = (1.0 - a_val * a2.unsqueeze(-1)).clamp_min(1e-6)
        num = c1.unsqueeze(-1) / (d1 * d1) + c2.unsqueeze(-1) / (d2 * d2) + 2.0 * c12.unsqueeze(-1) / (d1 * d2)
        return (1.0 - a_val * a_val) * num

    vals = _phi(cand)
    best_idx = vals.argmax(dim=-1)
    idx_l = (best_idx - 1).clamp_min(0)
    idx_r = (best_idx + 1).clamp_max(G_tot - 1)
    br_l = log_d.gather(1, idx_l.unsqueeze(-1)).squeeze(-1)
    br_r = log_d.gather(1, idx_r.unsqueeze(-1)).squeeze(-1)
    gr = 0.6180339887498949
    for _ in range(n_refine):
        m1 = br_r - gr * (br_r - br_l)
        m2 = br_l + gr * (br_r - br_l)
        a_m1 = (1.0 - torch.exp(m1)).clamp(a_min, a_max).unsqueeze(-1)
        a_m2 = (1.0 - torch.exp(m2)).clamp(a_min, a_max).unsqueeze(-1)
        f1 = _phi(a_m1).squeeze(-1)
        f2 = _phi(a_m2).squeeze(-1)
        choose_right = f2 > f1
        br_l = torch.where(choose_right, m1, br_l)
        br_r = torch.where(choose_right, br_r, m2)

    mid = 0.5 * (br_l + br_r)
    a_ref = (1.0 - torch.exp(mid)).clamp(a_min, a_max)
    # Compare refined point against best grid point and boundary endpoints
    f_ref = _phi(a_ref.unsqueeze(-1)).squeeze(-1)
    f_grid = vals.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)
    a_grid = cand.gather(1, best_idx.unsqueeze(-1)).squeeze(-1)
    a_star = torch.where(f_ref >= f_grid, a_ref, a_grid)

    # Identical-pole exact identity (when not canceling to zero) and zero-energy fallback
    same_mask = ((hi - lo) < 1e-6) & (~zero_energy)
    a_star = torch.where(same_mask, 0.5 * (a1 + a2), a_star)
    a_star = torch.where(zero_energy, (1.0 - lam) * a1 + lam * a2, a_star)

    rho1 = torch.sqrt(((1.0 - a_star * a_star) * (1.0 - a1 * a1)).clamp_min(1e-12)) / (1.0 - a_star * a1).clamp_min(1e-6)
    rho2 = torch.sqrt(((1.0 - a_star * a_star) * (1.0 - a2 * a2)).clamp_min(1e-12)) / (1.0 - a_star * a2).clamp_min(1e-6)
    return a_star, rho1.clamp(0.0, 1.0), rho2.clamp(0.0, 1.0)


@torch.no_grad()
def h2_finite_horizon_ir_comparison(
    a1: float,
    a2: float,
    b1: torch.Tensor,
    c1: torch.Tensor,
    b2: torch.Tensor,
    c2: torch.Tensor,
    lam: float = 0.5,
    horizon: int = 192,
) -> Dict[str, float]:
    """P0-3 diagnostic: compare finite-horizon impulse response error of:
      (1) Theoretical unconstrained free gain G*(a*) (rank <= 2),
      (2) Optimal rank-1 SVD projection of G*(a*) at a*,
      (3) Implemented responsibility-routed rank-1 (B_*, C_*) = (pi_1 B_1 + pi_2 B_2, pi_1 C_1 + pi_2 C_2),
      (4) Linear average (a_lin, 0.5*(B1+B2), 0.5*(C1+C2)).
    """
    dev = b1.device
    G1 = torch.outer(c1, b1)  # (d, d)
    G2 = torch.outer(c2, b2)
    E1 = (G1 * G1).sum().view(1)
    E2 = (G2 * G2).sum().view(1)
    E12 = (G1 * G2).sum().view(1)
    t_a1 = torch.tensor([a1], device=dev, dtype=torch.float32)
    t_a2 = torch.tensor([a2], device=dev, dtype=torch.float32)
    a_star_t, rho1_t, rho2_t = _solve_h2_optimal_pole(t_a1, t_a2, E1, E2, E12, lam=lam)
    a_s = float(a_star_t.item())
    r1, r2 = float(rho1_t.item()), float(rho2_t.item())

    w1, w2 = 1.0 - lam, lam
    G_free = (1.0 - a_s * a_s) * (w1 * G1 / (1.0 - a_s * a1) + w2 * G2 / (1.0 - a_s * a2))
    U, S, Vh = torch.linalg.svd(G_free, full_matrices=False)
    G_rank1_svd = S[0] * torch.outer(U[:, 0], Vh[0, :])

    # Responsibility-routed rank-1 (implemented in PoleGauge)
    denom = max(w1 * r1 * r1 + w2 * r2 * r2, 1e-8)
    pi1 = (w1 * r1 * r1) / denom
    pi2 = (w2 * r2 * r2) / denom
    G_routed = torch.outer(pi1 * c1 + pi2 * c2, pi1 * b1 + pi2 * b2)

    a_lin = w1 * a1 + w2 * a2
    G_lin = torch.outer(w1 * c1 + w2 * c2, w1 * b1 + w2 * b2)

    t = torch.arange(horizon, device=dev, dtype=torch.float32)
    H_target = w1 * (t_a1 ** t).view(-1, 1, 1) * G1.unsqueeze(0) + w2 * (t_a2 ** t).view(-1, 1, 1) * G2.unsqueeze(0)
    target_norm_sq = float((H_target * H_target).sum().item()) + 1e-12

    def _rel_err(a_val: float, G_val: torch.Tensor) -> float:
        p = torch.tensor(a_val, device=dev, dtype=torch.float32) ** t
        H_hat = p.view(-1, 1, 1) * G_val.unsqueeze(0)
        return float(((H_target - H_hat).pow(2).sum().item()) / target_norm_sq)

    return {
        "a_star": round(a_s, 6),
        "rel_ir_err_free_gain": round(_rel_err(a_s, G_free), 6),
        "rel_ir_err_rank1_svd": round(_rel_err(a_s, G_rank1_svd), 6),
        "rel_ir_err_routed_bc": round(_rel_err(a_s, G_routed), 6),
        "rel_ir_err_linear_avg": round(_rel_err(a_lin, G_lin), 6),
    }


def _orthogonal_procrustes(target_mat: torch.Tensor, source_mat: torch.Tensor) -> torch.Tensor:
    """Solve argmin_{Q in O(d)} || Q @ source_mat - target_mat ||_F^2.

    target_mat, source_mat: (d, M). Returns Q in O(d) of shape (d, d).
    """
    M = target_mat @ source_mat.T
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return U @ Vh


def _polar_orthogonal(W: torch.Tensor) -> torch.Tensor:
    """Nearest orthogonal/semi-orthogonal matrix U V^T for OrthoMerge (ICML 2026)."""
    U, _, Vh = torch.linalg.svd(W, full_matrices=False)
    return U @ Vh


@torch.no_grad()
def merge_linear_avg(
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    lam: float = 0.5,
) -> PoleGaugeSequenceModel:
    out = m_l.clone_model()
    sd_l, sd_s = m_l.state_dict(), m_s.state_dict()
    sd_o = {k: (1.0 - lam) * sd_l[k] + lam * sd_s[k] for k in sd_l}
    out.load_state_dict(sd_o)
    assert_model_device_dtype(out, m_l)
    return out


@torch.no_grad()
def merge_task_arithmetic(
    m_base: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    alpha: float = 0.5,
) -> PoleGaugeSequenceModel:
    return merge_asymmetric_ta(m_base, m_l, m_s, alpha_l=alpha, alpha_s=alpha)


@torch.no_grad()
def merge_asymmetric_ta(
    m_base: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    alpha_l: float = 0.5,
    alpha_s: float = 0.5,
) -> PoleGaugeSequenceModel:
    """Asymmetric Task Arithmetic: theta_0 + alpha_L * delta_L + alpha_S * delta_S."""
    out = m_base.clone_model()
    sd0, sdl, sds = m_base.state_dict(), m_l.state_dict(), m_s.state_dict()
    sd_o = {k: sd0[k] + alpha_l * (sdl[k] - sd0[k]) + alpha_s * (sds[k] - sd0[k]) for k in sd0}
    out.load_state_dict(sd_o)
    assert_model_device_dtype(out, m_base)
    return out


@torch.no_grad()
def merge_ties(
    m_base: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    density: float = 0.5,
    alpha: float = 0.7,
    global_trim: bool = True,
) -> PoleGaugeSequenceModel:
    """TIES-Merging (Yadav et al., NeurIPS 2023): global (default) or per-tensor trim + sign elect + disjoint mean."""
    out = m_base.clone_model()
    sd0, sdl, sds = m_base.state_dict(), m_l.state_dict(), m_s.state_dict()
    dls = {k: sdl[k] - sd0[k] for k in sd0}
    dss = {k: sds[k] - sd0[k] for k in sd0}

    thr_l_global = None
    thr_s_global = None
    if global_trim and density < 0.999:
        flat_l = torch.cat([v.abs().reshape(-1) for v in dls.values()])
        flat_s = torch.cat([v.abs().reshape(-1) for v in dss.values()])
        keep = max(1, int(round(density * flat_l.numel())))
        thr_l_global = torch.topk(flat_l, keep).values[-1]
        thr_s_global = torch.topk(flat_s, keep).values[-1]

    sd_o = {}
    for k in sd0:
        dl, ds = dls[k], dss[k]
        if density >= 0.999:
            t_l, t_s = dl, ds
        elif global_trim:
            t_l = torch.where(dl.abs() >= thr_l_global, dl, torch.zeros_like(dl))
            t_s = torch.where(ds.abs() >= thr_s_global, ds, torch.zeros_like(ds))
        elif dl.numel() <= 4:
            t_l, t_s = dl, ds
        else:
            keep = max(1, int(round(density * dl.numel())))
            thr_l = torch.topk(dl.abs().reshape(-1), keep).values[-1]
            thr_s = torch.topk(ds.abs().reshape(-1), keep).values[-1]
            t_l = torch.where(dl.abs() >= thr_l, dl, torch.zeros_like(dl))
            t_s = torch.where(ds.abs() >= thr_s, ds, torch.zeros_like(ds))

        elec = torch.sign(t_l + t_s)
        mask_l = (torch.sign(t_l) == elec) & (t_l != 0)
        mask_s = (torch.sign(t_s) == elec) & (t_s != 0)
        cnt = mask_l.float() + mask_s.float()
        merged_delta = torch.where(
            cnt > 0,
            (t_l * mask_l.float() + t_s * mask_s.float()) / cnt.clamp_min(1.0),
            torch.zeros_like(dl),
        )
        sd_o[k] = sd0[k] + alpha * merged_delta
    out.load_state_dict(sd_o)
    assert_model_device_dtype(out, m_base)
    return out


@torch.no_grad()
def merge_dare_ta(
    m_base: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    drop_p: float = 0.5,
    alpha: float = 0.7,
    seed: int = 42,
    include_1d: bool = False,
) -> PoleGaugeSequenceModel:
    """DARE + Task Arithmetic (Yu et al., ICML 2024). Set include_1d=True for full-parameter drop control."""
    out = m_base.clone_model()
    sd0, sdl, sds = m_base.state_dict(), m_l.state_dict(), m_s.state_dict()
    gen = torch.Generator(device=next(m_base.parameters()).device)
    gen.manual_seed(seed)
    scale = 1.0 / max(1.0 - drop_p, 1e-4)
    sd_o = {}
    for k in sd0:
        dl = sdl[k] - sd0[k]
        ds = sds[k] - sd0[k]
        if include_1d or dl.ndim >= 2:
            ml = (torch.rand(dl.shape, generator=gen, device=dl.device, dtype=torch.float32) >= drop_p).float() * scale
            ms = (torch.rand(ds.shape, generator=gen, device=ds.device, dtype=torch.float32) >= drop_p).float() * scale
            dl = dl * ml
            ds = ds * ms
        sd_o[k] = sd0[k] + alpha * (dl + ds)
    out.load_state_dict(sd_o)
    assert_model_device_dtype(out, m_base)
    return out


@torch.no_grad()
def merge_polar_residual_avg(
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    lam: float = 0.5,
) -> PoleGaugeSequenceModel:
    """Polar orthogonal + residual average (honestly named non-W0 polar merge; NOT official OrthoMerge)."""
    out = m_l.clone_model()
    sd_l, sd_s = m_l.state_dict(), m_s.state_dict()
    sd_o = {}
    for k in sd_l:
        wl, ws = sd_l[k], sd_s[k]
        if wl.ndim == 2 and min(wl.shape) >= 4 and "embed" not in k:
            ul = _polar_orthogonal(wl)
            us = _polar_orthogonal(ws)
            rl = wl - ul
            rs = ws - us
            u_bar = _polar_orthogonal((1.0 - lam) * ul + lam * us)
            r_bar = (1.0 - lam) * rl + lam * rs
            sd_o[k] = u_bar + r_bar
        else:
            sd_o[k] = (1.0 - lam) * wl + lam * ws
    out.load_state_dict(sd_o)
    assert_model_device_dtype(out, m_l)
    return out


@torch.no_grad()
def merge_orthomerge_w0(
    m_base: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    alpha: float = 0.5,
) -> PoleGaugeSequenceModel:
    """W0-anchored OrthoMerge (Yang et al., ICML 2026, arXiv:2602.05943, Algorithm 1):
    For each 2D weight W_k, compute Procrustes rotation R_k = polar(W_k W_0^T) relative to base W_0,
    merge relative rotations in the skew-symmetric tangent approximation via polar retraction
    R_bar = polar(I + alpha * ((R_L - I) + (R_S - I))), scale-match norms, and add merged residuals.
    """
    out = m_base.clone_model()
    sd0, sdl, sds = m_base.state_dict(), m_l.state_dict(), m_s.state_dict()
    sd_o = {}
    for k in sd0:
        w0, wl, ws = sd0[k], sdl[k], sds[k]
        if w0.ndim == 2 and min(w0.shape) >= 4 and "embed" not in k:
            # Align on smaller side so R_k is square (m x m)
            transposed = w0.shape[0] > w0.shape[1]
            a0, al, as_ = (w0.T, wl.T, ws.T) if transposed else (w0, wl, ws)
            m_dim = a0.shape[0]
            eye = torch.eye(m_dim, device=a0.device, dtype=torch.float32)
            # Optimal Procrustes rotation R_k minimizing ||R_k a0 - a_k||_F
            rl_rot = _polar_orthogonal(al @ a0.T)
            rs_rot = _polar_orthogonal(as_ @ a0.T)
            # Tangent-space (skew) combination + polar retraction to O(m)
            skew_l = 0.5 * (rl_rot - rl_rot.T)
            skew_s = 0.5 * (rs_rot - rs_rot.T)
            r_bar = _polar_orthogonal(eye + alpha * (skew_l + skew_s))
            # Scale-adjusted rotated base + merged non-rotational residuals
            n0 = a0.norm().clamp_min(1e-6)
            nl = al.norm().clamp_min(1e-6)
            ns = as_.norm().clamp_min(1e-6)
            s_bar = 1.0 + alpha * ((nl / n0 - 1.0) + (ns / n0 - 1.0))
            res_l = al - (nl / n0) * (rl_rot @ a0)
            res_s = as_ - (ns / n0) * (rs_rot @ a0)
            merged = s_bar * (r_bar @ a0) + alpha * (res_l + res_s)
            sd_o[k] = merged.T if transposed else merged
        else:
            sd_o[k] = w0 + alpha * ((wl - w0) + (ws - w0))
    out.load_state_dict(sd_o)
    assert_model_device_dtype(out, m_base)
    return out


@torch.no_grad()
def collect_linear_grams(
    model: PoleGaugeSequenceModel,
    tokens_np: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Collect exact input Gram matrices X^T X / N for every nn.Linear layer (for RegMean)."""
    model.eval()
    grams: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            g = x.T @ x
            if name not in grams:
                grams[name] = g
                counts[name] = x.shape[0]
            else:
                grams[name] += g
                counts[name] += x.shape[0]
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    for s in range(0, tokens_np.shape[0], batch_size):
        toks = torch.from_numpy(tokens_np[s : s + batch_size]).to(device)
        model(toks)

    for h in hooks:
        h.remove()

    return {k: grams[k] / float(max(counts[k], 1)) for k in grams}


@torch.no_grad()
def merge_regmean(
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    grams_l: Dict[str, torch.Tensor],
    grams_s: Dict[str, torch.Tensor],
    gamma: float = 0.5,
    lam: float = 0.5,
    ffn_only: bool = False,
) -> PoleGaugeSequenceModel:
    """RegMean (Jin et al., ICLR 2023): closed-form Gram-weighted linear layer merge.
    If ffn_only=True, applies RegMean only to non-mixer linear layers (mlp / head) to isolate FFN gain.
    """
    out = merge_linear_avg(m_l, m_s, lam=lam)
    mods_l = dict(m_l.named_modules())
    mods_s = dict(m_s.named_modules())
    mods_o = dict(out.named_modules())

    for name, mod_o in mods_o.items():
        if ffn_only and ".mixer." in name:
            continue
        if isinstance(mod_o, nn.Linear) and name in grams_l and name in grams_s:
            gl = grams_l[name]
            gs = grams_s[name]
            diag_l = torch.diag(torch.diag(gl))
            diag_s = torch.diag(torch.diag(gs))
            eye = torch.eye(gl.shape[0], device=gl.device, dtype=torch.float32) * 1e-4
            gl_d = (1.0 - lam) * (gamma * gl + (1.0 - gamma) * diag_l + eye)
            gs_d = lam * (gamma * gs + (1.0 - gamma) * diag_s + eye)
            wl = mods_l[name].weight
            ws = mods_s[name].weight
            rhs = wl @ gl_d + ws @ gs_d
            lhs = gl_d + gs_d
            w_merged = torch.linalg.solve(lhs.T, rhs.T).T
            mod_o.weight.copy_(w_merged)
    assert_model_device_dtype(out, m_l)
    return out


def _set_ssm_pole(
    mixer: SelectiveDiagSSMMixer,
    target_a: torch.Tensor,
    dt_mean_override: Optional[torch.Tensor] = None,
) -> None:
    """P0-4 fix: invert geometric retention exp(-dt_ref * exp(log_A)) = target_a.
    - Data-free: uses the ACTUAL merged F.softplus(mixer.dt_proj.bias) (avoiding softplus convexity bug).
    - Calibrated: uses the ACTUAL merged model's empirical E[dt_t] on cal_mix so E[log a_t] == log(target_a)
      EXACTLY and MergeCal(M, M) == M holds to < 1e-6!
    """
    dt_ref = dt_mean_override if dt_mean_override is not None else F.softplus(mixer.dt_proj.bias)
    dt_ref = dt_ref.clamp_min(1e-5)
    rate = (-torch.log(target_a.clamp(1e-4, 1.0 - 1e-6))) / dt_ref
    mixer.log_A.copy_(torch.log(rate.clamp(1e-5, 50.0)))


def _set_gdn_pole(mixer: GatedDeltaNetMixer, target_a: torch.Tensor, shift_from_mean: Optional[torch.Tensor] = None) -> None:
    if shift_from_mean is not None:
        delta_logit = _logit(target_a) - _logit(shift_from_mean)
        mixer.alpha_proj.bias.add_(delta_logit)
    else:
        mixer.alpha_proj.bias.copy_(_logit(target_a))


@torch.no_grad()
def _recalibrate_ssm_logA_to_targets(
    model: PoleGaugeSequenceModel,
    target_a_per_layer: List[torch.Tensor],
    cal_tokens_np: np.ndarray,
    device: torch.device,
) -> None:
    """Forward the ALREADY-merged model on cal_tokens to obtain its EXACT empirical dt_mean per layer,
    then solve log_A layer-by-layer so exp(E[log a_t]) == target_a on the merged model itself!
    """
    # Layer-by-layer sequential recalibration (since layer l's output feeds layer l+1's dt_proj)
    model.eval()
    for li, target_a in enumerate(target_a_per_layer):
        st = collect_mixer_calibration_stats(model, cal_tokens_np, device)
        mix_o = model.blocks[li].mixer
        if isinstance(mix_o, SelectiveDiagSSMMixer):
            _set_ssm_pole(mix_o, target_a, dt_mean_override=st[li]["dt_mean"])


@torch.no_grad()
def merge_veto1_pole_rule(
    m_base: Optional[PoleGaugeSequenceModel],
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    rule: str,
    lam: float = 0.5,
    decay_lam: float = 0.5,
    base_merged: Optional[PoleGaugeSequenceModel] = None,
    stats_l: Optional[List[Dict[str, torch.Tensor]]] = None,
    stats_s: Optional[List[Dict[str, torch.Tensor]]] = None,
    cal_tokens_for_recal: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> PoleGaugeSequenceModel:
    """Single-variable Veto-1 controls over linear_avg or base_merged (only decay/pole params changed)."""
    out = base_merged.clone_model() if base_merged is not None else merge_linear_avg(m_l, m_s, lam=lam)
    target_a_layers: List[torch.Tensor] = []

    for li, blk_o in enumerate(out.blocks):
        mix_l = m_l.blocks[li].mixer
        mix_s = m_s.blocks[li].mixer
        mix_o = blk_o.mixer

        if rule == "freeze_decay":
            assert m_base is not None, "freeze_decay requires shared base model"
            mix_0 = m_base.blocks[li].mixer
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                mix_o.log_A.copy_(mix_0.log_A)
                mix_o.dt_proj.weight.copy_(mix_0.dt_proj.weight)
                mix_o.dt_proj.bias.copy_(mix_0.dt_proj.bias)
            elif isinstance(mix_o, GatedDeltaNetMixer):
                mix_o.alpha_proj.weight.copy_(mix_0.alpha_proj.weight)
                mix_o.alpha_proj.bias.copy_(mix_0.alpha_proj.bias)
            continue

        if rule == "long_decay_copy":
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                mix_o.log_A.copy_(mix_l.log_A)
                mix_o.dt_proj.weight.copy_(mix_l.dt_proj.weight)
                mix_o.dt_proj.bias.copy_(mix_l.dt_proj.bias)
            elif isinstance(mix_o, GatedDeltaNetMixer):
                mix_o.alpha_proj.weight.copy_(mix_l.alpha_proj.weight)
                mix_o.alpha_proj.bias.copy_(mix_l.alpha_proj.bias)
            continue

        if rule == "decay_only_interp":
            # Non-decay weights remain fixed at base_merged; only decay branch interpolated by decay_lam
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                mix_o.log_A.copy_((1.0 - decay_lam) * mix_l.log_A + decay_lam * mix_s.log_A)
                mix_o.dt_proj.weight.copy_((1.0 - decay_lam) * mix_l.dt_proj.weight + decay_lam * mix_s.dt_proj.weight)
                mix_o.dt_proj.bias.copy_((1.0 - decay_lam) * mix_l.dt_proj.bias + decay_lam * mix_s.dt_proj.bias)
            elif isinstance(mix_o, GatedDeltaNetMixer):
                mix_o.alpha_proj.weight.copy_((1.0 - decay_lam) * mix_l.alpha_proj.weight + decay_lam * mix_s.alpha_proj.weight)
                mix_o.alpha_proj.bias.copy_((1.0 - decay_lam) * mix_l.alpha_proj.bias + decay_lam * mix_s.alpha_proj.bias)
            continue

        use_cal = rule in ("cal_max_pole", "cal_timeconst_arith_avg")
        if use_cal:
            assert stats_l is not None and stats_s is not None, f"{rule} requires calibration stats"
            a_l = torch.exp(stats_l[li]["log_a_mean"]).clamp(1e-4, 1.0 - 1e-6)
            a_s = torch.exp(stats_s[li]["log_a_mean"]).clamp(1e-4, 1.0 - 1e-6)
        else:
            a_l = mix_l.static_poles()
            a_s = mix_s.static_poles()

        if rule == "max_pole":
            take_l = a_l >= a_s
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                mix_o.log_A.copy_(torch.where(take_l, mix_l.log_A, mix_s.log_A))
                mix_o.dt_proj.weight.copy_(torch.where(take_l.unsqueeze(1), mix_l.dt_proj.weight, mix_s.dt_proj.weight))
                mix_o.dt_proj.bias.copy_(torch.where(take_l, mix_l.dt_proj.bias, mix_s.dt_proj.bias))
            elif isinstance(mix_o, GatedDeltaNetMixer):
                mix_o.alpha_proj.weight.copy_(torch.where(take_l.unsqueeze(1), mix_l.alpha_proj.weight, mix_s.alpha_proj.weight))
                mix_o.alpha_proj.bias.copy_(torch.where(take_l, mix_l.alpha_proj.bias, mix_s.alpha_proj.bias))
        elif rule == "cal_max_pole":
            a_star = torch.maximum(a_l, a_s)
            target_a_layers.append(a_star)
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                _set_ssm_pole(mix_o, a_star)
            elif isinstance(mix_o, GatedDeltaNetMixer):
                _set_gdn_pole(mix_o, a_star)
        elif rule == "log_pole_avg":
            r_l = (-torch.log(a_l)).clamp_min(1e-6)
            r_s = (-torch.log(a_s)).clamp_min(1e-6)
            r_avg = torch.exp((1.0 - lam) * torch.log(r_l) + lam * torch.log(r_s))
            a_star = torch.exp(-r_avg).clamp(1e-4, 1.0 - 1e-6)
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                _set_ssm_pole(mix_o, a_star)
            elif isinstance(mix_o, GatedDeltaNetMixer):
                _set_gdn_pole(mix_o, a_star)
        elif rule in ("timeconst_arith_avg", "cal_timeconst_arith_avg"):
            # Arithmetic time-constant average: tau = 1 / (-log a), tau_bar = (1-lam)*tau_l + lam*tau_s
            tau_l = 1.0 / (-torch.log(a_l)).clamp_min(1e-5)
            tau_s = 1.0 / (-torch.log(a_s)).clamp_min(1e-5)
            tau_bar = (1.0 - lam) * tau_l + lam * tau_s
            a_star = torch.exp(-1.0 / tau_bar).clamp(1e-4, 1.0 - 1e-6)
            if use_cal:
                target_a_layers.append(a_star)
            if isinstance(mix_o, SelectiveDiagSSMMixer):
                _set_ssm_pole(mix_o, a_star)
            elif isinstance(mix_o, GatedDeltaNetMixer):
                _set_gdn_pole(mix_o, a_star)
        else:
            raise ValueError(f"Unknown veto1 pole rule: {rule}")

    if target_a_layers and cal_tokens_for_recal is not None and device is not None:
        _recalibrate_ssm_logA_to_targets(out, target_a_layers, cal_tokens_for_recal, device)

    assert_model_device_dtype(out, m_l)
    return out


@torch.no_grad()
def merge_veto1_channel_energy_routing(
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    stats_l: List[Dict[str, torch.Tensor]],
    stats_s: List[Dict[str, torch.Tensor]],
    lam: float = 0.5,
) -> PoleGaugeSequenceModel:
    """Lethal Veto-1: route entire SSM channels strictly by active channel energy E_L / (E_L + E_S)
    WITHOUT H2 pole optimization (directly tests if simple energy routing beats PoleGauge).
    """
    out = merge_linear_avg(m_l, m_s, lam=lam)
    for li, blk_o in enumerate(out.blocks):
        mix_l = m_l.blocks[li].mixer
        mix_s = m_s.blocks[li].mixer
        mix_o = blk_o.mixer
        if isinstance(mix_o, SelectiveDiagSSMMixer):
            e_l = (1.0 - lam) * stats_l[li]["channel_energy"].clamp_min(1e-12)
            e_s = lam * stats_s[li]["channel_energy"].clamp_min(1e-12)
            pi_l = e_l / (e_l + e_s)
            pi_s = 1.0 - pi_l
            mix_o.B_proj.weight.copy_(pi_l.unsqueeze(1) * mix_l.B_proj.weight + pi_s.unsqueeze(1) * mix_s.B_proj.weight)
            mix_o.C_proj.weight.copy_(pi_l.unsqueeze(0) * mix_l.C_proj.weight + pi_s.unsqueeze(0) * mix_s.C_proj.weight)
            mix_o.dt_proj.weight.copy_(pi_l.unsqueeze(1) * mix_l.dt_proj.weight + pi_s.unsqueeze(1) * mix_s.dt_proj.weight)
            mix_o.dt_proj.bias.copy_(pi_l * mix_l.dt_proj.bias + pi_s * mix_s.dt_proj.bias)
            mix_o.log_A.copy_(pi_l * mix_l.log_A + pi_s * mix_s.log_A)
    assert_model_device_dtype(out, m_l)
    return out


@torch.no_grad()
def run_bidirectional_causal_transplants(
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    m_lin: PoleGaugeSequenceModel,
) -> Dict[str, PoleGaugeSequenceModel]:
    """P0-6 Zero-Retraining Bidirectional Causal Transplants.
    Directly separates decay-pole loss (log_A alone vs dt_proj alone vs full decay)
    from non-recurrent representation conflicts (FFN/Head and B/C projections).
    """
    transplants: Dict[str, PoleGaugeSequenceModel] = {}

    def _copy_logA(dst: PoleGaugeSequenceModel, src: PoleGaugeSequenceModel) -> None:
        for bd, bs in zip(dst.blocks, src.blocks):
            if isinstance(bd.mixer, SelectiveDiagSSMMixer):
                bd.mixer.log_A.copy_(bs.mixer.log_A)
            elif isinstance(bd.mixer, GatedDeltaNetMixer):
                bd.mixer.alpha_proj.bias.copy_(bs.mixer.alpha_proj.bias)

    def _copy_dt(dst: PoleGaugeSequenceModel, src: PoleGaugeSequenceModel) -> None:
        for bd, bs in zip(dst.blocks, src.blocks):
            if isinstance(bd.mixer, SelectiveDiagSSMMixer):
                bd.mixer.dt_proj.weight.copy_(bs.mixer.dt_proj.weight)
                bd.mixer.dt_proj.bias.copy_(bs.mixer.dt_proj.bias)
            elif isinstance(bd.mixer, GatedDeltaNetMixer):
                bd.mixer.alpha_proj.weight.copy_(bs.mixer.alpha_proj.weight)

    def _copy_BC(dst: PoleGaugeSequenceModel, src: PoleGaugeSequenceModel) -> None:
        for bd, bs in zip(dst.blocks, src.blocks):
            if isinstance(bd.mixer, SelectiveDiagSSMMixer):
                bd.mixer.B_proj.weight.copy_(bs.mixer.B_proj.weight)
                bd.mixer.C_proj.weight.copy_(bs.mixer.C_proj.weight)
                bd.mixer.D_skip.copy_(bs.mixer.D_skip)
            elif isinstance(bd.mixer, GatedDeltaNetMixer):
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(bd.mixer, attr).weight.copy_(getattr(bs.mixer, attr).weight)

    def _copy_ffn_head(dst: PoleGaugeSequenceModel, src: PoleGaugeSequenceModel) -> None:
        for bd, bs in zip(dst.blocks, src.blocks):
            bd.mlp.load_state_dict(copy.deepcopy(bs.mlp.state_dict()))
            bd.norm2.load_state_dict(copy.deepcopy(bs.norm2.state_dict()))
        dst.final_norm.load_state_dict(copy.deepcopy(src.final_norm.state_dict()))
        dst.head.load_state_dict(copy.deepcopy(src.head.state_dict()))

    specs = [
        ("lin_plus_expL_logA_only", m_lin, m_l, (_copy_logA,)),
        ("lin_plus_expL_dt_only", m_lin, m_l, (_copy_dt,)),
        ("lin_plus_expL_full_decay", m_lin, m_l, (_copy_logA, _copy_dt)),
        ("lin_plus_expS_logA_only", m_lin, m_s, (_copy_logA,)),
        ("lin_plus_expS_full_decay", m_lin, m_s, (_copy_logA, _copy_dt)),
        ("expL_plus_lin_logA_only", m_l, m_lin, (_copy_logA,)),
        ("expL_plus_lin_dt_only", m_l, m_lin, (_copy_dt,)),
        ("expL_plus_lin_full_decay", m_l, m_lin, (_copy_logA, _copy_dt)),
        ("expS_plus_lin_full_decay", m_s, m_lin, (_copy_logA, _copy_dt)),
        ("lin_plus_expL_ffn_head", m_lin, m_l, (_copy_ffn_head,)),
        ("lin_plus_expS_ffn_head", m_lin, m_s, (_copy_ffn_head,)),
        ("lin_plus_expL_BC", m_lin, m_l, (_copy_BC,)),
        ("lin_plus_expS_BC", m_lin, m_s, (_copy_BC,)),
    ]
    for name, base_m, donor_m, ops in specs:
        m_t = base_m.clone_model()
        for op in ops:
            op(m_t, donor_m)
        assert_model_device_dtype(m_t, m_l)
        transplants[name] = m_t
    return transplants


@torch.no_grad()
def collect_mixer_calibration_stats(
    model: PoleGaugeSequenceModel,
    tokens_np: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> List[Dict[str, torch.Tensor]]:
    """Collect empirical per-channel/head poles and impulse energy stats on calibration tokens."""
    model.eval()
    n_layers = len(model.blocks)
    accum: List[Dict[str, List[torch.Tensor]]] = [{} for _ in range(n_layers)]
    for s in range(0, tokens_np.shape[0], batch_size):
        toks = torch.from_numpy(tokens_np[s : s + batch_size]).to(device)
        model(toks, record_stats=True)
        for li, blk in enumerate(model.blocks):
            for k, v in blk.mixer.last_stats.items():
                accum[li].setdefault(k, []).append(v.detach().clone())
    out: List[Dict[str, torch.Tensor]] = []
    for li in range(n_layers):
        out.append({k: torch.stack(vs, dim=0).mean(dim=0) for k, vs in accum[li].items()})
    return out


@torch.no_grad()
def align_ssm_gauge_pair(
    mix_l: SelectiveDiagSSMMixer,
    mix_s: SelectiveDiagSSMMixer,
    allow_perm: bool = False,
) -> Tuple[SelectiveDiagSSMMixer, SelectiveDiagSSMMixer, Dict[str, float]]:
    """Exact similarity gauge canonicalization + sign/permutation alignment for SelectiveDiagSSM.

    1. Balanced realization normalization on BOTH experts: s_i = sqrt(||C_i|| / ||B_i||),
       strictly preserving each expert's exact transfer function C_i * a_i^tau * B_i^T.
    2. Optional Hungarian channel assignment (allow_perm=True for independent-init mode connectivity)
       maximizing closed-form H2 transfer-function inner product similarity.
    3. Per-channel sign alignment (flipping both B_i and C_i simultaneously -> exact invariance)
       so <B_L, B_S> + <C_L, C_S> >= 0.
    """
    ml = copy.deepcopy(mix_l)
    ms = copy.deepcopy(mix_s)
    eps = 1e-6

    # Measure raw weight distance before balancing/alignment (P0-7 diagnostic)
    w_dist_before = float(
        ((ml.B_proj.weight - ms.B_proj.weight).pow(2).sum() + (ml.C_proj.weight - ms.C_proj.weight).pow(2).sum()).sqrt().item()
    )

    # Measure raw imbalance before balancing for diagnostics
    b_l_norm = ml.B_proj.weight.norm(dim=1).clamp_min(eps)
    c_l_norm = ml.C_proj.weight.norm(dim=0).clamp_min(eps)
    b_s_norm = ms.B_proj.weight.norm(dim=1).clamp_min(eps)
    c_s_norm = ms.C_proj.weight.norm(dim=0).clamp_min(eps)
    imbal_before = float(
        torch.maximum(b_l_norm / c_l_norm, c_l_norm / b_l_norm).mean().item() * 0.5
        + torch.maximum(b_s_norm / c_s_norm, c_s_norm / b_s_norm).mean().item() * 0.5
    )

    s_l = torch.sqrt(c_l_norm / b_l_norm)
    s_s = torch.sqrt(c_s_norm / b_s_norm)
    ml.apply_gauge(scales=s_l)
    ms.apply_gauge(scales=s_s)

    perm_moved_frac = 0.0
    if allow_perm:
        al = ml.static_poles()
        as_ = ms.static_poles()
        sim_b = ml.B_proj.weight @ ms.B_proj.weight.T
        sim_c = ml.C_proj.weight.T @ ms.C_proj.weight
        denom = (1.0 - torch.outer(al, as_)).clamp_min(1e-4)
        h2_sim = (sim_b * sim_c).abs() / denom
        _, col_ind = linear_sum_assignment((-h2_sim.cpu().numpy()))
        perm = torch.tensor(col_ind, device=ml.B_proj.weight.device, dtype=torch.long)
        perm_moved_frac = float((perm != torch.arange(len(perm), device=perm.device)).float().mean().item())
        ms.apply_gauge(perm=perm)

    dot_b = (ml.B_proj.weight * ms.B_proj.weight).sum(dim=1)
    dot_c = (ml.C_proj.weight * ms.C_proj.weight).sum(dim=0)
    sign_flip = torch.where((dot_b + dot_c) < 0.0, -torch.ones_like(dot_b), torch.ones_like(dot_b))
    ms.apply_gauge(scales=sign_flip)
    flipped_frac = float((sign_flip < 0).float().mean().item())

    w_dist_after = float(
        ((ml.B_proj.weight - ms.B_proj.weight).pow(2).sum() + (ml.C_proj.weight - ms.C_proj.weight).pow(2).sum()).sqrt().item()
    )

    return ml, ms, {
        "scale_imbalance_before": imbal_before,
        "weight_dist_before": w_dist_before,
        "weight_dist_after": w_dist_after,
        "perm_moved_frac": perm_moved_frac,
        "sign_flipped_frac": flipped_frac,
    }


@torch.no_grad()
def align_gdn_gauge_pair(
    mix_l: GatedDeltaNetMixer,
    mix_s: GatedDeltaNetMixer,
    allow_perm: bool = False,
) -> Tuple[GatedDeltaNetMixer, GatedDeltaNetMixer, Dict[str, float]]:
    """Exact per-head O(d_k) x O(d_v) Procrustes & head-permutation gauge alignment for GatedDeltaNet."""
    ml = copy.deepcopy(mix_l)
    ms = copy.deepcopy(mix_s)
    H, D, dm = ml.n_heads, ml.head_dim, ml.d_model

    wq_l = ml.q_proj.weight.view(H, D, dm)
    wk_l = ml.k_proj.weight.view(H, D, dm)
    wv_l = ml.v_proj.weight.view(H, D, dm)
    wo_l = ml.o_proj.weight.view(dm, H, D)

    wq_s = ms.q_proj.weight.view(H, D, dm)
    wk_s = ms.k_proj.weight.view(H, D, dm)
    wv_s = ms.v_proj.weight.view(H, D, dm)
    wo_s = ms.o_proj.weight.view(dm, H, D)

    perm_moved_frac = 0.0
    if allow_perm:
        al = ml.static_poles()
        as_ = ms.static_poles()
        sim = np.zeros((H, H), dtype=np.float64)
        for i in range(H):
            qk_li = torch.cat([wq_l[i], wk_l[i]], dim=1)       # (D, 2*dm)
            vo_li = torch.cat([wv_l[i], wo_l[:, i, :].T], dim=1)
            for j in range(H):
                qk_sj = torch.cat([wq_s[j], wk_s[j]], dim=1)
                vo_sj = torch.cat([wv_s[j], wo_s[:, j, :].T], dim=1)
                # Optimal Procrustes similarity = nuclear norm of cross-covariance!
                s_qk = torch.linalg.svdvals(qk_li @ qk_sj.T).sum().item()
                s_vo = torch.linalg.svdvals(vo_li @ vo_sj.T).sum().item()
                pole_cos = math.sqrt((1.0 - al[i].item() ** 2) * (1.0 - as_[j].item() ** 2)) / max(
                    1.0 - al[i].item() * as_[j].item(), 1e-4
                )
                sim[i, j] = (s_qk + s_vo) * (0.25 + 0.75 * pole_cos)
        _, col_ind = linear_sum_assignment(-sim)
        perm = torch.tensor(col_ind, device=wq_l.device, dtype=torch.long)
        perm_moved_frac = float((perm != torch.arange(H, device=perm.device)).float().mean().item())
        ms.apply_gauge(perm=perm)
        wq_s = ms.q_proj.weight.view(H, D, dm)
        wk_s = ms.k_proj.weight.view(H, D, dm)
        wv_s = ms.v_proj.weight.view(H, D, dm)
        wo_s = ms.o_proj.weight.view(dm, H, D)

    Q_list: List[torch.Tensor] = []
    R_list: List[torch.Tensor] = []
    rot_angles: List[float] = []
    eye_d = torch.eye(D, device=wq_l.device, dtype=torch.float32)
    for h in range(H):
        qk_l = torch.cat([wq_l[h], wk_l[h]], dim=1)
        qk_s = torch.cat([wq_s[h], wk_s[h]], dim=1)
        Qh = _orthogonal_procrustes(qk_l, qk_s)
        vo_l = torch.cat([wv_l[h], wo_l[:, h, :].T], dim=1)
        vo_s = torch.cat([wv_s[h], wo_s[:, h, :].T], dim=1)
        Rh = _orthogonal_procrustes(vo_l, vo_s)
        Q_list.append(Qh)
        R_list.append(Rh)
        rot_angles.append(float((Qh - eye_d).norm().item() / math.sqrt(float(D))))

    ms.apply_gauge(Q_list=Q_list, R_list=R_list)
    return ml, ms, {
        "perm_moved_frac": perm_moved_frac,
        "mean_procrustes_shift": float(np.mean(rot_angles)),
    }


@torch.no_grad()
def merge_polegauge(
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    use_gauge: bool = True,
    use_h2_pole: bool = True,
    use_freq_routing: bool = True,
    pole_mode: Optional[str] = None,
    allow_perm: bool = False,
    stats_l: Optional[List[Dict[str, torch.Tensor]]] = None,
    stats_s: Optional[List[Dict[str, torch.Tensor]]] = None,
    cal_tokens_for_recal: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
    regmean_ffn_grams: Optional[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], float]] = None,
    lam: float = 0.5,
) -> Tuple[PoleGaugeSequenceModel, Dict[str, float]]:
    """Unified PoleGauge-Merge operator with full causal-attribution factor control:
      - pole_mode: 'h2' | 'linear' | 'max_pole' | 'timeconst_avg' (defaults to 'h2' if use_h2_pole else 'linear').
      - Supports same-routing controls (use_freq_routing=True with pole_mode='linear' or 'max_pole')
        to strictly decouple channel routing weights (pi_L, pi_S) from the H2 pole formula (04:20 steer).
      - P0-4 fix: data-free inverts log_A using merged softplus(dt_proj.bias); calibrated version
        recalibrates log_A layer-by-layer on the merged model's own empirical E[dt_t] so
        exp(E[log a_t]) == a_star AND MergeCal(M, M) == M holds exactly (< 1e-5)!
    """
    eff_pole_mode = pole_mode if pole_mode is not None else ("h2" if use_h2_pole else "linear")
    if regmean_ffn_grams is not None:
        gl, gs, gamma = regmean_ffn_grams
        out = merge_regmean(m_l, m_s, gl, gs, gamma=gamma, lam=lam, ffn_only=True)
    else:
        out = merge_linear_avg(m_l, m_s, lam=lam)

    diag_all: Dict[str, List[float]] = {}
    target_a_layers_ssm: List[Optional[torch.Tensor]] = []
    use_cal_stats = (stats_l is not None and stats_s is not None and not allow_perm)

    for li, blk_o in enumerate(out.blocks):
        mix_l_raw = m_l.blocks[li].mixer
        mix_s_raw = m_s.blocks[li].mixer
        mix_o = blk_o.mixer

        if isinstance(mix_o, SelectiveDiagSSMMixer):
            assert isinstance(mix_l_raw, SelectiveDiagSSMMixer) and isinstance(mix_s_raw, SelectiveDiagSSMMixer)
            if use_gauge:
                ml, ms, gdiag = align_ssm_gauge_pair(mix_l_raw, mix_s_raw, allow_perm=allow_perm)
                for dk, dv in gdiag.items():
                    diag_all.setdefault(dk, []).append(dv)
            else:
                ml, ms = copy.deepcopy(mix_l_raw), copy.deepcopy(mix_s_raw)

            # Fast path for pure Gauge-only (no routing, linear pole)
            if eff_pole_mode == "linear" and not use_freq_routing:
                mix_o.B_proj.weight.copy_((1.0 - lam) * ml.B_proj.weight + lam * ms.B_proj.weight)
                mix_o.C_proj.weight.copy_((1.0 - lam) * ml.C_proj.weight + lam * ms.C_proj.weight)
                mix_o.dt_proj.weight.copy_((1.0 - lam) * ml.dt_proj.weight + lam * ms.dt_proj.weight)
                mix_o.dt_proj.bias.copy_((1.0 - lam) * ml.dt_proj.bias + lam * ms.dt_proj.bias)
                mix_o.log_A.copy_((1.0 - lam) * ml.log_A + lam * ms.log_A)
                mix_o.D_skip.copy_((1.0 - lam) * ml.D_skip + lam * ms.D_skip)
                target_a_layers_ssm.append(None)
                continue

            # Effective poles (geometric retention exp(E[log a_t]) in cal mode) & H2 drive energies
            if use_cal_stats:
                al = torch.exp(stats_l[li]["log_a_mean"]).clamp(1e-4, 1.0 - 1e-6)
                as_ = torch.exp(stats_s[li]["log_a_mean"]).clamp(1e-4, 1.0 - 1e-6)
                c_l_n = mix_l_raw.C_proj.weight.norm(dim=0)
                c_s_n = mix_s_raw.C_proj.weight.norm(dim=0)
                E1 = (c_l_n * stats_l[li]["u_rms"]).pow(2)
                E2 = (c_s_n * stats_s[li]["u_rms"]).pow(2)
                cos_b = F.cosine_similarity(ml.B_proj.weight, ms.B_proj.weight, dim=1)
                cos_c = F.cosine_similarity(ml.C_proj.weight, ms.C_proj.weight, dim=0)
                bound = torch.sqrt((E1 * E2).clamp_min(0.0))
                E12 = torch.clamp(bound * cos_b * cos_c, -bound, bound)
            else:
                al = ml.static_poles()
                as_ = ms.static_poles()
                dt_l = F.softplus(ml.dt_proj.bias)
                dt_s = F.softplus(ms.dt_proj.bias)
                bl_sq = ml.B_proj.weight.pow(2).sum(dim=1)
                cl_sq = ml.C_proj.weight.pow(2).sum(dim=0)
                bs_sq = ms.B_proj.weight.pow(2).sum(dim=1)
                cs_sq = ms.C_proj.weight.pow(2).sum(dim=0)
                E1 = bl_sq * cl_sq * dt_l.pow(2)
                E2 = bs_sq * cs_sq * dt_s.pow(2)
                dot_b = (ml.B_proj.weight * ms.B_proj.weight).sum(dim=1)
                dot_c = (ml.C_proj.weight * ms.C_proj.weight).sum(dim=0)
                E12 = dot_b * dot_c * dt_l * dt_s

            a_h2, rho1, rho2 = _solve_h2_optimal_pole(al, as_, E1, E2, E12, lam=lam)
            diag_all.setdefault("mean_pole_diff", []).append(float((al - as_).abs().mean().item()))
            diag_all.setdefault("p90_pole_diff", []).append(float(torch.quantile((al - as_).abs(), 0.9).item()))
            diag_all.setdefault("mean_a_h2", []).append(float(a_h2.mean().item()))

            if use_freq_routing:
                r1 = (1.0 - lam) * rho1.pow(2)
                r2 = lam * rho2.pow(2)
                denom = (r1 + r2).clamp_min(1e-8)
                pi_l = r1 / denom
                pi_s = r2 / denom
            else:
                pi_l = torch.full_like(a_h2, 1.0 - lam)
                pi_s = torch.full_like(a_h2, lam)

            mix_o.B_proj.weight.copy_(pi_l.unsqueeze(1) * ml.B_proj.weight + pi_s.unsqueeze(1) * ms.B_proj.weight)
            mix_o.C_proj.weight.copy_(pi_l.unsqueeze(0) * ml.C_proj.weight + pi_s.unsqueeze(0) * ms.C_proj.weight)
            mix_o.dt_proj.weight.copy_(pi_l.unsqueeze(1) * ml.dt_proj.weight + pi_s.unsqueeze(1) * ms.dt_proj.weight)
            mix_o.dt_proj.bias.copy_(pi_l * ml.dt_proj.bias + pi_s * ms.dt_proj.bias)
            mix_o.D_skip.copy_((1.0 - lam) * ml.D_skip + lam * ms.D_skip)

            if eff_pole_mode == "linear":
                # Same-routing linear-pole control: log_A linearly averaged (no H2 pole rule!)
                mix_o.log_A.copy_((1.0 - lam) * ml.log_A + lam * ms.log_A)
                target_a_layers_ssm.append(None)
            else:
                if eff_pole_mode == "h2":
                    a_target = a_h2
                elif eff_pole_mode == "max_pole":
                    a_target = torch.maximum(al, as_)
                elif eff_pole_mode == "timeconst_avg":
                    tau_l = 1.0 / (-torch.log(al)).clamp_min(1e-5)
                    tau_s = 1.0 / (-torch.log(as_)).clamp_min(1e-5)
                    a_target = torch.exp(-1.0 / ((1.0 - lam) * tau_l + lam * tau_s)).clamp(1e-4, 1.0 - 1e-6)
                else:
                    raise ValueError(f"Unknown pole_mode: {eff_pole_mode}")

                # P0-4 fix: data-free uses ACTUAL merged softplus(mix_o.dt_proj.bias)
                _set_ssm_pole(mix_o, a_target, dt_mean_override=None)
                target_a_layers_ssm.append(a_target)

        elif isinstance(mix_o, GatedDeltaNetMixer):
            assert isinstance(mix_l_raw, GatedDeltaNetMixer) and isinstance(mix_s_raw, GatedDeltaNetMixer)
            if use_gauge:
                ml, ms, gdiag = align_gdn_gauge_pair(mix_l_raw, mix_s_raw, allow_perm=allow_perm)
                for dk, dv in gdiag.items():
                    diag_all.setdefault(dk, []).append(dv)
            else:
                ml, ms = copy.deepcopy(mix_l_raw), copy.deepcopy(mix_s_raw)

            H, D, dm = ml.n_heads, ml.head_dim, ml.d_model
            if eff_pole_mode == "linear" and not use_freq_routing:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "alpha_proj", "beta_proj"):
                    po, pl, ps = getattr(mix_o, attr), getattr(ml, attr), getattr(ms, attr)
                    po.weight.copy_((1.0 - lam) * pl.weight + lam * ps.weight)
                    if po.bias is not None:
                        po.bias.copy_((1.0 - lam) * pl.bias + lam * ps.bias)
                mix_o.out_norm.scale.copy_((1.0 - lam) * ml.out_norm.scale + lam * ms.out_norm.scale)
                continue

            if use_cal_stats:
                al = stats_l[li]["a_mean"].clamp(1e-4, 1.0 - 1e-5)
                as_ = stats_s[li]["a_mean"].clamp(1e-4, 1.0 - 1e-5)
                wo_l_n = mix_l_raw.o_proj.weight.view(dm, H, D).norm(dim=(0, 2))
                wo_s_n = mix_s_raw.o_proj.weight.view(dm, H, D).norm(dim=(0, 2))
                E1 = (wo_l_n * stats_l[li]["v_rms"] * stats_l[li]["q_rms"]).pow(2)
                E2 = (wo_s_n * stats_s[li]["v_rms"] * stats_s[li]["q_rms"]).pow(2)
                wv_l, wv_s = ml.v_proj.weight.view(H, D, dm), ms.v_proj.weight.view(H, D, dm)
                wo_l, wo_s = ml.o_proj.weight.view(dm, H, D), ms.o_proj.weight.view(dm, H, D)
                cos_v = F.cosine_similarity(wv_l.reshape(H, -1), wv_s.reshape(H, -1), dim=1)
                cos_o = F.cosine_similarity(wo_l.permute(1, 0, 2).reshape(H, -1), wo_s.permute(1, 0, 2).reshape(H, -1), dim=1)
                bound = torch.sqrt((E1 * E2).clamp_min(0.0))
                E12 = torch.clamp(bound * cos_v * cos_o, -bound, bound)
            else:
                al = ml.static_poles()
                as_ = ms.static_poles()
                wo_l, wo_s = ml.o_proj.weight.view(dm, H, D), ms.o_proj.weight.view(dm, H, D)
                wv_l, wv_s = ml.v_proj.weight.view(H, D, dm), ms.v_proj.weight.view(H, D, dm)
                E1 = wo_l.pow(2).sum(dim=(0, 2)) * wv_l.pow(2).sum(dim=(1, 2))
                E2 = wo_s.pow(2).sum(dim=(0, 2)) * wv_s.pow(2).sum(dim=(1, 2))
                E12 = (wv_l * wv_s).sum(dim=(1, 2)) * (wo_l * wo_s).sum(dim=(0, 2))

            a_h2, rho1, rho2 = _solve_h2_optimal_pole(al, as_, E1, E2, E12, lam=lam)
            if use_freq_routing:
                r1, r2 = (1.0 - lam) * rho1.pow(2), lam * rho2.pow(2)
                denom = (r1 + r2).clamp_min(1e-8)
                pi_l, pi_s = r1 / denom, r2 / denom
            else:
                pi_l = torch.full_like(a_h2, 1.0 - lam)
                pi_s = torch.full_like(a_h2, lam)

            for attr in ("q_proj", "k_proj", "v_proj"):
                wl = getattr(ml, attr).weight.view(H, D, dm)
                ws = getattr(ms, attr).weight.view(H, D, dm)
                getattr(mix_o, attr).weight.copy_((pi_l.view(H, 1, 1) * wl + pi_s.view(H, 1, 1) * ws).reshape(H * D, dm))
            wol, wos = ml.o_proj.weight.view(dm, H, D), ms.o_proj.weight.view(dm, H, D)
            mix_o.o_proj.weight.copy_((pi_l.view(1, H, 1) * wol + pi_s.view(1, H, 1) * wos).reshape(dm, H * D))
            mix_o.out_norm.scale.copy_(pi_l.view(H, 1) * ml.out_norm.scale + pi_s.view(H, 1) * ms.out_norm.scale)
            mix_o.beta_proj.weight.copy_(pi_l.view(H, 1) * ml.beta_proj.weight + pi_s.view(H, 1) * ms.beta_proj.weight)
            mix_o.beta_proj.bias.copy_(pi_l * ml.beta_proj.bias + pi_s * ms.beta_proj.bias)
            mix_o.alpha_proj.weight.copy_(pi_l.view(H, 1) * ml.alpha_proj.weight + pi_s.view(H, 1) * ms.alpha_proj.weight)
            if eff_pole_mode == "linear":
                mix_o.alpha_proj.bias.copy_((1.0 - lam) * ml.alpha_proj.bias + lam * ms.alpha_proj.bias)
            else:
                a_target = a_h2 if eff_pole_mode == "h2" else torch.maximum(al, as_)
                if use_cal_stats:
                    delta_l = _logit(al) - ml.alpha_proj.bias
                    delta_s = _logit(as_) - ms.alpha_proj.bias
                    mix_o.alpha_proj.bias.copy_(_logit(a_target) - (pi_l * delta_l + pi_s * delta_s))
                else:
                    mix_o.alpha_proj.bias.copy_(_logit(a_target))

    # P0-4 exact layer-by-layer calibrated recalibration on merged model's own empirical dt_mean
    if use_cal_stats and cal_tokens_for_recal is not None and device is not None:
        if any(t is not None for t in target_a_layers_ssm):
            out.eval()
            for li, tgt_a in enumerate(target_a_layers_ssm):
                if tgt_a is None:
                    continue
                st_now = collect_mixer_calibration_stats(out, cal_tokens_for_recal, device)
                mix_o = out.blocks[li].mixer
                if isinstance(mix_o, SelectiveDiagSSMMixer):
                    _set_ssm_pole(mix_o, tgt_a, dt_mean_override=st_now[li]["dt_mean"])

    assert_model_device_dtype(out, m_l)
    summary = {k: float(np.mean(vs)) for k, vs in diag_all.items()}
    return out, summary
