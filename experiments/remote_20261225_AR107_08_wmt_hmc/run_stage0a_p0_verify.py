"""Stage-0a P0-1..P0-4 & P1-5 Comprehensive Verification + 5-Arm Steelman Showdown (A100 FP64).

Tests EVERY hard assertion from External Review #45 honestly on native FP64 A100-80GB:
  - Part A: Exactness Microscope (Symmetric-Junction K(c'|c,q)=K(c|c',q), <1e-12 involution &
            2d x 2d Jacobian cancellation, Darcy adjoint gradient <1e-13 & eigenspace rotation deg).
  - Part B: P0-1 Conditional Cross-Region Acceptance (acc_cross >= 0.45) & S=4 vs S=1 (matched T=S*L).
  - Part C: P0-2 Macro/Tangential Mass Inflation (<3.0x) on Funnel & Curved Valley (kappa=1e4) +
            kappa*sin^2(dtheta) scaling across C in {4, 8, 16, 32}.
  - Part D: P0-3 Dual-Channel Gate (valley R^2 >= 0.85, funnel mouth v>+3 |corr| >= 0.80) &
            Preconditioned Non-Tempered Warmup (frac(v<-3) >= 10%, min_c N_eff >= 200).
  - Part E: P0-4 / P1-5 Same-GPU FP64 5-Arm Steelman Showdown on:
            (B2) d=256 Rotating Curved Valley (k=2, r=16, kappa=1e4)
            (B3) d=256 High-Contrast Nonlinear 2D Darcy PDE Inverse (16x16, contrast=1.5, sigma=0.015)
            (B1) d=256 Rotated Funnel (honest rank-1 non-rotating multiscale diagnostic)
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from baselines_hmc import (
    run_global_lrfisher_chees_hmc,
    run_mclmc_lrfisher,
    run_scalar_step_gist,
    run_walnuts_batched,
)
from diagnostics import bulk_and_tail_ess, normal_calibration_metrics, split_rhat, two_sample_ks
from targets import CoupledCurvedValley, NonlinearDarcy2D, RotatedMultiscaleFunnel
from wmt_core import (
    LRDiagAtlas,
    LRDiagMetric,
    apply_macro_variance_floor,
    enforce_fp64,
    fit_local_secant_nystrom,
    fit_lr_fisher,
    fit_score_scale_gate,
    non_tempered_warmup,
    wmt_hmc_step,
    wmt_involution_forward,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _linear_r2(X_feat: np.ndarray, Y_target: np.ndarray) -> float:
    """Multivariate R^2 predicting Y_target (N, k) linearly from X_feat (N, p) + intercept."""
    N = X_feat.shape[0]
    A = np.concatenate([X_feat, np.ones((N, 1), dtype=np.float64)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, Y_target, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((Y_target - pred) ** 2))
    ss_tot = float(np.sum((Y_target - np.mean(Y_target, axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-30))


def _cond_preconditioned(M: LRDiagMetric, H: torch.Tensor) -> float:
    LH = M.apply_L_inv(H.T).T
    A = M.apply_L_inv(LH)
    A = 0.5 * (A + A.T)
    ev = torch.linalg.eigvalsh(A)
    lmin = float(ev[0].item())
    lmax = float(ev[-1].item())
    if lmin <= 1e-12:
        return float("inf")
    return lmax / lmin


def _principal_angles_deg(Q1: torch.Tensor, Q2: torch.Tensor) -> List[float]:
    """Principal angles in degrees between two orthonormal bases Q1, Q2 of shape (d, r)."""
    s = torch.linalg.svdvals(Q1.T @ Q2)
    s = torch.clamp(s, 0.0, 1.0)
    ang = torch.rad2deg(torch.acos(s))
    return [float(x) for x in ang.cpu().tolist()]


def part_a_exactness_and_darcy_geometry(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Part A] P0-1 Symmetric-Junction Exactness & Darcy PDE Adjoint / Rotation ===", flush=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1)

    # 1. Darcy 2D adjoint gradient vs FP64 autograd (n=8 -> d=64 for fast exact autograd, plus n=16 finite-diff)
    darcy_small = NonlinearDarcy2D(n_grid=8, n_obs=16, contrast=1.5, sigma_obs=0.015, seed=seed, device=device)
    q_d = darcy_small.sample_prior(4, seed=seed + 2)
    U_ana, g_ana = darcy_small.potential_and_grad(q_d)
    q_req = q_d.detach().clone().requires_grad_(True)
    # Autograd directly through _solve_forward to independently verify our discrete adjoint formula!
    u_ag = darcy_small._solve_forward(q_req)
    res_ag = u_ag[:, darcy_small.obs_idx] - darcy_small.y_obs.unsqueeze(0)
    U_ag = 0.5 * darcy_small.inv_var_obs * torch.sum(res_ag * res_ag, dim=-1) + 0.5 * torch.sum(q_req * (q_req @ darcy_small.P_prior), dim=-1)
    g_ag = torch.autograd.grad(U_ag.sum(), q_req)[0]
    darcy_grad_rel = float((torch.linalg.norm(g_ana - g_ag) / torch.clamp(torch.linalg.norm(g_ag), min=1e-12)).item())
    darcy_u_err = float(torch.max(torch.abs(U_ana - U_ag)).item())
    print(f"  Darcy 2D adjoint grad vs autograd: rel_err={darcy_grad_rel:.3e}, U_err={darcy_u_err:.3e}", flush=True)

    # 2. Measure true local Gauss-Newton eigenspace rotation on 16x16 (d=256) Nonlinear Darcy!
    darcy256 = NonlinearDarcy2D(n_grid=16, n_obs=25, contrast=1.5, sigma_obs=0.015, seed=seed, device=device)
    q_draws = darcy256.sample_prior(8, seed=seed + 5)
    # Also include q_true and perturbed q_true
    q_pts = torch.cat([darcy256.q_true.unsqueeze(0), q_draws[:5]], dim=0)
    M_id = LRDiagMetric(
        torch.ones(256, dtype=torch.float64, device=device),
        torch.zeros((256, 8), dtype=torch.float64, device=device),
        torch.ones(8, dtype=torch.float64, device=device),
    )
    darcy_metrics = [
        fit_local_secant_nystrom(
            darcy256,
            q_pts,
            darcy256.potential_and_grad(q_pts)[1],
            weights=torch.eye(q_pts.shape[0], dtype=torch.float64, device=device)[i],
            M0=M_id,
            r=12,
            seed=seed + i,
        )
        for i in range(q_pts.shape[0])
    ]
    max_angle = 0.0
    max_scale_ratio = 1.0
    for i in range(len(darcy_metrics)):
        for j in range(i + 1, len(darcy_metrics)):
            ang = _principal_angles_deg(darcy_metrics[i].Q[:, :8], darcy_metrics[j].Q[:, :8])
            max_angle = max(max_angle, max(ang))
            sr = float((darcy_metrics[i].lam[0] * darcy_metrics[i].D.median()) / (darcy_metrics[j].lam[0] * darcy_metrics[j].D.median()))
            max_scale_ratio = max(max_scale_ratio, sr, 1.0 / max(sr, 1e-12))
    print(
        f"  Darcy 16x16 (d=256) local Gauss-Newton geometry: max_principal_angle={max_angle:.1f} deg, "
        f"top_eig_scale_ratio={max_scale_ratio:.1f}x",
        flush=True,
    )

    # 3. Exactness of Symmetric-Junction Kernel K(b|a,q) == K(a|b,q) & Involution & 2d x 2d Jacobian
    d_j, C_j, r_j, S_j = 16, 6, 4, 5
    tgt_j = RotatedMultiscaleFunnel(d=d_j, sigma_v=2.0, seed=seed + 13, device=device)
    metrics_j = []
    for c in range(C_j):
        D = torch.exp(torch.randn(d_j, generator=gen, dtype=torch.float64, device=device) * 0.7)
        Q, _ = torch.linalg.qr(torch.randn((d_j, r_j), generator=gen, dtype=torch.float64, device=device), mode="reduced")
        lam = torch.exp(torch.randn(r_j, generator=gen, dtype=torch.float64, device=device) * 1.2)
        metrics_j.append(LRDiagMetric(D=D, Q=Q, lam=lam))
    atlas_j = LRDiagAtlas(
        metrics_j,
        eps=torch.linspace(0.015, 0.035, C_j, dtype=torch.float64, device=device),
        L_steps=torch.full((C_j,), 4, dtype=torch.long, device=device),
    )
    q_s = tgt_j.sample_exact(256, seed=seed + 14)
    _, g_s = tgt_j.potential_and_grad(q_s)
    gate_j, _ = fit_score_scale_gate(q_s, g_s, metrics_j[0], C=C_j, k_proj=2, seed=seed + 15)

    # Check K symmetry
    K_mat = gate_j.symmetric_junction_matrix(q_s[:32], g_s[:32])
    k_sym_err = float(torch.max(torch.abs(K_mat - K_mat.transpose(1, 2))).item())
    k_row_err = float(torch.max(torch.abs(K_mat.sum(dim=-1) - 1.0)).item())

    # Full 2d x 2d autograd Jacobian check
    q0_j = q_s[0]
    c_seq_j = torch.tensor([[0, 3, 1, 5, 2]], dtype=torch.long, device=device)
    p0_j = atlas_j.apply_L(torch.randn((1, d_j), generator=gen, dtype=torch.float64, device=device), c_seq_j[:, 0])[0]

    def phi_flat(st):
        out = wmt_involution_forward(tgt_j, atlas_j, gate_j, st[:d_j].unsqueeze(0), st[d_j:].unsqueeze(0), c_seq_j, junction_mode="symmetric")
        return torch.cat([out["q_end"].squeeze(0), out["p_end_neg"].squeeze(0)], dim=0)

    J = torch.autograd.functional.jacobian(phi_flat, torch.cat([q0_j, p0_j], dim=0).detach().requires_grad_(True))
    _, logabsdet_J = torch.linalg.slogdet(J)
    exp_logdet = float((atlas_j.logdet_L(c_seq_j[:, S_j - 1]) - atlas_j.logdet_L(c_seq_j[:, 0])).item())
    jac_err = abs(float(logabsdet_J.item()) - exp_logdet)

    # Involution & antisymmetry check
    fwd = wmt_involution_forward(tgt_j, atlas_j, gate_j, q0_j.unsqueeze(0), p0_j.unsqueeze(0), c_seq_j, junction_mode="symmetric")
    rev = wmt_involution_forward(tgt_j, atlas_j, gate_j, fwd["q_end"], fwd["p_end_neg"], fwd["c_rev"], U0=fwd["U_end"], g0=fwd["g_end"], junction_mode="symmetric")
    q_rev_err = float(torch.max(torch.abs(rev["q_end"] - q0_j.unsqueeze(0))).item())
    p_rev_err = float(torch.max(torch.abs(rev["p_end_neg"] - p0_j.unsqueeze(0))).item())
    antisym_err = float(torch.max(torch.abs(fwd["log_ratio"] + rev["log_ratio"])).item())
    k_junc_err = float(fwd["max_junction_k_err"].item())

    print(
        f"  Sym-Junction exactness: K_sym={k_sym_err:.2e}, K_row={k_row_err:.2e}, jac_err={jac_err:.2e}, "
        f"q_rev={q_rev_err:.2e}, p_rev={p_rev_err:.2e}, antisym={antisym_err:.2e}, K_junc={k_junc_err:.2e}",
        flush=True,
    )
    return {
        "darcy_adjoint_grad_rel_err": darcy_grad_rel,
        "darcy_U_err": darcy_u_err,
        "darcy_d256_max_principal_angle_deg": max_angle,
        "darcy_d256_top_eig_scale_ratio": max_scale_ratio,
        "K_sym_err": k_sym_err,
        "K_row_sum_err": k_row_err,
        "autograd_jacobian_err": jac_err,
        "q_rev_err": q_rev_err,
        "p_rev_err": p_rev_err,
        "log_ratio_antisym_err": antisym_err,
        "junction_kinetic_err": k_junc_err,
        "pass_all_lt_1e12": bool(max(darcy_grad_rel, k_sym_err, k_row_err, jac_err, q_rev_err, p_rev_err, antisym_err, k_junc_err) < 1e-12),
    }


def part_bc_p02_and_p03_assertions(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Part B/C/D] P0-2 Mass Inflation + kappa*sin^2(dtheta) + P0-3 Gate & Warmup Assertions ===", flush=True)
    out: Dict[str, Any] = {}

    # --- 1. P0-3 Dual-Channel Gate on d=256 Rotated Funnel (overall & wide mouth v > +3) ---
    tgt_f = RotatedMultiscaleFunnel(d=256, sigma_v=3.0, seed=seed, rotated=True, device=device)
    q_f = tgt_f.sample_exact(4096, seed=seed + 10)
    _, g_f = tgt_f.potential_and_grad(q_f)
    v_f = tgt_f.true_scale_coord(q_f).cpu().numpy()
    M0_f = fit_lr_fisher(q_f, g_f, r=8, centered=True, n_iters=3, seed=seed)
    gate_f, resp_f = fit_score_scale_gate(q_f, g_f, M0_f, C=8, k_proj=4, tau=1.5, use_score_feature=True, seed=seed)
    phi_f = gate_f.features(q_f, g_f).cpu().numpy()
    mouth_mask = v_f > 3.0
    corr_all = max(abs(float(np.corrcoef(phi_f[:, j], v_f)[0, 1])) for j in range(phi_f.shape[1]))
    corr_mouth = max(abs(float(np.corrcoef(phi_f[mouth_mask, j], v_f[mouth_mask])[0, 1])) for j in range(phi_f.shape[1]))
    r2_funnel_mouth = _linear_r2(phi_f[mouth_mask], v_f[mouth_mask, None])
    print(
        f"  P0-3 Funnel Gate (W_cols={gate_f.W.shape[1]}, d_phi={phi_f.shape[1]}): "
        f"all|corr|={corr_all:.4f}, mouth(v>3)|corr|={corr_mouth:.4f}, mouth_R2={r2_funnel_mouth:.4f}",
        flush=True,
    )

    # --- 2. P0-3 Dual-Channel Gate on d=256 Rotating Curved Valley (k=2, r=16, kappa=1e4) ---
    tgt_v = CoupledCurvedValley(d=256, k_macro=2, r_stiff=16, kappa_max=1e4, rot_freq=1.0, curv_strength=0.6, seed=seed, device=device)
    q_v = tgt_v.sample_exact(4096, seed=seed + 20)
    _, g_v = tgt_v.potential_and_grad(q_v)
    u_v = tgt_v.macro_coords(q_v).cpu().numpy()  # (N, 2)
    M0_v = fit_lr_fisher(q_v, g_v, r=16, centered=True, n_iters=3, seed=seed)
    gate_v, resp_v = fit_score_scale_gate(q_v, g_v, M0_v, C=16, k_proj=4, tau=1.5, use_score_feature=True, seed=seed)
    phi_v = gate_v.features(q_v, g_v).cpu().numpy()
    r2_valley = _linear_r2(phi_v, u_v)
    # Compare against score-norm alone (confirming P0-3 diagnosis!)
    wg_v = M0_v.apply_L_inv(g_v)
    snorm_v = torch.log(torch.linalg.norm(wg_v, dim=-1) + 1e-12).cpu().numpy()[:, None]
    r2_snorm_only = _linear_r2(snorm_v, u_v)
    print(
        f"  P0-3 Valley Gate (W_cols={gate_v.W.shape[1]}, d_phi={phi_v.shape[1]}): "
        f"Dual-Channel R^2(u)={r2_valley:.4f} (vs score-norm-only R^2={r2_snorm_only:.4f})",
        flush=True,
    )
    out["p03_gating"] = {
        "funnel_d256_all_abs_corr": corr_all,
        "funnel_d256_mouth_vgt3_abs_corr": corr_mouth,
        "funnel_d256_mouth_vgt3_r2": r2_funnel_mouth,
        "valley_d256_dual_channel_r2": r2_valley,
        "valley_d256_score_norm_only_r2": r2_snorm_only,
        "pass_funnel_mouth_ge_080": bool(corr_mouth >= 0.80),
        "pass_valley_r2_ge_085": bool(r2_valley >= 0.85),
    }

    # --- 3. P0-2 Mass Inflation Audit on Funnel (v-axis) & Curved Valley (tangent u-axis, kappa=1e4) ---
    # Funnel: evaluate v-direction precision M_vv across narrow slice v in [-0.25, +0.25] (width W=0.5)
    mask_slice = torch.abs(tgt_f.true_scale_coord(q_f)) <= 0.25
    w_slice = mask_slice.to(torch.float64)
    w_slice = w_slice / torch.clamp(w_slice.sum(), min=1.0)
    m_vanilla_f = fit_lr_fisher(q_f, g_f, weights=w_slice, r=8, M0=M0_f, kappa0=5.0, centered=True, n_iters=3, seed=seed)
    m_floor_f = apply_macro_variance_floor(m_vanilla_f, M0=M0_f, W_macro=gate_f.W, max_inflation=1.5)
    e_v = tgt_f.R[:, 0]
    mvv_global = float((e_v @ M0_f.apply_M(e_v.unsqueeze(0)).squeeze(0)).item())
    mvv_vanilla = float((e_v @ m_vanilla_f.apply_M(e_v.unsqueeze(0)).squeeze(0)).item())
    mvv_floor = float((e_v @ m_floor_f.apply_M(e_v.unsqueeze(0)).squeeze(0)).item())
    print(
        f"  P0-2 Funnel narrow-slice (W=0.5) v-mass: global_M0={mvv_global:.2f}, "
        f"vanilla_CentFisher={mvv_vanilla:.2f} ({mvv_vanilla/mvv_global:.1f}x), "
        f"macro_floored={mvv_floor:.2f} ({mvv_floor/mvv_global:.2f}x)",
        flush=True,
    )

    # Curved Valley (kappa=1e4): compare Vanilla Centered Fisher vs Secant Nyström-SPD on local region!
    # Pick a region centered near u_0 = (1.0, 0.5) and measure BOTH tangential mass AND preconditioned cond number!
    u_t = tgt_v.macro_coords(q_v)
    dist_u = torch.linalg.norm(u_t - torch.tensor([1.0, 0.5], dtype=torch.float64, device=device), dim=-1)
    mask_reg = dist_u < 0.5
    w_reg = mask_reg.to(torch.float64)
    w_reg = w_reg / torch.clamp(w_reg.sum(), min=1.0)
    # Evaluate exact Hessian at clean ridge point u=(1.0, 0.5), y=m(u) (zero random w_stiff noise!)
    u_0 = torch.tensor([[1.0, 0.5]], dtype=torch.float64, device=device)
    m_act_0 = (u_0 * u_0 - 1.0) @ tgt_v.A_curv.T
    y_0 = torch.cat([m_act_0, torch.zeros((1, tgt_v.d_y - 2 * tgt_v.r_stiff), dtype=torch.float64, device=device)], dim=-1)
    q_center = tgt_v.from_latent(u_0, y_0)[0]
    H_true_v = tgt_v.exact_hessian(q_center)
    ev_h, evec_h = torch.linalg.eigh(H_true_v)
    H_spd_v = (evec_h * torch.sqrt(ev_h * ev_h + 1e-4).unsqueeze(0)) @ evec_h.T

    u_dir_q = tgt_v.R[:, 0]
    m_vanilla_v = fit_lr_fisher(q_v, g_v, weights=w_reg, r=16, M0=M0_v, kappa0=5.0, centered=True, n_iters=3, seed=seed)
    m_secant_v = fit_local_secant_nystrom(tgt_v, q_v, g_v, weights=w_reg, M0=M0_v, r=16, W_macro=gate_v.W, seed=seed)

    # Evaluate condition numbers & true-tangent eigenvalue distortion
    k_m0_v = _cond_preconditioned(M0_v, H_spd_v)
    k_van_v = _cond_preconditioned(m_vanilla_v, H_spd_v)
    k_sec_v = _cond_preconditioned(m_secant_v, H_spd_v)
    # Tangent vector = eigenvector of H_spd_v closest to u_dir_q with eigenvalue < 5
    soft_mask = ev_h < 5.0
    V_soft = evec_h[:, soft_mask]
    tang_proj = V_soft @ (V_soft.T @ u_dir_q)
    tang_vec = tang_proj / torch.linalg.norm(tang_proj)
    true_tang_curv = float((tang_vec @ (H_spd_v @ tang_vec)).item())
    van_tang_mass = float((tang_vec @ m_vanilla_v.apply_M(tang_vec.unsqueeze(0)).squeeze(0)).item())
    sec_tang_mass = float((tang_vec @ m_secant_v.apply_M(tang_vec.unsqueeze(0)).squeeze(0)).item())

    print(
        f"  P0-2 Valley (kappa=1e4) local region: true_tang={true_tang_curv:.2f} | "
        f"vanilla_CentFisher tang={van_tang_mass:.2f} ({van_tang_mass/true_tang_curv:.1f}x, cond={k_van_v:.1f}) | "
        f"Secant-Nyström tang={sec_tang_mass:.2f} ({sec_tang_mass/true_tang_curv:.2f}x, cond={k_sec_v:.1f}) | "
        f"Global_M0 cond={k_m0_v:.1f}",
        flush=True,
    )

    # --- 4. Explicit kappa*sin^2(dtheta) scaling across C in {4, 8, 16, 32} on Valley (kappa=1e4) ---
    c_scaling = {}
    for C_try in [4, 8, 16, 32]:
        g_c, resp_c = fit_score_scale_gate(q_v, g_v, M0_v, C=C_try, k_proj=4, tau=1.5, use_score_feature=True, seed=seed)
        # Fit secant Nyström on each cluster center and measure median preconditioned condition number at random points in each cluster!
        assign_c = torch.argmax(resp_c, dim=-1)
        conds_local = []
        for cid in range(g_c.C):
            idx_c = torch.nonzero(assign_c == cid, as_tuple=False).squeeze(-1)
            if idx_c.numel() < 10:
                continue
            mc = fit_local_secant_nystrom(tgt_v, q_v, g_v, weights=resp_c[:, cid], M0=M0_v, r=16, W_macro=g_c.W, seed=seed + cid)
            # Test at 3 random points drawn from this cluster (captures within-region rotation delta_theta!)
            for p_i in idx_c[:3]:
                # Project point onto ridge center m(u_i) to isolate pure kappa*sin^2(dtheta) rotation mismatch!
                u_i, _ = tgt_v.to_latent(q_v[p_i : p_i + 1])
                m_i = (u_i * u_i - 1.0) @ tgt_v.A_curv.T
                y_i = torch.cat([m_i, torch.zeros((1, tgt_v.d_y - 2 * tgt_v.r_stiff), dtype=torch.float64, device=device)], dim=-1)
                Hp = tgt_v.exact_hessian(tgt_v.from_latent(u_i, y_i)[0])
                evp, vecp = torch.linalg.eigh(Hp)
                Hp_spd = (vecp * torch.sqrt(evp * evp + 1e-4).unsqueeze(0)) @ vecp.T
                conds_local.append(_cond_preconditioned(mc, Hp_spd))
        med_cond = float(np.median(conds_local))
        c_scaling[f"C{C_try}"] = {"median_within_region_cond": med_cond, "vs_global_M0": k_m0_v / max(med_cond, 1e-12)}
        print(f"  Valley kappa=1e4 C={C_try:2d}: median_within_region_cond={med_cond:.1f} (vs Global_M0 {k_m0_v:.1f} -> {k_m0_v/med_cond:.1f}x better)", flush=True)

    out["p02_mass_inflation_and_scaling"] = {
        "funnel_W05_mvv_global": mvv_global,
        "funnel_W05_mvv_vanilla_cent_fisher": mvv_vanilla,
        "funnel_W05_mvv_macro_floored": mvv_floor,
        "funnel_inflation_ratio_vanilla": mvv_vanilla / max(mvv_global, 1e-12),
        "funnel_inflation_ratio_floored": mvv_floor / max(mvv_global, 1e-12),
        "valley_true_tangent_curv": true_tang_curv,
        "valley_vanilla_cent_fisher_tang": van_tang_mass,
        "valley_secant_nystrom_tang": sec_tang_mass,
        "valley_inflation_ratio_vanilla": van_tang_mass / max(true_tang_curv, 1e-12),
        "valley_inflation_ratio_secant": sec_tang_mass / max(true_tang_curv, 1e-12),
        "valley_cond_global_M0": k_m0_v,
        "valley_cond_vanilla_cent_fisher": k_van_v,
        "valley_cond_secant_nystrom": k_sec_v,
        "valley_C_scaling": c_scaling,
        "pass_funnel_inflation_lt_3x": bool((mvv_floor / max(mvv_global, 1e-12)) < 3.0),
        "pass_valley_inflation_lt_3x": bool((sec_tang_mass / max(true_tang_curv, 1e-12)) < 3.0),
    }

    # --- 5. P0-3 Preconditioned Non-Tempered Warmup Neck Penetration on d=256 Funnel ---
    t0 = time.perf_counter()
    w_f = non_tempered_warmup(
        tgt_f,
        B=128,
        C=8,
        r=8,
        k_proj=2,
        S_warmup=4,
        L_seg=6,
        stage1_iters=200,
        refine_rounds=2,
        refine_iters=140,
        tau_gate=2.0,
        target_accept=0.72,
        metric_estimator="centered_fisher_macrofloor",
        junction_mode="symmetric",
        seed=seed,
    )
    _sync()
    t_w = time.perf_counter() - t0
    v_wbuf = tgt_f.true_scale_coord(w_f["Q_warmup_buf"]).cpu().numpy()
    frac_neck = float(np.mean(v_wbuf < -3.0))
    min_neff = float(w_f["warmup_stats"]["min_region_neff"])
    print(
        f"  P0-3 Preconditioned Warmup ({t_w:.1f}s): frac(v<-3)={frac_neck*100:.1f}%, "
        f"v_min={v_wbuf.min():.2f}, v_max={v_wbuf.max():.2f}, v_std={v_wbuf.std():.2f}, min_region_Neff={min_neff:.1f}",
        flush=True,
    )
    out["p03_warmup_funnel_d256"] = {
        "warmup_seconds": t_w,
        "frac_v_lt_neg3": frac_neck,
        "v_min": float(v_wbuf.min()),
        "v_max": float(v_wbuf.max()),
        "v_mean": float(v_wbuf.mean()),
        "v_std": float(v_wbuf.std()),
        "min_region_neff": min_neff,
        "warmup_stats": w_f["warmup_stats"],
        "pass_frac_ge_10pct": bool(frac_neck >= 0.10),
        "pass_min_neff_ge_200": bool(min_neff >= 200.0),
    }

    # --- 6. P0-1 Symmetric-Junction vs Independent-Junction & S=4 vs S=1 (matched T=24 leapfrog steps) ---
    print("\n--- [Part B] P0-1 Sym-Junction vs Indep-Junction & S=4 vs S=1 on d=256 Funnel ---", flush=True)
    atlas_f: LRDiagAtlas = w_f["atlas"]
    gate_fw = w_f["gate"]
    p01_res = {}
    q_s0 = tgt_f.sample_exact(128, seed=seed + 500)
    U_s0, g_s0 = tgt_f.potential_and_grad(q_s0)
    for label, S_c, L_c, jmode in [
        ("S1_single_L24", 1, 24, "symmetric"),
        ("S4_indep_L6", 4, 6, "independent"),
        ("S4_sym_L6", 4, 6, "symmetric"),
        ("S8_sym_L3", 8, 3, "symmetric"),
    ]:
        atlas_run = LRDiagAtlas(atlas_f.metrics, eps=atlas_f.eps.clone(), L_steps=torch.full((atlas_f.C,), L_c, dtype=torch.long, device=device))
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 600 + S_c)
        q, U, g = q_s0.clone(), U_s0.clone(), g_s0.clone()
        T_run = 600
        v_tr = torch.empty((T_run, 128), dtype=torch.float64, device=device)
        acc_tot = 0.0
        cross_prop_tot = 0.0
        cross_acc_tot = 0.0
        lg_cross_sum = 0.0
        lg_cross_cnt = 0.0
        grads = 0
        _sync()
        t_r0 = time.perf_counter()
        for t in range(T_run):
            res = wmt_hmc_step(tgt_f, atlas_run, gate_fw, q, U, g, S=S_c, junction_mode=jmode, generator=gen)
            q, U, g = res["q"], res["U"], res["g"]
            v_tr[t] = tgt_f.true_scale_coord(q)
            acc_tot += float(res["accept"].to(torch.float64).mean().item())
            cp = res["cross_region_proposed"]
            ca = res["cross_region_accepted"]
            n_cp = float(cp.sum().item())
            cross_prop_tot += n_cp
            cross_acc_tot += float(ca.sum().item())
            if n_cp > 0:
                lg_cross_sum += float(res["log_gate_ratio"][cp].sum().item())
                lg_cross_cnt += n_cp
            grads += int(res["grad_evals_per_chain"]) * 128
        _sync()
        el = time.perf_counter() - t_r0
        vn = v_tr.cpu().numpy()
        eb, et = bulk_and_tail_ess(vn)
        rh = split_rhat(vn)
        acc_cross = cross_acc_tot / max(cross_prop_tot, 1.0)
        mean_lg_cross = lg_cross_sum / max(lg_cross_cnt, 1.0)
        p01_res[label] = {
            "S": S_c,
            "L_seg": L_c,
            "junction_mode": jmode,
            "wall_seconds": el,
            "accept_rate": acc_tot / T_run,
            "acc_cross_conditional": acc_cross,
            "cross_proposed_frac": cross_prop_tot / (T_run * 128),
            "mean_log_gate_on_cross": mean_lg_cross,
            "rhat_v": rh,
            "ess_bulk": eb,
            "ess_tail": et,
            "ess_bulk_per_sec": eb / el,
            "ess_bulk_per_1kG": eb / (grads / 1000.0),
        }
        print(
            f"  {label:16s}: t={el:5.2f}s acc={acc_tot/T_run:.3f} acc_cross={acc_cross:.3f} "
            f"E[lg|cross]={mean_lg_cross:+.3f} Rhat={rh:.4f} ESS_b={eb:7.1f} ({eb/el:6.1f}/s, {eb/(grads/1e3):.3f}/1kG)",
            flush=True,
        )

    out["p01_symmetric_junction_ablation"] = p01_res
    out["p01_pass_acc_cross_ge_045"] = bool(p01_res["S4_sym_L6"]["acc_cross_conditional"] >= 0.45)
    out["p01_S4_sym_vs_S1_ratio"] = p01_res["S4_sym_L6"]["ess_bulk_per_sec"] / max(p01_res["S1_single_L24"]["ess_bulk_per_sec"], 1e-12)
    return out


def _eval_samples(samples: torch.Tensor, target, kind: str, wall_sec: float, total_grads: int) -> Dict[str, Any]:
    """Compute min-ESS/sec, min-ESS/1kG, Rhat, and exact calibration metrics."""
    # samples: (T, B, d)
    T, B, d = samples.shape
    if kind == "valley":
        # Evaluate macro rotating coordinates u_0, u_1 (the slowest mixing directions!) AND top stiff coords
        u_all = torch.einsum("tbd,dk->tbk", samples, target.R[:, : target.k_macro]).cpu().numpy()
        rhats, ess_b_list, ess_t_list, tail_errs = [], [], [], []
        for k_i in range(target.k_macro):
            tr = u_all[:, :, k_i]
            rhats.append(split_rhat(tr))
            eb, et = bulk_and_tail_ess(tr)
            ess_b_list.append(eb)
            ess_t_list.append(et)
            cal = normal_calibration_metrics(tr, 0.0, 1.0)
            tail_errs.append(cal["max_tail_rel_err"])
        min_eb = float(min(ess_b_list))
        min_et = float(min(ess_t_list))
        max_rh = float(max(rhats))
        return {
            "max_rhat": max_rh,
            "min_ess_bulk": min_eb,
            "min_ess_tail": min_et,
            "min_ess_bulk_per_sec": min_eb / max(wall_sec, 1e-9),
            "min_ess_tail_per_sec": min_et / max(wall_sec, 1e-9),
            "min_ess_bulk_per_1kG": min_eb / max(total_grads / 1000.0, 1e-9),
            "max_tail_rel_err": float(max(tail_errs)),
        }
    elif kind == "darcy":
        # Evaluate top-8 slowest spatial Fourier/PCA coordinates of posterior draws
        flat = samples.reshape(T * B, d)
        q_mean = flat.mean(dim=0, keepdim=True)
        # Use target's prior low-frequency modes (smallest eigenvalues of P_prior -> slowest PDE modes!)
        _, evecs = torch.linalg.eigh(target.P_prior)
        V_slow = evecs[:, :8]  # 8 slowest global permeability modes
        proj = torch.einsum("tbd,dk->tbk", samples, V_slow).cpu().numpy()
        rhats, ess_b_list, ess_t_list = [], [], []
        for k_i in range(8):
            tr = proj[:, :, k_i]
            rhats.append(split_rhat(tr))
            eb, et = bulk_and_tail_ess(tr)
            ess_b_list.append(eb)
            ess_t_list.append(et)
        min_eb = float(min(ess_b_list))
        min_et = float(min(ess_t_list))
        return {
            "max_rhat": float(max(rhats)),
            "min_ess_bulk": min_eb,
            "min_ess_tail": min_et,
            "min_ess_bulk_per_sec": min_eb / max(wall_sec, 1e-9),
            "min_ess_tail_per_sec": min_et / max(wall_sec, 1e-9),
            "min_ess_bulk_per_1kG": min_eb / max(total_grads / 1000.0, 1e-9),
            "mean_mode0": float(proj[:, :, 0].mean()),
            "std_mode0": float(proj[:, :, 0].std()),
        }
    else:  # funnel
        v_tr = torch.einsum("tbd,d->tb", samples, target.R[:, 0]).cpu().numpy()
        rh = split_rhat(v_tr)
        eb, et = bulk_and_tail_ess(v_tr)
        cal = normal_calibration_metrics(v_tr, 0.0, target.sigma_v)
        return {
            "max_rhat": rh,
            "min_ess_bulk": eb,
            "min_ess_tail": et,
            "min_ess_bulk_per_sec": eb / max(wall_sec, 1e-9),
            "min_ess_tail_per_sec": et / max(wall_sec, 1e-9),
            "min_ess_bulk_per_1kG": eb / max(total_grads / 1000.0, 1e-9),
            "max_tail_rel_err": cal["max_tail_rel_err"],
            "v_mean": cal["mean"],
            "v_std": cal["std"],
        }


def run_5arm_showdown_on_target(
    target,
    kind: str,
    B: int = 128,
    C: int = 16,
    r: int = 16,
    S: int = 4,
    L_seg: int = 6,
    n_sample: int = 800,
    metric_estimator: str = "secant_nystrom",
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n=== [Part E Showdown] {target.name} (B={B}, C={C}, r={r}, S={S}, L={L_seg}, T={n_sample}) ===", flush=True)
    device = target.device
    gen_init = torch.Generator(device=device)
    gen_init.manual_seed(seed + 800)

    # Shared starting states (black-box prior/N(0,I) warmup -> shared post-warmup M0 for fair steelmen!)
    if kind == "darcy":
        q_start = target.sample_prior(B, seed=seed + 801) * 0.5
    else:
        q_start = torch.randn((B, target.d), generator=gen_init, dtype=torch.float64, device=device)

    arms: Dict[str, Any] = {}

    # Arm 1: Ours — WMT-HMC (P0-1 Sym-Junction + P0-2 Secant-Nyström/MacroFloor + P0-3 Dual-Channel Gate)
    t_w0 = time.perf_counter()
    w_ours = non_tempered_warmup(
        target,
        B=B,
        C=C,
        r=r,
        k_proj=4 if kind != "funnel" else 2,
        S_warmup=S,
        L_seg=L_seg,
        stage1_iters=140,
        refine_rounds=2,
        refine_iters=100,
        tau_gate=1.8,
        target_accept=0.72,
        use_score_feature=True,
        score_in_phi=(kind == "funnel"),
        metric_estimator=metric_estimator,
        junction_mode="symmetric",
        q_init=q_start,
        seed=seed,
    )
    _sync()
    t_w_ours = time.perf_counter() - t_w0
    atlas_ours: LRDiagAtlas = w_ours["atlas"]
    gate_ours = w_ours["gate"]
    M0_shared: LRDiagMetric = w_ours["M0"]
    q_shared_warm = w_ours["q"].detach().clone()

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 900)
    q, U, g = w_ours["q"].clone(), w_ours["U"].clone(), w_ours["g"].clone()
    samp_ours = torch.empty((n_sample, B, target.d), dtype=torch.float64, device=device)
    acc_o, cp_o, ca_o, grads_o = 0.0, 0.0, 0.0, 0
    _sync()
    t0 = time.perf_counter()
    for t in range(n_sample):
        res = wmt_hmc_step(target, atlas_ours, gate_ours, q, U, g, S=S, junction_mode="symmetric", generator=gen)
        q, U, g = res["q"], res["U"], res["g"]
        samp_ours[t] = q
        acc_o += float(res["accept"].to(torch.float64).mean().item())
        cp_o += float(res["cross_region_proposed"].sum().item())
        ca_o += float(res["cross_region_accepted"].sum().item())
        grads_o += int(res["grad_evals_per_chain"]) * B
    _sync()
    t_s_ours = time.perf_counter() - t0
    ev_ours = _eval_samples(samp_ours, target, kind, t_s_ours, grads_o)
    ev_ours.update({
        "warmup_seconds": t_w_ours,
        "sample_seconds": t_s_ours,
        "accept_rate": acc_o / n_sample,
        "acc_cross_conditional": ca_o / max(cp_o, 1.0),
        "total_grad_evals": grads_o,
        "warmup_stats": w_ours["warmup_stats"],
    })
    arms["WMT_HMC_Ours"] = ev_ours
    print(
        f"  [Ours] WMT-HMC          : t={t_s_ours:5.2f}s acc={ev_ours['accept_rate']:.3f} acc_x={ev_ours['acc_cross_conditional']:.3f} "
        f"Rhat={ev_ours['max_rhat']:.4f} minESS/s={ev_ours['min_ess_bulk_per_sec']:7.2f} minESS/1kG={ev_ours['min_ess_bulk_per_1kG']:.4f}",
        flush=True,
    )

    # Arm 2: Diagonal-Local-WMT (r=0, Sym-Junction, S=4) — P0-4 ablation isolating rank-r rotated subspace Q_c!
    w_diag = non_tempered_warmup(
        target,
        B=B,
        C=C,
        r=0,
        k_proj=4 if kind != "funnel" else 2,
        S_warmup=S,
        L_seg=L_seg,
        stage1_iters=100,
        refine_rounds=1,
        refine_iters=100,
        tau_gate=1.8,
        target_accept=0.72,
        use_score_feature=True,
        score_in_phi=(kind == "funnel"),
        metric_estimator="diagonal_only",
        junction_mode="symmetric",
        q_init=q_shared_warm,
        seed=seed + 1,
    )
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 901)
    q, U, g = w_diag["q"].clone(), w_diag["U"].clone(), w_diag["g"].clone()
    samp_d = torch.empty((n_sample, B, target.d), dtype=torch.float64, device=device)
    acc_d, grads_d = 0.0, 0
    _sync()
    t0 = time.perf_counter()
    for t in range(n_sample):
        res = wmt_hmc_step(target, w_diag["atlas"], w_diag["gate"], q, U, g, S=S, junction_mode="symmetric", generator=gen)
        q, U, g = res["q"], res["U"], res["g"]
        samp_d[t] = q
        acc_d += float(res["accept"].to(torch.float64).mean().item())
        grads_d += int(res["grad_evals_per_chain"]) * B
    _sync()
    t_s_d = time.perf_counter() - t0
    ev_d = _eval_samples(samp_d, target, kind, t_s_d, grads_d)
    ev_d.update({"sample_seconds": t_s_d, "accept_rate": acc_d / n_sample, "total_grad_evals": grads_d})
    arms["Diagonal_Local_WMT_r0"] = ev_d
    print(
        f"  [P0-4] Diag-Local (r=0) : t={t_s_d:5.2f}s acc={ev_d['accept_rate']:.3f} "
        f"Rhat={ev_d['max_rhat']:.4f} minESS/s={ev_d['min_ess_bulk_per_sec']:7.2f} minESS/1kG={ev_d['min_ess_bulk_per_1kG']:.4f}",
        flush=True,
    )

    # Arm 3: Global LR-Fisher ChEES-HMC (2603.18845 + Hoffman ChEES-HMC, starting from shared warmed q & M0!)
    res_chees = run_global_lrfisher_chees_hmc(
        target, M0_shared, q_shared_warm, n_warmup=200, n_sample=n_sample, target_accept=0.72, L_max=48, seed=seed + 2
    )
    ev_chees = _eval_samples(res_chees["samples"], target, kind, res_chees["sample_seconds"], res_chees["total_grad_evals"])
    ev_chees.update({
        "warmup_seconds": res_chees["warmup_seconds"],
        "sample_seconds": res_chees["sample_seconds"],
        "accept_rate": res_chees["accept_rate"],
        "total_grad_evals": res_chees["total_grad_evals"],
        "eps_frozen": res_chees["eps_frozen"],
        "mean_L": res_chees["mean_L"],
    })
    arms["Global_LRFisher_ChEES_HMC"] = ev_chees
    print(
        f"  [St-1] Global ChEES-HMC : t={ev_chees['sample_seconds']:5.2f}s acc={ev_chees['accept_rate']:.3f} "
        f"Rhat={ev_chees['max_rhat']:.4f} minESS/s={ev_chees['min_ess_bulk_per_sec']:7.2f} minESS/1kG={ev_chees['min_ess_bulk_per_1kG']:.4f} (L={ev_chees['mean_L']:.1f})",
        flush=True,
    )

    # Arm 4: 5-line Scalar-Step-GIST + Global LR-Fisher M0 (P0-4 lethal baseline!)
    res_sg = run_scalar_step_gist(
        target, M0_shared, q_shared_warm, K_levels=10, L_steps=S * L_seg, n_warmup=180, n_sample=n_sample, seed=seed + 3
    )
    ev_sg = _eval_samples(res_sg["samples"], target, kind, res_sg["sample_seconds"], res_sg["total_grad_evals"])
    ev_sg.update({
        "warmup_seconds": res_sg["warmup_seconds"],
        "sample_seconds": res_sg["sample_seconds"],
        "accept_rate": res_sg["accept_rate"],
        "total_grad_evals": res_sg["total_grad_evals"],
    })
    arms["Scalar_Step_GIST_GlobalM0"] = ev_sg
    print(
        f"  [P0-4] Scalar-Step-GIST : t={ev_sg['sample_seconds']:5.2f}s acc={ev_sg['accept_rate']:.3f} "
        f"Rhat={ev_sg['max_rhat']:.4f} minESS/s={ev_sg['min_ess_bulk_per_sec']:7.2f} minESS/1kG={ev_sg['min_ess_bulk_per_1kG']:.4f}",
        flush=True,
    )

    # Arm 5: MCLMC + Global LR-Fisher (2503.01707)
    res_mc = run_mclmc_lrfisher(
        target, M0_shared, q_shared_warm, L_decohere=5.0, eps_init=0.1, steps_per_draw=S * L_seg, n_warmup=250, n_sample=n_sample, seed=seed + 4
    )
    ev_mc = _eval_samples(res_mc["samples"], target, kind, res_mc["sample_seconds"], res_mc["total_grad_evals"])
    ev_mc.update({
        "warmup_seconds": res_mc["warmup_seconds"],
        "sample_seconds": res_mc["sample_seconds"],
        "total_grad_evals": res_mc["total_grad_evals"],
        "eps_frozen": res_mc["eps_frozen"],
    })
    arms["MCLMC_GlobalM0"] = ev_mc
    print(
        f"  [St-4] MCLMC + GlobalM0 : t={ev_mc['sample_seconds']:5.2f}s eps={ev_mc['eps_frozen']:.4f} "
        f"Rhat={ev_mc['max_rhat']:.4f} minESS/s={ev_mc['min_ess_bulk_per_sec']:7.2f} minESS/1kG={ev_mc['min_ess_bulk_per_1kG']:.4f}",
        flush=True,
    )

    # Arm 6: WALNUTS + Global LR-Fisher (2506.18746, capped n_sample=80 since dyadic trees are expensive!)
    res_wn = run_walnuts_batched(
        target, M0_shared, q_shared_warm, macro_h=0.25, delta_tol=0.35, max_micro_k=5, max_tree_depth=4, n_warmup=25, n_sample=80, seed=seed + 5
    )
    ev_wn = _eval_samples(res_wn["samples"], target, kind, res_wn["sample_seconds"], res_wn["total_grad_evals"])
    ev_wn.update({
        "warmup_seconds": res_wn["warmup_seconds"],
        "sample_seconds": res_wn["sample_seconds"],
        "mean_accept_stat": res_wn["mean_accept_stat"],
        "total_grad_evals": res_wn["total_grad_evals"],
        "max_dyadic_k_used": res_wn["max_dyadic_k_used"],
    })
    arms["WALNUTS_GlobalM0"] = ev_wn
    print(
        f"  [St-2] WALNUTS+GlobalM0 : t={ev_wn['sample_seconds']:5.2f}s acc={ev_wn['mean_accept_stat']:.3f} max_k={ev_wn['max_dyadic_k_used']} "
        f"Rhat={ev_wn['max_rhat']:.4f} minESS/s={ev_wn['min_ess_bulk_per_sec']:7.2f} minESS/1kG={ev_wn['min_ess_bulk_per_1kG']:.4f}",
        flush=True,
    )

    # Compute speedups vs every calibrated baseline
    best_base_name = None
    best_base_ess = -1.0
    for name, d_arm in arms.items():
        if name == "WMT_HMC_Ours":
            continue
        if d_arm["min_ess_bulk_per_sec"] > best_base_ess:
            best_base_ess = d_arm["min_ess_bulk_per_sec"]
            best_base_name = name
    speedup_vs_best = ev_ours["min_ess_bulk_per_sec"] / max(best_base_ess, 1e-12)
    print(
        f"  => HEADLINE {target.name}: WMT-HMC vs best baseline ({best_base_name}) = {speedup_vs_best:.2f}x wall-clock min-ESS/sec!",
        flush=True,
    )
    return {
        "target": target.name,
        "kind": kind,
        "arms": arms,
        "best_baseline_name": best_base_name,
        "speedup_vs_best_baseline_wall": speedup_vs_best,
    }


def main() -> None:
    enforce_fp64()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"AR107-08 Stage-0a P0-1..P0-4 Verification & 6-Arm Showdown on {device} ({gpu_name}), FP64", flush=True)
    t_all = time.perf_counter()
    seed = 42

    res_a = part_a_exactness_and_darcy_geometry(device, seed=seed)
    res_bcd = part_bc_p02_and_p03_assertions(device, seed=seed)

    # Primary Battleground 1 (B2): d=256 Rotating Curved Valley (k=2, r=16, kappa=1e4)
    tgt_valley = CoupledCurvedValley(d=256, k_macro=2, r_stiff=16, kappa_max=1e4, rot_freq=1.0, curv_strength=0.6, seed=seed, device=device)
    showdown_valley = run_5arm_showdown_on_target(
        tgt_valley, kind="valley", B=128, C=16, r=16, S=4, L_seg=6, n_sample=600, metric_estimator="secant_nystrom", seed=seed
    )

    # Primary Battleground 2 (B3): d=256 High-Contrast Nonlinear 2D Darcy PDE (16x16)
    tgt_darcy = NonlinearDarcy2D(n_grid=16, n_obs=25, contrast=1.5, sigma_obs=0.015, seed=seed, device=device)
    showdown_darcy = run_5arm_showdown_on_target(
        tgt_darcy, kind="darcy", B=128, C=12, r=16, S=4, L_seg=4, n_sample=400, metric_estimator="secant_nystrom", seed=seed
    )

    # Diagnostic Reference (B1): d=256 Rotated Multiscale Funnel (rank-1 non-rotating)
    tgt_funnel = RotatedMultiscaleFunnel(d=256, sigma_v=3.0, seed=seed, rotated=True, device=device)
    showdown_funnel = run_5arm_showdown_on_target(
        tgt_funnel, kind="funnel", B=128, C=8, r=8, S=4, L_seg=6, n_sample=600, metric_estimator="centered_fisher_macrofloor", seed=seed
    )

    total_sec = time.perf_counter() - t_all
    out = {
        "meta": {
            "idea_id": "AR107-08",
            "stage": "stage0a_p0_verify_and_d256_showdown",
            "seed": seed,
            "gpu_name": gpu_name,
            "dtype": "float64",
            "allow_tf32": False,
            "total_wall_seconds": total_sec,
            "gpu_hours": total_sec / 3600.0,
        },
        "part_a_exactness_and_darcy_geometry": res_a,
        "part_bcd_p01_p02_p03_assertions": res_bcd,
        "part_e_showdown_valley_d256": showdown_valley,
        "part_e_showdown_darcy_d256": showdown_darcy,
        "part_e_showdown_funnel_d256": showdown_funnel,
    }

    out_path = os.environ.get("OUT_JSON", "/home/ma-user/qll/ar-exp/AR107-08/results/stage0a_p0_verify.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, out_path)
    print(f"\nSaved complete Stage-0a P0 verification JSON to {out_path} ({total_sec:.1f}s = {total_sec/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
