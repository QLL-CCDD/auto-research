"""Standalone fast (15s) FP64 Exactness & Theorem 1/2/3 Microscope JSON generator for AR107-08.

Produces results/stage0a_exactness_microscope.json cleanly for G35 provenance alongside
results/stage0a_oracle_ceiling.json.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from diagnostics import normal_calibration_metrics, two_sample_ks
from targets import CoupledCurvedValley, NonlinearDarcy2D, RotatedMultiscaleFunnel
from wmt_core import (
    LRDiagAtlas,
    LRDiagMetric,
    enforce_fp64,
    fit_local_secant_nystrom,
    fit_lr_fisher,
    fit_score_scale_gate,
    wmt_hmc_step,
    wmt_involution_forward,
)


def main() -> None:
    enforce_fp64()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    seed = 42
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1)

    # 1. Exact analytical gradients vs FP64 autograd (Funnel, Curved Valley, Nonlinear Darcy)
    grad_checks: Dict[str, Any] = {}
    for tgt in [
        RotatedMultiscaleFunnel(d=32, sigma_v=3.0, seed=seed, device=device),
        CoupledCurvedValley(d=32, k_macro=2, r_stiff=8, kappa_max=1e4, seed=seed, device=device),
    ]:
        qt = tgt.sample_exact(16, seed=seed + 2)
        Ua, ga = tgt.potential_and_grad(qt)
        qr = qt.detach().clone().requires_grad_(True)
        Ug, _ = tgt.potential_and_grad(qr)
        gg = torch.autograd.grad(Ug.sum(), qr)[0]
        grad_checks[tgt.name] = {
            "rel_err": float((torch.linalg.norm(ga - gg) / torch.clamp(torch.linalg.norm(gg), min=1e-12)).item()),
            "max_abs_err": float(torch.max(torch.abs(ga - gg)).item()),
        }

    darcy_s = NonlinearDarcy2D(n_grid=8, n_obs=16, contrast=1.5, sigma_obs=0.015, seed=seed, device=device)
    qd = darcy_s.sample_prior(4, seed=seed + 3)
    Ua_d, ga_d = darcy_s.potential_and_grad(qd)
    qr_d = qd.detach().clone().requires_grad_(True)
    u_ag = darcy_s._solve_forward(qr_d)
    res_ag = u_ag[:, darcy_s.obs_idx] - darcy_s.y_obs.unsqueeze(0)
    Ug_d = 0.5 * darcy_s.inv_var_obs * torch.sum(res_ag * res_ag, dim=-1) + 0.5 * torch.sum(qr_d * (qr_d @ darcy_s.P_prior), dim=-1)
    gg_d = torch.autograd.grad(Ug_d.sum(), qr_d)[0]
    grad_checks[darcy_s.name] = {
        "rel_err": float((torch.linalg.norm(ga_d - gg_d) / torch.clamp(torch.linalg.norm(gg_d), min=1e-12)).item()),
        "U_max_abs_err": float(torch.max(torch.abs(Ua_d - Ug_d)).item()),
    }

    # 2. Theorem 1 exact involution, symmetric-junction K symmetry, kinetic invariance, & 2d x 2d autograd Jacobian
    d_j, C_j, r_j, S_j = 16, 6, 4, 5
    tgt_j = RotatedMultiscaleFunnel(d=d_j, sigma_v=2.0, seed=seed + 13, device=device)
    metrics_j = []
    for _ in range(C_j):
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
    K_mat = gate_j.symmetric_junction_matrix(q_s[:32], g_s[:32])
    k_sym_err = float(torch.max(torch.abs(K_mat - K_mat.transpose(1, 2))).item())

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

    fwd = wmt_involution_forward(tgt_j, atlas_j, gate_j, q0_j.unsqueeze(0), p0_j.unsqueeze(0), c_seq_j, junction_mode="symmetric")
    rev = wmt_involution_forward(tgt_j, atlas_j, gate_j, fwd["q_end"], fwd["p_end_neg"], fwd["c_rev"], U0=fwd["U_end"], g0=fwd["g_end"], junction_mode="symmetric")

    # 3. 10-step exact stationarity from N=4096 exact draws on d=256 rotated funnel
    tgt_f = RotatedMultiscaleFunnel(d=256, sigma_v=3.0, seed=seed, rotated=True, device=device)
    q_ex = tgt_f.sample_exact(4096, seed=seed + 30)
    U_ex, g_ex = tgt_f.potential_and_grad(q_ex)
    M0_f = fit_lr_fisher(q_ex, g_ex, r=8, centered=True, n_iters=3, seed=seed)
    gate_f, resp_f = fit_score_scale_gate(q_ex, g_ex, M0_f, C=8, k_proj=2, tau=1.5, use_score_feature=True, seed=seed)
    m_list = [fit_lr_fisher(q_ex, g_ex, weights=resp_f[:, c], r=8, M0=M0_f, kappa0=20.0, centered=True, n_iters=2, seed=seed + c) for c in range(gate_f.C)]
    atlas_f = LRDiagAtlas(m_list, eps=torch.full((gate_f.C,), 0.08, dtype=torch.float64, device=device), L_steps=torch.full((gate_f.C,), 4, dtype=torch.long, device=device))
    v_before = tgt_f.true_scale_coord(q_ex).cpu().numpy()
    acc_st = []
    for _ in range(10):
        rs = wmt_hmc_step(tgt_f, atlas_f, gate_f, q_ex, U_ex, g_ex, S=4, junction_mode="independent", generator=gen)
        q_ex, U_ex, g_ex = rs["q"], rs["U"], rs["g"]
        acc_st.append(float(rs["accept"].to(torch.float64).mean().item()))
    v_after = tgt_f.true_scale_coord(q_ex).cpu().numpy()

    # 4. Theorem 2 truncated patch [10, 10.1] bias microscope
    q_toy = 10.0 + 0.1 * torch.rand((4096, 16), generator=gen, dtype=torch.float64, device=device)
    mc_toy = fit_lr_fisher(q_toy, q_toy, r=4, centered=True, n_iters=2, seed=seed)
    mu_toy = fit_lr_fisher(q_toy, q_toy, r=4, centered=False, n_iters=2, seed=seed)

    # 5. Theorem 3 Score-Scale Gating vs Plain PCA on d=256 & d=1024 Rotated Funnel
    gating_ablation = {}
    for d_t in [256, 1024]:
        tt = RotatedMultiscaleFunnel(d=d_t, sigma_v=3.0, seed=seed, rotated=True, device=device)
        qt = tt.sample_exact(4096, seed=seed + 100 + d_t)
        _, gt = tt.potential_and_grad(qt)
        vt = tt.true_scale_coord(qt).cpu().numpy()
        m0t = fit_lr_fisher(qt, gt, r=8, centered=True, n_iters=2, seed=seed)
        gss, _ = fit_score_scale_gate(qt, gt, m0t, C=8, k_proj=2, use_score_feature=True, seed=seed)
        gpca, _ = fit_score_scale_gate(qt, gt, m0t, C=8, k_proj=4, use_score_feature=False, seed=seed)
        ph_ss = gss.features(qt, gt).cpu().numpy()
        ph_pca = gpca.features(qt, gt).cpu().numpy()
        gating_ablation[f"d{d_t}"] = {
            "score_scale_max_abs_corr": max(abs(float(np.corrcoef(ph_ss[:, j], vt)[0, 1])) for j in range(ph_ss.shape[1])),
            "plain_pca_max_abs_corr": max(abs(float(np.corrcoef(ph_pca[:, j], vt)[0, 1])) for j in range(ph_pca.shape[1])),
        }

    # 6. Darcy 16x16 local Gauss-Newton rotation measurement
    darcy256 = NonlinearDarcy2D(n_grid=16, n_obs=25, contrast=1.5, sigma_obs=0.015, seed=seed, device=device)
    q_pts = torch.cat([darcy256.q_true.unsqueeze(0), darcy256.sample_prior(5, seed=seed + 5)], dim=0)
    _, g_pts = darcy256.potential_and_grad(q_pts)
    M_id = LRDiagMetric(
        torch.ones(256, dtype=torch.float64, device=device),
        torch.zeros((256, 8), dtype=torch.float64, device=device),
        torch.ones(8, dtype=torch.float64, device=device),
    )
    dm = [fit_local_secant_nystrom(darcy256, q_pts, g_pts, torch.eye(q_pts.shape[0], dtype=torch.float64, device=device)[i], M0=M_id, r=12, seed=seed + i) for i in range(q_pts.shape[0])]
    max_ang = 0.0
    for i in range(len(dm)):
        for j in range(i + 1, len(dm)):
            s = torch.clamp(torch.linalg.svdvals(dm[i].Q[:, :8].T @ dm[j].Q[:, :8]), 0.0, 1.0)
            max_ang = max(max_ang, float(torch.max(torch.rad2deg(torch.acos(s))).item()))

    tot = time.perf_counter() - t0
    out = {
        "meta": {
            "idea_id": "AR107-08",
            "stage": "stage0a_exactness_microscope",
            "seed": seed,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": "float64",
            "allow_tf32": False,
            "total_wall_seconds": tot,
            "gpu_hours": tot / 3600.0,
        },
        "grad_checks": grad_checks,
        "theorem1_exactness": {
            "K_sym_err": k_sym_err,
            "autograd_2d_jacobian_det_err": jac_err,
            "q_rev_err": float(torch.max(torch.abs(rev["q_end"] - q0_j.unsqueeze(0))).item()),
            "p_rev_err": float(torch.max(torch.abs(rev["p_end_neg"] - p0_j.unsqueeze(0))).item()),
            "log_ratio_antisym_err": float(torch.max(torch.abs(fwd["log_ratio"] + rev["log_ratio"])).item()),
            "junction_kinetic_err": float(fwd["max_junction_k_err"].item()),
            "pass_lt_1e12": bool(max(k_sym_err, jac_err, float(fwd["max_junction_k_err"].item())) < 1e-12),
        },
        "d256_funnel_10step_stationarity": {
            "N": 4096,
            "mean_accept": float(np.mean(acc_st)),
            "two_sample_ks": two_sample_ks(v_before, v_after),
            "one_sample_normal": normal_calibration_metrics(v_after, 0.0, 3.0),
        },
        "theorem2_truncated_gaussian_patch": {
            "interval": [10.0, 10.1],
            "true_precision": 1.0,
            "centered_mean_diag": float(mc_toy.diag_M().mean().item()),
            "uncentered_mean_diag": float(mu_toy.diag_M().mean().item()),
            "bias_reduction_factor": float(mu_toy.diag_M().mean().item() / mc_toy.diag_M().mean().item()),
        },
        "theorem3_gating_and_tempering": {
            "gating_ablation": gating_ablation,
            "d1000_beta05_analytic_tempered_mean_shift": 9.0 * 0.5 * 999.0 / 1.0,
        },
        "darcy_d256_max_principal_angle_deg": max_ang,
    }
    out_path = os.environ.get("OUT_JSON", "/home/ma-user/qll/ar-exp/AR107-08/results/stage0a_exactness_microscope.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(out_path + ".tmp", out_path)
    print(f"Saved {out_path} in {tot:.2f}s | pass_lt_1e12={out['theorem1_exactness']['pass_lt_1e12']}", flush=True)


if __name__ == "__main__":
    main()
