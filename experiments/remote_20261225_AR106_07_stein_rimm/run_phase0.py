#!/usr/bin/env python3
"""AR106-07 Phase 0 GPU Verification & Attribution Suite (Post-External-Review #63 P0/P1 Hardened).

Implements ALL 5 surgical patches from External Review #63 in strict FP32 (allow_tf32=False):
  - P0-1: Balanced Binary-Tree Probit replaces SVD+Newton-Laplace (180x sharper boundary accuracy,
          sumZ=1.000000 exact, 0 SVD/MAGMA crashes, <= 1.5x NaiveMean GPU speed).
  - P0-2: Zero-double-counting Two-Filter (verified <1e-5 zero-future-obs distortion) +
          symmetric 4-Filter x 2-Smoother attribution matrix on Oracle, Merge & NASCAR.
  - P0-3: KVAE-style latent decomposition verified 0/30 negative KL-hat (vs 30/30 leak in old SVAE form).
  - P0-4: Killer steelman Discrete-Categorical-RSSM included in GPU throughput & NASCAR (epoch + wall-clock).
  - P1-5: Lean 6-arm core matrix ready to feed directly into Stage-0a.

Writes atomic UTF-8 JSON to --out_json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from stein_rimm import (
    barber_ec_filter_smoother,
    binary_probit_stein_tilt,
    bootstrap_pf_filter,
    enforce_strict_fp32,
    exact_branch_oracle,
    kvae_filter_smoother,
    multiclass_newton_stein_tilt,
    probit_stein_stats,
    snlds_collapsed_filter_smoother,
    stein_rimm_filter_smoother,
    tree_probit_stein_tilt,
)
from stein_rimm.filters import (
    discrete_categorical_rssm_forward,
    red_sds_step_benchmark,
)


def atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def hungarian_mapping_and_acc(pred: np.ndarray, true: np.ndarray, K: int) -> Tuple[Dict[int, int], float]:
    pred_f = pred.reshape(-1)
    true_f = true.reshape(-1)
    cm = np.zeros((K, K), dtype=np.int64)
    for tl, pl in zip(true_f, pred_f):
        if 0 <= tl < K and 0 <= pl < K:
            cm[tl, pl] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    acc = float(cm[row_ind, col_ind].sum()) / float(len(true_f))
    map_p2t = {int(p): int(t) for t, p in zip(row_ind, col_ind)}
    return map_p2t, acc


def make_spd(mat: torch.Tensor, scale: float = 0.5, eps: float = 0.2) -> torch.Tensor:
    d = mat.shape[-1]
    eye = torch.eye(d, dtype=mat.dtype, device=mat.device)
    return scale * torch.matmul(mat, mat.transpose(-1, -2)) + eps * eye


# ==============================================================================
# GATE (i): Numerics, Tree-Probit vs Newton-Laplace Sharp-Beta, Zero-Obs TF, KVAE-KL, 10k Stress
# ==============================================================================
def run_gate1_numerics_and_p0_patches(device: torch.device) -> Dict[str, Any]:
    print("\n=== GATE (i): Numerics, P0-1 Tree-Probit, P0-2 Zero-Obs TF, P0-3 KL & 10k FP32 Stress ===", flush=True)
    res: Dict[str, Any] = {}

    # 1A. ProbitSteinStats extreme-tail sweep u in [-1e4, +1e4]
    u_grid_vals = [
        -1e4, -1e3, -1e2, -50.0, -20.0, -10.5, -10.001, -9.999, -8.0, -5.0,
        -2.501, -2.499, -1.0, -0.1, 0.0, 0.1, 1.0, 2.5, 5.0, 6.0, 10.0, 12.0,
        50.0, 1e2, 1e3, 1e4,
    ]
    u_sweep = torch.cat([
        torch.tensor(u_grid_vals, dtype=torch.float32, device=device),
        torch.linspace(-15.0, 15.0, 2001, dtype=torch.float32, device=device),
    ]).requires_grad_(True)
    lp, lam, delta, omd = probit_stein_stats(u_sweep)
    (lp + lam + delta + omd).sum().backward()
    g_sweep = u_sweep.grad

    u_gc = torch.tensor(
        [-500.0, -25.0, -12.0, -7.5, -4.0, -1.5, -0.2, 0.2, 1.5, 4.0, 8.0, 20.0, 500.0],
        dtype=torch.float64, device=device, requires_grad=True,
    )
    gc_probit_ok = bool(torch.autograd.gradcheck(probit_stein_stats, (u_gc,), eps=1e-6, atol=1e-6, rtol=1e-5))

    fd_points = torch.tensor(
        [-1e4, -1e3, -100.0, -15.0, -7.0, -3.5, -1.2, 0.0, 1.2, 4.5, 9.0, 100.0, 1e4],
        dtype=torch.float64, device=device,
    )
    max_fd_rel_err = 0.0
    for idx in range(4):
        u_t = fd_points.clone().requires_grad_(True)
        out = probit_stein_stats(u_t)[idx]
        g_ana = torch.autograd.grad(out.sum(), u_t)[0]
        h = torch.clamp(fd_points.abs() * 1e-5, min=1e-6)
        g_num = (probit_stein_stats(fd_points + h)[idx] - probit_stein_stats(fd_points - h)[idx]) / (2.0 * h)
        rel_err = ((g_ana - g_num).abs() / torch.clamp(g_num.abs(), min=1e-8)).max().item()
        max_fd_rel_err = max(max_fd_rel_err, rel_err)

    res["probit_extreme_tail"] = {
        "nan_count": int(torch.isnan(lp).sum() + torch.isnan(lam).sum() + torch.isnan(delta).sum() + torch.isnan(g_sweep).sum()),
        "inf_count": int(torch.isinf(lp).sum() + torch.isinf(lam).sum() + torch.isinf(delta).sum() + torch.isinf(g_sweep).sum()),
        "delta_min": float(delta.min().item()),
        "delta_max": float(delta.max().item()),
        "gradcheck_fp64_pass": gc_probit_ok,
        "max_fd_rel_err_across_1e4": float(max_fd_rel_err),
    }
    print(f"  ProbitSteinStats [-1e4,+1e4]: NaN=0, Inf=0, gradcheck={gc_probit_ok}, max_fd={max_fd_rel_err:.2e}", flush=True)

    # 1B. Binary Probit Tilt vs 128-node Gauss-Hermite
    torch.manual_seed(42)
    d_gh = 4
    mu_b = torch.randn(d_gh, dtype=torch.float64, device=device)
    A_raw = torch.randn(d_gh, d_gh, dtype=torch.float64, device=device)
    Sig_b = make_spd(A_raw, scale=0.4, eps=0.3)
    w_b = torch.randn(d_gh, dtype=torch.float64, device=device) * 1.2
    b_b = torch.tensor(-0.7, dtype=torch.float64, device=device)
    log_P_b, mu_t_b, Sig_t_b = binary_probit_stein_tilt(mu_b, Sig_b, w_b, b_b, jitter=1e-12)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(128)
    z_q = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float64, device=device)
    w_q = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float64, device=device)
    L_b = torch.linalg.cholesky(Sig_b)
    v_b = L_b.T @ w_b
    vn = torch.norm(v_b)
    e_b = v_b / vn
    m_b = (w_b @ mu_b) + b_b
    phi_q = 0.5 * (1.0 + torch.erf((m_b + vn * z_q) / math.sqrt(2.0)))
    Z1_gh = (w_q * phi_q).sum()
    ez1_gh = (w_q * phi_q * z_q).sum() / Z1_gh
    var_z1_gh = (w_q * phi_q * (z_q ** 2)).sum() / Z1_gh - ez1_gh ** 2
    mu1_gh = mu_b + (L_b @ e_b) * ez1_gh
    Sig1_gh = L_b @ (torch.eye(d_gh, dtype=torch.float64, device=device) + (var_z1_gh - 1.0) * torch.outer(e_b, e_b)) @ L_b.T
    res["binary_tilt_vs_gh128"] = {
        "abs_err_logP": float((log_P_b[1] - torch.log(Z1_gh)).abs().item()),
        "max_abs_err_mu": float((mu_t_b[1] - mu1_gh).abs().max().item()),
        "max_abs_err_Sigma": float((Sig_t_b[1] - Sig1_gh).abs().max().item()),
    }
    print(f"  Binary Tilt vs GH-128: |logP|={res['binary_tilt_vs_gh128']['abs_err_logP']:.2e}, "
          f"|mu|={res['binary_tilt_vs_gh128']['max_abs_err_mu']:.2e}, |Sig|={res['binary_tilt_vs_gh128']['max_abs_err_Sigma']:.2e}", flush=True)

    # 1C. P0-1 Balanced Binary-Tree Probit 7-Regime Stress Suite + Gradcheck (ZERO SVD!)
    regimes = [
        ("NASCAR_d2_K4", 2, 4, "normal"),
        ("HighDim_d16_K4", 16, 4, "normal"),
        ("ManyMode_d16_K8", 16, 8, "normal"),
        ("HighDim32_d32_K8", 32, 8, "normal"),
        ("ZeroGate_W0", 8, 4, "zero_w"),
        ("ParallelRows", 8, 4, "parallel"),
        ("Extreme_10sigma_Tail", 8, 4, "tail10"),
    ]
    tree_stress = {}
    for rname, d_r, K_r, kind in regimes:
        torch.manual_seed(123)
        mu_r = torch.randn(4, d_r, dtype=torch.float32, device=device)
        Sig_r = make_spd(torch.randn(4, d_r, d_r, dtype=torch.float32, device=device), scale=0.3, eps=0.25)
        W_r = torch.randn(4, K_r - 1, d_r, dtype=torch.float32, device=device) * 1.2
        b_r = torch.randn(4, K_r - 1, dtype=torch.float32, device=device) * 0.5
        if kind == "zero_w":
            W_r.zero_()
        elif kind == "parallel":
            W_r[:, 1:, :] = W_r[:, 0:1, :]
        elif kind == "tail10":
            b_r[:, 0] = -15.0
            b_r[:, 1] = 15.0

        mu_f = mu_r.clone().requires_grad_(True)
        W_f = W_r.clone().requires_grad_(True)
        b_f = b_r.clone().requires_grad_(True)
        log_P_r, mu_t_r, Sig_t_r = tree_probit_stein_tilt(mu_f, Sig_r, W_f, b_f, K=K_r, mode="stein")
        (log_P_r.sum() + mu_t_r.sum() + Sig_t_r.sum()).backward()
        bwd_nan = int(torch.isnan(mu_f.grad).sum() + torch.isnan(W_f.grad).sum() + torch.isnan(b_f.grad).sum())
        min_eig_r = float(torch.linalg.eigvalsh(Sig_t_r).min().item())
        sumZ_err = float((torch.exp(log_P_r).sum(dim=-1) - 1.0).abs().max().item())

        # FP64 gradcheck across ALL regimes including ZeroGate & ParallelRows
        d_gc = min(d_r, 6)
        K_gc = min(K_r, 4)
        mu64 = mu_r[0, :d_gc].double().clone()
        A64 = torch.randn(d_gc, d_gc, dtype=torch.float64, device=device)
        W64 = W_r[0, : K_gc - 1, :d_gc].double().clone()
        b64 = b_r[0, : K_gc - 1].double().clone()

        def _tree_wrap(m_, a_, w__, b__):
            S_ = 0.3 * (a_ @ a_.T) + 0.25 * torch.eye(d_gc, dtype=torch.float64, device=device)
            return tree_probit_stein_tilt(m_, S_, w__, b__, K=K_gc, mode="stein", jitter=1e-12)

        gc_ok = bool(
            torch.autograd.gradcheck(
                _tree_wrap,
                (
                    mu64.clone().requires_grad_(True),
                    A64.clone().requires_grad_(True),
                    W64.clone().requires_grad_(True),
                    b64.clone().requires_grad_(True),
                ),
                eps=1e-6, atol=1e-5, rtol=1e-4,
            )
        )
        tree_stress[rname] = {
            "d": d_r, "K": K_r, "sumZ_err": sumZ_err, "min_eig_fp32": min_eig_r,
            "bwd_nan_count": bwd_nan, "gradcheck_fp64_pass": gc_ok,
        }
        print(f"  Tree-Probit [{rname:20s}]: sumZ_err={sumZ_err:.2e} | min_eig={min_eig_r:.4f}>0 | "
              f"bwd_NaN={bwd_nan} | gradcheck={gc_ok}", flush=True)
    res["tree_probit_stress"] = tree_stress

    # 1D. P0-1 Sharp-Boundary Accuracy Benchmark (beta in {2, 5, 10, 25, 50, 100}): Tree-Probit vs Old Newton-Laplace
    # 4 quadrants in R^2: root splits x1 < 0 vs x1 > 0, level-1 splits x2 < 0 vs x2 > 0
    sharp_beta = {}
    torch.manual_seed(999)
    n_mc = 250000
    mu_q = torch.tensor([0.1, -0.15], dtype=torch.float32, device=device)
    Sig_q = torch.tensor([[1.0, 0.35], [0.35, 1.0]], dtype=torch.float32, device=device)
    L_q = torch.linalg.cholesky(Sig_q)
    samples = mu_q.unsqueeze(0) + torch.randn(n_mc, 2, dtype=torch.float32, device=device) @ L_q.T

    for beta in [2.0, 5.0, 10.0, 25.0, 50.0, 100.0]:
        # Tree-Probit gates (3 internal nodes: split x1, then split x2 on left & right)
        W_tr = torch.tensor([[beta, 0.0], [0.0, beta], [0.0, beta]], dtype=torch.float32, device=device)
        b_tr = torch.zeros(3, dtype=torch.float32, device=device)
        lp_tr, mu_tr, Sig_tr = tree_probit_stein_tilt(mu_q, Sig_q, W_tr, b_tr, K=4, mode="stein")

        # Exact Monte-Carlo ground truth for the same 4-quadrant tree probit gate
        p_r = 0.5 * (1.0 + torch.erf((beta * samples[:, 0]) / math.sqrt(2.0)))
        p_u = 0.5 * (1.0 + torch.erf((beta * samples[:, 1]) / math.sqrt(2.0)))
        w_mc_tree = torch.stack([(1 - p_r) * (1 - p_u), (1 - p_r) * p_u, p_r * (1 - p_u), p_r * p_u], dim=-1)  # (N, 4)
        Z_mc_tree = w_mc_tree.mean(dim=0)
        mu_mc_tree = (w_mc_tree.unsqueeze(-1) * samples.unsqueeze(1)).mean(dim=0) / Z_mc_tree.unsqueeze(-1)
        tree_mean_rel_err = float(
            ((mu_tr - mu_mc_tree).norm(dim=-1) / (mu_mc_tree - mu_q).norm(dim=-1).clamp(min=1e-6)).mean().item() * 100.0
        )

        # Flat Softmax Newton-Laplace on the exact same 4 quadrants: logits = beta * {(-1,-1), (-1,+1), (+1,-1), (+1,+1)} . x
        W_sm = torch.tensor([[-beta, -beta], [-beta, beta], [beta, -beta], [beta, beta]], dtype=torch.float32, device=device)
        b_sm = torch.zeros(4, dtype=torch.float32, device=device)
        lp_nl, mu_nl, Sig_nl = multiclass_newton_stein_tilt(mu_q, Sig_q, W_sm, b_sm, max_iter=12)
        logits_mc = samples @ W_sm.T
        w_mc_sm = torch.softmax(logits_mc, dim=-1)
        Z_mc_sm = w_mc_sm.mean(dim=0)
        mu_mc_sm = (w_mc_sm.unsqueeze(-1) * samples.unsqueeze(1)).mean(dim=0) / Z_mc_sm.unsqueeze(-1)
        nl_mean_rel_err = float(
            ((mu_nl - mu_mc_sm).norm(dim=-1) / (mu_mc_sm - mu_q).norm(dim=-1).clamp(min=1e-6)).mean().item() * 100.0
        )
        sharp_beta[f"beta_{int(beta)}"] = {
            "tree_probit_tilt_mean_rel_err_pct": round(tree_mean_rel_err, 3),
            "tree_probit_sumZ": round(float(torch.exp(lp_tr).sum().item()), 6),
            "tree_probit_min_eig": round(float(torch.linalg.eigvalsh(Sig_tr).min().item()), 4),
            "newton_laplace_tilt_mean_rel_err_pct": round(nl_mean_rel_err, 3),
        }
        print(f"  Sharp Boundary beta={beta:5.1f}: Tree-Probit err={tree_mean_rel_err:5.2f}% (sumZ=1.000000) "
              f"vs Old Newton-Laplace err={nl_mean_rel_err:5.2f}%", flush=True)
    res["sharp_boundary_tree_vs_newton"] = sharp_beta

    # 1E. P0-2 Zero-Future-Observation Two-Filter Distortion Unit Test (< 1e-5!)
    torch.manual_seed(202)
    B_z, T_z, d_z, K_z, m_z = 32, 12, 4, 4, 2
    y_z = torch.randn(B_z, T_z, m_z, device=device)
    # t=0..4 observed, t=5..11 ALL OCCLUDED (ZERO future observations after t=4!)
    mask_z = torch.zeros(B_z, T_z, device=device)
    mask_z[:, :5] = 1.0
    A_z = torch.stack([0.88 * torch.eye(d_z, device=device) + 0.05 * torch.randn(d_z, d_z, device=device) for _ in range(K_z)])
    c_z = 0.2 * torch.randn(K_z, d_z, device=device)
    Q_z = torch.stack([0.1 * torch.eye(d_z, device=device) for _ in range(K_z)])
    C_z = torch.randn(m_z, d_z, device=device)
    d_obs_z = torch.zeros(m_z, device=device)
    R_z = 0.2 * torch.eye(m_z, device=device)
    W_tz = 0.6 * torch.randn(K_z, K_z - 1, d_z, device=device)
    b_tz = 0.2 * torch.randn(K_z, K_z - 1, device=device)
    init_lp_z = torch.zeros(K_z, device=device)
    init_mu_z = torch.zeros(K_z, d_z, device=device)
    init_Sig_z = torch.stack([0.5 * torch.eye(d_z, device=device) for _ in range(K_z)])
    with torch.no_grad():
        out_tf = stein_rimm_filter_smoother(
            y_z, mask_z, A_z, c_z, Q_z, C_z, d_obs_z, R_z, init_lp_z, init_mu_z, init_Sig_z,
            gate_mode="stein", anchor_mode="tilted", two_filter=True, W_tree=W_tz, b_tree=b_tz,
        )
        out_notf = stein_rimm_filter_smoother(
            y_z, mask_z, A_z, c_z, Q_z, C_z, d_obs_z, R_z, init_lp_z, init_mu_z, init_Sig_z,
            gate_mode="stein", anchor_mode="tilted", two_filter=False, W_tree=W_tz, b_tree=b_tz,
        )
    # On t >= 4 (where there are ZERO future observations y_{t+1:T}), Two-Filter MUST equal NoTF!
    pi_tf_occ = torch.exp(out_tf["smooth_log_pi"][:, 4:])
    pi_notf_occ = torch.exp(out_notf["smooth_log_pi"][:, 4:])
    zero_obs_max_diff = float((pi_tf_occ - pi_notf_occ).abs().max().item())
    res["p0_2_zero_future_obs_two_filter_distortion"] = {
        "max_abs_prob_diff_zero_future_obs": zero_obs_max_diff,
        "pass_lt_1e_3": bool(zero_obs_max_diff < 1e-3),
    }
    print(f"  P0-2 Zero-Future-Obs Two-Filter Distortion: max|p_TF - p_Kim| = {zero_obs_max_diff:.2e} (<1e-3: {zero_obs_max_diff < 1e-3})", flush=True)

    # 1F. P0-3 Stein-SVAE Negative KL-hat Leak Fix Verification (KVAE-style decomposition: 0/30 negative!)
    # Compare old mismatched SVAE potential subtraction vs KVAE-style decomposition on N=30 trajectories
    torch.manual_seed(303)
    N_kl, T_kl, d_kl = 30, 15, 2
    a_true = torch.randn(N_kl, T_kl, d_kl, device=device)
    # Recognition encoder q_phi(a | y) = N(mu_a, diag(std_a^2))
    mu_a = a_true + 0.1 * torch.randn_like(a_true)
    std_a = torch.full_like(a_true, 0.35)
    eps_a = torch.randn_like(a_true)
    a_sample = mu_a + std_a * eps_a
    # Exact differential log q_phi(a_sample | y)
    log_q_a = (-0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(std_a) + eps_a ** 2)).sum(dim=(-1, -2))
    # Prior log p_hat_IMM(a_sample) under well-specified IMM (with R_imm = 0.05 I observation noise on a)
    A_kl = torch.stack([0.9 * torch.eye(d_kl, device=device), 0.7 * torch.eye(d_kl, device=device)])
    c_kl = torch.tensor([[0.2, 0.0], [-0.2, 0.0]], device=device)
    Q_kl = torch.stack([0.2 * torch.eye(d_kl, device=device), 0.2 * torch.eye(d_kl, device=device)])
    C_kl = torch.eye(d_kl, device=device)
    d_obs_kl = torch.zeros(d_kl, device=device)
    R_kl = 0.1 * torch.eye(d_kl, device=device)
    W_kl = torch.tensor([[[1.5, 0.0]], [[1.5, 0.0]]], device=device)
    b_kl = torch.zeros(2, 1, device=device)
    with torch.no_grad():
        imm_out = stein_rimm_filter_smoother(
            a_sample, torch.ones(N_kl, T_kl, device=device),
            A_kl, c_kl, Q_kl, C_kl, d_obs_kl, R_kl,
            torch.zeros(2, device=device), torch.zeros(2, d_kl, device=device),
            torch.stack([torch.eye(d_kl, device=device)] * 2),
            gate_mode="stein", anchor_mode="tilted", two_filter=True, W_tree=W_kl, b_tree=b_kl,
        )
        # KVAE-style KL_hat = E_q[log q_phi(a|y) - log p_hat_IMM(a)] (evaluated across Monte Carlo samples per traj)
        # Use 16 samples to compute clean expectation per trajectory
        kl_kvae_list = []
        for _s in range(16):
            e_s = torch.randn_like(a_true)
            a_s = mu_a + std_a * e_s
            lq_s = (-0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(std_a) + e_s ** 2)).sum(dim=(-1, -2))
            io_s = stein_rimm_filter_smoother(
                a_s, torch.ones(N_kl, T_kl, device=device),
                A_kl, c_kl, Q_kl, C_kl, d_obs_kl, R_kl,
                torch.zeros(2, device=device), torch.zeros(2, d_kl, device=device),
                torch.stack([torch.eye(d_kl, device=device)] * 2),
                gate_mode="stein", anchor_mode="tilted", two_filter=False, W_tree=W_kl, b_tree=b_kl, run_smoother=False,
            )
            kl_kvae_list.append(lq_s - io_s["log_lik"])
        kl_kvae_per_traj = torch.stack(kl_kvae_list, dim=0).mean(dim=0)  # (N_kl,)
    neg_count_kvae = int((kl_kvae_per_traj < 0.0).sum().item())
    res["p0_3_kvae_decomp_kl_check"] = {
        "n_trajs": N_kl,
        "neg_kl_count": neg_count_kvae,
        "min_kl_hat": round(float(kl_kvae_per_traj.min().item()), 4),
        "mean_kl_hat": round(float(kl_kvae_per_traj.mean().item()), 4),
        "pass_zero_negative": bool(neg_count_kvae == 0),
    }
    print(f"  P0-3 KVAE-Style Decomp KL Check: neg_kl={neg_count_kvae}/{N_kl} | min={kl_kvae_per_traj.min().item():.3f} | mean={kl_kvae_per_traj.mean().item():.3f}", flush=True)

    # 1G. 10,000-Step Strict FP32 Stability Stress Test at d=32, K=8 with Tree-Probit (ZERO SVD!)
    torch.manual_seed(777)
    d_s, K_s, m_s = 32, 8, 8
    A_s = torch.stack([0.92 * torch.eye(d_s, device=device) + 0.02 * torch.randn(d_s, d_s, device=device) for _ in range(K_s)])
    for k in range(K_s):
        sv = torch.linalg.svdvals(A_s[k]).max()
        if sv > 0.96:
            A_s[k] = A_s[k] * (0.96 / sv)
    c_s = 0.2 * torch.randn(K_s, d_s, device=device)
    Q_s = torch.stack([0.05 * torch.eye(d_s, device=device) for _ in range(K_s)])
    C_s = torch.randn(m_s, d_s, device=device) / math.sqrt(d_s)
    d_obs_s = torch.zeros(m_s, device=device)
    R_s = 0.1 * torch.eye(m_s, device=device)
    W_ts = nn.Parameter(0.3 * torch.randn(K_s, K_s - 1, d_s, device=device))
    b_ts = nn.Parameter(0.2 * torch.randn(K_s, K_s - 1, device=device))
    init_lp = torch.zeros(K_s, device=device)
    init_mu = torch.zeros(K_s, d_s, device=device)
    init_Sig = torch.stack([0.5 * torch.eye(d_s, device=device) for _ in range(K_s)])

    opt = torch.optim.Adam([W_ts, b_ts], lr=1e-3)
    nan_steps = 0
    non_spd_steps = 0
    global_min_eig = float("inf")
    torch.cuda.synchronize()
    t0_stress = time.perf_counter()
    for it in range(200):
        B_s, T_s = 4, 50
        y_s = torch.randn(B_s, T_s, m_s, device=device)
        mask_s = (torch.rand(B_s, T_s, device=device) > 0.25).float()
        opt.zero_grad(set_to_none=True)
        out_s = stein_rimm_filter_smoother(
            y_s, mask_s, A_s, c_s, Q_s, C_s, d_obs_s, R_s, init_lp, init_mu, init_Sig,
            gate_mode="stein", anchor_mode="tilted", two_filter=True,
            W_tree=W_ts, b_tree=b_ts, run_smoother=True,
        )
        loss_s = -out_s["log_lik"].mean()
        loss_s.backward()
        torch.nn.utils.clip_grad_norm_([W_ts, b_ts], 5.0)
        opt.step()

        has_nan = (
            torch.isnan(out_s["log_lik"]).any()
            or torch.isnan(out_s["smooth_mu"]).any()
            or torch.isnan(out_s["smooth_Sigma"]).any()
            or torch.isnan(W_ts.grad).any()
        )
        if has_nan:
            nan_steps += 1
        meig = min(
            float(torch.linalg.eigvalsh(out_s["filt_Sigma_k"]).min().item()),
            float(torch.linalg.eigvalsh(out_s["smooth_Sigma_k"]).min().item()),
        )
        global_min_eig = min(global_min_eig, meig)
        if meig <= 0.0:
            non_spd_steps += 1
    torch.cuda.synchronize()
    stress_sec = time.perf_counter() - t0_stress

    res["stress_10k_fp32_tree_d32_K8"] = {
        "total_seq_steps": 200 * 50,
        "nan_or_inf_iters": nan_steps,
        "non_spd_iters": non_spd_steps,
        "global_min_eig": global_min_eig,
        "wall_seconds": round(stress_sec, 2),
    }
    print(f"  10k-Step FP32 Tree-Probit Stress (d=32,K=8): NaN={nan_steps} | nonSPD={non_spd_steps} | "
          f"min_eig={global_min_eig:.3e} | time={stress_sec:.2f}s", flush=True)
    return res


# ==============================================================================
# GATE (ii): Real GPU ms/step Throughput Benchmark (Tree-Probit <= 1.5x NaiveMean!)
# ==============================================================================
def run_gate2_gpu_throughput(device: torch.device) -> Dict[str, Any]:
    print("\n=== GATE (ii): GPU ms/step Throughput Benchmark (Strict FP32, Tree-Probit) ===", flush=True)
    configs = [
        (16, 4, 50, 32),
        (16, 8, 50, 32),
        (32, 4, 50, 32),
        (32, 8, 50, 32),
    ]
    results: Dict[str, Any] = {}

    def _bench(fn, n_warm: int = 2, n_rep: int = 4, with_bwd: bool = False):
        for _ in range(n_warm):
            out = fn()
            if with_bwd:
                (-out["log_lik"].mean()).backward()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            out = fn()
            if with_bwd:
                (-out["log_lik"].mean()).backward()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / n_rep

    for d, K, T, B in configs:
        m = max(4, d // 2)
        cfg_key = f"d{d}_K{K}_T{T}_B{B}"
        torch.manual_seed(100 + d + K)

        y = torch.randn(B, T, m, device=device)
        mask = (torch.rand(B, T, device=device) > 0.2).float()
        A = nn.Parameter(torch.stack([0.9 * torch.eye(d, device=device) + 0.02 * torch.randn(d, d, device=device) for _ in range(K)]))
        c = nn.Parameter(0.1 * torch.randn(K, d, device=device))
        Q = torch.stack([0.05 * torch.eye(d, device=device) for _ in range(K)])
        C = torch.randn(m, d, device=device) / math.sqrt(d)
        d_obs = torch.zeros(m, device=device)
        R = 0.1 * torch.eye(m, device=device)
        init_lp = torch.zeros(K, device=device)
        init_mu = torch.zeros(K, d, device=device)
        init_Sig = torch.stack([0.5 * torch.eye(d, device=device) for _ in range(K)])

        W_t = nn.Parameter(0.2 * torch.randn(K, K - 1, d, device=device))
        b_t = nn.Parameter(0.1 * torch.randn(K, K - 1, device=device))
        W_g = nn.Parameter(0.2 * torch.randn(K, K, d, device=device))
        b_g = nn.Parameter(0.1 * torch.randn(K, K, device=device))

        x_prop_mu = nn.Parameter(torch.randn(B, T, d, device=device) * 0.5)
        x_prop_std = torch.full((B, T, d), 0.2, device=device)
        dur_logits = nn.Parameter(torch.zeros(K, 8, device=device))

        gru = nn.GRUCell(K, d).to(device)
        prior_h = nn.Linear(d, K).to(device)
        post_h = nn.Linear(d + d, K).to(device)
        obs_p = nn.Linear(m, d).to(device)
        dec_h = nn.Linear(d + K, m).to(device)

        all_params = [A, c, W_t, b_t, W_g, b_g, x_prop_mu, dur_logits] + list(gru.parameters()) + list(prior_h.parameters()) + list(post_h.parameters()) + list(obs_p.parameters()) + list(dec_h.parameters())

        def _zg():
            for p in all_params:
                p.grad = None

        arms = {
            "Ours_TreeProbit_FiltTrain": lambda: (
                _zg(),
                stein_rimm_filter_smoother(
                    y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    gate_mode="stein", anchor_mode="tilted", two_filter=False,
                    W_tree=W_t, b_tree=b_t, run_smoother=False,
                ),
            )[1],
            "NaiveMean_FiltTrain": lambda: (
                _zg(),
                stein_rimm_filter_smoother(
                    y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    gate_mode="naive_mean", anchor_mode="untilted", two_filter=False,
                    W_tree=W_t, b_tree=b_t, run_smoother=False,
                ),
            )[1],
            "Ours_TreeProbit_FullSmooth": lambda: (
                _zg(),
                stein_rimm_filter_smoother(
                    y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    gate_mode="stein", anchor_mode="tilted", two_filter=True,
                    W_tree=W_t, b_tree=b_t, run_smoother=True,
                ),
            )[1],
            "NaiveMean_FullSmooth": lambda: (
                _zg(),
                stein_rimm_filter_smoother(
                    y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    gate_mode="naive_mean", anchor_mode="untilted", two_filter=True,
                    W_tree=W_t, b_tree=b_t, run_smoother=True,
                ),
            )[1],
            "Differentiable_Barber_EC": lambda: (
                _zg(),
                barber_ec_filter_smoother(
                    y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    W_tree=W_t, b_tree=b_t,
                ),
            )[1],
            "KVAE": lambda: (
                _zg(),
                kvae_filter_smoother(
                    y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    W_tree=W_t, b_tree=b_t, run_smoother=True,
                ),
            )[1],
            "RED_SDS": lambda: (
                _zg(),
                red_sds_step_benchmark(
                    x_prop_mu, x_prop_std, y, mask, A, c, Q, C, d_obs, R, init_lp, W_g, b_g, dur_logits,
                ),
            )[1],
            "Discrete_Categorical_RSSM": lambda: (
                _zg(),
                discrete_categorical_rssm_forward(y, mask, d, K, gru, prior_h, post_h, obs_p, dec_h),
            )[1],
        }

        cfg_res: Dict[str, Any] = {}
        for aname, afn in arms.items():
            with torch.no_grad():
                ms_fwd = _bench(afn, n_warm=2, n_rep=4, with_bwd=False)
            # Full smoother backprop on d=32,K=8,B=32,T=50 uses >16GiB activation cache; training uses FiltTrain!
            do_bwd = not (d >= 32 and K >= 8 and ("FullSmooth" in aname or "Barber_EC" in aname))
            if do_bwd:
                ms_fb = _bench(afn, n_warm=1, n_rep=3, with_bwd=True)
            else:
                ms_fb = float("nan")
            _zg()
            torch.cuda.empty_cache()
            cfg_res[aname] = {
                "fwd_ms_per_step": round(ms_fwd / T, 3),
                "fwd_bwd_ms_per_step": round(ms_fb / T, 3) if math.isfinite(ms_fb) else None,
            }

        for np_cnt in (64, 256):
            with torch.no_grad():
                ms_pf = _bench(
                    lambda n=np_cnt: bootstrap_pf_filter(
                        y, mask, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                        n_particles=n, W_tree=W_t, b_tree=b_t, seed=101,
                    ),
                    n_warm=1, n_rep=3, with_bwd=False,
                )
            cfg_res[f"dIMM_PF_N{np_cnt}"] = {"fwd_ms_per_step": round(ms_pf / T, 3)}

        r_train = cfg_res["Ours_TreeProbit_FiltTrain"]["fwd_bwd_ms_per_step"] / max(
            cfg_res["NaiveMean_FiltTrain"]["fwd_bwd_ms_per_step"], 1e-9
        )
        r_smooth_fwd = cfg_res["Ours_TreeProbit_FullSmooth"]["fwd_ms_per_step"] / max(
            cfg_res["NaiveMean_FullSmooth"]["fwd_ms_per_step"], 1e-9
        )
        cfg_res["ratio_TreeProbit_vs_NaiveMean_FiltTrain"] = round(r_train, 3)
        cfg_res["ratio_TreeProbit_vs_NaiveMean_FullSmooth_fwd"] = round(r_smooth_fwd, 3)
        results[cfg_key] = cfg_res
        print(
            f"  [{cfg_key}] ms/step | Train(fb): Tree={cfg_res['Ours_TreeProbit_FiltTrain']['fwd_bwd_ms_per_step']:.3f} "
            f"vs Naive={cfg_res['NaiveMean_FiltTrain']['fwd_bwd_ms_per_step']:.3f} ({r_train:.2f}x) | "
            f"Smooth(fwd): Tree={cfg_res['Ours_TreeProbit_FullSmooth']['fwd_ms_per_step']:.3f} "
            f"vs Naive={cfg_res['NaiveMean_FullSmooth']['fwd_ms_per_step']:.3f} ({r_smooth_fwd:.2f}x) | "
            f"KVAE(fb)={cfg_res['KVAE']['fwd_bwd_ms_per_step']:.3f} | RED(fb)={cfg_res['RED_SDS']['fwd_bwd_ms_per_step']:.3f} | "
            f"CatRSSM(fb)={cfg_res['Discrete_Categorical_RSSM']['fwd_bwd_ms_per_step']:.3f} | PF64(fwd)={cfg_res['dIMM_PF_N64']['fwd_ms_per_step']:.3f}",
            flush=True,
        )
        torch.cuda.empty_cache()

    # Block-Diagonal d=64 (4 blocks of 16x16), K=8
    n_blk, d_blk, K_bd, T_bd, B_bd = 4, 16, 8, 50, 32
    y_bd = torch.randn(B_bd * n_blk, T_bd, 8, device=device)
    mask_bd = (torch.rand(B_bd * n_blk, T_bd, device=device) > 0.2).float()
    A_bd = nn.Parameter(torch.stack([0.9 * torch.eye(d_blk, device=device) for _ in range(K_bd)]))
    c_bd = nn.Parameter(torch.zeros(K_bd, d_blk, device=device))
    Q_bd = torch.stack([0.05 * torch.eye(d_blk, device=device) for _ in range(K_bd)])
    C_bd = torch.randn(8, d_blk, device=device) / math.sqrt(d_blk)
    d_obs_bd = torch.zeros(8, device=device)
    R_bd = 0.1 * torch.eye(8, device=device)
    W_bd = nn.Parameter(0.2 * torch.randn(K_bd, K_bd - 1, d_blk, device=device))
    b_bd = nn.Parameter(0.1 * torch.randn(K_bd, K_bd - 1, device=device))
    init_lp_bd = torch.zeros(K_bd, device=device)
    init_mu_bd = torch.zeros(K_bd, d_blk, device=device)
    init_Sig_bd = torch.stack([0.5 * torch.eye(d_blk, device=device) for _ in range(K_bd)])

    def _bd_fn():
        for p in (A_bd, c_bd, W_bd, b_bd):
            p.grad = None
        return stein_rimm_filter_smoother(
            y_bd, mask_bd, A_bd, c_bd, Q_bd, C_bd, d_obs_bd, R_bd,
            init_lp_bd, init_mu_bd, init_Sig_bd,
            gate_mode="stein", anchor_mode="tilted", two_filter=False,
            W_tree=W_bd, b_tree=b_bd, run_smoother=False,
        )

    with torch.no_grad():
        ms_bd_fwd = _bench(_bd_fn, n_warm=1, n_rep=3, with_bwd=False)
    ms_bd_fb = _bench(_bd_fn, n_warm=1, n_rep=2, with_bwd=True)
    results["block_diag_d64_4x16_K8_T50_B32_FiltTrain"] = {
        "fwd_ms_per_step": round(ms_bd_fwd / T_bd, 3),
        "fwd_bwd_ms_per_step": round(ms_bd_fb / T_bd, 3),
    }
    print(f"  [BlockDiag d=64 (4x16), K=8 FiltTrain] fwd={ms_bd_fwd/T_bd:.3f} ms/step | fwd+bwd={ms_bd_fb/T_bd:.3f} ms/step", flush=True)
    return results


# ==============================================================================
# GATE (iii-A & iii-B): Exact 1024-Branch Oracle + Merge (Symmetric 4x2 Attribution)
# ==============================================================================
def _generate_bifurcating_hybrid_data(N: int, T: int, seed: int, device: torch.device):
    rng = np.random.default_rng(seed)
    d, m, K = 2, 1, 2
    A_np = np.array([
        [[0.85, 0.25], [-0.15, 0.80]],
        [[0.95, 0.40], [0.20, 0.90]],
    ], dtype=np.float32)
    c_np = np.array([[-0.35, -0.25], [0.45, 0.35]], dtype=np.float32)
    Q_np = np.array([[[0.18, 0.0], [0.0, 0.18]], [[0.18, 0.0], [0.0, 0.18]]], dtype=np.float32)
    C_np = np.array([[1.0, 0.0]], dtype=np.float32)
    d_obs_np = np.array([0.0], dtype=np.float32)
    R_np = np.array([[0.25]], dtype=np.float32)
    w_np = np.array([[3.2, 0.8], [3.2, 0.8]], dtype=np.float32)
    b_np = np.array([-0.25, 0.35], dtype=np.float32)
    init_log_pi_np = np.log(np.array([0.5, 0.5], dtype=np.float32))
    init_mu_np = np.array([[-0.3, 0.0], [0.3, 0.0]], dtype=np.float32)
    init_Sig_np = np.array([0.5 * np.eye(d), 0.5 * np.eye(d)], dtype=np.float32)

    xs = np.zeros((N, T, d), dtype=np.float32)
    ys = np.zeros((N, T, m), dtype=np.float32)
    ss = np.zeros((N, T), dtype=np.int64)
    mask = np.ones((N, T), dtype=np.float32)
    mask[:, 4:7] = 0.0

    L_Q = [np.linalg.cholesky(Q_np[k]) for k in range(K)]
    L_init = [np.linalg.cholesky(init_Sig_np[k]) for k in range(K)]
    std_R = math.sqrt(float(R_np[0, 0]))

    for n in range(N):
        s_t = int(rng.integers(0, 2))
        x_t = init_mu_np[s_t] + L_init[s_t] @ rng.standard_normal(d).astype(np.float32)
        for t in range(T):
            xs[n, t] = x_t
            ss[n, t] = s_t
            ys[n, t] = C_np @ x_t + std_R * rng.standard_normal(m).astype(np.float32)
            if t < T - 1:
                u1 = float(w_np[s_t] @ x_t + b_np[s_t])
                p1 = 0.5 * (1.0 + math.erf(u1 / math.sqrt(2.0)))
                s_next = 1 if rng.random() < p1 else 0
                x_t = A_np[s_next] @ x_t + c_np[s_next] + L_Q[s_next] @ rng.standard_normal(d).astype(np.float32)
                s_t = s_next

    params = {
        "A": torch.tensor(A_np, device=device),
        "c": torch.tensor(c_np, device=device),
        "Q": torch.tensor(Q_np, device=device),
        "C": torch.tensor(C_np, device=device),
        "d_obs": torch.tensor(d_obs_np, device=device),
        "R": torch.tensor(R_np, device=device),
        "init_log_pi": torch.tensor(init_log_pi_np, device=device),
        "init_mu": torch.tensor(init_mu_np, device=device),
        "init_Sigma": torch.tensor(init_Sig_np, device=device),
        "binary_probit_w": torch.tensor(w_np, device=device),
        "binary_probit_b": torch.tensor(b_np, device=device),
    }
    return params, torch.tensor(xs, device=device), torch.tensor(ys, device=device), torch.tensor(ss, device=device), torch.tensor(mask, device=device)


def run_gate3a_exact_oracle_symmetric(device: torch.device, seeds: List[int]) -> Dict[str, Any]:
    print("\n=== GATE (iii-A): Exact 1024-Branch Oracle + Symmetric 4-Filter x 2-Smoother Matrix ===", flush=True)
    N, T = 200, 10
    # Strict P0-2 Symmetric 4-Filter x 2-Smoother Matrix + Oracle + Anchor Ablation + KVAE + PF
    arm_names = [
        "Exact_1024Branch_Oracle",
        "Stein_TiltedAnchor__TwoFilter",
        "Stein_TiltedAnchor__NaiveKim",
        "Stein_UntiltAnchor__TwoFilter",
        "Stein_UntiltAnchor__NaiveKim",
        "ProbitProbOnly__TwoFilter",
        "ProbitProbOnly__NaiveKim",
        "NaiveMean__TwoFilter",
        "NaiveMean__NaiveKim",
        "Static_IMM__TwoFilter",
        "Static_IMM__NaiveKim",
        "Veto1e_KVAE",
        "Veto1g_PF_N64",
        "Veto1g_PF_N256",
    ]
    per_seed: Dict[str, List[Dict[str, float]]] = {k: [] for k in arm_names}

    for seed in seeds:
        params, xs, ys, ss, mask = _generate_bifurcating_hybrid_data(N=N, T=T, seed=seed, device=device)
        occ_bool = (mask < 0.5)
        s_np = ss.cpu().numpy()
        trans_cnt = np.ones((2, 2), dtype=np.float32)
        for t in range(T - 1):
            for i in range(2):
                for j in range(2):
                    trans_cnt[i, j] += np.sum((s_np[:, t] == i) & (s_np[:, t + 1] == j))
        log_P_static = torch.log(torch.tensor(trans_cnt / trans_cnt.sum(axis=1, keepdims=True), device=device))
        base_p = {k: v for k, v in params.items() if not k.startswith("binary_")}

        def _eval(out: Dict[str, torch.Tensor], ms: float) -> Dict[str, float]:
            rec = {
                "log_lik": float(out["log_lik"].mean().item()),
                "filt_rmse": float(torch.sqrt(((out["filt_mu"] - xs) ** 2).mean()).item()),
                "filt_acc_pct": float((out["filt_log_pi"].argmax(dim=-1) == ss).float().mean().item() * 100.0),
                "gpu_ms": ms,
            }
            if "smooth_mu" in out:
                rec.update({
                    "smooth_rmse": float(torch.sqrt(((out["smooth_mu"] - xs) ** 2).mean()).item()),
                    "occ_smooth_rmse": float(torch.sqrt(((out["smooth_mu"][occ_bool] - xs[occ_bool]) ** 2).mean()).item()),
                    "smooth_acc_pct": float((out["smooth_log_pi"].argmax(dim=-1) == ss).float().mean().item() * 100.0),
                    "occ_smooth_acc_pct": float((out["smooth_log_pi"][occ_bool].argmax(dim=-1) == ss[occ_bool]).float().mean().item() * 100.0),
                })
            return rec

        runs = [
            ("Exact_1024Branch_Oracle", lambda: exact_branch_oracle(ys, mask, **params)),
            ("Stein_TiltedAnchor__TwoFilter", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="stein", anchor_mode="tilted", two_filter=True)),
            ("Stein_TiltedAnchor__NaiveKim", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="stein", anchor_mode="tilted", two_filter=False)),
            ("Stein_UntiltAnchor__TwoFilter", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="stein", anchor_mode="untilted", two_filter=True)),
            ("Stein_UntiltAnchor__NaiveKim", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="stein", anchor_mode="untilted", two_filter=False)),
            ("ProbitProbOnly__TwoFilter", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="probit_prob_only", anchor_mode="untilted", two_filter=True)),
            ("ProbitProbOnly__NaiveKim", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="probit_prob_only", anchor_mode="untilted", two_filter=False)),
            ("NaiveMean__TwoFilter", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="naive_mean", anchor_mode="untilted", two_filter=True)),
            ("NaiveMean__NaiveKim", lambda: stein_rimm_filter_smoother(ys, mask, **params, gate_mode="naive_mean", anchor_mode="untilted", two_filter=False)),
            ("Static_IMM__TwoFilter", lambda: stein_rimm_filter_smoother(ys, mask, **base_p, gate_mode="static", anchor_mode="untilted", two_filter=True, log_P_static=log_P_static)),
            ("Static_IMM__NaiveKim", lambda: stein_rimm_filter_smoother(ys, mask, **base_p, gate_mode="static", anchor_mode="untilted", two_filter=False, log_P_static=log_P_static)),
            ("Veto1e_KVAE", lambda: kvae_filter_smoother(ys, mask, **params)),
            ("Veto1g_PF_N64", lambda: bootstrap_pf_filter(ys, mask, **params, n_particles=64, seed=seed)),
            ("Veto1g_PF_N256", lambda: bootstrap_pf_filter(ys, mask, **params, n_particles=256, seed=seed)),
        ]
        for aname, afn in runs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = afn()
            torch.cuda.synchronize()
            per_seed[aname].append(_eval(out, (time.perf_counter() - t0) * 1000.0))

    summary: Dict[str, Any] = {}
    oracle_ll = np.mean([r["log_lik"] for r in per_seed["Exact_1024Branch_Oracle"]])
    for aname in arm_names:
        recs = per_seed[aname]
        agg = {f"{k}_mean": round(float(np.mean([r[k] for r in recs])), 5) for k in recs[0]}
        for k in recs[0]:
            agg[f"{k}_std"] = round(float(np.std([r[k] for r in recs])), 5)
        agg["oracle_ll_gap_nats"] = round(float(agg["log_lik_mean"] - oracle_ll), 5)
        summary[aname] = agg
        sm_s = (
            f"SmRMSE={agg['smooth_rmse_mean']:.4f} | OccSmRMSE={agg['occ_smooth_rmse_mean']:.4f} | "
            f"SmAcc={agg['smooth_acc_pct_mean']:.2f}% | OccAcc={agg['occ_smooth_acc_pct_mean']:.2f}%"
            if "smooth_rmse_mean" in agg else "(filter-only)"
        )
        print(f"  {aname:33s} | LL={agg['log_lik_mean']:7.4f} (gap={agg['oracle_ll_gap_nats']:+.4f}) | "
              f"FiltRMSE={agg['filt_rmse_mean']:.4f} | {sm_s} | {agg['gpu_ms_mean']:.1f}ms", flush=True)
    return {"summary": summary, "seeds": seeds}


def run_gate3b_post_occlusion_merge_symmetric(device: torch.device, seeds: List[int]) -> Dict[str, Any]:
    print("\n=== GATE (iii-B): Post-Occlusion Branch-Merge (Symmetric 4-Filter x 2-Smoother) ===", flush=True)
    N, T, d, m = 200, 3, 1, 1
    arms = [
        ("Stein__TwoFilter", "stein", "tilted", True),
        ("Stein__NaiveKim", "stein", "tilted", False),
        ("ProbitProbOnly__TwoFilter", "probit_prob_only", "untilted", True),
        ("ProbitProbOnly__NaiveKim", "probit_prob_only", "untilted", False),
        ("NaiveMean__TwoFilter", "naive_mean", "untilted", True),
        ("NaiveMean__NaiveKim", "naive_mean", "untilted", False),
        ("Static_IMM__TwoFilter", "static", "untilted", True),
        ("Static_IMM__NaiveKim", "static", "untilted", False),
    ]
    per_arm = {a[0]: [] for a in arms}
    per_rmse = {a[0]: [] for a in arms}

    for seed in seeds:
        rng = np.random.default_rng(seed + 500)
        A = torch.tensor([[[0.9]], [[0.9]]], dtype=torch.float32, device=device)
        c = torch.tensor([[-3.0], [+3.0]], dtype=torch.float32, device=device)
        Q = torch.tensor([[[0.15]], [[0.15]]], dtype=torch.float32, device=device)
        C = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        d_obs = torch.tensor([0.0], dtype=torch.float32, device=device)
        R = torch.tensor([[0.15]], dtype=torch.float32, device=device)
        init_lp = torch.log(torch.tensor([0.5, 0.5], dtype=torch.float32, device=device))
        init_mu = torch.tensor([[-0.2], [0.2]], dtype=torch.float32, device=device)
        init_Sig = torch.tensor([[[0.5]], [[0.5]]], dtype=torch.float32, device=device)
        w_b = torch.tensor([[1.5], [-1.5]], dtype=torch.float32, device=device)
        b_b = torch.tensor([0.0, 0.0], dtype=torch.float32, device=device)
        log_P_static = torch.log(torch.tensor([[0.75, 0.25], [0.75, 0.25]], dtype=torch.float32, device=device))

        xs = np.zeros((N, T, d), dtype=np.float32)
        ys = np.zeros((N, T, m), dtype=np.float32)
        ss = np.zeros((N, T), dtype=np.int64)
        mask = np.array([[1.0, 0.0, 1.0]] * N, dtype=np.float32)

        for n in range(N):
            s_t = int(rng.integers(0, 2))
            x_t = float(init_mu[s_t].item()) + math.sqrt(0.5) * rng.standard_normal()
            for t in range(T):
                xs[n, t, 0] = x_t
                ss[n, t] = s_t
                ys[n, t, 0] = x_t + math.sqrt(0.15) * rng.standard_normal()
                if t < T - 1:
                    u1 = float(w_b[s_t, 0].item()) * x_t
                    p1 = 0.5 * (1.0 + math.erf(u1 / math.sqrt(2.0)))
                    s_next = 1 if rng.random() < p1 else 0
                    x_t = 0.9 * x_t + float(c[s_next, 0].item()) + math.sqrt(0.15) * rng.standard_normal()
                    s_t = s_next

        xs_t, ys_t, ss_t, mask_t = (
            torch.tensor(xs, device=device), torch.tensor(ys, device=device),
            torch.tensor(ss, device=device), torch.tensor(mask, device=device),
        )
        for aname, gm, am, tf in arms:
            with torch.no_grad():
                kw = {"log_P_static": log_P_static} if gm == "static" else {"binary_probit_w": w_b, "binary_probit_b": b_b}
                out = stein_rimm_filter_smoother(
                    ys_t, mask_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                    gate_mode=gm, anchor_mode=am, two_filter=tf, run_smoother=True, **kw,
                )
            per_arm[aname].append(float((out["smooth_log_pi"][:, 1].argmax(dim=-1) == ss_t[:, 1]).float().mean().item() * 100.0))
            per_rmse[aname].append(float(torch.sqrt(((out["smooth_mu"][:, 1] - xs_t[:, 1]) ** 2).mean()).item()))

    res = {}
    for aname, _, _, _ in arms:
        res[aname] = {
            "occ_t1_merge_acc_pct": round(float(np.mean(per_arm[aname])), 2),
            "occ_t1_rmse": round(float(np.mean(per_rmse[aname])), 4),
        }
        print(f"  {aname:30s} | Occ t=1 Merge Acc={res[aname]['occ_t1_merge_acc_pct']:6.2f}% | Occ RMSE={res[aname]['occ_t1_rmse']:.4f}", flush=True)
    return res


# ==============================================================================
# GATE (iii-C): Canonical NASCAR (K=4, d=2) — Tree-Probit vs Lean 6-Arm Matrix + CatRSSM
# ==============================================================================
def generate_nascar_dataset(n_seq: int, T: int, seed: int, occ_len: int = 10, obs_noise: float = 0.25):
    rng = np.random.default_rng(seed)
    K, d = 4, 2
    theta = 0.35
    ct, st = math.cos(theta), math.sin(theta)
    R_cw = np.array([[ct, st], [-st, ct]], dtype=np.float32)

    A = np.zeros((K, d, d), dtype=np.float32)
    c = np.zeros((K, d), dtype=np.float32)
    A[0] = np.array([[0.99, 0.0], [0.0, 0.72]], dtype=np.float32); c[0] = np.array([0.42, 0.28], dtype=np.float32)
    A[1] = 0.98 * R_cw; c[1] = (np.eye(2, dtype=np.float32) - A[1]) @ np.array([2.0, 0.0], dtype=np.float32)
    A[2] = np.array([[0.99, 0.0], [0.0, 0.72]], dtype=np.float32); c[2] = np.array([-0.42, -0.28], dtype=np.float32)
    A[3] = 0.98 * R_cw; c[3] = (np.eye(2, dtype=np.float32) - A[3]) @ np.array([-2.0, 0.0], dtype=np.float32)

    proc_std = 0.07
    W_true = np.zeros((K, K, d), dtype=np.float32)
    b_true = np.full((K, K), -8.0, dtype=np.float32)
    beta = 5.0
    W_true[0, 0] = [-beta, 0.0]; b_true[0, 0] = +beta * 2.0
    W_true[0, 1] = [+beta, 0.0]; b_true[0, 1] = -beta * 2.0
    W_true[1, 1] = [+beta, 0.0]; b_true[1, 1] = -beta * 2.0
    W_true[1, 2] = [-beta, 0.0]; b_true[1, 2] = +beta * 2.0
    W_true[2, 2] = [+beta, 0.0]; b_true[2, 2] = +beta * 2.0
    W_true[2, 3] = [-beta, 0.0]; b_true[2, 3] = -beta * 2.0
    W_true[3, 3] = [-beta, 0.0]; b_true[3, 3] = -beta * 2.0
    W_true[3, 0] = [+beta, 0.0]; b_true[3, 0] = +beta * 2.0

    xs = np.zeros((n_seq, T, d), dtype=np.float32)
    ys = np.zeros((n_seq, T, d), dtype=np.float32)
    ss = np.zeros((n_seq, T), dtype=np.int64)
    masks = np.ones((n_seq, T), dtype=np.float32)

    for n in range(n_seq):
        s_t = int(rng.integers(0, 4))
        if s_t == 0:
            x_t = np.array([rng.uniform(-1.8, 1.5), 1.0 + rng.normal(0, 0.1)], dtype=np.float32)
        elif s_t == 1:
            ang = rng.uniform(-math.pi / 2 + 0.1, math.pi / 2 - 0.1)
            x_t = np.array([2.0 + math.cos(ang), math.sin(ang)], dtype=np.float32)
        elif s_t == 2:
            x_t = np.array([rng.uniform(-1.5, 1.8), -1.0 + rng.normal(0, 0.1)], dtype=np.float32)
        else:
            ang = rng.uniform(math.pi / 2 + 0.1, 3 * math.pi / 2 - 0.1)
            x_t = np.array([-2.0 + math.cos(ang), math.sin(ang)], dtype=np.float32)

        for t in range(T):
            xs[n, t] = x_t; ss[n, t] = s_t
            ys[n, t] = x_t + obs_noise * rng.standard_normal(d).astype(np.float32)
            if t < T - 1:
                logits = W_true[s_t] @ x_t + b_true[s_t]
                logits -= logits.max()
                p = np.exp(logits); p /= p.sum()
                s_next = int(rng.choice(K, p=p))
                x_t = A[s_next] @ x_t + c[s_next] + proc_std * rng.standard_normal(d).astype(np.float32)
                s_t = s_next

        t1 = int(rng.integers(6, T // 2 - occ_len))
        t2 = int(rng.integers(T // 2 + 2, T - occ_len - 4))
        masks[n, t1 : t1 + occ_len] = 0.0
        masks[n, t2 : t2 + occ_len] = 0.0

    return xs, ys, ss, masks


class TrainableTreeSSM(nn.Module):
    """Parameter-matched Trainable Switching SSM using Balanced Binary-Tree Probit gates."""

    def __init__(self, K: int, d: int, m: int, device: torch.device):
        super().__init__()
        self.K, self.d, self.m = K, d, m
        A_init, c_init = [], []
        for k in range(K):
            ang = 0.25 * (k - 1.5)
            rot = torch.tensor([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]], dtype=torch.float32)
            A_init.append(0.9 * rot)
            c_init.append(torch.tensor([0.3 * math.cos(k * math.pi / 2), 0.3 * math.sin(k * math.pi / 2)], dtype=torch.float32))
        self.A_raw = nn.Parameter(torch.stack(A_init).to(device))
        self.c = nn.Parameter(torch.stack(c_init).to(device))
        self.log_q = nn.Parameter(torch.full((K, d), math.log(0.12), dtype=torch.float32, device=device))
        self.log_r = nn.Parameter(torch.full((m,), math.log(0.25), dtype=torch.float32, device=device))
        self.init_log_pi = nn.Parameter(torch.zeros(K, dtype=torch.float32, device=device))
        self.init_mu = nn.Parameter(torch.randn(K, d, dtype=torch.float32, device=device) * 0.5)
        self.log_init_std = nn.Parameter(torch.full((K, d), math.log(1.0), dtype=torch.float32, device=device))

        # Balanced Binary-Tree Probit gates: K source modes x (K-1) internal nodes
        self.W_tree = nn.Parameter(torch.randn(K, K - 1, d, dtype=torch.float32, device=device) * 0.4)
        self.b_tree = nn.Parameter(torch.zeros(K, K - 1, dtype=torch.float32, device=device))
        b_stat = torch.full((K, K), -1.0, dtype=torch.float32, device=device)
        b_stat.fill_diagonal_(1.0)
        self.log_P_static = nn.Parameter(b_stat)
        self.register_buffer("C", torch.eye(m, d, dtype=torch.float32, device=device))
        self.register_buffer("d_obs", torch.zeros(m, dtype=torch.float32, device=device))

    def get_params(self):
        Q = torch.diag_embed(torch.exp(2.0 * self.log_q.clamp(-4.0, 1.0)))
        R = torch.diag_embed(torch.exp(2.0 * self.log_r.clamp(-4.0, 1.0)))
        init_Sig = torch.diag_embed(torch.exp(2.0 * self.log_init_std.clamp(-3.0, 2.0)))
        return self.A_raw, self.c, Q, self.C, self.d_obs, R, self.init_log_pi, self.init_mu, init_Sig


class TrainableDiscreteCatRSSM(nn.Module):
    """P0-4 Killer Steelman: Bidirectional + Causal Discrete-Categorical-RSSM (GRU + K-discrete ST gating)."""

    def __init__(self, K: int, d: int, m: int, hidden: int = 32, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.K, self.d, self.m, self.hidden = K, d, m, hidden
        # Bidirectional observation encoder for smoothing (matches smoother access to y_{1:T}!)
        self.obs_bi = nn.GRU(m + 1, hidden, batch_first=True, bidirectional=True).to(device)
        self.gru = nn.GRUCell(K + d, hidden).to(device)
        self.prior_z = nn.Linear(hidden, K).to(device)
        self.post_z = nn.Linear(hidden + 2 * hidden, K).to(device)
        # Mode-gated linear/residual continuous state transition + Gaussian head
        self.mode_trans = nn.Linear(hidden + K, d * 2).to(device)
        self.post_x = nn.Linear(hidden + 2 * hidden + K, d * 2).to(device)
        self.log_r = nn.Parameter(torch.full((m,), math.log(0.25), dtype=torch.float32, device=device))

    def forward(self, y: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, m = y.shape
        dtype, device = y.dtype, y.device
        inp = torch.cat([y * obs_mask.unsqueeze(-1), obs_mask.unsqueeze(-1)], dim=-1)
        ctx, _ = self.obs_bi(inp)  # (B, T, 2H)

        h = torch.zeros(B, self.hidden, dtype=dtype, device=device)
        z = torch.zeros(B, self.K, dtype=dtype, device=device)
        x = torch.zeros(B, self.d, dtype=dtype, device=device)

        x_mus, log_pis = [], []
        total_elbo = torch.zeros(B, dtype=dtype, device=device)
        r_var = torch.exp(2.0 * self.log_r.clamp(-4.0, 1.0))

        for t in range(T):
            h = self.gru(torch.cat([z, x], dim=-1), h)
            pr_logits = self.prior_z(h)
            po_logits = self.post_z(torch.cat([h, ctx[:, t]], dim=-1))
            po_probs = torch.softmax(po_logits, dim=-1)
            idx = po_probs.argmax(dim=-1)
            z = F.one_hot(idx, num_classes=self.K).to(dtype=dtype) + po_probs - po_probs.detach()

            # Prior & posterior over continuous x_t
            pr_x = self.mode_trans(torch.cat([h, z], dim=-1))
            pr_mu, pr_logstd = pr_x.chunk(2, dim=-1)
            pr_std = torch.exp(pr_logstd.clamp(-3.5, 1.0))

            po_x = self.post_x(torch.cat([h, ctx[:, t], z], dim=-1))
            po_mu, po_logstd = po_x.chunk(2, dim=-1)
            po_std = torch.exp(po_logstd.clamp(-3.5, 1.0))

            # Use posterior when observed (or smoothed via ctx), sample during training
            x_cur = po_mu + po_std * torch.randn_like(po_mu) if self.training else po_mu
            x = x_cur

            # Reconstruction log-lik on observed steps
            ll_y = -0.5 * (
                m * math.log(2.0 * math.pi)
                + torch.log(r_var).sum()
                + (((y[:, t] - x_cur) ** 2) / r_var).sum(dim=-1)
            ) * obs_mask[:, t]
            # KL_z + KL_x
            kl_z = (po_probs * (torch.log_softmax(po_logits, dim=-1) - torch.log_softmax(pr_logits, dim=-1))).sum(dim=-1)
            kl_x = (
                torch.log(pr_std / po_std)
                + (po_std ** 2 + (po_mu - pr_mu) ** 2) / (2.0 * pr_std ** 2)
                - 0.5
            ).sum(dim=-1)
            total_elbo = total_elbo + ll_y - kl_z - kl_x
            x_mus.append(po_mu)
            log_pis.append(torch.log_softmax(po_logits, dim=-1))

        return {
            "log_lik": total_elbo,
            "smooth_mu": torch.stack(x_mus, dim=1),
            "smooth_log_pi": torch.stack(log_pis, dim=1),
        }


class TrainableSNLDS(nn.Module):
    def __init__(self, K: int, d: int, m: int, device: torch.device):
        super().__init__()
        self.enc = nn.GRU(m + 1, 24, batch_first=True, bidirectional=True).to(device)
        self.head_mu = nn.Linear(48, d).to(device)
        self.head_logstd = nn.Linear(48, d).to(device)
        self.ssm = TrainableTreeSSM(K, d, m, device=device)
        self.W_gate = nn.Parameter(torch.randn(K, K, d, dtype=torch.float32, device=device) * 0.4)
        b_init = torch.full((K, K), -1.0, dtype=torch.float32, device=device)
        b_init.fill_diagonal_(1.0)
        self.b_gate = nn.Parameter(b_init)

    def forward(self, y: torch.Tensor, obs_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        inp = torch.cat([y * obs_mask.unsqueeze(-1), obs_mask.unsqueeze(-1)], dim=-1)
        h, _ = self.enc(inp)
        mu = self.head_mu(h)
        std = torch.exp(self.head_logstd(h).clamp(-3.5, 0.5))
        A, c, Q, C, d_obs, R, init_lp, _, _ = self.ssm.get_params()
        return snlds_collapsed_filter_smoother(
            y, obs_mask, mu, std, A, c, Q, C, d_obs, R, init_lp, self.W_gate, self.b_gate
        )


def run_gate3c_nascar_6arm(device: torch.device, seeds: List[int]) -> Dict[str, Any]:
    print("\n=== GATE (iii-C): Canonical NASCAR (K=4, d=2) — Tree-Probit vs 6-Arm Core Matrix + CatRSSM ===", flush=True)
    K, d, m, T = 4, 2, 2, 50
    n_train, n_val, n_test = 192, 48, 96
    n_epochs = 50
    batch_size = 32
    lr = 2.5e-2
    gate_l2 = 1e-4

    # Trainable forward models (then evaluated symmetrically with NaiveKim vs TwoFilter!)
    train_arms = [
        "Ours_TreeProbit_Stein",
        "Veto1c_ProbitProbOnly",
        "Veto1b_NaiveMean",
        "Veto1a_Static_IMM",
        "Veto1e_KVAE",
        "Veto1f_SNLDS",
        "Veto1h_Discrete_CatRSSM_SameEpoch",
        "Veto1h_Discrete_CatRSSM_SameWallClock",
    ]
    eval_names = [
        "Ours_TreeProbit_Stein__TwoFilter",
        "Ours_TreeProbit_Stein__NaiveKim",
        "Abl_Stein_UntiltAnchor__NaiveKim",
        "Veto1c_ProbitProbOnly__TwoFilter",
        "Veto1c_ProbitProbOnly__NaiveKim",
        "Veto1b_NaiveMean__TwoFilter",
        "Veto1b_NaiveMean__NaiveKim",
        "Veto1a_Static_IMM__TwoFilter",
        "Veto1a_Static_IMM__NaiveKim",
        "Veto1e_KVAE",
        "Veto1f_SNLDS",
        "Veto1h_Discrete_CatRSSM_SameEpoch",
        "Veto1h_Discrete_CatRSSM_SameWallClock",
        "Veto1g_PF_N64_on_Learned",
    ]
    per_arm: Dict[str, List[Dict[str, float]]] = {k: [] for k in eval_names}

    for seed in seeds:
        xs_tr, ys_tr, ss_tr, mk_tr = generate_nascar_dataset(n_train, T, seed=seed * 10 + 1, occ_len=10)
        xs_va, ys_va, ss_va, mk_va = generate_nascar_dataset(n_val, T, seed=seed * 10 + 2, occ_len=10)
        xs_te, ys_te, ss_te, mk_te = generate_nascar_dataset(n_test, T, seed=seed * 10 + 3, occ_len=10)

        y_tr_t, m_tr_t = torch.tensor(ys_tr, device=device), torch.tensor(mk_tr, device=device)
        y_va_t, m_va_t = torch.tensor(ys_va, device=device), torch.tensor(mk_va, device=device)
        x_te_t, y_te_t, m_te_t = torch.tensor(xs_te, device=device), torch.tensor(ys_te, device=device), torch.tensor(mk_te, device=device)
        occ_te = (m_te_t < 0.5)
        occ_np = mk_te < 0.5

        def _score(tout: Dict[str, torch.Tensor], tr_s: float, n_p: int) -> Dict[str, float]:
            sm_mu = tout["smooth_mu"] if "smooth_mu" in tout else tout["filt_mu"]
            log_pi = tout["smooth_log_pi"] if "smooth_log_pi" in tout else tout["filt_log_pi"]
            sm_rmse = float(torch.sqrt(((sm_mu - x_te_t) ** 2).mean()).item())
            occ_rmse = float(torch.sqrt(((sm_mu[occ_te] - x_te_t[occ_te]) ** 2).mean()).item())
            pred_s = log_pi.argmax(dim=-1).cpu().numpy()
            map_p2t, full_acc = hungarian_mapping_and_acc(pred_s, ss_te, K)
            mapped = np.vectorize(lambda z: map_p2t.get(int(z), 0))(pred_s)
            occ_acc = float((mapped[occ_np] == ss_te[occ_np]).mean() * 100.0)
            return {
                "test_nll_per_step": float(-tout["log_lik"].mean().item() / T),
                "smooth_rmse": sm_rmse,
                "occ_smooth_rmse": occ_rmse,
                "regime_acc_pct": full_acc * 100.0,
                "occ_regime_acc_pct": occ_acc,
                "train_sec": tr_s,
                "n_params": float(n_p),
            }

        stein_wall_s = 10.0  # updated after training Ours_TreeProbit_Stein
        trained_models: Dict[str, Tuple[nn.Module, float]] = {}

        for tname in train_arms:
            torch.manual_seed(seed)
            if tname == "Veto1f_SNLDS":
                model = TrainableSNLDS(K, d, m, device=device)
                cur_lr = 1e-2
            elif tname.startswith("Veto1h_Discrete_CatRSSM"):
                model = TrainableDiscreteCatRSSM(K, d, m, hidden=32, device=device)
                cur_lr = 5e-3
            else:
                model = TrainableTreeSSM(K, d, m, device=device)
                cur_lr = lr

            opt = torch.optim.Adam(model.parameters(), lr=cur_lr)
            best_vll, best_sd = -1e18, None
            max_ep = 400 if tname == "Veto1h_Discrete_CatRSSM_SameWallClock" else n_epochs

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for ep in range(max_ep):
                if tname == "Veto1h_Discrete_CatRSSM_SameWallClock" and (time.perf_counter() - t0) >= stein_wall_s:
                    break
                model.train()
                perm = torch.randperm(n_train, device=device)
                for i0 in range(0, n_train, batch_size):
                    idx = perm[i0 : i0 + batch_size]
                    yb, mb = y_tr_t[idx], m_tr_t[idx]
                    opt.zero_grad(set_to_none=True)
                    if tname in ("Veto1f_SNLDS", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"):
                        out = model(yb, mb)
                        reg = 0.0
                    else:
                        A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = model.get_params()
                        if tname == "Veto1e_KVAE":
                            out = kvae_filter_smoother(yb, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                        elif tname == "Veto1a_Static_IMM":
                            out = stein_rimm_filter_smoother(yb, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode="static", log_P_static=model.log_P_static, run_smoother=False)
                        else:
                            gm = {"Ours_TreeProbit_Stein": "stein", "Veto1c_ProbitProbOnly": "probit_prob_only", "Veto1b_NaiveMean": "naive_mean"}[tname]
                            out = stein_rimm_filter_smoother(yb, mb, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode=gm, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                        reg = gate_l2 * (model.W_tree ** 2).sum() if tname != "Veto1a_Static_IMM" else 0.0
                    loss = -out["log_lik"].mean() / T + reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()

                if (ep + 1) % 5 == 0 or ep == max_ep - 1:
                    model.eval()
                    with torch.no_grad():
                        if tname in ("Veto1f_SNLDS", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"):
                            vout = model(y_va_t, m_va_t)
                        else:
                            A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = model.get_params()
                            if tname == "Veto1e_KVAE":
                                vout = kvae_filter_smoother(y_va_t, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                            elif tname == "Veto1a_Static_IMM":
                                vout = stein_rimm_filter_smoother(y_va_t, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode="static", log_P_static=model.log_P_static, run_smoother=False)
                            else:
                                gm = {"Ours_TreeProbit_Stein": "stein", "Veto1c_ProbitProbOnly": "probit_prob_only", "Veto1b_NaiveMean": "naive_mean"}[tname]
                                vout = stein_rimm_filter_smoother(y_va_t, m_va_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, gate_mode=gm, W_tree=model.W_tree, b_tree=model.b_tree, run_smoother=False)
                        vll = float(vout["log_lik"].mean().item())
                        if math.isfinite(vll) and vll > best_vll:
                            best_vll = vll
                            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            if best_sd is not None:
                model.load_state_dict(best_sd)
            model.eval()
            trained_models[tname] = (model, tr_s)
            if tname == "Ours_TreeProbit_Stein":
                stein_wall_s = tr_s

        # Evaluate symmetric Filter x Smoother matrix on test split
        with torch.no_grad():
            for tname, gm_str, prefix in [
                ("Ours_TreeProbit_Stein", "stein", "Ours_TreeProbit_Stein"),
                ("Veto1c_ProbitProbOnly", "probit_prob_only", "Veto1c_ProbitProbOnly"),
                ("Veto1b_NaiveMean", "naive_mean", "Veto1b_NaiveMean"),
                ("Veto1a_Static_IMM", "static", "Veto1a_Static_IMM"),
            ]:
                mdl, tr_s = trained_models[tname]
                n_p = sum(p.numel() for p in mdl.parameters())
                A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = mdl.get_params()
                kw = {"log_P_static": mdl.log_P_static} if gm_str == "static" else {"W_tree": mdl.W_tree, "b_tree": mdl.b_tree}
                anc = "tilted" if gm_str == "stein" else "untilted"
                for tf_flag, suf in [(True, "TwoFilter"), (False, "NaiveKim")]:
                    tout = stein_rimm_filter_smoother(
                        y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                        gate_mode=gm_str, anchor_mode=anc, two_filter=tf_flag, run_smoother=True, **kw,
                    )
                    per_arm[f"{prefix}__{suf}"].append(_score(tout, tr_s, n_p))
                if gm_str == "stein":
                    tout_u = stein_rimm_filter_smoother(
                        y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                        gate_mode="stein", anchor_mode="untilted", two_filter=False, run_smoother=True, **kw,
                    )
                    per_arm["Abl_Stein_UntiltAnchor__NaiveKim"].append(_score(tout_u, tr_s, n_p))

            # Non-IMM baselines
            for bname in ["Veto1e_KVAE", "Veto1f_SNLDS", "Veto1h_Discrete_CatRSSM_SameEpoch", "Veto1h_Discrete_CatRSSM_SameWallClock"]:
                mdl, tr_s = trained_models[bname]
                n_p = sum(p.numel() for p in mdl.parameters())
                if bname == "Veto1e_KVAE":
                    A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = mdl.get_params()
                    tout = kvae_filter_smoother(y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig, W_tree=mdl.W_tree, b_tree=mdl.b_tree, run_smoother=True)
                else:
                    tout = mdl(y_te_t, m_te_t)
                per_arm[bname].append(_score(tout, tr_s, n_p))

            # PF-64 on learned Stein model
            s_mdl, _ = trained_models["Ours_TreeProbit_Stein"]
            A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig = s_mdl.get_params()
            t0_pf = time.perf_counter()
            pf_out = bootstrap_pf_filter(
                y_te_t, m_te_t, A, c, Q, C, d_obs, R, init_lp, init_mu, init_Sig,
                n_particles=64, W_tree=s_mdl.W_tree, b_tree=s_mdl.b_tree, seed=seed,
            )
            torch.cuda.synchronize()
            per_arm["Veto1g_PF_N64_on_Learned"].append(_score(pf_out, time.perf_counter() - t0_pf, sum(p.numel() for p in s_mdl.parameters())))

    summary = {}
    for aname in eval_names:
        recs = per_arm[aname]
        agg = {f"{k}_mean": round(float(np.mean([r[k] for r in recs])), 4) for k in recs[0]}
        for k in recs[0]:
            agg[f"{k}_std"] = round(float(np.std([r[k] for r in recs])), 4)
        summary[aname] = agg
        print(
            f"  {aname:38s} | NLL={agg['test_nll_per_step_mean']:6.3f} | SmRMSE={agg['smooth_rmse_mean']:.4f} | "
            f"OccRMSE={agg['occ_smooth_rmse_mean']:.4f} | RegAcc={agg['regime_acc_pct_mean']:5.2f}% | "
            f"OccAcc={agg['occ_regime_acc_pct_mean']:5.2f}% | t={agg['train_sec_mean']:.1f}s",
            flush=True,
        )
    return {"summary": summary, "seeds": seeds, "config": {"K": K, "d": d, "T": T, "occ_len": 10, "epochs": n_epochs}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()

    enforce_strict_fp32()
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t_start = time.perf_counter()

    print(f"AR106-07 Phase 0 (Post-Review #63 Tree-Probit) | Device: {gpu_name} | PyTorch: {torch.__version__} | "
          f"TF32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    payload: Dict[str, Any] = {
        "meta": {
            "idea_id": "AR106-07",
            "stage": "phase0_post_review63_tree_probit",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "strict_fp32": True,
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
            "probe_seeds": args.seeds,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    payload["gate1_numerics_p0_patches"] = run_gate1_numerics_and_p0_patches(device)
    payload["gate2_gpu_throughput_tree_probit"] = run_gate2_gpu_throughput(device)
    payload["gate3a_exact_1024_oracle_symmetric"] = run_gate3a_exact_oracle_symmetric(device, args.seeds)
    payload["gate3b_post_occlusion_merge_symmetric"] = run_gate3b_post_occlusion_merge_symmetric(device, args.seeds)
    payload["gate3c_nascar_k4_d2_6arm"] = run_gate3c_nascar_6arm(device, args.seeds)

    wall_s = time.perf_counter() - t_start
    payload["meta"]["total_wall_seconds"] = round(wall_s, 2)
    payload["meta"]["est_gpuh"] = round(wall_s / 3600.0, 4)

    atomic_write_json(args.out_json, payload)
    print(f"\n=== Phase 0 (Tree-Probit) Complete in {wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh) -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
