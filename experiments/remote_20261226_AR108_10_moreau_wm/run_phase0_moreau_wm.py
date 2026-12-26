#!/usr/bin/env python3
"""Phase 0 Hard Stop-Loss Gate for AR108-10 (MoreauWM — P0-1..P0-6 Patched v3).

Part 1: Fused CUDA fwd+bwd parity, P0-1 Painleve explosion & stiff SPD check (kappa in [50,500],
        mu in [1.2,1.5]), P0-2 4-block & 6-block wall-push chain relErr vs Veto1b & Frobenius step,
        P0-3 exact full-unroll vs Abl_Phantom1 sign-flip & free-flight gradient-leak check,
        strict nesting (Abl_ZeroLambda == B0), non-dilatancy vs Abl_AnitescuSOCP, and P0-5
        low-rank B_theta param count & strict FP32 wall-clock (pure transition & full planning step).
Part 2: Label-free coupled multi-body contact showdown across all 14 arms (8 steelmen + 5 internal
        ablations + MoreauWM) on 4-block CoupledChainWall2D and StickSlipCorner3D (+ G27 guardrail
        and blind unseen low-friction OOD split), probe_seeds=[101, 202], strict FP32.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
COMMON_DIR = REPO_ROOT / "experiments" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import tier1_harness  # noqa: E402
from contact_sandbox import (  # noqa: E402
    CoupledChainWall2D,
    StickSlipCorner3D,
    build_nblock_wall_chain_qvi,
    generate_dataset,
)
from moreau_cuda_kernel import (  # noqa: E402
    cuda_bpgs_available,
    solve_block_pgs_fused,
    solve_block_pgs_torch_ref,
)
from moreau_layers import (  # noqa: E402
    LatentWorldModel,
    MoreauContactResidual,
    project_anitescu_socp,
    solve_anitescu_socp_block,
    solve_phantom1_ablation,
)

ALL_ARMS: List[str] = [
    "B0_SmoothBackbone",
    "Veto1a_MatchedFLOP_ReLU",
    "Veto1a_MatchedFLOP_SwiGLU",
    "Veto1b_UncoupledCone_G_Eye",
    "Veto1c_OrthantLCP_NoFriction",
    "Veto1d_UnconstrainedQP_DEQ",
    "Veto1e_SpecNormFree_ReLU",
    "Veto1f_PRISM_WM_MoE",
    "Abl_AnitescuSOCP",
    "Abl_Phantom1",
    "Abl_NoNarrowBand",
    "MoreauWM",
]

PROBE_SEEDS = [101, 202]
HOLDOUT_SEEDS = [303, 404, 505, 606, 707]


def enforce_strict_fp32() -> Dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    return {
        "default_dtype": str(torch.get_default_dtype()),
        "cuda_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
    }


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U), no external dependencies."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel() > 0.5
    n_pos = int(np.sum(labels))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    while i < scores.size:
        j = i + 1
        while j < scores.size and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(np.sum(ranks[sorted_labels]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def verify_pre_flight_assertions() -> Dict[str, Any]:
    """Run tier1_harness hard assertions: zero t=0 leakage + 5-key arm parity."""
    regimes = [0.1, 0.2, 0.4, 0.8, 1.0]
    t0_reports: Dict[str, Any] = {}
    for env_name in ("coupled_chain_2d", "stick_slip_3d"):
        obs_by_regime = {}
        for mu in regimes:
            ds = generate_dataset(env_name, n_episodes=16, ep_len=4, mu_list=[mu], seed=777, history_len=4)
            obs_by_regime[f"mu_{mu:.1f}"] = ds["histories"][:, 0, :]
        t0_reports[env_name] = tier1_harness.assert_zero_t0_leakage(obs_by_regime, atol=1e-6, window_name=f"{env_name}_t0")

    parity_reports: Dict[str, Any] = {}
    for env_name, env_cls in (("coupled_chain_2d", CoupledChainWall2D), ("stick_slip_3d", StickSlipCorner3D)):
        arm_cfgs = {
            arm: {
                "action_dim": env_cls.action_dim,
                "obs_dim": env_cls.obs_dim,
                "max_steps": 32,
                "action_limit": env_cls.action_limit,
                "control_hz": env_cls.control_hz,
            }
            for arm in ALL_ARMS
        }
        parity_reports[env_name] = tier1_harness.assert_arm_parity(arm_cfgs)
    return {"t0_leakage": t0_reports, "arm_parity": parity_reports}


def _solve_frob_step_block(
    G_nn: torch.Tensor, G_tt: torch.Tensor, b_n: torch.Tensor, b_t: torch.Tensor, mu: torch.Tensor, n_iters: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Old paralyzed Frobenius step baseline for P0-2 comparison."""
    B, C = b_n.shape
    Kt = 2 * C
    frob_sq = (G_nn * G_nn).sum(dim=(1, 2)) + (G_tt * G_tt).sum(dim=(1, 2))
    # ||G||_F upper bound on spectral norm (equivalently ||L||_F^2 + eps)
    tr_val = torch.diagonal(G_nn, dim1=1, dim2=2).sum(dim=-1) + torch.diagonal(G_tt, dim1=1, dim2=2).sum(dim=-1)
    eta = (1.0 / (tr_val + 1e-8)).unsqueeze(-1)
    ln = torch.zeros_like(b_n)
    lt = torch.zeros_like(b_t)
    for _ in range(n_iters):
        wn = b_n + torch.bmm(G_nn, ln.unsqueeze(-1)).squeeze(-1)
        wt = b_t + torch.bmm(G_tt, lt.unsqueeze(-1)).squeeze(-1)
        ln = F.relu(ln - eta * wn)
        ut = (lt - eta * wt).view(B, C, 2)
        rn = torch.sqrt((ut * ut).sum(dim=-1, keepdim=True) + 1e-12)
        sc = torch.clamp((mu * ln).unsqueeze(-1) / rn, max=1.0)
        lt = torch.where((ln > 0.0).unsqueeze(-1), ut * sc, torch.zeros_like(ut)).reshape(B, Kt)
    wn = b_n + torch.bmm(G_nn, ln.unsqueeze(-1)).squeeze(-1)
    wt = b_t + torch.bmm(G_tt, lt.unsqueeze(-1)).squeeze(-1)
    ln2 = F.relu(ln - eta * wn)
    ut2 = (lt - eta * wt).view(B, C, 2)
    rn2 = torch.sqrt((ut2 * ut2).sum(dim=-1, keepdim=True) + 1e-12)
    sc2 = torch.clamp((mu * ln2).unsqueeze(-1) / rn2, max=1.0)
    lt2 = torch.where((ln2 > 0.0).unsqueeze(-1), ut2 * sc2, torch.zeros_like(ut2)).reshape(B, Kt)
    res = torch.sqrt(((ln2 - ln) ** 2).sum(dim=-1) + ((lt2 - lt) ** 2).sum(dim=-1)) / (
        torch.sqrt((ln ** 2).sum(dim=-1) + (lt ** 2).sum(dim=-1)) + 1.0
    )
    return ln, lt, res


def run_math_verification(device: torch.device) -> Dict[str, Any]:
    """Part 1: Full P0-1..P0-5 mathematical, numerical, gradient, and FP32 wall-clock audit."""
    set_all_seeds(101)
    report: Dict[str, Any] = {"cuda_bpgs_kernel_enabled": bool(cuda_bpgs_available())}

    # 1.0 Verify Fused CUDA Forward + Exact Full-Unroll Adjoint Backward against PyTorch Autograd
    B_p, C_p = 32, 6
    Kt_p = 2 * C_p
    Ln = (0.8 / math.sqrt(6)) * torch.randn(B_p, C_p, 6, device=device)
    Lt = (0.8 / math.sqrt(8)) * torch.randn(B_p, Kt_p, 8, device=device)
    G_nn_0 = torch.bmm(Ln, Ln.transpose(1, 2)) + 0.3 * torch.eye(C_p, device=device).unsqueeze(0)
    G_tt_0 = torch.bmm(Lt, Lt.transpose(1, 2)) + 0.3 * torch.eye(Kt_p, device=device).unsqueeze(0)
    b_n_0 = torch.randn(B_p, C_p, device=device) * 0.8 - 0.1
    b_t_0 = torch.randn(B_p, Kt_p, device=device) * 1.2
    mu_0 = 0.25 + 0.85 * torch.rand(B_p, C_p, device=device)
    w_loss_n = torch.randn(B_p, C_p, device=device)
    w_loss_t = torch.randn(B_p, Kt_p, device=device)

    parity_report: Dict[str, Any] = {}
    for cm in ("moreau_nondilatant", "orthant_lcp", "unconstrained_qp", "uncoupled_g_eye"):
        def _run_both(use_cuda: bool):
            gnn = G_nn_0.clone().detach().requires_grad_(True)
            gtt = G_tt_0.clone().detach().requires_grad_(True)
            bn = b_n_0.clone().detach().requires_grad_(True)
            bt = b_t_0.clone().detach().requires_grad_(True)
            mu = mu_0.clone().detach().requires_grad_(True)
            fn = solve_block_pgs_fused if use_cuda else solve_block_pgs_torch_ref
            ln, lt, res = fn(gnn, gtt, bn, bt, mu, n_iters=8, cone_mode=cm, nb_width=0.15, nb_slope=0.05)
            loss = (ln * w_loss_n).sum() + (lt * w_loss_t).sum()
            loss.backward()
            return (
                ln.detach(), lt.detach(), res.detach(),
                gnn.grad.detach() if gnn.grad is not None else torch.zeros_like(gnn),
                gtt.grad.detach() if gtt.grad is not None else torch.zeros_like(gtt),
                bn.grad.detach(), bt.grad.detach(),
                mu.grad.detach() if mu.grad is not None else torch.zeros_like(mu),
            )
        cu = _run_both(True)
        rf = _run_both(False)
        parity_report[cm] = {
            "fwd_max_lam_n_diff": float((cu[0] - rf[0]).abs().max().item()),
            "fwd_max_lam_t_diff": float((cu[1] - rf[1]).abs().max().item()),
            "fwd_max_res_diff": float((cu[2] - rf[2]).abs().max().item()),
            "bwd_max_grad_G_nn_diff": float((cu[3] - rf[3]).abs().max().item()),
            "bwd_max_grad_G_tt_diff": float((cu[4] - rf[4]).abs().max().item()),
            "bwd_max_grad_b_n_diff": float((cu[5] - rf[5]).abs().max().item()),
            "bwd_max_grad_b_t_diff": float((cu[6] - rf[6]).abs().max().item()),
            "bwd_max_grad_mu_diff": float((cu[7] - rf[7]).abs().max().item()),
        }
    report["cuda_fwd_bwd_parity"] = parity_report

    # 1A. P0-1 Painleve Explosion Counterexample & Stiff SPD Convergence (kappa in [50, 500], mu in [1.2, 1.5])
    # Construct strict SPD matrix with strong G_nt coupling (Painleve counterexample):
    # G_painleve = [[1.0, -1.35], [-1.35, 2.0]] -> det = 2.0 - 1.8225 = 0.1775 > 0 (strictly SPD!), mu=1.5
    G_pain = torch.tensor([[1.0, -1.35, 0.0], [-1.35, 2.0, 0.0], [0.0, 0.0, 2.0]], dtype=torch.float32, device=device)
    pain_eig_min = float(torch.linalg.eigvalsh(G_pain)[0].item())
    # Run coupled PGS on G_pain with b = [-0.5, -2.0, 0.0], mu = 1.5 -> Painleve blow-up!
    lam_p = torch.zeros(3, dtype=torch.float32, device=device)
    b_p = torch.tensor([-0.5, -2.0, 0.0], dtype=torch.float32, device=device)
    pain_norms = []
    for it in range(20):
        wn = b_p[0] + (G_pain[0] * lam_p).sum()
        lam_p[0] = torch.clamp(lam_p[0] - wn / G_pain[0, 0], min=0.0)
        wt1 = b_p[1] + (G_pain[1] * lam_p).sum()
        wt2 = b_p[2] + (G_pain[2] * lam_p).sum()
        u1 = lam_p[1] - wt1 / G_pain[1, 1]
        u2 = lam_p[2] - wt2 / G_pain[2, 2]
        rn = torch.sqrt(u1 * u1 + u2 * u2 + 1e-12)
        sc = torch.clamp((1.5 * lam_p[0]) / rn, max=1.0)
        lam_p[1] = u1 * sc
        lam_p[2] = u2 * sc
        if it in (0, 4, 9, 19):
            pain_norms.append(float(torch.linalg.norm(lam_p).item()))

    # Test 256 random stiff block-decoupled SPD matrices at kappa in [50, 500], mu in [1.2, 1.5]
    B_st, C_st = 256, 8
    Kt_st = 16
    # Generate random orthogonal eigenbases with exact target kappa in [50, 500]
    kappas = torch.exp(torch.empty(B_st, device=device).uniform_(math.log(50.0), math.log(500.0)))
    Qn, _ = torch.linalg.qr(torch.randn(B_st, C_st, C_st, device=device))
    Qt, _ = torch.linalg.qr(torch.randn(B_st, Kt_st, Kt_st, device=device))
    ev_n = torch.exp(torch.linspace(0.0, 1.0, C_st, device=device).unsqueeze(0) * torch.log(kappas).unsqueeze(1))
    ev_t = torch.exp(torch.linspace(0.0, 1.0, Kt_st, device=device).unsqueeze(0) * torch.log(kappas).unsqueeze(1))
    G_nn_st = torch.bmm(Qn * ev_n.unsqueeze(1), Qn.transpose(1, 2))
    G_tt_st = torch.bmm(Qt * ev_t.unsqueeze(1), Qt.transpose(1, 2))
    b_n_st = torch.randn(B_st, C_st, device=device) * 2.0 - 0.5
    b_t_st = torch.randn(B_st, Kt_st, device=device) * 3.0
    mu_st = torch.empty(B_st, C_st, device=device).uniform_(1.2, 1.5)
    stiff_res = {}
    with torch.no_grad():
        for T in (8, 12, 16):
            ln_s, lt_s, r_s = solve_block_pgs_fused(
                G_nn_st, G_tt_st, b_n_st, b_t_st, mu_st, n_iters=T, cone_mode="moreau_nondilatant"
            )
            finite_all = bool(torch.isfinite(ln_s).all() and torch.isfinite(lt_s).all())
            stiff_res[f"T{T}"] = {
                "finite_rate": 1.0 if finite_all else 0.0,
                "res_mean": float(r_s.mean().item()),
                "res_p95": float(torch.quantile(r_s, 0.95).item()),
                "max_norm": float(torch.sqrt((ln_s**2).sum(-1) + (lt_s**2).sum(-1)).max().item()),
            }
    report["p0_1_painleve_and_stiff_spd"] = {
        "coupled_G_nt_counterexample_eig_min": pain_eig_min,
        "coupled_G_nt_painleve_norm_trajectory_t1_5_10_20": pain_norms,
        "block_decoupled_stiff_kappa_50_500_mu_12_15": stiff_res,
    }

    # 1B. P0-2 Exact 4-Block & 6-Block Wall-Push Chain Solver Benchmark (relErr vs Veto1b & Frob step)
    chain_report: Dict[str, Any] = {}
    for nb in (4, 6):
        qvi = build_nblock_wall_chain_qvi(n_blocks=nb, mu=0.6)
        gnn = torch.tensor(qvi["G_nn"], device=device).unsqueeze(0)
        gtt = torch.tensor(qvi["G_tt"], device=device).unsqueeze(0)
        bn = torch.tensor(qvi["b_n"], device=device).unsqueeze(0)
        bt = torch.tensor(qvi["b_t"], device=device).unsqueeze(0)
        mu_c = torch.tensor(qvi["mu"], device=device).unsqueeze(0)
        gt_vec = torch.cat([
            torch.tensor(qvi["lam_n_exact"], device=device),
            torch.tensor(qvi["lam_t_exact"], device=device),
        ])
        gt_norm = float(torch.linalg.norm(gt_vec).item())

        def _rel_err(ln_t: torch.Tensor, lt_t: torch.Tensor) -> float:
            pred = torch.cat([ln_t[0], lt_t[0]])
            return float(torch.linalg.norm(pred - gt_vec).item() / max(gt_norm, 1e-12))

        with torch.no_grad():
            ln_g1, lt_g1, _ = solve_block_pgs_fused(gnn, gtt, bn, bt, mu_c, n_iters=1, cone_mode="uncoupled_g_eye")
            ln_fr8, lt_fr8, res_fr8 = _solve_frob_step_block(gnn, gtt, bn, bt, mu_c, n_iters=8)
            ln_fr16, lt_fr16, res_fr16 = _solve_frob_step_block(gnn, gtt, bn, bt, mu_c, n_iters=16)
            row = {
                "kappa_G_nn": float((torch.linalg.eigvalsh(gnn[0])[-1] / torch.linalg.eigvalsh(gnn[0])[0]).item()),
                "veto1b_G_eye_rel_err_pct": 100.0 * _rel_err(ln_g1, lt_g1),
                "frob_step_T8_rel_err_pct": 100.0 * _rel_err(ln_fr8, lt_fr8),
                "frob_step_T8_fp_res": float(res_fr8[0].item()),
                "frob_step_T16_rel_err_pct": 100.0 * _rel_err(ln_fr16, lt_fr16),
                "frob_step_T16_fp_res": float(res_fr16[0].item()),
            }
            for T in (8, 12, 16):
                ln_p, lt_p, res_p = solve_block_pgs_fused(gnn, gtt, bn, bt, mu_c, n_iters=T, cone_mode="moreau_nondilatant")
                row[f"block_pgs_T{T}_rel_err_pct"] = 100.0 * _rel_err(ln_p, lt_p)
                row[f"block_pgs_T{T}_fp_res"] = float(res_p[0].item())
        chain_report[f"{nb}_block_wall_chain"] = row
    report["p0_2_nblock_chain_benchmark"] = chain_report

    # 1C. P0-3 Exact Full-Unroll vs Abl_Phantom1 Sign-Flip & Free-Flight Gradient Leak Audit
    # (1) Coupled sliding sign-flip check (mu=0.8, 64 random coupled cases)
    B_g, C_g = 64, 8
    Kt_g = 16
    Ln_g = (1.1 / math.sqrt(6)) * torch.randn(B_g, C_g, 6, device=device)
    Lt_g = (1.1 / math.sqrt(8)) * torch.randn(B_g, Kt_g, 8, device=device)
    Gnn_g = torch.bmm(Ln_g, Ln_g.transpose(1, 2)) + 0.15 * torch.eye(C_g, device=device).unsqueeze(0)
    Gtt_g = torch.bmm(Lt_g, Lt_g.transpose(1, 2)) + 0.15 * torch.eye(Kt_g, device=device).unsqueeze(0)
    bn_g = torch.empty(B_g, C_g, device=device).uniform_(-2.0, -0.3)
    bt_g = torch.randn(B_g, Kt_g, device=device) * 2.5
    mu_g = torch.full((B_g, C_g), 0.8, device=device)
    tgt_n = torch.randn(B_g, C_g, device=device)
    tgt_t = torch.randn(B_g, Kt_g, device=device)

    def _sample_grads_bn(mode_str: str):
        gnn = Gnn_g.clone().detach().requires_grad_(True)
        gtt = Gtt_g.clone().detach().requires_grad_(True)
        bn = bn_g.clone().detach().requires_grad_(True)
        bt = bt_g.clone().detach().requires_grad_(True)
        mu = mu_g.clone().detach().requires_grad_(True)
        if mode_str == "exact_unroll_T12":
            ln, lt, _ = solve_block_pgs_fused(gnn, gtt, bn, bt, mu, n_iters=12, cone_mode="moreau_nondilatant")
        elif mode_str == "exact_unroll_T16":
            ln, lt, _ = solve_block_pgs_fused(gnn, gtt, bn, bt, mu, n_iters=16, cone_mode="moreau_nondilatant")
        elif mode_str == "phantom1":
            ln, lt, _ = solve_phantom1_ablation(gnn, gtt, bn, bt, mu, n_iters=12)
        loss = 0.5 * ((ln - tgt_n) ** 2).sum() + 0.5 * ((lt - tgt_t) ** 2).sum()
        loss.backward()
        return bn.grad.detach(), bt.grad.detach()

    g_exact16_n, g_exact16_t = _sample_grads_bn("exact_unroll_T16")
    g_exact12_n, g_exact12_t = _sample_grads_bn("exact_unroll_T12")
    g_ph1_n, g_ph1_t = _sample_grads_bn("phantom1")

    def _per_sample_cos(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, float]:
        dot = (a * b).sum(dim=-1)
        na = torch.linalg.norm(a, dim=-1).clamp(min=1e-12)
        nb = torch.linalg.norm(b, dim=-1).clamp(min=1e-12)
        c = dot / (na * nb)
        return float(c.mean().item()), float(c.min().item()), float((c < 0.0).float().mean().item())

    # (2) Pure free-flight gradient leak check (u_n < -0.5, random tangential loss gradient -> grad_b_n MUST be 0.0!)
    bn_ff = torch.full((32, C_g), 1.5, device=device, requires_grad=True)  # u_n << -0.15
    bt_ff = torch.randn(32, Kt_g, device=device, requires_grad=True)
    mu_ff = torch.full((32, C_g), 0.8, device=device, requires_grad=True)
    gnn_ff = Gnn_g[:32].clone().detach().requires_grad_(True)
    gtt_ff = Gtt_g[:32].clone().detach().requires_grad_(True)
    ln_ff, lt_ff, _ = solve_block_pgs_fused(gnn_ff, gtt_ff, bn_ff, bt_ff, mu_ff, n_iters=12, nb_width=0.15, nb_slope=0.05)
    # Apply large random gradient ONLY on tangential output + normal output
    loss_ff = (lt_ff * torch.randn_like(lt_ff)).sum() + (ln_ff * torch.randn_like(ln_ff)).sum()
    loss_ff.backward()
    ff_grad_bn_max = float(bn_ff.grad.abs().max().item())
    ff_grad_bt_max = float(bt_ff.grad.abs().max().item())

    # (3) Near-boundary narrow-band wake-up check (u_n in [-0.08, -0.02], loss on lam_n ONLY -> nonzero wake-up grad!)
    bn_nb = torch.full((32, C_g), 0.05, device=device, requires_grad=True)  # u_n ~ -0.05 in [-0.15, 0]
    bt_nb = torch.randn(32, Kt_g, device=device, requires_grad=True)
    mu_nb = torch.full((32, C_g), 0.8, device=device, requires_grad=True)
    gnn_nb = torch.eye(C_g, device=device).unsqueeze(0).repeat(32, 1, 1).requires_grad_(True)
    gtt_nb = torch.eye(Kt_g, device=device).unsqueeze(0).repeat(32, 1, 1).requires_grad_(True)
    ln_nb, lt_nb, _ = solve_block_pgs_fused(gnn_nb, gtt_nb, bn_nb, bt_nb, mu_nb, n_iters=8, nb_width=0.15, nb_slope=0.05)
    # First check tangential-only loss on narrow-band inactive cone -> MUST STILL BE ZERO (P0-3 severed path!)
    loss_nb_tang_only = (lt_nb * torch.randn_like(lt_nb)).sum()
    g_bn_from_tang = torch.autograd.grad(loss_nb_tang_only, bn_nb, retain_graph=True)[0]
    loss_nb_norm = (ln_nb * torch.ones_like(ln_nb)).sum()
    g_bn_from_norm = torch.autograd.grad(loss_nb_norm, bn_nb)[0]

    e12_mean, e12_min, e12_flip = _per_sample_cos(g_exact12_n, g_exact16_n)
    ph_mean, ph_min, ph_flip = _per_sample_cos(g_ph1_n, g_exact16_n)
    report["p0_3_gradient_audit"] = {
        "exact_unroll_T12_vs_T16_cos_mean": e12_mean,
        "exact_unroll_T12_vs_T16_cos_min": e12_min,
        "exact_unroll_T12_vs_T16_sign_flip_rate": e12_flip,
        "abl_phantom1_vs_T16_cos_mean": ph_mean,
        "abl_phantom1_vs_T16_cos_min": ph_min,
        "abl_phantom1_vs_T16_sign_flip_rate": ph_flip,
        "free_flight_deep_max_abs_grad_bn": ff_grad_bn_max,
        "free_flight_deep_max_abs_grad_bt": ff_grad_bt_max,
        "narrow_band_tangential_to_normal_leak_max_abs": float(g_bn_from_tang.abs().max().item()),
        "narrow_band_normal_wakeup_grad_abs_mean": float(g_bn_from_norm.abs().mean().item()),
    }

    # 1D. Strict Nesting (Abl_ZeroLambda == B0) & Non-Dilatancy (MoreauWM vs Abl_AnitescuSOCP)
    b0 = LatentWorldModel(obs_dim=16, action_dim=2, history_len=4, arm_name="B0_SmoothBackbone").to(device).eval()
    z_in = torch.randn(64, 128, device=device)
    a_in = torch.randn(64, 2, device=device)
    m_nest = LatentWorldModel(obs_dim=16, action_dim=2, history_len=4, arm_name="Abl_ZeroLambda").to(device).eval()
    m_nest.f_free = copy.deepcopy(b0.f_free)
    with torch.no_grad():
        z_b0, _ = b0.step(z_in, a_in)
        z_zl, _ = m_nest.step(z_in, a_in)
        nest_max_diff = float((z_b0 - z_zl).abs().max().item())

    m_full = LatentWorldModel(obs_dim=16, action_dim=2, history_len=4, arm_name="MoreauWM").to(device).eval()
    with torch.no_grad():
        m_full.residual.qvi_proj.weight[:8].zero_()
        m_full.residual.qvi_proj.bias[:8].fill_(5.0)
        z_free_ref = m_full.f_free(z_in, a_in)
        z_ff, info_ff = m_full.step(z_in, a_in)
        ff_max_diff = float((z_ff - z_free_ref).abs().max().item())
        ff_max_lam = float(info_ff["lam"].abs().max().item())
    report["strict_nesting"] = {
        "abl_zero_lambda_vs_b0_max_abs_diff": nest_max_diff,
        "free_flight_moreau_vs_f_free_max_abs_diff": ff_max_diff,
        "free_flight_max_abs_lambda": ff_max_lam,
        "nesting_ok": bool(nest_max_diff < 1e-5 and ff_max_diff < 1e-5 and ff_max_lam == 0.0),
    }

    dilatancy_rows: Dict[str, Any] = {}
    gnn_1 = torch.ones((1, 1, 1), dtype=torch.float32, device=device)
    gtt_1 = torch.eye(2, dtype=torch.float32, device=device).unsqueeze(0)
    bn_1 = torch.tensor([[-1.0]], dtype=torch.float32, device=device)
    bt_1 = torch.tensor([[-2.5, 0.0]], dtype=torch.float32, device=device)
    with torch.no_grad():
        for mu_val in (0.1, 0.3, 0.6, 1.0):
            mu_t = torch.tensor([[mu_val]], dtype=torch.float32, device=device)
            ln_m, lt_m, _ = solve_block_pgs_fused(gnn_1, gtt_1, bn_1, bt_1, mu_t, n_iters=16, cone_mode="moreau_nondilatant")
            ln_a, lt_a, _ = solve_anitescu_socp_block(gnn_1, gtt_1, bn_1, bt_1, mu_t, n_iters=64, nb_width=0.0, nb_slope=0.0)
            wn_m = float((ln_m + bn_1)[0, 0].item())
            wn_a = float((ln_a + bn_1)[0, 0].item())
            dilatancy_rows[f"mu_{mu_val:.1f}"] = {
                "moreau_abs_w_n": abs(wn_m),
                "anitescu_w_n": wn_a,
                "anitescu_lam_n": float(ln_a[0, 0].item()),
            }
    report["non_dilatancy_vs_anitescu"] = dilatancy_rows

    # 1E. P0-5 Low-Rank B_theta Parameter Audit & Strict FP32 Wall-Clock (Transition & Full Planning Step)
    b_theta_params = {}
    for label, d_lat, h_hid in (("sandbox_D128", 128, 256), ("tdmpc2_D512", 512, 1024), ("dreamer_D1024", 1024, 1024)):
        head = MoreauContactResidual(latent_dim=d_lat, hidden_dim=h_hid, num_contacts=8, mod_rank=16)
        b_only = sum(p.numel() for p in (head.V.weight, head.U.weight, head.W0.weight))
        b_theta_params[label] = {
            "B_theta_lowrank_r16_params": int(b_only),
            "full_moreau_head_params": int(sum(p.numel() for p in head.parameters())),
        }
    report["p0_5_param_budget"] = b_theta_params

    wallclock_report: Dict[str, Any] = {}
    bench_arms = [
        "B0_SmoothBackbone",
        "MoreauWM",
        "Abl_Phantom1",
        "Veto1a_MatchedFLOP_ReLU",
        "Veto1a_MatchedFLOP_SwiGLU",
        "Veto1b_UncoupledCone_G_Eye",
        "Veto1c_OrthantLCP_NoFriction",
        "Veto1f_PRISM_WM_MoE",
        "Abl_AnitescuSOCP",
    ]
    for scale_name, batch_sz, ldim, hdim, n_hlayers, roll_h, n_iters_b in (
        ("sandbox_d128_H256_L2_B256_T12", 256, 128, 256, 2, 15, 12),
        ("worldmodel_d512_H1024_L4_B512_T8", 512, 512, 1024, 4, 15, 8),
        ("worldmodel_d512_H1024_L4_B512_T12", 512, 512, 1024, 4, 15, 12),
    ):
        models = {
            arm: LatentWorldModel(
                obs_dim=16, action_dim=2, history_len=4, arm_name=arm,
                latent_dim=ldim, hidden_dim=hdim, num_hidden_layers=n_hlayers,
                num_contacts=8, n_iters=n_iters_b,
            ).to(device).eval()
            for arm in bench_arms
        }
        # Simulate realistic full CEM/MPPI planning step: backbone rollout + value/reward MLP head
        val_head = torch.nn.Sequential(
            torch.nn.Linear(ldim, hdim), torch.nn.LayerNorm(hdim), torch.nn.SiLU(),
            torch.nn.Linear(hdim, hdim), torch.nn.LayerNorm(hdim), torch.nn.SiLU(),
            torch.nn.Linear(hdim, 2),
        ).to(device).eval()

        z0 = torch.randn(batch_sz, ldim, device=device)
        acts = torch.randn(roll_h, batch_sz, 2, device=device)

        def _time_infer(m, include_plan_head: bool, n_reps: int = 30) -> float:
            with torch.no_grad():
                for _ in range(6):
                    z = z0
                    for t in range(roll_h):
                        z, _ = m.step(z, acts[t])
                        if include_plan_head:
                            _ = val_head(z)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n_reps):
                    z = z0
                    for t in range(roll_h):
                        z, _ = m.step(z, acts[t])
                        if include_plan_head:
                            _ = val_head(z)
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) * 1000.0 / n_reps

        def _time_train(m, h_tr: int = 8, n_reps: int = 15) -> float:
            m.train()
            for _ in range(4):
                z = z0
                loss = 0.0
                for t in range(h_tr):
                    z, _ = m.step(z, acts[t])
                    loss = loss + z.pow(2).mean()
                loss.backward()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_reps):
                z = z0
                loss = 0.0
                for t in range(h_tr):
                    z, _ = m.step(z, acts[t])
                    loss = loss + z.pow(2).mean()
                loss.backward()
                m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            m.eval()
            return (time.perf_counter() - t0) * 1000.0 / n_reps

        trans_t = {arm: [] for arm in bench_arms}
        plan_t = {arm: [] for arm in bench_arms}
        for _ in range(3):
            for arm in bench_arms:
                trans_t[arm].append(_time_infer(models[arm], include_plan_head=False))
                plan_t[arm].append(_time_infer(models[arm], include_plan_head=True))
        train_t = {arm: _time_train(models[arm]) for arm in bench_arms}

        b0_tr = float(np.median(trans_t["B0_SmoothBackbone"]))
        b0_pl = float(np.median(plan_t["B0_SmoothBackbone"]))
        b0_fw = float(train_t["B0_SmoothBackbone"])

        scale_rows: Dict[str, Any] = {}
        for arm in bench_arms:
            mt = float(np.median(trans_t[arm]))
            mp = float(np.median(plan_t[arm]))
            mf = float(train_t[arm])
            scale_rows[arm] = {
                "params": models[arm].count_parameters(),
                "transition_roll15_ms": mt,
                "transition_ratio_vs_b0": mt / b0_tr,
                "planning_step_roll15_ms": mp,
                "planning_ratio_vs_b0": mp / b0_pl,
                "train_H8_fwdbwd_ms": mf,
                "train_ratio_vs_b0": mf / b0_fw,
            }
        wallclock_report[scale_name] = scale_rows
    report["p0_5_wallclock_fp32"] = wallclock_report
    return report


def train_and_eval_arm(
    arm_name: str,
    env_name: str,
    train_ds: Dict[str, np.ndarray],
    id_test_ds: Dict[str, np.ndarray],
    ood_test_ds: Dict[str, np.ndarray],
    ff_test_ds: Dict[str, np.ndarray] | None,
    seed: int,
    device: torch.device,
    train_steps: int = 800,
    batch_size: int = 512,
    h_train: int = 8,
    lr: float = 2.5e-3,
) -> Dict[str, Any]:
    """Train one world-model arm strictly label-free and evaluate all metrics on held-out sets."""
    set_all_seeds(seed)
    obs_dim = int(train_ds["states"].shape[-1])
    action_dim = int(train_ds["actions"].shape[-1])
    history_len = 4
    n_train_ep, ep_len_plus1, _ = train_ds["states"].shape
    ep_len = ep_len_plus1 - 1

    s_mean = torch.tensor(train_ds["states"].mean(axis=(0, 1)), dtype=torch.float32, device=device)
    s_std = torch.tensor(train_ds["states"].std(axis=(0, 1)) + 1e-4, dtype=torch.float32, device=device)
    h_mean = torch.tensor(train_ds["histories"].mean(axis=(0, 1)), dtype=torch.float32, device=device)
    h_std = torch.tensor(train_ds["histories"].std(axis=(0, 1)) + 1e-4, dtype=torch.float32, device=device)

    tr_states = (torch.tensor(train_ds["states"], dtype=torch.float32, device=device) - s_mean) / s_std
    tr_hist = (torch.tensor(train_ds["histories"], dtype=torch.float32, device=device) - h_mean) / h_std
    tr_actions = torch.tensor(train_ds["actions"], dtype=torch.float32, device=device)

    model = LatentWorldModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        history_len=history_len,
        arm_name=arm_name,
        latent_dim=128,
        hidden_dim=256,
        num_contacts=8,
        n_iters=12,
    ).to(device)
    n_params = model.count_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps, eta_min=lr * 0.05)

    is_conic = arm_name in (
        "MoreauWM",
        "Veto1b_UncoupledCone_G_Eye",
        "Veto1c_OrthantLCP_NoFriction",
        "Abl_AnitescuSOCP",
        "Abl_Phantom1",
        "Abl_NoNarrowBand",
        "Abl_SpecNormFree_Moreau",
    )
    gammas = [0.95 ** k for k in range(h_train)]
    gamma_sum = sum(gammas)
    max_t0 = ep_len - h_train

    t_train_start = time.perf_counter()
    model.train()
    rng_tr = torch.Generator(device=device)
    rng_tr.manual_seed(seed * 1009 + 17)

    for _step in range(train_steps):
        ep_idx = torch.randint(0, n_train_ep, (batch_size,), generator=rng_tr, device=device)
        t0_idx = torch.randint(0, max_t0 + 1, (batch_size,), generator=rng_tr, device=device)

        h0 = tr_hist[ep_idx, t0_idx]
        s0 = tr_states[ep_idx, t0_idx]
        z = model.encode(h0)
        loss_recon = F.mse_loss(model.decode(z), s0)

        loss_roll = torch.zeros((), dtype=torch.float32, device=device)
        loss_lat = torch.zeros((), dtype=torch.float32, device=device)
        loss_aux = torch.zeros((), dtype=torch.float32, device=device)

        model.begin_rollout()
        for k in range(h_train):
            tk = t0_idx + k
            ak = tr_actions[ep_idx, tk]
            sk1 = tr_states[ep_idx, tk + 1]
            hk1 = tr_hist[ep_idx, tk + 1]

            z, info = model.step(z, ak)
            pred_sk1 = model.decode(z)
            w_k = gammas[k] / gamma_sum
            loss_roll = loss_roll + w_k * F.mse_loss(pred_sk1, sk1)
            with torch.no_grad():
                z_tgt = model.encode(hk1)
            loss_lat = loss_lat + w_k * F.mse_loss(z, z_tgt)

            if is_conic:
                # P0-4: Label-free least-impulse + fixed duty-cycle cap (tanh(20*lam_n) == 0 at lam_n==0!)
                lam_n = info["lam_n"]
                soft_act = torch.tanh(20.0 * lam_n).mean()
                duty_pen = F.relu(soft_act - 0.45) ** 2
                loss_aux = loss_aux + w_k * (2e-4 * info["lam"].abs().mean() + 0.05 * duty_pen)
            if "orth_loss" in info:
                loss_aux = loss_aux + w_k * 1e-2 * info["orth_loss"]

        total_loss = loss_roll + 0.5 * loss_recon + 0.1 * loss_lat + loss_aux
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        model.end_rollout()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    torch.cuda.synchronize()
    train_wall_s = time.perf_counter() - t_train_start

    # ---------------- Post-Hoc Evaluation (Zero Label Leakage) ----------------
    model.eval()
    v_slice = slice(obs_dim // 2, obs_dim)

    def _eval_split(ds: Dict[str, np.ndarray], horizons: Tuple[int, ...] = (1, 5, 15)) -> Dict[str, Any]:
        states_raw = torch.tensor(ds["states"], dtype=torch.float32, device=device)
        hist_norm = (torch.tensor(ds["histories"], dtype=torch.float32, device=device) - h_mean) / h_std
        acts = torch.tensor(ds["actions"], dtype=torch.float32, device=device)
        T_ep = states_raw.shape[1] - 1
        t_start = 4

        with torch.no_grad():
            h_flat = hist_norm[:, t_start:T_ep, :].reshape(-1, hist_norm.shape[-1])
            a_flat = acts[:, t_start:T_ep, :].reshape(-1, action_dim)
            s_next_gt = states_raw[:, t_start + 1 : T_ep + 1, :].reshape(-1, obs_dim)

            z_cur = model.encode(h_flat)
            z_nxt, info = model.step(z_cur, a_flat)
            s_next_pred = model.decode(z_nxt) * s_std + s_mean

            v_err_sq = ((s_next_pred[:, v_slice] - s_next_gt[:, v_slice]) ** 2).mean(dim=-1).cpu().numpy()
            v_err_l2 = torch.linalg.norm(s_next_pred[:, v_slice] - s_next_gt[:, v_slice], dim=-1).cpu().numpy()
            s_err_sq = ((s_next_pred - s_next_gt) ** 2).mean(dim=-1).cpu().numpy()

            lam = info["lam"]
            lam_n = info["lam_n"]
            fp_res = info["fp_res"].cpu().numpy()
            lam_norm = torch.linalg.norm(lam, dim=-1).cpu().numpy()

            if is_conic:
                active_rate = float((lam_n > 1e-5).float().mean().item())
            else:
                active_rate = float("nan")

        is_c = ds["is_contact"][:, t_start:T_ep].reshape(-1) > 0.5
        is_mc = ds["is_multicontact"][:, t_start:T_ep].reshape(-1) > 0.5
        is_ps = ds["is_pure_sliding"][:, t_start:T_ep].reshape(-1) > 0.5
        is_ff = ds["is_free_flight"][:, t_start:T_ep].reshape(-1) > 0.5

        out: Dict[str, Any] = {
            "step1_state_mse": float(s_err_sq.mean()),
            "step1_vel_rmse_all": float(np.sqrt(v_err_sq.mean())),
            "contact_impulse_vel_l2": float(v_err_l2[is_c].mean()) if is_c.any() else float("nan"),
            "contact_impulse_vel_mse": float(v_err_sq[is_c].mean()) if is_c.any() else float("nan"),
            "multicontact_impulse_vel_l2": float(v_err_l2[is_mc].mean()) if is_mc.any() else float("nan"),
            "free_flight_vel_mse": float(v_err_sq[is_ff].mean()) if is_ff.any() else float("nan"),
            "n_contact_frames": int(is_c.sum()),
            "n_multicontact_frames": int(is_mc.sum()),
            "n_free_flight_frames": int(is_ff.sum()),
            "fp_res_mean": float(fp_res.mean()),
            "fp_res_p95": float(np.percentile(fp_res, 95)),
            "cone_active_rate": active_rate,
            "cone_active_in_ff": float((lam_n.cpu().numpy()[is_ff] > 1e-5).mean()) if (is_conic and is_ff.any()) else float("nan"),
            "unsupervised_contact_auroc": compute_auroc(lam_norm, is_c.astype(np.float64)),
        }

        if env_name == "stick_slip_3d" and is_ps.any():
            pred_vz = s_next_pred[:, 5].cpu().numpy()[is_ps]
            gt_vz = s_next_gt[:, 5].cpu().numpy()[is_ps]
            out["sliding_dilatancy_abs_vz"] = float(np.abs(pred_vz - gt_vz).mean())
            out["sliding_dilatancy_signed_vz"] = float((pred_vz - gt_vz).mean())
            out["n_pure_sliding_frames"] = int(is_ps.sum())

        max_h = max(horizons)
        with torch.no_grad():
            z_r = model.encode(hist_norm[:, t_start, :])
            per_h_state_mse = {}
            per_h_vel_mse = {}
            for h in range(1, max_h + 1):
                z_r, _ = model.step(z_r, acts[:, t_start + h - 1, :])
                if h in horizons:
                    s_pred_h = model.decode(z_r) * s_std + s_mean
                    s_gt_h = states_raw[:, t_start + h, :]
                    per_h_state_mse[f"H{h}"] = float(((s_pred_h - s_gt_h) ** 2).mean().item())
                    per_h_vel_mse[f"H{h}"] = float(((s_pred_h[:, v_slice] - s_gt_h[:, v_slice]) ** 2).mean().item())
        out["rollout_state_mse"] = per_h_state_mse
        out["rollout_vel_mse"] = per_h_vel_mse
        return out

    result: Dict[str, Any] = {
        "arm": arm_name,
        "env": env_name,
        "seed": seed,
        "params": n_params,
        "train_wall_s": train_wall_s,
        "id_test": _eval_split(id_test_ds, horizons=(1, 5, 15)),
        "ood_low_mu_test": _eval_split(ood_test_ds, horizons=(1, 5, 15)),
    }
    if ff_test_ds is not None:
        result["free_flight_guardrail"] = _eval_split(ff_test_ds, horizons=(1, 5, 15))
    return result


def aggregate_showdown(raw_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for env_name in ("coupled_chain_2d", "stick_slip_3d"):
        env_arms: Dict[str, Any] = {}
        for arm in ALL_ARMS:
            runs = [r for r in raw_runs if r["env"] == env_name and r["arm"] == arm]
            if not runs:
                continue

            def _ms(vals: List[float]) -> Dict[str, float]:
                arr = np.asarray([v for v in vals if not (isinstance(v, float) and math.isnan(v))], dtype=np.float64)
                return {"mean": float(arr.mean()), "std": float(arr.std())} if arr.size else {"mean": float("nan"), "std": float("nan")}

            entry: Dict[str, Any] = {
                "params": runs[0]["params"],
                "train_wall_s": _ms([r["train_wall_s"] for r in runs]),
                "id_contact_vel_l2": _ms([r["id_test"]["contact_impulse_vel_l2"] for r in runs]),
                "id_multicontact_vel_l2": _ms([r["id_test"]["multicontact_impulse_vel_l2"] for r in runs]),
                "id_H1_state_mse": _ms([r["id_test"]["rollout_state_mse"]["H1"] for r in runs]),
                "id_H5_state_mse": _ms([r["id_test"]["rollout_state_mse"]["H5"] for r in runs]),
                "id_H15_state_mse": _ms([r["id_test"]["rollout_state_mse"]["H15"] for r in runs]),
                "ood_contact_vel_l2": _ms([r["ood_low_mu_test"]["contact_impulse_vel_l2"] for r in runs]),
                "ood_H15_state_mse": _ms([r["ood_low_mu_test"]["rollout_state_mse"]["H15"] for r in runs]),
                "fp_res_mean": _ms([r["id_test"]["fp_res_mean"] for r in runs]),
                "fp_res_p95": _ms([r["id_test"]["fp_res_p95"] for r in runs]),
                "cone_active_rate": _ms([r["id_test"]["cone_active_rate"] for r in runs]),
                "cone_active_in_ff": _ms([r["id_test"]["cone_active_in_ff"] for r in runs]),
                "unsupervised_contact_auroc": _ms([r["id_test"]["unsupervised_contact_auroc"] for r in runs]),
            }
            if env_name == "stick_slip_3d":
                entry["sliding_dilatancy_abs_vz"] = _ms([r["id_test"].get("sliding_dilatancy_abs_vz", float("nan")) for r in runs])
                entry["sliding_dilatancy_signed_vz"] = _ms([r["id_test"].get("sliding_dilatancy_signed_vz", float("nan")) for r in runs])
                entry["free_flight_H15_state_mse"] = _ms([r["free_flight_guardrail"]["rollout_state_mse"]["H15"] for r in runs])
                entry["free_flight_step1_mse"] = _ms([r["free_flight_guardrail"]["step1_state_mse"] for r in runs])
            env_arms[arm] = entry

        mw = env_arms["MoreauWM"]
        comparisons: Dict[str, Any] = {}
        for base_arm in [a for a in ALL_ARMS if a != "MoreauWM"]:
            ba = env_arms[base_arm]
            comparisons[base_arm] = {
                "contact_vel_l2_cut_pct": 100.0 * (ba["id_contact_vel_l2"]["mean"] - mw["id_contact_vel_l2"]["mean"]) / max(ba["id_contact_vel_l2"]["mean"], 1e-12),
                "multicontact_vel_l2_cut_pct": 100.0 * (ba["id_multicontact_vel_l2"]["mean"] - mw["id_multicontact_vel_l2"]["mean"]) / max(ba["id_multicontact_vel_l2"]["mean"], 1e-12),
                "H15_state_mse_cut_pct": 100.0 * (ba["id_H15_state_mse"]["mean"] - mw["id_H15_state_mse"]["mean"]) / max(ba["id_H15_state_mse"]["mean"], 1e-12),
                "ood_H15_state_mse_cut_pct": 100.0 * (ba["ood_H15_state_mse"]["mean"] - mw["ood_H15_state_mse"]["mean"]) / max(ba["ood_H15_state_mse"]["mean"], 1e-12),
            }
        summary[env_name] = {"arms": env_arms, "moreau_vs_baselines": comparisons}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="AR108-10 MoreauWM Phase 0 Hard Stop-Loss Gate (P0-1..P0-6 Patched)")
    ap.add_argument("--out-dir", type=str, default=str(EXP_DIR / "results"))
    ap.add_argument("--train_steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--skip-math", action="store_true")
    ap.add_argument("--skip-showdown", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t_global = time.perf_counter()
    fp32_info = enforce_strict_fp32()
    preflight_assertions = verify_pre_flight_assertions()
    print(f"[Phase0-v3] Strict FP32 env: {json.dumps(fp32_info)}", flush=True)
    print(f"[Phase0-v3] Pre-flight assertions OK (t0_leakage + 5-key arm_parity)", flush=True)

    if not args.skip_math:
        math_report = run_math_verification(device)
        tier1_harness.atomic_write_json_no_bom(
            out_dir / "phase0_math_verify.json",
            {
                "experiment": "AR108-10_MoreauWM_Phase0_MathVerify_P0Patched",
                "fp32_env": fp32_info,
                "preflight_assertions": preflight_assertions,
                "math_verification": math_report,
            },
        )
        print(f"[Phase0-v3] Saved {out_dir / 'phase0_math_verify.json'}", flush=True)

    if not args.skip_showdown:
        datasets: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
        for env_name in ("coupled_chain_2d", "stick_slip_3d"):
            datasets[env_name] = {
                "train": generate_dataset(env_name, n_episodes=480, ep_len=32, mu_list=[0.4, 0.8, 1.0], seed=1001, history_len=4),
                "id_test": generate_dataset(env_name, n_episodes=120, ep_len=32, mu_list=[0.4, 0.8, 1.0], seed=2002, history_len=4),
                "ood_test": generate_dataset(env_name, n_episodes=80, ep_len=32, mu_list=[0.1, 0.2], seed=3003, history_len=4),
                "ff_test": (
                    generate_dataset(env_name, n_episodes=60, ep_len=24, mu_list=[0.5], seed=4004, history_len=4, free_flight_only=True)
                    if env_name == "stick_slip_3d"
                    else None
                ),
            }
            print(
                f"[Phase0-v3] Dataset {env_name}: train_contact_frac={datasets[env_name]['train']['is_contact'].mean():.3f}, "
                f"multicontact_frac={datasets[env_name]['train']['is_multicontact'].mean():.3f}, "
                f"free_flight_frac={datasets[env_name]['train']['is_free_flight'].mean():.3f}",
                flush=True,
            )

        raw_runs: List[Dict[str, Any]] = []
        for env_name in ("coupled_chain_2d", "stick_slip_3d"):
            ds_bundle = datasets[env_name]
            for seed in PROBE_SEEDS:
                for arm in ALL_ARMS:
                    res = train_and_eval_arm(
                        arm_name=arm,
                        env_name=env_name,
                        train_ds=ds_bundle["train"],
                        id_test_ds=ds_bundle["id_test"],
                        ood_test_ds=ds_bundle["ood_test"],
                        ff_test_ds=ds_bundle["ff_test"],
                        seed=seed,
                        device=device,
                        train_steps=args.train_steps,
                        batch_size=args.batch_size,
                    )
                    raw_runs.append(res)
                    print(
                        f"[{env_name}|s={seed}|{arm:28s}] "
                        f"c_vel_l2={res['id_test']['contact_impulse_vel_l2']:.4f} "
                        f"mc_vel_l2={res['id_test']['multicontact_impulse_vel_l2']:.4f} "
                        f"H15={res['id_test']['rollout_state_mse']['H15']:.4f} "
                        f"oodH15={res['ood_low_mu_test']['rollout_state_mse']['H15']:.4f} "
                        f"auroc={res['id_test']['unsupervised_contact_auroc']:.3f} "
                        f"act={res['id_test']['cone_active_rate']:.3f} "
                        f"res={res['id_test']['fp_res_mean']:.2e} "
                        f"({res['train_wall_s']:.1f}s)",
                        flush=True,
                    )

        agg = aggregate_showdown(raw_runs)
        total_wall_s = time.perf_counter() - t_global
        tier1_harness.atomic_write_json_no_bom(
            out_dir / "phase0_sandbox_showdown.json",
            {
                "experiment": "AR108-10_MoreauWM_Phase0_SandboxShowdown_P0Patched",
                "fp32_env": fp32_info,
                "preflight_assertions": preflight_assertions,
                "protocol": {
                    "probe_seeds": PROBE_SEEDS,
                    "holdout_seeds_reserved": HOLDOUT_SEEDS,
                    "train_steps": args.train_steps,
                    "batch_size": args.batch_size,
                    "h_train": 8,
                    "history_len": 4,
                    "train_mu": [0.4, 0.8, 1.0],
                    "ood_test_mu": [0.1, 0.2],
                    "p0_patches": ["P0-1_blockdiag_G", "P0-2_BlockPGS", "P0-3_ExactCUDAUnroll_NarrowBand", "P0-4_NoSpecNormConfound_PosGap_DutyCap", "P0-5_LowRankB_r16"],
                    "total_wall_s": total_wall_s,
                    "total_gpuh": total_wall_s / 3600.0,
                },
                "summary": agg,
                "raw_runs": raw_runs,
            },
        )
        print(f"[Phase0-v3] Saved {out_dir / 'phase0_sandbox_showdown.json'} ({total_wall_s:.1f}s = {total_wall_s/3600.0:.4f} GPUh)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
