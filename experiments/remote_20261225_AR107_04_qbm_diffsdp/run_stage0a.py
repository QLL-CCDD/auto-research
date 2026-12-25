"""Stage-0a Microscope Probe for AR107-04 (QBM-DiffSDP).

Runs strictly on A100-80GB in native FP64 (with allow_tf32=False for FP32 safety).
Verifies every Stage-0a falsifier / stop condition from scope.json:
  0a-1: 3-block symmetry (<1e-12) & exact FP64 gradient match (<1e-8) vs
        dOPT ambient EQP, DiffCP HSDE, and FP64 central finite differences
        at n in {50, 100, 150} (Cora & Gset subgraphs with diag=1 + pairs + balance).
  0a-2: Veto-1a (Tikhonov full-(V,y) MINRES at r=2r*) & Veto-1c (1-step JFB,
        10/20-step unrolled BM-ALM) showdown across exact & inexact forward residuals.
  0a-3: Full scaling wall (n in {100, 250, 500, 1000, 2708, 3327}) measuring
        backward-only ms, end-to-end ms, and peak VRAM on A100-80GB.
  0a-4: Lanczos dual-slack certificate + rank-1 saddle escape + polish sensitivity.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

# Enforce strict FP32 no-TF32 policy globally
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from baselines_stage0a import (
    check_primal_dual_nondegeneracy,
    diffcp_hsde_backward,
    dopt_ambient_dense_backward,
    dopt_ambient_mf_backward,
    finite_diff_gradient_check,
    veto1a_plus_bellon_horizontal_backward,
    veto1a_tikhonov_full_vy_backward,
    veto1c_unrolled_bm_alm_backward,
)
from data_loaders import (
    build_constrained_graph_sdp,
    extract_connected_subgraph,
    load_gset_graph,
    load_planetoid,
)
from qbm_sdp_core import (
    ActiveFaceKKT,
    StructuredSDP,
    active_rank_newton_polish,
    factorized_grad_C_dense,
    factorized_grad_C_entries,
    qbm_diffsdp_backward,
    solve_qbm_forward,
)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm().item() / max(float(b.norm().item()), 1e-30))


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float(torch.dot(a.reshape(-1), b.reshape(-1)).item() / (na * nb))


def make_sparse_argmin_loss(
    sdp: StructuredSDP, seed: int = 101, max_pairs: int = 2000
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Anti-Danskin downstream argmin loss:
        L(X*) = 0.5 / |P| * sum_{(i,j) in P} (X*_{ij} - T_{ij})^2
    Evaluating G_X @ U and U^T G_X U costs O(|P| r*) with zero n x n allocation!
    """
    dev = sdp.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    # Use a subset of graph edges + random non-edges
    mask_u = sdp.c_row < sdp.c_col
    eu = sdp.c_row[mask_u]
    ev = sdp.c_col[mask_u]
    if eu.numel() > max_pairs:
        perm = torch.randperm(eu.numel(), device=dev, generator=gen)[:max_pairs]
        eu = eu[perm]
        ev = ev[perm]
    # Target affinities in [-0.8, 0.8]
    T = torch.empty(eu.numel(), dtype=torch.float64, device=dev).uniform_(-0.8, 0.8, generator=gen)
    return eu, ev, T


def eval_loss_and_GX_actions(
    U: torch.Tensor,
    Sigma: torch.Tensor,
    loss_u: torch.Tensor,
    loss_v: torch.Tensor,
    loss_T: torch.Tensor,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """Compute L(X*), G_X @ U, and U^T G_X U in O(|P| r*) without forming X* or G_X."""
    n, r = U.shape
    V = U * Sigma.unsqueeze(0)
    x_ij = (V[loss_u] * V[loss_v]).sum(dim=1)
    diff = x_ij - loss_T
    scale = 1.0 / max(1, int(loss_u.numel()))
    loss_val = float(0.5 * scale * (diff * diff).sum().item())
    # Since L = 0.5 * scale * sum (X_{uv} - T)^2, symmetric gradient G_X has entries
    # G_X[u, v] = G_X[v, u] = 0.5 * scale * diff  (so <G_X, dX> = 2 * G_X[u,v] * dX[u,v] = scale * diff * dX[u,v])
    w = (0.5 * scale * diff).unsqueeze(1)
    G_X_U = torch.zeros_like(U)
    G_X_U.index_add_(0, loss_u, w * U[loss_v])
    G_X_U.index_add_(0, loss_v, w * U[loss_u])
    U_GX_U = U.T @ G_X_U
    U_GX_U = 0.5 * (U_GX_U + U_GX_U.T)
    return loss_val, G_X_U, U_GX_U


def eval_GX_V(
    V: torch.Tensor,
    loss_u: torch.Tensor,
    loss_v: torch.Tensor,
    loss_T: torch.Tensor,
) -> torch.Tensor:
    x_ij = (V[loss_u] * V[loss_v]).sum(dim=1)
    diff = x_ij - loss_T
    scale = 1.0 / max(1, int(loss_u.numel()))
    w = (0.5 * scale * diff).unsqueeze(1)
    G_X_V = torch.zeros_like(V)
    G_X_V.index_add_(0, loss_u, w * V[loss_v])
    G_X_V.index_add_(0, loss_v, w * V[loss_u])
    return G_X_V


def eval_GX_dense(
    X: torch.Tensor,
    loss_u: torch.Tensor,
    loss_v: torch.Tensor,
    loss_T: torch.Tensor,
) -> torch.Tensor:
    diff = X[loss_u, loss_v] - loss_T
    scale = 1.0 / max(1, int(loss_u.numel()))
    G = torch.zeros_like(X)
    G.index_put_((loss_u, loss_v), 0.5 * scale * diff, accumulate=True)
    G.index_put_((loss_v, loss_u), 0.5 * scale * diff, accumulate=True)
    return G


def eval_loss_of_X(
    X: torch.Tensor,
    loss_u: torch.Tensor,
    loss_v: torch.Tensor,
    loss_T: torch.Tensor,
) -> torch.Tensor:
    diff = X[loss_u, loss_v] - loss_T
    scale = 1.0 / max(1, int(loss_u.numel()))
    return 0.5 * scale * (diff * diff).sum()


def eval_loss_of_V(
    V: torch.Tensor,
    loss_u: torch.Tensor,
    loss_v: torch.Tensor,
    loss_T: torch.Tensor,
) -> torch.Tensor:
    x_ij = (V[loss_u] * V[loss_v]).sum(dim=1)
    diff = x_ij - loss_T
    scale = 1.0 / max(1, int(loss_u.numel()))
    return 0.5 * scale * (diff * diff).sum()


def atomic_write_json(path: str, data: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_exp_0a_1(cora: Dict, g14: Tuple, device: torch.device) -> Dict:
    """Exp 0a-1: 3-block symmetry (<1e-12) & exact FP64 gradient match (<1e-8)
    vs dOPT ambient EQP, DiffCP HSDE, and FP64 central finite differences at n in {50, 100, 150}.
    Also runs overparameterization sweep r in {r*, 2r*, ceil(sqrt(2n))}.
    """
    print("\n" + "=" * 72)
    print("EXP 0a-1: Exact FP64 Symmetry, dOPT / DiffCP / Finite-Diff Verification")
    print("=" * 72, flush=True)

    results = []
    configs = [
        ("cora_sub_50", "cora", 50, 6),
        ("gset_G14_sub_50", "g14", 50, 6),
        ("cora_sub_100", "cora", 100, 10),
        ("cora_sub_150", "cora", 150, 12),
    ]

    for tag, src, n_sub, n_pairs in configs:
        if src == "cora":
            sub = extract_connected_subgraph(
                cora["n"], cora["edges"][:, 0], cora["edges"][:, 1], None,
                n_sub=n_sub, seed=42, labels=cora["labels"],
            )
            sdp = build_constrained_graph_sdp(
                sub["n"], sub["u"], sub["v"], sub["w"], device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
                labels=sub["labels"],
            )
        else:
            n_g, gu, gv, gw = g14
            sub = extract_connected_subgraph(n_g, gu, gv, gw, n_sub=n_sub, seed=42)
            sdp = build_constrained_graph_sdp(
                sub["n"], sub["u"], sub["v"], sub["w"], device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
            )

        r_init = max(8, int(math.ceil(math.sqrt(2.0 * n_sub))))
        fwd = solve_qbm_forward(
            sdp, r_init=r_init, seed=42, alm_outer=30, alm_inner=80,
            alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=10,
            polish_tol=1e-12, lanczos_steps=min(40, n_sub - 1),
        )
        print(
            f"  [{tag}] fwd done: r*={fwd.r_star}, ||SU||={fwd.SU_norm:.2e}, prim={fwd.prim_inf:.2e}, "
            f"lam_S={fwd.lam_min_S:.2e}, lam_Sperp={fwd.lam_min_S_perp:.2e}, polish={fwd.polish_info}",
            flush=True,
        )

        # Check 3-block symmetry & BOTH primal and dual nondegeneracy (External Review P0 #1)
        kkt = ActiveFaceKKT(sdp, fwd.U, fwd.Sigma, fwd.y, lanczos_steps=min(40, n_sub - 1))
        sym_err = kkt.check_symmetry(n_trials=10, seed=77)
        nondeg = check_primal_dual_nondegeneracy(sdp, fwd.U, fwd.Sigma)
        assert nondeg["dual_nondeg_sigma_min_JM"] > 1e-8, f"Dual degeneracy on {tag}: {nondeg}"
        assert nondeg["primal_nondeg_sigma_min_Jall"] > 1e-8, f"Primal degeneracy on {tag}: {nondeg}"

        # Argmin loss & exact QBM-DiffSDP backward
        loss_u, loss_v, loss_T = make_sparse_argmin_loss(sdp, seed=101, max_pairs=500)
        loss_val, G_X_U, U_GX_U = eval_loss_and_GX_actions(fwd.U, fwd.Sigma, loss_u, loss_v, loss_T)
        W_perp, W_M, W_y, qbm_info = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-12, max_iter=1500
        )
        dC_qbm = factorized_grad_C_dense(fwd.U, fwd.Sigma, W_perp, W_M)
        db_qbm = -W_y

        # Build dense X*, S*, G_X for dOPT & DiffCP verification (n <= 150)
        V_act = fwd.U * fwd.Sigma.unsqueeze(0)
        X_star = V_act @ V_act.T
        S_star = sdp.C_dense() - sdp.AT_y_dense(fwd.y)
        G_X = eval_GX_dense(X_star, loss_u, loss_v, loss_T)

        # dOPT Ambient Dense (run for n <= 100; at n=150 dim ~ 22k -> ~4GB, also fits on A100-80GB!)
        dopt_entry = {}
        try:
            dC_dopt, db_dopt, dopt_info = dopt_ambient_dense_backward(sdp, X_star, S_star, G_X)
            dopt_entry = {
                "rel_err_C": rel_err(dC_qbm, dC_dopt),
                "rel_err_b": rel_err(db_qbm, db_dopt),
                "backward_ms": dopt_info["backward_ms"],
                "total_kkt_dim": dopt_info["total_kkt_dim"],
            }
        except Exception as exc:
            dopt_entry = {"error": str(exc)}

        # DiffCP HSDE LSQR
        dC_diffcp, db_diffcp, diffcp_info = diffcp_hsde_backward(
            sdp, X_star, S_star, G_X, tol=1e-11, max_iter=1200
        )
        diffcp_entry = {
            "rel_err_C": rel_err(dC_qbm, dC_diffcp),
            "rel_err_b": rel_err(db_qbm, db_diffcp),
            "backward_ms": diffcp_info["backward_ms"],
            "iters": diffcp_info["iters"],
            "rel_res": diffcp_info["rel_res"],
        }

        # FP64 Central Finite Differences on 8 edges + 6 constraint RHS (diag, pair, balance)
        rng = np.random.default_rng(42)
        mask_u = sdp.c_row < sdp.c_col
        eu_np = sdp.c_row[mask_u].cpu().numpy()
        ev_np = sdp.c_col[mask_u].cpu().numpy()
        chosen = rng.choice(len(eu_np), size=min(8, len(eu_np)), replace=False)
        edge_pairs = [(int(eu_np[idx]), int(ev_np[idx])) for idx in chosen]
        b_indices = [0, 1, sdp.m_diag, sdp.m_diag + max(0, sdp.m_pair - 1), sdp.m - 2, sdp.m - 1]
        b_indices = sorted(set([k for k in b_indices if 0 <= k < sdp.m]))

        fd = finite_diff_gradient_check(
            sdp, fwd, lambda X: eval_loss_of_X(X, loss_u, loss_v, loss_T),
            edge_pairs=edge_pairs, b_indices=b_indices, eps=1e-4,
        )
        qbm_c_vec = torch.tensor([dC_qbm[i, j].item() for (i, j) in edge_pairs], dtype=torch.float64)
        fd_c_vec = torch.tensor([fd["c_grads"][f"{i},{j}"] for (i, j) in edge_pairs], dtype=torch.float64)
        qbm_b_vec = torch.tensor([db_qbm[k].item() for k in b_indices], dtype=torch.float64)
        fd_b_vec = torch.tensor([fd["b_grads"][str(k)] for k in b_indices], dtype=torch.float64)

        fd_rel_C = rel_err(qbm_c_vec, fd_c_vec)
        fd_rel_b = rel_err(qbm_b_vec, fd_b_vec)

        # Overparameterization sweep r in {r*, 2r*, ceil(sqrt(2n))}
        overparam_sweep = []
        r_star = fwd.r_star
        for r_try in sorted(set([r_star, 2 * r_star, int(math.ceil(math.sqrt(2.0 * n_sub)))])):
            f_r = solve_qbm_forward(
                sdp, r_init=r_try, seed=42 + r_try, alm_outer=30, alm_inner=80,
                alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=10,
                polish_tol=1e-12, lanczos_steps=min(40, n_sub - 1),
            )
            _, gxu_r, ugxu_r = eval_loss_and_GX_actions(f_r.U, f_r.Sigma, loss_u, loss_v, loss_T)
            wp_r, wm_r, wy_r, info_r = qbm_diffsdp_backward(
                sdp, f_r.U, f_r.Sigma, f_r.y, gxu_r, ugxu_r, tol=1e-12, max_iter=1500
            )
            dC_r = factorized_grad_C_dense(f_r.U, f_r.Sigma, wp_r, wm_r)
            overparam_sweep.append({
                "r_init": r_try,
                "r_star": f_r.r_star,
                "lam_min_S": f_r.lam_min_S,
                "lam_min_S_perp": f_r.lam_min_S_perp,
                "sigma_min_JM": info_r["sigma_min_JM"],
                "SU_norm": f_r.SU_norm,
                "prim_inf": f_r.prim_inf,
                "delta_perp_triggered": info_r["delta_perp_triggered"],
                "saddle_escapes": f_r.saddle_escapes,
                "minres_iters": info_r["iters"],
                "backward_ms": info_r["backward_ms"],
                "rel_err_C_vs_ref": rel_err(dC_r, dC_qbm),
            })

        rec = {
            "tag": tag,
            "n": n_sub,
            "m": sdp.m,
            "r_star": fwd.r_star,
            "symmetry_rel_err": sym_err,
            "lam_min_S": fwd.lam_min_S,
            "lam_min_S_perp": fwd.lam_min_S_perp,
            "dual_nondeg_sigma_min_JM": nondeg["dual_nondeg_sigma_min_JM"],
            "primal_nondeg_sigma_min_Jall": nondeg["primal_nondeg_sigma_min_Jall"],
            "sigma_min_JM": qbm_info["sigma_min_JM"],
            "SU_norm": fwd.SU_norm,
            "prim_inf": fwd.prim_inf,
            "delta_perp_triggered": qbm_info["delta_perp_triggered"],
            "saddle_escapes": fwd.saddle_escapes,
            "qbm_backward_ms": qbm_info["backward_ms"],
            "qbm_minres_iters": qbm_info["iters"],
            "qbm_3block_rel_res": qbm_info["full_3block_rel_res"],
            "qbm_forward_timings_ms": fwd.timings_ms,
            "vs_dopt_dense": dopt_entry,
            "vs_diffcp_hsde": diffcp_entry,
            "vs_finite_diff": {
                "rel_err_C": fd_rel_C,
                "rel_err_b": fd_rel_b,
                "eps": 1e-4,
                "order": 4,
            },
            "overparam_sweep": overparam_sweep,
        }
        results.append(rec)
        print(
            f"[{tag}] n={n_sub} m={sdp.m} r*={fwd.r_star} | sym={sym_err:.2e} | "
            f"dOPT_C={dopt_entry.get('rel_err_C', float('nan')):.2e} dOPT_b={dopt_entry.get('rel_err_b', float('nan')):.2e} | "
            f"DiffCP_C={diffcp_entry['rel_err_C']:.2e} | FD_C={fd_rel_C:.2e} FD_b={fd_rel_b:.2e} | "
            f"primal_nd={nondeg['primal_nondeg_sigma_min_Jall']:.2e} dual_nd={nondeg['dual_nondeg_sigma_min_JM']:.2e} "
            f"lam_Sperp={fwd.lam_min_S_perp:.2e} ||SU||={fwd.SU_norm:.2e} iters={qbm_info['iters']} t_bwd={qbm_info['backward_ms']:.1f}ms",
            flush=True,
        )

    return {"instances": results}


def run_exp_0a_2(cora: Dict, g43: Tuple, device: torch.device) -> Dict:
    """Exp 0a-2: Veto-1a (Tikhonov full-(V,y) MINRES at r=2r*, sweeping lam_tikh)
    & Veto-1c (1-step JFB, 10-step & 20-step unrolled BM-ALM) under both
    polished exact forward AND realistic first-order BM-ALM forward residuals!
    """
    print("\n" + "=" * 72)
    print("EXP 0a-2: Veto-1a (Tikhonov r=2r*) & Veto-1c (JFB / Unrolled BM-ALM) Showdown")
    print("=" * 72, flush=True)

    results = []
    configs = [
        ("cora_sub_100", "cora", 100, 10),
        ("cora_sub_250", "cora", 250, 20),
        ("cora_sub_500", "cora", 500, 30),
        ("gset_G43_1000", "g43", 1000, 40),
    ]

    for tag, src, n_sub, n_pairs in configs:
        if src == "cora":
            sub = extract_connected_subgraph(
                cora["n"], cora["edges"][:, 0], cora["edges"][:, 1], None,
                n_sub=n_sub, seed=42, labels=cora["labels"],
            )
            sdp = build_constrained_graph_sdp(
                sub["n"], sub["u"], sub["v"], sub["w"], device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
                labels=sub["labels"],
            )
        else:
            n_g, gu, gv, gw = g43
            sdp = build_constrained_graph_sdp(
                n_g, gu, gv, gw, device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
            )

        # 1. Exact QBM-DiffSDP reference (overparameterized r_init = 2*r* approx)
        r_init = max(12, min(32, int(math.ceil(math.sqrt(2.0 * sdp.n)))))
        fwd_exact = solve_qbm_forward(
            sdp, r_init=r_init, seed=42, alm_outer=30, alm_inner=80,
            alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=10,
            polish_tol=1e-11, lanczos_steps=30,
        )
        r_star = fwd_exact.r_star
        r_over = 2 * r_star

        # Also solve a realistic first-order BM-ALM forward at EXACTLY r = 2 r* (no polish, ||SV|| ~ 1e-4)
        fwd_inexact = solve_qbm_forward(
            sdp, r_init=r_over, seed=99, alm_outer=18, alm_inner=50,
            alm_tol=1e-4, rank_tol=1e-3, do_polish=False, lanczos_steps=25,
        )
        # Re-solve QBM with polish from that exact same r=2r* BM-ALM output (fair end-to-end!)
        fwd_qbm_from_2r = solve_qbm_forward(
            sdp, r_init=r_over, seed=99, alm_outer=18, alm_inner=50,
            alm_tol=1e-4, rank_tol=1e-3, do_polish=True, polish_steps=8,
            polish_tol=1e-11, lanczos_steps=25,
        )

        loss_u, loss_v, loss_T = make_sparse_argmin_loss(sdp, seed=101, max_pairs=1500)
        _, G_X_U_ref, U_GX_U_ref = eval_loss_and_GX_actions(
            fwd_exact.U, fwd_exact.Sigma, loss_u, loss_v, loss_T
        )
        Wp_ref, WM_ref, Wy_ref, info_ref = qbm_diffsdp_backward(
            sdp, fwd_exact.U, fwd_exact.Sigma, fwd_exact.y, G_X_U_ref, U_GX_U_ref,
            tol=1e-11, max_iter=1500,
        )
        gC_ref = factorized_grad_C_entries(
            fwd_exact.U, fwd_exact.Sigma, Wp_ref, WM_ref, sdp.c_row, sdp.c_col
        )
        gb_ref = -Wy_ref

        # QBM-DiffSDP starting from r=2r* BM-ALM + polish
        _, G_X_U_q2, U_GX_U_q2 = eval_loss_and_GX_actions(
            fwd_qbm_from_2r.U, fwd_qbm_from_2r.Sigma, loss_u, loss_v, loss_T
        )
        Wp_q2, WM_q2, Wy_q2, info_q2 = qbm_diffsdp_backward(
            sdp, fwd_qbm_from_2r.U, fwd_qbm_from_2r.Sigma, fwd_qbm_from_2r.y,
            G_X_U_q2, U_GX_U_q2, tol=1e-10, max_iter=1500,
        )
        gC_q2 = factorized_grad_C_entries(
            fwd_qbm_from_2r.U, fwd_qbm_from_2r.Sigma, Wp_q2, WM_q2, sdp.c_row, sdp.c_col
        )
        gb_q2 = -Wy_q2

        # Veto-1a (a): On EXACT polished solution embedded at r = 2 r* (rotated with O(2r*) gauge!)
        gen = torch.Generator(device=device)
        gen.manual_seed(777)
        Q_rot, _ = torch.linalg.qr(torch.randn((r_over, r_over), dtype=torch.float64, device=device, generator=gen))
        V_pad_exact = torch.zeros((sdp.n, r_over), dtype=torch.float64, device=device)
        V_pad_exact[:, :r_star] = fwd_exact.U * fwd_exact.Sigma.unsqueeze(0)
        V_exact_2r = V_pad_exact @ Q_rot
        G_X_V_exact = eval_GX_V(V_exact_2r, loss_u, loss_v, loss_T)

        # Veto-1a (b): On realistic BM-ALM r=2r* output BEFORE polish (V_over, y from fwd_inexact)
        V_inex_2r = fwd_inexact.V_over
        G_X_V_inex = eval_GX_V(V_inex_2r, loss_u, loss_v, loss_T)

        veto1a_exact_runs = []
        veto1a_inexact_runs = []
        for lam in [1e-8, 1e-6, 1e-4, 1e-2]:
            # Exact-forward r=2r*
            WV_e, Wy_e, inf_e = veto1a_tikhonov_full_vy_backward(
                sdp, V_exact_2r, fwd_exact.y, G_X_V_exact,
                lam_tikh=lam, tol=1e-10, max_iter=1500, use_precond=True,
            )
            gC_e = -(
                (WV_e[sdp.c_row] * V_exact_2r[sdp.c_col]).sum(dim=1)
                + (V_exact_2r[sdp.c_row] * WV_e[sdp.c_col]).sum(dim=1)
            )
            gb_e = -Wy_e
            veto1a_exact_runs.append({
                "lam_tikh": lam,
                "iters": inf_e["iters"],
                "rel_res": inf_e["rel_res"],
                "backward_ms": inf_e["backward_ms"],
                "rel_err_C": rel_err(gC_e, gC_ref),
                "cos_C": cosine_sim(gC_e, gC_ref),
                "rel_err_b": rel_err(gb_e, gb_ref),
                "cos_b": cosine_sim(gb_e, gb_ref),
            })

            # Inexact-forward r=2r*
            WV_i, Wy_i, inf_i = veto1a_tikhonov_full_vy_backward(
                sdp, V_inex_2r, fwd_inexact.y, G_X_V_inex,
                lam_tikh=lam, tol=1e-10, max_iter=1500, use_precond=True,
            )
            gC_i = -(
                (WV_i[sdp.c_row] * V_inex_2r[sdp.c_col]).sum(dim=1)
                + (V_inex_2r[sdp.c_row] * WV_i[sdp.c_col]).sum(dim=1)
            )
            gb_i = -Wy_i
            veto1a_inexact_runs.append({
                "lam_tikh": lam,
                "iters": inf_i["iters"],
                "rel_res": inf_i["rel_res"],
                "backward_ms": inf_i["backward_ms"],
                "rel_err_C": rel_err(gC_i, gC_ref),
                "cos_C": cosine_sim(gC_i, gC_ref),
                "rel_err_b": rel_err(gb_i, gb_ref),
                "cos_b": cosine_sim(gb_i, gb_ref),
            })

        # Veto-1a+ (Bellon et al. SIOPT 2024 horizontal space projection at active rank r*)
        V_star_act = fwd_exact.U * fwd_exact.Sigma.unsqueeze(0)
        G_X_V_act = eval_GX_V(V_star_act, loss_u, loss_v, loss_T)
        WH_b, Wy_b, inf_b = veto1a_plus_bellon_horizontal_backward(
            sdp, fwd_exact.U, fwd_exact.Sigma, fwd_exact.y, G_X_V_act,
            tol=1e-10, max_iter=1500, use_precond=True,
        )
        gC_b = -(
            (WH_b[sdp.c_row] * V_star_act[sdp.c_col]).sum(dim=1)
            + (V_star_act[sdp.c_row] * WH_b[sdp.c_col]).sum(dim=1)
        )
        gb_b = -Wy_b
        veto1a_plus_run = {
            "iters": inf_b["iters"],
            "rel_res": inf_b["rel_res"],
            "backward_ms": inf_b["backward_ms"],
            "kappa_Sigma": inf_b["kappa_Sigma"],
            "rel_err_C": rel_err(gC_b, gC_ref),
            "cos_C": cosine_sim(gC_b, gC_ref),
            "rel_err_b": rel_err(gb_b, gb_ref),
            "speedup_qbm_vs_bellon": inf_b["backward_ms"] / max(info_ref["backward_ms"], 1e-6),
            "iter_ratio_bellon_vs_qbm": inf_b["iters"] / max(info_ref["iters"], 1),
        }

        # Veto-1c: 1-Step JFB, 10-Step & 20-Step Unrolled BM-ALM (warm-started RIGHT AT exact (V*, y*)!)
        # Tuned rho grid per External Review P0 #3
        veto1c_runs = []
        for K in [1, 10, 20]:
            for rho_u in [1.0, 10.0, 50.0, 200.0]:
                gC_u, gb_u, inf_u = veto1c_unrolled_bm_alm_backward(
                    sdp, V_star_act, fwd_exact.y,
                    lambda V_in: eval_loss_of_V(V_in, loss_u, loss_v, loss_T),
                    K_steps=K, rho=rho_u,
                )
                veto1c_runs.append({
                    "K_steps": K,
                    "rho": rho_u,
                    "backward_ms": inf_u["backward_ms"],
                    "rel_err_C": rel_err(gC_u, gC_ref),
                    "cos_C": cosine_sim(gC_u, gC_ref),
                    "rel_err_b": rel_err(gb_u, gb_ref),
                    "cos_b": cosine_sim(gb_u, gb_ref),
                })

        # Summarize best Veto-1a and best Veto-1c
        best_v1a_exact = min(veto1a_exact_runs, key=lambda d: d["rel_err_C"])
        best_v1a_inex = min(veto1a_inexact_runs, key=lambda d: d["rel_err_C"])
        best_v1c_1 = max([d for d in veto1c_runs if d["K_steps"] == 1], key=lambda d: d["cos_C"])
        best_v1c_10 = max([d for d in veto1c_runs if d["K_steps"] == 10], key=lambda d: d["cos_C"])
        best_v1c_20 = max([d for d in veto1c_runs if d["K_steps"] == 20], key=lambda d: d["cos_C"])

        rec = {
            "tag": tag,
            "n": sdp.n,
            "m": sdp.m,
            "r_star": r_star,
            "r_over": r_over,
            "qbm_exact": {
                "iters": info_ref["iters"],
                "backward_ms": info_ref["backward_ms"],
                "forward_timings_ms": fwd_exact.timings_ms,
                "SU_norm": fwd_exact.SU_norm,
                "prim_inf": fwd_exact.prim_inf,
                "lam_min_S": fwd_exact.lam_min_S,
                "lam_min_S_perp": fwd_exact.lam_min_S_perp,
                "sigma_min_JM": info_ref["sigma_min_JM"],
                "delta_perp_triggered": info_ref["delta_perp_triggered"],
            },
            "qbm_from_2r_bm_alm": {
                "iters": info_q2["iters"],
                "backward_ms": info_q2["backward_ms"],
                "forward_timings_ms": fwd_qbm_from_2r.timings_ms,
                "SU_norm": fwd_qbm_from_2r.SU_norm,
                "rel_err_C": rel_err(gC_q2, gC_ref),
                "cos_C": cosine_sim(gC_q2, gC_ref),
                "rel_err_b": rel_err(gb_q2, gb_ref),
            },
            "inexact_bm_alm_residuals": {
                "SU_norm": fwd_inexact.SU_norm,
                "prim_inf": fwd_inexact.prim_inf,
            },
            "veto1a_exact_2r": veto1a_exact_runs,
            "veto1a_inexact_2r": veto1a_inexact_runs,
            "veto1a_plus_bellon": veto1a_plus_run,
            "veto1c_unrolled": veto1c_runs,
            "summary": {
                "speedup_bwd_vs_best_v1a_exact": best_v1a_exact["backward_ms"] / max(info_q2["backward_ms"], 1e-6),
                "speedup_bwd_vs_bellon_v1ap": veto1a_plus_run["speedup_qbm_vs_bellon"],
                "iter_ratio_bellon_vs_qbm": veto1a_plus_run["iter_ratio_bellon_vs_qbm"],
                "iter_ratio_vs_best_v1a_exact": best_v1a_exact["iters"] / max(info_q2["iters"], 1),
                "err_cut_vs_best_v1a_inexact": best_v1a_inex["rel_err_C"] / max(rel_err(gC_q2, gC_ref), 1e-15),
                "best_v1a_exact_err_C": best_v1a_exact["rel_err_C"],
                "best_v1a_exact_ms": best_v1a_exact["backward_ms"],
                "best_v1a_exact_iters": best_v1a_exact["iters"],
                "best_v1a_inexact_err_C": best_v1a_inex["rel_err_C"],
                "best_v1a_inexact_cos_C": best_v1a_inex["cos_C"],
                "best_v1c_jfb1_cos_C": best_v1c_1["cos_C"],
                "best_v1c_unroll10_cos_C": best_v1c_10["cos_C"],
                "best_v1c_unroll20_cos_C": best_v1c_20["cos_C"],
            },
        }
        results.append(rec)
        s = rec["summary"]
        print(
            f"[{tag}] n={sdp.n} r*={r_star} (r_over={r_over}) | "
            f"QBM: {info_q2['iters']}it {info_q2['backward_ms']:.1f}ms err={rel_err(gC_q2, gC_ref):.2e} | "
            f"V1a(exact best): {best_v1a_exact['iters']}it {best_v1a_exact['backward_ms']:.1f}ms err={best_v1a_exact['rel_err_C']:.2e} "
            f"({s['speedup_bwd_vs_best_v1a_exact']:.2f}x) | "
            f"V1a(inex best): err={best_v1a_inex['rel_err_C']:.2e} cos={best_v1a_inex['cos_C']:.4f} | "
            f"V1c cos: JFB1={s['best_v1c_jfb1_cos_C']:.4f}, K10={s['best_v1c_unroll10_cos_C']:.4f}, K20={s['best_v1c_unroll20_cos_C']:.4f}",
            flush=True,
        )

    return {"instances": results}


def run_exp_0a_3(cora: Dict, citeseer: Dict, g43: Tuple, g22: Tuple, device: torch.device) -> Dict:
    """Exp 0a-3: Full Scaling Wall Showdown on A100-80GB across
    n in {100, 250, 500, 1000, 2708 (Cora), 3327 (CiteSeer)}.
    Records backward-only ms, end-to-end ms, and peak VRAM (MiB) on the same GPU.
    """
    print("\n" + "=" * 72)
    print("EXP 0a-3: Scaling Wall Showdown (n = 100 .. 3327, A100-80GB Native FP64)")
    print("=" * 72, flush=True)

    configs = [
        ("cora_100", "cora_sub", 100, 10),
        ("cora_250", "cora_sub", 250, 20),
        ("cora_500", "cora_sub", 500, 30),
        ("gset_G43_1000", "g43", 1000, 40),
        ("cora_full_2708", "cora_full", 2708, 60),
        ("citeseer_full_3327", "citeseer_full", 3327, 60),
    ]

    rows = []
    for tag, src, n_target, n_pairs in configs:
        if src == "cora_sub":
            sub = extract_connected_subgraph(
                cora["n"], cora["edges"][:, 0], cora["edges"][:, 1], None,
                n_sub=n_target, seed=42, labels=cora["labels"],
            )
            sdp = build_constrained_graph_sdp(
                sub["n"], sub["u"], sub["v"], sub["w"], device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
                labels=sub["labels"],
            )
        elif src == "g43":
            n_g, gu, gv, gw = g43
            sdp = build_constrained_graph_sdp(
                n_g, gu, gv, gw, device=device, seed=42,
                n_pair_constraints=n_pairs, include_balance=True,
            )
        elif src == "cora_full":
            sdp = build_constrained_graph_sdp(
                cora["n"], cora["edges"][:, 0], cora["edges"][:, 1],
                np.ones(len(cora["edges"]), dtype=np.float64), device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
                labels=cora["labels"],
            )
        else:
            sdp = build_constrained_graph_sdp(
                citeseer["n"], citeseer["edges"][:, 0], citeseer["edges"][:, 1],
                np.ones(len(citeseer["edges"]), dtype=np.float64), device=device,
                seed=42, n_pair_constraints=n_pairs, include_balance=True,
                labels=citeseer["labels"],
            )

        n = sdp.n
        r_init = max(12, min(28, int(math.ceil(math.sqrt(2.0 * n)))))
        loss_u, loss_v, loss_T = make_sparse_argmin_loss(sdp, seed=101, max_pairs=2000)

        # --- Arm 1: QBM-DiffSDP (full end-to-end + backward-only + peak VRAM) ---
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        fwd = solve_qbm_forward(
            sdp, r_init=r_init, seed=42, alm_outer=25, alm_inner=60,
            alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=8,
            polish_tol=1e-10, lanczos_steps=25,
        )
        torch.cuda.empty_cache()
        base_qbm_vram = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        _, G_X_U, U_GX_U = eval_loss_and_GX_actions(fwd.U, fwd.Sigma, loss_u, loss_v, loss_T)
        Wp, WM, Wy, qbm_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-10, max_iter=2000
        )
        qbm_peak_bytes = torch.cuda.max_memory_allocated(device)
        qbm_bwd_vram_mib = qbm_peak_bytes / (1024.0 ** 2)
        qbm_delta_vram_mib = max(0, qbm_peak_bytes - base_qbm_vram) / (1024.0 ** 2)
        gC_qbm = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, sdp.c_row, sdp.c_col)
        qbm_e2e_ms = fwd.timings_ms["forward_total_ms"] + qbm_inf["backward_ms"]

        qbm_arm = {
            "status": "ok",
            "r_star": fwd.r_star,
            "backward_ms": qbm_inf["backward_ms"],
            "forward_total_ms": fwd.timings_ms["forward_total_ms"],
            "forward_breakdown_ms": fwd.timings_ms,
            "e2e_total_ms": qbm_e2e_ms,
            "bwd_peak_vram_mib": qbm_bwd_vram_mib,
            "bwd_delta_vram_mib": qbm_delta_vram_mib,
            "minres_iters": qbm_inf["iters"],
            "full_3block_rel_res": qbm_inf["full_3block_rel_res"],
            "SU_norm": fwd.SU_norm,
            "prim_inf": fwd.prim_inf,
            "lam_min_S": fwd.lam_min_S,
            "lam_min_S_perp": fwd.lam_min_S_perp,
            "sigma_min_JM": qbm_inf["sigma_min_JM"],
            "delta_perp_triggered": qbm_inf["delta_perp_triggered"],
            "saddle_escapes": fwd.saddle_escapes,
        }

        # --- Arm 2: Veto-1a (Tikhonov full-(V,y) MINRES at r = 2 r*, lam=1e-6) ---
        r_over = 2 * fwd.r_star
        gen = torch.Generator(device=device)
        gen.manual_seed(777)
        Q_rot, _ = torch.linalg.qr(torch.randn((r_over, r_over), dtype=torch.float64, device=device, generator=gen))
        V_pad = torch.zeros((n, r_over), dtype=torch.float64, device=device)
        V_pad[:, : fwd.r_star] = fwd.U * fwd.Sigma.unsqueeze(0)
        V_2r = V_pad @ Q_rot
        G_X_V2 = eval_GX_V(V_2r, loss_u, loss_v, loss_T)
        torch.cuda.empty_cache()
        base_v1a_vram = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        WV_a, Wy_a, v1a_inf = veto1a_tikhonov_full_vy_backward(
            sdp, V_2r, fwd.y, G_X_V2, lam_tikh=1e-6, tol=1e-10, max_iter=2000, use_precond=True
        )
        v1a_peak_bytes = torch.cuda.max_memory_allocated(device)
        v1a_vram_mib = v1a_peak_bytes / (1024.0 ** 2)
        v1a_delta_vram_mib = max(0, v1a_peak_bytes - base_v1a_vram) / (1024.0 ** 2)
        gC_v1a = -(
            (WV_a[sdp.c_row] * V_2r[sdp.c_col]).sum(dim=1)
            + (V_2r[sdp.c_row] * WV_a[sdp.c_col]).sum(dim=1)
        )
        v1a_arm = {
            "status": "ok",
            "r_used": r_over,
            "backward_ms": v1a_inf["backward_ms"],
            "bwd_peak_vram_mib": v1a_vram_mib,
            "bwd_delta_vram_mib": v1a_delta_vram_mib,
            "minres_iters": v1a_inf["iters"],
            "rel_res": v1a_inf["rel_res"],
            "rel_err_C_vs_qbm": rel_err(gC_v1a, gC_qbm),
            "cos_C_vs_qbm": cosine_sim(gC_v1a, gC_qbm),
        }

        # --- Arm 3: Veto-1b (dOPT Dense, dOPT Matrix-Free, DiffCP HSDE) ---
        dopt_dense_arm = {}
        dopt_mf_arm = {}
        diffcp_arm = {}

        if n <= 150:
            V_act = fwd.U * fwd.Sigma.unsqueeze(0)
            X_star = V_act @ V_act.T
            S_star = sdp.C_dense() - sdp.AT_y_dense(fwd.y)
            G_X = eval_GX_dense(X_star, loss_u, loss_v, loss_T)
            torch.cuda.empty_cache()
            base_d_vram = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            try:
                dC_d, _, d_inf = dopt_ambient_dense_backward(sdp, X_star, S_star, G_X)
                pk_d = torch.cuda.max_memory_allocated(device)
                dopt_dense_arm = {
                    "status": "ok",
                    "backward_ms": d_inf["backward_ms"],
                    "bwd_peak_vram_mib": pk_d / (1024.0 ** 2),
                    "bwd_delta_vram_mib": max(0, pk_d - base_d_vram) / (1024.0 ** 2),
                    "total_kkt_dim": d_inf["total_kkt_dim"],
                    "rel_err_C_vs_qbm": rel_err(dC_d[sdp.c_row, sdp.c_col], gC_qbm),
                }
            except Exception as exc:
                dopt_dense_arm = {"status": "oom", "error": str(exc)}
        else:
            N_amb = n * (n + 1) // 2
            N0_amb = (n - fwd.r_star) * (n - fwd.r_star + 1) // 2
            dim_est = N_amb + sdp.m + N0_amb
            gb_est = (dim_est * dim_est * 8) / (1024.0 ** 3)
            dopt_dense_arm = {
                "status": "oom_projected",
                "total_kkt_dim": dim_est,
                "required_vram_gib": gb_est,
            }

        # dOPT Matrix-Free GPU Steelman & DiffCP HSDE (true convergence budget up to 2500 iters / 25s cap)
        if n <= 1000:
            torch.cuda.empty_cache()
            base_amb_vram = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            V_act = fwd.U * fwd.Sigma.unsqueeze(0)
            X_star = V_act @ V_act.T
            S_star = sdp.C_dense() - sdp.AT_y_dense(fwd.y)
            G_X = eval_GX_dense(X_star, loss_u, loss_v, loss_T)

            try:
                dC_dmf, _, dmf_inf = dopt_ambient_mf_backward(
                    sdp, X_star, S_star, G_X, tol=1e-9, max_iter=2500, time_limit_s=25.0
                )
                pk_dmf = torch.cuda.max_memory_allocated(device)
                dopt_mf_arm = {
                    "status": "ok" if dmf_inf["converged"] else "not_converged",
                    "backward_ms": dmf_inf["backward_ms"],
                    "bwd_peak_vram_mib": pk_dmf / (1024.0 ** 2),
                    "bwd_delta_vram_mib": max(0, pk_dmf - base_amb_vram) / (1024.0 ** 2),
                    "iters": dmf_inf["iters"],
                    "converged": dmf_inf["converged"],
                    "timed_out": dmf_inf.get("timed_out", False),
                    "rel_res": dmf_inf["rel_res"],
                    "rel_err_C_vs_qbm": rel_err(dC_dmf[sdp.c_row, sdp.c_col], gC_qbm),
                    "cos_C_vs_qbm": cosine_sim(dC_dmf[sdp.c_row, sdp.c_col], gC_qbm),
                }
            except Exception as exc:
                dopt_mf_arm = {"status": "oom_or_err", "error": str(exc)}

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                dC_dcp, _, dcp_inf = diffcp_hsde_backward(
                    sdp, X_star, S_star, G_X, tol=1e-9, max_iter=2500, time_limit_s=25.0
                )
                pk_dcp = torch.cuda.max_memory_allocated(device)
                diffcp_arm = {
                    "status": "ok" if dcp_inf["converged"] else "not_converged",
                    "backward_ms": dcp_inf["backward_ms"],
                    "bwd_peak_vram_mib": pk_dcp / (1024.0 ** 2),
                    "bwd_delta_vram_mib": max(0, pk_dcp - base_amb_vram) / (1024.0 ** 2),
                    "iters": dcp_inf["iters"],
                    "converged": dcp_inf["converged"],
                    "timed_out": dcp_inf.get("timed_out", False),
                    "rel_res": dcp_inf["rel_res"],
                    "rel_err_C_vs_qbm": rel_err(dC_dcp[sdp.c_row, sdp.c_col], gC_qbm),
                    "cos_C_vs_qbm": cosine_sim(dC_dcp[sdp.c_row, sdp.c_col], gC_qbm),
                }
            except Exception as exc:
                diffcp_arm = {"status": "oom_or_err", "error": str(exc)}
            del X_star, S_star, G_X
            torch.cuda.empty_cache()
        else:
            # At n=2708, 3327, measure full O(n^3) eigh + 25s time-limited ambient solve lower bound!
            torch.cuda.empty_cache()
            base_amb_vram = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            try:
                V_act = fwd.U * fwd.Sigma.unsqueeze(0)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                X_dense = V_act @ V_act.T
                _ev, _ec = torch.linalg.eigh(X_dense)
                torch.cuda.synchronize(device)
                eigh_only_ms = (time.perf_counter() - t0) * 1000.0
                pk_eigh = torch.cuda.max_memory_allocated(device)
                eigh_vram_mib = pk_eigh / (1024.0 ** 2)
                eigh_delta_mib = max(0, pk_eigh - base_amb_vram) / (1024.0 ** 2)
                dopt_mf_arm = {
                    "status": "eigh_only_lower_bound",
                    "eigh_only_ms": eigh_only_ms,
                    "eigh_only_vram_mib": eigh_vram_mib,
                    "eigh_delta_vram_mib": eigh_delta_mib,
                    "ambient_dim": n * (n + 1) // 2 + sdp.m + (n - fwd.r_star) * (n - fwd.r_star + 1) // 2,
                }
                diffcp_arm = {
                    "status": "eigh_only_lower_bound",
                    "eigh_only_ms": eigh_only_ms,
                    "eigh_only_vram_mib": eigh_vram_mib,
                    "eigh_delta_vram_mib": eigh_delta_mib,
                    "ambient_dim": n * (n + 1) // 2 + sdp.m,
                }
                del X_dense, _ev, _ec
                torch.cuda.empty_cache()
            except Exception as exc:
                dopt_mf_arm = {"status": "oom", "error": str(exc)}
                diffcp_arm = {"status": "oom", "error": str(exc)}

        # --- Arm 4: Veto-1c (1-Step JFB & 10-Step Unrolled BM-ALM) ---
        V_star_act = fwd.U * fwd.Sigma.unsqueeze(0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        gC_jfb, _, jfb_inf = veto1c_unrolled_bm_alm_backward(
            sdp, V_star_act, fwd.y,
            lambda V_in: eval_loss_of_V(V_in, loss_u, loss_v, loss_T),
            K_steps=1, rho=10.0,
        )
        gC_u10, _, u10_inf = veto1c_unrolled_bm_alm_backward(
            sdp, V_star_act, fwd.y,
            lambda V_in: eval_loss_of_V(V_in, loss_u, loss_v, loss_T),
            K_steps=10, rho=10.0,
        )
        v1c_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        v1c_arm = {
            "jfb1_ms": jfb_inf["backward_ms"],
            "jfb1_cos_C": cosine_sim(gC_jfb, gC_qbm),
            "unroll10_ms": u10_inf["backward_ms"],
            "unroll10_cos_C": cosine_sim(gC_u10, gC_qbm),
            "bwd_peak_vram_mib": v1c_vram_mib,
        }

        row = {
            "tag": tag,
            "n": n,
            "m": sdp.m,
            "qbm": qbm_arm,
            "veto1a_2r": v1a_arm,
            "veto1b_dopt_dense": dopt_dense_arm,
            "veto1b_dopt_mf": dopt_mf_arm,
            "veto1b_diffcp": diffcp_arm,
            "veto1c": v1c_arm,
        }
        rows.append(row)
        print(
            f"[{tag}] n={n} m={sdp.m} r*={fwd.r_star} | "
            f"QBM bwd={qbm_arm['backward_ms']:.1f}ms e2e={qbm_arm['e2e_total_ms']:.1f}ms VRAM={qbm_bwd_vram_mib:.1f}MiB ({qbm_arm['minres_iters']}it) | "
            f"V1a(2r*) bwd={v1a_arm['backward_ms']:.1f}ms ({v1a_arm['minres_iters']}it, err={v1a_arm['rel_err_C_vs_qbm']:.2e}) | "
            f"dOPT-MF={dopt_mf_arm.get('backward_ms', dopt_mf_arm.get('eigh_only_ms', -1)):.1f}ms | "
            f"DiffCP={diffcp_arm.get('backward_ms', diffcp_arm.get('eigh_only_ms', -1)):.1f}ms | "
            f"V1c cos: JFB1={v1c_arm['jfb1_cos_C']:.4f} K10={v1c_arm['unroll10_cos_C']:.4f}",
            flush=True,
        )

    return {"scaling_rows": rows}


def run_exp_0a_4(cora: Dict, device: torch.device) -> Dict:
    """Exp 0a-4: Lanczos Dual-Slack Certificate + Rank-1 Saddle Escape + Polish Sensitivity."""
    print("\n" + "=" * 72)
    print("EXP 0a-4: Rank-1 Saddle Escape & Polish Sensitivity Microscope")
    print("=" * 72, flush=True)

    sub = extract_connected_subgraph(
        cora["n"], cora["edges"][:, 0], cora["edges"][:, 1], None,
        n_sub=150, seed=42, labels=cora["labels"],
    )
    sdp = build_constrained_graph_sdp(
        sub["n"], sub["u"], sub["v"], sub["w"], device=device,
        seed=42, n_pair_constraints=12, include_balance=True, labels=sub["labels"],
    )
    loss_u, loss_v, loss_T = make_sparse_argmin_loss(sdp, seed=101, max_pairs=500)

    # True global reference at overparameterized r_init = 20
    fwd_global = solve_qbm_forward(
        sdp, r_init=20, seed=42, alm_outer=30, alm_inner=80,
        alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=10, polish_tol=1e-12,
    )
    _, gxu_ref, ugxu_ref = eval_loss_and_GX_actions(
        fwd_global.U, fwd_global.Sigma, loss_u, loss_v, loss_T
    )
    Wp_ref, WM_ref, Wy_ref, _ = qbm_diffsdp_backward(
        sdp, fwd_global.U, fwd_global.Sigma, fwd_global.y, gxu_ref, ugxu_ref, tol=1e-12
    )
    gC_ref = factorized_grad_C_entries(
        fwd_global.U, fwd_global.Sigma, Wp_ref, WM_ref, sdp.c_row, sdp.c_col
    )
    V_glob = fwd_global.U * fwd_global.Sigma.unsqueeze(0)
    obj_global = float((V_glob * sdp.C_matmul(V_glob)).sum().item())

    # (A) Spurious local min trap at rank r_init = 2 (< r*) WITHOUT escape vs WITH escape
    fwd_trapped = solve_qbm_forward(
        sdp, r_init=2, seed=42, alm_outer=25, alm_inner=60,
        alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=6,
        polish_tol=1e-11, max_escapes=0,
    )
    V_trap = fwd_trapped.U * fwd_trapped.Sigma.unsqueeze(0)
    obj_trapped = float((V_trap * sdp.C_matmul(V_trap)).sum().item())

    fwd_escaped = solve_qbm_forward(
        sdp, r_init=2, seed=42, alm_outer=25, alm_inner=60,
        alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=8,
        polish_tol=1e-11, max_escapes=6,
    )
    V_esc = fwd_escaped.U * fwd_escaped.Sigma.unsqueeze(0)
    obj_escaped = float((V_esc * sdp.C_matmul(V_esc)).sum().item())

    _, gxu_tr, ugxu_tr = eval_loss_and_GX_actions(
        fwd_trapped.U, fwd_trapped.Sigma, loss_u, loss_v, loss_T
    )
    Wp_tr, WM_tr, _, _ = qbm_diffsdp_backward(
        sdp, fwd_trapped.U, fwd_trapped.Sigma, fwd_trapped.y, gxu_tr, ugxu_tr, tol=1e-10
    )
    gC_tr = factorized_grad_C_entries(
        fwd_trapped.U, fwd_trapped.Sigma, Wp_tr, WM_tr, sdp.c_row, sdp.c_col
    )

    _, gxu_es, ugxu_es = eval_loss_and_GX_actions(
        fwd_escaped.U, fwd_escaped.Sigma, loss_u, loss_v, loss_T
    )
    Wp_es, WM_es, _, _ = qbm_diffsdp_backward(
        sdp, fwd_escaped.U, fwd_escaped.Sigma, fwd_escaped.y, gxu_es, ugxu_es, tol=1e-10
    )
    gC_es = factorized_grad_C_entries(
        fwd_escaped.U, fwd_escaped.Sigma, Wp_es, WM_es, sdp.c_row, sdp.c_col
    )

    # (B) Polish step sensitivity p in {0, 1, 2, 3, 4, 5}
    fwd_unpol = solve_qbm_forward(
        sdp, r_init=20, seed=42, alm_outer=20, alm_inner=50,
        alm_tol=1e-4, rank_tol=1e-3, do_polish=False,
    )
    polish_curve = []
    for p_steps in [0, 1, 2, 3, 4, 5]:
        if p_steps == 0:
            U_p, S_p, y_p = fwd_unpol.U, fwd_unpol.Sigma, fwd_unpol.y
        else:
            U_p, S_p, y_p, _ = active_rank_newton_polish(
                sdp, fwd_unpol.U, fwd_unpol.Sigma, fwd_unpol.y,
                max_steps=p_steps, target_tol=1e-13,
            )
        su_n = float(sdp.S_V(y_p, U_p).norm().item())
        pr_n = float((sdp.A_VVt(U_p * S_p.unsqueeze(0)) - sdp.b).abs().max().item())
        _, gxu_p, ugxu_p = eval_loss_and_GX_actions(U_p, S_p, loss_u, loss_v, loss_T)
        Wp_p, WM_p, _, inf_p = qbm_diffsdp_backward(sdp, U_p, S_p, y_p, gxu_p, ugxu_p, tol=1e-11)
        gC_p = factorized_grad_C_entries(U_p, S_p, Wp_p, WM_p, sdp.c_row, sdp.c_col)
        polish_curve.append({
            "polish_steps": p_steps,
            "SU_norm": su_n,
            "prim_inf": pr_n,
            "rel_err_C_vs_ref": rel_err(gC_p, gC_ref),
            "cos_C_vs_ref": cosine_sim(gC_p, gC_ref),
            "minres_iters": inf_p["iters"],
        })
        print(
            f"  Polish steps={p_steps}: ||S*U||={su_n:.2e}, prim={pr_n:.2e}, "
            f"grad_rel_err={rel_err(gC_p, gC_ref):.2e}, cos={cosine_sim(gC_p, gC_ref):.6f}",
            flush=True,
        )

    saddle_summary = {
        "global_r_star": fwd_global.r_star,
        "global_obj": obj_global,
        "global_lam_min_S": fwd_global.lam_min_S,
        "trapped_r_init2": {
            "r_star": fwd_trapped.r_star,
            "obj": obj_trapped,
            "lam_min_S": fwd_trapped.lam_min_S,
            "grad_rel_err_vs_global": rel_err(gC_tr, gC_ref),
            "grad_cos_vs_global": cosine_sim(gC_tr, gC_ref),
        },
        "escaped_from_r_init2": {
            "r_star": fwd_escaped.r_star,
            "saddle_escapes": fwd_escaped.saddle_escapes,
            "obj": obj_escaped,
            "lam_min_S": fwd_escaped.lam_min_S,
            "grad_rel_err_vs_global": rel_err(gC_es, gC_ref),
            "grad_cos_vs_global": cosine_sim(gC_es, gC_ref),
        },
    }
    print(
        f"Saddle Escape Test: global(r*={fwd_global.r_star}, obj={obj_global:.4f}, lam_S={fwd_global.lam_min_S:.2e}) | "
        f"trapped(r=2, obj={obj_trapped:.4f}, lam_S={fwd_trapped.lam_min_S:.2e}, grad_cos={saddle_summary['trapped_r_init2']['grad_cos_vs_global']:.4f}) -> "
        f"escaped(escapes={fwd_escaped.saddle_escapes}, r*={fwd_escaped.r_star}, obj={obj_escaped:.4f}, lam_S={fwd_escaped.lam_min_S:.2e}, "
        f"grad_err={saddle_summary['escaped_from_r_init2']['grad_rel_err_vs_global']:.2e})",
        flush=True,
    )
    return {"saddle_escape": saddle_summary, "polish_sensitivity": polish_curve}


def run_exp_0a_2b_kappa_sweep(cora: Dict, device: torch.device) -> Dict:
    """Exp 0a-2b (External Review P0 #3): Controlled kappa(Sigma) in {1, 10, 10^2, 10^3}
    microscope comparing QBM-DiffSDP (M_dot + QR/SVD J_M decoupling) vs Veto-1a+
    (Bellon et al. SIOPT 2024 arXiv:2210.08387 horizontal space projection at active rank r*).
    Constructs exact globally optimal strictly complementary SDPs (||S*U||_F = 0, A(X*)=b,
    lam_min(S_perp) > 0) with exact prescribed kappa(Sigma) = sigma_1 / sigma_{r*}.
    """
    print("\n" + "=" * 72)
    print("EXP 0a-2b: Veto-1a+ (Bellon SIOPT'24) vs QBM-DiffSDP across kappa(Sigma) in {1,10,10^2,10^3}")
    print("=" * 72, flush=True)

    n = 250
    r_star = 6
    sub = extract_connected_subgraph(
        cora["n"], cora["edges"][:, 0], cora["edges"][:, 1], None,
        n_sub=n, seed=42, labels=cora["labels"],
    )
    # Build graph Laplacian L_g + mu I as strictly SPD S_0 on Cora-250 graph
    u_t = torch.tensor(sub["u"], dtype=torch.long, device=device)
    v_t = torch.tensor(sub["v"], dtype=torch.long, device=device)
    A_dense = torch.zeros((n, n), dtype=torch.float64, device=device)
    A_dense[u_t, v_t] = 1.0
    A_dense[v_t, u_t] = 1.0
    deg = A_dense.sum(dim=1)
    L_g = torch.diag(deg) - A_dense
    S0 = L_g + 0.25 * torch.eye(n, dtype=torch.float64, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    U, _ = torch.linalg.qr(torch.randn((n, r_star), dtype=torch.float64, device=device, generator=gen))
    # Strictly complementary dual slack S* = P_perp S0 P_perp (exact rank n - r*, S* U = 0!)
    P_perp_mat = torch.eye(n, dtype=torch.float64, device=device) - U @ U.T
    S_star = P_perp_mat @ S0 @ P_perp_mat
    S_star = 0.5 * (S_star + S_star.T)

    # Pairwise & balance constraint indices
    pair_i = u_t[:20]
    pair_j = v_t[:20]
    one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)
    g1 = torch.zeros((1, n), dtype=torch.float64, device=device)
    g2 = torch.zeros((1, n), dtype=torch.float64, device=device)
    g1[0, : n // 2] = 1.0 / math.sqrt(n // 2)
    g2[0, n // 2 :] = 1.0 / math.sqrt(n - n // 2)
    lr_u = torch.cat([one_vec, g1], dim=0)
    lr_v = torch.cat([one_vec, g2], dim=0)

    # Fixed dual multipliers y*
    m_total = n + 20 + 2
    y_star = torch.randn(m_total, dtype=torch.float64, device=device, generator=gen) * 0.5

    # Build exact C = S* + A*(y*)
    # Temporary SDP just to evaluate A*(y*)
    dummy_sdp = StructuredSDP(
        n=n, c_row=u_t, c_col=v_t, c_val=torch.zeros_like(u_t, dtype=torch.float64),
        unit_diag=True, pair_i=pair_i, pair_j=pair_j, b_pair=torch.zeros(20, dtype=torch.float64, device=device),
        lr_u=lr_u, lr_v=lr_v, b_lr=torch.zeros(2, dtype=torch.float64, device=device),
        device=device,
    )
    C_dense = S_star + dummy_sdp.AT_y_dense(y_star)
    C_dense = 0.5 * (C_dense + C_dense.T)
    # Extract COO of C_dense (small n=250)
    mask_off = ~torch.eye(n, dtype=torch.bool, device=device)
    c_row, c_col = torch.where(mask_off)
    c_val = C_dense[c_row, c_col]
    c_diag = torch.diagonal(C_dense).clone()

    # Fixed sparse argmin loss pairs
    loss_u = u_t[: min(500, u_t.numel())]
    loss_v = v_t[: min(500, v_t.numel())]
    loss_T = torch.empty(loss_u.numel(), dtype=torch.float64, device=device).uniform_(-0.5, 0.5, generator=gen)

    rows = []
    for kappa in [1.0, 10.0, 100.0, 1000.0]:
        Sigma = torch.logspace(0.0, -math.log10(kappa), r_star, dtype=torch.float64, device=device)
        # Normalize so tr(X*) = n
        Sigma = Sigma * math.sqrt(n / float((Sigma * Sigma).sum().item()))
        V_act = U * Sigma.unsqueeze(0)
        b_exact = dummy_sdp.A_VVt(V_act)

        sdp = StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val, c_diag=c_diag,
            unit_diag=True, b_diag=b_exact[:n],
            pair_i=pair_i, pair_j=pair_j, b_pair=b_exact[n : n + 20],
            lr_u=lr_u, lr_v=lr_v, b_lr=b_exact[n + 20 :],
            device=device,
        )

        # QBM-DiffSDP (exact reference at tol=1e-12, and timed at tol=1e-10)
        _, gxu, ugxu = eval_loss_and_GX_actions(U, Sigma, loss_u, loss_v, loss_T)
        Wp_ref, WM_ref, Wy_ref, _ = qbm_diffsdp_backward(
            sdp, U, Sigma, y_star, gxu, ugxu, tol=1e-13, max_iter=2000
        )
        dC_ref = factorized_grad_C_dense(U, Sigma, Wp_ref, WM_ref)
        db_ref = -Wy_ref

        Wp_q, WM_q, Wy_q, inf_q = qbm_diffsdp_backward(
            sdp, U, Sigma, y_star, gxu, ugxu, tol=1e-10, max_iter=2000
        )
        dC_q = factorized_grad_C_dense(U, Sigma, Wp_q, WM_q)

        # Veto-1a+ (Bellon et al. SIOPT 2024 horizontal projection)
        G_X_V = eval_GX_V(V_act, loss_u, loss_v, loss_T)
        WH_b, Wy_b, inf_b = veto1a_plus_bellon_horizontal_backward(
            sdp, U, Sigma, y_star, G_X_V, tol=1e-10, max_iter=2000, use_precond=True
        )
        dC_b = -(WH_b @ V_act.T + V_act @ WH_b.T)
        db_b = -Wy_b

        rec = {
            "kappa_Sigma": kappa,
            "n": n,
            "m": m_total,
            "r_star": r_star,
            "qbm_iters": inf_q["iters"],
            "qbm_backward_ms": inf_q["backward_ms"],
            "qbm_rel_err_C": rel_err(dC_q, dC_ref),
            "qbm_3block_rel_res": inf_q["full_3block_rel_res"],
            "bellon_v1ap_iters": inf_b["iters"],
            "bellon_v1ap_backward_ms": inf_b["backward_ms"],
            "bellon_v1ap_rel_res": inf_b["rel_res"],
            "bellon_v1ap_converged": inf_b["converged"],
            "bellon_v1ap_rel_err_C": rel_err(dC_b, dC_ref),
            "bellon_v1ap_rel_err_b": rel_err(db_b, db_ref),
            "iter_speedup_vs_bellon": inf_b["iters"] / max(inf_q["iters"], 1),
            "wall_speedup_vs_bellon": inf_b["backward_ms"] / max(inf_q["backward_ms"], 1e-6),
        }
        rows.append(rec)
        print(
            f"[kappa={kappa:6.1f}] QBM: {inf_q['iters']:4d}it {inf_q['backward_ms']:6.1f}ms err={rec['qbm_rel_err_C']:.2e} | "
            f"Veto-1a+ (Bellon): {inf_b['iters']:4d}it {inf_b['backward_ms']:6.1f}ms err={rec['bellon_v1ap_rel_err_C']:.2e} "
            f"conv={inf_b['converged']} | speedup={rec['wall_speedup_vs_bellon']:.2f}x ({rec['iter_speedup_vs_bellon']:.2f}x iters)",
            flush=True,
        )
    return {"kappa_rows": rows}


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Stage-0a MUST run on A100 CUDA GPU!"
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Running AR107-04 Stage-0a Microscope on {gpu_name} | torch {torch.__version__}", flush=True)

    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_STAGE0A_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0a_results.json"
    )

    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    citeseer = load_planetoid(os.path.join(data_root, "planetoid"), "citeseer")
    g14 = load_gset_graph(os.path.join(data_root, "G14.txt"))
    g43 = load_gset_graph(os.path.join(data_root, "G43.txt"))
    g22 = load_gset_graph(os.path.join(data_root, "G22.txt"))

    exp1 = run_exp_0a_1(cora, g14, device)
    exp2 = run_exp_0a_2(cora, g43, device)
    exp2b = run_exp_0a_2b_kappa_sweep(cora, device)
    exp3 = run_exp_0a_3(cora, citeseer, g43, g22, device)
    exp4 = run_exp_0a_4(cora, device)

    # Evaluate every Stage-0a Hard STOP criterion from scope.json
    max_sym = max(x["symmetry_rel_err"] for x in exp1["instances"])
    max_dopt_C = max(
        x["vs_dopt_dense"]["rel_err_C"] for x in exp1["instances"] if "rel_err_C" in x["vs_dopt_dense"]
    )
    max_fd_C = max(x["vs_finite_diff"]["rel_err_C"] for x in exp1["instances"])
    max_fd_b = max(x["vs_finite_diff"]["rel_err_b"] for x in exp1["instances"])

    max_v1c_jfb1_cos = max(x["summary"]["best_v1c_jfb1_cos_C"] for x in exp2["instances"])
    max_v1c_k10_cos = max(x["summary"]["best_v1c_unroll10_cos_C"] for x in exp2["instances"])

    best_v1a_speedup = max(x["summary"]["speedup_bwd_vs_best_v1a_exact"] for x in exp2["instances"])
    best_v1a_err_cut = max(x["summary"]["err_cut_vs_best_v1a_inexact"] for x in exp2["instances"])

    # Scaling speedup / VRAM cut vs Veto-1b (dOPT-Dense OOM + dOPT-MF / DiffCP) at n=500 and n=1000
    row_500 = next(r for r in exp3["scaling_rows"] if r["n"] == 500)
    row_1000 = next(r for r in exp3["scaling_rows"] if r["n"] == 1000)
    sp_vs_dopt_1000 = (
        row_1000["veto1b_dopt_mf"].get("backward_ms", float("nan"))
        / max(row_1000["qbm"]["backward_ms"], 1e-6)
    )
    sp_vs_diffcp_1000 = (
        row_1000["veto1b_diffcp"].get("backward_ms", float("nan"))
        / max(row_1000["qbm"]["backward_ms"], 1e-6)
    )
    vram_cut_peak_1000 = (
        row_1000["veto1b_dopt_mf"].get("bwd_peak_vram_mib", float("nan"))
        / max(row_1000["qbm"]["bwd_peak_vram_mib"], 1e-6)
    )
    vram_cut_delta_1000 = (
        row_1000["veto1b_dopt_mf"].get("bwd_delta_vram_mib", float("nan"))
        / max(row_1000["qbm"]["bwd_delta_vram_mib"], 1e-3)
    )
    dopt_dense_oom_by_500 = row_500["veto1b_dopt_dense"].get("status", "").startswith("oom")

    gate_checks = {
        "sym_lt_1e12": max_sym < 1e-12,
        "max_symmetry_rel_err": max_sym,
        "dopt_grad_lt_1e8": max_dopt_C < 1e-8,
        "max_dopt_rel_err_C": max_dopt_C,
        "fd_grad_lt_1e8": max(max_fd_C, max_fd_b) < 1e-8,
        "max_fd_rel_err_C": max_fd_C,
        "max_fd_rel_err_b": max_fd_b,
        "veto1c_jfb1_cos_le_092": max_v1c_jfb1_cos <= 0.92,
        "max_veto1c_jfb1_cos": max_v1c_jfb1_cos,
        "veto1c_unroll10_cos_le_092": max_v1c_k10_cos <= 0.92,
        "max_veto1c_unroll10_cos": max_v1c_k10_cos,
        "beats_veto1a_2x_or_10x_err": (best_v1a_speedup >= 2.0) or (best_v1a_err_cut >= 10.0),
        "max_bwd_speedup_vs_veto1a_exact": best_v1a_speedup,
        "max_err_cut_vs_veto1a_inexact": best_v1a_err_cut,
        "beats_veto1b_10x_by_n1000": (
            sp_vs_dopt_1000 >= 10.0
            or sp_vs_diffcp_1000 >= 10.0
            or vram_cut_delta_1000 >= 10.0
            or (dopt_dense_oom_by_500 and vram_cut_delta_1000 >= 10.0)
        ),
        "dopt_dense_oom_by_n500": dopt_dense_oom_by_500,
        "speedup_vs_dopt_mf_n1000": sp_vs_dopt_1000,
        "speedup_vs_diffcp_n1000": sp_vs_diffcp_1000,
        "vram_cut_peak_vs_dopt_mf_n1000": vram_cut_peak_1000,
        "vram_cut_delta_vs_dopt_mf_n1000": vram_cut_delta_1000,
    }
    all_pass = (
        gate_checks["sym_lt_1e12"]
        and gate_checks["dopt_grad_lt_1e8"]
        and gate_checks["fd_grad_lt_1e8"]
        and gate_checks["veto1c_jfb1_cos_le_092"]
        and gate_checks["veto1c_unroll10_cos_le_092"]
        and gate_checks["beats_veto1a_2x_or_10x_err"]
        and gate_checks["beats_veto1b_10x_by_n1000"]
    )
    gate_checks["stage0a_all_pass"] = all_pass

    payload = {
        "idea_id": "AR107-04",
        "stage": "stage0a_microscope",
        "probe_seed": 42,
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "outer_dtype": "torch.float64",
        },
        "total_wall_clock_sec": time.perf_counter() - t_start,
        "gate_checks": gate_checks,
        "exp_0a_1_exact_equivalence": exp1,
        "exp_0a_2_veto1a_1c_showdown": exp2,
        "exp_0a_2b_kappa_vs_bellon": exp2b,
        "exp_0a_3_scaling_wall": exp3,
        "exp_0a_4_saddle_escape_polish": exp4,
    }
    atomic_write_json(out_path, payload)
    print("\n" + "=" * 72)
    print("STAGE-0a GATE SUMMARY:")
    print(json.dumps(gate_checks, indent=2))
    print(f"Saved raw results to {out_path} in {payload['total_wall_clock_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
