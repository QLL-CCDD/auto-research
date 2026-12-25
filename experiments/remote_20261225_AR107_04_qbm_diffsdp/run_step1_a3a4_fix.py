#!/usr/bin/env python3
"""AR107-04 Gate-1 HOLD Step-1 Surgical Fix Verification (A4 + A3):
  - A4 fix: Zero redundant Lanczos in qbm_diffsdp_backward (reuses cached forward lam_min_S_perp)
            + QR-accelerated thin SVD of J_M.
  - A3 fix: Diagonally balanced BM-ALM penalty + rank-adaptive active-face Newton-KKT polish
            with warm refinement so ALL 6 real graphs (n=100..3327) reach SU_norm < 1e-9 & lam_min_S >= -1e-6;
            plus diagonal SPD preconditioning added to dOPT-MF (G8 parity).
  - Transparent head-to-head on ALL 6 real graphs: QBM-DiffSDP vs Bellon SIOPT'24 (Veto-1a+)
    vs Veto-1a (2r* Tikhonov) vs dOPT-MF (precond) vs DiffCP vs Veto-1c (dL/dC and dL/db).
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from baselines_stage0a import (
    diffcp_hsde_backward,
    dopt_ambient_dense_backward,
    dopt_ambient_mf_backward,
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
    StructuredSDP,
    factorized_grad_C_dense,
    factorized_grad_C_entries,
    qbm_diffsdp_backward,
    solve_qbm_forward,
)
from run_stage0a import (
    cosine_sim,
    eval_GX_dense,
    eval_GX_V,
    eval_loss_and_GX_actions,
    eval_loss_of_V,
    make_sparse_argmin_loss,
    rel_err,
)


def run_step1_real_graphs(cora: Dict, citeseer: Dict, g43: Tuple, device: torch.device) -> Dict:
    print("\n" + "=" * 78)
    print("STEP-1 (A4 + A3): All 6 Real Graphs — Forward Polish Convergence & Head-to-Head")
    print("=" * 78, flush=True)

    configs = [
        ("cora_sub_100", "cora_sub", 100, 10),
        ("cora_sub_250", "cora_sub", 250, 20),
        ("cora_sub_500", "cora_sub", 500, 30),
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
        r_init = max(14, min(28, int(math.ceil(math.sqrt(2.0 * n)))))
        loss_u, loss_v, loss_T = make_sparse_argmin_loss(sdp, seed=101, max_pairs=2000)

        # --- Forward with A3 diagonally balanced BM-ALM + rank-adaptive Newton polish ---
        torch.cuda.empty_cache()
        fwd = solve_qbm_forward(
            sdp, r_init=r_init, seed=42,
            alm_outer=45, alm_inner=100, alm_tol=1e-5, rank_tol=1e-3,
            do_polish=True, polish_steps=15, polish_tol=1e-11,
            lanczos_steps=30, max_escapes=4,
        )
        kappa_sig = float((fwd.Sigma[0] / fwd.Sigma[-1].clamp_min(1e-30)).item())

        # --- Arm 1: QBM-DiffSDP (A4 fixed: lam_min_S_perp reused from forward, ZERO duplicate Lanczos!) ---
        torch.cuda.empty_cache()
        base_qbm_vram = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        _, G_X_U, U_GX_U = eval_loss_and_GX_actions(fwd.U, fwd.Sigma, loss_u, loss_v, loss_T)
        Wp, WM, Wy, qbm_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U,
            tol=1e-10, max_iter=2000, use_precond=True,
            check_lanczos=False, lam_min_S_perp=fwd.lam_min_S_perp,
        )
        qbm_pk = torch.cuda.max_memory_allocated(device)
        gC_qbm = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, sdp.c_row, sdp.c_col)
        gb_qbm = -Wy

        qbm_arm = {
            "r_star": fwd.r_star,
            "kappa_Sigma": kappa_sig,
            "SU_norm": fwd.SU_norm,
            "prim_inf": fwd.prim_inf,
            "lam_min_S": fwd.lam_min_S,
            "lam_min_S_perp": fwd.lam_min_S_perp,
            "polish_ok_1e9": (fwd.SU_norm < 1e-9 and fwd.prim_inf < 1e-9 and fwd.lam_min_S >= -1e-6),
            "saddle_escapes": fwd.saddle_escapes,
            "forward_total_ms": fwd.timings_ms["forward_total_ms"],
            "forward_breakdown_ms": fwd.timings_ms,
            "backward_ms": qbm_inf["backward_ms"],
            "e2e_total_ms": fwd.timings_ms["forward_total_ms"] + qbm_inf["backward_ms"],
            "minres_iters": qbm_inf["iters"],
            "converged": qbm_inf["converged"],
            "full_3block_rel_res": qbm_inf["full_3block_rel_res"],
            "sigma_min_JM": qbm_inf["sigma_min_JM"],
            "delta_perp_triggered": qbm_inf["delta_perp_triggered"],
            "bwd_delta_vram_mib": max(0, qbm_pk - base_qbm_vram) / (1024.0 ** 2),
        }

        # --- Arm 2: Veto-1a+ (Bellon et al. SIOPT 2024 horizontal projection at exact same active rank r*) ---
        V_act = fwd.U * fwd.Sigma.unsqueeze(0)
        G_X_V_act = eval_GX_V(V_act, loss_u, loss_v, loss_T)
        torch.cuda.empty_cache()
        base_bel_vram = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        WH_b, Wy_b, bel_inf = veto1a_plus_bellon_horizontal_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_V_act, tol=1e-10, max_iter=2000, use_precond=True
        )
        bel_pk = torch.cuda.max_memory_allocated(device)
        gC_bel = -(
            (WH_b[sdp.c_row] * V_act[sdp.c_col]).sum(dim=1)
            + (V_act[sdp.c_row] * WH_b[sdp.c_col]).sum(dim=1)
        )
        gb_bel = -Wy_b
        bellon_arm = {
            "r_used": fwd.r_star,
            "backward_ms": bel_inf["backward_ms"],
            "minres_iters": bel_inf["iters"],
            "converged": bel_inf["converged"],
            "rel_res": bel_inf["rel_res"],
            "rel_err_C_vs_qbm": rel_err(gC_bel, gC_qbm),
            "rel_err_b_vs_qbm": rel_err(gb_bel, gb_qbm),
            "bwd_delta_vram_mib": max(0, bel_pk - base_bel_vram) / (1024.0 ** 2),
            "wall_speedup_qbm_vs_bellon": bel_inf["backward_ms"] / max(qbm_inf["backward_ms"], 1e-6),
            "iter_speedup_qbm_vs_bellon": bel_inf["iters"] / max(qbm_inf["iters"], 1),
        }

        # --- Arm 3: Veto-1a (Tikhonov full-(V,y) MINRES at r = 2 r*, lam=1e-6) ---
        r_over = 2 * fwd.r_star
        gen = torch.Generator(device=device)
        gen.manual_seed(777)
        Q_rot, _ = torch.linalg.qr(torch.randn((r_over, r_over), dtype=torch.float64, device=device, generator=gen))
        V_pad = torch.zeros((n, r_over), dtype=torch.float64, device=device)
        V_pad[:, : fwd.r_star] = V_act
        V_2r = V_pad @ Q_rot
        G_X_V2 = eval_GX_V(V_2r, loss_u, loss_v, loss_T)
        torch.cuda.empty_cache()
        base_v1a_vram = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        WV_a, Wy_a, v1a_inf = veto1a_tikhonov_full_vy_backward(
            sdp, V_2r, fwd.y, G_X_V2, lam_tikh=1e-6, tol=1e-10, max_iter=2000, use_precond=True
        )
        v1a_pk = torch.cuda.max_memory_allocated(device)
        gC_v1a = -(
            (WV_a[sdp.c_row] * V_2r[sdp.c_col]).sum(dim=1)
            + (V_2r[sdp.c_row] * WV_a[sdp.c_col]).sum(dim=1)
        )
        gb_v1a = -Wy_a
        v1a_arm = {
            "r_used": r_over,
            "backward_ms": v1a_inf["backward_ms"],
            "minres_iters": v1a_inf["iters"],
            "converged": v1a_inf["converged"],
            "rel_res": v1a_inf["rel_res"],
            "rel_err_C_vs_qbm": rel_err(gC_v1a, gC_qbm),
            "rel_err_b_vs_qbm": rel_err(gb_v1a, gb_qbm),
            "bwd_delta_vram_mib": max(0, v1a_pk - base_v1a_vram) / (1024.0 ** 2),
            "wall_speedup_qbm_vs_v1a": v1a_inf["backward_ms"] / max(qbm_inf["backward_ms"], 1e-6),
            "iter_speedup_qbm_vs_v1a": v1a_inf["iters"] / max(qbm_inf["iters"], 1),
        }

        # --- Arm 4: Veto-1b dOPT-MF (WITH diagonal SPD precond!) & DiffCP ---
        dopt_mf_arm = {}
        diffcp_arm = {}
        if n <= 1000:
            torch.cuda.empty_cache()
            base_amb = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            X_star = V_act @ V_act.T
            S_star = sdp.C_dense() - sdp.AT_y_dense(fwd.y)
            G_X = eval_GX_dense(X_star, loss_u, loss_v, loss_T)
            dC_dmf, db_dmf, dmf_inf = dopt_ambient_mf_backward(
                sdp, X_star, S_star, G_X, tol=1e-9, max_iter=2500, time_limit_s=25.0
            )
            pk_dmf = torch.cuda.max_memory_allocated(device)
            dopt_mf_arm = {
                "preconditioned": True,
                "backward_ms": dmf_inf["backward_ms"],
                "iters": dmf_inf["iters"],
                "converged": dmf_inf["converged"],
                "rel_res": dmf_inf["rel_res"],
                "rel_err_C_vs_qbm": rel_err(dC_dmf[sdp.c_row, sdp.c_col], gC_qbm),
                "rel_err_b_vs_qbm": rel_err(db_dmf, gb_qbm),
                "bwd_delta_vram_mib": max(0, pk_dmf - base_amb) / (1024.0 ** 2),
                "wall_speedup_qbm_vs_dopt_mf": dmf_inf["backward_ms"] / max(qbm_inf["backward_ms"], 1e-6),
            }

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            dC_dcp, db_dcp, dcp_inf = diffcp_hsde_backward(
                sdp, X_star, S_star, G_X, tol=1e-9, max_iter=2500, time_limit_s=25.0
            )
            pk_dcp = torch.cuda.max_memory_allocated(device)
            diffcp_arm = {
                "backward_ms": dcp_inf["backward_ms"],
                "iters": dcp_inf["iters"],
                "converged": dcp_inf["converged"],
                "rel_res": dcp_inf["rel_res"],
                "rel_err_C_vs_qbm": rel_err(dC_dcp[sdp.c_row, sdp.c_col], gC_qbm),
                "bwd_delta_vram_mib": max(0, pk_dcp - base_amb) / (1024.0 ** 2),
                "wall_speedup_qbm_vs_diffcp": dcp_inf["backward_ms"] / max(qbm_inf["backward_ms"], 1e-6),
            }
            del X_star, S_star, G_X
            torch.cuda.empty_cache()
        else:
            torch.cuda.empty_cache()
            base_amb = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            X_dense = V_act @ V_act.T
            _ev, _ec = torch.linalg.eigh(X_dense)
            torch.cuda.synchronize(device)
            eigh_ms = (time.perf_counter() - t0) * 1000.0
            pk_eigh = torch.cuda.max_memory_allocated(device)
            dopt_mf_arm = {
                "status": "eigh_only_lower_bound",
                "eigh_only_ms": eigh_ms,
                "eigh_delta_vram_mib": max(0, pk_eigh - base_amb) / (1024.0 ** 2),
            }
            diffcp_arm = dict(dopt_mf_arm)
            del X_dense, _ev, _ec
            torch.cuda.empty_cache()

        # --- Arm 5: Veto-1c (JFB1 / K=10) on BOTH dL/dC and dL/db ---
        gC_jfb, gb_jfb, jfb_inf = veto1c_unrolled_bm_alm_backward(
            sdp, V_act, fwd.y, lambda V_in: eval_loss_of_V(V_in, loss_u, loss_v, loss_T),
            K_steps=1, rho=10.0,
        )
        gC_u10, gb_u10, u10_inf = veto1c_unrolled_bm_alm_backward(
            sdp, V_act, fwd.y, lambda V_in: eval_loss_of_V(V_in, loss_u, loss_v, loss_T),
            K_steps=10, rho=10.0,
        )
        v1c_arm = {
            "jfb1_ms": jfb_inf["backward_ms"],
            "jfb1_cos_C": cosine_sim(gC_jfb, gC_qbm),
            "jfb1_cos_b": cosine_sim(gb_jfb, gb_qbm),
            "jfb1_rel_err_b": rel_err(gb_jfb, gb_qbm),
            "u10_ms": u10_inf["backward_ms"],
            "u10_cos_C": cosine_sim(gC_u10, gC_qbm),
            "u10_cos_b": cosine_sim(gb_u10, gb_qbm),
        }

        row = {
            "tag": tag,
            "n": n,
            "m": sdp.m,
            "qbm": qbm_arm,
            "bellon_v1ap": bellon_arm,
            "veto1a_2r": v1a_arm,
            "dopt_mf_precond": dopt_mf_arm,
            "diffcp": diffcp_arm,
            "veto1c": v1c_arm,
        }
        rows.append(row)
        print(
            f"[{tag:18s}] r*={fwd.r_star:2d} kap={kappa_sig:6.1f} | SU={fwd.SU_norm:.2e} prim={fwd.prim_inf:.2e} lamS={fwd.lam_min_S:.2e} ok={qbm_arm['polish_ok_1e9']} | "
            f"QBM={qbm_arm['backward_ms']:6.1f}ms/{qbm_arm['minres_iters']:4d}it ({qbm_arm['bwd_delta_vram_mib']:.1f}MiB) | "
            f"Bellon={bellon_arm['backward_ms']:6.1f}ms/{bellon_arm['minres_iters']:4d}it ({bellon_arm['wall_speedup_qbm_vs_bellon']:.2f}x wall, {bellon_arm['iter_speedup_qbm_vs_bellon']:.2f}x it) | "
            f"V1a={v1a_arm['backward_ms']:6.1f}ms/{v1a_arm['minres_iters']:4d}it ({v1a_arm['wall_speedup_qbm_vs_v1a']:.2f}x) | "
            f"dOPT-MF={dopt_mf_arm.get('backward_ms', dopt_mf_arm.get('eigh_only_ms', -1)):6.1f}ms(conv={dopt_mf_arm.get('converged', 'lb')}) | "
            f"JFB1 cosC={v1c_arm['jfb1_cos_C']:.3f} cosb={v1c_arm['jfb1_cos_b']:.3f}",
            flush=True,
        )

    return {"real_graph_rows": rows}


def run_step1_kappa_sweep_a4(cora: Dict, device: torch.device) -> Dict:
    """Re-run Exp 0a-2b (kappa in {1, 10, 100, 1000}) with A4 fix (no duplicate Lanczos in backward)."""
    print("\n" + "=" * 78)
    print("STEP-1 (A4): Controlled kappa(Sigma) Sweep — QBM-DiffSDP (A4 Fixed) vs Bellon SIOPT'24")
    print("=" * 78, flush=True)

    n = 250
    r_star = 6
    sub = extract_connected_subgraph(
        cora["n"], cora["edges"][:, 0], cora["edges"][:, 1], None,
        n_sub=n, seed=42, labels=cora["labels"],
    )
    u_t = torch.tensor(sub["u"], dtype=torch.long, device=device)
    v_t = torch.tensor(sub["v"], dtype=torch.long, device=device)
    A_dense = torch.zeros((n, n), dtype=torch.float64, device=device)
    A_dense[u_t, v_t] = 1.0
    A_dense[v_t, u_t] = 1.0
    L_g = torch.diag(A_dense.sum(dim=1)) - A_dense
    S0 = L_g + 0.25 * torch.eye(n, dtype=torch.float64, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(2026)
    U, _ = torch.linalg.qr(torch.randn((n, r_star), dtype=torch.float64, device=device, generator=gen))
    P_perp_mat = torch.eye(n, dtype=torch.float64, device=device) - U @ U.T
    S_star = 0.5 * (P_perp_mat @ S0 @ P_perp_mat + (P_perp_mat @ S0 @ P_perp_mat).T)
    # True lam_min(S_perp) known from S0 >= 0.25 I
    lam_perp_cached = 0.25

    pair_i = u_t[:20]
    pair_j = v_t[:20]
    one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)
    g1 = torch.zeros((1, n), dtype=torch.float64, device=device)
    g2 = torch.zeros((1, n), dtype=torch.float64, device=device)
    g1[0, : n // 2] = 1.0 / math.sqrt(n // 2)
    g2[0, n // 2 :] = 1.0 / math.sqrt(n - n // 2)
    lr_u = torch.cat([one_vec, g1], dim=0)
    lr_v = torch.cat([one_vec, g2], dim=0)

    m_total = n + 20 + 2
    y_star = torch.randn(m_total, dtype=torch.float64, device=device, generator=gen) * 0.5
    dummy_sdp = StructuredSDP(
        n=n, c_row=u_t, c_col=v_t, c_val=torch.zeros_like(u_t, dtype=torch.float64),
        unit_diag=True, pair_i=pair_i, pair_j=pair_j, b_pair=torch.zeros(20, dtype=torch.float64, device=device),
        lr_u=lr_u, lr_v=lr_v, b_lr=torch.zeros(2, dtype=torch.float64, device=device),
        device=device,
    )
    C_dense = 0.5 * ((S_star + dummy_sdp.AT_y_dense(y_star)) + (S_star + dummy_sdp.AT_y_dense(y_star)).T)
    mask_off = ~torch.eye(n, dtype=torch.bool, device=device)
    c_row, c_col = torch.where(mask_off)
    c_val = C_dense[c_row, c_col]
    c_diag = torch.diagonal(C_dense).clone()

    loss_u = u_t[: min(500, u_t.numel())]
    loss_v = v_t[: min(500, v_t.numel())]
    loss_T = torch.empty(loss_u.numel(), dtype=torch.float64, device=device).uniform_(-0.5, 0.5, generator=gen)

    rows = []
    for kappa in [1.0, 10.0, 100.0, 1000.0]:
        Sigma = torch.logspace(0.0, -math.log10(kappa), r_star, dtype=torch.float64, device=device)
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

        _, gxu, ugxu = eval_loss_and_GX_actions(U, Sigma, loss_u, loss_v, loss_T)
        Wp_ref, WM_ref, Wy_ref, _ = qbm_diffsdp_backward(
            sdp, U, Sigma, y_star, gxu, ugxu, tol=1e-13, max_iter=2000,
            check_lanczos=False, lam_min_S_perp=lam_perp_cached,
        )
        dC_ref = factorized_grad_C_dense(U, Sigma, Wp_ref, WM_ref)
        db_ref = -Wy_ref

        # Warmup both QBM and Bellon once on kappa=1.0 to remove one-time CUDA JIT bias
        G_X_V = eval_GX_V(V_act, loss_u, loss_v, loss_T)
        if kappa == 1.0:
            _ = qbm_diffsdp_backward(
                sdp, U, Sigma, y_star, gxu, ugxu, tol=1e-10, max_iter=2000,
                check_lanczos=False, lam_min_S_perp=lam_perp_cached,
            )
            _ = veto1a_plus_bellon_horizontal_backward(
                sdp, U, Sigma, y_star, G_X_V, tol=1e-10, max_iter=2000, use_precond=True
            )

        # Timed QBM-DiffSDP (A4 fixed: zero duplicate Lanczos)
        Wp_q, WM_q, Wy_q, inf_q = qbm_diffsdp_backward(
            sdp, U, Sigma, y_star, gxu, ugxu, tol=1e-10, max_iter=2000,
            check_lanczos=False, lam_min_S_perp=lam_perp_cached,
        )
        dC_q = factorized_grad_C_dense(U, Sigma, Wp_q, WM_q)

        # Timed Bellon SIOPT'24 (Veto-1a+)
        WH_b, Wy_b, inf_b = veto1a_plus_bellon_horizontal_backward(
            sdp, U, Sigma, y_star, G_X_V, tol=1e-10, max_iter=2000, use_precond=True
        )
        dC_b = -(WH_b @ V_act.T + V_act @ WH_b.T)
        db_b = -Wy_b

        rec = {
            "kappa_Sigma": kappa,
            "qbm_iters": inf_q["iters"],
            "qbm_backward_ms": inf_q["backward_ms"],
            "qbm_rel_err_C": rel_err(dC_q, dC_ref),
            "bellon_iters": inf_b["iters"],
            "bellon_backward_ms": inf_b["backward_ms"],
            "bellon_rel_err_C": rel_err(dC_b, dC_ref),
            "bellon_rel_err_b": rel_err(db_b, db_ref),
            "iter_speedup_vs_bellon": inf_b["iters"] / max(inf_q["iters"], 1),
            "wall_speedup_vs_bellon": inf_b["backward_ms"] / max(inf_q["backward_ms"], 1e-6),
        }
        rows.append(rec)
        print(
            f"[kappa={kappa:6.1f}] QBM(A4): {inf_q['iters']:4d}it {inf_q['backward_ms']:6.1f}ms | "
            f"Bellon: {inf_b['iters']:4d}it {inf_b['backward_ms']:6.1f}ms | "
            f"speedup={rec['wall_speedup_vs_bellon']:.2f}x wall ({rec['iter_speedup_vs_bellon']:.2f}x iters)",
            flush=True,
        )
    return {"kappa_rows": rows}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_STEP1_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0a_a3a4_fix.json"
    )
    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    citeseer = load_planetoid(os.path.join(data_root, "planetoid"), "citeseer")
    g43 = load_gset_graph(os.path.join(data_root, "G43.txt"))

    real_res = run_step1_real_graphs(cora, citeseer, g43, device)
    kap_res = run_step1_kappa_sweep_a4(cora, device)

    all_polish_ok = all(r["qbm"]["polish_ok_1e9"] for r in real_res["real_graph_rows"])
    all_beat_v1a = all(r["veto1a_2r"]["wall_speedup_qbm_vs_v1a"] >= 1.0 for r in real_res["real_graph_rows"])
    bellon_real_speedups = [r["bellon_v1ap"]["wall_speedup_qbm_vs_bellon"] for r in real_res["real_graph_rows"]]

    payload = {
        "idea_id": "AR107-04",
        "stage": "step1_a3a4_surgical_fix",
        "probe_seed": 42,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
        "total_wall_clock_sec": time.perf_counter() - t0,
        "step1_gate": {
            "all_6_real_graphs_polish_lt_1e9": all_polish_ok,
            "all_6_real_graphs_faster_than_veto1a": all_beat_v1a,
            "bellon_real_graph_wall_speedups": bellon_real_speedups,
            "kappa1000_wall_speedup_vs_bellon": kap_res["kappa_rows"][-1]["wall_speedup_vs_bellon"],
        },
        "real_graphs": real_res,
        "kappa_sweep_a4": kap_res,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSTEP-1 DONE in {payload['total_wall_clock_sec']:.1f}s -> {out_path}", flush=True)
    print("STEP-1 GATE:", json.dumps(payload["step1_gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
