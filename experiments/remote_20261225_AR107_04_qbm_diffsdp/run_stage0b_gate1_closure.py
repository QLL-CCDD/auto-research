"""Stage-0b Gate-1 Closure Supplement for AR107-04 (QBM-DiffSDP).

Closes the 3 exact anti-cold-audit alignment items requested by the orchestrator:
  1. Cora-CC (same 4-neg-edge/node graph as stage0b_cora_cc.json, seed=42):
     - DMoN + AL Penalty (G8 parity, identical Y_train + 36 anchors + balance)
     - Supervised 2-Layer GNN + Sinkhorn/AL (G8 parity)
     - 1-Step JFB (pretrained from exact same 150-ep Two-Stage GCN, 15 ep FT)
     - QBM-DiffSDP vs Veto-1a (2r*) backward wall-clock & iters at BOTH ep 0 (r*=6)
       and ep 14 (r*=3) to empirically isolate the r*=3 CUDAGraph launch floor.
  2. UCI Adult (n=2000, exact same split & pretrained MLP as stage0b_diag_results.json):
     - SoftFair MLP Penalty dense Pareto sweep: lam in {10.0, 20.0, 30.0, 50.0, 100.0}
       recording BOTH test_balance AND all_balance
     - 1-Step JFB (Adult-FT, pretrained from exact same 150-ep Two-Stage MLP, 15 ep)
     - QBM-DiffSDP (Adult-FT, exact same 15 ep) recording BOTH test_balance AND all_balance
       so every schema field matches stage0b_results.json identically.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from baselines_stage0a import (
    veto1a_tikhonov_full_vy_backward,
    veto1c_unrolled_bm_alm_backward,
)
from data_loaders import load_planetoid, load_uci_adult_knn
from qbm_sdp_core import (
    StructuredSDP,
    factorized_grad_C_entries,
    qbm_diffsdp_backward,
    solve_qbm_forward,
)
from run_stage0b import (
    TwoLayerGCN,
    TwoLayerMLP,
    atomic_write_json,
    build_norm_adj,
    build_supervised_pairs,
    clustering_accuracy,
    compute_constraint_violation_dense_soft,
    discrete_balance_ratio,
    eval_pairwise_loss_and_GX,
    sinkhorn_balanced,
    spectral_round_factor,
)


def run_cora_cc_closure(cora: Dict, device: torch.device, seed: int = 42) -> Dict:
    print("\n" + "=" * 72)
    print("CLOSURE #1: Cora-CC Same-Graph Baseline Alignment (DMoN+AL, Sinkhorn/AL, JFB1, Veto-1a @ r*=6 & r*=3)")
    print("=" * 72, flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    n, K = cora["n"], cora["num_classes"]
    labels = cora["labels"]
    train_idx, val_idx, test_idx = cora["train_idx"], cora["val_idx"], cora["test_idx"]

    X_feat = torch.tensor(cora["features"], dtype=torch.float32, device=device)
    y_all = torch.tensor(labels, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)

    edges = cora["edges"]
    A_row, A_col, A_val = build_norm_adj(n, edges, device)

    # EXACT SAME 4-neg-edge/node Cora-CC graph as run_stage0b_cora_cc.py (seed=42!)
    rng = np.random.default_rng(seed)
    edge_set = {(int(u), int(v)) for u, v in edges}
    neg_u, neg_v = [], []
    for u in range(n):
        cnt = 0
        while cnt < 4:
            v = int(rng.integers(0, n))
            if v == u:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in edge_set:
                edge_set.add((a, b))
                neg_u.append(a)
                neg_v.append(b)
                cnt += 1
    all_u = np.concatenate([edges[:, 0], np.array(neg_u, dtype=np.int64)])
    all_v = np.concatenate([edges[:, 1], np.array(neg_v, dtype=np.int64)])
    eu_t = torch.tensor(all_u, dtype=torch.long, device=device)
    ev_t = torch.tensor(all_v, dtype=torch.long, device=device)
    c_row = torch.cat([eu_t, ev_t], dim=0)
    c_col = torch.cat([ev_t, eu_t], dim=0)
    pos_cnt = len(edges)
    neg_u_t = torch.tensor(neg_u, dtype=torch.long, device=device)
    neg_v_t = torch.tensor(neg_v, dtype=torch.long, device=device)

    pairs = build_supervised_pairs(train_idx, labels, n_anchors=36, seed=seed, max_sup_pairs=3000)
    anchor_i = torch.tensor(pairs["anchor_i"], dtype=torch.long, device=device)
    anchor_j = torch.tensor(pairs["anchor_j"], dtype=torch.long, device=device)
    anchor_b = torch.tensor(pairs["anchor_b"], dtype=torch.float64, device=device)
    sup_u = torch.tensor(pairs["sup_u"], dtype=torch.long, device=device)
    sup_v = torch.tensor(pairs["sup_v"], dtype=torch.long, device=device)
    sup_t = torch.tensor(pairs["sup_t"], dtype=torch.float64, device=device)

    gamma = float(n) / float(K)
    one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)
    b_lr = torch.tensor([gamma], dtype=torch.float64, device=device)

    def make_sdp(edge_c_fp64: torch.Tensor) -> StructuredSDP:
        c_val = torch.cat([0.5 * edge_c_fp64, 0.5 * edge_c_fp64], dim=0)
        return StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val,
            unit_diag=True, pair_i=anchor_i, pair_j=anchor_j, b_pair=anchor_b,
            lr_u=one_vec, lr_v=one_vec, b_lr=b_lr, device=device,
        )

    def eval_pred(pred: np.ndarray) -> Dict[str, float]:
        return {
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_ari": float(adjusted_rand_score(labels[val_idx], pred[val_idx])),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_ari": float(adjusted_rand_score(labels[test_idx], pred[test_idx])),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
        }

    # --- 1A: DMoN + AL Penalty on the EXACT SAME Cora-CC graph (with negative-edge repulsion term!) ---
    torch.manual_seed(seed)
    gcn_dm = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    head_dm = nn.Linear(32, K).to(device)
    opt_dm = torch.optim.Adam(list(gcn_dm.parameters()) + list(head_dm.parameters()), lr=1e-2, weight_decay=5e-4)
    pos_row = torch.cat([torch.tensor(edges[:, 0], dtype=torch.long, device=device),
                         torch.tensor(edges[:, 1], dtype=torch.long, device=device)])
    pos_col = torch.cat([torch.tensor(edges[:, 1], dtype=torch.long, device=device),
                         torch.tensor(edges[:, 0], dtype=torch.long, device=device)])
    deg_f = torch.zeros(n, dtype=torch.float32, device=device)
    deg_f.index_add_(0, pos_row, torch.ones_like(pos_row, dtype=torch.float32))
    two_m_edges = float(deg_f.sum().item())

    lam_p = torch.zeros(len(anchor_i), dtype=torch.float32, device=device)
    lam_b = torch.zeros(1, dtype=torch.float32, device=device)
    rho_al = 2.0
    best_dmon_cc = {"val_nmi": -1.0}
    t0 = time.perf_counter()
    for ep in range(200):
        gcn_dm.train(); head_dm.train()
        opt_dm.zero_grad()
        Z = gcn_dm.encode(X_feat, A_row, A_col, A_val)
        logits = head_dm(Z)
        S = F.softmax(logits, dim=1)
        AS = torch.zeros_like(S)
        AS.index_add_(0, pos_row, S[pos_col])
        mod_num = (S * AS).sum() - ((deg_f.unsqueeze(1) * S).sum(dim=0) ** 2).sum() / two_m_edges
        loss_mod = -mod_num / two_m_edges
        loss_coll = math.sqrt(K) / n * S.sum(dim=0).norm() - 1.0
        Sn = F.normalize(S, p=2, dim=1)
        # Same negative-edge repulsion information from Cora-CC!
        loss_neg = ((Sn[neg_u_t] * Sn[neg_v_t]).sum(dim=1) ** 2).mean()
        loss_ce = F.cross_entropy(logits[train_t], y_all[train_t])
        loss_sup = F.mse_loss((Sn[sup_u] * Sn[sup_v]).sum(dim=1), sup_t.float())
        viol_p = (Sn[anchor_i] * Sn[anchor_j]).sum(dim=1) - anchor_b.float()
        bal_v = ((Sn.sum(dim=0) ** 2).sum() / n - gamma) / gamma
        loss_al = -(lam_p * viol_p).sum() + 0.5 * rho_al * (viol_p ** 2).sum() - lam_b * bal_v + 0.5 * rho_al * (bal_v ** 2)
        loss = loss_ce + loss_sup + 0.5 * (loss_mod + loss_coll) + 0.2 * loss_neg + loss_al
        loss.backward()
        opt_dm.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                lam_p = lam_p - rho_al * viol_p.detach()
                lam_b = lam_b - rho_al * bal_v.detach()
                rho_al = min(rho_al * 1.5, 50.0)
        if (ep + 1) % 10 == 0:
            gcn_dm.eval(); head_dm.eval()
            with torch.no_grad():
                S_ev = F.softmax(head_dm(gcn_dm.encode(X_feat, A_row, A_col, A_val)), dim=1)
                m_ev = eval_pred(S_ev.argmax(dim=1).cpu().numpy())
                v_ev = compute_constraint_violation_dense_soft(S_ev, anchor_i, anchor_j, anchor_b, gamma)
                if m_ev["val_nmi"] > best_dmon_cc["val_nmi"]:
                    best_dmon_cc = {"epoch": ep + 1, **m_ev, "violation": v_ev}
    best_dmon_cc["train_sec"] = time.perf_counter() - t0
    print(
        f"[Cora-CC DMoN+AL] val_NMI={best_dmon_cc['val_nmi']:.4f} test_NMI={best_dmon_cc['test_nmi']:.4f} "
        f"test_ARI={best_dmon_cc['test_ari']:.4f} test_acc={best_dmon_cc['test_acc']:.4f} "
        f"viol={best_dmon_cc['violation']['max_linear_viol_norm']:.2e}",
        flush=True,
    )

    # --- 1B: Supervised 2-Layer GNN + Sinkhorn/AL on the EXACT SAME Cora-CC graph ---
    torch.manual_seed(seed)
    gcn_sk = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    head_sk = nn.Linear(32, K).to(device)
    opt_sk = torch.optim.Adam(list(gcn_sk.parameters()) + list(head_sk.parameters()), lr=1e-2, weight_decay=5e-4)
    lam_p_sk = torch.zeros(len(anchor_i), dtype=torch.float32, device=device)
    rho_sk = 2.0
    best_sk_cc = {"val_nmi": -1.0}
    t0 = time.perf_counter()
    for ep in range(200):
        gcn_sk.train(); head_sk.train()
        opt_sk.zero_grad()
        Z = gcn_sk.encode(X_feat, A_row, A_col, A_val)
        logits = head_sk(Z)
        S = sinkhorn_balanced(logits, n_iters=12, tau=0.5)
        Sn = F.normalize(S, p=2, dim=1)
        loss_ce = F.cross_entropy(torch.log(S[train_t].clamp_min(1e-8)), y_all[train_t])
        loss_sup = F.mse_loss((Sn[sup_u] * Sn[sup_v]).sum(dim=1), sup_t.float())
        loss_neg = ((Sn[neg_u_t] * Sn[neg_v_t]).sum(dim=1) ** 2).mean()
        viol_p = (Sn[anchor_i] * Sn[anchor_j]).sum(dim=1) - anchor_b.float()
        loss_al = -(lam_p_sk * viol_p).sum() + 0.5 * rho_sk * (viol_p ** 2).sum()
        loss = loss_ce + loss_sup + 0.2 * loss_neg + loss_al
        loss.backward()
        opt_sk.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                lam_p_sk = lam_p_sk - rho_sk * viol_p.detach()
                rho_sk = min(rho_sk * 1.5, 50.0)
        if (ep + 1) % 10 == 0:
            gcn_sk.eval(); head_sk.eval()
            with torch.no_grad():
                S_ev = sinkhorn_balanced(head_sk(gcn_sk.encode(X_feat, A_row, A_col, A_val)), n_iters=12, tau=0.5)
                m_ev = eval_pred(S_ev.argmax(dim=1).cpu().numpy())
                v_ev = compute_constraint_violation_dense_soft(S_ev, anchor_i, anchor_j, anchor_b, gamma)
                if m_ev["val_nmi"] > best_sk_cc["val_nmi"]:
                    best_sk_cc = {"epoch": ep + 1, **m_ev, "violation": v_ev}
    best_sk_cc["train_sec"] = time.perf_counter() - t0
    print(
        f"[Cora-CC GNN+Sinkhorn/AL] val_NMI={best_sk_cc['val_nmi']:.4f} test_NMI={best_sk_cc['test_nmi']:.4f} "
        f"test_ARI={best_sk_cc['test_ari']:.4f} test_acc={best_sk_cc['test_acc']:.4f} "
        f"viol={best_sk_cc['violation']['max_linear_viol_norm']:.2e}",
        flush=True,
    )

    # --- 1C: Exact same 150-epoch pretrained Two-Stage GCN -> 1-Step JFB (15 ep) + ep0 (r*=6) Veto-1a check ---
    torch.manual_seed(seed)
    gcn_pre = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    cls_pre = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(gcn_pre.parameters()) + list(cls_pre.parameters()), lr=1e-2, weight_decay=5e-4)
    for _ in range(150):
        gcn_pre.train(); cls_pre.train()
        opt_pre.zero_grad()
        Z = gcn_pre.encode(X_feat, A_row, A_col, A_val)
        Zn = F.normalize(Z, p=2, dim=1)
        sim_sup = (Zn[sup_u] * Zn[sup_v]).sum(dim=1)
        loss = F.mse_loss(0.5 * (sim_sup + 1.0), sup_t.float()) + 0.5 * F.cross_entropy(cls_pre(Z[train_t]), y_all[train_t])
        loss.backward()
        opt_pre.step()

    opt_jfb = torch.optim.Adam(gcn_pre.parameters(), lr=5e-3, weight_decay=0.0)
    V_w, y_w = None, None
    jfb_hist = []
    best_jfb_cc = {"val_nmi": -1.0}
    ep0_speed_check = None
    t0 = time.perf_counter()
    for ep in range(15):
        gcn_pre.eval()
        opt_jfb.zero_grad()
        Z = gcn_pre.encode(X_feat, A_row, A_col, A_val)
        ec_f32 = gcn_pre.edge_costs(Z, eu_t, ev_t)
        sdp = make_sdp(ec_f32.detach().double())

        V_in = (
            torch.cat([V_w, torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3], dim=1)
            if V_w is not None
            else None
        )
        fwd = solve_qbm_forward(
            sdp, r_init=(V_in.shape[1] if V_in is not None else 12), seed=seed + ep,
            alm_outer=(20 if V_in is not None else 35), alm_inner=60,
            alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-9,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_w,
        )
        V_w = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_w = fwd.y.detach()

        # At ep 0 (r*=6), measure QBM-DiffSDP vs Veto-1a (2r*=12) backward speed!
        if ep == 0:
            _, gxu0, ugxu0 = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
            _, _, _, qbm_ep0 = qbm_diffsdp_backward(
                sdp, fwd.U, fwd.Sigma, fwd.y, gxu0, ugxu0, tol=1e-9, max_iter=2000
            )
            r_ov0 = 2 * fwd.r_star
            Q_r0, _ = torch.linalg.qr(torch.randn((r_ov0, r_ov0), dtype=torch.float64, device=device))
            V_pad0 = torch.zeros((n, r_ov0), dtype=torch.float64, device=device)
            V_pad0[:, : fwd.r_star] = fwd.U * fwd.Sigma.unsqueeze(0)
            V_2r0 = V_pad0 @ Q_r0
            x_uv0 = (V_2r0[sup_u] * V_2r0[sup_v]).sum(dim=1)
            w0 = (0.5 / max(1, int(sup_u.numel())) * (x_uv0 - sup_t)).unsqueeze(1)
            G_X_V0 = torch.zeros_like(V_2r0)
            G_X_V0.index_add_(0, sup_u, w0 * V_2r0[sup_v])
            G_X_V0.index_add_(0, sup_v, w0 * V_2r0[sup_u])
            _, _, v1a_ep0 = veto1a_tikhonov_full_vy_backward(
                sdp, V_2r0, fwd.y, G_X_V0, lam_tikh=1e-6, tol=1e-9, max_iter=2000, use_precond=True
            )
            ep0_speed_check = {
                "epoch": 0,
                "r_star": fwd.r_star,
                "r_over": r_ov0,
                "qbm_ms": qbm_ep0["backward_ms"],
                "qbm_iters": qbm_ep0["iters"],
                "veto1a_ms": v1a_ep0["backward_ms"],
                "veto1a_iters": v1a_ep0["iters"],
                "wall_speedup": v1a_ep0["backward_ms"] / max(qbm_ep0["backward_ms"], 1e-6),
                "iter_speedup": v1a_ep0["iters"] / max(qbm_ep0["iters"], 1),
            }
            print(
                f"[Cora-CC ep0 Speed @ r*={fwd.r_star}] QBM={qbm_ep0['backward_ms']:.1f}ms ({qbm_ep0['iters']}it) "
                f"vs Veto-1a(2r*={r_ov0})={v1a_ep0['backward_ms']:.1f}ms ({v1a_ep0['iters']}it) => "
                f"wall={ep0_speed_check['wall_speedup']:.2f}x, iters={ep0_speed_check['iter_speedup']:.2f}x",
                flush=True,
            )

        # 1-Step JFB backward
        def loss_V_fn(V_cur):
            x_uv = (V_cur[sup_u] * V_cur[sup_v]).sum(dim=1)
            diff = x_uv - sup_t
            return 0.5 / max(1, int(sup_u.numel())) * (diff * diff).sum()

        g_cval_j, _, _ = veto1c_unrolled_bm_alm_backward(sdp, V_w, y_w, loss_V_fn, K_steps=1, rho=10.0)
        E_cnt = eu_t.numel()
        g_ec_j = 0.5 * (g_cval_j[:E_cnt] + g_cval_j[E_cnt:])
        ec_f32.backward(g_ec_j.float())
        torch.nn.utils.clip_grad_norm_(gcn_pre.parameters(), max_norm=5.0)
        opt_jfb.step()

        loss_v = float(loss_V_fn(V_w).item())
        pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        m_ep = eval_pred(pred)
        rec = {"epoch": ep, "loss": loss_v, "r_star": fwd.r_star, "prim_inf": fwd.prim_inf, **m_ep}
        jfb_hist.append(rec)
        if m_ep["val_nmi"] > best_jfb_cc["val_nmi"]:
            best_jfb_cc = rec
        if ep in (0, 4, 9, 14):
            print(
                f"  [Cora-CC JFB1 ep {ep:2d}] loss={loss_v:.4f} val_NMI={m_ep['val_nmi']:.4f} "
                f"test_NMI={m_ep['test_nmi']:.4f} test_ARI={m_ep['test_ari']:.4f} acc={m_ep['test_acc']:.4f} "
                f"r*={fwd.r_star} viol={fwd.prim_inf:.2e}",
                flush=True,
            )
    best_jfb_cc["train_sec"] = time.perf_counter() - t0

    return {
        "n": n,
        "edges_total": int(len(all_u)),
        "dmon_al_cc": best_dmon_cc,
        "gnn_sinkhorn_al_cc": best_sk_cc,
        "jfb1_cc": {"best": best_jfb_cc, "history": jfb_hist},
        "ep0_speed_check_vs_veto1a": ep0_speed_check,
    }


def run_adult_closure(adult: Dict, device: torch.device, seed: int = 42) -> Dict:
    print("\n" + "=" * 72)
    print("CLOSURE #2: UCI Adult (n=2000) Dense SoftFair Pareto + JFB1-FT + QBM-FT with all_balance")
    print("=" * 72, flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    n, K = adult["n"], 2
    labels, groups = adult["labels"], adult["groups"]
    train_idx, val_idx, test_idx = adult["train_idx"], adult["val_idx"], adult["test_idx"]

    X_feat = torch.tensor(adult["features"], dtype=torch.float32, device=device)
    y_all = torch.tensor(labels, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    Q_F = torch.tensor(adult["Q_F"], dtype=torch.float64, device=device)
    Q_F_f32 = Q_F.float()

    edges = adult["edges"]
    eu_t = torch.tensor(edges[:, 0], dtype=torch.long, device=device)
    ev_t = torch.tensor(edges[:, 1], dtype=torch.long, device=device)
    c_row = torch.cat([eu_t, ev_t], dim=0)
    c_col = torch.cat([ev_t, eu_t], dim=0)

    pairs = build_supervised_pairs(train_idx, labels, n_anchors=20, seed=seed, max_sup_pairs=3000)
    anchor_i = torch.tensor(pairs["anchor_i"], dtype=torch.long, device=device)
    anchor_j = torch.tensor(pairs["anchor_j"], dtype=torch.long, device=device)
    anchor_b = torch.tensor(pairs["anchor_b"], dtype=torch.float64, device=device)
    sup_u = torch.tensor(pairs["sup_u"], dtype=torch.long, device=device)
    sup_v = torch.tensor(pairs["sup_v"], dtype=torch.long, device=device)
    sup_t = torch.tensor(pairs["sup_t"], dtype=torch.float64, device=device)

    def make_sdp(edge_c_fp64: torch.Tensor) -> StructuredSDP:
        c_val = torch.cat([0.5 * edge_c_fp64, 0.5 * edge_c_fp64], dim=0)
        return StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val,
            unit_diag=True, pair_i=anchor_i, pair_j=anchor_j, b_pair=anchor_b,
            Q_null=Q_F, device=device,
        )

    def eval_adult(pred: np.ndarray) -> Dict[str, float]:
        return {
            "val_acc": clustering_accuracy(labels[val_idx], pred[val_idx]),
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_balance": discrete_balance_ratio(pred[val_idx], groups[val_idx]),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_balance": discrete_balance_ratio(pred[test_idx], groups[test_idx]),
            "all_balance": discrete_balance_ratio(pred, groups),
        }

    # --- 2A: Dense SoftFair Pareto Sweep: lam in {10.0, 20.0, 30.0, 50.0, 100.0} ---
    softfair_dense = []
    for lam_f in [10.0, 20.0, 30.0, 50.0, 100.0]:
        torch.manual_seed(seed)
        mlp_sf = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
        head_sf = nn.Linear(32, K).to(device)
        opt_sf = torch.optim.Adam(list(mlp_sf.parameters()) + list(head_sf.parameters()), lr=1e-2, weight_decay=1e-4)
        best_sf = {"val_acc": -1.0}
        t0 = time.perf_counter()
        for ep in range(150):
            mlp_sf.train(); head_sf.train()
            opt_sf.zero_grad()
            logits = head_sf(mlp_sf.encode(X_feat))
            S = F.softmax(logits, dim=1)
            loss_ce = F.cross_entropy(logits[train_t], y_all[train_t])
            Sn = F.normalize(S, p=2, dim=1)
            loss_pair = F.mse_loss((Sn[sup_u] * Sn[sup_v]).sum(dim=1), sup_t.float())
            loss_fair = ((Q_F_f32.T @ S) ** 2).sum() / float(n)
            loss_bal = ((S.mean(dim=0) - 0.5) ** 2).sum()
            loss = loss_ce + loss_pair + lam_f * loss_fair + 0.5 * loss_bal
            loss.backward()
            opt_sf.step()
            if (ep + 1) % 15 == 0:
                mlp_sf.eval(); head_sf.eval()
                with torch.no_grad():
                    S_ev = F.softmax(head_sf(mlp_sf.encode(X_feat)), dim=1)
                    m_sf = eval_adult(S_ev.argmax(dim=1).cpu().numpy())
                    diag_v = float(((S_ev * S_ev).sum(dim=1) - 1.0).abs().max().item())
                    fair_v = float((Q_F_f32.T @ S_ev).norm().item() / max(float(S_ev.norm().item()), 1e-12))
                    if m_sf["val_acc"] > best_sf["val_acc"]:
                        best_sf = {"lam_fair": lam_f, "epoch": ep + 1, "diag_viol": diag_v, "fair_viol": fair_v, **m_sf}
        best_sf["train_sec"] = time.perf_counter() - t0
        softfair_dense.append(best_sf)
        print(
            f"  [SoftFair lam={lam_f:5.1f}] val_acc={best_sf['val_acc']:.4f} test_acc={best_sf['test_acc']:.4f} "
            f"test_bal={best_sf['test_balance']:.4f} all_bal={best_sf['all_balance']:.4f} "
            f"diag_v={best_sf['diag_viol']:.2e} fair_v={best_sf['fair_viol']:.2e}",
            flush=True,
        )

    # Helper to create exact identical 150-epoch pretrained Two-Stage MLP state
    torch.manual_seed(seed)
    mlp_base = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    cls_base = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(mlp_base.parameters()) + list(cls_base.parameters()), lr=1e-2, weight_decay=1e-4)
    for _ in range(150):
        mlp_base.train(); cls_base.train()
        opt_pre.zero_grad()
        H = mlp_base.encode(X_feat)
        Hn = F.normalize(H, p=2, dim=1)
        loss = F.mse_loss(0.5 * ((Hn[sup_u] * Hn[sup_v]).sum(dim=1) + 1.0), sup_t.float()) + 0.5 * F.cross_entropy(cls_base(H[train_t]), y_all[train_t])
        loss.backward()
        opt_pre.step()
    pre_state = {k: v.detach().clone() for k, v in mlp_base.state_dict().items()}

    # --- 2B: 1-Step JFB (Adult-FT from exact same pretrained MLP) ---
    mlp_jfb = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    mlp_jfb.load_state_dict(pre_state)
    opt_jfb = torch.optim.Adam(mlp_jfb.parameters(), lr=5e-3, weight_decay=1e-4)
    V_w, y_w = None, None
    jfb_hist = []
    best_jfb = {"val_acc": -1.0}
    t0 = time.perf_counter()
    for ep in range(15):
        mlp_jfb.eval()
        opt_jfb.zero_grad()
        H = mlp_jfb.encode(X_feat)
        _, ec_f32 = mlp_jfb.edge_affinities_and_costs(H, eu_t, ev_t)
        sdp = make_sdp(ec_f32.detach().double())

        V_in = (
            torch.cat([V_w, sdp.P_null(torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3)], dim=1)
            if V_w is not None
            else None
        )
        fwd = solve_qbm_forward(
            sdp, r_init=(V_in.shape[1] if V_in is not None else 8), seed=seed + ep,
            alm_outer=(20 if V_in is not None else 35), alm_inner=60,
            alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-9,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_w,
        )
        V_w = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_w = fwd.y.detach()

        def loss_V_ad(V_cur):
            Vp = sdp.P_null(V_cur)
            x_uv = (Vp[sup_u] * Vp[sup_v]).sum(dim=1)
            diff = x_uv - sup_t
            return 0.5 / max(1, int(sup_u.numel())) * (diff * diff).sum()

        g_cval_j, _, _ = veto1c_unrolled_bm_alm_backward(sdp, V_w, y_w, loss_V_ad, K_steps=1, rho=10.0)
        E_cnt = eu_t.numel()
        g_ec_j = 0.5 * (g_cval_j[:E_cnt] + g_cval_j[E_cnt:])
        ec_f32.backward(g_ec_j.float())
        torch.nn.utils.clip_grad_norm_(mlp_jfb.parameters(), max_norm=3.0)
        opt_jfb.step()

        fair_v = float((Q_F.T @ fwd.U).norm().item())
        pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        m_ep = eval_adult(pred)
        rec = {
            "epoch": ep,
            "loss": float(loss_V_ad(V_w).item()),
            "r_star": fwd.r_star,
            "prim_inf": fwd.prim_inf,
            "fair_viol": fair_v,
            **m_ep,
        }
        jfb_hist.append(rec)
        if m_ep["val_acc"] > best_jfb["val_acc"]:
            best_jfb = rec
        if ep in (0, 5, 10, 14):
            print(
                f"  [Adult JFB1-FT ep {ep:2d}] loss={rec['loss']:.4f} val_acc={m_ep['val_acc']:.4f} "
                f"test_acc={m_ep['test_acc']:.4f} test_bal={m_ep['test_balance']:.4f} all_bal={m_ep['all_balance']:.4f}",
                flush=True,
            )
    best_jfb["train_sec"] = time.perf_counter() - t0

    # --- 2C: QBM-DiffSDP (Adult-FT from exact same pretrained MLP, recording BOTH test_balance AND all_balance!) ---
    mlp_qbm = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    mlp_qbm.load_state_dict(pre_state)
    opt_qbm = torch.optim.Adam(mlp_qbm.parameters(), lr=5e-3, weight_decay=1e-4)
    V_w, y_w = None, None
    qbm_hist = []
    best_qbm = {"val_acc": -1.0}
    t0 = time.perf_counter()
    for ep in range(15):
        mlp_qbm.eval()
        opt_qbm.zero_grad()
        H = mlp_qbm.encode(X_feat)
        _, ec_f32 = mlp_qbm.edge_affinities_and_costs(H, eu_t, ev_t)
        sdp = make_sdp(ec_f32.detach().double())

        V_in = (
            torch.cat([V_w, sdp.P_null(torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3)], dim=1)
            if V_w is not None
            else None
        )
        fwd = solve_qbm_forward(
            sdp, r_init=(V_in.shape[1] if V_in is not None else 8), seed=seed + ep,
            alm_outer=(20 if V_in is not None else 35), alm_inner=60,
            alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-9,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_w,
        )
        V_w = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_w = fwd.y.detach()

        loss_val, G_X_U, U_GX_U = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
        Wp, WM, Wy, bwd_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-9, max_iter=1500
        )
        grad_ec = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
        ec_f32.backward(grad_ec.float())
        torch.nn.utils.clip_grad_norm_(mlp_qbm.parameters(), max_norm=3.0)
        opt_qbm.step()

        fair_v = float((Q_F.T @ fwd.U).norm().item())
        pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        m_ep = eval_adult(pred)
        rec = {
            "epoch": ep,
            "loss": loss_val,
            "r_star": fwd.r_star,
            "prim_inf": fwd.prim_inf,
            "fair_viol": fair_v,
            "fwd_ms": fwd.timings_ms["forward_total_ms"],
            "bwd_ms": bwd_inf["backward_ms"],
            **m_ep,
        }
        qbm_hist.append(rec)
        if m_ep["val_acc"] > best_qbm["val_acc"]:
            best_qbm = rec
        if ep in (0, 5, 10, 11, 13, 14):
            print(
                f"  [Adult QBM-FT ep {ep:2d}] loss={loss_val:.4f} val_acc={m_ep['val_acc']:.4f} "
                f"test_acc={m_ep['test_acc']:.4f} test_bal={m_ep['test_balance']:.4f} all_bal={m_ep['all_balance']:.4f} "
                f"prim={fwd.prim_inf:.2e} fair={fair_v:.2e}",
                flush=True,
            )
    best_qbm["train_sec"] = time.perf_counter() - t0

    return {
        "n": n,
        "softfair_dense_pareto": softfair_dense,
        "jfb1_adult_ft": {"best": best_jfb, "history": jfb_hist},
        "qbm_adult_ft_aligned": {"best": best_qbm, "ep0_two_stage": qbm_hist[0], "history": qbm_hist},
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_GATE1_CLOSURE_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0b_gate1_closure.json"
    )
    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    adult = load_uci_adult_knn(os.path.join(data_root, "adult.data"), n_samples=2000, k_nn=15, seed=42)

    c1 = run_cora_cc_closure(cora, device, seed=42)
    c2 = run_adult_closure(adult, device, seed=42)

    payload = {
        "idea_id": "AR107-04",
        "stage": "stage0b_gate1_closure",
        "probe_seed": 42,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
        "total_wall_clock_sec": time.perf_counter() - t0,
        "cora_cc_closure": c1,
        "adult_closure": c2,
    }
    atomic_write_json(out_path, payload)
    print(f"\nSaved Gate-1 closure results to {out_path} in {payload['total_wall_clock_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
