"""Stage-0b Warm-Pretrained Headroom Diagnostic for AR107-04 (QBM-DiffSDP).

Tests whether removing the undertraining handicap (initializing QBM-DiffSDP from
the exact same 150-epoch pretrained Two-Stage encoder, matching Two-Stage & Veto-1d
supervision budget!) unlocks >= +3.0 pp NMI on Cora (n=2708) over Two-Stage / DMoN+AL /
Sinkhorn+AL, and >= +2.5 pp Acc on UCI Adult (n=2000) over Kleindessner & SoftFair
at matched discrete balance >= 0.95 and strict feasibility < 1e-5.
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
    discrete_balance_ratio,
    eval_pairwise_loss_and_GX,
    spectral_round_factor,
)


def diag_cora_pretrained_qbm(cora: Dict, device: torch.device, seed: int = 42) -> Dict:
    print("\n" + "=" * 72)
    print("DIAG 1: Cora (n=2708) — Pretrained Two-Stage -> End-to-End QBM-DiffSDP Fine-Tuning")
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
    eu_t = torch.tensor(edges[:, 0], dtype=torch.long, device=device)
    ev_t = torch.tensor(edges[:, 1], dtype=torch.long, device=device)
    c_row = torch.cat([eu_t, ev_t], dim=0)
    c_col = torch.cat([ev_t, eu_t], dim=0)
    A_row, A_col, A_val = build_norm_adj(n, edges, device)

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

    # Step 1: Exact same 150-epoch Two-Stage pretraining
    gcn = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    cls_head = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(gcn.parameters()) + list(cls_head.parameters()), lr=1e-2, weight_decay=5e-4)
    for _ in range(150):
        gcn.train(); cls_head.train()
        opt_pre.zero_grad()
        Z = gcn.encode(X_feat, A_row, A_col, A_val)
        Zn = F.normalize(Z, p=2, dim=1)
        sim_sup = (Zn[sup_u] * Zn[sup_v]).sum(dim=1)
        loss = F.mse_loss(0.5 * (sim_sup + 1.0), sup_t.float()) + 0.5 * F.cross_entropy(cls_head(Z[train_t]), y_all[train_t])
        loss.backward()
        opt_pre.step()

    # Step 2: End-to-End QBM-DiffSDP fine-tuning from pretrained GNN (15 epochs, strict polish < 1e-9)
    opt_ft = torch.optim.Adam(gcn.parameters(), lr=3e-3, weight_decay=5e-4)
    V_warm, y_warm = None, None
    history = []
    best = {"val_nmi": -1.0}
    for ep in range(15):
        gcn.eval()  # Deterministic eval mode (no dropout noise) for clean bilevel SDP step
        opt_ft.zero_grad()
        Z = gcn.encode(X_feat, A_row, A_col, A_val)
        ec_f32 = gcn.edge_costs(Z, eu_t, ev_t)
        sdp = make_sdp(ec_f32.detach().double())

        V_in = (
            torch.cat([V_warm, torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3], dim=1)
            if V_warm is not None
            else None
        )
        fwd = solve_qbm_forward(
            sdp, r_init=(V_in.shape[1] if V_in is not None else 10), seed=seed + ep,
            alm_outer=(22 if V_in is not None else 40), alm_inner=70,
            alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=8, polish_tol=1e-10,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_warm,
        )
        V_warm = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_warm = fwd.y.detach()

        loss_val, G_X_U, U_GX_U = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
        Wp, WM, Wy, bwd_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-9, max_iter=1500
        )
        grad_ec = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
        ec_f32.backward(grad_ec.float())
        torch.nn.utils.clip_grad_norm_(gcn.parameters(), max_norm=3.0)
        opt_ft.step()

        pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        rec = {
            "epoch": ep,
            "loss": loss_val,
            "r_star": fwd.r_star,
            "prim_inf": fwd.prim_inf,
            "SU_norm": fwd.SU_norm,
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_ari": float(adjusted_rand_score(labels[val_idx], pred[val_idx])),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_ari": float(adjusted_rand_score(labels[test_idx], pred[test_idx])),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
            "fwd_ms": fwd.timings_ms["forward_total_ms"],
            "bwd_ms": bwd_inf["backward_ms"],
        }
        history.append(rec)
        if rec["prim_inf"] < 1e-5 and rec["val_nmi"] > best["val_nmi"]:
            best = rec
        print(
            f"  [Cora-FT ep {ep:2d}] loss={loss_val:.4f} val_NMI={rec['val_nmi']:.4f} "
            f"test_NMI={rec['test_nmi']:.4f} test_ARI={rec['test_ari']:.4f} "
            f"r*={fwd.r_star} viol={fwd.prim_inf:.2e} ||SU||={fwd.SU_norm:.2e} "
            f"fwd={rec['fwd_ms']:.0f}ms bwd={rec['bwd_ms']:.0f}ms",
            flush=True,
        )

    return {"ep0_two_stage_baseline": history[0], "best_feasible": best, "history": history}


def diag_adult_pretrained_qbm(adult: Dict, device: torch.device, seed: int = 42) -> Dict:
    print("\n" + "=" * 72)
    print("DIAG 2: UCI Adult (n=2000) — Pretrained Two-Stage -> End-to-End QBM Fair SDP Fine-Tuning")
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

    # Pretrain MLP identically to Two-Stage
    mlp = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    cls_h = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(mlp.parameters()) + list(cls_h.parameters()), lr=1e-2, weight_decay=1e-4)
    for _ in range(150):
        mlp.train(); cls_h.train()
        opt_pre.zero_grad()
        H = mlp.encode(X_feat)
        Hn = F.normalize(H, p=2, dim=1)
        loss = F.mse_loss(0.5 * ((Hn[sup_u] * Hn[sup_v]).sum(dim=1) + 1.0), sup_t.float()) + 0.5 * F.cross_entropy(cls_h(H[train_t]), y_all[train_t])
        loss.backward()
        opt_pre.step()

    opt_ft = torch.optim.Adam(mlp.parameters(), lr=5e-3, weight_decay=1e-4)
    V_warm, y_warm = None, None
    history = []
    best = {"val_acc": -1.0}
    for ep in range(15):
        mlp.eval()
        opt_ft.zero_grad()
        H = mlp.encode(X_feat)
        _, ec_f32 = mlp.edge_affinities_and_costs(H, eu_t, ev_t)
        sdp = make_sdp(ec_f32.detach().double())

        V_in = (
            torch.cat([V_warm, sdp.P_null(torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3)], dim=1)
            if V_warm is not None
            else None
        )
        fwd = solve_qbm_forward(
            sdp, r_init=(V_in.shape[1] if V_in is not None else 8), seed=seed + ep,
            alm_outer=(20 if V_in is not None else 35), alm_inner=60,
            alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-9,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_warm,
        )
        V_warm = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_warm = fwd.y.detach()

        loss_val, G_X_U, U_GX_U = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
        Wp, WM, Wy, bwd_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-9, max_iter=1500
        )
        grad_ec = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
        ec_f32.backward(grad_ec.float())
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), max_norm=3.0)
        opt_ft.step()

        fair_v = float((Q_F.T @ fwd.U).norm().item())
        pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        rec = {
            "epoch": ep,
            "loss": loss_val,
            "r_star": fwd.r_star,
            "prim_inf": fwd.prim_inf,
            "fair_viol": fair_v,
            "val_acc": clustering_accuracy(labels[val_idx], pred[val_idx]),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_bal": discrete_balance_ratio(pred[test_idx], groups[test_idx]),
            "fwd_ms": fwd.timings_ms["forward_total_ms"],
            "bwd_ms": bwd_inf["backward_ms"],
        }
        history.append(rec)
        if rec["val_acc"] > best["val_acc"]:
            best = rec
        print(
            f"  [Adult-FT ep {ep:2d}] loss={loss_val:.4f} val_acc={rec['val_acc']:.4f} "
            f"test_acc={rec['test_acc']:.4f} test_bal={rec['test_bal']:.4f} "
            f"r*={fwd.r_star} prim={fwd.prim_inf:.2e} fair={fair_v:.2e}",
            flush=True,
        )

    return {"ep0_two_stage_baseline": history[0], "best": best, "history": history}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_STAGE0B_DIAG_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0b_diag_results.json"
    )
    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    adult = load_uci_adult_knn(os.path.join(data_root, "adult.data"), n_samples=2000, k_nn=15, seed=42)

    d1 = diag_cora_pretrained_qbm(cora, device, seed=42)
    d2 = diag_adult_pretrained_qbm(adult, device, seed=42)
    payload = {
        "idea_id": "AR107-04",
        "stage": "stage0b_pretrained_headroom_diag",
        "total_wall_clock_sec": time.perf_counter() - t0,
        "cora_pretrained_ft": d1,
        "adult_pretrained_ft": d2,
    }
    atomic_write_json(out_path, payload)
    print(f"\nSaved diagnostic to {out_path} in {payload['total_wall_clock_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
