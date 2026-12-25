"""Stage-0b Cora Correlation-Clustering Diagnostic (4-min A100 check):
Adds sparse negative-sample non-edges (4/node, still O(n) sparse) so correlation
clustering on homophilic Cora has genuine attraction + repulsion (preventing r* -> 3
collapse below K=7), and removes weight-decay dominance during SDP fine-tuning.
Evaluates Two-Stage SDP vs End-to-End QBM-DiffSDP (strict G8 parity) + Veto-1a speed!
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

from baselines_stage0a import veto1a_tikhonov_full_vy_backward
from data_loaders import load_planetoid
from qbm_sdp_core import (
    StructuredSDP,
    factorized_grad_C_entries,
    qbm_diffsdp_backward,
    solve_qbm_forward,
)
from run_stage0b import (
    TwoLayerGCN,
    atomic_write_json,
    build_norm_adj,
    build_supervised_pairs,
    clustering_accuracy,
    eval_pairwise_loss_and_GX,
    spectral_round_factor,
)


def main() -> None:
    t0_all = time.perf_counter()
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_STAGE0B_CORA_CC_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0b_cora_cc.json"
    )

    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    n, K = cora["n"], cora["num_classes"]  # 2708, 7
    labels = cora["labels"]
    train_idx, val_idx, test_idx = cora["train_idx"], cora["val_idx"], cora["test_idx"]

    X_feat = torch.tensor(cora["features"], dtype=torch.float32, device=device)
    y_all = torch.tensor(labels, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)

    edges = cora["edges"]
    A_row, A_col, A_val = build_norm_adj(n, edges, device)

    # Correlation-clustering sparse support: citation edges + 4 deterministic non-edges per node (O(n) sparse!)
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

    # Pretrain exact Two-Stage GCN on train_idx (150 epochs)
    gcn = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    cls_h = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(gcn.parameters()) + list(cls_h.parameters()), lr=1e-2, weight_decay=5e-4)
    for _ in range(150):
        gcn.train(); cls_h.train()
        opt_pre.zero_grad()
        Z = gcn.encode(X_feat, A_row, A_col, A_val)
        Zn = F.normalize(Z, p=2, dim=1)
        sim_sup = (Zn[sup_u] * Zn[sup_v]).sum(dim=1)
        loss = F.mse_loss(0.5 * (sim_sup + 1.0), sup_t.float()) + 0.5 * F.cross_entropy(cls_h(Z[train_t]), y_all[train_t])
        loss.backward()
        opt_pre.step()

    # End-to-End QBM-DiffSDP fine-tuning (weight_decay=0.0 so exact SDP grad is NOT drowned!)
    opt_ft = torch.optim.Adam(gcn.parameters(), lr=5e-3, weight_decay=0.0)
    V_warm, y_warm = None, None
    history = []
    best = {"val_nmi": -1.0}
    last_sdp, last_fwd = None, None

    print("=" * 72)
    print(f"Cora Correlation Clustering (|E_total|={len(all_u)}, citation+4 neg/node)")
    print("=" * 72, flush=True)

    for ep in range(15):
        gcn.eval()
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
            sdp, r_init=(V_in.shape[1] if V_in is not None else 12), seed=seed + ep,
            alm_outer=(20 if V_in is not None else 35), alm_inner=60,
            alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-9,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_warm,
        )
        V_warm = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_warm = fwd.y.detach()
        last_sdp, last_fwd = sdp, fwd

        loss_val, G_X_U, U_GX_U = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
        Wp, WM, Wy, bwd_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-9, max_iter=1500
        )
        grad_ec = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
        ec_f32.backward(grad_ec.float())
        gnorm = float(grad_ec.norm().item())
        torch.nn.utils.clip_grad_norm_(gcn.parameters(), max_norm=5.0)
        opt_ft.step()

        pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        rec = {
            "epoch": ep,
            "loss": loss_val,
            "grad_ec_norm": gnorm,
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
            "minres_iters": bwd_inf["iters"],
        }
        history.append(rec)
        if rec["prim_inf"] < 1e-5 and rec["val_nmi"] > best["val_nmi"]:
            best = rec
        print(
            f"  [Cora-CC ep {ep:2d}] loss={loss_val:.4f} |g|={gnorm:.2e} val_NMI={rec['val_nmi']:.4f} "
            f"test_NMI={rec['test_nmi']:.4f} test_ARI={rec['test_ari']:.4f} acc={rec['test_acc']:.4f} "
            f"r*={fwd.r_star} viol={fwd.prim_inf:.2e} fwd={rec['fwd_ms']:.0f}ms bwd={rec['bwd_ms']:.0f}ms ({bwd_inf['iters']}it)",
            flush=True,
        )

    # Check Veto-1a speed at final Cora-CC SDP
    _, gxu_c, ugxu_c = eval_pairwise_loss_and_GX(last_fwd.U, last_fwd.Sigma, sup_u, sup_v, sup_t)
    _, _, _, qbm_c = qbm_diffsdp_backward(
        last_sdp, last_fwd.U, last_fwd.Sigma, last_fwd.y, gxu_c, ugxu_c, tol=1e-9, max_iter=2000
    )
    r_ov = 2 * last_fwd.r_star
    Q_r, _ = torch.linalg.qr(torch.randn((r_ov, r_ov), dtype=torch.float64, device=device))
    V_pad = torch.zeros((n, r_ov), dtype=torch.float64, device=device)
    V_pad[:, : last_fwd.r_star] = last_fwd.U * last_fwd.Sigma.unsqueeze(0)
    V_2r = V_pad @ Q_r
    x_uv2 = (V_2r[sup_u] * V_2r[sup_v]).sum(dim=1)
    w2 = (0.5 / max(1, int(sup_u.numel())) * (x_uv2 - sup_t)).unsqueeze(1)
    G_X_V2 = torch.zeros_like(V_2r)
    G_X_V2.index_add_(0, sup_u, w2 * V_2r[sup_v])
    G_X_V2.index_add_(0, sup_v, w2 * V_2r[sup_u])
    _, _, v1a_c = veto1a_tikhonov_full_vy_backward(
        last_sdp, V_2r, last_fwd.y, G_X_V2, lam_tikh=1e-6, tol=1e-9, max_iter=2000, use_precond=True
    )
    sp = v1a_c["backward_ms"] / max(qbm_c["backward_ms"], 1e-6)
    print(
        f"[Cora-CC Backward Speed] r*={last_fwd.r_star}: QBM={qbm_c['backward_ms']:.1f}ms ({qbm_c['iters']}it) "
        f"vs Veto-1a(2r*)={v1a_c['backward_ms']:.1f}ms ({v1a_c['iters']}it) => {sp:.2f}x",
        flush=True,
    )

    payload = {
        "idea_id": "AR107-04",
        "stage": "stage0b_cora_cc_diag",
        "total_wall_clock_sec": time.perf_counter() - t0_all,
        "ep0_two_stage_cc": history[0],
        "best_feasible": best,
        "history": history,
        "backward_speed_vs_veto1a": {
            "r_star": last_fwd.r_star,
            "qbm_ms": qbm_c["backward_ms"],
            "qbm_iters": qbm_c["iters"],
            "veto1a_ms": v1a_c["backward_ms"],
            "veto1a_iters": v1a_c["iters"],
            "speedup": sp,
        },
    }
    atomic_write_json(out_path, payload)
    print(f"Saved {out_path} in {payload['total_wall_clock_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
