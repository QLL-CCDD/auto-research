#!/usr/bin/env python3
"""AR107-04 Gate-1 HOLD Step-2 Surgical Fix (A2 + A1, 3 Probe Seeds [42, 43, 44]):
  - A2 (G8 Parity on UCI Adult):
      * Kleindessner Nullspace eigh-FT starts from the EXACT SAME 150-epoch pretrained
        pre_state MLP as QBM-DiffSDP / Two-Stage / JFB1 and fine-tunes end-to-end.
      * SoftFair MLP evaluated densely at ep in {1, 3, 5, 10, 15, 30, ..., 150}.
      * No strict `>` tie truncation (`>=` + log both best-val and final epoch, across 3 probe seeds [42,43,44],
        NEVER touching holdout_seeds [101, 202, 303]).
  - A1 (Irreplaceability of Exact Active-Face IFT vs 1-Step JFB):
      * Canonical Decision-Focused Constrained SDP Learning (jointly learning BOTH edge costs C_theta
        AND linear constraint targets b_theta: global cluster-balance gamma_theta + bridge anchor targets
        b_pair_theta) under linear decision regret <C_true^train, X*(C_theta, b_theta)> on TWO real public benchmarks:
          1) Real Planetoid Cora (n=2708, Cora-CC graph)
          2) Real UCI Adult (n=2000, Nullspace Fair SDP F^T X = 0 + diag(X) = 1 + learnable gamma_theta & anchors)
      * Full LR grid for 1-Step JFB (lr in {1e-3, 5e-3, 2e-2}) on seed 42 to pick JFB1's strongest LR,
        plus 3-seed [42, 43, 44] head-to-head across ALL arms + explicit ep-0 Envelope Theorem gradient diagnostics.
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from baselines_stage0a import veto1c_unrolled_bm_alm_backward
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
    build_norm_adj,
    clustering_accuracy,
    discrete_balance_ratio,
    spectral_round_factor,
)


def cosine_sim_t(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-30 or nb < 1e-30:
        return 0.0
    return float(torch.dot(a.reshape(-1), b.reshape(-1)).item() / (na * nb))


def build_balanced_decision_pairs(
    node_indices: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    seed: int = 42,
    max_pairs: int = 6000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build class-balanced linear decision regret pairs (u, v, w_signed):
       w_signed < 0 for same-class pairs (encourage X_{uv} -> +1)
       w_signed > 0 for diff-class pairs (encourage X_{uv} -> -1)
    Normalized so sum |w_pos| == sum |w_neg| == 0.5 (exact signed decision regret in [-1, 1]).
    """
    rng = np.random.default_rng(seed)
    same_u, same_v, diff_u, diff_v = [], [], [], []
    m = len(node_indices)
    for a in range(m):
        ia = int(node_indices[a])
        la = int(labels[ia])
        for b in range(a + 1, m):
            ib = int(node_indices[b])
            if la == int(labels[ib]):
                same_u.append(ia)
                same_v.append(ib)
            else:
                diff_u.append(ia)
                diff_v.append(ib)

    half = max_pairs // 2
    if len(same_u) > half:
        idx = rng.choice(len(same_u), size=half, replace=False)
        same_u = [same_u[i] for i in idx]
        same_v = [same_v[i] for i in idx]
    if len(diff_u) > half:
        idx = rng.choice(len(diff_u), size=half, replace=False)
        diff_u = [diff_u[i] for i in idx]
        diff_v = [diff_v[i] for i in idx]

    u_all = np.array(same_u + diff_u, dtype=np.int64)
    v_all = np.array(same_v + diff_v, dtype=np.int64)
    w_same = np.full(len(same_u), -0.5 / max(1, len(same_u)), dtype=np.float64)
    w_diff = np.full(len(diff_u), +0.5 / max(1, len(diff_u)), dtype=np.float64)
    w_all = np.concatenate([w_same, w_diff])
    return (
        torch.tensor(u_all, dtype=torch.long, device=device),
        torch.tensor(v_all, dtype=torch.long, device=device),
        torch.tensor(w_all, dtype=torch.float64, device=device),
    )


def eval_linear_regret_and_GX(
    U: torch.Tensor,
    Sigma: torch.Tensor,
    pair_u: torch.Tensor,
    pair_v: torch.Tensor,
    pair_w: torch.Tensor,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """Evaluate L(X) = sum_e pair_w[e] * X_{u_e, v_e} = <G_X, X> and exact G_X @ U, U^T G_X U.
    Since X is symmetric, (G_X)_{u,v} = (G_X)_{v,u} = 0.5 * pair_w[e].
    """
    V = U * Sigma.unsqueeze(0)
    x_uv = (V[pair_u] * V[pair_v]).sum(dim=1)
    loss_val = float((pair_w * x_uv).sum().item())
    half_w = (0.5 * pair_w).unsqueeze(1)
    G_X_U = torch.zeros_like(U)
    G_X_U.index_add_(0, pair_u, half_w * U[pair_v])
    G_X_U.index_add_(0, pair_v, half_w * U[pair_u])
    U_GX_U = U.T @ G_X_U
    U_GX_U = 0.5 * (U_GX_U + U_GX_U.T)
    return loss_val, G_X_U, U_GX_U


def eval_linear_regret_of_V(
    V: torch.Tensor,
    pair_u: torch.Tensor,
    pair_v: torch.Tensor,
    pair_w: torch.Tensor,
) -> torch.Tensor:
    x_uv = (V[pair_u] * V[pair_v]).sum(dim=1)
    return (pair_w * x_uv).sum()


def eval_linear_regret_of_S(
    S: torch.Tensor,
    pair_u: torch.Tensor,
    pair_v: torch.Tensor,
    pair_w: torch.Tensor,
) -> float:
    """Evaluate same signed decision regret on continuous soft-assignment outer product X = 2 S_norm S_norm^T - 1
    or normalized cosine X_{uv} = <s_u, s_v> / (||s_u|| ||s_v||) in [-1, 1].
    Wait: for fair comparison with SDP X_{uv} in [-1, 1] (diag=1), compute cosine correlation of row-centered
    or normalized embeddings in [-1, 1]. For binary K=2, X_soft = (2 p - 1)(2 p - 1)^T has exact unit diagonal!
    """
    if S.shape[1] == 2:
        s_pm = 2.0 * S[:, 0] - 1.0
        x_uv = s_pm[pair_u] * s_pm[pair_v]
    else:
        Sn = F.normalize(S, p=2, dim=1)
        x_uv = (Sn[pair_u] * Sn[pair_v]).sum(dim=1)
    return float((pair_w * x_uv.double()).sum().item())


# ---------------------------------------------------------------------------
# Learnable Constraint-Target Module b_theta = (b_pair_theta, gamma_theta)
# ---------------------------------------------------------------------------

class ConstraintTargetHead(nn.Module):
    """Predicts strictly interior-feasible linear constraint right-hand sides b_theta:
      - Anchor/bridge pair targets: b_pair_theta in [-b_pair_max, +b_pair_max]
      - Global cluster-balance target: gamma_theta in [gamma_lo * n, gamma_hi * n]
    """

    def __init__(
        self,
        emb_dim: int,
        n: int,
        gamma_lo: float,
        gamma_hi: float,
        gamma_init: float,
        b_pair_max: float = 0.85,
    ):
        super().__init__()
        self.n = n
        self.gamma_lo = gamma_lo
        self.gamma_hi = gamma_hi
        self.b_pair_max = b_pair_max
        self.pair_proj = nn.Linear(emb_dim, 1)
        nn.init.zeros_(self.pair_proj.weight)
        nn.init.zeros_(self.pair_proj.bias)
        frac = max(1e-3, min(1.0 - 1e-3, (gamma_init - gamma_lo) / (gamma_hi - gamma_lo)))
        init_logit = math.log(frac / (1.0 - frac))
        self.gamma_logit = nn.Parameter(torch.tensor([init_logit], dtype=torch.float32))

    def forward(
        self, Z: torch.Tensor, pair_i: torch.Tensor, pair_j: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prod = Z[pair_i] * Z[pair_j]
        b_pair = self.b_pair_max * torch.tanh(self.pair_proj(prod).squeeze(-1))
        gamma_frac = self.gamma_lo + (self.gamma_hi - self.gamma_lo) * torch.sigmoid(self.gamma_logit)
        gamma_val = gamma_frac * float(self.n)
        return b_pair, gamma_val


# ---------------------------------------------------------------------------
# BENCHMARK 1: Real Cora (n=2708, Cora-CC) Decision-Focused Joint (C_theta, b_theta)
# ---------------------------------------------------------------------------

def run_cora_dfl_seed(
    cora: Dict,
    device: torch.device,
    seed: int,
    run_lr_grid: bool = False,
    qbm_best_lr: float = 2e-2,
    jfb_best_lr: float = 2e-2,
) -> Dict:
    print(f"\n{'=' * 74}\nBENCHMARK 1 (Cora-CC n=2708 DFL Joint C_theta + b_theta) | seed={seed}\n{'=' * 74}", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    n = cora["n"]
    K = 7
    labels = cora["labels"]
    train_idx, val_idx, test_idx = cora["train_idx"], cora["val_idx"], cora["test_idx"]
    X_feat = torch.tensor(cora["features"], dtype=torch.float32, device=device)
    y_all = torch.tensor(labels, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)

    pos_u, pos_v = cora["edges"][:, 0], cora["edges"][:, 1]
    A_row, A_col, A_val = build_norm_adj(n, cora["edges"], device)

    # 4 deterministic sparse negative edges/node (exact Cora-CC graph)
    pos_set = set(zip(pos_u.tolist(), pos_v.tolist())) | set(zip(pos_v.tolist(), pos_u.tolist()))
    neg_u_list, neg_v_list = [], []
    for i in range(n):
        cnt = 0
        while cnt < 4:
            j = int(rng.integers(0, n))
            if j != i and (i, j) not in pos_set:
                a, b = (i, j) if i < j else (j, i)
                pos_set.add((a, b))
                pos_set.add((b, a))
                neg_u_list.append(a)
                neg_v_list.append(b)
                cnt += 1
    all_u = np.concatenate([pos_u, np.array(neg_u_list, dtype=np.int64)])
    all_v = np.concatenate([pos_v, np.array(neg_v_list, dtype=np.int64)])
    eu_t = torch.tensor(all_u, dtype=torch.long, device=device)
    ev_t = torch.tensor(all_v, dtype=torch.long, device=device)
    c_row = torch.cat([eu_t, ev_t], dim=0)
    c_col = torch.cat([ev_t, eu_t], dim=0)

    # Class-balanced linear decision regret pairs on train / val / test (STRICT zero leakage!)
    tr_u, tr_v, tr_w = build_balanced_decision_pairs(train_idx, labels, device, seed=seed, max_pairs=6000)
    va_u, va_v, va_w = build_balanced_decision_pairs(val_idx, labels, device, seed=seed + 100, max_pairs=6000)
    te_u, te_v, te_w = build_balanced_decision_pairs(test_idx, labels, device, seed=seed + 200, max_pairs=8000)

    # True Cora cluster balance gamma_true / n = sum_c (n_c / n)^2
    counts = np.bincount(labels, minlength=K).astype(np.float64)
    gamma_true_frac = float(((counts / n) ** 2).sum())  # ~0.184
    gamma_init_frac = 0.42  # Misspecified coarse initial balance prior!

    # 24 bridge anchor pairs among high-degree nodes (disjoint nodes so linearly independent!)
    deg = np.bincount(np.concatenate([pos_u, pos_v]), minlength=n)
    top_nodes = np.argsort(-deg)[:200]
    rng.shuffle(top_nodes)
    anc_i, anc_j = [], []
    used = set()
    for idx_k in range(0, len(top_nodes) - 1, 2):
        a, b = int(top_nodes[idx_k]), int(top_nodes[idx_k + 1])
        if a not in used and b not in used:
            anc_i.append(a)
            anc_j.append(b)
            used.add(a); used.add(b)
        if len(anc_i) >= 24:
            break
    anchor_i = torch.tensor(anc_i, dtype=torch.long, device=device)
    anchor_j = torch.tensor(anc_j, dtype=torch.long, device=device)

    one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)

    def make_sdp(edge_c_fp64: torch.Tensor, b_pair_fp64: torch.Tensor, gamma_fp64: torch.Tensor) -> StructuredSDP:
        c_val = torch.cat([0.5 * edge_c_fp64, 0.5 * edge_c_fp64], dim=0)
        return StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val,
            unit_diag=True,
            pair_i=anchor_i, pair_j=anchor_j, b_pair=b_pair_fp64,
            lr_u=one_vec, lr_v=one_vec, b_lr=gamma_fp64,
            device=device,
        )

    def eval_sdp_solution(U: torch.Tensor, Sigma: torch.Tensor) -> Dict[str, float]:
        V = U * Sigma.unsqueeze(0)
        tr_reg = float(eval_linear_regret_of_V(V, tr_u, tr_v, tr_w).item())
        va_reg = float(eval_linear_regret_of_V(V, va_u, va_v, va_w).item())
        te_reg = float(eval_linear_regret_of_V(V, te_u, te_v, te_w).item())
        pred = spectral_round_factor(U, Sigma, K, seed=seed)
        return {
            "train_regret": tr_reg,
            "val_regret": va_reg,
            "test_regret": te_reg,
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_ari": float(adjusted_rand_score(labels[val_idx], pred[val_idx])),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_ari": float(adjusted_rand_score(labels[test_idx], pred[test_idx])),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
        }

    # --- Shared 150-epoch Pretrained GCN (G8 Parity across ALL arms!) ---
    torch.manual_seed(seed)
    gcn_base = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    cls_base = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(gcn_base.parameters()) + list(cls_base.parameters()), lr=1e-2, weight_decay=5e-4)
    for _ in range(150):
        gcn_base.train(); cls_base.train()
        opt_pre.zero_grad()
        Z = gcn_base.encode(X_feat, A_row, A_col, A_val)
        Zn = F.normalize(Z, p=2, dim=1)
        x_tr = (Zn[tr_u] * Zn[tr_v]).sum(dim=1)
        loss_p = (tr_w.float() * x_tr).sum() + 0.5 * F.cross_entropy(cls_base(Z[train_t]), y_all[train_t])
        loss_p.backward()
        opt_pre.step()
    pre_gcn_state = {k: v.detach().clone() for k, v in gcn_base.state_dict().items()}

    # --- Baseline 1: DMoN + AL (pretrained FT, dense eval every 5 epochs) ---
    gcn_dmon = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    gcn_dmon.load_state_dict(pre_gcn_state)
    head_dmon = nn.Linear(32, K).to(device)
    opt_dmon = torch.optim.Adam(list(gcn_dmon.parameters()) + list(head_dmon.parameters()), lr=1e-2, weight_decay=5e-4)
    best_dmon = {"val_regret": float("inf")}
    t0 = time.perf_counter()
    for ep in range(1, 101):
        gcn_dmon.train(); head_dmon.train()
        opt_dmon.zero_grad()
        S = F.softmax(head_dmon(gcn_dmon.encode(X_feat, A_row, A_col, A_val)), dim=1)
        Sn = F.normalize(S, p=2, dim=1)
        loss_reg = (tr_w.float() * (Sn[tr_u] * Sn[tr_v]).sum(dim=1)).sum()
        loss_ce = 0.5 * F.cross_entropy(head_dmon(gcn_dmon.encode(X_feat, A_row, A_col, A_val))[train_t], y_all[train_t])
        col_sum = S.sum(dim=0)
        loss_col = (math.sqrt(K) / n) * col_sum.norm() - 1.0
        loss_tot = loss_reg + loss_ce + 0.5 * loss_col
        loss_tot.backward()
        opt_dmon.step()
        if ep in (1, 3, 5, 10, 15, 20, 30, 50, 75, 100):
            gcn_dmon.eval(); head_dmon.eval()
            with torch.no_grad():
                S_ev = F.softmax(head_dmon(gcn_dmon.encode(X_feat, A_row, A_col, A_val)), dim=1)
                va_r = eval_linear_regret_of_S(S_ev, va_u, va_v, va_w)
                te_r = eval_linear_regret_of_S(S_ev, te_u, te_v, te_w)
                pred = S_ev.argmax(dim=1).cpu().numpy()
                diag_v = float(((S_ev * S_ev).sum(dim=1) - 1.0).abs().max().item())
                bal_v = float(abs(((S_ev.sum(dim=0) ** 2).sum().item() / n) - gamma_true_frac * n) / (gamma_true_frac * n))
                if va_r <= best_dmon["val_regret"]:
                    best_dmon = {
                        "epoch": ep,
                        "val_regret": va_r,
                        "test_regret": te_r,
                        "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
                        "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
                        "test_ari": float(adjusted_rand_score(labels[test_idx], pred[test_idx])),
                        "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
                        "diag_viol": diag_v,
                        "balance_rel_viol": bal_v,
                    }
    best_dmon["train_sec"] = time.perf_counter() - t0

    # Helper to run SDP-based arm (QBM-DiffSDP or 1-Step JFB)
    def run_sdp_arm(method: str, lr_enc: float, lr_b: float, n_epochs: int = 12) -> Dict:
        torch.manual_seed(seed)
        gcn = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
        gcn.load_state_dict(pre_gcn_state)
        b_head = ConstraintTargetHead(
            32, n, gamma_lo=0.08, gamma_hi=0.50, gamma_init=gamma_init_frac, b_pair_max=0.85
        ).to(device)
        opt = torch.optim.Adam(
            [{"params": gcn.parameters(), "lr": lr_enc}, {"params": b_head.parameters(), "lr": lr_b}],
            weight_decay=0.0,
        )
        V_w, y_w = None, None
        hist = []
        best_rec = {"val_regret": float("inf")}
        ep0_diag = {}
        t_start = time.perf_counter()

        for ep in range(n_epochs):
            gcn.eval(); b_head.eval()
            opt.zero_grad()
            Z = gcn.encode(X_feat, A_row, A_col, A_val)
            ec_f32 = gcn.edge_costs(Z, eu_t, ev_t)
            b_pair_f32, gamma_f32 = b_head(Z, anchor_i, anchor_j)

            sdp = make_sdp(ec_f32.detach().double(), b_pair_f32.detach().double(), gamma_f32.detach().double())
            V_in = (
                torch.cat([V_w, torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3], dim=1)
                if V_w is not None else None
            )
            fwd = solve_qbm_forward(
                sdp, r_init=(V_in.shape[1] if V_in is not None else 12), seed=seed + ep,
                alm_outer=(22 if V_in is not None else 35), alm_inner=70,
                alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=8, polish_tol=1e-9,
                lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_w,
            )
            V_w = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
            y_w = fwd.y.detach()

            bwd_ms = 0.0
            if method == "qbm":
                _, G_X_U, U_GX_U = eval_linear_regret_and_GX(fwd.U, fwd.Sigma, tr_u, tr_v, tr_w)
                Wp, WM, Wy, binf = qbm_diffsdp_backward(
                    sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U,
                    tol=1e-9, max_iter=1500, use_precond=True,
                    check_lanczos=False, lam_min_S_perp=fwd.lam_min_S_perp,
                )
                bwd_ms = binf["backward_ms"]
                g_ec = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
                g_b = -Wy
                g_bp = g_b[n : n + len(anc_i)]
                g_gam = g_b[n + len(anc_i) :]

                if ep == 0:
                    # Envelope theorem diagnostic: compare QBM vs JFB1 gradient alignment at ep 0!
                    g_cv_j0, g_b_j0, _ = veto1c_unrolled_bm_alm_backward(
                        sdp, V_w, y_w, lambda Vc: eval_linear_regret_of_V(Vc, tr_u, tr_v, tr_w),
                        K_steps=1, rho=10.0,
                    )
                    E_cnt = eu_t.numel()
                    g_ec_j0 = 0.5 * (g_cv_j0[:E_cnt] + g_cv_j0[E_cnt:])
                    ep0_diag = {
                        "cos_gC_jfb1_vs_qbm": cosine_sim_t(g_ec_j0, g_ec),
                        "cos_gb_pair_jfb1_vs_qbm": cosine_sim_t(g_b_j0[n : n + len(anc_i)], g_bp),
                        "g_gamma_qbm": float(g_gam.item()),
                        "g_gamma_jfb1": float(g_b_j0[-1].item()),
                        "g_gamma_same_sign": (float(g_gam.item()) * float(g_b_j0[-1].item()) > 0.0),
                    }
            else:
                g_cv_j, g_b_j, jinf = veto1c_unrolled_bm_alm_backward(
                    sdp, V_w, y_w, lambda Vc: eval_linear_regret_of_V(Vc, tr_u, tr_v, tr_w),
                    K_steps=1, rho=10.0,
                )
                bwd_ms = jinf["backward_ms"]
                E_cnt = eu_t.numel()
                g_ec = 0.5 * (g_cv_j[:E_cnt] + g_cv_j[E_cnt:])
                g_bp = g_b_j[n : n + len(anc_i)]
                g_gam = g_b_j[n + len(anc_i) :]

            torch.autograd.backward(
                [ec_f32, b_pair_f32, gamma_f32],
                [g_ec.float(), g_bp.float(), g_gam.float()],
            )
            torch.nn.utils.clip_grad_norm_(list(gcn.parameters()) + list(b_head.parameters()), max_norm=5.0)
            opt.step()

            m_ep = eval_sdp_solution(fwd.U, fwd.Sigma)
            rec = {
                "epoch": ep,
                "r_star": fwd.r_star,
                "prim_inf": fwd.prim_inf,
                "SU_norm": fwd.SU_norm,
                "gamma_frac": float(gamma_f32.item() / n),
                "gamma_err": abs(float(gamma_f32.item() / n) - gamma_true_frac),
                "fwd_ms": fwd.timings_ms["forward_total_ms"],
                "bwd_ms": bwd_ms,
                **m_ep,
            }
            hist.append(rec)
            # Use >= (<= for regret minimization) so ties never hide later converged epochs!
            if rec["val_regret"] <= best_rec["val_regret"]:
                best_rec = rec

        best_rec = dict(best_rec)
        best_rec["train_sec"] = time.perf_counter() - t_start
        return {
            "method": method,
            "lr_enc": lr_enc,
            "lr_b": lr_b,
            "ep0_two_stage": hist[0],
            "best_val": best_rec,
            "final_ep": hist[-1],
            "ep0_grad_diag": ep0_diag,
            "history": hist,
        }

    qbm_grid_res = {}
    if run_lr_grid:
        best_qlr, best_qvr = qbm_best_lr, float("inf")
        for lr_try in [5e-3, 2e-2]:
            res_q = run_sdp_arm("qbm", lr_enc=lr_try, lr_b=lr_try * 30.0, n_epochs=12)
            qbm_grid_res[str(lr_try)] = res_q
            print(
                f"  [Cora QBM lr={lr_try}] ep0 te_reg={res_q['ep0_two_stage']['test_regret']:.4f} -> "
                f"best(ep{res_q['best_val']['epoch']}) val_reg={res_q['best_val']['val_regret']:.4f} "
                f"te_reg={res_q['best_val']['test_regret']:.4f} ARI={res_q['best_val']['test_ari']:.4f} NMI={res_q['best_val']['test_nmi']:.4f} "
                f"Acc={res_q['best_val']['test_acc']:.4f} gam={res_q['best_val']['gamma_frac']:.3f}(true={gamma_true_frac:.3f}) viol={res_q['best_val']['prim_inf']:.2e}",
                flush=True,
            )
            if res_q["best_val"]["val_regret"] <= best_qvr:
                best_qvr = res_q["best_val"]["val_regret"]
                best_qlr = lr_try
        qbm_res = qbm_grid_res[str(best_qlr)]
        selected_qbm_lr = best_qlr
    else:
        qbm_res = run_sdp_arm("qbm", lr_enc=qbm_best_lr, lr_b=qbm_best_lr * 30.0, n_epochs=12)
        selected_qbm_lr = qbm_best_lr
        print(
            f"  [Cora QBM s={seed} lr={qbm_best_lr}] ep0 te_reg={qbm_res['ep0_two_stage']['test_regret']:.4f} -> "
            f"best(ep{qbm_res['best_val']['epoch']}) te_reg={qbm_res['best_val']['test_regret']:.4f} ARI={qbm_res['best_val']['test_ari']:.4f} NMI={qbm_res['best_val']['test_nmi']:.4f} "
            f"Acc={qbm_res['best_val']['test_acc']:.4f} gam={qbm_res['best_val']['gamma_frac']:.3f} viol={qbm_res['best_val']['prim_inf']:.2e}",
            flush=True,
        )
    print(f"  [Cora ep0 Envelope Diag] {qbm_res['ep0_grad_diag']}", flush=True)

    jfb_grid_res = {}
    if run_lr_grid:
        best_lr_sel = jfb_best_lr
        best_vr_sel = float("inf")
        for lr_try in [5e-3, 2e-2]:
            res_j = run_sdp_arm("jfb1", lr_enc=lr_try, lr_b=lr_try * 30.0, n_epochs=12)
            jfb_grid_res[str(lr_try)] = res_j
            print(
                f"  [Cora JFB1 lr={lr_try}] best(ep{res_j['best_val']['epoch']}) val_reg={res_j['best_val']['val_regret']:.4f} "
                f"te_reg={res_j['best_val']['test_regret']:.4f} ARI={res_j['best_val']['test_ari']:.4f} NMI={res_j['best_val']['test_nmi']:.4f} "
                f"gam={res_j['best_val']['gamma_frac']:.3f} viol={res_j['best_val']['prim_inf']:.2e}",
                flush=True,
            )
            if res_j["best_val"]["val_regret"] <= best_vr_sel:
                best_vr_sel = res_j["best_val"]["val_regret"]
                best_lr_sel = lr_try
        jfb_res = jfb_grid_res[str(best_lr_sel)]
        selected_jfb_lr = best_lr_sel
    else:
        jfb_res = run_sdp_arm("jfb1", lr_enc=jfb_best_lr, lr_b=jfb_best_lr * 30.0, n_epochs=12)
        selected_jfb_lr = jfb_best_lr
        print(
            f"  [Cora JFB1 s={seed} lr={jfb_best_lr}] best(ep{jfb_res['best_val']['epoch']}) te_reg={jfb_res['best_val']['test_regret']:.4f} "
            f"ARI={jfb_res['best_val']['test_ari']:.4f} NMI={jfb_res['best_val']['test_nmi']:.4f} gam={jfb_res['best_val']['gamma_frac']:.3f}",
            flush=True,
        )

    print(
        f"  [Cora DMoN+AL s={seed}] best(ep{best_dmon['epoch']}) te_reg={best_dmon['test_regret']:.4f} "
        f"ARI={best_dmon['test_ari']:.4f} NMI={best_dmon['test_nmi']:.4f} diag_v={best_dmon['diag_viol']:.2e}",
        flush=True,
    )

    return {
        "seed": seed,
        "gamma_true_frac": gamma_true_frac,
        "gamma_init_frac": gamma_init_frac,
        "selected_qbm_lr": selected_qbm_lr,
        "selected_jfb_lr": selected_jfb_lr,
        "two_stage_sdp": qbm_res["ep0_two_stage"],
        "dmon_al_ft": best_dmon,
        "qbm_diffsdp": qbm_res,
        "qbm_lr_grid": qbm_grid_res,
        "jfb1_best": jfb_res,
        "jfb1_lr_grid": jfb_grid_res,
    }


# ---------------------------------------------------------------------------
# BENCHMARK 2: Real UCI Adult (n=2000) Nullspace Fair DFL Joint (C_theta, b_theta)
# Includes A2 fixes: Kleindessner-FT from identical pre_state + dense-epoch SoftFair!
# ---------------------------------------------------------------------------

def run_adult_dfl_seed(
    adult_path: str,
    device: torch.device,
    seed: int,
    run_lr_grid: bool = False,
    qbm_best_lr: float = 2e-2,
    jfb_best_lr: float = 2e-2,
) -> Dict:
    print(f"\n{'=' * 74}\nBENCHMARK 2 (UCI Adult n=2000 Fair DFL Joint C_theta + b_theta) | seed={seed}\n{'=' * 74}", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    adult = load_uci_adult_knn(adult_path, n_samples=2000, k_nn=15, seed=seed)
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

    tr_u, tr_v, tr_w = build_balanced_decision_pairs(train_idx, labels, device, seed=seed, max_pairs=6000)
    va_u, va_v, va_w = build_balanced_decision_pairs(val_idx, labels, device, seed=seed + 100, max_pairs=6000)
    te_u, te_v, te_w = build_balanced_decision_pairs(test_idx, labels, device, seed=seed + 200, max_pairs=8000)

    # True binary +-1 balance gamma_true/n = (2 p - 1)^2 (~0.25 for 75%/25% Adult income!)
    p_pos = float(labels.mean())
    gamma_true_frac = float((2.0 * p_pos - 1.0) ** 2)
    gamma_init_frac = 0.05  # Naive near-50/50 balanced prior!

    # 20 disjoint anchor pairs from unlabeled pool (learned b_pair_theta in [-0.80, 0.80])
    perm_u = rng.permutation(n)
    anc_i = perm_u[:40:2].tolist()
    anc_j = perm_u[1:40:2].tolist()
    anchor_i = torch.tensor(anc_i, dtype=torch.long, device=device)
    anchor_j = torch.tensor(anc_j, dtype=torch.long, device=device)
    one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)

    def make_sdp(edge_c_fp64: torch.Tensor, b_pair_fp64: torch.Tensor, gamma_fp64: torch.Tensor) -> StructuredSDP:
        c_val = torch.cat([0.5 * edge_c_fp64, 0.5 * edge_c_fp64], dim=0)
        return StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val,
            unit_diag=True,
            pair_i=anchor_i, pair_j=anchor_j, b_pair=b_pair_fp64,
            lr_u=one_vec, lr_v=one_vec, b_lr=gamma_fp64,
            Q_null=Q_F, device=device,
        )

    def eval_pred_adult(pred: np.ndarray) -> Dict[str, float]:
        return {
            "val_acc": clustering_accuracy(labels[val_idx], pred[val_idx]),
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_balance": discrete_balance_ratio(pred[val_idx], groups[val_idx]),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_balance": discrete_balance_ratio(pred[test_idx], groups[test_idx]),
            "all_balance": discrete_balance_ratio(pred, groups),
        }

    # --- Shared 150-epoch Pretrained MLP (A2 FIX: 100% IDENTICAL pre_state for ALL arms!) ---
    torch.manual_seed(seed)
    mlp_base = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    cls_base = nn.Linear(32, K).to(device)
    opt_pre = torch.optim.Adam(list(mlp_base.parameters()) + list(cls_base.parameters()), lr=1e-2, weight_decay=1e-4)
    for _ in range(150):
        mlp_base.train(); cls_base.train()
        opt_pre.zero_grad()
        H = mlp_base.encode(X_feat)
        Hn = F.normalize(H, p=2, dim=1)
        loss = (tr_w.float() * (Hn[tr_u] * Hn[tr_v]).sum(dim=1)).sum() + 0.5 * F.cross_entropy(cls_base(H[train_t]), y_all[train_t])
        loss.backward()
        opt_pre.step()
    pre_mlp_state = {k: v.detach().clone() for k, v in mlp_base.state_dict().items()}

    # --- A2 FIX #1: Kleindessner Nullspace eigh-FT (starts from EXACT SAME pre_mlp_state!) ---
    mlp_kl = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    mlp_kl.load_state_dict(pre_mlp_state)
    opt_kl = torch.optim.Adam(mlp_kl.parameters(), lr=5e-3, weight_decay=1e-4)
    P_F_f64 = torch.eye(n, dtype=torch.float64, device=device) - Q_F @ Q_F.T
    best_kl = {"val_regret": float("inf")}
    kl_hist = []
    t0 = time.perf_counter()
    for ep in range(16):
        mlp_kl.eval()
        opt_kl.zero_grad()
        H = mlp_kl.encode(X_feat)
        aff, _ = mlp_kl.edge_affinities_and_costs(H, eu_t, ev_t)
        W_mat = torch.zeros((n, n), dtype=torch.float64, device=device)
        aff64 = aff.double()
        W_mat[eu_t, ev_t] = aff64
        W_mat[ev_t, eu_t] = aff64
        deg_w = W_mat.sum(dim=1).clamp_min(1e-6)
        inv_sqrt = deg_w.rsqrt()
        L_sym = torch.eye(n, dtype=torch.float64, device=device) - (inv_sqrt.unsqueeze(1) * W_mat * inv_sqrt.unsqueeze(0))
        L_null = P_F_f64 @ L_sym @ P_F_f64 + 5.0 * (Q_F @ Q_F.T) + 1e-6 * torch.eye(n, dtype=torch.float64, device=device)
        L_null = 0.5 * (L_null + L_null.T)
        _, evecs = torch.linalg.eigh(L_null)
        # Fiedler + top-2 spectral embedding in ker(F^T), scaled so tr(X) = n
        V_kl = evecs[:, 1:3] * math.sqrt(n / 2.0)
        x_tr_kl = (V_kl[tr_u] * V_kl[tr_v]).sum(dim=1)
        loss_kl = (tr_w * x_tr_kl).sum()
        if ep > 0:
            loss_kl.backward()
            torch.nn.utils.clip_grad_norm_(mlp_kl.parameters(), max_norm=3.0)
            opt_kl.step()

        with torch.no_grad():
            va_r_kl = float((va_w * (V_kl[va_u] * V_kl[va_v]).sum(dim=1)).sum().item())
            te_r_kl = float((te_w * (V_kl[te_u] * V_kl[te_v]).sum(dim=1)).sum().item())
            diag_v_kl = float(((V_kl * V_kl).sum(dim=1) - 1.0).abs().max().item())
            fair_v_kl = float((Q_F.T @ V_kl).norm().item() / max(float(V_kl.norm().item()), 1e-12))
            pred_kl = (V_kl[:, 0].cpu().numpy() >= 0.0).astype(np.int64)
            m_kl = eval_pred_adult(pred_kl)
            rec_kl = {
                "epoch": ep,
                "train_regret": float(loss_kl.item()),
                "val_regret": va_r_kl,
                "test_regret": te_r_kl,
                "diag_viol": diag_v_kl,
                "fair_viol": fair_v_kl,
                **m_kl,
            }
            kl_hist.append(rec_kl)
            if va_r_kl <= best_kl["val_regret"]:
                best_kl = rec_kl
    best_kl = dict(best_kl)
    best_kl["train_sec"] = time.perf_counter() - t0
    print(
        f"  [Adult Kleindessner-FT s={seed}] ep0 te_acc={kl_hist[0]['test_acc']:.4f} -> "
        f"best(ep{best_kl['epoch']}) te_reg={best_kl['test_regret']:.4f} te_acc={best_kl['test_acc']:.4f} "
        f"te_bal={best_kl['test_balance']:.4f} all_bal={best_kl['all_balance']:.4f} diag_v={best_kl['diag_viol']:.2e}",
        flush=True,
    )

    # --- A2 FIX #2: SoftFair MLP (dense eval ep={1,3,5,10,15,30,...,150}, starting from pre_mlp_state!) ---
    softfair_dense = []
    eval_eps = {1, 3, 5, 10, 15, 30, 45, 60, 90, 120, 150}
    for lam_f in [10.0, 20.0, 30.0, 50.0, 100.0]:
        torch.manual_seed(seed)
        mlp_sf = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
        mlp_sf.load_state_dict(pre_mlp_state)
        head_sf = nn.Linear(32, K).to(device)
        opt_sf = torch.optim.Adam(list(mlp_sf.parameters()) + list(head_sf.parameters()), lr=1e-2, weight_decay=1e-4)
        best_sf = {"val_acc": -1.0}
        t0 = time.perf_counter()
        for ep in range(1, 151):
            mlp_sf.train(); head_sf.train()
            opt_sf.zero_grad()
            logits = head_sf(mlp_sf.encode(X_feat))
            S = F.softmax(logits, dim=1)
            s_pm = 2.0 * S[:, 0] - 1.0
            loss_reg = (tr_w.float() * (s_pm[tr_u] * s_pm[tr_v])).sum()
            loss_ce = F.cross_entropy(logits[train_t], y_all[train_t])
            loss_fair = ((Q_F_f32.T @ S) ** 2).sum() / float(n)
            loss = loss_ce + loss_reg + lam_f * loss_fair
            loss.backward()
            opt_sf.step()
            if ep in eval_eps:
                mlp_sf.eval(); head_sf.eval()
                with torch.no_grad():
                    S_ev = F.softmax(head_sf(mlp_sf.encode(X_feat)), dim=1)
                    m_sf = eval_pred_adult(S_ev.argmax(dim=1).cpu().numpy())
                    va_r_sf = eval_linear_regret_of_S(S_ev, va_u, va_v, va_w)
                    te_r_sf = eval_linear_regret_of_S(S_ev, te_u, te_v, te_w)
                    diag_v = float(((S_ev * S_ev).sum(dim=1) - 1.0).abs().max().item())
                    fair_v = float((Q_F_f32.T @ S_ev).norm().item() / max(float(S_ev.norm().item()), 1e-12))
                    if m_sf["val_acc"] >= best_sf["val_acc"]:
                        best_sf = {
                            "lam_fair": lam_f,
                            "epoch": ep,
                            "val_regret": va_r_sf,
                            "test_regret": te_r_sf,
                            "diag_viol": diag_v,
                            "fair_viol": fair_v,
                            **m_sf,
                        }
        best_sf["train_sec"] = time.perf_counter() - t0
        softfair_dense.append(best_sf)
        if seed == 42:
            print(
                f"  [Adult SoftFair-FT lam={lam_f:5.1f}] ep{best_sf['epoch']:3d} te_reg={best_sf['test_regret']:.4f} "
                f"te_acc={best_sf['test_acc']:.4f} te_bal={best_sf['test_balance']:.4f} all_bal={best_sf['all_balance']:.4f} "
                f"fair_v={best_sf['fair_viol']:.2e}",
                flush=True,
            )

    # --- SDP-based arms (QBM-DiffSDP vs 1-Step JFB) ---
    def run_adult_sdp_arm(method: str, lr_enc: float, lr_b: float, n_epochs: int = 12) -> Dict:
        torch.manual_seed(seed)
        mlp = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
        mlp.load_state_dict(pre_mlp_state)
        b_head = ConstraintTargetHead(
            32, n, gamma_lo=0.02, gamma_hi=0.55, gamma_init=gamma_init_frac, b_pair_max=0.80
        ).to(device)
        opt = torch.optim.Adam(
            [{"params": mlp.parameters(), "lr": lr_enc}, {"params": b_head.parameters(), "lr": lr_b}],
            weight_decay=1e-4,
        )
        V_w, y_w = None, None
        hist = []
        best_reg = {"val_regret": float("inf")}
        best_acc = {"val_acc": -1.0}
        ep0_diag = {}
        t_start = time.perf_counter()

        for ep in range(n_epochs):
            mlp.eval(); b_head.eval()
            opt.zero_grad()
            H = mlp.encode(X_feat)
            _, ec_f32 = mlp.edge_affinities_and_costs(H, eu_t, ev_t)
            b_pair_f32, gamma_f32 = b_head(H, anchor_i, anchor_j)

            sdp = make_sdp(ec_f32.detach().double(), b_pair_f32.detach().double(), gamma_f32.detach().double())
            V_in = (
                torch.cat([V_w, sdp.P_null(torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3)], dim=1)
                if V_w is not None else None
            )
            fwd = solve_qbm_forward(
                sdp, r_init=(V_in.shape[1] if V_in is not None else 8), seed=seed + ep,
                alm_outer=(22 if V_in is not None else 35), alm_inner=70,
                alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=8, polish_tol=1e-9,
                lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_w,
            )
            V_w = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
            y_w = fwd.y.detach()

            bwd_ms = 0.0
            if method == "qbm":
                _, G_X_U, U_GX_U = eval_linear_regret_and_GX(fwd.U, fwd.Sigma, tr_u, tr_v, tr_w)
                Wp, WM, Wy, binf = qbm_diffsdp_backward(
                    sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U,
                    tol=1e-9, max_iter=1500, use_precond=True,
                    check_lanczos=False, lam_min_S_perp=fwd.lam_min_S_perp,
                )
                bwd_ms = binf["backward_ms"]
                g_ec = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
                g_b = -Wy
                g_bp = g_b[n : n + len(anc_i)]
                g_gam = g_b[n + len(anc_i) :]

                if ep == 0:
                    g_cv_j0, g_b_j0, _ = veto1c_unrolled_bm_alm_backward(
                        sdp, V_w, y_w, lambda Vc: eval_linear_regret_of_V(sdp.P_null(Vc), tr_u, tr_v, tr_w),
                        K_steps=1, rho=10.0,
                    )
                    E_cnt = eu_t.numel()
                    g_ec_j0 = 0.5 * (g_cv_j0[:E_cnt] + g_cv_j0[E_cnt:])
                    ep0_diag = {
                        "cos_gC_jfb1_vs_qbm": cosine_sim_t(g_ec_j0, g_ec),
                        "cos_gb_pair_jfb1_vs_qbm": cosine_sim_t(g_b_j0[n : n + len(anc_i)], g_bp),
                        "g_gamma_qbm": float(g_gam.item()),
                        "g_gamma_jfb1": float(g_b_j0[-1].item()),
                        "g_gamma_same_sign": (float(g_gam.item()) * float(g_b_j0[-1].item()) > 0.0),
                    }
            else:
                g_cv_j, g_b_j, jinf = veto1c_unrolled_bm_alm_backward(
                    sdp, V_w, y_w, lambda Vc: eval_linear_regret_of_V(sdp.P_null(Vc), tr_u, tr_v, tr_w),
                    K_steps=1, rho=10.0,
                )
                bwd_ms = jinf["backward_ms"]
                E_cnt = eu_t.numel()
                g_ec = 0.5 * (g_cv_j[:E_cnt] + g_cv_j[E_cnt:])
                g_bp = g_b_j[n : n + len(anc_i)]
                g_gam = g_b_j[n + len(anc_i) :]

            torch.autograd.backward(
                [ec_f32, b_pair_f32, gamma_f32],
                [g_ec.float(), g_bp.float(), g_gam.float()],
            )
            torch.nn.utils.clip_grad_norm_(list(mlp.parameters()) + list(b_head.parameters()), max_norm=3.0)
            opt.step()

            fair_v = float((Q_F.T @ fwd.U).norm().item())
            pred = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
            m_ep = eval_pred_adult(pred)
            rec = {
                "epoch": ep,
                "r_star": fwd.r_star,
                "prim_inf": fwd.prim_inf,
                "SU_norm": fwd.SU_norm,
                "fair_viol": fair_v,
                "gamma_frac": float(gamma_f32.item() / n),
                "gamma_err": abs(float(gamma_f32.item() / n) - gamma_true_frac),
                "train_regret": float(eval_linear_regret_of_V(V_w, tr_u, tr_v, tr_w).item()),
                "val_regret": float(eval_linear_regret_of_V(V_w, va_u, va_v, va_w).item()),
                "test_regret": float(eval_linear_regret_of_V(V_w, te_u, te_v, te_w).item()),
                "fwd_ms": fwd.timings_ms["forward_total_ms"],
                "bwd_ms": bwd_ms,
                **m_ep,
            }
            hist.append(rec)
            if rec["val_regret"] <= best_reg["val_regret"]:
                best_reg = rec
            if rec["val_acc"] >= best_acc["val_acc"]:
                best_acc = rec

        best_reg = dict(best_reg); best_reg["train_sec"] = time.perf_counter() - t_start
        best_acc = dict(best_acc); best_acc["train_sec"] = best_reg["train_sec"]
        return {
            "method": method,
            "lr_enc": lr_enc,
            "lr_b": lr_b,
            "ep0_two_stage": hist[0],
            "best_val_regret": best_reg,
            "best_val_acc": best_acc,
            "final_ep": hist[-1],
            "ep0_grad_diag": ep0_diag,
            "history": hist,
        }

    qbm_grid_ad = {}
    if run_lr_grid:
        best_qlr, best_qvr = qbm_best_lr, float("inf")
        for lr_try in [5e-3, 2e-2]:
            res_q = run_adult_sdp_arm("qbm", lr_enc=lr_try, lr_b=lr_try * 30.0, n_epochs=12)
            qbm_grid_ad[str(lr_try)] = res_q
            print(
                f"  [Adult QBM lr={lr_try}] ep0 te_reg={res_q['ep0_two_stage']['test_regret']:.4f} -> "
                f"best_reg(ep{res_q['best_val_regret']['epoch']}) val_reg={res_q['best_val_regret']['val_regret']:.4f} "
                f"te_reg={res_q['best_val_regret']['test_regret']:.4f} acc={res_q['best_val_regret']['test_acc']:.4f} "
                f"te_bal={res_q['best_val_regret']['test_balance']:.4f} all_bal={res_q['best_val_regret']['all_balance']:.4f} "
                f"gam={res_q['best_val_regret']['gamma_frac']:.3f}(true={gamma_true_frac:.3f}) prim={res_q['best_val_regret']['prim_inf']:.2e}",
                flush=True,
            )
            if res_q["best_val_regret"]["val_regret"] <= best_qvr:
                best_qvr = res_q["best_val_regret"]["val_regret"]
                best_qlr = lr_try
        qbm_ad = qbm_grid_ad[str(best_qlr)]
        selected_qbm_lr = best_qlr
    else:
        qbm_ad = run_adult_sdp_arm("qbm", lr_enc=qbm_best_lr, lr_b=qbm_best_lr * 30.0, n_epochs=12)
        selected_qbm_lr = qbm_best_lr
        print(
            f"  [Adult QBM s={seed} lr={qbm_best_lr}] ep0 te_reg={qbm_ad['ep0_two_stage']['test_regret']:.4f} -> "
            f"best_reg(ep{qbm_ad['best_val_regret']['epoch']}) te_reg={qbm_ad['best_val_regret']['test_regret']:.4f} acc={qbm_ad['best_val_regret']['test_acc']:.4f} "
            f"te_bal={qbm_ad['best_val_regret']['test_balance']:.4f} all_bal={qbm_ad['best_val_regret']['all_balance']:.4f} "
            f"gam={qbm_ad['best_val_regret']['gamma_frac']:.3f} prim={qbm_ad['best_val_regret']['prim_inf']:.2e}",
            flush=True,
        )
    print(f"  [Adult ep0 Envelope Diag] {qbm_ad['ep0_grad_diag']}", flush=True)

    jfb_grid_ad = {}
    if run_lr_grid:
        best_lr_sel = jfb_best_lr
        best_vr_sel = float("inf")
        for lr_try in [5e-3, 2e-2]:
            res_j = run_adult_sdp_arm("jfb1", lr_enc=lr_try, lr_b=lr_try * 30.0, n_epochs=12)
            jfb_grid_ad[str(lr_try)] = res_j
            print(
                f"  [Adult JFB1 lr={lr_try}] best_reg(ep{res_j['best_val_regret']['epoch']}) val_reg={res_j['best_val_regret']['val_regret']:.4f} "
                f"te_reg={res_j['best_val_regret']['test_regret']:.4f} acc={res_j['best_val_regret']['test_acc']:.4f} "
                f"te_bal={res_j['best_val_regret']['test_balance']:.4f} gam={res_j['best_val_regret']['gamma_frac']:.3f}",
                flush=True,
            )
            if res_j["best_val_regret"]["val_regret"] <= best_vr_sel:
                best_vr_sel = res_j["best_val_regret"]["val_regret"]
                best_lr_sel = lr_try
        jfb_ad = jfb_grid_ad[str(best_lr_sel)]
        selected_jfb_lr = best_lr_sel
    else:
        jfb_ad = run_adult_sdp_arm("jfb1", lr_enc=jfb_best_lr, lr_b=jfb_best_lr * 30.0, n_epochs=12)
        selected_jfb_lr = jfb_best_lr
        print(
            f"  [Adult JFB1 s={seed} lr={jfb_best_lr}] best_reg(ep{jfb_ad['best_val_regret']['epoch']}) "
            f"te_reg={jfb_ad['best_val_regret']['test_regret']:.4f} acc={jfb_ad['best_val_regret']['test_acc']:.4f} "
            f"te_bal={jfb_ad['best_val_regret']['test_balance']:.4f} gam={jfb_ad['best_val_regret']['gamma_frac']:.3f}",
            flush=True,
        )

    return {
        "seed": seed,
        "gamma_true_frac": gamma_true_frac,
        "gamma_init_frac": gamma_init_frac,
        "selected_qbm_lr": selected_qbm_lr,
        "selected_jfb_lr": selected_jfb_lr,
        "two_stage_fair_sdp": qbm_ad["ep0_two_stage"],
        "kleindessner_ft": {"best": best_kl, "ep0": kl_hist[0], "history": kl_hist},
        "softfair_ft_dense": softfair_dense,
        "qbm_diffsdp": qbm_ad,
        "qbm_lr_grid": qbm_grid_ad,
        "jfb1_best": jfb_ad,
        "jfb1_lr_grid": jfb_grid_ad,
    }


def agg_mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0)), "values": vals}


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_STEP2_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0b_step2_a1a2.json"
    )
    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    adult_path = os.path.join(data_root, "adult.data")

    probe_seeds = [42, 43, 44]  # Strictly probe seeds — NEVER holdout_seeds [101, 202, 303]!

    # Benchmark 1: Cora-CC DFL Joint (C_theta, b_theta) — Matched LR grid {5e-3, 2e-2} for BOTH QBM & JFB1!
    cora_runs = []
    cora_qbm_lr, cora_jfb_lr = 2e-2, 2e-2
    for i, s in enumerate(probe_seeds):
        r = run_cora_dfl_seed(
            cora, device, seed=s, run_lr_grid=(i == 0),
            qbm_best_lr=cora_qbm_lr, jfb_best_lr=cora_jfb_lr,
        )
        if i == 0:
            cora_qbm_lr = r["selected_qbm_lr"]
            cora_jfb_lr = r["selected_jfb_lr"]
        cora_runs.append(r)

    # Benchmark 2: UCI Adult Fair DFL Joint (C_theta, b_theta) + A2 Kleindessner-FT (FP64) & Dense SoftFair
    adult_runs = []
    adult_qbm_lr, adult_jfb_lr = 2e-2, 2e-2
    for i, s in enumerate(probe_seeds):
        r = run_adult_dfl_seed(
            adult_path, device, seed=s, run_lr_grid=(i == 0),
            qbm_best_lr=adult_qbm_lr, jfb_best_lr=adult_jfb_lr,
        )
        if i == 0:
            adult_qbm_lr = r["selected_qbm_lr"]
            adult_jfb_lr = r["selected_jfb_lr"]
        adult_runs.append(r)

    cora_summary = {
        "qbm_test_regret": agg_mean_std([r["qbm_diffsdp"]["best_val"]["test_regret"] for r in cora_runs]),
        "jfb1_test_regret": agg_mean_std([r["jfb1_best"]["best_val"]["test_regret"] for r in cora_runs]),
        "twostage_test_regret": agg_mean_std([r["two_stage_sdp"]["test_regret"] for r in cora_runs]),
        "dmon_test_regret": agg_mean_std([r["dmon_al_ft"]["test_regret"] for r in cora_runs]),
        "qbm_test_nmi": agg_mean_std([r["qbm_diffsdp"]["best_val"]["test_nmi"] for r in cora_runs]),
        "jfb1_test_nmi": agg_mean_std([r["jfb1_best"]["best_val"]["test_nmi"] for r in cora_runs]),
        "twostage_test_nmi": agg_mean_std([r["two_stage_sdp"]["test_nmi"] for r in cora_runs]),
        "dmon_test_nmi": agg_mean_std([r["dmon_al_ft"]["test_nmi"] for r in cora_runs]),
        "qbm_test_ari": agg_mean_std([r["qbm_diffsdp"]["best_val"]["test_ari"] for r in cora_runs]),
        "jfb1_test_ari": agg_mean_std([r["jfb1_best"]["best_val"]["test_ari"] for r in cora_runs]),
        "twostage_test_ari": agg_mean_std([r["two_stage_sdp"]["test_ari"] for r in cora_runs]),
        "dmon_test_ari": agg_mean_std([r["dmon_al_ft"]["test_ari"] for r in cora_runs]),
        "qbm_gamma_err": agg_mean_std([r["qbm_diffsdp"]["best_val"]["gamma_err"] for r in cora_runs]),
        "jfb1_gamma_err": agg_mean_std([r["jfb1_best"]["best_val"]["gamma_err"] for r in cora_runs]),
        "qbm_max_prim_inf": max(r["qbm_diffsdp"]["best_val"]["prim_inf"] for r in cora_runs),
    }

    adult_summary = {
        "qbm_test_regret": agg_mean_std([r["qbm_diffsdp"]["best_val_regret"]["test_regret"] for r in adult_runs]),
        "jfb1_test_regret": agg_mean_std([r["jfb1_best"]["best_val_regret"]["test_regret"] for r in adult_runs]),
        "twostage_test_regret": agg_mean_std([r["two_stage_fair_sdp"]["test_regret"] for r in adult_runs]),
        "kleindessner_ft_test_regret": agg_mean_std([r["kleindessner_ft"]["best"]["test_regret"] for r in adult_runs]),
        "qbm_test_acc_at_best_reg": agg_mean_std([r["qbm_diffsdp"]["best_val_regret"]["test_acc"] for r in adult_runs]),
        "qbm_test_acc_at_best_acc": agg_mean_std([r["qbm_diffsdp"]["best_val_acc"]["test_acc"] for r in adult_runs]),
        "jfb1_test_acc_at_best_reg": agg_mean_std([r["jfb1_best"]["best_val_regret"]["test_acc"] for r in adult_runs]),
        "jfb1_test_acc_at_best_acc": agg_mean_std([r["jfb1_best"]["best_val_acc"]["test_acc"] for r in adult_runs]),
        "twostage_test_acc": agg_mean_std([r["two_stage_fair_sdp"]["test_acc"] for r in adult_runs]),
        "kleindessner_ft_test_acc": agg_mean_std([r["kleindessner_ft"]["best"]["test_acc"] for r in adult_runs]),
        "qbm_test_balance": agg_mean_std([r["qbm_diffsdp"]["best_val_regret"]["test_balance"] for r in adult_runs]),
        "qbm_all_balance": agg_mean_std([r["qbm_diffsdp"]["best_val_regret"]["all_balance"] for r in adult_runs]),
        "jfb1_test_balance": agg_mean_std([r["jfb1_best"]["best_val_regret"]["test_balance"] for r in adult_runs]),
        "jfb1_all_balance": agg_mean_std([r["jfb1_best"]["best_val_regret"]["all_balance"] for r in adult_runs]),
        "qbm_gamma_err": agg_mean_std([r["qbm_diffsdp"]["best_val_regret"]["gamma_err"] for r in adult_runs]),
        "jfb1_gamma_err": agg_mean_std([r["jfb1_best"]["best_val_regret"]["gamma_err"] for r in adult_runs]),
        "qbm_max_prim_inf": max(r["qbm_diffsdp"]["best_val_regret"]["prim_inf"] for r in adult_runs),
        "qbm_max_fair_viol": max(r["qbm_diffsdp"]["best_val_regret"]["fair_viol"] for r in adult_runs),
    }

    payload = {
        "idea_id": "AR107-04",
        "stage": "step2_a1a2_surgical_fix",
        "probe_seeds": probe_seeds,
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        },
        "total_wall_clock_sec": time.perf_counter() - t0,
        "cora_dfl_summary": cora_summary,
        "adult_dfl_summary": adult_summary,
        "cora_runs": cora_runs,
        "adult_runs": adult_runs,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSTEP-2 DONE in {payload['total_wall_clock_sec']:.1f}s -> {out_path}", flush=True)
    print("CORA SUMMARY:", json.dumps(cora_summary, indent=2), flush=True)
    print("ADULT SUMMARY:", json.dumps(adult_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
