"""Stage-0b Prototype Probe for AR107-04 (QBM-DiffSDP).

Runs strictly on A100-80GB:
  - Upstream GNN/MLP encoders in strict torch.float32 (allow_tf32=False)
  - Outer SDP forward BM-ALM, thin SVD, FP64 active-rank polish, deflated Lanczos
    certificate, and 3-block active-face backward in native torch.float64.
  - Absorbs ALL External Review P0/P1 surgical patches:
      * Suite 1 (Cora n=2708): strictly Slater interior-feasible anchor pairs
        (0.85 / 0.05) + global balance (1/n) 1^T X 1 = gamma > 1; warm-start
        (V^{(t-1)}, y^{(t-1)}) + 2 buffer cols + per-epoch deflated Lanczos;
        full G8 supervision parity across QBM-DiffSDP, Two-Stage SDP, DMoN+AL,
        Supervised GNN+Sinkhorn/AL, 1-Step JFB, and Veto-1a speed check.
      * Suite 2 (UCI Adult n=2000 kNN graph): nullspace factorization V = P_F V_tilde
        (P_F = I - Q_F Q_F^T, O(ng)) enforcing true per-cluster fairness F^T X = 0
        simultaneously with unit-diagonal diag(P_F X_tilde P_F) = 1; evaluated on
        held-out Clustering Accuracy, NMI, Rounded Discrete Balance Ratio, and
        continuous simultaneous feasibility vs Differentiable Kleindessner ICML'19
        Nullspace eigh(Z^T L_theta Z), Soft-Fairness MLP Penalty, and Two-Stage SDP.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Strict FP32 no-TF32 policy globally
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from baselines_stage0a import (
    veto1a_tikhonov_full_vy_backward,
    veto1c_unrolled_bm_alm_backward,
)
from data_loaders import load_planetoid, load_uci_adult_knn
from qbm_sdp_core import (
    ActiveFaceKKT,
    StructuredSDP,
    factorized_grad_C_entries,
    qbm_diffsdp_backward,
    solve_qbm_forward,
)


def atomic_write_json(path: str, data: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Hungarian-matched clustering accuracy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    mask = y_true >= 0
    y_true, y_pred = y_true[mask], y_pred[mask]
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    dim = max(int(y_true.max()) + 1, int(y_pred.max()) + 1)
    cm = np.zeros((dim, dim), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    r, c = linear_sum_assignment(-cm)
    return float(cm[r, c].sum() / max(1, len(y_true)))


def discrete_balance_ratio(clusters: np.ndarray, groups: np.ndarray) -> float:
    """Standard Chierichetti / Kleindessner discrete balance ratio in [0, 1]:
        min_c min_g min( P(G=g | C=c) / P(G=g), P(G=g) / P(G=g | C=c) )
    Equals 1.0 iff every discrete cluster matches global demographic proportions exactly.
    """
    clusters = np.asarray(clusters, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    uniq_g = np.unique(groups)
    uniq_c = np.unique(clusters)
    if len(uniq_c) < 2:
        return 0.0
    p_global = {g: float((groups == g).mean()) for g in uniq_g}
    min_ratio = 1.0
    for c in uniq_c:
        idx = clusters == c
        if idx.sum() == 0:
            return 0.0
        for g in uniq_g:
            p_cg = float((groups[idx] == g).mean())
            pg = p_global[g]
            if pg <= 0:
                continue
            r = min(p_cg / pg, pg / max(p_cg, 1e-12)) if p_cg > 0 else 0.0
            min_ratio = min(min_ratio, r)
    return float(min_ratio)


def spectral_round_factor(U: torch.Tensor, Sigma: torch.Tensor, n_clusters: int, seed: int = 42) -> np.ndarray:
    """Deterministic KMeans rounding of low-rank SDP factor V = U Sigma."""
    V = (U * Sigma.unsqueeze(0)).detach().cpu().numpy()
    k_use = min(n_clusters, V.shape[1])
    emb = V[:, :k_use]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed)
    return km.fit_predict(emb)


# ---------------------------------------------------------------------------
# Strict FP32 Encoders (allow_tf32 = False)
# ---------------------------------------------------------------------------

class TwoLayerGCN(nn.Module):
    """Strict FP32 2-Layer GCN backbone shared across ALL Cora arms (G8 parity)."""

    def __init__(self, in_dim: int, hid_dim: int = 64, out_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid_dim)
        self.lin2 = nn.Linear(hid_dim, out_dim)
        self.dropout = dropout
        # Edge cost affine parameters for SDP edge weights
        self.edge_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.edge_bias = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    def encode(self, X: torch.Tensor, A_norm_row: torch.Tensor, A_norm_col: torch.Tensor, A_norm_val: torch.Tensor) -> torch.Tensor:
        def sp_agg(H: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(H)
            out.index_add_(0, A_norm_row, A_norm_val.unsqueeze(1) * H[A_norm_col])
            return out

        H = self.lin1(X)
        H = sp_agg(H)
        H = F.relu(H)
        H = F.dropout(H, p=self.dropout, training=self.training)
        H = self.lin2(H)
        H = sp_agg(H)
        return H

    def edge_costs(self, Z: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        Zn = F.normalize(Z, p=2, dim=1)
        sim = (Zn[u] * Zn[v]).sum(dim=1)  # in [-1, 1]
        # Signed cost: high similarity -> negative cost (encourages X_{ij} -> 1)
        return -self.edge_scale * (sim - self.edge_bias)


class TwoLayerMLP(nn.Module):
    """Strict FP32 2-Layer MLP metric encoder shared across ALL UCI Adult arms (G8 parity)."""

    def __init__(self, in_dim: int, hid_dim: int = 64, out_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, out_dim),
        )
        self.edge_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.edge_bias = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)

    def edge_affinities_and_costs(self, Z: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Zn = F.normalize(Z, p=2, dim=1)
        cos = (Zn[u] * Zn[v]).sum(dim=1)  # [-1, 1]
        # Positive similarity weight w_ij in (0, 2) for Laplacian (Kleindessner)
        w_pos = F.softplus(self.edge_scale * (cos + 0.5)) + 1e-3
        # Signed cost c_ij for correlation-clustering SDP
        c_signed = -self.edge_scale * (cos - self.edge_bias)
        return w_pos, c_signed


def build_norm_adj(n: int, edges: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} in edge-list form (FP32)."""
    u = edges[:, 0]
    v = edges[:, 1]
    self_idx = np.arange(n, dtype=np.int64)
    rows = np.concatenate([u, v, self_idx])
    cols = np.concatenate([v, u, self_idx])
    deg = np.zeros(n, dtype=np.float32)
    np.add.at(deg, rows, 1.0)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    vals = inv_sqrt[rows] * inv_sqrt[cols]
    return (
        torch.tensor(rows, dtype=torch.long, device=device),
        torch.tensor(cols, dtype=torch.long, device=device),
        torch.tensor(vals, dtype=torch.float32, device=device),
    )


def build_supervised_pairs(
    train_idx: np.ndarray,
    labels: np.ndarray,
    n_anchors: int,
    seed: int = 42,
    max_sup_pairs: int = 3000,
) -> Dict[str, np.ndarray]:
    """Split train_idx pairs into:
      - disjoint anchor pairs for hard linear SDP constraints (X_{pq} = 0.85 or 0.05)
      - remaining labeled training pairs for anti-Danskin argmin loss (zero test leakage!)
    """
    rng = np.random.default_rng(seed)
    t_nodes = np.array([i for i in train_idx if labels[i] >= 0], dtype=np.int64)
    rng.shuffle(t_nodes)

    # Disjoint anchor pairs (half must-link, half cannot-link)
    anchor_i, anchor_j, anchor_b = [], [], []
    used = set()
    by_cls: Dict[int, List[int]] = {}
    for nd in t_nodes:
        by_cls.setdefault(int(labels[nd]), []).append(int(nd))
    # Must-link anchors
    for cls, nds in by_cls.items():
        for k in range(0, len(nds) - 1, 2):
            if len(anchor_i) >= n_anchors // 2:
                break
            a, b = nds[k], nds[k + 1]
            if a not in used and b not in used:
                used.add(a); used.add(b)
                anchor_i.append(a); anchor_j.append(b); anchor_b.append(0.85)
    # Cannot-link anchors
    rem = [int(nd) for nd in t_nodes if int(nd) not in used]
    rng.shuffle(rem)
    for idx_a in range(len(rem)):
        if len(anchor_i) >= n_anchors:
            break
        a = rem[idx_a]
        if a in used:
            continue
        for idx_b in range(idx_a + 1, len(rem)):
            b = rem[idx_b]
            if b not in used and labels[a] != labels[b]:
                used.add(a); used.add(b)
                anchor_i.append(a); anchor_j.append(b); anchor_b.append(0.05)
                break

    anchor_set = {(min(a, b), max(a, b)) for a, b in zip(anchor_i, anchor_j)}

    # Balanced positive/negative supervised training pairs (strictly inside train_idx!)
    pos_u, pos_v, neg_u, neg_v = [], [], [], []
    for i_idx in range(len(t_nodes)):
        a = int(t_nodes[i_idx])
        for j_idx in range(i_idx + 1, len(t_nodes)):
            b = int(t_nodes[j_idx])
            key = (min(a, b), max(a, b))
            if key in anchor_set:
                continue
            if labels[a] == labels[b]:
                pos_u.append(a); pos_v.append(b)
            else:
                neg_u.append(a); neg_v.append(b)
    n_each = min(len(pos_u), len(neg_u), max_sup_pairs // 2)
    pos_sel = rng.choice(len(pos_u), size=n_each, replace=False)
    neg_sel = rng.choice(len(neg_u), size=n_each, replace=False)
    sup_u = np.concatenate([np.array(pos_u)[pos_sel], np.array(neg_u)[neg_sel]]).astype(np.int64)
    sup_v = np.concatenate([np.array(pos_v)[pos_sel], np.array(neg_v)[neg_sel]]).astype(np.int64)
    sup_t = np.concatenate([np.ones(n_each, dtype=np.float64), np.zeros(n_each, dtype=np.float64)])

    return {
        "anchor_i": np.array(anchor_i, dtype=np.int64),
        "anchor_j": np.array(anchor_j, dtype=np.int64),
        "anchor_b": np.array(anchor_b, dtype=np.float64),
        "sup_u": sup_u,
        "sup_v": sup_v,
        "sup_t": sup_t,
    }


def eval_pairwise_loss_and_GX(
    U: torch.Tensor,
    Sigma: torch.Tensor,
    sup_u: torch.Tensor,
    sup_v: torch.Tensor,
    sup_t: torch.Tensor,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """Anti-Danskin argmin loss L(X*) = 0.5 / |P| sum (X*_{uv} - t_{uv})^2."""
    V = U * Sigma.unsqueeze(0)
    x_uv = (V[sup_u] * V[sup_v]).sum(dim=1)
    diff = x_uv - sup_t
    scale = 1.0 / max(1, int(sup_u.numel()))
    loss_val = float(0.5 * scale * (diff * diff).sum().item())
    w = (0.5 * scale * diff).unsqueeze(1)
    G_X_U = torch.zeros_like(U)
    G_X_U.index_add_(0, sup_u, w * U[sup_v])
    G_X_U.index_add_(0, sup_v, w * U[sup_u])
    U_GX_U = U.T @ G_X_U
    U_GX_U = 0.5 * (U_GX_U + U_GX_U.T)
    return loss_val, G_X_U, U_GX_U


def compute_constraint_violation_dense_soft(
    S: torch.Tensor,
    anchor_i: torch.Tensor,
    anchor_j: torch.Tensor,
    anchor_b: torch.Tensor,
    gamma: float,
) -> Dict[str, float]:
    """Compute exact linear constraint violation for soft clustering assignment S (n, K)
    inducing Gram matrix X = S_norm S_norm^T (row-normalized so diag(X) = 1 if applicable,
    plus raw S S^T violation).
    """
    n = S.shape[0]
    # Raw X = S S^T (notice diag(S S^T) = ||S_i||^2 <= 1, NOT 1 unless 1-hot!)
    diag_raw = (S * S).sum(dim=1)
    diag_viol_raw = float((diag_raw - 1.0).abs().max().item())
    # Row-normalized X_norm = Sn Sn^T has diag = 1
    Sn = F.normalize(S, p=2, dim=1)
    pair_val = (Sn[anchor_i] * Sn[anchor_j]).sum(dim=1)
    pair_viol = float((pair_val - anchor_b.to(S.dtype)).abs().max().item())
    s_sum = Sn.sum(dim=0)
    bal_val = float((s_sum * s_sum).sum().item()) / n
    bal_viol = abs(bal_val - gamma) / max(gamma, 1.0)
    return {
        "diag_viol_raw": diag_viol_raw,
        "pair_viol_norm": pair_viol,
        "balance_rel_viol_norm": bal_viol,
        "max_linear_viol_norm": max(pair_viol, bal_viol),
    }


def sinkhorn_balanced(logits: torch.Tensor, n_iters: int = 15, tau: float = 0.5) -> torch.Tensor:
    """Differentiable Sinkhorn-Knopp balanced soft cluster assignment S in R^{n x K}."""
    n, K = logits.shape
    Q = torch.exp((logits - logits.max(dim=1, keepdim=True).values) / tau)
    for _ in range(n_iters):
        Q = Q / Q.sum(dim=1, keepdim=True).clamp_min(1e-12)
        Q = Q / (Q.sum(dim=0, keepdim=True).clamp_min(1e-12) * (K / n))
    Q = Q / Q.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return Q


# ---------------------------------------------------------------------------
# SUITE 1: Cora (n=2708) Hard-Constrained Graph Partitioning / Correlation Clustering
# ---------------------------------------------------------------------------

def run_suite1_cora(cora: Dict, device: torch.device, seed: int = 42) -> Dict:
    print("\n" + "=" * 72)
    print("STAGE-0b SUITE 1: Cora (n=2708) Hard-Constrained Graph Partitioning")
    print("=" * 72, flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    n = cora["n"]
    K = cora["num_classes"]  # 7
    labels = cora["labels"]
    train_idx = cora["train_idx"]
    val_idx = cora["val_idx"]
    test_idx = cora["test_idx"]

    X_feat = torch.tensor(cora["features"], dtype=torch.float32, device=device)
    y_all = torch.tensor(labels, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)

    edges = cora["edges"]  # (E, 2) undirected u < v
    eu_t = torch.tensor(edges[:, 0], dtype=torch.long, device=device)
    ev_t = torch.tensor(edges[:, 1], dtype=torch.long, device=device)
    c_row = torch.cat([eu_t, ev_t], dim=0)
    c_col = torch.cat([ev_t, eu_t], dim=0)
    A_row, A_col, A_val = build_norm_adj(n, edges, device)

    # Constraints (strictly Slater interior feasible, train_idx ONLY!)
    pairs = build_supervised_pairs(train_idx, labels, n_anchors=36, seed=seed, max_sup_pairs=3000)
    anchor_i = torch.tensor(pairs["anchor_i"], dtype=torch.long, device=device)
    anchor_j = torch.tensor(pairs["anchor_j"], dtype=torch.long, device=device)
    anchor_b = torch.tensor(pairs["anchor_b"], dtype=torch.float64, device=device)
    sup_u = torch.tensor(pairs["sup_u"], dtype=torch.long, device=device)
    sup_v = torch.tensor(pairs["sup_v"], dtype=torch.long, device=device)
    sup_t = torch.tensor(pairs["sup_t"], dtype=torch.float64, device=device)

    gamma = float(n) / float(K)  # ~386.86 > 1, strictly Slater interior feasible!
    one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)
    b_lr = torch.tensor([gamma], dtype=torch.float64, device=device)

    def make_cora_sdp(edge_c_fp64: torch.Tensor) -> StructuredSDP:
        c_val = torch.cat([0.5 * edge_c_fp64, 0.5 * edge_c_fp64], dim=0)
        return StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val,
            unit_diag=True,
            pair_i=anchor_i, pair_j=anchor_j, b_pair=anchor_b,
            lr_u=one_vec, lr_v=one_vec, b_lr=b_lr,
            device=device,
        )

    def eval_clusters(pred: np.ndarray) -> Dict[str, float]:
        return {
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_ari": float(adjusted_rand_score(labels[val_idx], pred[val_idx])),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_ari": float(adjusted_rand_score(labels[test_idx], pred[test_idx])),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
        }

    # --- Helper: train a Two-Stage GCN on train_idx pairwise + CE supervision ---
    print("\n--- Arm 1: Veto-1d (Two-Stage Predict-Then-Solve SDP) ---", flush=True)
    torch.manual_seed(seed)
    gcn_2s = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    cls_head_2s = nn.Linear(32, K).to(device)
    opt_2s = torch.optim.Adam(list(gcn_2s.parameters()) + list(cls_head_2s.parameters()), lr=1e-2, weight_decay=5e-4)
    t0 = time.perf_counter()
    for ep in range(150):
        gcn_2s.train(); cls_head_2s.train()
        opt_2s.zero_grad()
        Z = gcn_2s.encode(X_feat, A_row, A_col, A_val)
        Zn = F.normalize(Z, p=2, dim=1)
        sim_sup = (Zn[sup_u] * Zn[sup_v]).sum(dim=1)
        # Predict 0/1 similarity + node CE (full G8 supervision!)
        loss_pair = F.mse_loss(0.5 * (sim_sup + 1.0), sup_t.float())
        loss_ce = F.cross_entropy(cls_head_2s(Z[train_t]), y_all[train_t])
        loss = loss_pair + 0.5 * loss_ce
        loss.backward()
        opt_2s.step()
    gcn_2s.eval()
    with torch.no_grad():
        Z_2s = gcn_2s.encode(X_feat, A_row, A_col, A_val)
        ec_2s = gcn_2s.edge_costs(Z_2s, eu_t, ev_t).double()
    sdp_2s = make_cora_sdp(ec_2s)
    fwd_2s = solve_qbm_forward(
        sdp_2s, r_init=10, seed=seed, alm_outer=40, alm_inner=80,
        alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=8, polish_tol=1e-9, lanczos_steps=25,
    )
    pred_2s = spectral_round_factor(fwd_2s.U, fwd_2s.Sigma, K, seed=seed)
    m_2s = eval_clusters(pred_2s)
    res_two_stage = {
        "train_and_solve_sec": time.perf_counter() - t0,
        "r_star": fwd_2s.r_star,
        "prim_inf": fwd_2s.prim_inf,
        "SU_norm": fwd_2s.SU_norm,
        "lam_min_S_perp": fwd_2s.lam_min_S_perp,
        "metrics": m_2s,
    }
    print(
        f"[Two-Stage SDP] val_NMI={m_2s['val_nmi']:.4f} test_NMI={m_2s['test_nmi']:.4f} "
        f"test_ARI={m_2s['test_ari']:.4f} viol={fwd_2s.prim_inf:.2e} r*={fwd_2s.r_star} "
        f"t={res_two_stage['train_and_solve_sec']:.1f}s",
        flush=True,
    )

    # --- Arm 2: Veto-1d (GNN + DMoN + Augmented Lagrangian Penalty, identical Y_train supervision!) ---
    print("\n--- Arm 2: Veto-1d (GNN + DMoN + AL Penalty, G8 parity) ---", flush=True)
    torch.manual_seed(seed)
    gcn_dmon = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    head_dmon = nn.Linear(32, K).to(device)
    opt_dmon = torch.optim.Adam(list(gcn_dmon.parameters()) + list(head_dmon.parameters()), lr=1e-2, weight_decay=5e-4)
    # Graph degree vector for DMoN modularity
    deg_f = torch.zeros(n, dtype=torch.float32, device=device)
    deg_f.index_add_(0, c_row, torch.ones_like(c_row, dtype=torch.float32))
    two_m_edges = float(deg_f.sum().item())

    lam_pair = torch.zeros(len(anchor_i), dtype=torch.float32, device=device)
    lam_bal = torch.zeros(1, dtype=torch.float32, device=device)
    rho_al = 2.0
    best_dmon = {"val_nmi": -1.0}
    t0 = time.perf_counter()
    for ep in range(200):
        gcn_dmon.train(); head_dmon.train()
        opt_dmon.zero_grad()
        Z = gcn_dmon.encode(X_feat, A_row, A_col, A_val)
        logits = head_dmon(Z)
        S = F.softmax(logits, dim=1)  # (n, K)
        # DMoN modularity loss: -1/(2m) tr(S^T A S - (d^T S)^2 / 2m)
        AS = torch.zeros_like(S)
        AS.index_add_(0, c_row, S[c_col])
        mod_num = (S * AS).sum() - ((deg_f.unsqueeze(1) * S).sum(dim=0) ** 2).sum() / two_m_edges
        loss_mod = -mod_num / two_m_edges
        # DMoN collapse regularization
        col_sums = S.sum(dim=0)
        loss_coll = math.sqrt(K) / n * col_sums.norm() - 1.0
        # Exact same Y_train supervision (CE + pairwise) for G8 parity!
        loss_ce = F.cross_entropy(logits[train_t], y_all[train_t])
        Sn = F.normalize(S, p=2, dim=1)
        loss_sup_pair = F.mse_loss((Sn[sup_u] * Sn[sup_v]).sum(dim=1), sup_t.float())
        # Augmented Lagrangian soft penalty on anchors + balance
        viol_p = (Sn[anchor_i] * Sn[anchor_j]).sum(dim=1) - anchor_b.float()
        bal_v = ((Sn.sum(dim=0) ** 2).sum() / n - gamma) / gamma
        loss_al = (
            -(lam_pair * viol_p).sum() + 0.5 * rho_al * (viol_p ** 2).sum()
            - lam_bal * bal_v + 0.5 * rho_al * (bal_v ** 2)
        )
        loss = loss_ce + loss_sup_pair + 0.5 * (loss_mod + loss_coll) + loss_al
        loss.backward()
        opt_dmon.step()
        if (ep + 1) % 20 == 0:
            with torch.no_grad():
                lam_pair = lam_pair - rho_al * viol_p.detach()
                lam_bal = lam_bal - rho_al * bal_v.detach()
                rho_al = min(rho_al * 1.5, 50.0)
        if (ep + 1) % 10 == 0:
            gcn_dmon.eval(); head_dmon.eval()
            with torch.no_grad():
                S_ev = F.softmax(head_dmon(gcn_dmon.encode(X_feat, A_row, A_col, A_val)), dim=1)
                pred_arg = S_ev.argmax(dim=1).cpu().numpy()
                m_ev = eval_clusters(pred_arg)
                v_ev = compute_constraint_violation_dense_soft(S_ev, anchor_i, anchor_j, anchor_b, gamma)
                if m_ev["val_nmi"] > best_dmon["val_nmi"]:
                    best_dmon = {**m_ev, "violation": v_ev, "epoch": ep + 1}
    best_dmon["train_sec"] = time.perf_counter() - t0
    print(
        f"[DMoN+AL] val_NMI={best_dmon['val_nmi']:.4f} test_NMI={best_dmon['test_nmi']:.4f} "
        f"test_ARI={best_dmon['test_ari']:.4f} viol={best_dmon['violation']['max_linear_viol_norm']:.2e} "
        f"(diag_raw={best_dmon['violation']['diag_viol_raw']:.2e}) t={best_dmon['train_sec']:.1f}s",
        flush=True,
    )

    # --- Arm 3: Veto-1d (Supervised 2-Layer GNN + Sinkhorn/AL, External Review P0 #3) ---
    print("\n--- Arm 3: Veto-1d (Supervised 2-Layer GNN + Sinkhorn/AL, G8 parity) ---", flush=True)
    torch.manual_seed(seed)
    gcn_sk = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    head_sk = nn.Linear(32, K).to(device)
    opt_sk = torch.optim.Adam(list(gcn_sk.parameters()) + list(head_sk.parameters()), lr=1e-2, weight_decay=5e-4)
    lam_p_sk = torch.zeros(len(anchor_i), dtype=torch.float32, device=device)
    rho_sk = 2.0
    best_sk = {"val_nmi": -1.0}
    t0 = time.perf_counter()
    for ep in range(200):
        gcn_sk.train(); head_sk.train()
        opt_sk.zero_grad()
        Z = gcn_sk.encode(X_feat, A_row, A_col, A_val)
        logits = head_sk(Z)
        S = sinkhorn_balanced(logits, n_iters=12, tau=0.5)
        loss_ce = F.cross_entropy(torch.log(S[train_t].clamp_min(1e-8)), y_all[train_t])
        Sn = F.normalize(S, p=2, dim=1)
        loss_sup_pair = F.mse_loss((Sn[sup_u] * Sn[sup_v]).sum(dim=1), sup_t.float())
        viol_p = (Sn[anchor_i] * Sn[anchor_j]).sum(dim=1) - anchor_b.float()
        loss_al = -(lam_p_sk * viol_p).sum() + 0.5 * rho_sk * (viol_p ** 2).sum()
        loss = loss_ce + loss_sup_pair + loss_al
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
                pred_arg = S_ev.argmax(dim=1).cpu().numpy()
                m_ev = eval_clusters(pred_arg)
                v_ev = compute_constraint_violation_dense_soft(S_ev, anchor_i, anchor_j, anchor_b, gamma)
                if m_ev["val_nmi"] > best_sk["val_nmi"]:
                    best_sk = {**m_ev, "violation": v_ev, "epoch": ep + 1}
    best_sk["train_sec"] = time.perf_counter() - t0
    print(
        f"[GNN+Sinkhorn/AL] val_NMI={best_sk['val_nmi']:.4f} test_NMI={best_sk['test_nmi']:.4f} "
        f"test_ARI={best_sk['test_ari']:.4f} viol={best_sk['violation']['max_linear_viol_norm']:.2e} "
        f"(diag_raw={best_sk['violation']['diag_viol_raw']:.2e}) t={best_sk['train_sec']:.1f}s",
        flush=True,
    )

    # --- Arm 4: QBM-DiffSDP End-to-End (Warm-start + 2 buffer cols + per-epoch Lanczos & timing!) ---
    print("\n--- Arm 4: QBM-DiffSDP (End-to-End Differentiable SDP Layer, Warm-Start) ---", flush=True)
    torch.manual_seed(seed)
    gcn_qbm = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    opt_qbm = torch.optim.Adam(gcn_qbm.parameters(), lr=1.5e-2, weight_decay=5e-4)

    V_warm, y_warm = None, None
    n_epochs_qbm = 25
    qbm_history = []
    best_qbm = {"val_nmi": -1.0}
    last_sdp_qbm, last_fwd_qbm = None, None
    t0_all = time.perf_counter()
    for ep in range(n_epochs_qbm):
        gcn_qbm.train()
        opt_qbm.zero_grad()
        Z = gcn_qbm.encode(X_feat, A_row, A_col, A_val)
        ec_f32 = gcn_qbm.edge_costs(Z, eu_t, ev_t)
        sdp = make_cora_sdp(ec_f32.detach().double())

        # Warm-start with +2 random buffer columns (External Review P1 #4)
        if V_warm is not None:
            gen_buf = torch.Generator(device=device).manual_seed(seed + ep)
            buf = torch.randn((n, 2), dtype=torch.float64, device=device, generator=gen_buf) * 1e-3
            V_in = torch.cat([V_warm, buf], dim=1)
            r_in = V_in.shape[1]
            alm_out_ep = 18
        else:
            V_in = None
            r_in = 10
            alm_out_ep = 35

        fwd = solve_qbm_forward(
            sdp, r_init=r_in, seed=seed + ep, alm_outer=alm_out_ep, alm_inner=60,
            alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-8,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_warm,
        )
        V_warm = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_warm = fwd.y.detach()
        last_sdp_qbm, last_fwd_qbm = sdp, fwd

        loss_val, G_X_U, U_GX_U = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
        Wp, WM, Wy, bwd_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-9, max_iter=1500
        )
        # Sparse O(|E| r*) edge gradient back into FP32 GNN!
        # Since C_{u,v} = C_{v,u} = 0.5 * ec, dL/d(ec_e) = 0.5 * ((dL/dC)_{u,v} + (dL/dC)_{v,u}) = (dL/dC)_{u,v}
        grad_ec_fp64 = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
        ec_f32.backward(grad_ec_fp64.float())
        torch.nn.utils.clip_grad_norm_(gcn_qbm.parameters(), max_norm=5.0)
        opt_qbm.step()

        pred_ep = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        m_ep = eval_clusters(pred_ep)
        ep_rec = {
            "epoch": ep + 1,
            "loss": loss_val,
            "r_star": fwd.r_star,
            "prim_inf": fwd.prim_inf,
            "SU_norm": fwd.SU_norm,
            "lam_min_S": fwd.lam_min_S,
            "lam_min_S_perp": fwd.lam_min_S_perp,
            "sigma_min_JM": bwd_inf["sigma_min_JM"],
            "delta_perp_triggered": bwd_inf["delta_perp_triggered"],
            "saddle_escapes": fwd.saddle_escapes,
            "timings_ms": {**fwd.timings_ms, "backward_ms": bwd_inf["backward_ms"]},
            "minres_iters": bwd_inf["iters"],
            **m_ep,
        }
        qbm_history.append(ep_rec)
        if m_ep["val_nmi"] > best_qbm["val_nmi"]:
            best_qbm = {**ep_rec}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(
                f"  [QBM ep {ep+1:2d}] loss={loss_val:.4f} val_NMI={m_ep['val_nmi']:.4f} "
                f"test_NMI={m_ep['test_nmi']:.4f} test_ARI={m_ep['test_ari']:.4f} "
                f"r*={fwd.r_star} viol={fwd.prim_inf:.2e} ||SU||={fwd.SU_norm:.2e} "
                f"fwd={fwd.timings_ms['forward_total_ms']:.0f}ms bwd={bwd_inf['backward_ms']:.0f}ms",
                flush=True,
            )
    qbm_total_sec = time.perf_counter() - t0_all

    # --- Arm 5: Veto-1c (1-Step JFB End-to-End, same epochs & warm-start!) ---
    print("\n--- Arm 5: Veto-1c (1-Step JFB End-to-End on Cora n=2708) ---", flush=True)
    torch.manual_seed(seed)
    gcn_jfb = TwoLayerGCN(X_feat.shape[1], 64, 32, dropout=0.3).to(device)
    opt_jfb = torch.optim.Adam(gcn_jfb.parameters(), lr=1.5e-2, weight_decay=5e-4)
    V_w_j, y_w_j = None, None
    best_jfb = {"val_nmi": -1.0}
    t0_j = time.perf_counter()
    for ep in range(n_epochs_qbm):
        gcn_jfb.train()
        opt_jfb.zero_grad()
        Z = gcn_jfb.encode(X_feat, A_row, A_col, A_val)
        ec_f32 = gcn_jfb.edge_costs(Z, eu_t, ev_t)
        sdp = make_cora_sdp(ec_f32.detach().double())
        V_in = torch.cat([V_w_j, torch.randn((n, 2), dtype=torch.float64, device=device) * 1e-3], dim=1) if V_w_j is not None else None
        fwd = solve_qbm_forward(
            sdp, r_init=(V_in.shape[1] if V_in is not None else 10), seed=seed + ep,
            alm_outer=(18 if V_in is not None else 35), alm_inner=60,
            alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-8,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_w_j,
        )
        V_w_j = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_w_j = fwd.y.detach()

        # 1-step JFB backward
        def loss_of_V_cora(V_cur):
            x_uv = (V_cur[sup_u] * V_cur[sup_v]).sum(dim=1)
            diff = x_uv - sup_t
            return 0.5 / max(1, int(sup_u.numel())) * (diff * diff).sum()

        grad_cval_j, _, _ = veto1c_unrolled_bm_alm_backward(
            sdp, V_w_j, y_w_j, loss_of_V_cora, K_steps=1, rho=10.0
        )
        # c_val = cat([0.5*ec, 0.5*ec]) => dL/d(ec) = 0.5*(g[:E] + g[E:])
        E_cnt = eu_t.numel()
        grad_ec_j = 0.5 * (grad_cval_j[:E_cnt] + grad_cval_j[E_cnt:])
        ec_f32.backward(grad_ec_j.float())
        torch.nn.utils.clip_grad_norm_(gcn_jfb.parameters(), max_norm=5.0)
        opt_jfb.step()

        pred_ep = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        m_ep = eval_clusters(pred_ep)
        if m_ep["val_nmi"] > best_jfb["val_nmi"]:
            best_jfb = {"epoch": ep + 1, "r_star": fwd.r_star, "prim_inf": fwd.prim_inf, **m_ep}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(
                f"  [JFB1 ep {ep+1:2d}] val_NMI={m_ep['val_nmi']:.4f} test_NMI={m_ep['test_nmi']:.4f} "
                f"test_ARI={m_ep['test_ari']:.4f}",
                flush=True,
            )
    best_jfb["train_sec"] = time.perf_counter() - t0_j

    # --- Arm 6: Veto-1a (Tikhonov r=2r*) backward wall-clock check on converged Cora SDP ---
    _, gxu_chk, ugxu_chk = eval_pairwise_loss_and_GX(last_fwd_qbm.U, last_fwd_qbm.Sigma, sup_u, sup_v, sup_t)
    _, _, _, qbm_bwd_chk = qbm_diffsdp_backward(
        last_sdp_qbm, last_fwd_qbm.U, last_fwd_qbm.Sigma, last_fwd_qbm.y, gxu_chk, ugxu_chk, tol=1e-9, max_iter=2000
    )
    r_ov = 2 * last_fwd_qbm.r_star
    Q_r, _ = torch.linalg.qr(torch.randn((r_ov, r_ov), dtype=torch.float64, device=device))
    V_pad = torch.zeros((n, r_ov), dtype=torch.float64, device=device)
    V_pad[:, : last_fwd_qbm.r_star] = last_fwd_qbm.U * last_fwd_qbm.Sigma.unsqueeze(0)
    V_2r = V_pad @ Q_r
    x_uv2 = (V_2r[sup_u] * V_2r[sup_v]).sum(dim=1)
    w2 = (0.5 / max(1, int(sup_u.numel())) * (x_uv2 - sup_t)).unsqueeze(1)
    G_X_V2 = torch.zeros_like(V_2r)
    G_X_V2.index_add_(0, sup_u, w2 * V_2r[sup_v])
    G_X_V2.index_add_(0, sup_v, w2 * V_2r[sup_u])
    _, _, v1a_bwd_chk = veto1a_tikhonov_full_vy_backward(
        last_sdp_qbm, V_2r, last_fwd_qbm.y, G_X_V2, lam_tikh=1e-6, tol=1e-9, max_iter=2000, use_precond=True
    )
    bwd_speedup_vs_v1a = v1a_bwd_chk["backward_ms"] / max(qbm_bwd_chk["backward_ms"], 1e-6)
    print(
        f"[Cora Backward Speed] QBM={qbm_bwd_chk['backward_ms']:.1f}ms ({qbm_bwd_chk['iters']}it) vs "
        f"Veto-1a(2r*)={v1a_bwd_chk['backward_ms']:.1f}ms ({v1a_bwd_chk['iters']}it) => {bwd_speedup_vs_v1a:.2f}x",
        flush=True,
    )

    return {
        "n": n,
        "num_classes": K,
        "two_stage_sdp": res_two_stage,
        "dmon_al": best_dmon,
        "gnn_sinkhorn_al": best_sk,
        "jfb1": best_jfb,
        "qbm_diffsdp": {
            "best": best_qbm,
            "total_train_sec": qbm_total_sec,
            "r_star_trajectory": [h["r_star"] for h in qbm_history],
            "history": qbm_history,
        },
        "backward_speed_check_vs_veto1a": {
            "qbm_ms": qbm_bwd_chk["backward_ms"],
            "qbm_iters": qbm_bwd_chk["iters"],
            "veto1a_ms": v1a_bwd_chk["backward_ms"],
            "veto1a_iters": v1a_bwd_chk["iters"],
            "speedup": bwd_speedup_vs_v1a,
        },
    }


# ---------------------------------------------------------------------------
# SUITE 2: UCI Adult (n=2000 kNN Graph) Fairness-Constrained SDP Layer
# ---------------------------------------------------------------------------

def run_suite2_adult(adult: Dict, device: torch.device, seed: int = 42) -> Dict:
    print("\n" + "=" * 72)
    print("STAGE-0b SUITE 2: UCI Adult (n=2000) Fairness-Constrained SDP (V = P_F V_tilde)")
    print("=" * 72, flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    n = adult["n"]
    K = 2
    labels = adult["labels"]
    groups = adult["groups"]
    train_idx = adult["train_idx"]
    val_idx = adult["val_idx"]
    test_idx = adult["test_idx"]

    X_feat = torch.tensor(adult["features"], dtype=torch.float32, device=device)
    y_all = torch.tensor(labels, dtype=torch.long, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    Q_F = torch.tensor(adult["Q_F"], dtype=torch.float64, device=device)  # (n, 1)
    Q_F_f32 = Q_F.float()

    edges = adult["edges"]
    eu_t = torch.tensor(edges[:, 0], dtype=torch.long, device=device)
    ev_t = torch.tensor(edges[:, 1], dtype=torch.long, device=device)
    c_row = torch.cat([eu_t, ev_t], dim=0)
    c_col = torch.cat([ev_t, eu_t], dim=0)

    # Strictly Slater-feasible train anchor pairs (for SDP & shared supervision)
    pairs = build_supervised_pairs(train_idx, labels, n_anchors=20, seed=seed, max_sup_pairs=3000)
    anchor_i = torch.tensor(pairs["anchor_i"], dtype=torch.long, device=device)
    anchor_j = torch.tensor(pairs["anchor_j"], dtype=torch.long, device=device)
    anchor_b = torch.tensor(pairs["anchor_b"], dtype=torch.float64, device=device)
    sup_u = torch.tensor(pairs["sup_u"], dtype=torch.long, device=device)
    sup_v = torch.tensor(pairs["sup_v"], dtype=torch.long, device=device)
    sup_t = torch.tensor(pairs["sup_t"], dtype=torch.float64, device=device)

    # Quick sanity verification: nullspace 3-block symmetry < 1e-12 on Adult!
    def make_adult_fair_sdp(edge_c_fp64: torch.Tensor) -> StructuredSDP:
        c_val = torch.cat([0.5 * edge_c_fp64, 0.5 * edge_c_fp64], dim=0)
        return StructuredSDP(
            n=n, c_row=c_row, c_col=c_col, c_val=c_val,
            unit_diag=True,
            pair_i=anchor_i, pair_j=anchor_j, b_pair=anchor_b,
            Q_null=Q_F,
            device=device,
        )

    def eval_adult_clusters(pred: np.ndarray) -> Dict[str, float]:
        return {
            "val_acc": clustering_accuracy(labels[val_idx], pred[val_idx]),
            "val_nmi": float(normalized_mutual_info_score(labels[val_idx], pred[val_idx])),
            "val_balance": discrete_balance_ratio(pred[val_idx], groups[val_idx]),
            "test_acc": clustering_accuracy(labels[test_idx], pred[test_idx]),
            "test_nmi": float(normalized_mutual_info_score(labels[test_idx], pred[test_idx])),
            "test_balance": discrete_balance_ratio(pred[test_idx], groups[test_idx]),
            "all_balance": discrete_balance_ratio(pred, groups),
        }

    # --- Arm 1: Veto-1d (Differentiable Kleindessner ICML'19 Nullspace torch.linalg.eigh(Z^T L_theta Z)) ---
    print("\n--- Arm 1: Veto-1d (Differentiable Kleindessner Nullspace eigh(Z^T L_theta Z)) ---", flush=True)
    # Build orthonormal basis Z in R^{n x (n-1)} for ker(Q_F^T)
    Q_comp, _ = torch.linalg.qr(Q_F_f32, mode="complete")
    Z_null = Q_comp[:, 1:].contiguous()  # (n, n-1)

    torch.manual_seed(seed)
    mlp_klein = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    opt_klein = torch.optim.Adam(mlp_klein.parameters(), lr=1e-2, weight_decay=1e-4)
    best_klein = {"val_acc": -1.0}
    t0 = time.perf_counter()
    for ep in range(30):
        mlp_klein.train()
        opt_klein.zero_grad()
        H_emb = mlp_klein.encode(X_feat)
        w_pos, _ = mlp_klein.edge_affinities_and_costs(H_emb, eu_t, ev_t)
        # Build dense symmetric graph Laplacian L_theta (n x n, O(n^2) memory, O(n^3) eigh!)
        W = torch.zeros((n, n), dtype=torch.float32, device=device)
        W[eu_t, ev_t] = w_pos
        W[ev_t, eu_t] = w_pos
        L_theta = torch.diag(W.sum(dim=1)) - W
        # Kleindessner reduced Laplacian Z^T L_theta Z
        L_red = Z_null.T @ L_theta @ Z_null
        L_red = 0.5 * (L_red + L_red.T)
        evals, evecs = torch.linalg.eigh(L_red)
        # Bottom K=2 eigenvectors (index 0 is constant 1_n since Q_F^T 1 = 0; take indices 1..K!)
        Y_fair = Z_null @ evecs[:, 1 : K + 1]  # (n, K), satisfies Q_F^T Y_fair = 0!
        # Notice Kleindessner CANNOT enforce diag(X) = 1: measure true Gram X = n/K * Y Y^T
        X_klein_diag = (n / float(K)) * (Y_fair * Y_fair).sum(dim=1)
        diag_viol_klein = float((X_klein_diag - 1.0).abs().max().item())
        fair_viol_klein = float((Q_F_f32.T @ Y_fair).norm().item() / max(float(Y_fair.norm().item()), 1e-12))

        Yn = F.normalize(Y_fair, p=2, dim=1)
        sim_sup = 0.5 * ((Yn[sup_u] * Yn[sup_v]).sum(dim=1) + 1.0)
        loss = F.mse_loss(sim_sup, sup_t.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp_klein.parameters(), 5.0)
        opt_klein.step()

        if (ep + 1) % 5 == 0 or ep == 0:
            emb_np = Yn.detach().cpu().numpy()
            pred_k = KMeans(n_clusters=K, n_init=20, random_state=seed).fit_predict(emb_np)
            m_k = eval_adult_clusters(pred_k)
            if m_k["val_acc"] > best_klein["val_acc"]:
                best_klein = {
                    "epoch": ep + 1,
                    "diag_viol": diag_viol_klein,
                    "fair_viol": fair_viol_klein,
                    **m_k,
                }
            print(
                f"  [Kleindessner ep {ep+1:2d}] loss={loss.item():.4f} val_acc={m_k['val_acc']:.4f} "
                f"test_acc={m_k['test_acc']:.4f} test_bal={m_k['test_balance']:.4f} "
                f"diag_viol={diag_viol_klein:.2e} fair_viol={fair_viol_klein:.2e}",
                flush=True,
            )
    best_klein["train_sec"] = time.perf_counter() - t0
    del Z_null, Q_comp
    torch.cuda.empty_cache()

    # --- Arm 2: Veto-1d (Soft-Fairness MLP Penalty Pareto Sweep) ---
    print("\n--- Arm 2: Veto-1d (Soft-Fairness MLP Penalty) ---", flush=True)
    soft_fair_pareto = []
    for lam_f in [1.0, 10.0, 100.0]:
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
            # Balance collapse guard
            loss_bal = ((S.mean(dim=0) - 0.5) ** 2).sum()
            loss = loss_ce + loss_pair + lam_f * loss_fair + 0.5 * loss_bal
            loss.backward()
            opt_sf.step()
            if (ep + 1) % 15 == 0:
                mlp_sf.eval(); head_sf.eval()
                with torch.no_grad():
                    S_ev = F.softmax(head_sf(mlp_sf.encode(X_feat)), dim=1)
                    pred_sf = S_ev.argmax(dim=1).cpu().numpy()
                    m_sf = eval_adult_clusters(pred_sf)
                    diag_v = float(((S_ev * S_ev).sum(dim=1) - 1.0).abs().max().item())
                    fair_v = float((Q_F_f32.T @ S_ev).norm().item() / max(float(S_ev.norm().item()), 1e-12))
                    if m_sf["val_acc"] > best_sf["val_acc"]:
                        best_sf = {"lam_fair": lam_f, "epoch": ep + 1, "diag_viol": diag_v, "fair_viol": fair_v, **m_sf}
        best_sf["train_sec"] = time.perf_counter() - t0
        soft_fair_pareto.append(best_sf)
        print(
            f"  [SoftFair lam={lam_f:5.1f}] val_acc={best_sf['val_acc']:.4f} test_acc={best_sf['test_acc']:.4f} "
            f"test_bal={best_sf['test_balance']:.4f} diag_viol={best_sf['diag_viol']:.2e} fair_viol={best_sf['fair_viol']:.2e}",
            flush=True,
        )

    # --- Arm 3: Veto-1d (Two-Stage Predict-Then-Solve Fair SDP) ---
    print("\n--- Arm 3: Veto-1d (Two-Stage Predict-Then-Solve Fair SDP) ---", flush=True)
    torch.manual_seed(seed)
    mlp_2s = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    cls_2s = nn.Linear(32, K).to(device)
    opt_2s = torch.optim.Adam(list(mlp_2s.parameters()) + list(cls_2s.parameters()), lr=1e-2, weight_decay=1e-4)
    t0 = time.perf_counter()
    for ep in range(150):
        mlp_2s.train(); cls_2s.train()
        opt_2s.zero_grad()
        H = mlp_2s.encode(X_feat)
        Hn = F.normalize(H, p=2, dim=1)
        loss_p = F.mse_loss(0.5 * ((Hn[sup_u] * Hn[sup_v]).sum(dim=1) + 1.0), sup_t.float())
        loss_c = F.cross_entropy(cls_2s(H[train_t]), y_all[train_t])
        (loss_p + 0.5 * loss_c).backward()
        opt_2s.step()
    mlp_2s.eval()
    with torch.no_grad():
        _, ec_2s = mlp_2s.edge_affinities_and_costs(mlp_2s.encode(X_feat), eu_t, ev_t)
    sdp_2s = make_adult_fair_sdp(ec_2s.double())
    fwd_2s = solve_qbm_forward(
        sdp_2s, r_init=8, seed=seed, alm_outer=35, alm_inner=70,
        alm_tol=1e-6, rank_tol=1e-3, do_polish=True, polish_steps=8, polish_tol=1e-9, lanczos_steps=25,
    )
    fair_viol_2s = float((Q_F.T @ fwd_2s.U).norm().item())
    pred_2s = spectral_round_factor(fwd_2s.U, fwd_2s.Sigma, K, seed=seed)
    m_2s = eval_adult_clusters(pred_2s)
    res_2s = {
        "train_and_solve_sec": time.perf_counter() - t0,
        "r_star": fwd_2s.r_star,
        "prim_inf": fwd_2s.prim_inf,
        "fair_viol_QF_U": fair_viol_2s,
        "SU_norm": fwd_2s.SU_norm,
        "metrics": m_2s,
    }
    print(
        f"[Two-Stage Fair SDP] val_acc={m_2s['val_acc']:.4f} test_acc={m_2s['test_acc']:.4f} "
        f"test_bal={m_2s['test_balance']:.4f} prim_viol={fwd_2s.prim_inf:.2e} fair_viol={fair_viol_2s:.2e} r*={fwd_2s.r_star}",
        flush=True,
    )

    # --- Arm 4: QBM-DiffSDP End-to-End Nullspace-Projected Fair SDP ---
    print("\n--- Arm 4: QBM-DiffSDP (End-to-End Nullspace Fair SDP, V = P_F V_tilde) ---", flush=True)
    torch.manual_seed(seed)
    mlp_qbm = TwoLayerMLP(X_feat.shape[1], 64, 32, dropout=0.2).to(device)
    opt_qbm = torch.optim.Adam(mlp_qbm.parameters(), lr=1.5e-2, weight_decay=1e-4)

    V_warm, y_warm = None, None
    qbm_hist = []
    best_qbm = {"val_acc": -1.0}
    sym_checked = None
    t0 = time.perf_counter()
    for ep in range(25):
        mlp_qbm.train()
        opt_qbm.zero_grad()
        H = mlp_qbm.encode(X_feat)
        _, ec_f32 = mlp_qbm.edge_affinities_and_costs(H, eu_t, ev_t)
        sdp = make_adult_fair_sdp(ec_f32.detach().double())

        if V_warm is not None:
            gen_b = torch.Generator(device=device).manual_seed(seed + ep)
            buf = sdp.P_null(torch.randn((n, 2), dtype=torch.float64, device=device, generator=gen_b) * 1e-3)
            V_in = torch.cat([V_warm, buf], dim=1)
            r_in = V_in.shape[1]
            alm_out_ep = 18
        else:
            V_in = None
            r_in = 8
            alm_out_ep = 35

        fwd = solve_qbm_forward(
            sdp, r_init=r_in, seed=seed + ep, alm_outer=alm_out_ep, alm_inner=60,
            alm_tol=1e-5, rank_tol=1e-3, do_polish=True, polish_steps=6, polish_tol=1e-8,
            lanczos_steps=25, max_escapes=2, V_warm=V_in, y_warm=y_warm,
        )
        V_warm = (fwd.U * fwd.Sigma.unsqueeze(0)).detach()
        y_warm = fwd.y.detach()

        if sym_checked is None:
            kkt_chk = ActiveFaceKKT(sdp, fwd.U, fwd.Sigma, fwd.y, lanczos_steps=25)
            sym_checked = kkt_chk.check_symmetry(n_trials=6, seed=99)
            print(f"  [Nullspace ActiveFaceKKT 3-block symmetry check] rel_err = {sym_checked:.2e}", flush=True)

        loss_val, G_X_U, U_GX_U = eval_pairwise_loss_and_GX(fwd.U, fwd.Sigma, sup_u, sup_v, sup_t)
        Wp, WM, Wy, bwd_inf = qbm_diffsdp_backward(
            sdp, fwd.U, fwd.Sigma, fwd.y, G_X_U, U_GX_U, tol=1e-9, max_iter=1500
        )
        grad_ec_fp64 = factorized_grad_C_entries(fwd.U, fwd.Sigma, Wp, WM, eu_t, ev_t)
        ec_f32.backward(grad_ec_fp64.float())
        torch.nn.utils.clip_grad_norm_(mlp_qbm.parameters(), 5.0)
        opt_qbm.step()

        fair_v = float((Q_F.T @ fwd.U).norm().item())
        pred_ep = spectral_round_factor(fwd.U, fwd.Sigma, K, seed=seed)
        m_ep = eval_adult_clusters(pred_ep)
        rec_ep = {
            "epoch": ep + 1,
            "loss": loss_val,
            "r_star": fwd.r_star,
            "prim_inf": fwd.prim_inf,
            "fair_viol_QF_U": fair_v,
            "SU_norm": fwd.SU_norm,
            "lam_min_S_perp": fwd.lam_min_S_perp,
            "sigma_min_JM": bwd_inf["sigma_min_JM"],
            "delta_perp_triggered": bwd_inf["delta_perp_triggered"],
            "timings_ms": {**fwd.timings_ms, "backward_ms": bwd_inf["backward_ms"]},
            **m_ep,
        }
        qbm_hist.append(rec_ep)
        if m_ep["val_acc"] > best_qbm["val_acc"]:
            best_qbm = {**rec_ep}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(
                f"  [QBM Fair ep {ep+1:2d}] loss={loss_val:.4f} val_acc={m_ep['val_acc']:.4f} "
                f"test_acc={m_ep['test_acc']:.4f} test_bal={m_ep['test_balance']:.4f} "
                f"r*={fwd.r_star} prim={fwd.prim_inf:.2e} fair={fair_v:.2e} "
                f"fwd={fwd.timings_ms['forward_total_ms']:.0f}ms bwd={bwd_inf['backward_ms']:.0f}ms",
                flush=True,
            )
    qbm_total_sec = time.perf_counter() - t0

    return {
        "n": n,
        "num_classes": K,
        "nullspace_3block_symmetry_err": sym_checked,
        "kleindessner_nullspace_eigh": best_klein,
        "soft_fairness_pareto": soft_fair_pareto,
        "two_stage_fair_sdp": res_2s,
        "qbm_diffsdp": {
            "best": best_qbm,
            "total_train_sec": qbm_total_sec,
            "r_star_trajectory": [h["r_star"] for h in qbm_hist],
            "history": qbm_hist,
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Stage-0b MUST run on A100 CUDA GPU!"
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Running AR107-04 Stage-0b Prototype on {gpu_name} | torch {torch.__version__}", flush=True)

    data_root = os.environ.get("AR107_04_DATA_DIR", "/home/ma-user/qll/ar-exp/AR107-04/data")
    out_path = os.environ.get(
        "AR107_04_STAGE0B_OUT", "/home/ma-user/qll/ar-exp/AR107-04/stage0b_results.json"
    )

    cora = load_planetoid(os.path.join(data_root, "planetoid"), "cora")
    adult = load_uci_adult_knn(os.path.join(data_root, "adult.data"), n_samples=2000, k_nn=15, seed=42)

    s1 = run_suite1_cora(cora, device, seed=42)
    # Save intermediate checkpoint after Suite 1
    atomic_write_json(out_path, {"status": "suite1_done", "suite1_cora": s1})

    s2 = run_suite2_adult(adult, device, seed=42)

    # Evaluate Stage-0b Hard PASS / STOP criteria from scope.json
    qbm_cora_nmi = s1["qbm_diffsdp"]["best"]["test_nmi"] * 100.0
    dmon_nmi = s1["dmon_al"]["test_nmi"] * 100.0
    sk_nmi = s1["gnn_sinkhorn_al"]["test_nmi"] * 100.0
    ts_cora_nmi = s1["two_stage_sdp"]["metrics"]["test_nmi"] * 100.0
    jfb_cora_nmi = s1["jfb1"]["test_nmi"] * 100.0
    cora_viol = s1["qbm_diffsdp"]["best"]["prim_inf"]
    cora_bwd_sp = s1["backward_speed_check_vs_veto1a"]["speedup"]

    qbm_adult_acc = s2["qbm_diffsdp"]["best"]["test_acc"] * 100.0
    klein_acc = s2["kleindessner_nullspace_eigh"]["test_acc"] * 100.0
    best_sf_acc = max(x["test_acc"] * 100.0 for x in s2["soft_fairness_pareto"])
    adult_viol = max(s2["qbm_diffsdp"]["best"]["prim_inf"], s2["qbm_diffsdp"]["best"]["fair_viol_QF_U"])

    gate_checks = {
        "cora_viol_lt_1e5": cora_viol < 1e-5,
        "cora_qbm_viol": cora_viol,
        "cora_qbm_test_nmi_pct": qbm_cora_nmi,
        "cora_gain_vs_dmon_pp": qbm_cora_nmi - dmon_nmi,
        "cora_gain_vs_sinkhorn_pp": qbm_cora_nmi - sk_nmi,
        "cora_gain_vs_two_stage_pp": qbm_cora_nmi - ts_cora_nmi,
        "cora_gain_vs_jfb1_pp": qbm_cora_nmi - jfb_cora_nmi,
        "cora_beats_dmon_and_twostage_3pp": (qbm_cora_nmi - dmon_nmi >= 3.0) and (qbm_cora_nmi - ts_cora_nmi >= 3.0),
        "cora_beats_jfb1_4pp": (qbm_cora_nmi - jfb_cora_nmi >= 4.0),
        "cora_bwd_speedup_vs_veto1a": cora_bwd_sp,
        "cora_beats_veto1a_1p8x": cora_bwd_sp >= 1.8,
        "adult_viol_lt_1e4": adult_viol < 1e-4,
        "adult_qbm_viol": adult_viol,
        "adult_qbm_test_acc_pct": qbm_adult_acc,
        "adult_klein_test_acc_pct": klein_acc,
        "adult_gain_vs_klein_pp": qbm_adult_acc - klein_acc,
        "adult_gain_vs_best_softfair_pp": qbm_adult_acc - best_sf_acc,
        "adult_beats_klein_2p5pp": (qbm_adult_acc - klein_acc >= 2.5),
        "adult_qbm_discrete_balance": s2["qbm_diffsdp"]["best"]["test_balance"],
        "adult_klein_discrete_balance": s2["kleindessner_nullspace_eigh"]["test_balance"],
    }
    gate_checks["stage0b_all_pass"] = (
        gate_checks["cora_viol_lt_1e5"]
        and gate_checks["cora_beats_dmon_and_twostage_3pp"]
        and gate_checks["cora_beats_jfb1_4pp"]
        and gate_checks["cora_beats_veto1a_1p8x"]
        and gate_checks["adult_viol_lt_1e4"]
        and gate_checks["adult_beats_klein_2p5pp"]
    )

    payload = {
        "idea_id": "AR107-04",
        "stage": "stage0b_prototype",
        "probe_seed": 42,
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "encoder_dtype": "torch.float32",
            "outer_sdp_dtype": "torch.float64",
        },
        "total_wall_clock_sec": time.perf_counter() - t_start,
        "gate_checks": gate_checks,
        "suite1_cora": s1,
        "suite2_adult": s2,
    }
    atomic_write_json(out_path, payload)
    print("\n" + "=" * 72)
    print("STAGE-0b GATE SUMMARY:")
    print(json.dumps(gate_checks, indent=2))
    print(f"Saved Stage-0b results to {out_path} in {payload['total_wall_clock_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
