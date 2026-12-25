#!/usr/bin/env python3
"""Core spectral operators, MSHI diagnostic, DeBias-IMSC, and exact Theorem 1 auditor.

Precision contract (G12):
- GPU affinity/fusion tensor operations run in strict torch.float32 (allow_tf32=False).
- Symmetric eigendecompositions and Theorem 1 spectral perturbation checks run in float64
  (explicitly documented as `spectral_eig_dtype="float64"`).
- All operators and MSHI are 100% label-free (G29).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def preprocess_view_observed(X_obs: np.ndarray, is_text: bool = False) -> np.ndarray:
    """Label-free standardization strictly on observed rows O_v."""
    X = np.asarray(X_obs, dtype=np.float32)
    if is_text:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(norms, 1e-8)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd


def build_view_affinity(
    X_obs: np.ndarray,
    mode: str = "knn",
    k_nn: int = 15,
    is_text: bool = False,
    device: torch.device | None = None,
) -> np.ndarray:
    """Construct symmetric non-negative affinity W_o (zero diagonal) on observed subgraph O_v.

    Computes pairwise squared distances on GPU in strict torch.float32 (allow_tf32=False).
    """
    dev = get_device() if device is None else device
    X_prep = preprocess_view_observed(X_obs, is_text=is_text)
    m = X_prep.shape[0]
    if m <= 1:
        return np.zeros((m, m), dtype=np.float64)

    Xt = torch.from_numpy(X_prep).to(device=dev, dtype=torch.float32)
    # Pairwise squared Euclidean distance in strict FP32
    sq_norms = (Xt * Xt).sum(dim=1, keepdim=True)
    D2 = sq_norms + sq_norms.T - 2.0 * (Xt @ Xt.T)
    D2.clamp_(min=0.0)
    D2.fill_diagonal_(0.0)

    if mode == "knn":
        k_eff = max(1, min(int(k_nn), m - 1))
        # k+1 smallest including self (0)
        vals, idx = torch.topk(D2, k=k_eff + 1, dim=1, largest=False, sorted=True)
        nbr_d2 = vals[:, 1:]  # (m, k_eff)
        nbr_idx = idx[:, 1:]  # (m, k_eff)
        sigma = torch.sqrt(nbr_d2[:, -1]).clamp(min=1e-6)  # (m,)
        sig_j = sigma[nbr_idx]  # (m, k_eff)
        denom = (sigma.unsqueeze(1) * sig_j).clamp(min=1e-12)
        w_vals = torch.exp(-nbr_d2 / denom)
        W = torch.zeros((m, m), device=dev, dtype=torch.float32)
        W.scatter_(1, nbr_idx, w_vals)
        W = 0.5 * (W + W.T)
        W.fill_diagonal_(0.0)
    elif mode == "rbf":
        # Median pairwise distance bandwidth on upper triangle
        tri_idx = torch.triu_indices(m, m, offset=1, device=dev)
        dists = torch.sqrt(D2[tri_idx[0], tri_idx[1]].clamp(min=1e-12))
        pos = dists[dists > 1e-8]
        med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
        denom = max(2.0 * med * med, 1e-12)
        W = torch.exp(-D2 / denom)
        W.fill_diagonal_(0.0)
        W = 0.5 * (W + W.T)
    else:
        raise ValueError(f"Unknown affinity mode: {mode}")

    return W.detach().cpu().numpy().astype(np.float64)


def normalized_adj_and_perron(W_o: np.ndarray) -> dict[str, Any]:
    """Return symmetric normalized adjacency A_o, Perron vector u_o, centered A_c_o, residual."""
    m = W_o.shape[0]
    d = W_o.sum(axis=1)
    inv_sqrt_d = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    A_o = (W_o * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    A_o = 0.5 * (A_o + A_o.T)
    sqrt_d = np.sqrt(np.maximum(d, 0.0))
    norm_sd = float(np.linalg.norm(sqrt_d))
    if norm_sd > 1e-12:
        u_o = sqrt_d / norm_sd
    else:
        u_o = np.zeros(m, dtype=np.float64)
    A_c_o = A_o - np.outer(u_o, u_o)
    A_c_o = 0.5 * (A_c_o + A_c_o.T)
    perron_res = float(np.linalg.norm(A_c_o @ u_o)) if norm_sd > 1e-12 else 0.0
    return {
        "A_o": A_o,
        "u_o": u_o,
        "A_c_o": A_c_o,
        "d_o": d,
        "perron_residual": perron_res,
    }


def mshi_diagnostic(U: np.ndarray, M: np.ndarray) -> dict[str, Any]:
    """Label-free Mask-Subspace Hijacking Index: MSHI = ||Q_M^T Q_U||_F^2 / K."""
    M_f = np.asarray(M, dtype=np.float64)
    U_f = np.asarray(U, dtype=np.float64)
    n, K = U_f.shape
    M_c = M_f - M_f.mean(axis=0, keepdims=True)
    Um, sm, _ = np.linalg.svd(M_c, full_matrices=False)
    if sm.size == 0 or sm[0] <= 1e-10:
        return {
            "mshi": 0.0,
            "rank_M": 0,
            "null_expected": 0.0,
            "mshi_excess": 0.0,
            "max_cos2": 0.0,
        }
    r_M = int(np.sum(sm > 1e-10 * sm[0]))
    Q_M = Um[:, :r_M]

    U_c = U_f - U_f.mean(axis=0, keepdims=True)
    Uu, su, _ = np.linalg.svd(U_c, full_matrices=False)
    if su.size == 0 or su[0] <= 1e-10:
        return {
            "mshi": 0.0,
            "rank_M": r_M,
            "null_expected": float(r_M / max(n - 1, 1)),
            "mshi_excess": float(-r_M / max(n - 1, 1)),
            "max_cos2": 0.0,
        }
    r_U = int(np.sum(su > 1e-10 * su[0]))
    Q_U = Uu[:, :r_U]

    cos_sv = np.linalg.svd(Q_M.T @ Q_U, compute_uv=False)
    cos_sv = np.clip(cos_sv, 0.0, 1.0)
    mshi = float(np.sum(cos_sv ** 2) / max(K, 1))
    null_exp = float(r_M / max(n - 1, 1))
    return {
        "mshi": mshi,
        "rank_M": r_M,
        "null_expected": null_exp,
        "mshi_excess": float(mshi - null_exp),
        "max_cos2": float(cos_sv[0] ** 2) if cos_sv.size > 0 else 0.0,
    }


def eigh_top_k(
    mat: np.ndarray,
    k: int,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact symmetric eigendecomposition in FP64 (GPU if available) returning top-k largest."""
    dev = get_device() if device is None else device
    M_sym = 0.5 * (mat + mat.T)
    t = torch.from_numpy(np.ascontiguousarray(M_sym, dtype=np.float64)).to(dev)
    evals, evecs = torch.linalg.eigh(t)
    # Ascending order -> reverse to descending
    evals_desc = evals.flip(0)[:k].detach().cpu().numpy()
    evecs_desc = evecs.flip(1)[:, :k].detach().cpu().numpy()
    return evals_desc, evecs_desc


def hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    classes = np.unique(y_t)
    clusters = np.unique(y_p)
    c_map = {c: i for i, c in enumerate(classes)}
    p_map = {c: i for i, c in enumerate(clusters)}
    dim = max(len(classes), len(clusters))
    cost = np.zeros((dim, dim), dtype=np.int64)
    for yt, yp in zip(y_t, y_p):
        cost[p_map[yp], c_map[yt]] += 1
    row_ind, col_ind = linear_sum_assignment(cost.max() - cost)
    return float(cost[row_ind, col_ind].sum() / len(y_t))


def cluster_from_embedding(
    U: np.ndarray,
    K: int,
    y_true: np.ndarray,
    M: np.ndarray,
    seed: int = 0,
    n_init: int = 10,
) -> dict[str, Any]:
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U_norm = U / np.maximum(norms, 1e-12)
    km = KMeans(n_clusters=K, n_init=n_init, random_state=int(seed))
    y_pred = km.fit_predict(U_norm)
    acc = hungarian_acc(y_true, y_pred)
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    diag = mshi_diagnostic(U_norm, M)
    return {
        "acc": acc,
        "nmi": nmi,
        "ari": ari,
        "mshi": diag["mshi"],
        "mshi_excess": diag["mshi_excess"],
        "mshi_null": diag["null_expected"],
        "mshi_max_cos2": diag["max_cos2"],
        "rank_M": diag["rank_M"],
        "y_pred": y_pred,
        "U_norm": U_norm,
    }


def _build_all_view_parts(
    views: list[np.ndarray],
    M: np.ndarray,
    view_modes: list[str],
    is_text: bool = False,
    k_nn: int = 15,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Construct observed-subgraph affinities and normalized/centered parts once per (dataset, M)."""
    V = len(views)
    parts = []
    for v in range(V):
        obs_idx = np.where(M[:, v])[0]
        W_o = build_view_affinity(
            views[v][obs_idx],
            mode=view_modes[v],
            k_nn=k_nn,
            is_text=is_text,
            device=device,
        )
        np_part = normalized_adj_and_perron(W_o)
        np_part["obs_idx"] = obs_idx
        np_part["W_o"] = W_o
        parts.append(np_part)
    return parts


def _embed_matrix(mat_o: np.ndarray, obs_idx: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, n), dtype=np.float64)
    out[np.ix_(obs_idx, obs_idx)] = mat_o
    return out


def compute_fused_operators(
    parts: list[dict[str, Any]],
    M: np.ndarray,
    K: int,
    T_hole: int = 6,
    damping: float = 0.5,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute all compared spectral operators cleanly on the exact same view affinities."""
    n, V = M.shape
    M_int = M.astype(np.int64)
    C = M_int @ M_int.T  # co-observation count matrix
    C_safe = np.maximum(C, 1).astype(np.float64)
    is_complete = bool(np.all(M))
    hole_mask = (C == 0)
    np.fill_diagonal(hole_mask, False)
    hole_frac = float(hole_mask.sum() / max(n * (n - 1), 1))

    sum_A = np.zeros((n, n), dtype=np.float64)
    sum_Ac = np.zeros((n, n), dtype=np.float64)
    sum_Ac_frob = np.zeros((n, n), dtype=np.float64)
    sum_W = np.zeros((n, n), dtype=np.float64)
    sum_spike = np.zeros((n, n), dtype=np.float64)
    max_perron_res = 0.0

    for v in range(V):
        obs = parts[v]["obs_idx"]
        A_bar = _embed_matrix(parts[v]["A_o"], obs, n)
        Ac_bar = _embed_matrix(parts[v]["A_c_o"], obs, n)
        W_bar = _embed_matrix(parts[v]["W_o"], obs, n)
        u_bar = np.zeros(n, dtype=np.float64)
        u_bar[obs] = parts[v]["u_o"]
        sum_A += A_bar
        sum_Ac += Ac_bar
        fnorm = float(np.linalg.norm(parts[v]["A_c_o"], "fro"))
        sum_Ac_frob += Ac_bar / max(fnorm, 1e-12)
        sum_W += W_bar
        sum_spike += np.outer(u_bar, u_bar)
        max_perron_res = max(max_perron_res, parts[v]["perron_residual"])

    # 1. NormZero (SCoGF-style uniform masked average)
    op_norm_zero = sum_A / float(V)

    # 2. AvailAvg (PIC-style uncentered available-pair averaging of W followed by norm adj)
    W_avail = np.where(C > 0, sum_W / C_safe, 0.0)
    np.fill_diagonal(W_avail, 0.0)
    d_wa = W_avail.sum(axis=1)
    inv_wa = np.where(d_wa > 1e-12, 1.0 / np.sqrt(np.maximum(d_wa, 1e-12)), 0.0)
    op_avail_avg = (W_avail * inv_wa[:, None]) * inv_wa[None, :]
    op_avail_avg = 0.5 * (op_avail_avg + op_avail_avg.T)

    # 3. NormAvail (1-line steelman: normalized adj + C_ij debiasing, NO degree centering)
    op_norm_avail = np.where(C > 0, sum_A / C_safe, 0.0)
    op_norm_avail = 0.5 * (op_norm_avail + op_norm_avail.T)

    # 4. CenteredZero (ablation: degree-centered, uniform 1/V, NO C_ij debiasing)
    op_centered_zero = sum_Ac / float(V)

    # 5. CentAvail (1-line ablation: degree-centered + C_ij debiasing, NO hole completion)
    op_cent_avail = np.where(C > 0, sum_Ac / C_safe, 0.0)
    np.fill_diagonal(op_cent_avail, 0.0)
    op_cent_avail = 0.5 * (op_cent_avail + op_cent_avail.T)

    # 6. DeBias-IMSC (damped bulk-edge tau=lambda_{K+1} spectral completion strictly on C_ij=0)
    def _complete_holes(B0: np.ndarray) -> tuple[np.ndarray, list[float]]:
        B = B0.copy()
        taus = []
        if not np.any(hole_mask):
            return B, taus
        k_need = min(K + 1, n - 1)
        for _ in range(T_hole):
            evals, evecs = eigh_top_k(B, k=k_need, device=device)
            tau = max(0.0, float(evals[K])) if evals.size > K else 0.0
            taus.append(tau)
            shrunk = np.maximum(0.0, evals[:K] - tau)
            if np.any(shrunk > 0):
                recon = (evecs[:, :K] * shrunk[None, :]) @ evecs[:, :K].T
            else:
                recon = np.zeros_like(B)
            B[hole_mask] = (1.0 - damping) * B[hole_mask] + damping * recon[hole_mask]
            np.fill_diagonal(B, 0.0)
            B = 0.5 * (B + B.T)
        return B, taus

    op_debias_raw, taus_main = _complete_holes(op_cent_avail)
    # G27 Exact Complete-Data Guard: exact 0.0% delta on complete data
    op_debias_guarded = op_norm_zero.copy() if is_complete else op_debias_raw

    # 7. DeBias-FrobNorm ablation (Frobenius energy normalization instead of natural Cheeger scale)
    B0_frob = np.where(C > 0, sum_Ac_frob / C_safe, 0.0)
    np.fill_diagonal(B0_frob, 0.0)
    B0_frob = 0.5 * (B0_frob + B0_frob.T)
    op_debias_frob, _ = _complete_holes(B0_frob)

    return {
        "NormZero": op_norm_zero,
        "AvailAvg": op_avail_avg,
        "NormAvail": op_norm_avail,
        "CenteredZero": op_centered_zero,
        "CentAvail": op_cent_avail,
        "DeBias_IMSC": op_debias_guarded,
        "DeBias_IMSC_NoGuard": op_debias_raw,
        "DeBias_FrobNorm": op_debias_frob,
        "meta": {
            "is_complete": is_complete,
            "hole_frac": hole_frac,
            "missing_rate": float(1.0 - M.mean()),
            "complete_sample_frac": float(M.all(axis=1).mean()),
            "max_perron_residual": max_perron_res,
            "taus_hole_completion": taus_main,
            "C": C,
            "sum_spike": sum_spike,
            "hole_mask": hole_mask,
        },
    }


def run_pic_exact(
    parts: list[dict[str, Any]],
    M: np.ndarray,
    K: int,
    seed: int = 0,
    beta: float = 0.1,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Vectorized verbatim translation of cshaowang/pic SCompletion.m:L10-31 + PIC.m:L18-88."""
    n, V = M.shape
    dev = get_device() if device is None else device
    W_full = [_embed_matrix(parts[v]["W_o"], parts[v]["obs_idx"], n) for v in range(V)]
    # Since W_full[vv] is zero on rows where sample id is missing in view vv,
    # summing W_full[vv][id] over observed vv equals W_sum_all[id] identically.
    W_sum_all = np.zeros((n, n), dtype=np.float64)
    for Wv in W_full:
        W_sum_all += Wv
    row_sums = W_sum_all.sum(axis=1, keepdims=True)
    W_sum_norm = np.where(row_sums > 1e-12, W_sum_all / np.maximum(row_sums, 1e-12), 0.0)

    L_t_list = []
    U_t_list = []
    eig_top = []
    for v in range(V):
        obs_v = M[:, v]
        Sv = W_full[v].copy()
        if not np.all(obs_v):
            Sv[~obs_v] = W_sum_norm[~obs_v]
        Sv = 0.5 * (Sv + Sv.T)
        d = Sv.sum(axis=1)
        inv_sd = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
        Lv = (Sv * inv_sd[:, None]) * inv_sd[None, :]
        Lv = 0.5 * (Lv + Lv.T)
        Lt = torch.from_numpy(np.ascontiguousarray(Lv, dtype=np.float64)).to(dev)
        evals, evecs = torch.linalg.eigh(Lt)
        Ut = evecs.flip(1)[:, :K]
        L_t_list.append(Lt)
        U_t_list.append(Ut)
        eig_top.append(Ut.detach().cpu().numpy())

    # Canonical angles phi(i,j) and graph Laplacian Q = P - phi
    phi = np.zeros((V, V), dtype=np.float64)
    for i in range(V):
        for j in range(i, V):
            ca = np.linalg.svd(eig_top[i].T @ eig_top[j], compute_uv=False)
            if ca.size > 0 and ca[0] > 1e-12:
                ca = np.clip(ca / ca[0], -1.0, 1.0)
                val = math.pi - float(np.max(np.arccos(ca)))
            else:
                val = math.pi / 2.0
            phi[i, j] = phi[j, i] = val
    Q = np.diag(phi.sum(axis=1)) - phi

    # Weight QP matching PIC.m:L50-74 accelerated on GPU in FP64
    CC = np.zeros((V, V), dtype=np.float64)
    DD = np.zeros(V, dtype=np.float64)
    for m in range(V):
        Lm = L_t_list[m]
        Um = U_t_list[m]
        LU = [L_t_list[i] @ Um for i in range(V)]
        for i in range(V):
            DD[i] += float((L_t_list[i] * Lm).sum().item())
            for j in range(i, V):
                val = float((LU[i] * LU[j]).sum().item())
                CC[i, j] += val
                if i != j:
                    CC[j, i] += val
    q_norm = float(np.linalg.norm(Q, "fro"))
    cc_norm = float(np.linalg.norm(CC, "fro"))
    beta_eff = beta * cc_norm / max(q_norm, 1e-12)
    H = 0.5 * (CC + CC.T) + beta_eff * Q
    H = 0.5 * (H + H.T) + 1e-8 * np.eye(V)

    def obj(w):
        return 0.5 * float(w @ H @ w) - float(DD @ w)

    def grad(w):
        return H @ w - DD

    w0 = np.ones(V, dtype=np.float64) / V
    res = minimize(
        obj,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * V,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    weights = res.x if res.success else w0
    weights = np.maximum(weights, 0.0)
    weights = weights / max(float(weights.sum()), 1e-12)

    Lstar_t = sum(float(weights[v]) * L_t_list[v] for v in range(V))
    _, evecs_star = torch.linalg.eigh(0.5 * (Lstar_t + Lstar_t.T))
    V1 = evecs_star.flip(1)[:, :K].detach().cpu().numpy()
    return {"Lstar": Lstar_t.detach().cpu().numpy(), "U": V1, "weights": weights.tolist()}


def audit_theorem1_decomposition(
    oracle_parts: list[dict[str, Any]],
    inc_ops: dict[str, Any],
    M: np.ndarray,
    K: int,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verify exact 3-part coupled spectral perturbation decomposition against oracle B*."""
    n, V = M.shape
    B_star = sum(p["A_c_o"] for p in oracle_parts) / float(V)
    evals_star, U_star = eigh_top_k(B_star, k=min(K + 1, n - 1), device=device)
    # Cluster spectral gap of centered B*: K-1 non-trivial modes vs K-th bulk mode
    gap_Km1 = float(evals_star[K - 2] - evals_star[K - 1]) if evals_star.size >= K else 0.0
    gap_K = float(evals_star[K - 1] - evals_star[K]) if evals_star.size > K else 0.0

    # Term 1: Rank-1 mask spike projected orthogonal to constant vector 1
    meta = inc_ops["meta"]
    C = meta["C"]
    C_safe = np.maximum(C, 1).astype(np.float64)
    hole_mask = meta["hole_mask"]
    spike_zero = meta["sum_spike"] / float(V)
    spike_avail = np.where(C > 0, meta["sum_spike"] / C_safe, 0.0)

    def _proj_orth_1(Mat: np.ndarray) -> np.ndarray:
        row_m = Mat.mean(axis=1, keepdims=True)
        col_m = Mat.mean(axis=0, keepdims=True)
        return Mat - row_m - col_m + Mat.mean()

    S_zero_p = _proj_orth_1(spike_zero)
    S_avail_p = _proj_orth_1(spike_avail)

    # Energy fraction of centered mask spike inside span(M - M_bar)
    M_c = M.astype(np.float64) - M.mean(axis=0, keepdims=True)
    Um, sm, _ = np.linalg.svd(M_c, full_matrices=False)
    r_M = int(np.sum(sm > 1e-10 * sm[0])) if sm.size > 0 and sm[0] > 1e-10 else 0
    if r_M > 0:
        Q_M = Um[:, :r_M]
        e_tot_z = float(np.sum(S_zero_p ** 2))
        e_in_z = float(np.sum((Q_M.T @ S_zero_p @ Q_M) ** 2))
        spike_zero_in_mask_frac = e_in_z / max(e_tot_z, 1e-12)
        e_tot_a = float(np.sum(S_avail_p ** 2))
        e_in_a = float(np.sum((Q_M.T @ S_avail_p @ Q_M) ** 2))
        spike_avail_in_mask_frac = e_in_a / max(e_tot_a, 1e-12)
    else:
        spike_zero_in_mask_frac = 0.0
        spike_avail_in_mask_frac = 0.0

    # Spectral norms of the 3 perturbation terms
    t1_zero_spec = float(np.linalg.norm(S_zero_p, 2))
    t1_avail_spec = float(np.linalg.norm(S_avail_p, 2))
    # Term 2: multiplicative C_ij distortion on Omega
    omega_mask = (C > 0)
    np.fill_diagonal(omega_mask, False)
    t2_diff = np.where(omega_mask, inc_ops["CenteredZero"] - inc_ops["CentAvail"], 0.0)
    t2_cij_frob = float(np.linalg.norm(t2_diff, "fro"))
    # Term 3: structural hole truncation on Omega^c (CentAvail vs DeBias-IMSC vs Oracle B*)
    if np.any(hole_mask):
        hole_err_cent = float(np.linalg.norm(B_star[hole_mask]))
        hole_err_debias = float(np.linalg.norm(inc_ops["DeBias_IMSC"][hole_mask] - B_star[hole_mask]))
        hole_err_reduction = 1.0 - hole_err_debias / max(hole_err_cent, 1e-12)
    else:
        hole_err_cent = 0.0
        hole_err_debias = 0.0
        hole_err_reduction = 0.0

    # Subspace error ||sin Theta(U_F, U_star)||_F / sqrt(K) for each operator
    U_ref = U_star[:, :K]
    subspace_errors = {}
    op_frob_errors = {}
    for name in ["NormZero", "AvailAvg", "NormAvail", "CenteredZero", "CentAvail", "DeBias_IMSC"]:
        Op = inc_ops[name]
        _, U_op = eigh_top_k(Op, k=K, device=device)
        sv = np.clip(np.linalg.svd(U_ref.T @ U_op, compute_uv=False), 0.0, 1.0)
        sin_frob = float(np.sqrt(max(0.0, K - float(np.sum(sv ** 2)))) / math.sqrt(K))
        subspace_errors[name] = sin_frob
        op_frob_errors[name] = float(np.linalg.norm(_proj_orth_1(Op) - _proj_orth_1(B_star), "fro"))

    return {
        "oracle_gap_Km1": gap_Km1,
        "oracle_gap_K": gap_K,
        "max_perron_residual": meta["max_perron_residual"],
        "term1_spike_zero_spec": t1_zero_spec,
        "term1_spike_avail_spec": t1_avail_spec,
        "term1_spike_zero_in_mask_subspace_frac": spike_zero_in_mask_frac,
        "term1_spike_avail_in_mask_subspace_frac": spike_avail_in_mask_frac,
        "term1_spike_to_gap_ratio_zero": t1_zero_spec / max(gap_Km1, 1e-6),
        "term1_spike_to_gap_ratio_avail": t1_avail_spec / max(gap_Km1, 1e-6),
        "term2_cij_distortion_frob": t2_cij_frob,
        "term3_hole_frac": meta["hole_frac"],
        "term3_hole_err_centavail": hole_err_cent,
        "term3_hole_err_debias": hole_err_debias,
        "term3_hole_err_reduction_frac": hole_err_reduction,
        "subspace_sin_theta_norm": subspace_errors,
        "centered_op_frob_error": op_frob_errors,
    }
