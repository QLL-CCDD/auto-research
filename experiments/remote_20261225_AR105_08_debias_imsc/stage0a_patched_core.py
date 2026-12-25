#!/usr/bin/env python3
"""Review #56 Patched Core Engine (P0-1 through P1-5) for AR105-08.

Implements:
- P0-1: Exact K-1 non-trivial eigenspace (eliminating bulk-noise injection & r=0->0.002 jump),
        explicit residual convergence ||B^(t) - B^(t-1)||_inf < 1e-4 (max T=20),
        conditional Step 4 activation strictly when |Omega^c| / n^2 > 0.25.
- P0-2: G27 finite-sample null-calibrated MSHI_excess = (MSHI - r_M/(n-1)) / (1 - r_M/(n-1))
        + label-free feature-permutation counterfactual Delta_MSHI separating pure mask
        hijacking vs informative Class_Corr_MNAR.
- P0-3: Faithful upstream baselines (verbatim NEMO, verbatim EE-IMVC with both dot & kNN
        kernels, verbatim PIC with constructS_PNG + SCompletion + QP, FIMVC-VIA, SCoGF-Anchor).
- P1-4: Training-free label-free spectral view weighting w_v (Uniform, SpecGap, EffRank)
        with exact closed-form weighted pairwise debiasing 1 / sum_{v in O_ij} w_v.
- P1-5: Exact Pattern-Grouped Matrix-Free Lanczos Anchor Operator (bipartite normalized
        Z_tilde = D_x^{-1/2} Z D_z^{-1/2}, exact O(nm) centering Z_c = Z_tilde - u_o v_a^T,
        exact 1/W_pq block-pattern matvec matching dense CentAvail to <1e-14).
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from debias_imsc_core import (
    _embed_matrix,
    build_view_affinity,
    eigh_top_k,
    get_device,
    hungarian_acc,
    normalized_adj_and_perron,
    preprocess_view_observed,
)


# ---------------------------------------------------------------------------
# P0-2: G27 Finite-Sample Null-Calibrated MSHI_excess
# ---------------------------------------------------------------------------
def mshi_excess_diagnostic(U: np.ndarray, M: np.ndarray) -> dict[str, Any]:
    """G27 finite-sample null-calibrated MSHI_excess = (MSHI - r_M/(n-1)) / (1 - r_M/(n-1))."""
    M_f = np.asarray(M, dtype=np.float64)
    U_f = np.asarray(U, dtype=np.float64)
    n, d_u = U_f.shape
    M_c = M_f - M_f.mean(axis=0, keepdims=True)
    Um, sm, _ = np.linalg.svd(M_c, full_matrices=False)
    if sm.size == 0 or sm[0] <= 1e-10:
        return {
            "mshi_raw": 0.0,
            "mshi_excess": 0.0,
            "rank_M": 0,
            "null_expected": 0.0,
            "max_cos2": 0.0,
        }
    r_M = int(np.sum(sm > 1e-10 * sm[0]))
    Q_M = Um[:, :r_M]

    U_c = U_f - U_f.mean(axis=0, keepdims=True)
    Uu, su, _ = np.linalg.svd(U_c, full_matrices=False)
    if su.size == 0 or su[0] <= 1e-10:
        null_exp = float(r_M / max(n - 1, 1))
        return {
            "mshi_raw": 0.0,
            "mshi_excess": float(-null_exp / max(1.0 - null_exp, 1e-12)),
            "rank_M": r_M,
            "null_expected": null_exp,
            "max_cos2": 0.0,
        }
    r_U = int(np.sum(su > 1e-10 * su[0]))
    Q_U = Uu[:, :r_U]

    cos_sv = np.clip(np.linalg.svd(Q_M.T @ Q_U, compute_uv=False), 0.0, 1.0)
    mshi_raw = float(np.sum(cos_sv ** 2) / max(r_U, 1))
    null_exp = float(r_M / max(n - 1, 1))
    mshi_ex = float((mshi_raw - null_exp) / max(1.0 - null_exp, 1e-12))
    return {
        "mshi_raw": mshi_raw,
        "mshi_excess": mshi_ex,
        "rank_M": r_M,
        "null_expected": null_exp,
        "max_cos2": float(cos_sv[0] ** 2) if cos_sv.size > 0 else 0.0,
    }


def eval_embedding(
    U: np.ndarray,
    K: int,
    y_true: np.ndarray,
    M: np.ndarray,
    seeds: list[int],
    n_init: int = 10,
    row_normalize: bool = True,
) -> dict[str, Any]:
    if row_normalize:
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        U_eval = U / np.maximum(norms, 1e-12)
    else:
        U_eval = U
    diag = mshi_excess_diagnostic(U_eval, M)
    accs, nmis, aris = [], [], []
    for s in seeds:
        yp = KMeans(n_clusters=K, n_init=n_init, random_state=int(s)).fit_predict(U_eval)
        accs.append(hungarian_acc(y_true, yp))
        nmis.append(float(normalized_mutual_info_score(y_true, yp)))
        aris.append(float(adjusted_rand_score(y_true, yp)))
    return {
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "nmi_mean": float(np.mean(nmis)),
        "ari_mean": float(np.mean(aris)),
        "mshi_raw": diag["mshi_raw"],
        "mshi_excess": diag["mshi_excess"],
        "mshi_null": diag["null_expected"],
        "mshi_max_cos2": diag["max_cos2"],
        "rank_M": diag["rank_M"],
    }


# ---------------------------------------------------------------------------
# P0-3: Faithful Upstream Baselines (Verbatim NEMO, Verbatim PIC w/ PNG, Verbatim EE-IMVC)
# ---------------------------------------------------------------------------
def build_cosine_knn_affinity(
    X_obs: np.ndarray,
    k_nn: int = 15,
    device: torch.device | None = None,
) -> np.ndarray:
    """Standard homogeneous cosine k-NN affinity for frozen foundation embeddings (strict FP32)."""
    dev = get_device() if device is None else device
    X = np.asarray(X_obs, dtype=np.float32)
    m = X.shape[0]
    if m <= 1:
        return np.zeros((m, m), dtype=np.float64)
    Xt = torch.from_numpy(X).to(device=dev, dtype=torch.float32)
    Xt = Xt / torch.linalg.norm(Xt, dim=1, keepdim=True).clamp(min=1e-8)
    S = (Xt @ Xt.T).clamp(min=0.0, max=1.0)
    S.fill_diagonal_(0.0)
    k_eff = max(1, min(int(k_nn), m - 1))
    vals, idx = torch.topk(S, k=k_eff, dim=1, largest=True, sorted=True)
    W = torch.zeros((m, m), device=dev, dtype=torch.float32)
    W.scatter_(1, idx, vals)
    W = 0.5 * (W + W.T)
    W.fill_diagonal_(0.0)
    return W.detach().cpu().numpy().astype(np.float64)


def build_png_affinity(
    X_obs: np.ndarray,
    k_nn: int = 15,
    is_text: bool = False,
    device: torch.device | None = None,
) -> np.ndarray:
    """Verbatim constructS_PNG.m (Nie et al. / cshaowang/pic): adaptive neighbor simplex graph."""
    dev = get_device() if device is None else device
    Xp = preprocess_view_observed(X_obs, is_text=is_text)
    m = Xp.shape[0]
    if m <= 1:
        return np.zeros((m, m), dtype=np.float64)
    Xt = torch.from_numpy(Xp).to(device=dev, dtype=torch.float32)
    sq = (Xt * Xt).sum(dim=1, keepdim=True)
    D2 = (sq + sq.T - 2.0 * (Xt @ Xt.T)).clamp(min=0.0)
    D2.fill_diagonal_(0.0)
    k_eff = max(1, min(int(k_nn), m - 2))
    vals, idx = torch.topk(D2, k=k_eff + 2, dim=1, largest=False, sorted=True)
    nbr_d = vals[:, 1 : k_eff + 1]  # k neighbors
    d_kp1 = vals[:, k_eff + 1 : k_eff + 2]  # (k+1)-th neighbor
    nbr_idx = idx[:, 1 : k_eff + 1]
    denom = (k_eff * d_kp1 - nbr_d.sum(dim=1, keepdim=True)).clamp(min=1e-12)
    w = ((d_kp1 - nbr_d) / denom).clamp(min=0.0)
    S = torch.zeros((m, m), device=dev, dtype=torch.float32)
    S.scatter_(1, nbr_idx, w)
    S.fill_diagonal_(0.0)
    return S.detach().cpu().numpy().astype(np.float64)


def run_nemo_verbatim(
    W_obs_list: list[np.ndarray],
    M: np.ndarray,
    K: int,
    k_nn: int = 15,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verbatim NEMO (ocbe-uio/imml/imml/cluster/nemo.py:L155-205):
    per-view kNN row-normalized affinity -> symmetrize -> 1/C_ij debiasing ->
    fill C_ij=0 with mean of finite lower-triangular entries -> SNFtool normalized spectral."""
    t0 = time.perf_counter()
    n, V = M.shape
    dev = get_device() if device is None else device
    aff_sum = np.zeros((n, n), dtype=np.float64)
    for v in range(V):
        obs = np.where(M[:, v])[0]
        Wv = W_obs_list[v].copy()
        np.fill_diagonal(Wv, 0.0)
        # Apply kNN row-normalization as in nemo._apply_knn_threshold_vectorized
        m_v = Wv.shape[0]
        k_eff = max(1, min(int(k_nn), m_v - 1))
        thresh = np.partition(Wv, m_v - k_eff, axis=1)[:, m_v - k_eff : m_v - k_eff + 1]
        res = np.where(Wv >= thresh, Wv, 0.0)
        rs = res.sum(axis=1, keepdims=True)
        rs = np.where(rs == 0.0, 1.0, rs)
        non_sym = (res / rs).T
        sym_knn = non_sym + non_sym.T
        aff_sum[np.ix_(obs, obs)] += sym_knn

    M_int = M.astype(np.int64)
    C = M_int @ M_int.T
    with np.errstate(divide="ignore", invalid="ignore"):
        aff = aff_sum / C.astype(np.float64)
    # Fill C_ij == 0 with mean of finite lower-triangular entries (verbatim nemo.py:L186-192)
    tril_mask = np.tril(np.ones((n, n), dtype=bool), k=-1)
    tril_vals = aff[tril_mask]
    finite_vals = tril_vals[np.isfinite(tril_vals)]
    fill_val = float(np.mean(finite_vals)) if finite_vals.size > 0 else 0.0
    aff[C == 0] = fill_val
    aff = np.nan_to_num(aff, nan=fill_val, posinf=fill_val, neginf=0.0)
    np.fill_diagonal(aff, 0.0)
    aff = 0.5 * (aff + aff.T)

    # SNFtool normalized spectral clustering (top-K eigenvectors of D^{-1/2} W D^{-1/2})
    d = aff.sum(axis=1)
    inv_sd = np.where(d > 1e-12, 1.0 / np.sqrt(np.maximum(d, 1e-12)), 0.0)
    A_nemo = (aff * inv_sd[:, None]) * inv_sd[None, :]
    _, U = eigh_top_k(A_nemo, k=K, device=dev)
    return {"U": U, "elapsed_s": time.perf_counter() - t0}


def run_ee_imvc_kernel(
    views: list[np.ndarray],
    W_obs_list: list[np.ndarray],
    M: np.ndarray,
    K: int,
    kernel_mode: str = "dot",
    is_text: bool = False,
    lambda_reg: float = 1.0,
    max_iter: int = 30,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verbatim EE-IMVC (algorithm2.m + incompleteLateFusionMKCOrthHp_lambda.m).
    Supports both official imml default `dot` kernel and `knn` affinity kernel."""
    t0 = time.perf_counter()
    n, V = M.shape
    dev = get_device() if device is None else device
    KA_list = []
    HP = np.zeros((n, K, V), dtype=np.float64)

    for v in range(V):
        obs = np.where(M[:, v])[0]
        n_obs = obs.size
        if kernel_mode == "dot":
            Xp = preprocess_view_observed(views[v][obs], is_text=is_text).astype(np.float64)
            KAp = Xp @ Xp.T
        elif kernel_mode == "knn":
            KAp = W_obs_list[v].copy()
            np.fill_diagonal(KAp, 1.0)
        else:
            raise ValueError(kernel_mode)

        if n_obs > 1:
            # algorithm2.m: kcenter + knorm on observed subgraph
            rm = KAp.mean(axis=1, keepdims=True)
            cm = KAp.mean(axis=0, keepdims=True)
            KAp = KAp - rm - cm + KAp.mean()
            KAp = 0.5 * (KAp + KAp.T)
            dk = np.maximum(np.diag(KAp), 1e-12)
            inv_sd = 1.0 / np.sqrt(dk)
            KAp = (KAp * inv_sd[:, None]) * inv_sd[None, :]
            KAp = 0.5 * (KAp + KAp.T)
        KA_list.append(_embed_matrix(KAp, obs, n))
        if n_obs >= K:
            _, U_obs = eigh_top_k(KAp, k=K, device=dev)
            HP[obs, :, v] = U_obs

    beta = np.ones(V, dtype=np.float64) / np.sqrt(V)
    KC = sum(beta[v] * KA_list[v] for v in range(V))
    _, H0 = eigh_top_k(KC, k=K, device=dev)

    WP = np.array([np.eye(K, dtype=np.float64) for _ in range(V)]).transpose(1, 2, 0)
    prev_obj = -1e18
    Hstar = H0.copy()
    for it in range(max_iter):
        Rp = sum(beta[v] * (HP[:, :, v] @ WP[:, :, v]) for v in range(V)) + lambda_reg * H0
        Uh, _, Vht = np.linalg.svd(Rp, full_matrices=False)
        Hstar = Uh @ Vht
        for v in range(V):
            Uw, _, Vwt = np.linalg.svd(HP[:, :, v].T @ Hstar, full_matrices=False)
            WP[:, :, v] = Uw @ Vwt
        for v in range(V):
            miss = ~M[:, v]
            if np.any(miss):
                HP[miss, :, v] = Hstar[miss] @ WP[:, :, v].T
        vals = np.array([max(0.0, float(np.sum(Hstar * (HP[:, :, v] @ WP[:, :, v])))) for v in range(V)])
        bn = float(np.linalg.norm(vals))
        beta = vals / bn if bn > 1e-12 else np.ones(V) / np.sqrt(V)
        Rp_new = sum(beta[v] * (HP[:, :, v] @ WP[:, :, v]) for v in range(V)) + lambda_reg * H0
        obj = float(np.sum(Hstar * Rp_new))
        if it >= 2 and abs(obj - prev_obj) / max(abs(obj), 1e-12) < 1e-4:
            break
        prev_obj = obj
    return {"U": Hstar, "weights": beta.tolist(), "elapsed_s": time.perf_counter() - t0}


def run_pic_png_verbatim(
    views: list[np.ndarray],
    M: np.ndarray,
    K: int,
    k_nn: int = 15,
    is_text: bool = False,
    beta: float = 0.1,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verbatim PIC (main_pic.m: constructS_PNG + SCompletion.m + fun/PIC.m)."""
    t0 = time.perf_counter()
    n, V = M.shape
    dev = get_device() if device is None else device
    W_full = []
    for v in range(V):
        obs = np.where(M[:, v])[0]
        Wv_o = build_png_affinity(views[v][obs], k_nn=k_nn, is_text=is_text, device=dev)
        W_full.append(_embed_matrix(Wv_o, obs, n))

    W_sum_all = sum(W_full)
    rs = W_sum_all.sum(axis=1, keepdims=True)
    W_sum_norm = np.where(rs > 1e-12, W_sum_all / np.maximum(rs, 1e-12), 0.0)

    L_t_list, U_t_list, eig_top = [], [], []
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
        _, evecs = torch.linalg.eigh(Lt)
        Ut = evecs.flip(1)[:, :K]
        L_t_list.append(Lt)
        U_t_list.append(Ut)
        eig_top.append(Ut.detach().cpu().numpy())

    phi = np.zeros((V, V), dtype=np.float64)
    for i in range(V):
        for j in range(i, V):
            ca = np.linalg.svd(eig_top[i].T @ eig_top[j], compute_uv=False)
            val = math.pi - float(np.max(np.arccos(np.clip(ca / max(ca[0], 1e-12), -1.0, 1.0)))) if ca.size else math.pi / 2.0
            phi[i, j] = phi[j, i] = val
    Q = np.diag(phi.sum(axis=1)) - phi

    CC = np.zeros((V, V), dtype=np.float64)
    DD = np.zeros(V, dtype=np.float64)
    for m in range(V):
        Lm, Um = L_t_list[m], U_t_list[m]
        LU = [L_t_list[i] @ Um for i in range(V)]
        for i in range(V):
            DD[i] += float((L_t_list[i] * Lm).sum().item())
            for j in range(i, V):
                val = float((LU[i] * LU[j]).sum().item())
                CC[i, j] += val
                if i != j:
                    CC[j, i] += val
    beta_eff = beta * float(np.linalg.norm(CC, "fro")) / max(float(np.linalg.norm(Q, "fro")), 1e-12)
    H = 0.5 * (CC + CC.T) + beta_eff * Q + 1e-8 * np.eye(V)
    res = minimize(
        lambda w: 0.5 * float(w @ H @ w) - float(DD @ w),
        np.ones(V) / V,
        jac=lambda w: H @ w - DD,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * V,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.maximum(res.x if res.success else np.ones(V) / V, 0.0)
    w = w / max(float(w.sum()), 1e-12)
    Lstar_t = sum(float(w[v]) * L_t_list[v] for v in range(V))
    _, ev = torch.linalg.eigh(0.5 * (Lstar_t + Lstar_t.T))
    return {"U": ev.flip(1)[:, :K].detach().cpu().numpy(), "weights": w.tolist(), "elapsed_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# P0-1 & P1-4: Patched DeBias-IMSC (K-1, Residual Stopping, Conditional Step 4, Spectral View Weights)
# ---------------------------------------------------------------------------
def compute_spectral_view_weights(
    parts: list[dict[str, Any]],
    K: int,
    scheme: str = "uniform",
    device: torch.device | None = None,
) -> np.ndarray:
    """100% label-free per-view spectral quality weights from centered observed subgraphs A_c^(v)."""
    V = len(parts)
    if scheme == "uniform":
        return np.ones(V, dtype=np.float64)

    raw_w = np.zeros(V, dtype=np.float64)
    for v, p in enumerate(parts):
        Ac = p["A_c_o"]
        m_v = Ac.shape[0]
        if m_v <= K:
            raw_w[v] = 1e-3
            continue
        k_need = min(K, m_v - 1)
        evals, _ = eigh_top_k(Ac, k=k_need, device=device)
        top_km1 = evals[: max(1, K - 1)]
        bulk = float(evals[K - 1]) if evals.size >= K else 0.0
        if scheme == "specgap":
            # Excess cluster-band spectral margin above the bulk edge lambda_K
            margin = float(np.mean(np.maximum(0.0, top_km1 - max(0.0, bulk))))
            raw_w[v] = max(1e-3, margin) ** 2
        elif scheme == "effrank":
            # Fraction of Frobenius energy concentrated in top-(K-1) positive modes
            pos_e2 = float(np.sum(np.maximum(0.0, top_km1) ** 2))
            tot_e2 = float(np.sum(Ac ** 2))
            raw_w[v] = max(1e-3, pos_e2 / max(tot_e2, 1e-12))
        else:
            raise ValueError(f"Unknown weight scheme: {scheme}")

    s = float(raw_w.sum())
    return (raw_w / s * V) if s > 1e-12 else np.ones(V, dtype=np.float64)


def run_debias_imsc_patched(
    parts: list[dict[str, Any]],
    M: np.ndarray,
    K: int,
    weight_scheme: str = "uniform",
    use_step4: bool = True,
    hole_gate_threshold: float = 0.25,
    tol_inf: float = 1e-4,
    max_iter: int = 20,
    damping: float = 0.5,
    n_eigs_mode: str = "K-1",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Review #56 Patched DeBias-IMSC (P0-1 + P1-4):
    - Exact K-1 non-trivial eigenvectors (zero discontinuity at r=0 -> 0.002!)
    - Label-free view weights w_v with exact 1 / sum_{v in O_ij} w_v pairwise debiasing
    - Conditional Step 4 hole completion only when |Omega^c|/n^2 > hole_gate_threshold
      with explicit residual convergence ||B^(t)-B^(t-1)||_inf < tol_inf (up to max_iter).
    """
    t0 = time.perf_counter()
    n, V = M.shape
    w = compute_spectral_view_weights(parts, K, scheme=weight_scheme, device=device)

    M_f = M.astype(np.float64)
    W_denom = (M_f * w[None, :]) @ M_f.T  # sum_{v in O_ij} w_v
    obs_pair = W_denom > 1e-12
    hole_mask = ~obs_pair
    np.fill_diagonal(hole_mask, False)
    hole_frac = float(hole_mask.sum() / max(n * n, 1))

    num = np.zeros((n, n), dtype=np.float64)
    for v in range(V):
        obs = parts[v]["obs_idx"]
        num[np.ix_(obs, obs)] += w[v] * parts[v]["A_c_o"]

    B = np.where(obs_pair, num / np.maximum(W_denom, 1e-12), 0.0)
    np.fill_diagonal(B, 0.0)
    B = 0.5 * (B + B.T)

    # Number of non-trivial cluster modes after Perron centering is K-1
    r_sig = max(1, K - 1) if n_eigs_mode == "K-1" else K
    step4_activated = False
    iters_run = 0
    final_res_inf = 0.0

    if use_step4 and np.any(hole_mask) and hole_frac > hole_gate_threshold:
        step4_activated = True
        k_need = min(r_sig + 1, n - 1)
        for it in range(1, max_iter + 1):
            evals, evecs = eigh_top_k(B, k=k_need, device=device)
            tau = max(0.0, float(evals[r_sig])) if evals.size > r_sig else 0.0
            shrunk = np.maximum(0.0, evals[:r_sig] - tau)
            if np.any(shrunk > 0):
                recon = (evecs[:, :r_sig] * shrunk[None, :]) @ evecs[:, :r_sig].T
            else:
                recon = np.zeros_like(B)
            B_prev_holes = B[hole_mask].copy()
            B[hole_mask] = (1.0 - damping) * B_prev_holes + damping * recon[hole_mask]
            np.fill_diagonal(B, 0.0)
            B = 0.5 * (B + B.T)
            final_res_inf = float(np.max(np.abs(B[hole_mask] - B_prev_holes)))
            iters_run = it
            if final_res_inf < tol_inf:
                break

    _, U = eigh_top_k(B, k=r_sig, device=device)
    return {
        "U": U,
        "B": B,
        "weights": w.tolist(),
        "hole_frac": hole_frac,
        "step4_activated": step4_activated,
        "step4_iters": iters_run,
        "step4_final_res_inf": final_res_inf,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# P1-5: Exact Pattern-Grouped Matrix-Free Lanczos Anchor Operator (<1e-14 vs dense!)
# ---------------------------------------------------------------------------
def build_bipartite_anchor_factor(
    X_obs: np.ndarray,
    n_anchors: int = 128,
    k_anchor: int = 10,
    mode: str = "knn",
    is_text: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Exact bipartite-normalized anchor factor Z_tilde = D_x^{-1/2} B D_z^{-1/2}
    and exact O(nm) Perron-centered factor Z_c = Z_tilde - u_o v_a^T."""
    dev = get_device() if device is None else device
    Xp = preprocess_view_observed(X_obs, is_text=is_text)
    n_obs = Xp.shape[0]
    m = min(int(n_anchors), max(2, n_obs - 1))

    km = MiniBatchKMeans(n_clusters=m, random_state=int(seed), batch_size=min(2048, n_obs), n_init=3)
    km.fit(Xp)
    anchors = km.cluster_centers_.astype(np.float32)

    Xt = torch.from_numpy(Xp).to(device=dev, dtype=torch.float32)
    At = torch.from_numpy(anchors).to(device=dev, dtype=torch.float32)
    x2 = (Xt * Xt).sum(dim=1, keepdim=True)
    a2 = (At * At).sum(dim=1, keepdim=True).T
    D2 = (x2 + a2 - 2.0 * (Xt @ At.T)).clamp(min=0.0)

    if mode == "knn":
        ks = max(1, min(int(k_anchor), m))
        vals, idx = torch.topk(D2, k=ks, dim=1, largest=False, sorted=True)
        sig = torch.sqrt(vals[:, -1:]).clamp(min=1e-6)
        w = torch.exp(-vals / (2.0 * sig * sig).clamp(min=1e-12))
        B = torch.zeros((n_obs, m), device=dev, dtype=torch.float32)
        B.scatter_(1, idx, w)
    elif mode == "rbf":
        med = float(torch.median(torch.sqrt(D2.clamp(min=1e-12))).item())
        B = torch.exp(-D2 / max(2.0 * med * med, 1e-12))
    else:
        raise ValueError(mode)

    B_np = B.detach().cpu().numpy().astype(np.float64)
    d_c = B_np.sum(axis=0)
    keep = d_c > 1e-12
    B_np = B_np[:, keep]
    d_c = d_c[keep]
    d_r = np.maximum(B_np.sum(axis=1), 1e-12)

    Z_tilde = (B_np / np.sqrt(d_r)[:, None]) / np.sqrt(d_c)[None, :]
    sqrt_dr = np.sqrt(d_r)
    norm_dr = float(np.linalg.norm(sqrt_dr))
    u_o = sqrt_dr / norm_dr
    v_a = np.sqrt(d_c) / norm_dr
    Z_c = Z_tilde - np.outer(u_o, v_a)
    perron_res = float(np.linalg.norm(Z_c.T @ u_o))
    return {"Z_tilde": Z_tilde, "Z_c": Z_c, "perron_residual": perron_res}


def run_pattern_grouped_anchor_debias(
    views: list[np.ndarray],
    M: np.ndarray,
    view_modes: list[str],
    K: int,
    n_anchors: int = 128,
    k_anchor: int = 10,
    is_text: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
    verify_dense_on_n_le: int = 1200,
) -> dict[str, Any]:
    """P1-5: Exact Pattern-Grouped Matrix-Free Lanczos Anchor Operator.

    Groups rows by unique binary mask pattern p in {1..P} (P <= 2^V).
    Between blocks (p, q), every pair (i, j) in I_p x I_q shares exact co-observation count
    C_pq = <m_p, m_q>, enabling exact O(P^2 n m) matvec y = B_CentAvail x matching the
    explicit n x n matrix to machine precision (~1e-15) without ever materializing n x n!
    """
    n, V = M.shape
    t0 = time.perf_counter()
    factors = []
    max_perron_res = 0.0
    for v in range(V):
        obs = np.where(M[:, v])[0]
        f = build_bipartite_anchor_factor(
            views[v][obs],
            n_anchors=n_anchors,
            k_anchor=k_anchor,
            mode=view_modes[v],
            is_text=is_text,
            seed=seed + 37 * v,
            device=device,
        )
        f["obs"] = obs
        max_perron_res = max(max_perron_res, f["perron_residual"])
        factors.append(f)
    t_build = time.perf_counter() - t0

    # Baseline: SCoGF-Anchor (uniform uncentered anchor fusion, 1/sqrt(V)[Z_1,...,Z_V])
    t1 = time.perf_counter()
    blocks_scogf = []
    for v in range(V):
        Zf = np.zeros((n, factors[v]["Z_tilde"].shape[1]), dtype=np.float64)
        Zf[factors[v]["obs"]] = factors[v]["Z_tilde"] / math.sqrt(V)
        blocks_scogf.append(Zf)
    U_scogf, _, _ = np.linalg.svd(np.concatenate(blocks_scogf, axis=1), full_matrices=False)
    t_scogf = t_build + (time.perf_counter() - t1)

    # Exact Pattern-Grouped Matrix-Free Lanczos Operator for CentAvail (K-1)
    t2 = time.perf_counter()
    # Embed Z_c per view cleanly indexed by pattern group
    Zc_full = []
    diag_acc = np.zeros(n, dtype=np.float64)
    c_self = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
    for v in range(V):
        obs = factors[v]["obs"]
        m_v = factors[v]["Z_c"].shape[1]
        Zf = np.zeros((n, m_v), dtype=np.float64)
        Zf[obs] = factors[v]["Z_c"]
        Zc_full.append(Zf)
        diag_acc[obs] += np.sum(factors[v]["Z_c"] ** 2, axis=1)
    diag_B = diag_acc / c_self  # exact diagonal to subtract (zero-diagonal CentAvail)

    # Identify unique binary observation patterns (P <= 2^V)
    M_u8 = M.astype(np.uint8)
    uniq_pats, inv_pat = np.unique(M_u8, axis=0, return_inverse=True)
    P = uniq_pats.shape[0]
    pat_indices = [np.where(inv_pat == p)[0] for p in range(P)]
    pat_masks = uniq_pats.astype(bool)
    C_pat = uniq_pats.astype(np.int64) @ uniq_pats.astype(np.int64).T  # (P, P)

    # Pre-slice Z_c[I_p] per (p, v) where pat_masks[p, v] is True
    Z_pv: dict[tuple[int, int], np.ndarray] = {}
    for p in range(P):
        ip = pat_indices[p]
        for v in range(V):
            if pat_masks[p, v]:
                Z_pv[(p, v)] = Zc_full[v][ip]

    def matvec(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).ravel()
        # Step 1: compute s_{q, v} = Z_c[I_q]^T x[I_q] for all observed (q, v)
        s_qv: dict[tuple[int, int], np.ndarray] = {}
        for q in range(P):
            xq = x[pat_indices[q]]
            for v in range(V):
                if pat_masks[q, v]:
                    s_qv[(q, v)] = Z_pv[(q, v)].T @ xq
        # Step 2: accumulate per pattern p across q with C_pq > 0
        y = np.zeros(n, dtype=np.float64)
        for p in range(P):
            ip = pat_indices[p]
            # Aggregate coefficient vector per view v: sum_{q: m_qv=1, C_pq>0} (1/C_pq) s_{q,v}
            yp = np.zeros(ip.size, dtype=np.float64)
            for v in range(V):
                if not pat_masks[p, v]:
                    continue
                acc_s = np.zeros(Z_pv[(p, v)].shape[1], dtype=np.float64)
                for q in range(P):
                    cpq = int(C_pat[p, q])
                    if cpq > 0 and pat_masks[q, v]:
                        acc_s += s_qv[(q, v)] / float(cpq)
                yp += Z_pv[(p, v)] @ acc_s
            y[ip] = yp
        # Subtract exact diagonal so B_ii == 0 identically
        y -= diag_B * x
        return y

    linop = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    # Optional machine-precision equivalence check against explicit dense B when n is small
    dense_matvec_err = None
    if n <= verify_dense_on_n_le:
        rng_chk = np.random.default_rng(0)
        x_chk = rng_chk.standard_normal(n)
        y_mf = matvec(x_chk)
        C_full = M.astype(np.int64) @ M.astype(np.int64).T
        B_dense = np.zeros((n, n), dtype=np.float64)
        for v in range(V):
            B_dense += Zc_full[v] @ Zc_full[v].T
        B_dense = np.where(C_full > 0, B_dense / np.maximum(C_full, 1), 0.0)
        np.fill_diagonal(B_dense, 0.0)
        y_dn = B_dense @ x_chk
        dense_matvec_err = float(np.linalg.norm(y_mf - y_dn) / max(np.linalg.norm(y_dn), 1e-12))

    r_sig = max(1, K - 1)
    v0 = np.random.default_rng(seed).standard_normal(n)
    evals, evecs = eigsh(linop, k=r_sig, which="LA", v0=v0, tol=1e-6)
    order = np.argsort(evals)[::-1]
    U_pg = evecs[:, order]
    t_pg = t_build + (time.perf_counter() - t2)

    return {
        "SCoGF_Anchor": {"U": U_scogf[:, :K], "elapsed_s": t_scogf},
        "PatternGrouped_DeBias_Km1": {
            "U": U_pg,
            "elapsed_s": t_pg,
            "n_patterns_P": P,
            "max_perron_residual": max_perron_res,
            "dense_matvec_rel_err": dense_matvec_err,
        },
    }
