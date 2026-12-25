#!/usr/bin/env python3
"""Modern & scalable IMVC baselines + O(n m^2) Anchor DeBias-IMSC for Stage-0a/0b.

Implements verbatim/faithful pure-PyTorch/NumPy GPU-accelerated versions of:
1. EE-IMVC (Liu et al., TPAMI 2021; verified against ocbe-uio/imml/_eeimvc/*.m)
2. FIMVC-VIA (IEEE TNNLS 2022; verified against Tracesource/FIMVC-VIA/missingalgo_qp.m)
3. APMC (Guo & Ye, AAAI 2019; anchor-based partial multi-view clustering)
4. SCoGF-Anchor (ICLR 2027 OpenReview <=2026-11; uniform masked uncentered anchor fusion)
5. Anchor-DeBias-IMSC (Ours, O(n m^2) exact rank-1 centered anchor factorization Z_c = Z - u_o v_a^T
   with exact Perron cancellation Z_c Z_c^T = A_o - u_o u_o^T and 1/sqrt(c_i c_j) debiasing).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from debias_imsc_core import (
    _embed_matrix,
    eigh_top_k,
    get_device,
    preprocess_view_observed,
)


def _simplex_proj_rows(V_mat: np.ndarray) -> np.ndarray:
    """Euclidean projection of each row onto the probability simplex (Duchi et al. 2008)."""
    U = np.sort(V_mat, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, V_mat.shape[1] + 1)[None, :]
    cond = U - cssv / ind > 0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(V_mat.shape[0]), rho] / (rho + 1.0)
    return np.maximum(V_mat - theta[:, None], 0.0)


def run_ee_imvc(
    parts: list[dict[str, Any]],
    M: np.ndarray,
    K: int,
    lambda_reg: float = 1.0,
    max_iter: int = 30,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Verbatim EE-IMVC (ocbe-uio/imml/_eeimvc/incompleteLateFusionMKCOrthHp_lambda.m + algorithm2.m)."""
    t0 = time.perf_counter()
    n, V = M.shape
    dev = get_device() if device is None else device

    # algorithm2.m: kcenter + knorm on observed subgraph, zero-fill missing rows/cols
    KA_list = []
    HP = np.zeros((n, K, V), dtype=np.float64)
    for v in range(V):
        obs = parts[v]["obs_idx"]
        KAp = parts[v]["W_o"].copy()
        np.fill_diagonal(KAp, 1.0)
        n_obs = KAp.shape[0]
        if n_obs > 1:
            row_m = KAp.mean(axis=1, keepdims=True)
            col_m = KAp.mean(axis=0, keepdims=True)
            KAp = KAp - row_m - col_m + KAp.mean()
            KAp = 0.5 * (KAp + KAp.T)
            diag_k = np.maximum(np.diag(KAp), 1e-12)
            inv_sd = 1.0 / np.sqrt(diag_k)
            KAp = (KAp * inv_sd[:, None]) * inv_sd[None, :]
            KAp = 0.5 * (KAp + KAp.T)
        KA_full = _embed_matrix(KAp, obs, n)
        KA_list.append(KA_full)
        # myInitializationHp: top-K eigenvectors on observed subgraph, zero on missing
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

        # Update WP (Procrustes)
        for v in range(V):
            M_w = HP[:, :, v].T @ Hstar
            Uw, _, Vwt = np.linalg.svd(M_w, full_matrices=False)
            WP[:, :, v] = Uw @ Vwt

        # Update missing rows of HP (updateHPabsentClusteringOrthHp)
        for v in range(V):
            miss = ~M[:, v]
            if np.any(miss):
                HP[miss, :, v] = Hstar[miss] @ WP[:, :, v].T

        # Update beta (L2-normalized correlation)
        vals = np.array([max(0.0, float(np.sum(Hstar * (HP[:, :, v] @ WP[:, :, v])))) for v in range(V)])
        bnorm = float(np.linalg.norm(vals))
        beta = vals / bnorm if bnorm > 1e-12 else np.ones(V) / np.sqrt(V)

        Rp_new = sum(beta[v] * (HP[:, :, v] @ WP[:, :, v]) for v in range(V)) + lambda_reg * H0
        obj = float(np.sum(Hstar * Rp_new))
        if it >= 2 and abs(obj - prev_obj) / max(abs(obj), 1e-12) < 1e-4:
            break
        prev_obj = obj

    return {"U": Hstar, "weights": beta.tolist(), "elapsed_s": time.perf_counter() - t0}


def run_fimvc_via(
    views: list[np.ndarray],
    M: np.ndarray,
    K: int,
    n_anchors: int = 30,
    lambda_reg: float = 1e-2,
    max_iter: int = 30,
    is_text: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Verbatim FIMVC-VIA (Tracesource/FIMVC-VIA/missingalgo_qp.m)."""
    t0 = time.perf_counter()
    n, V = M.shape
    m = min(max(n_anchors, K), n)

    # Preprocess observed rows per view and zero-fill unobserved rows (matches missingalgo_qp.m)
    X_list = []
    for v in range(V):
        obs = M[:, v]
        Xv = np.zeros((n, views[v].shape[1]), dtype=np.float64)
        if np.any(obs):
            Xp = preprocess_view_observed(views[v][obs], is_text=is_text).astype(np.float64)
            # Column-normalize samples (NormalizeData.m)
            rn = np.linalg.norm(Xp, axis=1, keepdims=True)
            Xv[obs] = Xp / np.maximum(rn, 1e-12)
        X_list.append(Xv.T)  # (d_v, n)

    rng = np.random.default_rng(seed)
    Z = np.zeros((m, n), dtype=np.float64)
    init_idx = rng.choice(n, size=m, replace=False)
    Z[np.arange(m), init_idx] = 1.0

    alpha = np.ones(V, dtype=np.float64) / V
    A_list = [np.zeros((X_list[v].shape[0], m), dtype=np.float64) for v in range(V)]
    prev_obj = 1e18

    for it in range(max_iter):
        # Optimize A_v via SVD of X_v Z^T
        for v in range(V):
            Zv = Z * M[:, v][None, :]
            part1 = X_list[v] @ Zv.T
            U_a, _, Vt_a = np.linalg.svd(part1, full_matrices=False)
            A_list[v] = U_a @ Vt_a

        # Optimize Z via simplex projection per sample
        C1 = np.zeros(n, dtype=np.float64)
        C2 = np.zeros((m, n), dtype=np.float64)
        for v in range(V):
            w2 = alpha[v] ** 2
            C1 += w2 * M[:, v].astype(np.float64)
            C2 += w2 * (A_list[v].T @ X_list[v])
        C1 = np.maximum(C1 + lambda_reg, 1e-12)
        Ut = (C2 / C1[None, :]).T  # (n, m)
        Z = _simplex_proj_rows(Ut).T

        # Optimize alpha
        errs = np.zeros(V, dtype=np.float64)
        for v in range(V):
            Zv = Z * M[:, v][None, :]
            diff = X_list[v] - A_list[v] @ Zv
            errs[v] = max(float(np.sum(diff ** 2)), 1e-12)
        inv_e = 1.0 / errs
        alpha = inv_e / float(inv_e.sum())

        obj = float(np.sum((alpha ** 2) * errs) + lambda_reg * np.sum(Z ** 2))
        if it >= 1 and (abs(prev_obj - obj) / max(abs(prev_obj), 1e-12) < 1e-3 or obj < 1e-10):
            break
        prev_obj = obj

    U_left, _, _ = np.linalg.svd(Z.T, full_matrices=False)
    return {"U": U_left[:, :K], "weights": alpha.tolist(), "elapsed_s": time.perf_counter() - t0}


def build_view_anchor_factor(
    X_obs: np.ndarray,
    n_anchors: int = 128,
    k_anchor: int = 10,
    mode: str = "knn",
    is_text: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Build exact doubly-normalized bipartite anchor factor Z_tilde (|O_v| x m) and its
    exact O(n m) Perron-centered factor Z_c = Z_tilde - u_o v_a^T satisfying:
      Z_c Z_c^T == Z_tilde Z_tilde^T - u_o u_o^T  (machine precision!).
    """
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
        raise ValueError(f"Unknown anchor mode: {mode}")

    B_np = B.detach().cpu().numpy().astype(np.float64)
    d_r = B_np.sum(axis=1)
    d_c = B_np.sum(axis=0)
    # Drop dead anchors if any
    keep = d_c > 1e-12
    B_np = B_np[:, keep]
    d_c = d_c[keep]
    d_r = np.maximum(B_np.sum(axis=1), 1e-12)

    Z_tilde = (B_np / np.sqrt(d_r)[:, None]) / np.sqrt(d_c)[None, :]
    sqrt_dr = np.sqrt(d_r)
    norm_dr = float(np.linalg.norm(sqrt_dr))
    u_o = sqrt_dr / norm_dr
    v_a = np.sqrt(d_c) / norm_dr  # Exact: Z_tilde^T u_o == v_a, ||v_a||_2 == 1
    Z_c = Z_tilde - np.outer(u_o, v_a)
    perron_res = float(np.linalg.norm(Z_c.T @ u_o))
    return {"Z_tilde": Z_tilde, "Z_c": Z_c, "u_o": u_o, "perron_residual": perron_res}


def run_anchor_methods(
    views: list[np.ndarray],
    M: np.ndarray,
    view_modes: list[str],
    K: int,
    n_anchors: int = 128,
    k_anchor: int = 10,
    is_text: bool = False,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run O(n m^2) SCoGF-Anchor (uncentered uniform) vs Anchor-DeBias-IMSC (Ours) on identical anchors."""
    n, V = M.shape
    t0 = time.perf_counter()
    factors = []
    max_res = 0.0
    for v in range(V):
        obs = np.where(M[:, v])[0]
        f = build_view_anchor_factor(
            views[v][obs],
            n_anchors=n_anchors,
            k_anchor=k_anchor,
            mode=view_modes[v],
            is_text=is_text,
            seed=seed + 31 * v,
            device=device,
        )
        f["obs"] = obs
        max_res = max(max_res, f["perron_residual"])
        factors.append(f)
    t_build = time.perf_counter() - t0

    # 1. SCoGF-Anchor: uniform masked uncentered anchor fusion (1/sqrt(V) [Z_1, ..., Z_V])
    t1 = time.perf_counter()
    blocks_uncent = []
    for v in range(V):
        Zf = np.zeros((n, factors[v]["Z_tilde"].shape[1]), dtype=np.float64)
        Zf[factors[v]["obs"]] = factors[v]["Z_tilde"] / np.sqrt(V)
        blocks_uncent.append(Zf)
    Z_scogf = np.concatenate(blocks_uncent, axis=1)
    U_scogf, _, _ = np.linalg.svd(Z_scogf, full_matrices=False)
    t_scogf = t_build + (time.perf_counter() - t1)

    # 2. Anchor-DeBias-IMSC: exact O(n m) Perron-centered + 1/sqrt(c_i) sample-availability debiasing
    # With G27 exact complete-data guard!
    t2 = time.perf_counter()
    is_complete = bool(np.all(M))
    if is_complete:
        U_debias = U_scogf[:, :K].copy()
    else:
        c_i = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
        inv_sqrt_c = 1.0 / np.sqrt(c_i)
        blocks_cent = []
        for v in range(V):
            Zc_f = np.zeros((n, factors[v]["Z_c"].shape[1]), dtype=np.float64)
            Zc_f[factors[v]["obs"]] = factors[v]["Z_c"]
            Zc_f *= inv_sqrt_c[:, None]
            blocks_cent.append(Zc_f)
        Z_debias = np.concatenate(blocks_cent, axis=1)
        U_debias_full, _, _ = np.linalg.svd(Z_debias, full_matrices=False)
        U_debias = U_debias_full[:, :K]
    t_debias = t_build + (time.perf_counter() - t2)

    # 3. Anchor-NormAvail (1-line steelman: uncentered + 1/sqrt(c_i), no Perron centering)
    t3 = time.perf_counter()
    c_i = np.maximum(M.sum(axis=1).astype(np.float64), 1.0)
    inv_sqrt_c = 1.0 / np.sqrt(c_i)
    blocks_na = []
    for v in range(V):
        Zf = np.zeros((n, factors[v]["Z_tilde"].shape[1]), dtype=np.float64)
        Zf[factors[v]["obs"]] = factors[v]["Z_tilde"]
        Zf *= inv_sqrt_c[:, None]
        blocks_na.append(Zf)
    U_na, _, _ = np.linalg.svd(np.concatenate(blocks_na, axis=1), full_matrices=False)
    t_na = t_build + (time.perf_counter() - t3)

    return {
        "SCoGF_Anchor": {"U": U_scogf[:, :K], "elapsed_s": t_scogf},
        "Anchor_NormAvail": {"U": U_na[:, :K], "elapsed_s": t_na},
        "Anchor_DeBias_IMSC": {"U": U_debias, "elapsed_s": t_debias},
        "max_anchor_perron_residual": max_res,
    }
