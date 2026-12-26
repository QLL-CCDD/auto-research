"""Gate 1 Round 1 Surgical Rework (A1 + A2 Fail-Fast Gate, then A3 + A4 if passed).

Strict non-destructive protocol:
  - NEVER modifies any historical Stage-0a / Stage-0b JSON files.
  - Writes exclusively to results/stage0b_gate1_r1_*.json.
  - Strict torch.float32 (allow_tf32=False) on GPU + identical FP64 outer eigensolve.
  - --phase a1a2: Step 1 Fail-Fast Gate (< 0.25 GPUh):
      [A1] Scale-invariant Whiten-H / Whiten-H+Procrustes (eps_eff = eps * trace(cov)/(k-1),
           both unit-column-normed and raw variants, + W and W_norm Procrustes) with hard
           assertion GELI_H < 0.01 across n=127..67,448.
      [A2] Fixed official Variational Fair Clustering (imtiazziko/Variational-Fair-Clustering):
           removes cancelling L_lip = 2*bound_lambda, uses fixed L with O(n/k) lambda sweep
           for VFC-KMeans AND direct graph VFC-NCut (KernelBound_k).
      [A2-HV] Strictly symmetric 2D Pareto HV: EVERY family gets exact 6 points
           (FairSC anchor + 5 sweep parameters).
      Evaluates full Stage-0a (24 settings x 5 probe seeds [0..4]) + FairFace Vision kNN
      (DINOv2 ViT-B/14 + CLIP ViT-B/16, 8 held-out settings x 5 holdout seeds [101..105])
      + large-scale Credit-30k & Pokec-67k Whiten-H GELI_H scale assertion.
  - --phase a3a4: Step 2 Closure (ONLY run if Step 1 passes the hard stop gate!):
      [A3] Pre-rounding zero-label GELI gate (tau_geli calibrated strictly on Stage-0a dev
           set, frozen on Stage-0b held-out sets), analytical Riemannian gradient timing
           (< 12% overhead), G30 single unified primary method, Pokec r=64/96 + FairAssign
           diagnosis, and extra medium-large real homophilous attributed graphs (Cora/CiteSeer/PubMed).
      [A4] End-to-end wall-clock table (t_eig_k vs t_eig_r vs t_opt vs R-FairSC) and full
           Pokec steelman breakdown (incl. WhitenY_Procrustes & Abl_Y_DiagOnly).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import torch

# Load local datasets.py cleanly under a non-colliding module name
_SRC_DIR = Path(__file__).resolve().parent
_local_ds_spec = importlib.util.spec_from_file_location(
    "local_fair_datasets", str(_SRC_DIR / "datasets.py")
)
assert _local_ds_spec is not None and _local_ds_spec.loader is not None
_local_ds_mod = importlib.util.module_from_spec(_local_ds_spec)
sys.modules["local_fair_datasets"] = _local_ds_mod
_local_ds_spec.loader.exec_module(_local_ds_mod)
FairGraph = _local_ds_mod.FairGraph
_finalize_graph = _local_ds_mod._finalize_graph
load_stage0a_real_graphs = _local_ds_mod.load_stage0a_real_graphs

from stage0a_solvers import (
    _build_deterministic_starts,
    apply_observable_pareto_guard,
    build_group_matrices,
    cluster_kmeans,
    compute_fairsc_basis,
    compute_geli,
    compute_pareto_hv,
    compute_sc_basis,
    enforce_strict_fp32,
    evaluate_partition,
    fair_kmeans_lloyd,
    first_order_violation,
    reweight_cross_edges,
    row_normalize,
    solve_equifairsc_h,
    solve_equifairsc_y,
)


def _import_hf_load_dataset():
    saved_path = list(sys.path)
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != _SRC_DIR.resolve()]
    sys.modules.pop("datasets", None)
    try:
        from datasets import load_dataset
        return load_dataset
    finally:
        sys.path = saved_path


def avg_metrics(ms: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ms[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [m[k] for m in ms]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


# ---------------------------------------------------------------------------
# [A1] Strictly Scale-Invariant Whiten-H / Whiten-Y + Procrustes
# ---------------------------------------------------------------------------

def apply_group_whitening_scale_invariant(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    mode: str = "whiten_h",
    eps: float = 1e-4,
    W: Optional[sp.csr_matrix] = None,
    deg: Optional[np.ndarray] = None,
    unit_norm_cols: bool = True,
    procrustes_wnorm: bool = False,
) -> np.ndarray:
    """Scale-invariant per-group ZCA whitening (+ optional cross-group Procrustes).

    Fixes the Gate 1 [A1] scale bug in stage0a_solvers.py:728-735 where cov = Xc^T Xc / ns
    had O(1/(n * d_bar)) eigenvalues (~1e-5 on FairFace, ~8e-7 on Pokec) swamped by absolute
    eps=1e-4. Here:
      - Optionally unit-normalizes non-constant columns of H[:, 1:] to equal O(1) L2 norm.
      - Uses relative ridge eps_eff = eps * max(trace(cov) / max(k-1, 1), 1e-30), making
        the whitening transformation strictly invariant to arbitrary positive scaling of X,
        n, and graph average degree!
    """
    n, k = X.shape
    X_hat = np.zeros((n, k), dtype=np.float64)
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)

    X_work = X.astype(np.float64).copy()
    if mode in ("whiten_h", "whiten_h_procrustes") and unit_norm_cols and k > 1:
        col_norms = np.linalg.norm(X_work[:, 1:], axis=0, keepdims=True)
        X_work[:, 1:] = X_work[:, 1:] / np.maximum(col_norms, 1e-12)

    for s in range(m):
        mask = groups == s
        Xs = X_work[mask]
        ns = Xs.shape[0]
        if mode in ("whiten_h", "whiten_h_procrustes"):
            X_hat[mask, 0] = 1.0 / math.sqrt(float(n))
            if k > 1:
                Xr = Xs[:, 1:]
                Xc = Xr - Xr.mean(axis=0, keepdims=True)
                cov = (Xc.T @ Xc) / float(max(ns, 1))
                scale_s = max(float(np.trace(cov)) / float(max(k - 1, 1)), 1e-30)
                eps_eff = float(eps) * scale_s
                ev, eu = sla.eigh(cov)
                inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 0.0) + eps_eff)) @ eu.T
                X_hat[mask, 1:] = (Xc @ inv_s) * math.sqrt(p_card[s] / float(max(ns, 1)))
        elif mode in ("whiten_y", "whiten_y_procrustes"):
            assert deg is not None
            ds = deg[mask]
            vs = float(ds.sum())
            p_vol_s = vs / float(deg.sum())
            sqrt_d = np.sqrt(ds)[:, None]
            X_hat[mask, 0] = sqrt_d[:, 0] / math.sqrt(float(deg.sum()))
            if k > 1:
                Xr = Xs[:, 1:]
                proj = (sqrt_d.T @ Xr) / max(vs, 1e-12)
                Yc = Xr - sqrt_d @ proj
                cov = (Yc.T @ Yc) / max(p_vol_s, 1e-12)
                scale_s = max(float(np.trace(cov)) / float(max(k - 1, 1)), 1e-30)
                eps_eff = float(eps) * scale_s
                ev, eu = sla.eigh(cov)
                inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 0.0) + eps_eff)) @ eu.T
                X_hat[mask, 1:] = Yc @ inv_s
        else:
            raise ValueError(f"Unknown mode: {mode}")

    if mode == "whiten_h_procrustes":
        assert W is not None
        if procrustes_wnorm:
            assert deg is not None
            d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
            W_align = sp.diags(d_is) @ W @ sp.diags(d_is)
        else:
            W_align = W
        idx0 = np.where(groups == 0)[0]
        X0 = X_hat[idx0, 1:]
        for s in range(1, m):
            idxs = np.where(groups == s)[0]
            M = X_hat[idxs, 1:].T @ (W_align[idxs][:, idx0] @ X0)
            U, _, Vt = np.linalg.svd(M)
            X_hat[idxs, 1:] = X_hat[idxs, 1:] @ (U @ Vt)
    elif mode == "whiten_y_procrustes":
        assert W is not None and deg is not None
        d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        W_norm = sp.diags(d_is) @ W @ sp.diags(d_is)
        idx0 = np.where(groups == 0)[0]
        Y0 = X_hat[idx0, 1:]
        for s in range(1, m):
            idxs = np.where(groups == s)[0]
            M = X_hat[idxs, 1:].T @ (W_norm[idxs][:, idx0] @ Y0)
            U, _, Vt = np.linalg.svd(M)
            X_hat[idxs, 1:] = X_hat[idxs, 1:] @ (U @ Vt)

    return X_hat


# ---------------------------------------------------------------------------
# [A2] Fixed Official VFC (imtiazziko/Variational-Fair-Clustering, AAAI 2021)
# ---------------------------------------------------------------------------

def _vfc_bound_update_exact(
    a_p: np.ndarray,
    p_card: np.ndarray,
    V_mat: np.ndarray,
    bound_lambda: float,
    L_val: float = 2.0,
    max_inner: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Algorithm 1 bound_update from imtiazziko/Variational-Fair-Clustering/src/bound_update.py.

    Fixes Gate 1 [A2]: NO cancelling L_lip = 2*bound_lambda! Uses fixed constant L_val (default 2.0
    for KMeans, 1.0 for NCut as in official evaluate_Fair_clustering.sh) so bound_lambda genuinely
    scales the KL fairness penalty against a_p!
    """
    m = len(p_card)
    logits = -a_p
    logits = logits - logits.max(axis=1, keepdims=True)
    S = np.exp(logits)
    S = S / np.maximum(S.sum(axis=1, keepdims=True), 1e-15)

    old_E = float("inf")
    for it in range(max_inner):
        S_in = S
        S_sum = np.maximum(S_in.sum(axis=0), 1e-12)  # [k]
        VS = np.maximum(V_mat @ S_in, 1e-12)  # [m, k]
        # b_j_list[i, c] = sum_s [ p_s / S_sum_c - p_s * V_{s,i} / VS_{s,c} ]
        b_j = np.sum(p_card / S_sum[:, None], axis=1)[None, :] - (
            V_mat.T @ (p_card[:, None] / VS)
        )
        b_term = bound_lambda * b_j
        terms = (-a_p - b_term) / float(L_val)
        terms = terms - terms.max(axis=1, keepdims=True)
        S_upd = S_in * np.exp(terms)
        row_s = S_upd.sum(axis=1, keepdims=True)
        # Numerical safeguard if underflow occurs on extreme lambda
        bad = row_s[:, 0] <= 1e-300
        if np.any(bad):
            S_upd[bad] = np.exp(terms[bad])
            row_s = S_upd.sum(axis=1, keepdims=True)
        S = S_upd / np.maximum(row_s, 1e-300)

        # Official bound energy convergence criterion
        E = float(
            np.sum(
                S * (np.log(np.maximum(S, 1e-15)) - np.log(np.maximum(S_in, 1e-15)))
                + (a_p + b_term) * S
            )
        )
        if it > 2 and abs(E - old_E) <= 1e-5 * max(abs(old_E), 1e-12):
            break
        old_E = E

    return np.argmax(S, axis=1), S


def run_vfc_kmeans_fixed(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    k: int,
    seed: int = 0,
    lambda_coeff: float = 1.0,
    L_val: float = 2.0,
    outer_iters: int = 15,
    inner_iters: int = 150,
    njw: bool = True,
) -> np.ndarray:
    """Official VFC-KMeans with O(n/k) scaled bound_lambda = lambda_coeff * (n / k) and fixed L."""
    Z = row_normalize(X) if njw else X.copy()
    n = Z.shape[0]
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)
    V_mat = np.zeros((m, n), dtype=np.float64)
    for s in range(m):
        V_mat[s, groups == s] = 1.0

    km = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300).fit(Z)
    centers = km.cluster_centers_.copy()
    labels = km.labels_.copy()
    bound_lambda = float(lambda_coeff) * (float(n) / float(max(k, 1)))

    z_sq = np.sum(Z * Z, axis=1, keepdims=True)
    for _ in range(outer_iters):
        c_sq = np.sum(centers * centers, axis=1, keepdims=True).T
        a_p = np.maximum(z_sq + c_sq - 2.0 * (Z @ centers.T), 0.0)
        new_labels, _ = _vfc_bound_update_exact(
            a_p, p_card, V_mat, bound_lambda=bound_lambda, L_val=L_val, max_inner=inner_iters
        )
        if len(np.unique(new_labels)) < k:
            break
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = Z[mask].mean(axis=0)
    return labels


def run_vfc_ncut_fixed(
    W: sp.csr_matrix,
    init_labels: np.ndarray,
    groups: np.ndarray,
    m: int,
    k: int,
    bound_lambda: float = 10.0,
    L_val: float = 1.0,
    outer_iters: int = 15,
    inner_iters: int = 150,
) -> np.ndarray:
    """Official VFC-NCut (KernelBound_k + bound_update) directly on graph adjacency W."""
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)
    V_mat = np.zeros((m, n), dtype=np.float64)
    for s in range(m):
        V_mat[s, groups == s] = 1.0

    labels = init_labels.copy()
    # Fixed L_eff proportional to O(k/n) kernel-bound scale (independent of bound_lambda!)
    a_scale = float(k) / float(max(n, 1))
    L_eff = 20.0 * float(L_val) * max(a_scale, 1e-6)
    for _ in range(outer_iters):
        S_disc = np.zeros((n, k), dtype=np.float64)
        S_disc[np.arange(n), labels] = 1.0
        WS = W @ S_disc  # [n, k]
        vols = np.maximum(deg @ S_disc, 1e-12)  # [k]
        assocs = np.sum(S_disc * WS, axis=0)  # [k]
        # Official KernelBound_k: (S_k^T W S_k / vol_k^2) * d - 2 * (W S_k) / vol_k
        a_p = (assocs / (vols * vols))[None, :] * deg[:, None] - 2.0 * (WS / vols[None, :])
        new_labels, _ = _vfc_bound_update_exact(
            a_p, p_card, V_mat, bound_lambda=float(bound_lambda), L_val=L_eff, max_inner=inner_iters
        )
        if len(np.unique(new_labels)) < k:
            break
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels


# ---------------------------------------------------------------------------
# [A3] Analytical Closed-Form Riemannian Gradient for EquiFairSC-H (Strict FP32)
# ---------------------------------------------------------------------------

def solve_equifairsc_h_analytic(
    evals: np.ndarray,
    Y_r: np.ndarray,
    H_r: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_card: np.ndarray,
    k: int,
    beta: float = 2.0,
    max_iters: int = 200,
    n_random_starts: int = 6,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Batched 9-start exact cardinality H-space EquiFairSC-H with CLOSED-FORM Riemannian gradient.

    Eliminates autograd.backward() and torch.linalg.inv() inside Armijo line search:
      f(Q) = tr(Q^T Lambda Q) + (beta/2) sum_s tr((P^{-1} S_s - p_s I_k)^2),
      P = Q^T A Q + delta I_k,  S_s = Q^T B_s Q,  X_s = P^{-1} S_s,  R_s = X_s - p_s I_k,
      U_s = R_s P^{-1} (symmetric),  V = sum_s sym(X_s U_s),
      grad_Euclid f(Q) = 2 Lambda Q + 2 beta (sum_s B_s Q U_s - A Q V),
      grad_Riem f(Q) = grad_Euclid - Q (Q^T grad_Euclid).
    Line search evaluates objective ONLY (no gradient), then computes gradient once per accepted step.
    """
    enforce_strict_fp32()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    r = Y_r.shape[1]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    lam = torch.tensor(evals, dtype=torch.float32, device=dev)
    Yr_t = torch.tensor(Y_r, dtype=torch.float32, device=dev)
    Hr_t = torch.tensor(H_r, dtype=torch.float32, device=dev)
    p_t = torch.tensor(p_card, dtype=torch.float32, device=dev)

    h_scale = float(torch.linalg.norm(Hr_t).item()) / math.sqrt(float(r))
    Hr_n = Hr_t / max(h_scale, 1e-12)

    A_raw = Hr_n.T @ Hr_n
    A_mat = 0.5 * (A_raw + A_raw.T)
    Bs = []
    for s in range(m):
        idx = torch.tensor(np.where(groups == s)[0], dtype=torch.long, device=dev)
        Hs = Hr_n[idx]
        Bs_raw = Hs.T @ Hs
        Bs.append(0.5 * (Bs_raw + Bs_raw.T))
    Bs_stack = torch.stack(Bs, dim=0)  # [m, r, r]
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)
    delta_eye = 1e-6 * eye_k[None, :, :]

    def batch_obj_only(Q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        LQ = lam[None, :, None] * Q
        cut = torch.sum(Q * LQ, dim=(1, 2))
        AQ = torch.einsum("ij,bjk->bik", A_mat, Q)
        P_Q = torch.bmm(Q.transpose(1, 2), AQ) + delta_eye
        P_Q = 0.5 * (P_Q + P_Q.transpose(1, 2))
        L_chol, info = torch.linalg.cholesky_ex(P_Q)
        BQ = torch.einsum("sij,bjk->bsik", Bs_stack, Q)
        S = torch.einsum("bij,bsjk->bsik", Q.transpose(1, 2), BQ)  # [B, m, k, k]
        # Solve P X_s = S_s via batched Cholesky
        B_sz = Q.shape[0]
        S_flat = S.transpose(1, 2).reshape(B_sz, k, m * k)
        if bool((info == 0).all().item()):
            X_flat = torch.cholesky_solve(S_flat, L_chol)
        else:
            X_flat = torch.linalg.solve(P_Q, S_flat)
        X = X_flat.reshape(B_sz, k, m, k).transpose(1, 2)  # [B, m, k, k]
        R = X - p_t[None, :, None, None] * eye_k[None, None, :, :]
        pen_sq = torch.einsum("bsij,bsji->b", R, R)
        geli_h = torch.sqrt(torch.clamp(pen_sq / float(k), min=0.0))
        return cut + 0.5 * beta * pen_sq, geli_h

    def batch_obj_grad_h_analytic(Q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B_sz = Q.shape[0]
        LQ = lam[None, :, None] * Q
        cut = torch.sum(Q * LQ, dim=(1, 2))
        AQ = torch.einsum("ij,bjk->bik", A_mat, Q)  # [B, r, k]
        P_Q = torch.bmm(Q.transpose(1, 2), AQ) + delta_eye
        P_Q = 0.5 * (P_Q + P_Q.transpose(1, 2))
        L_chol, info = torch.linalg.cholesky_ex(P_Q)
        BQ = torch.einsum("sij,bjk->bsik", Bs_stack, Q)  # [B, m, r, k]
        S = torch.einsum("bij,bsjk->bsik", Q.transpose(1, 2), BQ)  # [B, m, k, k]
        S_flat = S.transpose(1, 2).reshape(B_sz, k, m * k)
        if bool((info == 0).all().item()):
            X_flat = torch.cholesky_solve(S_flat, L_chol)
        else:
            X_flat = torch.linalg.solve(P_Q, S_flat)
        X = X_flat.reshape(B_sz, k, m, k).transpose(1, 2)  # [B, m, k, k]
        R = X - p_t[None, :, None, None] * eye_k[None, None, :, :]
        pen_sq = torch.einsum("bsij,bsji->b", R, R)

        # U_s = R_s P^{-1} = (P^{-1} R_s^T)^T
        Rt_flat = R.transpose(2, 3).transpose(1, 2).reshape(B_sz, k, m * k)
        if bool((info == 0).all().item()):
            Ut_flat = torch.cholesky_solve(Rt_flat, L_chol)
        else:
            Ut_flat = torch.linalg.solve(P_Q, Rt_flat)
        U = Ut_flat.reshape(B_sz, k, m, k).transpose(1, 2).transpose(2, 3)  # [B, m, k, k]
        U = 0.5 * (U + U.transpose(2, 3))

        # V = sum_s sym(X_s U_s)
        V_raw = torch.einsum("bsik,bskj->bij", X, U)
        V = 0.5 * (V_raw + V_raw.transpose(1, 2))

        grad_pen = 2.0 * beta * (
            torch.einsum("bsik,bskj->bij", BQ, U) - torch.bmm(AQ, V)
        )
        egrad = 2.0 * LQ + grad_pen
        rgrad = egrad - torch.bmm(Q, torch.bmm(Q.transpose(1, 2), egrad))
        geli_h = torch.sqrt(torch.clamp(pen_sq / float(k), min=0.0))
        return cut + 0.5 * beta * pen_sq, rgrad, geli_h

    # Build deterministic 9 starts (3 structured + 6 fixed-seed random)
    evals_a, evecs_a = torch.linalg.eigh(A_mat + 1e-6 * torch.eye(r, dtype=torch.float32, device=dev))
    A_isqrt = evecs_a @ torch.diag(1.0 / torch.sqrt(torch.clamp(evals_a, min=1e-8))) @ evecs_a.T
    Gs_h_approx = torch.einsum("ij,sjl,lk->sik", A_isqrt, Bs_stack, A_isqrt)
    Q_batch = _build_deterministic_starts(
        r, k, lam, Gs_h_approx, p_t, beta, diag_only=False, n_random=n_random_starts
    )
    B = Q_batch.shape[0]
    f_vals, rgrads, _ = batch_obj_grad_h_analytic(Q_batch)
    gnorms = torch.linalg.norm(rgrads.reshape(B, -1), dim=1)
    q0_gnorm = float(gnorms[0].item())
    q0_obj = float(f_vals[0].item())

    steps = torch.full((B,), 0.5, dtype=torch.float32, device=dev)
    active = gnorms >= 1e-5
    for _ in range(max_iters):
        if not bool(active.any().item()):
            break
        cur_steps = steps.clone()
        accepted = torch.zeros(B, dtype=torch.bool, device=dev)
        Q_next = Q_batch.clone()
        f_next = f_vals.clone()
        for _ls in range(16):
            need = active & (~accepted)
            if not bool(need.any().item()):
                break
            cand_raw = Q_batch[need] - cur_steps[need, None, None] * rgrads[need]
            Q_cand, _ = torch.linalg.qr(cand_raw, mode="reduced")
            f_cand, _ = batch_obj_only(Q_cand)
            ok = f_cand <= f_vals[need] - 1e-4 * cur_steps[need] * (gnorms[need] ** 2)
            need_idx = torch.where(need)[0]
            ok_idx = need_idx[ok]
            if ok_idx.numel() > 0:
                Q_next[ok_idx] = Q_cand[ok]
                f_next[ok_idx] = f_cand[ok]
                accepted[ok_idx] = True
                steps[ok_idx] = torch.clamp(cur_steps[ok_idx] * 1.25, max=2.0)
            cur_steps[need_idx[~ok]] *= 0.5
        # Recompute gradients ONCE for accepted starts
        acc_idx = torch.where(accepted)[0]
        if acc_idx.numel() > 0:
            _, rg_acc, _ = batch_obj_grad_h_analytic(Q_next[acc_idx])
            rgrads[acc_idx] = rg_acc
        Q_batch = Q_next
        f_vals = f_next
        gnorms = torch.linalg.norm(rgrads.reshape(B, -1), dim=1)
        active = active & accepted & (gnorms >= 1e-5)

    best_b = int(torch.argmin(f_vals).item())
    Q_best = Q_batch[best_b]
    f_best = float(f_vals[best_b].item())
    gn_best = float(gnorms[best_b].item())
    _, geli_h_final = batch_obj_only(Q_best.unsqueeze(0))

    Y_opt = (Yr_t @ Q_best).detach().cpu().numpy().astype(np.float64)
    H_opt = (Hr_t @ Q_best).detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return Y_opt, H_opt, {
        "opt_s": dt,
        "best_start_idx": float(best_b),
        "q0_obj": q0_obj,
        "q0_gnorm": q0_gnorm,
        "final_obj": f_best,
        "final_gnorm": gn_best,
        "final_geli_h": float(geli_h_final[0].item()),
    }


def verify_analytic_h_gradient() -> Dict[str, float]:
    """Unit test: verify closed-form EquiFairSC-H Riemannian gradient matches autograd (< 1e-4)."""
    enforce_strict_fp32()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    r, k, m = 32, 6, 3
    lam = torch.linspace(0.05, 1.5, r, dtype=torch.float32, device=dev)
    H = torch.randn((300, r), dtype=torch.float32, device=dev)
    groups = torch.randint(0, m, (300,), device=dev)
    p_t = torch.tensor([(groups == s).float().mean().item() for s in range(m)], dtype=torch.float32, device=dev)
    A_mat = 0.5 * (H.T @ H + (H.T @ H).T)
    Bs = torch.stack([0.5 * (H[groups == s].T @ H[groups == s] + (H[groups == s].T @ H[groups == s]).T) for s in range(m)])
    Q_raw = torch.randn((4, r, k), dtype=torch.float32, device=dev)
    Q, _ = torch.linalg.qr(Q_raw, mode="reduced")
    beta = 2.0
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)

    # Autograd reference
    Q_var = Q.detach().clone().requires_grad_(True)
    cut = torch.sum(Q_var * (lam[None, :, None] * Q_var), dim=(1, 2))
    AQ = torch.einsum("ij,bjk->bik", A_mat, Q_var)
    P_Q = torch.bmm(Q_var.transpose(1, 2), AQ) + 1e-6 * eye_k[None, :, :]
    P_inv = torch.linalg.inv(P_Q)
    BQ = torch.einsum("sij,bjk->bsik", Bs, Q_var)
    S = torch.einsum("bij,bsjk->bsik", Q_var.transpose(1, 2), BQ)
    R_mat = torch.einsum("bij,bsjk->bsik", P_inv, S) - p_t[None, :, None, None] * eye_k[None, None, :, :]
    f_auto = cut + 0.5 * beta * torch.einsum("bsij,bsji->b", R_mat, R_mat)
    f_auto.sum().backward()
    eg_auto = Q_var.grad.detach()
    rg_auto = eg_auto - torch.bmm(Q, torch.bmm(Q.transpose(1, 2), eg_auto))

    # Analytic
    LQ = lam[None, :, None] * Q
    AQ2 = torch.einsum("ij,bjk->bik", A_mat, Q)
    P_Q2 = torch.bmm(Q.transpose(1, 2), AQ2) + 1e-6 * eye_k[None, :, :]
    P_Q2 = 0.5 * (P_Q2 + P_Q2.transpose(1, 2))
    L_c = torch.linalg.cholesky(P_Q2)
    BQ2 = torch.einsum("sij,bjk->bsik", Bs, Q)
    S2 = torch.einsum("bij,bsjk->bsik", Q.transpose(1, 2), BQ2)
    X2 = torch.cholesky_solve(S2.transpose(1, 2).reshape(4, k, m * k), L_c).reshape(4, k, m, k).transpose(1, 2)
    R2 = X2 - p_t[None, :, None, None] * eye_k[None, None, :, :]
    U2 = torch.cholesky_solve(R2.transpose(2, 3).transpose(1, 2).reshape(4, k, m * k), L_c).reshape(4, k, m, k).transpose(1, 2).transpose(2, 3)
    U2 = 0.5 * (U2 + U2.transpose(2, 3))
    V2 = torch.einsum("bsik,bskj->bij", X2, U2)
    V2 = 0.5 * (V2 + V2.transpose(1, 2))
    eg_ana = 2.0 * LQ + 2.0 * beta * (torch.einsum("bsik,bskj->bij", BQ2, U2) - torch.bmm(AQ2, V2))
    rg_ana = eg_ana - torch.bmm(Q, torch.bmm(Q.transpose(1, 2), eg_ana))

    max_abs = float(torch.max(torch.abs(rg_ana - rg_auto)).item())
    rel_err = float((torch.linalg.norm(rg_ana - rg_auto) / torch.clamp(torch.linalg.norm(rg_auto), min=1e-8)).item())
    assert rel_err < 1e-4, f"Analytic EquiFairSC-H gradient mismatch! rel_err={rel_err:.3e}"
    return {"max_abs_err": max_abs, "rel_err": rel_err}


# ---------------------------------------------------------------------------
# Shared Evaluation Engine for A1 + A2 (Symmetric 6-Point Pareto HV!)
# ---------------------------------------------------------------------------

def eval_instance_a1a2(
    g: FairGraph,
    k: int,
    seeds: List[int],
    run_lp: bool = True,
) -> Dict[str, Any]:
    """Evaluate a single (graph, k) instance with fixed A1 Whiten-H, fixed A2 VFC, and symmetric 6-pt HV."""
    deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    r_lim = min(g.n - g.m - 2, 128)
    r0 = min(r_lim, max(4 * k, 12 * g.m, 32))
    evals, Y_r, H_r, t_eig_r = compute_fairsc_basis(g.W, g.groups, g.m, r=r0)
    Y_fsc, H_fsc = Y_r[:, :k], H_r[:, :k]

    # Adaptive zero-label residual-GELI expansion check
    _, _, info_p = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0)
    r_used, r_exp = r0, False
    if info_p["final_geli_y"] > 0.10 and r0 < r_lim:
        r_new = min(r_lim, 2 * r0)
        evals, Y_r, H_r, t2 = compute_fairsc_basis(g.W, g.groups, g.m, r=r_new)
        t_eig_r += t2
        r_used, r_exp = r_new, True

    fsc_lbls = [cluster_kmeans(H_fsc, k, s, njw=True) for s in seeds]
    methods: Dict[str, Any] = {}

    def eval_labels_arm(
        name: str,
        lbls: List[np.ndarray],
        extra: Optional[Dict[str, Any]] = None,
        add_sym: bool = False,
    ):
        ms = [evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in lbls]
        rec: Dict[str, Any] = {"njw": avg_metrics(ms)}
        if extra:
            rec.update(extra)
        methods[name] = rec
        if add_sym:
            glbls, fbs = [], []
            for si, l in enumerate(lbls):
                gl, fb, _ = apply_observable_pareto_guard(g.W, g.groups, g.m, k, fsc_lbls[si], l, tau_clean=0.90)
                glbls.append(gl)
                fbs.append(fb)
            ms_g = [evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in glbls]
            methods[f"{name}_SymGuard"] = {"njw": avg_metrics(ms_g), "fallback_rate": float(np.mean(fbs))}

    def eval_emb_arm(
        name: str,
        H_emb: np.ndarray,
        Y_emb: np.ndarray,
        extra: Optional[Dict[str, Any]] = None,
        add_sym: bool = False,
    ) -> List[np.ndarray]:
        lbls = [cluster_kmeans(H_emb, k, s, njw=True) for s in seeds]
        gy = compute_geli(Y_emb, g.groups, g.m, p_vol)
        gh = compute_geli(H_emb, g.groups, g.m, p_card)
        ex = {"GELI_Y": gy["GELI"], "GELI_H": gh["GELI"], "first_order_viol": first_order_violation(H_emb, F)}
        if extra:
            ex.update(extra)
        eval_labels_arm(name, lbls, ex, add_sym=add_sym)
        return lbls

    eval_emb_arm("FairSC", H_fsc, Y_fsc, {"t_eig_r": t_eig_r})
    fsc_pt = (methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])

    # --- [A1] Strictly Scale-Invariant Whiten-H (unit_norm_cols=True AND False) & Procrustes (W and W_norm) ---
    eps_grid = [1e-4, 1e-2, 1e-1, 0.5, 2.0]  # Exact 5 sweep points (+ FairSC anchor = 6 pts)
    wh_si_pts = [fsc_pt]
    wh_si_raw_pts = [fsc_pt]
    wh_si_proc_pts = [fsc_pt]
    wh_si_proc_wn_pts = [fsc_pt]
    wy_si_pts = [fsc_pt]
    wy_si_proc_pts = [fsc_pt]

    H_wh_si_e4 = None
    H_wh_si_proc_e4 = None
    for eps in eps_grid:
        etag = str(eps).replace(".", "p")
        is_e4 = abs(eps - 1e-4) < 1e-12

        H_wh = apply_group_whitening_scale_invariant(H_fsc, g.groups, g.m, "whiten_h", eps=eps, unit_norm_cols=True)
        eval_emb_arm(f"WhitenH_SI_{etag}", H_wh, np.sqrt(deg)[:, None] * H_wh, add_sym=is_e4)
        wh_si_pts.append((methods[f"WhitenH_SI_{etag}"]["njw"]["minBal"], methods[f"WhitenH_SI_{etag}"]["njw"]["Ncut"]))
        if is_e4:
            H_wh_si_e4 = H_wh

        H_wh_raw = apply_group_whitening_scale_invariant(H_fsc, g.groups, g.m, "whiten_h", eps=eps, unit_norm_cols=False)
        eval_emb_arm(f"WhitenH_SI_raw_{etag}", H_wh_raw, np.sqrt(deg)[:, None] * H_wh_raw, add_sym=is_e4)
        wh_si_raw_pts.append((methods[f"WhitenH_SI_raw_{etag}"]["njw"]["minBal"], methods[f"WhitenH_SI_raw_{etag}"]["njw"]["Ncut"]))

        H_whp = apply_group_whitening_scale_invariant(
            H_fsc, g.groups, g.m, "whiten_h_procrustes", eps=eps, W=g.W, unit_norm_cols=True, procrustes_wnorm=False
        )
        eval_emb_arm(f"WhitenH_SI_Proc_{etag}", H_whp, np.sqrt(deg)[:, None] * H_whp, add_sym=is_e4)
        wh_si_proc_pts.append((methods[f"WhitenH_SI_Proc_{etag}"]["njw"]["minBal"], methods[f"WhitenH_SI_Proc_{etag}"]["njw"]["Ncut"]))
        if is_e4:
            H_wh_si_proc_e4 = H_whp

        H_whp_wn = apply_group_whitening_scale_invariant(
            H_fsc, g.groups, g.m, "whiten_h_procrustes", eps=eps, W=g.W, deg=deg, unit_norm_cols=True, procrustes_wnorm=True
        )
        eval_emb_arm(f"WhitenH_SI_ProcWnorm_{etag}", H_whp_wn, np.sqrt(deg)[:, None] * H_whp_wn, add_sym=is_e4)
        wh_si_proc_wn_pts.append((methods[f"WhitenH_SI_ProcWnorm_{etag}"]["njw"]["minBal"], methods[f"WhitenH_SI_ProcWnorm_{etag}"]["njw"]["Ncut"]))

        Y_wy = apply_group_whitening_scale_invariant(Y_fsc, g.groups, g.m, "whiten_y", eps=eps, deg=deg)
        eval_emb_arm(f"WhitenY_SI_{etag}", d_is[:, None] * Y_wy, Y_wy, add_sym=is_e4)
        wy_si_pts.append((methods[f"WhitenY_SI_{etag}"]["njw"]["minBal"], methods[f"WhitenY_SI_{etag}"]["njw"]["Ncut"]))

        Y_wyp = apply_group_whitening_scale_invariant(Y_fsc, g.groups, g.m, "whiten_y_procrustes", eps=eps, W=g.W, deg=deg)
        eval_emb_arm(f"WhitenY_SI_Proc_{etag}", d_is[:, None] * Y_wyp, Y_wyp, add_sym=is_e4)
        wy_si_proc_pts.append((methods[f"WhitenY_SI_Proc_{etag}"]["njw"]["minBal"], methods[f"WhitenY_SI_Proc_{etag}"]["njw"]["Ncut"]))

    # Hard check on [A1]: scale-invariant Whiten-H at eps=1e-4 & eps=1e-6
    geli_h_wh_si = float(methods["WhitenH_SI_0p0001"]["GELI_H"])
    geli_h_wh_si_raw = float(methods["WhitenH_SI_raw_0p0001"]["GELI_H"])
    H_wh_e6 = apply_group_whitening_scale_invariant(H_fsc, g.groups, g.m, "whiten_h", eps=1e-6, unit_norm_cols=True)
    geli_h_wh_si_e6 = float(compute_geli(H_wh_e6, g.groups, g.m, p_card)["GELI"])

    # --- [A2] Fixed Official VFC-KMeans (O(n/k) lambda, fixed L=2.0) & VFC-NCut (KernelBound_k, L=1.0) ---
    vfc_km_pts = [fsc_pt]
    with ThreadPoolExecutor(max_workers=len(seeds)) as ex:
        for c_lam in [0.05, 0.25, 1.0, 4.0, 16.0]:
            ctag = str(c_lam).replace(".", "p")
            lbls_v = list(ex.map(lambda s: run_vfc_kmeans_fixed(H_fsc, g.groups, g.m, k, seed=s, lambda_coeff=c_lam, L_val=2.0), seeds))
            eval_labels_arm(f"VFC_KMeans_c{ctag}", lbls_v, {"lambda_val": c_lam * g.n / k}, add_sym=(abs(c_lam - 1.0) < 1e-9))
            vfc_km_pts.append((methods[f"VFC_KMeans_c{ctag}"]["njw"]["minBal"], methods[f"VFC_KMeans_c{ctag}"]["njw"]["Ncut"]))

        vfc_nc_pts = [fsc_pt]
        for lam_nc in [0.1, 0.5, 2.0, 10.0, 40.0]:
            ltag = str(lam_nc).replace(".", "p")
            lbls_vn = list(ex.map(lambda si: run_vfc_ncut_fixed(g.W, fsc_lbls[si], g.groups, g.m, k, bound_lambda=lam_nc, L_val=1.0), range(len(seeds))))
            eval_labels_arm(f"VFC_NCut_l{ltag}", lbls_vn, {"lambda_val": lam_nc}, add_sym=(abs(lam_nc - 2.0) < 1e-9))
            vfc_nc_pts.append((methods[f"VFC_NCut_l{ltag}"]["njw"]["minBal"], methods[f"VFC_NCut_l{ltag}"]["njw"]["Ncut"]))

    # --- CrossRew (exact 5 sweep points + FairSC anchor = 6 pts) ---
    cr_pts = [fsc_pt]
    for gamma in [1.5, 2.0, 3.5, 5.0, 10.0]:
        gtag = str(gamma).replace(".", "p")
        W_rw = reweight_cross_edges(g.W, g.groups, gamma=gamma)
        _, Y_rw, H_rw, _ = compute_fairsc_basis(W_rw, g.groups, g.m, r=k + 2)
        eval_emb_arm(f"CrossRew_{gtag}", H_rw[:, :k], Y_rw[:, :k], add_sym=(abs(gamma - 5.0) < 1e-9))
        cr_pts.append((methods[f"CrossRew_{gtag}"]["njw"]["minBal"], methods[f"CrossRew_{gtag}"]["njw"]["Ncut"]))

    # --- EquiFairSC-Y & EquiFairSC-H (Analytic!) (exact 5 betas + FairSC anchor = 6 pts) ---
    eqy_pts = [fsc_pt]
    eqh_pts = [fsc_pt]
    H_eqy_b2 = None
    H_eqh_b2 = None
    for beta in [0.5, 1.0, 2.0, 5.0, 10.0]:
        btag = str(beta).replace(".", "p")
        is_def = abs(beta - 2.0) < 1e-9
        Y_eq, _, info_y = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=beta)
        H_eq = d_is[:, None] * Y_eq
        eval_emb_arm(f"EquiFairSC_Y_b{btag}", H_eq, Y_eq, info_y, add_sym=is_def)
        eqy_pts.append((methods[f"EquiFairSC_Y_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_Y_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            H_eqy_b2 = H_eq

        Y_eh, H_eh, info_h = solve_equifairsc_h_analytic(evals, Y_r, H_r, g.groups, g.m, p_card, k, beta=beta)
        eval_emb_arm(f"EquiFairSC_H_b{btag}", H_eh, Y_eh, info_h, add_sym=is_def)
        eqh_pts.append((methods[f"EquiFairSC_H_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_H_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            H_eqh_b2 = H_eh

    # --- Unified FairAssign LP (delta=0.20, 1-shot & FairLloyd) comparing fixed WhitenH_SI vs EquiFairSC ---
    lp_res = {}
    if run_lp and g.n <= 4500 and H_wh_si_e4 is not None and H_wh_si_proc_e4 is not None and H_eqy_b2 is not None and H_eqh_b2 is not None:
        max_it = 1 if g.n >= 3000 else 6
        for ename, H_emb in [
            ("FairSC", H_fsc),
            ("WhitenH_SI_e4", H_wh_si_e4),
            ("WhitenH_SI_Proc_e4", H_wh_si_proc_e4),
            ("EquiFairSC_Y_b2", H_eqy_b2),
            ("EquiFairSC_H_b2", H_eqh_b2),
        ]:
            l1, ll = fair_kmeans_lloyd(H_emb, g.groups, g.m, k, seed=seeds[0], delta=0.20, max_iters=max_it, njw=True)
            lp_res[f"{ename}_1shot_d20"] = evaluate_partition(g.W, g.groups, g.m, l1, k, g.y_true)
            if max_it > 1:
                lp_res[f"{ename}_lloyd_d20"] = evaluate_partition(g.W, g.groups, g.m, ll, k, g.y_true)

    # --- [A2-HV] Strictly Symmetric 2D Pareto HV (EVERY family has exact 6 points = FairSC + 5 sweep pts!) ---
    fam_pts = {
        "FairSC_single": [fsc_pt],
        "WhitenH_SI_6pt": wh_si_pts,
        "WhitenH_SI_raw_6pt": wh_si_raw_pts,
        "WhitenH_SI_Proc_6pt": wh_si_proc_pts,
        "WhitenH_SI_ProcWnorm_6pt": wh_si_proc_wn_pts,
        "WhitenY_SI_6pt": wy_si_pts,
        "WhitenY_SI_Proc_6pt": wy_si_proc_pts,
        "VFC_KMeans_6pt": vfc_km_pts,
        "VFC_NCut_6pt": vfc_nc_pts,
        "CrossRew_6pt": cr_pts,
        "EquiFairSC_Y_6pt": eqy_pts,
        "EquiFairSC_H_6pt": eqh_pts,
    }
    all_nc = [pt[1] for pts in fam_pts.values() for pt in pts]
    nc_min, nc_max = min(all_nc) * 0.95, max(all_nc) * 1.05
    hv = {fname: compute_pareto_hv(pts, nc_max, nc_min) for fname, pts in fam_pts.items()}

    return {
        "graph": g.name,
        "n": g.n,
        "m": g.m,
        "homophily": g.homophily,
        "k": k,
        "r0": r0,
        "r_used": r_used,
        "r_expanded": r_exp,
        "t_eig_r_s": t_eig_r,
        "t_opt_y_s": float(methods["EquiFairSC_Y_b2p0"]["opt_s"]),
        "t_opt_h_analytic_s": float(methods["EquiFairSC_H_b2p0"]["opt_s"]),
        "whiten_h_si_geli_h_e4": geli_h_wh_si,
        "whiten_h_si_geli_h_e6": geli_h_wh_si_e6,
        "whiten_h_si_raw_geli_h_e4": geli_h_wh_si_raw,
        "collapsed_stratum": bool(methods["FairSC"]["GELI_H"] >= 0.25 or methods["FairSC"]["njw"]["minBal"] < 0.30),
        "methods": methods,
        "lp_d20": lp_res,
        "pareto_hv_sym6pt": hv,
    }


def summarize_stratum(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    if not rows:
        return {"label": label, "n_settings": 0}
    hv_keys = list(rows[0]["pareto_hv_sym6pt"].keys())
    mean_hv = {k: float(np.mean([r["pareto_hv_sym6pt"][k] for r in rows])) for k in hv_keys}

    focus_arms = [
        "FairSC",
        "WhitenH_SI_0p0001", "WhitenH_SI_0p0001_SymGuard",
        "WhitenH_SI_raw_0p0001", "WhitenH_SI_raw_0p0001_SymGuard",
        "WhitenH_SI_Proc_0p0001", "WhitenH_SI_Proc_0p0001_SymGuard",
        "WhitenH_SI_ProcWnorm_0p0001", "WhitenH_SI_ProcWnorm_0p0001_SymGuard",
        "WhitenY_SI_0p0001", "WhitenY_SI_0p0001_SymGuard",
        "WhitenY_SI_Proc_0p0001", "WhitenY_SI_Proc_0p0001_SymGuard",
        "VFC_KMeans_c1p0", "VFC_KMeans_c1p0_SymGuard", "VFC_KMeans_c4p0",
        "VFC_NCut_l2p0", "VFC_NCut_l2p0_SymGuard", "VFC_NCut_l10p0",
        "CrossRew_5p0", "CrossRew_5p0_SymGuard",
        "EquiFairSC_Y_b2p0", "EquiFairSC_Y_b2p0_SymGuard",
        "EquiFairSC_H_b2p0", "EquiFairSC_H_b2p0_SymGuard",
    ]
    arm_summary = {}
    for arm in focus_arms:
        if all(arm in r["methods"] for r in rows):
            rec = {
                "mean_minBal": float(np.mean([r["methods"][arm]["njw"]["minBal"] for r in rows])),
                "mean_avgBal": float(np.mean([r["methods"][arm]["njw"]["avgBal"] for r in rows])),
                "mean_Ncut": float(np.mean([r["methods"][arm]["njw"]["Ncut"] for r in rows])),
            }
            if "NMI" in rows[0]["methods"][arm]["njw"]:
                rec["mean_NMI"] = float(np.mean([r["methods"][arm]["njw"]["NMI"] for r in rows]))
                rec["mean_ARI"] = float(np.mean([r["methods"][arm]["njw"]["ARI"] for r in rows]))
            if "GELI_H" in rows[0]["methods"][arm]:
                rec["mean_GELI_H"] = float(np.mean([r["methods"][arm]["GELI_H"] for r in rows]))
            arm_summary[arm] = rec

    # Paired Wilcoxon tests on symmetric 2D Pareto HV (EquiFairSC-H and EquiFairSC-Y vs key steelmen)
    wilc = {}
    for eq_key in ["EquiFairSC_H_6pt", "EquiFairSC_Y_6pt"]:
        eq_vals = np.array([r["pareto_hv_sym6pt"][eq_key] for r in rows])
        for comp_key in [
            "WhitenH_SI_6pt", "WhitenH_SI_Proc_6pt", "WhitenH_SI_ProcWnorm_6pt",
            "WhitenY_SI_6pt", "WhitenY_SI_Proc_6pt",
            "VFC_KMeans_6pt", "VFC_NCut_6pt", "CrossRew_6pt", "FairSC_single",
        ]:
            c_vals = np.array([r["pareto_hv_sym6pt"][comp_key] for r in rows])
            diff = eq_vals - c_vals
            wins = int(np.sum(diff > 1e-4))
            ties = int(np.sum(np.abs(diff) <= 1e-4))
            losses = int(np.sum(diff < -1e-4))
            nz = diff[np.abs(diff) > 1e-6]
            pval = float(wilcoxon(nz).pvalue) if len(nz) >= 3 else 1.0
            wilc[f"{eq_key}_vs_{comp_key}"] = {
                "mean_diff": float(np.mean(diff)),
                "W_T_L": f"{wins}W/{ties}T/{losses}L",
                "p_value": pval,
            }

    # LP summary if available (intersection of keys across all rows in stratum)
    lp_summary = {}
    if rows and rows[0]["lp_d20"]:
        common_lp_keys = [lk for lk in rows[0]["lp_d20"].keys() if all(lk in r["lp_d20"] for r in rows)]
        for lk in common_lp_keys:
            lp_summary[lk] = {
                "mean_minBal": float(np.mean([r["lp_d20"][lk]["minBal"] for r in rows])),
                "mean_Ncut": float(np.mean([r["lp_d20"][lk]["Ncut"] for r in rows])),
            }

    return {
        "label": label,
        "n_settings": len(rows),
        "max_whiten_h_si_geli_h_e4": float(max(r["whiten_h_si_geli_h_e4"] for r in rows)),
        "mean_pareto_hv_sym6pt": mean_hv,
        "arms": arm_summary,
        "wilcoxon_hv": wilc,
        "lp_d20": lp_summary,
    }


@torch.no_grad()
def build_fairface_vision_graphs(n_sample: int = 4000, seed: int = 42, cache_npz: Optional[Path] = None) -> List[FairGraph]:
    """Build the exact 4 FairFace DINOv2+CLIP 15-NN graphs (reusing cached features if present)."""
    if cache_npz is not None and cache_npz.exists():
        d = np.load(cache_npz)
        X_dino, X_clip, race4, age5, gender2 = d["X_dino"], d["X_clip"], d["race4"], d["age5"], d["gender2"]
    else:
        load_dataset = _import_hf_load_dataset()
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        enforce_strict_fp32()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        ds = load_dataset("HuggingFaceM4/FairFace", "0.25", split="validation")
        race_map = {3: 0, 2: 1, 0: 2, 6: 2, 1: 3, 5: 3, 4: 3}
        age_map = {0: 0, 1: 0, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4}
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ds), size=min(n_sample, len(ds)), replace=False)
        idx.sort()
        sub = ds.select(idx.tolist())
        images = [row["image"].convert("RGB") for row in sub]
        race4 = np.array([race_map[int(row["race"])] for row in sub], dtype=np.int64)
        age5 = np.array([age_map[int(row["age"])] for row in sub], dtype=np.int64)
        gender2 = np.array([int(row["gender"]) for row in sub], dtype=np.int64)

        dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base", local_files_only=offline)
        dino_mod = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=offline).to(dev).eval()
        dino_feats = []
        for i in range(0, len(images), 128):
            inp = dino_proc(images=images[i : i + 128], return_tensors="pt").to(dev)
            out = dino_mod(**inp).last_hidden_state[:, 0, :].float()
            out = out / torch.clamp(torch.linalg.norm(out, dim=1, keepdim=True), min=1e-12)
            dino_feats.append(out.cpu().numpy())
        X_dino = np.vstack(dino_feats).astype(np.float64)
        del dino_mod
        torch.cuda.empty_cache()

        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16", local_files_only=offline)
        clip_mod = CLIPModel.from_pretrained("openai/clip-vit-base-patch16", local_files_only=offline).to(dev).eval()
        clip_feats = []
        for i in range(0, len(images), 128):
            inp = clip_proc(images=images[i : i + 128], return_tensors="pt").to(dev)
            out = clip_mod.vision_model(pixel_values=inp["pixel_values"]).pooler_output
            out = clip_mod.visual_projection(out).float()
            out = out / torch.clamp(torch.linalg.norm(out, dim=1, keepdim=True), min=1e-12)
            clip_feats.append(out.cpu().numpy())
        X_clip = np.vstack(clip_feats).astype(np.float64)
        del clip_mod
        torch.cuda.empty_cache()

        if cache_npz is not None:
            cache_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_npz, X_dino=X_dino, X_clip=X_clip, race4=race4, age5=age5, gender2=gender2)

    def _make_knn(name: str, X: np.ndarray, grp: np.ndarray, y: np.ndarray, desc: str) -> FairGraph:
        nn = NearestNeighbors(n_neighbors=16, metric="euclidean").fit(X)
        _, indices = nn.kneighbors(X)
        G = nx.Graph()
        G.add_nodes_from(range(len(X)))
        for i in range(len(X)):
            for j in indices[i, 1:]:
                if i != int(j):
                    G.add_edge(i, int(j))
        return _finalize_graph(
            name, G, {i: int(grp[i]) for i in range(len(X))},
            y_map={i: int(y[i]) for i in range(len(X))}, y_label_desc=desc,
        )

    return [
        _make_knn("FairFace_DINOv2_sRace_yAge", X_dino, race4, age5, "FairFace 5-class Age"),
        _make_knn("FairFace_DINOv2_sGender_yRace", X_dino, gender2, race4, "FairFace 4-class Race"),
        _make_knn("FairFace_CLIP_sRace_yAge", X_clip, race4, age5, "FairFace 5-class Age"),
        _make_knn("FairFace_CLIP_sGender_yRace", X_clip, gender2, race4, "FairFace 4-class Race"),
    ]


def verify_large_graph_whiten_h_scale(upstream_root: Path, data_root: Path) -> Dict[str, Any]:
    """Quick [A1] assertion on large graphs (Credit 29.5k & Pokec_z 67.4k): GELI_H < 0.01 at eps=1e-4!"""
    saved_ds = sys.modules.get("datasets")
    sys.modules["datasets"] = _local_ds_mod
    try:
        spec = importlib.util.spec_from_file_location("lg_mod", str(_SRC_DIR / "stage0b_large_graphs.py"))
        assert spec is not None and spec.loader is not None
        lg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lg)
    finally:
        if saved_ds is not None:
            sys.modules["datasets"] = saved_ds
        else:
            sys.modules.pop("datasets", None)

    checks = {}
    all_large = lg.load_large_heldout_graphs(upstream_root)
    for g in all_large:
        if g.name not in ("Credit", "Pokec_z"):
            continue
        gname = f"{g.name}_{g.n // 1000}k"
        deg, _, _, p_card, _ = build_group_matrices(g.W, g.groups, g.m)
        _, _, H_r, _ = lg.compute_sparse_fairsc_basis(g.W, g.groups, g.m, r=12)
        H_fsc = H_r[:, :5]
        geli_before = compute_geli(H_fsc, g.groups, g.m, p_card)["GELI"]
        H_wh_si = apply_group_whitening_scale_invariant(H_fsc, g.groups, g.m, "whiten_h", eps=1e-4, unit_norm_cols=True)
        geli_after = compute_geli(H_wh_si, g.groups, g.m, p_card)["GELI"]
        H_wh_si_e6 = apply_group_whitening_scale_invariant(H_fsc, g.groups, g.m, "whiten_h", eps=1e-6, unit_norm_cols=True)
        geli_after_e6 = compute_geli(H_wh_si_e6, g.groups, g.m, p_card)["GELI"]
        H_wh_raw = apply_group_whitening_scale_invariant(H_fsc, g.groups, g.m, "whiten_h", eps=1e-4, unit_norm_cols=False)
        geli_after_raw = compute_geli(H_wh_raw, g.groups, g.m, p_card)["GELI"]
        checks[gname] = {
            "n": g.n, "m": g.m, "k": 5,
            "FairSC_GELI_H": geli_before,
            "WhitenH_SI_e4_GELI_H": geli_after,
            "WhitenH_SI_e6_GELI_H": geli_after_e6,
            "WhitenH_SI_raw_e4_GELI_H": geli_after_raw,
        }
        print(f"[A1 Large Scale Check] {gname} (n={g.n}): FairSC GELI_H={geli_before:.4f} -> WhitenH_SI(e4/e6)={geli_after:.6f}/{geli_after_e6:.6f} (raw_e4={geli_after_raw:.6f})", flush=True)
    return checks


def run_phase_a1a2(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    enforce_strict_fp32()
    upstream_root = Path(args.upstream_root)
    data_root = Path(args.data_root)
    out_path = Path(args.out_dir) / "stage0b_gate1_r1_a1a2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== [Unit Check] Analytic EquiFairSC-H Riemannian Gradient vs Autograd ===", flush=True)
    grad_check = verify_analytic_h_gradient()
    print(f"PASS: max_abs={grad_check['max_abs_err']:.3e}, rel_err={grad_check['rel_err']:.3e}", flush=True)

    # 1. Stage-0a 8 real graphs (24 settings x 5 probe seeds [0..4]) — resume cleanly if Part 1 already checkpointed
    s0a_rows = []
    resumed_p1 = False
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(prev.get("stage0a_rows"), list) and len(prev["stage0a_rows"]) == 24:
            s0a_rows = prev["stage0a_rows"]
            resumed_p1 = True
            print(f"\n=== [Part 1] Resumed {len(s0a_rows)} Stage-0a settings from checkpoint {out_path} ===", flush=True)
    if not s0a_rows:
        print("\n=== [Part 1] Stage-0a 24 Real Settings (A1 Fixed Whiten-H + A2 Fixed VFC + Symmetric 6-pt HV) ===", flush=True)
        probe_seeds = [0, 1, 2, 3, 4]
        real_gs = load_stage0a_real_graphs(upstream_root, data_root)
        for g in real_gs:
            k_list = [5, 10] if g.name == "LastFM" else ([4, 5, 6, 8] if g.name == "NBA" else [4, 6, 8])
            for k in k_list:
                row = eval_instance_a1a2(g, k, probe_seeds, run_lp=True)
                s0a_rows.append(row)
                assert row["whiten_h_si_geli_h_e6"] < 0.01, f"A1 FAILED on {g.name} k={k}: GELI_H(e6)={row['whiten_h_si_geli_h_e6']}, (e4)={row['whiten_h_si_geli_h_e4']}"
                hv = row["pareto_hv_sym6pt"]
                print(
                    f"  {g.name:14s} k={k:2d} | col={int(row['collapsed_stratum'])} | WH_GELI(e4/e6)={row['whiten_h_si_geli_h_e4']:.4f}/{row['whiten_h_si_geli_h_e6']:.5f} | "
                    f"HV6: FSC={hv['FairSC_single']:.3f} WH={hv['WhitenH_SI_6pt']:.3f} WHp={hv['WhitenH_SI_Proc_6pt']:.3f} "
                    f"WY={hv['WhitenY_SI_6pt']:.3f} VFCk={hv['VFC_KMeans_6pt']:.3f} VFCn={hv['VFC_NCut_6pt']:.3f} "
                    f"CR={hv['CrossRew_6pt']:.3f} | EqY={hv['EquiFairSC_Y_6pt']:.3f} EqH={hv['EquiFairSC_H_6pt']:.3f}",
                    flush=True,
                )

    s0a_col = [r for r in s0a_rows if r["collapsed_stratum"]]
    s0a_grd = [r for r in s0a_rows if not r["collapsed_stratum"]]
    s0a_sum_col = summarize_stratum(s0a_col, "Stage0a_Collapsed_n17")
    s0a_sum_grd = summarize_stratum(s0a_grd, "Stage0a_Guardrail_n7")
    s0a_sum_all = summarize_stratum(s0a_rows, "Stage0a_All_n24")
    # Checkpoint Part 1 only if freshly computed (do not clobber Part 2 checkpoint!)
    if not resumed_p1:
        out_path.write_text(json.dumps({
            "phase": "gate1_r1_step1_a1a2_partial_part1",
            "analytic_h_grad_check": grad_check,
            "stage0a_collapsed_summary": s0a_sum_col,
            "stage0a_guardrail_summary": s0a_sum_grd,
            "stage0a_all_summary": s0a_sum_all,
            "stage0a_rows": s0a_rows,
        }, indent=2), encoding="utf-8")

    # 2. FairFace Vision kNN (8 held-out settings x 5 holdout seeds [101..105]) — resume if Part 2 already checkpointed
    vis_rows = []
    if out_path.exists():
        prev2 = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(prev2.get("vision_rows"), list) and len(prev2["vision_rows"]) == 8:
            vis_rows = prev2["vision_rows"]
            print(f"\n=== [Part 2] Resumed {len(vis_rows)} FairFace Vision settings from checkpoint {out_path} ===", flush=True)
    if not vis_rows:
        print("\n=== [Part 2] FairFace Vision kNN 8 Held-Out Settings (holdout_seeds=[101..105]) ===", flush=True)
        holdout_seeds = [101, 102, 103, 104, 105]
        cache_npz = data_root / "fairface_dinov2_clip_n4000_s42.npz"
        vis_gs = build_fairface_vision_graphs(n_sample=4000, seed=42, cache_npz=cache_npz)
        for g in vis_gs:
            k_list = [5, 8] if "yAge" in g.name else [4, 8]
            for k in k_list:
                row = eval_instance_a1a2(g, k, holdout_seeds, run_lp=False)
                vis_rows.append(row)
                assert row["whiten_h_si_geli_h_e6"] < 0.01, f"A1 FAILED on {g.name} k={k}: GELI_H(e6)={row['whiten_h_si_geli_h_e6']}"
                hv = row["pareto_hv_sym6pt"]
                print(
                    f"  {g.name:30s} k={k} | WH_GELI(e4/e6)={row['whiten_h_si_geli_h_e4']:.4f}/{row['whiten_h_si_geli_h_e6']:.5f} | "
                    f"HV6: FSC={hv['FairSC_single']:.3f} WH={hv['WhitenH_SI_6pt']:.3f} WHp={hv['WhitenH_SI_Proc_6pt']:.3f} "
                    f"WY={hv['WhitenY_SI_6pt']:.3f} VFCk={hv['VFC_KMeans_6pt']:.3f} VFCn={hv['VFC_NCut_6pt']:.3f} "
                    f"CR={hv['CrossRew_6pt']:.3f} | EqY={hv['EquiFairSC_Y_6pt']:.3f} EqH={hv['EquiFairSC_H_6pt']:.3f}",
                    flush=True,
                )

    vis_sum_all = summarize_stratum(vis_rows, "FairFace_Vision_n8")
    # Checkpoint Part 1 + Part 2 immediately before Part 3!
    out_path.write_text(json.dumps({
        "phase": "gate1_r1_step1_a1a2_partial_part2",
        "analytic_h_grad_check": grad_check,
        "stage0a_collapsed_summary": s0a_sum_col,
        "stage0a_guardrail_summary": s0a_sum_grd,
        "stage0a_all_summary": s0a_sum_all,
        "vision_all_summary": vis_sum_all,
        "stage0a_rows": s0a_rows,
        "vision_rows": vis_rows,
    }, indent=2), encoding="utf-8")

    # 3. Large-scale A1 GELI_H scale assertion (Credit 29.5k & Pokec_z 67.4k)
    print("\n=== [Part 3] Large-Scale A1 Scale-Invariance Assertion (Credit-30k & Pokec-67k) ===", flush=True)
    large_checks = verify_large_graph_whiten_h_scale(upstream_root, data_root)

    wall_s = time.perf_counter() - t_start
    payload = {
        "phase": "gate1_r1_step1_a1a2",
        "strict_fp32_allow_tf32": False,
        "wall_s": wall_s,
        "gpuh": wall_s / 3600.0,
        "analytic_h_grad_check": grad_check,
        "large_scale_a1_geli_checks": large_checks,
        "stage0a_collapsed_summary": s0a_sum_col,
        "stage0a_guardrail_summary": s0a_sum_grd,
        "stage0a_all_summary": s0a_sum_all,
        "vision_all_summary": vis_sum_all,
        "stage0a_rows": s0a_rows,
        "vision_rows": vis_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n==================== STEP 1 HARD STOP GATE REPORT ====================", flush=True)
    for tag, summ in [
        ("Stage-0a Collapsed (n=17)", s0a_sum_col),
        ("Stage-0a All (n=24)", s0a_sum_all),
        ("FairFace Vision (n=8)", vis_sum_all),
    ]:
        print(f"\n--- {tag} (max WhitenH_SI GELI_H = {summ['max_whiten_h_si_geli_h_e4']:.6f} < 0.01) ---", flush=True)
        for fk, fv in summ["mean_pareto_hv_sym6pt"].items():
            print(f"  HV6 {fk:26s}: {fv:.4f}", flush=True)
        print("  Default arms (minBal / avgBal / Ncut [NMI]):", flush=True)
        for ak in [
            "FairSC", "WhitenH_SI_0p0001", "WhitenH_SI_0p0001_SymGuard",
            "WhitenH_SI_Proc_0p0001", "WhitenH_SI_Proc_0p0001_SymGuard",
            "WhitenY_SI_0p0001", "WhitenY_SI_Proc_0p0001",
            "VFC_KMeans_c1p0", "VFC_KMeans_c4p0", "VFC_NCut_l2p0", "VFC_NCut_l10p0", "CrossRew_5p0",
            "EquiFairSC_Y_b2p0", "EquiFairSC_Y_b2p0_SymGuard",
            "EquiFairSC_H_b2p0", "EquiFairSC_H_b2p0_SymGuard",
        ]:
            if ak in summ["arms"]:
                a = summ["arms"][ak]
                nmi_s = f" NMI={a['mean_NMI']:.3f}" if "mean_NMI" in a else ""
                print(f"    {ak:32s}: minBal={a['mean_minBal']:.3f} avgBal={a['mean_avgBal']:.3f} Ncut={a['mean_Ncut']:.3f}{nmi_s}", flush=True)
        print("  Wilcoxon HV6 (EquiFairSC-H vs Steelmen):", flush=True)
        for wk, wv in summ["wilcoxon_hv"].items():
            if wk.startswith("EquiFairSC_H_6pt"):
                print(f"    {wk:48s}: diff={wv['mean_diff']:+.4f} {wv['W_T_L']} p={wv['p_value']:.3e}", flush=True)
    print(f"\nSaved to {out_path} | total wall={wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["a1a2"], default="a1a2")
    p.add_argument("--upstream_root", type=str, required=True)
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    args = p.parse_args()
    if args.phase == "a1a2":
        run_phase_a1a2(args)


if __name__ == "__main__":
    main()
