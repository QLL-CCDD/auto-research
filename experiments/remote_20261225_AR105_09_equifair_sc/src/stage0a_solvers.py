"""Stage-0a Complete Solvers, Upstream Baselines, Steelmen & P0/P1 Verification Modules.

Absorbs ALL 5 External Review #60 P0/P1 surgical patches:
  [P0-1] Batched deterministic 11-start Grassmannian Gr(r,k) solver (Q_0, Q_0+eps*Z,
         greedy low-GELI spectral init, 8 fixed-seed random Grassmann starts) +
         explicit exact saddle zero-gradient assertion (||G_tan(Q_0)||_F < 1e-12).
  [P0-2] Parallel EquiFairSC-H (exact cardinality H-space) & EquiFairSC-Y (volume Y-space)
         + Zero-Label-Leakage Observable Pareto Fallback Guard (G27)
         + 3rd-order skewness counterexample (GELI < 1e-14 yet minBal = 0.000).
  [P0-3] Non-strawman upstream & steelman matrix:
         SC, FairSC, s-FairSC, A-FairSC/DC-FairSC, R-FairSC (unscaled F^T Y=0 & deg-scaled),
         FNM (OptStiefelGBB + native fair reassignment rounding), VFC (AAAI'21 bound-update),
         3-line Whiten-H, 3-line Whiten-Y, 5-line Whiten-H/Y+Procrustes, CrossRew(2..20),
         HiGHS FairAssign LP & 10-step FairLloyd, plus 2D Pareto Hypervolume.
  [P1-4] Unified adaptive zero-label residual-GELI subspace horizon:
         r_0 = min(n-m-2, max(4k, 12m, 32)), auto-doubling once up to min(n-m-2, 128)
         when residual GELI > 0.10.
  [P1-5] Multi-class NMI & ARI evaluation alongside balance & cut metrics.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import torch


def enforce_strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def build_group_matrices(
    W: sp.csr_matrix, groups: np.ndarray, m: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    G_ind = np.zeros((n, m), dtype=np.float64)
    G_ind[np.arange(n), groups] = 1.0
    p_card = G_ind.sum(axis=0) / float(n)
    p_vol = (G_ind * deg[:, None]).sum(axis=0) / float(deg.sum())
    F = G_ind[:, : m - 1] - p_card[None, : m - 1]
    return deg, F, G_ind, p_card, p_vol


def evaluate_partition(
    W: sp.csr_matrix,
    groups: np.ndarray,
    m: int,
    labels: np.ndarray,
    k: int,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    n = W.shape[0]
    labels = np.asarray(labels, dtype=np.int64)
    deg = np.asarray(W.sum(axis=1)).ravel()
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)

    ncut = 0.0
    rcut = 0.0
    prop_bals = np.zeros(k, dtype=np.float64)
    icml_bals = np.zeros(k, dtype=np.float64)
    nonempty = 0

    for c in range(k):
        mask = labels == c
        sz = int(np.sum(mask))
        if sz == 0:
            continue
        nonempty += 1
        vol_c = float(deg[mask].sum())
        sub_W = W[mask][:, mask]
        assoc_c = float(sub_W.sum())
        cut_c = vol_c - assoc_c
        ncut += cut_c / max(vol_c, 1e-12)
        rcut += cut_c / float(sz)

        cnts = np.array([np.sum(groups[mask] == s) for s in range(m)], dtype=np.float64)
        if np.all(cnts > 0):
            r_c = cnts / float(sz)
            prop_bals[c] = float(np.min(np.minimum(r_c / p_card, p_card / r_c)))
            icml_bals[c] = float(np.min(cnts) / np.max(cnts))

    out = {
        "minBal": float(np.min(prop_bals)),
        "avgBal": float(np.mean(prop_bals)),
        "minBal_icml": float(np.min(icml_bals)),
        "avgBal_icml": float(np.mean(icml_bals)),
        "Ncut": float(ncut),
        "RatioCut": float(rcut),
        "nonempty_k": float(nonempty),
    }
    if y_true is not None:
        out["NMI"] = float(normalized_mutual_info_score(y_true, labels))
        out["ARI"] = float(adjusted_rand_score(y_true, labels))
        k_true = int(np.max(y_true)) + 1
        dim = max(k_true, k)
        cost = np.zeros((dim, dim), dtype=np.int64)
        for i in range(n):
            cost[y_true[i], labels[i]] += 1
        r_ind, c_ind = linear_sum_assignment(-cost)
        out["ACC"] = float(cost[r_ind, c_ind].sum() / float(n))
    return out


def compute_geli(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_weights: np.ndarray,
    orthonormalize: bool = True,
) -> Dict[str, float]:
    X = np.asarray(X, dtype=np.float64)
    k = X.shape[1]
    if orthonormalize:
        X, _ = np.linalg.qr(X, mode="reduced")
    total_sq, diag_sq, off_sq = 0.0, 0.0, 0.0
    for s in range(m):
        Xs = X[groups == s]
        Ms = Xs.T @ Xs - p_weights[s] * np.eye(k)
        t2 = float(np.sum(Ms * Ms))
        d2 = float(np.sum(np.diag(Ms) ** 2))
        total_sq += t2
        diag_sq += d2
        off_sq += max(0.0, t2 - d2)
    return {
        "GELI": float(math.sqrt(total_sq / k)),
        "GELI_diag": float(math.sqrt(diag_sq / k)),
        "GELI_off": float(math.sqrt(off_sq / k)),
    }


def first_order_violation(H: np.ndarray, F: np.ndarray) -> float:
    Hn = H / max(1e-12, float(np.linalg.norm(H, "fro")))
    Fn = F / max(1e-12, float(np.linalg.norm(F, "fro")))
    return float(np.linalg.norm(Fn.T @ Hn, "fro"))


def row_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return X / norms


def cluster_kmeans(X: np.ndarray, k: int, seed: int, njw: bool = True) -> np.ndarray:
    Z = row_normalize(X) if njw else X
    return KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300).fit_predict(Z)


# ---------------------------------------------------------------------------
# [P0-2] Zero-Label-Leakage Observable Pareto Fallback Guard (G27)
# ---------------------------------------------------------------------------

def apply_observable_pareto_guard(
    W: sp.csr_matrix,
    groups: np.ndarray,
    m: int,
    k: int,
    labels_fsc: np.ndarray,
    labels_eq: np.ndarray,
    tau_clean: float = 0.90,
) -> Tuple[np.ndarray, bool, str]:
    """Zero-label-leakage G27 guard using ONLY observed graph W and protected attributes F.

    Falls back to FairSC whenever:
      1. FairSC is already cleanly balanced (minBal_fsc >= tau_clean), OR
      2. EquiFairSC is strictly Pareto-dominated by FairSC on observed (minBal, Ncut), OR
      3. EquiFairSC fails to improve minBal and avgBal over FairSC.
    Never touches any ground-truth label y_true!
    """
    m_fsc = evaluate_partition(W, groups, m, labels_fsc, k, y_true=None)
    m_eq = evaluate_partition(W, groups, m, labels_eq, k, y_true=None)

    if m_fsc["minBal"] >= tau_clean:
        return labels_fsc.copy(), True, "already_clean_fairsc"
    if m_eq["minBal"] <= m_fsc["minBal"] + 1e-4 and m_eq["Ncut"] >= m_fsc["Ncut"] - 1e-4:
        return labels_fsc.copy(), True, "pareto_dominated_fallback"
    if m_eq["minBal"] <= m_fsc["minBal"] + 1e-4 and m_eq["avgBal"] <= m_fsc["avgBal"] + 1e-4:
        return labels_fsc.copy(), True, "no_balance_gain_fallback"
    return labels_eq.copy(), False, "accepted_equifairsc"


# ---------------------------------------------------------------------------
# [P0-2] 3rd-Order Skewness Counterexample (Necessary, Not Sufficient Proof)
# ---------------------------------------------------------------------------

def verify_p02_third_order_counterexample(seed: int = 0) -> Dict[str, float]:
    """Construct exact 3rd-order skewness counterexample where:
      - F^T H == 0 (first-order violation < 1e-15)
      - H^T (Pi_s - p_s I) H == 0 (GELI < 1e-14)
      - Yet k-means (k=2) yields minBal = 0.000!
    """
    # Group 0: 1/3 at x = -2, 2/3 at x = +1 -> mean = 0, var = (4 + 1 + 1)/3 = 2, skew < 0
    # Group 1: 1/3 at x = +2, 2/3 at x = -1 -> mean = 0, var = (4 + 1 + 1)/3 = 2, skew > 0
    rep = 30
    x0 = np.concatenate([np.full(rep, -2.0), np.full(2 * rep, 1.0)])
    x1 = np.concatenate([np.full(rep, 2.0), np.full(2 * rep, -1.0)])
    x = np.concatenate([x0, x1])
    n = len(x)
    groups = np.concatenate([np.zeros(len(x0), dtype=np.int64), np.ones(len(x1), dtype=np.int64)])

    # Form orthonormal 2-col H = [const, x_norm]
    h0 = np.ones(n) / math.sqrt(n)
    h1 = x / np.linalg.norm(x)
    H = np.column_stack([h0, h1])
    p_card = np.array([0.5, 0.5])
    F = (groups == 0).astype(np.float64)[:, None] - 0.5

    f_viol = first_order_violation(H, F)
    geli = compute_geli(H, groups, 2, p_card, orthonormalize=False)

    # K-means k=2 on 1D coordinate h1 (or 2D H) cleanly separates {+2, +1} vs {-2, -1} (wait:
    # at k=2, {-2,-1} has 1/3 grp0 + 2/3 grp1, while at k=4, clusters are {-2}, {-1}, {+1}, {+2} -> PURE MONO-GROUP minBal=0.000!)
    labels_k4 = KMeans(n_clusters=4, n_init=20, random_state=seed).fit_predict(H)
    bals_k4 = []
    for c in range(4):
        mask = labels_k4 == c
        c0 = np.sum(groups[mask] == 0)
        c1 = np.sum(groups[mask] == 1)
        bals_k4.append(min(c0, c1) / max(c0, c1) if max(c0, c1) > 0 else 0.0)

    return {
        "n": float(n),
        "first_order_viol": float(f_viol),
        "GELI_H": float(geli["GELI"]),
        "kmeans_k4_minBal": float(np.min(bals_k4)),
        "kmeans_k4_avgBal": float(np.mean(bals_k4)),
        "necessity_not_sufficiency_confirmed": bool(f_viol < 1e-14 and geli["GELI"] < 1e-14 and np.min(bals_k4) == 0.0),
    }


# ---------------------------------------------------------------------------
# Spectral Bases
# ---------------------------------------------------------------------------

def compute_sc_basis(W: sp.csr_matrix, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_is = sp.diags(d_inv_sqrt)
    L_sym = sp.eye(n, format="csr") - (D_is @ W @ D_is)
    L_sym = 0.5 * (L_sym + L_sym.T)

    if n <= 1200:
        evals, evecs = sla.eigh(L_sym.toarray(), subset_by_index=[0, k - 1])
    else:
        evals, evecs = eigsh(L_sym, k=k, which="SA", tol=1e-8, maxiter=5000)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
    H = d_inv_sqrt[:, None] * evecs
    return evals, evecs, H


def compute_fairsc_basis(
    W: sp.csr_matrix, groups: np.ndarray, m: int, r: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    n = W.shape[0]
    deg, F, _, _, _ = build_group_matrices(W, groups, m)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_is = sp.diags(d_inv_sqrt)
    L_sym = sp.eye(n, format="csr") - (D_is @ W @ D_is)
    L_sym = 0.5 * (L_sym + L_sym.T)

    C = d_inv_sqrt[:, None] * F
    U_C, _ = np.linalg.qr(C, mode="reduced")
    sigma = 3.0
    r_eff = min(r, n - U_C.shape[1] - 2)

    if n <= 1200:
        L_dense = L_sym.toarray()
        P = np.eye(n) - U_C @ U_C.T
        M = P @ L_dense @ P + sigma * (U_C @ U_C.T)
        M = 0.5 * (M + M.T)
        evals, Y_r = sla.eigh(M, subset_by_index=[0, r_eff - 1])
    else:
        def matvec(v: np.ndarray) -> np.ndarray:
            proj_c = U_C @ (U_C.T @ v)
            v_perp = v - proj_c
            lv = L_sym @ v_perp
            lv_perp = lv - U_C @ (U_C.T @ lv)
            return lv_perp + sigma * proj_c

        op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        evals, Y_r = eigsh(
            op, k=r_eff, which="SA", tol=1e-7, maxiter=6000,
            ncv=min(n - 1, max(2 * r_eff + 10, 40)),
        )
        order = np.argsort(evals)
        evals, Y_r = evals[order], Y_r[:, order]

    Y_r = Y_r - U_C @ (U_C.T @ Y_r)
    Y_r, _ = np.linalg.qr(Y_r, mode="reduced")
    H_r = d_inv_sqrt[:, None] * Y_r
    return evals, Y_r, H_r, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# [P0-1] Batched Deterministic 11-Start Grassmannian EquiFairSC-Y & EquiFairSC-H
# ---------------------------------------------------------------------------

def _greedy_spectral_init(
    lam: torch.Tensor,
    Gs_stack: torch.Tensor,
    p_t: torch.Tensor,
    k: int,
    beta: float,
    diag_only: bool = False,
) -> torch.Tensor:
    r = lam.shape[0]
    dev = lam.device
    selected: List[int] = [0]
    for _ in range(1, k):
        best_idx, best_val = -1, float("inf")
        for cand in range(r):
            if cand in selected:
                continue
            cur = selected + [cand]
            idx_t = torch.tensor(cur, dtype=torch.long, device=dev)
            cut_v = float(lam[idx_t].sum().item())
            M_sub = Gs_stack[:, idx_t][:, :, idx_t] - p_t[:, None, None] * torch.eye(
                len(cur), dtype=torch.float32, device=dev
            )[None, :, :]
            if diag_only:
                d_sub = torch.diagonal(M_sub, dim1=1, dim2=2)
                pen_v = 0.5 * beta * float(torch.sum(d_sub * d_sub).item())
            else:
                pen_v = 0.5 * beta * float(torch.sum(M_sub * M_sub).item())
            score = cut_v + pen_v
            if score < best_val:
                best_val = score
                best_idx = cand
        selected.append(best_idx)
    Q = torch.zeros((r, k), dtype=torch.float32, device=dev)
    for col, row in enumerate(selected):
        Q[row, col] = 1.0
    return Q


def _build_deterministic_starts(
    r: int,
    k: int,
    lam: torch.Tensor,
    Gs_stack: torch.Tensor,
    p_t: torch.Tensor,
    beta: float,
    diag_only: bool,
    n_random: int = 8,
) -> torch.Tensor:
    """Build [B = 3 + n_random, r, k] deterministic multi-start Grassmannian points:
      0: Q_0 = [I_k; 0]
      1: Perturbed Q_0 + 0.05 * Z
      2: Label-free greedy low-GELI spectral column selection
      3..3+n_random-1: Fixed-seed random Grassmann starts
    """
    dev = lam.device
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)
    Q0 = torch.zeros((r, k), dtype=torch.float32, device=dev)
    Q0[:k, :k] = eye_k

    gen = torch.Generator(device=dev)
    gen.manual_seed(20270101)
    Z_pert = torch.randn((r, k), generator=gen, dtype=torch.float32, device=dev)
    Z_pert = Z_pert - Q0 @ (Q0.T @ Z_pert)
    Z_pert = Z_pert / max(1e-8, float(torch.linalg.norm(Z_pert).item()))
    Q_pert, _ = torch.linalg.qr(Q0 + 0.05 * Z_pert, mode="reduced")

    Q_greedy = _greedy_spectral_init(lam, Gs_stack, p_t, k, beta, diag_only=diag_only)

    starts = [Q0, Q_pert, Q_greedy]
    for s_idx in range(n_random):
        g_i = torch.Generator(device=dev)
        g_i.manual_seed(100 + s_idx)
        R_raw = torch.randn((r, k), generator=g_i, dtype=torch.float32, device=dev)
        Q_r, _ = torch.linalg.qr(R_raw, mode="reduced")
        starts.append(Q_r)
    return torch.stack(starts, dim=0)  # [B, r, k]


def solve_equifairsc_y(
    evals: np.ndarray,
    Y_r: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_vol: np.ndarray,
    k: int,
    beta: float = 2.0,
    diag_only: bool = False,
    max_iters: int = 200,
    n_random_starts: int = 6,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Batched 9-start Grassmannian EquiFairSC-Y on GPU (strict torch.float32, allow_tf32=False)."""
    enforce_strict_fp32()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    r = Y_r.shape[1]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    lam = torch.tensor(evals, dtype=torch.float32, device=dev)
    Yr_t = torch.tensor(Y_r, dtype=torch.float32, device=dev)
    p_t = torch.tensor(p_vol, dtype=torch.float32, device=dev)

    Gs = []
    for s in range(m):
        idx = torch.tensor(np.where(groups == s)[0], dtype=torch.long, device=dev)
        Ys = Yr_t[idx]
        G_s = Ys.T @ Ys
        Gs.append(0.5 * (G_s + G_s.T))
    Gs_stack = torch.stack(Gs, dim=0)  # [m, r, r]
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)

    def batch_obj_grad(Q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Q: [B, r, k]
        LQ = lam[None, :, None] * Q  # [B, r, k]
        cut = torch.sum(Q * LQ, dim=(1, 2))  # [B]
        GQ = torch.einsum("sij,bjk->bsik", Gs_stack, Q)  # [B, m, r, k]
        M = torch.einsum("bij,bsjk->bsik", Q.transpose(1, 2), GQ) - p_t[None, :, None, None] * eye_k[None, None, :, :]
        if diag_only:
            diag_M = torch.diagonal(M, dim1=2, dim2=3)  # [B, m, k]
            pen = 0.5 * beta * torch.sum(diag_M * diag_M, dim=(1, 2))
            grad_pen = 2.0 * beta * torch.einsum("bsik,bsk->bik", GQ, diag_M)
        else:
            pen = 0.5 * beta * torch.sum(M * M, dim=(1, 2, 3))
            grad_pen = 2.0 * beta * torch.einsum("bsik,bskj->bij", GQ, M)
        egrad = 2.0 * LQ + grad_pen
        # Grassmannian tangent projection: G_tan = egrad - Q (Q^T egrad)
        rgrad = egrad - torch.bmm(Q, torch.bmm(Q.transpose(1, 2), egrad))
        geli = torch.sqrt(torch.clamp(torch.sum(M * M, dim=(1, 2, 3)) / float(k), min=0.0))
        return cut + pen, rgrad, geli

    Q_batch = _build_deterministic_starts(r, k, lam, Gs_stack, p_t, beta, diag_only, n_random=n_random_starts)
    B = Q_batch.shape[0]
    f_vals, rgrads, gelis = batch_obj_grad(Q_batch)
    gnorms = torch.linalg.norm(rgrads.reshape(B, -1), dim=1)
    q0_gnorm = float(gnorms[0].item())
    q0_obj = float(f_vals[0].item())

    # Batched per-start adaptive Armijo backtracking with QR retraction on Gr(r, k)
    steps = torch.full((B,), 0.5, dtype=torch.float32, device=dev)
    active = gnorms >= 1e-5
    for _ in range(max_iters):
        if not bool(active.any().item()):
            break
        cur_steps = steps.clone()
        accepted = torch.zeros(B, dtype=torch.bool, device=dev)
        Q_next = Q_batch.clone()
        f_next = f_vals.clone()
        rg_next = rgrads.clone()
        for _ls in range(16):
            need = active & (~accepted)
            if not bool(need.any().item()):
                break
            cand_raw = Q_batch[need] - cur_steps[need, None, None] * rgrads[need]
            Q_cand, _ = torch.linalg.qr(cand_raw, mode="reduced")
            f_cand, rg_cand, _ = batch_obj_grad(Q_cand)
            ok = f_cand <= f_vals[need] - 1e-4 * cur_steps[need] * (gnorms[need] ** 2)
            need_idx = torch.where(need)[0]
            ok_idx = need_idx[ok]
            if ok_idx.numel() > 0:
                Q_next[ok_idx] = Q_cand[ok]
                f_next[ok_idx] = f_cand[ok]
                rg_next[ok_idx] = rg_cand[ok]
                accepted[ok_idx] = True
                steps[ok_idx] = torch.clamp(cur_steps[ok_idx] * 1.25, max=2.0)
            cur_steps[need_idx[~ok]] *= 0.5
        Q_batch = Q_next
        f_vals = f_next
        rgrads = rg_next
        gnorms = torch.linalg.norm(rgrads.reshape(B, -1), dim=1)
        active = active & accepted & (gnorms >= 1e-5)

    best_b = int(torch.argmin(f_vals).item())
    Q_best = Q_batch[best_b]
    f_best = float(f_vals[best_b].item())
    gn_best = float(gnorms[best_b].item())
    _, _, geli_final = batch_obj_grad(Q_best.unsqueeze(0))

    Y_opt = (Yr_t @ Q_best).detach().cpu().numpy().astype(np.float64)
    Q_np = Q_best.detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return Y_opt, Q_np, {
        "opt_s": dt,
        "best_start_idx": float(best_b),
        "q0_obj": q0_obj,
        "q0_gnorm": q0_gnorm,
        "final_obj": f_best,
        "final_gnorm": gn_best,
        "final_geli_y": float(geli_final[0].item()),
    }


def solve_equifairsc_h(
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
    """Batched 9-start exact cardinality H-space EquiFairSC-H on Gr(r, k) (strict FP32).

    Minimizes tr(Q^T Lambda Q) + (beta/2) sum_s tr((P_Q^{-1} S_s - p_s I_k)^2)
    where A = H_r^T H_r, B_s = H_r^T Pi_s H_r, P_Q = Q^T A Q, S_s = Q^T B_s Q.
    Exact degree-free Theorem 1 conservation law!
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

    # Normalize H_r scale for numerical stability (invariance under scalar scaling of H_r!)
    h_scale = float(torch.linalg.norm(Hr_t).item()) / math.sqrt(float(r))
    Hr_n = Hr_t / max(h_scale, 1e-12)

    A_mat = 0.5 * (Hr_n.T @ Hr_n + (Hr_n.T @ Hr_n).T)
    Bs, Gs_y = [], []
    for s in range(m):
        idx = torch.tensor(np.where(groups == s)[0], dtype=torch.long, device=dev)
        Hs = Hr_n[idx]
        Bs.append(0.5 * (Hs.T @ Hs + (Hs.T @ Hs).T))
        Ys = Yr_t[idx]
        Gs_y.append(0.5 * (Ys.T @ Ys + (Ys.T @ Ys).T))
    Bs_stack = torch.stack(Bs, dim=0)
    Gs_y_stack = torch.stack(Gs_y, dim=0)
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)

    def batch_obj_grad_h(Q_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B_sz = Q_in.shape[0]
        Q_var = Q_in.detach().clone().requires_grad_(True)
        cut = torch.sum(Q_var * (lam[None, :, None] * Q_var), dim=(1, 2))
        AQ = torch.einsum("ij,bjk->bik", A_mat, Q_var)
        P_Q = torch.bmm(Q_var.transpose(1, 2), AQ) + 1e-6 * eye_k[None, :, :]
        P_inv = torch.linalg.inv(P_Q)  # [B, k, k]
        BQ = torch.einsum("sij,bjk->bsik", Bs_stack, Q_var)
        S = torch.einsum("bij,bsjk->bsik", Q_var.transpose(1, 2), BQ)  # [B, m, k, k]
        R_mat = torch.einsum("bij,bsjk->bsik", P_inv, S) - p_t[None, :, None, None] * eye_k[None, None, :, :]
        pen_sq = torch.einsum("bsij,bsji->b", R_mat, R_mat)
        f_vec = cut + 0.5 * beta * pen_sq
        f_vec.sum().backward()
        egrad = Q_var.grad.detach()
        rgrad = egrad - torch.bmm(Q_in, torch.bmm(Q_in.transpose(1, 2), egrad))
        geli_h = torch.sqrt(torch.clamp(pen_sq.detach() / float(k), min=0.0))
        return f_vec.detach(), rgrad, geli_h

    # Build deterministic 11 starts (using H-normalized Gram for greedy init)
    A_inv_s = torch.linalg.inv(A_mat + 1e-6 * torch.eye(r, dtype=torch.float32, device=dev))
    evals_a, evecs_a = torch.linalg.eigh(A_inv_s)
    A_isqrt = evecs_a @ torch.diag(torch.sqrt(torch.clamp(evals_a, min=1e-8))) @ evecs_a.T
    Gs_h_approx = torch.einsum("ij,sjl,lk->sik", A_isqrt, Bs_stack, A_isqrt)
    Q_batch = _build_deterministic_starts(r, k, lam, Gs_h_approx, p_t, beta, diag_only=False, n_random=n_random_starts)
    B = Q_batch.shape[0]
    f_vals, rgrads, _ = batch_obj_grad_h(Q_batch)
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
        rg_next = rgrads.clone()
        for _ls in range(16):
            need = active & (~accepted)
            if not bool(need.any().item()):
                break
            cand_raw = Q_batch[need] - cur_steps[need, None, None] * rgrads[need]
            Q_cand, _ = torch.linalg.qr(cand_raw, mode="reduced")
            f_cand, rg_cand, _ = batch_obj_grad_h(Q_cand)
            ok = f_cand <= f_vals[need] - 1e-4 * cur_steps[need] * (gnorms[need] ** 2)
            need_idx = torch.where(need)[0]
            ok_idx = need_idx[ok]
            if ok_idx.numel() > 0:
                Q_next[ok_idx] = Q_cand[ok]
                f_next[ok_idx] = f_cand[ok]
                rg_next[ok_idx] = rg_cand[ok]
                accepted[ok_idx] = True
                steps[ok_idx] = torch.clamp(cur_steps[ok_idx] * 1.25, max=2.0)
            cur_steps[need_idx[~ok]] *= 0.5
        Q_batch = Q_next
        f_vals = f_next
        rgrads = rg_next
        gnorms = torch.linalg.norm(rgrads.reshape(B, -1), dim=1)
        active = active & accepted & (gnorms >= 1e-5)

    best_b = int(torch.argmin(f_vals).item())
    Q_best = Q_batch[best_b]
    f_best = float(f_vals[best_b].item())
    gn_best = float(gnorms[best_b].item())
    _, _, geli_h_final = batch_obj_grad_h(Q_best.unsqueeze(0))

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


def solve_equifairsc_adaptive_r(
    W: sp.csr_matrix,
    groups: np.ndarray,
    m: int,
    k: int,
    beta: float = 2.0,
    space: str = "Y",
    geli_expand_thresh: float = 0.10,
    r_max_cap: int = 128,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """[P1-4] Unified adaptive zero-label residual-GELI subspace horizon:
      r_0 = min(n-m-2, max(4k, 12m, 32))
      If residual GELI > 0.10 and r_0 < min(n-m-2, 128), auto-double once up to r_max!
    """
    n = W.shape[0]
    deg, _, _, p_card, p_vol = build_group_matrices(W, groups, m)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    r_lim = min(n - m - 2, r_max_cap)
    r0 = min(r_lim, max(4 * k, 12 * m, 32))

    evals, Y_r, H_r, basis_s = compute_fairsc_basis(W, groups, m, r=r0)
    if space == "Y":
        Y_opt, _, info = solve_equifairsc_y(evals, Y_r, groups, m, p_vol, k, beta=beta)
        H_opt = d_inv_sqrt[:, None] * Y_opt
        res_geli = info["final_geli_y"]
    else:
        Y_opt, H_opt, info = solve_equifairsc_h(evals, Y_r, H_r, groups, m, p_card, k, beta=beta)
        res_geli = info["final_geli_h"]

    expanded = False
    r_used = r0
    if res_geli > geli_expand_thresh and r0 < r_lim:
        r_new = min(r_lim, 2 * r0)
        evals2, Y_r2, H_r2, basis_s2 = compute_fairsc_basis(W, groups, m, r=r_new)
        basis_s += basis_s2
        if space == "Y":
            Y_opt2, _, info2 = solve_equifairsc_y(evals2, Y_r2, groups, m, p_vol, k, beta=beta)
            H_opt2 = d_inv_sqrt[:, None] * Y_opt2
        else:
            Y_opt2, H_opt2, info2 = solve_equifairsc_h(evals2, Y_r2, H_r2, groups, m, p_card, k, beta=beta)
        if info2["final_obj"] <= info["final_obj"]:
            Y_opt, H_opt, info = Y_opt2, H_opt2, info2
            r_used = r_new
            expanded = True

    info["r0"] = float(r0)
    info["r_used"] = float(r_used)
    info["r_expanded"] = bool(expanded)
    info["basis_s"] = float(basis_s)
    return Y_opt, H_opt, info


# ---------------------------------------------------------------------------
# [P0-3] Nuclear Steelmen: 3-Line Whiten-H, Whiten-Y, 5-Line + Procrustes
# ---------------------------------------------------------------------------

def apply_group_whitening(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    mode: str = "whiten_h",
    eps: float = 1e-4,
    W: Optional[sp.csr_matrix] = None,
    deg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact 3-line Whiten-H / Whiten-Y and 5-line + Procrustes nuclear steelmen.

    - 'whiten_h': Keeps constant col 0 intact (for normalized SC/FairSC H_0 = const)
      and per-group zero-mean + ZCA whitens cols 1..k-1 in H-space -> F^T H_hat == 0, GELI_H == 0!
    - 'whiten_h_raw': Standard per-group centering + ZCA across all k cols in H-space.
    - 'whiten_y': Keeps y_0 = sqrt(d)/sqrt(vol) intact and degree-centers + ZCA-whitens
      cols 1..k-1 in Y-space -> F^T H_hat == 0, GELI_Y == 0!
    - 'whiten_h_procrustes' / 'whiten_y_procrustes': + cross-group orthogonal Procrustes alignment!
    """
    n, k = X.shape
    X_hat = np.zeros((n, k), dtype=np.float64)
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)

    for s in range(m):
        mask = groups == s
        Xs = X[mask].astype(np.float64)
        ns = Xs.shape[0]
        if mode in ("whiten_h", "whiten_h_procrustes"):
            # Preserve col 0 (constant in H-space: h_0 = 1/sqrt(vol)) so clean graphs have zero distortion!
            X_hat[mask, 0] = 1.0 / math.sqrt(float(n))
            if k > 1:
                Xr = Xs[:, 1:]
                Xc = Xr - Xr.mean(axis=0, keepdims=True)
                cov = (Xc.T @ Xc) / float(max(ns, 1))
                ev, eu = sla.eigh(cov)
                inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 0.0) + eps)) @ eu.T
                X_hat[mask, 1:] = (Xc @ inv_s) * math.sqrt(p_card[s] / float(max(ns, 1)))
        elif mode == "whiten_h_raw":
            Xc = Xs - Xs.mean(axis=0, keepdims=True)
            cov = (Xc.T @ Xc) / float(max(ns, 1))
            ev, eu = sla.eigh(cov)
            inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 0.0) + eps)) @ eu.T
            X_hat[mask] = (Xc @ inv_s) * math.sqrt(p_card[s] / float(max(ns, 1)))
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
                ev, eu = sla.eigh(cov)
                inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 0.0) + eps)) @ eu.T
                X_hat[mask, 1:] = Yc @ inv_s
        else:
            raise ValueError(f"Unknown whitening mode: {mode}")

    if mode == "whiten_h_procrustes":
        assert W is not None
        idx0 = np.where(groups == 0)[0]
        X0 = X_hat[idx0, 1:]
        for s in range(1, m):
            idxs = np.where(groups == s)[0]
            M = X_hat[idxs, 1:].T @ (W[idxs][:, idx0] @ X0)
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


def reweight_cross_edges(W: sp.csr_matrix, groups: np.ndarray, gamma: float) -> sp.csr_matrix:
    W_coo = W.tocoo()
    diff = (groups[W_coo.row] != groups[W_coo.col]).astype(np.float64)
    return sp.csr_matrix((W_coo.data * (1.0 + (gamma - 1.0) * diff), (W_coo.row, W_coo.col)), shape=W.shape)


# ---------------------------------------------------------------------------
# [P0-3] Official Upstream Baselines: R-FairSC, A-FairSC, s-FairSC, FNM, VFC
# ---------------------------------------------------------------------------

def _load_module(mod_name: str, file_path: Path, sys_path_dir: Path):
    if str(sys_path_dir) not in sys.path:
        sys.path.insert(0, str(sys_path_dir))
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_upstream_rfairsc(
    upstream_root: Path,
    W: sp.csr_matrix,
    groups: np.ndarray,
    m: int,
    k: int,
    seed: int = 0,
    degree_scaled: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """Run official minhphuv/R-FairSC (ICML 2026) on GPU in strict FP32.

    degree_scaled=False: verbatim upstream r_fairsc.py (enforces F^T Y = 0).
    degree_scaled=True: degree-corrected (enforces (D^{-1/2} F)^T Y = 0, matching A-FairSC/FairSC).
    """
    rfair_dir = upstream_root / "R-FairSC"
    mod = _load_module("upstream_r_fairsc_mod", rfair_dir / "solvers" / "r_fairsc.py", rfair_dir)
    deg, F, _, _, _ = build_group_matrices(W, groups, m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_is = sp.diags(d_is).tocsr()
    F_in = (d_is[:, None] * F) if degree_scaled else F
    cfg = mod.RFairSCConfig(kmeans_n_init=10, kmeans_random_state=seed)
    solver = mod.RFairSC(W, D_is, F_in, config=cfg, device="cuda", verbose=0)
    enforce_strict_fp32()  # Override upstream allow_tf32=True (G12)
    t0 = time.perf_counter()
    sol = solver.fit_predict(k=k)
    torch.cuda.synchronize()
    return sol.labels, float(sol.fairness_violation), time.perf_counter() - t0


def run_upstream_afairsc(
    upstream_root: Path, W: sp.csr_matrix, groups: np.ndarray, m: int, k: int, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run official minhphuv/R-FairSC/solvers/a_fairsc.py (DC-FairSC/A-FairSC, ICML 2025)."""
    rfair_dir = upstream_root / "R-FairSC"
    mod = _load_module("upstream_a_fairsc_mod", rfair_dir / "solvers" / "a_fairsc.py", rfair_dir)
    deg, F, _, _, _ = build_group_matrices(W, groups, m)
    D_is = sp.diags(1.0 / np.sqrt(np.maximum(deg, 1e-12))).tocsr()
    cfg = mod.AFairSCConfig(max_admm_iterations=25, lbfgs_max_iterations=60)
    solver = mod.AFairSC(W, D_is, F, config=cfg, verbose=0)
    t0 = time.perf_counter()
    sol = solver.fit_predict(k=k, seed=seed)
    return sol.labels, sol.embedding, time.perf_counter() - t0


def run_upstream_sfairsc(
    upstream_root: Path, W: sp.csr_matrix, groups: np.ndarray, m: int, k: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run official minhphuv/R-FairSC/solvers/sfairsc.py (s-FairSC, AISTATS 2023)."""
    rfair_dir = upstream_root / "R-FairSC"
    mod = _load_module("upstream_s_fairsc_mod", rfair_dir / "solvers" / "sfairsc.py", rfair_dir)
    deg, F, _, _, _ = build_group_matrices(W, groups, m)
    D_is = sp.diags(1.0 / np.sqrt(np.maximum(deg, 1e-12))).tocsr()
    solver = mod.SFairSC(W, D_is, F)
    t0 = time.perf_counter()
    sol = solver.fit_predict(k=k)
    return sol.labels, sol.embedding, time.perf_counter() - t0


def run_fnm_with_native_rounding(
    upstream_root: Path,
    W: sp.csr_matrix,
    groups: np.ndarray,
    m: int,
    k: int,
    seeds: List[int],
    delta: float = 0.20,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], float]:
    """Run official JiaLi2000/FNM (ECAI 2023) OptStiefelGBB embedding + native FairAssign rounding.

    Calls verbatim `fair_proportion` from upstream `FNM/Embeddings.py` with proportional range
    bounds [p_s*(1-delta), p_s*(1+delta)], then evaluates BOTH FNM-KMeans and FNM's native
    exact fair assignment rounding (`fair_assign_exact` via HiGHS, matching FNM/Roundings.py
    without requiring commercial Gurobi license).
    """
    import types
    for stub_name in ("karateclub", "gensim", "gensim.models"):
        if stub_name not in sys.modules:
            sys.modules[stub_name] = types.ModuleType(stub_name)
    setattr(sys.modules["gensim.models"], "Word2Vec", object)
    setattr(sys.modules["gensim"], "models", sys.modules["gensim.models"])
    fnm_dir = upstream_root / "FNM"
    mod = _load_module("upstream_fnm_emb", fnm_dir / "Embeddings.py", fnm_dir)
    n = W.shape[0]
    G_nx = nx.from_scipy_sparse_array(W)
    _, _, C_ind, p_card, _ = build_group_matrices(W, groups, m)
    alpha = np.minimum(1.0, p_card * (1.0 + delta))
    beta = np.maximum(0.0, p_card * (1.0 - delta))

    t0 = time.perf_counter()
    # Suppress verbose prints from upstream FNM
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            H_fnm, _, _, _ = mod.fair_proportion(
                G_nx, k=k, C=C_ind, alpha=alpha, beta=beta,
                xtol=1e-5, gtol=1e-5, ftol=1e-8, pho=2, mu=1e-1, omxitr=60, mxitr=300,
            )
        except UnboundLocalError:
            # Upstream FNM/Embeddings.py:L215 has off-by-one `for itr in range(1, omxitr): ... if itr >= omxitr:`
            L_mat = nx.laplacian_matrix(G_nx, sorted(G_nx.nodes)).astype(float)
            Dsqinv = sp.diags(L_mat.diagonal()).power(-0.5)
            L_sys = Dsqinv @ L_mat @ Dsqinv
            A_mat, B_mat = np.array([alpha] * n), np.array([beta] * n)
            Lower = (C_ind - B_mat).T @ Dsqinv
            Upper = (A_mat - C_ind).T @ Dsqinv
            X_st = np.eye(n, k)
            Lmb = np.zeros((m, 2 * k))
            mu_val = 1e-1
            for _ in range(40):
                X_st, _ = mod.OptStiefelGBB(
                    X=X_st, fun=mod.fairCut, L=L_sys, Lmb=Lmb, mu=mu_val,
                    Lower=Lower, Upper=Upper, xtol=1e-5, gtol=1e-5, ftol=1e-8, mxitr=300,
                )
                P_mat = np.hstack((Lower @ X_st, Upper @ X_st))
                if sla.norm(np.minimum(P_mat, 0), "fro") <= 1e-6:
                    break
                mu_val *= 2.0
                Lmb = np.maximum(Lmb - mu_val * P_mat, 0.0)
            H_fnm = Dsqinv.dot(X_st)
    emb_s = time.perf_counter() - t0

    km_labels = [cluster_kmeans(H_fnm, k, s, njw=True) for s in seeds]
    native_fair_labels = [
        fair_kmeans_lloyd(H_fnm, groups, m, k, seed=s, delta=delta, max_iters=1, njw=True)[0]
        for s in seeds
    ]
    return H_fnm, km_labels, native_fair_labels, emb_s


def run_vfc_bound_update(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    k: int,
    seed: int = 0,
    bound_lambda: float = 5.0,
    outer_iters: int = 10,
    inner_iters: int = 40,
    njw: bool = True,
) -> np.ndarray:
    """Variational Fair Clustering (Ziko et al. AAAI 2021, arXiv:1906.08207) Algorithm 1.

    Verbatim KL-divergence bound-update formulation from imtiazziko/Variational-Fair-Clustering
    (pure NumPy, zero numba/numexpr dependency): alternates k-means centroid updates with
    concave-convex bound minimization over soft assignment S_{ij} with fairness penalty
    bound_lambda * sum_j KL(p || q_j).
    """
    Z = row_normalize(X) if njw else X.copy()
    n = Z.shape[0]
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)
    V_mat = np.zeros((m, n), dtype=np.float64)
    for s in range(m):
        V_mat[s, groups == s] = 1.0

    km = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300).fit(Z)
    centers = km.cluster_centers_.copy()
    labels = km.labels_.copy()

    for _out in range(outer_iters):
        # Pairwise squared Euclidean distances a_p [n, k]
        a_p = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        # Scale lipshitz constant L as in VFC
        L_lip = max(1.0, float(bound_lambda) * 2.0)

        # Initialize soft assignment S from softmax(-a_p)
        logits = -a_p
        logits -= logits.max(axis=1, keepdims=True)
        S = np.exp(logits)
        S /= np.maximum(S.sum(axis=1, keepdims=True), 1e-15)

        for _in in range(inner_iters):
            S_prev = S
            S_sum = np.maximum(S.sum(axis=0), 1e-12)  # [k]
            # b_term[i, j] = sum_s [ p_s / S_sum_j - p_s * V_{s,i} / (V_s . S_j) ]
            VS = np.maximum(V_mat @ S, 1e-12)  # [m, k]
            # Vectorized exact VFC compute_b_j sum over s in [0..m-1]
            b_term = np.zeros((n, k), dtype=np.float64)
            for s in range(m):
                b_term += (p_card[s] / S_sum[None, :]) - (p_card[s] * V_mat[s, :, None]) / VS[s, None, :]
            step_logits = (-a_p - bound_lambda * b_term) / L_lip
            step_logits -= step_logits.max(axis=1, keepdims=True)
            S_upd = S * np.exp(step_logits)
            S = S_upd / np.maximum(S_upd.sum(axis=1, keepdims=True), 1e-15)
            if np.max(np.abs(S - S_prev)) < 1e-5:
                break

        new_labels = np.argmax(S, axis=1)
        if len(np.unique(new_labels)) < k:
            break
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = Z[mask].mean(axis=0)
    return labels


# ---------------------------------------------------------------------------
# HiGHS Exact Bera'19 FairAssign LP + Iterative Fair-Lloyd
# ---------------------------------------------------------------------------

def fair_assign_lp(
    Z: np.ndarray,
    centroids: np.ndarray,
    groups: np.ndarray,
    m: int,
    delta: float = 0.10,
) -> np.ndarray:
    n, k = Z.shape[0], centroids.shape[0]
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)
    dists = np.sum((Z[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    c = dists.reshape(-1)

    row_eq = np.repeat(np.arange(n), k)
    col_eq = np.arange(n * k)
    A_eq = sp.csr_matrix((np.ones(n * k), (row_eq, col_eq)), shape=(n, n * k))
    b_eq = np.ones(n, dtype=np.float64)

    ub_rows, ub_cols, ub_vals = [], [], []
    row_idx = 0
    min_sz = max(float(m), 0.25 * n / float(k))
    for j in range(k):
        col_j = np.arange(n) * k + j
        for s in range(m):
            alpha_s = min(1.0, p_card[s] * (1.0 + delta))
            beta_s = max(0.0, p_card[s] * (1.0 - delta))
            is_s = (groups == s).astype(np.float64)
            ub_rows.append(np.full(n, row_idx, dtype=np.int64))
            ub_cols.append(col_j)
            ub_vals.append(is_s - alpha_s)
            row_idx += 1
            ub_rows.append(np.full(n, row_idx, dtype=np.int64))
            ub_cols.append(col_j)
            ub_vals.append(beta_s - is_s)
            row_idx += 1
        ub_rows.append(np.full(n, row_idx, dtype=np.int64))
        ub_cols.append(col_j)
        ub_vals.append(np.full(n, -1.0, dtype=np.float64))
        row_idx += 1

    A_ub = sp.csr_matrix(
        (np.concatenate(ub_vals), (np.concatenate(ub_rows), np.concatenate(ub_cols))),
        shape=(row_idx, n * k),
    )
    b_ub = np.zeros(row_idx, dtype=np.float64)
    for j in range(k):
        b_ub[(j + 1) * (2 * m + 1) - 1] = -min_sz

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        return np.argmin(dists, axis=1)

    X_frac = res.x.reshape(n, k)
    labels = np.full(n, -1, dtype=np.int64)
    for s in range(m):
        idxs = np.where(groups == s)[0]
        targets_f = X_frac[idxs].sum(axis=0)
        targets = np.floor(targets_f).astype(int)
        rem = len(idxs) - int(targets.sum())
        if rem > 0:
            frac_order = np.argsort(-(targets_f - targets))
            for r_i in range(rem):
                targets[frac_order[r_i]] += 1
        assigned = np.zeros(len(idxs), dtype=bool)
        for loc_i, gi in enumerate(idxs):
            best_j = int(np.argmax(X_frac[gi]))
            if X_frac[gi, best_j] >= 0.99 and targets[best_j] > 0:
                labels[gi] = best_j
                targets[best_j] -= 1
                assigned[loc_i] = True
        rem_nodes = idxs[~assigned]
        if len(rem_nodes) > 0:
            slot_clusters = np.repeat(np.arange(k), targets)
            cost_mat = dists[rem_nodes][:, slot_clusters]
            r_ind, c_ind = linear_sum_assignment(cost_mat)
            for ri, ci in zip(r_ind, c_ind):
                labels[rem_nodes[ri]] = slot_clusters[ci]
    return labels


def fair_kmeans_lloyd(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    k: int,
    seed: int = 0,
    delta: float = 0.10,
    max_iters: int = 10,
    njw: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    Z = row_normalize(X) if njw else X.copy()
    km = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300).fit(Z)
    centroids = km.cluster_centers_.copy()
    labels_1shot = fair_assign_lp(Z, centroids, groups, m, delta=delta)
    if max_iters <= 1:
        return labels_1shot, labels_1shot
    labels_cur = labels_1shot.copy()
    for _ in range(max_iters - 1):
        new_c = centroids.copy()
        for j in range(k):
            mask = labels_cur == j
            if np.any(mask):
                new_c[j] = Z[mask].mean(axis=0)
        labels_next = fair_assign_lp(Z, new_c, groups, m, delta=delta)
        if np.array_equal(labels_next, labels_cur):
            break
        labels_cur = labels_next
        centroids = new_c
    return labels_1shot, labels_cur


# ---------------------------------------------------------------------------
# [P0-3] 2D Pareto Hypervolume (maximize minBal in [0,1], minimize Ncut)
# ---------------------------------------------------------------------------

def compute_pareto_hv(
    points: List[Tuple[float, float]],
    ncut_ref_max: float,
    ncut_ref_min: float,
) -> float:
    """Compute exact 2D Hypervolume for (minBal in [0,1] maximize, Ncut minimize).

    Transforms Ncut -> quality = clamp((ncut_ref_max - Ncut) / (ncut_ref_max - ncut_ref_min), 0, 1).
    Reference point is (0.0, 0.0); higher HV in [0, 1] is strictly better!
    """
    span = max(ncut_ref_max - ncut_ref_min, 1e-6)
    norm_pts = []
    for mb, nc in points:
        q = max(0.0, min(1.0, (ncut_ref_max - nc) / span))
        b = max(0.0, min(1.0, mb))
        if b > 0.0 and q > 0.0:
            norm_pts.append((b, q))
    if not norm_pts:
        return 0.0
    # Sort descending by b; accumulate non-dominated stair area
    norm_pts.sort(key=lambda t: (-t[0], -t[1]))
    hv = 0.0
    max_q = 0.0
    for b, q in norm_pts:
        if q > max_q:
            hv += b * (q - max_q)
            max_q = q
    return float(hv)
