"""Core metrics, spectral bases, EquiFairSC Grassmannian solver, and nuclear steelmen.

Strict FP32 discipline (G12):
  - All PyTorch GPU computations run in strict torch.float32 with allow_tf32=False.
  - Sparse outer eigensolves (scipy.sparse.linalg.eigsh / dense eigh) run in FP64
    identically for every method sharing the nullspace basis Y_r, and are logged.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
import torch


def enforce_strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def build_group_matrices(
    W: sp.csr_matrix, groups: np.ndarray, m: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (deg, F_centered [n, m-1], G_ind [n, m], p_card [m], p_vol [m])."""
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    G_ind = np.zeros((n, m), dtype=np.float64)
    G_ind[np.arange(n), groups] = 1.0
    p_card = G_ind.sum(axis=0) / float(n)
    p_vol = (G_ind * deg[:, None]).sum(axis=0) / float(deg.sum())
    F = G_ind[:, : m - 1] - p_card[None, : m - 1]
    return deg, F, G_ind, p_card, p_vol


# ---------------------------------------------------------------------------
# Evaluation metrics (both NIPS proportional balance and ICML min/max balance)
# ---------------------------------------------------------------------------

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

    # Ncut and RatioCut
    ncut = 0.0
    rcut = 0.0
    prop_bals = np.zeros(k, dtype=np.float64)
    icml_bals = np.zeros(k, dtype=np.float64)
    nonempty = 0

    for c in range(k):
        mask = labels == c
        sz = int(np.sum(mask))
        if sz == 0:
            prop_bals[c] = 0.0
            icml_bals[c] = 0.0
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
            ratios_prop = np.minimum(r_c / p_card, p_card / r_c)
            prop_bals[c] = float(np.min(ratios_prop))
            icml_bals[c] = float(np.min(cnts) / np.max(cnts))
        else:
            prop_bals[c] = 0.0
            icml_bals[c] = 0.0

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
        # Hungarian accuracy
        k_true = int(np.max(y_true)) + 1
        dim = max(k_true, k)
        cost = np.zeros((dim, dim), dtype=np.int64)
        for i in range(n):
            cost[y_true[i], labels[i]] += 1
        r_ind, c_ind = linear_sum_assignment(-cost)
        out["ACC"] = float(cost[r_ind, c_ind].sum() / float(n))
    return out


# ---------------------------------------------------------------------------
# GELI (Label-Free Group-Energy Localization Index) & Conservation Check
# ---------------------------------------------------------------------------

def compute_geli(
    Y: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_weights: np.ndarray,
    orthonormalize: bool = True,
) -> Dict[str, float]:
    """Compute rotation-invariant GELI, GELI_diag, GELI_off on n x k embedding Y."""
    Y = np.asarray(Y, dtype=np.float64)
    k = Y.shape[1]
    if orthonormalize:
        Y, _ = np.linalg.qr(Y, mode="reduced")
    total_sq = 0.0
    diag_sq = 0.0
    off_sq = 0.0
    for s in range(m):
        Ys = Y[groups == s]
        Ms = Ys.T @ Ys - p_weights[s] * np.eye(k)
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


def verify_conservation_law_theorem1(seed: int = 0) -> Dict[str, float]:
    """Numerically verify Theorem 1 on balanced discrete partitions with severe degree skew."""
    rng = np.random.default_rng(seed)
    n, k, m = 240, 4, 3
    p_card = np.array([0.5, 0.3, 0.2])
    counts_per_c = (p_card * (n // k)).astype(int)
    groups = np.zeros(n, dtype=np.int64)
    labels = np.zeros(n, dtype=np.int64)
    idx = 0
    for c in range(k):
        for s in range(m):
            cnt = counts_per_c[s]
            labels[idx : idx + cnt] = c
            groups[idx : idx + cnt] = s
            idx += cnt
    # Severe degree heterogeneity across protected groups (10x skew!)
    deg = np.where(groups == 0, 1.0, np.where(groups == 1, 5.0, 10.0)) + rng.uniform(0.1, 0.5, size=n)
    # Random orthogonal rotation R in O(k)
    R, _ = np.linalg.qr(rng.standard_normal((k, k)))

    # 1. RatioCut indicator H_rc
    H_rc = np.zeros((n, k))
    for c in range(k):
        mask = labels == c
        H_rc[mask, c] = 1.0 / math.sqrt(np.sum(mask))
    H_rc_rot = H_rc @ R

    # 2. Normalized Cut indicator H_nc (cardinality-balanced, arbitrary degree skew!)
    H_nc = np.zeros((n, k))
    for c in range(k):
        mask = labels == c
        H_nc[mask, c] = 1.0 / math.sqrt(deg[mask].sum())
    H_nc_rot = H_nc @ R

    err_rc = 0.0
    err_nc = 0.0
    err_y_deg_skew = 0.0
    p_vol = np.array([deg[groups == s].sum() / deg.sum() for s in range(m)])
    Y_nc_rot = (np.sqrt(deg)[:, None] * H_nc) @ R

    for s in range(m):
        mask = groups == s
        # Theorem 1: H^T Pi_s H - p_s (H^T H) == 0 for BOTH RatioCut and NCut!
        lhs_rc = H_rc_rot[mask].T @ H_rc_rot[mask] - p_card[s] * (H_rc_rot.T @ H_rc_rot)
        lhs_nc = H_nc_rot[mask].T @ H_nc_rot[mask] - p_card[s] * (H_nc_rot.T @ H_nc_rot)
        err_rc = max(err_rc, float(np.linalg.norm(lhs_rc, "fro")))
        err_nc = max(err_nc, float(np.linalg.norm(lhs_nc, "fro")))
        # Note: in Y-space under degree skew, cardinality-balanced != volume-balanced!
        lhs_y = Y_nc_rot[mask].T @ Y_nc_rot[mask] - p_vol[s] * np.eye(k)
        err_y_deg_skew = max(err_y_deg_skew, float(np.linalg.norm(lhs_y, "fro")))

    # 3. Exact volume-balanced partition in Y-space
    deg_volbal = np.zeros(n)
    for c in range(k):
        for s in range(m):
            mask = (labels == c) & (groups == s)
            deg_volbal[mask] = (s + 1.0)  # identical per-group mean degree across all clusters
    p_vol2 = np.array([deg_volbal[groups == s].sum() / deg_volbal.sum() for s in range(m)])
    Y_vb = np.zeros((n, k))
    for c in range(k):
        mask = labels == c
        Y_vb[mask, c] = np.sqrt(deg_volbal[mask] / deg_volbal[mask].sum())
    Y_vb_rot = Y_vb @ R
    err_y_volbal = 0.0
    for s in range(m):
        mask = groups == s
        lhs = Y_vb_rot[mask].T @ Y_vb_rot[mask] - p_vol2[s] * np.eye(k)
        err_y_volbal = max(err_y_volbal, float(np.linalg.norm(lhs, "fro")))

    return {
        "max_err_H_RatioCut_rotated": err_rc,
        "max_err_H_NCut_rotated_10x_deg_skew": err_nc,
        "max_err_Y_volume_balanced_rotated": err_y_volbal,
        "Y_vs_H_gap_under_10x_deg_skew": err_y_deg_skew,
    }


# ---------------------------------------------------------------------------
# Spectral Bases (SC and FairSC bottom-r)
# ---------------------------------------------------------------------------

def compute_sc_basis(W: sp.csr_matrix, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (evals [k], Y [n,k] orthonormal, H = D^{-1/2} Y)."""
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
    """Compute exact bottom-r FairSC eigenpairs (evals [r], Y_r [n,r], H_r [n,r], wall_s).

    Solves min_{Y^T Y = I, (D^{-1/2} F)^T Y = 0} tr(Y^T L_sym Y)
    via projected symmetric operator P_perp L_sym P_perp + sigma U_C U_C^T (sigma=3.0).
    """
    t0 = time.perf_counter()
    n = W.shape[0]
    deg, F, _, _, _ = build_group_matrices(W, groups, m)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_is = sp.diags(d_inv_sqrt)
    L_sym = sp.eye(n, format="csr") - (D_is @ W @ D_is)
    L_sym = 0.5 * (L_sym + L_sym.T)

    # Orthonormal basis U_C for col(D^{-1/2} F)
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
        evals, Y_r = eigsh(op, k=r_eff, which="SA", tol=1e-7, maxiter=6000, ncv=min(n - 1, max(2 * r_eff + 10, 40)))
        order = np.argsort(evals)
        evals, Y_r = evals[order], Y_r[:, order]

    # Re-project numerically to ensure machine-precision C^T Y_r = 0 and Y_r^T Y_r = I
    Y_r = Y_r - U_C @ (U_C.T @ Y_r)
    Y_r, _ = np.linalg.qr(Y_r, mode="reduced")
    H_r = d_inv_sqrt[:, None] * Y_r
    dt = time.perf_counter() - t0
    return evals, Y_r, H_r, dt


# ---------------------------------------------------------------------------
# Rounding Helpers: NJW Row-Normalized KMeans & Raw KMeans
# ---------------------------------------------------------------------------

def row_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return X / norms


def cluster_kmeans(X: np.ndarray, k: int, seed: int, njw: bool = True) -> np.ndarray:
    Z = row_normalize(X) if njw else X
    km = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300)
    return km.fit_predict(Z)


# ---------------------------------------------------------------------------
# OURS: EquiFairSC on Grassmannian Gr(r, k) in Strict FP32 on GPU
# ---------------------------------------------------------------------------

def _greedy_spectral_init(
    lam: torch.Tensor,
    Gs_stack: torch.Tensor,
    p_t: torch.Tensor,
    k: int,
    beta: float,
    diag_only: bool = False,
) -> torch.Tensor:
    """Deterministic greedy spectral mode selection in Y_r minimizing incremental EquiFairSC objective.

    Breaks exact symmetry saddles where an intra-group ghost mode u^(A)-u^(B) has zero
    G_s-coupling to an orthogonal fair community cut at rank > k.
    """
    r = lam.shape[0]
    dev = lam.device
    selected: List[int] = [0]  # Always start with constant mode 0 (lambda_0 = 0, exact p_vol)
    for _ in range(1, k):
        best_idx = -1
        best_val = float("inf")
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


def solve_equifairsc_y(
    evals: np.ndarray,
    Y_r: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_vol: np.ndarray,
    k: int,
    beta: float = 2.0,
    diag_only: bool = False,
    max_iters: int = 300,
    seed: int = 0,
    device: str = "cuda",
    n_restarts: int = 2,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Solve min_{Q in Gr(r,k)} tr(Q^T Lambda Q) + (beta/2) sum_s ||Q^T G_s Q - p_s I||_F^2
    on GPU in strict torch.float32 (allow_tf32=False).

    Uses G27 exact clean-graph fixed-point guard + deterministic greedy-spectral +
    multi-start Grassmannian Riemannian polish, returning the strictly lowest-objective Q*.
    """
    enforce_strict_fp32()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    r = Y_r.shape[1]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    lam = torch.tensor(evals, dtype=torch.float32, device=dev)
    Yr_t = torch.tensor(Y_r, dtype=torch.float32, device=dev)
    p_t = torch.tensor(p_vol, dtype=torch.float32, device=dev)

    # Precompute tiny r x r group Gram matrices G_s = Y_r^T Pi_s Y_r
    Gs = []
    for s in range(m):
        idx = torch.tensor(np.where(groups == s)[0], dtype=torch.long, device=dev)
        Ys = Yr_t[idx]
        G_s = Ys.T @ Ys
        G_s = 0.5 * (G_s + G_s.T)
        Gs.append(G_s)
    Gs_stack = torch.stack(Gs, dim=0)  # [m, r, r]
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)

    def obj_and_grad(Q: torch.Tensor) -> Tuple[float, torch.Tensor, float]:
        LQ = lam[:, None] * Q
        cut_val = torch.sum(Q * LQ)
        GQ = torch.einsum("sij,jk->sik", Gs_stack, Q)  # [m, r, k]
        M = torch.einsum("ij,sjk->sik", Q.T, GQ) - p_t[:, None, None] * eye_k[None, :, :]
        if diag_only:
            diag_M = torch.diagonal(M, dim1=1, dim2=2)  # [m, k]
            pen_val = 0.5 * beta * torch.sum(diag_M * diag_M)
            grad_pen = 2.0 * beta * torch.einsum("sik,sk->ik", GQ, diag_M)
        else:
            pen_val = 0.5 * beta * torch.sum(M * M)
            grad_pen = 2.0 * beta * torch.einsum("sik,skj->ij", GQ, M)
        egrad = 2.0 * LQ + grad_pen
        rgrad = egrad - Q @ (Q.T @ egrad)
        geli_sq = float(torch.sum(M * M).item()) / float(k)
        return float((cut_val + pen_val).item()), rgrad, math.sqrt(max(0.0, geli_sq))

    def polish(Q_init: torch.Tensor) -> Tuple[torch.Tensor, float, float, int]:
        Q = Q_init.clone()
        f_val, rgrad, _ = obj_and_grad(Q)
        gnorm = float(torch.linalg.norm(rgrad).item())
        step = 0.5
        iters_done = 0
        for it in range(max_iters):
            iters_done = it + 1
            if gnorm < 1e-5:
                break
            accepted = False
            cur_step = step
            for _ in range(20):
                Q_cand, _ = torch.linalg.qr(Q - cur_step * rgrad, mode="reduced")
                f_cand, rgrad_cand, _ = obj_and_grad(Q_cand)
                if f_cand <= f_val - 1e-4 * cur_step * (gnorm * gnorm):
                    Q = Q_cand
                    f_val = f_cand
                    rgrad = rgrad_cand
                    gnorm = float(torch.linalg.norm(rgrad).item())
                    step = min(2.0, cur_step * 1.25)
                    accepted = True
                    break
                cur_step *= 0.5
            if not accepted:
                break
        return Q, f_val, gnorm, iters_done

    # Start 0: Canonical FairSC subspace Q_0 = [I_k; 0]
    Q0 = torch.zeros((r, k), dtype=torch.float32, device=dev)
    Q0[:k, :k] = eye_k
    f0, rgrad0, geli0 = obj_and_grad(Q0)
    gn0 = float(torch.linalg.norm(rgrad0).item())

    # G27 exact clean-graph fixed-point preservation
    if geli0 < 1e-4 and gn0 < 1e-4:
        Q_best, f_best, gn_best, tot_iters = Q0, f0, gn0, 0
    else:
        candidates = [
            Q0,
            _greedy_spectral_init(lam, Gs_stack, p_t, k, beta, diag_only=diag_only),
        ]
        # Add deterministic perturbed starts around greedy init to escape any symmetry saddle
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + 2027)
        for _ in range(n_restarts):
            noise = torch.randn((r, k), generator=gen, dtype=torch.float32, device=dev) * 0.25
            Q_rand, _ = torch.linalg.qr(candidates[1] + noise, mode="reduced")
            candidates.append(Q_rand)

        Q_best = Q0
        f_best = float("inf")
        gn_best = float("inf")
        tot_iters = 0
        for Q_init in candidates:
            Q_sol, f_sol, gn_sol, it_sol = polish(Q_init)
            tot_iters += it_sol
            if f_sol < f_best:
                Q_best, f_best, gn_best = Q_sol, f_sol, gn_sol

    Y_opt = (Yr_t @ Q_best).detach().cpu().numpy().astype(np.float64)
    Q_np = Q_best.detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return Y_opt, Q_np, {"opt_s": dt, "iters": float(tot_iters), "final_obj": f_best, "final_gnorm": gn_best}


def solve_equifairsc_h(
    evals: np.ndarray,
    Y_r: np.ndarray,
    H_r: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_card: np.ndarray,
    k: int,
    beta: float = 2.0,
    max_iters: int = 300,
    seed: int = 0,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Degree-free exact cardinality H-space EquiFairSC-H on Gr(r, k) (strict FP32).

    Penalizes sum_s || P_Q^{-1/2} (Q^T B_s Q) P_Q^{-1/2} - p_s I_k ||_F^2
    where B_s = H_r^T Pi_s H_r, A = H_r^T H_r, P_Q = Q^T A Q.
    By cyclic trace identity:
      || P_Q^{-1/2} S_s P_Q^{-1/2} - p_s I_k ||_F^2 = tr( (P_Q^{-1} S_s - p_s I_k)^2 )
    which is smooth, O(k)-invariant, and exact for any degree distribution!
    """
    enforce_strict_fp32()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    r = Y_r.shape[1]

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    lam = torch.tensor(evals, dtype=torch.float32, device=dev)
    Hr_t = torch.tensor(H_r, dtype=torch.float32, device=dev)
    Yr_t = torch.tensor(Y_r, dtype=torch.float32, device=dev)
    p_t = torch.tensor(p_card, dtype=torch.float32, device=dev)

    A_mat = Hr_t.T @ Hr_t
    A_mat = 0.5 * (A_mat + A_mat.T)
    Bs = []
    for s in range(m):
        idx = torch.tensor(np.where(groups == s)[0], dtype=torch.long, device=dev)
        Hs = Hr_t[idx]
        B_s = Hs.T @ Hs
        B_s = 0.5 * (B_s + B_s.T)
        Bs.append(B_s)
    Bs_stack = torch.stack(Bs, dim=0)
    eye_k = torch.eye(k, dtype=torch.float32, device=dev)

    def eval_obj_grad(Q_in: torch.Tensor) -> Tuple[float, torch.Tensor, float]:
        Q_var = Q_in.detach().clone().requires_grad_(True)
        cut_val = torch.sum(Q_var * (lam[:, None] * Q_var))
        P_Q = Q_var.T @ (A_mat @ Q_var) + 1e-6 * eye_k
        P_inv = torch.linalg.inv(P_Q)
        BQ = torch.einsum("sij,jk->sik", Bs_stack, Q_var)
        S = torch.einsum("ij,sjk->sik", Q_var.T, BQ)  # [m, k, k]
        R_mat = torch.einsum("ij,sjk->sik", P_inv, S) - p_t[:, None, None] * eye_k[None, :, :]
        # tr(R_s^2) = sum_{ab} R_{s,ab} R_{s,ba} (since P_inv^{1/2} S P_inv^{1/2} is symmetric)
        pen_sq = torch.einsum("sab,sba->", R_mat, R_mat)
        loss = cut_val + 0.5 * beta * pen_sq
        loss.backward()
        egrad = Q_var.grad.detach()
        rgrad = egrad - Q_in @ (Q_in.T @ egrad)
        geli_h = math.sqrt(max(0.0, float(pen_sq.item()) / float(k)))
        return float(loss.item()), rgrad, geli_h

    Q0 = torch.zeros((r, k), dtype=torch.float32, device=dev)
    Q0[:k, :k] = eye_k
    f0, rgrad0, geli0 = eval_obj_grad(Q0)
    gn0 = float(torch.linalg.norm(rgrad0).item())

    def polish_h(Q_init: torch.Tensor) -> Tuple[torch.Tensor, float, float, int]:
        Q = Q_init.clone()
        f_val, rgrad, _ = eval_obj_grad(Q)
        gnorm = float(torch.linalg.norm(rgrad).item())
        step = 0.5
        iters_done = 0
        for it in range(max_iters):
            iters_done = it + 1
            if gnorm < 1e-5:
                break
            accepted = False
            cur_step = step
            for _ in range(20):
                Q_cand, _ = torch.linalg.qr(Q - cur_step * rgrad, mode="reduced")
                f_cand, rgrad_cand, _ = eval_obj_grad(Q_cand)
                if f_cand <= f_val - 1e-4 * cur_step * (gnorm * gnorm):
                    Q = Q_cand
                    f_val = f_cand
                    rgrad = rgrad_cand
                    gnorm = float(torch.linalg.norm(rgrad).item())
                    step = min(2.0, cur_step * 1.25)
                    accepted = True
                    break
                cur_step *= 0.5
            if not accepted:
                break
        return Q, f_val, gnorm, iters_done

    if geli0 < 1e-4 and gn0 < 1e-4:
        Q_best, f_best, gn_best, tot_iters = Q0, f0, gn0, 0
    else:
        # Build Y-space greedy spectral init as warm start #1 to escape ghost saddles
        Gs_y = []
        for s in range(m):
            idx = torch.tensor(np.where(groups == s)[0], dtype=torch.long, device=dev)
            Ys = Yr_t[idx]
            Gs_y.append(0.5 * (Ys.T @ Ys + (Ys.T @ Ys).T))
        Q_greedy = _greedy_spectral_init(lam, torch.stack(Gs_y, dim=0), p_t, k, beta, diag_only=False)
        Q_best, f_best, gn_best, tot_iters = Q0, float("inf"), float("inf"), 0
        for Q_init in (Q0, Q_greedy):
            Q_sol, f_sol, gn_sol, it_sol = polish_h(Q_init)
            tot_iters += it_sol
            if f_sol < f_best:
                Q_best, f_best, gn_best = Q_sol, f_sol, gn_sol

    Y_opt = (Yr_t @ Q_best).detach().cpu().numpy().astype(np.float64)
    H_opt = (Hr_t @ Q_best).detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return Y_opt, H_opt, {"opt_s": dt, "iters": float(tot_iters), "final_obj": f_best, "final_gnorm": gn_best}


# ---------------------------------------------------------------------------
# NUCLEAR STEELMAN 1: 3-Line Exact Per-Group Whitening (+ Procrustes Alignment)
# ---------------------------------------------------------------------------

def apply_group_whitening(
    X: np.ndarray,
    groups: np.ndarray,
    m: int,
    mode: str = "zca",
    eps: float = 1e-4,
    W: Optional[sp.csr_matrix] = None,
    deg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Nuclear Steelman: Per-group zero-mean + exact unit-covariance whitening.

    Makes F^T X_hat == 0 AND GELI(X_hat) == 0 identically (up to eps regularization)!
    Modes:
      - 'std': per-group mean-0, std-1 per coordinate (diagonal standardization)
      - 'zca': per-group zero-mean + symmetric ZCA whitening (Sigma_s + eps I)^{-1/2}
      - 'zca_vol': volume-weighted centering & ZCA whitening in Y = D^{1/2} H space
      - 'zca_procrustes': per-group ZCA whitening + cross-group orthogonal Procrustes
                          maximizing tr(R_s^T X_hat_s^T W_{s,0} X_hat_0)
    """
    n, k = X.shape
    X_hat = np.zeros((n, k), dtype=np.float64)
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)

    for s in range(m):
        mask = groups == s
        Xs = X[mask].astype(np.float64)
        ns = Xs.shape[0]
        if mode == "std":
            mu = Xs.mean(axis=0, keepdims=True)
            sd = Xs.std(axis=0, keepdims=True)
            sd = np.where(sd > eps, sd, 1.0)
            X_hat[mask] = (Xs - mu) / sd
        elif mode in ("zca", "zca_procrustes"):
            Xc = Xs - Xs.mean(axis=0, keepdims=True)
            cov = (Xc.T @ Xc) / float(max(ns, 1))
            evals, evecs = sla.eigh(cov)
            # Regularize tiny eigenvalues smoothly
            inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 0.0) + eps)) @ evecs.T
            # Scale so X_hat_s^T X_hat_s = p_s * I_k (exact conservation law!)
            X_hat[mask] = (Xc @ inv_sqrt) * math.sqrt(p_card[s] / float(max(ns, 1)))
        elif mode in ("zca_vol", "zca_vol_procrustes"):
            assert deg is not None
            ds = deg[mask]
            vs = float(ds.sum())
            p_vol_s = vs / float(deg.sum())
            # Exact Y-space per-group whitening: keep constant mode col 0 (y_0 = sqrt(d)/sqrt(vol))
            # intact (it already has exact energy p_vol_s and is orthogonal to centered cols 1..k-1),
            # and ZCA-whiten the k-1 non-trivial columns so Y_hat^T Pi_s Y_hat == p_vol_s * I_k (GELI === 0!)
            sqrt_d = np.sqrt(ds)[:, None]
            X_hat[mask, 0] = sqrt_d[:, 0] / math.sqrt(float(deg.sum()))
            if k > 1:
                Xs_rest = Xs[:, 1:]
                # Project out sqrt_d on group s so F^T H_hat == 0 identically!
                proj = (sqrt_d.T @ Xs_rest) / max(vs, 1e-12)
                Yc = Xs_rest - sqrt_d @ proj
                cov = (Yc.T @ Yc) / max(p_vol_s, 1e-12)
                evals, evecs = sla.eigh(cov)
                inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 0.0) + eps)) @ evecs.T
                X_hat[mask, 1:] = Yc @ inv_sqrt
        else:
            raise ValueError(f"Unknown mode: {mode}")

    if mode == "zca_procrustes":
        assert W is not None
        idx0 = np.where(groups == 0)[0]
        X0 = X_hat[idx0]
        for s in range(1, m):
            idxs = np.where(groups == s)[0]
            W_s0 = W[idxs][:, idx0]
            M = X_hat[idxs].T @ (W_s0 @ X0)
            U, _, Vt = np.linalg.svd(M)
            X_hat[idxs] = X_hat[idxs] @ (U @ Vt)
    elif mode == "zca_vol_procrustes":
        assert W is not None and deg is not None
        # Align non-trivial columns 1..k-1 across groups via cross-group normalized affinity D^{-1/2} W D^{-1/2}
        d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        W_norm = sp.diags(d_is) @ W @ sp.diags(d_is)
        idx0 = np.where(groups == 0)[0]
        Y0 = X_hat[idx0, 1:]
        for s in range(1, m):
            idxs = np.where(groups == s)[0]
            W_s0 = W_norm[idxs][:, idx0]
            M = X_hat[idxs, 1:].T @ (W_s0 @ Y0)
            U, _, Vt = np.linalg.svd(M)
            X_hat[idxs, 1:] = X_hat[idxs, 1:] @ (U @ Vt)

    return X_hat


# ---------------------------------------------------------------------------
# NUCLEAR STEELMAN 2: Cross-Group Edge Reweighting + FairSC
# ---------------------------------------------------------------------------

def reweight_cross_edges(W: sp.csr_matrix, groups: np.ndarray, gamma: float) -> sp.csr_matrix:
    W_coo = W.tocoo()
    diff = (groups[W_coo.row] != groups[W_coo.col]).astype(np.float64)
    new_data = W_coo.data * (1.0 + (gamma - 1.0) * diff)
    return sp.csr_matrix((new_data, (W_coo.row, W_coo.col)), shape=W.shape)


# ---------------------------------------------------------------------------
# NUCLEAR STEELMAN 3: Exact Bera'19 Fair Assignment LP + Iterative Fair-Lloyd
# ---------------------------------------------------------------------------

def fair_assign_lp(
    Z: np.ndarray,
    centroids: np.ndarray,
    groups: np.ndarray,
    m: int,
    delta: float = 0.10,
) -> np.ndarray:
    """Exact Bera et al. (NeurIPS 2019) Fair Assignment LP + deterministic rounding.

    Minimizes sum_{i,j} x_{ij} ||Z_i - mu_j||^2
    s.t.  sum_j x_{ij} = 1,  x_{ij} >= 0
          (1 - delta) p_s sum_i x_{ij} <= sum_{i in V_s} x_{ij} <= (1 + delta) p_s sum_i x_{ij}
    Solved with HiGHS simplex/IPM via scipy.optimize.linprog.
    """
    n, k = Z.shape[0], centroids.shape[0]
    p_card = np.array([np.mean(groups == s) for s in range(m)], dtype=np.float64)

    # Squared Euclidean distance cost [n, k]
    dists = np.sum((Z[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    c = dists.reshape(-1)

    # Equality: for each i, sum_j x_{ij} = 1 (n constraints)
    row_eq = np.repeat(np.arange(n), k)
    col_eq = np.arange(n * k)
    A_eq = sp.csr_matrix((np.ones(n * k), (row_eq, col_eq)), shape=(n, n * k))
    b_eq = np.ones(n, dtype=np.float64)

    # Inequality: for each cluster j and group s:
    #   upper: sum_{i in V_s} x_{ij} - alpha_s * sum_i x_{ij} <= 0,  alpha_s = min(1.0, p_s * (1 + delta))
    #   lower: beta_s * sum_i x_{ij} - sum_{i in V_s} x_{ij} <= 0,   beta_s  = max(0.0, p_s * (1 - delta))
    ub_rows, ub_cols, ub_vals = [], [], []
    row_idx = 0
    for j in range(k):
        col_j = np.arange(n) * k + j
        for s in range(m):
            alpha_s = min(1.0, p_card[s] * (1.0 + delta))
            beta_s = max(0.0, p_card[s] * (1.0 - delta))
            is_s = (groups == s).astype(np.float64)
            # Upper bound
            ub_rows.append(np.full(n, row_idx, dtype=np.int64))
            ub_cols.append(col_j)
            ub_vals.append(is_s - alpha_s)
            row_idx += 1
            # Lower bound
            ub_rows.append(np.full(n, row_idx, dtype=np.int64))
            ub_cols.append(col_j)
            ub_vals.append(beta_s - is_s)
            row_idx += 1
        # Prevent empty clusters: sum_i x_{ij} >= max(m, 0.25 * n / k)
        min_sz = max(float(m), 0.25 * n / float(k))
        ub_rows.append(np.full(n, row_idx, dtype=np.int64))
        ub_cols.append(col_j)
        ub_vals.append(np.full(n, -1.0, dtype=np.float64))
        row_idx += 1

    A_ub = sp.csr_matrix(
        (np.concatenate(ub_vals), (np.concatenate(ub_rows), np.concatenate(ub_cols))),
        shape=(row_idx, n * k),
    )
    b_ub = np.zeros(row_idx, dtype=np.float64)
    # Set RHS for non-empty cluster constraints
    min_sz = max(float(m), 0.25 * n / float(k))
    for j in range(k):
        b_ub[(j + 1) * (2 * m + 1) - 1] = -min_sz

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        # Fallback to unconstrained nearest centroid if LP infeasible (should never happen with delta >= 0.05)
        return np.argmin(dists, axis=1)

    X_frac = res.x.reshape(n, k)
    # Exact per-group quota rounding preserving fractional cluster totals per group
    labels = np.full(n, -1, dtype=np.int64)
    for s in range(m):
        idxs = np.where(groups == s)[0]
        # Target integer count of group s in each cluster j
        targets_f = X_frac[idxs].sum(axis=0)
        targets = np.floor(targets_f).astype(int)
        rem = len(idxs) - int(targets.sum())
        if rem > 0:
            frac_order = np.argsort(-(targets_f - targets))
            for r_i in range(rem):
                targets[frac_order[r_i]] += 1
        # Assign nodes in group s greedily by highest fractional probability (tie-break by distance)
        # First assign nodes with near-integral LP solution (>= 0.99)
        assigned = np.zeros(len(idxs), dtype=bool)
        for loc_i, gi in enumerate(idxs):
            best_j = int(np.argmax(X_frac[gi]))
            if X_frac[gi, best_j] >= 0.99 and targets[best_j] > 0:
                labels[gi] = best_j
                targets[best_j] -= 1
                assigned[loc_i] = True
        # Remaining fractional nodes: solve minimum-cost assignment to remaining slots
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
    """Return (one_shot_FairAssign_labels, iterative_FairLloyd_labels)."""
    Z = row_normalize(X) if njw else X.copy()
    km = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=300)
    km.fit(Z)
    centroids = km.cluster_centers_.copy()

    # One-shot post-hoc Bera FairAssign on converged k-means centroids
    labels_1shot = fair_assign_lp(Z, centroids, groups, m, delta=delta)

    # Iterative Fair-Lloyd (alternating centroid update + exact FairAssign)
    labels_cur = labels_1shot.copy()
    for _ in range(max_iters - 1):
        new_centroids = centroids.copy()
        for j in range(k):
            mask = labels_cur == j
            if np.any(mask):
                new_centroids[j] = Z[mask].mean(axis=0)
        labels_next = fair_assign_lp(Z, new_centroids, groups, m, delta=delta)
        if np.array_equal(labels_next, labels_cur):
            break
        labels_cur = labels_next
        centroids = new_centroids

    return labels_1shot, labels_cur
