"""Stage-0c Step 1 — Three Hard Kill-Gates (<= 0.80 GPUh, Native FP64 A100-80GB):
Strictly obeys Gate 1 Round 1 cold-audit fixes (A1, A2, A3, A4):
  - Kill-Gate 1: True Full-n-Dimensional (Irreducible, Non-QR-Reducible) Fam2
      (fam2_dense_spiked_sphere & fam2_wide_quadnet_fullrank) verified against
      exact Clarabel IPM at n=12 (<1e-4) and scaled to n=120, 200, 250 alongside
      full-dim Fam1 multi_spike (target duality_gap <= 1e-3, 100% sound=True);
      PLUS 5-min BQP n=15 root-cause diagnosis vs Clarabel.
  - Kill-Gate 2: 100% Line-for-Line Equalized Veto-1a NoZperp (use_zperp=False)
      AND Fixed Exact-Subproblem SpecBM (incremental D x D precomputed bundle
      matrices, warm-started W_s, Riemannian L-BFGS + Armijo, adaptive rho,
      early stopping) head-to-head on full-dim Fam1 & Fam2 (n=120, 200).
  - Kill-Gate 3: Real cuSPARSE CSR SpMV (torch.sparse_csr_tensor) + cuBLAS GEMM
      (E1) with CUDA warmup at n=60, 100, 150, 200, AND True Single-eigh
      Direct-O(N^2) CDCS-sos ADMM (E4) at n=60, 100, 120.

Strict native FP64 (allow_tf32=False). Never modifies any historical JSON!
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSDualSolver,
    certify_dual_moment,
    unfolding_spectral_bound,
)
from stage0a_baselines import solve_gw_lasserre1
from stage0b_bqp_and_vram import (
    make_fam1_lowmem,
    make_fam3_structured_qplib_bqp,
    solve_clarabel_exact_bqp,
    spherical_gd_primal_inhom,
)

OUT_DIR = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "stage0c_step1_killgates.json"


def _save(res: Dict[str, object]):
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)


def cuda_event_ms(fn, warmup: int = 5, reps: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(reps):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return float(st.elapsed_time(ed)) / reps


# =============================================================================
# 1. Kill-Gate 1: True Full-n-Dimensional (Non-QR-Reducible) Fam2 Generators
# =============================================================================

def make_fam2_fulldim(op: HomSphereOperator, kind: str, seed: int = 101) -> Tuple[torch.Tensor, float, Dict[str, float]]:
    """Generate TRUE full-n-dimensional (100% irreducible, non-QR-reducible) inhomogeneous
    degree-4 polynomials on S^{n-1} with non-trivial sphere ideal multiplier lambda* != 0.
    Returns (p, primal_ub, irreducibility_cert).
      - 'dense_spiked_sphere': 3 inhomogeneous affine quartic spikes + FULL-RANK DENSE
        Gaussian polynomial across ALL m = binom(n+4, 4) monomials (deg 1, 2, 3, 4 all
        100% dense & full-rank across all n dimensions!).
      - 'wide_quadnet_fullrank': Full-width H = n 2-layer quadratic-activation network
        with full-rank well-conditioned W in R^{n x n} (rank(W)=n, kappa(W)<=2.5)
        + full-rank dense quadratic x^T A x (rank(A)=n) + dense deg-3/4 perturbation
        across ALL m monomials (100% irreducible in R^n!).
    """
    assert not op.homogeneous
    n = op.n
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 1700)

    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()

    def affine_sq_to_bombieri(w: torch.Tensor, b: float) -> torch.Tensor:
        wh = torch.cat([torch.tensor([b], dtype=torch.float64, device=op.device), w])
        mult = torch.where(pi == pj, torch.ones_like(op.c_pair), torch.full_like(op.c_pair, 2.0))
        return (mult / op.c_pair) * wh[pi] * wh[pj]

    p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
    buf = torch.empty((op.m,), dtype=torch.float64, device=op.device)

    if kind == "dense_spiked_sphere":
        # 3 inhomogeneous affine quartic spikes: sum_k a_k (v_k^T x + b_k)^4
        V = rng.standard_normal((3, n))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        biases = [0.35, -0.25, 0.20]
        weights = [-1.2, -0.9, +0.6]
        for k_i in range(3):
            vt = torch.tensor(V[k_i], dtype=torch.float64, device=op.device)
            q_k = affine_sq_to_bombieri(vt, biases[k_i]).unsqueeze(0).contiguous()
            op.M_star(q_k, out=buf)
            p.add_(buf, alpha=weights[k_i])
        # Full-rank dense inhomogeneous Gaussian polynomial across ALL m monomials (deg 0..4)!
        # Zero constant shift; full-rank across every single coordinate!
        buf.normal_(generator=gen)
        buf[0] = 0.0
        op.mul_sqrt_w_(buf)
        uf_g = unfolding_spectral_bound(op, buf, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["gamma_unfolding"]))
        p.add_(buf, alpha=(0.55 / g_spec))
        # Also add explicit full-rank quadratic x^T A x + linear c^T x
        G_q = rng.standard_normal((n, n)) / math.sqrt(n)
        A_q = 0.5 * (G_q + G_q.T)
        ev_A = np.linalg.eigvalsh(A_q)
        # Map A_q into pair (0,0) block indices (where pi>0 & pj>0)
        q_diag_mask = (pi > 0) & (pi == pj)
        q_off_mask = (pi > 0) & (pi != pj)
        A_t = torch.tensor(A_q, dtype=torch.float64, device=op.device)
        p[: op.N][q_diag_mask].add_(A_t[pi[q_diag_mask] - 1, pj[q_diag_mask] - 1], alpha=0.25)
        p[: op.N][q_off_mask].add_(A_t[pi[q_off_mask] - 1, pj[q_off_mask] - 1], alpha=0.50)
        c_lin = torch.tensor(rng.standard_normal(n) / math.sqrt(n), dtype=torch.float64, device=op.device)
        p[1 : 1 + n].add_(c_lin, alpha=0.30)
        irred = {
            "effective_dim": n,
            "quad_block_rank": int(np.sum(np.abs(ev_A) > 1e-8 * np.max(np.abs(ev_A)))),
            "quad_block_sv_min": float(np.min(np.abs(ev_A))),
            "quad_block_sv_max": float(np.max(np.abs(ev_A))),
            "dense_nnz_fraction": float((p.abs() > 0).float().mean().item()),
        }
    elif kind == "wide_quadnet_fullrank":
        # Full-width H = n 2-layer quadratic network: W in R^{n x n} strictly full-rank (kappa <= 2.5)!
        # f_out_h(x) = (w_h^T x + b_h)^2; p(x) = -sum_{h=1}^n a_h (w_h^T x + b_h)^4 + x^T A x + c^T x + dense noise
        # Construct W = Q_orth * diag(s) with s in [0.5, 1.0] -> exact rank n, zero low-dim subspace!
        G_w = rng.standard_normal((n, n))
        Q_orth, _ = np.linalg.qr(G_w)
        scales = rng.uniform(0.5, 1.0, size=n)
        W_np = Q_orth * scales[:, None]  # [n, n], full rank n, rows normalized below
        # Keep rows unit-norm with mild correlation so it's realistic non-orthogonal wide layer
        W_np = W_np + 0.15 * rng.standard_normal((n, n)) / math.sqrt(n)
        W_np /= np.linalg.norm(W_np, axis=1, keepdims=True)
        sv_W = np.linalg.svd(W_np, compute_uv=False)
        b_vec = rng.uniform(-0.35, 0.35, size=n)
        W_t = torch.tensor(W_np, dtype=torch.float64, device=op.device)

        # Build rank-n batch of Bombieri vectors in chunks of 16 so memory stays tiny!
        # Strong top-2 neurons (-1.1, -0.85) + full-rank bulk neurons (±0.50 / sqrt(n))
        a_bulk = rng.choice([-1.0, 1.0], size=n) * (0.50 / math.sqrt(n))
        a_bulk[0] = -1.15
        a_bulk[1] = -0.85
        # Split positive and negative weights into batched M_star calls!
        pos_idx = [h for h in range(n) if a_bulk[h] > 0]
        neg_idx = [h for h in range(n) if a_bulk[h] < 0]
        for idx_grp, sign in [(pos_idx, +1.0), (neg_idx, -1.0)]:
            for s0 in range(0, len(idx_grp), 16):
                chunk_h = idx_grp[s0 : s0 + 16]
                R_blk = torch.stack(
                    [affine_sq_to_bombieri(W_t[h], float(b_vec[h])) * math.sqrt(abs(float(a_bulk[h]))) for h in chunk_h],
                    dim=0,
                ).contiguous()
                op.M_star(R_blk, out=buf)
                p.add_(buf, alpha=sign)

        # Add full-rank dense deg-1..4 perturbation (guarantees 100% nonzero monomials & full irreducibility!)
        buf.normal_(generator=gen)
        buf[0] = 0.0
        op.mul_sqrt_w_(buf)
        uf_g = unfolding_spectral_bound(op, buf, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["gamma_unfolding"]))
        p.add_(buf, alpha=(0.30 / g_spec))
        c_lin = torch.tensor(rng.standard_normal(n) / math.sqrt(n), dtype=torch.float64, device=op.device)
        p[1 : 1 + n].add_(c_lin, alpha=0.25)
        irred = {
            "effective_dim": n,
            "H_neurons": n,
            "W_rank": int(np.sum(sv_W > 1e-8 * sv_W[0])),
            "W_cond": float(sv_W[0] / max(1e-12, sv_W[-1])),
            "dense_nnz_fraction": float((p.abs() > 0).float().mean().item()),
        }
    else:
        raise ValueError(kind)

    del buf
    ub, _ = spherical_gd_primal_inhom(op, p, n_starts=48, n_iters=60, seed=seed + 25)
    return p, ub, irred


def solve_clarabel_exact_sphere(op: HomSphereOperator, p: torch.Tensor) -> float:
    """Exact Clarabel IPM ground-truth for inhomogeneous sphere SOS (n <= 12)."""
    import cvxpy as cp
    import scipy.sparse as sp

    N, m, M = op.N, op.m, op.M
    pi = op.tbl["pair_i"].cpu().numpy()
    pj = op.tbl["pair_j"].cpu().numpy()
    pair_off = op.tbl["pair_off"].cpu().numpy()
    c_pair = op.c_pair.cpu().numpy()

    rows, cols, vals = [], [], []
    for a in range(N):
        i1, j1 = int(pi[a]), int(pj[a])
        ca = float(c_pair[a])
        for b in range(a, N):
            q = sorted((i1, j1, int(pi[b]), int(pj[b])))
            p_idx = (q[0] * (2 * M - q[0] + 1)) // 2 + (q[1] - q[0])
            L = M - q[1]
            da = q[2] - q[1]
            m_idx = int(pair_off[p_idx]) + (da * (2 * L - da + 1)) // 2 + (q[3] - q[2])
            v = ca * float(c_pair[b])
            rows.append(a * N + b); cols.append(m_idx); vals.append(v)
            if a != b:
                rows.append(b * N + a); cols.append(m_idx); vals.append(v)
    A_map = sp.csc_matrix((vals, (rows, cols)), shape=(N * N, m))

    # Build sparse S_sph matrix [N, m]: (S_sph y)_beta = sum_{t=1}^n y[sort(t,t,i,j)] - y[0,0,i,j]
    s_rows, s_cols, s_vals = [], [], []
    for beta in range(N):
        i1, j1 = int(pi[beta]), int(pj[beta])
        # -1 on (0,0,i1,j1) = index beta!
        s_rows.append(beta); s_cols.append(beta); s_vals.append(-1.0)
        for t in range(1, M):
            q = sorted((t, t, i1, j1))
            p_idx = (q[0] * (2 * M - q[0] + 1)) // 2 + (q[1] - q[0])
            L = M - q[1]
            da = q[2] - q[1]
            m_idx = int(pair_off[p_idx]) + (da * (2 * L - da + 1)) // 2 + (q[3] - q[2])
            s_rows.append(beta); s_cols.append(m_idx); s_vals.append(1.0)
    S_mat = sp.csc_matrix((s_vals, (s_rows, s_cols)), shape=(N, m))

    y_var = cp.Variable(m)
    X_expr = cp.reshape(A_map @ y_var, (N, N), order="C")
    p_np = p.cpu().numpy()
    prob = cp.Problem(cp.Minimize(p_np @ y_var), [X_expr >> 0, y_var[0] == 1.0, S_mat @ y_var == 0])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    return float(prob.value)


# =============================================================================
# 2. Kill-Gate 2: Fixed Exact-Subproblem Same-Kernel SpecBM (Steelman!)
#    Precomputes exact D x D bundle matrices (G_W, c_V, d_V, H_V) incrementally
#    (ZERO O(m) calls inside bundle subproblem!), warm-starts W_s, uses
#    Riemannian L-BFGS + Armijo line search + adaptive rho + early stopping!
# =============================================================================

def run_specbm_fixed_steelman(
    op,
    p: torch.Tensor,
    max_outer: int = 35,
    bundle_max: int = 8,
    tol_perp: float = 1e-5,
    tol_gap: float = 1e-4,
    time_budget_s: float = 120.0,
    seed: int = 101,
) -> Dict[str, object]:
    """100% Fair, Exact-Subproblem Same-Kernel Spectral Bundle Method (SpecBM / USBS style):
      - Incrementally computes u_{ab} = M*(E_{ab}) ONLY for the 1 newly added eigenvector;
      - Precomputes exact D x D Gram matrix G_W[p,q] = <u_p, W^-1 u_q>, linear vector c_V,
        normalization d_V, kernel term b_w, and sphere-ideal H_V[p,q] = <h_p, H_sph^-1 h_q>;
      - Solves the k_b x k_b spectral bundle subproblem to 1e-11 in ~3 ms (ZERO O(m) calls!)
        using warm-started W_s + Riemannian L-BFGS + Armijo line search;
      - Adaptive rho, exact Z_perp dual update, and exact same early-stopping break!
    """
    t0 = time.perf_counter()
    device = op.device
    is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)
    c_fro = max(1e-6, math.sqrt(max(0.0, op.w_inv_dot(p, p))))
    base_rho = (c_fro / op.tau) * 1.0
    rho_cap = max(80.0, base_rho * 80.0)
    rho_perp = base_rho
    rho_0 = base_rho * 2.0
    rho_s = base_rho * 2.0

    buf_u = torch.empty((op.m,), dtype=torch.float64, device=device)
    buf_z = torch.empty((op.m,), dtype=torch.float64, device=device)

    uf0 = unfolding_spectral_bound(op, p, lanczos_steps=20, lanczos_block=4, buf_z=buf_z)
    V_list: List[torch.Tensor] = [uf0["min_vec"].clone()]  # orthonormal vectors [N]
    # Cache basis images u_pair[(a, b)] = M*(E_{ab}) for 0 <= a <= b < kb (in float64 on GPU;
    # at n=120 kb=8 -> D=36 -> 2.7 GB; at n=200 kb=6 -> D=21 -> 11.8 GB!)
    u_cache: Dict[Tuple[int, int], torch.Tensor] = {}
    h_cache: Dict[Tuple[int, int], torch.Tensor] = {}  # S_sph(W^-1 u) if is_inhom_sph
    vh_cache: Dict[Tuple[int, int], torch.Tensor] = {}  # H_sph^-1 h if is_inhom_sph

    def ensure_bundle_cache(V_vecs: List[torch.Tensor]):
        kb = len(V_vecs)
        for a in range(kb):
            if (a, a) not in u_cache:
                u_aa = op.M_star(V_vecs[a].unsqueeze(0).contiguous())
                u_cache[(a, a)] = u_aa
                if is_inhom_sph:
                    op.mul_w_inv(u_aa, out=buf_z)
                    ha = op.S_sph(buf_z)
                    vha, _ = op.solve_hsph(ha, weighted=True, tol=1e-11, max_iters=30, buf_m=buf_u)
                    h_cache[(a, a)] = ha
                    vh_cache[(a, a)] = vha
        for a in range(kb):
            for b in range(a + 1, kb):
                if (a, b) not in u_cache:
                    v_sum = (V_vecs[a] + V_vecs[b]).unsqueeze(0).contiguous()
                    u_sum = op.M_star(v_sum)
                    u_ab = 0.5 * (u_sum - u_cache[(a, a)] - u_cache[(b, b)])
                    u_cache[(a, b)] = u_ab
                    if is_inhom_sph:
                        op.mul_w_inv(u_ab, out=buf_z)
                        hab = op.S_sph(buf_z)
                        vhab, _ = op.solve_hsph(hab, weighted=True, tol=1e-11, max_iters=30, buf_m=buf_u)
                        h_cache[(a, b)] = hab
                        vh_cache[(a, b)] = vhab

    def rebuild_full_cache(V_mat: torch.Tensor):
        u_cache.clear(); h_cache.clear(); vh_cache.clear()
        V_list.clear()
        for idx in range(V_mat.shape[0]):
            V_list.append(V_mat[idx].clone())
        ensure_bundle_cache(V_list)

    ensure_bundle_cache(V_list)

    L_list: List[torch.Tensor] = []
    L_mat: Optional[torch.Tensor] = None
    w_bar = torch.zeros((op.m,), dtype=torch.float64, device=device)
    gamma = float(uf0["gamma_unfolding"])
    lam = torch.zeros((op.N,), dtype=torch.float64, device=device) if is_inhom_sph else None
    W_s_warm: Optional[torch.Tensor] = None  # [kb, kb] warm start!

    best_lb = float(uf0["gamma_unfolding"])
    best_ker_res = 0.0
    prev_viol = float("inf")
    moment_obj = float("nan")
    perp_norm = float("nan")
    outer_done = 0

    for outer in range(1, max_outer + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        outer_done = outer
        kb = len(V_list)
        V_mat = torch.stack(V_list, dim=0).contiguous()  # [kb, N]
        pairs = [(a, b) for a in range(kb) for b in range(a, kb)]
        D = len(pairs)

        # Build exact tiny D x D precomputed matrices (zero O(m) calls inside inner loop!)
        G_W = torch.zeros((D, D), dtype=torch.float64, device=device)
        c_V = torch.zeros((D,), dtype=torch.float64, device=device)
        d_V = torch.zeros((D,), dtype=torch.float64, device=device)
        b_w = torch.zeros((D,), dtype=torch.float64, device=device)
        H_V = torch.zeros((D, D), dtype=torch.float64, device=device) if is_inhom_sph else None
        l_V = torch.zeros((D,), dtype=torch.float64, device=device) if is_inhom_sph else None

        # Precompute y_p = W^-1 u_p lazily per p via buf_z
        for idx_p, pr_p in enumerate(pairs):
            up = u_cache[pr_p]
            op.mul_w_inv(up, out=buf_z)
            c_V[idx_p] = torch.dot(p, buf_z)
            d_V[idx_p] = op.dot_d_gamma(buf_z)
            if L_mat is not None and L_mat.shape[0] > 0:
                b_w[idx_p] = torch.dot(w_bar, up)
            for idx_q in range(idx_p, D):
                val_g = torch.dot(buf_z, u_cache[pairs[idx_q]])
                G_W[idx_p, idx_q] = val_g
                G_W[idx_q, idx_p] = val_g
            if is_inhom_sph:
                hp = h_cache[pr_p]
                l_V[idx_p] = -torch.dot(lam, hp)
                for idx_q in range(idx_p, D):
                    val_h = torch.dot(hp, vh_cache[pairs[idx_q]])
                    H_V[idx_p, idx_q] = val_h
                    H_V[idx_q, idx_p] = val_h

        # L_V = (L_mat @ V_mat^T)^T (L_mat @ V_mat^T) [kb, kb]
        if L_mat is not None and L_mat.shape[0] > 0:
            LV = torch.mm(L_mat, V_mat.t())  # [Lc, kb]
            Q_LV = torch.mm(LV.t(), LV)      # [kb, kb]
        else:
            Q_LV = None

        # Map symmetric S [kb, kb] <-> vector s_vec [D] with mult (1 diag, 2 off-diag)
        p_a = torch.tensor([pr[0] for pr in pairs], dtype=torch.long, device=device)
        p_b = torch.tensor([pr[1] for pr in pairs], dtype=torch.long, device=device)
        p_mult = torch.where(p_a == p_b, torch.ones((D,), dtype=torch.float64, device=device), torch.full((D,), 2.0, dtype=torch.float64, device=device))

        def eval_small(W_s: torch.Tensor) -> Tuple[float, torch.Tensor]:
            S = torch.mm(W_s.t(), W_s)  # [kb, kb], tr(S) = ||W_s||_F^2 = tau
            s_vec = S[p_a, p_b] * p_mult  # [D]
            Gs = torch.mv(G_W, s_vec)
            norm_S_sq = float((S * S).sum().item())
            perp_sq = max(0.0, norm_S_sq - float(torch.dot(s_vec, Gs).item()))
            lin = float(torch.dot(c_V, s_vec).item())
            dg_y = float(torch.dot(d_V, s_vec).item())
            h0 = 1.0 - dg_y
            val = lin + 0.5 * rho_perp * perp_sq + gamma * h0 + 0.5 * rho_0 * h0 * h0
            if Q_LV is not None:
                val += float((Q_LV * S).sum().item()) - float(torch.dot(b_w, s_vec).item())
            # Gradient wrt s_vec [D]
            g_s = c_V - (gamma + rho_0 * h0) * d_V - rho_perp * Gs
            if Q_LV is not None:
                g_s = g_s - b_w
            if is_inhom_sph:
                Hs = torch.mv(H_V, s_vec)
                val += float(torch.dot(l_V, s_vec).item()) + 0.5 * rho_s * float(torch.dot(s_vec, Hs).item())
                g_s = g_s + l_V + rho_s * Hs
            # Convert g_s [D] to symmetric matrix G_S [kb, kb]: d/dS_{ab} = g_s[p] (since s_vec = 2 S_{ab} for a<b, symmetric grad puts g_s[p] on both (a,b) and (b,a)!)
            G_S = torch.zeros((kb, kb), dtype=torch.float64, device=device)
            G_S[p_a, p_b] = g_s
            G_S[p_b, p_a] = g_s
            G_S.add_(S, alpha=rho_perp)
            if Q_LV is not None:
                G_S.add_(Q_LV)
            grad_W = 2.0 * torch.mm(W_s, G_S)
            return val, grad_W

        # Warm-start W_s [kb, kb] from previous solution (padded cleanly!)
        if W_s_warm is not None and W_s_warm.shape[0] <= kb:
            W_s = torch.zeros((kb, kb), dtype=torch.float64, device=device)
            old_k = W_s_warm.shape[0]
            W_s[:old_k, :old_k] = W_s_warm
            if kb > old_k:
                W_s[old_k:, old_k:] = torch.eye(kb - old_k, dtype=torch.float64, device=device) * 1e-2
        else:
            W_s = torch.eye(kb, dtype=torch.float64, device=device)
        W_s.mul_(math.sqrt(op.tau) / max(float(torch.linalg.norm(W_s).item()), 1e-30))

        # Exact tiny-subproblem Riemannian L-BFGS + Armijo line search (up to 120 iters, takes ~3ms!)
        def proj_t(W_c, G_c):
            return G_c - (float((W_c * G_c).sum().item()) / op.tau) * W_c
        def retr_w(W_c):
            return W_c * (math.sqrt(op.tau) / max(float(torch.linalg.norm(W_c).item()), 1e-30))

        s_h, y_h, r_h = [], [], []
        val_w, ge_w = eval_small(W_s)
        g_w = proj_t(W_s, ge_w)
        for _in in range(120):
            gn = float(torch.linalg.norm(g_w).item())
            if gn <= max(1e-11, 1e-8 * c_fro):
                break
            q = g_w.clone()
            mh = len(s_h)
            als = [0.0] * mh
            for idx in range(mh - 1, -1, -1):
                al = r_h[idx] * float((s_h[idx] * q).sum().item())
                als[idx] = al
                q.add_(y_h[idx], alpha=-al)
            h0_sc = (float((s_h[-1] * y_h[-1]).sum().item()) / max(float((y_h[-1] * y_h[-1]).sum().item()), 1e-30)) if mh > 0 else 1.0 / max(gn, 1.0)
            q.mul_(h0_sc)
            for idx in range(mh):
                be = r_h[idx] * float((y_h[idx] * q).sum().item())
                q.add_(s_h[idx], alpha=(als[idx] - be))
            d_w = proj_t(W_s, -q)
            dg = float((d_w * g_w).sum().item())
            if dg >= 0.0:
                d_w = -g_w; dg = -gn * gn; s_h.clear(); y_h.clear(); r_h.clear()
            step = 1.0
            acc = False
            for _ls in range(25):
                W_try = retr_w(W_s + step * d_w)
                val_try, ge_try = eval_small(W_try)
                if val_try <= val_w + 1e-4 * step * dg:
                    acc = True; break
                step *= 0.5
            if not acc:
                if mh > 0:
                    s_h.clear(); y_h.clear(); r_h.clear(); continue
                break
            g_try = proj_t(W_try, ge_try)
            sv = proj_t(W_try, W_try - W_s)
            yv = g_try - proj_t(W_try, g_w)
            sy = float((sv * yv).sum().item())
            if sy > 1e-20 * float(torch.linalg.norm(sv).item()) * float(torch.linalg.norm(yv).item()):
                if len(s_h) >= 10:
                    s_h.pop(0); y_h.pop(0); r_h.pop(0)
                s_h.append(sv); y_h.append(yv); r_h.append(1.0 / sy)
            W_s, val_w, ge_w, g_w = W_try, val_try, ge_try, g_try

        W_s_warm = W_s.clone()
        # Reconstruct U_b = W_s @ V_mat and perform exact ALM dual update!
        U_b = torch.mm(W_s, V_mat).contiguous()
        op.M_star(U_b, out=buf_u)
        op.mul_w_inv(buf_u, out=buf_z)
        moment_obj = float(torch.dot(p, buf_z).item())
        GU = torch.mm(U_b, U_b.t())
        perp_norm = math.sqrt(max(0.0, float((GU * GU).sum().item()) - float(torch.dot(buf_u, buf_z).item())))
        h0 = 1.0 - op.dot_d_gamma(buf_z)
        gamma = gamma + rho_0 * h0
        sph_norm = 0.0
        if is_inhom_sph:
            hs = -op.S_sph(buf_z)
            sph_norm = float(torch.linalg.norm(hs).item())
            vs, _ = op.solve_hsph(hs, weighted=True, tol=1e-11, max_iters=30, buf_m=buf_u)
            lam = lam + rho_s * vs
        L_list.append(U_b.clone() * math.sqrt(rho_perp))
        L_mat = torch.cat(L_list, dim=0).contiguous()
        w_bar.add_(buf_z, alpha=rho_perp)

        viol = max(perp_norm, abs(h0), sph_norm)
        if viol > 0.65 * prev_viol:
            rho_perp = min(rho_cap, rho_perp * 1.5)
            rho_0 = min(rho_cap * 2.0, rho_0 * 1.5)
            rho_s = min(rho_cap * 2.0, rho_s * 1.5)
        prev_viol = min(prev_viol, viol) if outer == 1 else viol

        # Spectral oracle: exact min eigenvector of Q_cert + verified certificate!
        cdict = certify_dual_moment(
            op, p, gamma, lam, L_mat, w_bar, lanczos_steps=40, lanczos_block=4,
            check_kernel_residual=True, buf_z=buf_z, buf_u=buf_u,
        )
        if cdict["gamma_cert_spec"] > best_lb:
            best_lb = float(cdict["gamma_cert_spec"])
            best_ker_res = float(cdict["kernel_residual_fro"])

        gap = abs(moment_obj - best_lb) / max(1.0, abs(moment_obj))
        if viol <= tol_perp and gap <= tol_gap:
            break

        # Append new spectral cut v_new to bundle (compress to bundle_max if full!)
        v_new = cdict["min_vec"]
        for _ in range(2):
            v_new = v_new - torch.mv(V_mat.t(), torch.mv(V_mat, v_new))
        vn = float(torch.linalg.norm(v_new).item())
        if vn > 1e-8:
            v_new = v_new / vn
            if kb < bundle_max:
                V_list.append(v_new)
                ensure_bundle_cache(V_list)
            else:
                S_mat = torch.mm(W_s.t(), W_s)
                ev, evec = torch.linalg.eigh(0.5 * (S_mat + S_mat.t()))
                top_V = torch.mm(evec[:, -(bundle_max - 1) :].t(), V_mat)
                Q_b, _ = torch.linalg.qr(torch.cat([top_V, v_new.unsqueeze(0)], dim=0).t(), mode="reduced")
                V_new = Q_b.t().contiguous()
                # Transform warm start into compressed basis
                W_s_warm = torch.mm(W_s, torch.mm(V_mat, V_new.t()))
                rebuild_full_cache(V_new)

    elapsed = time.perf_counter() - t0
    u_cache.clear(); h_cache.clear(); vh_cache.clear()
    del buf_u, buf_z
    return {
        "moment_obj": float(moment_obj),
        "cert_lb": float(best_lb),
        "duality_gap": float(abs(moment_obj - best_lb) / max(1.0, abs(moment_obj))),
        "perp_norm": float(perp_norm),
        "kernel_res": float(best_ker_res),
        "outer_iters": outer_done,
        "time_s": float(elapsed),
    }


# =============================================================================
# 3. Kill-Gate 3: Real cuSPARSE CSR SpMV + cuBLAS GEMM (E1) &
#    True Single-eigh Direct-O(N^2) CDCS-sos ADMM (E4)
# =============================================================================

class CuSparseExplicitOperator:
    """Real cuSPARSE CSR (torch.sparse_csr_tensor) + cuBLAS GEMM explicit-constraint
    operator representing the fastest possible explicit-A GPU SDP backend (cuHALLaR/CARDAL/cuLoRADS).
      - M_star(U): X = U^T @ U (cuBLAS GEMM) -> x_tri = X[tri_r, tri_c] -> u = A_csr @ x_tri (cuSPARSE CSR SpMV!)
      - M_adj(y, U): A_y = y[mono_mat] * c_mat (coalesced gather [N, N]) -> G = (A_y @ U^T)^T (cuBLAS GEMM!)
    """

    def __init__(self, hom_op: HomSphereOperator):
        t0 = time.perf_counter()
        self.op = hom_op
        self.device = hom_op.device
        self.N = hom_op.N
        self.m = hom_op.m
        self.M = hom_op.M
        self.tau = hom_op.tau
        self.nnz_tri = (self.N * (self.N + 1)) // 2

        pi = hom_op.tbl["pair_i"].long()
        pj = hom_op.tbl["pair_j"].long()
        pair_off = hom_op.tbl["pair_off"]
        c_pair = hom_op.c_pair

        # Build dense [N, N] monomial index map (int32 since m < 2^31 for n <= 300) and weight table
        # Build in row blocks to keep peak build memory tight!
        mono_mat = torch.empty((self.N, self.N), dtype=torch.int32, device=self.device)
        blk = 256
        for a0 in range(0, self.N, blk):
            a1 = min(self.N, a0 + blk)
            # [B, N, 4]
            pa_i = pi[a0:a1, None].expand(a1 - a0, self.N)
            pa_j = pj[a0:a1, None].expand(a1 - a0, self.N)
            pb_i = pi[None, :].expand(a1 - a0, self.N)
            pb_j = pj[None, :].expand(a1 - a0, self.N)
            quad = torch.stack([pa_i, pa_j, pb_i, pb_j], dim=2)
            quad, _ = torch.sort(quad, dim=2)
            q0, q1, q2, q3 = quad[:, :, 0], quad[:, :, 1], quad[:, :, 2], quad[:, :, 3]
            p_idx = (q0 * (2 * self.M - q0 + 1)) // 2 + (q1 - q0)
            L = self.M - q1
            da = q2 - q1
            m_idx = pair_off[p_idx] + (da * (2 * L - da + 1)) // 2 + (q3 - q2)
            mono_mat[a0:a1] = m_idx.to(torch.int32)

        self.mono_mat = mono_mat  # [N, N] int32
        self.c_pair = c_pair

        # Upper-triangular flat indices for cuSPARSE A_csr [m, nnz_tri]
        tri_r, tri_c = torch.triu_indices(self.N, self.N, offset=0, device=self.device)
        self.tri_r = tri_r
        self.tri_c = tri_c
        mono_tri = mono_mat[tri_r, tri_c].long()  # [nnz_tri]
        val_tri = c_pair[tri_r] * c_pair[tri_c]
        val_tri = torch.where(tri_r == tri_c, val_tri, 2.0 * val_tri)

        # Sort by monomial row to construct genuine cuSPARSE CSR matrix A_csr [m, nnz_tri]!
        order = torch.argsort(mono_tri)
        row_sorted = mono_tri[order]
        col_sorted = order.to(torch.int32)
        val_sorted = val_tri[order]
        counts = torch.bincount(row_sorted, minlength=self.m)
        crow = torch.zeros((self.m + 1,), dtype=torch.int32, device=self.device)
        torch.cumsum(counts, dim=0, out=crow[1:])
        self.A_csr = torch.sparse_csr_tensor(
            crow, col_sorted, val_sorted, size=(self.m, self.nnz_tri), dtype=torch.float64, device=self.device
        )
        del order, row_sorted, counts, mono_tri, val_tri
        self.build_time_s = float(time.perf_counter() - t0)

    def M_star(self, U: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        X = torch.mm(U.t(), U)                  # [N, N] cuBLAS GEMM
        x_tri = X[self.tri_r, self.tri_c]       # [nnz_tri]
        u = torch.mv(self.A_csr, x_tri)         # Real cuSPARSE CSR SpMV!
        if out is not None:
            out.copy_(u)
            return out
        return u

    def M_adj(self, y: torch.Tensor, U: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Gather dense A_y = y[mono_mat] * (c_pair c_pair^T) and apply cuBLAS GEMM!
        U_tilde = U * self.c_pair.unsqueeze(0)  # [r, N]
        A_y = y[self.mono_mat.long()]           # [N, N]
        G = torch.mm(U_tilde, A_y)              # [r, N] cuBLAS GEMM!
        G.mul_(self.c_pair.unsqueeze(0))
        if out is not None:
            out.copy_(G)
            return out
        return G


def solve_cdcs_single_eigh_direct(
    op: HomSphereOperator, p: torch.Tensor, max_iters: int = 80, rho: float = 2.0, time_budget_s: float = 60.0
) -> Dict[str, float]:
    """TRUE Single-eigh Direct-O(N^2) CDCS-sos ADMM (ZERO 3-split calls, ONLY 1 eigh/iter!)."""
    t0 = time.perf_counter()
    device = op.device
    N, m, M = op.N, op.m, op.M
    is_inhom_sph = not op.homogeneous
    torch.cuda.reset_peak_memory_stats(device)

    # Precompute direct O(N^2) mono_mat & c_mat ONCE!
    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()
    pair_off = op.tbl["pair_off"]
    mono_mat = torch.empty((N, N), dtype=torch.long, device=device)
    blk = 256
    for a0 in range(0, N, blk):
        a1 = min(N, a0 + blk)
        quad = torch.stack([
            pi[a0:a1, None].expand(a1 - a0, N),
            pj[a0:a1, None].expand(a1 - a0, N),
            pi[None, :].expand(a1 - a0, N),
            pj[None, :].expand(a1 - a0, N),
        ], dim=2)
        quad, _ = torch.sort(quad, dim=2)
        q0, q1, q2, q3 = quad[:, :, 0], quad[:, :, 1], quad[:, :, 2], quad[:, :, 3]
        p_idx = (q0 * (2 * M - q0 + 1)) // 2 + (q1 - q0)
        L = M - q1
        da = q2 - q1
        mono_mat[a0:a1] = pair_off[p_idx] + (da * (2 * L - da + 1)) // 2 + (q3 - q2)

    mono_flat = mono_mat.reshape(-1)
    c_mat = op.c_pair[:, None] * op.c_pair[None, :]
    c_flat = c_mat.reshape(-1)
    y_p = op.mul_w_inv(p)
    C = y_p[mono_mat] * c_mat

    dg_denom = op.gamma_denom_w
    u_buf = torch.empty((m,), dtype=torch.float64, device=device)

    def M_star_direct(A: torch.Tensor) -> torch.Tensor:
        u_buf.zero_()
        u_buf.scatter_add_(0, mono_flat, (A * c_mat).reshape(-1))
        return u_buf

    def M_adj_direct(y: torch.Tensor) -> torch.Tensor:
        return y[mono_mat] * c_mat

    X = torch.zeros((N, N), dtype=torch.float64, device=device)
    Z = torch.eye(N, dtype=torch.float64, device=device) * (op.tau / N)
    Y = torch.zeros((N, N), dtype=torch.float64, device=device)

    iters_done = 0
    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        iters_done = it
        # 1. Direct O(N^2) affine moment projection (ZERO eigh!)
        u = M_star_direct(Z - (Y + C) / rho)
        y = op.mul_w_inv(u)
        if is_inhom_sph:
            hs = op.S_sph(y)
            lam_p, _ = op.solve_hsph(hs, weighted=True, tol=1e-11)
            y.sub_(op.mul_w_inv(op.S_sph_T(lam_p)))
            err0 = 1.0 - float(y[0].item())
            corr = err0 / op.gamma_denom_w
            y[0] += corr * float(op.w_inv[0].item())
            y.sub_(op.mul_w_inv(op.S_sph_T(corr * op.u0_w)))
        else:
            err0 = 1.0 - op.dot_d_gamma(y)
            corr = err0 / dg_denom
            # y += corr * W^-1 d_gamma (sparse!)
            y.index_add_(0, op.d_gamma_idx, op.w_inv[op.d_gamma_idx] * op.d_gamma_val, alpha=corr)
        X = M_adj_direct(y)

        # 2. ONLY ONE dense eigh per iteration (unavoidable PSD cone projection)!
        W_mat = X + Y / rho
        ev, evec = torch.linalg.eigh(0.5 * (W_mat + W_mat.t()))
        Z = (evec * ev.clamp_min(0.0).unsqueeze(0)) @ evec.t()
        Y.add_(X - Z, alpha=rho)

        p_res = float(torch.linalg.norm(X - Z, ord="fro").item())
        if p_res < 1e-5 and it >= 10:
            break

    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    obj_val = float((C * X).sum().item())
    p_res = float(torch.linalg.norm(X - Z, ord="fro").item())
    del mono_mat, c_mat, C, X, Z, Y
    return {
        "iters": iters_done,
        "time_s": float(elapsed),
        "ms_per_iter": float(elapsed * 1000.0 / max(1, iters_done)),
        "peak_vram_gb": float(peak_gb),
        "obj_val": obj_val,
        "primal_res": p_res,
    }


# =============================================================================
# Main Step 1 Driver (Three Hard Kill-Gates)
# =============================================================================

def main():
    device = torch.device("cuda")
    t_all = time.perf_counter()
    results: Dict[str, object] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "float64",
            "allow_tf32": False,
            "seed": 101,
            "script": "stage0c_step1_killgates.py",
        },
        "gate1_fulldim_fam2_clarabel_n12": {},
        "gate1_fulldim_frontier_n120_250": {},
        "gate1_bqp_n15_diagnosis": {},
        "gate2_equalized_nozperp_and_fixed_specbm": {},
        "gate3_cusparse_csr_and_single_eigh_cdcs": {},
        "killgate_verdict": {},
    }

    # -------------------------------------------------------------------------
    # KILL-GATE 1A: True Full-n-Dim Fam2 vs Exact Clarabel IPM at n=12
    # -------------------------------------------------------------------------
    print("=== KILL-GATE 1A: True Full-n-Dim Fam2 vs Exact Clarabel IPM (n=12) ===", flush=True)
    op12 = HomSphereOperator(n=12, homogeneous=False, device=device, adjoint_mode="gather")
    for kind in ["dense_spiked_sphere", "wide_quadnet_fullrank"]:
        p, ub, irred = make_fam2_fulldim(op12, kind, seed=101)
        clar_opt = solve_clarabel_exact_sphere(op12, p)
        solver = TriSOSDualSolver(op12, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=12, seed=101)
        res = solver.solve(p, max_outer=30, max_inner=80, tol_perp=1e-7, tol_gap=1e-7, time_budget_s=60.0)
        lb = res["cert"]["best_sound_lb"]
        err = abs(lb - clar_opt)
        rec = {
            "n": 12, "N": op12.N, "m": op12.m, "irred": irred,
            "primal_ub": ub, "clarabel_opt": clar_opt,
            "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
            "abs_err_vs_clarabel": err,
            "best_kernel_res": res["cert"]["best_kernel_residual_fro"],
            "time_s": res["total_time_s"],
            "sound": bool(lb <= ub + 1e-6 and lb <= clar_opt + 1e-6),
        }
        results["gate1_fulldim_fam2_clarabel_n12"][kind] = rec
        print(
            f"  [G1A n=12 {kind}] Clarabel={clar_opt:+.8f} TriSOS={lb:+.8f} err={err:.2e} "
            f"eff_dim={irred['effective_dim']} nnz_frac={irred['dense_nnz_fraction']:.3f} sound={rec['sound']}",
            flush=True,
        )
    del op12
    gc.collect(); torch.cuda.empty_cache()
    _save(results)

    # -------------------------------------------------------------------------
    # KILL-GATE 1B: True Full-n-Dim Fam1 & Fam2 Scale-Up (n=120, 200, 250)
    # -------------------------------------------------------------------------
    print("\n=== KILL-GATE 1B: True Full-n-Dim Fam1 & Fam2 Scale-Up (n=120, 200, 250) ===", flush=True)
    for n in [120, 200, 250]:
        # Full-dim Fam1 multi_spike
        gc.collect(); torch.cuda.empty_cache()
        op_h = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p_h, ub_h = make_fam1_lowmem(op_h, "multi_spike", seed=101)
        uf_h = unfolding_spectral_bound(op_h, p_h, lanczos_steps=35, lanczos_block=4)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        res_h = TriSOSDualSolver(op_h, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
            p_h, max_outer=22, max_inner=55, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=180.0
        )
        pk_h = torch.cuda.max_memory_allocated(device) / (1024**3)
        lb_h = res_h["cert"]["best_sound_lb"]
        gap_h = abs(res_h["primal_moment_obj"] - lb_h) / max(1.0, abs(res_h["primal_moment_obj"]))
        cl_h = 100.0 * (lb_h - uf_h["gamma_unfolding"]) / max(1e-12, ub_h - uf_h["gamma_unfolding"])
        results["gate1_fulldim_frontier_n120_250"][f"fam1_multi_spike_n{n}"] = {
            "n": n, "N": op_h.N, "m": op_h.m, "primal_ub": ub_h, "unfolding_lb": uf_h["gamma_unfolding"],
            "moment_obj": res_h["primal_moment_obj"], "cert_lb": lb_h, "duality_gap": gap_h,
            "unfolding_gap_closed_pct": cl_h, "best_kernel_res": res_h["cert"]["best_kernel_residual_fro"],
            "time_s": res_h["total_time_s"], "peak_vram_gb": pk_h, "sound": bool(lb_h <= ub_h + 1e-6),
        }
        print(f"  [G1B Fam1 multi_spike n={n}] t={res_h['total_time_s']:.2f}s gap={gap_h:.2e} closed={cl_h:.2f}% vram={pk_h:.2f}GB sound={lb_h <= ub_h + 1e-6}", flush=True)
        del op_h, p_h, res_h
        gc.collect(); torch.cuda.empty_cache()

        # Full-dim Fam2 (dense_spiked_sphere & wide_quadnet_fullrank)
        op_s = HomSphereOperator(n=n, homogeneous=False, device=device, adjoint_mode="gather")
        for kind in ["dense_spiked_sphere", "wide_quadnet_fullrank"]:
            p_s, ub_s, irred = make_fam2_fulldim(op_s, kind, seed=101)
            uf_s = unfolding_spectral_bound(op_s, p_s, lanczos_steps=35, lanczos_block=4)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            res_s = TriSOSDualSolver(op_s, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
                p_s, max_outer=22, max_inner=55, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=210.0
            )
            pk_s = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb_s = res_s["cert"]["best_sound_lb"]
            gap_s = abs(res_s["primal_moment_obj"] - lb_s) / max(1.0, abs(res_s["primal_moment_obj"]))
            cl_s = 100.0 * (lb_s - uf_s["gamma_unfolding"]) / max(1e-12, ub_s - uf_s["gamma_unfolding"])
            results["gate1_fulldim_frontier_n120_250"][f"fam2_{kind}_n{n}"] = {
                "n": n, "N": op_s.N, "m": op_s.m, "irred": irred,
                "primal_ub": ub_s, "unfolding_lb": uf_s["gamma_unfolding"],
                "moment_obj": res_s["primal_moment_obj"], "cert_lb": lb_s, "duality_gap": gap_s,
                "unfolding_gap_closed_pct": cl_s, "best_kernel_res": res_s["cert"]["best_kernel_residual_fro"],
                "time_s": res_s["total_time_s"], "peak_vram_gb": pk_s, "sound": bool(lb_s <= ub_s + 1e-6),
            }
            print(
                f"  [G1B Fam2 {kind:22s} n={n}] t={res_s['total_time_s']:.2f}s gap={gap_s:.2e} "
                f"closed={cl_s:.2f}% vram={pk_s:.2f}GB sound={lb_s <= ub_s + 1e-6}",
                flush=True,
            )
            del p_s, res_s
            gc.collect(); torch.cuda.empty_cache()
        del op_s
        gc.collect(); torch.cuda.empty_cache()
        _save(results)

    # -------------------------------------------------------------------------
    # KILL-GATE 1C: 5-Min BQP n=15 Root-Cause Diagnosis vs Clarabel
    # -------------------------------------------------------------------------
    print("\n=== KILL-GATE 1C: BQP n=15 Root-Cause Diagnosis (scaled vs unscaled, high inner) ===", flush=True)
    for scaled_flag in [True, False]:
        op_b15 = BQPOperator(n=15, scaled=scaled_flag, norm_coords=scaled_flag, adjoint_mode="gather", device=device)
        p_c, p_raw, Q_np, c_np, ub = make_fam3_structured_qplib_bqp(op_b15, kind="blown_c5_qplib_bqp", seed=101)
        gw = solve_gw_lasserre1(Q_np, c_np, device=device)
        clar_opt = solve_clarabel_exact_bqp(op_b15, p_c)
        res_b = TriSOSDualSolver(op_b15, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=12, seed=101).solve(
            p_c, max_outer=35, max_inner=250, tol_perp=1e-7, tol_gap=1e-6, time_budget_s=60.0
        )
        lb_b = res_b["cert"]["best_sound_lb"]
        gap_b = abs(res_b["primal_moment_obj"] - lb_b) / max(1.0, abs(res_b["primal_moment_obj"]))
        key = f"blown_c5_n15_scaled={scaled_flag}"
        results["gate1_bqp_n15_diagnosis"][key] = {
            "scaled": scaled_flag, "primal_ub": ub, "gw_lb": gw["gw_lasserre1_lb"],
            "clarabel_opt": clar_opt, "moment_obj": res_b["primal_moment_obj"],
            "cert_lb": lb_b, "abs_err_vs_clarabel": abs(lb_b - clar_opt),
            "duality_gap": gap_b, "time_s": res_b["total_time_s"],
            "sound": bool(lb_b <= ub + 1e-6),
        }
        print(
            f"  [G1C {key}] Clarabel={clar_opt:+.6f} TriSOS={lb_b:+.6f} (err={abs(lb_b-clar_opt):.2e}, gap={gap_b:.2e}) "
            f"GW-L1={gw['gw_lasserre1_lb']:+.6f} t={res_b['total_time_s']:.2f}s",
            flush=True,
        )
        del op_b15
        gc.collect(); torch.cuda.empty_cache()
    _save(results)

    # -------------------------------------------------------------------------
    # KILL-GATE 2: 100% Equalized NoZperp & Fixed Exact-Subproblem SpecBM
    #              on True Full-n-Dim Fam1 & Fam2 (n=120, 200)
    # -------------------------------------------------------------------------
    print("\n=== KILL-GATE 2: 100% Fair NoZperp & Fixed Exact-Subproblem SpecBM (n=120, 200) ===", flush=True)
    for fam, is_hom, kind, n_list in [
        ("fam1", True, "multi_spike", [120, 200]),
        ("fam2", False, "dense_spiked_sphere", [120, 200]),
        ("fam2", False, "wide_quadnet_fullrank", [120, 200]),
    ]:
        for n in n_list:
            gc.collect(); torch.cuda.empty_cache()
            op = HomSphereOperator(n=n, homogeneous=is_hom, device=device, adjoint_mode="gather")
            if is_hom:
                p, ub = make_fam1_lowmem(op, kind, seed=101)
            else:
                p, ub, _ = make_fam2_fulldim(op, kind, seed=101)
            tol_g = 1e-5 if is_hom else 1e-4

            # Arm 1: TriSOS-Dual (use_zperp=True)
            r_ts = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
                p, max_outer=25, max_inner=55, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=120.0
            )
            lb_ts = r_ts["cert"]["best_sound_lb"]
            gap_ts = abs(r_ts["primal_moment_obj"] - lb_ts) / max(1.0, abs(r_ts["primal_moment_obj"]))

            # Arm 2: 100% Line-for-Line Equalized NoZperp (use_zperp=False!)
            r_nz = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=False, rank_init=4, rank_max=8, seed=101).solve(
                p, max_outer=25, max_inner=55, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=120.0
            )
            lb_nz = r_nz["cert"]["best_sound_lb"]
            gap_nz = abs(r_nz["primal_moment_obj"] - lb_nz) / max(1.0, abs(r_nz["primal_moment_obj"]))

            # Arm 3: Fixed Exact-Subproblem SpecBM (bundle_max=8 at n=120, 6 at n=200)
            r_sb = run_specbm_fixed_steelman(
                op, p, max_outer=35, bundle_max=(8 if n == 120 else 6),
                tol_perp=1e-5, tol_gap=tol_g, time_budget_s=120.0, seed=101,
            )

            key = f"{fam}_{kind}_n{n}"
            results["gate2_equalized_nozperp_and_fixed_specbm"][key] = {
                "n": n, "primal_ub": ub,
                "trisos_dual": {
                    "time_s": r_ts["total_time_s"], "outer": r_ts["total_outer"],
                    "cert_lb": lb_ts, "duality_gap": gap_ts,
                    "best_kernel_res": r_ts["cert"]["best_kernel_residual_fro"],
                    "sound": bool(lb_ts <= ub + 1e-6),
                },
                "nozperp_equalized": {
                    "time_s": r_nz["total_time_s"], "outer": r_nz["total_outer"],
                    "cert_lb": lb_nz, "duality_gap": gap_nz,
                    "best_kernel_res": r_nz["cert"]["best_kernel_residual_fro"],
                    "sound": bool(lb_nz <= ub + 1e-6),
                },
                "specbm_fixed_exact": r_sb,
                "speedup_vs_nozperp_x": r_nz["total_time_s"] / max(1e-9, r_ts["total_time_s"]),
                "speedup_vs_specbm_x": r_sb["time_s"] / max(1e-9, r_ts["total_time_s"]),
            }
            print(
                f"  [G2 {key:30s}] TriSOS={r_ts['total_time_s']:5.2f}s (o={r_ts['total_outer']:2d}, gap={gap_ts:.2e}) | "
                f"FairNoZperp={r_nz['total_time_s']:5.2f}s (o={r_nz['total_outer']:2d}, gap={gap_nz:.2e}, {r_nz['total_time_s']/max(1e-9,r_ts['total_time_s']):.2f}x) | "
                f"FixedSpecBM={r_sb['time_s']:5.2f}s (o={r_sb['outer_iters']:2d}, gap={r_sb['duality_gap']:.2e}, {r_sb['time_s']/max(1e-9,r_ts['total_time_s']):.2f}x)",
                flush=True,
            )
            del op, p
            gc.collect(); torch.cuda.empty_cache()
            _save(results)

    # -------------------------------------------------------------------------
    # KILL-GATE 3: Real cuSPARSE CSR SpMV + cuBLAS GEMM (E1, with warmup) &
    #              True Single-eigh Direct-O(N^2) CDCS-sos ADMM (E4)
    # -------------------------------------------------------------------------
    print("\n=== KILL-GATE 3: Real cuSPARSE CSR (E1) + Single-eigh Direct CDCS (E4) ===", flush=True)
    g3_e1, g3_e4 = {}, {}
    for n in [60, 100, 150, 200]:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        hom_op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p, ub = make_fam1_lowmem(hom_op, "multi_spike", seed=101)
        U4 = torch.randn((4, hom_op.N), dtype=torch.float64, device=device)
        z_p = hom_op.mul_w_inv(p)
        u_tmp = torch.empty((hom_op.m,), dtype=torch.float64, device=device)
        g_tmp = torch.empty_like(U4)

        # Warmed TriSOS 3-split kernel timing
        ts_fwd = cuda_event_ms(lambda: hom_op.M_star(U4, out=u_tmp), warmup=5, reps=10)
        ts_adj = cuda_event_ms(lambda: hom_op.M_adj(z_p, U4, out=g_tmp), warmup=5, reps=10)
        ts_pair = ts_fwd + ts_adj
        del u_tmp, g_tmp

        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        r_ts = TriSOSDualSolver(hom_op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
            p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0
        )
        ts_vram = torch.cuda.max_memory_allocated(device) / (1024**3)

        # Real cuSPARSE CSR + cuBLAS GEMM operator
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        try:
            csr_op = CuSparseExplicitOperator(hom_op)
            csr_fwd = cuda_event_ms(lambda: csr_op.M_star(U4), warmup=5, reps=10)
            csr_adj = cuda_event_ms(lambda: csr_op.M_adj(z_p, U4), warmup=5, reps=10)
            csr_pair = csr_fwd + csr_adj
            csr_solve_s = None
            if n <= 150:
                class _CSRProxy:
                    def __getattr__(self, name):
                        return getattr(hom_op, name)
                    def M_star(self, R, out=None):
                        return csr_op.M_star(R, out=out)
                    def M_adj(self, y, R, out=None, mode=None):
                        return csr_op.M_adj(y, R, out=out)
                r_csr = TriSOSDualSolver(_CSRProxy(), precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
                    p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0
                )
                csr_solve_s = r_csr["total_time_s"]
            csr_vram = torch.cuda.max_memory_allocated(device) / (1024**3)
            g3_e1[f"n={n}"] = {
                "n": n, "N": hom_op.N, "m": hom_op.m, "nnz_tri": csr_op.nnz_tri,
                "trisos_fwd_ms": ts_fwd, "trisos_adj_ms": ts_adj, "trisos_pair_ms": ts_pair,
                "cusparse_fwd_ms": csr_fwd, "cusparse_adj_ms": csr_adj, "cusparse_pair_ms": csr_pair,
                "pair_speedup_vs_cusparse_x": csr_pair / max(1e-9, ts_pair),
                "cusparse_build_s": csr_op.build_time_s,
                "trisos_solve_s": r_ts["total_time_s"],
                "cusparse_solve_s": csr_solve_s,
                "trisos_peak_vram_gb": ts_vram,
                "cusparse_peak_vram_gb": csr_vram,
                "vram_ratio_cusparse_over_trisos_x": csr_vram / max(1e-9, ts_vram),
                "oom": False,
            }
            print(
                f"  [G3 E1 cuSPARSE n={n:3d}] pair: TriSOS={ts_pair:5.2f}ms vs cuSPARSE+GEMM={csr_pair:6.2f}ms ({csr_pair/ts_pair:.2f}x) | "
                f"build={csr_op.build_time_s:.2f}s solve={r_ts['total_time_s']:.2f}s vs {csr_solve_s} | "
                f"VRAM: {ts_vram:.2f}GB vs {csr_vram:.2f}GB ({csr_vram/max(1e-9,ts_vram):.1f}x)",
                flush=True,
            )
            del csr_op
        except torch.cuda.OutOfMemoryError:
            g3_e1[f"n={n}"] = {"n": n, "N": hom_op.N, "m": hom_op.m, "oom": True, "trisos_pair_ms": ts_pair, "trisos_peak_vram_gb": ts_vram}
            print(f"  [G3 E1 cuSPARSE n={n:3d}] OOM! TriSOS={ts_pair:.2f}ms / {ts_vram:.2f}GB", flush=True)
        gc.collect(); torch.cuda.empty_cache()

        # True Single-eigh Direct-O(N^2) CDCS-sos ADMM at n=60, 100, 120 (run n=120 separately below!)
        if n in (60, 100):
            cd_res = solve_cdcs_single_eigh_direct(hom_op, p, max_iters=60, rho=2.0, time_budget_s=60.0)
            g3_e4[f"n={n}"] = {**cd_res, "trisos_solve_s": r_ts["total_time_s"], "trisos_peak_vram_gb": ts_vram}
            print(
                f"  [G3 E4 Single-eigh CDCS n={n:3d}] {cd_res['iters']} it in {cd_res['time_s']:.2f}s "
                f"({cd_res['ms_per_iter']:.1f}ms/it, res={cd_res['primal_res']:.2e}, vram={cd_res['peak_vram_gb']:.2f}GB) "
                f"vs TriSOS={r_ts['total_time_s']:.2f}s ({ts_vram:.2f}GB)",
                flush=True,
            )
        del hom_op, p, U4, z_p
        gc.collect(); torch.cuda.empty_cache()

    # Also run Single-eigh Direct CDCS at n=120!
    op120 = HomSphereOperator(n=120, homogeneous=True, device=device, adjoint_mode="gather")
    p120, _ = make_fam1_lowmem(op120, "multi_spike", seed=101)
    r_ts120 = TriSOSDualSolver(op120, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
        p120, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0
    )
    cd120 = solve_cdcs_single_eigh_direct(op120, p120, max_iters=60, rho=2.0, time_budget_s=60.0)
    g3_e4["n=120"] = {**cd120, "trisos_solve_s": r_ts120["total_time_s"]}
    print(
        f"  [G3 E4 Single-eigh CDCS n=120] {cd120['iters']} it in {cd120['time_s']:.2f}s "
        f"({cd120['ms_per_iter']:.1f}ms/it, res={cd120['primal_res']:.2e}, vram={cd120['peak_vram_gb']:.2f}GB) "
        f"vs TriSOS={r_ts120['total_time_s']:.2f}s",
        flush=True,
    )
    del op120, p120
    gc.collect(); torch.cuda.empty_cache()

    results["gate3_cusparse_csr_and_single_eigh_cdcs"] = {"e1_cusparse_csr": g3_e1, "e4_single_eigh_cdcs": g3_e4}
    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_all)
    _save(results)
    print(f"\nSaved Step 1 Kill-Gates to {OUT_PATH} in {results['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
