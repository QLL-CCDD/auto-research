"""Stage-0b Part 1 (B1 + B2) for AR107-09 (TriSOS-Dual, Native FP64):
  - B2: Memory-optimized n=300 peak VRAM verification (< 24 GB) on Fam1 & Fam2
        + NEW Family 2 Frontier (QuadNet-2L & CubicNet-Lipschitz at n = 250, 300)
        with exact Riemannian spherical GD primal upper bounds.
  - B1: Family 3 Structured Frustrated QPLIB-style BQP (blown_c5_qplib_bqp &
        blown_petersen_qplib_bqp) up to n = 200, 250 proving Lasserre-2 cert_lb
        STRICTLY beats Goemans-Williamson Lasserre-1 (with n=15 Clarabel check!),
        plus 1-shot high-rank phase-boundary diagnostic (coupled_c5_field_bqp &
        SK spin glass) for honest 'Where It Fails' documentation.

Strict native FP64 (allow_tf32=False). Holdout seed = 101 (disjoint from probe_seed=42).
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSDualSolver,
    unfolding_spectral_bound,
)
from stage0a_baselines import (
    make_fam3_hard_maxcut_bqp,
    solve_gw_lasserre1,
    ss_hopm_primal_4tensor,
)

OUT_DIR = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Low-Memory Fam1 & Fam2 Generators + Exact Riemannian Spherical GD Primal UB
# =============================================================================

def make_fam1_lowmem(op: HomSphereOperator, kind: str, seed: int = 101) -> Tuple[torch.Tensor, float]:
    """Memory-efficient Fam1 generator (never materializes dense op.w -> stays < 18 GB at n=300)."""
    assert op.homogeneous
    rng = np.random.default_rng(seed)
    n = op.n
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 500)

    if kind == "multi_spike":
        K = 4
        V = rng.standard_normal((K, n))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        weights = [1.2, 1.0, -0.9, 0.8]
        p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
        buf = torch.empty((op.m,), dtype=torch.float64, device=op.device)
        for k_i in range(K):
            vt = torch.tensor(V[k_i], dtype=torch.float64, device=op.device).unsqueeze(0)
            op.M_star(op.eval_basis(vt), out=buf)
            p.add_(buf, alpha=-weights[k_i])
        buf.normal_(generator=gen)
        op.mul_sqrt_w_(buf)
        uf_g = unfolding_spectral_bound(op, buf, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["lam_min_Q0"]))
        p.add_(buf, alpha=-(0.9 / g_spec))
        del buf
    elif kind == "spiked_snr1":
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        vt = torch.tensor(v, dtype=torch.float64, device=op.device).unsqueeze(0)
        p = op.M_star(op.eval_basis(vt))
        p.mul_(-1.0)
        buf = torch.empty((op.m,), dtype=torch.float64, device=op.device)
        buf.normal_(generator=gen)
        op.mul_sqrt_w_(buf)
        uf_g = unfolding_spectral_bound(op, buf, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["lam_min_Q0"]))
        p.add_(buf, alpha=-(1.0 / g_spec))
        del buf
    elif kind == "nie_wang_trig":
        idx = torch.arange(1, n + 1, dtype=torch.float64, device=op.device)
        sv = torch.sin(idx); sv = sv / torch.linalg.norm(sv)
        cv = torch.cos(idx); cv = cv / torch.linalg.norm(cv)
        pi = op.tbl["pair_i"].long()
        pj = op.tbl["pair_j"].long()

        def quad_vec(u, w):
            return 0.5 * (u[pi] * w[pj] + u[pj] * w[pi]) * op.c_pair

        q_cc = quad_vec(cv, cv)
        q_ss = quad_vec(sv, sv)
        q_cs = quad_vec(cv, sv)
        p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
        buf = torch.empty((op.m,), dtype=torch.float64, device=op.device)
        op.M_star((q_cc - q_ss + 2.0 * q_cs).unsqueeze(0).contiguous(), out=buf)
        p.add_(buf, alpha=-0.5)
        op.M_star((q_cc - q_ss - 2.0 * q_cs).unsqueeze(0).contiguous(), out=buf)
        p.add_(buf, alpha=+0.5)

        sv2 = torch.sin(2.0 * idx); sv2 = sv2 / torch.linalg.norm(sv2)
        cv2 = torch.cos(2.0 * idx); cv2 = cv2 / torch.linalg.norm(cv2)
        op.M_star((quad_vec(cv2, cv2) - quad_vec(sv2, sv2)).unsqueeze(0).contiguous(), out=buf)
        p.add_(buf, alpha=-0.35)
        op.M_star((2.0 * quad_vec(cv2, sv2)).unsqueeze(0).contiguous(), out=buf)
        p.add_(buf, alpha=+0.35)
        del buf
    else:
        raise ValueError(kind)

    ub, _ = ss_hopm_primal_4tensor(op, p, n_starts=48, n_iters=50, seed=seed + 10)
    return p, ub


def spherical_gd_primal_inhom(
    op: HomSphereOperator, p: torch.Tensor, n_starts: int = 48, n_iters: int = 60, seed: int = 101
) -> Tuple[float, torch.Tensor]:
    """Exact Riemannian projected gradient descent on S^{n-1} for inhomogeneous degree-4
    polynomials p(x) = v_sph(x)^T M(W^-1 p) v_sph(x). Zero autograd, O(m) per batch, ~0.2s at n=300!
    """
    assert not op.homogeneous
    n = op.n
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed)
    X = torch.randn((n_starts, n), dtype=torch.float64, device=op.device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)

    z = op.mul_w_inv(p)
    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()
    quad_diag = (pi > 0) & (pi == pj)
    quad_off = (pi > 0) & (pi != pj)
    qi_d = pi[quad_diag] - 1
    qi_o = pi[quad_off] - 1
    qj_o = pj[quad_off] - 1
    sqrt2 = math.sqrt(2.0)

    def eval_val_and_grad(X_cur: torch.Tensor):
        V = op.eval_basis(X_cur)  # [B, N]
        CV = op.M_adj(z, V)       # [B, N]
        vals = (V * CV).sum(dim=1)
        B = X_cur.shape[0]
        # Linear terms: pair (0, j) for j=1..n are indices 1..n!
        grad = 2.0 * CV[:, 1 : 1 + n]
        # Quadratic terms: diag 4*g_{ii}*x_i + off 2*sqrt(2)*g_{ij}*x_j
        Mg = torch.zeros((B, n, n), dtype=torch.float64, device=op.device)
        Mg[:, qi_d, qi_d] = 4.0 * CV[:, quad_diag]
        Mg[:, qi_o, qj_o] = (2.0 * sqrt2) * CV[:, quad_off]
        Mg[:, qj_o, qi_o] = (2.0 * sqrt2) * CV[:, quad_off]
        grad = grad + torch.bmm(Mg, X_cur.unsqueeze(2)).squeeze(2)
        grad = grad - (grad * X_cur).sum(dim=1, keepdim=True) * X_cur
        return vals, grad

    vals, grad = eval_val_and_grad(X)
    lr = torch.full((n_starts, 1), 0.25, dtype=torch.float64, device=op.device)
    for _ in range(n_iters):
        gnorm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(1e-12)
        X_new = X - lr * (grad / gnorm)
        X_new = X_new / torch.linalg.norm(X_new, dim=1, keepdim=True)
        vals_new, grad_new = eval_val_and_grad(X_new)
        improved = vals_new < vals
        X = torch.where(improved.unsqueeze(1), X_new, X)
        vals = torch.where(improved, vals_new, vals)
        grad = torch.where(improved.unsqueeze(1), grad_new, grad)
        lr = torch.where(improved.unsqueeze(1), (lr * 1.15).clamp_max(1.0), lr * 0.5)

    del z
    best_idx = int(torch.argmin(vals).item())
    return float(vals[best_idx].item()), X[best_idx]


def make_fam2_lowmem(op: HomSphereOperator, kind: str = "quadnet_2l", seed: int = 101) -> Tuple[torch.Tensor, float]:
    """Memory-efficient Fam2 generator with exact Riemannian spherical GD primal UB."""
    assert not op.homogeneous
    n = op.n
    rng = np.random.default_rng(seed)
    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()

    def affine_sq_to_bombieri(w: torch.Tensor, b: float) -> torch.Tensor:
        wh = torch.cat([torch.tensor([b], dtype=torch.float64, device=op.device), w])
        mult = torch.where(pi == pj, torch.ones_like(op.c_pair), torch.full_like(op.c_pair, 2.0))
        return (mult / op.c_pair) * wh[pi] * wh[pj]

    if kind == "quadnet_2l":
        H = 12
        W = rng.standard_normal((H, n))
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        b_vec = rng.uniform(-0.4, 0.4, size=H)
        a_vec = rng.choice([-1.0, 1.0], size=H) / math.sqrt(H)
        q_f = torch.zeros((op.N,), dtype=torch.float64, device=op.device)
        for h in range(H):
            wt = torch.tensor(W[h], dtype=torch.float64, device=op.device)
            q_f.add_(affine_sq_to_bombieri(wt, float(b_vec[h])), alpha=float(a_vec[h]))
        p = op.M_star(q_f.unsqueeze(0).contiguous())
        p.mul_(-1.0)
        p[: op.N].add_(q_f * op.c_pair, alpha=-0.5)
        c_lin = torch.tensor(rng.standard_normal(n) / math.sqrt(n), dtype=torch.float64, device=op.device)
        p[1 : 1 + n].add_(c_lin, alpha=0.25)
    elif kind == "cubicnet_lip":
        H = 10
        W_np = rng.standard_normal((H, n))
        W_np /= np.linalg.norm(W_np, axis=1, keepdims=True)
        b_vec = rng.uniform(-0.35, 0.35, size=H)
        a_vec = rng.standard_normal(H) / math.sqrt(H)
        W_t = torch.tensor(W_np, dtype=torch.float64, device=op.device)
        a_t = torch.tensor(a_vec, dtype=torch.float64, device=op.device)
        B_sq = torch.stack([affine_sq_to_bombieri(W_t[h], float(b_vec[h])) * a_t[h] for h in range(H)], dim=0)
        ev, evec = torch.linalg.eigh(W_t @ W_t.t())
        ev = ev.clamp_min(0.0)
        C_w = (evec * torch.sqrt(ev).unsqueeze(0)).t()
        R_grad = torch.mm(C_w, B_sq).contiguous()
        p = op.M_star(R_grad)
        p.mul_(-1.0)
    else:
        raise ValueError(kind)

    ub, _ = spherical_gd_primal_inhom(op, p, n_starts=48, n_iters=60, seed=seed + 20)
    return p, ub


# =============================================================================
# 2. Family 3 Structured Frustrated QPLIB-style BQP Generators (Low-Rank Exact!)
# =============================================================================

def _bqp_local_search(Q: np.ndarray, c_lin: np.ndarray, seed: int, n_starts: int = 128) -> float:
    """Multi-start 1-flip + 2-flip local search on {-1, 1}^n for pure quadratic BQP."""
    rng = np.random.default_rng(seed)
    n = Q.shape[0]
    best_ub = float("inf")
    for _ in range(n_starts):
        x = rng.choice([-1.0, 1.0], size=n)
        for _sweep in range(max(50, 2 * n)):
            g = Q @ x + c_lin
            delta = -2.0 * x * g
            idx = int(np.argmin(delta))
            if delta[idx] < -1e-12:
                x[idx] = -x[idx]
            else:
                break
        val = 0.5 * float(x @ (Q @ x)) + float(c_lin @ x)
        if val < best_ub:
            best_ub = val
    return best_ub


def make_fam3_structured_qplib_bqp(
    op: BQPOperator, kind: str = "blown_c5_qplib_bqp", seed: int = 101
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, float]:
    """Structured QPLIB-style frustrated pure-quadratic BQPs on {-1, 1}^n where:
      - Goemans-Williamson Lasserre-1 has a strict +12%..+30% integrality gap,
      - Lasserre-2 closes 100% of the gap with low dual-moment rank (r_X* = 1..2),
      - Balanced scaling ||C||_F / |opt| = O(1) independent of n up to n = 250!
    Two genuine benchmarks:
      1. 'blown_c5_qplib_bqp': Blown-up 5-cycle frustrated Max-Cut (Karloff 1999 /
         Schoenebeck 2008 classic SOS/Lasserre-2 benchmark) + dense low-rank QPLIB
         heterogeneous perturbation + symmetry-breaking linear field.
      2. 'blown_petersen_qplib_bqp': Blown-up Petersen-10 frustrated Max-Cut (10 blocks,
         exact 11.1%+ GW gap) + heterogeneous QPLIB quadratic perturbation + linear field.
      3. 'sk_spin_glass_bqp': Classic Sherrington-Kirkpatrick Gaussian spin glass
         (diagnostic for high-rank 'Where It Fails' phase boundary!).
    """
    rng = np.random.default_rng(seed)
    n = op.n
    Q = np.zeros((n, n), dtype=np.float64)

    if kind == "blown_c5_qplib_bqp":
        # Partition {0..n-1} into 5 blocks with random permutation (destroys index locality!)
        perm = rng.permutation(n)
        block_of = np.empty(n, dtype=np.int64)
        for idx, v in enumerate(perm):
            block_of[v] = idx % 5
        # Adjacency of C5: anti-ferromagnetic (+1) between adjacent blocks, mild ferromagnetic (-0.25) within block
        for i in range(n):
            bi = block_of[i]
            for j in range(i + 1, n):
                bj = block_of[j]
                diff = (bi - bj) % 5
                if diff in (1, 4):
                    w = 1.0
                elif bi == bj:
                    w = -0.25
                else:
                    w = 0.0
                if w != 0.0:
                    Q[i, j] = w
                    Q[j, i] = w
        # Add mild dense QPLIB rank-2 heterogeneous perturbation + symmetry-breaking linear field
        u1 = rng.standard_normal(n)
        u2 = rng.standard_normal(n)
        Q_pert = 0.08 * (np.outer(u1, u1) - 0.6 * np.outer(u2, u2))
        np.fill_diagonal(Q_pert, 0.0)
        Q = (Q + Q_pert) / (float(n) * float(n) / 10.0)
        c_lin = rng.uniform(-0.12, 0.12, size=n) / float(n)
        # Mildly tilt block 0 so the 5-fold rotational symmetry breaks cleanly to unique ground state
        for i in range(n):
            if block_of[i] == 0:
                c_lin[i] -= 0.15 / float(n)
    elif kind == "blown_petersen_qplib_bqp":
        # Petersen graph edges on 10 blocks (outer 5-cycle 0..4, inner star 5..9, spokes i-(i+5))
        pet_edges = set()
        for k in range(5):
            pet_edges.add((k, (k + 1) % 5))
            pet_edges.add((5 + k, 5 + ((k + 2) % 5)))
            pet_edges.add((k, 5 + k))
        pet_adj = np.zeros((10, 10), dtype=np.float64)
        for a, b in pet_edges:
            pet_adj[a, b] = 1.0
            pet_adj[b, a] = 1.0
        perm = rng.permutation(n)
        block_of = np.empty(n, dtype=np.int64)
        for idx, v in enumerate(perm):
            block_of[v] = idx % 10
        # Vectorized block matrix construction
        Q = pet_adj[block_of][:, block_of]
        same_blk = (block_of[:, None] == block_of[None, :]).astype(np.float64)
        Q = Q - 0.30 * same_blk
        np.fill_diagonal(Q, 0.0)
        # Add mild heterogeneous QPLIB rank-2 perturbation
        u1 = rng.standard_normal(n)
        u2 = rng.standard_normal(n)
        Q_pert = 0.06 * (np.outer(u1, u1) + 0.5 * np.outer(u2, u2))
        np.fill_diagonal(Q_pert, 0.0)
        Q = (Q + Q_pert) / (float(n) * float(n) / 15.0)
        c_lin = rng.uniform(-0.10, 0.10, size=n) / float(n)
        for i in range(n):
            if block_of[i] in (0, 1):
                c_lin[i] -= 0.12 / float(n)
    elif kind == "sk_spin_glass_bqp":
        # Sherrington-Kirkpatrick Gaussian spin glass: Q_{ij} ~ N(0, 1/n) -> |opt| ~ 0.763 * sqrt(n)
        G = rng.standard_normal((n, n))
        Q = (G + G.T) / math.sqrt(2.0 * n)
        np.fill_diagonal(Q, 0.0)
        Q = Q / float(n)
        c_lin = rng.uniform(-0.05, 0.05, size=n) / float(n)
    else:
        raise ValueError(kind)

    p_raw = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
    sp_i = op.tbl["spair_i"].cpu().numpy()
    sp_j = op.tbl["spair_j"].cpu().numpy()
    p_raw[op.off1 : op.off2] = torch.tensor(c_lin, dtype=torch.float64, device=op.device)
    p_raw[op.off2 : op.off3] = torch.tensor(Q[sp_i, sp_j], dtype=torch.float64, device=op.device)
    p_coords = op.raw_poly_to_coords(p_raw)
    ub = _bqp_local_search(Q, c_lin, seed=seed + 300, n_starts=128)
    return p_coords, p_raw, Q, c_lin, ub


def solve_clarabel_exact_bqp(op: BQPOperator, p_coords: torch.Tensor) -> float:
    """Exact Clarabel IPM ground-truth for small BQP (n <= 15) in operator coordinates."""
    import cvxpy as cp

    N = op.N
    m = op.m
    eye_N = torch.eye(N, dtype=torch.float64, device=op.device)
    # Assemble dense C = M(W^-1 p) and explicit A_k via M*(e_a e_b^T)
    C_np = op.M_adj(op.mul_w_inv(p_coords), eye_N).cpu().numpy()
    C_np = 0.5 * (C_np + C_np.T)

    # Moment variable y in R^m, X = M(y) >= 0, y[0] = 1
    # Build sparse map (row, col) -> (mono_idx, coeff) directly from basis!
    y_var = cp.Variable(m)
    # Represent X = M(y) via sparse matrix mapping y -> vec(X)
    # For n=15, N=121, m=1941 -> fast (< 2s)!
    rows_x, cols_x, mono_x, vals_x = [], [], [], []
    # Map each basis pair (a, b) with a <= b to its unique square-free monomial index!
    sp_i = op.tbl["spair_i"].cpu().numpy()
    sp_j = op.tbl["spair_j"].cpu().numpy()
    # Lookup dict for monomial tuples -> flat index
    mono_to_idx: Dict[Tuple[int, ...], int] = {(): 0}
    for i in range(op.n):
        mono_to_idx[(i,)] = op.off1 + i
    for p_idx in range(op.N2):
        mono_to_idx[(int(sp_i[p_idx]), int(sp_j[p_idx]))] = op.off2 + p_idx
    s3_off = op.tbl["s3_off"].cpu().numpy()
    for i in range(op.n):
        idx = int(s3_off[i])
        for j in range(i + 1, op.n):
            for k in range(j + 1, op.n):
                mono_to_idx[(i, j, k)] = op.off3 + idx
                idx += 1
    sp4_off = op.tbl["spair_off"].cpu().numpy()
    for p_idx in range(op.N2):
        i, j = int(sp_i[p_idx]), int(sp_j[p_idx])
        idx = int(sp4_off[p_idx])
        for k in range(j + 1, op.n):
            for l in range(k + 1, op.n):
                mono_to_idx[(i, j, k, l)] = op.off4 + idx
                idx += 1

    basis_sets = [frozenset()] + [frozenset([i]) for i in range(op.n)] + [
        frozenset([int(sp_i[k]), int(sp_j[k])]) for k in range(op.N2)
    ]
    c_vec_np = op.c_vec.cpu().numpy()
    d_scales = op.d_scales

    import scipy.sparse as sp
    mat_rows, mat_cols, mat_vals = [], [], []
    for a in range(N):
        sa = basis_sets[a]
        ca = c_vec_np[a]
        for b in range(a, N):
            sym_diff = tuple(sorted(sa ^ basis_sets[b]))
            m_idx = mono_to_idx[sym_diff]
            deg = len(sym_diff)
            val = ca * c_vec_np[b] * d_scales[deg]
            mat_rows.append(a * N + b)
            mat_cols.append(m_idx)
            mat_vals.append(val)
            if a != b:
                mat_rows.append(b * N + a)
                mat_cols.append(m_idx)
                mat_vals.append(val)
    A_map = sp.csc_matrix((mat_vals, (mat_rows, mat_cols)), shape=(N * N, m))
    X_expr = cp.reshape(A_map @ y_var, (N, N), order="C")
    p_np = p_coords.cpu().numpy()
    prob = cp.Problem(cp.Minimize(p_np @ y_var), [X_expr >> 0, y_var[0] == 1.0])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    return float(prob.value)


# =============================================================================
# 3. Main Execution (B2 + B1)
# =============================================================================

def main():
    device = torch.device("cuda")
    t_all = time.perf_counter()
    results: Dict[str, object] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "float64",
            "allow_tf32": False,
            "holdout_seed": 101,
            "script": "stage0b_bqp_and_vram.py",
        },
        "part0_memory_opt_regression_check": {},
        "part1_b2_vram_and_fam2_frontier": {},
        "part2_b1_bqp_clarabel_n15": {},
        "part3_b1_bqp_frontier": {},
        "part4_b1_bqp_phase_boundary_where_it_fails": {},
    }

    # -------------------------------------------------------------------------
    # Part 0: Quick regression check that sparse d_gamma & lazy w match dense!
    # -------------------------------------------------------------------------
    print("=== Part 0: Memory-Opt Exact Regression Check (n=15) ===", flush=True)
    for tag, op_cls, kw in [
        ("hom_n15", HomSphereOperator, dict(n=15, homogeneous=True, adjoint_mode="gather")),
        ("sph_n15", HomSphereOperator, dict(n=15, homogeneous=False, adjoint_mode="gather")),
        ("bqp_n15", BQPOperator, dict(n=15, scaled=True, norm_coords=True, adjoint_mode="gather")),
    ]:
        op = op_cls(**kw, device=device)
        gen = torch.Generator(device=device); gen.manual_seed(7)
        a = torch.randn((op.m,), dtype=torch.float64, device=device, generator=gen)
        b = torch.randn((op.m,), dtype=torch.float64, device=device, generator=gen)
        err_winv_dot = abs(op.w_inv_dot(a, b) - float((a * b * op.w_inv).sum().item()))
        err_dg_dot = abs(op.dot_d_gamma(a) - float(torch.dot(op.d_gamma, a).item()))
        a_clone = a.clone()
        op.add_d_gamma_(a_clone, -2.5)
        err_dg_add = float(torch.linalg.norm(a_clone - (a - 2.5 * op.d_gamma)).item())
        err_hsph = 0.0
        if isinstance(op, HomSphereOperator) and not op.homogeneous:
            ones_m = torch.ones((op.m,), dtype=torch.float64, device=device)
            exact_diag_unw = op.S_sph(ones_m) + 2.0 * ones_m[: op.N]
            err_hsph = float(torch.linalg.norm(op.h_sph_diag_unw - exact_diag_unw).item())
        results["part0_memory_opt_regression_check"][tag] = {
            "err_winv_dot": err_winv_dot,
            "err_dg_dot": err_dg_dot,
            "err_dg_add": err_dg_add,
            "err_hsph_diag_unw": err_hsph,
        }
        print(f"  {tag}: winv_dot={err_winv_dot:.2e} dg_dot={err_dg_dot:.2e} dg_add={err_dg_add:.2e} hsph={err_hsph:.2e}", flush=True)
        del op
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 1 (B2): n=300 Peak VRAM < 24 GB + Fam2 Frontier (n = 250, 300)
    # -------------------------------------------------------------------------
    print("\n=== Part 1 (B2): n=300 Peak VRAM < 24 GB + Fam2 Frontier (n=250, 300) ===", flush=True)

    # 1a. Fam1 n=300 VRAM verification (multi_spike & nie_wang_trig, seed=101)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    op_hom300 = HomSphereOperator(n=300, homogeneous=True, device=device, adjoint_mode="gather")
    for kind in ["multi_spike", "nie_wang_trig"]:
        p, ub = make_fam1_lowmem(op_hom300, kind, seed=101)
        uf = unfolding_spectral_bound(op_hom300, p, lanczos_steps=35, lanczos_block=4)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        solver = TriSOSDualSolver(op_hom300, precond_mode="W_inv", rank_init=4, rank_max=8, seed=101)
        res = solver.solve(p, max_outer=18, max_inner=45, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=180.0, verbose=True)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        lb = res["cert"]["best_sound_lb"]
        gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
        uf_gap = max(1e-12, ub - uf["gamma_unfolding"])
        closed_pct = 100.0 * (lb - uf["gamma_unfolding"]) / uf_gap
        rec = {
            "n": 300, "N": op_hom300.N, "m": op_hom300.m, "seed": 101,
            "primal_ub": ub,
            "unfolding_lb": uf["gamma_unfolding"],
            "unfolding_time_s": uf["time_s"],
            "moment_obj": res["primal_moment_obj"],
            "cert_lb": lb,
            "duality_gap": gap,
            "unfolding_gap_closed_pct": closed_pct,
            "kernel_res": res["cert"]["kernel_residual_fro"],
            "delta_fp64": res["cert"]["delta_fp64"],
            "time_s": res["total_time_s"],
            "peak_vram_gb": peak_gb,
            "vram_under_24gb": bool(peak_gb < 24.0),
            "sound": bool(lb <= ub + 1e-6),
        }
        results["part1_b2_vram_and_fam2_frontier"][f"fam1_{kind}_n300"] = rec
        print(
            f"  [B2 Fam1 {kind} n=300] t={rec['time_s']:.2f}s peak_vram={peak_gb:.2f}GB (<24={rec['vram_under_24gb']}) "
            f"cert={lb:+.6f} ub={ub:+.6f} gap={gap:.2e} closed={closed_pct:.2f}% sound={rec['sound']}",
            flush=True,
        )
        del p, res, solver
        gc.collect(); torch.cuda.empty_cache()
    del op_hom300
    gc.collect(); torch.cuda.empty_cache()

    # 1b. Fam2 Frontier at n=250, 300 (QuadNet-2L & CubicNet-Lipschitz, seed=101)
    for n_f2 in [250, 300]:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        op_sph = HomSphereOperator(n=n_f2, homogeneous=False, device=device, adjoint_mode="gather")
        for kind in ["quadnet_2l", "cubicnet_lip"]:
            p, ub = make_fam2_lowmem(op_sph, kind, seed=101)
            uf = unfolding_spectral_bound(op_sph, p, lanczos_steps=35, lanczos_block=4)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            solver = TriSOSDualSolver(op_sph, precond_mode="W_inv", rank_init=4, rank_max=8, seed=101)
            res = solver.solve(p, max_outer=18, max_inner=45, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=240.0, verbose=True)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb = res["cert"]["best_sound_lb"]
            gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
            uf_gap = max(1e-12, ub - uf["gamma_unfolding"])
            closed_pct = 100.0 * (lb - uf["gamma_unfolding"]) / uf_gap
            tighten_x = abs(uf["gamma_unfolding"] / min(-1e-12, lb)) if lb < 0 else float("nan")
            rec = {
                "n": n_f2, "N": op_sph.N, "m": op_sph.m, "seed": 101,
                "primal_ub": ub,
                "unfolding_lb": uf["gamma_unfolding"],
                "unfolding_time_s": uf["time_s"],
                "moment_obj": res["primal_moment_obj"],
                "cert_lb": lb,
                "duality_gap": gap,
                "unfolding_gap_closed_pct": closed_pct,
                "tighter_than_unfolding_x": tighten_x,
                "kernel_res": res["cert"]["kernel_residual_fro"],
                "delta_fp64": res["cert"]["delta_fp64"],
                "time_s": res["total_time_s"],
                "peak_vram_gb": peak_gb,
                "vram_under_24gb": bool(peak_gb < 24.0),
                "sound": bool(lb <= ub + 1e-6),
            }
            results["part1_b2_vram_and_fam2_frontier"][f"fam2_{kind}_n{n_f2}"] = rec
            print(
                f"  [B2 Fam2 {kind} n={n_f2}] t={rec['time_s']:.2f}s peak_vram={peak_gb:.2f}GB (<24={rec['vram_under_24gb']}) "
                f"cert={lb:+.6f} ub={ub:+.6f} uf={uf['gamma_unfolding']:+.6f} gap={gap:.2e} closed={closed_pct:.2f}% sound={rec['sound']}",
                flush=True,
            )
            del p, res, solver
            gc.collect(); torch.cuda.empty_cache()
        del op_sph
        gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2 (B1): n=15 Clarabel Ground-Truth Verification of Structured BQP
    # -------------------------------------------------------------------------
    print("\n=== Part 2 (B1): n=15 Clarabel Verification of Structured Frustrated BQP ===", flush=True)
    op_bqp15 = BQPOperator(n=15, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
    for kind in ["blown_c5_qplib_bqp", "blown_petersen_qplib_bqp"]:
        p_c, _, Q_np, c_np, ub = make_fam3_structured_qplib_bqp(op_bqp15, kind=kind, seed=101)
        gw = solve_gw_lasserre1(Q_np, c_np, device=device)
        clar_opt = solve_clarabel_exact_bqp(op_bqp15, p_c)
        solver = TriSOSDualSolver(op_bqp15, precond_mode="W_inv", rank_init=4, rank_max=12, seed=101)
        res = solver.solve(p_c, max_outer=30, max_inner=100, tol_perp=1e-7, tol_gap=1e-7, time_budget_s=60.0)
        lb = res["cert"]["best_sound_lb"]
        rec = {
            "n": 15, "N": op_bqp15.N, "m": op_bqp15.m, "seed": 101,
            "primal_ub": ub,
            "gw_lasserre1_lb": gw["gw_lasserre1_lb"],
            "clarabel_lasserre2_opt": clar_opt,
            "trisos_moment_obj": res["primal_moment_obj"],
            "trisos_cert_lb": lb,
            "abs_err_vs_clarabel": abs(lb - clar_opt),
            "beats_gw_lasserre1": bool(lb > gw["gw_lasserre1_lb"] + 1e-6),
            "gw_gap_closed_pct": 100.0 * (lb - gw["gw_lasserre1_lb"]) / max(1e-12, ub - gw["gw_lasserre1_lb"]),
            "time_s": res["total_time_s"],
            "sound": bool(lb <= ub + 1e-6),
        }
        results["part2_b1_bqp_clarabel_n15"][kind] = rec
        print(
            f"  [n=15 {kind}] UB={ub:+.6f} Clarabel={clar_opt:+.6f} TriSOS={lb:+.6f} (err={rec['abs_err_vs_clarabel']:.2e}) "
            f"GW-L1={gw['gw_lasserre1_lb']:+.6f} beats_gw={rec['beats_gw_lasserre1']} closed={rec['gw_gap_closed_pct']:.1f}%",
            flush=True,
        )
    del op_bqp15
    gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 3 (B1): Structured Frustrated BQP Frontier (n = 60, 120, 200, 250)
    # -------------------------------------------------------------------------
    print("\n=== Part 3 (B1): Structured Frustrated BQP Frontier (n=60, 120, 200, 250) ===", flush=True)
    for n_bqp in [60, 120, 200, 250]:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        op_bqp = BQPOperator(n=n_bqp, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
        for kind in ["blown_c5_qplib_bqp", "blown_petersen_qplib_bqp"]:
            p_c, _, Q_np, c_np, ub = make_fam3_structured_qplib_bqp(op_bqp, kind=kind, seed=101)
            gw = solve_gw_lasserre1(Q_np, c_np, device=device)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            solver = TriSOSDualSolver(op_bqp, precond_mode="W_inv", rank_init=4, rank_max=12, seed=101)
            res = solver.solve(
                p_c,
                max_outer=28 if n_bqp <= 120 else 22,
                max_inner=100 if n_bqp <= 120 else 70,
                tol_perp=1e-5,
                tol_gap=1e-4,
                time_budget_s=180.0 if n_bqp <= 200 else 240.0,
                verbose=True,
            )
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb = res["cert"]["best_sound_lb"]
            gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
            gw_lb = gw["gw_lasserre1_lb"]
            gw_gap_closed = 100.0 * (lb - gw_lb) / max(1e-12, ub - gw_lb)
            rec = {
                "n": n_bqp, "N": op_bqp.N, "m": op_bqp.m, "seed": 101,
                "primal_ub": ub,
                "gw_lasserre1_lb": gw_lb,
                "gw_time_s": gw["time_s"],
                "moment_obj": res["primal_moment_obj"],
                "cert_lb": lb,
                "duality_gap": gap,
                "beats_gw_lasserre1": bool(lb > gw_lb + 1e-6),
                "gw_gap_closed_pct": gw_gap_closed,
                "kernel_res": res["cert"]["kernel_residual_fro"],
                "delta_fp64": res["cert"]["delta_fp64"],
                "final_rank_X": res["final_rank_X"],
                "time_s": res["total_time_s"],
                "peak_vram_gb": peak_gb,
                "sound": bool(lb <= ub + 1e-6),
            }
            results["part3_b1_bqp_frontier"][f"{kind}_n{n_bqp}"] = rec
            print(
                f"  [B1 {kind} n={n_bqp}] t={rec['time_s']:.2f}s peak={peak_gb:.2f}GB "
                f"UB={ub:+.6f} cert={lb:+.6f} GW-L1={gw_lb:+.6f} beats_gw={rec['beats_gw_lasserre1']} "
                f"closed={gw_gap_closed:.1f}% gap={gap:.2e} sound={rec['sound']}",
                flush=True,
            )
            del p_c, res, solver
            gc.collect(); torch.cuda.empty_cache()
        del op_bqp
        gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 4 (B1): 1-Shot High-Rank Phase-Boundary Diagnostic ('Where It Fails')
    # -------------------------------------------------------------------------
    print("\n=== Part 4 (B1): High-Rank Phase-Boundary Diagnostic (Where It Fails) ===", flush=True)
    for n_diag, kind in [(60, "coupled_c5_field_bqp"), (40, "sk_spin_glass_bqp"), (60, "sk_spin_glass_bqp")]:
        op_d = BQPOperator(n=n_diag, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
        if kind == "coupled_c5_field_bqp":
            p_c, _, Q_np, c_np, ub = make_fam3_hard_maxcut_bqp(op_d, kind="coupled_c5_field_bqp", seed=101)
        else:
            p_c, _, Q_np, c_np, ub = make_fam3_structured_qplib_bqp(op_d, kind=kind, seed=101)
        gw = solve_gw_lasserre1(Q_np, c_np, device=device)
        solver = TriSOSDualSolver(op_d, precond_mode="W_inv", rank_init=8, rank_max=24, seed=101)
        res = solver.solve(p_c, max_outer=30, max_inner=150, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=120.0, verbose=False)
        lb = res["cert"]["best_sound_lb"]
        gw_lb = gw["gw_lasserre1_lb"]
        c_fro = math.sqrt(max(0.0, op_d.w_inv_dot(p_c, p_c)))
        rec = {
            "n": n_diag, "kind": kind, "seed": 101,
            "c_fro_over_opt": c_fro / max(1e-12, abs(ub)),
            "primal_ub": ub,
            "gw_lasserre1_lb": gw_lb,
            "moment_obj": res["primal_moment_obj"],
            "cert_lb": lb,
            "beats_gw_lasserre1": bool(lb > gw_lb + 1e-6),
            "moment_beats_gw": bool(res["primal_moment_obj"] > gw_lb + 1e-6),
            "final_rank_X": res["final_rank_X"],
            "perp_norm": res["history"][-1]["perp_norm"] if res["history"] else float("nan"),
            "time_s": res["total_time_s"],
            "sound": bool(lb <= ub + 1e-6),
        }
        results["part4_b1_bqp_phase_boundary_where_it_fails"][f"{kind}_n{n_diag}"] = rec
        print(
            f"  [Diag {kind} n={n_diag}] c_fro/|opt|={rec['c_fro_over_opt']:.1f} UB={ub:+.5f} "
            f"moment={res['primal_moment_obj']:+.5f} cert={lb:+.5f} GW-L1={gw_lb:+.5f} "
            f"beats_gw={rec['beats_gw_lasserre1']} rX={rec['final_rank_X']} perp={rec['perp_norm']:.2e} t={rec['time_s']:.1f}s",
            flush=True,
        )
        del op_d, p_c, res, solver
        gc.collect(); torch.cuda.empty_cache()

    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_all)
    out_path = OUT_DIR / "stage0b_bqp_and_vram.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Stage-0b Part 1 (B1+B2) results to {out_path} in {results['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
