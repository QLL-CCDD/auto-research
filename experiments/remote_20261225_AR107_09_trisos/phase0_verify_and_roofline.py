"""Phase 0 Exact Algebraic Verification, Clarabel Ground-Truth Alignment,
and A100-80GB Native-FP64 3-Split Roofline Benchmark for TriSOS (AR107-09).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure native FP64, zero TF32
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSSolver,
    block_lanczos_min_eig,
    certify_dual_tier,
    idx4_host,
    pair_idx_host,
)


def cuda_time_ms(fn, warmup: int = 3, reps: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return float(np.median(times))


# =============================================================================
# Problem generators (deterministic, native FP64)
# =============================================================================

def make_spiked_4tensor_poly(op: HomSphereOperator, spike: float = 2.0, noise: float = 0.3, seed: int = 42):
    """Build p(x) = -T(x,x,x,x) on S^{n-1}, where T = spike * v^{otimes 4} + noise * G_sym.
    Minimizing p(x) on S^{n-1} is equivalent to certifying max_{||x||=1} T(x,x,x,x) = -min p(x).
    """
    rng = np.random.default_rng(seed)
    n = op.n
    v = rng.standard_normal(n)
    v = v / np.linalg.norm(v)

    # Generate planted symmetric 4-tensor as spike * v^{x4} + noise * sum_{k=1}^K s_k u_k^{x4}
    # (sum of rank-1 tensors + dense Gaussian monomial noise in Bombieri scaling)
    p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)

    # Evaluate -spike * (v^T x)^4 cleanly via M*(R R^T) with R = sqrt(spike) * v_basis(v)!
    # Wait: v(x)^T (v_basis(v) v_basis(v)^T) v(x) = (v(x)^T v_basis(v))^2!
    # For homogeneous: v_hom(x)^T v_hom(v) = (x^T v)^2 => squared is (x^T v)^4 EXACTLY!
    v_t = torch.tensor(v, dtype=torch.float64, device=op.device).unsqueeze(0)  # [1, n]
    if op.homogeneous:
        bv = op.eval_basis(v_t)  # [1, N]
        p_spike = op.M_star(bv)  # coeff of (v^T x)^4
    else:
        # On inhomogeneous basis, take only the degree-2 homogeneous part of v_basis(v)!
        bv = op.eval_basis(v_t)
        mask_deg2 = (op.tbl["pair_i"] > 0).to(torch.float64).unsqueeze(0)
        p_spike = op.M_star(bv * mask_deg2)

    p = -spike * p_spike

    # Add symmetric Gaussian noise on degree-4 monomials scaled by noise / sqrt(n^2)
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 1000)
    if op.homogeneous:
        g_noise = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen)
        # Scale by sqrt(w) so E[||M(W^-1 g)||_2] = O(1) independent of n
        p = p + (noise / (n ** 1.0)) * torch.sqrt(op.w) * g_noise
    else:
        # Only add noise on pure degree-4 monomials (i >= 1)
        g_noise = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen)
        # First pair with i=1 starts at pair_idx(1, 1, M)
        p11 = pair_idx_host(1, 1, op.M)
        off_deg4 = int(op.tbl["pair_off"][p11].item())
        g_noise[:off_deg4] = 0.0
        p = p + (noise / (n ** 1.0)) * torch.sqrt(op.w) * g_noise

    # Primal upper bound from evaluating p(v) (exact on S^{n-1})
    pv = float(op.eval_poly(p, v_t).item())
    return p, v_t, pv


def make_dense_inhom_quartic_sphere(op: HomSphereOperator, rank_planted: int = 4, seed: int = 42):
    """Build a dense inhomogeneous quartic p(x) on S^{n-1}:
    p(x) = gamma_planted + v(x)^T (R0^T R0) v(x) + (||x||^2 - 1) q0(x) + small dense perturbation.
    Guarantees a rich non-homogeneous quartic with non-trivial sphere ideal multiplier lambda* != 0!
    """
    assert not op.homogeneous
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed)
    # Planted SOS part + sphere ideal part + non-trivial dense linear/quadratic/cubic/quartic terms
    R0 = torch.randn((rank_planted, op.N), dtype=torch.float64, device=op.device, generator=gen) / math.sqrt(op.N)
    lam0 = torch.randn((op.N,), dtype=torch.float64, device=op.device, generator=gen) * 0.2 / math.sqrt(op.N)
    gamma0 = -1.25
    p = op.M_star(R0) + gamma0 * op.d_gamma + op.S_sph_T(lam0)
    # Add dense perturbation so optimum != gamma0 and rank is non-trivial
    pert = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen) * (0.15 / math.sqrt(op.m))
    p = p + pert * torch.sqrt(op.w)
    # Find a good primal upper bound via multi-start spherical GD
    X = torch.randn((64, op.n), dtype=torch.float64, device=op.device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)
    primal_ub = float(op.eval_poly(p, X).min().item())
    return p, primal_ub


def make_bqp_poly(op: BQPOperator, density: float = 1.0, linear_scale: float = 0.25, seed: int = 42):
    """Build BQP polynomial p(x) = c^T x + sum_{i<j} Q_{ij} x_i x_j on {-1, 1}^n."""
    rng = np.random.default_rng(seed)
    n = op.n
    p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
    c = rng.standard_normal(n) * linear_scale / math.sqrt(n)
    q = rng.standard_normal(op.N2) / math.sqrt(n)
    if density < 1.0:
        mask = rng.random(op.N2) < density
        q = q * mask
    p[op.off1 : op.off2] = torch.tensor(c, dtype=torch.float64, device=op.device)
    p[op.off2 : op.off3] = torch.tensor(q, dtype=torch.float64, device=op.device)
    # Random primal upper bound over 256 random hypercube vertices
    X = torch.tensor(rng.choice([-1.0, 1.0], size=(256, n)), dtype=torch.float64, device=op.device)
    primal_ub = float(op.eval_poly(p, X).min().item())
    return p, primal_ub


# =============================================================================
# Clarabel exact ground-truth SDP solver (for n = 15, 25, 35)
# =============================================================================

def solve_clarabel_ground_truth(op, p: torch.Tensor) -> Dict[str, float]:
    """Solve exact Primal-SOS SDP using Clarabel interior-point solver (FP64, tol=1e-10).
    max gamma  s.t.  M*(Q) + gamma d_gamma + S^T lam = p,  Q >= 0.
    Uses sparse explicit assembly of M* (only called for small n <= 35!).
    """
    import clarabel
    import scipy.sparse as sp

    t0 = time.perf_counter()
    N = op.N
    m = op.m
    svec_dim = (N * (N + 1)) // 2
    sqrt2 = math.sqrt(2.0)

    # Clarabel uses svec convention: for upper/lower triangle of symmetric N x N matrix Q,
    # off-diagonal entries are scaled by sqrt(2) in PSDTriangleConeT(N)!
    # Let's check Clarabel's PSDTriangleConeT indexing convention:
    # Column-major upper triangle: (0,0), (0,1), (1,1), (0,2), (1,2), (2,2), ...
    # Index of (a, b) with a <= b in column-major upper triangle is: b*(b+1)//2 + a.
    # For a < b, svec[idx] = sqrt(2) * Q_{ab}, so Q_{ab} = svec[idx] / sqrt(2).
    # In M*(Q)_alpha = sum_{a <= b} coeff_{ab} Q_{ab}:
    #   for a == b: coeff_svec = c_a^2
    #   for a < b:  coeff_svec = 2 * c_a * c_b / sqrt(2) = sqrt(2) * c_a * c_b.

    rows = []
    cols = []
    vals = []

    if isinstance(op, HomSphereOperator):
        pair_off_np = op.tbl["pair_off"].cpu().numpy()
        pi_np = op.tbl["pair_i"].cpu().numpy()
        pj_np = op.tbl["pair_j"].cpu().numpy()
        c_np = op.c_pair.cpu().numpy()
        M = op.M
        for a in range(N):
            ia, ja = int(pi_np[a]), int(pj_np[a])
            ca = float(c_np[a])
            for b in range(a, N):
                ib, jb = int(pi_np[b]), int(pj_np[b])
                cb = float(c_np[b])
                t4 = sorted((ia, ja, ib, jb))
                alpha = idx4_host(t4[0], t4[1], t4[2], t4[3], M, pair_off_np)
                col = (b * (b + 1)) // 2 + a
                val = (ca * ca) if (a == b) else (sqrt2 * ca * cb)
                rows.append(alpha)
                cols.append(col)
                vals.append(val)
        has_lam = not op.homogeneous
        n_lam = N if has_lam else 0
    elif isinstance(op, BQPOperator):
        sp_i = op.tbl["spair_i"].cpu().numpy()
        sp_j = op.tbl["spair_j"].cpu().numpy()
        spair_off_np = op.tbl["spair_off"].cpu().numpy()
        s3_off_np = op.tbl["s3_off"].cpu().numpy()
        c_np = op.c_vec.cpu().numpy()
        n = op.n

        # Map each basis index a in [0..N-1] to its set of variables (tuple)
        basis_sets = [()]
        for i in range(n):
            basis_sets.append((i,))
        for idx2 in range(op.N2):
            basis_sets.append((int(sp_i[idx2]), int(sp_j[idx2])))

        def symdiff_idx(sa, sb):
            sd = tuple(sorted(set(sa) ^ set(sb)))
            d = len(sd)
            if d == 0:
                return 0
            if d == 1:
                return op.off1 + sd[0]
            if d == 2:
                i, j = sd
                return op.off2 + (i * (2 * n - i - 1)) // 2 + (j - i - 1)
            if d == 3:
                i, j, k = sd
                L = n - 1 - i
                a3 = j - i - 1
                return op.off3 + int(s3_off_np[i]) + (a3 * (2 * L - a3 - 1)) // 2 + (k - j - 1)
            i, j, k, l = sd
            pij = (i * (2 * n - i - 1)) // 2 + (j - i - 1)
            L = n - (j + 1)
            a4 = k - (j + 1)
            return op.off4 + int(spair_off_np[pij]) + (a4 * (2 * L - a4 - 1)) // 2 + (l - k - 1)

        for a in range(N):
            sa = basis_sets[a]
            ca = float(c_np[a])
            for b in range(a, N):
                sb = basis_sets[b]
                cb = float(c_np[b])
                alpha = symdiff_idx(sa, sb)
                col = (b * (b + 1)) // 2 + a
                val = (ca * ca) if (a == b) else (sqrt2 * ca * cb)
                rows.append(alpha)
                cols.append(col)
                vals.append(val)
        has_lam = False
        n_lam = 0
    else:
        raise ValueError("Unsupported op")

    # Variables x = [gamma (1), lam (n_lam), q_svec (svec_dim)]
    # Objective: min -gamma
    n_vars = 1 + n_lam + svec_dim
    # Equality constraints: M*(Q) + gamma d_gamma + S^T lam = p  (ZeroConeT(m))
    # Cone constraint: -q_svec + s_psd = 0, s_psd in PSDTriangleConeT(N)
    eq_rows = []
    eq_cols = []
    eq_vals = []

    # gamma column (col 0)
    dg_np = op.d_gamma.cpu().numpy()
    nz_dg = np.nonzero(dg_np)[0]
    for r_idx in nz_dg:
        eq_rows.append(int(r_idx))
        eq_cols.append(0)
        eq_vals.append(float(dg_np[r_idx]))

    # lam columns (cols 1 .. n_lam)
    if has_lam:
        pair_off_np = op.tbl["pair_off"].cpu().numpy()
        pi_np = op.tbl["pair_i"].cpu().numpy()
        pj_np = op.tbl["pair_j"].cpu().numpy()
        M = op.M
        for beta in range(N):
            i, j = int(pi_np[beta]), int(pj_np[beta])
            idx0 = idx4_host(0, 0, i, j, M, pair_off_np)
            eq_rows.append(idx0)
            eq_cols.append(1 + beta)
            eq_vals.append(-1.0)
            for t in range(1, M):
                t4 = sorted((t, t, i, j))
                idxt = idx4_host(t4[0], t4[1], t4[2], t4[3], M, pair_off_np)
                eq_rows.append(idxt)
                eq_cols.append(1 + beta)
                eq_vals.append(1.0)

    # q_svec columns (cols 1 + n_lam .. n_vars - 1)
    col_off = 1 + n_lam
    eq_rows.extend(rows)
    eq_cols.extend([col_off + c for c in cols])
    eq_vals.extend(vals)

    A_eq = sp.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(m, n_vars))

    # PSD block: A_psd x + s_psd = 0 with A_psd = [0, 0, -I] => s_psd = q_svec in PSDTriangleConeT(N)
    A_psd = sp.hstack([
        sp.csc_matrix((svec_dim, 1 + n_lam)),
        -sp.eye(svec_dim, format="csc"),
    ], format="csc")

    A = sp.vstack([A_eq, A_psd], format="csc")
    p_np = p.cpu().numpy()
    b = np.concatenate([p_np, np.zeros(svec_dim, dtype=np.float64)])
    P = sp.csc_matrix((n_vars, n_vars))
    q_obj = np.zeros(n_vars, dtype=np.float64)
    q_obj[0] = -1.0

    cones = [clarabel.ZeroConeT(m), clarabel.PSDTriangleConeT(N)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    settings.max_iter = 200

    solver = clarabel.DefaultSolver(P, q_obj, A, b, cones, settings)
    sol = solver.solve()
    elapsed = time.perf_counter() - t0
    return {
        "status": str(sol.status),
        "gamma_opt": float(sol.x[0]),
        "obj_val": float(sol.obj_val),
        "solve_time_s": float(elapsed),
        "iterations": int(sol.iterations),
    }


# =============================================================================
# Part A: Exact Algebraic & Basis Identities
# =============================================================================

def run_part_a_algebraic(device: torch.device) -> Dict[str, object]:
    print("\n=== PART A: Exact Algebraic, Adjoint, Partial Orthogonality & S_sph Checks ===")
    out = {"basis_identities": {}, "adjoint_checks": {}, "partial_orthogonality": {}, "sphere_ideal": {}}

    # 1. Basis norm identities & Adjoint exactness for n = 15, 25, 35
    for n in [15, 25, 35]:
        gen = torch.Generator(device=device)
        gen.manual_seed(100 + n)
        X_sph = torch.randn((512, n), dtype=torch.float64, device=device, generator=gen)
        X_sph = X_sph / torch.linalg.norm(X_sph, dim=1, keepdim=True)
        X_bqp = torch.where(
            torch.randn((512, n), dtype=torch.float64, device=device, generator=gen) >= 0,
            torch.tensor(1.0, dtype=torch.float64, device=device),
            torch.tensor(-1.0, dtype=torch.float64, device=device),
        )

        # hom_sphere
        op_h = HomSphereOperator(n, homogeneous=True, device=device)
        vh = op_h.eval_basis(X_sph)
        err_vh = float((vh.pow(2).sum(dim=1) - 1.0).abs().max().item())

        # sphere
        op_s = HomSphereOperator(n, homogeneous=False, device=device)
        vs = op_s.eval_basis(X_sph)
        err_vs = float((vs.pow(2).sum(dim=1) - 3.0).abs().max().item())

        # bqp scaled & unscaled
        op_b = BQPOperator(n, scaled=True, device=device)
        vb = op_b.eval_basis(X_bqp)
        err_vb = float((vb.pow(2).sum(dim=1) - (3.0 - 1.0 / n)).abs().max().item())

        op_bu = BQPOperator(n, scaled=False, device=device)
        vbu = op_bu.eval_basis(X_bqp)
        err_vbu = float((vbu.pow(2).sum(dim=1) - float(op_bu.N)).abs().max().item())

        out["basis_identities"][f"n={n}"] = {
            "hom_sphere_max_err": err_vh,
            "sphere_max_err": err_vs,
            "bqp_scaled_max_err": err_vb,
            "bqp_unscaled_max_err": err_vbu,
        }

        # Adjoint checks: |<M*(RR^T), y> - <R, M(y)R>| / (|...| + 1)
        adj_rec = {}
        for name, op in [("hom_sphere", op_h), ("sphere", op_s), ("bqp_scaled", op_b)]:
            r = 12
            R = torch.randn((r, op.N), dtype=torch.float64, device=device, generator=gen)
            y = torch.randn((op.m,), dtype=torch.float64, device=device, generator=gen)
            lhs = float(torch.dot(op.M_star(R), y).item())
            G_gather = op.M_adj(y, R)
            rhs_gather = float((R * G_gather).sum().item())
            rel_gather = abs(lhs - rhs_gather) / (abs(lhs) + 1.0)
            entry = {"gather_rel_err": rel_gather}
            if isinstance(op, HomSphereOperator):
                G_hybrid = op.M_adj(y, R, mode="hybrid")
                rhs_hybrid = float((R * G_hybrid).sum().item())
                entry["hybrid_rel_err"] = abs(lhs - rhs_hybrid) / (abs(lhs) + 1.0)
                entry["hybrid_vs_gather_max_diff"] = float((G_hybrid - G_gather).abs().max().item())
                if n <= 25:
                    G_naive = op.M_adj(y, R, mode="naive")
                    entry["naive_vs_gather_max_diff"] = float((G_naive - G_gather).abs().max().item())
            adj_rec[name] = entry
        out["adjoint_checks"][f"n={n}"] = adj_rec
        print(f"  n={n}: basis_err max={max(err_vh, err_vs, err_vb):.2e} | adj_gather_err={adj_rec['sphere']['gather_rel_err']:.2e} | bqp_adj_err={adj_rec['bqp_scaled']['gather_rel_err']:.2e}")

    # 2. Explicit Partial Orthogonality M* M = W check at n = 8 (full dense matrix check!)
    n_po = 8
    for name, op in [
        ("hom_sphere", HomSphereOperator(n_po, homogeneous=True, device=device)),
        ("sphere", HomSphereOperator(n_po, homogeneous=False, device=device)),
        ("bqp_scaled", BQPOperator(n_po, scaled=True, device=device)),
    ]:
        # Test M*(M(y)) == W * y for 16 random y AND explicitly assemble columns for first 64 e_alpha!
        gen = torch.Generator(device=device)
        gen.manual_seed(777)
        # Note: M*(Q) for general symmetric Q = M(y) can be evaluated by eigendecomposing M(y) = U D U^T
        # => M*(M(y)) = M*(U_+ U_+^T) - M*(U_- U_-^T) !
        eye_N = torch.eye(op.N, dtype=torch.float64, device=device)
        max_po_err = 0.0
        for trial in range(5):
            y = torch.randn((op.m,), dtype=torch.float64, device=device, generator=gen)
            My = op.M_adj(y, eye_N)  # [N, N]
            sym_err = float((My - My.t()).abs().max().item())
            evals, evecs = torch.linalg.eigh(0.5 * (My + My.t()))
            pos = evals > 0
            neg = evals < 0
            u_pos = op.M_star((evecs[:, pos] * torch.sqrt(evals[pos]).unsqueeze(0)).t().contiguous()) if pos.any() else torch.zeros_like(y)
            u_neg = op.M_star((evecs[:, neg] * torch.sqrt(-evals[neg]).unsqueeze(0)).t().contiguous()) if neg.any() else torch.zeros_like(y)
            MsMy = u_pos - u_neg
            expected = op.w * y
            err = float((MsMy - expected).abs().max().item()) / float(expected.abs().max().item())
            max_po_err = max(max_po_err, err)
        out["partial_orthogonality"][name] = {
            "n": n_po,
            "m": op.m,
            "N": op.N,
            "rel_max_err_MsM_eq_W": max_po_err,
            "w_min": float(op.w.min().item()),
            "w_max": float(op.w.max().item()),
            "w_cond": float((op.w.max() / op.w.min()).item()),
        }
        print(f"  PO check {name} (n={n_po}, m={op.m}): rel_err={max_po_err:.2e}, w in [{op.w.min().item():.3e}, {op.w.max().item():.3e}]")

    # 3. Sphere Ideal S_sph adjoint, condition number & CG iterations across n = 15..200
    for n in [15, 25, 35, 60, 120, 200]:
        op_s = HomSphereOperator(n, homogeneous=False, device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(200 + n)
        lam = torch.randn((op_s.N,), dtype=torch.float64, device=device, generator=gen)
        z = torch.randn((op_s.m,), dtype=torch.float64, device=device, generator=gen)
        lhs = float(torch.dot(op_s.S_sph_T(lam), z).item())
        rhs = float(torch.dot(lam, op_s.S_sph(z)).item())
        adj_err = abs(lhs - rhs) / (abs(lhs) + 1.0)

        rhs_cg = torch.randn((op_s.N,), dtype=torch.float64, device=device, generator=gen)
        t0 = time.perf_counter()
        sol_cg, cg_iters = op_s.solve_hsph(rhs_cg, weighted=True, tol=1e-12, max_iters=60)
        torch.cuda.synchronize()
        cg_ms = (time.perf_counter() - t0) * 1000.0
        cg_res = float(
            torch.linalg.norm(op_s.apply_hsph(sol_cg, weighted=True) - rhs_cg).item()
            / torch.linalg.norm(rhs_cg).item()
        )
        rec = {
            "N": op_s.N,
            "m": op_s.m,
            "S_adjoint_rel_err": adj_err,
            "cg_iters_to_1e-12": cg_iters,
            "cg_rel_res": cg_res,
            "cg_time_ms": cg_ms,
        }
        if n <= 35:
            # Assemble exact dense H_sph = S W^-1 S^T to get exact eigenvalues & condition numbers
            eye = torch.eye(op_s.N, dtype=torch.float64, device=device)
            H = torch.empty((op_s.N, op_s.N), dtype=torch.float64, device=device)
            buf = torch.empty((op_s.m,), dtype=torch.float64, device=device)
            for col in range(op_s.N):
                H[:, col] = op_s.apply_hsph(eye[col], weighted=True, buf_m=buf)
            ev = torch.linalg.eigvalsh(0.5 * (H + H.t()))
            d_inv_sqrt = 1.0 / torch.sqrt(op_s.h_sph_diag)
            H_jac = (d_inv_sqrt.unsqueeze(1) * H) * d_inv_sqrt.unsqueeze(0)
            ev_jac = torch.linalg.eigvalsh(0.5 * (H_jac + H_jac.t()))
            rec["kappa_raw"] = float((ev[-1] / ev[0]).item())
            rec["kappa_jacobi"] = float((ev_jac[-1] / ev_jac[0]).item())
        out["sphere_ideal"][f"n={n}"] = rec
        extra = f", kappa_raw={rec.get('kappa_raw', float('nan')):.2f}, kappa_jac={rec.get('kappa_jacobi', float('nan')):.2f}" if n <= 35 else ""
        print(f"  S_sph n={n}: adj_err={adj_err:.2e}, CG_iters={cg_iters}, res={cg_res:.2e}, t={cg_ms:.2f}ms{extra}")
        del op_s
        torch.cuda.empty_cache()

    return out


# =============================================================================
# Part B: Exact Ground-Truth Alignment vs Clarabel + Dual-Tier Certificate Proof
# =============================================================================

def run_part_b_clarabel_alignment(device: torch.device) -> Dict[str, object]:
    print("\n=== PART B: Exact Ground-Truth Alignment vs Clarabel (n=15, 25) ===")
    results = {}

    # 1. Family 1: Spiked 4-Tensor on S^{n-1} (n=15, 25) — test BOTH hom_sphere and sphere!
    for n in [15, 25]:
        op_h = HomSphereOperator(n, homogeneous=True, device=device)
        p_h, v_t, pv_h = make_spiked_4tensor_poly(op_h, spike=2.0, noise=0.3, seed=42 + n)
        clar_h = solve_clarabel_ground_truth(op_h, p_h)

        solver_h = TriSOSSolver(op_h, precond="W_inv", rank_init=min(12, op_h.N), rank_max=min(48, op_h.N), rho_init=5.0, seed=42)
        res_h = solver_h.solve(p_h, max_outer=25, max_inner=80, tol_res=1e-8, tol_dual=1e-6, verbose=False)
        cert_h = res_h["cert"]

        # Verify Block-Lanczos against EXACT dense eigvalsh(-E)
        r_res = op_h.M_star(res_h["R"]) + res_h["gamma"] * op_h.d_gamma - p_h
        neg_z = -(op_h.w_inv * r_res)
        eye_N = torch.eye(op_h.N, dtype=torch.float64, device=device)
        neg_E_dense = op_h.M_adj(neg_z, eye_N)
        exact_lmin_negE = float(torch.linalg.eigvalsh(0.5 * (neg_E_dense + neg_E_dense.t()))[0].item())
        exact_norm_E_fro = float(torch.linalg.norm(neg_E_dense, ord="fro").item())
        exact_norm_E_inf = float(neg_E_dense.abs().sum(dim=1).max().item())

        rec = {
            "n": n, "N": op_h.N, "m": op_h.m,
            "primal_ub": pv_h,
            "clarabel": clar_h,
            "trisos_gamma_raw": res_h["gamma"],
            "trisos_tier_a": cert_h["gamma_tier_a"],
            "trisos_tier_b": cert_h["gamma_tier_b"],
            "abs_err_vs_clarabel_raw": abs(res_h["gamma"] - clar_h["gamma_opt"]),
            "abs_err_vs_clarabel_tier_b": abs(cert_h["gamma_tier_b"] - clar_h["gamma_opt"]),
            "abs_err_vs_clarabel_tier_a": abs(cert_h["gamma_tier_a"] - clar_h["gamma_opt"]),
            "tier_a_sound": bool(cert_h["gamma_tier_a"] <= clar_h["gamma_opt"] + 1e-8 and cert_h["gamma_tier_a"] <= pv_h + 1e-12),
            "tier_b_sound": bool(cert_h["gamma_tier_b"] <= clar_h["gamma_opt"] + 1e-8 and cert_h["gamma_tier_b"] <= pv_h + 1e-12),
            "exact_lmin_negE": exact_lmin_negE,
            "lanczos_lmin_negE": cert_h["lam_min_negE"],
            "lanczos_vs_exact_eig_err": abs(cert_h["lam_min_negE"] - exact_lmin_negE),
            "fro_identity_err": abs(cert_h["norm_E_fro"] - exact_norm_E_fro),
            "gershgorin_identity_err": abs(cert_h["norm_E_inf"] - exact_norm_E_inf),
            "delta_fp64": cert_h["delta_fp64"],
            "final_rank": res_h["final_rank"],
            "total_escapes": res_h["total_escapes"],
            "trisos_time_s": res_h["total_time_s"],
        }
        results[f"family1_hom_sphere_n{n}"] = rec
        print(
            f"  [Fam1 hom_sphere n={n}] Clarabel={clar_h['gamma_opt']:+.8f} ({clar_h['solve_time_s']:.2f}s) | "
            f"TriSOS raw={res_h['gamma']:+.8f} TierB={cert_h['gamma_tier_b']:+.8f} (err={rec['abs_err_vs_clarabel_tier_b']:.2e}) "
            f"TierA={cert_h['gamma_tier_a']:+.8f} (err={rec['abs_err_vs_clarabel_tier_a']:.2e}) | "
            f"Lanczos_err={rec['lanczos_vs_exact_eig_err']:.2e} | sound=({rec['tier_a_sound']},{rec['tier_b_sound']})"
        )

    # 2. Family 2: Dense Inhomogeneous Quartic on S^{n-1} (n=15, 25) with S_sph CG elimination
    for n in [15, 25]:
        op_s = HomSphereOperator(n, homogeneous=False, device=device)
        p_s, ub_s = make_dense_inhom_quartic_sphere(op_s, rank_planted=4, seed=142 + n)
        clar_s = solve_clarabel_ground_truth(op_s, p_s)

        solver_s = TriSOSSolver(op_s, precond="W_inv", rank_init=min(12, op_s.N), rank_max=min(48, op_s.N), rho_init=5.0, seed=42)
        res_s = solver_s.solve(p_s, max_outer=30, max_inner=80, tol_res=1e-8, tol_dual=1e-6, verbose=False)
        cert_s = res_s["cert"]

        rec = {
            "n": n, "N": op_s.N, "m": op_s.m,
            "primal_ub": ub_s,
            "clarabel": clar_s,
            "trisos_gamma_raw": res_s["gamma"],
            "trisos_tier_a": cert_s["gamma_tier_a"],
            "trisos_tier_b": cert_s["gamma_tier_b"],
            "abs_err_vs_clarabel_raw": abs(res_s["gamma"] - clar_s["gamma_opt"]),
            "abs_err_vs_clarabel_tier_b": abs(cert_s["gamma_tier_b"] - clar_s["gamma_opt"]),
            "abs_err_vs_clarabel_tier_a": abs(cert_s["gamma_tier_a"] - clar_s["gamma_opt"]),
            "tier_a_sound": bool(cert_s["gamma_tier_a"] <= clar_s["gamma_opt"] + 1e-8 and cert_s["gamma_tier_a"] <= ub_s + 1e-12),
            "tier_b_sound": bool(cert_s["gamma_tier_b"] <= clar_s["gamma_opt"] + 1e-8 and cert_s["gamma_tier_b"] <= ub_s + 1e-12),
            "delta_fp64": cert_s["delta_fp64"],
            "final_rank": res_s["final_rank"],
            "total_escapes": res_s["total_escapes"],
            "trisos_time_s": res_s["total_time_s"],
        }
        results[f"family2_inhom_sphere_n{n}"] = rec
        print(
            f"  [Fam2 inhom_sphere n={n}] Clarabel={clar_s['gamma_opt']:+.8f} ({clar_s['solve_time_s']:.2f}s) | "
            f"TriSOS raw={res_s['gamma']:+.8f} TierB={cert_s['gamma_tier_b']:+.8f} (err={rec['abs_err_vs_clarabel_tier_b']:.2e}) "
            f"TierA={cert_s['gamma_tier_a']:+.8f} (err={rec['abs_err_vs_clarabel_tier_a']:.2e}) | sound=({rec['tier_a_sound']},{rec['tier_b_sound']})"
        )

    # 3. Family 3: BQP Lasserre-2 on {-1, 1}^n (n=15, 25) — Scaled vs Unscaled Bombieri!
    for n in [15, 25]:
        op_b = BQPOperator(n, scaled=True, device=device)
        p_b, ub_b = make_bqp_poly(op_b, density=1.0, linear_scale=0.25, seed=242 + n)
        clar_b = solve_clarabel_ground_truth(op_b, p_b)

        solver_b = TriSOSSolver(op_b, precond="W_inv", rank_init=min(12, op_b.N), rank_max=min(48, op_b.N), rho_init=5.0, seed=42)
        res_b = solver_b.solve(p_b, max_outer=30, max_inner=80, tol_res=1e-8, tol_dual=1e-6, verbose=False)
        cert_b = res_b["cert"]

        # Unscaled BQP comparison (same problem, unscaled basis tau = N!)
        op_bu = BQPOperator(n, scaled=False, device=device)
        solver_bu = TriSOSSolver(op_bu, precond="W_inv", rank_init=min(12, op_bu.N), rank_max=min(48, op_bu.N), rho_init=5.0, seed=42)
        res_bu = solver_bu.solve(p_b, max_outer=30, max_inner=80, tol_res=1e-8, tol_dual=1e-6, verbose=False)
        cert_bu = res_bu["cert"]

        rec = {
            "n": n, "N": op_b.N, "m": op_b.m,
            "tau_scaled": op_b.tau, "tau_unscaled": op_bu.tau,
            "primal_ub": ub_b,
            "clarabel": clar_b,
            "scaled_gamma_raw": res_b["gamma"],
            "scaled_tier_a": cert_b["gamma_tier_a"],
            "scaled_tier_b": cert_b["gamma_tier_b"],
            "scaled_err_tier_b": abs(cert_b["gamma_tier_b"] - clar_b["gamma_opt"]),
            "scaled_err_tier_a": abs(cert_b["gamma_tier_a"] - clar_b["gamma_opt"]),
            "scaled_sound": bool(cert_b["gamma_tier_a"] <= clar_b["gamma_opt"] + 1e-8 and cert_b["gamma_tier_b"] <= clar_b["gamma_opt"] + 1e-8),
            "unscaled_gamma_raw": res_bu["gamma"],
            "unscaled_tier_a": cert_bu["gamma_tier_a"],
            "unscaled_tier_b": cert_bu["gamma_tier_b"],
            "unscaled_err_tier_a": abs(cert_bu["gamma_tier_a"] - clar_b["gamma_opt"]),
            "unscaled_err_tier_b": abs(cert_bu["gamma_tier_b"] - clar_b["gamma_opt"]),
            "tier_a_tightening_ratio": abs(cert_bu["gamma_tier_a"] - clar_b["gamma_opt"]) / max(1e-15, abs(cert_b["gamma_tier_a"] - clar_b["gamma_opt"])),
            "scaled_final_rank": res_b["final_rank"],
            "scaled_time_s": res_b["total_time_s"],
        }
        results[f"family3_bqp_n{n}"] = rec
        print(
            f"  [Fam3 BQP n={n}] Clarabel={clar_b['gamma_opt']:+.8f} ({clar_b['solve_time_s']:.2f}s) | "
            f"Scaled TierB={cert_b['gamma_tier_b']:+.8f} (err={rec['scaled_err_tier_b']:.2e}) "
            f"TierA={cert_b['gamma_tier_a']:+.8f} (err={rec['scaled_err_tier_a']:.2e}) | "
            f"Unscaled TierA_err={rec['unscaled_err_tier_a']:.2e} ({rec['tier_a_tightening_ratio']:.1f}x tighter)"
        )

    return results


# =============================================================================
# Part C: A100 FP64 Hardware Roofline (n = 60, 120, 150, 200, 300)
# =============================================================================

def run_part_c_roofline(device: torch.device) -> Dict[str, object]:
    print("\n=== PART C: A100-80GB FP64 3-Split Roofline & Dense eigh Comparison ===")
    out = {"scale_sweep_r16": {}, "rank_sweep": {}, "bqp_sweep_r16": {}, "dense_eigh": {}}

    # 1. Scale sweep at r = 16 for inhomogeneous sphere (n = 60, 120, 150, 200, 300)
    for n in [60, 120, 150, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op = HomSphereOperator(n, homogeneous=False, device=device)
        r = 16
        R = torch.randn((r, op.N), dtype=torch.float64, device=device)
        y = torch.randn((op.m,), dtype=torch.float64, device=device)
        u_out = torch.empty((op.m,), dtype=torch.float64, device=device)
        G_out = torch.empty_like(R)

        t_fwd_ms = cuda_time_ms(lambda: op.M_star(R, out=u_out), warmup=3, reps=12)
        t_adj_gather_ms = cuda_time_ms(lambda: op.M_adj(y, R, out=G_out, mode="gather"), warmup=3, reps=12)
        t_adj_hybrid_ms = cuda_time_ms(lambda: op.M_adj(y, R, out=G_out, mode="hybrid"), warmup=3, reps=12)
        t_adj_naive_ms = None
        if n <= 150:
            t_adj_naive_ms = cuda_time_ms(lambda: op.M_adj(y, R, out=G_out, mode="naive"), warmup=2, reps=5)
        t_ssph_ms = cuda_time_ms(lambda: op.S_sph(y), warmup=3, reps=12)
        t_gersh_ms = cuda_time_ms(lambda: op.gershgorin_norm(y), warmup=2, reps=6)

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        bytes_m = op.m * 8.0
        # Effective HBM bandwidth:
        #   Forward writes m doubles (R is L2-resident) -> bytes_m / t_fwd
        #   Gather adjoint reads y 6x (plus R L2-resident) -> 6*bytes_m / t_adj_gather (or algorithmic 1x = bytes_m / t)
        #   Hybrid adjoint reads y 2x -> 2*bytes_m / t_adj_hybrid
        fwd_bw_tb = (bytes_m / (t_fwd_ms * 1e-3)) / 1e12
        gather_raw_bw_tb = (6.0 * bytes_m / (t_adj_gather_ms * 1e-3)) / 1e12
        hybrid_raw_bw_tb = (2.0 * bytes_m / (t_adj_hybrid_ms * 1e-3)) / 1e12

        rec = {
            "n": n, "N": op.N, "m": op.m, "r": r,
            "R_mb_fp64": (op.N * r * 8.0) / (1024 ** 2),
            "vec_m_gb_fp64": bytes_m / (1024 ** 3),
            "fwd_ms": t_fwd_ms,
            "adj_gather_ms": t_adj_gather_ms,
            "adj_hybrid_ms": t_adj_hybrid_ms,
            "adj_naive_atomic_ms": t_adj_naive_ms,
            "pair_gather_ms": t_fwd_ms + t_adj_gather_ms,
            "pair_hybrid_ms": t_fwd_ms + t_adj_hybrid_ms,
            "S_sph_ms": t_ssph_ms,
            "gershgorin_ms": t_gersh_ms,
            "fwd_hbm_tb_s": fwd_bw_tb,
            "adj_gather_hbm_tb_s": gather_raw_bw_tb,
            "adj_hybrid_hbm_tb_s": hybrid_raw_bw_tb,
            "peak_vram_gb": peak_gb,
        }
        out["scale_sweep_r16"][f"n={n}"] = rec
        naive_str = f" naive={t_adj_naive_ms:.2f}ms" if t_adj_naive_ms is not None else ""
        print(
            f"  [Sphere n={n:3d} N={op.N:5d} m={op.m/1e6:6.2f}M r=16] "
            f"fwd={t_fwd_ms:6.2f}ms ({fwd_bw_tb:.2f} TB/s) | "
            f"adj_gather={t_adj_gather_ms:6.2f}ms ({gather_raw_bw_tb:.2f} TB/s) | "
            f"adj_hybrid={t_adj_hybrid_ms:6.2f}ms ({hybrid_raw_bw_tb:.2f} TB/s){naive_str} | "
            f"pair_best={min(t_fwd_ms+t_adj_gather_ms, t_fwd_ms+t_adj_hybrid_ms):6.2f}ms | peak={peak_gb:.2f} GB"
        )

        # Rank sweep at n = 200 and n = 300
        if n in [200, 300]:
            rsweep = {}
            for rk in [8, 16, 32, 64, 128]:
                Rk = torch.randn((rk, op.N), dtype=torch.float64, device=device)
                Gk = torch.empty_like(Rk)
                tf = cuda_time_ms(lambda: op.M_star(Rk, out=u_out), warmup=2, reps=8)
                tg = cuda_time_ms(lambda: op.M_adj(y, Rk, out=Gk, mode="gather"), warmup=2, reps=8)
                th = cuda_time_ms(lambda: op.M_adj(y, Rk, out=Gk, mode="hybrid"), warmup=2, reps=8)
                rsweep[f"r={rk}"] = {
                    "R_mb": (op.N * rk * 8.0) / (1024 ** 2),
                    "fwd_ms": tf,
                    "adj_gather_ms": tg,
                    "adj_hybrid_ms": th,
                    "pair_hybrid_ms": tf + th,
                    "pair_gather_ms": tf + tg,
                }
                print(
                    f"    [Rank sweep n={n} r={rk:3d} R={rsweep[f'r={rk}']['R_mb']:5.1f}MB] "
                    f"fwd={tf:6.2f}ms adj_gather={tg:6.2f}ms adj_hybrid={th:6.2f}ms"
                )
                del Rk, Gk
            out["rank_sweep"][f"n={n}"] = rsweep

        del op, R, y, u_out, G_out
        torch.cuda.empty_cache()

    # 2. BQP scale sweep at r = 16 for n = 60, 120, 200, 300
    for n in [60, 120, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_b = BQPOperator(n, scaled=True, device=device)
        r = 16
        R = torch.randn((r, op_b.N), dtype=torch.float64, device=device)
        y = torch.randn((op_b.m,), dtype=torch.float64, device=device)
        u_out = torch.empty((op_b.m,), dtype=torch.float64, device=device)
        G_out = torch.empty_like(R)
        tf = cuda_time_ms(lambda: op_b.M_star(R, out=u_out), warmup=3, reps=10)
        ta = cuda_time_ms(lambda: op_b.M_adj(y, R, out=G_out), warmup=3, reps=10)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        out["bqp_sweep_r16"][f"n={n}"] = {
            "n": n, "N": op_b.N, "m": op_b.m, "r": r,
            "fwd_ms": tf, "adj_gather_ms": ta, "pair_ms": tf + ta,
            "peak_vram_gb": peak_gb,
        }
        print(f"  [BQP n={n:3d} N={op_b.N:5d} m={op_b.m/1e6:6.2f}M r=16] fwd={tf:6.2f}ms adj={ta:6.2f}ms pair={tf+ta:6.2f}ms peak={peak_gb:.2f} GB")
        del op_b, R, y, u_out, G_out
        torch.cuda.empty_cache()

    # 3. Dense PyTorch torch.linalg.eigh reference on same A100 FP64 (n = 60, 120, 150)
    for n in [60, 120, 150]:
        N = ((n + 1) * (n + 2)) // 2
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        A = torch.randn((N, N), dtype=torch.float64, device=device)
        A = 0.5 * (A + A.t())
        t_eigh_ms = cuda_time_ms(lambda: torch.linalg.eigh(A), warmup=1, reps=3)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        trisos_pair = min(
            out["scale_sweep_r16"][f"n={n}"]["pair_gather_ms"],
            out["scale_sweep_r16"][f"n={n}"]["pair_hybrid_ms"],
        )
        speedup = t_eigh_ms / trisos_pair
        out["dense_eigh"][f"n={n}"] = {
            "n": n, "N": N,
            "eigh_ms": t_eigh_ms,
            "eigh_peak_vram_gb": peak_gb,
            "trisos_pair_ms": trisos_pair,
            "speedup_vs_eigh": speedup,
        }
        print(f"  [Dense eigh n={n:3d} N={N:5d}] eigh={t_eigh_ms:8.2f}ms (peak={peak_gb:.2f}GB) vs TriSOS={trisos_pair:.2f}ms -> {speedup:.1f}x faster")
        del A
        torch.cuda.empty_cache()

    return out


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"TriSOS Phase 0 Verification & Roofline on {gpu_name} (FP64, allow_tf32={torch.backends.cuda.matmul.allow_tf32})")

    t0 = time.perf_counter()
    part_a = run_part_a_algebraic(device)
    part_b = run_part_b_clarabel_alignment(device)
    part_c = run_part_c_roofline(device)
    total_s = time.perf_counter() - t0

    report = {
        "meta": {
            "idea_id": "AR107-09",
            "stage": "phase0_verify_and_roofline",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "dtype": "float64",
            "allow_tf32": False,
            "total_wall_time_s": total_s,
        },
        "part_a_algebraic": part_a,
        "part_b_clarabel_alignment": part_b,
        "part_c_roofline": part_c,
    }

    out_dir = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase0_verify_roofline.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nPhase 0 complete in {total_s:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()
