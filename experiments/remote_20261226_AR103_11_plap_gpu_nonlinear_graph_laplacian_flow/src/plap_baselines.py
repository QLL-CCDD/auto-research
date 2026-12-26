"""Reference and Steelman Baselines for AR103-11 (pLap-GPU) Phase 0 K3 & K4.

Includes:
  1. Exact Clarabel PowerCone interior-point ground truth (USpowerGrid, K3)
  2. Exact SciPy Sparse Direct LU/Cholesky Newton ground truth (USpowerGrid, K3)
  3. Pre-warmed Multi-Core CPU Exact Solver (PyAMG Aggregation + CG Newton, Iron Law #1, K4)
  4. Veto-1B: Constant-rho GPU ADMM (z = Bx splitting, exact 1D Newton prox on GPU, K4)
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import clarabel
import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from plap_solver import PLapGPUContext, PLapLibs, certify_plap_mwst, get_gpu_vram_gb

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _build_laplacian_free_csr(
    n: int, u: np.ndarray, v: np.ndarray, cond: np.ndarray, is_free: np.ndarray
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    free_idx = np.where(is_free == 1)[0]
    n_free = len(free_idx)
    remap = np.full(n, -1, dtype=np.int32)
    remap[free_idx] = np.arange(n_free, dtype=np.int32)

    ru = remap[u]
    rv = remap[v]
    both_free = (ru >= 0) & (rv >= 0)
    u_ff, v_ff, c_ff = ru[both_free], rv[both_free], cond[both_free]

    diag = np.zeros(n_free, dtype=np.float64)
    np.add.at(diag, u_ff, c_ff)
    np.add.at(diag, v_ff, c_ff)

    # Boundary pin diagonals
    u_only = (ru >= 0) & (rv < 0)
    v_only = (ru < 0) & (rv >= 0)
    np.add.at(diag, ru[u_only], cond[u_only])
    np.add.at(diag, rv[v_only], cond[v_only])

    rows = np.concatenate([u_ff, v_ff, np.arange(n_free, dtype=np.int32)])
    cols = np.concatenate([v_ff, u_ff, np.arange(n_free, dtype=np.int32)])
    vals = np.concatenate([-c_ff, -c_ff, diag])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n_free, n_free)).tocsr()
    return A, free_idx, remap


def solve_plap_clarabel(
    graph: Dict,
    is_free: np.ndarray,
    g_vals: np.ndarray,
    p: float,
    b_vec: Optional[np.ndarray] = None,
) -> Dict:
    """Exact PowerCone conic formulation in Clarabel for K3 ground-truth parity (<1e-9).

    Problem:
      min_{x, t} (1/p) sum_e w_e t_e - <b, x>
      s.t. x_i = g_i  for i in L
           (t_e, 1, x_{u_e} - x_{v_e}) in K_pow(1/p)  <=>  t_e^{1/p} * 1^{1-1/p} >= |x_{u_e} - x_{v_e}|
                                                     <=>  t_e >= |x_{u_e} - x_{v_e}|^p  (for t_e >= 0)
    """
    n, m = graph["n"], graph["m"]
    u, v, w = graph["u"], graph["v"], graph["w"]
    if b_vec is None:
        b_vec = np.zeros(n, dtype=np.float64)

    free_idx = np.where(is_free == 1)[0]
    nf = len(free_idx)
    remap = np.full(n, -1, dtype=np.int32)
    remap[free_idx] = np.arange(nf, dtype=np.int32)

    # Variables z = [x_free (nf), t (m)], total dim N = nf + m
    N = nf + m
    P = sp.csc_matrix((N, N), dtype=np.float64)
    q = np.zeros(N, dtype=np.float64)
    q[:nf] = -b_vec[free_idx]
    q[nf:] = w / p
    const_offset = -float(np.dot(b_vec[is_free == 0], g_vals[is_free == 0]))

    # For each edge e: A_e z + s_e = b_e with s_e in PowerCone(1/p):
    #   s_{e,0} = t_e               -> -t_e + s_0 = 0
    #   s_{e,1} = 1                 -> 0*z  + s_1 = 1
    #   s_{e,2} = x_{u_e} - x_{v_e} -> -(x_{u_e} - x_{v_e}) + s_2 = rhs_pin
    rows, cols, vals = [], [], []
    rhs = np.zeros(3 * m, dtype=np.float64)
    ru = remap[u]
    rv = remap[v]
    for e in range(m):
        r0 = 3 * e
        # row 0: -t_e + s0 = 0
        rows.append(r0); cols.append(nf + e); vals.append(-1.0)
        # row 1: s1 = 1
        rhs[r0 + 1] = 1.0
        # row 2: -(x_u - x_v) + s2 = (g_u if u pin else 0) - (g_v if v pin else 0)
        if ru[e] >= 0:
            rows.append(r0 + 2); cols.append(int(ru[e])); vals.append(-1.0)
        else:
            rhs[r0 + 2] += g_vals[u[e]]
        if rv[e] >= 0:
            rows.append(r0 + 2); cols.append(int(rv[e])); vals.append(1.0)
        else:
            rhs[r0 + 2] -= g_vals[v[e]]

    A = sp.csc_matrix((vals, (rows, cols)), shape=(3 * m, N), dtype=np.float64)
    cones = [clarabel.PowerConeT(1.0 / p) for _ in range(m)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.equilibrate_enable = True
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    settings.max_iter = 200

    t0 = time.perf_counter()
    solver = clarabel.DefaultSolver(P, q, A, rhs, cones, settings)
    sol = solver.solve()
    wall_ms = (time.perf_counter() - t0) * 1e3

    x_full = g_vals.copy()
    x_full[free_idx] = sol.x[:nf]
    d_e = x_full[u] - x_full[v]
    obj = float((1.0 / p) * np.sum(w * np.abs(d_e) ** p) - np.dot(b_vec, x_full))
    return {
        "status": str(sol.status),
        "wall_ms": wall_ms,
        "iters": int(sol.iterations),
        "obj_val": obj,
        "clarabel_obj": float(sol.obj_val) + const_offset,
        "x": x_full,
    }


def solve_lq_flow_clarabel(
    graph: Dict,
    demand_d: np.ndarray,
    q_exp: float,
    r_edge: Optional[np.ndarray] = None,
    c_edge: Optional[np.ndarray] = None,
) -> Dict:
    """Exact PowerCone conic formulation in Clarabel for lq-Network Flow (K3 parity)."""
    n, m = graph["n"], graph["m"]
    u, v, w = graph["u"], graph["v"], graph["w"]
    r_np = (1.0 / w) if r_edge is None else r_edge
    c_np = np.zeros(m, dtype=np.float64) if c_edge is None else c_edge

    # Variables z = [f (m), t (m)], total dim N = 2m
    # Minimize (1/q) sum r_e t_e + <c, f>
    # s.t. (B^T f)[0..n-2] = d[0..n-2] (drop 1 redundant row since sum(d)=0)
    #      (t_e, 1, f_e) in K_pow(1/q)
    N = 2 * m
    P = sp.csc_matrix((N, N), dtype=np.float64)
    q = np.zeros(N, dtype=np.float64)
    q[:m] = c_np
    q[m:] = r_np / q_exp

    n_eq = n - 1
    rows, cols, vals = [], [], []
    rhs = np.zeros(n_eq + 3 * m, dtype=np.float64)
    rhs[:n_eq] = demand_d[:n_eq]
    for e in range(m):
        if u[e] < n_eq:
            rows.append(int(u[e])); cols.append(e); vals.append(1.0)
        if v[e] < n_eq:
            rows.append(int(v[e])); cols.append(e); vals.append(-1.0)
    for e in range(m):
        r0 = n_eq + 3 * e
        rows.append(r0); cols.append(m + e); vals.append(-1.0)
        rhs[r0 + 1] = 1.0
        rows.append(r0 + 2); cols.append(e); vals.append(-1.0)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(n_eq + 3 * m, N), dtype=np.float64)
    cones = [clarabel.ZeroConeT(n_eq)] + [clarabel.PowerConeT(1.0 / q_exp) for _ in range(m)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.equilibrate_enable = True
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    settings.max_iter = 200

    t0 = time.perf_counter()
    solver = clarabel.DefaultSolver(P, q, A, rhs, cones, settings)
    sol = solver.solve()
    wall_ms = (time.perf_counter() - t0) * 1e3
    f_sol = np.array(sol.x[:m], dtype=np.float64)
    obj = float((1.0 / q_exp) * np.sum(r_np * np.abs(f_sol) ** q_exp) + np.dot(c_np, f_sol))
    return {
        "status": str(sol.status),
        "wall_ms": wall_ms,
        "iters": int(sol.iterations),
        "obj_val": obj,
        "f": f_sol,
    }


def solve_plap_cpu_exact(
    libs: PLapLibs,
    graph: Dict,
    is_free: np.ndarray,
    g_vals: np.ndarray,
    p_target: float,
    method: str = "pyamg_sa",  # "direct_lu" or "pyamg_sa"
    b_vec: Optional[np.ndarray] = None,
    rel_gap_tol: float = 1e-8,
    warmup: bool = True,
    max_wall_s: float = 90.0,
) -> Dict:
    """Pre-warmed Multi-Core CPU Exact Solver (Iron Law #1) to identical rel_gap <= 1e-8."""
    n, m = graph["n"], graph["m"]
    u, v, w = graph["u"], graph["v"], graph["w"]
    if b_vec is None:
        b_vec = np.zeros(n, dtype=np.float64)

    # On irregular power-law hubs (max_deg > 1000, e.g. com-Youtube max_deg=28,754),
    # default smoothed prolongation P=(I-w D^{-1}A)T suffers catastrophic O(d_h^2) fill-in
    # (empirically OOM-killed at 77.34 GiB RSS on com-Youtube!); use unsmoothed aggregation
    # (smooth=None) as the surviving zero-fill-in CPU PyAMG steelman.
    deg_all = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    use_unsmoothed = bool(int(np.max(deg_all)) > 1000)
    sa_smooth = None if use_unsmoothed else "jacobi"

    # Iron Law #1: mandatory warmup on linear operator before timing
    if warmup:
        A0, _, _ = _build_laplacian_free_csr(n, u, v, w, is_free)
        rhs0 = np.ones(A0.shape[0], dtype=np.float64)
        if method == "direct_lu":
            lu0 = spla.splu(A0.tocsc())
            _ = lu0.solve(rhs0)
        else:
            ml0 = pyamg.smoothed_aggregation_solver(A0, smooth=sa_smooth, max_coarse=200)
            _ = ml0.solve(rhs0, tol=1e-4, maxiter=5, accel="cg")

    t_wall0 = time.perf_counter()
    x = g_vals.copy()

    if p_target <= 2.01:
        p_schedule = [2.0]
    else:
        p_schedule = [2.0]
        cur = 2.0
        while cur < p_target - 1e-9:
            nxt = min(p_target, cur * 1.75)
            if p_target / nxt < 1.25:
                nxt = p_target
            p_schedule.append(round(nxt, 4))
            cur = nxt

    total_newton = 0
    total_lin_iters = 0
    timed_out = False

    for stage_idx, p_cur in enumerate(p_schedule):
        is_final = (stage_idx == len(p_schedule) - 1)
        eps_reg = 1e-16 if is_final else 1e-8
        stage_max_nt = 35 if is_final else 10
        if p_cur == 2.0:
            stage_max_nt = 1

        for nt in range(stage_max_nt):
            if time.perf_counter() - t_wall0 > max_wall_s:
                timed_out = True
                break
            d_e = x[u] - x[v]
            ad = np.abs(d_e)
            ad_pm2 = ad ** (p_cur - 2.0)
            flux = w * ad_pm2 * d_e
            # Scale-invariant adaptive eps_reg matching GPU solver (100% fair parity!)
            if p_cur == 2.0:
                eps_reg = 0.0
            else:
                max_d_pm2 = max(float(np.max(ad)) ** (p_cur - 2.0), 1e-300)
                eps_rel = 1e-14 if (is_final and nt >= 2) else (1e-6 if nt == 0 else 1e-9)
                eps_reg = eps_rel * max_d_pm2
            cond = (p_cur - 1.0) * w * (ad_pm2 + eps_reg)
            E_cur = float((1.0 / p_cur) * np.sum(w * ad_pm2 * d_e * d_e) - np.dot(b_vec, x))

            grad = np.zeros(n, dtype=np.float64)
            np.add.at(grad, u, flux)
            np.add.at(grad, v, -flux)
            grad -= b_vec
            grad[is_free == 0] = 0.0
            gnorm = float(np.linalg.norm(grad))
            if nt == 0:
                g0 = max(gnorm, 1e-30)
            if (not is_final) and p_cur > 2.0 and gnorm <= 1e-3 * g0:
                break

            A_free, free_idx, _ = _build_laplacian_free_csr(n, u, v, cond, is_free)
            rhs_free = -grad[free_idx]
            lin_rtol = 1e-11 if (is_final or p_cur == 2.0) else 1e-3
            if method == "direct_lu":
                lu = spla.splu(A_free.tocsc())
                dx_free = lu.solve(rhs_free)
                total_lin_iters += 1
            else:
                ml = pyamg.smoothed_aggregation_solver(A_free, smooth=sa_smooth, max_coarse=200)
                res_hist = []
                dx_free = ml.solve(rhs_free, tol=lin_rtol, maxiter=200, accel="cg", residuals=res_hist)
                total_lin_iters += max(len(res_hist) - 1, 1)

            total_newton += 1
            dx = np.zeros(n, dtype=np.float64)
            dx[free_idx] = dx_free
            slope = float(np.dot(grad, dx))
            alpha = 1.0
            if p_cur > 2.0 and slope < 0.0:
                for _ls in range(25):
                    x_try = x + alpha * dx
                    de_try = x_try[u] - x_try[v]
                    E_try = float((1.0 / p_cur) * np.sum(w * np.abs(de_try) ** p_cur) - np.dot(b_vec, x_try))
                    if math.isfinite(E_try) and E_try <= E_cur + 1e-4 * alpha * slope:
                        x = x_try
                        break
                    alpha *= 0.5
                else:
                    x = x + alpha * dx
            else:
                x = x + dx

            if is_final and (p_cur == 2.0 or gnorm <= 1e-5 * g0):
                d_e2 = x[u] - x[v]
                cond2 = (p_cur - 1.0) * w * (np.abs(d_e2) ** (p_cur - 2.0) + 1e-30)
                cert, _ = certify_plap_mwst(libs, u, v, w, cond2, is_free, x, b_vec, p_cur)
                if cert["rel_gap"] <= rel_gap_tol:
                    break
        if timed_out:
            break

    d_e2 = x[u] - x[v]
    cond2 = (p_target - 1.0) * w * (np.abs(d_e2) ** (p_target - 2.0) + 1e-16)
    cert, _ = certify_plap_mwst(libs, u, v, w, cond2, is_free, x, b_vec, p_target)
    wall_ms = (time.perf_counter() - t_wall0) * 1e3
    return {
        "method": ("pyamg_unsmoothed_agg" if (method != "direct_lu" and use_unsmoothed) else method),
        "smoothed_agg_hub_oom_note": ("default smoothed_aggregation_solver OOMed at 77.34 GiB RSS on max_deg=28754 hub; fell back to smooth=None" if use_unsmoothed else None),
        "wall_ms": wall_ms,
        "timed_out": timed_out,
        "newton_steps": total_newton,
        "total_linear_iters": total_lin_iters,
        "cert": cert,
        "x": x,
    }


def solve_regime2_direct_lu(
    graph: Dict,
    mode: str,
    exponent: float,
    is_free: np.ndarray,
    g_vals: Optional[np.ndarray] = None,
    demand_d: Optional[np.ndarray] = None,
    c_edge: Optional[np.ndarray] = None,
    rel_gap_tol: float = 1e-12,
) -> Dict:
    """Exact FP64 Sparse Direct LU Dual-Flux Newton ground-truth reference on USpowerGrid (K3)."""
    n, m = graph["n"], graph["m"]
    u, v, w = graph["u"], graph["v"], graph["w"]
    if mode == "plap_low_p":
        p_val = float(exponent)
        q_target = p_val / (p_val - 1.0)
        r_np = np.power(w, 1.0 - q_target)
        c_np = np.zeros(m, dtype=np.float64)
        d_np = np.zeros(n, dtype=np.float64) if demand_d is None else demand_d.astype(np.float64)
        g_np = np.zeros(n, dtype=np.float64) if g_vals is None else g_vals.astype(np.float64)
        free_np = is_free.astype(np.int32)
    else:
        q_target = float(exponent)
        p_val = q_target / (q_target - 1.0)
        r_np = 1.0 / w
        c_np = np.zeros(m, dtype=np.float64) if c_edge is None else c_edge.astype(np.float64)
        d_np = demand_d.astype(np.float64)
        g_np = np.zeros(n, dtype=np.float64)
        free_np = np.ones(n, dtype=np.int32)
        free_np[0] = 0  # pin vertex 0 for nonsingular Neumann direct LU

    t0 = time.perf_counter()
    Bg = g_np[u] - g_np[v]
    C0 = w if mode == "plap_low_p" else (1.0 / r_np)
    A0, free_idx, _ = _build_laplacian_free_csr(n, u, v, C0, free_np)
    div0 = np.zeros(n, dtype=np.float64)
    e0 = C0 * (Bg - c_np)
    np.add.at(div0, u, e0); np.add.at(div0, v, -e0)
    dphi = np.zeros(n, dtype=np.float64)
    dphi[free_idx] = spla.splu(A0.tocsc()).solve((d_np - div0)[free_idx])
    phi = g_np + dphi
    f = C0 * ((phi[u] - phi[v]) - c_np)

    q_sched = [2.0, 4.0, 7.0, q_target] if q_target > 7.0 else ([2.0, 4.0, q_target] if q_target > 4.0 else [2.0, q_target])
    for s_idx, q_cur in enumerate(q_sched[1:]):
        is_final = (s_idx == len(q_sched) - 2)
        r_cur = np.power(w, 1.0 - q_cur) if mode == "plap_low_p" else r_np
        if mode == "plap_low_p" and np.max(np.abs(d_np)) == 0.0:
            A_sc = float(np.sum(r_cur * np.abs(f) ** q_cur))
            dv_sc = np.zeros(n, dtype=np.float64)
            np.add.at(dv_sc, u, f); np.add.at(dv_sc, v, -f)
            B_sc = float(np.sum(g_np[free_np == 0] * dv_sc[free_np == 0]))
            if A_sc > 1e-300 and B_sc > 1e-300:
                f = f * ((B_sc / A_sc) ** (1.0 / (q_cur - 1.0)))
        delta_reg = 1e-2
        for nt in range(45 if is_final else 15):
            rf = r_cur * (np.abs(f) ** (q_cur - 2.0))
            grad_f = rf * f + c_np
            R_e = (q_cur - 1.0) * (rf + delta_reg * max(float(np.max(rf)), 1e-30))
            C_e = 1.0 / R_e
            div_f = np.zeros(n, dtype=np.float64)
            np.add.at(div_f, u, f); np.add.at(div_f, v, -f)
            r_div = d_np - div_f
            er = C_e * (grad_f - Bg)
            bt = np.zeros(n, dtype=np.float64)
            np.add.at(bt, u, er); np.add.at(bt, v, -er)
            A_f, fidx, _ = _build_laplacian_free_csr(n, u, v, C_e, free_np)
            dphi = np.zeros(n, dtype=np.float64)
            dphi[fidx] = spla.splu(A_f.tocsc()).solve((r_div + bt)[fidx])
            phi = g_np + dphi
            df = C_e * ((phi[u] - phi[v]) - grad_f)

            def F_val(fv):
                val = float((1.0 / q_cur) * np.sum(r_cur * np.abs(fv) ** q_cur) + np.dot(c_np, fv))
                if mode == "plap_low_p":
                    dv = np.zeros(n, dtype=np.float64)
                    np.add.at(dv, u, fv); np.add.at(dv, v, -fv)
                    val -= float(np.sum(g_np[free_np == 0] * (dv[free_np == 0] - d_np[free_np == 0])))
                return val

            Fc = F_val(f)
            slope = float(np.dot(grad_f - Bg, df))
            alpha = 1.0
            if slope < 0.0:
                for _ in range(25):
                    if F_val(f + alpha * df) <= Fc + 1e-4 * alpha * slope:
                        break
                    alpha *= 0.5
                f = f + alpha * df
            delta_reg = max(1e-14 if is_final else 1e-8, delta_reg * (0.12 if alpha >= 0.5 else 0.5))
            if is_final and delta_reg <= 1e-13 and np.max(np.abs(df)) < 1e-12 * max(float(np.max(np.abs(f))), 1.0):
                break

    if mode == "lq_flow":
        obj = float((1.0 / q_target) * np.sum(r_np * np.abs(f) ** q_target) + np.dot(c_np, f))
    else:
        dphi_e = phi[u] - phi[v]
        obj = float((1.0 / p_val) * np.sum(w * np.abs(dphi_e) ** p_val) - np.dot(d_np, phi))
    return {"wall_ms": (time.perf_counter() - t0) * 1e3, "obj_val": obj, "phi": phi, "f": f}


def solve_plap_admm_gpu(
    libs: PLapLibs,
    graph: Dict,
    is_free: np.ndarray,
    g_vals: np.ndarray,
    p_target: float,
    rho: float = 1.0,
    max_iters: int = 1500,
    rel_gap_tol: float = 1e-8,
    max_wall_s: float = 25.0,
) -> Dict:
    """Veto-1B: Constant-rho GPU ADMM (z = Bx splitting) to identical certified gap <= 1e-8.

    Subproblems:
      1. x-update: min_{x|_L=g} (rho/2) ||B x - (z - u)||_2^2  => constant-topology Laplacian solve!
      2. z-update: min_z (w_e/p)|z_e|^p + (rho/2)(z_e - v_e)^2 => exact parallel 1D Newton prox on GPU!
      3. u-update: u <- u + (B x - z)
    """
    n, m = graph["n"], graph["m"]
    b_vec = np.zeros(n, dtype=np.float64)
    device = torch.device("cuda")
    t_wall0 = time.perf_counter()

    # Constant Laplacian with unit edge conductance = rho
    const_c = np.full(m, rho, dtype=np.float64)
    with PLapGPUContext(libs, graph["u"], graph["v"], const_c, is_free) as ctx:
        ctx.build_hierarchy()
        peak_vram_gb = get_gpu_vram_gb(libs)[0]
        u_t = torch.from_numpy(graph["u"].astype(np.int64)).to(device)
        v_t = torch.from_numpy(graph["v"].astype(np.int64)).to(device)
        w_t = torch.from_numpy(graph["w"].astype(np.float64)).to(device)
        g_t = torch.from_numpy(g_vals.astype(np.float64)).to(device)
        free_mask_t = torch.from_numpy(is_free.astype(np.bool_)).to(device)

        # Warm-start x with p=2 harmonic solution
        x_t = g_t.clone()
        dx_t = torch.zeros(n, dtype=torch.float64, device=device)
        Bg_e = g_t[u_t] - g_t[v_t]
        rhs0 = torch.zeros(n, dtype=torch.float64, device=device)
        edge_tmp = -rho * Bg_e
        libs.cuda.plap_apply_BT_f64(ctx.handle, edge_tmp.data_ptr(), rhs0.data_ptr())
        rhs0 = torch.where(free_mask_t, rhs0, torch.zeros_like(rhs0))
        ctx.solve_linear(rhs0, dx_t, rtol=1e-10, max_iters=100, cycle_type=1, inner_fp64=0)
        x_t = g_t + dx_t

        z_t = x_t[u_t] - x_t[v_t]
        dual_u_t = torch.zeros(m, dtype=torch.float64, device=device)
        rhs_t = torch.zeros(n, dtype=torch.float64, device=device)

        best_cert = None
        iters_done = 0
        for it in range(1, max_iters + 1):
            if time.perf_counter() - t_wall0 > max_wall_s:
                break
            iters_done = it
            # 1. x-update: L_rho dx = rho * B^T (z - u - B g)
            edge_rhs = rho * (z_t - dual_u_t - Bg_e)
            libs.cuda.plap_apply_BT_f64(ctx.handle, edge_rhs.data_ptr(), rhs_t.data_ptr())
            rhs_t = torch.where(free_mask_t, rhs_t, torch.zeros_like(rhs_t))
            # Warm-start dx_t from previous iter
            ctx.solve_linear(rhs_t, dx_t, rtol=1e-7, max_iters=50, cycle_type=1, inner_fp64=0)
            x_t = g_t + dx_t
            Bx = x_t[u_t] - x_t[v_t]

            # 2. z-update: solve w_e |z|^{p-2} z + rho (z - target) = 0 via 8 damped 1D Newton steps
            target = Bx + dual_u_t
            sgn = torch.sign(target)
            at = torch.abs(target)
            # Good initial bracket for scalar root y >= 0 of (w/rho) y^{p-1} + y = at
            wr = w_t / rho
            y = torch.minimum(at, (at / torch.clamp(wr, min=1e-30)).pow(1.0 / (p_target - 1.0)))
            for _ in range(10):
                y_pm2 = y.pow(p_target - 2.0)
                f_val = wr * y_pm2 * y + y - at
                df_val = (p_target - 1.0) * wr * y_pm2 + 1.0
                y = torch.clamp(y - f_val / df_val, min=0.0)
            z_t = sgn * y

            # 3. Dual update
            dual_u_t = dual_u_t + (Bx - z_t)

            if it == 1:
                peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])
            if it % 50 == 0 or it == max_iters:
                x_np = x_t.cpu().numpy()
                d_e = x_np[graph["u"]] - x_np[graph["v"]]
                cond_np = (p_target - 1.0) * graph["w"] * (np.abs(d_e) ** (p_target - 2.0) + 1e-16)
                best_cert, _ = certify_plap_mwst(
                    libs, graph["u"], graph["v"], graph["w"], cond_np, is_free, x_np, b_vec, p_target
                )
                if best_cert["rel_gap"] <= rel_gap_tol:
                    break

    if best_cert is None:
        x_np = x_t.cpu().numpy()
        d_e = x_np[graph["u"]] - x_np[graph["v"]]
        cond_np = (p_target - 1.0) * graph["w"] * (np.abs(d_e) ** (p_target - 2.0) + 1e-16)
        best_cert, _ = certify_plap_mwst(
            libs, graph["u"], graph["v"], graph["w"], cond_np, is_free, x_np, b_vec, p_target
        )
    wall_ms = (time.perf_counter() - t_wall0) * 1e3
    return {
        "wall_ms": wall_ms,
        "iters": iters_done,
        "rho": rho,
        "peak_vram_gb": peak_vram_gb,
        "cert": best_cert,
    }
