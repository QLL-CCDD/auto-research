"""QP Benchmarks (OPFData DC-OPF, Multi-Period Factor Portfolio, High-Treewidth Scouts) + Exact FP64 Proximal IPM."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from bischur_core import SaddleSystem


@dataclass
class QPInstance:
    name: str
    P_diag: np.ndarray  # (N,) >= 0
    q: np.ndarray  # (N,)
    A: sp.csc_matrix  # (p, N) equalities
    b: np.ndarray  # (p,)
    G: sp.csc_matrix  # (m, N) inequalities G x <= h
    h: np.ndarray  # (m,)
    F_lowrank: Optional[np.ndarray] = None  # optional (N, r_F) for P = diag(P_diag) + F F^T
    meta: Optional[dict] = None


@dataclass
class KKTSnapshot:
    step: int
    mu: float
    rho: float
    delta: float
    w_diag: np.ndarray  # (N,)
    c_diag: np.ndarray  # (M,) where M = p + m
    rx: np.ndarray  # (N,)
    ry: np.ndarray  # (M,)
    dx_star: np.ndarray  # (N,) exact FP64 solution
    dy_star: np.ndarray  # (M,) exact FP64 solution
    x_iter: np.ndarray  # (N,) primal iterate
    s_iter: np.ndarray  # (m,) slack iterate
    z_iter: np.ndarray  # (m,) dual iterate


def solve_proximal_ipm_fp64(
    qp: QPInstance,
    max_iters: int = 60,
    mu_target: float = 1e-8,
    target_mus: Tuple[float, ...] = (1e-1, 1e-3, 1e-5, 1e-6, 1e-7),
) -> Tuple[List[KKTSnapshot], Dict[str, float]]:
    """Exact FP64 Proximal Mehrotra Predictor-Corrector IPM (PIQP-style) generating genuine central-path KKT systems.

    Always solves from scratch independently (never reuses AC-OPF solutions).
    """
    N = qp.P_diag.shape[0]
    p = qp.A.shape[0]
    m = qp.G.shape[0]
    B = sp.vstack([qp.A, qp.G], format="csc")
    BT = B.T.tocsc()
    P_mat = sp.diags(qp.P_diag, format="csc")
    P_full = P_mat + sp.csc_matrix(qp.F_lowrank @ qp.F_lowrank.T) if qp.F_lowrank is not None else P_mat

    def assemble_and_solve(w_diag_val, c_diag_val, rhs_x, rhs_y):
        W_sp = sp.diags(w_diag_val, format="csc")
        if qp.F_lowrank is not None:
            W_sp = W_sp + sp.csc_matrix(qp.F_lowrank @ qp.F_lowrank.T)
        C_sp = sp.diags(-c_diag_val, format="csc")
        K_sp = sp.bmat([[W_sp, BT], [B, C_sp]], format="csc")
        lu = spla.splu(K_sp)
        sol = lu.solve(np.concatenate([rhs_x, rhs_y]))
        return sol[:N], sol[N:], lu

    # Standard Mehrotra feasible interior initialization
    w_init = qp.P_diag + 1.0
    c_init = np.ones(p + m, dtype=np.float64)
    x0, yz0, _ = assemble_and_solve(w_init, c_init, -qp.q, np.concatenate([qp.b, qp.h]))
    x = x0
    y = yz0[:p]
    z0 = yz0[p:]
    s0 = qp.h - (qp.G @ x if m > 0 else 0.0)
    ds_shift = max(0.0, -1.5 * float(np.min(s0))) if m > 0 else 0.0
    dz_shift = max(0.0, -1.5 * float(np.min(z0))) if m > 0 else 0.0
    s = np.maximum(s0 + ds_shift, 1.0)
    z = np.maximum(z0 + dz_shift, 1.0)
    # Balance initial complementarity
    if m > 0:
        s_hat = s + 0.5 * float(np.dot(s, z) / np.sum(z))
        z_hat = z + 0.5 * float(np.dot(s, z) / np.sum(s))
        s, z = s_hat, z_hat

    snapshots: List[KKTSnapshot] = []
    final_mu = 1.0
    final_pres = 1.0
    final_dres = 1.0

    for k in range(max_iters):
        r_d = P_full @ x + qp.q + (qp.A.T @ y if p > 0 else 0.0) + (qp.G.T @ z if m > 0 else 0.0)
        r_p = (qp.A @ x - qp.b) if p > 0 else np.zeros(0, dtype=np.float64)
        r_g = (qp.G @ x + s - qp.h) if m > 0 else np.zeros(0, dtype=np.float64)
        mu = float(np.dot(s, z) / max(m, 1))
        pres = float(max(np.linalg.norm(r_p, np.inf) if p > 0 else 0.0, np.linalg.norm(r_g, np.inf) if m > 0 else 0.0))
        dres = float(np.linalg.norm(r_d, np.inf))
        final_mu, final_pres, final_dres = mu, pres, dres

        # PIQP-style small proximal regularization shrinking smoothly down to 1e-7
        rho = float(np.clip(1e-3 * mu, 1e-7, 1e-5))
        delta = float(np.clip(1e-3 * mu, 1e-7, 1e-5))
        w_diag = qp.P_diag + rho
        c_eq = np.full(p, delta, dtype=np.float64)
        c_ineq = (s / np.maximum(z, 1e-16)) + delta
        c_diag = np.concatenate([c_eq, c_ineq])

        rhs_x_aff = -r_d
        rhs_y_aff = np.concatenate([-r_p, -r_g + s])
        try:
            dx_aff, dyz_aff, lu = assemble_and_solve(w_diag, c_diag, rhs_x_aff, rhs_y_aff)
        except RuntimeError:
            rho = max(rho * 100.0, 1e-5)
            delta = max(delta * 100.0, 1e-5)
            w_diag = qp.P_diag + rho
            c_diag = np.concatenate([np.full(p, delta), (s / np.maximum(z, 1e-16)) + delta])
            dx_aff, dyz_aff, lu = assemble_and_solve(w_diag, c_diag, rhs_x_aff, rhs_y_aff)

        dz_aff = dyz_aff[p:]
        ds_aff = -s - (s / np.maximum(z, 1e-16)) * dz_aff

        neg_s = ds_aff < 0
        neg_z = dz_aff < 0
        alpha_p_aff = float(min(1.0, np.min(-s[neg_s] / ds_aff[neg_s]))) if np.any(neg_s) else 1.0
        alpha_d_aff = float(min(1.0, np.min(-z[neg_z] / dz_aff[neg_z]))) if np.any(neg_z) else 1.0
        alpha_aff = min(alpha_p_aff, alpha_d_aff)
        mu_aff = float(np.dot(s + alpha_aff * ds_aff, z + alpha_aff * dz_aff) / max(m, 1))
        sigma = float(np.clip((mu_aff / max(mu, 1e-16)) ** 3, 1e-4, 0.99))

        r_sz = s * z + ds_aff * dz_aff - sigma * mu
        rhs_x_cc = -r_d
        rhs_y_cc = np.concatenate([-r_p, -r_g + r_sz / np.maximum(z, 1e-16)])
        sol_cc = lu.solve(np.concatenate([rhs_x_cc, rhs_y_cc]))
        dx, dyz = sol_cc[:N], sol_cc[N:]
        dy, dz = dyz[:p], dyz[p:]
        ds = -(r_sz + s * dz) / np.maximum(z, 1e-16)

        snapshots.append(
            KKTSnapshot(
                step=k,
                mu=mu,
                rho=rho,
                delta=delta,
                w_diag=w_diag.copy(),
                c_diag=c_diag.copy(),
                rx=rhs_x_cc.copy(),
                ry=rhs_y_cc.copy(),
                dx_star=dx.copy(),
                dy_star=dyz.copy(),
                x_iter=x.copy(),
                s_iter=s.copy(),
                z_iter=z.copy(),
            )
        )

        if mu < mu_target and pres < 1e-5 and dres < 1e-5:
            break

        neg_s = ds < 0
        neg_z = dz < 0
        alpha_p = float(min(1.0, 0.995 * np.min(-s[neg_s] / ds[neg_s]))) if np.any(neg_s) else 1.0
        alpha_d = float(min(1.0, 0.995 * np.min(-z[neg_z] / dz[neg_z]))) if np.any(neg_z) else 1.0
        alpha = min(alpha_p, alpha_d)
        x = x + alpha * dx
        s = np.maximum(s + alpha * ds, 1e-14)
        y = y + alpha * dy
        z = np.maximum(z + alpha * dz, 1e-14)

    info = {
        "ipm_iters": len(snapshots),
        "final_mu": final_mu,
        "final_pres": final_pres,
        "final_dres": final_dres,
    }
    return snapshots, info


def select_stiffness_snapshots(
    snapshots: List[KKTSnapshot],
    target_mus: Tuple[float, ...] = (1e-1, 1e-3, 1e-5, 1e-6, 1e-7),
) -> Dict[str, Tuple[int, KKTSnapshot]]:
    """Select the real IPM step whose log(mu) is closest to each target stiffness level."""
    out: Dict[str, Tuple[int, KKTSnapshot]] = {}
    for tm in target_mus:
        best_idx = min(range(len(snapshots)), key=lambda i: abs(math.log10(max(snapshots[i].mu, 1e-15)) - math.log10(tm)))
        out[f"{tm:.0e}"] = (best_idx, snapshots[best_idx])
    return out


def extract_dcopf_from_json_grid(grid: dict, name: str = "opf") -> QPInstance:
    """Linearize a raw official DeepMind OPFData JSON grid dict into a genuine convex DC-OPF QP.

    Verified schema (pglib_opf_case500_goc):
      bus: [base_kv, bus_type, vmin, vmax] (bus_type==3 -> reference slack bus)
      generator: [mbase, pg, pmin, pmax, qg, qmin, qmax, vg, c2, c1, c0]
      load: [pd, qd]
      shunt: [bs, gs]
      ac_line: [angmin, angmax, b_fr, b_to, br_r, br_x, rate_a, rate_b, rate_c]
      transformer: [angmin, angmax, br_r, br_x, rate_a, rate_b, rate_c, tap, shift, b_fr, b_to]
    Variables x = [p_g (N_gen); theta (N_bus)]. P_theta_theta = 0 (strictly semidefinite P >= 0!).
    """
    bus_x = np.asarray(grid["nodes"]["bus"], dtype=np.float64)
    gen_x = np.asarray(grid["nodes"]["generator"], dtype=np.float64)
    load_x = np.asarray(grid["nodes"]["load"], dtype=np.float64)
    N_bus = bus_x.shape[0]
    N_gen = gen_x.shape[0]
    N = N_gen + N_bus

    pmin = gen_x[:, 2]
    pmax = np.maximum(gen_x[:, 3], pmin + 1e-4)
    c2 = np.maximum(gen_x[:, 8], 0.0)
    c1 = gen_x[:, 9]

    # Per-unit objective normalization (OPFData costs are in $/hr while p_g is in p.u.)
    cost_scale = 1e-3 if np.max(np.abs(c1)) > 50.0 else 1.0
    P_diag = np.zeros(N, dtype=np.float64)
    P_diag[:N_gen] = 2.0 * c2 * cost_scale
    q = np.zeros(N, dtype=np.float64)
    q[:N_gen] = c1 * cost_scale

    p_demand = np.zeros(N_bus, dtype=np.float64)
    ll = grid["edges"].get("load_link", {})
    for l_idx, b_idx in zip(ll.get("senders", []), ll.get("receivers", [])):
        p_demand[int(b_idx)] += load_x[int(l_idx), 0]
    sl = grid["edges"].get("shunt_link", {})
    if "shunt" in grid["nodes"] and len(grid["nodes"]["shunt"]) > 0:
        shunt_x = np.asarray(grid["nodes"]["shunt"], dtype=np.float64)
        for s_idx, b_idx in zip(sl.get("senders", []), sl.get("receivers", [])):
            p_demand[int(b_idx)] += shunt_x[int(s_idx), 1]

    gl = grid["edges"]["generator_link"]
    branches = []
    ac = grid["edges"].get("ac_line", {})
    ac_s, ac_r, ac_f = ac.get("senders", []), ac.get("receivers", []), ac.get("features", [])
    for k in range(len(ac_s)):
        u, v = int(ac_s[k]), int(ac_r[k])
        br_r, br_x, rate_a = float(ac_f[k][4]), float(ac_f[k][5]), float(ac_f[k][6])
        b_val = 1.0 / br_x if abs(br_x) > 1e-6 else 1.0 / 1e-6
        branches.append((u, v, float(b_val), 0.0, rate_a))

    tr = grid["edges"].get("transformer", {})
    tr_s, tr_r, tr_f = tr.get("senders", []), tr.get("receivers", []), tr.get("features", [])
    for k in range(len(tr_s)):
        u, v = int(tr_s[k]), int(tr_r[k])
        br_r, br_x, rate_a = float(tr_f[k][2]), float(tr_f[k][3]), float(tr_f[k][4])
        tap = float(tr_f[k][7]) if len(tr_f[k]) > 7 and abs(tr_f[k][7]) > 1e-4 else 1.0
        shift = float(tr_f[k][8]) if len(tr_f[k]) > 8 else 0.0
        b_val = 1.0 / (br_x * tap) if abs(br_x) > 1e-6 else 1.0 / 1e-6
        branches.append((u, v, float(b_val), shift, rate_a))

    a_rows, a_cols, a_vals = [], [], []
    b_eq = p_demand.copy()
    for g_idx, b_idx in zip(gl["senders"], gl["receivers"]):
        a_rows.append(int(b_idx))
        a_cols.append(int(g_idx))
        a_vals.append(1.0)

    lap_rows, lap_cols, lap_vals = [], [], []
    for u, v, b_val, shift, _ in branches:
        a_rows.extend([u, u, v, v])
        a_cols.extend([N_gen + u, N_gen + v, N_gen + u, N_gen + v])
        a_vals.extend([-b_val, b_val, b_val, -b_val])
        b_eq[u] -= b_val * shift
        b_eq[v] += b_val * shift

        w_lap = abs(b_val)
        lap_rows.extend([u, u, v, v])
        lap_cols.extend([u, v, u, v])
        lap_vals.extend([w_lap, -w_lap, -w_lap, w_lap])

    slack_candidates = np.where(np.round(bus_x[:, 1]) == 3)[0]
    ref_bus = int(slack_candidates[0]) if len(slack_candidates) > 0 else 0
    a_rows.append(N_bus)
    a_cols.append(N_gen + ref_bus)
    a_vals.append(1.0)
    b_eq = np.concatenate([b_eq, np.array([0.0], dtype=np.float64)])
    A = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(N_bus + 1, N))

    g_rows, g_cols, g_vals, h_list = [], [], [], []
    r_idx = 0
    for g_idx in range(N_gen):
        g_rows.extend([r_idx, r_idx + 1])
        g_cols.extend([g_idx, g_idx])
        g_vals.extend([1.0, -1.0])
        h_list.extend([float(pmax[g_idx]), float(-pmin[g_idx])])
        r_idx += 2

    for u, v, b_val, shift, rate_a in branches:
        if 1e-6 < rate_a < 1e5:
            g_rows.extend([r_idx, r_idx, r_idx + 1, r_idx + 1])
            g_cols.extend([N_gen + u, N_gen + v, N_gen + u, N_gen + v])
            g_vals.extend([b_val, -b_val, -b_val, b_val])
            h_list.extend([float(rate_a + b_val * shift), float(rate_a - b_val * shift)])
            r_idx += 2

    G = sp.csc_matrix((g_vals, (g_rows, g_cols)), shape=(r_idx, N))
    h = np.array(h_list, dtype=np.float64)
    L_bus = sp.csc_matrix((lap_vals, (lap_rows, lap_cols)), shape=(N_bus, N_bus))

    return QPInstance(
        name=name,
        P_diag=P_diag,
        q=q,
        A=A,
        b=b_eq,
        G=G,
        h=h,
        meta={"N_bus": N_bus, "N_gen": N_gen, "N_branch": len(branches), "ref_bus": ref_bus, "L_bus": L_bus},
    )


def extract_dcopf_from_pyg_data(data, name: str = "opf") -> QPInstance:
    """Linearize a PyG OPFDataset HeteroData (AC-OPF) into a genuine convex DC-OPF QP.

    PyG OPFDataset schema (verified against torch_geometric.datasets.opf):
      bus.x: [base_kv, bus_type, vmin, vmax]  (bus_type==3 -> reference slack bus)
      generator.x: [mbase, pg, pmin, pmax, qg, qmin, qmax, vg, c2, c1, c0]
      load.x: [pd, qd]
      shunt.x: [bs, gs]
      ('bus','ac_line','bus').edge_attr: [angmin, angmax, b_fr, b_to, br_r, br_x, rate_a, rate_b, rate_c]
      ('bus','transformer','bus').edge_attr: [angmin, angmax, br_r, br_x, rate_a, rate_b, rate_c, tap, shift, b_fr, b_to]
    Variables x = [p_g (N_gen); theta (N_bus)]. P_theta_theta = 0 (strictly semidefinite P >= 0!).
    """
    bus_x = data["bus"].x.cpu().numpy().astype(np.float64)
    gen_x = data["generator"].x.cpu().numpy().astype(np.float64)
    load_x = data["load"].x.cpu().numpy().astype(np.float64)
    N_bus = bus_x.shape[0]
    N_gen = gen_x.shape[0]
    N = N_gen + N_bus

    # Generator cost & limits (PyG OPFDataset generator.x has 11 cols: mbase, pg, pmin, pmax, qg, qmin, qmax, vg, c2, c1, c0)
    if gen_x.shape[1] >= 11:
        pmin = gen_x[:, 2]
        pmax = gen_x[:, 3]
        c2 = np.maximum(gen_x[:, 8], 0.0)
        c1 = gen_x[:, 9]
    else:
        raise ValueError(f"Unexpected generator.x shape: {gen_x.shape}")

    # Ensure non-degenerate bounds
    pmax = np.maximum(pmax, pmin + 1e-4)

    # Objective: 0.5 * x^T P x + q^T x where P_gg = 2 * c2 >= 0, P_theta_theta = 0!
    P_diag = np.zeros(N, dtype=np.float64)
    P_diag[:N_gen] = 2.0 * c2
    q = np.zeros(N, dtype=np.float64)
    q[:N_gen] = c1

    # Nodal active power demand pd + shunt gs at each bus
    p_demand = np.zeros(N_bus, dtype=np.float64)
    if ("load", "load_link", "bus") in data.edge_index_dict:
        e_lb = data["load", "load_link", "bus"].edge_index.cpu().numpy()
        for l_idx, b_idx in zip(e_lb[0], e_lb[1]):
            p_demand[b_idx] += load_x[l_idx, 0]
    if "shunt" in data.node_types and ("shunt", "shunt_link", "bus") in data.edge_index_dict:
        shunt_x = data["shunt"].x.cpu().numpy().astype(np.float64)
        e_sb = data["shunt", "shunt_link", "bus"].edge_index.cpu().numpy()
        for s_idx, b_idx in zip(e_sb[0], e_sb[1]):
            if shunt_x.shape[1] >= 2:
                p_demand[b_idx] += shunt_x[s_idx, 1]

    # Generator-to-bus incidence
    e_gb = data["generator", "generator_link", "bus"].edge_index.cpu().numpy()

    # Build branch list (ac_line + transformer): (from_bus, to_bus, b_susceptance, shift, rate_a)
    branches = []
    if ("bus", "ac_line", "bus") in data.edge_index_dict:
        ei = data["bus", "ac_line", "bus"].edge_index.cpu().numpy()
        ea = data["bus", "ac_line", "bus"].edge_attr.cpu().numpy().astype(np.float64)
        for k in range(ei.shape[1]):
            u, v = int(ei[0, k]), int(ei[1, k])
            br_r, br_x, rate_a = ea[k, 4], ea[k, 5], ea[k, 6]
            denom = br_r * br_r + br_x * br_x
            b_val = br_x / max(denom, 1e-8) if abs(br_x) > 1e-8 else 1.0 / max(abs(br_x), 1e-4)
            branches.append((u, v, float(b_val), 0.0, float(rate_a)))

    if ("bus", "transformer", "bus") in data.edge_index_dict:
        ei = data["bus", "transformer", "bus"].edge_index.cpu().numpy()
        ea = data["bus", "transformer", "bus"].edge_attr.cpu().numpy().astype(np.float64)
        for k in range(ei.shape[1]):
            u, v = int(ei[0, k]), int(ei[1, k])
            br_r, br_x, rate_a = ea[k, 2], ea[k, 3], ea[k, 4]
            tap = ea[k, 7] if ea.shape[1] > 7 and abs(ea[k, 7]) > 1e-4 else 1.0
            shift = ea[k, 8] if ea.shape[1] > 8 else 0.0
            denom = br_r * br_r + br_x * br_x
            b_val = (br_x / max(denom, 1e-8)) / tap
            branches.append((u, v, float(b_val), float(shift), float(rate_a)))

    # Equality constraints A x = b:
    # 1) Nodal power balance at every bus i: sum_{g in i} p_g - sum_{e=(i,j)} b_e (theta_i - theta_j - shift_e) = p_demand_i
    # 2) Reference slack bus angle theta_ref = 0
    a_rows, a_cols, a_vals = [], [], []
    b_eq = p_demand.copy()
    for g_idx, b_idx in zip(e_gb[0], e_gb[1]):
        a_rows.append(int(b_idx))
        a_cols.append(int(g_idx))
        a_vals.append(1.0)

    # Also build bus weighted Laplacian L_bus for Veto-1f (Static-Laplacian Deflation)
    lap_rows, lap_cols, lap_vals = [], [], []
    for u, v, b_val, shift, _ in branches:
        # flow f_uv = b_val * (theta_u - theta_v - shift) leaves u, enters v
        # -f_uv at bus u: -b_val * theta_u + b_val * theta_v + b_val * shift
        # +f_uv at bus v: +b_val * theta_u - b_val * theta_v - b_val * shift
        a_rows.extend([u, u, v, v])
        a_cols.extend([N_gen + u, N_gen + v, N_gen + u, N_gen + v])
        a_vals.extend([-b_val, b_val, b_val, -b_val])
        b_eq[u] -= b_val * shift
        b_eq[v] += b_val * shift

        w_lap = abs(b_val)
        lap_rows.extend([u, u, v, v])
        lap_cols.extend([u, v, u, v])
        lap_vals.extend([w_lap, -w_lap, -w_lap, w_lap])

    # Slack bus (bus_type == 3, else bus 0)
    slack_candidates = np.where(np.round(bus_x[:, 1]) == 3)[0]
    ref_bus = int(slack_candidates[0]) if len(slack_candidates) > 0 else 0
    a_rows.append(N_bus)
    a_cols.append(N_gen + ref_bus)
    a_vals.append(1.0)
    b_eq = np.concatenate([b_eq, np.array([0.0], dtype=np.float64)])
    A = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(N_bus + 1, N))

    # Inequality constraints G x <= h:
    # 1) Generator limits: p_g <= pmax, -p_g <= -pmin
    # 2) Branch thermal limits: b_e (theta_u - theta_v) <= rate_a + b_e*shift, and negative
    g_rows, g_cols, g_vals, h_list = [], [], [], []
    r_idx = 0
    for g_idx in range(N_gen):
        g_rows.append(r_idx)
        g_cols.append(g_idx)
        g_vals.append(1.0)
        h_list.append(float(pmax[g_idx]))
        r_idx += 1
        g_rows.append(r_idx)
        g_cols.append(g_idx)
        g_vals.append(-1.0)
        h_list.append(float(-pmin[g_idx]))
        r_idx += 1

    for u, v, b_val, shift, rate_a in branches:
        if rate_a > 1e-6 and rate_a < 1e5:
            g_rows.extend([r_idx, r_idx])
            g_cols.extend([N_gen + u, N_gen + v])
            g_vals.extend([b_val, -b_val])
            h_list.append(float(rate_a + b_val * shift))
            r_idx += 1

            g_rows.extend([r_idx, r_idx])
            g_cols.extend([N_gen + u, N_gen + v])
            g_vals.extend([-b_val, b_val])
            h_list.append(float(rate_a - b_val * shift))
            r_idx += 1

    G = sp.csc_matrix((g_vals, (g_rows, g_cols)), shape=(r_idx, N))
    h = np.array(h_list, dtype=np.float64)
    L_bus = sp.csc_matrix((lap_vals, (lap_rows, lap_cols)), shape=(N_bus, N_bus))

    return QPInstance(
        name=name,
        P_diag=P_diag,
        q=q,
        A=A,
        b=b_eq,
        G=G,
        h=h,
        meta={"N_bus": N_bus, "N_gen": N_gen, "N_branch": len(branches), "ref_bus": ref_bus, "L_bus": L_bus},
    )


def build_portfolio_qp(
    H: int = 50,
    N_asset: int = 50,
    r_F: int = 20,
    seed: int = 42,
    lam_tc: float = 0.05,
) -> QPInstance:
    """dXPP ICML 2026 Sec 4.3 style Multi-Period Dense-Factor Portfolio QP (auxiliary-variable sparse form).

    Variables x = [w_1..w_H (H*Na), f_1..f_H (H*r_F), u_1..u_H (H*Na)] with strictly diagonal P:
      0.5 * sum_t (w_t^T D_t w_t + ||f_t||^2 + lam_tc ||u_t||^2) - alpha_t^T w_t
    Equalities:
      1) 1^T w_t = 1  (H dense budget rows)
      2) F^T w_t - f_t = 0  (H*r_F dense factor rows)
      3) w_t - w_{t-1} - u_t = 0  (H*Na inter-temporal dynamics)
    Inequalities:
      1) 0 <= w_t <= 0.25 (position caps)
      2) -f_max <= f_t <= f_max (factor exposure bounds)
    """
    rng = np.random.default_rng(seed)
    n_w = H * N_asset
    n_f = H * r_F
    n_u = H * N_asset
    N = n_w + n_f + n_u

    D_diag = rng.uniform(0.05, 0.5, size=(H, N_asset))
    F_base = rng.normal(0.0, 1.0 / math.sqrt(N_asset), size=(N_asset, r_F))
    alpha = rng.normal(0.02, 0.05, size=(H, N_asset))
    w0 = np.full(N_asset, 1.0 / N_asset, dtype=np.float64)

    P_diag = np.concatenate([D_diag.ravel(), np.ones(n_f), np.full(n_u, lam_tc)])
    q = np.concatenate([-alpha.ravel(), np.zeros(n_f), np.zeros(n_u)])

    a_rows, a_cols, a_vals, b_list = [], [], [], []
    r_idx = 0
    # 1) Budget: 1^T w_t = 1
    for t in range(H):
        base_w = t * N_asset
        for j in range(N_asset):
            a_rows.append(r_idx)
            a_cols.append(base_w + j)
            a_vals.append(1.0)
        b_list.append(1.0)
        r_idx += 1

    # 2) Factor definition: F^T w_t - f_t = 0
    for t in range(H):
        base_w = t * N_asset
        base_f = n_w + t * r_F
        for k in range(r_F):
            for j in range(N_asset):
                a_rows.append(r_idx)
                a_cols.append(base_w + j)
                a_vals.append(float(F_base[j, k]))
            a_rows.append(r_idx)
            a_cols.append(base_f + k)
            a_vals.append(-1.0)
            b_list.append(0.0)
            r_idx += 1

    # 3) Dynamics: w_t - w_{t-1} - u_t = 0
    for t in range(H):
        base_w = t * N_asset
        base_u = n_w + n_f + t * N_asset
        for j in range(N_asset):
            a_rows.append(r_idx)
            a_cols.append(base_w + j)
            a_vals.append(1.0)
            a_rows.append(r_idx)
            a_cols.append(base_u + j)
            a_vals.append(-1.0)
            if t > 0:
                a_rows.append(r_idx)
                a_cols.append((t - 1) * N_asset + j)
                a_vals.append(-1.0)
                b_list.append(0.0)
            else:
                b_list.append(float(w0[j]))
            r_idx += 1

    A = sp.csc_matrix((a_vals, (a_rows, a_cols)), shape=(r_idx, N))
    b_eq = np.array(b_list, dtype=np.float64)

    # Inequalities: 0 <= w_t <= 0.25, -0.5 <= f_t <= 0.5
    g_rows, g_cols, g_vals, h_list = [], [], [], []
    gr = 0
    for i in range(n_w):
        g_rows.extend([gr, gr + 1])
        g_cols.extend([i, i])
        g_vals.extend([1.0, -1.0])
        h_list.extend([0.25, 0.0])
        gr += 2
    for i in range(n_f):
        g_rows.extend([gr, gr + 1])
        g_cols.extend([n_w + i, n_w + i])
        g_vals.extend([1.0, -1.0])
        h_list.extend([0.5, 0.5])
        gr += 2

    G = sp.csc_matrix((g_vals, (g_rows, g_cols)), shape=(gr, N))
    h = np.array(h_list, dtype=np.float64)
    return QPInstance(
        name=f"portfolio_H{H}_N{N_asset}_r{r_F}_s{seed}",
        P_diag=P_diag,
        q=q,
        A=A,
        b=b_eq,
        G=G,
        h=h,
        meta={"H": H, "N_asset": N_asset, "r_F": r_F, "F_base": F_base, "D_diag": D_diag, "lam_tc": lam_tc},
    )


def snapshot_to_saddle_system(
    qp: QPInstance,
    snap: KKTSnapshot,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[SaddleSystem, torch.Tensor, torch.Tensor]:
    """Convert a QPInstance + KKTSnapshot into a GPU SaddleSystem, RHS [rx; ry], and is_eq mask."""
    B = sp.vstack([qp.A, qp.G], format="coo")
    idx = torch.tensor(np.vstack([B.row, B.col]), device=device, dtype=torch.long)
    vals = torch.tensor(B.data, device=device, dtype=dtype)
    w_t = torch.tensor(snap.w_diag, device=device, dtype=dtype)
    c_t = torch.tensor(snap.c_diag, device=device, dtype=dtype)
    F_lr = torch.tensor(qp.F_lowrank, device=device, dtype=dtype) if qp.F_lowrank is not None else None
    sys = SaddleSystem(idx, vals, B.shape, w_t, c_t, F_lowrank=F_lr)
    rhs = torch.tensor(np.concatenate([snap.rx, snap.ry]), device=device, dtype=dtype)
    p = qp.A.shape[0]
    m = qp.G.shape[0]
    is_eq = torch.cat([torch.ones(p, device=device), torch.zeros(m, device=device)], dim=0)
    return sys, rhs, is_eq
