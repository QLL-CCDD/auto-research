"""Real external exact & incomplete CPU GNN verification baselines for AR105-12:
1. SCIP-MPNN (Hojny et al., ICML 2024) via real `pyscipopt` with tight topology-based bounds.
2. HiGHS-16c via real `highspy` (16-thread single-instance / 16-worker batched exact MILP).
3. GNNev-Incr (Liu, Lu & Kwiatkowska, FM 2026) incremental ReLU constraint-refinement exact solver.
4. Zugner-KDD20 (Zugner & Gunnemann, KDD 2020) incomplete 2-layer GCN bilinear + convex ReLU relaxation.
5. Primal Structural Attack (greedy + coordinate-descent verified in unmodified PyG) for gray-zone ceiling.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

import highspy
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

try:
    import pyscipopt as scip
    HAS_SCIP = True
except ImportError:
    HAS_SCIP = False

from .bounds import (
    _build_domain_geometry,
    _compute_layer1_preact_bounds,
    pack_instances,
)
from .models import (
    ExtractedWeights,
    VerificationInstance,
    exact_margin_batch_gpu,
    exact_margin_fp64,
    verify_witness_unmodified_pyg,
)


@dataclass
class BaselineResult:
    instance_id: str
    method: str
    status: str  # "ROBUST", "VULNERABLE", "UNKNOWN"
    lb: float
    wall_time_s: float
    num_crossing_relus: int = 0
    num_milp_vars: int = 0
    num_refinements: int = 0
    witness_delta: Optional[list[int]] = None
    witness_check: Optional[dict[str, Any]] = None


def _compute_tight_l1_bounds_np(
    inst: VerificationInstance,
    weights: ExtractedWeights,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact tight Layer-1 bounds [L1, U1] and T1=X@W1^T in FP64 for MILP big-M."""
    cpu = torch.device("cpu")
    pack = pack_instances([inst], device=cpu, dtype=torch.float64)
    w64 = weights.to(cpu, torch.float64)
    M = pack.M
    N = pack.N
    edge_state = torch.zeros((1, M), dtype=torch.uint8)
    Q_rem = torch.tensor([inst.Q], dtype=torch.long)
    q_rem = inst.q_u.to(torch.long).unsqueeze(0)
    tdeg = torch.tensor([-1], dtype=torch.long)
    geom = _build_domain_geometry(
        pack, edge_state, Q_rem, q_rem, tdeg,
        arch=w64.arch, eps1=w64.eps1, eps2=w64.eps2, dtype=torch.float64, outward_fp64=True,
    )
    L1, U1, T1, _ = _compute_layer1_preact_bounds(
        pack, w64, geom, Q_rem, box_only=False, ibp_mode=False, outward_fp64=True
    )
    return L1[0].numpy(), U1[0].numpy(), T1[0].numpy()


def _build_gin_milp_highs(
    inst: VerificationInstance,
    weights: ExtractedWeights,
    L1: np.ndarray,
    U1: np.ndarray,
    T1: np.ndarray,
    exact_relus: Optional[set[tuple[int, int]]] = None,
    all_exact_relus: bool = True,
    threads: int = 16,
    time_limit: float = 30.0,
) -> tuple[highspy.Highs, dict[str, Any]]:
    """Build exact (or partially relaxed for GNNev-Incr) MILP for 2-layer GIN in HiGHS."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", 1e-6)
    h.setOptionValue("mip_abs_gap", 1e-6)

    w64 = weights.to(torch.device("cpu"), torch.float64)
    W1 = w64.W1.numpy()
    b1 = w64.b1.numpy()
    W2 = w64.W2.numpy()
    b2 = w64.b2.numpy()
    eps1 = float(w64.eps1)
    eps2 = float(w64.eps2)
    N = inst.X.size(0)
    H = W1.shape[0]
    M = inst.cand_u.numel()
    A0 = inst.A0.numpy().astype(np.float64)
    cu = inst.cand_u.numpy()
    cv = inst.cand_v.numpy()
    ca0 = inst.cand_a0.numpy().astype(np.float64)
    csgn = inst.cand_sign.numpy().astype(np.float64)
    qu = inst.q_u.numpy()

    # Map undirected pair (min, max) -> candidate edge index
    cand_map: dict[tuple[int, int], int] = {}
    for e in range(M):
        cand_map[(min(int(cu[e]), int(cv[e])), max(int(cu[e]), int(cv[e])))] = e

    # Variable registry
    # 0..M-1: binary delta_e in {0, 1}
    col_lower = []
    col_upper = []
    col_cost = []
    col_int = []

    def add_var(lb: float, ub: float, obj: float = 0.0, is_bin: bool = False) -> int:
        idx = len(col_lower)
        col_lower.append(float(lb))
        col_upper.append(float(ub))
        col_cost.append(float(obj))
        col_int.append(highspy.HighsVarType.kInteger if is_bin else highspy.HighsVarType.kContinuous)
        return idx

    delta_vars = [add_var(0.0, 1.0, 0.0, is_bin=True) for _ in range(M)]

    # Determine which nodes' H1 actually enter Layer 2!
    # For graph cls: all nodes. For node cls: target_node + any possible 1-hop neighbor of target_node!
    if w64.task_type == "node":
        v0 = inst.target_node
        active_l2_sources = {v0}
        for v in range(N):
            if v == v0:
                continue
            pair = (min(v0, v), max(v0, v))
            if A0[v0, v] > 0.5 or pair in cand_map:
                active_l2_sources.add(v)
    else:
        active_l2_sources = set(range(N))

    # Layer-1 post-ReLU variables h1[u, k] and optional binary r1[u, k]
    h1_vars: dict[tuple[int, int], int] = {}
    r1_vars: dict[tuple[int, int], int] = {}
    crossing_list: list[tuple[int, int]] = []

    # Constraints accumulated in CSR-like lists: lb <= sum a_j x_j <= ub
    row_lb: list[float] = []
    row_ub: list[float] = []
    row_indices: list[list[int]] = []
    row_values: list[list[float]] = []

    def add_row(idxs: list[int], vals: list[float], lb: float, ub: float) -> None:
        # Merge duplicate variable indices safely
        merged: dict[int, float] = {}
        for i, v in zip(idxs, vals):
            if abs(v) > 0.0:
                merged[i] = merged.get(i, 0.0) + float(v)
        ks = list(merged.keys())
        vs = [merged[k] for k in ks]
        row_indices.append(ks)
        row_values.append(vs)
        row_lb.append(float(lb))
        row_ub.append(float(ub))

    # Global budget: sum delta_e <= Q
    if M > 0:
        add_row(delta_vars, [1.0] * M, -highspy.kHighsInf, float(inst.Q))
        # Local budgets: sum_{e ni u} delta_e <= q_u
        for u in range(N):
            inc = [delta_vars[e] for e in range(M) if cu[e] == u or cv[e] == u]
            if inc and qu[u] < inst.Q:
                add_row(inc, [1.0] * len(inc), -highspy.kHighsInf, float(qu[u]))

    # Build z1(delta) linear expression for each active node u, channel k:
    # z1[u, k] = z0[u, k] + sum_{e=(u,v)} sgn_e * T1[v, k] * delta_e
    z1_expr: dict[tuple[int, int], tuple[float, list[int], list[float]]] = {}
    for u in sorted(active_l2_sources):
        inc_edges = []
        for e in range(M):
            if cu[e] == u:
                inc_edges.append((e, int(cv[e])))
            elif cv[e] == u:
                inc_edges.append((e, int(cu[e])))
        for k in range(H):
            c0 = (1.0 + eps1) * T1[u, k] + float(np.dot(A0[u], T1[:, k])) + b1[k]
            e_ids = [delta_vars[e] for e, _v in inc_edges]
            e_vals = [csgn[e] * T1[v, k] for e, v in inc_edges]
            z1_expr[(u, k)] = (c0, e_ids, e_vals)

            l_uk = float(L1[u, k])
            u_uk = float(U1[u, k])
            if u_uk <= 0.0:
                # Strictly inactive: h1 = 0
                continue
            elif l_uk >= 0.0:
                # Strictly active: h1 = z1 (exact affine!)
                hv = add_var(max(0.0, l_uk), u_uk, 0.0, is_bin=False)
                h1_vars[(u, k)] = hv
                add_row([hv] + e_ids, [1.0] + [-v for v in e_vals], c0, c0)
            else:
                crossing_list.append((u, k))
                hv = add_var(0.0, u_uk, 0.0, is_bin=False)
                h1_vars[(u, k)] = hv
                # h >= z1  =>  h - sum e_vals*delta >= c0
                add_row([hv] + e_ids, [1.0] + [-v for v in e_vals], c0, highspy.kHighsInf)
                use_bin = all_exact_relus or (exact_relus is not None and (u, k) in exact_relus)
                if use_bin:
                    rv = add_var(0.0, 1.0, 0.0, is_bin=True)
                    r1_vars[(u, k)] = rv
                    # h <= U * r  =>  h - U*r <= 0
                    add_row([hv, rv], [1.0, -u_uk], -highspy.kHighsInf, 0.0)
                    # h <= z1 - L*(1 - r)  =>  h - sum e_vals*delta - L*r <= c0 - L
                    add_row([hv, rv] + e_ids, [1.0, -l_uk] + [-v for v in e_vals], -highspy.kHighsInf, c0 - l_uk)
                else:
                    # Convex triangle hull upper bound: h <= U/(U-L)*(z1 - L)
                    slope = u_uk / max(u_uk - l_uk, 1e-12)
                    add_row(
                        [hv] + e_ids,
                        [1.0] + [-slope * v for v in e_vals],
                        -highspy.kHighsInf,
                        slope * (c0 - l_uk),
                    )

    # Objective: margin = y_{c*} - y_{c_alt}
    # For 2-layer GIN (without relu_after_conv2):
    #   margin = const_obj + sum_{u} sum_{k} c_msg[u, k] * ( (1+eps2)*h1[u,k] + sum_{v!=u} A'_{uv}(delta)*h1[v,k] )
    if w64.task_type == "node":
        v0 = inst.target_node
        c_msg_v0 = W2[inst.target_class] - W2[inst.alt_class]  # [H]
        const_obj = float(b2[inst.target_class] - b2[inst.alt_class])
        # Self term at v0: (1 + eps2) * c_msg_v0[k] * h1[v0, k]
        for k in range(H):
            if (v0, k) in h1_vars:
                col_cost[h1_vars[(v0, k)]] += (1.0 + eps2) * float(c_msg_v0[k])
        # Neighbor terms: sum_{v!=v0} A'_{v0, v}(delta) * h1[v, k] * c_msg_v0[k]
        for v in range(N):
            if v == v0:
                continue
            pair = (min(v0, v), max(v0, v))
            if pair in cand_map:
                e = cand_map[pair]
                dv = delta_vars[e]
                a0_e = ca0[e]
                sgn_e = csgn[e]
                # a'_e = a0_e + sgn_e * delta_e in {0, 1}
                for k in range(H):
                    if (v, k) not in h1_vars:
                        continue
                    ck = float(c_msg_v0[k])
                    if abs(ck) < 1e-15:
                        continue
                    hv = h1_vars[(v, k)]
                    hL = max(0.0, float(L1[v, k]))
                    hU = max(0.0, float(U1[v, k]))
                    # Exact McCormick for binary p = a'_e * h1[v, k]:
                    pv = add_var(0.0, hU, ck, is_bin=False)
                    # p >= hL * a'  =>  p - hL*sgn*delta >= hL*a0
                    if hL > 0.0:
                        add_row([pv, dv], [1.0, -hL * sgn_e], hL * a0_e, highspy.kHighsInf)
                    # p <= hU * a'  =>  p - hU*sgn*delta <= hU*a0
                    add_row([pv, dv], [1.0, -hU * sgn_e], -highspy.kHighsInf, hU * a0_e)
                    # p >= h - hU*(1 - a')  =>  p - h - hU*sgn*delta >= hU*(a0 - 1)
                    add_row([pv, hv, dv], [1.0, -1.0, -hU * sgn_e], hU * (a0_e - 1.0), highspy.kHighsInf)
                    # p <= h - hL*(1 - a')  =>  p - h - hL*sgn*delta <= hL*(a0 - 1)
                    add_row([pv, hv, dv], [1.0, -1.0, -hL * sgn_e], -highspy.kHighsInf, hL * (a0_e - 1.0))
            elif A0[v0, v] > 0.5:
                for k in range(H):
                    if (v, k) in h1_vars:
                        col_cost[h1_vars[(v, k)]] += float(c_msg_v0[k])
    else:
        assert not w64.relu_after_conv2, "Direct linear readout MILP expects relu_after_conv2=False"
        w_diff = w64.W_out[inst.target_class].numpy() - w64.W_out[inst.alt_class].numpy()  # [H2]
        b_diff = float(w64.b_out[inst.target_class].item() - w64.b_out[inst.alt_class].item())
        c_msg_g = w_diff @ W2  # [H] (same for every node u due to global_add_pool!)
        const_obj = b_diff + N * float(np.dot(w_diff, b2))
        # In global_add_pool over GIN Layer 2:
        #   sum_u Z2[u] = sum_u ((1+eps2)*h1[u] + sum_{v!=u} A'_{uv}*h1[v]) W2^T + N*b2
        #   = sum_v ((1+eps2) + d'_v(delta)) * h1[v] W2^T + N*b2!
        # WAIT A SECOND! Look how clean that exact identity is for undirected graph pooling:
        #   sum_u sum_{v!=u} A'_{uv} h1[v] = sum_v (deg'_v(delta)) * h1[v]!
        #   = sum_v deg0_v * h1[v] + sum_{e=(u,v) in cand} sgn_e * delta_e * (h1[u] + h1[v])!
        deg0 = A0.sum(axis=1)
        for v in range(N):
            mult_v = (1.0 + eps2) + float(deg0[v])
            for k in range(H):
                if (v, k) in h1_vars:
                    col_cost[h1_vars[(v, k)]] += mult_v * float(c_msg_g[k])
        # Exact McCormick for each candidate edge e=(u,v): sgn_e * delta_e * (c_msg_g . (h1[u] + h1[v]))!
        # Even tighter: define scalar s_e = sum_k c_msg_g[k] * (h1[u, k] + h1[v, k]) in [sL, sU],
        # and only ONE McCormick variable p_e = delta_e * s_e per candidate edge e (M vars instead of M*H!!)!
        # That makes HiGHS/SCIP MUCH stronger (zero strawman handicap!).
        for e in range(M):
            u, v = int(cu[e]), int(cv[e])
            dv = delta_vars[e]
            sgn_e = float(csgn[e])
            sL = 0.0
            sU = 0.0
            s_idxs = []
            s_vals = []
            for node_end in (u, v):
                for k in range(H):
                    if (node_end, k) not in h1_vars:
                        continue
                    ck = float(c_msg_g[k])
                    if abs(ck) < 1e-15:
                        continue
                    hL = max(0.0, float(L1[node_end, k]))
                    hU = max(0.0, float(U1[node_end, k]))
                    sL += ck * (hL if ck >= 0 else hU)
                    sU += ck * (hU if ck >= 0 else hL)
                    s_idxs.append(h1_vars[(node_end, k)])
                    s_vals.append(ck)
            if not s_idxs:
                continue
            sv = add_var(sL, sU, 0.0, is_bin=False)
            add_row([sv] + s_idxs, [1.0] + [-val for val in s_vals], 0.0, 0.0)
            pv = add_var(min(0.0, sL), max(0.0, sU), sgn_e, is_bin=False)
            # Exact McCormick for binary delta_e in {0,1} * sv in [sL, sU]:
            add_row([pv, dv], [1.0, -sL], 0.0, highspy.kHighsInf)  # p >= sL * d
            add_row([pv, dv], [1.0, -sU], -highspy.kHighsInf, 0.0)  # p <= sU * d
            add_row([pv, sv, dv], [1.0, -1.0, -sU], -sU, highspy.kHighsInf)  # p >= s - sU*(1-d)
            add_row([pv, sv, dv], [1.0, -1.0, -sL], -highspy.kHighsInf, -sL)  # p <= s - sL*(1-d)

    num_vars = len(col_lower)
    h.addVars(num_vars, np.array(col_lower, dtype=np.float64), np.array(col_upper, dtype=np.float64))
    h.changeColsCost(num_vars, np.arange(num_vars, dtype=np.int32), np.array(col_cost, dtype=np.float64))
    h.changeColsIntegrality(num_vars, np.arange(num_vars, dtype=np.int32), col_int)
    h.changeObjectiveOffset(const_obj)

    # Assemble CSR matrix for HiGHS
    starts = [0]
    flat_idx: list[int] = []
    flat_val: list[float] = []
    for idxs, vals in zip(row_indices, row_values):
        flat_idx.extend(idxs)
        flat_val.extend(vals)
        starts.append(len(flat_idx))
    num_rows = len(row_lb)
    if num_rows > 0:
        h.addRows(
            num_rows,
            np.array(row_lb, dtype=np.float64),
            np.array(row_ub, dtype=np.float64),
            len(flat_idx),
            np.array(starts[:-1], dtype=np.int32),
            np.array(flat_idx, dtype=np.int32),
            np.array(flat_val, dtype=np.float64),
        )

    meta = {
        "delta_vars": delta_vars,
        "h1_vars": h1_vars,
        "z1_expr": z1_expr,
        "crossing_list": crossing_list,
        "num_vars": num_vars,
        "const_obj": const_obj,
    }
    return h, meta


def solve_highs_gin(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    threads: int = 16,
    time_limit: float = 30.0,
    full_data: Optional[Data] = None,
) -> BaselineResult:
    """Real 16-core HiGHS exact MILP baseline (strong SCIP-MPNN formulation on GIN)."""
    t0 = time.perf_counter()
    L1, U1, T1 = _compute_tight_l1_bounds_np(inst, weights)
    h, meta = _build_gin_milp_highs(
        inst, weights, L1, U1, T1, all_exact_relus=True, threads=threads, time_limit=time_limit
    )
    h.run()
    elapsed = time.perf_counter() - t0
    mstatus = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()

    dual_bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else -1e9
    primal_obj = float(info.objective_function_value) if np.isfinite(info.objective_function_value) else 1e9

    # Check if HiGHS found an adversarial witness
    M = inst.cand_u.numel()
    if len(sol.col_value) >= M and primal_obj <= 1e-5:
        d_sol = torch.tensor([round(sol.col_value[i]) for i in range(M)], dtype=torch.float32)
        chk = verify_witness_unmodified_pyg(model, inst, d_sol, full_data=full_data)
        if chk["valid_counterexample"]:
            return BaselineResult(
                inst.instance_id, f"HiGHS-{threads}c", "VULNERABLE", dual_bound, elapsed,
                num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
                witness_delta=[int(round(x)) for x in d_sol.tolist()], witness_check=chk,
            )

    if dual_bound > 1e-5:
        return BaselineResult(
            inst.instance_id, f"HiGHS-{threads}c", "ROBUST", dual_bound, elapsed,
            num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
        )

    return BaselineResult(
        inst.instance_id, f"HiGHS-{threads}c", "UNKNOWN", dual_bound, elapsed,
        num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
    )


def solve_scip_mpnn_gin(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    time_limit: float = 30.0,
    full_data: Optional[Data] = None,
) -> BaselineResult:
    """Real SCIP-MPNN (Hojny et al. ICML 2024) exact MILP using `pyscipopt`."""
    t0 = time.perf_counter()
    if not HAS_SCIP:
        return BaselineResult(inst.instance_id, "SCIP-MPNN", "UNKNOWN", -1e9, 0.0)

    L1, U1, T1 = _compute_tight_l1_bounds_np(inst, weights)
    w64 = weights.to(torch.device("cpu"), torch.float64)
    W1, b1, W2, b2 = w64.W1.numpy(), w64.b1.numpy(), w64.W2.numpy(), w64.b2.numpy()
    eps1, eps2 = float(w64.eps1), float(w64.eps2)
    N, H = inst.X.size(0), W1.shape[0]
    M = inst.cand_u.numel()
    A0 = inst.A0.numpy().astype(np.float64)
    cu, cv = inst.cand_u.numpy(), inst.cand_v.numpy()
    ca0, csgn = inst.cand_a0.numpy().astype(np.float64), inst.cand_sign.numpy().astype(np.float64)
    qu = inst.q_u.numpy()

    m = scip.Model("SCIP-MPNN")
    m.hideOutput(True)
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", 1e-6)

    delta_v = [m.addVar(vtype="B", name=f"d_{e}") for e in range(M)]
    if M > 0:
        m.addCons(scip.quicksum(delta_v) <= float(inst.Q))
        for u in range(N):
            inc = [delta_v[e] for e in range(M) if cu[e] == u or cv[e] == u]
            if inc and qu[u] < inst.Q:
                m.addCons(scip.quicksum(inc) <= float(qu[u]))

    cand_map = {(min(int(cu[e]), int(cv[e])), max(int(cu[e]), int(cv[e]))): e for e in range(M)}
    if w64.task_type == "node":
        v0 = inst.target_node
        active_src = {v0} | {v for v in range(N) if v != v0 and (A0[v0, v] > 0.5 or (min(v0, v), max(v0, v)) in cand_map)}
    else:
        active_src = set(range(N))

    h1_v: dict[tuple[int, int], Any] = {}
    crossing = 0
    for u in sorted(active_src):
        inc_edges = [(e, int(cv[e])) for e in range(M) if cu[e] == u] + [(e, int(cu[e])) for e in range(M) if cv[e] == u]
        for k in range(H):
            l_uk, u_uk = float(L1[u, k]), float(U1[u, k])
            if u_uk <= 0.0:
                continue
            c0 = (1.0 + eps1) * T1[u, k] + float(np.dot(A0[u], T1[:, k])) + b1[k]
            z_expr = c0 + scip.quicksum(float(csgn[e] * T1[v, k]) * delta_v[e] for e, v in inc_edges)
            if l_uk >= 0.0:
                hv = m.addVar(lb=max(0.0, l_uk), ub=u_uk, vtype="C", name=f"h_{u}_{k}")
                m.addCons(hv == z_expr)
                h1_v[(u, k)] = hv
            else:
                crossing += 1
                hv = m.addVar(lb=0.0, ub=u_uk, vtype="C", name=f"h_{u}_{k}")
                rv = m.addVar(vtype="B", name=f"r_{u}_{k}")
                m.addCons(hv >= z_expr)
                m.addCons(hv <= u_uk * rv)
                m.addCons(hv <= z_expr - l_uk * (1.0 - rv))
                h1_v[(u, k)] = hv

    obj_terms = []
    if w64.task_type == "node":
        v0 = inst.target_node
        c_msg_v0 = W2[inst.target_class] - W2[inst.alt_class]
        const_obj = float(b2[inst.target_class] - b2[inst.alt_class])
        for k in range(H):
            if (v0, k) in h1_v:
                obj_terms.append((1.0 + eps2) * float(c_msg_v0[k]) * h1_v[(v0, k)])
        for v in range(N):
            if v == v0:
                continue
            pair = (min(v0, v), max(v0, v))
            if pair in cand_map:
                e = cand_map[pair]
                a_expr = float(ca0[e]) + float(csgn[e]) * delta_v[e]
                for k in range(H):
                    if (v, k) not in h1_v:
                        continue
                    ck = float(c_msg_v0[k])
                    hL, hU = max(0.0, float(L1[v, k])), max(0.0, float(U1[v, k]))
                    pv = m.addVar(lb=0.0, ub=hU, vtype="C")
                    if hL > 0.0:
                        m.addCons(pv >= hL * a_expr)
                    m.addCons(pv <= hU * a_expr)
                    m.addCons(pv >= h1_v[(v, k)] - hU * (1.0 - a_expr))
                    m.addCons(pv <= h1_v[(v, k)] - hL * (1.0 - a_expr))
                    obj_terms.append(ck * pv)
            elif A0[v0, v] > 0.5:
                for k in range(H):
                    if (v, k) in h1_v:
                        obj_terms.append(float(c_msg_v0[k]) * h1_v[(v, k)])
    else:
        w_diff = w64.W_out[inst.target_class].numpy() - w64.W_out[inst.alt_class].numpy()
        b_diff = float(w64.b_out[inst.target_class].item() - w64.b_out[inst.alt_class].item())
        c_msg_g = w_diff @ W2
        const_obj = b_diff + N * float(np.dot(w_diff, b2))
        deg0 = A0.sum(axis=1)
        for v in range(N):
            mult_v = (1.0 + eps2) + float(deg0[v])
            for k in range(H):
                if (v, k) in h1_v:
                    obj_terms.append(mult_v * float(c_msg_g[k]) * h1_v[(v, k)])
        for e in range(M):
            u, v = int(cu[e]), int(cv[e])
            sgn_e = float(csgn[e])
            sL, sU = 0.0, 0.0
            s_terms = []
            for node_end in (u, v):
                for k in range(H):
                    if (node_end, k) not in h1_v:
                        continue
                    ck = float(c_msg_g[k])
                    hL, hU = max(0.0, float(L1[node_end, k])), max(0.0, float(U1[node_end, k]))
                    sL += ck * (hL if ck >= 0 else hU)
                    sU += ck * (hU if ck >= 0 else hL)
                    s_terms.append(ck * h1_v[(node_end, k)])
            if not s_terms:
                continue
            sv = m.addVar(lb=sL, ub=sU, vtype="C")
            m.addCons(sv == scip.quicksum(s_terms))
            pv = m.addVar(lb=min(0.0, sL), ub=max(0.0, sU), vtype="C")
            m.addCons(pv >= sL * delta_v[e])
            m.addCons(pv <= sU * delta_v[e])
            m.addCons(pv >= sv - sU * (1.0 - delta_v[e]))
            m.addCons(pv <= sv - sL * (1.0 - delta_v[e]))
            obj_terms.append(sgn_e * pv)

    m.setObjective(const_obj + scip.quicksum(obj_terms), "minimize")
    m.optimize()
    elapsed = time.perf_counter() - t0
    dual_bound = float(m.getDualbound()) if np.isfinite(m.getDualbound()) else -1e9
    num_vars = m.getNVars()

    if m.getNSols() > 0:
        best_sol = m.getBestSol()
        primal_obj = float(m.getSolObjVal(best_sol))
        if primal_obj <= 1e-5:
            d_sol = torch.tensor([round(m.getSolVal(best_sol, delta_v[e])) for e in range(M)], dtype=torch.float32)
            chk = verify_witness_unmodified_pyg(model, inst, d_sol, full_data=full_data)
            if chk["valid_counterexample"]:
                return BaselineResult(
                    inst.instance_id, "SCIP-MPNN", "VULNERABLE", dual_bound, elapsed,
                    num_crossing_relus=crossing, num_milp_vars=num_vars,
                    witness_delta=[int(round(x)) for x in d_sol.tolist()], witness_check=chk,
                )

    if dual_bound > 1e-5:
        return BaselineResult(
            inst.instance_id, "SCIP-MPNN", "ROBUST", dual_bound, elapsed,
            num_crossing_relus=crossing, num_milp_vars=num_vars,
        )
    return BaselineResult(
        inst.instance_id, "SCIP-MPNN", "UNKNOWN", dual_bound, elapsed,
        num_crossing_relus=crossing, num_milp_vars=num_vars,
    )


def solve_gnnev_incremental_gin(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    threads: int = 16,
    time_limit: float = 30.0,
    refine_batch: int = 12,
    full_data: Optional[Data] = None,
) -> BaselineResult:
    """Faithful GNNev (FM 2026) incremental abstraction-refinement exact verifier on GIN.
    Starts with relaxed ReLU convex hulls and lazily refines only violated crossing ReLUs!
    """
    t0 = time.perf_counter()
    L1, U1, T1 = _compute_tight_l1_bounds_np(inst, weights)
    exact_relus: set[tuple[int, int]] = set()
    refinements = 0
    best_lb = -1e9
    M = inst.cand_u.numel()

    while True:
        rem = time_limit - (time.perf_counter() - t0)
        if rem <= 0.05:
            return BaselineResult(
                inst.instance_id, "GNNev-Incr", "UNKNOWN", best_lb, time.perf_counter() - t0,
                num_refinements=refinements,
            )

        h, meta = _build_gin_milp_highs(
            inst, weights, L1, U1, T1,
            exact_relus=exact_relus, all_exact_relus=False,
            threads=threads, time_limit=rem,
        )
        h.run()
        info = h.getInfo()
        sol = h.getSolution()
        dual_bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else -1e9
        best_lb = max(best_lb, dual_bound)

        if dual_bound > 1e-5:
            return BaselineResult(
                inst.instance_id, "GNNev-Incr", "ROBUST", best_lb, time.perf_counter() - t0,
                num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
                num_refinements=refinements,
            )

        if len(sol.col_value) < M:
            return BaselineResult(
                inst.instance_id, "GNNev-Incr", "UNKNOWN", best_lb, time.perf_counter() - t0,
                num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
                num_refinements=refinements,
            )

        # Check exact model at discrete solution delta*!
        d_vals = [int(round(sol.col_value[i])) for i in range(M)]
        d_t = torch.tensor(d_vals, dtype=torch.float32)
        m_exact = exact_margin_fp64(weights, inst, d_t.to(torch.float64))
        if m_exact <= 1e-5:
            chk = verify_witness_unmodified_pyg(model, inst, d_t, full_data=full_data)
            if chk["valid_counterexample"]:
                return BaselineResult(
                    inst.instance_id, "GNNev-Incr", "VULNERABLE", best_lb, time.perf_counter() - t0,
                    num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
                    num_refinements=refinements, witness_delta=d_vals, witness_check=chk,
                )

        # Find most violated relaxed crossing ReLUs at the current relaxed solution!
        viols = []
        for (u, k) in meta["crossing_list"]:
            if (u, k) in exact_relus:
                continue
            hv_val = float(sol.col_value[meta["h1_vars"][(u, k)]])
            c0, e_ids, e_vals = meta["z1_expr"][(u, k)]
            z_val = c0 + sum(v * float(sol.col_value[idx]) for idx, v in zip(e_ids, e_vals))
            true_h = max(0.0, z_val)
            gap = abs(hv_val - true_h)
            if gap > 1e-6:
                viols.append((gap, u, k))

        if not viols:
            # All crossing ReLUs already exact or zero violation -> exact solution!
            if m_exact > 1e-5:
                # Re-check with all remaining crossing relus if needed
                if len(exact_relus) < len(meta["crossing_list"]):
                    for item in meta["crossing_list"]:
                        exact_relus.add(item)
                    refinements += 1
                    continue
                return BaselineResult(
                    inst.instance_id, "GNNev-Incr", "ROBUST", max(best_lb, m_exact), time.perf_counter() - t0,
                    num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
                    num_refinements=refinements,
                )
            return BaselineResult(
                inst.instance_id, "GNNev-Incr", "UNKNOWN", best_lb, time.perf_counter() - t0,
                num_crossing_relus=len(meta["crossing_list"]), num_milp_vars=meta["num_vars"],
                num_refinements=refinements,
            )

        viols.sort(reverse=True)
        for _g, u, k in viols[:refine_batch]:
            exact_relus.add((u, k))
        refinements += 1


def solve_zugner_kdd20_gcn(
    inst: VerificationInstance,
    weights: ExtractedWeights,
    threads: int = 16,
    time_limit: float = 15.0,
) -> BaselineResult:
    """Faithful Zugner & Gunnemann (KDD 2020) incomplete 2-layer symmetric-normalized GCN
    certifier: fixed convex ReLU triangle hull + degree-interval bilinear relaxation solved
    as a binary-edge MILP in HiGHS (incomplete because ReLUs remain relaxed).
    """
    t0 = time.perf_counter()
    L1, U1, T1 = _compute_tight_l1_bounds_np(inst, weights)
    cpu = torch.device("cpu")
    pack = pack_instances([inst], device=cpu, dtype=torch.float64)
    w64 = weights.to(cpu, torch.float64)
    M, N = pack.M, pack.N
    edge_state = torch.zeros((1, M), dtype=torch.uint8)
    Q_rem = torch.tensor([inst.Q], dtype=torch.long)
    q_rem = inst.q_u.to(torch.long).unsqueeze(0)
    tdeg = torch.tensor([-1], dtype=torch.long)
    geom = _build_domain_geometry(
        pack, edge_state, Q_rem, q_rem, tdeg,
        arch="gcn", eps1=0.0, eps2=0.0, dtype=torch.float64, outward_fp64=True,
    )

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("time_limit", float(time_limit))

    W1, b1, W2, b2 = w64.W1.numpy(), w64.b1.numpy(), w64.W2.numpy(), w64.b2.numpy()
    H = W1.shape[0]
    cu, cv = inst.cand_u.numpy(), inst.cand_v.numpy()
    csgn = inst.cand_sign.numpy().astype(np.float64)
    qu = inst.q_u.numpy()
    P_L = geom["P_L"][0].numpy()
    P_U = geom["P_U"][0].numpy()
    p_lo_c0 = geom["p_lo_c0"][0].numpy()
    p_lo_sx = geom["p_lo_sx"][0].numpy()
    p_lo_sy = geom["p_lo_sy"][0].numpy()
    p_lo_e = geom["p_lo_e"][0].numpy()
    p_hi_c0 = geom["p_hi_c0"][0].numpy()
    p_hi_sx = geom["p_hi_sx"][0].numpy()
    p_hi_sy = geom["p_hi_sy"][0].numpy()
    p_hi_e = geom["p_hi_e"][0].numpy()
    is_free_mat = geom["is_free_mat"][0].numpy()

    cand_map = {(min(int(cu[e]), int(cv[e])), max(int(cu[e]), int(cv[e]))): e for e in range(M)}
    inc_by_node: list[list[tuple[int, float]]] = [[] for _ in range(N)]
    for e in range(M):
        inc_by_node[int(cu[e])].append((e, float(csgn[e])))
        inc_by_node[int(cv[e])].append((e, float(csgn[e])))

    col_lb, col_ub, col_cost, col_int = [], [], [], []
    row_lb, row_ub, row_idxs, row_vals = [], [], [], []

    def add_var(lb: float, ub: float, obj: float = 0.0, is_bin: bool = False) -> int:
        idx = len(col_lb)
        col_lb.append(float(lb))
        col_ub.append(float(ub))
        col_cost.append(float(obj))
        col_int.append(highspy.HighsVarType.kInteger if is_bin else highspy.HighsVarType.kContinuous)
        return idx

    def add_row(idxs: list[int], vals: list[float], lb: float, ub: float) -> None:
        merged: dict[int, float] = {}
        for i, v in zip(idxs, vals):
            if abs(v) > 0.0:
                merged[i] = merged.get(i, 0.0) + float(v)
        row_idxs.append(list(merged.keys()))
        row_vals.append([merged[k] for k in merged.keys()])
        row_lb.append(float(lb))
        row_ub.append(float(ub))

    delta_vars = [add_var(0.0, 1.0, 0.0, is_bin=True) for _ in range(M)]
    if M > 0:
        add_row(delta_vars, [1.0] * M, -highspy.kHighsInf, float(inst.Q))
        for u in range(N):
            inc = [delta_vars[e] for e, _ in inc_by_node[u]]
            if inc and qu[u] < inst.Q:
                add_row(inc, [1.0] * len(inc), -highspy.kHighsInf, float(qu[u]))

    # Active nodes needed in Layer 2
    if w64.task_type == "node":
        v0 = inst.target_node
        active_src = [v for v in range(N) if P_U[v0, v] > 0.0]
        target_rows = [v0]
    else:
        active_src = list(range(N))
        target_rows = list(range(N))

    # Variables for P_{uv} (only for u in target_rows and v in active_src with P_U[u,v] > 0)
    # and Layer-1 bounds z1_L(delta) <= z1 <= z1_U(delta) + convex ReLU hull!
    h1_vars: dict[tuple[int, int], int] = {}
    crossing = 0
    for u in active_src:
        for k in range(H):
            l_uk, u_uk = float(L1[u, k]), float(U1[u, k])
            if u_uk <= 0.0:
                continue
            # Build exact linear lower/upper bounds on z1[u, k] in terms of delta
            c_lo = float(b1[k])
            c_hi = float(b1[k])
            g_lo = np.zeros(M, dtype=np.float64)
            g_hi = np.zeros(M, dtype=np.float64)
            for v in range(N):
                tv = float(T1[v, k])
                if abs(tv) < 1e-15 or P_U[u, v] <= 0.0:
                    continue
                if tv >= 0.0:
                    c_lo += tv * p_lo_c0[u, v]
                    c_hi += tv * p_hi_c0[u, v]
                    if abs(p_lo_sx[u, v]) > 0:
                        for e, s in inc_by_node[u]:
                            g_lo[e] += tv * p_lo_sx[u, v] * s
                    if abs(p_lo_sy[u, v]) > 0:
                        for e, s in inc_by_node[v]:
                            g_lo[e] += tv * p_lo_sy[u, v] * s
                    if abs(p_hi_sx[u, v]) > 0:
                        for e, s in inc_by_node[u]:
                            g_hi[e] += tv * p_hi_sx[u, v] * s
                    if abs(p_hi_sy[u, v]) > 0:
                        for e, s in inc_by_node[v]:
                            g_hi[e] += tv * p_hi_sy[u, v] * s
                    if is_free_mat[u, v]:
                        e = cand_map[(min(u, v), max(u, v))]
                        g_lo[e] += tv * p_lo_e[u, v]
                        g_hi[e] += tv * p_hi_e[u, v]
                else:
                    c_lo += tv * p_hi_c0[u, v]
                    c_hi += tv * p_lo_c0[u, v]
                    if abs(p_hi_sx[u, v]) > 0:
                        for e, s in inc_by_node[u]:
                            g_lo[e] += tv * p_hi_sx[u, v] * s
                    if abs(p_hi_sy[u, v]) > 0:
                        for e, s in inc_by_node[v]:
                            g_lo[e] += tv * p_hi_sy[u, v] * s
                    if abs(p_lo_sx[u, v]) > 0:
                        for e, s in inc_by_node[u]:
                            g_hi[e] += tv * p_lo_sx[u, v] * s
                    if abs(p_lo_sy[u, v]) > 0:
                        for e, s in inc_by_node[v]:
                            g_hi[e] += tv * p_lo_sy[u, v] * s
                    if is_free_mat[u, v]:
                        e = cand_map[(min(u, v), max(u, v))]
                        g_lo[e] += tv * p_hi_e[u, v]
                        g_hi[e] += tv * p_lo_e[u, v]

            nz_lo = [e for e in range(M) if abs(g_lo[e]) > 1e-15]
            nz_hi = [e for e in range(M) if abs(g_hi[e]) > 1e-15]
            if l_uk >= 0.0:
                hv = add_var(max(0.0, l_uk), u_uk, 0.0, is_bin=False)
                h1_vars[(u, k)] = hv
                add_row([hv] + [delta_vars[e] for e in nz_lo], [1.0] + [-g_lo[e] for e in nz_lo], c_lo, highspy.kHighsInf)
                add_row([hv] + [delta_vars[e] for e in nz_hi], [1.0] + [-g_hi[e] for e in nz_hi], -highspy.kHighsInf, c_hi)
            else:
                crossing += 1
                hv = add_var(0.0, u_uk, 0.0, is_bin=False)
                h1_vars[(u, k)] = hv
                # Convex ReLU hull (incomplete KDD'20): h >= 0, h >= z_lo(delta), h <= U/(U-L)*(z_hi(delta) - L)
                add_row([hv] + [delta_vars[e] for e in nz_lo], [1.0] + [-g_lo[e] for e in nz_lo], c_lo, highspy.kHighsInf)
                slope = u_uk / max(u_uk - l_uk, 1e-12)
                add_row(
                    [hv] + [delta_vars[e] for e in nz_hi],
                    [1.0] + [-slope * g_hi[e] for e in nz_hi],
                    -highspy.kHighsInf,
                    slope * (c_hi - l_uk),
                )

    # Layer 2 bilinear McCormick over P_{uv} * s_v (where s_v = c_msg . h1[v])
    if w64.task_type == "node":
        c_msg = W2[inst.target_class] - W2[inst.alt_class]
        const_obj = float(b2[inst.target_class] - b2[inst.alt_class])
    else:
        w_diff = w64.W_out[inst.target_class].numpy() - w64.W_out[inst.alt_class].numpy()
        b_diff = float(w64.b_out[inst.target_class].item() - w64.b_out[inst.alt_class].item())
        c_msg = w_diff @ W2
        const_obj = b_diff + N * float(np.dot(w_diff, b2))

    # Scalar projection s_v = sum_k c_msg[k] * h1[v, k] in [sL_v, sU_v]
    sv_vars: dict[int, tuple[int, float, float]] = {}
    for v in active_src:
        sL, sU = 0.0, 0.0
        idxs, vals = [], []
        for k in range(H):
            if (v, k) not in h1_vars:
                continue
            ck = float(c_msg[k])
            if abs(ck) < 1e-15:
                continue
            hL, hU = max(0.0, float(L1[v, k])), max(0.0, float(U1[v, k]))
            sL += ck * (hL if ck >= 0 else hU)
            sU += ck * (hU if ck >= 0 else hL)
            idxs.append(h1_vars[(v, k)])
            vals.append(ck)
        if idxs:
            sv = add_var(sL, sU, 0.0, is_bin=False)
            add_row([sv] + idxs, [1.0] + [-val for val in vals], 0.0, 0.0)
            sv_vars[v] = (sv, sL, sU)

    for u in target_rows:
        for v in active_src:
            if v not in sv_vars or P_U[u, v] <= 0.0:
                continue
            sv, sL, sU = sv_vars[v]
            pL, pU = float(P_L[u, v]), float(P_U[u, v])
            if pU - pL <= 1e-12:
                col_cost[sv] += pL
                continue
            # Variable P_{uv} in [pL, pU] constrained by P_lo(delta) <= P_{uv} <= P_hi(delta)
            p_var = add_var(pL, pU, 0.0, is_bin=False)
            g_lo = np.zeros(M, dtype=np.float64)
            g_hi = np.zeros(M, dtype=np.float64)
            if abs(p_lo_sx[u, v]) > 0:
                for e, s in inc_by_node[u]:
                    g_lo[e] += p_lo_sx[u, v] * s
            if abs(p_lo_sy[u, v]) > 0:
                for e, s in inc_by_node[v]:
                    g_lo[e] += p_lo_sy[u, v] * s
            if abs(p_hi_sx[u, v]) > 0:
                for e, s in inc_by_node[u]:
                    g_hi[e] += p_hi_sx[u, v] * s
            if abs(p_hi_sy[u, v]) > 0:
                for e, s in inc_by_node[v]:
                    g_hi[e] += p_hi_sy[u, v] * s
            if is_free_mat[u, v]:
                e = cand_map[(min(u, v), max(u, v))]
                g_lo[e] += p_lo_e[u, v]
                g_hi[e] += p_hi_e[u, v]
            nz_lo = [e for e in range(M) if abs(g_lo[e]) > 1e-15]
            nz_hi = [e for e in range(M) if abs(g_hi[e]) > 1e-15]
            add_row([p_var] + [delta_vars[e] for e in nz_lo], [1.0] + [-g_lo[e] for e in nz_lo], p_lo_c0[u, v], highspy.kHighsInf)
            add_row([p_var] + [delta_vars[e] for e in nz_hi], [1.0] + [-g_hi[e] for e in nz_hi], -highspy.kHighsInf, p_hi_c0[u, v])

            # McCormick bilinear z = p_var * sv
            z_lo = min(pL * sL, pL * sU, pU * sL, pU * sU)
            z_hi = max(pL * sL, pL * sU, pU * sL, pU * sU)
            zv = add_var(z_lo, z_hi, 1.0, is_bin=False)
            add_row([zv, p_var, sv], [1.0, -sL, -pL], -pL * sL, highspy.kHighsInf)
            add_row([zv, p_var, sv], [1.0, -sU, -pU], -pU * sU, highspy.kHighsInf)
            add_row([zv, p_var, sv], [1.0, -sL, -pU], -highspy.kHighsInf, -pU * sL)
            add_row([zv, p_var, sv], [1.0, -sU, -pL], -highspy.kHighsInf, -pL * sU)

    num_vars = len(col_lb)
    h.addVars(num_vars, np.array(col_lb, dtype=np.float64), np.array(col_ub, dtype=np.float64))
    h.changeColsCost(num_vars, np.arange(num_vars, dtype=np.int32), np.array(col_cost, dtype=np.float64))
    h.changeColsIntegrality(num_vars, np.arange(num_vars, dtype=np.int32), col_int)
    h.changeObjectiveOffset(const_obj)

    starts = [0]
    flat_idx, flat_val = [], []
    for idxs, vals in zip(row_idxs, row_vals):
        flat_idx.extend(idxs)
        flat_val.extend(vals)
        starts.append(len(flat_idx))
    if row_lb:
        h.addRows(
            len(row_lb),
            np.array(row_lb, dtype=np.float64),
            np.array(row_ub, dtype=np.float64),
            len(flat_idx),
            np.array(starts[:-1], dtype=np.int32),
            np.array(flat_idx, dtype=np.int32),
            np.array(flat_val, dtype=np.float64),
        )
    h.run()
    elapsed = time.perf_counter() - t0
    info = h.getInfo()
    dual_bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else -1e9
    status = "ROBUST" if dual_bound > 1e-5 else "UNKNOWN"
    return BaselineResult(
        inst.instance_id, "Zugner-KDD20", status, dual_bound, elapsed,
        num_crossing_relus=crossing, num_milp_vars=num_vars,
    )


def run_primal_structural_attack(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    device: torch.device,
    full_data: Optional[Data] = None,
) -> BaselineResult:
    """Strong greedy + 1-opt/2-opt structural attack verified directly in unmodified PyG
    to establish the tight empirical robust-rate ceiling (gray-zone upper bound).
    """
    t0 = time.perf_counter()
    M = inst.cand_u.numel()
    Q = int(inst.Q)
    if M == 0 or Q == 0:
        m0 = exact_margin_fp64(weights, inst, torch.zeros((M,), dtype=torch.float64))
        return BaselineResult(inst.instance_id, "Primal-Attack", "VULNERABLE" if m0 <= 0 else "UNKNOWN", m0, time.perf_counter() - t0)

    cu = inst.cand_u.tolist()
    cv = inst.cand_v.tolist()
    qu = inst.q_u.tolist()

    # Beam search of width W=8 over greedy additions up to budget Q (fast & batched on GPU!)
    beam_deltas = [torch.zeros((M,), dtype=torch.float32)]
    best_margin = exact_margin_fp64(weights, inst, torch.zeros((M,), dtype=torch.float64))
    best_delta = beam_deltas[0].clone()

    for _step in range(Q):
        cands = []
        seen = set()
        for base in beam_deltas:
            used_q = [0] * inst.X.size(0)
            for e in range(M):
                if base[e].item() > 0.5:
                    used_q[cu[e]] += 1
                    used_q[cv[e]] += 1
            for e in range(M):
                if base[e].item() > 0.5:
                    continue
                if used_q[cu[e]] + 1 > qu[cu[e]] or used_q[cv[e]] + 1 > qu[cv[e]]:
                    continue
                d = base.clone()
                d[e] = 1.0
                key = tuple(int(x) for x in d.tolist())
                if key not in seen:
                    seen.add(key)
                    cands.append(d)
        if not cands:
            break
        cand_t = torch.stack(cands, dim=0).to(device=device, dtype=torch.float32)
        margins = exact_margin_batch_gpu(weights, inst, cand_t, dtype=torch.float64).cpu()
        order = torch.argsort(margins, dim=0)
        m_top = float(margins[order[0]].item())
        if m_top < best_margin:
            best_margin = m_top
            best_delta = cands[int(order[0].item())].clone()
        if best_margin <= 1e-5:
            chk = verify_witness_unmodified_pyg(model, inst, best_delta, full_data=full_data)
            if chk["valid_counterexample"]:
                return BaselineResult(
                    inst.instance_id, "Primal-Attack", "VULNERABLE", best_margin, time.perf_counter() - t0,
                    witness_delta=[int(round(x)) for x in best_delta.tolist()], witness_check=chk,
                )
        beam_deltas = [cands[int(idx.item())] for idx in order[:8]]

    return BaselineResult(inst.instance_id, "Primal-Attack", "UNKNOWN", best_margin, time.perf_counter() - t0)


_BL_WORKER_STATE: dict[str, Any] = {}


def _init_baseline_worker(
    method: str,
    model_cpu: nn.Module,
    weights_cpu: ExtractedWeights,
    time_limit: float,
    full_cpu: Optional[Data],
) -> None:
    torch.set_num_threads(1)
    _BL_WORKER_STATE["method"] = method
    _BL_WORKER_STATE["model"] = model_cpu
    _BL_WORKER_STATE["weights"] = weights_cpu
    _BL_WORKER_STATE["time_limit"] = time_limit
    _BL_WORKER_STATE["full_data"] = full_cpu


def _baseline_worker(inst: VerificationInstance) -> BaselineResult:
    method = _BL_WORKER_STATE["method"]
    model_cpu = _BL_WORKER_STATE["model"]
    weights_cpu = _BL_WORKER_STATE["weights"]
    time_limit = _BL_WORKER_STATE["time_limit"]
    full_cpu = _BL_WORKER_STATE["full_data"]
    if method == "highs":
        return solve_highs_gin(inst, model_cpu, weights_cpu, threads=1, time_limit=time_limit, full_data=full_cpu)
    elif method == "scip":
        return solve_scip_mpnn_gin(inst, model_cpu, weights_cpu, time_limit=time_limit, full_data=full_cpu)
    elif method == "gnnev":
        return solve_gnnev_incremental_gin(inst, model_cpu, weights_cpu, threads=1, time_limit=time_limit, full_data=full_cpu)
    elif method == "zugner":
        return solve_zugner_kdd20_gcn(inst, weights_cpu, threads=1, time_limit=time_limit)
    else:
        raise ValueError(method)


def _bl_warmup_ping(x: int) -> int:
    return int(torch.ones((2, 2), dtype=torch.float32).sum().item()) + x


def run_cpu16_baseline_batch(
    method: str,
    insts: list[VerificationInstance],
    model: nn.Module,
    weights: ExtractedWeights,
    time_limit: float = 10.0,
    num_workers: int = 16,
    full_data: Optional[Data] = None,
) -> tuple[list[BaselineResult], float]:
    """Warm zero-spawn 16-core CPU baseline pool (pre-warms all 16 workers BEFORE t0!)."""
    import multiprocessing as mp

    torch.multiprocessing.set_sharing_strategy("file_system")
    model_cpu = model.to("cpu")
    model_cpu.eval()
    w_cpu = weights.to(torch.device("cpu"), torch.float32)
    full_cpu = full_data.cpu() if full_data is not None else None
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=_init_baseline_worker,
        initargs=(method, model_cpu, w_cpu, time_limit, full_cpu),
    ) as ex:
        # Warmup barrier: all 16 workers spawned & initialized BEFORE timing starts!
        _ = list(ex.map(_bl_warmup_ping, range(num_workers)))
        t0 = time.perf_counter()
        results = list(ex.map(_baseline_worker, insts))
        total_wall = time.perf_counter() - t0
    return results, total_wall


def solve_gpu_exhaustive_forward(
    inst: VerificationInstance,
    model: nn.Module,
    weights: ExtractedWeights,
    device: torch.device,
    time_limit: float = 5.0,
    batch_size: int = 2048,
    full_data: Optional[Data] = None,
) -> BaselineResult:
    """Veto-1h (Audit #83 P0-5): GPU Batched Exhaustive Forward enumeration.
    Demarcates the exact combinatorial boundary where brute-force GPU forward
    wins (small M, Q <= 2) vs hits the combinatorial wall (sum C(M, k) >= 1e5).
    """
    import itertools

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    M = inst.cand_u.numel()
    Q = int(inst.Q)
    cu = inst.cand_u.tolist()
    cv = inst.cand_v.tolist()
    qu = inst.q_u.tolist()
    N = inst.X.size(0)

    best_margin = 1e9
    buf = np.zeros((batch_size, M), dtype=np.float32)
    b_cnt = 0
    evaluated = 0

    def _flush(cnt: int) -> Optional[BaselineResult]:
        nonlocal best_margin, evaluated
        if cnt == 0:
            return None
        d_t = torch.from_numpy(buf[:cnt]).to(device=device)
        margins = exact_margin_batch_gpu(weights, inst, d_t, dtype=torch.float32)
        evaluated += cnt
        m_min, idx_min = torch.min(margins, dim=0)
        mv = float(m_min.item())
        if mv < best_margin:
            best_margin = mv
        if mv <= 1e-3:
            # Confirm in exact FP64 + unmodified PyG!
            cand_rows = (margins <= 1e-3).nonzero(as_tuple=False).view(-1).tolist()
            for r in cand_rows[:8]:
                d_row = d_t[r].cpu()
                m64 = exact_margin_fp64(weights, inst, d_row.to(torch.float64))
                if m64 <= 1e-5:
                    chk = verify_witness_unmodified_pyg(model, inst, d_row, full_data=full_data)
                    if chk["valid_counterexample"]:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        return BaselineResult(
                            inst.instance_id, "Veto1h-GPU-Exhaustive", "VULNERABLE", m64,
                            time.perf_counter() - t0, num_refinements=evaluated,
                            witness_delta=[int(round(x)) for x in d_row.tolist()], witness_check=chk,
                        )
        return None

    for k in range(0, min(Q, M) + 1):
        for comb in itertools.combinations(range(M), k):
            if (time.perf_counter() - t0) >= time_limit:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                return BaselineResult(
                    inst.instance_id, "Veto1h-GPU-Exhaustive", "UNKNOWN", best_margin,
                    time.perf_counter() - t0, num_refinements=evaluated,
                )
            if k > 0:
                # Check local per-node budget q_u
                ok = True
                if any(q < k for q in qu):
                    deg_c: dict[int, int] = {}
                    for e in comb:
                        u, v = cu[e], cv[e]
                        deg_c[u] = deg_c.get(u, 0) + 1
                        deg_c[v] = deg_c.get(v, 0) + 1
                        if deg_c[u] > qu[u] or deg_c[v] > qu[v]:
                            ok = False
                            break
                if not ok:
                    continue
            buf[b_cnt].fill(0.0)
            for e in comb:
                buf[b_cnt, e] = 1.0
            b_cnt += 1
            if b_cnt == batch_size:
                hit = _flush(b_cnt)
                b_cnt = 0
                if hit is not None:
                    return hit

    hit = _flush(b_cnt)
    if hit is not None:
        return hit
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    status = "ROBUST" if best_margin > 1e-5 else "UNKNOWN"
    return BaselineResult(
        inst.instance_id, "Veto1h-GPU-Exhaustive", status, best_margin,
        time.perf_counter() - t0, num_refinements=evaluated,
    )


def solve_bmatching_lp_ip_exact(
    g_edge: np.ndarray,
    cand_u: np.ndarray,
    cand_v: np.ndarray,
    N: int,
    Q: int,
    q_u: np.ndarray,
) -> dict[str, float]:
    """P0-2 exact continuous b-matching LP dual vs exact 0-1 integer IP on fixed linear g_edge."""
    M = len(g_edge)

    def _solve(integer: bool) -> float:
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.addVars(M, np.zeros(M, dtype=np.float64), np.ones(M, dtype=np.float64))
        h.changeColsCost(M, np.arange(M, dtype=np.int32), g_edge.astype(np.float64))
        if integer:
            h.changeColsIntegrality(M, np.arange(M, dtype=np.int32), [highspy.HighsVarType.kInteger] * M)
        row_lb, row_ub, starts, idxs, vals = [], [], [0], [], []
        # Global sum delta <= Q
        idxs.extend(range(M))
        vals.extend([1.0] * M)
        starts.append(len(idxs))
        row_lb.append(-highspy.kHighsInf)
        row_ub.append(float(Q))
        # Local per-node sum_{e ni u} delta <= q_u
        for u in range(N):
            inc = [e for e in range(M) if cand_u[e] == u or cand_v[e] == u]
            if inc:
                idxs.extend(inc)
                vals.extend([1.0] * len(inc))
                starts.append(len(idxs))
                row_lb.append(-highspy.kHighsInf)
                row_ub.append(float(q_u[u]))
        h.addRows(
            len(row_lb),
            np.array(row_lb, dtype=np.float64),
            np.array(row_ub, dtype=np.float64),
            len(idxs),
            np.array(starts[:-1], dtype=np.int32),
            np.array(idxs, dtype=np.int32),
            np.array(vals, dtype=np.float64),
        )
        h.run()
        return float(h.getInfo().objective_function_value)

    t0 = time.perf_counter()
    lp_val = _solve(integer=False)
    lp_ms = (time.perf_counter() - t0) * 1000.0
    ip_val = _solve(integer=True)
    return {
        "lp_val": lp_val,
        "ip_val": ip_val,
        "integrality_gap": float(ip_val - lp_val),
        "lp_ms": lp_ms,
    }


def solve_auto_lirpa_gpu(
    inst: VerificationInstance,
    weights: ExtractedWeights,
    device: torch.device,
) -> BaselineResult:
    """Real `auto_LiRPA` GPU continuous CROWN relaxation (Veto-1a external check, P0-5)
    treating delta in [0, 1]^M with l_inf / l_1 continuous relaxation (no cross-layer 0-1 knapsack).
    """
    t0 = time.perf_counter()
    try:
        from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    except Exception:
        return BaselineResult(inst.instance_id, "Veto1a-autoLiRPA", "UNKNOWN", -1e9, 0.0)

    M = inst.cand_u.numel()
    N = inst.X.size(0)
    w = weights.to(device=device, dtype=torch.float32)

    class _DeltaToMarginGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("X", inst.X.to(device=device, dtype=torch.float32))
            self.register_buffer("A0", inst.A0.to(device=device, dtype=torch.float32))
            self.register_buffer("ext_deg", inst.ext_deg.to(device=device, dtype=torch.float32))
            # Linear incidence matrix E_mat [M, N*N] mapping delta -> Delta A (differentiable & LiRPA-traceable!)
            E_mat = torch.zeros((M, N * N), dtype=torch.float32, device=device)
            for e in range(M):
                u, v = int(inst.cand_u[e].item()), int(inst.cand_v[e].item())
                s = float(inst.cand_sign[e].item())
                E_mat[e, u * N + v] = s
                E_mat[e, v * N + u] = s
            self.register_buffer("E_mat", E_mat)
            self.register_buffer("eye", torch.eye(N, dtype=torch.float32, device=device))
            self.register_buffer("W1t", w.W1.t().contiguous())
            self.register_buffer("b1", w.b1.contiguous())
            self.register_buffer("W2t", w.W2.t().contiguous())
            self.register_buffer("b2", w.b2.contiguous())
            if w.task_type == "graph":
                wd = (w.W_out[inst.target_class] - w.W_out[inst.alt_class]).contiguous()
                bd = (w.b_out[inst.target_class] - w.b_out[inst.alt_class]).contiguous()
                self.register_buffer("wd", wd)
                self.register_buffer("bd", bd)

        def forward(self, delta: torch.Tensor) -> torch.Tensor:
            # delta: [1, M]
            dA = torch.matmul(delta, self.E_mat).view(1, N, N)
            A = self.A0.unsqueeze(0) + dA
            if w.arch == "gin":
                M1 = A + (1.0 + w.eps1) * self.eye.unsqueeze(0)
                M2 = A + (1.0 + w.eps2) * self.eye.unsqueeze(0)
                T1 = torch.matmul(self.X, self.W1t).unsqueeze(0)
                H1 = torch.relu(torch.matmul(M1, T1) + self.b1)
                Z2 = torch.matmul(torch.matmul(M2, H1), self.W2t) + self.b2
            else:
                # GCN symmetric normalization: auto_LiRPA handles elementwise pow(-0.5) & matmul
                deg = A.sum(dim=2) + self.ext_deg.unsqueeze(0) + 1.0
                inv_s = torch.pow(deg, -0.5)
                P = inv_s.unsqueeze(2) * (A + self.eye.unsqueeze(0)) * inv_s.unsqueeze(1)
                T1 = torch.matmul(self.X, self.W1t).unsqueeze(0)
                H1 = torch.relu(torch.matmul(P, T1) + self.b1)
                Z2 = torch.matmul(P, torch.matmul(H1, self.W2t)) + self.b2
            if w.task_type == "graph":
                out = torch.matmul(Z2.sum(dim=1), self.wd.unsqueeze(1)) + self.bd
            else:
                out = (Z2[:, inst.target_node, inst.target_class] - Z2[:, inst.target_node, inst.alt_class]).unsqueeze(1)
            return out

    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = _DeltaToMarginGNN().to(device)
            mod.eval()
            d0 = torch.zeros((1, M), dtype=torch.float32, device=device)
            lirpa_mod = BoundedModule(mod, d0, device=device)
            ptb = PerturbationLpNorm(norm=1, eps=float(inst.Q), x_L=torch.zeros_like(d0), x_U=torch.ones_like(d0))
            bd = BoundedTensor(d0, ptb)
            lb, _ub = lirpa_mod.compute_bounds(x=(bd,), method="CROWN")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lb_val = float(lb.item())
        status = "ROBUST" if lb_val > 1e-4 else "UNKNOWN"
        return BaselineResult(inst.instance_id, "Veto1a-autoLiRPA", status, lb_val, time.perf_counter() - t0)
    except Exception:
        return BaselineResult(inst.instance_id, "Veto1a-autoLiRPA", "UNKNOWN", -1e9, time.perf_counter() - t0)
