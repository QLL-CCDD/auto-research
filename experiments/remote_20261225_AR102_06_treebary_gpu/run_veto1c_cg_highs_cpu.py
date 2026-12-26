#!/usr/bin/env python3
"""
Offline CPU Veto-1c-CG (Column Generation + SciPy HiGHS Sparse Master LP) for AR102-06.

Tests the strongest CPU exact active-set baseline (same initial 8-NN active set +
exact FP64 pricing + SciPy HiGHS sparse master LP with 120s hard timeout per case).
Strictly CPU-only (zero GPU allocation, zero A100 queue time).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import scipy.optimize as sp_opt
import scipy.sparse as sp_sparse
import torch

from stage0a_benchmarks import (
    make_cifar100_tree_problem,
    make_grid2d_problem,
    make_stanford_bunny_problem,
)
from treebary_core import TreeProblem

torch.set_default_dtype(torch.float64)


def _edge_cost_block_np(prob: TreeProblem, eid: int, i0: int, i1: int, j0: int, j1: int) -> np.ndarray:
    e = prob.edges[eid]
    xp = prob.coords[e.parent][i0:i1].numpy()
    xc = prob.coords[e.child][j0:j1].numpy()
    if prob.dim <= 8:
        diff = xp[:, None, :] - xc[None, :, :]
        sq = np.sum(diff * diff, axis=-1)
    else:
        c = 0.5 * (xp.mean(axis=0, keepdims=True) + xc.mean(axis=0, keepdims=True))
        xpc = xp - c
        xcc = xc - c
        sq = np.maximum(
            0.0,
            np.sum(xpc * xpc, axis=1, keepdims=True)
            + np.sum(xcc * xcc, axis=1, keepdims=True).T
            - 2.0 * (xpc @ xcc.T),
        )
    if e.cost_type == "sq_l2":
        return e.weight * sq
    return e.weight * np.sqrt(sq)


def _init_knn_cpu(prob: TreeProblem, k_init: int = 8) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    ei_list, ej_list = [], []
    for e in prob.edges:
        mp_sz = prob.node_sizes[e.parent]
        mc_sz = prob.node_sizes[e.child]
        kp = min(k_init, mc_sz)
        kc = min(k_init, mp_sz)
        C = _edge_cost_block_np(prob, e.edge_id, 0, mp_sz, 0, mc_sz)
        r_idx = np.argpartition(C, kp - 1, axis=1)[:, :kp]
        c_idx = np.argpartition(C, kc - 1, axis=0)[:kc, :]
        ri = np.repeat(np.arange(mp_sz, dtype=np.int64), kp)
        rj = r_idx.reshape(-1).astype(np.int64)
        ci = c_idx.reshape(-1).astype(np.int64)
        cj = np.tile(np.arange(mc_sz, dtype=np.int64), kc)
        keys = np.unique(np.concatenate([ri * mc_sz + rj, ci * mc_sz + cj]))
        ei_list.append(keys // mc_sz)
        ej_list.append(keys % mc_sz)
    return ei_list, ej_list


def _solve_cg_highs(prob: TreeProblem, time_limit_s: float = 115.0) -> Dict[str, object]:
    t0 = time.perf_counter()
    edges_i, edges_j = _init_knn_cpu(prob, k_init=8)
    init_s = time.perf_counter() - t0
    highs_s = 0.0
    price_s = 0.0
    rounds = 0
    converged = False
    last_ub = None
    last_lb = None
    last_gap = None

    while time.perf_counter() - t0 < time_limit_s:
        rounds += 1
        th0 = time.perf_counter()
        # Build sparse master LP
        edge_offsets = []
        cur = 0
        c_parts = []
        for e in prob.edges:
            eid = e.edge_id
            edge_offsets.append(cur)
            ei, ej = edges_i[eid], edges_j[eid]
            xp = prob.coords[e.parent].numpy()[ei]
            xc = prob.coords[e.child].numpy()[ej]
            diff = xp - xc
            if e.cost_type == "sq_l2":
                ce = e.weight * np.sum(diff * diff, axis=-1)
            else:
                ce = e.weight * np.linalg.norm(diff, axis=-1)
            c_parts.append(ce)
            cur += ei.size

        nu_offsets = {}
        for u in prob.int_nodes:
            nu_offsets[u] = cur
            c_parts.append(np.zeros(prob.node_sizes[u], dtype=np.float64))
            cur += prob.node_sizes[u]

        # Phase-I Big-M slack variables (s_pos, s_neg >= 0) per row so restricted LP is ALWAYS feasible
        n_rows_total = sum(prob.node_sizes[e.parent] + prob.node_sizes[e.child] for e in prob.edges)
        big_m = 100.0
        slack_pos_off = cur
        c_parts.append(np.full(n_rows_total, big_m, dtype=np.float64))
        cur += n_rows_total
        slack_neg_off = cur
        c_parts.append(np.full(n_rows_total, big_m, dtype=np.float64))
        cur += n_rows_total

        n_vars = cur
        c_vec = np.concatenate(c_parts)

        rows, cols, vals, b_parts = [], [], [], []
        slot_slices = {}
        row_cur = 0
        for e in prob.edges:
            eid = e.edge_id
            mp_sz = prob.node_sizes[e.parent]
            mc_sz = prob.node_sizes[e.child]
            ei, ej = edges_i[eid], edges_j[eid]
            p_vars = edge_offsets[eid] + np.arange(ei.size, dtype=np.int64)

            slot_slices[(eid, 0)] = (row_cur, row_cur + mp_sz)
            rows.append(row_cur + ei)
            cols.append(p_vars)
            vals.append(np.ones(ei.size, dtype=np.float64))
            rows.append(row_cur + np.arange(mp_sz, dtype=np.int64))
            cols.append(nu_offsets[e.parent] + np.arange(mp_sz, dtype=np.int64))
            vals.append(-np.ones(mp_sz, dtype=np.float64))
            b_parts.append(np.zeros(mp_sz, dtype=np.float64))
            row_cur += mp_sz

            slot_slices[(eid, 1)] = (row_cur, row_cur + mc_sz)
            rows.append(row_cur + ej)
            cols.append(p_vars)
            vals.append(np.ones(ej.size, dtype=np.float64))
            if prob.is_leaf[e.child]:
                b_parts.append(prob.leaf_mu[e.child].numpy().copy())
            else:
                rows.append(row_cur + np.arange(mc_sz, dtype=np.int64))
                cols.append(nu_offsets[e.child] + np.arange(mc_sz, dtype=np.int64))
                vals.append(-np.ones(mc_sz, dtype=np.float64))
                b_parts.append(np.zeros(mc_sz, dtype=np.float64))
            row_cur += mc_sz

        # Add +s_pos - s_neg to every row
        all_r = np.arange(row_cur, dtype=np.int64)
        rows.append(all_r)
        cols.append(slack_pos_off + all_r)
        vals.append(np.ones(row_cur, dtype=np.float64))
        rows.append(all_r)
        cols.append(slack_neg_off + all_r)
        vals.append(-np.ones(row_cur, dtype=np.float64))

        A_eq = sp_sparse.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(row_cur, n_vars),
        )
        b_eq = np.concatenate(b_parts)
        rem = max(1.0, time_limit_s - (time.perf_counter() - t0))
        res = sp_opt.linprog(
            c_vec,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0.0, None),
            method="highs",
            options={"time_limit": rem, "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        highs_s += time.perf_counter() - th0
        if not res.success:
            return {
                "status": "TIMEOUT",
                "rounds": rounds,
                "wall_s": float(time.perf_counter() - t0),
                "highs_s": float(highs_s),
                "price_s": float(price_s),
                "active_edges": int(sum(x.size for x in edges_i)),
                "last_ub": last_ub,
                "last_lb": last_lb,
                "last_gap": last_gap,
            }

        slack_sum = float(np.sum(res.x[slack_pos_off:]))
        last_ub = float(res.fun)
        # Dual marginals in SciPy HiGHS: eqlin.marginals has sign so that c - A^T (-y) >= 0 -> y = -eqlin.marginals
        y_dual = -np.asarray(res.eqlin.marginals, dtype=np.float64)
        u_a = []
        u_b = []
        for e in prob.edges:
            r0, r1 = slot_slices[(e.edge_id, 0)]
            c0, c1 = slot_slices[(e.edge_id, 1)]
            u_a.append(y_dual[r0:r1].copy())
            u_b.append(y_dual[c0:c1].copy())

        # Pricing + Theorem 1 LB on CPU
        tp0 = time.perf_counter()
        # Step 1 zero-sum projection for LB
        ua_p = [x.copy() for x in u_a]
        ub_p = [x.copy() for x in u_b]
        for u in prob.int_nodes:
            inc = prob.incident[u]
            s_u = sum(ua_p[eid] if side == 0 else ub_p[eid] for eid, side in inc)
            sh = -s_u / float(len(inc))
            for eid, side in inc:
                if side == 0:
                    ua_p[eid] += sh
                else:
                    ub_p[eid] += sh

        lb = 0.0
        total_added = 0
        max_viol = 0.0
        for e in prob.edges:
            eid = e.edge_id
            mp_sz = prob.node_sizes[e.parent]
            mc_sz = prob.node_sizes[e.child]
            C = _edge_cost_block_np(prob, eid, 0, mp_sz, 0, mc_sz)
            if not prob.is_leaf[e.child]:
                u_hat = np.min(C - ua_p[eid][:, None], axis=0)
                delta = ub_p[eid] - u_hat
                ub_p[eid] = u_hat
                downs = prob.down_edges[e.child]
                for deid in downs:
                    ua_p[deid] += delta / float(len(downs))
            else:
                vt = np.min(C - ua_p[eid][:, None], axis=0)
                lb += float(np.dot(prob.leaf_mu[e.child].numpy(), vt))

            # Price against master duals (u_a, u_b)
            rc = C - u_a[eid][:, None] - u_b[eid][None, :]
            mv = max(0.0, float(-np.min(rc)))
            max_viol = max(max_viol, mv)
            if mv > 1e-8:
                k = 4
                r_idx = np.argpartition(rc, k - 1, axis=1)[:, :k]
                r_vals = np.take_along_axis(rc, r_idx, axis=1)
                rm = r_vals < -1e-8
                ri = np.repeat(np.arange(mp_sz, dtype=np.int64)[:, None], k, axis=1)[rm]
                rj = r_idx[rm].astype(np.int64)

                c_idx = np.argpartition(rc, k - 1, axis=0)[:k, :]
                c_vals = np.take_along_axis(rc, c_idx, axis=0)
                cm = c_vals < -1e-8
                ci = c_idx[cm].astype(np.int64)
                cj = np.repeat(np.arange(mc_sz, dtype=np.int64)[None, :], k, axis=0)[cm]

                new_k = np.unique(np.concatenate([ri * mc_sz + rj, ci * mc_sz + cj]))
                old_k = edges_i[eid] * mc_sz + edges_j[eid]
                merged = np.union1d(old_k, new_k)
                total_added += int(merged.size - old_k.size)
                edges_i[eid] = merged // mc_sz
                edges_j[eid] = merged % mc_sz

        price_s += time.perf_counter() - tp0
        last_lb = lb
        last_gap = abs(last_ub - lb) / max(1.0, abs(last_ub))
        if slack_sum <= 1e-9 and (last_gap <= 1e-6 or total_added == 0):
            converged = last_gap <= 1e-6
            break

    return {
        "status": "OPTIMAL" if converged else "TIMEOUT",
        "rounds": rounds,
        "wall_s": float(time.perf_counter() - t0),
        "init_s": float(init_s),
        "highs_s": float(highs_s),
        "price_s": float(price_s),
        "active_edges": int(sum(x.size for x in edges_i)),
        "edge_to_bfs": float(sum(x.size for x in edges_i) / float(prob.bfs_edge_bound)),
        "ub": last_ub,
        "lb": last_lb,
        "rel_gap": last_gap,
    }


def _worker(spec: Dict[str, object], data_dir: str, q: mp.Queue) -> None:
    dev = torch.device("cpu")
    kind = spec["kind"]
    if kind == "bunny":
        prob = make_stanford_bunny_problem(spec["name"], data_dir, spec["K"], spec["m"], spec["n"], spec["seed"], dev, spec["cost_type"])
    elif kind == "cifar_tree":
        prob = make_cifar100_tree_problem(spec["name"], data_dir, spec["n_sc"], spec["m_int"], spec["n_leaf"], spec["dim"], spec["seed"], dev, spec["cost_type"])
    elif kind == "grid2d":
        prob = make_grid2d_problem(spec["name"], spec["side"], spec["K"], spec["seed"], dev, spec["cost_type"])
    else:
        raise ValueError(kind)
    q.put(_solve_cg_highs(prob, time_limit_s=115.0))


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/ma-user/qll/ar-exp/AR102-06/data"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/home/ma-user/qll/ar-exp/AR102-06/results/stage0a_veto1c_cg_highs_cpu.json"
    timeout_s = 120.0
    specs = [
        {"name": "bunny_3d_K10_m1024_W2sq", "kind": "bunny", "K": 10, "m": 1024, "n": 1024, "seed": 201, "cost_type": "sq_l2"},
        {"name": "bunny_3d_K10_m4096_W2sq", "kind": "bunny", "K": 10, "m": 4096, "n": 4096, "seed": 202, "cost_type": "sq_l2"},
        {"name": "bunny_3d_K10_m4096_W1", "kind": "bunny", "K": 10, "m": 4096, "n": 4096, "seed": 203, "cost_type": "l2"},
        {"name": "cifar100_tree_4sc_m2048_n500_d64", "kind": "cifar_tree", "n_sc": 4, "m_int": 2048, "n_leaf": 500, "dim": 64, "seed": 204, "cost_type": "sq_l2"},
        {"name": "grid2d_K10_64x64_m4096_W2sq", "kind": "grid2d", "side": 64, "K": 10, "seed": 205, "cost_type": "sq_l2"},
    ]
    results = {}
    for sp in specs:
        print(f"[CPU Veto1c-CG-HiGHS] {sp['name']}...", flush=True)
        q: mp.Queue = mp.Queue()
        p = mp.Process(target=_worker, args=(sp, data_dir, q))
        t0 = time.perf_counter()
        p.start()
        p.join(timeout=timeout_s)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5.0)
            if p.is_alive():
                p.kill()
                p.join()
            rec = {"status": "TIMEOUT", "wall_s": float(time.perf_counter() - t0), "timeout_limit_s": timeout_s}
        else:
            rec = q.get() if not q.empty() else {"status": "ERROR", "wall_s": float(time.perf_counter() - t0)}
        results[sp["name"]] = rec
        print(f"  -> {sp['name']}: {rec['status']} | wall={rec['wall_s']:.2f}s | highs={rec.get('highs_s')} | gap={rec.get('rel_gap')}", flush=True)

    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {
                    "task_id": "AR102-06",
                    "role": "Veto-1c-CG Column-Generation CPU HiGHS Sparse Master LP (120s hard timeout)",
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                "cases": results,
            },
            f,
            indent=2,
        )
    os.replace(tmp, out_path)
    print(f"[CPU Veto1c-CG-HiGHS] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
