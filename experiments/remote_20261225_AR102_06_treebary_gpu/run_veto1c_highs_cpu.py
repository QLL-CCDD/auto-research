#!/usr/bin/env python3
"""
Offline CPU Veto-1c (SciPy HiGHS) Exact Reference & Timeout Benchmark for AR102-06.

Strictly CPU-only (zero GPU allocation, zero A100 queue time burned waiting on CPU simplex!).
Per External Review #67 [P1-2], every case runs in an isolated subprocess with hard timeout
<= 120s (marked TIMEOUT if exceeded). Also provides exact HiGHS reference OPT for Gate-0
non-square tree and small/medium Stanford Bunny exactness checks.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List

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


def _build_and_solve_highs(prob: TreeProblem) -> Dict[str, object]:
    t0 = time.perf_counter()
    # Guard against hopeless memory explosion (> 30M dense vars on CPU LP)
    if prob.total_dense_vars > 30_000_000:
        return {
            "status": "SKIPPED_MEMORY_WALL",
            "dense_vars": int(prob.total_dense_vars),
            "est_lp_gb": float(prob.total_dense_vars * 40 / (1024 ** 3)),
            "wall_s": 0.0,
            "opt_val": None,
        }

    edge_offsets: List[int] = []
    cur = 0
    c_parts: List[np.ndarray] = []
    for e in prob.edges:
        edge_offsets.append(cur)
        mp_sz = prob.node_sizes[e.parent]
        mc_sz = prob.node_sizes[e.child]
        xp = prob.coords[e.parent].cpu().numpy()
        xc = prob.coords[e.child].cpu().numpy()
        diff = xp[:, None, :] - xc[None, :, :]
        if e.cost_type == "sq_l2":
            C_e = e.weight * np.sum(diff * diff, axis=-1)
        else:
            C_e = e.weight * np.linalg.norm(diff, axis=-1)
        c_parts.append(C_e.reshape(-1))
        cur += mp_sz * mc_sz

    nu_offsets: Dict[int, int] = {}
    for u in prob.int_nodes:
        nu_offsets[u] = cur
        c_parts.append(np.zeros(prob.node_sizes[u], dtype=np.float64))
        cur += prob.node_sizes[u]

    n_vars = cur
    c_vec = np.concatenate(c_parts)

    rows, cols, vals, b_parts = [], [], [], []
    row_cur = 0
    for e in prob.edges:
        mp_sz = prob.node_sizes[e.parent]
        mc_sz = prob.node_sizes[e.child]
        v0 = edge_offsets[e.edge_id]
        ii = np.repeat(np.arange(mp_sz, dtype=np.int64), mc_sz)
        jj = np.tile(np.arange(mc_sz, dtype=np.int64), mp_sz)
        p_vars = v0 + ii * mc_sz + jj

        rows.append(row_cur + ii)
        cols.append(p_vars)
        vals.append(np.ones(mp_sz * mc_sz, dtype=np.float64))
        rows.append(row_cur + np.arange(mp_sz, dtype=np.int64))
        cols.append(nu_offsets[e.parent] + np.arange(mp_sz, dtype=np.int64))
        vals.append(-np.ones(mp_sz, dtype=np.float64))
        b_parts.append(np.zeros(mp_sz, dtype=np.float64))
        row_cur += mp_sz

        rows.append(row_cur + jj)
        cols.append(p_vars)
        vals.append(np.ones(mp_sz * mc_sz, dtype=np.float64))
        if prob.is_leaf[e.child]:
            b_parts.append(prob.leaf_mu[e.child].cpu().numpy().copy())
        else:
            rows.append(row_cur + np.arange(mc_sz, dtype=np.int64))
            cols.append(nu_offsets[e.child] + np.arange(mc_sz, dtype=np.int64))
            vals.append(-np.ones(mc_sz, dtype=np.float64))
            b_parts.append(np.zeros(mc_sz, dtype=np.float64))
        row_cur += mc_sz

    A_eq = sp_sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(row_cur, n_vars),
    )
    b_eq = np.concatenate(b_parts)
    build_s = time.perf_counter() - t0

    res = sp_opt.linprog(
        c_vec,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
            "ipm_optimality_tolerance": 1e-11,
            "time_limit": 115.0,
        },
    )
    wall_s = time.perf_counter() - t0
    if not res.success:
        return {
            "status": "TIMEOUT_OR_FAIL",
            "message": str(res.message),
            "dense_vars": int(prob.total_dense_vars),
            "build_s": float(build_s),
            "wall_s": float(wall_s),
            "opt_val": None,
        }
    return {
        "status": "OPTIMAL",
        "dense_vars": int(prob.total_dense_vars),
        "n_rows": int(row_cur),
        "build_s": float(build_s),
        "wall_s": float(wall_s),
        "opt_val": float(res.fun),
        "pi_nnz": int(np.sum(res.x[: prob.total_dense_vars] > 1e-12)),
        "bfs_bound": int(prob.bfs_edge_bound),
    }


def _worker(spec: Dict[str, object], data_dir: str, q: mp.Queue) -> None:
    dev = torch.device("cpu")
    kind = spec["kind"]
    if kind == "bunny":
        prob = make_stanford_bunny_problem(
            spec["name"], data_dir, spec["K"], spec["m"], spec["n"], spec["seed"], dev, spec["cost_type"]
        )
    elif kind == "cifar_tree":
        prob = make_cifar100_tree_problem(
            spec["name"], data_dir, spec["n_sc"], spec["m_int"], spec["n_leaf"], spec["dim"], spec["seed"], dev, spec["cost_type"]
        )
    elif kind == "grid2d":
        prob = make_grid2d_problem(
            spec["name"], spec["side"], spec["K"], spec["seed"], dev, spec["cost_type"]
        )
    else:
        raise ValueError(kind)
    q.put(_build_and_solve_highs(prob))


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/ma-user/qll/ar-exp/AR102-06/data"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/home/ma-user/qll/ar-exp/AR102-06/results/stage0a_veto1c_highs_cpu.json"
    timeout_s = 120.0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    specs = [
        # Gate-0 exact reference checks (small/non-square)
        {"name": "gate0_bunny_3d_K5_m128_W2sq", "kind": "bunny", "K": 5, "m": 128, "n": 128, "seed": 101, "cost_type": "sq_l2"},
        {"name": "gate0_bunny_3d_K5_m128_W1", "kind": "bunny", "K": 5, "m": 128, "n": 128, "seed": 102, "cost_type": "l2"},
        {"name": "gate0_cifar100_nonsq_2sc_m128_n64", "kind": "cifar_tree", "n_sc": 2, "m_int": 128, "n_leaf": 64, "dim": 64, "seed": 103, "cost_type": "sq_l2"},
        # Main Stage-0a cases (medium -> large wall check)
        {"name": "bunny_3d_K10_m1024_W2sq", "kind": "bunny", "K": 10, "m": 1024, "n": 1024, "seed": 201, "cost_type": "sq_l2"},
        {"name": "bunny_3d_K10_m4096_W2sq", "kind": "bunny", "K": 10, "m": 4096, "n": 4096, "seed": 202, "cost_type": "sq_l2"},
        {"name": "bunny_3d_K10_m4096_W1", "kind": "bunny", "K": 10, "m": 4096, "n": 4096, "seed": 203, "cost_type": "l2"},
        {"name": "cifar100_tree_4sc_m2048_n500_d64", "kind": "cifar_tree", "n_sc": 4, "m_int": 2048, "n_leaf": 500, "dim": 64, "seed": 204, "cost_type": "sq_l2"},
        {"name": "grid2d_K10_64x64_m4096_W2sq", "kind": "grid2d", "side": 64, "K": 10, "seed": 205, "cost_type": "sq_l2"},
    ]

    results = {}
    for sp in specs:
        print(f"[CPU HiGHS] Running {sp['name']} (hard timeout={timeout_s:.0f}s)...", flush=True)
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
            rec = {
                "status": "TIMEOUT",
                "wall_s": float(time.perf_counter() - t0),
                "timeout_limit_s": timeout_s,
                "opt_val": None,
            }
        else:
            rec = q.get() if not q.empty() else {"status": "ERROR", "wall_s": float(time.perf_counter() - t0), "opt_val": None}
        results[sp["name"]] = rec
        print(f"  -> {sp['name']}: status={rec['status']}, wall_s={rec['wall_s']:.2f}s, opt={rec.get('opt_val')}", flush=True)

    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            {
                "meta": {
                    "task_id": "AR102-06",
                    "role": "Veto-1c CPU HiGHS Offline Reference & Hard-Timeout Benchmark",
                    "hard_timeout_s": timeout_s,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                "cases": results,
            },
            f,
            indent=2,
        )
    os.replace(tmp, out_path)
    print(f"[CPU HiGHS] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
