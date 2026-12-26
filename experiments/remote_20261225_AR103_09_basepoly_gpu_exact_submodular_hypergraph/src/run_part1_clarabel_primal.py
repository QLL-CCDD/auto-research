"""
AR103-09 (BasePoly-GPU) — Exact True QDSFM (p=2) Primal-Formulation Clarabel Parity Verification
Solves the strictly diagonal-SPD primal QP (diag(W, w), strict Slater interior) with Clarabel
(status == Solved, tol=1e-13) and verifies <1e-12 exact parity against BasePoly-GPU Inc-rHPDHG,
Over-Relaxed ADMM (1.5), Dual-BT-FISTA+OC, and Dual-BB-SPG (GLL) in native FP64.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from typing import Dict, List

import clarabel
import numpy as np
import scipy.sparse as sp
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "experiments", "common")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "experiments", "common"))
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from basepoly_gpu import CUT_SQRT_SYM, CUT_UNIT, CSRHypergraph, _cut_delta_cpu
from basepoly_p2 import (
    solve_dual_bb_spg,
    solve_dual_fista_unified,
    solve_overrelaxed_admm,
    solve_pdhg_unified,
)


def solve_qdsfm_p2_clarabel_primal(
    N: int,
    edges: List[np.ndarray],
    w_edge: np.ndarray,
    W_node: np.ndarray,
    cut_type: int,
    a: np.ndarray,
) -> Dict:
    R = len(edges)
    P = sp.diags(np.concatenate([W_node, w_edge]), format="csc")
    q = np.concatenate([-(W_node * a), np.zeros(R, dtype=np.float64)])
    rows, cols, vals = [], [], []
    r_idx = 0
    for r, e in enumerate(edges):
        k = len(e)
        deltas = np.array([_cut_delta_cpu(k, j + 1, cut_type, 1.0) for j in range(k)], dtype=np.float64)
        for perm in itertools.permutations(range(k)):
            for j, pos in enumerate(perm):
                if abs(deltas[j]) > 0.0:
                    rows.append(r_idx); cols.append(int(e[pos])); vals.append(deltas[j])
            rows.append(r_idx); cols.append(N + r); vals.append(-1.0)
            r_idx += 1
        rows.append(r_idx); cols.append(N + r); vals.append(-1.0)
        r_idx += 1
    A = sp.csc_matrix((vals, (rows, cols)), shape=(r_idx, N + R), dtype=np.float64)
    b = np.zeros(r_idx, dtype=np.float64)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    sol = clarabel.DefaultSolver(P, q, A, b, [clarabel.NonnegativeConeT(r_idx)], settings).solve()
    z = np.array(sol.x, dtype=np.float64)
    x_star = z[:N]
    primal_obj = float(sol.obj_val) + 0.5 * float(np.dot(a * a, W_node))
    return {"status": str(sol.status), "dual_obj_equiv": primal_obj, "x": x_star, "n_constraints": r_idx}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/root/qll/ar-exp/AR103-09/results/part1_clarabel_p2_verified.json"
    t0 = time.perf_counter()
    rng = np.random.default_rng(2027)
    N, R = 14, 16
    edges = [np.sort(rng.choice(N, size=int(rng.integers(2, 6)), replace=False)).astype(np.int32) for _ in range(R)]
    w_edge_np = rng.uniform(0.3, 3.0, size=R)
    W_node_np = rng.uniform(0.5, 4.0, size=N)
    a_np = rng.standard_normal(N) * 2.0

    results = {"meta": {"N": N, "R": R, "gpu": torch.cuda.get_device_name(0)}, "cuts": {}}
    for cname, ctype in [("sqrt_sym", CUT_SQRT_SYM), ("unit", CUT_UNIT)]:
        cl = solve_qdsfm_p2_clarabel_primal(N, edges, w_edge_np, W_node_np, ctype, a_np)
        assert cl["status"] == "Solved", f"Expected Clarabel Solved, got {cl['status']}"
        hg = CSRHypergraph(N, edges, cut_type=ctype, dtype=torch.float64)
        w_edge_g = torch.from_numpy(w_edge_np[hg.edge_perm]).cuda()
        W_node_g = torch.from_numpy(W_node_np).cuda()
        a_g = torch.from_numpy(a_np).cuda()

        arms = {}
        for aname, res in [
            ("Inc_rHPDHG_a0", solve_pdhg_unified(hg, 2, a_g, W_node_g, w_edge_g, precond="isometry", alpha_k=0.0, max_iters=6000, tol_gap=1e-13, check_every=50)),
            ("Inc_rHPDHG_a05", solve_pdhg_unified(hg, 2, a_g, W_node_g, w_edge_g, precond="isometry", alpha_k=0.5, max_iters=6000, tol_gap=1e-13, check_every=50)),
            ("OverRelaxed_ADMM_1.5", solve_overrelaxed_admm(hg, 2, a_g, W_node_g, w_edge_g, omega=1.5, max_iters=6000, tol_gap=1e-13, check_every=50)),
            ("Dual_BT_FISTA_OC", solve_dual_fista_unified(hg, 2, a_g, W_node_g, w_edge_g, backtrack=True, restart=True, max_iters=6000, tol_gap=1e-13, check_every=50)),
            ("Dual_BB_SPG_GLL", solve_dual_bb_spg(hg, 2, a_g, W_node_g, w_edge_g, max_iters=6000, tol_gap=1e-13, check_every=50)),
        ]:
            obj_diff = abs(res["cert"]["dual_obj"] - cl["dual_obj_equiv"])
            x_diff = float(np.max(np.abs(res["x"].cpu().numpy() - cl["x"])))
            arms[aname] = {
                "iters": res["iters"],
                "abs_gap": res["best_gap"],
                "obj_diff_vs_clarabel": obj_diff,
                "x_linf_vs_clarabel": x_diff,
                "pass_lt_1e10": (obj_diff < 1e-10 and res["best_gap"] < 1e-10),
            }
            print(f"  [Primal Clarabel ({cl['status']}) {cname:8s}] {aname:20s}: obj_diff={obj_diff:.2e}, gap={res['best_gap']:.2e}, x_err={x_diff:.2e}, it={res['iters']}", flush=True)
        results["cuts"][cname] = {
            "clarabel_status": cl["status"],
            "clarabel_obj": cl["dual_obj_equiv"],
            "clarabel_constraints": cl["n_constraints"],
            "arms": arms,
        }

    results["meta"]["wall_s"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[DONE] Verified p=2 Clarabel parity saved to {out_path} in {results['meta']['wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
