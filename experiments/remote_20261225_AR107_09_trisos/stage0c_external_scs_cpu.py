"""Standalone CPU-only Real Third-Party External Solver Benchmark (SCS 3.4.0 C/BLAS Direct,
zero CVXPY overhead, CUDA_VISIBLE_DEVICES="") on Full-n-Dim Fam1 MultiSpike (n = 15, 20, 30, 40, 60).
Runs completely on CPU without touching any GPU; outputs results/stage0c_external_scs_cpu.json.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scs

OUT_DIR = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "stage0c_external_scs_cpu.json"


def build_hom_tables_np(n: int):
    pairs_i, pairs_j, counts = [], [], []
    for i in range(n):
        for j in range(i, n):
            pairs_i.append(i); pairs_j.append(j)
            L = n - j
            counts.append((L * (L + 1)) // 2)
    N = len(pairs_i)
    pair_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(counts, out=pair_off[1:])
    m = int(pair_off[-1])
    pi = np.array(pairs_i, dtype=np.int32)
    pj = np.array(pairs_j, dtype=np.int32)
    c_pair = np.where(pi != pj, math.sqrt(2.0), 1.0)
    return N, m, pi, pj, pair_off, c_pair


def build_scs_fam1_multispike(n: int, seed: int = 101):
    """Build exact standard-form SCS 3.4.0 SDP (zero CVXPY overhead!) for full-n-dim
    Fam1 MultiSpike (4 spikes + 0.9 normalized dense Gaussian 4-tensor noise on S^{n-1}).
    """
    t0 = time.perf_counter()
    N, m, pi, pj, pair_off, c_pair = build_hom_tables_np(n)
    s_dim = (N * (N + 1)) // 2

    # Vectorized lower-triangular (r >= c) column-major SCS svec mapping
    cols_tri = np.repeat(np.arange(N, dtype=np.int32), np.arange(N, 0, -1))
    rows_tri = np.concatenate([np.arange(c, N, dtype=np.int32) for c in range(N)])
    quad = np.stack([pi[rows_tri], pj[rows_tri], pi[cols_tri], pj[cols_tri]], axis=1)
    quad.sort(axis=1)
    q0, q1, q2, q3 = quad[:, 0].astype(np.int64), quad[:, 1].astype(np.int64), quad[:, 2].astype(np.int64), quad[:, 3].astype(np.int64)
    p_idx = (q0 * (2 * n - q0 + 1)) // 2 + (q1 - q0)
    L = n - q1
    da = q2 - q1
    m_idx = pair_off[p_idx] + (da * (2 * L - da + 1)) // 2 + (q3 - q2)

    scale = np.where(rows_tri == cols_tri, 1.0, math.sqrt(2.0))
    c_rc = c_pair[rows_tri] * c_pair[cols_tri]
    mult_full = np.where(rows_tri == cols_tri, 1.0, 2.0)

    # Compute exact diagonal W = M* M via bincount
    w = np.bincount(m_idx, weights=(c_rc * c_rc * mult_full), minlength=m)

    # Build Fam1 multi_spike polynomial p in R^m
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((4, n))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    weights = [1.2, 1.0, -0.9, 0.8]
    p = np.zeros(m, dtype=np.float64)
    for k_i in range(4):
        vk = V[k_i]
        vv = vk[pi] * vk[pj] * c_pair  # [N]
        dots = vv[rows_tri] * vv[cols_tri] * c_rc * mult_full
        p -= weights[k_i] * np.bincount(m_idx, weights=dots, minlength=m)
    # Dense Gaussian noise normalized by matrix unfolding spectral norm (exact symmetric matrix)
    g = np.sqrt(w) * rng.standard_normal(m)
    # Estimate ||Mat(W^-1 g)||_op via 20 power iterations on sparse-like dense matvec (fast for n<=60)
    z_g = g / w
    G_mat = np.zeros((N, N), dtype=np.float64)
    G_mat[rows_tri, cols_tri] = z_g[m_idx] * c_rc
    G_mat[cols_tri, rows_tri] = G_mat[rows_tri, cols_tri]
    u_vec = rng.standard_normal(N); u_vec /= np.linalg.norm(u_vec)
    for _ in range(25):
        u_vec = G_mat @ u_vec
        g_spec = float(np.linalg.norm(u_vec))
        u_vec /= max(1e-12, g_spec)
    p -= (0.9 / max(1e-6, g_spec)) * g
    del G_mat

    # d_gamma sparse indices: ||x||^4 = sum_i x_i^4 + 2 sum_{i<j} x_i^2 x_j^2
    dg_idx, dg_val = [], []
    for i in range(n):
        pi_ii = (i * (2 * n - i + 1)) // 2
        dg_idx.append(int(pair_off[pi_ii]))
        dg_val.append(1.0)
        for j in range(i + 1, n):
            L_i = n - i
            a_j = j - i
            idx_iijj = int(pair_off[pi_ii]) + (a_j * (2 * L_i - a_j + 1)) // 2
            dg_idx.append(idx_iijj)
            dg_val.append(2.0)

    vals_psd = -(c_rc * scale)
    row_psd = np.arange(1, 1 + s_dim, dtype=np.int64)
    all_rows = np.concatenate([np.zeros(len(dg_idx), dtype=np.int64), row_psd])
    all_cols = np.concatenate([np.array(dg_idx, dtype=np.int64), m_idx])
    all_vals = np.concatenate([np.array(dg_val, dtype=np.float64), vals_psd])

    A_csc = sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(1 + s_dim, m))
    b = np.zeros(1 + s_dim, dtype=np.float64)
    b[0] = 1.0
    cones = {"z": 1, "s": [N]}
    build_s = float(time.perf_counter() - t0)
    return N, m, {"A": A_csc, "b": b, "c": p}, cones, build_s


def main():
    t_all = time.perf_counter()
    results = {
        "meta": {
            "solver": f"SCS {scs.__version__} (CPU C/BLAS Direct API, zero CVXPY overhead)",
            "linear_solver": "CPU_INDIRECT",
            "seed": 101,
            "script": "stage0c_external_scs_cpu.py",
        },
        "scs_direct_by_n": {},
    }
    print(f"=== Real Third-Party External Solver: SCS {scs.__version__} CPU_INDIRECT (n=15..60) ===", flush=True)
    for n in [15, 20, 30, 40, 60]:
        N, m, data, cones, build_s = build_scs_fam1_multispike(n, seed=101)
        t_s = time.perf_counter()
        sol = scs.solve(
            data, cones,
            eps_abs=1e-5, eps_rel=1e-5,
            max_iters=3000,
            time_limit_secs=90.0,
            linear_solver=scs.LinearSolver.CPU_INDIRECT,
            verbose=False,
        )
        solve_s = float(time.perf_counter() - t_s)
        info = sol["info"]
        rec = {
            "n": n, "N": N, "m": m,
            "build_s": build_s,
            "solve_s": solve_s,
            "total_s": build_s + solve_s,
            "status": str(info.get("status", "")),
            "pobj": float(info.get("pobj", float("nan"))),
            "dobj": float(info.get("dobj", float("nan"))),
            "res_pri": float(info.get("res_pri", float("nan"))),
            "res_dual": float(info.get("res_dual", float("nan"))),
            "gap": float(info.get("gap", float("nan"))),
            "iters": int(info.get("iter", -1)),
        }
        results["scs_direct_by_n"][f"n={n}"] = rec
        print(
            f"  [SCS {scs.__version__} n={n:2d} N={N:4d} m={m:6d}] build={build_s:5.2f}s solve={solve_s:6.2f}s "
            f"status={rec['status']} pobj={rec['pobj']:+.6f} it={rec['iters']} res_p={rec['res_pri']:.2e}",
            flush=True,
        )
        with open(OUT_PATH, "w") as f:
            json.dump(results, f, indent=2)
    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_all)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_PATH} in {results['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
