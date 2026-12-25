"""
Unit tests & n=60..200 exact reference verification for TropMET (AR107-06).
Runs on A100-80GB via a2r per-GPU queue launch.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, Tuple

import clarabel
import highspy
import numpy as np
import scipy.sparse as sp
import torch

from tropmet_core import (
    ProblemData,
    TropMETConfig,
    build_active_set_csr,
    certify_solution_fp64,
    edge_idx_to_pair,
    enforce_strict_fp32,
    eval_primal_obj,
    pair_to_edge_idx,
    solve_tropmet,
    triton_min_plus_separation,
    vec_to_sym_mat,
)


def make_canonical_instance(
    kind: str, n: int, seed: int = 42, device: str = "cuda"
) -> Tuple[ProblemData, Dict[str, np.ndarray]]:
    """Generate the 4 canonical reference instances (l2_dense, l2_missing70, l1_dense, cclp)."""
    rng = np.random.default_rng(seed)
    E = n * (n - 1) // 2
    iu, ju = np.triu_indices(n, k=1)

    # Underlying non-Euclidean + hub-shortcut distance structure
    pts = rng.normal(0.0, 1.0, size=(n, 8))
    # Pairwise L1 (Manhattan) + non-metric power perturbation + hub shortcuts
    D_base = np.abs(pts[:, None, :] - pts[None, :, :]).sum(axis=-1)
    D_base = D_base / max(1e-6, np.median(D_base[iu, ju]))
    d_base = D_base[iu, ju]

    if kind == "l2_dense":
        # Non-Euclidean power + noise + adversarial downward hub shortcuts
        d0 = np.clip(d_base ** 1.35 + rng.normal(0.0, 0.25, size=E), 0.05, 5.0)
        # Corrupt 5 hub edges downwards (breaks triangles across many k)
        hub_idx = rng.choice(E, size=max(3, n // 20), replace=False)
        d0[hub_idx] *= 0.05
        w = rng.uniform(0.5, 2.5, size=E)
        U = float(max(6.0, 2.0 * d0.max()))
        prob = ProblemData(
            n=n, problem_type="l2",
            d0=torch.tensor(d0, device=device, dtype=torch.float64),
            w=torch.tensor(w, device=device, dtype=torch.float64),
            U=U,
        )
        return prob, {"d0": d0, "w": w, "U": np.array([U])}

    elif kind == "l2_missing70":
        d0 = np.clip(d_base ** 1.3 + rng.normal(0.0, 0.2, size=E), 0.05, 5.0)
        hub_idx = rng.choice(E, size=max(3, n // 25), replace=False)
        d0[hub_idx] *= 0.08
        w = rng.uniform(0.5, 2.0, size=E)
        # Mask 70% entries as missing (w_e = 0)
        missing = rng.random(E) < 0.70
        w[missing] = 0.0
        d0[missing] = float(np.median(d0[~missing]))
        U = 50.0
        prob = ProblemData(
            n=n, problem_type="l2",
            d0=torch.tensor(d0, device=device, dtype=torch.float64),
            w=torch.tensor(w, device=device, dtype=torch.float64),
            U=U,
        )
        return prob, {"d0": d0, "w": w, "U": np.array([U])}

    elif kind == "l1_dense":
        d0 = np.clip(d_base ** 1.35 + rng.normal(0.0, 0.25, size=E), 0.05, 5.0)
        hub_idx = rng.choice(E, size=max(3, n // 20), replace=False)
        d0[hub_idx] *= 0.05
        w = rng.uniform(0.5, 2.5, size=E)
        U = 50.0
        prob = ProblemData(
            n=n, problem_type="l1",
            d0=torch.tensor(d0, device=device, dtype=torch.float64),
            w=torch.tensor(w, device=device, dtype=torch.float64),
            U=U,
        )
        return prob, {"d0": d0, "w": w, "U": np.array([U])}

    elif kind == "cclp":
        # Non-factorized dense signed correlation clustering matrix with clusters + noise
        n_clusters = max(4, n // 15)
        labels = rng.integers(0, n_clusters, size=n)
        same = (labels[iu] == labels[ju]).astype(np.float64)
        logits = (2.0 * same - 1.0) * rng.uniform(0.3, 1.5, size=E) + rng.normal(0.0, 0.8, size=E)
        w_pos = np.maximum(logits, 0.0)
        w_neg = np.maximum(-logits, 0.0)
        c = w_pos - w_neg
        c_const = float(w_neg.sum())
        prob = ProblemData(
            n=n, problem_type="cclp",
            c=torch.tensor(c, device=device, dtype=torch.float64),
            c_const=c_const,
            U=1.0,
        )
        return prob, {"c": c, "c_const": np.array([c_const]), "U": np.array([1.0])}

    else:
        raise ValueError(kind)


def _all_triangle_matrix_csc(n: int) -> sp.csc_matrix:
    """Build explicit 3*C(n,3) x E sparse triangle constraint matrix A_all."""
    E = n * (n - 1) // 2
    tri_a, tri_b, tri_c = [], [], []
    # Vectorized enumeration of all a < b < c
    for a in range(n - 2):
        b_vals = np.arange(a + 1, n - 1, dtype=np.int32)
        counts = (n - 1) - b_vals
        bs = np.repeat(b_vals, counts)
        # cs for each b
        cs = np.concatenate([np.arange(b + 1, n, dtype=np.int32) for b in b_vals])
        as_ = np.full_like(bs, a)
        tri_a.append(as_)
        tri_b.append(bs)
        tri_c.append(cs)
    a = np.concatenate(tri_a)
    b = np.concatenate(tri_b)
    c = np.concatenate(tri_c)
    K = a.size

    def _e(u, v):
        u64 = u.astype(np.int64)
        v64 = v.astype(np.int64)
        return ((u64 * (2 * n - u64 - 1)) // 2 + (v64 - u64 - 1)).astype(np.int32)

    eab = _e(a, b)
    eac = _e(a, c)
    ebc = _e(b, c)

    rows = np.concatenate([
        np.arange(0, K, dtype=np.int32), np.arange(0, K, dtype=np.int32), np.arange(0, K, dtype=np.int32),
        np.arange(K, 2 * K, dtype=np.int32), np.arange(K, 2 * K, dtype=np.int32), np.arange(K, 2 * K, dtype=np.int32),
        np.arange(2 * K, 3 * K, dtype=np.int32), np.arange(2 * K, 3 * K, dtype=np.int32), np.arange(2 * K, 3 * K, dtype=np.int32),
    ])
    cols = np.concatenate([
        eab, eac, ebc,
        eac, eab, ebc,
        ebc, eab, eac,
    ])
    vals = np.concatenate([
        np.ones(K), -np.ones(K), -np.ones(K),
        np.ones(K), -np.ones(K), -np.ones(K),
        np.ones(K), -np.ones(K), -np.ones(K),
    ])
    return sp.csc_matrix((vals, (rows, cols)), shape=(3 * K, E))


def _tri_matrix_from_triples(n: int, triples: np.ndarray) -> sp.csc_matrix:
    """Build m x E triangle matrix from (i, j, k) triples (d_ij - d_ik - d_kj <= 0)."""
    E = n * (n - 1) // 2
    m = triples.shape[0]
    if m == 0:
        return sp.csc_matrix((0, E))
    i = triples[:, 0].astype(np.int64)
    j = triples[:, 1].astype(np.int64)
    k = triples[:, 2].astype(np.int64)

    def _e(u, v):
        uu = np.minimum(u, v)
        vv = np.maximum(u, v)
        return ((uu * (2 * n - uu - 1)) // 2 + (vv - uu - 1)).astype(np.int32)

    e0 = _e(i, j)
    e1 = _e(i, k)
    e2 = _e(k, j)
    r = np.arange(m, dtype=np.int32)
    rows = np.concatenate([r, r, r])
    cols = np.concatenate([e0, e1, e2])
    vals = np.concatenate([np.ones(m), -np.ones(m), -np.ones(m)])
    return sp.csc_matrix((vals, (rows, cols)), shape=(m, E))


def solve_exact_reference_clarabel_l2(
    n: int, d0: np.ndarray, w: np.ndarray, U: float, explicit_all: bool = True
) -> Dict[str, float]:
    """Solve l2 Metric Nearness exactly to 1e-10 via Clarabel (explicit all-triangles or exact cutting-plane)."""
    t0 = time.perf_counter()
    E = n * (n - 1) // 2
    w2 = w * w
    P = sp.diags(w2, format="csc")
    q = -w2 * d0
    const = float(0.5 * np.sum(w2 * d0 * d0))
    I_E = sp.eye(E, format="csc")

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-10
    settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10

    if explicit_all:
        A_tri = _all_triangle_matrix_csc(n)
        A = sp.vstack([A_tri, -I_E, I_E], format="csc")
        b = np.concatenate([np.zeros(A_tri.shape[0]), np.zeros(E), np.full(E, U)])
        cones = [clarabel.NonnegativeConeT(A.shape[0])]
        solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
        sol = solver.solve()
        d_opt = np.clip(np.asarray(sol.x, dtype=np.float64), 0.0, U)
        obj = float(sol.obj_val + const)
        dt = time.perf_counter() - t0
        # Verify global feasibility via GPU FP64 Tropical GEMM
        delta, _, _ = triton_min_plus_separation(torch.tensor(d_opt, device="cuda", dtype=torch.float64), n, return_witness=False)
        return {"obj": obj, "delta_fp64": delta, "time_s": dt, "status": str(sol.status), "mode": "explicit_all", "m_rows": int(A_tri.shape[0])}

    # Exact incremental warm-started cutting-plane HiGHS active-set QP
    seen = set()
    d_cur = np.clip(d0.copy(), 0.0, U)
    rounds = 0
    total_rows = 0
    obj = 0.0
    status = ""
    inf = highspy.kHighsInf

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    h.setOptionValue("time_limit", 60.0)
    h.addCols(E, q, np.zeros(E), np.full(E, U), 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
    h.passHessian(
        E, E, highspy.HessianFormat.kTriangular,
        np.arange(E + 1, dtype=np.int32),
        np.arange(E, dtype=np.int32),
        w2.astype(np.float64),
    )

    while time.perf_counter() - t0 < 90.0:
        rounds += 1
        d_t = torch.tensor(d_cur, device="cuda", dtype=torch.float64)
        delta, viol_vec, wk = triton_min_plus_separation(d_t, n, return_witness=True)
        if delta <= 1e-9:
            break
        viol_np = viol_vec.cpu().numpy()
        wk_np = wk.cpu().numpy().astype(np.int32)
        cand = np.where(viol_np > max(1e-10, 0.15 * delta))[0]
        if cand.size > 5000:
            top = np.argpartition(viol_np[cand], -5000)[-5000:]
            cand = cand[top]
        i_t, j_t = edge_idx_to_pair(torch.tensor(cand, device="cuda", dtype=torch.int32), n)
        ii, jj, kk = i_t.cpu().numpy(), j_t.cpu().numpy(), wk_np[cand]
        new_triples = []
        for a_, b_, c_ in zip(ii, jj, kk):
            key = (int(a_), int(b_), int(c_))
            if key not in seen:
                seen.add(key)
                new_triples.append(key)
        if len(new_triples) == 0:
            break
        A_csr = _tri_matrix_from_triples(n, np.array(new_triples, dtype=np.int32)).tocsr()
        m_new = A_csr.shape[0]
        total_rows += m_new
        h.addRows(
            m_new,
            np.full(m_new, -inf),
            np.zeros(m_new),
            A_csr.nnz,
            A_csr.indptr[:-1].astype(np.int32),
            A_csr.indices.astype(np.int32),
            A_csr.data.astype(np.float64),
        )
        h.run()
        d_cur = np.clip(np.asarray(h.getSolution().col_value, dtype=np.float64), 0.0, U)
        obj = float(h.getObjectiveValue() + const)
        status = str(h.getModelStatus())
    dt = time.perf_counter() - t0
    delta_f, _, _ = triton_min_plus_separation(torch.tensor(d_cur, device="cuda", dtype=torch.float64), n, return_witness=False)
    return {"obj": obj, "delta_fp64": delta_f, "time_s": dt, "status": status, "mode": "exact_cutting_plane_highs_qp", "rounds": rounds, "m_rows": total_rows}


def solve_exact_reference_highs_lp(
    kind: str, n: int, data: Dict[str, np.ndarray], explicit_all: bool = True
) -> Dict[str, float]:
    """Solve l1 Metric Nearness or CC-LP exactly to 1e-10 via HiGHS (highspy)."""
    t0 = time.perf_counter()
    E = n * (n - 1) // 2

    def _solve_with_Atri(A_tri: sp.csc_matrix) -> Tuple[np.ndarray, float, str]:
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("primal_feasibility_tolerance", 1e-9)
        h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        inf = highspy.kHighsInf
        m_tri = A_tri.shape[0]
        A_csr = A_tri.tocsr()

        if kind == "cclp":
            c = data["c"]
            c_const = float(data["c_const"][0])
            h.addCols(E, c, np.zeros(E), np.ones(E), 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
            if m_tri > 0:
                h.addRows(
                    m_tri,
                    np.full(m_tri, -inf),
                    np.zeros(m_tri),
                    A_csr.nnz,
                    A_csr.indptr[:-1].astype(np.int32),
                    A_csr.indices.astype(np.int32),
                    A_csr.data.astype(np.float64),
                )
            h.run()
            sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
            obj = float(h.getObjectiveValue() + c_const)
            return sol, obj, str(h.getModelStatus())

        else:  # l1: vars [d (E), t (E)], min sum w_e t_e s.t. d - t <= d0, -d - t <= -d0, A_tri d <= 0
            d0 = data["d0"]
            w = data["w"]
            U = float(data["U"][0])
            costs = np.concatenate([np.zeros(E), w])
            lb = np.zeros(2 * E)
            ub = np.concatenate([np.full(E, U), np.full(E, U)])
            h.addCols(2 * E, costs, lb, ub, 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))

            # Build all rows: [d - t <= d0; -d - t <= -d0; A_tri d <= 0]
            e_idx = np.arange(E, dtype=np.int32)
            A_pos = sp.csr_matrix((np.concatenate([np.ones(E), -np.ones(E)]), (np.concatenate([e_idx, e_idx]), np.concatenate([e_idx, E + e_idx]))), shape=(E, 2 * E))
            A_neg = sp.csr_matrix((np.concatenate([-np.ones(E), -np.ones(E)]), (np.concatenate([e_idx, e_idx]), np.concatenate([e_idx, E + e_idx]))), shape=(E, 2 * E))
            A_tri_pad = sp.csr_matrix((A_csr.data, A_csr.indices, A_csr.indptr), shape=(m_tri, 2 * E))
            A_all_rows = sp.vstack([A_pos, A_neg, A_tri_pad], format="csr")
            ru = np.concatenate([d0, -d0, np.zeros(m_tri)])
            rl = np.full(ru.size, -inf)
            h.addRows(
                A_all_rows.shape[0],
                rl,
                ru,
                A_all_rows.nnz,
                A_all_rows.indptr[:-1].astype(np.int32),
                A_all_rows.indices.astype(np.int32),
                A_all_rows.data.astype(np.float64),
            )
            h.run()
            sol_all = np.asarray(h.getSolution().col_value, dtype=np.float64)
            return sol_all[:E], float(h.getObjectiveValue()), str(h.getModelStatus())

    if explicit_all:
        A_tri = _all_triangle_matrix_csc(n)
        d_opt, obj, status = _solve_with_Atri(A_tri)
        dt = time.perf_counter() - t0
        delta, _, _ = triton_min_plus_separation(torch.tensor(d_opt, device="cuda", dtype=torch.float64), n, return_witness=False)
        return {"obj": obj, "delta_fp64": delta, "time_s": dt, "status": status, "mode": "explicit_all", "m_rows": int(A_tri.shape[0])}

    # Exact incremental warm-started cutting-plane HiGHS LP
    seen = set()
    if kind == "cclp":
        d_cur = (data["c"] < 0).astype(np.float64)
    else:
        d_cur = data["d0"].copy()
    rounds = 0
    total_rows = 0
    obj = 0.0
    status = ""
    inf = highspy.kHighsInf

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    h.setOptionValue("time_limit", 60.0)
    if kind == "cclp":
        c = data["c"]
        c_const = float(data["c_const"][0])
        h.addCols(E, c, np.zeros(E), np.ones(E), 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
    else:
        d0 = data["d0"]
        w = data["w"]
        U = float(data["U"][0])
        costs = np.concatenate([np.zeros(E), w])
        h.addCols(2 * E, costs, np.zeros(2 * E), np.full(2 * E, U), 0, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
        e_idx = np.arange(E, dtype=np.int32)
        A_pos = sp.csr_matrix((np.concatenate([np.ones(E), -np.ones(E)]), (np.concatenate([e_idx, e_idx]), np.concatenate([e_idx, E + e_idx]))), shape=(E, 2 * E))
        A_neg = sp.csr_matrix((np.concatenate([-np.ones(E), -np.ones(E)]), (np.concatenate([e_idx, e_idx]), np.concatenate([e_idx, E + e_idx]))), shape=(E, 2 * E))
        A_base = sp.vstack([A_pos, A_neg], format="csr")
        ru = np.concatenate([d0, -d0])
        h.addRows(A_base.shape[0], np.full(ru.size, -inf), ru, A_base.nnz, A_base.indptr[:-1].astype(np.int32), A_base.indices.astype(np.int32), A_base.data.astype(np.float64))

    while time.perf_counter() - t0 < 90.0:
        rounds += 1
        delta, viol_vec, wk = triton_min_plus_separation(torch.tensor(d_cur, device="cuda", dtype=torch.float64), n, return_witness=True)
        if delta <= 1e-9:
            break
        viol_np = viol_vec.cpu().numpy()
        wk_np = wk.cpu().numpy().astype(np.int32)
        cand = np.where(viol_np > max(1e-10, 0.15 * delta))[0]
        if cand.size > 5000:
            top = np.argpartition(viol_np[cand], -5000)[-5000:]
            cand = cand[top]
        i_t, j_t = edge_idx_to_pair(torch.tensor(cand, device="cuda", dtype=torch.int32), n)
        ii, jj, kk = i_t.cpu().numpy(), j_t.cpu().numpy(), wk_np[cand]
        new_triples = []
        for a_, b_, c_ in zip(ii, jj, kk):
            key = (int(a_), int(b_), int(c_))
            if key not in seen:
                seen.add(key)
                new_triples.append(key)
        if len(new_triples) == 0:
            break
        A_csr = _tri_matrix_from_triples(n, np.array(new_triples, dtype=np.int32)).tocsr()
        m_new = A_csr.shape[0]
        total_rows += m_new
        h.addRows(m_new, np.full(m_new, -inf), np.zeros(m_new), A_csr.nnz, A_csr.indptr[:-1].astype(np.int32), A_csr.indices.astype(np.int32), A_csr.data.astype(np.float64))
        h.run()
        sol = np.asarray(h.getSolution().col_value, dtype=np.float64)
        if kind == "cclp":
            d_cur = sol
            obj = float(h.getObjectiveValue() + c_const)
        else:
            d_cur = sol[:E]
            obj = float(h.getObjectiveValue())
        status = str(h.getModelStatus())
    dt = time.perf_counter() - t0
    delta_f, _, _ = triton_min_plus_separation(torch.tensor(d_cur, device="cuda", dtype=torch.float64), n, return_witness=False)
    return {"obj": obj, "delta_fp64": delta_f, "time_s": dt, "status": status, "mode": "exact_cutting_plane_highs_lp", "rounds": rounds, "m_rows": total_rows}


def test_triton_kernel_accuracy() -> Dict[str, object]:
    """Test Triton Min-Plus Tropical GEMM exactness vs brute-force PyTorch + CSR SpMV exactness."""
    print("=== 1. Triton Min-Plus Tropical GEMM & CSR Unit Tests ===")
    results = {}
    for n in [64, 197]:
        torch.manual_seed(123 + n)
        E = n * (n - 1) // 2
        d64 = torch.rand(E, device="cuda", dtype=torch.float64) * 3.0 + 0.01
        d32 = d64.to(torch.float32)

        # Brute-force reference in FP64
        D64 = vec_to_sym_mat(d64, n, diag_val=1e300)
        M64 = (D64[:, None, :] + D64[None, :, :]).permute(0, 2, 1)  # Wait: D[i, k] + D[k, j]
        # Exact: min_k (D[i, k] + D[k, j])
        M64 = torch.amin(D64[:, :, None] + D64[None, :, :], dim=1)
        iu, ju = torch.triu_indices(n, n, offset=1, device="cuda")
        viol_ref = D64[iu, ju] - M64[iu, ju]
        max_viol_ref = float(torch.clamp(viol_ref, min=0.0).max().item())

        # Triton FP64
        mv64, v64, wk64 = triton_min_plus_separation(d64, n, return_witness=True)
        err_v64 = float((v64 - viol_ref).abs().max().item())
        # Verify witnesses match exact min
        k_idx = wk64.to(torch.int64)
        w_sum = D64[iu, k_idx] + D64[k_idx, ju]
        err_w64 = float((w_sum - M64[iu, ju]).abs().max().item())
        assert (k_idx != iu).all() and (k_idx != ju).all(), "Witness k must != i, j!"

        # Triton FP32
        mv32, v32, wk32 = triton_min_plus_separation(d32, n, return_witness=True)
        err_v32 = float((v32.to(torch.float64) - viol_ref).abs().max().item())

        # Cert-only mode (return_witness=False)
        mv64_cert, _, _ = triton_min_plus_separation(d64, n, return_witness=False)
        err_cert = abs(mv64_cert - max_viol_ref)

        print(f"  n={n:3d}: max_viol_ref={max_viol_ref:.6e} err_v64={err_v64:.2e} err_w64={err_w64:.2e} err_v32={err_v32:.2e} err_cert={err_cert:.2e}")
        assert err_v64 < 1e-13 and err_w64 < 1e-13 and err_cert < 1e-13 and err_v32 < 2e-6
        results[f"n{n}"] = {
            "max_viol_ref": max_viol_ref,
            "err_v64": err_v64,
            "err_w64": err_w64,
            "err_v32": err_v32,
            "err_cert": err_cert,
        }

    # Test hub-aware two-tier CSR SpMV vs dense reference (with hub deg = 500)
    n_h = 600
    tri_i = torch.zeros(500, device="cuda", dtype=torch.int16)
    tri_j = torch.ones(500, device="cuda", dtype=torch.int16)
    tri_k = torch.arange(2, 502, device="cuda", dtype=torch.int32).to(torch.int16)
    # Add 500 random normal triangles
    torch.manual_seed(99)
    ri = torch.randint(0, n_h - 2, (500,), device="cuda")
    rj = ri + 1 + torch.randint(0, 10, (500,), device="cuda")
    rj = torch.clamp(rj, max=n_h - 1)
    rk = (rj + 1) % n_h
    valid = (ri < rj) & (rk != ri) & (rk != rj)
    ti = torch.cat([tri_i, ri[valid].to(torch.int16)])
    tj = torch.cat([tri_j, rj[valid].to(torch.int16)])
    tk = torch.cat([tri_k, rk[valid].to(torch.int16)])

    act = build_active_set_csr(ti, tj, tk, n_h, hub_thresh=64)
    assert act.hub_edges.numel() >= 1 and act.max_deg >= 500
    lam = torch.randn(act.m, device="cuda", dtype=torch.float64)
    out_csr1 = act.apply_AT(lam, use_atomic=False)
    out_csr2 = act.apply_AT(lam, use_atomic=False)
    # Reference scatter_add in FP64
    ref = torch.zeros(act.E, device="cuda", dtype=torch.float64)
    ref.index_add_(0, act.e0.to(torch.int64), lam)
    ref.index_add_(0, act.e1.to(torch.int64), -lam)
    ref.index_add_(0, act.e2.to(torch.int64), -lam)
    csr_err = float((out_csr1 - ref).abs().max().item())
    bitwise_det = bool(torch.equal(out_csr1, out_csr2))
    print(f"  Hub-CSR test (d_max={act.max_deg}, n_hub={act.hub_edges.numel()}): err={csr_err:.2e} bitwise_det={bitwise_det}")
    assert csr_err < 1e-12 and bitwise_det
    results["hub_csr"] = {"max_deg": act.max_deg, "err_fp64": csr_err, "bitwise_deterministic": bitwise_det}
    return results


def bench_triton_scaling() -> Dict[str, object]:
    """Benchmark Triton symmetric Min-Plus GEMM latency & VRAM at n=2048, 4096, 8192, 16384."""
    print("=== 2. Triton Symmetric Min-Plus Tropical GEMM Scaling Benchmark ===")
    out = {}
    for n in [2048, 4096, 8192, 16384]:
        E = n * (n - 1) // 2
        d32 = torch.rand(E, device="cuda", dtype=torch.float32)
        D_buf = torch.empty((n, n), device="cuda", dtype=torch.float32)
        v_buf = torch.empty((E,), device="cuda", dtype=torch.float32)
        k_buf = torch.empty((E,), device="cuda", dtype=torch.int16)

        # Warmup
        triton_min_plus_separation(d32, n, return_witness=True, D_buf=D_buf, viol_buf=v_buf, witness_buf=k_buf)
        torch.cuda.synchronize()

        times_w = []
        n_rep = 5 if n <= 8192 else 3
        for _ in range(n_rep):
            t0 = time.perf_counter()
            triton_min_plus_separation(d32, n, return_witness=True, D_buf=D_buf, viol_buf=v_buf, witness_buf=k_buf)
            torch.cuda.synchronize()
            times_w.append((time.perf_counter() - t0) * 1000.0)

        times_c = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            triton_min_plus_separation(d32, n, return_witness=False, D_buf=D_buf)
            torch.cuda.synchronize()
            times_c.append((time.perf_counter() - t0) * 1000.0)

        med_w = float(np.median(times_w))
        med_c = float(np.median(times_c))
        # Effective T-trop-ops/s: 0.5 * n^3 * 2 (add + min) = n^3 ops; / (ms * 1e9) = T ops/s
        tops = (n ** 3) / (med_w * 1e9)
        del d32, D_buf, v_buf, k_buf
        torch.cuda.empty_cache()

        # Also benchmark FP64 cert-only
        d64 = torch.rand(E, device="cuda", dtype=torch.float64)
        D64_buf = torch.empty((n, n), device="cuda", dtype=torch.float64)
        triton_min_plus_separation(d64, n, return_witness=False, D_buf=D64_buf)
        torch.cuda.synchronize()
        times_64 = []
        for _ in range(3 if n <= 8192 else 2):
            t0 = time.perf_counter()
            triton_min_plus_separation(d64, n, return_witness=False, D_buf=D64_buf)
            torch.cuda.synchronize()
            times_64.append((time.perf_counter() - t0) * 1000.0)
        med_64 = float(np.median(times_64))
        del d64, D64_buf
        torch.cuda.empty_cache()

        print(f"  n={n:5d} (3*C(n,3)={n*(n-1)*(n-2)//2:.2e}): fp32_witness={med_w:7.2f} ms ({tops:.2f} T-trop-ops/s) | fp32_cert={med_c:7.2f} ms | fp64_cert={med_64:7.2f} ms")
        out[str(n)] = {
            "fp32_witness_ms": med_w,
            "fp32_cert_ms": med_c,
            "fp64_cert_ms": med_64,
            "effective_tops": tops,
        }
    return out


def verify_4_of_4_exact_references(n_explicit: int = 60, n_exact: int = 200) -> Dict[str, object]:
    """Verify < 1e-6 objective & gap agreement vs Clarabel / HiGHS across 4/4 canonical instances."""
    print(f"=== 3. Exact 4/4 Reference Verification (explicit n={n_explicit}, cutting-plane exact n={n_exact}) ===")
    results = {}

    suites = [("explicit_n" + str(n_explicit), n_explicit, True)]
    if n_exact > 0:
        suites.append(("exact_n" + str(n_exact), n_exact, False))
    for label, n_cur, use_explicit in suites:
        print(f"--- Suite {label} (n={n_cur}, E={n_cur*(n_cur-1)//2}, 3*C(n,3)={n_cur*(n_cur-1)*(n_cur-2)//2}) ---")
        suite_res = {}
        for kind in ["l2_dense", "l2_missing70", "l1_dense", "cclp"]:
            prob, data = make_canonical_instance(kind, n_cur, seed=42)
            # Reference solver
            if kind in ("l2_dense", "l2_missing70"):
                ref = solve_exact_reference_clarabel_l2(n_cur, data["d0"], data["w"], float(data["U"][0]), explicit_all=use_explicit)
            else:
                ref = solve_exact_reference_highs_lp(kind, n_cur, data, explicit_all=use_explicit)

            # TropMET solver (strict tol 1e-7 to test <1e-6 exact agreement!)
            cfg = TropMETConfig(
                tol_gap=5e-7,
                tol_feas=5e-8,
                max_outer_rounds=30,
                inner_iters_base=400,
                inner_iters_max=1600,
                max_time_s=60.0,
                fp64_polish=True,
                fp64_polish_rounds=40,
                fp64_polish_inner=2000,
                verbose=False,
            )
            res = solve_tropmet(prob, cfg)
            cert = res["cert"]
            ref_obj = ref["obj"]
            rel_obj_diff = abs(cert["primal_lifted"] - ref_obj) / max(1.0, abs(ref_obj))
            dual_valid = cert["dual_lb"] <= ref_obj + 1e-8 * max(1.0, abs(ref_obj))
            passed = (rel_obj_diff < 1e-6) and (cert["rel_gap"] < 1e-6) and (cert["delta_lifted_fp64"] <= 1e-12) and dual_valid
            print(
                f"  {kind:12s} | ref={ref_obj:12.6f} ({ref['time_s']:.2f}s) | "
                f"trop_p={cert['primal_lifted']:12.6f} trop_g={cert['dual_lb']:12.6f} "
                f"rel_diff={rel_obj_diff:.2e} gap={cert['rel_gap']:.2e} "
                f"d_raw={cert['delta_raw_fp64']:.2e} d_lift={cert['delta_lifted_fp64']:.2e} "
                f"t={res['wall_time_s']:.2f}s |A|/E={res['peak_active_ratio']:.2f} PASS={passed}"
            )
            suite_res[kind] = {
                "ref": ref,
                "tropmet": {
                    "wall_time_s": res["wall_time_s"],
                    "outer_rounds": res["outer_rounds"],
                    "total_inner_iters": res["total_inner_iters"],
                    "peak_active_ratio": res["peak_active_ratio"],
                    "peak_max_deg": res["peak_max_deg"],
                    "cert": cert,
                },
                "rel_obj_diff": rel_obj_diff,
                "dual_valid": dual_valid,
                "passed_1e6": passed,
            }
        results[label] = suite_res
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_explicit", type=int, default=60)
    parser.add_argument("--n_exact", type=int, default=200)
    parser.add_argument("--out", type=str, default="/home/ma-user/qll/ar-exp/AR107-06/results/unit_verify.json")
    args = parser.parse_args()

    enforce_strict_fp32()
    print(f"Device: {torch.cuda.get_device_name(0)}, torch={torch.__version__}, allow_tf32={torch.backends.cuda.matmul.allow_tf32}")

    out = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "kernel_unit_tests": test_triton_kernel_accuracy(),
        "triton_scaling": bench_triton_scaling(),
        "reference_4of4": verify_4_of_4_exact_references(args.n_explicit, args.n_exact),
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved unit verification report to {args.out}")


if __name__ == "__main__":
    main()
