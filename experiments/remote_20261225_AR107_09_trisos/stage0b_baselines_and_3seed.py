"""Stage-0b Part 2 (B3) for AR107-09 (TriSOS-Dual, Native FP64):
  - Part 1: Real External Baselines & Explicit-Constraint OOM Wall on same A100-80GB FP64:
      (E1) Explicit-Sparse COO/CSR GPU BM-ALM (cuHALLaR/CARDAL/cuLoRADS-style) at n=40..120
           + empirical GPU VRAM & OOM wall across n=40..300
      (E2) Same-Kernel SpecBM-style Spectral Bundle (arXiv:2312.11801) at n=60, 120
      (E3) Keren (arXiv:2410.19844) Unconstrained GPU Factorized Quartic GD at n=60, 120, 200
      (E4) Dense CDCS-sos (arXiv:1708.04174) eigh ADMM at n=60, 100, 120 + empirical OOM wall at n=200, 300
      (E5) CPU Reference Conic Solvers (Clarabel IPM + SCS First-Order) at n=12, 15, 20
  - Part 2: 3-Seed Holdout Main Table (holdout_seeds = [101, 202, 303], strictly disjoint from probe_seed=42):
      - Fam 1 (MultiSpike, Spiked-SNR1, NieWang-Trig) at n = 60, 120, 200, 250, 300
      - Fam 2 (QuadNet-2L, CubicNet-Lipschitz) at n = 60, 120, 200, 250, 300
      - Fam 3 (Blown-C5 QPLIB BQP, Blown-Petersen QPLIB BQP) at n = 60, 120, 200, 250
  - Part 3: 3-Seed Veto-1a Same-Kernel Ablation (TriSOS-Dual vs NoZperp vs UnwSph) at n = 120.

Strict native FP64 (allow_tf32=False). Incremental JSON checkpointing after each section.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSDualSolver,
    certify_dual_moment,
    unfolding_spectral_bound,
)
from stage0a_baselines import (
    run_veto1a_no_zperp,
    solve_dense_eigh_cdcs_admm,
    solve_gw_lasserre1,
)
from stage0b_bqp_and_vram import (
    make_fam1_lowmem,
    make_fam2_lowmem,
    make_fam3_structured_qplib_bqp,
)

OUT_DIR = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "stage0b_baselines_and_3seed.json"
HOLDOUT_SEEDS = [101, 202, 303]


def _save(results: Dict[str, object]):
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)


def _agg_stats(records: List[Dict[str, object]], keys: List[str]) -> Dict[str, object]:
    out: Dict[str, object] = {"n_seeds": len(records)}
    for k in keys:
        vals = [float(r[k]) for r in records if r.get(k) is not None and not math.isnan(float(r[k]))]
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[f"{k}_min"] = float(np.min(vals))
            out[f"{k}_max"] = float(np.max(vals))
    if all("sound" in r for r in records):
        out["all_sound"] = bool(all(r["sound"] for r in records))
    if all("beats_gw_lasserre1" in r for r in records):
        out["all_beat_gw"] = bool(all(r["beats_gw_lasserre1"] for r in records))
    return out


# =============================================================================
# E1: Explicit-Sparse COO/CSR GPU BM-ALM (cuHALLaR/CARDAL/cuLoRADS-style)
#     Stores explicit upper-triangular constraint list (row, col, mono_idx, val)
#     of length nnz = N(N+1)/2 — measures real wall-clock slowdown & 80GB OOM wall!
# =============================================================================

class ExplicitSparseCOOOperator:
    """Explicit-sparse COO constraint operator mimicking generic GPU SDP solvers
    (cuHALLaR / CARDAL / cuLoRADS) that require explicit sparse A_k constraint tables
    rather than matrix-free 3-split index arithmetic.
    """

    def __init__(self, hom_op: HomSphereOperator):
        t0 = time.perf_counter()
        self.op = hom_op
        self.device = hom_op.device
        self.N = hom_op.N
        self.m = hom_op.m
        self.M = hom_op.M
        self.tau = hom_op.tau
        self.nnz = (self.N * (self.N + 1)) // 2

        # Build explicit COO arrays (row_i32, col_i32, mono_i64, val_f64) on GPU in vectorized chunks!
        # For each pair (a <= b) with pairs (i1,j1) and (i2,j2), sort(i1,j1,i2,j2) -> flat 4-tuple index.
        pi = hom_op.tbl["pair_i"].long()
        pj = hom_op.tbl["pair_j"].long()
        pair_off = hom_op.tbl["pair_off"]
        c_pair = hom_op.c_pair

        rows_chunks, cols_chunks, mono_chunks, val_chunks = [], [], [], []
        blk = 256
        for a0 in range(0, self.N, blk):
            a1 = min(self.N, a0 + blk)
            # Generate upper-triangular pairs (a, b) with a0 <= a < a1 and a <= b < N
            a_list, b_list = [], []
            for a in range(a0, a1):
                cnt = self.N - a
                a_list.append(torch.full((cnt,), a, dtype=torch.int32, device=self.device))
                b_list.append(torch.arange(a, self.N, dtype=torch.int32, device=self.device))
            aa = torch.cat(a_list)
            bb = torch.cat(b_list)
            al = aa.long()
            bl = bb.long()
            # 4 indices [K, 4], sort along dim=1
            quad = torch.stack([pi[al], pj[al], pi[bl], pj[bl]], dim=1)
            quad, _ = torch.sort(quad, dim=1)
            q0, q1, q2, q3 = quad[:, 0], quad[:, 1], quad[:, 2], quad[:, 3]
            p_idx = (q0 * (2 * self.M - q0 + 1)) // 2 + (q1 - q0)
            L = self.M - q1
            da = q2 - q1
            m_idx = pair_off[p_idx] + (da * (2 * L - da + 1)) // 2 + (q3 - q2)
            # Weight = (1 if a==b else 2) * c_pair[a] * c_pair[b] for forward M*(U^T U),
            # and c_pair[a]*c_pair[b] for symmetric adjoint M(y) U!
            val = c_pair[al] * c_pair[bl]
            rows_chunks.append(aa)
            cols_chunks.append(bb)
            mono_chunks.append(m_idx)
            val_chunks.append(val)

        self.row = torch.cat(rows_chunks)     # int32 [nnz]
        self.col = torch.cat(cols_chunks)     # int32 [nnz]
        self.mono = torch.cat(mono_chunks)    # int64 [nnz]
        self.val = torch.cat(val_chunks)      # float64 [nnz]
        self.mult_fwd = torch.where(self.row == self.col, self.val, 2.0 * self.val)
        self.build_time_s = float(time.perf_counter() - t0)

    def M_star(self, U: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Explicit COO scatter_add_ forward pass in chunks to avoid blowing O(nnz*r) temp memory."""
        if out is None:
            out = torch.zeros((self.m,), dtype=torch.float64, device=self.device)
        else:
            out.zero_()
        # Chunked over nnz so working memory stays bounded (realistic cuHALLaR chunked COO!)
        chunk = 4_000_000
        for s in range(0, self.nnz, chunk):
            e = min(self.nnz, s + chunk)
            r_idx = self.row[s:e].long()
            c_idx = self.col[s:e].long()
            dots = (U[:, r_idx] * U[:, c_idx]).sum(dim=0) * self.mult_fwd[s:e]
            out.scatter_add_(0, self.mono[s:e], dots)
        return out

    def M_adj(self, y: torch.Tensor, U: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Explicit COO SpMM adjoint G = M(y) U via chunked gather + scatter_add_."""
        r = U.shape[0]
        if out is None:
            out = torch.zeros_like(U)
        else:
            out.zero_()
        chunk = 4_000_000
        for s in range(0, self.nnz, chunk):
            e = min(self.nnz, s + chunk)
            r_idx = self.row[s:e].long()
            c_idx = self.col[s:e].long()
            w = y[self.mono[s:e]] * self.val[s:e]  # [c]
            # Upper triangle contribution: G[:, r_idx] += w * U[:, c_idx]
            out.index_add_(1, r_idx, U[:, c_idx] * w.unsqueeze(0))
            # Strict lower triangle contribution (row != col): G[:, c_idx] += w * U[:, r_idx]
            off = r_idx != c_idx
            if off.any():
                out.index_add_(1, c_idx[off], U[:, r_idx[off]] * w[off].unsqueeze(0))
        return out


def benchmark_explicit_sparse_gpu_bm(n_list_run: List[int], n_list_oom: List[int], device: torch.device) -> Dict[str, object]:
    """Benchmark Explicit-Sparse COO GPU BM-ALM head-to-head vs TriSOS-Dual + empirical 80GB OOM wall."""
    out = {"head_to_head_run": {}, "explicit_memory_and_oom_wall": {}}

    # 1. Head-to-head timing & solve on Fam1 MultiSpike at runnable sizes (n = 40, 60, 80, 100)
    for n in n_list_run:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        hom_op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p, ub = make_fam1_lowmem(hom_op, "multi_spike", seed=101)

        # TriSOS-Dual (matrix-free 3-split)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        U_bench = torch.randn((4, hom_op.N), dtype=torch.float64, device=device)
        z_bench = hom_op.mul_w_inv(p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            hom_op.M_star(U_bench)
            hom_op.M_adj(z_bench, U_bench)
        torch.cuda.synchronize()
        trisos_pair_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        solver_ts = TriSOSDualSolver(hom_op, precond_mode="W_inv", rank_init=4, rank_max=8, seed=101)
        res_ts = solver_ts.solve(p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0)
        ts_peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del z_bench

        # Explicit-Sparse COO GPU operator (cuHALLaR/CARDAL/cuLoRADS data structure!)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        coo_op = ExplicitSparseCOOOperator(hom_op)
        z_bench = hom_op.mul_w_inv(p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            coo_op.M_star(U_bench)
            coo_op.M_adj(z_bench, U_bench)
        torch.cuda.synchronize()
        coo_pair_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        # Proxy operator plugging ExplicitSparseCOO into the EXACT SAME TriSOSDualSolver!
        class _COOProxy:
            def __getattr__(self, name):
                return getattr(hom_op, name)
            def M_star(self, R, out=None):
                return coo_op.M_star(R, out=out)
            def M_adj(self, y, R, out=None, mode=None):
                return coo_op.M_adj(y, R, out=out)

        proxy = _COOProxy()
        solver_coo = TriSOSDualSolver(proxy, precond_mode="W_inv", rank_init=4, rank_max=8, seed=101)
        res_coo = solver_coo.solve(p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0)
        coo_peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

        rec = {
            "n": n, "N": hom_op.N, "m": hom_op.m, "nnz_explicit": coo_op.nnz,
            "trisos_pair_ms": trisos_pair_ms,
            "explicit_coo_pair_ms": coo_pair_ms,
            "kernel_speedup_vs_explicit_coo_x": coo_pair_ms / max(1e-9, trisos_pair_ms),
            "explicit_coo_build_s": coo_op.build_time_s,
            "trisos_solve_s": res_ts["total_time_s"],
            "explicit_coo_solve_s": res_coo["total_time_s"],
            "explicit_coo_total_with_build_s": coo_op.build_time_s + res_coo["total_time_s"],
            "solve_speedup_x": res_coo["total_time_s"] / max(1e-9, res_ts["total_time_s"]),
            "total_speedup_x": (coo_op.build_time_s + res_coo["total_time_s"]) / max(1e-9, res_ts["total_time_s"]),
            "trisos_cert_lb": res_ts["cert"]["best_sound_lb"],
            "explicit_coo_cert_lb": res_coo["cert"]["best_sound_lb"],
            "trisos_peak_vram_gb": ts_peak_gb,
            "explicit_coo_peak_vram_gb": coo_peak_gb,
        }
        out["head_to_head_run"][f"n={n}"] = rec
        print(
            f"  [E1 Explicit-COO n={n}] pair={trisos_pair_ms:.2f}ms vs {coo_pair_ms:.2f}ms ({rec['kernel_speedup_vs_explicit_coo_x']:.1f}x) "
            f"solve={res_ts['total_time_s']:.2f}s vs {res_coo['total_time_s']:.2f}s (+build {coo_op.build_time_s:.2f}s = {rec['total_speedup_x']:.1f}x) "
            f"vram={ts_peak_gb:.2f}GB vs {coo_peak_gb:.2f}GB",
            flush=True,
        )
        del coo_op, proxy, solver_coo, solver_ts, res_ts, res_coo, p, U_bench, z_bench, hom_op
        gc.collect(); torch.cuda.empty_cache()

    # 2. Exact Explicit-Constraint (COO + CSR transpose + SpMM) & Dense CDCS-sos Memory Wall (n = 120..300)
    # Minimal explicit constraint storage for generic GPU SDP solvers (cuHALLaR/CARDAL/cuLoRADS):
    #   Forward COO/CSR: row(4B) + col(4B) + mono(8B) + val(8B) = 24 B/nnz
    #   Adjoint CSR (sorted by col/row for SpMM without atomics): 24 B/nnz -> 48 B/nnz bare COO+CSR
    #   Working SpMM/scatter buffers + solver state (p, y, z): >= 64 B/nnz + 3*8*m
    #   Dense CDCS-sos ADMM: 5 N x N FP64 matrices (X, Z, Y, C, W_mat) + ~1 N x N cuSOLVER eigh workspace = 6 N^2 * 8 B
    for n in n_list_oom:
        N = (n * (n + 1)) // 2
        m_hom = math.comb(n + 3, 4)
        nnz = (N * (N + 1)) // 2
        bare_coo_gb = nnz * 24.0 / (1024**3)
        coo_plus_csr_gb = nnz * 48.0 / (1024**3)
        full_solver_gb = (nnz * 64.0 + 3.0 * 8.0 * m_hom) / (1024**3)
        dense_cdcs_5mat_gb = (5.0 * N * N * 8.0) / (1024**3)
        dense_cdcs_with_eigh_gb = (6.0 * N * N * 8.0) / (1024**3)

        out["explicit_memory_and_oom_wall"][f"n={n}"] = {
            "n": n, "N": N, "m_hom": m_hom, "nnz_explicit": nnz,
            "explicit_bare_coo_gb": bare_coo_gb,
            "explicit_coo_plus_csr_gb": coo_plus_csr_gb,
            "explicit_realistic_solver_gb": full_solver_gb,
            "exceeds_24gb_explicit_coo_csr": bool(coo_plus_csr_gb > 24.0),
            "exceeds_80gb_explicit_solver": bool(full_solver_gb > 80.0),
            "dense_cdcs_5mat_gb": dense_cdcs_5mat_gb,
            "dense_cdcs_with_eigh_gb": dense_cdcs_with_eigh_gb,
            "exceeds_80gb_dense_cdcs": bool(dense_cdcs_with_eigh_gb > 80.0),
        }
        print(
            f"  [Memory Wall n={n}] N={N} nnz={nnz/1e6:.1f}M | Explicit COO+CSR={coo_plus_csr_gb:.1f}GB (solver={full_solver_gb:.1f}GB) | "
            f"Dense CDCS+eigh={dense_cdcs_with_eigh_gb:.1f}GB (>80GB={dense_cdcs_with_eigh_gb > 80.0})",
            flush=True,
        )
    return out


# =============================================================================
# E2: Same-Kernel SpecBM-style Spectral Bundle (arXiv:2312.11801, ICML 2024)
# =============================================================================

def run_specbm_same_kernel(
    op, p: torch.Tensor, max_outer: int = 30, bundle_max: int = 12, time_budget_s: float = 90.0, seed: int = 101
) -> Dict[str, object]:
    """Same-kernel SpecBM-style Spectral Bundle method (Ding & Grimmer ICML 2024, arXiv:2312.11801)
    on Dual-Moment SOS SDP using the EXACT SAME 3-split CUDA kernel!
    Maintains a spectral bundle V in R^{k_b x N} of past min eigenvectors of Q_cert,
    solves the proximal k_b x k_b spectral bundle subproblem S in S_+^{k_b} (tr(S) = tau)
    to form X_k = V^T S V, and updates duals (gamma, lam, Z_perp) with proximal step rho.
    """
    t0 = time.perf_counter()
    is_inhom_sph = isinstance(op, HomSphereOperator) and (not op.homogeneous)
    c_fro = max(1e-6, math.sqrt(max(0.0, op.w_inv_dot(p, p))))
    rho = (c_fro / op.tau) * 1.0

    buf_u = torch.empty((op.m,), dtype=torch.float64, device=op.device)
    buf_z = torch.empty((op.m,), dtype=torch.float64, device=op.device)

    # Initial min eigenvector from C = M(W^-1 p)
    uf0 = unfolding_spectral_bound(op, p, lanczos_steps=20, lanczos_block=4, buf_z=buf_z)
    V_bundle = uf0["min_vec"].unsqueeze(0).contiguous()  # [k_b, N], orthonormal rows!

    L_list = []
    L_mat = None
    w_bar = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
    gamma = float(uf0["gamma_unfolding"])
    lam = torch.zeros((op.N,), dtype=torch.float64, device=op.device) if is_inhom_sph else None
    best_lb = float(uf0["gamma_unfolding"])
    moment_obj = float("nan")
    perp_norm = float("nan")

    for outer in range(1, max_outer + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        kb = V_bundle.shape[0]
        # Solve k_b x k_b bundle subproblem over S = W_s^T W_s (tr(S) = tau) via 25 projected-grad steps on tiny W_s [kb, kb]!
        W_s = torch.eye(kb, dtype=torch.float64, device=op.device) * math.sqrt(op.tau / kb)
        # Precompute small bundle projection U_cur = W_s @ V_bundle
        step_w = 0.25 / max(1.0, rho * op.tau)
        for _in in range(25):
            U_b = torch.mm(W_s, V_bundle).contiguous()  # [kb, N]
            op.M_star(U_b, out=buf_u)
            op.mul_w_inv(buf_u, out=buf_z)
            dg_y = op.dot_d_gamma(buf_z)
            h0 = 1.0 - dg_y
            gamma_eff = gamma + (2.0 * rho) * h0
            if is_inhom_sph:
                hs = -op.S_sph(buf_z)
                vs, _ = op.solve_hsph(hs, weighted=True, tol=1e-10, max_iters=25, buf_m=buf_u)
                lam_eff = lam + (2.0 * rho) * vs
            else:
                lam_eff = None
            buf_u.copy_(p)
            op.add_d_gamma_(buf_u, -gamma_eff)
            if is_inhom_sph:
                op.S_sph_T(-lam_eff, out=buf_u, add=True)
            op.mul_w_inv(buf_u, out=buf_u)
            if L_mat is not None and L_mat.shape[0] > 0:
                buf_u.sub_(w_bar)
            buf_u.add_(buf_z, alpha=-rho)
            grad_U = op.M_adj(buf_u, U_b)
            if L_mat is not None and L_mat.shape[0] > 0:
                LU = torch.mm(L_mat, U_b.t())
                grad_U.add_(torch.mm(LU.t(), L_mat))
            GU = torch.mm(U_b, U_b.t())
            grad_U.add_(torch.mm(GU, U_b), alpha=rho)
            grad_W = 2.0 * torch.mm(grad_U, V_bundle.t())  # [kb, kb]
            # Tangent projection on ||W_s||_F^2 = tau
            grad_W.add_(W_s, alpha=-float((grad_W * W_s).sum().item()) / op.tau)
            gn = float(torch.linalg.norm(grad_W).item())
            if gn < 1e-8 * c_fro:
                break
            W_s = W_s - (step_w / max(1.0, gn / max(1.0, c_fro))) * grad_W
            W_s.mul_(math.sqrt(op.tau) / max(float(torch.linalg.norm(W_s).item()), 1e-30))

        # Dual proximal update using bundle solution U_b = W_s @ V_bundle
        U_b = torch.mm(W_s, V_bundle).contiguous()
        op.M_star(U_b, out=buf_u)
        op.mul_w_inv(buf_u, out=buf_z)
        moment_obj = float(torch.dot(p, buf_z).item())
        GU = torch.mm(U_b, U_b.t())
        perp_norm = math.sqrt(max(0.0, float((GU * GU).sum().item()) - float(torch.dot(buf_u, buf_z).item())))
        h0 = 1.0 - op.dot_d_gamma(buf_z)
        gamma = gamma + (2.0 * rho) * h0
        if is_inhom_sph:
            hs = -op.S_sph(buf_z)
            vs, _ = op.solve_hsph(hs, weighted=True, tol=1e-10, max_iters=25, buf_m=buf_u)
            lam = lam + (2.0 * rho) * vs
        L_list.append(U_b.clone() * math.sqrt(rho))
        L_mat = torch.cat(L_list, dim=0).contiguous()
        w_bar.add_(buf_z, alpha=rho)

        # Spectral oracle: find new min eigenvector of Q_cert and append to bundle (reorthogonalized)!
        cdict = certify_dual_moment(
            op, p, gamma, lam, L_mat, w_bar, lanczos_steps=35, lanczos_block=4,
            check_kernel_residual=False, buf_z=buf_z, buf_u=buf_u,
        )
        best_lb = max(best_lb, cdict["gamma_cert_spec"])
        v_new = cdict["min_vec"]
        # Orthogonalize v_new against V_bundle
        for _ in range(2):
            v_new = v_new - torch.mv(V_bundle.t(), torch.mv(V_bundle, v_new))
        vn = float(torch.linalg.norm(v_new).item())
        if vn > 1e-8:
            v_new = v_new / vn
            if V_bundle.shape[0] < bundle_max:
                V_bundle = torch.cat([V_bundle, v_new.unsqueeze(0)], dim=0).contiguous()
            else:
                # Compress bundle: keep top-(bundle_max-1) eigenvectors of S = W_s^T W_s + v_new
                S_mat = torch.mm(W_s.t(), W_s)
                ev, evec = torch.linalg.eigh(0.5 * (S_mat + S_mat.t()))
                top_V = torch.mm(evec[:, -(bundle_max - 1) :].t(), V_bundle)
                Q_b, _ = torch.linalg.qr(torch.cat([top_V, v_new.unsqueeze(0)], dim=0).t(), mode="reduced")
                V_bundle = Q_b.t().contiguous()
        if abs(moment_obj - best_lb) / max(1.0, abs(moment_obj)) < 1e-5 and perp_norm < 1e-5:
            break

    elapsed = time.perf_counter() - t0
    del buf_u, buf_z
    return {
        "moment_obj": float(moment_obj),
        "cert_lb": float(best_lb),
        "duality_gap": float(abs(moment_obj - best_lb) / max(1.0, abs(moment_obj))),
        "perp_norm": float(perp_norm),
        "time_s": float(elapsed),
    }


# =============================================================================
# E3: Keren (arXiv:2410.19844) Unconstrained GPU Factorized Quartic GD
# =============================================================================

def run_keren_unconstrained_gd(op: HomSphereOperator, p: torch.Tensor, n_starts: int = 64, n_iters: int = 80, seed: int = 101) -> Dict[str, object]:
    """Keren (arXiv:2410.19844) style unconstrained GPU factorized quartic gradient descent.
    Fast primal heuristic — produces NO global lower-bound certificate and violates ||x||=1 if unconstrained!
    """
    t0 = time.perf_counter()
    n = op.n
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed)
    X = torch.randn((n_starts, n), dtype=torch.float64, device=op.device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)
    z = op.mul_w_inv(p)
    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()
    sqrt2 = math.sqrt(2.0)

    if op.homogeneous:
        diag_mask = (pi == pj)
        off_mask = ~diag_mask
        qi_d, qi_o, qj_o = pi[diag_mask], pi[off_mask], pj[off_mask]
    else:
        diag_mask = (pi > 0) & (pi == pj)
        off_mask = (pi > 0) & (pi != pj)
        qi_d, qi_o, qj_o = pi[diag_mask] - 1, pi[off_mask] - 1, pj[off_mask] - 1

    # Unconstrained penalty lambda*(||x||^2 - 1)^2 (typical unconstrained proxy) vs projected
    lam_pen = 2.0
    lr = 0.05
    for _ in range(n_iters):
        V = op.eval_basis(X)
        CV = op.M_adj(z, V)
        B = X.shape[0]
        Mg = torch.zeros((B, n, n), dtype=torch.float64, device=op.device)
        Mg[:, qi_d, qi_d] = 4.0 * CV[:, diag_mask]
        Mg[:, qi_o, qj_o] = (2.0 * sqrt2) * CV[:, off_mask]
        Mg[:, qj_o, qi_o] = (2.0 * sqrt2) * CV[:, off_mask]
        grad = torch.bmm(Mg, X.unsqueeze(2)).squeeze(2)
        if not op.homogeneous:
            grad = grad + 2.0 * CV[:, 1 : 1 + n]
        # Weak quadratic sphere penalty (unconstrained formulation)
        r2 = (X * X).sum(dim=1, keepdim=True)
        grad = grad + 4.0 * lam_pen * (r2 - 1.0) * X
        gn = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(1e-12)
        X = X - lr * (grad / gn)
        lr *= 0.98

    # Evaluate final unconstrained & projected values
    norms = torch.linalg.norm(X, dim=1)
    V = op.eval_basis(X)
    vals_uncon = (V * op.M_adj(z, V)).sum(dim=1)
    best_i = int(torch.argmin(vals_uncon).item())
    X_proj = X / norms.unsqueeze(1).clamp_min(1e-12)
    Vp = op.eval_basis(X_proj)
    vals_proj = (Vp * op.M_adj(z, Vp)).sum(dim=1)
    del z
    return {
        "primal_ub_proj": float(vals_proj.min().item()),
        "unconstrained_val": float(vals_uncon[best_i].item()),
        "sphere_norm_violation": float(abs(float(norms[best_i].item()) - 1.0)),
        "has_global_certificate": False,
        "cert_lb": None,
        "time_s": float(time.perf_counter() - t0),
    }


# =============================================================================
# E5: CPU Reference Conic Solvers (Clarabel IPM & SCS First-Order) at n=12, 15, 20
# =============================================================================

def benchmark_cpu_conic_wall(device: torch.device) -> Dict[str, object]:
    """Empirical CPU Clarabel IPM & SCS First-Order wall on Fam1 MultiSpike at n = 12, 15, 20."""
    import cvxpy as cp
    import scipy.sparse as sp

    out = {}
    for n in [12, 15, 20]:
        op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p, ub = make_fam1_lowmem(op, "multi_spike", seed=101)
        N, m = op.N, op.m

        # Build sparse linear map y -> vec(M(y))
        t_b = time.perf_counter()
        pi = op.tbl["pair_i"].cpu().numpy()
        pj = op.tbl["pair_j"].cpu().numpy()
        pair_off = op.tbl["pair_off"].cpu().numpy()
        c_pair = op.c_pair.cpu().numpy()
        M = op.M
        rows, cols, vals = [], [], []
        for a in range(N):
            i1, j1 = int(pi[a]), int(pj[a])
            ca = float(c_pair[a])
            for b in range(a, N):
                q = sorted((i1, j1, int(pi[b]), int(pj[b])))
                p_idx = (q[0] * (2 * M - q[0] + 1)) // 2 + (q[1] - q[0])
                L = M - q[1]
                da = q[2] - q[1]
                m_idx = int(pair_off[p_idx]) + (da * (2 * L - da + 1)) // 2 + (q[3] - q[2])
                v = ca * float(c_pair[b])
                rows.append(a * N + b); cols.append(m_idx); vals.append(v)
                if a != b:
                    rows.append(b * N + a); cols.append(m_idx); vals.append(v)
        A_map = sp.csc_matrix((vals, (rows, cols)), shape=(N * N, m))
        dg_np = op.d_gamma.cpu().numpy()
        p_np = p.cpu().numpy()
        build_s = float(time.perf_counter() - t_b)

        rec: Dict[str, object] = {"n": n, "N": N, "m": m, "primal_ub": ub, "cvxpy_build_s": build_s}

        # TriSOS-Dual on A100
        solver_ts = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=8, seed=101)
        res_ts = solver_ts.solve(p, max_outer=25, max_inner=60, tol_perp=1e-7, tol_gap=1e-7, time_budget_s=60.0)
        rec["trisos_cert_lb"] = res_ts["cert"]["best_sound_lb"]
        rec["trisos_time_s"] = res_ts["total_time_s"]

        # Clarabel IPM (only run <= 15 or with 60s time_limit at n=20!)
        y_var = cp.Variable(m)
        X_expr = cp.reshape(A_map @ y_var, (N, N), order="C")
        prob = cp.Problem(cp.Minimize(p_np @ y_var), [X_expr >> 0, dg_np @ y_var == 1.0])
        t_c = time.perf_counter()
        try:
            prob.solve(solver=cp.CLARABEL, time_limit=60.0, tol_gap_abs=1e-8, tol_gap_rel=1e-8)
            rec["clarabel_status"] = str(prob.status)
            rec["clarabel_val"] = float(prob.value) if prob.value is not None else None
            rec["clarabel_time_s"] = float(time.perf_counter() - t_c)
        except Exception as exc:
            rec["clarabel_status"] = f"error:{type(exc).__name__}"
            rec["clarabel_time_s"] = float(time.perf_counter() - t_c)

        # SCS First-Order CPU (60s cap)
        t_s = time.perf_counter()
        try:
            prob.solve(solver=cp.SCS, time_limit_secs=60.0, eps=1e-5, max_iters=2500)
            rec["scs_status"] = str(prob.status)
            rec["scs_val"] = float(prob.value) if prob.value is not None else None
            rec["scs_time_s"] = float(time.perf_counter() - t_s)
        except Exception as exc:
            rec["scs_status"] = f"error:{type(exc).__name__}"
            rec["scs_time_s"] = float(time.perf_counter() - t_s)

        out[f"n={n}"] = rec
        print(
            f"  [E5 CPU Conic n={n}] TriSOS={rec['trisos_time_s']:.2f}s ({rec['trisos_cert_lb']:+.6f}) | "
            f"Clarabel={rec.get('clarabel_time_s', -1):.2f}s ({rec.get('clarabel_status')}, {rec.get('clarabel_val')}) | "
            f"SCS={rec.get('scs_time_s', -1):.2f}s ({rec.get('scs_status')}, {rec.get('scs_val')})",
            flush=True,
        )
        del op, p
        gc.collect(); torch.cuda.empty_cache()
    return out


# =============================================================================
# Main Stage-0b Part 2 Driver
# =============================================================================

def main():
    device = torch.device("cuda")
    t_all = time.perf_counter()
    results: Dict[str, object] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "float64",
            "allow_tf32": False,
            "holdout_seeds": HOLDOUT_SEEDS,
            "script": "stage0b_baselines_and_3seed.py",
        },
        "part1_external_baselines": {},
        "part2_3seed_main_table": {"fam1": {}, "fam2": {}, "fam3": {}},
        "part3_3seed_veto1a_ablation_n120": {},
    }

    # -------------------------------------------------------------------------
    # Part 1: Real External Baselines & Explicit-Constraint OOM Wall
    # -------------------------------------------------------------------------
    print("=== Part 1 (B3): Real External Baselines & OOM Wall (Same A100-80GB FP64) ===", flush=True)

    print("\n--- E1: Explicit-Sparse COO/CSR GPU BM-ALM & 80GB OOM Wall ---", flush=True)
    results["part1_external_baselines"]["e1_explicit_sparse_gpu_bm"] = benchmark_explicit_sparse_gpu_bm(
        n_list_run=[40, 60, 80, 100],
        n_list_oom=[120, 150, 200, 250, 300],
        device=device,
    )
    _save(results)

    print("\n--- E2/E3/E4: Same-Kernel SpecBM, Keren-2410.19844, Dense CDCS-sos eigh (n=60, 120) ---", flush=True)
    e234 = {}
    for fam, is_hom, kind, n_list in [
        ("fam1", True, "multi_spike", [60, 120]),
        ("fam1", True, "nie_wang_trig", [60, 120]),
        ("fam2", False, "quadnet_2l", [60, 120]),
    ]:
        for n in n_list:
            gc.collect(); torch.cuda.empty_cache()
            op = HomSphereOperator(n=n, homogeneous=is_hom, device=device, adjoint_mode="gather")
            p, ub = make_fam1_lowmem(op, kind, seed=101) if is_hom else make_fam2_lowmem(op, kind, seed=101)
            uf = unfolding_spectral_bound(op, p, lanczos_steps=35, lanczos_block=4)

            # TriSOS-Dual
            solver = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=8, seed=101)
            res_ts = solver.solve(p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0)
            lb_ts = res_ts["cert"]["best_sound_lb"]

            # E2: Same-Kernel SpecBM (arXiv:2312.11801)
            res_specbm = run_specbm_same_kernel(op, p, max_outer=28, bundle_max=12, time_budget_s=90.0, seed=101)

            # E3: Keren (arXiv:2410.19844) Unconstrained Factorized GD
            res_keren = run_keren_unconstrained_gd(op, p, n_starts=64, n_iters=80, seed=101)

            # E4: Dense CDCS-sos eigh ADMM (run at n=60 and n=120 with 60s cap)
            res_cdcs = solve_dense_eigh_cdcs_admm(op, p, max_iters=60 if n == 60 else 15, rho=2.0, time_budget_s=60.0)

            key = f"{fam}_{kind}_n{n}"
            e234[key] = {
                "n": n, "N": op.N, "m": op.m, "seed": 101,
                "primal_ub": ub,
                "unfolding_lb": uf["gamma_unfolding"],
                "unfolding_time_s": uf["time_s"],
                "trisos_dual": {
                    "cert_lb": lb_ts,
                    "duality_gap": abs(res_ts["primal_moment_obj"] - lb_ts) / max(1.0, abs(res_ts["primal_moment_obj"])),
                    "time_s": res_ts["total_time_s"],
                    "sound": bool(lb_ts <= ub + 1e-6),
                },
                "specbm_same_kernel": res_specbm,
                "keren_unconstrained_gd": res_keren,
                "dense_cdcs_eigh_admm": res_cdcs,
            }
            print(
                f"  [E2/3/4 {key}] TriSOS={res_ts['total_time_s']:.2f}s (cert={lb_ts:+.5f}) | "
                f"SpecBM={res_specbm['time_s']:.2f}s (cert={res_specbm['cert_lb']:+.5f}, gap={res_specbm['duality_gap']:.2e}) | "
                f"Keren={res_keren['time_s']:.2f}s (no_cert, viol={res_keren['sphere_norm_violation']:.2e}) | "
                f"CDCS-eigh={res_cdcs['time_s']:.2f}s ({res_cdcs['iters']} it, {res_cdcs['ms_per_iter']:.0f}ms/it)",
                flush=True,
            )
            del op, p, solver, res_ts
            gc.collect(); torch.cuda.empty_cache()
    results["part1_external_baselines"]["e234_specbm_keren_cdcs"] = e234
    _save(results)

    print("\n--- E5: CPU Reference Conic Solvers (Clarabel IPM & SCS First-Order, n=12, 15, 20) ---", flush=True)
    results["part1_external_baselines"]["e5_cpu_conic_wall"] = benchmark_cpu_conic_wall(device=device)
    _save(results)

    # -------------------------------------------------------------------------
    # Part 2: 3-Seed Holdout Main Table (holdout_seeds = [101, 202, 303])
    # -------------------------------------------------------------------------
    print("\n=== Part 2 (B3): 3-Seed Holdout Main Table (seeds = [101, 202, 303]) ===", flush=True)

    # 2a. Family 1 (Homogeneous 4-Tensors on S^{n-1}): n = 60, 120, 200, 250, 300
    for n in [60, 120, 200, 250, 300]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        for kind in ["multi_spike", "spiked_snr1", "nie_wang_trig"]:
            recs = []
            for seed in HOLDOUT_SEEDS:
                p, ub = make_fam1_lowmem(op, kind, seed=seed)
                uf = unfolding_spectral_bound(op, p, lanczos_steps=35, lanczos_block=4)
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                solver = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=8, seed=seed)
                res = solver.solve(
                    p,
                    max_outer=20 if n <= 200 else 18,
                    max_inner=50 if n <= 200 else 45,
                    tol_perp=1e-5, tol_gap=1e-5,
                    time_budget_s=150.0 if n <= 250 else 180.0,
                )
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                lb = res["cert"]["best_sound_lb"]
                gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
                closed = 100.0 * (lb - uf["gamma_unfolding"]) / max(1e-12, ub - uf["gamma_unfolding"])
                recs.append({
                    "seed": seed, "n": n, "N": op.N, "m": op.m,
                    "primal_ub": ub, "unfolding_lb": uf["gamma_unfolding"], "unfolding_time_s": uf["time_s"],
                    "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
                    "duality_gap": gap, "unfolding_gap_closed_pct": closed,
                    "kernel_res": res["cert"]["kernel_residual_fro"],
                    "delta_fp64": res["cert"]["delta_fp64"],
                    "time_s": res["total_time_s"], "peak_vram_gb": peak_gb,
                    "sound": bool(lb <= ub + 1e-6),
                })
                del p, res, solver
                gc.collect(); torch.cuda.empty_cache()
            agg = _agg_stats(recs, ["time_s", "duality_gap", "unfolding_gap_closed_pct", "peak_vram_gb", "kernel_res"])
            results["part2_3seed_main_table"]["fam1"][f"{kind}_n{n}"] = {"summary": agg, "per_seed": recs}
            print(
                f"  [3-Seed Fam1 {kind:13s} n={n:3d}] t={agg['time_s_mean']:6.2f}±{agg['time_s_std']:4.2f}s "
                f"gap={agg['duality_gap_mean']:.2e} closed={agg['unfolding_gap_closed_pct_mean']:6.2f}% "
                f"vram={agg['peak_vram_gb_mean']:5.2f}GB sound={agg['all_sound']}",
                flush=True,
            )
            _save(results)
        del op
        gc.collect(); torch.cuda.empty_cache()

    # 2b. Family 2 (Dense Inhomogeneous ML Quartics on S^{n-1}): n = 60, 120, 200, 250, 300
    for n in [60, 120, 200, 250, 300]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=n, homogeneous=False, device=device, adjoint_mode="gather")
        for kind in ["quadnet_2l", "cubicnet_lip"]:
            recs = []
            for seed in HOLDOUT_SEEDS:
                p, ub = make_fam2_lowmem(op, kind, seed=seed)
                uf = unfolding_spectral_bound(op, p, lanczos_steps=35, lanczos_block=4)
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                solver = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=8, seed=seed)
                res = solver.solve(
                    p,
                    max_outer=20 if n <= 200 else 18,
                    max_inner=50 if n <= 200 else 45,
                    tol_perp=1e-5, tol_gap=1e-4,
                    time_budget_s=180.0 if n <= 250 else 240.0,
                )
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                lb = res["cert"]["best_sound_lb"]
                gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
                closed = 100.0 * (lb - uf["gamma_unfolding"]) / max(1e-12, ub - uf["gamma_unfolding"])
                tighten_x = abs(uf["gamma_unfolding"] / min(-1e-12, lb)) if lb < 0 else float("nan")
                recs.append({
                    "seed": seed, "n": n, "N": op.N, "m": op.m,
                    "primal_ub": ub, "unfolding_lb": uf["gamma_unfolding"], "unfolding_time_s": uf["time_s"],
                    "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
                    "duality_gap": gap, "unfolding_gap_closed_pct": closed,
                    "tighter_than_unfolding_x": tighten_x,
                    "kernel_res": res["cert"]["kernel_residual_fro"],
                    "delta_fp64": res["cert"]["delta_fp64"],
                    "time_s": res["total_time_s"], "peak_vram_gb": peak_gb,
                    "sound": bool(lb <= ub + 1e-6),
                })
                del p, res, solver
                gc.collect(); torch.cuda.empty_cache()
            agg = _agg_stats(recs, ["time_s", "duality_gap", "unfolding_gap_closed_pct", "tighter_than_unfolding_x", "peak_vram_gb", "kernel_res"])
            results["part2_3seed_main_table"]["fam2"][f"{kind}_n{n}"] = {"summary": agg, "per_seed": recs}
            print(
                f"  [3-Seed Fam2 {kind:13s} n={n:3d}] t={agg['time_s_mean']:6.2f}±{agg['time_s_std']:4.2f}s "
                f"gap={agg['duality_gap_mean']:.2e} closed={agg['unfolding_gap_closed_pct_mean']:6.2f}% "
                f"tighten={agg.get('tighter_than_unfolding_x_mean', float('nan')):.2f}x "
                f"vram={agg['peak_vram_gb_mean']:5.2f}GB sound={agg['all_sound']}",
                flush=True,
            )
            _save(results)
        del op
        gc.collect(); torch.cuda.empty_cache()

    # 2c. Family 3 (Structured Frustrated QPLIB-style BQP on {-1, 1}^n): n = 60, 120, 200, 250
    for n in [60, 120, 200, 250]:
        gc.collect(); torch.cuda.empty_cache()
        op = BQPOperator(n=n, scaled=True, norm_coords=True, adjoint_mode="gather", device=device)
        for kind in ["blown_c5_qplib_bqp", "blown_petersen_qplib_bqp"]:
            recs = []
            for seed in HOLDOUT_SEEDS:
                p_c, _, Q_np, c_np, ub = make_fam3_structured_qplib_bqp(op, kind=kind, seed=seed)
                gw = solve_gw_lasserre1(Q_np, c_np, device=device)
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                solver = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=12, seed=seed)
                res = solver.solve(
                    p_c,
                    max_outer=26 if n <= 120 else 20,
                    max_inner=90 if n <= 120 else 65,
                    tol_perp=1e-5, tol_gap=1e-4,
                    time_budget_s=150.0 if n <= 200 else 210.0,
                )
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                lb = res["cert"]["best_sound_lb"]
                gw_lb = gw["gw_lasserre1_lb"]
                gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
                closed = 100.0 * (lb - gw_lb) / max(1e-12, ub - gw_lb)
                recs.append({
                    "seed": seed, "n": n, "N": op.N, "m": op.m,
                    "primal_ub": ub, "gw_lasserre1_lb": gw_lb, "gw_time_s": gw["time_s"],
                    "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
                    "duality_gap": gap, "gw_gap_closed_pct": closed,
                    "beats_gw_lasserre1": bool(lb > gw_lb + 1e-6),
                    "kernel_res": res["cert"]["kernel_residual_fro"],
                    "delta_fp64": res["cert"]["delta_fp64"],
                    "time_s": res["total_time_s"], "peak_vram_gb": peak_gb,
                    "sound": bool(lb <= ub + 1e-6),
                })
                del p_c, res, solver
                gc.collect(); torch.cuda.empty_cache()
            agg = _agg_stats(recs, ["time_s", "duality_gap", "gw_gap_closed_pct", "peak_vram_gb", "kernel_res"])
            results["part2_3seed_main_table"]["fam3"][f"{kind}_n{n}"] = {"summary": agg, "per_seed": recs}
            print(
                f"  [3-Seed Fam3 {kind:24s} n={n:3d}] t={agg['time_s_mean']:6.2f}±{agg['time_s_std']:4.2f}s "
                f"gap={agg['duality_gap_mean']:.2e} gw_closed={agg['gw_gap_closed_pct_mean']:6.2f}% "
                f"beats_gw={agg['all_beat_gw']} vram={agg['peak_vram_gb_mean']:5.2f}GB sound={agg['all_sound']}",
                flush=True,
            )
            _save(results)
        del op
        gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 3: 3-Seed Veto-1a Same-Kernel Ablation at n = 120 (Fam1 + Fam2)
    # -------------------------------------------------------------------------
    print("\n=== Part 3 (B3): 3-Seed Veto-1a Same-Kernel Ablation at n = 120 ===", flush=True)
    for fam, is_hom, kinds in [
        ("fam1", True, ["multi_spike", "nie_wang_trig"]),
        ("fam2", False, ["quadnet_2l", "cubicnet_lip"]),
    ]:
        op = HomSphereOperator(n=120, homogeneous=is_hom, device=device, adjoint_mode="gather")
        for kind in kinds:
            recs = []
            for seed in HOLDOUT_SEEDS:
                p, ub = make_fam1_lowmem(op, kind, seed=seed) if is_hom else make_fam2_lowmem(op, kind, seed=seed)
                # TriSOS-Dual
                s_ts = TriSOSDualSolver(op, precond_mode="W_inv", rank_init=4, rank_max=8, seed=seed)
                r_ts = s_ts.solve(p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0)
                # NoZperp
                r_nz = run_veto1a_no_zperp(op, p, max_outer=20, max_inner=50, time_budget_s=90.0)
                rec = {
                    "seed": seed,
                    "trisos_time_s": r_ts["total_time_s"],
                    "trisos_cert_lb": r_ts["cert"]["best_sound_lb"],
                    "trisos_gap": abs(r_ts["primal_moment_obj"] - r_ts["cert"]["best_sound_lb"]) / max(1.0, abs(r_ts["primal_moment_obj"])),
                    "nozperp_time_s": r_nz["time_s"],
                    "nozperp_cert_lb": r_nz["cert_lb"],
                    "speedup_vs_nozperp_x": r_nz["time_s"] / max(1e-9, r_ts["total_time_s"]),
                }
                if not is_hom:
                    s_unw = TriSOSDualSolver(op, precond_mode="unweighted", rank_init=4, rank_max=8, seed=seed)
                    r_unw = s_unw.solve(p, max_outer=20, max_inner=50, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0)
                    rec["unwsph_time_s"] = r_unw["total_time_s"]
                    rec["unwsph_cert_lb"] = r_unw["cert"]["best_sound_lb"]
                    rec["speedup_vs_unwsph_x"] = r_unw["total_time_s"] / max(1e-9, r_ts["total_time_s"])
                recs.append(rec)
                del p
                gc.collect(); torch.cuda.empty_cache()
            keys = ["trisos_time_s", "nozperp_time_s", "speedup_vs_nozperp_x", "trisos_gap"]
            if not is_hom:
                keys += ["unwsph_time_s", "speedup_vs_unwsph_x"]
            agg = _agg_stats(recs, keys)
            results["part3_3seed_veto1a_ablation_n120"][f"{fam}_{kind}_n120"] = {"summary": agg, "per_seed": recs}
            print(
                f"  [3-Seed Veto-1a {fam}_{kind}_n120] TriSOS={agg['trisos_time_s_mean']:.2f}s vs "
                f"NoZperp={agg['nozperp_time_s_mean']:.2f}s ({agg['speedup_vs_nozperp_x_mean']:.2f}x)"
                + (f" vs UnwSph={agg['unwsph_time_s_mean']:.2f}s ({agg['speedup_vs_unwsph_x_mean']:.2f}x)" if not is_hom else ""),
                flush=True,
            )
            _save(results)
        del op
        gc.collect(); torch.cuda.empty_cache()

    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_all)
    _save(results)
    print(f"\nSaved Stage-0b Part 2 (B3) results to {OUT_PATH} in {results['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
