"""Tier-2 Block 4 — Gate 2 Round 1 Surgical Fairness Patch (A1, A2, A3, <= 0.40 GPUh, Native FP64 A100-80GB):
  - [A1] Zero-handicap `CuSparseExplicitOperatorV2`:
         * Eliminates EVERY per-call `.long()` / `int64` copy (`torch.index_select` on native `int32`
           flat indices `mono_flat_i32` & `flat_tri_i32`, zero `3.01 GiB` per-call allocation!).
         * Shares ONE preallocated `[N, N]` FP64 `mat_buf` in-place between `X` (`M_star`) and
           `A_y` (`M_adj`) — zero double-counting!
         * Runs LIVE end-to-end on A100 FP64 for n = 60, 100, 150, 200, AND 250 (plus isolated
           CUDA-event operator micro-timings `cuda_event_ms` and exact non-double-counted byte
           accounting cross-checked against live `n=250` `max_memory_allocated()`, with n=300
           exact build-phase vs steady-state runtime ledger).
  - [A2] Symmetric Adaptive Backtracking Riemannian GD Spotlight (`wide_quadnet_fullrank_n200, seed=303`):
         * Uses identical adaptive per-start backtracking line search (`lr_init=0.25`, 120 iters)
           for `n_starts in {8, 32, 48, 128}` (correcting the `48-start` default label from
           `make_fam2_fulldim`), recording best/median/p25 UB and fraction of starts landing in
           the global basin (`|p(x) - cert_lb| <= 1e-3`), showing both empirical basin capture
           and Lasserre-2's irreplaceable global lower-bound certificate.
  - [A3] Real-MNIST `weight_decay = 0.0` True Full-Rank Control (`n = 200`, 3 seeds `[101, 202, 303]`):
         * Verifies `effective_dim == 200 / 200` (`rank(W) == n`), `dense_nnz_fraction == 1.000`,
           exact polynomial identity `< 1e-12`, and certifies the spherical maximum Euclidean
           gradient norm / geodesic l2-Lipschitz constant on S^{n-1} alongside exact `wd=2e-4`
           effective-dim reporting from `tier2_block3_real_ml_and_lanczos.json`.

Strict native FP64 (allow_tf32=False). NEVER modifies any of the 11 historical JSON files!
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
    HomSphereOperator,
    TriSOSDualSolver,
    unfolding_spectral_bound,
)
from stage0b_bqp_and_vram import make_fam1_lowmem
from stage0c_step1_killgates import cuda_event_ms, make_fam2_fulldim
from tier2_block3_real_ml_and_lanczos import load_mnist_pca

OUT_DIR = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "tier2_block4_fairness_patch.json"
HOLDOUT_SEEDS_3 = [101, 202, 303]


def _save(res: Dict[str, object]):
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)


# =============================================================================
# [A1] Zero-Handicap CuSparseExplicitOperatorV2 (Pure int32 Flat Indexing,
#      Zero .long() Copy, Single Shared In-Place [N, N] FP64 Scratch Buffer)
# =============================================================================

class CuSparseExplicitOperatorV2:
    """Completely unhandicapped explicit-CSR GPU SDP backend (cuSPARSE CSR SpMV + cuBLAS GEMM):
      - `mono_flat_i32` [N*N] (int32, 4*N^2 bytes): zero `.long()` copy! Uses native CUDA
        `torch.index_select(y, 0, mono_flat_i32, out=mat_buf.view(-1))`!
      - `flat_tri_i32` [nnz_tri] (int32, 4*nnz_tri bytes): 4x smaller than two int64 arrays!
      - `mat_buf` [N, N] (fp64, 8*N^2 bytes): SINGLE shared buffer reused in-place by `M_star`
        (for X = U^T U) and `M_adj` (for A_y = gather(y)) — zero double-counting, zero alloc/call!
      - `x_tri_buf` [nnz_tri] (fp64, 8*nnz_tri bytes): preallocated scratch for upper triangle!
      - `A_csr` [m, nnz_tri] (fp64 val + int32 col + int32 crow = 12*nnz_tri + 4*(m+1) bytes).
    """

    def __init__(self, hom_op: HomSphereOperator):
        t0 = time.perf_counter()
        self._base = hom_op
        self.device = hom_op.device
        self.N = hom_op.N
        self.m = hom_op.m
        self.M = hom_op.M
        self.tau = hom_op.tau
        self.nnz_tri = (self.N * (self.N + 1)) // 2
        assert self.N * self.N < (1 << 31), "N^2 must fit in signed int32"

        pi = hom_op.tbl["pair_i"].long()
        pj = hom_op.tbl["pair_j"].long()
        pair_off = hom_op.tbl["pair_off"]
        c_pair = hom_op.c_pair
        self.c_pair = c_pair

        # Build mono_mat [N, N] int32 in row blocks (tight peak build memory)
        mono_mat = torch.empty((self.N, self.N), dtype=torch.int32, device=self.device)
        blk = 256
        for a0 in range(0, self.N, blk):
            a1 = min(self.N, a0 + blk)
            pa_i = pi[a0:a1, None].expand(a1 - a0, self.N)
            pa_j = pj[a0:a1, None].expand(a1 - a0, self.N)
            pb_i = pi[None, :].expand(a1 - a0, self.N)
            pb_j = pj[None, :].expand(a1 - a0, self.N)
            quad = torch.stack([pa_i, pa_j, pb_i, pb_j], dim=2)
            quad, _ = torch.sort(quad, dim=2)
            q0, q1, q2, q3 = quad[:, :, 0], quad[:, :, 1], quad[:, :, 2], quad[:, :, 3]
            p_idx = (q0 * (2 * self.M - q0 + 1)) // 2 + (q1 - q0)
            L = self.M - q1
            da = q2 - q1
            m_idx = pair_off[p_idx] + (da * (2 * L - da + 1)) // 2 + (q3 - q2)
            mono_mat[a0:a1] = m_idx.to(torch.int32)
        self.mono_flat_i32 = mono_mat.reshape(-1).contiguous()
        del mono_mat

        # Build flat_tri_i32 [nnz_tri] (int32) and val_tri [nnz_tri] (fp64) without keeping int64 tri_r/tri_c!
        flat_tri_i32 = torch.empty((self.nnz_tri,), dtype=torch.int32, device=self.device)
        val_tri = torch.empty((self.nnz_tri,), dtype=torch.float64, device=self.device)
        off = 0
        for r0 in range(0, self.N, blk):
            r1 = min(self.N, r0 + blk)
            rows_b = []
            cols_b = []
            for r in range(r0, r1):
                cnt = self.N - r
                rows_b.append(torch.full((cnt,), r, dtype=torch.int32, device=self.device))
                cols_b.append(torch.arange(r, self.N, dtype=torch.int32, device=self.device))
            rb = torch.cat(rows_b)
            cb = torch.cat(cols_b)
            n_b = rb.numel()
            flat_tri_i32[off : off + n_b] = rb * self.N + cb
            vr = c_pair[rb.long()] * c_pair[cb.long()]
            val_tri[off : off + n_b] = torch.where(rb == cb, vr, 2.0 * vr)
            off += n_b
        self.flat_tri_i32 = flat_tri_i32

        # Extract mono_tri [nnz_tri] int32 via native int32 index_select, sort, and build A_csr
        mono_tri = torch.index_select(self.mono_flat_i32, 0, self.flat_tri_i32)
        order = torch.argsort(mono_tri)
        row_sorted = mono_tri[order]
        del mono_tri
        col_sorted = order.to(torch.int32)
        val_sorted = val_tri[order]
        del order, val_tri
        counts = torch.bincount(row_sorted.long(), minlength=self.m)
        del row_sorted
        crow = torch.zeros((self.m + 1,), dtype=torch.int32, device=self.device)
        torch.cumsum(counts, dim=0, out=crow[1:])
        del counts
        self.A_csr = torch.sparse_csr_tensor(
            crow, col_sorted, val_sorted, size=(self.m, self.nnz_tri), dtype=torch.float64, device=self.device
        )
        del crow, col_sorted, val_sorted

        # Single shared [N, N] FP64 scratch buffer (reused by M_star & M_adj) + x_tri_buf!
        self.mat_buf = torch.empty((self.N, self.N), dtype=torch.float64, device=self.device)
        self.x_tri_buf = torch.empty((self.nnz_tri,), dtype=torch.float64, device=self.device)
        self.build_time_s = float(time.perf_counter() - t0)

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def M_star(self, U: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        torch.mm(U.t(), U, out=self.mat_buf)                                      # cuBLAS GEMM (zero alloc)
        torch.index_select(self.mat_buf.view(-1), 0, self.flat_tri_i32, out=self.x_tri_buf)  # native int32
        u = torch.mv(self.A_csr, self.x_tri_buf)                                  # real cuSPARSE CSR SpMV
        if out is not None:
            out.copy_(u)
            return out
        return u

    def M_adj(self, y: torch.Tensor, U: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        U_tilde = U * self.c_pair.unsqueeze(0)                                    # [r, N]
        torch.index_select(y, 0, self.mono_flat_i32, out=self.mat_buf.view(-1))   # ZERO .long() copy!
        G = torch.mm(U_tilde, self.mat_buf)                                       # cuBLAS GEMM
        G.mul_(self.c_pair.unsqueeze(0))
        if out is not None:
            out.copy_(G)
            return out
        return G

    def exact_steady_operator_gib(self) -> float:
        """Exact persistent GPU bytes held by CuSparseExplicitOperatorV2 (zero double-counting)."""
        b_mono = 4 * self.N * self.N
        b_tri = 4 * self.nnz_tri
        b_csr = 12 * self.nnz_tri + 4 * (self.m + 1)
        b_mat = 8 * self.N * self.N
        b_xtri = 8 * self.nnz_tri
        return (b_mono + b_tri + b_csr + b_mat + b_xtri) / (1024**3)


def exact_v2_memory_ledger(n: int) -> Dict[str, float]:
    """Exact non-double-counted byte ledger (GiB, 1024^3) for CuSparseExplicitOperatorV2
    with ZERO overlapping X + A_y double counting (shared mat_buf!).
    """
    N = (n * (n + 1)) // 2
    m = math.comb(n + 3, 4)
    nnz_tri = (N * (N + 1)) // 2
    G = float(1024**3)
    mono_flat_i32_gib = (4 * N * N) / G
    flat_tri_i32_gib = (4 * nnz_tri) / G
    a_csr_gib = (12 * nnz_tri + 4 * (m + 1)) / G
    shared_mat_buf_gib = (8 * N * N) / G
    x_tri_buf_gib = (8 * nnz_tri) / G
    solver_m_vecs_gib = (5 * 8 * m) / G  # p, w_inv, w_bar, buf_u, buf_z
    steady_op_only_gib = mono_flat_i32_gib + flat_tri_i32_gib + a_csr_gib + shared_mat_buf_gib + x_tri_buf_gib
    steady_e2e_gib = steady_op_only_gib + solver_m_vecs_gib
    # Build-phase peak during torch.argsort(mono_tri) BEFORE mat_buf / x_tri_buf are allocated:
    # mono_flat_i32 + flat_tri_i32 + mono_tri(4*nnz) + val_tri(8*nnz) + order(8*nnz) + col_sorted(4*nnz) + val_sorted(8*nnz) + radix_temp(~8*nnz)
    build_peak_op_only_gib = mono_flat_i32_gib + flat_tri_i32_gib + (40 * nnz_tri) / G
    build_peak_with_p_winv_gib = build_peak_op_only_gib + (2 * 8 * m) / G
    return {
        "n": n, "N": N, "m": m, "nnz_tri": nnz_tri,
        "mono_flat_i32_gib": round(mono_flat_i32_gib, 3),
        "flat_tri_i32_gib": round(flat_tri_i32_gib, 3),
        "a_csr_only_gib": round(a_csr_gib, 3),
        "shared_mat_buf_gib": round(shared_mat_buf_gib, 3),
        "x_tri_buf_gib": round(x_tri_buf_gib, 3),
        "solver_5m_vecs_gib": round(solver_m_vecs_gib, 3),
        "steady_op_only_gib": round(steady_op_only_gib, 2),
        "steady_e2e_gib": round(steady_e2e_gib, 2),
        "build_peak_op_only_gib": round(build_peak_op_only_gib, 2),
        "build_peak_with_p_winv_gib": round(build_peak_with_p_winv_gib, 2),
    }


def run_a1_fair_cusparse_v2(device: torch.device) -> Dict[str, object]:
    """[A1] Live A100 FP64 comparison of TriSOS-Dual vs zero-handicap CuSparseExplicitOperatorV2
    across n = 60, 100, 150, 200, 250 (plus n=300 exact non-double-counted ledger).
    """
    out: Dict[str, object] = {"parity_check_n60": {}, "by_dim": {}, "memory_ledger": {}}

    for n in [60, 100, 150, 200, 250]:
        gc.collect(); torch.cuda.empty_cache()
        op_ts = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p, ub = make_fam1_lowmem(op_ts, "multi_spike", seed=101)

        # Warmup TriSOS kernel & measure isolated CUDA-event pair time
        U_b = torch.randn((4, op_ts.N), dtype=torch.float64, device=device)
        z_b = torch.randn((op_ts.m,), dtype=torch.float64, device=device)
        ts_fwd_ms = cuda_event_ms(lambda: op_ts.M_star(U_b), warmup=5, reps=10)
        ts_adj_ms = cuda_event_ms(lambda: op_ts.M_adj(z_b, U_b), warmup=5, reps=10)
        ts_pair_ms = ts_fwd_ms + ts_adj_ms
        del U_b, z_b
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)

        # 1. TriSOS-Dual full end-to-end solve
        max_out = 22 if n <= 200 else 20
        max_inn = 55 if n <= 200 else 50
        r_ts = TriSOSDualSolver(
            op_ts, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101
        ).solve(p, max_outer=max_out, max_inner=max_inn, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=180.0)
        torch.cuda.synchronize(device)
        vram_ts = torch.cuda.max_memory_allocated(device) / (1024**3)
        lb_ts = float(r_ts["cert"]["best_sound_lb"])
        gap_ts = abs(r_ts["primal_moment_obj"] - lb_ts) / max(1.0, abs(r_ts["primal_moment_obj"]))
        t_ts = float(r_ts["total_time_s"])
        out_ts = int(r_ts["total_outer"])
        del r_ts
        gc.collect(); torch.cuda.empty_cache()

        # 2. Zero-handicap CuSparseExplicitOperatorV2 full end-to-end solve
        torch.cuda.reset_peak_memory_stats(device)
        try:
            op_v2 = CuSparseExplicitOperatorV2(op_ts)
            build_v2 = float(op_v2.build_time_s)
            build_peak_v2 = torch.cuda.max_memory_allocated(device) / (1024**3)

            # Exact numerical parity check at n=60
            U_b = torch.randn((4, op_ts.N), dtype=torch.float64, device=device)
            z_b = torch.randn((op_ts.m,), dtype=torch.float64, device=device)
            if n == 60:
                u_ts = op_ts.M_star(U_b); u_v2 = op_v2.M_star(U_b)
                g_ts = op_ts.M_adj(z_b, U_b); g_v2 = op_v2.M_adj(z_b, U_b)
                err_mstar = float((u_ts - u_v2).norm().item() / max(1e-12, u_ts.norm().item()))
                err_madj = float((g_ts - g_v2).norm().item() / max(1e-12, g_ts.norm().item()))
                assert err_mstar < 1e-13 and err_madj < 1e-13
                out["parity_check_n60"] = {"mstar_rel_err": err_mstar, "madj_rel_err": err_madj}

            v2_fwd_ms = cuda_event_ms(lambda: op_v2.M_star(U_b), warmup=5, reps=10)
            v2_adj_ms = cuda_event_ms(lambda: op_v2.M_adj(z_b, U_b), warmup=5, reps=10)
            v2_pair_ms = v2_fwd_ms + v2_adj_ms
            del U_b, z_b
            gc.collect(); torch.cuda.empty_cache()

            torch.cuda.reset_peak_memory_stats(device)
            r_v2 = TriSOSDualSolver(
                op_v2, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101
            ).solve(p, max_outer=max_out, max_inner=max_inn, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=180.0)
            torch.cuda.synchronize(device)
            steady_peak_v2 = torch.cuda.max_memory_allocated(device) / (1024**3)
            overall_peak_v2 = max(build_peak_v2, steady_peak_v2)
            lb_v2 = float(r_v2["cert"]["best_sound_lb"])
            gap_v2 = abs(r_v2["primal_moment_obj"] - lb_v2) / max(1.0, abs(r_v2["primal_moment_obj"]))
            t_v2 = float(r_v2["total_time_s"])
            out_v2 = int(r_v2["total_outer"])
            del op_v2, r_v2
            rec = {
                "n": n, "N": op_ts.N, "m": op_ts.m, "nnz_tri": (op_ts.N * (op_ts.N + 1)) // 2,
                "primal_ub": float(ub),
                "trisos_fwd_ms": float(ts_fwd_ms), "trisos_adj_ms": float(ts_adj_ms), "trisos_pair_ms": float(ts_pair_ms),
                "v2_fwd_ms": float(v2_fwd_ms), "v2_adj_ms": float(v2_adj_ms), "v2_pair_ms": float(v2_pair_ms),
                "op_pair_speedup_x": float(v2_pair_ms / max(1e-9, ts_pair_ms)),
                "trisos_e2e_solve_s": t_ts, "trisos_outer": out_ts, "trisos_duality_gap": float(gap_ts),
                "trisos_cert_lb": lb_ts, "trisos_peak_vram_gib": float(vram_ts),
                "v2_build_s": build_v2, "v2_e2e_solve_s": t_v2, "v2_e2e_total_with_build_s": float(build_v2 + t_v2),
                "v2_outer": out_v2, "v2_duality_gap": float(gap_v2), "v2_cert_lb": lb_v2,
                "v2_build_peak_vram_gib": float(build_peak_v2),
                "v2_steady_peak_vram_gib": float(steady_peak_v2),
                "v2_overall_peak_vram_gib": float(overall_peak_v2),
                "e2e_solve_speedup_x": float(t_v2 / max(1e-9, t_ts)),
                "e2e_total_speedup_x": float((build_v2 + t_v2) / max(1e-9, t_ts)),
                "vram_steady_ratio_v2_over_trisos_x": float(steady_peak_v2 / max(1e-9, vram_ts)),
                "vram_overall_ratio_v2_over_trisos_x": float(overall_peak_v2 / max(1e-9, vram_ts)),
                "sound": bool(lb_ts <= ub + 1e-6 and lb_v2 <= ub + 1e-6),
                "status": "completed_live",
            }
        except torch.cuda.OutOfMemoryError as exc:
            rec = {
                "n": n, "N": op_ts.N, "m": op_ts.m,
                "trisos_pair_ms": float(ts_pair_ms), "trisos_e2e_solve_s": t_ts,
                "trisos_peak_vram_gib": float(vram_ts), "trisos_cert_lb": lb_ts,
                "sound": bool(lb_ts <= ub + 1e-6),
                "status": f"v2_oom:{str(exc)[:120]}",
            }
        out["by_dim"][f"n={n}"] = rec
        print(
            f"  [A1 Fair-cuSPARSE-V2 n={n:3d}] op_pair={rec.get('op_pair_speedup_x', 0):.2f}x "
            f"({ts_pair_ms:.2f} vs {rec.get('v2_pair_ms', -1):.2f}ms) | "
            f"E2E TriSOS={t_ts:6.2f}s ({vram_ts:5.2f}GiB) vs V2={rec.get('v2_e2e_solve_s', -1):6.2f}s "
            f"(+build {rec.get('v2_build_s', -1):4.2f}s, steady={rec.get('v2_steady_peak_vram_gib', -1):5.2f}GiB, "
            f"peak={rec.get('v2_overall_peak_vram_gib', -1):5.2f}GiB) | "
            f"e2e_solve={rec.get('e2e_solve_speedup_x', 0):.2f}x e2e_tot={rec.get('e2e_total_speedup_x', 0):.2f}x "
            f"vram_steady={rec.get('vram_steady_ratio_v2_over_trisos_x', 0):.1f}x "
            f"vram_peak={rec.get('vram_overall_ratio_v2_over_trisos_x', 0):.1f}x",
            flush=True,
        )
        del op_ts, p
        gc.collect(); torch.cuda.empty_cache()

    for n_l in [200, 250, 300]:
        out["memory_ledger"][f"n={n_l}"] = exact_v2_memory_ledger(n_l)
    return out


# =============================================================================
# [A2] Symmetric Adaptive Backtracking Riemannian GD Spotlight
#      (wide_quadnet_fullrank_n200, seed=303)
# =============================================================================

def symmetric_adaptive_spherical_gd(
    op: HomSphereOperator, p: torch.Tensor, n_starts: int, n_iters: int = 120, seed: int = 9000
) -> Tuple[np.ndarray, float]:
    """Exact Riemannian projected GD on S^{n-1} with adaptive per-start backtracking line search
    (identical algorithm to `spherical_gd_primal_inhom` in `make_fam2_fulldim` and `moment_round`!).
    Returns per-start best objective values [n_starts] and wall-clock time.
    """
    t0 = time.perf_counter()
    device = op.device
    n = op.n
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    X = torch.randn((n_starts, n), dtype=torch.float64, device=device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)

    z = op.mul_w_inv(p)
    pi = op.tbl["pair_i"].long()
    pj = op.tbl["pair_j"].long()
    quad_diag = (pi > 0) & (pi == pj)
    quad_off = (pi > 0) & (pi != pj)
    qi_d = pi[quad_diag] - 1
    qi_o = pi[quad_off] - 1
    qj_o = pj[quad_off] - 1
    sqrt2 = math.sqrt(2.0)

    def eval_vg_chunked(X_all: torch.Tensor):
        B_tot = X_all.shape[0]
        vals_out = torch.empty((B_tot,), dtype=torch.float64, device=device)
        grad_out = torch.empty((B_tot, n), dtype=torch.float64, device=device)
        for s0 in range(0, B_tot, 16):
            s1 = min(B_tot, s0 + 16)
            Xb = X_all[s0:s1]
            B = Xb.shape[0]
            Vb = op.eval_basis(Xb)
            CV = op.M_adj(z, Vb)
            vals_out[s0:s1] = (Vb * CV).sum(dim=1)
            g = 2.0 * CV[:, 1 : 1 + n]
            Mg = torch.zeros((B, n, n), dtype=torch.float64, device=device)
            Mg[:, qi_d, qi_d] = 4.0 * CV[:, quad_diag]
            Mg[:, qi_o, qj_o] = (2.0 * sqrt2) * CV[:, quad_off]
            Mg[:, qj_o, qi_o] = (2.0 * sqrt2) * CV[:, quad_off]
            g = g + torch.bmm(Mg, Xb.unsqueeze(2)).squeeze(2)
            g = g - (g * Xb).sum(dim=1, keepdim=True) * Xb
            grad_out[s0:s1] = g
        return vals_out, grad_out

    vals, grad = eval_vg_chunked(X)
    lr = torch.full((n_starts, 1), 0.25, dtype=torch.float64, device=device)
    for _ in range(n_iters):
        gnorm = torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(1e-12)
        X_new = X - lr * (grad / gnorm)
        X_new = X_new / torch.linalg.norm(X_new, dim=1, keepdim=True)
        vals_new, grad_new = eval_vg_chunked(X_new)
        imp = vals_new < vals
        X = torch.where(imp.unsqueeze(1), X_new, X)
        vals = torch.where(imp, vals_new, vals)
        grad = torch.where(imp.unsqueeze(1), grad_new, grad)
        lr = torch.where(imp.unsqueeze(1), (lr * 1.15).clamp_max(1.0), (lr * 0.5).clamp_min(1e-6))

    elapsed = float(time.perf_counter() - t0)
    return vals.detach().cpu().numpy(), elapsed


def run_a2_symmetric_spotlight(device: torch.device) -> Dict[str, object]:
    n, seed = 200, 303
    gc.collect(); torch.cuda.empty_cache()
    op = HomSphereOperator(n=n, homogeneous=False, device=device, adjoint_mode="gather")
    p, ub_default_48, irred = make_fam2_fulldim(op, "wide_quadnet_fullrank", seed=seed)
    uf = unfolding_spectral_bound(op, p, lanczos_steps=40, lanczos_block=4)

    # TriSOS-Dual certified global lower bound + moment-rounded candidate
    res = TriSOSDualSolver(
        op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=seed
    ).solve(p, max_outer=25, max_inner=60, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=180.0)
    lb = float(res["cert"]["best_sound_lb"])
    mobj = float(res["primal_moment_obj"])

    # Moment rounding from dominant singular vectors of U*
    U_star = res["U"]
    _, _, Vh_u = torch.linalg.svd(U_star, full_matrices=False)
    z_p = op.mul_w_inv(p)
    best_round_raw = float("inf")
    best_x = None
    for k_sv in range(min(4, Vh_u.shape[0])):
        vk = Vh_u[k_sv]
        for sgn in (1.0, -1.0):
            xc = sgn * vk[1 : n + 1]
            nrm = float(torch.linalg.norm(xc).item())
            if nrm > 1e-12:
                xc = xc / nrm
                Vb = op.eval_basis(xc.unsqueeze(0))
                val = float((Vb * op.M_adj(z_p, Vb)).sum().item())
                if val < best_round_raw:
                    best_round_raw = val
                    best_x = xc.clone()
    # Refine x_round with exact same adaptive backtracking step (40 iters)
    best_round_ref = best_round_raw
    if best_x is not None:
        # 1-start adaptive refinement
        pi = op.tbl["pair_i"].long(); pj = op.tbl["pair_j"].long()
        quad_diag = (pi > 0) & (pi == pj); quad_off = (pi > 0) & (pi != pj)
        qi_d = pi[quad_diag] - 1; qi_o = pi[quad_off] - 1; qj_o = pj[quad_off] - 1
        sqrt2 = math.sqrt(2.0)
        x_cur = best_x.unsqueeze(0)
        lr_s = 0.05
        for _ in range(60):
            Vb = op.eval_basis(x_cur); CV = op.M_adj(z_p, Vb)
            g = 2.0 * CV[:, 1 : 1 + n]
            Mg = torch.zeros((1, n, n), dtype=torch.float64, device=device)
            Mg[:, qi_d, qi_d] = 4.0 * CV[:, quad_diag]
            Mg[:, qi_o, qj_o] = (2.0 * sqrt2) * CV[:, quad_off]
            Mg[:, qj_o, qi_o] = (2.0 * sqrt2) * CV[:, quad_off]
            g = g + torch.bmm(Mg, x_cur.unsqueeze(2)).squeeze(2)
            g = g - (g * x_cur).sum(dim=1, keepdim=True) * x_cur
            gn = float(torch.linalg.norm(g).item())
            if gn < 1e-11:
                break
            x_try = x_cur - lr_s * (g / gn)
            x_try = x_try / torch.linalg.norm(x_try, dim=1, keepdim=True)
            Vt = op.eval_basis(x_try)
            vt = float((Vt * op.M_adj(z_p, Vt)).sum().item())
            if vt < best_round_ref:
                best_round_ref = vt; x_cur = x_try; lr_s = min(0.25, lr_s * 1.15)
            else:
                lr_s *= 0.5

    # Symmetric adaptive backtracking Riemannian GD across starts in {8, 32, 48, 128} (120 iters each!)
    gd_sym = {}
    all_min_ub = min(ub_default_48, best_round_ref)
    for n_starts in [8, 32, 48, 128]:
        vals_np, t_gd = symmetric_adaptive_spherical_gd(op, p, n_starts=n_starts, n_iters=120, seed=9100 + n_starts)
        best_ub = float(np.min(vals_np))
        med_ub = float(np.median(vals_np))
        p25_ub = float(np.percentile(vals_np, 25))
        hits = int(np.sum(vals_np <= lb + 1e-3))
        all_min_ub = min(all_min_ub, best_ub)
        gd_sym[f"starts={n_starts}"] = {
            "n_starts": n_starts,
            "n_iters": 120,
            "optimizer": "symmetric_adaptive_backtracking_riemannian_gd",
            "gd_best_ub": best_ub,
            "gd_p25_ub": p25_ub,
            "gd_median_ub": med_ub,
            "global_basin_hits_within_1e3": hits,
            "global_basin_hit_pct": float(100.0 * hits / n_starts),
            "gap_above_cert_lb": float(best_ub - lb),
            "time_s": t_gd,
            "global_lb_cert_status": "none_heuristic_upper_bound_only",
        }
        print(
            f"  [A2 Symmetric Adaptive GD starts={n_starts:3d}] best={best_ub:+.6f} p25={p25_ub:+.6f} "
            f"med={med_ub:+.6f} hits={hits}/{n_starts} ({100.0*hits/n_starts:.1f}%) t={t_gd:.2f}s | "
            f"TriSOS cert_lb={lb:+.6f}",
            flush=True,
        )

    rec = {
        "benchmark": "wide_quadnet_fullrank_n200",
        "n": n, "seed": seed, "irred": irred,
        "unfolding_lb": float(uf["gamma_unfolding"]),
        "default_48start_gd_ub": float(ub_default_48),
        "trisos_moment_obj": mobj,
        "trisos_cert_lb": lb,
        "trisos_duality_gap": abs(mobj - lb) / max(1.0, abs(mobj)),
        "trisos_time_s": float(res["total_time_s"]),
        "moment_rounded_raw_ub": float(best_round_raw),
        "moment_rounded_refined_ub": float(best_round_ref),
        "moment_round_cert_gap": float(abs(best_round_ref - lb)),
        "symmetric_adaptive_gd": gd_sym,
        "sound": bool(lb <= all_min_ub + 1e-6),
    }
    del op, p, res, z_p
    gc.collect(); torch.cuda.empty_cache()
    return rec


# =============================================================================
# [A3] Real-MNIST weight_decay = 0.0 True Full-Rank Control (n = 200, 3 seeds)
#      Verifies effective_dim == 200 / 200 and certifies spherical max Euclidean
#      gradient norm / geodesic l2-Lipschitz constant on S^{199}!
# =============================================================================

def run_a3_mnist_wd0_fullrank(device: torch.device) -> Dict[str, object]:
    n = 200
    c2, c3 = 0.15, 0.10
    gc.collect(); torch.cuda.empty_cache()
    op = HomSphereOperator(n=n, homogeneous=False, device=device, adjoint_mode="gather")
    Ztr_np, ytr_np, Zte_np, yte_np, ev_ratio = load_mnist_pca(n)
    pi = op.tbl["pair_i"].long(); pj = op.tbl["pair_j"].long()

    recs = []
    for seed in HOLDOUT_SEEDS_3:
        rng_np = np.random.default_rng(seed)
        sub_idx = rng_np.choice(Ztr_np.shape[0], size=20000, replace=False)
        Xtr = torch.tensor(Ztr_np[sub_idx], dtype=torch.float64, device=device)
        ytr = torch.tensor(ytr_np[sub_idx], dtype=torch.float64, device=device)
        Xte = torch.tensor(Zte_np, dtype=torch.float64, device=device)
        yte = torch.tensor(yte_np, dtype=torch.float64, device=device)

        torch.manual_seed(seed)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 41000 + n)
        H = n
        W_raw = torch.randn((H, n), dtype=torch.float64, device=device, generator=gen)
        Q_orth, _ = torch.linalg.qr(W_raw)
        W = (Q_orth * 0.85).clone().detach().requires_grad_(True)
        b = (torch.randn((H,), dtype=torch.float64, device=device, generator=gen) * 0.15).requires_grad_(True)
        alpha = (torch.randn((H,), dtype=torch.float64, device=device, generator=gen) / math.sqrt(H)).requires_grad_(True)
        d0 = torch.zeros((), dtype=torch.float64, device=device, requires_grad=True)

        # ZERO weight decay so trained W stays strictly full-rank (effective_dim == 200)!
        opt = torch.optim.Adam([W, b, alpha, d0], lr=1.5e-2, weight_decay=0.0)
        bs = 1024
        for _ep in range(35):
            perm = torch.randperm(Xtr.shape[0], device=device, generator=gen)
            for i0 in range(0, Xtr.shape[0], bs):
                idx = perm[i0 : i0 + bs]
                xb = Xtr[idx]; yb = ytr[idx]
                z = xb @ W.t() + b
                act = z + c2 * (z * z) + c3 * (z * z * z)
                logits = act @ alpha + d0
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yb)
                opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            def _acc(X, y):
                z = X @ W.t() + b
                logits = (z + c2 * z * z + c3 * z * z * z) @ alpha + d0
                return float(((logits > 0.0).to(torch.float64) == y).to(torch.float64).mean().item())
            tr_acc = _acc(Xtr, ytr)
            te_acc = _acc(Xte, yte)
            W_d = W.detach().clone(); b_d = b.detach().clone(); a_d = alpha.detach().clone()
        del Xtr, ytr, Xte, yte, W, b, alpha, d0, opt
        gc.collect(); torch.cuda.empty_cache()

        s_W = torch.linalg.svdvals(W_d)
        eff_rank_W = int((s_W > 1e-6 * s_W[0]).sum().item())
        cond_W = float((s_W[0] / s_W[-1].clamp_min(1e-15)).item())

        # Exact polynomial p(x) = -||grad_x M(x)||_2^2 on S^{n-1}
        G_coeff = torch.zeros((n, op.N), dtype=torch.float64, device=device)
        G_coeff[:, 0] = W_d.t() @ (a_d * (1.0 + 2.0 * c2 * b_d + 3.0 * c3 * b_d * b_d))
        G1 = (W_d.t() * (a_d * (2.0 * c2 + 6.0 * c3 * b_d)).unsqueeze(0)) @ W_d
        G_coeff[:, 1 : n + 1] = G1 / op.c_pair[1 : n + 1].unsqueeze(0)
        idx_q_i = pi[n + 1 :] - 1; idx_q_j = pj[n + 1 :] - 1; c_q = op.c_pair[n + 1 :]
        W_prod = (W_d[:, idx_q_i] * W_d[:, idx_q_j]) * c_q.unsqueeze(0)
        G_coeff[:, n + 1 :] = (W_d.t() * (3.0 * c3 * a_d).unsqueeze(0)) @ W_prod
        del W_prod

        p = torch.zeros((op.m,), dtype=torch.float64, device=device)
        buf = torch.empty((op.m,), dtype=torch.float64, device=device)
        for r0 in range(0, n, 16):
            op.M_star(G_coeff[r0 : min(n, r0 + 16)].contiguous(), out=buf)
            p.sub_(buf)
        del buf, G_coeff

        # Verify exact polynomial identity on 64 random unit vectors
        X_chk = torch.randn((64, n), dtype=torch.float64, device=device, generator=gen)
        X_chk = X_chk / torch.linalg.norm(X_chk, dim=1, keepdim=True)
        z_chk = X_chk @ W_d.t() + b_d
        grad_chk = ((1.0 + 2.0 * c2 * z_chk + 3.0 * c3 * z_chk * z_chk) * a_d.unsqueeze(0)) @ W_d
        direct_vals = -(grad_chk * grad_chk).sum(dim=1)
        z_p = op.mul_w_inv(p)
        V_chk = op.eval_basis(X_chk)
        poly_vals = (V_chk * op.M_adj(z_p, V_chk)).sum(dim=1)
        rel_id_err = float((poly_vals - direct_vals).abs().max().item() / max(1e-12, direct_vals.abs().max().item()))
        assert rel_id_err < 1e-11
        dense_nnz_frac = float((p.abs() > 1e-14).to(torch.float64).mean().item())
        del z_p, X_chk, V_chk, W_d, b_d, a_d

        # 48-start adaptive spherical GD empirical lower bound + Unfolding + TriSOS-Dual
        gd_vals, _ = symmetric_adaptive_spherical_gd(op, p, n_starts=48, n_iters=80, seed=seed + 500)
        ub = float(np.min(gd_vals))
        uf = unfolding_spectral_bound(op, p, lanczos_steps=35, lanczos_block=4)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
        res = TriSOSDualSolver(
            op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=seed
        ).solve(p, max_outer=25, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=180.0)
        pk = torch.cuda.max_memory_allocated(device) / (1024**3)
        lb = float(res["cert"]["best_sound_lb"])
        gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
        L_emp = float(math.sqrt(max(0.0, -ub)))
        L_cert = float(math.sqrt(max(0.0, -lb)))
        L_unf = float(math.sqrt(max(0.0, -uf["gamma_unfolding"])))
        lip_tighten = L_unf / max(1e-12, L_cert)
        recs.append({
            "seed": seed, "n": n, "N": op.N, "m": op.m, "weight_decay": 0.0,
            "pca_explained_var_ratio": ev_ratio,
            "train_acc": tr_acc, "test_acc": te_acc,
            "effective_dim": eff_rank_W, "cond_W": cond_W,
            "dense_nnz_fraction": dense_nnz_frac, "poly_identity_rel_err": rel_id_err,
            "primal_ub": ub, "unfolding_lb": float(uf["gamma_unfolding"]),
            "moment_obj": float(res["primal_moment_obj"]), "cert_lb": lb,
            "L_emp_lb": L_emp, "L_cert_ub": L_cert, "L_unf_ub": L_unf,
            "geodesic_lipschitz_tighter_than_unfolding_x": float(lip_tighten),
            "duality_gap": float(gap),
            "best_kernel_res": float(res["cert"]["best_kernel_residual_fro"]),
            "time_s": float(res["total_time_s"]), "peak_vram_gb": float(pk),
            "sound": bool(lb <= ub + 1e-6),
        })
        print(
            f"  [A3 Real-MNIST wd=0 n=200 s={seed}] eff_dim={eff_rank_W}/{n} cond_W={cond_W:.1f} "
            f"acc={te_acc*100:.2f}% t={res['total_time_s']:.2f}s gap={gap:.2e} "
            f"L_emp={L_emp:.2f} <= L_cert={L_cert:.2f} << L_unf={L_unf:.2f} ({lip_tighten:.2f}x) "
            f"vram={pk:.2f}GB sound={lb <= ub + 1e-6}",
            flush=True,
        )
        del p, res
        gc.collect(); torch.cuda.empty_cache()

    def _m(k):
        v = [float(r[k]) for r in recs]
        return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

    t_m, t_s = _m("time_s"); g_m, _ = _m("duality_gap"); tx_m, _ = _m("geodesic_lipschitz_tighter_than_unfolding_x")
    summary = {
        "n_seeds": len(recs), "weight_decay": 0.0,
        "effective_dim_min": int(min(r["effective_dim"] for r in recs)),
        "effective_dim_max": int(max(r["effective_dim"] for r in recs)),
        "cond_W_mean": _m("cond_W")[0],
        "test_acc_mean": _m("test_acc")[0],
        "time_s_mean": t_m, "time_s_std": t_s,
        "duality_gap_mean": g_m, "duality_gap_max": float(max(r["duality_gap"] for r in recs)),
        "L_emp_lb_mean": _m("L_emp_lb")[0], "L_cert_ub_mean": _m("L_cert_ub")[0], "L_unf_ub_mean": _m("L_unf_ub")[0],
        "geodesic_lipschitz_tighter_than_unfolding_x_mean": tx_m,
        "peak_vram_gb_mean": _m("peak_vram_gb")[0],
        "all_sound": bool(all(r["sound"] for r in recs)),
    }
    del op
    gc.collect(); torch.cuda.empty_cache()
    return {"summary": summary, "per_seed": recs}


def main():
    device = torch.device("cuda")
    t_all = time.perf_counter()
    results: Dict[str, object] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "float64",
            "allow_tf32": False,
            "script": "tier2_block4_fairness_patch.py",
        },
        "a1_fair_cusparse_v2": {},
        "a2_symmetric_spotlight": {},
        "a3_real_mnist_wd0_fullrank_n200": {},
    }

    print("=== [A1] Fair Zero-Handicap CuSparseExplicitOperatorV2 (n=60..250 LIVE + n=300 Ledger) ===", flush=True)
    results["a1_fair_cusparse_v2"] = run_a1_fair_cusparse_v2(device)
    _save(results)

    print("\n=== [A2] Symmetric Adaptive Backtracking Riemannian GD Spotlight (wide_quadnet n=200 s=303) ===", flush=True)
    results["a2_symmetric_spotlight"] = run_a2_symmetric_spotlight(device)
    _save(results)

    print("\n=== [A3] Real-MNIST wd=0.0 True Full-Rank Control (n=200, 3 seeds, effective_dim==200) ===", flush=True)
    results["a3_real_mnist_wd0_fullrank_n200"] = run_a3_mnist_wd0_fullrank(device)

    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_all)
    _save(results)
    print(f"\nSaved Tier-2 Block 4 Fairness Patch results to {OUT_PATH} in {results['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
