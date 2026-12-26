"""
AR103-09 (BasePoly-GPU) — Part 1 Core Engine (Post External Review #68 Patches):
- [P0-1] True QDSFM (p=2 squared Lovasz energy) with Single-Sort Exact Semismooth
  Newton-PAVA CUDA kernels (4-tier CSR, zero re-sorting, exact FP64 certificates),
  plus cancellation-free p=1 (Proximal-DSFM / l1-TV) & Discrete DSFM certificates.
- [P0-2] All matched GPU steelmen using the identical CSR kernels (G12 fair):
  * BasePoly-GPU Inc-rHPDHG (alpha in {0, 0.5}; never scales sigma_r by w_r)
  * PC'11 PlainPDHG (sigma0=1 and sigma0=10)
  * Over-Relaxed ADMM (omega=1.5, Boyd residual balancing)
  * Veto-1A (Unpreconditioned rHPDHG)
  * Dual-BT-FISTA + O'Donoghue-Candes restart (adaptive local Lipschitz backtracking)
  * Dual-FISTA (FixedL + O'Donoghue-Candes restart)
  * Dual-BB-SPG (Alternating Barzilai-Borwein + Non-Monotone GLL line search)
- Compiled Numba CPU baselines:
  * CPU Seq-RCDM / QDSFM (p=2 Newton-PAVA & p=1 PAVA, Li & Milenkovic 1803.03851 / 1902.10132)
  * CPU Hypergraph PageRank Primal-Dual Mirror Descent (ameranis24a, ICML 2024)
  * CPU VBK + Dinic Max-Flow (2001.02817, scipy.sparse.csgraph.maximum_flow)
"""

from __future__ import annotations

import ctypes
import math
import time
from typing import Dict, List, Optional, Tuple

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_flow
import torch

from basepoly_gpu import (
    BasePolyLib,
    CUT_LOG_ASYM,
    CUT_SQRT_ASYM,
    CUT_SQRT_SYM,
    CUT_UNIT,
    CSRHypergraph,
    _cut_delta_cpu,
    _factor_weights_gpu,
    _ptr,
    cpu_pava_desc_numba,
)


# ============================================================================
# Bind Single-Sort Newton-PAVA CUDA Kernels to BasePolyLib
# ============================================================================

def _bind_newton_pava(lib_obj: BasePolyLib) -> None:
    if getattr(lib_obj, "_newton_bound", False):
        return
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    csz = ctypes.c_size_t
    sig123 = [ci, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp, vp, vp]
    for name in [
        "launch_newton_pava_tier1_f64",
        "launch_newton_pava_tier2_f64",
        "launch_newton_pava_tier3a_f64",
        "launch_newton_pava_tier3b_f64",
        "launch_newton_pava_tier3_f64",
        "launch_newton_pava_tier1_f32",
        "launch_newton_pava_tier2_f32",
        "launch_newton_pava_tier3a_f32",
        "launch_newton_pava_tier3b_f32",
        "launch_newton_pava_tier3_f32",
    ]:
        fn = getattr(lib_obj.lib, name)
        fn.argtypes = sig123
        fn.restype = None

    sig4 = [
        ci, ci64, ci64, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, ci,
        vp, vp, vp, csz,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    for name4 in ["launch_newton_pava_tier4_f64", "launch_newton_pava_tier4_f32"]:
        fn4 = getattr(lib_obj.lib, name4)
        fn4.argtypes = sig4
        fn4.restype = None
    lib_obj._newton_bound = True


def newton_pava_prox_gpu(
    hg: CSRHypergraph,
    y_in: torch.Tensor,
    alpha_r: torch.Tensor,
    y_out: Optional[torch.Tensor] = None,
    t_out: Optional[torch.Tensor] = None,
    x_bar: Optional[torch.Tensor] = None,
    a_y: Optional[torch.Tensor] = None,
    a_x: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-sort exact semismooth Newton-PAVA for True QDSFM (p=2):
       min_{t>=0, y in t B(f_r)} 0.5*||y - v||^2 + (1/(2*alpha_r))*t^2
       where v = a_y*y_in + a_x*K x_bar, alpha_r = w_r / sigma_r.
    Supports native FP64 (exact certificates) and pure FP32 (warm-start).
    """
    assert hg.dtype in (torch.float64, torch.float32), "Newton-PAVA supports float64 and float32"
    is_f64 = (hg.dtype == torch.float64)
    suf = "f64" if is_f64 else "f32"
    eb = 8 if is_f64 else 4
    _bind_newton_pava(hg.lib)
    if y_out is None:
        y_out = torch.empty_like(y_in)
    if t_out is None:
        t_out = torch.empty(hg.R, dtype=hg.dtype, device=hg.device)

    stream = hg._stream()

    def sptr(t: Optional[torch.Tensor], off: int, elem_b: int = eb) -> ctypes.c_void_p:
        if t is None:
            return ctypes.c_void_p(0)
        return ctypes.c_void_p(t.data_ptr() + off * elem_b)

    if hg.n_t1 > 0:
        getattr(hg.lib.lib, f"launch_newton_pava_tier1_{suf}")(
            hg.n_t1, _ptr(hg.ptr), _ptr(hg.node_idx),
            _ptr(y_in), _ptr(x_bar), _ptr(a_y), _ptr(a_x),
            _ptr(alpha_r), _ptr(hg.delta_csr), hg.cut_type,
            _ptr(y_out), _ptr(t_out), stream,
        )
    if hg.n_t2 > 0:
        getattr(hg.lib.lib, f"launch_newton_pava_tier2_{suf}")(
            hg.n_t2, sptr(hg.ptr, hg.off2, 8), _ptr(hg.node_idx),
            _ptr(y_in), _ptr(x_bar), sptr(a_y, hg.off2), sptr(a_x, hg.off2),
            sptr(alpha_r, hg.off2), _ptr(hg.delta_csr), hg.cut_type,
            _ptr(y_out), sptr(t_out, hg.off2), stream,
        )
    if hg.n_t3a > 0:
        getattr(hg.lib.lib, f"launch_newton_pava_tier3a_{suf}")(
            hg.n_t3a, sptr(hg.ptr, hg.off3a, 8), _ptr(hg.node_idx),
            _ptr(y_in), _ptr(x_bar), sptr(a_y, hg.off3a), sptr(a_x, hg.off3a),
            sptr(alpha_r, hg.off3a), _ptr(hg.delta_csr), hg.cut_type,
            _ptr(y_out), sptr(t_out, hg.off3a), stream,
        )
    if hg.n_t3b > 0:
        getattr(hg.lib.lib, f"launch_newton_pava_tier3b_{suf}")(
            hg.n_t3b, sptr(hg.ptr, hg.off3b, 8), _ptr(hg.node_idx),
            _ptr(y_in), _ptr(x_bar), sptr(a_y, hg.off3b), sptr(a_x, hg.off3b),
            sptr(alpha_r, hg.off3b), _ptr(hg.delta_csr), hg.cut_type,
            _ptr(y_out), sptr(t_out, hg.off3b), stream,
        )
    if hg.n_t4 > 0:
        if not hasattr(hg, "t4_scratch_sd") or hg.t4_scratch_sd.dtype != hg.dtype:
            hg.t4_scratch_sd = torch.empty(hg.nnz_t4, dtype=hg.dtype, device=hg.device)
        getattr(hg.lib.lib, f"launch_newton_pava_tier4_{suf}")(
            hg.n_t4, hg.nnz_t4, hg.base_offset_t4,
            _ptr(hg.ptr), sptr(hg.ptr, hg.off4, 8), _ptr(hg.rel_offsets_t4),
            _ptr(hg.edge_of_elem_t4), _ptr(hg.node_idx),
            _ptr(y_in), _ptr(x_bar), _ptr(a_y), _ptr(a_x),
            sptr(alpha_r, hg.off4), _ptr(hg.delta_csr), hg.cut_type,
            _ptr(y_out), sptr(t_out, hg.off4),
            _ptr(hg.t4_d_temp), hg.t4_temp_bytes,
            _ptr(hg.t4_keys_in), _ptr(hg.t4_keys_out),
            _ptr(hg.t4_idxs_in), _ptr(hg.t4_idxs_out),
            _ptr(hg.t4_scratch_sum), _ptr(hg.t4_scratch_sd), _ptr(hg.t4_scratch_cnt),
            _ptr(hg.t4_scratch_next), _ptr(hg.t4_x_pava), stream,
        )
    return y_out, t_out


# ============================================================================
# Cancellation-Free Exact Certificates for True QDSFM (p=2) & l1-TV (p=1)
# ============================================================================

def lovasz_per_edge_unit_f64(hg: CSRHypergraph, x_f64: torch.Tensor) -> torch.Tensor:
    """Per-edge unit-weight Lovasz extension hat_f_r(x_{S_r}) (ignoring hg.weights)."""
    hg.lib.lib.launch_lovasz_tiers_v2_f64(
        hg.n_t1, hg.n_t2, hg.n_t3a, hg.n_t3b, hg.n_t4, hg.nnz_t4, hg.base_offset_t4,
        _ptr(hg.ptr), _ptr(hg.rel_offsets_t4), _ptr(hg.node_idx),
        _ptr(x_f64), ctypes.c_void_p(0), ctypes.c_void_p(0), _ptr(hg.delta_csr),
        hg.cut_type, _ptr(hg._lovasz_buf),
        _ptr(hg.t4_d_temp), hg.t4_temp_bytes, _ptr(hg.t4_keys_in), _ptr(hg.t4_keys_out),
        hg._stream(),
    )
    return hg._lovasz_buf


def certificate_p2_qdsfm(
    hg: CSRHypergraph,
    x: torch.Tensor,
    y: torch.Tensor,
    t_r: torch.Tensor,
    a: torch.Tensor,
    W_node: torch.Tensor,
    w_edge: torch.Tensor,
    kty: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Exact cancellation-free FP64 certificate for True QDSFM (p=2):
       P(x) = 0.5*||x - a||_W^2 + 0.5*sum_r w_r [hat_f_r(x_{S_r})]_+^2
       D(y,t) = <a, K^T y> - 0.5*||K^T y||_{W^-1}^2 - sum_r t_r^2 / (2*w_r)
       Gap(x, y, t) = 0.5*||x - a + W^-1 K^T y||_W^2 + sum_r (0.5*w_r*[hat_f_r]_+^2 + t_r^2/(2*w_r) - <x_{S_r}, y_r>) >= 0
    """
    if kty is None:
        kty = hg.kt_mul(y)
    inv_W = 1.0 / W_node
    x_hat = a - inv_W * kty

    # Dual objective D(y, t)
    quad_dual = 0.5 * float(torch.dot(kty * kty, inv_W).item())
    lin_dual = float(torch.dot(a, kty).item())
    conj_dual = 0.5 * float(torch.dot(t_r * t_r, 1.0 / w_edge).item())
    dual_obj = lin_dual - quad_dual - conj_dual

    # Direct primal P(x)
    lov_x = lovasz_per_edge_unit_f64(hg, x).clamp_min(0.0)
    pen_x = 0.5 * float(torch.dot(w_edge, lov_x * lov_x).item())
    r_x = x - a + inv_W * kty
    gap_direct = max(
        0.0,
        0.5 * float(torch.dot(r_x * r_x, W_node).item()) + pen_x + conj_dual - float(torch.dot(x, kty).item()),
    )

    # Recovered primal P(x_hat) (first term identically zero => cancellation-free!)
    lov_xh = lovasz_per_edge_unit_f64(hg, x_hat).clamp_min(0.0)
    pen_xh = 0.5 * float(torch.dot(w_edge, lov_xh * lov_xh).item())
    gap_rec = max(0.0, pen_xh + conj_dual - float(torch.dot(x_hat, kty).item()))

    best_gap = min(gap_direct, gap_rec)
    primal_obj = dual_obj + best_gap
    scale = max(1.0, abs(dual_obj), abs(primal_obj))
    return {
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "abs_gap": best_gap,
        "rel_gap": best_gap / scale,
        "gap_direct": gap_direct,
        "gap_rec": gap_rec,
    }


def certificate_p1_tv(
    hg: CSRHypergraph,
    x: torch.Tensor,
    y: torch.Tensor,
    c: torch.Tensor,
    kty: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Exact cancellation-free FP64 certificate for Proximal-DSFM / l1-TV (p=1):
       G_{p=1}(x, y) = 0.5*||x + c + K^T y||^2 + sum_r (hat_f_r(x_{S_r}) - <x_{S_r}, y_r>) >= 0
    """
    if kty is None:
        kty = hg.kt_mul(y)
    x_hat = -(c + kty)
    dual_obj = -0.5 * float(torch.dot(x_hat, x_hat).item())

    lov_x = hg.lovasz_eval_f64(x)
    r_x = x + c + kty
    gap_direct = max(0.0, 0.5 * float(torch.dot(r_x, r_x).item()) + lov_x - float(torch.dot(x, kty).item()))

    lov_xh = hg.lovasz_eval_f64(x_hat)
    gap_rec = max(0.0, lov_xh - float(torch.dot(x_hat, kty).item()))

    best_gap = min(gap_direct, gap_rec)
    primal_obj = dual_obj + best_gap
    scale = max(1.0, abs(dual_obj), abs(primal_obj))
    return {
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "abs_gap": best_gap,
        "rel_gap": best_gap / scale,
        "gap_direct": gap_direct,
        "gap_rec": gap_rec,
    }


# ============================================================================
# Unified GPU Solvers for True QDSFM (p=2) AND Proximal-DSFM / l1-TV (p=1)
# ============================================================================

def solve_pdhg_unified(
    hg: CSRHypergraph,
    p: int,                             # 2 (True QDSFM) or 1 (l1-TV)
    a: torch.Tensor,                    # For p=2: target a in 0.5*||x-a||_W^2; for p=1: a = -c
    W_node: Optional[torch.Tensor] = None,
    w_edge: Optional[torch.Tensor] = None,
    precond: str = "isometry",          # "isometry" or "unprecond"
    alpha_k: float = 0.0,               # 0.0 or 0.5 (sigma_r = sigma0 * k_r^{-alpha_k}; NEVER w_r!)
    use_halpern: bool = True,
    use_restart: bool = True,
    use_adaptive_sigma: bool = True,
    reflection_rho: float = 1.8,
    sigma0_init: Optional[float] = None,
    eta: float = 0.99,
    max_iters: int = 4000,
    tol_gap: float = 1e-8,
    tol_rel_gap: Optional[float] = None,
    check_every: int = 25,
    time_limit_s: float = 15.0,
    x_init: Optional[torch.Tensor] = None,
    y_init: Optional[torch.Tensor] = None,
    fp32_rel_res_tol: float = 2e-3,
) -> Dict:
    """Covers BasePoly-GPU Inc-rHPDHG (alpha in {0, 0.5}), PC'11 PlainPDHG (sigma0=1,10), and Veto-1A.
    Supports native FP64 (exact gap certification) and pure FP32 warm-start mode.
    """
    device = hg.device
    dtype = hg.dtype
    is_f64 = (dtype == torch.float64)
    N, R, nnz = hg.N, hg.R, hg.nnz
    if W_node is None:
        W_node = torch.ones(N, dtype=dtype, device=device)
    if w_edge is None:
        w_edge = hg.weights if hg.weights is not None else torch.ones(R, dtype=dtype, device=device)
    c_p1 = -a  # for p=1: 0.5*||x + c||^2

    if precond == "isometry":
        w_fac = torch.ones(R, dtype=dtype, device=device) if alpha_k == 0.0 else hg.sizes.clamp_min(1.0).pow(-alpha_k)
        w_elem = w_fac[hg.edge_of_elem]
        d_x = hg.kt_mul(w_elem).clamp_min(1e-12)
        d_y_inv = 1.0 / w_fac
    else:
        w_fac = torch.ones(R, dtype=dtype, device=device)
        d_x = torch.full((N,), float(max(hg.d_max, 1)), dtype=dtype, device=device)
        d_y_inv = torch.ones(R, dtype=dtype, device=device)

    if sigma0_init is None:
        if use_adaptive_sigma:
            # Scale-invariant init: balance tau_med * W_med ~ 1 => sigma0 ~ W_med / d_med
            d_med = float(torch.median(d_x).item())
            W_med = float(torch.median(W_node).item())
            w_med = float(torch.median(w_edge).item())
            if p == 2:
                sigma0 = max(1e-4, min(1e4, math.sqrt(W_med * w_med / max(1.0, d_med))))
            else:
                sigma0 = 1.0 / max(1.0, math.sqrt(d_med))
        else:
            sigma0 = 1.0
    else:
        sigma0 = float(sigma0_init)

    sigma_vec = sigma0 * w_fac
    tau_vec = eta / (sigma0 * d_x)
    alpha_prox = w_edge / sigma_vec if p == 2 else None

    x = x_init.to(device=device, dtype=dtype).clone() if x_init is not None else (a.clone() if p == 2 else torch.zeros(N, dtype=dtype, device=device))
    if y_init is not None:
        y = y_init.to(device=device, dtype=dtype).clone()
    else:
        y = torch.zeros(nnz, dtype=dtype, device=device)
        if p == 1:
            y = hg.project(y)
    t_r = torch.zeros(R, dtype=dtype, device=device)

    x_anchor = x.clone()
    y_anchor = y.clone()
    x_next = torch.empty_like(x)
    y_next = torch.empty_like(y)
    kty = torch.empty(N, dtype=dtype, device=device)
    Wa = W_node * a

    inner_t = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    fp_res0 = None
    restarts = 0
    history = []

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    cert = None
    best_gap = float("inf")
    best_rel_gap = float("inf")
    best_x = None
    best_y = None
    best_t = None
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        hg.kt_mul(y, out=kty)

        # Exact primal proximal step: min 0.5*W*(x-a)^2 + <x, kty> + 1/(2*tau)*(x - x_old)^2
        x_next = (x + tau_vec * (Wa - kty)) / (1.0 + tau_vec * W_node)
        x_bar = 2.0 * x_next - x

        # Fused dual proximal step
        if p == 2:
            newton_pava_prox_gpu(hg, y, alpha_prox, y_out=y_next, t_out=t_r, x_bar=x_bar, a_x=sigma_vec)
        else:
            hg.project(y, y_out=y_next, x_bar=x_bar, a_x=sigma_vec)

        fp_res = 0.0
        if (it % check_every == 0 or it == max_iters) and use_halpern and use_restart:
            dx = x_next - x
            dy = y_next - y
            fp_x = float(torch.dot(dx * dx, 1.0 / tau_vec).item())
            fp_y = float(torch.dot(dy * dy, d_y_inv[hg.edge_of_elem] / sigma0).item())
            fp_res = math.sqrt(max(fp_x + fp_y, 0.0))

        if use_halpern:
            inner_t += 1
            wt_anch = 1.0 / (inner_t + 1.0)
            wt_ref = 1.0 - wt_anch
            c_v = 0.0 if reflection_rho == 1.0 else wt_ref * (1.0 - reflection_rho)
            c_vn = wt_ref * reflection_rho
            stream = hg._stream()
            fn_h = hg.lib.lib.launch_halpern_update_f64 if is_f64 else hg.lib.lib.launch_halpern_update_f32
            fn_h(N, _ptr(x), _ptr(x_next), _ptr(x_anchor), c_v, c_vn, wt_anch, stream)
            fn_h(nnz, _ptr(y), _ptr(y_next), _ptr(y_anchor), c_v, c_vn, wt_anch, stream)
        else:
            x, x_next = x_next, x
            y, y_next = y_next, y

        if it % check_every == 0 or it == max_iters:
            y_feas = y_next if use_halpern else y
            x_cur = x_next if use_halpern else x
            if is_f64:
                if p == 2:
                    cert = certificate_p2_qdsfm(hg, x_cur, y_feas, t_r, a, W_node, w_edge)
                else:
                    cert = certificate_p1_tv(hg, x_cur, y_feas, c_p1)
                cur_gap = cert["abs_gap"]
                cur_rel = cert["rel_gap"]
                if cur_gap < best_gap:
                    best_gap = cur_gap
                    best_rel_gap = cur_rel
                    best_x = x_cur.clone()
                    best_y = y_feas.clone()
                    best_t = t_r.clone()

                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t_start
                history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "sigma0": sigma0})

                if cur_gap <= tol_gap or (tol_rel_gap is not None and cur_rel <= tol_rel_gap):
                    converged = True
                    break
                if elapsed >= time_limit_s:
                    break
            else:
                # Pure FP32 warm-start mode: stop on relative fixed-point residual (zero FP64 overhead)
                if fp_res0 is None and fp_res > 0.0:
                    fp_res0 = fp_res
                rel_fp = (fp_res / fp_res0) if (fp_res0 and fp_res0 > 0.0) else 1.0
                best_x = x_cur
                best_y = y_feas
                best_t = t_r
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t_start
                history.append({"iter": it, "time_s": elapsed, "fp_res": fp_res, "rel_fp_res": rel_fp, "sigma0": sigma0})
                if rel_fp <= fp32_rel_res_tol or elapsed >= time_limit_s:
                    converged = (rel_fp <= fp32_rel_res_tol)
                    break

            if use_halpern and use_restart:
                if r_anchor == float("inf"):
                    r_anchor = fp_res
                need_restart = (
                    (fp_res <= 0.2 * r_anchor)
                    or (fp_res <= 0.8 * r_anchor and fp_res > r_prev)
                    or (inner_t >= max(50, int(0.36 * it)))
                )
                r_prev = fp_res
                if need_restart and inner_t >= check_every:
                    if use_adaptive_sigma:
                        dx_a = x_cur - x_anchor
                        dy_a = y_feas - y_anchor
                        nx = math.sqrt(max(float(torch.dot(dx_a * dx_a, d_x).item()), 0.0))
                        ny = math.sqrt(max(float(torch.dot(dy_a * dy_a, d_y_inv[hg.edge_of_elem]).item()), 0.0))
                        if nx > 1e-14 and ny > 1e-14:
                            sig_star = ny / nx
                            sigma0 = math.exp(0.5 * math.log(sigma0) + 0.5 * math.log(sig_star))
                            sigma0 = min(max(sigma0, 1e-5), 1e5)
                            sigma_vec = sigma0 * w_fac
                            tau_vec = eta / (sigma0 * d_x)
                            if p == 2:
                                alpha_prox = w_edge / sigma_vec
                    x_anchor.copy_(x_cur)
                    y_anchor.copy_(y_feas)
                    x.copy_(x_cur)
                    y.copy_(y_feas)
                    inner_t = 0
                    r_anchor = float("inf")
                    r_prev = float("inf")
                    restarts += 1

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_start
    return {
        "converged": converged,
        "iters": iters_done,
        "time_s": total_time,
        "restarts": restarts,
        "final_sigma0": sigma0,
        "best_gap": best_gap,
        "best_rel_gap": best_rel_gap,
        "cert": cert,
        "x": best_x if best_x is not None else x,
        "y": best_y if best_y is not None else y,
        "t_r": best_t if best_t is not None else t_r,
        "history": history,
    }


def solve_overrelaxed_admm(
    hg: CSRHypergraph,
    p: int,
    a: torch.Tensor,
    W_node: Optional[torch.Tensor] = None,
    w_edge: Optional[torch.Tensor] = None,
    omega: float = 1.5,
    rho_init: Optional[float] = None,
    adaptive_rho: bool = True,
    max_iters: int = 4000,
    tol_gap: float = 1e-8,
    tol_rel_gap: Optional[float] = None,
    check_every: int = 25,
    time_limit_s: float = 15.0,
    z_init: Optional[torch.Tensor] = None,
    u_init: Optional[torch.Tensor] = None,
    fp32_rel_res_tol: float = 2e-3,
) -> Dict:
    """Over-Relaxed Consensus ADMM (omega=1.5, Boyd residual balancing) on identical CSR kernels!
    Splits 0.5*||x - a||_W^2 + sum_r phi_r(z_r) s.t. z = K x:
      x^{k+1} = (W a + rho * K^T (z^k + u^k)) / (W + rho * deg)
      x_hat = omega * K x^{k+1} + (1 - omega) * z^k
      y^{k+1}, t^{k+1} = prox_{rho * phi^*}(rho * (x_hat - u^k))
      z^{k+1} = (x_hat - u^k) - (1/rho) * y^{k+1}
      u^{k+1} = -(1/rho) * y^{k+1}
    """
    device = hg.device
    dtype = hg.dtype
    is_f64 = (dtype == torch.float64)
    N, R, nnz = hg.N, hg.R, hg.nnz
    if W_node is None:
        W_node = torch.ones(N, dtype=dtype, device=device)
    if w_edge is None:
        w_edge = hg.weights if hg.weights is not None else torch.ones(R, dtype=dtype, device=device)
    c_p1 = -a
    Wa = W_node * a

    if rho_init is None:
        W_med = float(torch.median(W_node).item())
        d_med = float(torch.median(hg.deg.clamp_min(1.0)).item())
        rho = max(1e-3, min(1e3, W_med / max(1.0, math.sqrt(d_med))))
    else:
        rho = float(rho_init)

    rho_vec = torch.full((R,), rho, dtype=dtype, device=device)
    alpha_prox = w_edge / rho_vec if p == 2 else None

    z = z_init.to(device=device, dtype=dtype).clone() if z_init is not None else (a[hg.node_idx].clone() if p == 2 else torch.zeros(nnz, dtype=dtype, device=device))
    u = u_init.to(device=device, dtype=dtype).clone() if u_init is not None else torch.zeros(nnz, dtype=dtype, device=device)
    zu = (z + u).clone()
    q_buf = torch.empty(nnz, dtype=dtype, device=device)
    v_buf = torch.empty(nnz, dtype=dtype, device=device)
    y = torch.zeros(nnz, dtype=dtype, device=device)
    t_r = torch.zeros(R, dtype=dtype, device=device)
    z_prev = torch.empty_like(z)
    kt_zu = torch.empty(N, dtype=dtype, device=device)
    kt_dz = torch.empty(N, dtype=dtype, device=device)

    history = []
    rho_updates = 0
    res0 = None
    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    cert = None
    best_gap = float("inf")
    best_rel_gap = float("inf")
    best_x, best_y = None, None
    converged = False
    iters_done = 0

    fn_ap = hg.lib.lib.launch_admm_prep_f64 if is_f64 else hg.lib.lib.launch_admm_prep_f32
    fn_az = hg.lib.lib.launch_admm_post_zu_f64 if is_f64 else hg.lib.lib.launch_admm_post_zu_f32

    for it in range(1, max_iters + 1):
        iters_done = it
        is_check = (it % check_every == 0 or it == max_iters)
        if is_check and (adaptive_rho or not is_f64):
            z_prev.copy_(z)

        hg.kt_mul(zu, out=kt_zu)
        x = (Wa + rho * kt_zu) / (W_node + rho * hg.deg)

        stream = hg._stream()
        fn_ap(
            nnz, _ptr(hg.node_idx), _ptr(x), _ptr(z), _ptr(u),
            omega, rho, _ptr(q_buf), _ptr(v_buf), stream,
        )

        if p == 2:
            newton_pava_prox_gpu(hg, v_buf, alpha_prox, y_out=y, t_out=t_r)
        else:
            hg.project(v_buf, y_out=y)

        fn_az(
            nnz, _ptr(q_buf), _ptr(y), 1.0 / rho,
            _ptr(z), _ptr(u), _ptr(zu), stream,
        )

        if is_check:
            if is_f64:
                if p == 2:
                    cert = certificate_p2_qdsfm(hg, x, y, t_r, a, W_node, w_edge)
                else:
                    cert = certificate_p1_tv(hg, x, y, c_p1)
                cur_gap = cert["abs_gap"]
                cur_rel = cert["rel_gap"]
                if cur_gap < best_gap:
                    best_gap = cur_gap
                    best_rel_gap = cur_rel
                    best_x = x.clone()
                    if best_y is None:
                        best_y = y.clone()
                    else:
                        best_y.copy_(y)

                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t_start
                history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "rho": rho})

                if cur_gap <= tol_gap or (tol_rel_gap is not None and cur_rel <= tol_rel_gap):
                    converged = True
                    break
                if elapsed >= time_limit_s:
                    break
            else:
                r_p = float(torch.norm(x[hg.node_idx] - z).item())
                hg.kt_mul(z - z_prev, out=kt_dz)
                r_d = float(rho * torch.norm(kt_dz).item())
                cur_res = math.sqrt(r_p * r_p + r_d * r_d)
                if res0 is None and cur_res > 0.0:
                    res0 = cur_res
                rel_r = (cur_res / res0) if (res0 and res0 > 0.0) else 1.0
                best_x = x
                best_y = y
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t_start
                history.append({"iter": it, "time_s": elapsed, "rel_res": rel_r, "rho": rho})
                if rel_r <= fp32_rel_res_tol or elapsed >= time_limit_s:
                    converged = (rel_r <= fp32_rel_res_tol)
                    break

            # Exact Boyd et al. (2011) consensus primal-dual residual balancing:
            # Constraint z - K x = 0 => r_p = ||K x - z||_2, r_d = rho * ||K^T (z - z_prev)||_2!
            if adaptive_rho and it >= 2 * check_every:
                if is_f64:
                    r_p = float(torch.norm(x[hg.node_idx] - z).item())
                    hg.kt_mul(z - z_prev, out=kt_dz)
                    r_d = float(rho * torch.norm(kt_dz).item())
                if r_p > 10.0 * r_d and rho < 1e4:
                    rho *= 2.0
                    u.mul_(0.5)
                    zu.copy_(z).add_(u)
                    rho_vec.fill_(rho)
                    if p == 2:
                        alpha_prox = w_edge / rho_vec
                    rho_updates += 1
                elif r_d > 10.0 * r_p and rho > 1e-4:
                    rho *= 0.5
                    u.mul_(2.0)
                    zu.copy_(z).add_(u)
                    rho_vec.fill_(rho)
                    if p == 2:
                        alpha_prox = w_edge / rho_vec
                    rho_updates += 1

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_start
    return {
        "converged": converged,
        "iters": iters_done,
        "time_s": total_time,
        "rho_updates": rho_updates,
        "final_rho": rho,
        "best_gap": best_gap,
        "best_rel_gap": best_rel_gap,
        "cert": cert,
        "x": best_x if best_x is not None else x,
        "y": best_y if best_y is not None else y,
        "z": z,
        "u": u,
        "history": history,
    }


def solve_fp32_warmstart_fp64_polish(
    hg_f32: CSRHypergraph,
    hg_f64: CSRHypergraph,
    p: int,
    a_f64: torch.Tensor,
    W_f64: Optional[torch.Tensor] = None,
    w_edge_f64: Optional[torch.Tensor] = None,
    solver: str = "inc_rhpdhg",
    ws_rel_res_tol: float = 1e-2,
    ws_max_iters: int = 500,
    polish_max_iters: int = 2000,
    tol_gap: float = 1e-12,
    tol_rel_gap: float = 1e-6,
    check_every: int = 25,
    time_limit_s: float = 90.0,
) -> Dict:
    """Two-stage FP32 Warm-Start -> Native FP64 Exact Polish Certification.
    Always certifies the EXACT SAME native FP64 global duality gap <= tol_rel_gap,
    including cast & transition overhead inside total_time_s!
    """
    device = hg_f64.device
    a_f32 = a_f64.to(torch.float32)
    W_f32 = W_f64.to(torch.float32) if W_f64 is not None else None
    w_f32 = w_edge_f64.to(torch.float32) if w_edge_f64 is not None else None

    torch.cuda.synchronize(device)
    t_all0 = time.perf_counter()

    if solver == "inc_rhpdhg":
        r_ws = solve_pdhg_unified(
            hg_f32, p, a_f32, W_f32, w_f32,
            precond="isometry", alpha_k=0.0, use_adaptive_sigma=True,
            use_halpern=True, use_restart=True,
            max_iters=ws_max_iters, check_every=check_every,
            time_limit_s=0.5 * time_limit_s, fp32_rel_res_tol=ws_rel_res_tol,
        )
        t_ws = r_ws["time_s"]
        rem_t = max(1.0, time_limit_s - (time.perf_counter() - t_all0))
        r_pol = solve_pdhg_unified(
            hg_f64, p, a_f64, W_f64, w_edge_f64,
            precond="isometry", alpha_k=0.0, use_adaptive_sigma=True,
            use_halpern=True, use_restart=True,
            sigma0_init=r_ws["final_sigma0"],
            x_init=r_ws["x"], y_init=r_ws["y"],
            max_iters=polish_max_iters, tol_gap=tol_gap, tol_rel_gap=tol_rel_gap,
            check_every=check_every, time_limit_s=rem_t,
        )
    elif solver == "admm":
        r_ws = solve_overrelaxed_admm(
            hg_f32, p, a_f32, W_f32, w_f32, omega=1.5,
            max_iters=ws_max_iters, check_every=check_every,
            time_limit_s=0.5 * time_limit_s, fp32_rel_res_tol=ws_rel_res_tol,
        )
        t_ws = r_ws["time_s"]
        rem_t = max(1.0, time_limit_s - (time.perf_counter() - t_all0))
        r_pol = solve_overrelaxed_admm(
            hg_f64, p, a_f64, W_f64, w_edge_f64, omega=1.5,
            rho_init=r_ws["final_rho"],
            z_init=r_ws["z"], u_init=r_ws["u"],
            max_iters=polish_max_iters, tol_gap=tol_gap, tol_rel_gap=tol_rel_gap,
            check_every=check_every, time_limit_s=rem_t,
        )
    else:
        raise ValueError(f"Unknown solver: {solver}")

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_all0
    return {
        "converged": r_pol["converged"],
        "total_time_s": total_time,
        "ws_time_s": t_ws,
        "ws_iters": r_ws["iters"],
        "polish_time_s": r_pol["time_s"],
        "polish_iters": r_pol["iters"],
        "total_iters": r_ws["iters"] + r_pol["iters"],
        "best_gap": r_pol["best_gap"],
        "best_rel_gap": r_pol["best_rel_gap"],
        "cert": r_pol["cert"],
        "x": r_pol["x"],
        "y": r_pol["y"],
    }


def solve_dual_fista_unified(
    hg: CSRHypergraph,
    p: int,
    a: torch.Tensor,
    W_node: Optional[torch.Tensor] = None,
    w_edge: Optional[torch.Tensor] = None,
    backtrack: bool = True,
    restart: bool = True,
    max_iters: int = 4000,
    tol_gap: float = 1e-8,
    tol_rel_gap: Optional[float] = None,
    check_every: int = 25,
    time_limit_s: float = 15.0,
) -> Dict:
    """Dual-BT-FISTA + O'Donoghue-Candes Restart (and FixedL variant) on BOTH p=2 & p=1!
    Minimizes F(y) = 0.5*||K^T y||_{W^-1}^2 - <a, K^T y> + sum_r phi_r^*(y_r).
    grad f(y) = K (W^-1 K^T y - a); L_global = max_i (d_i / W_i).
    """
    device = hg.device
    dtype = hg.dtype
    N, R, nnz = hg.N, hg.R, hg.nnz
    if W_node is None:
        W_node = torch.ones(N, dtype=dtype, device=device)
    if w_edge is None:
        w_edge = hg.weights if hg.weights is not None else torch.ones(R, dtype=dtype, device=device)
    inv_W = 1.0 / W_node
    c_p1 = -a

    L_global = float((hg.deg * inv_W).max().item())
    L_global = max(L_global, 1e-6)
    L_mean = float((hg.deg * inv_W).mean().item())
    L = min(L_global, max(1e-4, 2.0 * L_mean)) if backtrack else L_global

    y = torch.zeros(nnz, dtype=dtype, device=device)
    if p == 1:
        y = hg.project(y)
    z = y.clone()
    y_next = torch.empty_like(y)
    t_r = torch.zeros(R, dtype=dtype, device=device)
    ktz = torch.empty(N, dtype=dtype, device=device)
    kty_next = torch.empty(N, dtype=dtype, device=device)

    t_k = 1.0
    restarts = 0
    bt_steps = 0
    history = []

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    cert = None
    best_gap = float("inf")
    best_rel_gap = float("inf")
    best_x, best_y = None, None
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        hg.kt_mul(z, out=ktz)
        grad_node = inv_W * ktz - a  # grad f(z) = K * grad_node

        if not backtrack:
            step = -1.0 / L
            a_x = torch.full((R,), step, dtype=dtype, device=device)
            if p == 2:
                alpha_prox = w_edge * L  # sigma = 1/L => alpha = w / sigma = w * L
                newton_pava_prox_gpu(hg, z, alpha_prox, y_out=y_next, t_out=t_r, x_bar=grad_node, a_x=a_x)
            else:
                hg.project(z, y_out=y_next, x_bar=grad_node, a_x=a_x)
        else:
            f_z = 0.5 * float(torch.dot(ktz * ktz, inv_W).item()) - float(torch.dot(a, ktz).item())
            L = max(1e-6, L * 0.9)
            while True:
                step = -1.0 / L
                a_x = torch.full((R,), step, dtype=dtype, device=device)
                if p == 2:
                    alpha_prox = w_edge * L
                    newton_pava_prox_gpu(hg, z, alpha_prox, y_out=y_next, t_out=t_r, x_bar=grad_node, a_x=a_x)
                else:
                    hg.project(z, y_out=y_next, x_bar=grad_node, a_x=a_x)
                hg.kt_mul(y_next, out=kty_next)
                f_next = 0.5 * float(torch.dot(kty_next * kty_next, inv_W).item()) - float(torch.dot(a, kty_next).item())
                lin = float(torch.dot(grad_node, kty_next - ktz).item())
                dy = y_next - z
                sq = float(torch.dot(dy, dy).item())
                if f_next <= f_z + lin + 0.5 * L * sq + 1e-12 * max(1.0, abs(f_z)) or L >= L_global:
                    break
                L = min(L * 2.0, L_global)
                bt_steps += 1

        if restart and it > 1:
            if float(torch.dot(z - y_next, y_next - y).item()) > 0.0:
                t_k = 1.0
                restarts += 1

        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
        beta = (t_k - 1.0) / t_next
        z = y_next + beta * (y_next - y)
        y.copy_(y_next)
        t_k = t_next

        if it % check_every == 0 or it == max_iters:
            hg.kt_mul(y, out=kty_next)
            x_hat = a - inv_W * kty_next
            if p == 2:
                cert = certificate_p2_qdsfm(hg, x_hat, y, t_r, a, W_node, w_edge, kty=kty_next)
            else:
                cert = certificate_p1_tv(hg, x_hat, y, c_p1, kty=kty_next)
            cur_gap = cert["abs_gap"]
            cur_rel = cert["rel_gap"]
            if cur_gap < best_gap:
                best_gap = cur_gap
                best_rel_gap = cur_rel
                best_x = x_hat.clone()
                best_y = y.clone()

            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_start
            history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "L": L})
            if cur_gap <= tol_gap or (tol_rel_gap is not None and cur_rel <= tol_rel_gap):
                converged = True
                break
            if elapsed >= time_limit_s:
                break

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_start
    return {
        "converged": converged,
        "iters": iters_done,
        "time_s": total_time,
        "restarts": restarts,
        "bt_steps": bt_steps,
        "final_L": L,
        "best_gap": best_gap,
        "best_rel_gap": best_rel_gap,
        "cert": cert,
        "x": best_x,
        "y": best_y,
        "history": history,
    }


def solve_dual_bb_spg(
    hg: CSRHypergraph,
    p: int,
    a: torch.Tensor,
    W_node: Optional[torch.Tensor] = None,
    w_edge: Optional[torch.Tensor] = None,
    M_gll: int = 10,
    max_iters: int = 4000,
    tol_gap: float = 1e-8,
    tol_rel_gap: Optional[float] = None,
    check_every: int = 25,
    time_limit_s: float = 15.0,
) -> Dict:
    """Dual Barzilai-Borwein Spectral Projected Gradient with Non-Monotone GLL Line Search
    (Birgin-Martinez-Raydan 2000) on BOTH p=2 and p=1!
    Uses convex combination y(lam) = y + lam*(y_trial - y), t(lam) = t + lam*(t_trial - t)
    so GLL backtracking requires ZERO extra projections!
    """
    device = hg.device
    dtype = hg.dtype
    N, R, nnz = hg.N, hg.R, hg.nnz
    if W_node is None:
        W_node = torch.ones(N, dtype=dtype, device=device)
    if w_edge is None:
        w_edge = hg.weights if hg.weights is not None else torch.ones(R, dtype=dtype, device=device)
    inv_W = 1.0 / W_node
    inv_w_edge = 1.0 / w_edge
    c_p1 = -a

    L_global = max(1e-6, float((hg.deg * inv_W).max().item()))
    alpha_bb = 1.0 / max(1e-4, float((hg.deg * inv_W).mean().item()))

    y = torch.zeros(nnz, dtype=dtype, device=device)
    if p == 1:
        y = hg.project(y)
    t_r = torch.zeros(R, dtype=dtype, device=device)
    y_trial = torch.empty_like(y)
    t_trial = torch.empty_like(t_r)
    kty = hg.kt_mul(y)
    kty_trial = torch.empty(N, dtype=dtype, device=device)

    def eval_F(kty_v: torch.Tensor, t_v: torch.Tensor) -> float:
        f_sm = 0.5 * float(torch.dot(kty_v * kty_v, inv_W).item()) - float(torch.dot(a, kty_v).item())
        if p == 2:
            f_sm += 0.5 * float(torch.dot(t_v * t_v, inv_w_edge).item())
        return f_sm

    F_cur = eval_F(kty, t_r)
    F_hist = [F_cur]
    ls_steps = 0
    history = []

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    cert = None
    best_gap = float("inf")
    best_rel_gap = float("inf")
    best_x, best_y = None, None
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        grad_node = inv_W * kty - a

        # Trial prox step with BB step size alpha_bb
        a_x = torch.full((R,), -alpha_bb, dtype=dtype, device=device)
        if p == 2:
            alpha_prox = w_edge / alpha_bb  # sigma = alpha_bb => alpha = w / alpha_bb
            newton_pava_prox_gpu(hg, y, alpha_prox, y_out=y_trial, t_out=t_trial, x_bar=grad_node, a_x=a_x)
        else:
            hg.project(y, y_out=y_trial, x_bar=grad_node, a_x=a_x)

        hg.kt_mul(y_trial, out=kty_trial)
        d_kty = kty_trial - kty
        # Exact directional derivative bound: <grad f(y), d> + phi*(y_trial) - phi*(y)
        lin_dir = float(torch.dot(grad_node, d_kty).item())
        if p == 2:
            phi_cur = 0.5 * float(torch.dot(t_r * t_r, inv_w_edge).item())
            phi_tr = 0.5 * float(torch.dot(t_trial * t_trial, inv_w_edge).item())
            dir_deriv = lin_dir + (phi_tr - phi_cur)
        else:
            dir_deriv = lin_dir

        F_ref = max(F_hist[-M_gll:])
        # Non-monotone GLL backtracking along exact convex segment (0 extra projections!)
        # For quadratic f(y + lam d) = f(y) + lam*<g,d> + 0.5*lam^2*||d_kty||_{W^-1}^2
        q_curv = float(torch.dot(d_kty * d_kty, inv_W).item())
        f_sm_cur = 0.5 * float(torch.dot(kty * kty, inv_W).item()) - float(torch.dot(a, kty).item())
        lam = 1.0
        for _ls in range(20):
            f_sm_new = f_sm_cur + lam * lin_dir + 0.5 * lam * lam * q_curv
            if p == 2:
                t_new = (1.0 - lam) * t_r + lam * t_trial
                F_new = f_sm_new + 0.5 * float(torch.dot(t_new * t_new, inv_w_edge).item())
            else:
                F_new = f_sm_new
            if F_new <= F_ref + 1e-4 * lam * min(dir_deriv, 0.0) + 1e-13 * max(1.0, abs(F_ref)):
                break
            lam *= 0.5
            ls_steps += 1

        # Compute exact BB step for next iter from s = lam*(y_trial - y), g_diff = K*(inv_W * lam*d_kty)
        # Note: <s, g_diff> = lam^2 * ||d_kty||_{W^-1}^2 = lam^2 * q_curv!
        # ||s||^2 = lam^2 * ||y_trial - y||^2
        # ||g_diff||^2 = lam^2 * sum_i deg_i * (inv_W_i * d_kty_i)^2
        s_vec = y_trial - y
        ss = float(torch.dot(s_vec, s_vec).item())
        sy = q_curv
        if it % 2 == 1:
            # BB1 = <s,s> / <s,y>
            if sy > 1e-24 and ss > 1e-24:
                alpha_bb = ss / sy
            else:
                alpha_bb = 1.0 / L_global
        else:
            # BB2 = <s,y> / <y,y>, where <y,y> = ||K (W^-1 d_kty)||^2 = sum_i deg_i (W_i^-1 d_kty_i)^2
            gdiff_node = inv_W * d_kty
            yy = float(torch.dot(gdiff_node * gdiff_node, hg.deg).item())
            if yy > 1e-24 and sy > 1e-24:
                alpha_bb = sy / yy
            else:
                alpha_bb = 1.0 / L_global
        alpha_bb = min(max(alpha_bb, 1e-8 / max(1.0, L_global)), 1e6 / max(1.0, L_global))

        # Apply accepted step
        if lam == 1.0:
            y.copy_(y_trial)
            kty.copy_(kty_trial)
            if p == 2:
                t_r.copy_(t_trial)
        else:
            y.add_(s_vec, alpha=lam)
            kty.add_(d_kty, alpha=lam)
            if p == 2:
                t_r.mul_(1.0 - lam).add_(t_trial, alpha=lam)

        F_cur = F_new
        F_hist.append(F_cur)

        if it % check_every == 0 or it == max_iters:
            x_hat = a - inv_W * kty
            if p == 2:
                cert = certificate_p2_qdsfm(hg, x_hat, y, t_r, a, W_node, w_edge, kty=kty)
            else:
                cert = certificate_p1_tv(hg, x_hat, y, c_p1, kty=kty)
            cur_gap = cert["abs_gap"]
            cur_rel = cert["rel_gap"]
            if cur_gap < best_gap:
                best_gap = cur_gap
                best_rel_gap = cur_rel
                best_x = x_hat.clone()
                best_y = y.clone()

            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_start
            history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "alpha_bb": alpha_bb})
            if cur_gap <= tol_gap or (tol_rel_gap is not None and cur_rel <= tol_rel_gap):
                converged = True
                break
            if elapsed >= time_limit_s:
                break

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_start
    return {
        "converged": converged,
        "iters": iters_done,
        "time_s": total_time,
        "ls_steps": ls_steps,
        "best_gap": best_gap,
        "best_rel_gap": best_rel_gap,
        "cert": cert,
        "x": best_x,
        "y": best_y,
        "history": history,
    }


# ============================================================================
# Compiled Numba CPU Baselines: p=2 Seq-RCDM & ICML'24 ameranis24a PageRank MD
# ============================================================================

@nb.njit(cache=True)
def _cpu_newton_pava_1d(v: np.ndarray, alpha_r: float, cut_type: int) -> Tuple[np.ndarray, float]:
    k = len(v)
    order = np.argsort(-v)
    u = v[order]
    d = np.empty(k, dtype=np.float64)
    A0 = 0.0
    C0 = 0.0
    for j in range(k):
        dj = _cut_delta_cpu(k, j + 1, cut_type, 1.0)
        d[j] = dj
        A0 += dj * u[j]
        C0 += dj * dj
    y = np.zeros(k, dtype=np.float64)
    if A0 <= 0.0 or alpha_r <= 0.0:
        return y, 0.0
    t = (alpha_r * A0) / (1.0 + alpha_r * C0)
    t_lo = 0.0
    su = np.empty(k, dtype=np.float64)
    sd = np.empty(k, dtype=np.float64)
    sc = np.empty(k, dtype=np.int64)
    top = 0
    for _ in range(20):
        top = 0
        for j in range(k):
            cu = u[j]
            cd = d[j]
            cc = 1
            while top > 0 and ((su[top - 1] - t * sd[top - 1]) / sc[top - 1]) < ((cu - t * cd) / cc):
                top -= 1
                cu += su[top]
                cd += sd[top]
                cc += sc[top]
            su[top] = cu
            sd[top] = cd
            sc[top] = cc
            top += 1
        A = 0.0
        C = 0.0
        for b in range(top):
            inv_c = 1.0 / sc[b]
            A += sd[b] * su[b] * inv_c
            C += sd[b] * sd[b] * inv_c
        t_new = (alpha_r * A) / (1.0 + alpha_r * C)
        if t_new < t_lo:
            t = 0.5 * (t_lo + t)
            continue
        if abs(t_new - t) <= 1e-14 * (1.0 + t):
            t = t_new
            break
        if t_new > t:
            t_lo = t
        t = t_new
    pos = 0
    for b in range(top):
        mean = (su[b] - t * sd[b]) / sc[b]
        for _ in range(sc[b]):
            y[order[pos]] = u[pos] - mean
            pos += 1
    return y, t


@nb.njit(cache=True)
def cpu_seq_rcdm_p2_numba(
    N: int,
    ptr: np.ndarray,
    node_idx: np.ndarray,
    w_edge: np.ndarray,
    W_node: np.ndarray,
    cut_type: int,
    a: np.ndarray,
    n_sweeps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled CPU exact sequential block coordinate descent (Li et al. 1806.09842 / 1902.10132)
    for True QDSFM (p=2): min_{y_r in t_r B(f_r)} 0.5*||K^T y||_{W^-1}^2 - <a, K^T y> + sum_r t_r^2/(2 w_r).
    Block r exact update (with uniform W_min_r local step L_r = max_{i in S_r} 1/W_i):
      y_r <- prox_{(1/L_r) phi_r^*}( y_r - (1/L_r) * (W^-1 K^T y - a)_{S_r} ).
    """
    R = len(ptr) - 1
    nnz = len(node_idx)
    y = np.zeros(nnz, dtype=np.float64)
    t_r = np.zeros(R, dtype=np.float64)
    kty = np.zeros(N, dtype=np.float64)
    inv_W = 1.0 / W_node

    for _sw in range(n_sweeps):
        for r in range(R):
            s = ptr[r]
            e = ptr[r + 1]
            k = e - s
            L_r = 0.0
            for j in range(k):
                iv = inv_W[node_idx[s + j]]
                if iv > L_r:
                    L_r = iv
            inv_L = 1.0 / L_r
            v = np.empty(k, dtype=np.float64)
            for j in range(k):
                u = node_idx[s + j]
                v[j] = y[s + j] - inv_L * (inv_W[u] * kty[u] - a[u])
            new_y, new_t = _cpu_newton_pava_1d(v, w_edge[r] * L_r, cut_type)
            t_r[r] = new_t
            for j in range(k):
                diff = new_y[j] - y[s + j]
                y[s + j] = new_y[j]
                kty[node_idx[s + j]] += diff
    x_hat = a - inv_W * kty
    return x_hat, y, t_r


@nb.njit(cache=True)
def cpu_ameranis24_pagerank_numba(
    N: int,
    ptr: np.ndarray,
    node_idx: np.ndarray,
    w_edge: np.ndarray,
    W_node: np.ndarray,
    cut_type: int,
    a: np.ndarray,
    n_iters: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled CPU Primal-Dual Local Diffusion / Mirror-Descent Hypergraph PageRank baseline
    following Takai et al. (2006.08302) / Wang et al. / Ameranis et al. (ICML 2024, 2307.11042):
    Runs iterative primal subgradient / dual-averaging diffusion x^{t+1} = (1-eta)*x^t + eta*(a - W^-1 K^T y^t)
    with exact Edmonds greedy subgradient y_r = w_r * hat_f_r(x_{S_r}) * g_r(x_{S_r}) (ergodic average).
    """
    R = len(ptr) - 1
    nnz = len(node_idx)
    inv_W = 1.0 / W_node
    x = a.copy()
    y_avg = np.zeros(nnz, dtype=np.float64)
    t_avg = np.zeros(R, dtype=np.float64)
    kty = np.zeros(N, dtype=np.float64)

    # Estimate safe step size eta from max weighted degree
    d_w = np.zeros(N, dtype=np.float64)
    for r in range(R):
        s, e = ptr[r], ptr[r + 1]
        k = e - s
        # ||delta||_2^2 for factor r
        dn2 = 0.0
        for j in range(k):
            dj = _cut_delta_cpu(k, j + 1, cut_type, 1.0)
            dn2 += dj * dj
        for j in range(k):
            d_w[node_idx[s + j]] += w_edge[r] * dn2
    L_primal = 1.0 + np.max(d_w * inv_W)

    for it in range(1, n_iters + 1):
        kty[:] = 0.0
        wt = 1.0 / it
        for r in range(R):
            s, e = ptr[r], ptr[r + 1]
            k = e - s
            xv = np.empty(k, dtype=np.float64)
            for j in range(k):
                xv[j] = x[node_idx[s + j]]
            order = np.argsort(-xv)
            lov = 0.0
            for j in range(k):
                lov += _cut_delta_cpu(k, j + 1, cut_type, 1.0) * xv[order[j]]
            t_cur = w_edge[r] * lov if lov > 0.0 else 0.0
            t_avg[r] = (1.0 - wt) * t_avg[r] + wt * t_cur
            for j in range(k):
                orig = order[j]
                yj = t_cur * _cut_delta_cpu(k, j + 1, cut_type, 1.0)
                y_avg[s + orig] = (1.0 - wt) * y_avg[s + orig] + wt * yj
                kty[node_idx[s + orig]] += yj
        # Projected / damped gradient step on primal 0.5*||x-a||_W^2 + 0.5*sum w_r hat_f_r^2
        eta = 1.0 / math.sqrt(L_primal * it)
        for i in range(N):
            grad_i = W_node[i] * (x[i] - a[i]) + kty[i]
            x[i] -= eta * inv_W[i] * grad_i
    return x, y_avg, t_avg


# ============================================================================
# CPU VBK + Dinic Max-Flow Exact Discrete DSFM Baseline (2001.02817)
# ============================================================================

def vbk_maxflow_stats_and_solve(
    N: int,
    edges: List[np.ndarray],
    c: np.ndarray,
    cut_type: int = CUT_SQRT_SYM,
    max_directed_edges_cap: int = 12_000_000,
) -> Dict:
    """Exact Veldt-Benson-Kleinberg (2001.02817) graph-cut reduction + scipy Dinic/Edmonds-Karp max-flow.
    For symmetric concave g(j) with B_r = floor(k_r/2) pieces (strictly concave sqrt(j(k-j)))
    or B_r = 1 piece (unit cut min(j, k-j)):
      - Each piece b in 1..B_r adds 2 auxiliary nodes (u_b, v_b) and 2*k_r + 1 directed edges.
      - Total directed edges = 2*N + sum_r B_r * (2*k_r + 1) = Theta(sum_r k_r^2) for strictly concave cuts!
    If directed edge count > max_directed_edges_cap, honestly reports OOM cliff without crashing.
    """
    sizes = np.array([len(e) for e in edges], dtype=np.int64)
    if cut_type == CUT_UNIT:
        pieces = np.ones_like(sizes)
    elif cut_type == CUT_SQRT_SYM:
        pieces = np.maximum(1, sizes // 2)
    else:
        return {"applicable": False, "reason": "VBK symmetric cardinality gadget inapplicable to asymmetric cuts"}

    n_aux_nodes = int(2 * np.sum(pieces))
    n_dir_edges = int(2 * N + np.sum(pieces * (2 * sizes + 1)))
    est_csr_mb = n_dir_edges * 16.0 / (1024 ** 2)

    if n_dir_edges > max_directed_edges_cap:
        return {
            "applicable": True,
            "oom_cliff": True,
            "n_aux_nodes": n_aux_nodes,
            "n_directed_edges": n_dir_edges,
            "est_graph_mb": est_csr_mb,
            "time_s": None,
            "reason": f"VBK O(sum k_r^2) cliff: {n_dir_edges:,} directed edges (~{est_csr_mb:.0f} MB) exceeds cap",
        }

    # Build exact VBK integer-scaled capacity network and solve via scipy.sparse.csgraph.maximum_flow
    t0 = time.perf_counter()
    # scipy.sparse.csgraph.maximum_flow uses int32 capacities internally (max 2.14e9);
    # SCALE=10^8 gives ~1e-9 relative parity without int32 overflow.
    SCALE = 10**8
    src = N + n_aux_nodes
    snk = src + 1
    n_tot = snk + 1

    rows = []
    cols = []
    caps = []
    # Terminal edges from c_i: if c_i < 0 (prefer in S => edge src -> i cap -c_i), else i -> snk cap c_i
    neg_sum = 0.0
    for i in range(N):
        ci = float(c[i])
        if ci < 0.0:
            rows.append(src)
            cols.append(i)
            caps.append(int(round(-ci * SCALE)))
            neg_sum += ci
        elif ci > 0.0:
            rows.append(i)
            cols.append(snk)
            caps.append(int(round(ci * SCALE)))

    aux_cursor = N
    for r, e in enumerate(edges):
        k = len(e)
        if cut_type == CUT_UNIT:
            # 1 piece: g(j) = min(j, k-j), exact Lawler/VBK gadget:
            # u_1, v_1; for i in e: i -> u_1 (cap 1), v_1 -> i (cap 1); u_1 -> v_1 (cap k)
            # Wait: Lawler cap=1 gives min(j, 1, k-j), while exact min(j, k-j) is sum_{b=1}^{floor(k/2)}?
            # No! min(j, k-j) = sum_{j} 1? Let's verify VBK Prop 3.1:
            # Gadget with cap=b (node->u cap 1, v->node cap 1, u->v cap b) has min-cut = min(j, k-j, b)!
            # So for g(j) = min(j, k-j), ONE gadget with b = floor(k/2) has min-cut = min(j, k-j) EXACTLY!
            u_a = aux_cursor
            v_a = aux_cursor + 1
            aux_cursor += 2
            cap_edge = int(round(1.0 * SCALE))
            cap_mid = int(round((k // 2) * SCALE))
            for node in e:
                rows.append(int(node)); cols.append(u_a); caps.append(cap_edge)
                rows.append(v_a); cols.append(int(node)); caps.append(cap_edge)
            rows.append(u_a); cols.append(v_a); caps.append(cap_mid)
        else:
            # Strictly concave g(j) = sqrt(j*(k-j)) decomposed into B = floor(k/2) positive concave-slope gadgets:
            # g(j) = sum_{b=1}^{B} beta_b * min(j, k-j, b)
            # where beta_b = 2*g(b) - g(b-1) - g(b+1) for b < B, and beta_B = g(B) - g(B-1) (for even k: 2*(g(B)-g(B-1)))!
            B = k // 2
            g = [math.sqrt(j * (k - j)) for j in range(k + 1)]
            for b in range(1, B + 1):
                if b < B:
                    beta = 2.0 * g[b] - g[b - 1] - g[b + 1]
                else:
                    # Exact discrete second difference for last piece b=B:
                    # Both even k=2B and odd k=2B+1 satisfy sum_{b=1}^B beta_b * min(j, k-j, b) = g(j)
                    # iff beta_B = g(B) - g(B - 1)!
                    beta = g[B] - g[B - 1]
                if beta <= 1e-12:
                    continue
                u_a = aux_cursor
                v_a = aux_cursor + 1
                aux_cursor += 2
                ce = max(1, int(round(beta * SCALE)))
                cm = max(1, int(round(beta * b * SCALE)))
                for node in e:
                    rows.append(int(node)); cols.append(u_a); caps.append(ce)
                    rows.append(v_a); cols.append(int(node)); caps.append(ce)
                rows.append(u_a); cols.append(v_a); caps.append(cm)

    graph = sp.csr_matrix((np.array(caps, dtype=np.int64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))), shape=(n_tot, n_tot))
    t_build = time.perf_counter() - t0
    t1 = time.perf_counter()
    mf = maximum_flow(graph, src, snk)
    t_solve = time.perf_counter() - t1
    disc_obj = neg_sum + (mf.flow_value / float(SCALE))
    return {
        "applicable": True,
        "oom_cliff": False,
        "n_aux_nodes": aux_cursor - N,
        "n_directed_edges": len(caps),
        "est_graph_mb": len(caps) * 16.0 / (1024 ** 2),
        "build_s": t_build,
        "solve_s": t_solve,
        "total_s": t_build + t_solve,
        "disc_obj": disc_obj,
    }
