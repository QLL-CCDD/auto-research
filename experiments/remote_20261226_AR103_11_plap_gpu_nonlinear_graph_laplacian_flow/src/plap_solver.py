"""pLap-GPU Python Driver wrapping libplap_cuda.so & libplap_mwst.so.

Implements:
  - Regime 1: Unified p-Continuation Chord-Newton (p > 2) with FP32/FP64 HEC-KCycle,
    FP64 Outer FPCG, <2ms Topology-Frozen Numeric Refresh, and O(|V|) FP64 MWST Certificate.
  - Regime 2: Precision-Safe Dual-Flux-Tracked Newton/IRLS for p in (1, 2) (e.g. p=1.1)
    and Congestion lq-Network Flow (q in {5, 11}), avoiding the p->1+ 1e-20 underflow cliff.
  - Ablation modes: pLap-GPU Full, pLap-GPU-FP64, Veto-1A (Jacobi-PCG), Veto-1E (V-Cycle),
    Veto-1F (Bounded Pairwise-Only), Veto-1G (Full Re-Aggregation every step).
"""

from __future__ import annotations

import ctypes
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# Enforce strict FP32 (allow_tf32=False) everywhere in PyTorch (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class PLapLibs:
    def __init__(self, build_dir: Path):
        self.cuda = ctypes.CDLL(str(build_dir / "libplap_cuda.so"))
        self.mwst = ctypes.CDLL(str(build_dir / "libplap_mwst.so"))
        self._bind_signatures()

    def _bind_signatures(self):
        c = self.cuda
        c.plap_device_info.argtypes = [
            ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]
        c.plap_bench_stream_copy.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        c.plap_create_graph.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        c.plap_create_graph.restype = ctypes.c_void_p
        c.plap_destroy_graph.argtypes = [ctypes.c_void_p]
        c.plap_update_conductance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        c.plap_spmv_f64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        c.plap_apply_B_f64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        c.plap_apply_BT_f64.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        c.plap_eval_plap_primal.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p,
        ]
        c.plap_bench_spmv_csr_eid.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        c.plap_build_hierarchy.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ]
        c.plap_refresh_hierarchy.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        c.plap_get_hierarchy_stats.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_longlong),
        ]
        c.plap_get_agg_map.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        c.plap_get_kcycle_work_stats.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        c.plap_solve_cusparse_ic0_pcg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]
        c.plap_gpu_argsort_desc_f64.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        c.plap_get_last_escalated.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        c.plap_get_gpu_vram_mb.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        c.plap_solve_fpcg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]

        m = self.mwst
        m.mwst_build.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        m.mwst_build.restype = ctypes.c_void_p
        m.mwst_build_presorted.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        m.mwst_build_presorted.restype = ctypes.c_void_p
        m.mwst_destroy.argtypes = [ctypes.c_void_p]
        m.mwst_project_flux.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
        ]
        m.mwst_certify_plap.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        m.mwst_certify_lq_flow.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]


def get_gpu_vram_gb(libs: PLapLibs) -> Tuple[float, float]:
    used_mb, total_mb = ctypes.c_double(), ctypes.c_double()
    libs.cuda.plap_get_gpu_vram_mb(ctypes.byref(used_mb), ctypes.byref(total_mb))
    return float(used_mb.value) / 1024.0, float(total_mb.value) / 1024.0


def get_device_info(libs: PLapLibs) -> Dict:
    buf = ctypes.create_string_buffer(256)
    sm_maj, sm_min, l2 = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    peak_bw = ctypes.c_double()
    libs.cuda.plap_device_info(buf, 256, ctypes.byref(sm_maj), ctypes.byref(sm_min), ctypes.byref(peak_bw), ctypes.byref(l2))
    stream_bw = ctypes.c_double()
    libs.cuda.plap_bench_stream_copy(256 * 1024 * 1024, 30, ctypes.byref(stream_bw))
    return {
        "gpu_name": buf.value.decode("utf-8"),
        "sm": f"{sm_maj.value}.{sm_min.value}",
        "theoretical_peak_bw_gbps": float(peak_bw.value),
        "empirical_stream_copy_bw_gbps": float(stream_bw.value),
        "l2_cache_mb": float(l2.value) / (1024.0 * 1024.0),
    }


class PLapGPUContext:
    """Manages a GPU graph handle and provides hierarchy + linear/nonlinear solves."""

    def __init__(self, libs: PLapLibs, u: np.ndarray, v: np.ndarray, w: np.ndarray, is_free: np.ndarray):
        self.libs = libs
        self.u = np.ascontiguousarray(u, dtype=np.int32)
        self.v = np.ascontiguousarray(v, dtype=np.int32)
        self.w = np.ascontiguousarray(w, dtype=np.float64)
        self.is_free = np.ascontiguousarray(is_free, dtype=np.int32)
        self.n = int(len(self.is_free))
        self.m = int(len(self.u))
        self.n_free = int(np.sum(self.is_free))
        self.pure_neumann = (self.n_free == self.n)
        self.handle = libs.cuda.plap_create_graph(
            self.n, self.m,
            self.u.ctypes.data, self.v.ctypes.data,
            self.w.ctypes.data, self.is_free.ctypes.data,
        )

    def close(self):
        if self.handle:
            self.libs.cuda.plap_destroy_graph(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def update_conductance(self, edge_c: np.ndarray | torch.Tensor):
        if isinstance(edge_c, torch.Tensor):
            t = edge_c.contiguous().to(dtype=torch.float64, device="cuda")
            self.libs.cuda.plap_update_conductance(self.handle, t.data_ptr(), 1)
        else:
            a = np.ascontiguousarray(edge_c, dtype=np.float64)
            self.libs.cuda.plap_update_conductance(self.handle, a.ctypes.data, 0)

    def build_hierarchy(
        self,
        theta_dom: float = 0.35,
        theta_pair: float = 0.25,
        use_dominated_star: int = 1,
        pair_rounds: int = 4,
        max_levels: int = 24,
        coarsest_n: int = 192,
    ) -> Dict:
        nl = ctypes.c_int()
        setup_ms = ctypes.c_double()
        self.libs.cuda.plap_build_hierarchy(
            self.handle, theta_dom, theta_pair,
            use_dominated_star, pair_rounds, max_levels, coarsest_n,
            ctypes.byref(nl), ctypes.byref(setup_ms),
        )
        nv = np.zeros(max_levels, dtype=np.int32)
        ne = np.zeros(max_levels, dtype=np.int32)
        viol = ctypes.c_int()
        l0_b, tot_b = ctypes.c_longlong(), ctypes.c_longlong()
        self.libs.cuda.plap_get_hierarchy_stats(
            self.handle, ctypes.byref(nl), nv.ctypes.data, ne.ctypes.data,
            ctypes.byref(viol), ctypes.byref(l0_b), ctypes.byref(tot_b),
        )
        n_levels = int(nl.value)
        nv_list = [int(x) for x in nv[:n_levels]]
        ne_list = [int(x) for x in ne[:n_levels]]

        rho_e_arr = np.zeros(max_levels, dtype=np.float64)
        k_flags = np.zeros(max_levels, dtype=np.int32)
        w_cycle = ctypes.c_double()
        self.libs.cuda.plap_get_kcycle_work_stats(
            self.handle, rho_e_arr.ctypes.data, k_flags.ctypes.data, ctypes.byref(w_cycle)
        )

        rho1 = (float(nv_list[1]) / float(self.n_free)) if n_levels >= 2 else 1.0
        mem_ratio = float(tot_b.value) / float(max(l0_b.value, 1))
        op_complexity = float(sum(ne_list)) / float(max(ne_list[0], 1))
        m_monotone = all(ne_list[i + 1] <= ne_list[i] for i in range(n_levels - 1))
        rho_e_list = [float(x) for x in rho_e_arr[: max(n_levels - 1, 0)]]
        k_flags_list = [int(x) for x in k_flags[: max(n_levels - 1, 0)]]
        return {
            "n_levels": n_levels,
            "nv_per_level": nv_list,
            "ne_per_level": ne_list,
            "rho_1": rho1,
            "rho_e_per_level": rho_e_list,
            "max_rho_e": max(rho_e_list) if rho_e_list else 0.0,
            "allow_kcycle_per_level": k_flags_list,
            "w_cycle_fine_spmv": float(w_cycle.value),
            "rad_gt1_violations": int(viol.value),
            "m_monotone_zero_fill": bool(m_monotone),
            "l0_bytes": int(l0_b.value),
            "total_bytes": int(tot_b.value),
            "mem_ratio_vs_l0": mem_ratio,
            "edge_op_complexity": op_complexity,
            "setup_ms": float(setup_ms.value),
        }

    def get_agg_map(self, level: int = 0) -> np.ndarray:
        out = np.empty(self.n, dtype=np.int32)
        self.libs.cuda.plap_get_agg_map(self.handle, int(level), out.ctypes.data)
        return out

    def solve_cusparse_ic0(
        self, rhs_t: torch.Tensor, x_t: torch.Tensor, rtol: float = 1e-10, max_iters: int = 1000
    ) -> Dict:
        iters = ctypes.c_int()
        rel_res = ctypes.c_double()
        setup_ms = ctypes.c_double()
        solve_ms = ctypes.c_double()
        z_piv = ctypes.c_int()
        self.libs.cuda.plap_solve_cusparse_ic0_pcg(
            self.handle, rhs_t.data_ptr(), x_t.data_ptr(),
            rtol, max_iters,
            ctypes.byref(iters), ctypes.byref(rel_res),
            ctypes.byref(setup_ms), ctypes.byref(solve_ms), ctypes.byref(z_piv),
        )
        ax_t = torch.empty_like(rhs_t)
        self.libs.cuda.plap_spmv_f64(self.handle, x_t.data_ptr(), ax_t.data_ptr())
        b_norm = float(torch.linalg.norm(rhs_t).item())
        true_res = float(torch.linalg.norm(rhs_t - ax_t).item()) / max(b_norm, 1e-300)
        return {
            "iters": int(iters.value),
            "rel_res": true_res,
            "setup_ms": float(setup_ms.value),
            "solve_ms": float(solve_ms.value),
            "total_ms": float(setup_ms.value + solve_ms.value),
            "zero_pivot": bool(z_piv.value != 0),
        }

    def refresh_hierarchy(self) -> float:
        ms = ctypes.c_double()
        self.libs.cuda.plap_refresh_hierarchy(self.handle, ctypes.byref(ms))
        return float(ms.value)

    def solve_linear(
        self,
        rhs_t: torch.Tensor,
        x_t: torch.Tensor,
        rtol: float = 1e-10,
        max_iters: int = 200,
        cycle_type: int = 1,
        inner_fp64: int = 0,
        m_trunc: int = 10,
        smoother_steps: int = 2,
    ) -> Dict:
        iters = ctypes.c_int()
        rel_res = ctypes.c_double()
        tot_ms = ctypes.c_double()
        kc_ms = ctypes.c_double()
        spmv_ms = ctypes.c_double()
        ortho_ms = ctypes.c_double()
        enc_m_trunc = -abs(int(m_trunc)) if smoother_steps == 1 else abs(int(m_trunc))
        self.libs.cuda.plap_solve_fpcg(
            self.handle, rhs_t.data_ptr(), x_t.data_ptr(),
            rtol, max_iters, cycle_type, inner_fp64, enc_m_trunc,
            ctypes.byref(iters), ctypes.byref(rel_res),
            ctypes.byref(tot_ms), ctypes.byref(kc_ms),
            ctypes.byref(spmv_ms), ctypes.byref(ortho_ms),
        )
        # Verify true residual in FP64
        ax_t = torch.empty_like(rhs_t)
        self.libs.cuda.plap_spmv_f64(self.handle, x_t.data_ptr(), ax_t.data_ptr())
        b_norm = float(torch.linalg.norm(rhs_t).item())
        true_res = float(torch.linalg.norm(rhs_t - ax_t).item()) / max(b_norm, 1e-300)
        esc, sw = ctypes.c_int(), ctypes.c_int()
        self.libs.cuda.plap_get_last_escalated(self.handle, ctypes.byref(esc), ctypes.byref(sw))
        tot = float(tot_ms.value)
        fp64_tax_ms = float(spmv_ms.value) + float(ortho_ms.value)
        return {
            "iters": int(iters.value),
            "rel_res": true_res,
            "reported_rel_res": float(rel_res.value),
            "total_ms": tot,
            "kcycle_ms": float(kc_ms.value),
            "spmv_f64_ms": float(spmv_ms.value),
            "ortho_f64_ms": float(ortho_ms.value),
            "fp64_outer_tax_pct": 100.0 * fp64_tax_ms / max(tot, 1e-9),
            "escalated": bool(esc.value != 0),
            "switch_iter": int(sw.value),
        }

    def bench_spmv(self, use_f32: int = 0, iters: int = 200, flush_l2: int = 0) -> Dict:
        ms = ctypes.c_double()
        ug = ctypes.c_double()
        sg = ctypes.c_double()
        self.libs.cuda.plap_bench_spmv_csr_eid(
            self.handle, use_f32, iters, flush_l2,
            ctypes.byref(ms), ctypes.byref(ug), ctypes.byref(sg),
        )
        return {
            "ms_per_iter": float(ms.value),
            "unique_bw_gbps": float(ug.value),
            "stream_bw_gbps": float(sg.value),
        }


def build_mwst_handle(
    libs: PLapLibs,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    cond: np.ndarray | torch.Tensor,
    is_free: np.ndarray,
    use_gpu_sort: bool = True,
) -> Tuple[int, Dict]:
    """Build MWST handle using either GPU CUB RadixSort (Phase 0.5) or CPU std::sort."""
    u_c = np.ascontiguousarray(u, dtype=np.int32)
    v_c = np.ascontiguousarray(v, dtype=np.int32)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    f_c = np.ascontiguousarray(is_free, dtype=np.int32)
    n, m = len(f_c), len(u_c)

    t0 = time.perf_counter()
    if use_gpu_sort:
        order = np.empty(m, dtype=np.int32)
        if isinstance(cond, torch.Tensor):
            c_t = cond.contiguous().to(dtype=torch.float64, device="cuda")
            libs.cuda.plap_gpu_argsort_desc_f64(m, c_t.data_ptr(), 1, order.ctypes.data)
            c_np = np.ascontiguousarray(c_t.cpu().numpy(), dtype=np.float64)
        else:
            c_np = np.ascontiguousarray(cond, dtype=np.float64)
            libs.cuda.plap_gpu_argsort_desc_f64(m, c_np.ctypes.data, 0, order.ctypes.data)
        t_sort = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        h = libs.mwst.mwst_build_presorted(
            n, m, u_c.ctypes.data, v_c.ctypes.data, order.ctypes.data, c_np.ctypes.data, f_c.ctypes.data
        )
        t_dsu = (time.perf_counter() - t1) * 1e3
        return h, {"sort_ms": t_sort, "dsu_ms": t_dsu, "total_ms": t_sort + t_dsu, "gpu_sorted": True}
    else:
        c_np = np.ascontiguousarray(cond.cpu().numpy() if isinstance(cond, torch.Tensor) else cond, dtype=np.float64)
        h = libs.mwst.mwst_build(
            n, m, u_c.ctypes.data, v_c.ctypes.data, c_np.ctypes.data, w_c.ctypes.data, f_c.ctypes.data
        )
        tot = (time.perf_counter() - t0) * 1e3
        return h, {"sort_ms": None, "dsu_ms": None, "total_ms": tot, "gpu_sorted": False}


def certify_plap_mwst(
    libs: PLapLibs,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    cond: np.ndarray | torch.Tensor,
    is_free: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
    p: float,
    mwst_handle=None,
    use_gpu_sort: bool = True,
) -> Tuple[Dict, np.ndarray]:
    """Run Theorem 3 O(|V|) FP64 MWST residual flux projection and Fenchel certificate."""
    u_c = np.ascontiguousarray(u, dtype=np.int32)
    v_c = np.ascontiguousarray(v, dtype=np.int32)
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    f_c = np.ascontiguousarray(is_free, dtype=np.int32)
    x_c = np.ascontiguousarray(x, dtype=np.float64)
    b_c = np.ascontiguousarray(b, dtype=np.float64)
    y_out = np.empty(len(u_c), dtype=np.float64)

    own = mwst_handle is None
    t_build = 0.0
    sort_ms = None
    dsu_ms = None
    if own:
        mwst_handle, binfo = build_mwst_handle(libs, u_c, v_c, w_c, cond, f_c, use_gpu_sort=use_gpu_sort)
        t_build = binfo["total_ms"]
        sort_ms = binfo["sort_ms"]
        dsu_ms = binfo["dsu_ms"]

    t1 = time.perf_counter()
    primal, dual, rel_gap, max_cons = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    libs.mwst.mwst_certify_plap(
        mwst_handle, u_c.ctypes.data, v_c.ctypes.data, w_c.ctypes.data,
        x_c.ctypes.data, b_c.ctypes.data, float(p), y_out.ctypes.data,
        ctypes.byref(primal), ctypes.byref(dual), ctypes.byref(rel_gap), ctypes.byref(max_cons),
    )
    t_proj = (time.perf_counter() - t1) * 1e3
    if own:
        libs.mwst.mwst_destroy(mwst_handle)

    pr_v, du_v = float(primal.value), float(dual.value)
    wd_tol = 1e-10 * max(abs(pr_v), abs(du_v), 1e-300)
    return {
        "primal": pr_v,
        "dual": du_v,
        "rel_gap": float(rel_gap.value),
        "weak_duality_ok": bool(pr_v >= du_v - wd_tol),
        "max_cons_err": float(max_cons.value),
        "mwst_build_ms": t_build,
        "mwst_sort_ms": sort_ms,
        "mwst_dsu_ms": dsu_ms,
        "mwst_proj_ms": t_proj,
        "mwst_gpu_sorted": bool(use_gpu_sort),
    }, y_out


def solve_plap_primal_gpu(
    libs: PLapLibs,
    graph: Dict,
    is_free: np.ndarray,
    g_vals: np.ndarray,
    p_target: float,
    b_vec: Optional[np.ndarray] = None,
    rel_gap_tol: float = 1e-8,
    cycle_type: int = 1,
    inner_fp64: int = 0,
    smoother_steps: int = 2,
    use_dominated_star: int = 1,
    use_frozen_refresh: bool = True,
    use_gpu_mwst_sort: bool = True,
    single_final_cert: bool = True,
    theta_dom: float = 0.35,
    theta_pair: float = 0.25,
    max_newton_per_stage: int = 60,
    max_linear_iters: int = 200,
    max_wall_s: Optional[float] = None,
) -> Dict:
    """Regime 1: Unified p-Continuation Chord-Newton on GPU to certified FP64 gap <= rel_gap_tol."""
    n, m = graph["n"], graph["m"]
    if b_vec is None:
        b_vec = np.zeros(n, dtype=np.float64)

    t_wall0 = time.perf_counter()
    with PLapGPUContext(libs, graph["u"], graph["v"], graph["w"], is_free) as ctx:
        device = torch.device("cuda")
        x_t = torch.from_numpy(g_vals.astype(np.float64)).to(device)
        b_t = torch.from_numpy(b_vec.astype(np.float64)).to(device)
        grad_t = torch.zeros(n, dtype=torch.float64, device=device)
        dx_t = torch.zeros(n, dtype=torch.float64, device=device)
        u_t = torch.from_numpy(graph["u"].astype(np.int64)).to(device)
        v_t = torch.from_numpy(graph["v"].astype(np.int64)).to(device)
        w_t = torch.from_numpy(graph["w"].astype(np.float64)).to(device)

        # P0-3: Integer / dyadic continuation schedule to use exact ipow_d (zero pow(double,double) 1:64 tax!)
        if p_target <= 2.01:
            p_schedule = [2.0]
        else:
            p_schedule = [2.0]
            cur = 2.0
            while cur < p_target - 1e-9:
                nxt_raw = min(p_target, cur * 1.75)
                if p_target / nxt_raw < 1.25:
                    nxt = float(p_target)
                else:
                    nxt = float(max(int(round(nxt_raw)), int(round(cur)) + 1))
                    if nxt > p_target:
                        nxt = float(p_target)
                if nxt > p_schedule[-1] + 1e-9:
                    p_schedule.append(nxt)
                cur = nxt

        total_linear_iters = 0
        total_newton_steps = 0
        total_setup_ms = 0.0
        total_refresh_ms = 0.0
        total_kcycle_ms = 0.0
        total_spmv_f64_ms = 0.0
        total_ortho_f64_ms = 0.0
        n_full_setups = 0
        n_refreshes = 0
        n_mwst_builds = 0
        escalated_steps = 0
        peak_vram_gb = get_gpu_vram_gb(libs)[0]
        last_hstats = None

        energy_out = ctypes.c_double()
        gnorm_out = ctypes.c_double()

        total_cert_ms = 0.0
        timed_out = False
        final_cert = None
        y_final = None

        for stage_idx, p_cur in enumerate(p_schedule):
            if timed_out:
                break
            is_final = (stage_idx == len(p_schedule) - 1)
            stage_gtol = 1e-11 if is_final else 1e-3
            stage_max_nt = max_newton_per_stage if is_final else 12
            if p_cur == 2.0:
                stage_max_nt = 1

            hierarchy_built = False
            base_iters = None
            prev_gnorm = None
            g0 = None
            last_cert_nt = -10
            next_cert_gnorm = 1e-10

            for nt in range(stage_max_nt):
                if max_wall_s is not None and (time.perf_counter() - t_wall0) > max_wall_s:
                    timed_out = True
                    break
                if p_cur == 2.0:
                    eps_reg = 0.0
                    eps_rel = 0.0
                else:
                    d_cur = torch.abs(x_t[u_t] - x_t[v_t])
                    max_d_pm2 = max(float(torch.max(d_cur).item()) ** (p_cur - 2.0), 1e-300)
                    if nt == 0 or g0 is None or prev_gnorm is None:
                        eps_rel = 1e-6
                    else:
                        eps_rel = max(1e-16 if is_final else 1e-10, min(1e-6, 1e-3 * (prev_gnorm / max(g0, 1e-30))))
                    eps_reg = eps_rel * max_d_pm2

                # Evaluate exact FP64 energy, gradient, Hessian conductances
                libs.cuda.plap_eval_plap_primal(
                    ctx.handle, x_t.data_ptr(), b_t.data_ptr(),
                    float(p_cur), float(eps_reg),
                    ctypes.byref(energy_out), ctypes.byref(gnorm_out), grad_t.data_ptr(),
                )
                E_cur = float(energy_out.value)
                gnorm = float(gnorm_out.value)
                if nt == 0:
                    g0 = max(gnorm, 1e-30)
                prev_gnorm = gnorm

                if (not is_final) and p_cur > 2.0 and gnorm <= stage_gtol * g0:
                    break
                # A4.2 Fix: Trigger GPU-sorted MWST cert cleanly at gnorm <= 1e-10*g0 & eps_rel <= 1e-13,
                # and throttle re-checks by >=3 Newton steps + 10x gradient drop to prevent 6x repeated cert_ms!
                if (
                    is_final and single_final_cert and p_cur > 2.0
                    and gnorm <= next_cert_gnorm * g0 and eps_rel <= 1e-13
                    and (nt - last_cert_nt >= 3)
                ):
                    torch.cuda.synchronize()
                    tc0 = time.perf_counter()
                    x_np = x_t.cpu().numpy()
                    d_edge_t = torch.abs(x_t[u_t] - x_t[v_t])
                    cond_t = (p_cur - 1.0) * w_t * (d_edge_t.pow(p_cur - 2.0) + 1e-30)
                    cert_try, y_try = certify_plap_mwst(
                        libs, graph["u"], graph["v"], graph["w"], cond_t, is_free, x_np, b_vec, p_cur,
                        use_gpu_sort=use_gpu_mwst_sort,
                    )
                    total_cert_ms += (time.perf_counter() - tc0) * 1e3
                    n_mwst_builds += 1
                    last_cert_nt = nt
                    next_cert_gnorm = min(next_cert_gnorm * 0.1, (gnorm / max(g0, 1e-30)) * 0.1)
                    if cert_try["rel_gap"] <= rel_gap_tol:
                        final_cert, y_final = cert_try, y_try
                        break

                # Setup or <2ms Topology-Frozen Refresh
                if cycle_type >= 0:
                    need_rebuild = (not hierarchy_built) or (not use_frozen_refresh)
                    if not need_rebuild:
                        ref_ms = ctx.refresh_hierarchy()
                        total_refresh_ms += ref_ms
                        n_refreshes += 1
                    else:
                        hstats = ctx.build_hierarchy(
                            theta_dom=theta_dom, theta_pair=theta_pair,
                            use_dominated_star=use_dominated_star,
                        )
                        last_hstats = hstats
                        total_setup_ms += hstats["setup_ms"]
                        n_full_setups += 1
                        hierarchy_built = True
                        base_iters = None
                        peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])

                # Eisenstat-Walker forcing term
                if p_cur == 2.0:
                    lin_rtol = 1e-11 if is_final else 1e-7
                elif is_final:
                    lin_rtol = min(1e-2, max(1e-12, 0.05 * (gnorm / max(g0, 1e-30))))
                else:
                    lin_rtol = 1e-3

                dx_t.zero_()
                rhs_t = -grad_t
                if cycle_type == -2:
                    lres = ctx.solve_cusparse_ic0(rhs_t, dx_t, rtol=lin_rtol, max_iters=max(max_linear_iters, 1000))
                    total_setup_ms += lres["setup_ms"]
                    total_linear_iters += lres["iters"]
                    total_newton_steps += 1
                    peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])
                else:
                    lin_max = max_linear_iters if cycle_type >= 0 else max(max_linear_iters, 2000)
                    lres = ctx.solve_linear(
                        rhs_t, dx_t, rtol=lin_rtol, max_iters=lin_max,
                        cycle_type=cycle_type, inner_fp64=inner_fp64,
                        smoother_steps=smoother_steps,
                    )
                    total_linear_iters += lres["iters"]
                    total_kcycle_ms += lres["kcycle_ms"]
                    total_spmv_f64_ms += lres["spmv_f64_ms"]
                    total_ortho_f64_ms += lres["ortho_f64_ms"]
                    total_newton_steps += 1
                    if lres.get("escalated"):
                        escalated_steps += 1
                    peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])

                # Adaptive refresh trigger: rebuild hierarchy next step if frozen topology drifted
                if cycle_type >= 0 and use_frozen_refresh:
                    if base_iters is None:
                        base_iters = max(lres["iters"], 8)
                    elif lres["iters"] > max(25, int(1.8 * base_iters)):
                        hierarchy_built = False

                # Armijo backtracking line search on exact FP64 energy
                slope = float(torch.dot(grad_t, dx_t).item())
                if slope >= 0.0:
                    dx_t = -grad_t
                    slope = float(torch.dot(grad_t, dx_t).item())

                alpha = 1.0
                if p_cur > 2.0:
                    for _ls in range(25):
                        x_try = x_t + alpha * dx_t
                        d_edge = x_try[u_t] - x_try[v_t]
                        E_try = float(((1.0 / p_cur) * (w_t * torch.abs(d_edge).pow(p_cur)).sum() - torch.dot(b_t, x_try)).item())
                        if math.isfinite(E_try) and E_try <= E_cur + 1e-4 * alpha * slope:
                            x_t = x_try
                            E_cur = E_try
                            break
                        alpha *= 0.5
                    else:
                        x_t = x_t + alpha * dx_t
                else:
                    x_t = x_t + dx_t

                if (not single_final_cert) and is_final and (p_cur == 2.0 or gnorm <= 1e-5 * g0):
                    x_np = x_t.cpu().numpy()
                    d_edge_t = torch.abs(x_t[u_t] - x_t[v_t])
                    cond_t = (p_cur - 1.0) * w_t * (d_edge_t.pow(p_cur - 2.0) + 1e-30)
                    cert, y_try = certify_plap_mwst(
                        libs, graph["u"], graph["v"], graph["w"], cond_t, is_free, x_np, b_vec, p_cur,
                        use_gpu_sort=use_gpu_mwst_sort,
                    )
                    n_mwst_builds += 1
                    if cert["rel_gap"] <= rel_gap_tol:
                        final_cert, y_final = cert, y_try
                        break

        # Single final exact FP64 MWST certification (using GPU CUB RadixSort when enabled!)
        x_final = x_t.cpu().numpy()
        if final_cert is None:
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            d_edge_t = torch.abs(x_t[u_t] - x_t[v_t])
            cond_t = (p_target - 1.0) * w_t * (d_edge_t.pow(p_target - 2.0) + 1e-30)
            final_cert, y_final = certify_plap_mwst(
                libs, graph["u"], graph["v"], graph["w"], cond_t, is_free, x_final, b_vec, p_target,
                use_gpu_sort=use_gpu_mwst_sort,
            )
            total_cert_ms += (time.perf_counter() - tc0) * 1e3
            n_mwst_builds += 1
        wall_ms = (time.perf_counter() - t_wall0) * 1e3
        final_cert_ms = total_cert_ms
        gpu_solve_ms = max(wall_ms - final_cert_ms, 0.0)

    return {
        "wall_ms": wall_ms,
        "total_e2e_ms": wall_ms,
        "gpu_solve_ms": gpu_solve_ms,
        "final_cert_ms": final_cert_ms,
        "n_mwst_builds": n_mwst_builds,
        "timed_out": timed_out,
        "p_target": float(p_target),
        "p_schedule": p_schedule,
        "newton_steps": total_newton_steps,
        "total_linear_iters": total_linear_iters,
        "n_full_setups": n_full_setups,
        "n_refreshes": n_refreshes,
        "setup_ms": total_setup_ms,
        "refresh_ms": total_refresh_ms,
        "avg_refresh_ms": total_refresh_ms / max(n_refreshes, 1),
        "kcycle_ms": total_kcycle_ms,
        "spmv_f64_ms": total_spmv_f64_ms,
        "ortho_f64_ms": total_ortho_f64_ms,
        "escalated_steps": escalated_steps,
        "peak_vram_gb": peak_vram_gb,
        "hierarchy_stats": last_hstats,
        "cert": final_cert,
        "x": x_final,
        "y": y_final,
    }


def solve_regime2_dual_flux_irls_gpu(
    libs: PLapLibs,
    graph: Dict,
    mode: str,  # "plap_low_p" (p in (1,2), Dirichlet) or "lq_flow" (q > 2, Neumann)
    exponent: float,  # p if plap_low_p, q if lq_flow
    is_free: np.ndarray,
    g_vals: Optional[np.ndarray] = None,
    demand_d: Optional[np.ndarray] = None,
    r_edge: Optional[np.ndarray] = None,
    c_edge: Optional[np.ndarray] = None,
    rel_gap_tol: float = 1e-8,
    cycle_type: int = 1,
    inner_fp64: int = 0,
    smoother_steps: int = 2,
    use_dominated_star: int = 1,
    use_frozen_refresh: bool = True,
    use_gpu_mwst_sort: bool = True,
    max_newton_per_stage: int = 40,
    max_linear_iters: int = 200,
    max_wall_s: Optional[float] = None,
) -> Dict:
    """Regime 2: Precision-Safe Dual-Flux-Tracked Newton/IRLS on GPU (matched multi-arm)."""
    n, m = graph["n"], graph["m"]
    u_np, v_np, w_np = graph["u"], graph["v"], graph["w"]

    if mode == "plap_low_p":
        p_val = float(exponent)
        q_target = p_val / (p_val - 1.0)
        assert q_target > 2.0, "plap_low_p requires p in (1, 2)"
        r_np = np.power(w_np, 1.0 - q_target)
        c_np = np.zeros(m, dtype=np.float64)
        d_np = np.zeros(n, dtype=np.float64) if demand_d is None else demand_d.astype(np.float64)
        g_np = np.zeros(n, dtype=np.float64) if g_vals is None else g_vals.astype(np.float64)
        free_np = is_free.astype(np.int32)
    elif mode == "lq_flow":
        q_target = float(exponent)
        p_val = q_target / (q_target - 1.0)
        assert q_target > 2.0, "lq_flow congestion requires q > 2"
        r_np = (1.0 / w_np) if r_edge is None else r_edge.astype(np.float64)
        c_np = np.zeros(m, dtype=np.float64) if c_edge is None else c_edge.astype(np.float64)
        d_np = demand_d.astype(np.float64)
        g_np = np.zeros(n, dtype=np.float64)
        free_np = np.ones(n, dtype=np.int32)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    t_wall0 = time.perf_counter()
    device = torch.device("cuda")
    u_c = np.ascontiguousarray(u_np, dtype=np.int32)
    v_c = np.ascontiguousarray(v_np, dtype=np.int32)
    w_c = np.ascontiguousarray(w_np, dtype=np.float64)
    d_c = np.ascontiguousarray(d_np, dtype=np.float64)
    r_c = np.ascontiguousarray(r_np, dtype=np.float64)
    c_c = np.ascontiguousarray(c_np, dtype=np.float64)
    free_c = np.ascontiguousarray(free_np, dtype=np.int32)

    u_t = torch.from_numpy(u_np.astype(np.int64)).to(device)
    v_t = torch.from_numpy(v_np.astype(np.int64)).to(device)
    r_t = torch.from_numpy(r_np).to(device)
    c_t = torch.from_numpy(c_np).to(device)
    d_t = torch.from_numpy(d_np).to(device)
    g_t = torch.from_numpy(g_np).to(device)
    free_mask_t = torch.from_numpy(free_np.astype(np.bool_)).to(device)

    # P0-3: Integer continuation in q: 2 -> ... -> q_target
    q_schedule = [2.0]
    cur = 2.0
    while cur < q_target - 1e-9:
        nxt_raw = min(q_target, cur * 1.75)
        if q_target / nxt_raw < 1.25:
            nxt = float(q_target)
        else:
            nxt = float(max(int(round(nxt_raw)), int(round(cur)) + 1))
            if nxt > q_target:
                nxt = float(q_target)
        if nxt > q_schedule[-1] + 1e-9:
            q_schedule.append(nxt)
        cur = nxt

    total_newton = 0
    total_lin_iters = 0
    total_setup_ms = 0.0
    total_refresh_ms = 0.0
    total_kcycle_ms = 0.0
    total_spmv_f64_ms = 0.0
    total_ortho_f64_ms = 0.0
    n_full_setups = 0
    n_refreshes = 0
    escalated_steps = 0
    peak_vram_gb = get_gpu_vram_gb(libs)[0]
    last_hstats = None
    timed_out = False

    def run_arm_linear(ctx: PLapGPUContext, rhs_lin: torch.Tensor, dphi_t: torch.Tensor, rtol: float) -> Dict:
        nonlocal total_setup_ms, total_lin_iters, total_kcycle_ms, total_spmv_f64_ms, total_ortho_f64_ms, escalated_steps, peak_vram_gb
        if cycle_type == -2:
            lres = ctx.solve_cusparse_ic0(rhs_lin, dphi_t, rtol=rtol, max_iters=max(max_linear_iters, 1000))
            total_setup_ms += lres["setup_ms"]
            total_lin_iters += lres["iters"]
            peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])
            return lres
        lin_max = max_linear_iters if cycle_type >= 0 else max(max_linear_iters, 2000)
        lres = ctx.solve_linear(
            rhs_lin, dphi_t, rtol=rtol, max_iters=lin_max,
            cycle_type=cycle_type, inner_fp64=inner_fp64,
            smoother_steps=smoother_steps,
        )
        total_lin_iters += lres["iters"]
        total_kcycle_ms += lres["kcycle_ms"]
        total_spmv_f64_ms += lres["spmv_f64_ms"]
        total_ortho_f64_ms += lres["ortho_f64_ms"]
        if lres.get("escalated"):
            escalated_steps += 1
        peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])
        return lres

    with PLapGPUContext(libs, u_np, v_np, w_np if mode == "plap_low_p" else (1.0 / np.maximum(r_np, 1e-30)), free_np) as ctx:
        peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])
        # 1. Exact q=2 electrical flow initialization using THIS ARM's linear solver!
        C_init = torch.from_numpy(w_np).to(device) if mode == "plap_low_p" else (1.0 / r_t)
        ctx.update_conductance(C_init)
        if cycle_type >= 0:
            hs0 = ctx.build_hierarchy(use_dominated_star=use_dominated_star)
            total_setup_ms += hs0["setup_ms"]
            n_full_setups += 1
            last_hstats = hs0
            peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])

        phi_t = g_t.clone()
        Bg_minus_c = (g_t[u_t] - g_t[v_t]) - c_t
        edge_tmp = C_init * Bg_minus_c
        BT_tmp = torch.zeros(n, dtype=torch.float64, device=device)
        libs.cuda.plap_apply_BT_f64(ctx.handle, edge_tmp.data_ptr(), BT_tmp.data_ptr())
        rhs_t = d_t - BT_tmp
        rhs_t = torch.where(free_mask_t, rhs_t, torch.zeros_like(rhs_t))

        dphi_t = torch.zeros(n, dtype=torch.float64, device=device)
        run_arm_linear(ctx, rhs_t, dphi_t, rtol=1e-11)
        phi_t = g_t + dphi_t
        f_t = C_init * ((phi_t[u_t] - phi_t[v_t]) - c_t)

        # Build MWST once for initial q=2 exact conservation projection (GPU-sorted!)
        t_im0 = time.perf_counter()
        f_np = f_t.cpu().numpy()
        mwst_h, _ = build_mwst_handle(libs, u_c, v_c, w_c, C_init, free_c, use_gpu_sort=use_gpu_mwst_sort)
        max_cons = ctypes.c_double()
        libs.mwst.mwst_project_flux(
            mwst_h, u_c.ctypes.data, v_c.ctypes.data, d_c.ctypes.data,
            f_np.ctypes.data, ctypes.byref(max_cons),
        )
        f_t = torch.from_numpy(f_np).to(device)
        init_mwst_ms = (time.perf_counter() - t_im0) * 1e3

        def flow_obj(fv: torch.Tensor, q_val: float, r_vec: torch.Tensor) -> float:
            val = float(((1.0 / q_val) * (r_vec * torch.abs(fv).pow(q_val)).sum() + torch.dot(c_t, fv)).item())
            if mode == "plap_low_p":
                div_v = torch.zeros(n, dtype=torch.float64, device=device)
                libs.cuda.plap_apply_BT_f64(ctx.handle, fv.data_ptr(), div_v.data_ptr())
                bnd = float(torch.dot(g_t, torch.where(~free_mask_t, div_v - d_t, torch.zeros_like(div_v))).item())
                val -= bnd
            return val

        def certify_current(C_eff_t: torch.Tensor, q_val: float, rebuild_tree: bool) -> Tuple[Dict, np.ndarray]:
            nonlocal mwst_h
            if rebuild_tree:
                libs.mwst.mwst_destroy(mwst_h)
                mwst_h, _ = build_mwst_handle(libs, u_c, v_c, w_c, C_eff_t, free_c, use_gpu_sort=use_gpu_mwst_sort)
            f_loc = f_t.cpu().numpy()
            phi_loc = phi_t.cpu().numpy()
            if mode == "lq_flow":
                pr, du, rg, mc = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
                libs.mwst.mwst_certify_lq_flow(
                    mwst_h, u_c.ctypes.data, v_c.ctypes.data, r_c.ctypes.data, c_c.ctypes.data,
                    d_c.ctypes.data, np.ascontiguousarray(phi_loc, dtype=np.float64).ctypes.data,
                    float(q_val), f_loc.ctypes.data,
                    ctypes.byref(pr), ctypes.byref(du), ctypes.byref(rg), ctypes.byref(mc),
                )
                pr_v, du_v = float(pr.value), float(du.value)
                wd_tol = 1e-10 * max(abs(pr_v), abs(du_v), 1e-300)
                return {
                    "primal": pr_v,
                    "dual": du_v,
                    "rel_gap": float(rg.value),
                    "weak_duality_ok": bool(pr_v >= du_v - wd_tol),
                    "max_cons_err": float(mc.value),
                }, f_loc
            else:
                mc_c = ctypes.c_double()
                libs.mwst.mwst_project_flux(
                    mwst_h, u_c.ctypes.data, v_c.ctypes.data, d_c.ctypes.data,
                    f_loc.ctypes.data, ctypes.byref(mc_c),
                )
                p_cur = q_val / (q_val - 1.0)
                dphi_e = phi_loc[u_np] - phi_loc[v_np]
                primal_p = float((1.0 / p_cur) * np.sum(w_np * np.abs(dphi_e) ** p_cur) - np.dot(d_np, phi_loc))
                dual_flux = float((1.0 / q_val) * np.sum(np.power(w_np, 1.0 - q_val) * np.abs(f_loc) ** q_val))
                div_all = np.zeros(n, dtype=np.float64)
                np.add.at(div_all, u_np, f_loc)
                np.add.at(div_all, v_np, -f_loc)
                bnd = float(np.sum(phi_loc[free_np == 0] * (div_all[free_np == 0] - d_np[free_np == 0])))
                dual_p = -dual_flux + bnd
                denom = max(abs(primal_p), abs(dual_p), 1e-300)
                return {
                    "primal": primal_p,
                    "dual": dual_p,
                    "rel_gap": (primal_p - dual_p) / denom,
                    "weak_duality_ok": bool(primal_p >= dual_p - 1e-10 * denom),
                    "max_cons_err": float(mc_c.value),
                }, f_loc

        C_e_last = C_init
        final_cert = None
        f_final = None
        total_cert_ms = 0.0
        d_norm_ref = max(float(torch.linalg.norm(d_t).item()), 1.0)

        for s_idx, q_cur in enumerate(q_schedule[1:]):
            if timed_out:
                break
            is_final = (s_idx == len(q_schedule) - 2)
            r_cur_t = torch.from_numpy(np.power(w_np, 1.0 - q_cur)).to(device) if mode == "plap_low_p" else r_t

            # Exact 1D closed-form feasible flux rescaling for homogeneous plap_low_p (d == 0)
            if mode == "plap_low_p" and float(np.max(np.abs(d_np))) == 0.0:
                A_sc = float((r_cur_t * torch.abs(f_t).pow(q_cur)).sum().item())
                div_sc = torch.zeros(n, dtype=torch.float64, device=device)
                libs.cuda.plap_apply_BT_f64(ctx.handle, f_t.data_ptr(), div_sc.data_ptr())
                B_sc = float(torch.dot(g_t, torch.where(~free_mask_t, div_sc, torch.zeros_like(div_sc))).item())
                if A_sc > 1e-300 and B_sc > 1e-300:
                    s_opt = (B_sc / A_sc) ** (1.0 / (q_cur - 1.0))
                    f_t = f_t * s_opt

            delta_reg = 1e-2
            max_nt = max_newton_per_stage if is_final else 10
            hierarchy_built = False
            base_iters = None
            final_tree_rebuilt = False

            for nt in range(max_nt):
                if max_wall_s is not None and (time.perf_counter() - t_wall0) > max_wall_s:
                    timed_out = True
                    break
                abs_f = torch.abs(f_t)
                f_qm2 = abs_f.pow(q_cur - 2.0)
                grad_f = r_cur_t * f_qm2 * f_t + c_t
                r_f_qm2 = r_cur_t * f_qm2
                rf_scale = max(float(torch.max(r_f_qm2).item()), 1e-30)
                R_e = (q_cur - 1.0) * (r_f_qm2 + delta_reg * rf_scale)
                C_e = 1.0 / R_e
                C_e_last = C_e

                ctx.update_conductance(C_e)
                if cycle_type >= 0:
                    need_rebuild = (not hierarchy_built) or (not use_frozen_refresh)
                    if need_rebuild:
                        hs = ctx.build_hierarchy(use_dominated_star=use_dominated_star)
                        last_hstats = hs
                        total_setup_ms += hs["setup_ms"]
                        n_full_setups += 1
                        hierarchy_built = True
                        base_iters = None
                        peak_vram_gb = max(peak_vram_gb, get_gpu_vram_gb(libs)[0])
                    else:
                        total_refresh_ms += ctx.refresh_hierarchy()
                        n_refreshes += 1

                div_f = torch.zeros(n, dtype=torch.float64, device=device)
                libs.cuda.plap_apply_BT_f64(ctx.handle, f_t.data_ptr(), div_f.data_ptr())
                r_div = d_t - div_f

                Bg_e = g_t[u_t] - g_t[v_t]
                edge_rhs = C_e * (grad_f - Bg_e)
                BT_rhs = torch.zeros(n, dtype=torch.float64, device=device)
                libs.cuda.plap_apply_BT_f64(ctx.handle, edge_rhs.data_ptr(), BT_rhs.data_ptr())
                rhs_lin = r_div + BT_rhs
                rhs_lin = torch.where(free_mask_t, rhs_lin, torch.zeros_like(rhs_lin))

                dphi_t.zero_()
                lin_rtol = 1e-11 if is_final else 1e-7
                lres = run_arm_linear(ctx, rhs_lin, dphi_t, rtol=lin_rtol)
                total_newton += 1
                if cycle_type >= 0:
                    if base_iters is None:
                        base_iters = max(lres["iters"], 8)
                    elif lres["iters"] > max(25, int(1.8 * base_iters)):
                        hierarchy_built = False

                phi_t = g_t + dphi_t
                df_t = C_e * ((phi_t[u_t] - phi_t[v_t]) - grad_f)

                F_cur = flow_obj(f_t, q_cur, r_cur_t)
                slope = float(torch.dot(grad_f - Bg_e, df_t).item())
                alpha = 1.0
                if slope < 0.0:
                    for _ls in range(25):
                        f_try = f_t + alpha * df_t
                        F_try = flow_obj(f_try, q_cur, r_cur_t)
                        if math.isfinite(F_try) and F_try <= F_cur + 1e-4 * alpha * slope:
                            f_t = f_try
                            break
                        alpha *= 0.5
                    else:
                        f_t = f_t + alpha * df_t
                else:
                    f_try = f_t + 0.25 * df_t
                    if flow_obj(f_try, q_cur, r_cur_t) < F_cur:
                        f_t = f_try

                if alpha >= 0.5:
                    delta_reg = max(1e-12 if is_final else 1e-6, delta_reg * 0.15)
                else:
                    delta_reg = max(1e-10, delta_reg * 0.5)

                # Fast GPU optimality check (zero CPU MWST overhead during intermediate steps!)
                opt_res = float(torch.linalg.norm((phi_t[u_t] - phi_t[v_t]) - grad_f).item())
                grad_norm = max(float(torch.linalg.norm(grad_f).item()), 1e-30)
                rel_opt = opt_res / grad_norm
                div_err = float(torch.linalg.norm(torch.where(free_mask_t, r_div, torch.zeros_like(r_div))).item()) / d_norm_ref

                if not is_final:
                    if nt >= 2 and rel_opt <= 2e-2 and div_err <= 1e-4 and delta_reg <= 1e-4:
                        break
                else:
                    if delta_reg <= 1e-9 and (rel_opt <= 1e-5 or nt >= max_nt - 1):
                        torch.cuda.synchronize()
                        tc0 = time.perf_counter()
                        cert_try, f_loc = certify_current(C_e, q_cur, rebuild_tree=(not final_tree_rebuilt))
                        total_cert_ms += (time.perf_counter() - tc0) * 1e3
                        final_tree_rebuilt = True
                        f_t = torch.from_numpy(f_loc).to(device)
                        if cert_try["rel_gap"] <= rel_gap_tol:
                            final_cert = cert_try
                            f_final = f_loc
                            break

        if final_cert is None:
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            final_cert, f_final = certify_current(C_e_last, q_target, rebuild_tree=True)
            total_cert_ms += (time.perf_counter() - tc0) * 1e3
        phi_np = phi_t.cpu().numpy()
        libs.mwst.mwst_destroy(mwst_h)
        wall_ms = (time.perf_counter() - t_wall0) * 1e3
        final_cert_ms = total_cert_ms
        gpu_solve_ms = max(wall_ms - final_cert_ms, 0.0)

    return {
        "mode": mode,
        "exponent": float(exponent),
        "p_val": float(p_val),
        "q_val": float(q_target),
        "wall_ms": wall_ms,
        "total_e2e_ms": wall_ms,
        "gpu_solve_ms": gpu_solve_ms,
        "init_mwst_ms": init_mwst_ms,
        "final_cert_ms": final_cert_ms,
        "timed_out": timed_out,
        "newton_steps": total_newton,
        "total_linear_iters": total_lin_iters,
        "n_full_setups": n_full_setups,
        "n_refreshes": n_refreshes,
        "setup_ms": total_setup_ms,
        "refresh_ms": total_refresh_ms,
        "kcycle_ms": total_kcycle_ms,
        "spmv_f64_ms": total_spmv_f64_ms,
        "ortho_f64_ms": total_ortho_f64_ms,
        "escalated_steps": escalated_steps,
        "peak_vram_gb": peak_vram_gb,
        "hierarchy_stats": last_hstats,
        "cert": final_cert,
        "phi": phi_np,
        "f": f_final,
    }
