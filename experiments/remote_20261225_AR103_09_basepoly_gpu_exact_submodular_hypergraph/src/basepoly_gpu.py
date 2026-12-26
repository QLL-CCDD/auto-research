"""
BasePoly-GPU: Matrix-Free GPU Solvers for Exact Decomposable Submodular Minimization
and Hypergraph Optimization (AR103-09).

Core components:
- ctypes wrapper to native CUDA library `libbasepoly.so` (4-tier CSR bucketed
  segmented sort + exact 1D PAVA, zero-atomic-contention K^T y, exact Lovasz
  extension evaluation, and batched warp-level Fujishige-Wolfe MNP for k_r <= 16)
- Exact Numba-compiled CPU references (PAVA, MNP, Incidence-RCDM, O(nnz) superlevel sweep)
- All matched GPU splitting solvers using the identical CSR fused kernel:
  * Inc-rHPDHG (Factor-scalar incidence isometry + reflected Halpern PDHG + adaptive sigma_0)
  * Inc-HDRS (Factor-weighted reflected Halpern DRS + adaptive gamma)
  * PC-2011-Vanilla (Pock-Chambolle 2011 diagonal tau_i=1/d_i, sigma_r=1, no restarts)
  * PC-2011+rHPDHG (alpha=0, tau_i=1/(sigma_0 d_i), sigma_r=sigma_0 + Halpern restarts)
  * Veto-1A (Unpreconditioned rHPDHG: scalar tau=eta/(sigma_0 d_max), sigma=sigma_0)
  * Veto-1B (Unpreconditioned PDHG & Unweighted DRS / Alternating Projections)
  * Dual-FISTA (Fixed L=d_max + O'Donoghue-Candes restart)
  * Dual-FISTA-Backtrack (Adaptive local Lipschitz backtracking + O'Donoghue-Candes restart)
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numba as nb
import numpy as np
import torch


# ============================================================================
# Native CUDA Library Loader
# ============================================================================

class BasePolyLib:
    _instance: Optional["BasePolyLib"] = None

    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        ci64 = ctypes.c_int64
        csz = ctypes.c_size_t
        cd = ctypes.c_double

        # Tier 1/2/3a/3b projection signatures
        proj_sig = [ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, vp, vp, vp, vp]
        for name in [
            "launch_proj_tier1_f64", "launch_proj_tier1_f32",
            "launch_proj_tier2_f64", "launch_proj_tier2_f32",
            "launch_proj_tier3a_f64", "launch_proj_tier3a_f32",
            "launch_proj_tier3b_f64", "launch_proj_tier3b_f32",
            "launch_proj_tier3_f64", "launch_proj_tier3_f32",
        ]:
            fn = getattr(self.lib, name)
            fn.argtypes = proj_sig
            fn.restype = None

        # Tier 4 temp bytes & launch
        for name in [
            "tier4_sort_temp_bytes_f64", "tier4_sort_temp_bytes_f32",
            "tier4_sort_keys_temp_bytes_f64",
        ]:
            fn = getattr(self.lib, name)
            fn.argtypes = [ci, ci64]
            fn.restype = csz

        proj4_sig = [
            ci, ci64, ci64, vp, vp, vp, vp, vp,
            vp, vp, vp, vp, vp, vp, vp, ci,
            vp, vp, vp, vp, csz,
            vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ]
        for name in ["launch_proj_tier4_f64", "launch_proj_tier4_f32"]:
            fn = getattr(self.lib, name)
            fn.argtypes = proj4_sig
            fn.restype = None

        # Lovasz evaluation (5-tier v2 + legacy v1)
        fn = self.lib.launch_lovasz_tiers_f64
        fn.argtypes = [
            ci, ci, ci, ci, ci64, ci64,
            vp, vp, vp, vp, vp, vp, vp, ci,
            vp, vp, csz, vp, vp, vp,
        ]
        fn.restype = None
        fn2 = self.lib.launch_lovasz_tiers_v2_f64
        fn2.argtypes = [
            ci, ci, ci, ci, ci, ci64, ci64,
            vp, vp, vp, vp, vp, vp, vp, ci,
            vp, vp, csz, vp, vp, vp,
        ]
        fn2.restype = None

        # Zero-atomic K^T y
        kt_sig = [ci, vp, ci, vp, vp, vp, vp, vp, vp, vp]
        for name in ["launch_kt_mul_f64", "launch_kt_mul_f32"]:
            fn = getattr(self.lib, name)
            fn.argtypes = kt_sig
            fn.restype = None

        # Warp-level MNP
        fn = self.lib.launch_mnp_warp_f64
        fn.argtypes = [ci, vp, vp, vp, vp, ci, ci, cd, vp, vp, vp]
        fn.restype = None

        # Single-pass fused Halpern update (f64 & f32)
        fn_h = self.lib.launch_halpern_update_f64
        fn_h.argtypes = [ci64, vp, vp, vp, cd, cd, cd, vp]
        fn_h.restype = None

        cf = ctypes.c_float
        fn_hf = self.lib.launch_halpern_update_f32
        fn_hf.argtypes = [ci64, vp, vp, vp, cf, cf, cf, vp]
        fn_hf.restype = None

        # Single-pass fused ADMM prep & post-prox kernels (G12 parity, f64 & f32)
        fn_ap = self.lib.launch_admm_prep_f64
        fn_ap.argtypes = [ci64, vp, vp, vp, vp, cd, cd, vp, vp, vp]
        fn_ap.restype = None

        fn_az = self.lib.launch_admm_post_zu_f64
        fn_az.argtypes = [ci64, vp, vp, cd, vp, vp, vp, vp]
        fn_az.restype = None

        fn_apf = self.lib.launch_admm_prep_f32
        fn_apf.argtypes = [ci64, vp, vp, vp, vp, cf, cf, vp, vp, vp]
        fn_apf.restype = None

        fn_azf = self.lib.launch_admm_post_zu_f32
        fn_azf.argtypes = [ci64, vp, vp, cf, vp, vp, vp, vp]
        fn_azf.restype = None

    @classmethod
    def get(cls, so_path: Optional[str] = None) -> "BasePolyLib":
        if cls._instance is None:
            if so_path is None:
                so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libbasepoly.so")
            cls._instance = cls(so_path)
        return cls._instance


def _ptr(t: Optional[torch.Tensor]) -> ctypes.c_void_p:
    if t is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(t.data_ptr())


# ============================================================================
# CSR-Bucketed Hypergraph on GPU (Exact FP64 or FP32)
# ============================================================================

CUT_UNIT = 0       # g(j) = w * min(j, k - j)
CUT_SQRT_SYM = 1   # g(j) = w * sqrt(j * (k - j))
CUT_SQRT_ASYM = 2  # g(j) = w * sqrt(j)
CUT_LOG_ASYM = 3   # g(j) = w * log(1 + j)
CUT_EXPLICIT = 4   # explicit CSR delta array


class CSRHypergraph:
    def __init__(
        self,
        num_nodes: int,
        edges: List[np.ndarray],
        cut_type: int = CUT_SQRT_SYM,
        weights: Optional[np.ndarray] = None,
        c_shift: Optional[List[np.ndarray]] = None,
        delta_explicit: Optional[List[np.ndarray]] = None,
        dtype: torch.dtype = torch.float64,
        device: str = "cuda",
        hub_thresh: int = 64,
        t3_max: int = 512,
    ):
        self.N = int(num_nodes)
        self.R = len(edges)
        self.cut_type = int(cut_type)
        self.dtype = dtype
        self.device = torch.device(device)
        self.lib = BasePolyLib.get()

        sizes = np.array([len(e) for e in edges], dtype=np.int64)
        # 5-Tier bucket partition: <=8 (reg), 9..32 (warp), 33..128 (64-thr CTA), 129..512 (128-thr CTA), >512 (CUB+256-thr CTA)
        eff_t3 = min(512, max(32, int(t3_max)))
        t3a_lim = min(128, eff_t3)
        t1 = np.where(sizes <= 8)[0]
        t2 = np.where((sizes > 8) & (sizes <= 32))[0]
        t3a = np.where((sizes > 32) & (sizes <= t3a_lim))[0]
        t3b = np.where((sizes > t3a_lim) & (sizes <= eff_t3))[0]
        t4 = np.where(sizes > eff_t3)[0]
        perm = np.concatenate([t1, t2, t3a, t3b, t4])
        self.edge_perm = perm
        self.n_t1 = len(t1)
        self.n_t2 = len(t2)
        self.n_t3a = len(t3a)
        self.n_t3b = len(t3b)
        self.n_t3 = self.n_t3a + self.n_t3b
        self.n_t4 = len(t4)

        ordered_edges = [np.asarray(edges[i], dtype=np.int32) for i in perm]
        ordered_sizes = sizes[perm]
        ptr_np = np.zeros(self.R + 1, dtype=np.int64)
        np.cumsum(ordered_sizes, out=ptr_np[1:])
        self.nnz = int(ptr_np[-1])
        node_idx_np = np.concatenate(ordered_edges) if self.R > 0 else np.empty(0, dtype=np.int32)
        edge_of_elem_np = np.repeat(np.arange(self.R, dtype=np.int32), ordered_sizes)

        self.ptr_np = ptr_np
        self.node_idx_np = node_idx_np
        self.sizes_np = ordered_sizes
        self.edge_of_elem_np = edge_of_elem_np

        # Node degrees & transpose CSR for zero-atomic K^T y
        deg_np = np.bincount(node_idx_np, minlength=self.N).astype(np.int64)
        self.deg_np = deg_np
        self.d_max = int(deg_np.max()) if self.N > 0 else 0
        self.d_min_nz = int(deg_np[deg_np > 0].min()) if np.any(deg_np > 0) else 0
        self.k_max = int(ordered_sizes.max()) if self.R > 0 else 0
        self.k_med = float(np.median(ordered_sizes)) if self.R > 0 else 0.0

        node_ptr_np = np.zeros(self.N + 1, dtype=np.int64)
        np.cumsum(deg_np, out=node_ptr_np[1:])
        order_by_node = np.argsort(node_idx_np, kind="mergesort").astype(np.int32)
        small_ids_np = np.where(deg_np <= hub_thresh)[0].astype(np.int32)
        hub_ids_np = np.where(deg_np > hub_thresh)[0].astype(np.int32)

        # Transfer core CSR arrays to GPU
        self.ptr = torch.from_numpy(ptr_np).to(self.device)
        self.node_idx = torch.from_numpy(node_idx_np).to(self.device)
        self.sizes = torch.from_numpy(ordered_sizes).to(self.device, dtype=dtype)
        self.deg = torch.from_numpy(deg_np).to(self.device, dtype=dtype)
        self.edge_of_elem = torch.from_numpy(edge_of_elem_np).to(self.device)

        self.node_ptr = torch.from_numpy(node_ptr_np).to(self.device)
        self.elem_idx_by_node = torch.from_numpy(order_by_node).to(self.device)
        self.small_ids = torch.from_numpy(small_ids_np).to(self.device)
        self.hub_ids = torch.from_numpy(hub_ids_np).to(self.device)
        self.num_small = len(small_ids_np)
        self.num_hubs = len(hub_ids_np)

        if weights is not None:
            w_np = np.asarray(weights, dtype=np.float64)[perm]
            self.weights_np = w_np
            self.weights = torch.from_numpy(w_np).to(self.device, dtype=dtype)
        else:
            self.weights_np = np.ones(self.R, dtype=np.float64)
            self.weights = None

        if c_shift is not None:
            c_ord = np.concatenate([np.asarray(c_shift[i], dtype=np.float64) for i in perm])
            self.c_shift_np = c_ord
            self.c_shift = torch.from_numpy(c_ord).to(self.device, dtype=dtype)
        else:
            self.c_shift_np = None
            self.c_shift = None

        if delta_explicit is not None:
            d_ord = np.concatenate([np.asarray(delta_explicit[i], dtype=np.float64) for i in perm])
            self.delta_np = d_ord
            self.delta_csr = torch.from_numpy(d_ord).to(self.device, dtype=dtype)
        else:
            self.delta_np = None
            self.delta_csr = None

        # Tier-4 CUB workspace
        self.off2 = self.n_t1
        self.off3 = self.n_t1 + self.n_t2
        self.off3a = self.off3
        self.off3b = self.off3 + self.n_t3a
        self.off4 = self.off3b + self.n_t3b
        if self.n_t4 > 0:
            self.base_offset_t4 = int(ptr_np[self.off4])
            self.nnz_t4 = int(self.nnz - self.base_offset_t4)
            rel_off = (ptr_np[self.off4:] - self.base_offset_t4).astype(np.int32)
            self.rel_offsets_t4 = torch.from_numpy(rel_off).to(self.device)
            self.edge_of_elem_t4 = torch.from_numpy(edge_of_elem_np[self.base_offset_t4:]).to(self.device)
            if dtype == torch.float64:
                tb = max(
                    self.lib.lib.tier4_sort_temp_bytes_f64(self.n_t4, self.nnz_t4),
                    self.lib.lib.tier4_sort_keys_temp_bytes_f64(self.n_t4, self.nnz_t4),
                )
            else:
                tb = self.lib.lib.tier4_sort_temp_bytes_f32(self.n_t4, self.nnz_t4)
            self.t4_temp_bytes = int(max(tb, 256))
            self.t4_d_temp = torch.empty(self.t4_temp_bytes, dtype=torch.uint8, device=self.device)
            self.t4_keys_in = torch.empty(self.nnz_t4, dtype=dtype, device=self.device)
            self.t4_keys_out = torch.empty(self.nnz_t4, dtype=dtype, device=self.device)
            self.t4_idxs_in = torch.empty(self.nnz_t4, dtype=torch.int32, device=self.device)
            self.t4_idxs_out = torch.empty(self.nnz_t4, dtype=torch.int32, device=self.device)
            self.t4_scratch_sum = torch.empty(self.nnz_t4, dtype=dtype, device=self.device)
            self.t4_scratch_cnt = torch.empty(self.nnz_t4, dtype=torch.int32, device=self.device)
            self.t4_scratch_next = torch.empty(self.nnz_t4, dtype=torch.int32, device=self.device)
            self.t4_x_pava = torch.empty(self.nnz_t4, dtype=dtype, device=self.device)
        else:
            self.base_offset_t4 = self.nnz
            self.nnz_t4 = 0
            self.rel_offsets_t4 = None
            self.t4_temp_bytes = 0
            self.t4_d_temp = None
            self.t4_keys_in = None
            self.t4_keys_out = None
            self.t4_scratch_next = None

        # Preallocated buffer for Lovasz per-edge sums
        self._lovasz_buf = torch.empty(self.R, dtype=torch.float64, device=self.device)

    @classmethod
    def from_csr_arrays(
        cls,
        num_nodes: int,
        ptr_raw: np.ndarray,
        node_idx_raw: np.ndarray,
        cut_type: int = CUT_SQRT_SYM,
        weights: Optional[np.ndarray] = None,
        dtype: torch.dtype = torch.float64,
        device: str = "cuda",
        hub_thresh: int = 64,
        t3_max: int = 512,
    ) -> "CSRHypergraph":
        """Vectorized zero-Python-loop CSR constructor for million-scale hypergraphs (e.g., amazon-reviews)."""
        obj = cls.__new__(cls)
        obj.N = int(num_nodes)
        R = len(ptr_raw) - 1
        obj.R = int(R)
        obj.cut_type = int(cut_type)
        obj.dtype = dtype
        obj.device = torch.device(device)
        obj.lib = BasePolyLib.get()

        sizes = np.diff(ptr_raw).astype(np.int64)
        eff_t3 = min(512, max(32, int(t3_max)))
        t3a_lim = min(128, eff_t3)
        t1 = np.where(sizes <= 8)[0]
        t2 = np.where((sizes > 8) & (sizes <= 32))[0]
        t3a = np.where((sizes > 32) & (sizes <= t3a_lim))[0]
        t3b = np.where((sizes > t3a_lim) & (sizes <= eff_t3))[0]
        t4 = np.where(sizes > eff_t3)[0]
        perm = np.concatenate([t1, t2, t3a, t3b, t4])
        obj.edge_perm = perm
        obj.n_t1, obj.n_t2, obj.n_t3a, obj.n_t3b, obj.n_t4 = len(t1), len(t2), len(t3a), len(t3b), len(t4)
        obj.n_t3 = obj.n_t3a + obj.n_t3b

        ordered_sizes = sizes[perm]
        ptr_np = np.zeros(R + 1, dtype=np.int64)
        np.cumsum(ordered_sizes, out=ptr_np[1:])
        obj.nnz = int(ptr_np[-1])

        # Reorder node_idx_raw in O(nnz) using Numba
        node_idx_np = _reorder_csr_numba(ptr_raw, node_idx_raw, perm, ptr_np)
        edge_of_elem_np = np.repeat(np.arange(R, dtype=np.int32), ordered_sizes)

        obj.ptr_np = ptr_np
        obj.node_idx_np = node_idx_np
        obj.sizes_np = ordered_sizes
        obj.edge_of_elem_np = edge_of_elem_np

        deg_np = np.bincount(node_idx_np, minlength=obj.N).astype(np.int64)
        obj.deg_np = deg_np
        obj.d_max = int(deg_np.max()) if obj.N > 0 else 0
        obj.d_min_nz = int(deg_np[deg_np > 0].min()) if np.any(deg_np > 0) else 0
        obj.k_max = int(ordered_sizes.max()) if R > 0 else 0
        obj.k_med = float(np.median(ordered_sizes)) if R > 0 else 0.0

        node_ptr_np = np.zeros(obj.N + 1, dtype=np.int64)
        np.cumsum(deg_np, out=node_ptr_np[1:])
        order_by_node = _build_transpose_csr_numba(node_idx_np, node_ptr_np)
        small_ids_np = np.where(deg_np <= hub_thresh)[0].astype(np.int32)
        hub_ids_np = np.where(deg_np > hub_thresh)[0].astype(np.int32)

        obj.ptr = torch.from_numpy(ptr_np).to(obj.device)
        obj.node_idx = torch.from_numpy(node_idx_np).to(obj.device)
        obj.sizes = torch.from_numpy(ordered_sizes).to(obj.device, dtype=dtype)
        obj.deg = torch.from_numpy(deg_np).to(obj.device, dtype=dtype)
        obj.edge_of_elem = torch.from_numpy(edge_of_elem_np).to(obj.device)

        obj.node_ptr = torch.from_numpy(node_ptr_np).to(obj.device)
        obj.elem_idx_by_node = torch.from_numpy(order_by_node).to(obj.device)
        obj.small_ids = torch.from_numpy(small_ids_np).to(obj.device)
        obj.hub_ids = torch.from_numpy(hub_ids_np).to(obj.device)
        obj.num_small = len(small_ids_np)
        obj.num_hubs = len(hub_ids_np)

        if weights is not None:
            w_np = np.asarray(weights, dtype=np.float64)[perm]
            obj.weights_np = w_np
            obj.weights = torch.from_numpy(w_np).to(obj.device, dtype=dtype)
        else:
            obj.weights_np = np.ones(R, dtype=np.float64)
            obj.weights = None

        obj.c_shift_np = None
        obj.c_shift = None
        obj.delta_np = None
        obj.delta_csr = None

        obj.off2 = obj.n_t1
        obj.off3 = obj.n_t1 + obj.n_t2
        obj.off3a = obj.off3
        obj.off3b = obj.off3 + obj.n_t3a
        obj.off4 = obj.off3b + obj.n_t3b
        if obj.n_t4 > 0:
            obj.base_offset_t4 = int(ptr_np[obj.off4])
            obj.nnz_t4 = int(obj.nnz - obj.base_offset_t4)
            rel_off = (ptr_np[obj.off4:] - obj.base_offset_t4).astype(np.int32)
            obj.rel_offsets_t4 = torch.from_numpy(rel_off).to(obj.device)
            obj.edge_of_elem_t4 = torch.from_numpy(edge_of_elem_np[obj.base_offset_t4:]).to(obj.device)
            if dtype == torch.float64:
                tb = max(
                    obj.lib.lib.tier4_sort_temp_bytes_f64(obj.n_t4, obj.nnz_t4),
                    obj.lib.lib.tier4_sort_keys_temp_bytes_f64(obj.n_t4, obj.nnz_t4),
                )
            else:
                tb = obj.lib.lib.tier4_sort_temp_bytes_f32(obj.n_t4, obj.nnz_t4)
            obj.t4_temp_bytes = int(max(tb, 256))
            obj.t4_d_temp = torch.empty(obj.t4_temp_bytes, dtype=torch.uint8, device=obj.device)
            obj.t4_keys_in = torch.empty(obj.nnz_t4, dtype=dtype, device=obj.device)
            obj.t4_keys_out = torch.empty(obj.nnz_t4, dtype=dtype, device=obj.device)
            obj.t4_idxs_in = torch.empty(obj.nnz_t4, dtype=torch.int32, device=obj.device)
            obj.t4_idxs_out = torch.empty(obj.nnz_t4, dtype=torch.int32, device=obj.device)
            obj.t4_scratch_sum = torch.empty(obj.nnz_t4, dtype=dtype, device=obj.device)
            obj.t4_scratch_cnt = torch.empty(obj.nnz_t4, dtype=torch.int32, device=obj.device)
            obj.t4_scratch_next = torch.empty(obj.nnz_t4, dtype=torch.int32, device=obj.device)
            obj.t4_x_pava = torch.empty(obj.nnz_t4, dtype=dtype, device=obj.device)
        else:
            obj.base_offset_t4 = obj.nnz
            obj.nnz_t4 = 0
            obj.rel_offsets_t4 = None
            obj.t4_temp_bytes = 0
            obj.t4_d_temp = None
            obj.t4_keys_in = None
            obj.t4_keys_out = None
            obj.t4_scratch_next = None

        obj._lovasz_buf = torch.empty(R, dtype=torch.float64, device=obj.device)
        return obj

    def _stream(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

    def kt_mul(
        self,
        y: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        elem_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty(self.N, dtype=self.dtype, device=self.device)
        fn = self.lib.lib.launch_kt_mul_f64 if self.dtype == torch.float64 else self.lib.lib.launch_kt_mul_f32
        fn(
            self.num_small, _ptr(self.small_ids),
            self.num_hubs, _ptr(self.hub_ids),
            _ptr(self.node_ptr), _ptr(self.elem_idx_by_node),
            _ptr(y), _ptr(elem_w), _ptr(out), self._stream(),
        )
        return out

    def project(
        self,
        y_in: torch.Tensor,
        y_out: Optional[torch.Tensor] = None,
        x_bar: Optional[torch.Tensor] = None,
        a_y: Optional[torch.Tensor] = None,
        a_x: Optional[torch.Tensor] = None,
        u_out: Optional[torch.Tensor] = None,
        drs_inv_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if y_out is None:
            y_out = torch.empty_like(y_in)
        is_f64 = self.dtype == torch.float64
        stream = self._stream()
        eb = 8 if is_f64 else 4

        def slice_ptr(t: Optional[torch.Tensor], off: int, elem_bytes: int = eb) -> ctypes.c_void_p:
            if t is None:
                return ctypes.c_void_p(0)
            return ctypes.c_void_p(t.data_ptr() + off * elem_bytes)

        if self.n_t1 > 0:
            fn = self.lib.lib.launch_proj_tier1_f64 if is_f64 else self.lib.lib.launch_proj_tier1_f32
            fn(
                self.n_t1, _ptr(self.ptr), _ptr(self.node_idx),
                _ptr(y_in), _ptr(x_bar), _ptr(a_y), _ptr(a_x),
                _ptr(self.weights), _ptr(self.c_shift), _ptr(self.delta_csr),
                self.cut_type, _ptr(y_out), _ptr(u_out), _ptr(drs_inv_a), stream,
            )
        if self.n_t2 > 0:
            fn = self.lib.lib.launch_proj_tier2_f64 if is_f64 else self.lib.lib.launch_proj_tier2_f32
            fn(
                self.n_t2, slice_ptr(self.ptr, self.off2, 8), _ptr(self.node_idx),
                _ptr(y_in), _ptr(x_bar), slice_ptr(a_y, self.off2), slice_ptr(a_x, self.off2),
                slice_ptr(self.weights, self.off2), _ptr(self.c_shift), _ptr(self.delta_csr),
                self.cut_type, _ptr(y_out), _ptr(u_out), slice_ptr(drs_inv_a, self.off2), stream,
            )
        if self.n_t3a > 0:
            fn = self.lib.lib.launch_proj_tier3a_f64 if is_f64 else self.lib.lib.launch_proj_tier3a_f32
            fn(
                self.n_t3a, slice_ptr(self.ptr, self.off3a, 8), _ptr(self.node_idx),
                _ptr(y_in), _ptr(x_bar), slice_ptr(a_y, self.off3a), slice_ptr(a_x, self.off3a),
                slice_ptr(self.weights, self.off3a), _ptr(self.c_shift), _ptr(self.delta_csr),
                self.cut_type, _ptr(y_out), _ptr(u_out), slice_ptr(drs_inv_a, self.off3a), stream,
            )
        if self.n_t3b > 0:
            fn = self.lib.lib.launch_proj_tier3b_f64 if is_f64 else self.lib.lib.launch_proj_tier3b_f32
            fn(
                self.n_t3b, slice_ptr(self.ptr, self.off3b, 8), _ptr(self.node_idx),
                _ptr(y_in), _ptr(x_bar), slice_ptr(a_y, self.off3b), slice_ptr(a_x, self.off3b),
                slice_ptr(self.weights, self.off3b), _ptr(self.c_shift), _ptr(self.delta_csr),
                self.cut_type, _ptr(y_out), _ptr(u_out), slice_ptr(drs_inv_a, self.off3b), stream,
            )
        if self.n_t4 > 0:
            fn = self.lib.lib.launch_proj_tier4_f64 if is_f64 else self.lib.lib.launch_proj_tier4_f32
            fn(
                self.n_t4, self.nnz_t4, self.base_offset_t4,
                _ptr(self.ptr), slice_ptr(self.ptr, self.off4, 8), _ptr(self.rel_offsets_t4),
                _ptr(self.edge_of_elem_t4), _ptr(self.node_idx),
                _ptr(y_in), _ptr(x_bar), _ptr(a_y), _ptr(a_x),
                slice_ptr(self.weights, self.off4), _ptr(self.c_shift), _ptr(self.delta_csr),
                self.cut_type, _ptr(y_out), _ptr(u_out), _ptr(drs_inv_a),
                _ptr(self.t4_d_temp), self.t4_temp_bytes,
                _ptr(self.t4_keys_in), _ptr(self.t4_keys_out),
                _ptr(self.t4_idxs_in), _ptr(self.t4_idxs_out),
                _ptr(self.t4_scratch_sum), _ptr(self.t4_scratch_cnt), _ptr(self.t4_scratch_next), _ptr(self.t4_x_pava),
                stream,
            )
        return y_out

    def lovasz_eval_f64(self, x_f64: torch.Tensor) -> float:
        """Exact FP64 Lovasz extension sum_r hat_f_r(x_{S_r})."""
        assert self.dtype == torch.float64, "Use FP64 CSRHypergraph for exact FP64 certificate"
        self.lib.lib.launch_lovasz_tiers_v2_f64(
            self.n_t1, self.n_t2, self.n_t3a, self.n_t3b, self.n_t4, self.nnz_t4, self.base_offset_t4,
            _ptr(self.ptr), _ptr(self.rel_offsets_t4), _ptr(self.node_idx),
            _ptr(x_f64), _ptr(self.weights), _ptr(self.c_shift), _ptr(self.delta_csr),
            self.cut_type, _ptr(self._lovasz_buf),
            _ptr(self.t4_d_temp), self.t4_temp_bytes, _ptr(self.t4_keys_in), _ptr(self.t4_keys_out),
            self._stream(),
        )
        return float(self._lovasz_buf.sum().item())

    def qdsfm_certificate(self, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, kty: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        Compute exact primal-dual QDSFM certificate in FP64.
        Problem: min_x 0.5*||x||^2 + c^T x + sum_r hat_f_r(x_{S_r})
        Dual:    max_{y in B} -0.5*||c + K^T y||^2
        Also evaluates exact recovered primal x_hat = -(c + K^T y) for cancellation-free gap:
          gap_rec = sum_r (hat_f_r(x_hat_{S_r}) - <x_hat_{S_r}, y^{(r)}>) >= 0.
        """
        if kty is None:
            kty = self.kt_mul(y)
        x_hat = -(c + kty)
        # Dual objective D0(y) = -0.5 * ||c + K^T y||^2 = -0.5 * ||x_hat||^2
        dual_obj = -0.5 * float(torch.dot(x_hat, x_hat).item())
        # Direct primal P0(x)
        lov_x = self.lovasz_eval_f64(x)
        primal_x = 0.5 * float(torch.dot(x, x).item()) + float(torch.dot(c, x).item()) + lov_x
        gap_direct = max(0.0, primal_x - dual_obj)
        # Recovered primal P0(x_hat)
        lov_xhat = self.lovasz_eval_f64(x_hat)
        # Cancellation-free gap: sum_r hat_f_r(x_hat) - <x_hat, K^T y>
        gap_rec = lov_xhat - float(torch.dot(x_hat, kty).item())
        primal_xhat = dual_obj + gap_rec
        best_gap = min(gap_direct, max(0.0, gap_rec))
        best_primal = primal_xhat if gap_rec <= gap_direct else primal_x
        scale = max(1.0, abs(dual_obj), abs(best_primal))
        return {
            "primal_obj": best_primal,
            "dual_obj": dual_obj,
            "abs_gap": best_gap,
            "rel_gap": best_gap / scale,
            "gap_direct": gap_direct,
            "gap_rec": gap_rec,
        }

    def dsfm_certificate(self, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, kty: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """Exact Lovasz continuous + exact discrete superlevel DSFM certificate in FP64."""
        if kty is None:
            kty = self.kt_mul(y)
        x_cl = torch.clamp(x, 0.0, 1.0)
        lov_x = self.lovasz_eval_f64(x_cl)
        primal_cont = float(torch.dot(c, x_cl).item()) + lov_x
        dual_lb = float(torch.clamp(c + kty, max=0.0).sum().item())
        cont_gap = max(0.0, primal_cont - dual_lb)

        # Exact O(nnz) discrete superlevel sweep on CPU Numba
        order = torch.argsort(x_cl, descending=True).cpu().numpy().astype(np.int32)
        c_np = c.detach().cpu().numpy().astype(np.float64)
        best_disc, best_m = cpu_discrete_sweep_numba(
            order, c_np, self.node_ptr.cpu().numpy(), self.elem_idx_by_node.cpu().numpy(),
            self.edge_of_elem_np, self.sizes_np, self.weights_np, self.cut_type,
        )
        disc_gap = max(0.0, best_disc - dual_lb)
        scale = max(1.0, abs(dual_lb), abs(best_disc))
        return {
            "primal_cont": primal_cont,
            "discrete_obj": best_disc,
            "dual_lb": dual_lb,
            "cont_gap": cont_gap,
            "disc_gap": disc_gap,
            "rel_disc_gap": disc_gap / scale,
            "best_cut_size": int(best_m),
        }


# ============================================================================
# Exact Compiled CPU References (Numba)
# ============================================================================

@nb.njit(cache=True)
def _reorder_csr_numba(
    ptr_raw: np.ndarray,
    node_idx_raw: np.ndarray,
    perm: np.ndarray,
    ptr_new: np.ndarray,
) -> np.ndarray:
    nnz = ptr_new[-1]
    out = np.empty(nnz, dtype=np.int32)
    R = len(perm)
    for new_r in range(R):
        old_r = perm[new_r]
        s0 = ptr_raw[old_r]
        e0 = ptr_raw[old_r + 1]
        d0 = ptr_new[new_r]
        for j in range(e0 - s0):
            out[d0 + j] = node_idx_raw[s0 + j]
    return out


@nb.njit(cache=True)
def _build_transpose_csr_numba(node_idx: np.ndarray, node_ptr: np.ndarray) -> np.ndarray:
    nnz = len(node_idx)
    N = len(node_ptr) - 1
    cursor = node_ptr[:N].copy()
    out = np.empty(nnz, dtype=np.int32)
    for e in range(nnz):
        u = node_idx[e]
        out[cursor[u]] = e
        cursor[u] += 1
    return out

@nb.njit(cache=True)
def _cut_delta_cpu(k: int, j1: int, cut_type: int, w: float) -> float:
    if cut_type == 0:
        g1 = j1 if j1 < (k - j1) else (k - j1)
        j0 = j1 - 1
        g0 = j0 if j0 < (k - j0) else (k - j0)
        return w * (g1 - g0)
    elif cut_type == 1:
        return w * (math.sqrt(j1 * (k - j1)) - math.sqrt((j1 - 1) * (k - j1 + 1)))
    elif cut_type == 2:
        return w * (math.sqrt(j1) - math.sqrt(j1 - 1))
    else:
        return w * (math.log(1.0 + j1) - math.log(1.0 + j1 - 1))


@nb.njit(cache=True)
def cpu_pava_desc_numba(w: np.ndarray) -> np.ndarray:
    k = len(w)
    p_sum = np.empty(k, dtype=np.float64)
    p_cnt = np.empty(k, dtype=np.int64)
    top = 0
    for j in range(k):
        s = w[j]
        c = 1
        while top > 0 and (p_sum[top - 1] / p_cnt[top - 1]) < (s / c):
            top -= 1
            s += p_sum[top]
            c += p_cnt[top]
        p_sum[top] = s
        p_cnt[top] = c
        top += 1
    out = np.empty(k, dtype=np.float64)
    pos = 0
    for b in range(top):
        mean = p_sum[b] / p_cnt[b]
        for _ in range(p_cnt[b]):
            out[pos] = mean
            pos += 1
    return out


@nb.njit(cache=True)
def cpu_proj_csr_numba(
    ptr: np.ndarray,
    v_in: np.ndarray,
    weights: np.ndarray,
    cut_type: int,
) -> np.ndarray:
    R = len(ptr) - 1
    y_out = np.empty_like(v_in)
    for r in range(R):
        s = ptr[r]
        e = ptr[r + 1]
        k = e - s
        v = v_in[s:e]
        order = np.argsort(-v)
        u = v[order]
        w_arr = np.empty(k, dtype=np.float64)
        wr = weights[r]
        for j in range(k):
            w_arr[j] = u[j] - _cut_delta_cpu(k, j + 1, cut_type, wr)
        x_pava = cpu_pava_desc_numba(w_arr)
        for j in range(k):
            y_out[s + order[j]] = u[j] - x_pava[j]
    return y_out


@nb.njit(cache=True)
def cpu_discrete_sweep_numba(
    order: np.ndarray,
    c: np.ndarray,
    node_ptr: np.ndarray,
    elem_idx_by_node: np.ndarray,
    edge_of_elem: np.ndarray,
    edge_sizes: np.ndarray,
    edge_weights: np.ndarray,
    cut_type: int,
) -> Tuple[float, int]:
    N = len(order)
    R = len(edge_sizes)
    cnt = np.zeros(R, dtype=np.int64)
    cur = 0.0
    best = 0.0
    best_m = 0
    for m in range(N):
        u = order[m]
        cur += c[u]
        p0 = node_ptr[u]
        p1 = node_ptr[u + 1]
        for p in range(p0, p1):
            r = edge_of_elem[elem_idx_by_node[p]]
            cnt[r] += 1
            cur += _cut_delta_cpu(int(edge_sizes[r]), int(cnt[r]), cut_type, edge_weights[r])
        if cur < best:
            best = cur
            best_m = m + 1
    return best, best_m


@nb.njit(cache=True)
def _psi_cpu(s: float, W: float, mnp_type: int) -> float:
    if s <= 0.0:
        return 0.0
    if mnp_type == 0:
        return math.sqrt(s)
    elif mnp_type == 1:
        return math.log1p(s)
    elif mnp_type == 2:
        rem = W - s
        return math.sqrt(s * rem) if rem > 1e-14 * W else 0.0
    else:
        rem = W - s
        if rem <= 0.0:
            return 0.0
        return s if s < rem else rem


@nb.njit(cache=True)
def cpu_mnp_single_numba(
    v: np.ndarray,
    a: np.ndarray,
    w_r: float,
    mnp_type: int,
    max_iters: int = 400,
    tol_gap: float = 1e-26,
) -> np.ndarray:
    k = len(v)
    W = np.sum(a)
    Q = np.zeros((k + 2, k), dtype=np.float64)
    lam = np.zeros(k + 2, dtype=np.float64)

    # Initial extreme point (order 0..k-1)
    pref = 0.0
    for i in range(k):
        prev = pref
        pref += a[i]
        p_hi = W if i == k - 1 else pref
        f_hi = 0.0 if (i == k - 1 and mnp_type >= 2) else _psi_cpu(p_hi, W, mnp_type)
        f_lo = 0.0 if i == 0 else _psi_cpu(prev, W, mnp_type)
        Q[0, i] = w_r * (f_hi - f_lo) - v[i]
    lam[0] = 1.0
    m = 1
    x = Q[0].copy()

    for _ in range(max_iters):
        order = np.argsort(x)
        q = np.empty(k, dtype=np.float64)
        pref = 0.0
        for idx in range(k):
            ii = order[idx]
            prev = pref
            pref += a[ii]
            p_hi = W if idx == k - 1 else pref
            f_hi = 0.0 if (idx == k - 1 and mnp_type >= 2) else _psi_cpu(p_hi, W, mnp_type)
            f_lo = 0.0 if idx == 0 else _psi_cpu(prev, W, mnp_type)
            q[ii] = w_r * (f_hi - f_lo) - v[ii]

        x2 = np.dot(x, x)
        gap = np.dot(x, x - q)
        if gap <= tol_gap * max(1.0, x2):
            break

        if m >= k + 1:
            break
        Q[m] = q
        lam[m] = 0.0
        m += 1

        # Minor loop
        for _minor in range(64):
            if m <= 1:
                lam[0] = 1.0
                break
            d = m - 1
            D = np.empty((d, k), dtype=np.float64)
            for i in range(d):
                D[i] = Q[i + 1] - Q[0]
            G = D @ D.T
            rhs = -(D @ Q[0])
            diag_max = 0.0
            for i in range(d):
                if G[i, i] > diag_max:
                    diag_max = G[i, i]
            # Cholesky with tiny machine-epsilon jitter fallback
            L = np.zeros((d, d), dtype=np.float64)
            ok = False
            for attempt in range(2):
                jit = 0.0 if attempt == 0 else 1e-22 * (diag_max + 1.0)
                ok = True
                for i in range(d):
                    for j in range(i + 1):
                        s = G[i, j] + (jit if i == j else 0.0)
                        for t in range(j):
                            s -= L[i, t] * L[j, t]
                        if i == j:
                            if s <= 1e-28:
                                ok = False
                                break
                            L[i, i] = math.sqrt(s)
                        else:
                            L[i, j] = s / L[j, j]
                    if not ok:
                        break
                if ok:
                    break
            if not ok:
                m -= 1
                break
            z = np.empty(d, dtype=np.float64)
            for i in range(d):
                s = rhs[i]
                for t in range(i):
                    s -= L[i, t] * z[t]
                z[i] = s / L[i, i]
            beta = np.empty(d, dtype=np.float64)
            for i in range(d - 1, -1, -1):
                s = z[i]
                for t in range(i + 1, d):
                    s -= L[t, i] * beta[t]
                beta[i] = s / L[i, i]
            alpha = np.empty(m, dtype=np.float64)
            alpha[1:] = beta
            alpha[0] = 1.0 - np.sum(beta)
            if np.min(alpha) > 1e-15:
                lam[:m] = alpha
                break
            theta = 1.0
            for i in range(m):
                if alpha[i] <= 1e-15:
                    denom = lam[i] - alpha[i]
                    if denom > 0.0:
                        cand = lam[i] / denom
                        if cand < theta:
                            theta = cand
            new_m = 0
            lsum = 0.0
            for i in range(m):
                nl = lam[i] + theta * (alpha[i] - lam[i])
                if nl > 1e-15:
                    if new_m != i:
                        Q[new_m] = Q[i]
                    lam[new_m] = nl
                    lsum += nl
                    new_m += 1
            if new_m == 0:
                new_m = 1
                lam[0] = 1.0
            else:
                lam[:new_m] /= lsum
            m = new_m

        x = np.zeros(k, dtype=np.float64)
        for i in range(m):
            x += lam[i] * Q[i]
    return x + v


@nb.njit(cache=True)
def check_base_polytope_kkt_2k(y: np.ndarray, v: np.ndarray, a: np.ndarray, w_r: float, mnp_type: int) -> Tuple[float, float, float]:
    """Exhaustive 2^k KKT check for k <= 16:
    Returns (max_subset_viol, eq_viol, vi_viol).
    """
    k = len(y)
    W = np.sum(a)
    max_sub_viol = 0.0
    n_masks = 1 << k
    for mask in range(1, n_masks):
        s_a = 0.0
        s_y = 0.0
        for i in range(k):
            if (mask >> i) & 1:
                s_a += a[i]
                s_y += y[i]
        fval = w_r * _psi_cpu(s_a, W, mnp_type)
        viol = s_y - fval
        if mask == n_masks - 1:
            eq_viol = abs(viol)
        else:
            if viol > max_sub_viol:
                max_sub_viol = viol
    # Variational inequality: for optimality of y = argmin_{z in B(f)} 0.5||z-v||^2,
    # min_{z in B(f)} <y - v, z> >= <y - v, y>.
    # Compute min_{z in B(f)} <y - v, z> via Edmonds greedy!
    grad = y - v
    order = np.argsort(grad)
    min_dot = 0.0
    pref = 0.0
    for idx in range(k):
        ii = order[idx]
        prev = pref
        pref += a[ii]
        q_ii = w_r * (_psi_cpu(pref, W, mnp_type) - _psi_cpu(prev, W, mnp_type))
        min_dot += grad[ii] * q_ii
    cur_dot = np.dot(grad, y)
    vi_viol = max(0.0, cur_dot - min_dot)
    return max_sub_viol, eq_viol, vi_viol


@nb.njit(cache=True)
def cpu_incidence_rcdm_qdsfm_numba(
    N: int,
    ptr: np.ndarray,
    node_idx: np.ndarray,
    weights: np.ndarray,
    cut_type: int,
    c: np.ndarray,
    n_sweeps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact compiled CPU Cyclic/Randomized Block Coordinate Descent (Incidence-RCDM / BCD,
    Li & Milenkovic NeurIPS 2018 arXiv:1803.03851) for QDSFM:
      min_{y^{(r)} in B(f_r)} 0.5 * ||c + sum_r E_r y^{(r)}||^2
    In each step for factor r, exact block update:
      y^{(r)} <- Pi_{B(f_r)}( y^{(r)} - (c + K^T y)_{S_r} )
    """
    R = len(ptr) - 1
    nnz = len(node_idx)
    y = np.zeros(nnz, dtype=np.float64)
    # Initialize y_r to feasible extreme point (zero-order)
    a_vec = c.copy()  # a_vec = c + K^T y
    for r in range(R):
        s = ptr[r]
        e = ptr[r + 1]
        k = e - s
        wr = weights[r]
        for j in range(k):
            dj = _cut_delta_cpu(k, j + 1, cut_type, wr)
            y[s + j] = dj
            a_vec[node_idx[s + j]] += dj

    for _sweep in range(n_sweeps):
        for r in range(R):
            s = ptr[r]
            e = ptr[r + 1]
            k = e - s
            wr = weights[r]
            v = np.empty(k, dtype=np.float64)
            for j in range(k):
                u = node_idx[s + j]
                v[j] = y[s + j] - a_vec[u]
            order = np.argsort(-v)
            u_sort = v[order]
            w_arr = np.empty(k, dtype=np.float64)
            for j in range(k):
                w_arr[j] = u_sort[j] - _cut_delta_cpu(k, j + 1, cut_type, wr)
            x_pava = cpu_pava_desc_numba(w_arr)
            for j in range(k):
                orig = order[j]
                new_y = u_sort[j] - x_pava[j]
                diff = new_y - y[s + orig]
                y[s + orig] = new_y
                a_vec[node_idx[s + orig]] += diff
    return -(a_vec), y


# ============================================================================
# GPU Splitting Solvers (All Strictly Matched on Same CSR Fused Kernel)
# ============================================================================

def _factor_weights_gpu(hg: CSRHypergraph, mode: str) -> torch.Tensor:
    """Factor-scalar dual metric weights w_fac[r] > 0 (before global sigma_0)."""
    if mode == "const":
        return torch.ones(hg.R, dtype=hg.dtype, device=hg.device)
    elif mode == "k_inv_half":
        return torch.rsqrt(hg.sizes.clamp_min(1.0))
    elif mode == "k_inv":
        return 1.0 / hg.sizes.clamp_min(1.0)
    elif mode == "k_pow_025":
        return hg.sizes.clamp_min(1.0).pow(-0.25)
    elif mode == "k_pow_half":
        return torch.sqrt(hg.sizes.clamp_min(1.0))
    else:
        raise ValueError(f"Unknown factor_weight_mode: {mode}")


def solve_pdhg_family(
    hg: CSRHypergraph,
    c: torch.Tensor,
    problem: str = "qdsfm",            # "qdsfm" or "dsfm"
    precond: str = "isometry",         # "isometry" or "unprecond"
    factor_weight_mode: str = "const", # "const" (PC-2011), "k_inv_half", "k_inv", ...
    use_halpern: bool = True,
    use_restart: bool = True,
    use_adaptive_sigma: bool = True,
    reflection_rho: float = 1.5,       # 1.0 = Halpern, 1.5..1.8 = reflected Halpern
    sigma0_init: Optional[float] = None,
    eta: float = 0.99,
    max_iters: int = 5000,
    tol_gap: float = 1e-8,
    check_every: int = 25,
    time_limit_s: float = 30.0,
) -> Dict:
    """Unified PDHG engine covering:
    - BasePoly-GPU Inc-rHPDHG (precond='isometry', halpern=True, restart=True, adaptive_sigma=True)
    - PC-2011+rHPDHG (same with factor_weight_mode='const')
    - PC-2011-Vanilla (precond='isometry', factor_weight_mode='const', halpern=False, restart=False, adaptive_sigma=False)
    - Veto-1A (precond='unprecond', halpern=True, restart=True, adaptive_sigma=True)
    - Veto-1B-PDHG (precond='unprecond', halpern=False, restart=False, adaptive_sigma=False)
    """
    device = hg.device
    dtype = hg.dtype
    N, R, nnz = hg.N, hg.R, hg.nnz

    if precond == "isometry":
        w_fac = _factor_weights_gpu(hg, factor_weight_mode)
        # d_x[i] = sum_{r ni i} w_fac[r]
        w_elem = w_fac[hg.edge_of_elem]
        d_x = hg.kt_mul(w_elem).clamp_min(1e-12)
        d_y_inv = 1.0 / w_fac  # Sigma^{-1} = sigma0^{-1} * diag(d_y_inv)
    else:
        w_fac = torch.ones(R, dtype=dtype, device=device)
        d_x = torch.full((N,), float(max(hg.d_max, 1)), dtype=dtype, device=device)
        d_y_inv = torch.ones(R, dtype=dtype, device=device)

    if sigma0_init is None:
        # Principled scale-invariant initialization for QDSFM: balance tau_med ~ 1 => sigma0 ~ 1 / median(d_x)
        if problem == "qdsfm" and use_adaptive_sigma:
            d_med = float(torch.median(d_x).item())
            sigma0 = 1.0 / max(1.0, math.sqrt(d_med))
        else:
            sigma0 = 1.0
    else:
        sigma0 = float(sigma0_init)
    sigma_vec = sigma0 * w_fac
    tau_vec = eta / (sigma0 * d_x)

    x = torch.zeros(N, dtype=dtype, device=device)
    y = torch.zeros(nnz, dtype=dtype, device=device)
    # Initialize y feasible by projecting 0
    y = hg.project(y)

    x_anchor = x.clone()
    y_anchor = y.clone()
    x_next = torch.empty_like(x)
    x_bar = torch.empty_like(x)
    y_next = torch.empty_like(y)
    kty = torch.empty(N, dtype=dtype, device=device)

    inner_t = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    restarts = 0
    history = []

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    cert = None
    best_gap = float("inf")
    best_rel_gap = float("inf")
    best_x = None
    best_y = None
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        hg.kt_mul(y, out=kty)

        # Primal proximal update
        if problem == "qdsfm":
            # min 0.5*x^2 + (c + kty)^T x + 1/(2*tau)*(x - x_old)^2
            # => x_next = (x - tau*(c + kty)) / (1 + tau)
            x_next = (x - tau_vec * (c + kty)) / (1.0 + tau_vec)
        else:
            x_next = torch.clamp(x - tau_vec * (c + kty), 0.0, 1.0)

        # Extrapolation
        x_bar = 2.0 * x_next - x

        # Fused dual update + exact CSR base-polytope projection
        hg.project(y, y_out=y_next, x_bar=x_bar, a_x=sigma_vec)

        # Compute fixed-point residual BEFORE Halpern update on check iterations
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
            if reflection_rho == 1.0:
                x = wt_anch * x_anchor + wt_ref * x_next
                y = wt_anch * y_anchor + wt_ref * y_next
            else:
                x = wt_anch * x_anchor + wt_ref * ((1.0 - reflection_rho) * x + reflection_rho * x_next)
                y = wt_anch * y_anchor + wt_ref * ((1.0 - reflection_rho) * y + reflection_rho * y_next)
        else:
            x, x_next = x_next, x
            y, y_next = y_next, y

        if it % check_every == 0 or it == max_iters:
            y_feas = y_next if use_halpern else y
            x_cur = x_next if use_halpern else x

            # Exact certificate (on feasible y_feas!)
            if dtype == torch.float64:
                if problem == "qdsfm":
                    cert = hg.qdsfm_certificate(x_cur, y_feas, c)
                    cur_gap = cert["abs_gap"]
                    cur_rel = cert["rel_gap"]
                else:
                    cert = hg.dsfm_certificate(x_cur, y_feas, c)
                    cur_gap = cert["disc_gap"]
                    cur_rel = cert["rel_disc_gap"]
            else:
                # FP32 mode: approximate fast residual; final check done in FP64 by caller
                hg.kt_mul(y_feas, out=kty)
                cur_gap = float(torch.norm(x_cur + c + kty).item())
                cur_rel = cur_gap / max(1.0, float(torch.norm(c).item()))
                cert = {"abs_gap": cur_gap, "rel_gap": cur_rel}

            if cur_gap < best_gap:
                best_gap = cur_gap
                best_rel_gap = cur_rel

            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_start
            history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "sigma0": sigma0})

            if cur_gap <= tol_gap:
                converged = True
                best_x = x_cur.clone()
                best_y = y_feas.clone()
                break
            if elapsed >= time_limit_s:
                best_x = x_cur.clone()
                best_y = y_feas.clone()
                break

            # Adaptive restart + primal weight balancing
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
                        # Balance ||x_cur - x_anchor||_{D_x} and ||y_feas - y_anchor||_{D_y}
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
    if best_x is None:
        best_x = (x_next if use_halpern else x).clone()
        best_y = (y_next if use_halpern else y).clone()

    return {
        "converged": converged,
        "iters": iters_done,
        "time_s": total_time,
        "restarts": restarts,
        "final_sigma0": sigma0,
        "best_gap": best_gap,
        "best_rel_gap": best_rel_gap,
        "cert": cert,
        "x": best_x,
        "y": best_y,
        "history": history,
    }


def solve_inc_hdrs(
    hg: CSRHypergraph,
    c: torch.Tensor,
    problem: str = "qdsfm",
    factor_weight_mode: str = "const",
    use_halpern: bool = True,
    use_restart: bool = True,
    use_adaptive_gamma: bool = True,
    reflection_rho: float = 1.5,
    gamma_init: float = 1.0,
    max_iters: int = 5000,
    tol_gap: float = 1e-8,
    check_every: int = 25,
    time_limit_s: float = 30.0,
) -> Dict:
    """Factor-Weighted Halpern Douglas-Rachford Splitting (Inc-HDRS) & Veto-1B Unweighted DRS."""
    device = hg.device
    dtype = hg.dtype
    N, R, nnz = hg.N, hg.R, hg.nnz

    w_fac = _factor_weights_gpu(hg, factor_weight_mode)
    w_elem = w_fac[hg.edge_of_elem]
    d_w = hg.kt_mul(w_elem).clamp_min(1e-12)

    gamma = float(gamma_init)
    a_y = -(w_fac / gamma)
    a_x = 2.0 * (w_fac / gamma)
    inv_a = gamma / w_fac

    u = torch.zeros(nnz, dtype=dtype, device=device)
    u_anchor = u.clone()
    x_anchor = torch.zeros(N, dtype=dtype, device=device)
    y_anchor = torch.zeros(nnz, dtype=dtype, device=device)
    u_drs = torch.empty_like(u)
    y_next = torch.empty_like(u)
    ktwu = torch.empty(N, dtype=dtype, device=device)

    inner_t = 0
    r_anchor = float("inf")
    r_prev = float("inf")
    restarts = 0
    history = []

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    cert = None
    best_gap = float("inf")
    best_rel_gap = float("inf")
    best_x = None
    best_y = None
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        hg.kt_mul(u, out=ktwu, elem_w=w_elem)
        if problem == "qdsfm":
            x_cons = (ktwu - gamma * c) / (gamma + d_w)
        else:
            x_cons = torch.clamp((ktwu - gamma * c) / d_w, 0.0, 1.0)

        # Fused: v = (w_r/gamma)*(2*x_cons - u), y_next = Pi_B(v), u_drs = x_cons - (gamma/w_r)*y_next
        hg.project(u, y_out=y_next, x_bar=x_cons, a_y=a_y, a_x=a_x, u_out=u_drs, drs_inv_a=inv_a)

        fp_res = 0.0
        if (it % check_every == 0 or it == max_iters) and use_halpern and use_restart:
            du = u_drs - u
            fp_res = math.sqrt(max(float(torch.dot(du * du, w_elem).item()), 0.0))

        if use_halpern:
            inner_t += 1
            wt_anch = 1.0 / (inner_t + 1.0)
            wt_ref = 1.0 - wt_anch
            if reflection_rho == 1.0:
                u = wt_anch * u_anchor + wt_ref * u_drs
            else:
                u = wt_anch * u_anchor + wt_ref * ((1.0 - reflection_rho) * u + reflection_rho * u_drs)
        else:
            # Standard DRS (or over-relaxed DRS if reflection_rho != 1)
            if reflection_rho == 1.0:
                u, u_drs = u_drs, u
            else:
                u = (1.0 - reflection_rho) * u + reflection_rho * u_drs

        if it % check_every == 0 or it == max_iters:

            if dtype == torch.float64:
                if problem == "qdsfm":
                    cert = hg.qdsfm_certificate(x_cons, y_next, c)
                    cur_gap = cert["abs_gap"]
                    cur_rel = cert["rel_gap"]
                else:
                    cert = hg.dsfm_certificate(x_cons, y_next, c)
                    cur_gap = cert["disc_gap"]
                    cur_rel = cert["rel_disc_gap"]
            else:
                kty = hg.kt_mul(y_next)
                cur_gap = float(torch.norm(x_cons + c + kty).item())
                cur_rel = cur_gap / max(1.0, float(torch.norm(c).item()))
                cert = {"abs_gap": cur_gap, "rel_gap": cur_rel}

            if cur_gap < best_gap:
                best_gap = cur_gap
                best_rel_gap = cur_rel

            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_start
            history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "gamma": gamma})

            if cur_gap <= tol_gap:
                converged = True
                best_x = x_cons.clone()
                best_y = y_next.clone()
                break
            if elapsed >= time_limit_s:
                best_x = x_cons.clone()
                best_y = y_next.clone()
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
                    if use_adaptive_gamma:
                        # Balance primal-dual step deltas ||x - x_anchor||_{d_w} and ||y - y_anchor||_{1/w}
                        dx_a = x_cons - x_anchor
                        dy_a = y_next - y_anchor
                        nx = math.sqrt(max(float(torch.dot(dx_a * dx_a, d_w).item()), 1e-30))
                        ny = math.sqrt(max(float(torch.dot(dy_a * dy_a, 1.0 / w_elem).item()), 1e-30))
                        if nx > 1e-14 and ny > 1e-14:
                            gam_star = nx / ny
                            gamma = math.exp(0.5 * math.log(gamma) + 0.5 * math.log(gam_star))
                            gamma = min(max(gamma, 1e-5), 1e5)
                            a_y = -(w_fac / gamma)
                            a_x = 2.0 * (w_fac / gamma)
                            inv_a = gamma / w_fac
                    # Exact shadow-variable warm-start at new gamma: u = K x_cons - (gamma/W) y_next
                    u = x_cons[hg.node_idx] - inv_a[hg.edge_of_elem] * y_next
                    u_anchor.copy_(u)
                    x_anchor.copy_(x_cons)
                    y_anchor.copy_(y_next)
                    inner_t = 0
                    r_anchor = float("inf")
                    r_prev = float("inf")
                    restarts += 1

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_start
    if best_x is None:
        best_x = x_cons.clone()
        best_y = y_next.clone()

    return {
        "converged": converged,
        "iters": iters_done,
        "time_s": total_time,
        "restarts": restarts,
        "final_gamma": gamma,
        "best_gap": best_gap,
        "best_rel_gap": best_rel_gap,
        "cert": cert,
        "x": best_x,
        "y": best_y,
        "history": history,
    }


def solve_dual_fista(
    hg: CSRHypergraph,
    c: torch.Tensor,
    backtrack: bool = False,
    restart: bool = True,
    max_iters: int = 5000,
    tol_gap: float = 1e-8,
    check_every: int = 25,
    time_limit_s: float = 30.0,
) -> Dict:
    """5-line Projected Dual-FISTA / APG on QDSFM dual:
      min_{y in B} 0.5 * ||c + K^T y||^2, grad(y) = K (c + K^T y)
    - backtrack=False: standard global L = d_max (exact Lipschitz constant of K K^T)
    - backtrack=True: adaptive local Lipschitz backtracking (Scheinberg-Goldfarb-Bai)
      + O'Donoghue-Candes gradient restart (strongest possible Dual-FISTA steelman!)
    """
    device = hg.device
    dtype = hg.dtype
    N, R, nnz = hg.N, hg.R, hg.nnz

    L_global = float(max(hg.d_max, 1))
    L = min(L_global, max(1.0, float(hg.deg.mean().item()) * 2.0)) if backtrack else L_global

    y = hg.project(torch.zeros(nnz, dtype=dtype, device=device))
    z = y.clone()
    y_next = torch.empty_like(y)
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
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        hg.kt_mul(z, out=ktz)
        res_z = c + ktz  # K^T z + c; grad = K res_z

        if not backtrack:
            step = -1.0 / L
            a_x = torch.full((R,), step, dtype=dtype, device=device)
            hg.project(z, y_out=y_next, x_bar=res_z, a_x=a_x)
        else:
            f_z = 0.5 * float(torch.dot(res_z, res_z).item())
            L = max(1.0, L * 0.9)
            while True:
                step = -1.0 / L
                a_x = torch.full((R,), step, dtype=dtype, device=device)
                hg.project(z, y_out=y_next, x_bar=res_z, a_x=a_x)
                hg.kt_mul(y_next, out=kty_next)
                res_next = c + kty_next
                f_next = 0.5 * float(torch.dot(res_next, res_next).item())
                diff_y = y_next - z
                # <grad(z), y_next - z> = <res_z, K^T(y_next - z)> = <res_z, kty_next - ktz>
                lin = float(torch.dot(res_z, kty_next - ktz).item())
                sq = float(torch.dot(diff_y, diff_y).item())
                if f_next <= f_z + lin + 0.5 * L * sq + 1e-12 * max(1.0, f_z) or L >= L_global:
                    break
                L = min(L * 2.0, L_global)
                bt_steps += 1

        # O'Donoghue-Candes adaptive gradient restart: <z - y_next, y_next - y> > 0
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
            x_hat = -(c + kty_next)
            cert = hg.qdsfm_certificate(x_hat, y, c, kty=kty_next)
            cur_gap = cert["abs_gap"]
            cur_rel = cert["rel_gap"]
            if cur_gap < best_gap:
                best_gap = cur_gap
                best_rel_gap = cur_rel
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_start
            history.append({"iter": it, "time_s": elapsed, "gap": cur_gap, "rel_gap": cur_rel, "L": L})
            if cur_gap <= tol_gap:
                converged = True
                break
            if elapsed >= time_limit_s:
                break

    torch.cuda.synchronize(device)
    total_time = time.perf_counter() - t_start
    hg.kt_mul(y, out=kty_next)
    x_hat = -(c + kty_next)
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
        "x": x_hat,
        "y": y,
        "history": history,
    }


def launch_mnp_warp_gpu(
    ptr: torch.Tensor,
    v_in: torch.Tensor,
    elem_w: torch.Tensor,
    clique_w: Optional[torch.Tensor] = None,
    mnp_type: int = 0,
    max_iters: int = 200,
    tol_gap: float = 1e-26,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lib = BasePolyLib.get()
    num_cliques = ptr.numel() - 1
    y_out = torch.empty_like(v_in)
    iters_out = torch.empty(num_cliques, dtype=torch.int32, device=v_in.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream(v_in.device).cuda_stream)
    lib.lib.launch_mnp_warp_f64(
        num_cliques, _ptr(ptr), _ptr(v_in), _ptr(elem_w), _ptr(clique_w),
        int(mnp_type), int(max_iters), float(tol_gap), _ptr(y_out), _ptr(iters_out), stream,
    )
    return y_out, iters_out
