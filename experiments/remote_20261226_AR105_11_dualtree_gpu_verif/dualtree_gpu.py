"""
dualtree_gpu.py — PyTorch + Custom CUDA Batched Branch-and-Bound Controller
for AR105-11 (DualTree-GPU, P0-1..P0-5 Upgraded).

Upgrades absorbed from External Review #79:
  - [P0-1] Strict non-incremental FP64 outward-rounded sound UB (__dadd_ru) before EVERY
           pruning/certification decision; strict allow_tf32=False, --fmad=false.
  - [P0-2] Compact Local-Bin Dual lambda_{t,j,r} (4x-50x VRAM reduction, eps_res == 0).
  - [P0-3] Warm-started Annealed Soft-MPLP (tau: 0.05 -> 0.01 -> 0.002 + Hard polish)
           to escape non-smooth cyclic fixed points while certifying via hard g_sound.
  - [P0-5] Top-level 2^p multi-way initial root fanout for Q=1 single-query latency
           (breaking GPU starvation during early binary BaB rounds).
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.cpp_extension import load as load_cuda_ext

from dualtree_core import CompiledQuery

# Strict IEEE-754 compliance (G12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_EXT_CACHE = None
_COMPILER_EXT_CACHE = None


def get_compiler_ext():
    global _COMPILER_EXT_CACHE
    if _COMPILER_EXT_CACHE is not None:
        return _COMPILER_EXT_CACHE
    cpp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dualtree_compiler.cpp")
    build_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cpp_compiler_build")
    os.makedirs(build_dir, exist_ok=True)
    _COMPILER_EXT_CACHE = load_cuda_ext(
        name="dualtree_compiler_cpp_ext",
        sources=[cpp_path],
        build_directory=build_dir,
        extra_cflags=["-O3", "-fopenmp", "-std=c++17"],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )
    return _COMPILER_EXT_CACHE


def get_dualtree_ext():
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dualtree_cuda.cu")
    build_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cuda_build_v2")
    os.makedirs(build_dir, exist_ok=True)
    ext = load_cuda_ext(
        name="dualtree_cuda_compact_ext",
        sources=[cu_path],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "--fmad=false"],
        extra_cflags=["-O3"],
        verbose=False,
    )
    chk = ext.test_directed_rounding().cpu().numpy()
    assert chk[0] == 1.0 and chk[1] == 1.0 and chk[2] == 3.0, (
        f"Hardware FP64 directed rounding self-test FAILED: {chk}"
    )
    _EXT_CACHE = ext
    return ext


class PackedGPUQueries:
    """Packs Q >= 1 CompiledQuery objects using P0-2 Compact Local-Bin Dual representation."""

    def __init__(self, queries: Sequence[CompiledQuery], device: str = "cuda"):
        assert len(queries) >= 1
        self.queries = list(queries)
        self.Q = len(queries)
        self.device = torch.device(device)

        self.D_max = max(cq.D for cq in queries)
        self.T_max = max(cq.T for cq in queries)
        self.max_leaves = max(cq.max_leaves for cq in queries)
        self.n_words = (self.max_leaves + 63) // 64
        self.M_max = max(int(cq.edge_m_ptr[cq.n_edges]) for cq in queries)
        self.R_max = max(int(cq.edge_r_ptr[cq.n_edges]) for cq in queries)
        self.C_max = max(int(cq.edge_class_ptr[cq.n_edges]) for cq in queries)
        self.compression_ratio = float(self.M_max / max(self.R_max, 1))

        q_D, q_T, q_n_edges, q_R = [], [], [], []
        q_feat_off, q_tree_off, q_edge_off, q_class_off = [], [], [], []

        feat_edge_start, feat_edge_end = [], []
        leaf_weights_list, root_mask_list = [], []
        tree_edge_start, tree_edge_end, tree_edges_all = [], [], []

        edge_tree_all, edge_feat_all, edge_m_global = [], [], []
        edge_r_start, edge_r_end = [], []
        edge_class_start, edge_class_end = [], []

        class_lo_all, class_hi_all, class_r_lo_all, class_r_hi_all = [], [], [], []
        leaf_class_list, bin_of_k_list, mask_le_list, mask_ge_list = [], [], [], []

        f_cur = t_cur = e_cur = m_glob_cur = c_cur = 0
        max_R_edge = 2
        max_deg = 1
        max_K_feat = 1

        for cq in queries:
            q_D.append(cq.D)
            q_T.append(cq.T)
            q_n_edges.append(cq.n_edges)
            q_R.append(int(cq.edge_r_ptr[cq.n_edges]))
            q_feat_off.append(f_cur)
            q_tree_off.append(t_cur)
            q_edge_off.append(e_cur)
            q_class_off.append(c_cur)

            for j in range(cq.D):
                es = e_cur + int(cq.feat_edge_ptr[j])
                ee = e_cur + int(cq.feat_edge_ptr[j + 1])
                feat_edge_start.append(es)
                feat_edge_end.append(ee)
                max_deg = max(max_deg, ee - es)
                max_K_feat = max(max_K_feat, int(cq.K[j]))

            lw_pad = np.full((cq.T, self.max_leaves), -1e300, dtype=np.float64)
            lw_pad[:, :cq.max_leaves] = cq.leaf_weights
            leaf_weights_list.append(lw_pad)

            rm_pad = np.zeros((cq.T, self.n_words), dtype=np.uint64)
            rm_pad[:, :cq.n_words] = cq.root_leaf_mask
            root_mask_list.append(rm_pad)

            t_edges: List[List[int]] = [[] for _ in range(cq.T)]
            for e_loc in range(cq.n_edges):
                t_edges[int(cq.edge_tree[e_loc])].append(e_cur + e_loc)
            for t_loc in range(cq.T):
                tree_edge_start.append(len(tree_edges_all))
                tree_edges_all.extend(t_edges[t_loc])
                tree_edge_end.append(len(tree_edges_all))

            for e_loc in range(cq.n_edges):
                edge_tree_all.append(int(cq.edge_tree[e_loc]))
                edge_feat_all.append(int(cq.edge_feat[e_loc]))
                edge_m_global.append(m_glob_cur + int(cq.edge_m_ptr[e_loc]))
                rs = int(cq.edge_r_ptr[e_loc])
                re = int(cq.edge_r_ptr[e_loc + 1])
                edge_r_start.append(rs)
                edge_r_end.append(re)
                max_R_edge = max(max_R_edge, re - rs)
                edge_class_start.append(int(cq.edge_class_ptr[e_loc]))
                edge_class_end.append(int(cq.edge_class_ptr[e_loc + 1]))

            if cq.n_edges > 0:
                class_lo_all.append(cq.class_lo.astype(np.int32))
                class_hi_all.append(cq.class_hi.astype(np.int32))
                class_r_lo_all.append(cq.class_r_lo.astype(np.int32))
                class_r_hi_all.append(cq.class_r_hi.astype(np.int32))
                lc_pad = np.full((cq.n_edges, self.max_leaves), -1, dtype=np.int16)
                lc_pad[:, :cq.max_leaves] = cq.leaf_class
                leaf_class_list.append(lc_pad)
                bin_of_k_list.append(cq.bin_of_k.astype(np.int16))

                tot_m_q = int(cq.edge_m_ptr[cq.n_edges])
                mle_pad = np.zeros((tot_m_q, self.n_words), dtype=np.uint64)
                mge_pad = np.zeros((tot_m_q, self.n_words), dtype=np.uint64)
                mle_pad[:, :cq.n_words] = cq.mask_le
                mge_pad[:, :cq.n_words] = cq.mask_ge
                mask_le_list.append(mle_pad)
                mask_ge_list.append(mge_pad)

            f_cur += cq.D
            t_cur += cq.T
            e_cur += cq.n_edges
            m_glob_cur += int(cq.edge_m_ptr[cq.n_edges])
            c_cur += int(cq.edge_class_ptr[cq.n_edges])

        self.max_R_edge = max_R_edge
        # Compact scratch: deg * max_R_edge + max_K_feat (10x-40x smaller than deg * K!)
        self.scratch_stride = max(max_deg * max_R_edge + max_K_feat, 64)
        self.R_stride = max(self.R_max, 1)
        self.C_stride = max(self.C_max, 1)

        def to_i32(arr):
            return torch.as_tensor(np.asarray(arr, dtype=np.int32), dtype=torch.int32, device=self.device).contiguous()

        self.q_D = to_i32(q_D)
        self.q_T = to_i32(q_T)
        self.q_n_edges = to_i32(q_n_edges)
        self.q_R = to_i32(q_R)
        self.q_feat_off = to_i32(q_feat_off)
        self.q_tree_off = to_i32(q_tree_off)
        self.q_edge_off = to_i32(q_edge_off)
        self.q_class_off = to_i32(q_class_off)

        self.feat_edge_start = to_i32(feat_edge_start)
        self.feat_edge_end = to_i32(feat_edge_end)
        self.leaf_weights_all = torch.as_tensor(
            np.vstack(leaf_weights_list), dtype=torch.float64, device=self.device
        ).contiguous()
        self.root_masks_per_q = root_mask_list

        self.tree_edge_start = to_i32(tree_edge_start)
        self.tree_edge_end = to_i32(tree_edge_end)
        self.tree_edges_all = to_i32(tree_edges_all if tree_edges_all else [0])

        self.edge_tree_all = to_i32(edge_tree_all if edge_tree_all else [0])
        self.edge_feat_all = to_i32(edge_feat_all if edge_feat_all else [0])
        self.edge_m_global = to_i32(edge_m_global if edge_m_global else [0])
        self.edge_r_start = to_i32(edge_r_start if edge_r_start else [0])
        self.edge_r_end = to_i32(edge_r_end if edge_r_end else [0])
        self.edge_class_start = to_i32(edge_class_start if edge_class_start else [0])
        self.edge_class_end = to_i32(edge_class_end if edge_class_end else [0])

        self.class_lo_all = to_i32(np.concatenate(class_lo_all) if class_lo_all else [0])
        self.class_hi_all = to_i32(np.concatenate(class_hi_all) if class_hi_all else [0])
        self.class_r_lo_all = to_i32(np.concatenate(class_r_lo_all) if class_r_lo_all else [0])
        self.class_r_hi_all = to_i32(np.concatenate(class_r_hi_all) if class_r_hi_all else [0])
        self.leaf_class_all = torch.as_tensor(
            np.vstack(leaf_class_list) if leaf_class_list else np.zeros((1, self.max_leaves), dtype=np.int16),
            dtype=torch.int16, device=self.device,
        ).contiguous()
        self.bin_of_k_all = torch.as_tensor(
            np.concatenate(bin_of_k_list) if bin_of_k_list else np.zeros((1,), dtype=np.int16),
            dtype=torch.int16, device=self.device,
        ).contiguous()

        mle_np = np.vstack(mask_le_list) if mask_le_list else np.zeros((1, self.n_words), dtype=np.uint64)
        mge_np = np.vstack(mask_ge_list) if mask_ge_list else np.zeros((1, self.n_words), dtype=np.uint64)
        self.mask_le_all = torch.as_tensor(mle_np.view(np.int64), dtype=torch.int64, device=self.device).contiguous()
        self.mask_ge_all = torch.as_tensor(mge_np.view(np.int64), dtype=torch.int64, device=self.device).contiguous()


def evaluate_batch_nodes(
    ext,
    pq: PackedGPUQueries,
    node_qid: torch.Tensor,
    node_box_lo: torch.Tensor,
    node_box_hi: torch.Tensor,
    node_leaf_mask: torch.Tensor,
    node_lam: torch.Tensor,
    mode: str,
    n_sweeps: int,
    soft_schedule: Optional[Sequence[Tuple[float, int]]],
    jacobi_damping: float,
    branch_mode: int,
    buffers: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluate B concurrent B&B nodes using P0-2 Compact Local-Bin Dual + P0-1 FP64 outward rounding.
    Returns (ub, lb, k_best, branch_feat, branch_split, feat_score, feat_split).
    """
    B = int(node_qid.shape[0])
    dtype = node_lam.dtype
    dev = pq.device

    if buffers.get("cap", 0) < B:
        cap = max(B, 256)
        buffers["cap"] = cap
        buffers["phi"] = torch.empty((cap, pq.C_stride), dtype=dtype, device=dev)
        buffers["S"] = torch.empty((cap, pq.T_max, pq.max_leaves), dtype=dtype, device=dev)
        buffers["scratch"] = torch.empty((cap, pq.scratch_stride), dtype=dtype, device=dev)
        buffers["phi64"] = torch.empty((cap, pq.C_stride), dtype=torch.float64, device=dev)
        buffers["best_leaf"] = torch.empty((cap, pq.T_max), dtype=torch.int32, device=dev)
        buffers["tree_span"] = torch.empty((cap, pq.T_max), dtype=torch.float32, device=dev)

    phi = buffers["phi"][:B]
    S = buffers["S"][:B]
    scratch = buffers["scratch"][:B]
    phi64 = buffers["phi64"][:B]
    best_leaf = buffers["best_leaf"][:B]
    tree_span = buffers["tree_span"][:B]

    out_ub = torch.empty((B,), dtype=torch.float64, device=dev)
    out_lb = torch.empty((B,), dtype=torch.float64, device=dev)
    out_k = torch.empty((B, pq.D_max), dtype=torch.int32, device=dev)
    out_bf = torch.empty((B,), dtype=torch.int32, device=dev)
    out_bs = torch.empty((B,), dtype=torch.int32, device=dev)
    out_fscore = torch.empty((B, pq.D_max), dtype=torch.float32, device=dev)
    out_fsplit = torch.empty((B, pq.D_max), dtype=torch.int32, device=dev)

    def _run_gs(sweeps: int, tau_val: float):
        if sweeps <= 0:
            return
        ext.init_scores(
            B, pq.D_max, pq.T_max, pq.R_stride, pq.C_stride, pq.max_leaves, pq.n_words, float(tau_val),
            pq.q_T, pq.q_n_edges, pq.q_tree_off, pq.q_edge_off, pq.q_class_off,
            pq.leaf_weights_all, pq.tree_edge_start, pq.tree_edge_end, pq.tree_edges_all,
            pq.edge_feat_all, pq.edge_m_global, pq.edge_r_start, pq.edge_class_start, pq.edge_class_end,
            pq.bin_of_k_all, pq.class_r_lo_all, pq.class_r_hi_all, pq.leaf_class_all,
            node_qid, node_box_lo, node_box_hi, node_leaf_mask, node_lam, phi, S,
        )
        ext.gs_mplp(
            B, int(sweeps), float(tau_val),
            pq.D_max, pq.T_max, pq.R_stride, pq.C_stride, pq.max_leaves, pq.n_words,
            pq.max_R_edge, pq.scratch_stride,
            pq.q_D, pq.q_feat_off, pq.q_class_off,
            pq.feat_edge_start, pq.feat_edge_end,
            pq.edge_tree_all, pq.edge_m_global, pq.edge_r_start, pq.edge_r_end,
            pq.edge_class_start, pq.edge_class_end,
            pq.bin_of_k_all, pq.class_r_lo_all, pq.class_r_hi_all, pq.leaf_class_all,
            node_qid, node_box_lo, node_box_hi, node_leaf_mask, node_lam, phi, S, scratch,
        )

    if mode == "naive_bnb":
        ext.naive_ub_fp64(
            B, pq.T_max, pq.max_leaves, pq.n_words,
            pq.q_T, pq.q_tree_off, pq.leaf_weights_all,
            node_qid, node_leaf_mask,
            out_ub, best_leaf, tree_span,
        )
    else:
        if mode == "gs_mplp":
            _run_gs(n_sweeps, 0.0)
        elif mode == "gs_soft_mplp":
            # P0-3: Warm-started annealed Soft-MPLP -> Hard GS-MPLP polish
            _run_gs(n_sweeps, 0.0)
            if soft_schedule:
                for tau_v, sw_v in soft_schedule:
                    _run_gs(sw_v, tau_v)
                _run_gs(10, 0.0)
        elif mode == "jacobi_mplp":
            for _ in range(n_sweeps):
                ext.init_scores(
                    B, pq.D_max, pq.T_max, pq.R_stride, pq.C_stride, pq.max_leaves, pq.n_words, 0.0,
                    pq.q_T, pq.q_n_edges, pq.q_tree_off, pq.q_edge_off, pq.q_class_off,
                    pq.leaf_weights_all, pq.tree_edge_start, pq.tree_edge_end, pq.tree_edges_all,
                    pq.edge_feat_all, pq.edge_m_global, pq.edge_r_start, pq.edge_class_start, pq.edge_class_end,
                    pq.bin_of_k_all, pq.class_r_lo_all, pq.class_r_hi_all, pq.leaf_class_all,
                    node_qid, node_box_lo, node_box_hi, node_leaf_mask, node_lam, phi, S,
                )
                ext.jacobi_mplp_step(
                    B, float(jacobi_damping),
                    pq.D_max, pq.T_max, pq.R_stride, pq.C_stride, pq.max_leaves, pq.n_words,
                    pq.max_R_edge, pq.scratch_stride,
                    pq.q_D, pq.q_feat_off, pq.q_class_off,
                    pq.feat_edge_start, pq.feat_edge_end,
                    pq.edge_tree_all, pq.edge_m_global, pq.edge_r_start,
                    pq.edge_class_start, pq.edge_class_end,
                    pq.bin_of_k_all, pq.class_r_lo_all, pq.class_r_hi_all, pq.leaf_class_all,
                    node_qid, node_box_lo, node_box_hi, node_leaf_mask, phi, S, node_lam, scratch,
                )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # P0-1: ALWAYS recompute sound UB non-incrementally in FP64 with __dadd_ru!
        ext.sound_ub_fp64(
            B, pq.D_max, pq.T_max, pq.R_stride, pq.C_stride, pq.max_leaves, pq.n_words,
            pq.q_D, pq.q_T, pq.q_n_edges,
            pq.q_feat_off, pq.q_tree_off, pq.q_edge_off, pq.q_class_off,
            pq.leaf_weights_all,
            pq.feat_edge_start, pq.feat_edge_end,
            pq.tree_edge_start, pq.tree_edge_end, pq.tree_edges_all,
            pq.edge_feat_all, pq.edge_m_global, pq.edge_r_start,
            pq.edge_class_start, pq.edge_class_end,
            pq.bin_of_k_all, pq.class_r_lo_all, pq.class_r_hi_all, pq.leaf_class_all,
            node_qid, node_box_lo, node_box_hi, node_leaf_mask, node_lam, phi64,
            out_ub, best_leaf, tree_span,
        )

    ext.primal_and_branch(
        B, pq.D_max, pq.T_max, pq.max_leaves, pq.n_words, int(branch_mode),
        pq.q_D, pq.q_T, pq.q_feat_off, pq.q_tree_off, pq.q_class_off,
        pq.leaf_weights_all,
        pq.feat_edge_start, pq.feat_edge_end,
        pq.tree_edge_start, pq.tree_edge_end, pq.tree_edges_all,
        pq.edge_tree_all, pq.edge_feat_all, pq.edge_m_global,
        pq.edge_class_start, pq.class_lo_all, pq.class_hi_all,
        pq.leaf_class_all, pq.mask_le_all, pq.mask_ge_all,
        node_qid, node_box_lo, node_box_hi, node_leaf_mask, best_leaf, tree_span,
        out_lb, out_k, out_bf, out_bs, out_fscore, out_fsplit,
    )
    return out_ub, out_lb, out_k, out_bf, out_bs, out_fscore, out_fsplit


def solve_batch_dualtree_gpu(
    queries: Sequence[CompiledQuery],
    mode: str = "gs_mplp",
    dtype: torch.dtype = torch.float32,
    root_sweeps: int = 30,
    node_sweeps: int = 8,
    root_soft_schedule: Optional[Sequence[Tuple[float, int]]] = None,
    node_soft_schedule: Optional[Sequence[Tuple[float, int]]] = None,
    jacobi_damping: float = 0.35,
    warm_start: bool = True,
    branch_mode: int = 0,
    root_fanout_p: int = 0,  # P0-5: top-level 2^p multi-way expansion for Q=1!
    batch_size: int = 1024,
    tol: float = 1e-5,
    time_limit: float = 30.0,
    max_nodes_per_query: int = 200000,
    max_pool_size: int = 32768,
    certify_sign_only: bool = False,
) -> Dict:
    """
    Solve Q >= 1 tree-ensemble verification queries simultaneously on GPU using
    P0-2 Compact Local-Bin Dual + P0-1 FP64 outward rounding + optional P0-3 Annealed Soft-MPLP
    + optional P0-5 Top-Level 2^p initial fanout.
    """
    ext = get_dualtree_ext()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    pq = PackedGPUQueries(queries, device="cuda")
    Q = pq.Q
    dev = pq.device
    t_pack = time.perf_counter() - t0

    root_qid = torch.arange(Q, dtype=torch.int32, device=dev)
    box_lo_np = np.zeros((Q, pq.D_max), dtype=np.int32)
    box_hi_np = np.zeros((Q, pq.D_max), dtype=np.int32)
    lmask_np = np.zeros((Q, pq.T_max, pq.n_words), dtype=np.uint64)
    for q, cq in enumerate(queries):
        box_hi_np[q, :cq.D] = cq.K - 1
        lmask_np[q, :cq.T, :] = pq.root_masks_per_q[q]

    pool_qid = root_qid
    pool_lo = torch.as_tensor(box_lo_np, dtype=torch.int32, device=dev)
    pool_hi = torch.as_tensor(box_hi_np, dtype=torch.int32, device=dev)
    pool_mask = torch.as_tensor(lmask_np.view(np.int64), dtype=torch.int64, device=dev)
    if mode == "naive_bnb":
        pool_lam = torch.zeros((Q, 1), dtype=dtype, device=dev)
        r_stride_eff = 1
        q_R_eff = torch.zeros_like(pq.q_R)
    else:
        pool_lam = torch.zeros((Q, pq.R_stride), dtype=dtype, device=dev)
        r_stride_eff = pq.R_stride
        q_R_eff = pq.q_R

    buffers: Dict[str, torch.Tensor] = {}

    t_solve0 = time.perf_counter()
    # Evaluate roots
    ub, lb, k_best, bf, bs, fscore, fsplit = evaluate_batch_nodes(
        ext, pq, pool_qid, pool_lo, pool_hi, pool_mask, pool_lam,
        mode=mode, n_sweeps=root_sweeps,
        soft_schedule=(root_soft_schedule if mode == "gs_soft_mplp" else None),
        jacobi_damping=jacobi_damping, branch_mode=branch_mode, buffers=buffers,
    )

    best_lb = lb.clone()
    best_k = k_best.clone()
    root_ub = ub.cpu().numpy().copy()
    root_lb = lb.cpu().numpy().copy()
    nodes_eval = np.ones(Q, dtype=np.int64)
    base_margins = torch.tensor([cq.sign * cq.base_margin for cq in queries], dtype=torch.float64, device=dev)

    def _prune_mask(qids: torch.Tensor, ubs: torch.Tensor, bfs: torch.Tensor) -> torch.Tensor:
        qlb = best_lb[qids]
        keep = (ubs > qlb + tol) & (bfs >= 0)
        if certify_sign_only:
            bm = base_margins[qids]
            keep = keep & ((qlb + bm) <= 0.0) & ((ubs + bm) >= 0.0)
        return keep

    keep = _prune_mask(pool_qid, ub, bf)
    max_pruned_ub = torch.where(
        ~keep, ub, torch.full((Q,), -1e300, dtype=torch.float64, device=dev)
    )

    pool_qid = pool_qid[keep]
    pool_lo = pool_lo[keep]
    pool_hi = pool_hi[keep]
    pool_mask = pool_mask[keep]
    pool_lam = pool_lam[keep]
    pool_ub = ub[keep]
    pool_bf = bf[keep]
    pool_bs = bs[keep]

    query_done = (~keep).cpu().numpy().copy()
    query_solve_s = np.where(query_done, time.perf_counter() - t_solve0, 0.0)

    max_total_nodes = int(max_nodes_per_query) * Q
    total_nodes_evaluated = Q
    half_batch = max(1, batch_size // 2)
    rounds = 0

    # P0-5: Top-Level 2^p Multi-Way Root Expansion for Q=1 (breaks single-query GPU starvation!)
    if Q == 1 and root_fanout_p > 0 and pool_qid.numel() == 1 and max_nodes_per_query > 1:
        fs_np = fscore[0, :queries[0].D].cpu().numpy()
        fsp_np = fsplit[0, :queries[0].D].cpu().numpy()
        valid_feats = [j for j in range(queries[0].D) if fs_np[j] > 0.0 and fsp_np[j] >= 0]
        valid_feats.sort(key=lambda j: fs_np[j], reverse=True)
        top_feats = valid_feats[:int(root_fanout_p)]
        if len(top_feats) >= 2:
            cur_qid, cur_lo, cur_hi, cur_mask, cur_lam = pool_qid, pool_lo, pool_hi, pool_mask, pool_lam
            for fj in top_feats:
                P_f = int(cur_qid.numel())
                C_f = 2 * P_f
                p_idx = torch.arange(P_f, dtype=torch.int32, device=dev)
                p_bf_t = torch.full((P_f,), int(fj), dtype=torch.int32, device=dev)
                p_bs_t = torch.full((P_f,), int(fsp_np[fj]), dtype=torch.int32, device=dev)
                nxt_qid = torch.empty((C_f,), dtype=torch.int32, device=dev)
                nxt_lo = torch.empty((C_f, pq.D_max), dtype=torch.int32, device=dev)
                nxt_hi = torch.empty((C_f, pq.D_max), dtype=torch.int32, device=dev)
                nxt_mask = torch.empty((C_f, pq.T_max, pq.n_words), dtype=torch.int64, device=dev)
                nxt_lam = torch.empty((C_f, r_stride_eff), dtype=dtype, device=dev)
                ext.branch_children(
                    P_f, 1 if (warm_start and mode != "naive_bnb") else 0,
                    pq.D_max, pq.T_max, r_stride_eff, pq.n_words,
                    pq.q_D, pq.q_T, q_R_eff, pq.q_feat_off,
                    pq.feat_edge_start, pq.feat_edge_end,
                    pq.edge_tree_all, pq.edge_m_global, pq.mask_le_all, pq.mask_ge_all,
                    p_idx, p_bf_t, p_bs_t,
                    cur_qid, cur_lo, cur_hi, cur_mask, cur_lam,
                    nxt_qid, nxt_lo, nxt_hi, nxt_mask, nxt_lam,
                )
                cur_qid, cur_lo, cur_hi, cur_mask, cur_lam = nxt_qid, nxt_lo, nxt_hi, nxt_mask, nxt_lam

            # Evaluate all 2^p fanout children simultaneously in ONE GPU launch!
            ch_ub, ch_lb, ch_k, ch_bf, ch_bs, _, _ = evaluate_batch_nodes(
                ext, pq, cur_qid, cur_lo, cur_hi, cur_mask, cur_lam,
                mode=mode, n_sweeps=node_sweeps,
                soft_schedule=(node_soft_schedule if mode == "gs_soft_mplp" else None),
                jacobi_damping=jacobi_damping, branch_mode=branch_mode, buffers=buffers,
            )
            C_tot = int(cur_qid.numel())
            total_nodes_evaluated += C_tot
            nodes_eval[0] += C_tot
            rounds += 1
            mx_lb, arg_lb = torch.max(ch_lb, dim=0)
            if float(mx_lb.item()) > float(best_lb[0].item()):
                best_lb[0] = mx_lb
                best_k[0] = ch_k[arg_lb]
            ch_keep = _prune_mask(cur_qid, ch_ub, ch_bf)
            if torch.any(~ch_keep):
                m_pub = torch.max(ch_ub[~ch_keep])
                if m_pub > max_pruned_ub[0]:
                    max_pruned_ub[0] = m_pub
            pool_qid = cur_qid[ch_keep]
            pool_lo = cur_lo[ch_keep]
            pool_hi = cur_hi[ch_keep]
            pool_mask = cur_mask[ch_keep]
            pool_lam = cur_lam[ch_keep]
            pool_ub = ch_ub[ch_keep]
            pool_bf = ch_bf[ch_keep]
            pool_bs = ch_bs[ch_keep]
            if pool_qid.numel() == 0:
                query_done[0] = True
                query_solve_s[0] = time.perf_counter() - t_solve0

    # Main Batched GPU Best-First Branch-and-Bound loop
    while pool_qid.numel() > 0:
        elapsed = time.perf_counter() - t_solve0
        if elapsed >= time_limit or total_nodes_evaluated >= max_total_nodes:
            break
        rounds += 1
        n_open = int(pool_qid.numel())
        P = min(n_open, half_batch)

        gaps = pool_ub - best_lb[pool_qid]
        if P < n_open:
            _, top_idx = torch.topk(gaps, k=P, largest=True, sorted=False)
            sel_mask = torch.zeros(n_open, dtype=torch.bool, device=dev)
            sel_mask[top_idx] = True
            rem_mask = ~sel_mask
            rem_qid = pool_qid[rem_mask]
            rem_lo = pool_lo[rem_mask]
            rem_hi = pool_hi[rem_mask]
            rem_mask_t = pool_mask[rem_mask]
            rem_lam = pool_lam[rem_mask]
            rem_ub = pool_ub[rem_mask]
            rem_bf = pool_bf[rem_mask]
            rem_bs = pool_bs[rem_mask]
            parent_idx = top_idx.to(torch.int32).contiguous()
            p_bf = pool_bf[top_idx].contiguous()
            p_bs = pool_bs[top_idx].contiguous()
        else:
            rem_qid = None
            parent_idx = torch.arange(P, dtype=torch.int32, device=dev)
            p_bf = pool_bf.contiguous()
            p_bs = pool_bs.contiguous()

        C_num = 2 * P
        ch_qid = torch.empty((C_num,), dtype=torch.int32, device=dev)
        ch_lo = torch.empty((C_num, pq.D_max), dtype=torch.int32, device=dev)
        ch_hi = torch.empty((C_num, pq.D_max), dtype=torch.int32, device=dev)
        ch_mask = torch.empty((C_num, pq.T_max, pq.n_words), dtype=torch.int64, device=dev)
        ch_lam = torch.empty((C_num, r_stride_eff), dtype=dtype, device=dev)

        ext.branch_children(
            P, 1 if (warm_start and mode != "naive_bnb") else 0,
            pq.D_max, pq.T_max, r_stride_eff, pq.n_words,
            pq.q_D, pq.q_T, q_R_eff, pq.q_feat_off,
            pq.feat_edge_start, pq.feat_edge_end,
            pq.edge_tree_all, pq.edge_m_global, pq.mask_le_all, pq.mask_ge_all,
            parent_idx, p_bf, p_bs,
            pool_qid, pool_lo, pool_hi, pool_mask, pool_lam,
            ch_qid, ch_lo, ch_hi, ch_mask, ch_lam,
        )

        # Apply soft schedule only on top levels (rounds <= 4) for speed + corner escape (P0-3)
        use_soft = (node_soft_schedule if (mode == "gs_soft_mplp" and rounds <= 4) else None)
        ch_ub, ch_lb, ch_k, ch_bf, ch_bs, _, _ = evaluate_batch_nodes(
            ext, pq, ch_qid, ch_lo, ch_hi, ch_mask, ch_lam,
            mode=("gs_soft_mplp" if use_soft else ("gs_mplp" if mode == "gs_soft_mplp" else mode)),
            n_sweeps=node_sweeps, soft_schedule=use_soft,
            jacobi_damping=jacobi_damping, branch_mode=branch_mode, buffers=buffers,
        )
        total_nodes_evaluated += C_num
        if Q == 1:
            nodes_eval[0] += C_num
        else:
            nodes_eval += torch.bincount(ch_qid.to(torch.int64), minlength=Q).cpu().numpy()

        if Q == 1:
            max_ch_lb, argmax_ch = torch.max(ch_lb, dim=0)
            if float(max_ch_lb.item()) > float(best_lb[0].item()):
                best_lb[0] = max_ch_lb
                best_k[0] = ch_k[argmax_ch]
        else:
            improved = ch_lb > best_lb[ch_qid]
            if torch.any(improved):
                imp_idx = torch.nonzero(improved, as_tuple=False).squeeze(1)
                imp_q = ch_qid[imp_idx].cpu().numpy()
                imp_lb = ch_lb[imp_idx].cpu().numpy()
                cur_lb_np = best_lb.cpu().numpy()
                for local_i, q_id in enumerate(imp_q):
                    if imp_lb[local_i] > cur_lb_np[q_id]:
                        cur_lb_np[q_id] = imp_lb[local_i]
                        best_lb[q_id] = ch_lb[imp_idx[local_i]]
                        best_k[q_id] = ch_k[imp_idx[local_i]]

        ch_keep = _prune_mask(ch_qid, ch_ub, ch_bf)
        if torch.any(~ch_keep):
            pruned_q = ch_qid[~ch_keep]
            pruned_ub = ch_ub[~ch_keep]
            if Q == 1:
                m_pub = torch.max(pruned_ub)
                if m_pub > max_pruned_ub[0]:
                    max_pruned_ub[0] = m_pub
            else:
                max_pruned_ub.scatter_reduce_(0, pruned_q.to(torch.int64), pruned_ub, reduce="amax", include_self=True)

        if rem_qid is not None and rem_qid.numel() > 0:
            rem_keep = _prune_mask(rem_qid, rem_ub, rem_bf)
            if torch.any(~rem_keep):
                pq_r = rem_qid[~rem_keep]
                pub_r = rem_ub[~rem_keep]
                if Q == 1:
                    m_pub = torch.max(pub_r)
                    if m_pub > max_pruned_ub[0]:
                        max_pruned_ub[0] = m_pub
                else:
                    max_pruned_ub.scatter_reduce_(0, pq_r.to(torch.int64), pub_r, reduce="amax", include_self=True)
            pool_qid = torch.cat([rem_qid[rem_keep], ch_qid[ch_keep]], dim=0)
            pool_lo = torch.cat([rem_lo[rem_keep], ch_lo[ch_keep]], dim=0)
            pool_hi = torch.cat([rem_hi[rem_keep], ch_hi[ch_keep]], dim=0)
            pool_mask = torch.cat([rem_mask_t[rem_keep], ch_mask[ch_keep]], dim=0)
            pool_lam = torch.cat([rem_lam[rem_keep], ch_lam[ch_keep]], dim=0)
            pool_ub = torch.cat([rem_ub[rem_keep], ch_ub[ch_keep]], dim=0)
            pool_bf = torch.cat([rem_bf[rem_keep], ch_bf[ch_keep]], dim=0)
            pool_bs = torch.cat([rem_bs[rem_keep], ch_bs[ch_keep]], dim=0)
        else:
            pool_qid = ch_qid[ch_keep]
            pool_lo = ch_lo[ch_keep]
            pool_hi = ch_hi[ch_keep]
            pool_mask = ch_mask[ch_keep]
            pool_lam = ch_lam[ch_keep]
            pool_ub = ch_ub[ch_keep]
            pool_bf = ch_bf[ch_keep]
            pool_bs = ch_bs[ch_keep]

        if pool_qid.numel() > max_pool_size:
            break

        if Q > 1 and (rounds % 2 == 0 or pool_qid.numel() == 0):
            now_s = time.perf_counter() - t_solve0
            still_open = set(pool_qid.cpu().numpy().tolist()) if pool_qid.numel() > 0 else set()
            for q in range(Q):
                if not query_done[q] and q not in still_open:
                    query_done[q] = True
                    query_solve_s[q] = now_s

    torch.cuda.synchronize()
    t_solve = time.perf_counter() - t_solve0
    t_total = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)

    open_max_ub = torch.full((Q,), -1e300, dtype=torch.float64, device=dev)
    open_counts = np.zeros(Q, dtype=np.int64)
    if pool_qid.numel() > 0:
        open_max_ub.scatter_reduce_(0, pool_qid.to(torch.int64), pool_ub, reduce="amax", include_self=True)
        open_counts = torch.bincount(pool_qid.to(torch.int64), minlength=Q).cpu().numpy()

    final_ub_t = torch.maximum(open_max_ub, max_pruned_ub)
    final_ub_t = torch.maximum(final_ub_t, best_lb)
    final_ub_np = final_ub_t.cpu().numpy()
    best_lb_np = best_lb.cpu().numpy()
    best_k_np = best_k.cpu().numpy()

    per_query = []
    for q, cq in enumerate(queries):
        ub_q = float(final_ub_np[q])
        lb_q = float(best_lb_np[q])
        opt_q = (open_counts[q] == 0) and (certify_sign_only or ((ub_q - lb_q) <= tol + 1e-12))
        if not query_done[q]:
            query_solve_s[q] = t_solve
        per_query.append({
            "ub": ub_q,
            "lb": lb_q,
            "gap": float(max(0.0, ub_q - lb_q)),
            "root_ub": float(root_ub[q]),
            "root_lb": float(root_lb[q]),
            "optimal": bool(opt_q),
            "nodes": int(nodes_eval[q]),
            "open_remaining": int(open_counts[q]),
            "solve_s": float(query_solve_s[q]),
            "witness_k": best_k_np[q, :cq.D].copy(),
        })

    return {
        "mode": mode,
        "dtype": str(dtype),
        "Q": Q,
        "M_max": int(pq.M_max),
        "R_max": int(pq.R_max),
        "dual_vram_compression_x": float(pq.compression_ratio),
        "pack_s": float(t_pack),
        "solve_s": float(t_solve),
        "total_s": float(t_total),
        "rounds": int(rounds),
        "total_nodes": int(total_nodes_evaluated),
        "peak_vram_mib": float(peak_vram_mib),
        "per_query": per_query,
    }


def solve_batch_dualtree_gpu_e2e(
    ens,
    flat_ens: Dict,
    x_lo_batch: np.ndarray,
    x_hi_batch: np.ndarray,
    signs_batch: np.ndarray,
    mode: str = "gs_mplp",
    dtype: torch.dtype = torch.float32,
    root_sweeps: int = 30,
    node_sweeps: int = 4,
    root_soft_schedule: Optional[Sequence[Tuple[float, int]]] = None,
    node_soft_schedule: Optional[Sequence[Tuple[float, int]]] = None,
    jacobi_damping: float = 0.05,
    warm_start: bool = True,
    branch_mode: int = 0,
    root_fanout_p: int = 0,
    batch_size: int = 2048,
    tol: float = 1e-6,
    time_limit: float = 30.0,
    max_nodes_per_query: int = 200000,
    max_pool_size: int = 32768,
    working_pool_cap: int = 65536,
    compile_threads: int = 16,
    certify_sign_only: bool = False,
) -> Dict:
    """
    Full End-to-End DualTree-GPU (Stage-0a Gate-1 Anti-HOLD #1 & #3):
      1. Compiles Q query boxes in C++17 + OpenMP directly into PackedGPUQueries tensors (compile_s)
      2. Transfers tensors to GPU in one shot (h2d_s)
      3. Solves all Q queries simultaneously with symmetric abs_gap=tol=1e-6 (solve_s)
      4. Reports BOTH solve_s AND full e2e_s = compile_s + h2d_s + solve_s, plus concrete witnesses x!
    """
    ext = get_dualtree_ext()
    comp_ext = get_compiler_ext()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    xlo_t = torch.as_tensor(np.asarray(x_lo_batch, dtype=np.float64), dtype=torch.float64).contiguous()
    xhi_t = torch.as_tensor(np.asarray(x_hi_batch, dtype=np.float64), dtype=torch.float64).contiguous()
    sgn_t = torch.as_tensor(np.asarray(signs_batch, dtype=np.float64), dtype=torch.float64).contiguous()
    Q = int(xlo_t.shape[0])

    # Step 1: Fast C++17 + OpenMP compilation
    t_comp0 = time.perf_counter()
    cdict = comp_ext.compile_and_pack_batch(
        int(flat_ens["D"]),
        flat_ens["tree_node_ptr"],
        flat_ens["left_child"],
        flat_ens["right_child"],
        flat_ens["split_feat"],
        flat_ens["split_thresh"],
        flat_ens["leaf_value"],
        flat_ens["is_leaf"],
        int(flat_ens["split_op_le"]),
        int(flat_ens["is_f32"]),
        xlo_t, xhi_t, sgn_t,
        int(compile_threads if Q > 1 else 1),
    )
    t_compile = time.perf_counter() - t_comp0

    # Step 2: Single H2D transfer
    t_h2d0 = time.perf_counter()
    dev = torch.device("cuda")

    class _FastPQ:
        pass

    pq = _FastPQ()
    pq.Q = int(cdict["Q"])
    pq.device = dev
    pq.D_max = int(cdict["D_max"])
    pq.T_max = int(cdict["T_max"])
    pq.max_leaves = int(cdict["max_leaves"])
    pq.n_words = int(cdict["n_words"])
    pq.M_max = int(cdict["M_max"])
    pq.R_max = int(cdict["R_max"])
    pq.C_max = int(cdict["C_max"])
    pq.max_R_edge = int(cdict["max_R_edge"])
    pq.scratch_stride = max(int(cdict["max_deg"]) * pq.max_R_edge + int(cdict["max_K_feat"]), 64)
    pq.R_stride = max(pq.R_max, 1)
    pq.C_stride = max(pq.C_max, 1)
    pq.compression_ratio = float(pq.M_max / max(pq.R_max, 1))

    for k in [
        "q_D", "q_T", "q_n_edges", "q_R", "q_feat_off", "q_tree_off", "q_edge_off", "q_class_off",
        "feat_edge_start", "feat_edge_end", "leaf_weights_all",
        "tree_edge_start", "tree_edge_end", "tree_edges_all",
        "edge_tree_all", "edge_feat_all", "edge_m_global", "edge_r_start", "edge_r_end",
        "edge_class_start", "edge_class_end",
        "class_lo_all", "class_hi_all", "class_r_lo_all", "class_r_hi_all",
        "leaf_class_all", "bin_of_k_all", "mask_le_all", "mask_ge_all",
    ]:
        setattr(pq, k, cdict[k].to(dev, non_blocking=True))

    pool_qid = torch.arange(Q, dtype=torch.int32, device=dev)
    pool_lo = torch.zeros((Q, pq.D_max), dtype=torch.int32, device=dev)
    pool_hi = cdict["box_hi_root"].to(dev, non_blocking=True)
    pool_mask = cdict["root_leaf_mask"].to(dev, non_blocking=True)

    if mode == "naive_bnb":
        pool_lam = torch.zeros((Q, 1), dtype=dtype, device=dev)
        r_stride_eff = 1
        q_R_eff = torch.zeros_like(pq.q_R)
    else:
        pool_lam = torch.zeros((Q, pq.R_stride), dtype=dtype, device=dev)
        r_stride_eff = pq.R_stride
        q_R_eff = pq.q_R

    torch.cuda.synchronize()
    t_h2d = time.perf_counter() - t_h2d0

    # Step 3: Batched GPU Branch-and-Bound
    buffers: Dict[str, torch.Tensor] = {}
    t_solve0 = time.perf_counter()

    ub, lb, k_best, bf, bs, fscore, fsplit = evaluate_batch_nodes(
        ext, pq, pool_qid, pool_lo, pool_hi, pool_mask, pool_lam,
        mode=mode, n_sweeps=root_sweeps,
        soft_schedule=(root_soft_schedule if mode == "gs_soft_mplp" else None),
        jacobi_damping=jacobi_damping, branch_mode=branch_mode, buffers=buffers,
    )

    best_lb = lb.clone()
    best_k = k_best.clone()
    root_ub = ub.cpu().numpy().copy()
    root_lb = lb.cpu().numpy().copy()
    nodes_eval = np.ones(Q, dtype=np.int64)
    base_margins = torch.tensor(
        [float(signs_batch[q]) * float(ens.base_margin) for q in range(Q)],
        dtype=torch.float64, device=dev,
    )

    def _prune_mask(qids: torch.Tensor, ubs: torch.Tensor, bfs: torch.Tensor) -> torch.Tensor:
        qlb = best_lb[qids]
        keep = (ubs > qlb + tol) & (bfs >= 0)
        if certify_sign_only:
            bm = base_margins[qids]
            keep = keep & ((qlb + bm) <= 0.0) & ((ubs + bm) >= 0.0)
        return keep

    keep = _prune_mask(pool_qid, ub, bf)
    max_pruned_ub = torch.where(~keep, ub, torch.full((Q,), -1e300, dtype=torch.float64, device=dev))
    pool_qid = pool_qid[keep]
    pool_lo = pool_lo[keep]
    pool_hi = pool_hi[keep]
    pool_mask = pool_mask[keep]
    pool_lam = pool_lam[keep]
    pool_ub = ub[keep]
    pool_bf = bf[keep]
    pool_bs = bs[keep]
    pool_depth = torch.zeros((pool_qid.numel(),), dtype=torch.int32, device=dev)

    query_done = (~keep).cpu().numpy().copy()
    query_solve_s = np.where(query_done, time.perf_counter() - t_solve0, 0.0)

    max_total_nodes = int(max_nodes_per_query) * Q if int(max_nodes_per_query) > 0 else (10 ** 18)
    total_nodes_evaluated = Q
    half_batch = max(1, batch_size // 2)
    rounds = 0

    # Memory-safe two-tier overflow reserve stack (Gate-1 Rework A1: NEVER hard-breaks the batch!)
    # When working pool exceeds working_pool_cap, smallest-pool active queries stay in GPU working pool
    # (or deepest half in DFS mode for Q=1) while excess nodes move to reserve_stack (GPU up to
    # max_pool_size, then CPU RAM spill), preserving 100% exactness and full time-budget utilization.
    reserve_stack: List[Tuple[torch.Tensor, ...]] = []
    reserve_q_counts = np.zeros(Q, dtype=np.int64)
    reserve_gpu_nodes = 0
    overflow_events = 0
    cpu_spill_events = 0
    max_total_open_nodes = int(pool_qid.numel())
    stop_reason = "optimal"
    eff_working_cap = max(int(working_pool_cap), int(batch_size) * 4)

    def _push_reserve(rqid, rlo, rhi, rmask, rlam, rub, rbf, rbs, rdepth):
        nonlocal reserve_gpu_nodes, cpu_spill_events
        cnt = int(rqid.numel())
        if cnt == 0:
            return
        reserve_q_counts[:] += torch.bincount(rqid.to(torch.int64), minlength=Q).cpu().numpy()
        spill_cpu = (reserve_gpu_nodes + cnt > int(max_pool_size))
        if spill_cpu:
            cpu_spill_events += 1
            reserve_stack.append((
                rqid.cpu(), rlo.cpu(), rhi.cpu(), rmask.cpu(), rlam.cpu(),
                rub.cpu(), rbf.cpu(), rbs.cpu(), rdepth.cpu(), True,
            ))
        else:
            reserve_gpu_nodes += cnt
            reserve_stack.append((rqid, rlo, rhi, rmask, rlam, rub, rbf, rbs, rdepth, False))

    def _pop_reserve():
        nonlocal reserve_gpu_nodes
        rqid, rlo, rhi, rmask, rlam, rub, rbf, rbs, rdepth, on_cpu = reserve_stack.pop()
        if on_cpu:
            rqid = rqid.to(dev, non_blocking=True)
            rlo = rlo.to(dev, non_blocking=True)
            rhi = rhi.to(dev, non_blocking=True)
            rmask = rmask.to(dev, non_blocking=True)
            rlam = rlam.to(dev, non_blocking=True)
            rub = rub.to(dev, non_blocking=True)
            rbf = rbf.to(dev, non_blocking=True)
            rbs = rbs.to(dev, non_blocking=True)
            rdepth = rdepth.to(dev, non_blocking=True)
        else:
            reserve_gpu_nodes -= int(rqid.numel())
        reserve_q_counts[:] -= torch.bincount(rqid.to(torch.int64), minlength=Q).cpu().numpy()
        rkeep = _prune_mask(rqid, rub, rbf)
        if torch.any(~rkeep):
            pq_r = rqid[~rkeep]
            pub_r = rub[~rkeep]
            if Q == 1:
                m_pub = torch.max(pub_r)
                if m_pub > max_pruned_ub[0]:
                    max_pruned_ub[0] = m_pub
            else:
                max_pruned_ub.scatter_reduce_(0, pq_r.to(torch.int64), pub_r, reduce="amax", include_self=True)
        return (
            rqid[rkeep], rlo[rkeep], rhi[rkeep], rmask[rkeep], rlam[rkeep],
            rub[rkeep], rbf[rkeep], rbs[rkeep], rdepth[rkeep],
        )

    # P0-5 Top-Level 2^p multi-way expansion for Q=1
    if Q == 1 and root_fanout_p > 0 and pool_qid.numel() == 1 and max_total_nodes > 1:
        fs_np = fscore[0, :pq.D_max].cpu().numpy()
        fsp_np = fsplit[0, :pq.D_max].cpu().numpy()
        valid_feats = [j for j in range(pq.D_max) if fs_np[j] > 0.0 and fsp_np[j] >= 0]
        valid_feats.sort(key=lambda j: fs_np[j], reverse=True)
        top_feats = valid_feats[:int(root_fanout_p)]
        if len(top_feats) >= 2:
            cur_qid, cur_lo, cur_hi, cur_mask, cur_lam = pool_qid, pool_lo, pool_hi, pool_mask, pool_lam
            for fj in top_feats:
                P_f = int(cur_qid.numel())
                C_f = 2 * P_f
                p_idx = torch.arange(P_f, dtype=torch.int32, device=dev)
                p_bf_t = torch.full((P_f,), int(fj), dtype=torch.int32, device=dev)
                p_bs_t = torch.full((P_f,), int(fsp_np[fj]), dtype=torch.int32, device=dev)
                nxt_qid = torch.empty((C_f,), dtype=torch.int32, device=dev)
                nxt_lo = torch.empty((C_f, pq.D_max), dtype=torch.int32, device=dev)
                nxt_hi = torch.empty((C_f, pq.D_max), dtype=torch.int32, device=dev)
                nxt_mask = torch.empty((C_f, pq.T_max, pq.n_words), dtype=torch.int64, device=dev)
                nxt_lam = torch.empty((C_f, r_stride_eff), dtype=dtype, device=dev)
                ext.branch_children(
                    P_f, 1 if (warm_start and mode != "naive_bnb") else 0,
                    pq.D_max, pq.T_max, r_stride_eff, pq.n_words,
                    pq.q_D, pq.q_T, q_R_eff, pq.q_feat_off,
                    pq.feat_edge_start, pq.feat_edge_end,
                    pq.edge_tree_all, pq.edge_m_global, pq.mask_le_all, pq.mask_ge_all,
                    p_idx, p_bf_t, p_bs_t,
                    cur_qid, cur_lo, cur_hi, cur_mask, cur_lam,
                    nxt_qid, nxt_lo, nxt_hi, nxt_mask, nxt_lam,
                )
                cur_qid, cur_lo, cur_hi, cur_mask, cur_lam = nxt_qid, nxt_lo, nxt_hi, nxt_mask, nxt_lam

            ch_ub, ch_lb, ch_k, ch_bf, ch_bs, _, _ = evaluate_batch_nodes(
                ext, pq, cur_qid, cur_lo, cur_hi, cur_mask, cur_lam,
                mode=mode, n_sweeps=node_sweeps,
                soft_schedule=(node_soft_schedule if mode == "gs_soft_mplp" else None),
                jacobi_damping=jacobi_damping, branch_mode=branch_mode, buffers=buffers,
            )
            C_tot = int(cur_qid.numel())
            total_nodes_evaluated += C_tot
            nodes_eval[0] += C_tot
            rounds += 1
            mx_lb, arg_lb = torch.max(ch_lb, dim=0)
            if float(mx_lb.item()) > float(best_lb[0].item()):
                best_lb[0] = mx_lb
                best_k[0] = ch_k[arg_lb]
            ch_keep = _prune_mask(cur_qid, ch_ub, ch_bf)
            if torch.any(~ch_keep):
                m_pub = torch.max(ch_ub[~ch_keep])
                if m_pub > max_pruned_ub[0]:
                    max_pruned_ub[0] = m_pub
            pool_qid = cur_qid[ch_keep]
            pool_lo = cur_lo[ch_keep]
            pool_hi = cur_hi[ch_keep]
            pool_mask = cur_mask[ch_keep]
            pool_lam = cur_lam[ch_keep]
            pool_ub = ch_ub[ch_keep]
            pool_bf = ch_bf[ch_keep]
            pool_bs = ch_bs[ch_keep]
            pool_depth = torch.full((pool_qid.numel(),), len(top_feats), dtype=torch.int32, device=dev)
            if pool_qid.numel() == 0:
                query_done[0] = True
                query_solve_s[0] = time.perf_counter() - t_solve0

    while pool_qid.numel() > 0 or len(reserve_stack) > 0:
        if pool_qid.numel() == 0:
            (
                pool_qid, pool_lo, pool_hi, pool_mask, pool_lam,
                pool_ub, pool_bf, pool_bs, pool_depth,
            ) = _pop_reserve()
            if pool_qid.numel() == 0:
                if Q > 1 and len(reserve_stack) == 0:
                    now_s = time.perf_counter() - t_solve0
                    for q in range(Q):
                        if not query_done[q]:
                            query_done[q] = True
                            query_solve_s[q] = now_s
                continue

        elapsed = time.perf_counter() - t_solve0
        if elapsed >= time_limit:
            stop_reason = "time_limit"
            break
        if total_nodes_evaluated >= max_total_nodes:
            stop_reason = "node_limit"
            break
        rounds += 1
        n_open = int(pool_qid.numel())
        P = min(n_open, half_batch)
        gaps = pool_ub - best_lb[pool_qid]
        use_dfs_sel = (len(reserve_stack) > 0) or (n_open > eff_working_cap // 2)
        if P < n_open:
            if use_dfs_sel:
                # Memory-safe fallback selection:
                # - For Q > 1: clear smallest-pool active queries first (maximizing certified opt_rate
                #   without letting 1-2 hard queries starve easier ones), breaking ties by deepest-first DFS
                #   and largest gap so subtrees close to leaves instead of exploding breadth-first!
                # - For Q == 1: deepest-first DFS (tie-break by largest gap).
                if Q > 1:
                    q_cnt_t = torch.bincount(pool_qid.to(torch.int64), minlength=Q)
                    sel_score = (-q_cnt_t[pool_qid].to(torch.float64)) * 1e9 + pool_depth.to(torch.float64) * 1e6 + gaps
                else:
                    sel_score = pool_depth.to(torch.float64) * 1e6 + gaps
            else:
                sel_score = gaps
            _, top_idx = torch.topk(sel_score, k=P, largest=True, sorted=False)
            sel_mask = torch.zeros(n_open, dtype=torch.bool, device=dev)
            sel_mask[top_idx] = True
            rem_mask = ~sel_mask
            rem_qid = pool_qid[rem_mask]
            rem_lo = pool_lo[rem_mask]
            rem_hi = pool_hi[rem_mask]
            rem_mask_t = pool_mask[rem_mask]
            rem_lam = pool_lam[rem_mask]
            rem_ub = pool_ub[rem_mask]
            rem_bf = pool_bf[rem_mask]
            rem_bs = pool_bs[rem_mask]
            rem_depth = pool_depth[rem_mask]
            parent_idx = top_idx.to(torch.int32).contiguous()
            p_bf = pool_bf[top_idx].contiguous()
            p_bs = pool_bs[top_idx].contiguous()
            p_depth = pool_depth[top_idx]
        else:
            rem_qid = None
            parent_idx = torch.arange(P, dtype=torch.int32, device=dev)
            p_bf = pool_bf.contiguous()
            p_bs = pool_bs.contiguous()
            p_depth = pool_depth

        C_num = 2 * P
        ch_qid = torch.empty((C_num,), dtype=torch.int32, device=dev)
        ch_lo = torch.empty((C_num, pq.D_max), dtype=torch.int32, device=dev)
        ch_hi = torch.empty((C_num, pq.D_max), dtype=torch.int32, device=dev)
        ch_mask = torch.empty((C_num, pq.T_max, pq.n_words), dtype=torch.int64, device=dev)
        ch_lam = torch.empty((C_num, r_stride_eff), dtype=dtype, device=dev)
        ch_depth = p_depth.repeat_interleave(2) + 1

        ext.branch_children(
            P, 1 if (warm_start and mode != "naive_bnb") else 0,
            pq.D_max, pq.T_max, r_stride_eff, pq.n_words,
            pq.q_D, pq.q_T, q_R_eff, pq.q_feat_off,
            pq.feat_edge_start, pq.feat_edge_end,
            pq.edge_tree_all, pq.edge_m_global, pq.mask_le_all, pq.mask_ge_all,
            parent_idx, p_bf, p_bs,
            pool_qid, pool_lo, pool_hi, pool_mask, pool_lam,
            ch_qid, ch_lo, ch_hi, ch_mask, ch_lam,
        )

        use_soft = (node_soft_schedule if (mode == "gs_soft_mplp" and rounds <= 4) else None)
        ch_ub, ch_lb, ch_k, ch_bf, ch_bs, _, _ = evaluate_batch_nodes(
            ext, pq, ch_qid, ch_lo, ch_hi, ch_mask, ch_lam,
            mode=("gs_soft_mplp" if use_soft else ("gs_mplp" if mode == "gs_soft_mplp" else mode)),
            n_sweeps=node_sweeps, soft_schedule=use_soft,
            jacobi_damping=jacobi_damping, branch_mode=branch_mode, buffers=buffers,
        )
        total_nodes_evaluated += C_num
        if Q == 1:
            nodes_eval[0] += C_num
        else:
            nodes_eval += torch.bincount(ch_qid.to(torch.int64), minlength=Q).cpu().numpy()

        if Q == 1:
            max_ch_lb, argmax_ch = torch.max(ch_lb, dim=0)
            if float(max_ch_lb.item()) > float(best_lb[0].item()):
                best_lb[0] = max_ch_lb
                best_k[0] = ch_k[argmax_ch]
        else:
            improved = ch_lb > best_lb[ch_qid]
            if torch.any(improved):
                imp_idx = torch.nonzero(improved, as_tuple=False).squeeze(1)
                imp_q = ch_qid[imp_idx].cpu().numpy()
                imp_lb = ch_lb[imp_idx].cpu().numpy()
                cur_lb_np = best_lb.cpu().numpy()
                for local_i, q_id in enumerate(imp_q):
                    if imp_lb[local_i] > cur_lb_np[q_id]:
                        cur_lb_np[q_id] = imp_lb[local_i]
                        best_lb[q_id] = ch_lb[imp_idx[local_i]]
                        best_k[q_id] = ch_k[imp_idx[local_i]]

        ch_keep = _prune_mask(ch_qid, ch_ub, ch_bf)
        if torch.any(~ch_keep):
            pruned_q = ch_qid[~ch_keep]
            pruned_ub = ch_ub[~ch_keep]
            if Q == 1:
                m_pub = torch.max(pruned_ub)
                if m_pub > max_pruned_ub[0]:
                    max_pruned_ub[0] = m_pub
            else:
                max_pruned_ub.scatter_reduce_(0, pruned_q.to(torch.int64), pruned_ub, reduce="amax", include_self=True)

        if rem_qid is not None and rem_qid.numel() > 0:
            rem_keep = _prune_mask(rem_qid, rem_ub, rem_bf)
            if torch.any(~rem_keep):
                pq_r = rem_qid[~rem_keep]
                pub_r = rem_ub[~rem_keep]
                if Q == 1:
                    m_pub = torch.max(pub_r)
                    if m_pub > max_pruned_ub[0]:
                        max_pruned_ub[0] = m_pub
                else:
                    max_pruned_ub.scatter_reduce_(0, pq_r.to(torch.int64), pub_r, reduce="amax", include_self=True)
            pool_qid = torch.cat([rem_qid[rem_keep], ch_qid[ch_keep]], dim=0)
            pool_lo = torch.cat([rem_lo[rem_keep], ch_lo[ch_keep]], dim=0)
            pool_hi = torch.cat([rem_hi[rem_keep], ch_hi[ch_keep]], dim=0)
            pool_mask = torch.cat([rem_mask_t[rem_keep], ch_mask[ch_keep]], dim=0)
            pool_lam = torch.cat([rem_lam[rem_keep], ch_lam[ch_keep]], dim=0)
            pool_ub = torch.cat([rem_ub[rem_keep], ch_ub[ch_keep]], dim=0)
            pool_bf = torch.cat([rem_bf[rem_keep], ch_bf[ch_keep]], dim=0)
            pool_bs = torch.cat([rem_bs[rem_keep], ch_bs[ch_keep]], dim=0)
            pool_depth = torch.cat([rem_depth[rem_keep], ch_depth[ch_keep]], dim=0)
        else:
            pool_qid = ch_qid[ch_keep]
            pool_lo = ch_lo[ch_keep]
            pool_hi = ch_hi[ch_keep]
            pool_mask = ch_mask[ch_keep]
            pool_lam = ch_lam[ch_keep]
            pool_ub = ch_ub[ch_keep]
            pool_bf = ch_bf[ch_keep]
            pool_bs = ch_bs[ch_keep]
            pool_depth = ch_depth[ch_keep]

        cur_tot_open = int(pool_qid.numel()) + int(reserve_q_counts.sum())
        if cur_tot_open > max_total_open_nodes:
            max_total_open_nodes = cur_tot_open

        # Memory-safe overflow fallback: NEVER hard-break the batch!
        if pool_qid.numel() > eff_working_cap:
            overflow_events += 1
            target_keep = max(batch_size * 2, eff_working_cap // 2)
            if Q > 1:
                q_cnts = torch.bincount(pool_qid.to(torch.int64), minlength=Q).cpu().numpy()
                active_qs = [q for q in range(Q) if q_cnts[q] > 0]
                active_qs.sort(key=lambda q: q_cnts[q])
                sel_qs = []
                acc = 0
                for q in active_qs:
                    if not sel_qs or (acc + int(q_cnts[q]) <= target_keep):
                        sel_qs.append(q)
                        acc += int(q_cnts[q])
                    else:
                        break
                if len(sel_qs) < len(active_qs):
                    sel_t = torch.tensor(sel_qs, dtype=torch.int32, device=dev)
                    keep_w = torch.isin(pool_qid, sel_t)
                    push_w = ~keep_w
                    _push_reserve(
                        pool_qid[push_w], pool_lo[push_w], pool_hi[push_w], pool_mask[push_w],
                        pool_lam[push_w], pool_ub[push_w], pool_bf[push_w], pool_bs[push_w], pool_depth[push_w],
                    )
                    pool_qid = pool_qid[keep_w]
                    pool_lo = pool_lo[keep_w]
                    pool_hi = pool_hi[keep_w]
                    pool_mask = pool_mask[keep_w]
                    pool_lam = pool_lam[keep_w]
                    pool_ub = pool_ub[keep_w]
                    pool_bf = pool_bf[keep_w]
                    pool_bs = pool_bs[keep_w]
                    pool_depth = pool_depth[keep_w]

            # If still above target_keep (Q=1 or single large active query), keep deepest nodes (DFS) and stash shallower half!
            if pool_qid.numel() > target_keep:
                n_cur = int(pool_qid.numel())
                _, deep_idx = torch.topk(pool_depth, k=target_keep, largest=True, sorted=False)
                keep_d = torch.zeros(n_cur, dtype=torch.bool, device=dev)
                keep_d[deep_idx] = True
                push_d = ~keep_d
                _push_reserve(
                    pool_qid[push_d], pool_lo[push_d], pool_hi[push_d], pool_mask[push_d],
                    pool_lam[push_d], pool_ub[push_d], pool_bf[push_d], pool_bs[push_d], pool_depth[push_d],
                )
                pool_qid = pool_qid[keep_d]
                pool_lo = pool_lo[keep_d]
                pool_hi = pool_hi[keep_d]
                pool_mask = pool_mask[keep_d]
                pool_lam = pool_lam[keep_d]
                pool_ub = pool_ub[keep_d]
                pool_bf = pool_bf[keep_d]
                pool_bs = pool_bs[keep_d]
                pool_depth = pool_depth[keep_d]

        if Q > 1 and (rounds % 2 == 0 or pool_qid.numel() == 0):
            now_s = time.perf_counter() - t_solve0
            still_open = set(pool_qid.cpu().numpy().tolist()) if pool_qid.numel() > 0 else set()
            for q in range(Q):
                if not query_done[q] and (q not in still_open) and (reserve_q_counts[q] == 0):
                    query_done[q] = True
                    query_solve_s[q] = now_s

    torch.cuda.synchronize()
    t_solve = time.perf_counter() - t_solve0
    t_e2e = time.perf_counter() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)

    open_max_ub = torch.full((Q,), -1e300, dtype=torch.float64, device=dev)
    open_counts = np.zeros(Q, dtype=np.int64)
    if pool_qid.numel() > 0:
        open_max_ub.scatter_reduce_(0, pool_qid.to(torch.int64), pool_ub, reduce="amax", include_self=True)
        open_counts += torch.bincount(pool_qid.to(torch.int64), minlength=Q).cpu().numpy()
    for chunk in reserve_stack:
        rqid, _, _, _, _, rub, rbf, _, _, on_cpu = chunk
        if rqid.numel() == 0:
            continue
        if on_cpu:
            rqid_g = rqid.to(dev)
            rub_g = rub.to(dev)
            rbf_g = rbf.to(dev)
        else:
            rqid_g, rub_g, rbf_g = rqid, rub, rbf
        rkeep = _prune_mask(rqid_g, rub_g, rbf_g)
        if torch.any(~rkeep):
            max_pruned_ub.scatter_reduce_(0, rqid_g[~rkeep].to(torch.int64), rub_g[~rkeep], reduce="amax", include_self=True)
        if torch.any(rkeep):
            open_max_ub.scatter_reduce_(0, rqid_g[rkeep].to(torch.int64), rub_g[rkeep], reduce="amax", include_self=True)
            open_counts += torch.bincount(rqid_g[rkeep].to(torch.int64), minlength=Q).cpu().numpy()

    final_ub_t = torch.maximum(torch.maximum(open_max_ub, max_pruned_ub), best_lb)
    final_ub_np = final_ub_t.cpu().numpy()
    best_lb_np = best_lb.cpu().numpy()
    best_k_np = best_k.cpu().numpy()

    # Reconstruct concrete witnesses x[q, D] from C++ feat_witness_all
    fwptr = cdict["feat_wit_ptr_all"].numpy()
    fwit = cdict["feat_witness_all"].numpy()
    D_val = pq.D_max
    wit_dtype = np.float32 if ens.thresh_dtype == "float32" else np.float64
    witness_x_all = np.zeros((Q, D_val), dtype=wit_dtype)
    for q in range(Q):
        f_off = q * D_val
        for j in range(D_val):
            kj = int(best_k_np[q, j])
            witness_x_all[q, j] = fwit[fwptr[f_off + j] + kj]

    per_query = []
    for q in range(Q):
        ub_q = float(final_ub_np[q])
        lb_q = float(best_lb_np[q])
        opt_q = (open_counts[q] == 0) and (certify_sign_only or ((ub_q - lb_q) <= tol + 1e-12))
        if not query_done[q]:
            query_solve_s[q] = t_solve
        per_query.append({
            "ub": ub_q,
            "lb": lb_q,
            "gap": float(max(0.0, ub_q - lb_q)),
            "root_ub": float(root_ub[q]),
            "root_lb": float(root_lb[q]),
            "optimal": bool(opt_q),
            "nodes": int(nodes_eval[q]),
            "open_remaining": int(open_counts[q]),
            "solve_s": float(query_solve_s[q]),
            "witness_x": witness_x_all[q],
        })

    return {
        "mode": mode,
        "dtype": str(dtype),
        "Q": Q,
        "n_words_u64": int(pq.n_words),
        "max_leaves": int(pq.max_leaves),
        "M_max": int(pq.M_max),
        "R_max": int(pq.R_max),
        "dual_vram_compression_x": float(pq.compression_ratio),
        "compile_s": float(t_compile),
        "h2d_s": float(t_h2d),
        "solve_s": float(t_solve),
        "e2e_s": float(t_e2e),
        "rounds": int(rounds),
        "total_nodes": int(total_nodes_evaluated),
        "peak_vram_mib": float(peak_vram_mib),
        "stop_reason": stop_reason,
        "overflow_events": int(overflow_events),
        "cpu_spill_events": int(cpu_spill_events),
        "max_total_open_nodes": int(max_total_open_nodes),
        "per_query": per_query,
    }
