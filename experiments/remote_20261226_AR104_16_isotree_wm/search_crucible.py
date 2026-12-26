#!/usr/bin/env python3
"""
High-Speed GPU-Batched Neural World Model + C99 -O3 Tree Search Crucible for AR104-16 IsoTree-WM (Phase 0.0b).
All neural world-model forward passes (`encode`, `step_mctx`, `step_isotree`) execute batched on GPU
in strict torch.float32 (`allow_tf32=False`), while tree selection and backup across B parallel
environments execute symmetrically in compiled C99 -O3 (`libtree_crucible.so`) with zero Python loop overhead!
"""
from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.remote_20261226_AR104_16_isotree_wm.world_model_minatar import (
    IsoTreeLatentWorldModel,
)


ALL_CRUCIBLE_ARMS: list[str] = [
    "B0_gumbel_muzero",
    "Veto1e_wavefront_min_j_v",
    "Veto1a_dmax_3",
    "Veto1a_dmax_5",
    "Veto1b_gamma_plan_090",
    "Veto1c_mcts_lambda_05",
    "Veto1d_steve_in_tree",
    "Veto1d_stop_when_uncertain",
    "Veto1f_mopo_in_mcts",
    "P04_ua_mcts",
    "P04_depth1_pess_steve",
    "P04_pure_drift_gate",
    "IsoTree_WM_Patched",
    "Abl_beta0_shrinkage_only",
    "Abl_no_ub_floor",
    "Abl_unmatched_vmix",
    "Abl_isotree_written_legacy",
]

ARM_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ALL_CRUCIBLE_ARMS)}

CORE_4BUDGET_ARMS: list[str] = [
    "B0_gumbel_muzero",
    "Veto1e_wavefront_min_j_v",
    "P04_ua_mcts",
    "P04_depth1_pess_steve",
    "P04_pure_drift_gate",
    "IsoTree_WM_Patched",
]

_C_LIB: ctypes.CDLL | None = None


def _get_tree_c_lib() -> ctypes.CDLL:
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    c_src = Path(__file__).resolve().parent / "tree_crucible_c.c"
    so_path = Path(__file__).resolve().parent / "libtree_crucible.so"
    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", "-o", str(so_path), str(c_src), "-lm"],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.tree_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.tree_create.restype = vp
    lib.tree_free.argtypes = [vp]
    lib.tree_free.restype = None
    lib.tree_init_root.argtypes = [vp, fp, fp, fp, fp, fp]
    lib.tree_init_root.restype = None
    lib.tree_halve_root.argtypes = [vp]
    lib.tree_halve_root.restype = None
    lib.tree_select_wave.argtypes = [vp, ctypes.c_int, ip, ip]
    lib.tree_select_wave.restype = None
    lib.tree_backup_wave.argtypes = [vp, ctypes.c_int, ip, ip, fp, fp, fp, fp, fp, fp, fp, ip]
    lib.tree_backup_wave.restype = None
    lib.tree_finalize.argtypes = [vp, ip, fp]
    lib.tree_finalize.restype = None
    _C_LIB = lib
    return lib


@torch.no_grad()
def plan_batch_gumbel_tree(
    model: IsoTreeLatentWorldModel,
    obs_batch: torch.Tensor,
    arm: str,
    n_sim: int,
    gamma: float = 0.99,
    b_sub: int = 1,
    beta_eval: float = 1.0,
    unc_thresh: float = 0.25,
    gumbel_scale: float = 0.15,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    GPU-batched neural world model + C99 -O3 compiled tree search across B parallel roots.
    Strict FP32 (allow_tf32=False).
    """
    lib = _get_tree_c_lib()
    dev = obs_batch.device
    B = int(obs_batch.shape[0])
    A = int(model.action_dim)
    D = int(model.latent_dim)
    arm_id = ARM_TO_ID[arm]
    is_mctx_single = arm_id in (0, 2, 3, 4, 5)
    max_nodes = n_sim + 2

    # Latent state bank stays on GPU!
    z_bank = torch.zeros((B, max_nodes, D), dtype=torch.float32, device=dev)
    b_ar = torch.arange(B, dtype=torch.long, device=dev)

    # Encode root on GPU
    z0 = model.encode(obs_batch)
    z_bank[:, 0, :] = z0
    if is_mctx_single:
        logits0, v0 = model.predict_root_mctx(z0)
        var0 = torch.full_like(v0, 0.04)
        min_v0 = v0
    else:
        logits0, v0, var0, v_ens0 = model.predict_root_isotree(z0)
        min_v0 = v_ens0.min(dim=-1).values

    u_g = torch.rand((B, A), generator=gen, device=dev, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u_g)) * gumbel_scale

    # Create C99 tree bank
    tb = lib.tree_create(B, A, max_nodes, arm_id, ctypes.c_float(gamma), ctypes.c_float(beta_eval), ctypes.c_float(unc_thresh))
    try:
        l0_np = np.ascontiguousarray(logits0.detach().cpu().numpy(), dtype=np.float32)
        v0_np = np.ascontiguousarray(v0.detach().cpu().numpy(), dtype=np.float32)
        vr0_np = np.ascontiguousarray(var0.detach().cpu().numpy(), dtype=np.float32)
        mv0_np = np.ascontiguousarray(min_v0.detach().cpu().numpy(), dtype=np.float32)
        g_np = np.ascontiguousarray(gumbel.detach().cpu().numpy(), dtype=np.float32)

        lib.tree_init_root(
            tb,
            l0_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v0_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vr0_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mv0_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        k_sub = max(1, min(b_sub, n_sim))
        n_waves = max(1, n_sim // k_sub)
        p1_waves = max(1, n_waves // 2)
        b_flat = b_ar.unsqueeze(1).expand(B, k_sub).reshape(-1)

        lp_np = np.empty((B * k_sub,), dtype=np.int32)
        la_np = np.empty((B * k_sub,), dtype=np.int32)
        new_nid_np = np.empty((B * k_sub,), dtype=np.int32)
        lp_ptr = lp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        la_ptr = la_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        nn_ptr = new_nid_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        for wave in range(n_waves):
            if wave == p1_waves:
                lib.tree_halve_root(tb)

            lib.tree_select_wave(tb, k_sub, lp_ptr, la_ptr)

            lp_t = torch.from_numpy(lp_np).to(device=dev, dtype=torch.long)
            la_t = torch.from_numpy(la_np).to(device=dev, dtype=torch.long)
            z_in = z_bank[b_flat, lp_t, :]

            if is_mctx_single:
                z_nxt, r_f, cont_f, log_f, v_f = model.step_mctx(z_in, la_t)
                vstep_f = torch.zeros_like(r_f)
                var_f = torch.full_like(v_f, 0.04)
                minv_f = v_f
            else:
                z_nxt, r_f, cont_f, vstep_f, log_f, v_f, var_f, vens_f = model.step_isotree(z_in, la_t)
                minv_f = vens_f.min(dim=-1).values

            # Pack all 6 scalar outputs + A logits in a SINGLE GPU->CPU transfer per wave!
            packed = torch.cat(
                [
                    r_f.unsqueeze(-1),
                    cont_f.unsqueeze(-1),
                    vstep_f.unsqueeze(-1),
                    v_f.unsqueeze(-1),
                    var_f.unsqueeze(-1),
                    minv_f.unsqueeze(-1),
                    log_f,
                ],
                dim=-1,
            ).cpu().numpy()

            r_np = np.ascontiguousarray(packed[:, 0], dtype=np.float32)
            c_np = np.ascontiguousarray(packed[:, 1], dtype=np.float32)
            vs_np = np.ascontiguousarray(packed[:, 2], dtype=np.float32)
            v_np = np.ascontiguousarray(packed[:, 3], dtype=np.float32)
            vr_np = np.ascontiguousarray(packed[:, 4], dtype=np.float32)
            mv_np = np.ascontiguousarray(packed[:, 5], dtype=np.float32)
            lg_np = np.ascontiguousarray(packed[:, 6:], dtype=np.float32)

            lib.tree_backup_wave(
                tb, k_sub, lp_ptr, la_ptr,
                r_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                lg_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                vr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                mv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                nn_ptr,
            )

            # Write newly allocated child latents into GPU z_bank
            alloc_mask = new_nid_np >= 0
            if alloc_mask.any():
                idx_alloc = np.nonzero(alloc_mask)[0]
                b_alloc = torch.from_numpy((idx_alloc // k_sub).astype(np.int64)).to(dev)
                n_alloc = torch.from_numpy(new_nid_np[idx_alloc].astype(np.int64)).to(dev)
                src_alloc = torch.from_numpy(idx_alloc.astype(np.int64)).to(dev)
                z_bank[b_alloc, n_alloc, :] = z_nxt[src_alloc]

        act_np = np.empty((B,), dtype=np.int32)
        diag_np = np.empty((3,), dtype=np.float32)
        lib.tree_finalize(
            tb,
            act_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            diag_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    finally:
        lib.tree_free(tb)

    return torch.from_numpy(act_np).to(device=dev, dtype=torch.long), {
        "mean_max_depth": float(diag_np[0]),
        "median_w_self": float(diag_np[1]),
        "max_root_tau_violation": float(diag_np[2]),
    }


@torch.no_grad()
def benchmark_p13_wallclock(
    model: IsoTreeLatentWorldModel,
    obs_batch: torch.Tensor,
    n_sim_list: tuple[int, ...] = (256, 512),
    b_sub_list: tuple[int, ...] = (1, 4),
    n_warmup: int = 3,
    n_reps: int = 12,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    P1-3 Mandatory Wall-Clock Benchmark on same physical GPU, strict FP32 (allow_tf32=False),
    same batch_size, distinguishing B_sub=1 vs B_sub>1 against single-head GPU-batched mctx Gumbel MuZero.
    """
    _get_tree_c_lib()
    dev = obs_batch.device
    out: dict[str, Any] = {"batch_size": int(obs_batch.shape[0]), "hard_gate_max_ratio": 1.15, "cells": {}}
    worst_ratio = 0.0

    for n_sim in n_sim_list:
        for b_sub in b_sub_list:
            key = f"N{n_sim}_Bsub{b_sub}"
            times_arm: dict[str, float] = {}
            for arm in ("B0_gumbel_muzero", "IsoTree_WM_Patched", "P04_pure_drift_gate"):
                gen = torch.Generator(device=dev)
                gen.manual_seed(seed)
                for _ in range(n_warmup):
                    plan_batch_gumbel_tree(model, obs_batch, arm=arm, n_sim=n_sim, b_sub=b_sub, gen=gen)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n_reps):
                    plan_batch_gumbel_tree(model, obs_batch, arm=arm, n_sim=n_sim, b_sub=b_sub, gen=gen)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ms = 1000.0 * (time.perf_counter() - t0) / n_reps
                times_arm[arm] = round(ms, 3)

            ratio_iso = times_arm["IsoTree_WM_Patched"] / max(times_arm["B0_gumbel_muzero"], 1e-6)
            ratio_pdg = times_arm["P04_pure_drift_gate"] / max(times_arm["B0_gumbel_muzero"], 1e-6)
            worst_ratio = max(worst_ratio, ratio_iso)
            out["cells"][key] = {
                "n_sim": n_sim,
                "b_sub": b_sub,
                "mctx_b0_ms": times_arm["B0_gumbel_muzero"],
                "isotree_patched_ms": times_arm["IsoTree_WM_Patched"],
                "pure_drift_gate_ms": times_arm["P04_pure_drift_gate"],
                "isotree_over_mctx_ratio": round(ratio_iso, 4),
                "pdg_over_mctx_ratio": round(ratio_pdg, 4),
                "meets_115x_gate": bool(ratio_iso <= 1.15),
            }

    out["worst_isotree_over_mctx_ratio"] = round(worst_ratio, 4)
    out["p13_wallclock_gate_passed"] = bool(worst_ratio <= 1.15)
    return out
