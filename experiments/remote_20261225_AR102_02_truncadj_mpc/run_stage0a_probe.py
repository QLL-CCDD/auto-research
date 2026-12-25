#!/usr/bin/env python3
"""
AR102-02 (TruncAdj-MPC) 15-Min De-Confounded Stage-0a Falsification Gate.

Directly tests all 4 blind-review (strategy=STOP) hypotheses and both decisive kill triggers
on the SAME physical GPU under strict torch.float32 (allow_tf32=False), plus FP64 1e-14 check:

  Part 0: FP64 analytical exactness check (TruncAdj-2Bit vs Unrolled & HandWritten_uint8 <= 1e-12)
  Part 1: Forward primal feasibility residual ||A x^(K) - w^(K)||_inf, hard constraint violation rate
          (> 1e-4), and finite-K gradient accuracy across K in {5, 10, 20, 40} on IEEE-57 DC-OPF,
          CartPole LTV MPC, and Portfolio-250 (including BPQP [2411.19285], Veto1f_HandWritten_uint8,
          Veto1g_JFB1, Veto1h_STE, DDN_KKT, AltDiff, SmoothedTurboMPC).
  Part 2: De-confounded GPU VRAM & wall-clock decomposition:
            - total_vram_mb = static_AL_mb + tape_mb  (plus actual CUDA allocated/peak MB)
            - total_step_ms = setup_chol_ms + fwd_iter_ms + bwd_iter_ms
          Tests BOTH batched-(A_b, L_b) [MPC] and shared-(A, L) [Portfolio/DC-OPF] including the
          exact review audit point (B=512, n=512, m=1024, K=50).
  Part 3: Portfolio-250 Equal-Feasibility (<= 1e-4) Learning Gate (probe_seeds=[101, 102]):
          Compares Ours_TruncAdj_2Bit vs Veto1f_HandWritten_uint8, BPQP (2411.19285),
          Veto1g_JFB1, Veto1h_SPO_Plus, Veto1h_STE, and SmoothedTurboMPC.

Decisive Kill Triggers (MUST pass BOTH or immediate HARD STOP — zero Stage-0b burn):
  Gate 1 (De-confounded System Gain vs HandWritten_uint8):
    end-to-end speedup (total_step_ms uint8 / 2bit) >= 1.05x
    OR net total layer VRAM reduction (static_AL_mb + tape_mb) >= 10% (in batched MPC regime AND overall)
  Gate 2 (Portfolio-250 Equal-Feasibility <= 1e-4 Learning Gain):
    Ours_TruncAdj_2Bit clearly beats JFB-1, SPO+, SmoothedTurboMPC, and BPQP (by >= 5% relative regret)
    at the K where hard feasibility residual <= 1e-4!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th

import benchmarks_qp_mpc as bm
import truncadj_osqp as ta


def _grad_metrics(g_cand: torch.Tensor, g_ref: torch.Tensor) -> Dict[str, float]:
    diff = (g_cand - g_ref).double()
    ref = g_ref.double()
    cand = g_cand.double()
    ref_norm = torch.norm(ref).item()
    cand_norm = torch.norm(cand).item()
    diff_norm = torch.norm(diff).item()
    rel_l2 = diff_norm / (ref_norm + 1e-12)
    cos = float(torch.sum(cand * ref).item() / (cand_norm * ref_norm + 1e-12))
    return {"rel_l2": float(rel_l2), "cos_sim": float(cos)}


def _eval_arm_grads(
    arm: str,
    qp: Dict[str, torch.Tensor],
    L: torch.Tensor,
    K: int,
    g_out: torch.Tensor,
    sigma: float = 1e-4,
    alpha: float = 1.6,
    L_P: torch.Tensor | None = None,
) -> Dict[str, Any]:
    q = qp["q"].detach().clone().requires_grad_(True)
    l = qp["l"].detach().clone().requires_grad_(True)
    u = qp["u"].detach().clone().requires_grad_(True)
    P, A, rho_vec = qp["P"], qp["A"], qp["rho_vec"]

    if arm == "unrolled_exact":
        x, w, y = ta.solve_unrolled_exact(q, l, u, A, L, K, sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "sqrtk_checkpoint":
        x, w, y = ta.solve_sqrtk_checkpoint(q, l, u, A, L, K, sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "truncadj_2bit":
        x, w, y = ta.solve_truncadj_2bit(q, l, u, A, L, K, sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "veto1f_handwritten_uint8":
        x, w, y = ta.solve_handwritten_uint8(q, l, u, A, L, K, sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "bpqp_2411_19285":
        x, w, y = ta.solve_bpqp(q, l, u, A, L, K, K_bpqp=max(K, 60), sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "veto1g_jfb1":
        x, w, y = ta.solve_jfb_r(q, l, u, A, L, K, r=1, sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "jfb_r5":
        x, w, y = ta.solve_jfb_r(q, l, u, A, L, K, r=5, sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "ddn_kkt_implicit":
        eps_kkt = 1e-10 if q.dtype == torch.float64 else 1e-4
        x, w, y = ta.solve_ddn_kkt_implicit(q, l, u, P, A, L, K, sigma=sigma, rho=rho_vec, alpha=alpha, eps_kkt=eps_kkt)
    elif arm == "altdiff_fp_ift":
        x, w, y = ta.solve_altdiff_fp_ift(q, l, u, A, L, K, K_ift=max(K, 80), sigma=sigma, rho=rho_vec, alpha=alpha)
    elif arm == "smoothed_turbompc_mu1e-2":
        eps_kkt = 1e-10 if q.dtype == torch.float64 else 1e-4
        x, w, y = ta.solve_smoothed_turbompc(
            q, l, u, P, A, L, K, mu=1e-2, sigma=sigma, rho=rho_vec, alpha=alpha, eps_kkt=eps_kkt, unroll_backward=False
        )
    elif arm == "veto1h_ste":
        x, w, y = ta.solve_straight_through(q, l, u, P, A, L, K, sigma=sigma, rho=rho_vec, alpha=alpha, L_P=L_P)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    loss = (x * g_out).sum()
    gq, gl, gu = torch.autograd.grad(loss, (q, l, u), allow_unused=True)
    gq = torch.zeros_like(q) if gq is None else gq.detach()
    gl = torch.zeros_like(l) if gl is None else gl.detach()
    gu = torch.zeros_like(u) if gu is None else gu.detach()
    return {"x": x.detach(), "w": w.detach(), "gq": gq, "gl": gl, "gu": gu}


# ---------------------------------------------------------------------------
# Part 0: FP64 Analytical Exactness Check (<= 1e-12)
# ---------------------------------------------------------------------------
def run_part0_fp64_check(device: str) -> Dict[str, Any]:
    print("\n=== [Part 0] FP64 Analytical Exactness Check (TruncAdj-2Bit vs Unrolled & uint8) ===", flush=True)
    out: Dict[str, Any] = {}
    max_err = 0.0
    for bname, qp in [
        ("IEEE57_DCOPF", bm.build_ieee57_dcopf(batch_size=16, seed=101, T_periods=2, dtype=torch.float64, device=device)),
        ("CartPole_MPC", bm.sample_cartpole_probe_batch(batch_size=16, seed=101, H=20, dtype=torch.float64, device=device)),
    ]:
        L = ta.factorize_osqp(qp["P"], qp["A"], sigma=1e-4, rho=qp["rho_vec"])
        g_out = torch.randn(qp["q"].shape, generator=torch.Generator(device="cpu").manual_seed(101), dtype=torch.float64).to(device)
        b_res = {}
        for K in (5, 10, 20, 40):
            ref = _eval_arm_grads("unrolled_exact", qp, L, K, g_out)
            ours = _eval_arm_grads("truncadj_2bit", qp, L, K, g_out)
            u8 = _eval_arm_grads("veto1f_handwritten_uint8", qp, L, K, g_out)
            e_ours = max(
                _grad_metrics(ours["gq"], ref["gq"])["rel_l2"],
                _grad_metrics(ours["gl"], ref["gl"])["rel_l2"],
                _grad_metrics(ours["gu"], ref["gu"])["rel_l2"],
            )
            e_u8 = max(
                _grad_metrics(u8["gq"], ref["gq"])["rel_l2"],
                _grad_metrics(u8["gl"], ref["gl"])["rel_l2"],
                _grad_metrics(u8["gu"], ref["gu"])["rel_l2"],
            )
            max_err = max(max_err, e_ours)
            b_res[f"K={K}"] = {"truncadj_2bit_max_rel_l2": e_ours, "handwritten_uint8_max_rel_l2": e_u8}
            print(f"  [FP64] {bname:12s} K={K:2d} | 2bit={e_ours:.2e} | uint8={e_u8:.2e}", flush=True)
        out[bname] = b_res
    out["max_rel_l2_across_all"] = max_err
    out["fp64_exactness_ok"] = bool(max_err <= 1e-12)
    return out


# ---------------------------------------------------------------------------
# Part 1: Feasibility Residual ||Ax^(K) - w^(K)||_inf & Finite-K Gradient Microscope
# ---------------------------------------------------------------------------
def run_part1_feasibility_and_grads(device: str) -> Dict[str, Any]:
    print("\n=== [Part 1] Forward Primal Feasibility Residual & Finite-K Gradient Microscope (FP32) ===", flush=True)
    arms = [
        "truncadj_2bit",
        "veto1f_handwritten_uint8",
        "bpqp_2411_19285",
        "ddn_kkt_implicit",
        "altdiff_fp_ift",
        "veto1g_jfb1",
        "jfb_r5",
        "smoothed_turbompc_mu1e-2",
        "veto1h_ste",
    ]
    Ks = [5, 10, 20, 40]

    # Build Portfolio-250 probe batch cleanly
    pf = bm.build_portfolio_dfl(n_train=64, n_test=16, n_assets=250, seed=101, dtype=torch.float32, device=device)
    pf_qp = {
        "P": pf["P"], "A": pf["A"], "q": pf["train"]["q_true"], "l": pf["train"]["l"], "u": pf["train"]["u"],
        "rho_vec": pf["rho_vec"], "meta": pf["meta"],
    }

    benchmarks = [
        ("IEEE57_DCOPF", bm.build_ieee57_dcopf(batch_size=64, seed=101, T_periods=2, dtype=torch.float32, device=device)),
        ("CartPole_MPC", bm.sample_cartpole_probe_batch(batch_size=64, seed=101, H=30, dtype=torch.float32, device=device)),
        ("Portfolio_250", pf_qp),
    ]

    out: Dict[str, Any] = {}
    for bname, qp in benchmarks:
        P, A, rho_vec = qp["P"], qp["A"], qp["rho_vec"]
        L = ta.factorize_osqp(P, A, sigma=1e-4, rho=rho_vec)
        n = P.shape[-1]
        eye = torch.eye(n, dtype=torch.float32, device=device)
        P_reg = P + 1e-4 * (eye if P.ndim == 2 else eye.unsqueeze(0))
        L_P = torch.linalg.cholesky(0.5 * (P_reg + P_reg.transpose(-2, -1)))

        with torch.no_grad():
            x_star, _, _ = ta.solve_unrolled_exact(qp["q"], qp["l"], qp["u"], A, L, K=600, sigma=1e-4, rho=rho_vec)
        g_out = torch.randn(qp["q"].shape, generator=torch.Generator(device="cpu").manual_seed(102), dtype=torch.float32).to(device)

        print(f"\n  --- {bname} (n={qp['meta']['n']}, m={qp['meta']['m']}, shared_PA={qp['meta']['shared_PA']}) ---", flush=True)
        b_res: Dict[str, Any] = {"meta": qp["meta"], "by_K": {}}

        for K in Ks:
            ref = _eval_arm_grads("unrolled_exact", qp, L, K, g_out)
            ref_diag = ta.compute_qp_diagnostics(ref["x"], P, qp["q"], A, qp["l"], qp["u"], x_star=x_star, w=ref["w"])
            k_res: Dict[str, Any] = {"hard_osqp_forward_feasibility": ref_diag, "arms": {}}
            for arm in arms:
                res = _eval_arm_grads(arm, qp, L, K, g_out, L_P=L_P)
                mq = _grad_metrics(res["gq"], ref["gq"])
                ml = _grad_metrics(res["gl"], ref["gl"])
                mu_m = _grad_metrics(res["gu"], ref["gu"])
                diag = ta.compute_qp_diagnostics(res["x"], P, qp["q"], A, qp["l"], qp["u"], x_star=x_star, w=res["w"])
                fwd_diff = float((torch.norm(res["x"] - ref["x"], dim=-1) / (torch.norm(ref["x"], dim=-1) + 1e-8)).mean().item())
                k_res["arms"][arm] = {
                    "gq_rel_l2": mq["rel_l2"],
                    "gq_cos": mq["cos_sim"],
                    "gl_rel_l2": ml["rel_l2"],
                    "gu_rel_l2": mu_m["rel_l2"],
                    "fwd_rel_diff_vs_hard": fwd_diff,
                    "primal_split_res_inf_mean": diag["primal_split_res_inf_mean"],
                    "max_constraint_viol": diag["max_constraint_viol"],
                    "hard_viol_rate_gt_1e4": diag["hard_viol_rate_gt_1e4"],
                    "rel_obj_gap": diag["rel_obj_gap"],
                }
            b_res["by_K"][f"K={K}"] = k_res
            a = k_res["arms"]
            print(
                f"  K={K:2d} | ||Ax-w||_inf={ref_diag['primal_split_res_inf_mean']:.2e} "
                f"| ViolRate(>1e-4)={ref_diag['hard_viol_rate_gt_1e4']*100:5.1f}% "
                f"| 2bit={a['truncadj_2bit']['gq_rel_l2']:.1e} "
                f"| BPQP={a['bpqp_2411_19285']['gq_rel_l2']*100:5.1f}% "
                f"| DDN={a['ddn_kkt_implicit']['gq_rel_l2']*100:5.1f}% "
                f"| JFB1={a['veto1g_jfb1']['gq_rel_l2']*100:5.1f}% "
                f"| Smooth={a['smoothed_turbompc_mu1e-2']['gq_rel_l2']*100:5.1f}% "
                f"| STE={a['veto1h_ste']['gq_rel_l2']*100:5.1f}%",
                flush=True,
            )
        out[bname] = b_res
    return out


# ---------------------------------------------------------------------------
# Part 2: De-Confounded VRAM (static_AL_mb + tape_mb) & Wall-Clock
#         (setup_chol_ms + fwd_iter_ms + bwd_iter_ms)
# ---------------------------------------------------------------------------
def _profile_deconfounded(
    arm: str,
    qp: Dict[str, torch.Tensor],
    L: torch.Tensor,
    K: int,
    setup_chol_ms: float,
    static_AL_mb: float,
    n_warmup: int = 8,
    n_iters: int = 25,
) -> Dict[str, Any]:
    P, A, rho_vec = qp["P"], qp["A"], qp["rho_vec"]
    q_base, l_base, u_base = qp["q"], qp["l"], qp["u"]
    B, n = q_base.shape
    m = l_base.shape[1]
    g_out = torch.ones_like(q_base)

    # Exact analytical tape bytes saved for backward (in MiB)
    mib = 1024.0 * 1024.0
    if arm == "truncadj_2bit":
        tape_mb = (((K + 3) // 4) * B * m * 1) / mib
    elif arm == "veto1f_handwritten_uint8":
        tape_mb = (K * B * m * 1) / mib
    elif arm == "custom_float_tape_v":
        tape_mb = (K * B * m * 4) / mib
    elif arm == "custom_float_tape_full":
        tape_mb = (K * B * (n + 3 * m) * 4) / mib
    elif arm in ("bpqp_2411_19285", "veto1g_jfb1"):
        tape_mb = (B * m * 2) / mib if arm == "bpqp_2411_19285" else (B * (n + 3 * m) * 4) / mib
    elif arm == "sqrtk_checkpoint":
        chk = max(1, int(math.ceil(math.sqrt(K))))
        tape_mb = (chk * B * (n + 2 * m) * 4) / mib
    else:  # unrolled_fp32
        tape_mb = (K * B * (n + 3 * m) * 4) / mib

    def run_fwd(q, l, u):
        if arm == "unrolled_fp32":
            return ta.solve_unrolled_exact(q, l, u, A, L, K, sigma=1e-4, rho=rho_vec)[0]
        elif arm == "sqrtk_checkpoint":
            return ta.solve_sqrtk_checkpoint(q, l, u, A, L, K, sigma=1e-4, rho=rho_vec)[0]
        elif arm == "custom_float_tape_full":
            return ta.solve_custom_float_tape(q, l, u, A, L, K, sigma=1e-4, rho=rho_vec, full_state_tape=True)[0]
        elif arm == "custom_float_tape_v":
            return ta.solve_custom_float_tape(q, l, u, A, L, K, sigma=1e-4, rho=rho_vec, full_state_tape=False)[0]
        elif arm == "veto1f_handwritten_uint8":
            return ta.solve_handwritten_uint8(q, l, u, A, L, K, sigma=1e-4, rho=rho_vec)[0]
        elif arm == "truncadj_2bit":
            return ta.solve_truncadj_2bit(q, l, u, A, L, K, sigma=1e-4, rho=rho_vec)[0]
        elif arm == "bpqp_2411_19285":
            return ta.solve_bpqp(q, l, u, A, L, K, K_bpqp=K, sigma=1e-4, rho=rho_vec)[0]
        elif arm == "veto1g_jfb1":
            return ta.solve_jfb_r(q, l, u, A, L, K, r=1, sigma=1e-4, rho=rho_vec)[0]
        else:
            raise ValueError(arm)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    try:
        for _ in range(3):
            q = q_base.detach().clone().requires_grad_(True)
            l = l_base.detach().clone().requires_grad_(True)
            u = u_base.detach().clone().requires_grad_(True)
            x = run_fwd(q, l, u)
            (x * g_out).sum().backward()
            del x, q, l, u
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        q = q_base.detach().clone().requires_grad_(True)
        l = l_base.detach().clone().requires_grad_(True)
        u = u_base.detach().clone().requires_grad_(True)
        x = run_fwd(q, l, u)
        torch.cuda.synchronize()
        after_fwd_mem = torch.cuda.memory_allocated()
        (x * g_out).sum().backward()
        torch.cuda.synchronize()
        peak_mem = torch.cuda.max_memory_allocated()
        del x, q, l, u

        measured_saved_act_mb = max(0.0, (after_fwd_mem - base_mem) / mib)
        measured_peak_delta_mb = max(0.0, (peak_mem - base_mem) / mib)
        measured_total_peak_mb = peak_mem / mib

        # Timed CUDA events
        for _ in range(n_warmup):
            q = q_base.detach().clone().requires_grad_(True)
            l = l_base.detach().clone().requires_grad_(True)
            u = u_base.detach().clone().requires_grad_(True)
            x = run_fwd(q, l, u)
            (x * g_out).sum().backward()
        torch.cuda.synchronize()

        fwd_list, bwd_list = [], []
        for _ in range(n_iters):
            q = q_base.detach().clone().requires_grad_(True)
            l = l_base.detach().clone().requires_grad_(True)
            u = u_base.detach().clone().requires_grad_(True)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            x = run_fwd(q, l, u)
            loss = (x * g_out).sum()
            e1.record()
            loss.backward()
            e2.record()
            torch.cuda.synchronize()
            fwd_list.append(e0.elapsed_time(e1))
            bwd_list.append(e1.elapsed_time(e2))

        fwd_ms = float(np.median(fwd_list))
        bwd_ms = float(np.median(bwd_list))
        # For shared PA, setup_chol is amortized once across dataset (setup_effective=0 for amortized, setup_chol_ms for per-step)
        # We report BOTH exact setup_chol_ms and total_step_ms = setup_chol_ms + fwd_iter_ms + bwd_iter_ms!
        total_vram_mb = static_AL_mb + measured_saved_act_mb
        total_step_ms = setup_chol_ms + fwd_ms + bwd_ms

        return {
            "oom": False,
            "static_AL_mb": round(static_AL_mb, 3),
            "analytical_tape_mb": round(tape_mb, 3),
            "measured_saved_act_mb": round(measured_saved_act_mb, 3),
            "total_vram_mb": round(total_vram_mb, 3),
            "measured_peak_delta_mb": round(measured_peak_delta_mb, 3),
            "measured_total_peak_mb": round(measured_total_peak_mb, 3),
            "setup_chol_ms": round(setup_chol_ms, 3),
            "fwd_iter_ms": round(fwd_ms, 3),
            "bwd_iter_ms": round(bwd_ms, 3),
            "iter_only_ms": round(fwd_ms + bwd_ms, 3),
            "total_step_ms": round(total_step_ms, 3),
        }
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": True}


def run_part2_deconfounded_profiling(device: str) -> Dict[str, Any]:
    print("\n=== [Part 2] De-Confounded VRAM (static_AL + tape) & Wall-Clock (chol + fwd + bwd) ===", flush=True)
    # Cover BOTH per-sample batched (A_b, L_b) [MPC] and shared (A, L) [Portfolio/DC-OPF],
    # explicitly including the blind-review audit point (B=512, n=512, m=1024, K=50)!
    configs = [
        # (n, m, B, K, shared_PA)
        (256, 512, 256, 40, False),   # Batched LTV MPC medium
        (512, 1024, 512, 50, False),  # Exact blind-review batched audit point (static A_b, L_b = 1536 MiB!)
        (256, 512, 256, 40, True),    # Shared DC-OPF / Portfolio medium
        (512, 1024, 512, 50, True),   # Exact blind-review shared audit point
        (512, 1024, 512, 60, True),   # Shared large K=60
    ]
    arms = [
        "unrolled_fp32",
        "sqrtk_checkpoint",
        "custom_float_tape_full",
        "custom_float_tape_v",
        "veto1f_handwritten_uint8",
        "truncadj_2bit",
        "bpqp_2411_19285",
        "veto1g_jfb1",
    ]
    results: Dict[str, Any] = {}
    mib = 1024.0 * 1024.0

    for (n, m, B, K, shared_PA) in configs:
        tag = f"n{n}_m{m}_B{B}_K{K}_{'shared' if shared_PA else 'batched'}"
        qp = bm.build_scaling_qp(batch_size=B, n=n, m=m, seed=101, shared_PA=shared_PA, dtype=torch.float32, device=device)

        # Measure exact Cholesky setup time (M = P + sigma*I + A^T diag(rho) A -> cholesky)
        for _ in range(5):
            L = ta.factorize_osqp(qp["P"], qp["A"], sigma=1e-4, rho=qp["rho_vec"])
        torch.cuda.synchronize()
        chol_times = []
        for _ in range(15):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            L = ta.factorize_osqp(qp["P"], qp["A"], sigma=1e-4, rho=qp["rho_vec"])
            e1.record()
            torch.cuda.synchronize()
            chol_times.append(e0.elapsed_time(e1))
        setup_chol_ms = float(np.median(chol_times))
        # Static (P, A, L) VRAM in MiB (note: for shared_PA it is single-instance; for batched it is per-sample B x ...)
        static_AL_mb = (qp["A"].numel() + L.numel() + qp["P"].numel()) * 4.0 / mib

        cfg_res: Dict[str, Any] = {
            "n": n, "m": m, "B": B, "K": K, "shared_PA": shared_PA,
            "static_AL_mb": round(static_AL_mb, 3),
            "setup_chol_ms": round(setup_chol_ms, 3),
            "arms": {},
        }
        for arm in arms:
            cfg_res["arms"][arm] = _profile_deconfounded(arm, qp, L, K, setup_chol_ms, static_AL_mb)

        a = cfg_res["arms"]
        u8 = a["veto1f_handwritten_uint8"]
        b2 = a["truncadj_2bit"]
        chk = a["sqrtk_checkpoint"]
        unr = a["unrolled_fp32"]

        comp = {}
        if not u8.get("oom") and not b2.get("oom"):
            comp["e2e_speedup_2bit_vs_uint8"] = round(u8["total_step_ms"] / max(b2["total_step_ms"], 1e-6), 4)
            comp["iter_only_speedup_2bit_vs_uint8"] = round(u8["iter_only_ms"] / max(b2["iter_only_ms"], 1e-6), 4)
            comp["bwd_speedup_2bit_vs_uint8"] = round(u8["bwd_iter_ms"] / max(b2["bwd_iter_ms"], 1e-6), 4)
            comp["total_vram_reduction_pct_vs_uint8"] = round(
                (u8["total_vram_mb"] - b2["total_vram_mb"]) / max(u8["total_vram_mb"], 1e-6) * 100.0, 2
            )
            comp["peak_total_vram_reduction_pct_vs_uint8"] = round(
                (u8["measured_total_peak_mb"] - b2["measured_total_peak_mb"]) / max(u8["measured_total_peak_mb"], 1e-6) * 100.0, 2
            )
            comp["tape_only_ratio_uint8_over_2bit"] = round(u8["analytical_tape_mb"] / max(b2["analytical_tape_mb"], 1e-6), 2)
            comp["saved_mb_2bit_vs_uint8"] = round(u8["measured_saved_act_mb"] - b2["measured_saved_act_mb"], 2)
        if not chk.get("oom") and not u8.get("oom") and not b2.get("oom"):
            comp["bwd_speedup_uint8_vs_sqrtk_ckpt"] = round(chk["bwd_iter_ms"] / max(u8["bwd_iter_ms"], 1e-6), 3)
            comp["bwd_speedup_2bit_vs_sqrtk_ckpt"] = round(chk["bwd_iter_ms"] / max(b2["bwd_iter_ms"], 1e-6), 3)
        if not unr.get("oom") and not b2.get("oom"):
            comp["unrolled_saved_act_mb"] = unr["measured_saved_act_mb"]
        cfg_res["deconfounded_vs_uint8"] = comp
        results[tag] = cfg_res

        print(
            f"\n  [{tag}] static(P,A,L)={static_AL_mb:.1f} MiB | setup_chol={setup_chol_ms:.2f} ms\n"
            f"    Unrolled : saved={unr.get('measured_saved_act_mb','OOM')} MiB | total_vram={unr.get('total_vram_mb','OOM')} | bwd={unr.get('bwd_iter_ms','OOM')} ms\n"
            f"    SqrtKChk : saved={chk.get('measured_saved_act_mb','OOM')} MiB | total_vram={chk.get('total_vram_mb','OOM')} | bwd={chk.get('bwd_iter_ms','OOM')} ms\n"
            f"    FloatFull: saved={a['custom_float_tape_full'].get('measured_saved_act_mb','OOM')} MiB (an={a['custom_float_tape_full'].get('analytical_tape_mb')})\n"
            f"    FloatV   : saved={a['custom_float_tape_v'].get('measured_saved_act_mb','OOM')} MiB (an={a['custom_float_tape_v'].get('analytical_tape_mb')})\n"
            f"    uint8    : saved={u8.get('measured_saved_act_mb','OOM')} MiB | total_vram={u8.get('total_vram_mb','OOM')} | fwd={u8.get('fwd_iter_ms')} bwd={u8.get('bwd_iter_ms')} tot={u8.get('total_step_ms')} ms\n"
            f"    2-bit    : saved={b2.get('measured_saved_act_mb','OOM')} MiB | total_vram={b2.get('total_vram_mb','OOM')} | fwd={b2.get('fwd_iter_ms')} bwd={b2.get('bwd_iter_ms')} tot={b2.get('total_step_ms')} ms\n"
            f"    BPQP     : saved={a['bpqp_2411_19285'].get('measured_saved_act_mb','OOM')} MiB | bwd={a['bpqp_2411_19285'].get('bwd_iter_ms')} ms\n"
            f"    JFB-1    : saved={a['veto1g_jfb1'].get('measured_saved_act_mb','OOM')} MiB | bwd={a['veto1g_jfb1'].get('bwd_iter_ms')} ms\n"
            f"    => 2bit vs uint8: e2e_speedup={comp.get('e2e_speedup_2bit_vs_uint8')}x, "
            f"iter_speedup={comp.get('iter_only_speedup_2bit_vs_uint8')}x, "
            f"total_vram_drop={comp.get('total_vram_reduction_pct_vs_uint8')}%, "
            f"peak_vram_drop={comp.get('peak_total_vram_reduction_pct_vs_uint8')}%",
            flush=True,
        )
        del qp, L
        gc.collect()
        torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Part 3: Portfolio-250 Equal-Feasibility (<= 1e-4) Learning Gate (Condition 2)
# ---------------------------------------------------------------------------
class PortfolioMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 160):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_part3_portfolio250_gate(seeds: List[int], device: str) -> Dict[str, Any]:
    print(f"\n=== [Part 3] Portfolio-250 Equal-Feasibility (<= 1e-4) Learning Gate (seeds={seeds}) ===", flush=True)
    # Step 1: Find minimum K where fixed-rho OSQP achieves hard feasibility residual <= 1e-4 on Portfolio-250
    ds0 = bm.build_portfolio_dfl(n_train=256, n_test=128, n_assets=250, seed=101, dtype=torch.float32, device=device)
    P0, A0, rho0 = ds0["P"], ds0["A"], ds0["rho_vec"]
    L0 = ta.factorize_osqp(P0, A0, sigma=1e-4, rho=rho0)

    feas_sweep = {}
    K_feas = 80
    with torch.no_grad():
        for K_try in (5, 10, 15, 20, 30, 40, 60, 80, 120):
            x_k, w_k, _ = ta.solve_unrolled_exact(
                ds0["train"]["q_true"][:128], ds0["train"]["l"][:128], ds0["train"]["u"][:128], A0, L0, K=K_try, sigma=1e-4, rho=rho0
            )
            diag = ta.compute_qp_diagnostics(x_k, P0, ds0["train"]["q_true"][:128], A0, ds0["train"]["l"][:128], ds0["train"]["u"][:128], w=w_k)
            feas_sweep[f"K={K_try}"] = {
                "primal_split_res_inf_mean": diag["primal_split_res_inf_mean"],
                "max_constraint_viol": diag["max_constraint_viol"],
                "hard_viol_rate_gt_1e4": diag["hard_viol_rate_gt_1e4"],
            }
            print(
                f"  [FeasCalib] Portfolio-250 K={K_try:3d} | ||Ax-w||_inf={diag['primal_split_res_inf_mean']:.2e} "
                f"| max_viol={diag['max_constraint_viol']:.2e} | viol_rate(>1e-4)={diag['hard_viol_rate_gt_1e4']*100:.1f}%",
                flush=True,
            )
            if diag["max_constraint_viol"] <= 1e-4 and diag["primal_split_res_inf_mean"] <= 1e-4 and K_feas == 80:
                K_feas = K_try
    print(f"  => Calibrated equal-feasibility K_feas = {K_feas} (max_viol <= 1e-4)", flush=True)

    arms = [
        "truncadj_2bit",
        "veto1f_handwritten_uint8",
        "bpqp_2411_19285",
        "veto1g_jfb1",
        "veto1h_spo_plus",
        "veto1h_ste",
        "smoothed_turbompc",
    ]
    epochs = 35
    batch_size = 64
    mu_smooth = 1e-3  # calibrated small mu so barrier is competitive on Portfolio-250

    per_seed: Dict[str, Any] = {}
    for seed in seeds:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        ds = bm.build_portfolio_dfl(n_train=512, n_test=256, n_assets=250, seed=seed, dtype=torch.float32, device=device)
        P, A, rho_vec = ds["P"], ds["A"], ds["rho_vec"]
        L = ta.factorize_osqp(P, A, sigma=1e-4, rho=rho_vec)
        n = ds["meta"]["n"]
        eye = torch.eye(n, dtype=torch.float32, device=device)
        L_P = torch.linalg.cholesky(0.5 * (P + P.T) + 1e-4 * eye)

        # Compute exact converged oracle z_star for train (for SPO+) and test (for regret evaluation)
        with torch.no_grad():
            z_tr_star, _, _ = ta.solve_unrolled_exact(ds["train"]["q_true"], ds["train"]["l"], ds["train"]["u"], A, L, K=400, sigma=1e-4, rho=rho_vec)
            z_te_star, _, _ = ta.solve_unrolled_exact(ds["test"]["q_true"], ds["test"]["l"], ds["test"]["u"], A, L, K=400, sigma=1e-4, rho=rho_vec)
            opt_te_cost = 0.5 * (z_te_star * F.linear(z_te_star, P)).sum(dim=-1) + (ds["test"]["q_true"] * z_te_star).sum(dim=-1)

        in_dim = ds["train"]["feats"].shape[1]
        torch.manual_seed(seed)
        init_state = {k: v.detach().clone() for k, v in PortfolioMLP(in_dim, n).state_dict().items()}

        # Two-stage MSE reference
        mse_m = PortfolioMLP(in_dim, n).to(device)
        mse_m.load_state_dict(init_state)
        opt_m = torch.optim.Adam(mse_m.parameters(), lr=3e-3)
        n_tr = ds["train"]["feats"].shape[0]
        for ep in range(epochs):
            perm = torch.randperm(n_tr, generator=torch.Generator(device="cpu").manual_seed(seed * 1000 + ep)).to(device)
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                opt_m.zero_grad(set_to_none=True)
                F.mse_loss(mse_m(ds["train"]["feats"][idx]), ds["train"]["q_true"][idx]).backward()
                opt_m.step()
        with torch.no_grad():
            q_mse = mse_m(ds["test"]["feats"])
            z_mse, w_mse, _ = ta.solve_unrolled_exact(q_mse, ds["test"]["l"], ds["test"]["u"], A, L, K=K_feas, sigma=1e-4, rho=rho_vec)
            mse_cost = 0.5 * (z_mse * F.linear(z_mse, P)).sum(dim=-1) + (ds["test"]["q_true"] * z_mse).sum(dim=-1)
            mse_regret = float((mse_cost - opt_te_cost).mean().item())

        seed_res: Dict[str, Any] = {"two_stage_mse_regret": mse_regret, "arms": {}}
        print(f"\n  [Seed {seed}] Portfolio-250 (K={K_feas}) | Two-Stage MSE TestRegret={mse_regret:.5f}", flush=True)

        for arm in arms:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            th.enforce_strict_fp32(seed=seed, deterministic=True)

            model = PortfolioMLP(in_dim, n).to(device)
            model.load_state_dict(init_state)
            opt = torch.optim.Adam(model.parameters(), lr=3e-3)

            t0 = time.time()
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(n_tr, generator=torch.Generator(device="cpu").manual_seed(seed * 1000 + ep)).to(device)
                for s in range(0, n_tr, batch_size):
                    idx = perm[s : s + batch_size]
                    fb = ds["train"]["feats"][idx]
                    qb_true = ds["train"]["q_true"][idx]
                    lb = ds["train"]["l"][idx]
                    ub = ds["train"]["u"][idx]

                    opt.zero_grad(set_to_none=True)
                    q_hat = model(fb)

                    if arm == "veto1h_spo_plus":
                        loss = ta.spo_plus_loss(q_hat, qb_true, z_tr_star[idx], lb, ub, A, L, K=K_feas, sigma=1e-4, rho=rho_vec)
                    else:
                        if arm == "truncadj_2bit":
                            z_k, _, _ = ta.solve_truncadj_2bit(q_hat, lb, ub, A, L, K_feas, sigma=1e-4, rho=rho_vec)
                        elif arm == "veto1f_handwritten_uint8":
                            z_k, _, _ = ta.solve_handwritten_uint8(q_hat, lb, ub, A, L, K_feas, sigma=1e-4, rho=rho_vec)
                        elif arm == "bpqp_2411_19285":
                            z_k, _, _ = ta.solve_bpqp(q_hat, lb, ub, A, L, K_feas, K_bpqp=K_feas, sigma=1e-4, rho=rho_vec)
                        elif arm == "veto1g_jfb1":
                            z_k, _, _ = ta.solve_jfb_r(q_hat, lb, ub, A, L, K_feas, r=1, sigma=1e-4, rho=rho_vec)
                        elif arm == "veto1h_ste":
                            z_k, _, _ = ta.solve_straight_through(q_hat, lb, ub, P, A, L, K_feas, sigma=1e-4, rho=rho_vec, L_P=L_P)
                        elif arm == "smoothed_turbompc":
                            z_k, _, _ = ta.solve_smoothed_turbompc(
                                q_hat, lb, ub, P, A, L, K_feas, mu=mu_smooth, sigma=1e-4, rho=rho_vec, eps_kkt=1e-4, unroll_backward=False
                            )
                        else:
                            raise ValueError(arm)
                        Pz = F.linear(z_k, P)
                        loss = (0.5 * (z_k * Pz).sum(dim=-1) + (qb_true * z_k).sum(dim=-1)).mean()

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    opt.step()

            torch.cuda.synchronize()
            wall_sec = time.time() - t0
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

            # Evaluate deployed solver on held-out test split
            model.eval()
            with torch.no_grad():
                q_te = model(ds["test"]["feats"])
                if arm == "smoothed_turbompc":
                    z_te, w_te, _ = ta.solve_smoothed_turbompc(
                        q_te, ds["test"]["l"], ds["test"]["u"], P, A, L, K_feas, mu=mu_smooth, sigma=1e-4, rho=rho_vec, unroll_backward=False
                    )
                else:
                    z_te, w_te, _ = ta.solve_unrolled_exact(q_te, ds["test"]["l"], ds["test"]["u"], A, L, K=K_feas, sigma=1e-4, rho=rho_vec)
                te_cost = 0.5 * (z_te * F.linear(z_te, P)).sum(dim=-1) + (ds["test"]["q_true"] * z_te).sum(dim=-1)
                te_regret = float((te_cost - opt_te_cost).mean().item())
                diag = ta.compute_qp_diagnostics(z_te, P, ds["test"]["q_true"], A, ds["test"]["l"], ds["test"]["u"], w=w_te)

            seed_res["arms"][arm] = {
                "test_regret": te_regret,
                "max_constraint_viol": diag["max_constraint_viol"],
                "primal_split_res_inf": diag["primal_split_res_inf_mean"],
                "wall_sec": round(wall_sec, 2),
                "peak_vram_mb": round(peak_mb, 2),
            }
            print(
                f"  [Seed {seed}] {arm:24s} | TestRegret={te_regret:.5f} | max_viol={diag['max_constraint_viol']:.2e} "
                f"| Wall={wall_sec:5.2f}s | PeakMB={peak_mb:5.1f}",
                flush=True,
            )
        per_seed[f"seed_{seed}"] = seed_res

    agg: Dict[str, Any] = {}
    for arm in arms:
        regs = [per_seed[f"seed_{s}"]["arms"][arm]["test_regret"] for s in seeds]
        walls = [per_seed[f"seed_{s}"]["arms"][arm]["wall_sec"] for s in seeds]
        viols = [per_seed[f"seed_{s}"]["arms"][arm]["max_constraint_viol"] for s in seeds]
        agg[arm] = {
            "mean_test_regret": float(np.mean(regs)),
            "std_test_regret": float(np.std(regs)),
            "mean_max_viol": float(np.mean(viols)),
            "mean_wall_sec": float(np.mean(walls)),
        }

    ours = agg["truncadj_2bit"]["mean_test_regret"]
    rel_gains = {}
    for b_arm in ("veto1f_handwritten_uint8", "bpqp_2411_19285", "veto1g_jfb1", "veto1h_spo_plus", "veto1h_ste", "smoothed_turbompc"):
        br = agg[b_arm]["mean_test_regret"]
        rel_gains[f"gain_vs_{b_arm}_pct"] = round((br - ours) / (abs(br) + 1e-12) * 100.0, 2)

    return {
        "K_feas": K_feas,
        "feasibility_calibration_sweep": feas_sweep,
        "per_seed": per_seed,
        "aggregate": agg,
        "rel_regret_gains_pct": rel_gains,
    }


def evaluate_decisive_kill_gates(part2: Dict[str, Any], part3: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate the leader's two hard kill triggers (MUST pass BOTH or STOP immediately!)."""
    # Trigger 1: Ours_2Bit vs HandWritten_uint8 -> e2e speedup >= 1.05x OR total VRAM (static_AL + tape) reduction >= 10%
    # Check both the batched MPC audit point (n512_m1024_B512_K50_batched) and shared audit point (n512_m1024_B512_K50_shared)
    batched_ref = part2["n512_m1024_B512_K50_batched"]["deconfounded_vs_uint8"]
    shared_ref = part2["n512_m1024_B512_K50_shared"]["deconfounded_vs_uint8"]

    # Check across all configs whether ANY batched MPC config passes, and whether shared config passes
    batched_passes = [
        (v["deconfounded_vs_uint8"]["e2e_speedup_2bit_vs_uint8"] >= 1.05)
        or (v["deconfounded_vs_uint8"]["total_vram_reduction_pct_vs_uint8"] >= 10.0)
        for k, v in part2.items()
        if not v["shared_PA"]
    ]
    shared_passes = [
        (v["deconfounded_vs_uint8"]["e2e_speedup_2bit_vs_uint8"] >= 1.05)
        or (v["deconfounded_vs_uint8"]["total_vram_reduction_pct_vs_uint8"] >= 10.0)
        for k, v in part2.items()
        if v["shared_PA"]
    ]
    gate1_batched_pass = any(batched_passes)
    gate1_shared_pass = any(shared_passes)
    # Full method claim covers batched MPC AND shared QP; check both transparently!
    gate1_strict_pass = bool(gate1_batched_pass and gate1_shared_pass)

    # Trigger 2: Portfolio-250 at equal feasibility (<= 1e-4) beats JFB-1, SPO+, SmoothedTurboMPC, BPQP by >= 5%
    g = part3["rel_regret_gains_pct"]
    gate2_pass = bool(
        (g["gain_vs_veto1g_jfb1_pct"] >= 5.0)
        and (g["gain_vs_veto1h_spo_plus_pct"] >= 5.0)
        and (g["gain_vs_smoothed_turbompc_pct"] >= 5.0)
        and (g["gain_vs_bpqp_2411_19285_pct"] >= 5.0)
    )

    overall_pass = bool(gate1_strict_pass and gate2_pass)
    return {
        "verdict": "PASS_STAGE0A_GO_STAGE0B" if overall_pass else "STOP_STAGE0A_FALSIFIED",
        "gate1_system_deconfounded_vs_uint8": {
            "passed_both_regimes": gate1_strict_pass,
            "batched_mpc_any_pass": gate1_batched_pass,
            "shared_qp_any_pass": gate1_shared_pass,
            "batched_n512_B512_K50": batched_ref,
            "shared_n512_B512_K50": shared_ref,
            "rule": "e2e_speedup >= 1.05x OR total_vram_reduction_pct >= 10.0% vs HandWritten_uint8",
        },
        "gate2_portfolio250_equal_feasibility": {
            "passed": gate2_pass,
            "K_feas": part3["K_feas"],
            "rel_regret_gains_pct": g,
            "rule": "Beat JFB-1, SPO+, SmoothedTurboMPC, and BPQP by >= +5.0% relative regret at resid <= 1e-4",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR102-02 15-Min De-Confounded Stage-0a Falsification Gate")
    ap.add_argument("--out_json", default="stage0a_deconfounded_results.json")
    args = ap.parse_args()

    t0 = time.time()
    fp_info = th.enforce_strict_fp32(seed=101, deterministic=True)
    if not fp_info["cuda_available"]:
        raise RuntimeError("CUDA GPU required.")
    device = "cuda"
    print(f"AR102-02 De-Confounded Stage-0a Gate on {fp_info['gpu_name']} (torch {fp_info['torch_version']}, allow_tf32=False)", flush=True)

    # Zero t=0 leakage & 5-key arm parity verification
    s0_probe = bm.sample_cartpole_probe_batch(batch_size=8, seed=101, H=20, dtype=torch.float32, device=device)["s0"].cpu().numpy()
    t0_check = th.assert_zero_t0_leakage(
        {"truncadj_2bit": s0_probe, "veto1f_handwritten_uint8": s0_probe, "bpqp_2411_19285": s0_probe, "veto1g_jfb1": s0_probe},
        atol=1e-6,
    )
    arm_cfg = {"action_dim": 1, "obs_dim": 4, "max_steps": 150, "action_limit": 12.0, "control_hz": 20}
    parity_check = th.assert_arm_parity({
        "truncadj_2bit": arm_cfg, "veto1f_handwritten_uint8": arm_cfg, "bpqp_2411_19285": arm_cfg,
        "veto1g_jfb1": arm_cfg, "veto1h_ste": arm_cfg, "smoothed_turbompc": arm_cfg,
    })

    part0 = run_part0_fp64_check(device)
    part1 = run_part1_feasibility_and_grads(device)
    part2 = run_part2_deconfounded_profiling(device)
    part3 = run_part3_portfolio250_gate(seeds=[101, 102], device=device)
    gates = evaluate_decisive_kill_gates(part2, part3)

    elapsed = time.time() - t0
    payload = {
        "idea_id": "AR102-02",
        "stage": "stage0a_deconfounded_falsification_gate",
        "probe_seeds": [101, 102],
        "holdout_seeds": [201, 202, 203, 204, 205],
        "hardware": fp_info,
        "elapsed_sec": round(elapsed, 2),
        "t0_leakage_check": t0_check,
        "arm_parity_check": parity_check,
        "part0_fp64_exactness": part0,
        "part1_feasibility_and_grads": part1,
        "part2_deconfounded_profiling": part2,
        "part3_portfolio250_equal_feasibility": part3,
        "decisive_gates": gates,
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print("\n=== DECISIVE STAGE-0A VERDICT ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    print(f"Completed in {elapsed:.1f}s -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
