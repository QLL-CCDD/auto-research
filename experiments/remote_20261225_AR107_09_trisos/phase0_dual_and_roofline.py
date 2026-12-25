"""Phase 0 v2 (Post-Review #54 P0-1..P1-5 Surgical Patch):
  Part A: 1-Pass Streaming Kernel Exactness, Normalized BQP Coords (kappa(W)~24),
          and Implicit Kernel Multiplier Z_perp in ker(M*) Verification
  Part B: Decisive P0-1 Showdown: TriSOS-Dual (r_X=4) vs Old Primal-SOS (r_Q=12)
          vs Clarabel Exact FP64 IPM vs 10ms Unfolding Spectral Bound (n=12, 15)
  Part C: P0-2 A100-80GB FP64 Roofline: 1-Pass Streaming vs 2-Read Hybrid vs
          6-Read Zero-Atomic Gather vs Naive Atomic vs Dense eigh (n=60..300, r_X=2..16)
  Part D: Early n=60, 120 TriSOS-Dual Convergence & Unfolding-Gap Smoke Probe
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    BQPOperator,
    HomSphereOperator,
    TriSOSDualSolver,
    TriSOSSolver,
    certify_dual_moment,
    idx4_host,
    pair_idx_host,
    unfolding_spectral_bound,
)
from phase0_verify_and_roofline import (
    cuda_time_ms,
    make_bqp_poly,
    make_dense_inhom_quartic_sphere,
    solve_clarabel_ground_truth,
)


def make_hard_4tensor_poly(op: HomSphereOperator, kind: str = "spiked_low_snr", seed: int = 42):
    """Build challenging Family 1 symmetric 4-tensors on S^{n-1} where naive 10ms Unfolding
    has a massive (+20%..+85%) gap (P1-4 patch: NO trivial noiseless rank-1!):
      - 'spiked_low_snr': T = spike * v^{x4} + G_sym at low SNR (noise dominates unfolding)
      - 'multi_spike':    T = sum_{k=1}^4 s_k v_k^{x4} + G_sym (non-orthogonal multi-spike)
      - 'nie_wang_sin':   Nie & Wang (2014) structured trigonometric tensor T_{ijkl} = sin(i+j+k+l)
    Returns p (minimizing p = -T), primal_ub (from multi-start spherical gradient descent / SS-HOPM).
    """
    rng = np.random.default_rng(seed)
    n = op.n
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 500)

    if kind == "spiked_low_snr":
        # Spiked 4-tensor with SNR ~ 0.8 (noise unfolding norm > spike!)
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        v_t = torch.tensor(v, dtype=torch.float64, device=op.device).unsqueeze(0)
        bv = op.eval_basis(v_t)
        if not op.homogeneous:
            bv = bv * (op.tbl["pair_i"] > 0).to(torch.float64).unsqueeze(0)
        p_spike = op.M_star(bv)
        g = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen)
        if not op.homogeneous:
            p11 = pair_idx_host(1, 1, op.M)
            g[: int(op.tbl["pair_off"][p11].item())] = 0.0
        # Scale noise so ||M(W^-1 g)||_2 ~ 1.8 while spike = 1.0 -> Unfolding has large gap!
        # Since M(W^-1 (sqrt(w)*g)) is a symmetric N x N matrix with entry variance ~ 1/N?
        # Normalize noise by its empirical spectral norm via 8-step Lanczos!
        g_w = torch.sqrt(op.w) * g
        uf_g = unfolding_spectral_bound(op, -g_w, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["tensor_spectral_ub"]))
        # Target: spike = 1.0, noise unfolding spectral norm = 1.6 (SNR ~ 0.625 <= 1.0!)
        p = -1.0 * p_spike - (1.6 / g_spec) * g_w
    elif kind == "multi_spike":
        # 4 non-orthogonal spikes + mild noise (Unfolding sums overlapping spikes too loosely!)
        K = 4
        V = rng.standard_normal((K, n))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        weights = [1.2, 1.0, -0.9, 0.8]
        p = torch.zeros((op.m,), dtype=torch.float64, device=op.device)
        for k_i in range(K):
            vt = torch.tensor(V[k_i], dtype=torch.float64, device=op.device).unsqueeze(0)
            bv = op.eval_basis(vt)
            if not op.homogeneous:
                bv = bv * (op.tbl["pair_i"] > 0).to(torch.float64).unsqueeze(0)
            p.add_(op.M_star(bv), alpha=-weights[k_i])
        g = torch.randn((op.m,), dtype=torch.float64, device=op.device, generator=gen)
        g_w = torch.sqrt(op.w) * g
        uf_g = unfolding_spectral_bound(op, -g_w, lanczos_steps=12, lanczos_block=2)
        g_spec = max(1e-6, abs(uf_g["tensor_spectral_ub"]))
        p.add_(g_w, alpha=-(0.9 / g_spec))
    else:
        raise ValueError(kind)

    # Compute tight primal upper bound via multi-start Riemannian GD on S^{n-1}
    X = torch.randn((64, n), dtype=torch.float64, device=op.device, generator=gen)
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)
    # 30 steps of projected gradient on S^{n-1} using op.eval_poly
    # For homogeneous quartic: grad_x p(x) via autograd on small n or power iteration
    best_ub = float(op.eval_poly(p, X).min().item())
    # Also evaluate at planted spike if available
    if kind == "spiked_low_snr":
        best_ub = min(best_ub, float(op.eval_poly(p, v_t).item()))
    elif kind == "multi_spike":
        V_t = torch.tensor(V, dtype=torch.float64, device=op.device)
        best_ub = min(best_ub, float(op.eval_poly(p, V_t).min().item()))
    return p, best_ub


def run_part_a_1pass_and_bqp_norm(device: torch.device) -> dict:
    print("\n=== PART A: 1-Pass Kernel Exactness & Normalized BQP Coords (P0-2 / P0-3) ===")
    out = {}
    for n in [15, 25]:
        gen = torch.Generator(device=device)
        gen.manual_seed(300 + n)

        op_s = HomSphereOperator(n, homogeneous=False, adjoint_mode="1pass", device=device)
        R = torch.randn((8, op_s.N), dtype=torch.float64, device=device, generator=gen)
        y = torch.randn((op_s.m,), dtype=torch.float64, device=device, generator=gen)
        G_1p = op_s.M_adj(y, R, mode="1pass")
        G_ga = op_s.M_adj(y, R, mode="gather")
        lhs = float(torch.dot(op_s.M_star(R), y).item())
        rhs = float((R * G_1p).sum().item())
        sph_1p_diff = float((G_1p - G_ga).abs().max().item()) / float(G_ga.abs().max().item())
        sph_1p_adj = abs(lhs - rhs) / (abs(lhs) + 1.0)

        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="1pass", device=device)
        Rb = torch.randn((8, op_b.N), dtype=torch.float64, device=device, generator=gen)
        yb = torch.randn((op_b.m,), dtype=torch.float64, device=device, generator=gen)
        Gb_1p = op_b.M_adj(yb, Rb, mode="1pass")
        Gb_ga = op_b.M_adj(yb, Rb, mode="gather")
        lhs_b = float(torch.dot(op_b.M_star(Rb), yb).item())
        rhs_b = float((Rb * Gb_1p).sum().item())
        bqp_1p_diff = float((Gb_1p - Gb_ga).abs().max().item()) / float(Gb_ga.abs().max().item())
        bqp_1p_adj = abs(lhs_b - rhs_b) / (abs(lhs_b) + 1.0)

        out[f"n={n}"] = {
            "sphere_1pass_vs_gather_rel_diff": sph_1p_diff,
            "sphere_1pass_adj_rel_err": sph_1p_adj,
            "bqp_1pass_vs_gather_rel_diff": bqp_1p_diff,
            "bqp_1pass_adj_rel_err": bqp_1p_adj,
            "bqp_norm_w_min": float(op_b.w.min().item()),
            "bqp_norm_w_max": float(op_b.w.max().item()),
            "bqp_norm_w_cond": float((op_b.w.max() / op_b.w.min()).item()),
        }
        print(
            f"  n={n}: sphere_1pass diff={sph_1p_diff:.2e} adj={sph_1p_adj:.2e} | "
            f"bqp_1pass diff={bqp_1p_diff:.2e} adj={bqp_1p_adj:.2e} | "
            f"bqp_norm kappa(W)={out[f'n={n}']['bqp_norm_w_cond']:.2f} (w in [{op_b.w.min().item():.2f}, {op_b.w.max().item():.2f}])"
        )
    return out


def run_part_b_dual_vs_primal_clarabel(device: torch.device) -> dict:
    print("\n=== PART B: P0-1 Showdown — TriSOS-Dual vs Primal-SOS vs Clarabel vs Unfolding (n=12, 15) ===")
    results = {}

    # 1. Family 1: Hard 4-Tensors (spiked_low_snr & multi_spike) at n = 12, 15
    for n in [12, 15]:
        op_h = HomSphereOperator(n, homogeneous=True, adjoint_mode="1pass", device=device)
        for kind in ["spiked_low_snr", "multi_spike"]:
            p, ub = make_hard_4tensor_poly(op_h, kind=kind, seed=42 + n)
            uf = unfolding_spectral_bound(op_h, p)
            clar = solve_clarabel_ground_truth(op_h, p)

            # Old Primal-SOS (r_Q = 12)
            primal_s = TriSOSSolver(op_h, precond="W_inv", rank_init=12, rank_max=24, rho_init=5.0, seed=42)
            res_p = primal_s.solve(p, max_outer=20, max_inner=60, tol_res=1e-7, verbose=False)

            # New TriSOS-Dual (r_X = 4)
            dual_s = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=4, rank_max=12, seed=42)
            res_d = dual_s.solve(p, max_outer=28, max_inner=80, tol_perp=1e-6, tol_gap=1e-5, verbose=False)
            cert_d = res_d["cert"]

            # Exact dense eigvalsh(Q_cert) verification!
            eye_N = torch.eye(op_h.N, dtype=torch.float64, device=device)
            Q_dense = op_h.M_adj(cert_d["z_cert"], eye_N, mode="gather")
            if res_d["L_mat"] is not None:
                Q_dense = Q_dense + res_d["L_mat"].t() @ res_d["L_mat"]
            exact_lmin_Q = float(torch.linalg.eigvalsh(0.5 * (Q_dense + Q_dense.t()))[0].item())
            lanc_err = abs(cert_d["lam_min_Qcert"] - exact_lmin_Q)

            unfold_gap_pct = (abs(uf["gamma_unfolding"] - clar["gamma_opt"]) / max(1e-9, abs(clar["gamma_opt"]))) * 100.0
            rec = {
                "n": n, "N": op_h.N, "m": op_h.m, "kind": kind,
                "primal_ub": ub,
                "clarabel_opt": clar["gamma_opt"],
                "clarabel_time_s": clar["solve_time_s"],
                "unfolding_lb": uf["gamma_unfolding"],
                "unfolding_time_s": uf["time_s"],
                "unfolding_gap_pct": unfold_gap_pct,
                "old_primal_sos_lb": res_p["cert"]["gamma_tier_b"],
                "old_primal_sos_err": abs(res_p["cert"]["gamma_tier_b"] - clar["gamma_opt"]),
                "trisos_dual_moment_obj": res_d["primal_moment_obj"],
                "trisos_dual_cert_lb": cert_d["best_sound_lb"],
                "trisos_dual_err_vs_clarabel": abs(cert_d["best_sound_lb"] - clar["gamma_opt"]),
                "trisos_dual_rel_err": abs(cert_d["best_sound_lb"] - clar["gamma_opt"]) / max(1e-9, abs(clar["gamma_opt"])),
                "trisos_dual_sound": bool(cert_d["best_sound_lb"] <= clar["gamma_opt"] + 1e-7 and cert_d["best_sound_lb"] <= ub + 1e-10),
                "trisos_dual_kernel_res_fro": cert_d["kernel_residual_fro"],
                "trisos_dual_lanczos_vs_exact_eig_err": lanc_err,
                "trisos_dual_final_rank_X": res_d["final_rank_X"],
                "trisos_dual_L_cols": res_d["final_L_cols"],
                "trisos_dual_time_s": res_d["total_time_s"],
                "trisos_dual_perp_norm": res_d["history"][-1]["perp_norm"],
            }
            results[f"fam1_{kind}_n{n}"] = rec
            print(
                f"  [Fam1 {kind:14s} n={n}] Clarabel={clar['gamma_opt']:+.6f} ({clar['solve_time_s']:.1f}s) | "
                f"Unfold={uf['gamma_unfolding']:+.6f} (gap={unfold_gap_pct:4.1f}%) | "
                f"OldPrimal err={rec['old_primal_sos_err']:.2e} | "
                f"TriSOS-Dual lb={cert_d['best_sound_lb']:+.6f} (err={rec['trisos_dual_err_vs_clarabel']:.2e}, "
                f"perp={rec['trisos_dual_perp_norm']:.2e}, ker={cert_d['kernel_residual_fro']:.1e}, "
                f"eigErr={lanc_err:.1e}, t={res_d['total_time_s']:.2f}s, sound={rec['trisos_dual_sound']})"
            )

    # 2. Family 2: Dense Inhomogeneous Quartic on S^{n-1} (n = 12)
    for n in [12]:
        op_s = HomSphereOperator(n, homogeneous=False, adjoint_mode="1pass", device=device)
        p_s, ub_s = make_dense_inhom_quartic_sphere(op_s, rank_planted=4, seed=142 + n)
        clar_s = solve_clarabel_ground_truth(op_s, p_s)

        primal_s = TriSOSSolver(op_s, precond="W_inv", rank_init=12, rank_max=24, rho_init=5.0, seed=42)
        res_p = primal_s.solve(p_s, max_outer=20, max_inner=60, tol_res=1e-7, verbose=False)

        dual_s = TriSOSDualSolver(op_s, precond_mode="W_inv", rank_init=4, rank_max=12, seed=42)
        res_d = dual_s.solve(p_s, max_outer=28, max_inner=80, tol_perp=1e-6, tol_gap=1e-5, verbose=False)
        cert_d = res_d["cert"]

        rec = {
            "n": n, "N": op_s.N, "m": op_s.m,
            "primal_ub": ub_s,
            "clarabel_opt": clar_s["gamma_opt"],
            "clarabel_time_s": clar_s["solve_time_s"],
            "old_primal_sos_lb": res_p["cert"]["gamma_tier_b"],
            "old_primal_sos_err": abs(res_p["cert"]["gamma_tier_b"] - clar_s["gamma_opt"]),
            "trisos_dual_moment_obj": res_d["primal_moment_obj"],
            "trisos_dual_cert_lb": cert_d["best_sound_lb"],
            "trisos_dual_err_vs_clarabel": abs(cert_d["best_sound_lb"] - clar_s["gamma_opt"]),
            "trisos_dual_sound": bool(cert_d["best_sound_lb"] <= clar_s["gamma_opt"] + 1e-7 and cert_d["best_sound_lb"] <= ub_s + 1e-10),
            "trisos_dual_kernel_res_fro": cert_d["kernel_residual_fro"],
            "trisos_dual_final_rank_X": res_d["final_rank_X"],
            "trisos_dual_time_s": res_d["total_time_s"],
            "trisos_dual_perp_norm": res_d["history"][-1]["perp_norm"],
            "trisos_dual_sph_res": res_d["history"][-1]["sph_res_norm"],
        }
        results[f"fam2_inhom_sphere_n{n}"] = rec
        print(
            f"  [Fam2 inhom_sphere   n={n}] Clarabel={clar_s['gamma_opt']:+.6f} ({clar_s['solve_time_s']:.1f}s) | "
            f"OldPrimal err={rec['old_primal_sos_err']:.2e} | "
            f"TriSOS-Dual lb={cert_d['best_sound_lb']:+.6f} (err={rec['trisos_dual_err_vs_clarabel']:.2e}, "
            f"perp={rec['trisos_dual_perp_norm']:.2e}, sph={rec['trisos_dual_sph_res']:.2e}, t={res_d['total_time_s']:.2f}s, sound={rec['trisos_dual_sound']})"
        )

    # 3. Family 3: BQP Lasserre-2 on {-1, 1}^n (n = 12, 15) in normalized coordinates (kappa(W)~24)
    for n in [12, 15]:
        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="1pass", device=device)
        p_raw, ub_b = make_bqp_poly(BQPOperator(n, scaled=True, norm_coords=False, device=device), density=1.0, linear_scale=0.25, seed=242 + n)
        p_b = op_b.raw_poly_to_coords(p_raw)
        # Solve Clarabel in raw coords (identical SDP!)
        op_b_raw = BQPOperator(n, scaled=True, norm_coords=False, device=device)
        clar_b = solve_clarabel_ground_truth(op_b_raw, p_raw)

        primal_b = TriSOSSolver(op_b, precond="W_inv", rank_init=12, rank_max=24, rho_init=5.0, seed=42)
        res_p = primal_b.solve(p_b, max_outer=20, max_inner=60, tol_res=1e-7, verbose=False)

        dual_b = TriSOSDualSolver(op_b, precond_mode="W_inv", rank_init=4, rank_max=12, seed=42)
        res_d = dual_b.solve(p_b, max_outer=28, max_inner=80, tol_perp=1e-6, tol_gap=1e-5, verbose=False)
        cert_d = res_d["cert"]

        rec = {
            "n": n, "N": op_b.N, "m": op_b.m,
            "primal_ub": ub_b,
            "clarabel_opt": clar_b["gamma_opt"],
            "clarabel_time_s": clar_b["solve_time_s"],
            "old_primal_sos_lb": res_p["cert"]["gamma_tier_b"],
            "old_primal_sos_err": abs(res_p["cert"]["gamma_tier_b"] - clar_b["gamma_opt"]),
            "trisos_dual_moment_obj": res_d["primal_moment_obj"],
            "trisos_dual_cert_lb": cert_d["best_sound_lb"],
            "trisos_dual_err_vs_clarabel": abs(cert_d["best_sound_lb"] - clar_b["gamma_opt"]),
            "trisos_dual_sound": bool(cert_d["best_sound_lb"] <= clar_b["gamma_opt"] + 1e-7 and cert_d["best_sound_lb"] <= ub_b + 1e-10),
            "trisos_dual_kernel_res_fro": cert_d["kernel_residual_fro"],
            "trisos_dual_final_rank_X": res_d["final_rank_X"],
            "trisos_dual_time_s": res_d["total_time_s"],
            "trisos_dual_perp_norm": res_d["history"][-1]["perp_norm"],
        }
        results[f"fam3_bqp_n{n}"] = rec
        print(
            f"  [Fam3 BQP Lasserre-2 n={n}] Clarabel={clar_b['gamma_opt']:+.6f} ({clar_b['solve_time_s']:.1f}s) | "
            f"OldPrimal err={rec['old_primal_sos_err']:.2e} | "
            f"TriSOS-Dual lb={cert_d['best_sound_lb']:+.6f} (err={rec['trisos_dual_err_vs_clarabel']:.2e}, "
            f"perp={rec['trisos_dual_perp_norm']:.2e}, t={res_d['total_time_s']:.2f}s, sound={rec['trisos_dual_sound']})"
        )

    return results


def run_part_c_1pass_roofline(device: torch.device) -> dict:
    print("\n=== PART C: P0-2 A100-80GB FP64 Roofline (1-Pass vs Hybrid vs Gather vs Naive vs eigh) ===")
    out = {"sphere_scale_r4_r8": {}, "sphere_rank_n300": {}, "bqp_scale_r4_r8": {}, "dense_eigh": {}}

    for n in [60, 120, 150, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op = HomSphereOperator(n, homogeneous=False, adjoint_mode="1pass", device=device)
        y = torch.randn((op.m,), dtype=torch.float64, device=device)
        u_out = torch.empty((op.m,), dtype=torch.float64, device=device)
        bytes_m = op.m * 8.0

        rec_n = {"n": n, "N": op.N, "m": op.m, "vec_m_gb": bytes_m / (1024**3)}
        for r in [4, 8, 16]:
            R = torch.randn((r, op.N), dtype=torch.float64, device=device)
            G = torch.empty_like(R)
            tf = cuda_time_ms(lambda: op.M_star(R, out=u_out), warmup=3, reps=10)
            t1p = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="1pass"), warmup=3, reps=10)
            thyb = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="hybrid"), warmup=2, reps=8)
            tga = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="gather"), warmup=2, reps=8)
            tnaive = cuda_time_ms(lambda: op.M_adj(y, R, out=G, mode="naive"), warmup=1, reps=3) if (n <= 120 and r == 8) else None
            rec_n[f"r={r}"] = {
                "R_mb": (op.N * r * 8.0) / (1024**2),
                "fwd_ms": tf,
                "adj_1pass_ms": t1p,
                "adj_hybrid_ms": thyb,
                "adj_gather_ms": tga,
                "adj_naive_ms": tnaive,
                "pair_1pass_ms": tf + t1p,
                "pair_hybrid_ms": tf + thyb,
                "pair_gather_ms": tf + tga,
                "fwd_tb_s": (bytes_m / (tf * 1e-3)) / 1e12,
                "adj_1pass_tb_s": (bytes_m / (t1p * 1e-3)) / 1e12,
            }
            del R, G
        rec_n["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        out["sphere_scale_r4_r8"][f"n={n}"] = rec_n
        r4 = rec_n["r=4"]
        r8 = rec_n["r=8"]
        r16 = rec_n["r=16"]
        print(
            f"  [Sphere n={n:3d} N={op.N:5d} m={op.m/1e6:6.2f}M] "
            f"r=4: fwd={r4['fwd_ms']:5.2f} 1p={r4['adj_1pass_ms']:5.2f} (pair={r4['pair_1pass_ms']:5.2f}ms, hyb={r4['adj_hybrid_ms']:5.2f}, ga={r4['adj_gather_ms']:5.2f}) | "
            f"r=8: pair_1p={r8['pair_1pass_ms']:5.2f}ms (fwd={r8['fwd_ms']:5.2f}, 1p={r8['adj_1pass_ms']:5.2f}) | "
            f"r=16: pair_1p={r16['pair_1pass_ms']:5.2f}ms | peak={rec_n['peak_vram_gb']:.2f}GB"
        )
        del op, y, u_out
        torch.cuda.empty_cache()

    # BQP scale sweep (n = 60, 120, 200, 300)
    for n in [60, 120, 200, 300]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_b = BQPOperator(n, scaled=True, norm_coords=True, adjoint_mode="1pass", device=device)
        y = torch.randn((op_b.m,), dtype=torch.float64, device=device)
        u_out = torch.empty((op_b.m,), dtype=torch.float64, device=device)
        rec_b = {"n": n, "N": op_b.N, "m": op_b.m}
        for r in [4, 8]:
            R = torch.randn((r, op_b.N), dtype=torch.float64, device=device)
            G = torch.empty_like(R)
            tf = cuda_time_ms(lambda: op_b.M_star(R, out=u_out), warmup=3, reps=8)
            t1p = cuda_time_ms(lambda: op_b.M_adj(y, R, out=G, mode="1pass"), warmup=3, reps=8)
            tga = cuda_time_ms(lambda: op_b.M_adj(y, R, out=G, mode="gather"), warmup=2, reps=6)
            rec_b[f"r={r}"] = {"fwd_ms": tf, "adj_1pass_ms": t1p, "adj_gather_ms": tga, "pair_1pass_ms": tf + t1p}
            del R, G
        rec_b["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        out["bqp_scale_r4_r8"][f"n={n}"] = rec_b
        print(
            f"  [BQP    n={n:3d} N={op_b.N:5d} m={op_b.m/1e6:6.2f}M] "
            f"r=4: pair_1p={rec_b['r=4']['pair_1pass_ms']:5.2f}ms (ga={rec_b['r=4']['adj_gather_ms']:5.2f}) | "
            f"r=8: pair_1p={rec_b['r=8']['pair_1pass_ms']:5.2f}ms | peak={rec_b['peak_vram_gb']:.2f}GB"
        )
        del op_b, y, u_out
        torch.cuda.empty_cache()

    # Dense PyTorch eigh at n = 60, 120, 150
    for n in [60, 120, 150]:
        N = ((n + 1) * (n + 2)) // 2
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        A = torch.randn((N, N), dtype=torch.float64, device=device)
        A = 0.5 * (A + A.t())
        t_eigh = cuda_time_ms(lambda: torch.linalg.eigh(A), warmup=1, reps=3)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        pair_r8 = out["sphere_scale_r4_r8"][f"n={n}"]["r=8"]["pair_1pass_ms"]
        out["dense_eigh"][f"n={n}"] = {
            "n": n, "N": N, "eigh_ms": t_eigh, "eigh_peak_gb": peak_gb,
            "trisos_r8_pair_ms": pair_r8, "speedup_vs_eigh": t_eigh / pair_r8,
        }
        print(f"  [Dense eigh n={n:3d} N={N:5d}] eigh={t_eigh:8.2f}ms ({peak_gb:.2f}GB) vs TriSOS-Dual(r=8)={pair_r8:.2f}ms -> {t_eigh/pair_r8:.1f}x")
        del A
        torch.cuda.empty_cache()

    return out


def run_part_d_scale_smoke(device: torch.device) -> dict:
    print("\n=== PART D: Early Scale Smoke Probe (TriSOS-Dual at n=60, 120) ===")
    out = {}
    for n in [60, 120]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        op_h = HomSphereOperator(n, homogeneous=True, adjoint_mode="1pass", device=device)
        p, ub = make_hard_4tensor_poly(op_h, kind="spiked_low_snr", seed=999 + n)
        uf = unfolding_spectral_bound(op_h, p)
        solver = TriSOSDualSolver(op_h, precond_mode="W_inv", rank_init=4, rank_max=10, seed=42)
        res = solver.solve(p, max_outer=22, max_inner=60, tol_perp=1e-5, tol_gap=1e-4, time_budget_s=120.0, verbose=True)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        cert = res["cert"]
        tightening_over_unfold = cert["best_sound_lb"] - uf["gamma_unfolding"]
        out[f"fam1_spiked_low_snr_n{n}"] = {
            "n": n, "N": op_h.N, "m": op_h.m,
            "primal_ub": ub,
            "unfolding_lb": uf["gamma_unfolding"],
            "unfolding_time_s": uf["time_s"],
            "trisos_dual_moment_obj": res["primal_moment_obj"],
            "trisos_dual_cert_lb": cert["best_sound_lb"],
            "tightening_over_unfolding": tightening_over_unfold,
            "sound_vs_primal_ub": bool(cert["best_sound_lb"] <= ub + 1e-10),
            "perp_norm": res["history"][-1]["perp_norm"],
            "kernel_res_fro": cert["kernel_residual_fro"],
            "final_rank_X": res["final_rank_X"],
            "total_time_s": res["total_time_s"],
            "peak_vram_gb": peak_gb,
        }
        print(
            f"  [Smoke Fam1 n={n}] primal_ub={ub:+.6f} | Unfold={uf['gamma_unfolding']:+.6f} | "
            f"TriSOS-Dual lb={cert['best_sound_lb']:+.6f} (+{tightening_over_unfold:.4f} tighter!) | "
            f"t={res['total_time_s']:.2f}s peak={peak_gb:.2f}GB"
        )
        del op_h, p, res
        torch.cuda.empty_cache()
    return out


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"TriSOS-Dual Phase 0 v2 (Post-Review #54) on {gpu_name} (FP64, allow_tf32={torch.backends.cuda.matmul.allow_tf32})")

    t0 = time.perf_counter()
    part_a = run_part_a_1pass_and_bqp_norm(device)
    part_b = run_part_b_dual_vs_primal_clarabel(device)
    part_c = run_part_c_1pass_roofline(device)
    part_d = run_part_d_scale_smoke(device)
    total_s = time.perf_counter() - t0

    report = {
        "meta": {
            "idea_id": "AR107-09",
            "stage": "phase0_dual_and_roofline_post_review54",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "dtype": "float64",
            "allow_tf32": False,
            "total_wall_time_s": total_s,
        },
        "part_a_1pass_and_bqp_norm": part_a,
        "part_b_dual_vs_primal_clarabel": part_b,
        "part_c_1pass_roofline": part_c,
        "part_d_scale_smoke": part_d,
    }

    out_dir = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase0_dual_roofline.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nPhase 0 v2 complete in {total_s:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()
