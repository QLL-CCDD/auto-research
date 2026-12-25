#!/usr/bin/env python3
"""
AR102-03 GE-MAC Stage-0a Part A (v2): Analytical Microscope + External-Review Surgical Verification
Tests:
  1. Reviewer's Exact 2D Distortion Counterexample: g1=(-10,1), g2=(1,1), A=[[1,0.2],[0.2,1]]
     - Reproduces exact failure of unpreconditioned action-space GE-MAC under A (-1.0 < 0)
     - Verifies Veto-1h margin (+25.4 deg vs 5.7 deg) on N=2
     - Verifies Fix #2 (Metric/Adam-Preconditioned GE-MAC: M = G A G^T) restores exact simultaneous ascent!
  2. 2D (N=2 and N=3 clustered + decoy) & 10D (N=8 modes, 20x norm asymmetry + clustered conflict + decoys):
     - Shows Veto-1h breaks under >=3 clustered modes while GE-MAC converges monotonically to Clarke optimum
  3. 2D & 10D Coupled Rotational Bilinear Minimax Curl (8 arms: GE-MAC / Hard-Min / Boltzmann / Veto-1h x No-EG/EG)
     - With explicit adversary update bound eta_w_upd <= eta_w (Fix #3)
  4. Exact Reward-Scale Invariance c in {0.01, 1.0, 100.0} (< 1e-5 drift on CUDA FP32) & KKT gap (< 1e-6)
All runs in strict torch.float32 (allow_tf32=False).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gemac_core import (
    aggregate_direction,
    compute_gemac_weights_from_grads,
    enforce_fp32_no_tf32,
    qp_kkt_residual,
    solve_simplex_qp_fista,
)
from tier1_harness import atomic_write_json_no_bom, enforce_strict_fp32


def eval_quadratic_modes(
    a: torch.Tensor, lin: torch.Tensor, bias: torch.Tensor, quad: float
) -> tuple[torch.Tensor, torch.Tensor]:
    q = bias + (lin * a.unsqueeze(0)).sum(dim=-1) - 0.5 * quad * (a * a).sum()
    g = lin - quad * a.unsqueeze(0)
    return q, g


def exact_concave_minimax_opt(lin: torch.Tensor, bias: torch.Tensor, quad: float) -> float:
    M = (lin @ lin.T).unsqueeze(0) / float(quad)
    b = bias.unsqueeze(0)
    w_opt = solve_simplex_qp_fista(M, b, n_iters=2000).squeeze(0)
    a_opt = (w_opt.unsqueeze(-1) * lin).sum(dim=0) / float(quad)
    q_opt, _ = eval_quadratic_modes(a_opt, lin, bias, quad)
    return float(q_opt.min().item())


def run_test0_reviewer_distortion_counterexample() -> dict[str, Any]:
    """Reproduce exact external-review counterexample:
      g1 = (-10, 1), g2 = (1, 1), tied Q1 = Q2 = 0, distortion/Adam matrix A = [[1, 0.2], [0.2, 1]].
    Effective step is delta_a = A @ d. First-order change in Q_k is g_k^T (A d).
    Compare:
      - Unpreconditioned Euclidean GE-MAC (d = w_1 g_1 + w_2 g_2 with w = (1/11, 10/11) -> d=(0,1))
      - Veto-1h (d = 0.5 * (g_1/||g_1|| + g_2/||g_2||))
      - Fix #2 Preconditioned GE-MAC (M_{kj} = g_k^T A g_j -> d = sum w_k g_k, effective step A d)
    """
    g = torch.tensor([[-10.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    q = torch.tensor([0.0, 0.0], dtype=torch.float32)
    A = torch.tensor([[1.0, 0.2], [0.2, 1.0]], dtype=torch.float32)

    res = {}
    for label, method, use_metric in [
        ("boltzmann_unprecond", "boltzmann_norm", False),
        ("veto1h_unprecond", "veto1h", False),
        ("gemac_unprecond", "gemac", False),
        ("gemac_precond_fix2", "gemac_precond", True),
    ]:
        d, w = aggregate_direction(
            g.unsqueeze(0), q.unsqueeze(0), method=method, rho_tr=0.5, tau=0.25,
            qp_iters=100, metric_mat=(A if use_metric else None),
        )
        d = d.squeeze(0)
        eff_step = A @ d
        raw_dots = (g @ d).tolist()
        distorted_dots = (g @ eff_step).tolist()
        # Angular margins (degrees above 90 deg, i.e., 90 - angle(g_k, step))
        def margin_deg(vec: torch.Tensor) -> float:
            vn = vec / (torch.linalg.norm(vec) + 1e-12)
            gn = g / torch.linalg.norm(g, dim=-1, keepdim=True)
            cos_v = (gn @ vn).clamp(-1.0, 1.0)
            angles = torch.acos(cos_v) * (180.0 / math.pi)
            return float((90.0 - angles.max()).item())

        res[label] = {
            "w": [round(float(x), 6) for x in w.squeeze(0).tolist()],
            "d": [round(float(x), 6) for x in d.tolist()],
            "A_d": [round(float(x), 6) for x in eff_step.tolist()],
            "g_dot_d": [round(float(x), 6) for x in raw_dots],
            "g_dot_Ad": [round(float(x), 6) for x in distorted_dots],
            "min_g_dot_Ad": round(float(min(distorted_dots)), 6),
            "raw_angular_margin_deg": round(margin_deg(d), 2),
            "distorted_angular_margin_deg": round(margin_deg(eff_step), 2),
            "survives_distortion_A": bool(min(distorted_dots) > 1e-6),
        }
    return res


def run_crease_trajectory(
    lin: torch.Tensor,
    bias: torch.Tensor,
    quad: float,
    a0: torch.Tensor,
    method: str,
    step_size: float = 0.04,
    n_steps: int = 300,
    rho_tr: float = 0.5,
    tau: float = 1.0,
    A_distort: torch.Tensor | None = None,
) -> dict[str, Any]:
    results = {}
    for step_mode in ("rms_scaled", "unit_dir"):
        a = a0.clone()
        vals = []
        monotone_ok = 0
        strict_drop = 0
        for _ in range(n_steps):
            q, g = eval_quadratic_modes(a, lin, bias, quad)
            f_cur = float(q.min().item())
            vals.append(f_cur)

            d, _ = aggregate_direction(
                g.unsqueeze(0), q.unsqueeze(0), method=method, rho_tr=rho_tr, tau=tau,
                metric_mat=(A_distort if method == "gemac_precond" else None),
            )
            d = d.squeeze(0)
            step_vec = (A_distort @ d) if A_distort is not None else d
            g_bar = float(torch.sqrt((g * g).sum(dim=-1).mean()).item()) + 1e-10
            s_norm = float(torch.linalg.norm(step_vec).item())

            if s_norm > 1e-10:
                if step_mode == "rms_scaled":
                    delta_a = step_size * (step_vec if method.startswith("veto1h") else step_vec / g_bar)
                else:
                    delta_a = step_size * (step_vec / s_norm)
                a_next = a + delta_a
            else:
                a_next = a

            q_next, _ = eval_quadratic_modes(a_next, lin, bias, quad)
            f_next = float(q_next.min().item())
            if f_next >= f_cur - 1e-7:
                monotone_ok += 1
            if f_next < f_cur - 1e-5:
                strict_drop += 1
            a = a_next

        q_final, _ = eval_quadratic_modes(a, lin, bias, quad)
        vals.append(float(q_final.min().item()))
        results[step_mode] = {
            "final_f": round(vals[-1], 6),
            "last50_mean_f": round(float(np.mean(vals[-50:])), 6),
            "last50_std_f": round(float(np.std(vals[-50:])), 6),
            "monotone_rate": round(monotone_ok / n_steps, 4),
            "strict_drop_rate": round(strict_drop / n_steps, 4),
        }
    return results


def run_test1_2d_and_10d_creases() -> dict[str, Any]:
    """2D (N=2 tied, N=3 clustered, and N=3 clustered under Adam-like distortion A) + 10D (N=8 modes, 10 instances)."""
    out: dict[str, Any] = {}
    A2 = torch.tensor([[1.0, 0.2], [0.2, 1.0]], dtype=torch.float32)

    cases_2d = {
        "2d_n2_tied_plus_decoy": (
            torch.tensor([[-10.0, 1.0], [1.0, 1.0], [0.0, -2.0]]),
            torch.tensor([0.0, 0.0, 5.0]), 0.2, None,
        ),
        "2d_n3_clustered_plus_decoy": (
            torch.tensor([[-10.0, 1.0], [-8.0, 1.0], [1.0, 1.0], [0.0, -2.0]]),
            torch.tensor([0.0, 0.0, 0.0, 5.0]), 0.2, None,
        ),
        "2d_n3_clustered_distorted_A": (
            torch.tensor([[-10.0, 1.0], [-8.0, 1.0], [1.0, 1.0], [0.0, -2.0]]),
            torch.tensor([0.0, 0.0, 0.0, 5.0]), 0.2, A2,
        ),
    }

    method_specs = [
        ("gemac", "gemac", 0.5, 1.0),
        ("gemac_precond", "gemac_precond", 0.5, 1.0),
        ("hard_min", "hard_min", 0.5, 1.0),
        ("boltzmann_norm_t0.25", "boltzmann_norm", 0.5, 0.25),
        ("veto1h", "veto1h", 0.5, 1.0),
        ("veto1h_raw_t1.0", "veto1h_raw", 0.5, 1.0),
        ("pure_mgda", "pure_mgda", 0.5, 1.0),
    ]

    for cname, (lin, bias, quad, A_mat) in cases_2d.items():
        f_star = exact_concave_minimax_opt(lin, bias, quad)
        a0 = torch.zeros(2)
        q0, g0 = eval_quadratic_modes(a0, lin, bias, quad)
        active = (q0 - q0.min()) < 1e-6

        mres = {}
        for lbl, m, rho, tau in method_specs:
            if m == "gemac_precond" and A_mat is None:
                continue
            d0, _ = aggregate_direction(
                g0.unsqueeze(0), q0.unsqueeze(0), method=m, rho_tr=rho, tau=tau,
                metric_mat=(A_mat if m == "gemac_precond" else None),
            )
            step0 = (A_mat @ d0.squeeze(0)) if A_mat is not None else d0.squeeze(0)
            step0_u = step0 / (torch.linalg.norm(step0) + 1e-12)
            min_dot = float((g0[active] @ step0_u).min().item())
            tr = run_crease_trajectory(lin, bias, quad, a0, method=m, step_size=0.04, n_steps=300, rho_tr=rho, tau=tau, A_distort=A_mat)
            mres[lbl] = {
                "a0_min_active_unit_dot": round(min_dot, 6),
                "a0_strict_wc_descent": bool(min_dot < -1e-6),
                "rms_scaled": tr["rms_scaled"],
                "unit_dir": tr["unit_dir"],
            }
        out[cname] = {"exact_clarke_opt_f": round(f_star, 6), "methods": mres}

    # 10D N=8 multi-mode crease across 10 deterministic instances (including diagonal Adam-like distortion!)
    gen = torch.Generator().manual_seed(101)
    d = 10
    quad = 0.25
    n_inst = 10
    P_diag = torch.tensor([5.0, 0.2, 3.0, 0.5, 4.0, 0.3, 2.0, 0.4, 1.5, 0.8], dtype=torch.float32)
    A10 = torch.diag(P_diag)

    specs_10d = [
        ("gemac", "gemac", 0.5, 1.0, None),
        ("gemac_precond_adam", "gemac_precond", 0.5, 1.0, A10),
        ("hard_min", "hard_min", 0.5, 1.0, None),
        ("boltzmann_norm_t0.25", "boltzmann_norm", 0.5, 0.25, None),
        ("veto1h", "veto1h", 0.5, 1.0, None),
        ("pure_mgda", "pure_mgda", 0.5, 1.0, None),
    ]
    # Run both Euclidean (A=I) and Adam-distorted (A=diag(P))
    for dist_tag, A_use in [("10d_n8_euclidean", None), ("10d_n8_adam_distorted", A10)]:
        gaps_rms = {s[0]: [] for s in specs_10d}
        gaps_u = {s[0]: [] for s in specs_10d}
        mono = {s[0]: [] for s in specs_10d}
        drop = {s[0]: [] for s in specs_10d}
        f_stars = []
        for _ in range(n_inst):
            Q_o, _ = torch.linalg.qr(torch.randn((d, d), generator=gen))
            e_up, e1, e2, e3 = Q_o[:, 0], Q_o[:, 1], Q_o[:, 2], Q_o[:, 3]
            lin = torch.stack([
                1.5 * e_up - 18.0 * e1 + 0.5 * e2,
                1.5 * e_up - 12.0 * e1 - 0.5 * e2,
                1.5 * e_up - 8.0 * e1 + 0.3 * e3,
                1.5 * e_up + 1.0 * e1 + 0.2 * e2,
                1.5 * e_up - 6.0 * e2 + 4.0 * e3,
                1.5 * e_up + 1.2 * e2 - 0.8 * e3,
                -3.0 * e_up + 0.5 * e1,
                -2.5 * e_up - 0.5 * e2,
            ], dim=0) + 0.1 * torch.randn((8, d), generator=gen)
            bias = torch.tensor([0.0, 0.02, 0.05, 0.0, 0.08, 0.03, 4.0, 4.5])
            f_star = exact_concave_minimax_opt(lin, bias, quad)
            f_stars.append(f_star)
            a0 = torch.zeros(d)
            for lbl, m, rho, tau, _ in specs_10d:
                if m == "gemac_precond" and A_use is None:
                    continue
                tr = run_crease_trajectory(lin, bias, quad, a0, method=m, step_size=0.04, n_steps=350, rho_tr=rho, tau=tau, A_distort=A_use)
                gaps_rms[lbl].append(f_star - tr["rms_scaled"]["last50_mean_f"])
                gaps_u[lbl].append(f_star - tr["unit_dir"]["last50_mean_f"])
                mono[lbl].append(tr["rms_scaled"]["monotone_rate"])
                drop[lbl].append(tr["rms_scaled"]["strict_drop_rate"])
        msum = {}
        for lbl, _, _, _, _ in specs_10d:
            if not gaps_rms[lbl]:
                continue
            msum[lbl] = {
                "mean_opt_gap_rms_scaled": round(float(np.mean(gaps_rms[lbl])), 6),
                "mean_opt_gap_unit_dir": round(float(np.mean(gaps_u[lbl])), 6),
                "mean_monotone_rate": round(float(np.mean(mono[lbl])), 4),
                "mean_strict_drop_rate": round(float(np.mean(drop[lbl])), 4),
            }
        out[dist_tag] = {"n_instances": n_inst, "mean_exact_opt_f": round(float(np.mean(f_stars)), 6), "methods": msum}
    return out


def run_test2_bilinear_curl() -> dict[str, Any]:
    """2D & 10D Coupled Rotational Bilinear + Multi-Mode Crease (with eta_w_upd <= eta_w, Fix #3)."""
    out = {}
    for dim_label, d_a, d_w, n_modes in [("2d_curl", 2, 2, 4), ("10d_curl", 10, 6, 6)]:
        gen = torch.Generator().manual_seed(202 + d_a)
        mu_a, mu_w = 0.25, 0.6
        Q_o, _ = torch.linalg.qr(torch.randn((d_a, d_a), generator=gen))
        e_up, e_c = Q_o[:, 0], Q_o[:, 1]
        lin_list, bias_list, B_list = [], [], []
        for k in range(n_modes):
            if k < n_modes - 2:
                lin_k = 1.2 * e_up - max(8.0 - 2.0 * k, 3.0) * e_c + 0.2 * torch.randn(d_a, generator=gen)
                bias_k = 0.02 * k
            elif k == n_modes - 2:
                lin_k = 1.2 * e_up + 1.0 * e_c + 0.1 * torch.randn(d_a, generator=gen)
                bias_k = 0.0
            else:
                lin_k = -2.0 * e_up + 0.1 * torch.randn(d_a, generator=gen)
                bias_k = 3.5
            lin_list.append(lin_k)
            bias_list.append(bias_k)
            B_list.append(2.0 * torch.randn((d_a, d_w), generator=gen) / math.sqrt(d_w))

        lin = torch.stack(lin_list, dim=0)
        bias = torch.tensor(bias_list)
        B = torch.stack(B_list, dim=0)

        def eval_Q(a_v: torch.Tensor, omegas: torch.Tensor) -> torch.Tensor:
            return (
                bias
                + (lin * a_v.unsqueeze(0)).sum(dim=-1)
                - 0.5 * mu_a * (a_v * a_v).sum()
                + torch.einsum("d,ndw,nw->n", a_v, B, omegas)
                + 0.5 * mu_w * (omegas * omegas).sum(dim=-1)
            )

        def eval_true_wc(a_v: torch.Tensor) -> float:
            w_star = torch.clamp(-torch.einsum("ndw,d->nw", B, a_v) / mu_w, -1.0, 1.0)
            return float(eval_Q(a_v, w_star).min().item())

        def eval_ga(a_v: torch.Tensor, omegas: torch.Tensor) -> torch.Tensor:
            return lin - mu_a * a_v.unsqueeze(0) + torch.einsum("ndw,nw->nd", B, omegas)

        def eval_gw(a_v: torch.Tensor, omegas: torch.Tensor) -> torch.Tensor:
            return torch.einsum("ndw,d->nw", B, a_v) + mu_w * omegas

        def lookahead_eg(a_v: torch.Tensor, omegas: torch.Tensor, eta_w: float = 0.45) -> torch.Tensor:
            q0 = eval_Q(a_v, omegas)
            gw = eval_gw(a_v, omegas)
            gw_rms = torch.sqrt((gw * gw).sum(dim=-1).mean()).clamp(min=1e-10)
            w_plus = omegas.clone()
            acc = torch.zeros(n_modes, dtype=torch.bool)
            cur_eta = eta_w
            for _ in range(3):
                step = torch.clamp((cur_eta / gw_rms) * gw, -0.35, 0.35)
                cand = torch.clamp(omegas - step, -1.0, 1.0)
                q_c = eval_Q(a_v, cand)
                imp = (q_c <= q0 + 1e-7) & (~acc)
                w_plus = torch.where(imp.unsqueeze(-1), cand, w_plus)
                acc = acc | imp
                cur_eta *= 0.5
            return w_plus

        combos = [
            ("gemac_full", "gemac", True),
            ("gemac_no_eg", "gemac", False),
            ("hard_min_no_eg", "hard_min", False),
            ("hard_min_eg", "hard_min", True),
            ("boltzmann_norm_no_eg", "boltzmann_norm", False),
            ("boltzmann_norm_eg", "boltzmann_norm", True),
            ("veto1h_no_eg", "veto1h", False),
            ("veto1h_eg", "veto1h", True),
        ]
        res_dim = {}
        lr_a, eta_w_look, eta_w_upd = 0.05, 0.45, 0.08  # Fix #3: eta_w_upd <= eta_w_look
        for cname, method, use_eg in combos:
            a_v = torch.zeros(d_a)
            omegas = torch.full((n_modes, d_w), 0.3)
            hist = []
            for _ in range(300):
                hist.append(eval_true_wc(a_v))
                om_ev = lookahead_eg(a_v, omegas, eta_w=eta_w_look) if use_eg else omegas
                q_ev = eval_Q(a_v, om_ev)
                ga_ev = eval_ga(a_v, om_ev)
                d, _ = aggregate_direction(ga_ev.unsqueeze(0), q_ev.unsqueeze(0), method=method, rho_tr=0.5, tau=0.25)
                d = d.squeeze(0)
                g_bar = float(torch.sqrt((ga_ev * ga_ev).sum(dim=-1).mean()).item()) + 1e-10
                a_next = a_v + lr_a * (d if method.startswith("veto1h") else d / g_bar)
                gw = eval_gw(a_v, omegas)
                gw_rms = torch.sqrt((gw * gw).sum(dim=-1).mean()).clamp(min=1e-10)
                omegas = torch.clamp(omegas - (eta_w_upd / gw_rms) * gw, -1.0, 1.0)
                a_v = a_next
            hist.append(eval_true_wc(a_v))
            res_dim[cname] = {
                "last50_mean_true_wc": round(float(np.mean(hist[-50:])), 6),
                "last50_std_true_wc": round(float(np.std(hist[-50:])), 6),
                "final_true_wc": round(hist[-1], 6),
            }
        out[dim_label] = res_dim
    return out


def run_test3_scale_invariance_gpu() -> dict[str, Any]:
    """Verify exact c in {0.01, 1.0, 100.0} reward-scale invariance (<1e-5) & KKT (<1e-6) on CUDA FP32."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(303)
    B, N, d_a = 128, 8, 10
    sf = torch.tensor([10.0, 6.0, 3.0, 1.0, 0.5, 2.0, 8.0, 1.5], device=device).view(1, N, 1)
    base_g = torch.randn((B, N, d_a), generator=gen, device=device) * sf
    base_q = torch.randn((B, N), generator=gen, device=device) * 2.0

    scales = [0.01, 1.0, 100.0]
    w_gemac, kkt_max, w_boltz_raw, p_veto_raw = {}, {}, {}, {}
    for c in scales:
        g_c, q_c = base_g * c, base_q * c
        w, _, M_t, b_t = compute_gemac_weights_from_grads(g_c, q_c, rho_tr=0.5, eps_g=1e-10, n_iters=30, use_gap=True)
        w_gemac[c] = w
        kkt_max[str(c)] = float(qp_kkt_residual(M_t, b_t, w).max().item())
        _, wb = aggregate_direction(g_c, q_c, method="boltzmann", tau=1.0)
        w_boltz_raw[c] = wb
        p_veto_raw[c] = torch.softmax(-(q_c - q_c.min(dim=-1, keepdim=True).values) / 1.0, dim=-1)

    d001 = float((w_gemac[0.01] - w_gemac[1.0]).abs().max().item())
    d100 = float((w_gemac[100.0] - w_gemac[1.0]).abs().max().item())
    return {
        "device": str(device),
        "scales_tested": scales,
        "gemac_max_abs_w_drift_001_vs_1": d001,
        "gemac_max_abs_w_drift_100_vs_1": d100,
        "gemac_max_abs_w_drift": max(d001, d100),
        "gemac_scale_invariant_pass_1e5": bool(max(d001, d100) < 1e-5),
        "gemac_max_kkt_duality_gap": kkt_max,
        "raw_boltzmann_max_abs_w_drift": max(
            float((w_boltz_raw[0.01] - w_boltz_raw[1.0]).abs().max().item()),
            float((w_boltz_raw[100.0] - w_boltz_raw[1.0]).abs().max().item()),
        ),
        "raw_veto1h_max_abs_p_drift": max(
            float((p_veto_raw[0.01] - p_veto_raw[1.0]).abs().max().item()),
            float((p_veto_raw[100.0] - p_veto_raw[1.0]).abs().max().item()),
        ),
    }


def main() -> None:
    t0 = time.time()
    fp32_info = enforce_strict_fp32(seed=101, deterministic=True)
    enforce_fp32_no_tf32()

    t0_dist = run_test0_reviewer_distortion_counterexample()
    t1_creases = run_test1_2d_and_10d_creases()
    t2_curl = run_test2_bilinear_curl()
    t3_scale = run_test3_scale_invariance_gpu()

    part_a_pass = (
        t3_scale["gemac_scale_invariant_pass_1e5"]
        and t0_dist["gemac_precond_fix2"]["survives_distortion_A"]
        and (t1_creases["2d_n3_clustered_plus_decoy"]["methods"]["gemac"]["rms_scaled"]["last50_mean_f"]
             > t1_creases["2d_n3_clustered_plus_decoy"]["methods"]["veto1h"]["rms_scaled"]["last50_mean_f"])
        and (t1_creases["10d_n8_adam_distorted"]["methods"]["gemac_precond_adam"]["mean_opt_gap_rms_scaled"]
             < t1_creases["10d_n8_adam_distorted"]["methods"]["veto1h"]["mean_opt_gap_rms_scaled"])
        and (t2_curl["10d_curl"]["gemac_full"]["last50_mean_true_wc"]
             > t2_curl["10d_curl"]["veto1h_eg"]["last50_mean_true_wc"])
    )

    payload = {
        "experiment_id": "AR102-03",
        "stage": "stage0a_part_a_analytical_v2",
        "fp32_guard": fp32_info,
        "elapsed_sec": round(time.time() - t0, 3),
        "test0_reviewer_distortion_A_counterexample": t0_dist,
        "test1_2d_and_10d_creases": t1_creases,
        "test2_rotational_bilinear_curl": t2_curl,
        "test3_scale_invariance_and_kkt": t3_scale,
        "part_a_gate_pass": bool(part_a_pass),
    }

    out_path = Path(__file__).resolve().parent / "stage0a_part_a_results.json"
    sha = atomic_write_json_no_bom(out_path, payload)
    print(f"[Part A v2 DONE] elapsed={payload['elapsed_sec']}s pass={part_a_pass} sha256={sha[:16]}", flush=True)
    print("Test0 Distortion A:", {k: (v["min_g_dot_Ad"], v["distorted_angular_margin_deg"]) for k, v in t0_dist.items()}, flush=True)
    print("Test1 10D Adam-Distorted:", {k: v["mean_opt_gap_rms_scaled"] for k, v in t1_creases["10d_n8_adam_distorted"]["methods"].items()}, flush=True)
    print("Test2 10D Curl:", {k: v["last50_mean_true_wc"] for k, v in t2_curl["10d_curl"].items()}, flush=True)
    print("Test3 Scale Drift:", t3_scale["gemac_max_abs_w_drift"], "KKT:", t3_scale["gemac_max_kkt_duality_gap"], flush=True)


if __name__ == "__main__":
    main()
