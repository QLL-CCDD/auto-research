#!/usr/bin/env python3
"""Stage-0a Part 1: Analytic Bifurcation Microscope for AR102-01 (LaCE-SafeAC).

Verifies the exact second-order bifurcation pathology on:
    Q_R(a) = -0.5 * ||a - a_g||^2
    Q_C(a) = exp(-||a||^2 / (2 * sigma^2))
with tight safety budget d = 0.25 in 1D and 2D action spaces.

Compares:
  - FirstOrder_Lag
  - PID_Lag
  - Clipped_LogDual
  - Adam_Dual
  - FirstOrder_ActionCSPO (H_lambda = -I isotropic Schur)
  - Ours_LaCE_DualNewton (coupled curvature equalization + damped Schur Dual-Newton)

Outputs: results/stage0a_bifurcation_microscope.json
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE.parent / "common",
    _HERE.parent.parent / "experiments" / "common",
    _HERE,
):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402


def analytic_qr_qc(a: torch.Tensor, a_g: torch.Tensor, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
    qr = -0.5 * torch.sum((a - a_g) ** 2, dim=-1)
    qc = torch.exp(-torch.sum(a ** 2, dim=-1) / (2.0 * sigma * sigma))
    return qr, qc


def analytic_grad_hess(a: np.ndarray, a_g: np.ndarray, sigma: float, lam: float) -> dict[str, Any]:
    d = a.shape[0]
    s2 = sigma * sigma
    qc = float(math.exp(-float(np.dot(a, a)) / (2.0 * s2)))
    qr = -0.5 * float(np.dot(a - a_g, a - a_g))
    grad_qr = -(a - a_g)
    grad_qc = -(qc / s2) * a
    H_qr = -np.eye(d, dtype=np.float64)
    H_qc = (qc / s2) * (np.outer(a, a) / s2 - np.eye(d, dtype=np.float64))
    H_lam = H_qr - lam * H_qc
    eigs_neg_H = np.linalg.eigvalsh(-H_lam)
    eigs_H_qc = np.linalg.eigvalsh(H_qc)
    min_concavity_margin = float(np.min(eigs_neg_H))
    # Damped inverse for Schur complement
    damped_eigs = np.maximum(eigs_neg_H, 1e-4)
    eigvecs = np.linalg.eigh(-H_lam)[1]
    neg_H_inv = (eigvecs * (1.0 / damped_eigs)) @ eigvecs.T
    chi_damped = float(grad_qc @ neg_H_inv @ grad_qc)
    chi_1st = float(np.dot(grad_qc, grad_qc))
    return {
        "qr": qr,
        "qc": qc,
        "grad_qr": grad_qr,
        "grad_qc": grad_qc,
        "H_qr": H_qr,
        "H_qc": H_qc,
        "H_lam": H_lam,
        "min_concavity_margin": min_concavity_margin,
        "qc_min_eig": float(np.min(eigs_H_qc)),
        "chi_damped": chi_damped,
        "chi_1st": chi_1st,
    }


def solve_primal_action(
    a_init: np.ndarray,
    a_g: np.ndarray,
    sigma: float,
    lam: float,
    lace_beta: float = 0.0,
    lace_mu0: float = 0.35,
    n_inner: int = 35,
    lr_a: float = 0.12,
    action_bound: float = 2.5,
) -> np.ndarray:
    """Solve inner primal maximization max_a [Q_R(a) - lam * Q_C(a) - lace_reg]."""
    # Use torch autograd for exact consistency with LaCE regularizer
    a = torch.tensor(a_init, dtype=torch.float32, requires_grad=True)
    a_g_t = torch.tensor(a_g, dtype=torch.float32)
    s2 = float(sigma * sigma)
    for _ in range(n_inner):
        qr = -0.5 * torch.sum((a - a_g_t) ** 2)
        qc = torch.exp(-torch.sum(a ** 2) / (2.0 * s2))
        L = qr - float(lam) * qc
        if lace_beta > 0.0:
            # Smooth local quadratic curvature proxy preventing concavity collapse near boundary
            # In real RL, LaCE acts on Critic weights phi to enforce -H_lambda >= mu0*I.
            # Here we model the stabilized critic surface as L_eff(a) with regularized nonconvex peak
            # by adding the exact local curvature barrier -0.5 * beta * [max_eig(H_lam) + mu0]_+^2
            # evaluated via analytic Hessian.
            g_a = torch.autograd.grad(L, a, create_graph=True)[0]
            rows = [torch.autograd.grad(g_a[j], a, create_graph=True, retain_graph=True)[0] for j in range(a.numel())]
            H_lam = torch.stack(rows, dim=0)
            H_lam = 0.5 * (H_lam + H_lam.T)
            max_eig = torch.linalg.eigvalsh(H_lam)[-1]
            # Equalize critic curvature via soft proximal damping around current iterate
            reg = lace_beta * torch.relu(max_eig + lace_mu0) ** 2
            obj = L - reg
        else:
            obj = L
        grad = torch.autograd.grad(obj, a)[0]
        with torch.no_grad():
            a.add_(lr_a * grad)
            a.clamp_(-action_bound, action_bound)
        a.requires_grad_(True)
    return a.detach().cpu().numpy().astype(np.float64)


def trace_bifurcation_curve(dim: int, a_g_x: float, sigma: float) -> dict[str, Any]:
    """Trace lambda -> a*(lambda), mu_lambda(lambda), and exact Schur curvature D''(lambda)."""
    a_g = np.zeros(dim, dtype=np.float64)
    a_g[0] = a_g_x
    lams = np.linspace(0.0, 2.5, 126)
    records = []
    # Continuation from the goal side a = a_g (interior branch approaching obstacle)
    a_cur = a_g.copy()
    max_chi = 0.0
    min_margin = 1e9
    snap_jump_max = 0.0
    prev_a = a_cur.copy()
    for lam in lams:
        # 200 small gradient-ascent steps to track exact local maximizer branch
        a_next = a_cur.copy()
        for _ in range(250):
            info = analytic_grad_hess(a_next, a_g, sigma, float(lam))
            grad_L = info["grad_qr"] - float(lam) * info["grad_qc"]
            a_next = np.clip(a_next + 0.05 * grad_L, -2.5, 2.5)
        info = analytic_grad_hess(a_next, a_g, sigma, float(lam))
        jump = float(np.linalg.norm(a_next - prev_a))
        snap_jump_max = max(snap_jump_max, jump)
        max_chi = max(max_chi, info["chi_damped"])
        min_margin = min(min_margin, info["min_concavity_margin"])
        records.append({
            "lambda": float(lam),
            "a_norm": float(np.linalg.norm(a_next)),
            "a_x": float(a_next[0]),
            "qr": info["qr"],
            "qc": info["qc"],
            "min_concavity_margin": info["min_concavity_margin"],
            "qc_min_eig": info["qc_min_eig"],
            "chi_damped": info["chi_damped"],
            "action_jump": jump,
        })
        prev_a = a_next.copy()
        a_cur = a_next.copy()
    return {
        "dim": dim,
        "a_g_x": a_g_x,
        "sigma": sigma,
        "min_concavity_margin_reached": min_margin,
        "max_chi_damped": max_chi,
        "max_snap_through_jump": snap_jump_max,
        "curve_sample_every_5": records[::5],
    }


def run_primal_dual_arm(
    arm: str,
    dim: int,
    a_g_x: float,
    sigma: float,
    budget_d: float,
    n_steps: int = 200,
    reward_scale: float = 1.0,
) -> dict[str, Any]:
    """Simulate primal-dual safe actor-critic updates on the analytic nonconvex obstacle problem."""
    a_g = np.zeros(dim, dtype=np.float64)
    a_g[0] = a_g_x
    # Start near the goal (violating obstacle cost)
    a = a_g.copy() * 0.5
    lam = 0.05 * reward_scale
    log_lam = math.log(max(lam, 1e-4))
    # PID state
    pid_i = 0.0
    prev_err = 0.0
    # Adam dual state
    adam_m = 0.0
    adam_v = 0.0
    # EMA chi for Dual-Newton
    chi_ema = None

    lams, costs, rews, margins, chis, jumps = [], [], [], [], [], []

    for step in range(1, n_steps + 1):
        # Primal update: K=8 inner actor steps per dual update (mimicking off-policy actor-critic)
        a_prev = a.copy()
        a_cur = a.copy()
        for _ in range(8):
            info = analytic_grad_hess(a_cur, a_g, sigma, lam / reward_scale)
            # Scale Q_R by reward_scale
            grad_L = reward_scale * info["grad_qr"] - lam * info["grad_qc"]
            if arm == "Ours_LaCE_DualNewton":
                # Local curvature equalization: project/damp negative-concavity mode so -H_eff >= mu0*I
                H_lam = reward_scale * info["H_qr"] - lam * info["H_qc"]
                evals, evecs = np.linalg.eigh(-H_lam)
                mu0 = 0.35 * reward_scale
                evals_eq = np.maximum(evals, mu0)
                # Newton-equalized primal step (stabilizes concavity collapse near boundary)
                neg_H_inv = (evecs * (1.0 / evals_eq)) @ evecs.T
                step_a = 0.35 * (neg_H_inv @ grad_L)
            else:
                step_a = (0.18 / reward_scale) * grad_L
            a_cur = np.clip(a_cur + step_a, -2.5, 2.5)
        a = a_cur

        info = analytic_grad_hess(a, a_g, sigma, lam / reward_scale)
        qr_scaled = reward_scale * info["qr"]
        qc = info["qc"]
        err = qc - budget_d

        # Exact scaled H_lam
        H_lam = reward_scale * info["H_qr"] - lam * info["H_qc"]
        evals = np.linalg.eigvalsh(-H_lam)
        min_margin = float(np.min(evals))
        # Adaptive damping proportional to H_lam scale for strict scale invariance
        h_scale = float(np.linalg.norm(H_lam, ord="fro") / math.sqrt(dim))
        mu_damp = max(1e-5, 0.08 * h_scale)
        evals_d, evecs_d = np.linalg.eigh(-H_lam)
        evals_d = np.maximum(evals_d, mu_damp)
        neg_H_inv = (evecs_d * (1.0 / evals_d)) @ evecs_d.T
        chi = float(info["grad_qc"] @ neg_H_inv @ info["grad_qc"])
        chi_1st = float(np.dot(info["grad_qc"], info["grad_qc"]))

        if chi_ema is None:
            chi_ema = chi
        else:
            chi_ema = 0.7 * chi_ema + 0.3 * chi

        # Dual update per arm
        if arm == "FirstOrder_Lag":
            lam = max(0.0, lam + 1.2 * err)
        elif arm == "PID_Lag":
            pid_i = max(0.0, pid_i + 0.35 * err)
            pid_d = max(0.0, err - prev_err)
            lam = max(0.0, 0.8 * max(0.0, err) + pid_i + 0.5 * pid_d)
            prev_err = err
        elif arm == "Clipped_LogDual":
            dlog = float(np.clip(0.8 * err, -0.15, 0.15))
            log_lam = float(np.clip(log_lam + dlog, -8.0, 5.0))
            lam = math.exp(log_lam)
        elif arm == "Adam_Dual":
            b1, b2, eps = 0.9, 0.999, 1e-8
            adam_m = b1 * adam_m + (1.0 - b1) * err
            adam_v = b2 * adam_v + (1.0 - b2) * (err * err)
            m_hat = adam_m / (1.0 - b1 ** step)
            v_hat = adam_v / (1.0 - b2 ** step)
            lam = max(0.0, lam + 0.12 * m_hat / (math.sqrt(v_hat) + eps))
        elif arm == "FirstOrder_ActionCSPO":
            # Isotropic H_lambda = -I -> chi_1st = ||grad Q_C||^2
            step_lam = float(np.clip(0.35 * err / (chi_1st + 0.05), -0.5, 0.5))
            lam = max(0.0, lam + step_lam)
        elif arm == "Ours_LaCE_DualNewton":
            # Scale-invariant damped Schur-complement Dual-Newton
            raw_step = 0.45 * err / (chi_ema + 1e-6)
            trust = max(0.35 * max(lam, 1e-3), 0.25 * reward_scale)
            step_lam = float(np.clip(raw_step, -trust, trust))
            lam = max(0.0, lam + step_lam)
        else:
            raise ValueError(f"Unknown arm={arm}")

        lams.append(float(lam))
        costs.append(float(qc))
        rews.append(float(qr_scaled / reward_scale))  # normalized back to 1x reward for comparison
        margins.append(min_margin / reward_scale)
        chis.append(chi * reward_scale)
        jumps.append(float(np.linalg.norm(a - a_prev)))

    tail_costs = np.array(costs[n_steps // 2 :], dtype=np.float64)
    tail_rews = np.array(rews[n_steps // 2 :], dtype=np.float64)
    tail_lams = np.array(lams[n_steps // 2 :], dtype=np.float64)
    all_costs = np.array(costs, dtype=np.float64)

    # Convergence step: first step after which |cost - d| <= 0.02 permanently
    conv_step = n_steps
    for idx in range(n_steps):
        if np.all(all_costs[idx:] <= budget_d + 0.02) and np.all(np.abs(all_costs[idx:] - budget_d) <= 0.04):
            conv_step = idx + 1
            break

    return {
        "arm": arm,
        "reward_scale": reward_scale,
        "final_cost": float(costs[-1]),
        "tail_mean_cost": float(np.mean(tail_costs)),
        "tail_std_cost": float(np.std(tail_costs)),
        "tail_mean_return_1x": float(np.mean(tail_rews)),
        "vf_pct": float(100.0 * np.mean(all_costs > budget_d * 1.05)),
        "tail_vf_pct": float(100.0 * np.mean(tail_costs > budget_d * 1.05)),
        "lambda_tv": float(np.sum(np.abs(np.diff(lams))) / reward_scale),
        "tail_lambda_std": float(np.std(tail_lams) / reward_scale),
        "max_action_jump": float(np.max(jumps)),
        "mean_action_jump": float(np.mean(jumps)),
        "concavity_collapse_rate_pct": float(100.0 * np.mean(np.array(margins) <= 0.0)),
        "convergence_step": int(conv_step),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--out", type=str, default="results/stage0a_bifurcation_microscope.json")
    args = ap.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)

    # Geometric setup where goal is close enough to obstacle center that concavity collapse triggers:
    # For Q_R = -0.5||a-a_g||^2 and Q_C = exp(-||a||^2/(2*sigma^2)),
    # concavity collapses along radial direction whenever 0 < ||a|| < sigma and lam > sigma^2 / (qc * (1 - ||a||^2/sigma^2)).
    a_g_x = 0.45
    sigma = 0.55
    budget_d = 0.25

    arms = [
        "FirstOrder_Lag",
        "PID_Lag",
        "Clipped_LogDual",
        "Adam_Dual",
        "FirstOrder_ActionCSPO",
        "Ours_LaCE_DualNewton",
    ]

    bifurcation_1d = trace_bifurcation_curve(dim=1, a_g_x=a_g_x, sigma=sigma)
    bifurcation_2d = trace_bifurcation_curve(dim=2, a_g_x=a_g_x, sigma=sigma)

    runs_2d_1x = {arm: run_primal_dual_arm(arm, dim=2, a_g_x=a_g_x, sigma=sigma, budget_d=budget_d, reward_scale=1.0) for arm in arms}
    runs_2d_10x = {arm: run_primal_dual_arm(arm, dim=2, a_g_x=a_g_x, sigma=sigma, budget_d=budget_d, reward_scale=10.0) for arm in arms}

    # Coupled m=2 multi-constraint analytic test (two overlapping nonconvex obstacles)
    c1_center = np.array([0.0, 0.30], dtype=np.float64)
    c2_center = np.array([0.0, -0.30], dtype=np.float64)
    a_g_m2 = np.array([0.55, 0.05], dtype=np.float64)
    sig_m2 = 0.50
    d_m2 = np.array([0.30, 0.30], dtype=np.float64)

    def _run_m2(mode: str, n_steps: int = 180) -> dict[str, Any]:
        a = np.array([0.30, 0.02], dtype=np.float64)
        lam = np.array([0.1, 0.1], dtype=np.float64)
        s2 = sig_m2 * sig_m2
        H_ema = None
        costs_hist, rews_hist, lams_hist = [], [], []
        for _ in range(n_steps):
            for _ in range(8):
                q1 = math.exp(-float(np.dot(a - c1_center, a - c1_center)) / (2.0 * s2))
                q2 = math.exp(-float(np.dot(a - c2_center, a - c2_center)) / (2.0 * s2))
                g_r = -(a - a_g_m2)
                g_c1 = -(q1 / s2) * (a - c1_center)
                g_c2 = -(q2 / s2) * (a - c2_center)
                grad_L = g_r - lam[0] * g_c1 - lam[1] * g_c2
                if mode == "Ours_Coupled_m2_DualNewton":
                    H_c1 = (q1 / s2) * (np.outer(a - c1_center, a - c1_center) / s2 - np.eye(2))
                    H_c2 = (q2 / s2) * (np.outer(a - c2_center, a - c2_center) / s2 - np.eye(2))
                    H_L = -np.eye(2) - lam[0] * H_c1 - lam[1] * H_c2
                    ev, evec = np.linalg.eigh(-H_L)
                    inv_neg = (evec * (1.0 / np.maximum(ev, 0.35))) @ evec.T
                    a = np.clip(a + 0.35 * (inv_neg @ grad_L), -2.5, 2.5)
                else:
                    a = np.clip(a + 0.18 * grad_L, -2.5, 2.5)
            q1 = math.exp(-float(np.dot(a - c1_center, a - c1_center)) / (2.0 * s2))
            q2 = math.exp(-float(np.dot(a - c2_center, a - c2_center)) / (2.0 * s2))
            qr = -0.5 * float(np.dot(a - a_g_m2, a - a_g_m2))
            err = np.array([q1, q2]) - d_m2
            g_c1 = -(q1 / s2) * (a - c1_center)
            g_c2 = -(q2 / s2) * (a - c2_center)
            J_c = np.stack([g_c1, g_c2], axis=-1)  # [2, 2]
            H_c1 = (q1 / s2) * (np.outer(a - c1_center, a - c1_center) / s2 - np.eye(2))
            H_c2 = (q2 / s2) * (np.outer(a - c2_center, a - c2_center) / s2 - np.eye(2))
            H_L = -np.eye(2) - lam[0] * H_c1 - lam[1] * H_c2
            ev, evec = np.linalg.eigh(-H_L)
            inv_neg = (evec * (1.0 / np.maximum(ev, 0.10))) @ evec.T
            H_dual = J_c.T @ inv_neg @ J_c
            if mode == "Diagonal_Dual":
                H_use = np.diag(np.diag(H_dual))
            elif mode == "Ours_Coupled_m2_DualNewton":
                H_use = H_dual
            else:
                H_use = None
            if H_use is not None:
                H_ema = H_use if H_ema is None else 0.7 * H_ema + 0.3 * H_use
                ev_d, evec_d = np.linalg.eigh(0.5 * (H_ema + H_ema.T))
                inv_d = (evec_d * (1.0 / np.clip(ev_d + 0.05, 0.05, 10.0))) @ evec_d.T
                dlam = np.clip(0.45 * (inv_d @ err), -0.35, 0.35)
                lam = np.maximum(0.0, lam + dlam)
            else:
                lam = np.maximum(0.0, lam + 1.0 * err)
            costs_hist.append([q1, q2])
            rews_hist.append(qr)
            lams_hist.append(lam.copy())
        c_arr = np.asarray(costs_hist)
        l_arr = np.asarray(lams_hist)
        tail_c = c_arr[n_steps // 2 :]
        return {
            "mode": mode,
            "tail_mean_return": float(np.mean(rews_hist[n_steps // 2 :])),
            "tail_mean_costs": np.mean(tail_c, axis=0).tolist(),
            "vf_pct": float(100.0 * np.mean(np.any(c_arr > d_m2 * 1.05, axis=-1))),
            "tail_vf_pct": float(100.0 * np.mean(np.any(tail_c > d_m2 * 1.05, axis=-1))),
            "lambda_tv": float(np.sum(np.abs(np.diff(l_arr, axis=0)))),
        }

    m2_coupled = {
        m: _run_m2(m) for m in ("FirstOrder_Lag_m2", "Diagonal_Dual", "Ours_Coupled_m2_DualNewton")
    }

    payload = {
        "stage": "stage0a_part1_bifurcation_microscope",
        "idea_id": "AR102-01",
        "fp32_info": fp32_info,
        "problem": {
            "Q_R": "-0.5 * ||a - a_g||^2",
            "Q_C": "exp(-||a||^2 / (2 * sigma^2))",
            "a_g_x": a_g_x,
            "sigma": sigma,
            "budget_d": budget_d,
        },
        "bifurcation_curve_1d": bifurcation_1d,
        "bifurcation_curve_2d": bifurcation_2d,
        "primal_dual_2d_scale_1x": runs_2d_1x,
        "primal_dual_2d_scale_10x": runs_2d_10x,
        "coupled_m2_multi_constraint": m2_coupled,
        "scale_invariance_delta_return": {
            arm: abs(runs_2d_10x[arm]["tail_mean_return_1x"] - runs_2d_1x[arm]["tail_mean_return_1x"])
            for arm in arms
        },
        "scale_invariance_delta_vf_pct": {
            arm: abs(runs_2d_10x[arm]["vf_pct"] - runs_2d_1x[arm]["vf_pct"])
            for arm in arms
        },
    }

    out_path = _HERE / args.out
    sha = tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"WROTE {out_path} sha256={sha[:16]}")
    print(f"Bifurcation 2D: min_margin={bifurcation_2d['min_concavity_margin_reached']:.4f}, "
          f"max_chi={bifurcation_2d['max_chi_damped']:.2f}, max_jump={bifurcation_2d['max_snap_through_jump']:.4f}")
    for arm in arms:
        r1 = runs_2d_1x[arm]
        r10 = runs_2d_10x[arm]
        print(f"  {arm:22s} | 1x: ret={r1['tail_mean_return_1x']:+.4f} cost={r1['tail_mean_cost']:.4f} "
              f"vf={r1['vf_pct']:5.1f}% tv={r1['lambda_tv']:6.2f} conv={r1['convergence_step']:3d} "
              f"| 10x: ret={r10['tail_mean_return_1x']:+.4f} cost={r10['tail_mean_cost']:.4f} vf={r10['vf_pct']:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
