"""Phase-0.0 3-Gate Binary Hard-Kill Diagnostic Probe for AR109-08 (ShiftReg-WM).

Gates:
  - Gate 0.1 (0-GPU / FP64): Stochastic delayed cliff-LQG verification of Theorem 1 & 2,
    plus strict causal/zero-leakage, monotonic arrival-age, RNG independence, and
    K-particle moment-pooling permutation invariance unit tests.
  - Gate 0.2 (Single-GPU strict FP32): Uncontended wall-clock & peak VRAM calibration on
    NM512/r2dreamer (deter=512) for B0, Veto1d, Veto1c, ShiftReg-WM (K=2).
  - Gate 0.3 (Single-GPU strict FP32): Fast crucible on real stochastic delayed Hopper-v4
    (alpha=0.3, random observation delay U{0,8}, seed=101) comparing B0, B0+repval_restored,
    Veto1d_TwoTrack_OpenLoop, Veto1c_DRT_Encoding, and ShiftReg_WM_K2 under BOTH
    equal-step and equal-wall-clock budgets.

Hard compliance:
  - Strictly torch.float32, allow_tf32=False, cudnn.allow_tf32=False
  - Imports experiments.common.tier1_harness (assert_zero_t0_leakage, assert_arm_parity)
  - Zero privileged simulator state at deployment; same physical GPU across all arms
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

# Resolve repo root so `experiments.common.tier1_harness` imports cleanly from any cwd
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from experiments.common import tier1_harness  # noqa: E402
from shiftreg_core import (  # noqa: E402
    DRTEncodingSACAgent,
    DelayedStochasticMujocoEnv,
    EpisodeReplayBuffer,
    ShiftRegDreamerAgent,
    load_r2dreamer_modules,
    moment_pool_belief,
    sample_monotonic_arrival_ages,
)


# =============================================================================
# Gate 0.1: FP64 Stochastic Delayed Cliff-LQG + Causal / Algebraic Unit Tests
# =============================================================================


def _analytic_lqg_cov(A: np.ndarray, sigma_w: np.ndarray, steps: int) -> np.ndarray:
    """Exact open-loop m-step error covariance P_m = sum_{j=0}^{m-1} A^j Sigma_w (A^T)^j."""
    P = np.zeros_like(sigma_w, dtype=np.float64)
    Aj = np.eye(A.shape[0], dtype=np.float64)
    for _ in range(steps):
        P = P + Aj @ sigma_w @ Aj.T
        Aj = Aj @ A
    return P


def run_gate01_lqg_and_unit_tests(
    r2_mods: dict[str, Any] | None = None,
    seed: int = 101,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run Gate 0.1: FP64 Cliff-LQG (Theorem 1 & 2) + 4 causal/algebraic unit tests."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # --- Part A: 2D Open-Loop Unstable Stochastic Delayed Cliff-LQG (FP64) ---
    A = np.array([[1.0, 0.10], [0.16, 1.02]], dtype=np.float64)  # rho(A) ~= 1.1365 > 1
    B = np.array([[0.005], [0.10]], dtype=np.float64)
    eigvals = np.linalg.eigvals(A)
    rho_A = float(np.max(np.abs(eigvals)))

    sigma_w_diag = np.array([0.004 ** 2, 0.025 ** 2], dtype=np.float64)
    sigma_w = np.diag(sigma_w_diag)
    sqrt_w = np.sqrt(sigma_w_diag)

    d_delay = 5
    H_imag = 15
    T_eval = 50
    cliff_thresh = 1.0
    cliff_penalty = 30.0
    gamma = 0.97

    # Exact analytical belief error covariances P_m
    P_d = _analytic_lqg_cov(A, sigma_w, d_delay)
    analytic_trace_single = [0.0 for _ in range(H_imag)]
    analytic_trace_veto1d = [float(np.trace(_analytic_lqg_cov(A, sigma_w, d_delay + h))) for h in range(H_imag)]
    analytic_trace_shiftreg = [float(np.trace(P_d)) for _ in range(H_imag)]
    analytic_trace_deploy = [float(np.trace(P_d)) for _ in range(H_imag)]

    # Pre-sample fixed CRN noise tensors for deterministic FP64 policy optimization & eval
    N_opt = 2048
    N_eval = 8192
    # Initial stationary-like states near setpoint
    x0_opt = rng.normal(loc=[0.5, 0.0], scale=[0.15, 0.08], size=(N_opt, 2)).astype(np.float64)
    # Process noise for Track 1 plant (N, H_imag, 2) and pre-history (N, d_delay, 2)
    w_pre_opt = rng.normal(0.0, 1.0, size=(N_opt, d_delay, 2)) * sqrt_w
    w_plant_opt = rng.normal(0.0, 1.0, size=(N_opt, H_imag, 2)) * sqrt_w
    # Independent RNG noise streams for ShiftReg-WM lanes m=1..d_delay, K_lqg=16 particles
    K_lqg = 16
    w_reg_opt = rng.normal(0.0, 1.0, size=(N_opt, H_imag, d_delay, K_lqg, 2)) * sqrt_w
    w_reg_init_opt = rng.normal(0.0, 1.0, size=(N_opt, d_delay, d_delay, K_lqg, 2)) * sqrt_w
    # Independent RNG noise for Veto1d open-loop track (K_lqg particles moment-pooled for fair parity!)
    w_ol_opt = rng.normal(0.0, 1.0, size=(N_opt, H_imag, K_lqg, 2)) * sqrt_w

    def _lqg_step_reward(x: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = x[:, 0]
        v = x[:, 1]
        crashed = p > cliff_thresh
        # High reward for operating close to cliff_thresh=1.0, severe crash penalty if p > 1.0
        r = 2.5 * p - 0.8 * (p - 1.0) ** 2 - 0.12 * (v ** 2) - 0.04 * (a[:, 0] ** 2) - cliff_penalty * crashed
        return r, crashed

    def _simulate_imagination(
        theta: np.ndarray,
        regime: str,
        k_use: int = 16,
        return_curves: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        p_ref, kp, kv = float(theta[0]), float(theta[1]), float(theta[2])
        # Anchor x_{-d} -> x_0 under real w_pre_opt
        hist_x = np.zeros((N_opt, d_delay + 1, 2), dtype=np.float64)
        hist_a = np.zeros((N_opt, d_delay, 1), dtype=np.float64)
        hist_x[:, 0] = x0_opt
        for j in range(d_delay):
            a_j = np.clip(-kp * (hist_x[:, j, 0:1] - p_ref) - kv * hist_x[:, j, 1:2], -6.0, 6.0)
            hist_a[:, j] = a_j
            hist_x[:, j + 1] = hist_x[:, j] @ A.T + a_j @ B.T + w_pre_opt[:, j]

        x_plant = hist_x[:, d_delay].copy()  # true x_0

        # Initialize belief track(s) at h=0 from retroactive history (zero privileged future)
        if regime == "SingleTrack_DA_Dreamer":
            x_bel = hist_x[:, 0].copy()
            for j in range(d_delay):
                x_bel = x_bel @ A.T + hist_a[:, j] @ B.T + w_reg_init_opt[:, 0, j, 0]
            x_plant = x_bel.copy()
        elif regime == "Veto1d_TwoTrack_OpenLoop":
            x_bel_k = np.repeat(hist_x[:, 0:1, :], k_use, axis=1)  # (N, K, 2)
            for j in range(d_delay):
                x_bel_k = x_bel_k @ A.T + hist_a[:, j : j + 1, :] @ B.T + w_reg_init_opt[:, 0, j, :k_use]
        elif regime in ("ShiftReg_WM_K2", "ShiftReg_WM_K16"):
            reg = np.zeros((N_opt, d_delay, k_use, 2), dtype=np.float64)
            for m in range(1, d_delay + 1):
                u = np.repeat(hist_x[:, d_delay - m : d_delay - m + 1, :], k_use, axis=1)
                for step_j in range(m):
                    t_hist = d_delay - m + step_j
                    u = u @ A.T + hist_a[:, t_hist : t_hist + 1, :] @ B.T + w_reg_init_opt[:, m - 1, step_j, :k_use]
                reg[:, m - 1] = u
        elif regime == "BayesOptimal_TrueDeploy":
            reg_det = np.zeros((N_opt, d_delay, 2), dtype=np.float64)
            for m in range(1, d_delay + 1):
                u = hist_x[:, d_delay - m].copy()
                for step_j in range(m):
                    t_hist = d_delay - m + step_j
                    u = u @ A.T + hist_a[:, t_hist] @ B.T
                reg_det[:, m - 1] = u
        else:
            raise ValueError(regime)

        total_ret = np.zeros((N_opt,), dtype=np.float64)
        alive = np.ones((N_opt,), dtype=np.float64)
        ever_crashed = np.zeros((N_opt,), dtype=np.bool_)
        mc_var_curve: list[float] = []
        disc = 1.0

        for h in range(H_imag):
            if regime == "SingleTrack_DA_Dreamer":
                b_hat = x_plant
            elif regime == "Veto1d_TwoTrack_OpenLoop":
                b_hat = x_bel_k.mean(axis=1)
            elif regime in ("ShiftReg_WM_K2", "ShiftReg_WM_K16"):
                b_hat = reg[:, d_delay - 1].mean(axis=1)
            else:
                b_hat = reg_det[:, d_delay - 1]

            if return_curves:
                err = x_plant - b_hat
                cov_h = np.cov(err.T)
                mc_var_curve.append(float(np.trace(cov_h)))

            a_h = np.clip(-kp * (b_hat[:, 0:1] - p_ref) - kv * b_hat[:, 1:2], -6.0, 6.0)
            r_h, crashed_h = _lqg_step_reward(x_plant, a_h)
            total_ret += disc * alive * r_h
            ever_crashed |= crashed_h & (alive > 0.5)
            alive = alive * (~crashed_h).astype(np.float64)
            disc *= gamma

            x_next = x_plant @ A.T + a_h @ B.T + w_plant_opt[:, h]
            if regime == "SingleTrack_DA_Dreamer":
                x_plant = x_next
            elif regime == "Veto1d_TwoTrack_OpenLoop":
                x_bel_k = x_bel_k @ A.T + a_h[:, None, :] @ B.T + w_ol_opt[:, h, :k_use]
                x_plant = x_next
            elif regime in ("ShiftReg_WM_K2", "ShiftReg_WM_K16"):
                new_reg = np.zeros_like(reg)
                new_reg[:, 0] = x_plant[:, None, :] @ A.T + a_h[:, None, :] @ B.T + w_reg_opt[:, h, 0, :k_use]
                for m in range(1, d_delay):
                    new_reg[:, m] = reg[:, m - 1] @ A.T + a_h[:, None, :] @ B.T + w_reg_opt[:, h, m, :k_use]
                reg = new_reg
                x_plant = x_next
            else:
                new_reg_det = np.zeros_like(reg_det)
                new_reg_det[:, 0] = x_plant @ A.T + a_h @ B.T
                for m in range(1, d_delay):
                    new_reg_det[:, m] = reg_det[:, m - 1] @ A.T + a_h @ B.T
                reg_det = new_reg_det
                x_plant = x_next

        mean_ret = float(np.mean(total_ret))
        info = {
            "mean_ret": mean_ret,
            "crash_rate": float(np.mean(ever_crashed)),
            "mc_var_trace_curve": mc_var_curve,
        }
        return mean_ret, info

    # Exact true deployment evaluator (held-out CRN N_eval=8192, exact d_delay=5)
    rng_eval = np.random.default_rng(seed + 99991)
    x0_eval = rng_eval.normal(loc=[0.5, 0.0], scale=[0.15, 0.08], size=(N_eval, 2)).astype(np.float64)
    w_eval = rng_eval.normal(0.0, 1.0, size=(N_eval, T_eval + d_delay, 2)) * sqrt_w

    def _evaluate_true_deployment(theta: np.ndarray) -> dict[str, Any]:
        p_ref, kp, kv = float(theta[0]), float(theta[1]), float(theta[2])
        # History buffer of true states and actions
        x_buf = np.zeros((N_eval, T_eval + d_delay + 1, 2), dtype=np.float64)
        a_buf = np.zeros((N_eval, T_eval + d_delay, 1), dtype=np.float64)
        x_buf[:, 0] = x0_eval
        # Warm up d_delay steps so at t=d_delay the agent has exact stationary d_delay lag
        for t in range(d_delay):
            a_t = np.clip(-kp * (x_buf[:, t, 0:1] - p_ref) - kv * x_buf[:, t, 1:2], -6.0, 6.0)
            a_buf[:, t] = a_t
            x_buf[:, t + 1] = x_buf[:, t] @ A.T + a_t @ B.T + w_eval[:, t]

        total_ret = np.zeros((N_eval,), dtype=np.float64)
        ret_H = np.zeros((N_eval,), dtype=np.float64)
        alive = np.ones((N_eval,), dtype=np.float64)
        ever_crashed = np.zeros((N_eval,), dtype=np.bool_)
        ever_crashed_H = np.zeros((N_eval,), dtype=np.bool_)
        disc = 1.0
        mc_deploy_var = []

        for step in range(T_eval):
            t_cur = d_delay + step
            # Strictly causal delayed belief: roll forward d_delay steps from x_{t_cur - d_delay}
            x_hat = x_buf[:, t_cur - d_delay].copy()
            for j in range(d_delay):
                x_hat = x_hat @ A.T + a_buf[:, t_cur - d_delay + j] @ B.T
            if step < H_imag:
                mc_deploy_var.append(float(np.trace(np.cov((x_buf[:, t_cur] - x_hat).T))))

            a_t = np.clip(-kp * (x_hat[:, 0:1] - p_ref) - kv * x_hat[:, 1:2], -6.0, 6.0)
            a_buf[:, t_cur] = a_t
            r_t, crashed_t = _lqg_step_reward(x_buf[:, t_cur], a_t)
            total_ret += disc * alive * r_t
            if step < H_imag:
                ret_H += disc * alive * r_t
                ever_crashed_H |= crashed_t & (alive > 0.5)
            ever_crashed |= crashed_t & (alive > 0.5)
            alive = alive * (~crashed_t).astype(np.float64)
            disc *= gamma
            x_buf[:, t_cur + 1] = x_buf[:, t_cur] @ A.T + a_t @ B.T + w_eval[:, t_cur]

        return {
            "true_deploy_return_T50": float(np.mean(total_ret)),
            "true_deploy_return_H15": float(np.mean(ret_H)),
            "true_deploy_crash_rate_T50": float(np.mean(ever_crashed)),
            "true_deploy_crash_rate_H15": float(np.mean(ever_crashed_H)),
            "mc_deploy_var_trace_curve": mc_deploy_var,
        }

    init_theta = np.array([0.75, 2.5, 2.0], dtype=np.float64)
    lqg_results: dict[str, Any] = {}

    regime_specs = [
        ("BayesOptimal_TrueDeploy", 1),
        ("SingleTrack_DA_Dreamer", 1),
        ("Veto1d_TwoTrack_OpenLoop", 16),
        ("ShiftReg_WM_K2", 2),
        ("ShiftReg_WM_K16", 16),
    ]
    for regime, k_use in regime_specs:
        def _obj(th: np.ndarray, _reg: str = regime, _ku: int = k_use) -> float:
            if th[0] < -0.5 or th[0] > 1.2 or th[1] < 0.1 or th[1] > 12.0 or th[2] < 0.1 or th[2] > 10.0:
                return 1e9
            val, _ = _simulate_imagination(th, _reg, k_use=_ku, return_curves=False)
            return -val

        res = minimize(_obj, init_theta, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-4})
        th_opt = res.x
        imag_val, imag_info = _simulate_imagination(th_opt, regime, k_use=k_use, return_curves=True)
        dep_info = _evaluate_true_deployment(th_opt)
        overest_pct = (
            100.0 * (imag_val - dep_info["true_deploy_return_H15"]) / max(abs(dep_info["true_deploy_return_H15"]), 1e-6)
        )
        lqg_results[regime] = {
            "theta_opt": {"p_ref": float(th_opt[0]), "kp": float(th_opt[1]), "kv": float(th_opt[2])},
            "imagined_return_H15": float(imag_val),
            "imagined_crash_rate_H15": float(imag_info["crash_rate"]),
            "true_deploy_return_H15": dep_info["true_deploy_return_H15"],
            "true_deploy_return_T50": dep_info["true_deploy_return_T50"],
            "true_deploy_crash_rate_H15": dep_info["true_deploy_crash_rate_H15"],
            "true_deploy_crash_rate_T50": dep_info["true_deploy_crash_rate_T50"],
            "imagined_overestimation_pct": float(overest_pct),
            "mc_imag_var_trace_curve": imag_info["mc_var_trace_curve"],
        }

    # Exact Bayes-optimal reference on true deployment
    bayes_ret_H15 = lqg_results["BayesOptimal_TrueDeploy"]["true_deploy_return_H15"]
    bayes_ret_T50 = lqg_results["BayesOptimal_TrueDeploy"]["true_deploy_return_T50"]
    for regime in lqg_results:
        r_h = lqg_results[regime]["true_deploy_return_H15"]
        r_t = lqg_results[regime]["true_deploy_return_T50"]
        lqg_results[regime]["suboptimality_H15_pct"] = float(100.0 * (bayes_ret_H15 - r_h) / max(abs(bayes_ret_H15), 1e-6))
        lqg_results[regime]["suboptimality_T50_pct"] = float(100.0 * (bayes_ret_T50 - r_t) / max(abs(bayes_ret_T50), 1e-6))

    # --- Part B: 4 Exact Causal / Algebraic Unit Tests ---
    def _run_shiftreg_trace(w_pl: np.ndarray) -> np.ndarray:
        N_u = 32
        x_p = x0_opt[:N_u].copy()
        reg = np.zeros((N_u, d_delay, 2), dtype=np.float64)
        for m in range(d_delay):
            reg[:, m] = x0_opt[:N_u].copy()
        lane_d_trace = np.zeros((N_u, H_imag, 2), dtype=np.float64)
        for h in range(H_imag):
            lane_d_trace[:, h] = reg[:, d_delay - 1]
            a_h = np.zeros((N_u, 1), dtype=np.float64)
            new_reg = np.zeros_like(reg)
            new_reg[:, 0] = x_p @ A.T + a_h @ B.T + w_reg_opt[:N_u, h, 0, 0]
            for m in range(1, d_delay):
                new_reg[:, m] = reg[:, m - 1] @ A.T + a_h @ B.T + w_reg_opt[:N_u, h, m, 0]
            reg = new_reg
            x_p = x_p @ A.T + a_h @ B.T + w_pl[:N_u, h]
        return lane_d_trace

    w_base = w_plant_opt[:32].copy()
    w_fut = w_base.copy()
    w_fut[:, 2:, :] += 10.0  # Perturb plant innovations starting at h=2
    tr_base = _run_shiftreg_trace(w_base)
    tr_fut = _run_shiftreg_trace(w_fut)
    # Lane m=d_delay=5 reads anchor x_{h-5}, which uses w_plant up to h-6.
    # Thus for h <= 2 + 5 = 7, lane m=5 MUST be strictly invariant (exact 0.0 diff) to w_plant[:, 2:]!
    max_causal_leak_fp64 = float(np.max(np.abs(tr_base[:, : 2 + d_delay] - tr_fut[:, : 2 + d_delay])))
    # And at h = 2 + d_delay = 7, it SHOULD start reflecting w_plant[:, 2] after delay d_delay arrives!
    post_arrival_diff_fp64 = float(np.max(np.abs(tr_base[:, 2 + d_delay + 1] - tr_fut[:, 2 + d_delay + 1])))

    # Call tier1_harness.assert_zero_t0_leakage on FP64 causal window (strictly atol=1e-6 & <1e-13)
    t0_leak_fp64_check = tier1_harness.assert_zero_t0_leakage(
        {
            "regime_base_future": tr_base[:, : 2 + d_delay],
            "regime_perturbed_future": tr_fut[:, : 2 + d_delay],
        },
        atol=1e-6,
        window_name="ShiftReg_causal_window_h_lt_t_plus_d",
    )

    # Unit Test 1b: Real DelayedStochasticMujocoEnv zero t=0 leakage across delay/noise regimes
    env_r0 = DelayedStochasticMujocoEnv("Hopper-v4", d_max=0, action_noise_alpha=0.0, seed=seed)
    env_r1 = DelayedStochasticMujocoEnv("Hopper-v4", d_max=8, action_noise_alpha=0.3, seed=seed)
    env_r2 = DelayedStochasticMujocoEnv("Hopper-v4", d_max=10, action_noise_alpha=0.4, seed=seed)
    p0 = env_r0.reset(seed=seed)
    p1 = env_r1.reset(seed=seed)
    p2 = env_r2.reset(seed=seed)
    t0_leak_mujoco_check = tier1_harness.assert_zero_t0_leakage(
        {
            "undelayed_d0_a0": p0["delayed_obs"],
            "delayed_d8_a03": p1["delayed_obs"],
            "delayed_d10_a04": p2["delayed_obs"],
        },
        atol=1e-6,
        window_name="Hopper_v4_t0",
    )
    env_r0.close()
    env_r1.close()
    env_r2.close()

    # Unit Test 2: Monotonic Arrival-Age Markov Chain (10,000 trajs x H=64, D_max=8)
    d_max_ut = 8
    ages_ut = sample_monotonic_arrival_ages(10000, 64, d_max_ut, np.random.default_rng(seed + 22), init_ages=None)
    diffs = ages_ut[:, 1:] - ages_ut[:, :-1]
    monotonic_violations = int(np.sum(diffs > 1))
    bounds_violations = int(np.sum((ages_ut < 0) | (ages_ut > d_max_ut)))
    stationary_mean_d_eff = float(np.mean(ages_ut[:, 16:]))
    iid_mean_d = float(d_max_ut / 2.0)

    # Unit Test 3: Independent RNG Streams xi^{(m,k)} perp xi^{(0)} (both FP64 & real RSSM)
    r_p_m1 = float(np.corrcoef(w_plant_opt[:, :, 0].ravel(), w_reg_opt[:, :, 0, 0, 0].ravel())[0, 1])
    rssm_rng_corr = 0.0
    rssm_m1_div_norm = 0.0
    if r2_mods is not None:
        torch.manual_seed(seed)
        cfg_ut = ShiftRegDreamerAgent(
            mode="ShiftReg_WM_K2", obs_dim=11, act_dim=3, r2_mods=r2_mods, d_max=8, device=device, seed=seed
        )
        with torch.no_grad():
            n_ut = 512
            s0, d0_r = cfg_ut.rssm.initial(n_ut)
            # Randomize initial state so prior has non-trivial entropy
            a0 = torch.randn(n_ut, 3, dtype=torch.float32, device=device)
            s0, d0_r = cfg_ut.rssm.img_step(s0, d0_r, a0)
            # Step 3 streams (Track 1, lane m=1 k=0, lane m=1 k=1) in one batched img_step from IDENTICAL state
            s_in = s0.unsqueeze(1).expand(n_ut, 3, -1, -1).reshape(n_ut * 3, cfg_ut.rssm._stoch, cfg_ut.rssm._discrete)
            d_in = d0_r.unsqueeze(1).expand(n_ut, 3, -1).reshape(n_ut * 3, cfg_ut.rssm._deter)
            a_in = torch.zeros(n_ut * 3, 3, dtype=torch.float32, device=device)
            ns, nd = cfg_ut.rssm.img_step(s_in, d_in, a_in)
            ns = ns.reshape(n_ut, 3, -1)
            # Compare stochastic indices across streams 0 vs 1 and 1 vs 2
            x_s0 = ns[:, 0].cpu().numpy().ravel()
            x_s1 = ns[:, 1].cpu().numpy().ravel()
            x_s2 = ns[:, 2].cpu().numpy().ravel()
            # Subtract common mean per feature to test innovation correlation (zero self-coupling)
            mean_s = ns.mean(dim=1, keepdim=True)
            e0 = (ns[:, 0] - ns[:, 0].mean(dim=0)).cpu().numpy().ravel()
            e1 = (ns[:, 1] - ns[:, 1].mean(dim=0)).cpu().numpy().ravel()
            e2 = (ns[:, 2] - ns[:, 2].mean(dim=0)).cpu().numpy().ravel()
            rssm_rng_corr = float(max(abs(np.corrcoef(e0, e1)[0, 1]), abs(np.corrcoef(e1, e2)[0, 1])))
            rssm_m1_div_norm = float(torch.linalg.norm(ns[:, 0] - ns[:, 1], dim=-1).mean().item())
            del cfg_ut

    # Unit Test 4: K-Particle Moment-Pooling Permutation Invariance (FP64 < 1e-13, FP32 < 1e-6)
    perm_err_fp64 = {}
    perm_err_fp32 = {}
    for k_val in (2, 4):
        pts64 = torch.tensor(rng.normal(0.0, 1.0, size=(64, k_val, 1024)), dtype=torch.float64)
        d_vec64 = torch.tensor(rng.integers(0, 9, size=(64,)), dtype=torch.float64)
        ref64, _, _ = moment_pool_belief(pts64, d_vec64, d_max=8, eps=1e-6)
        max_e64 = 0.0
        for perm in itertools.permutations(range(k_val)):
            out64, _, _ = moment_pool_belief(pts64[:, list(perm), :], d_vec64, d_max=8, eps=1e-6)
            max_e64 = max(max_e64, float(torch.max(torch.abs(out64 - ref64)).item()))
        perm_err_fp64[f"K={k_val}"] = max_e64

        pts32 = pts64.to(torch.float32)
        d_vec32 = d_vec64.to(torch.float32)
        ref32, _, _ = moment_pool_belief(pts32, d_vec32, d_max=8, eps=1e-6)
        max_e32 = 0.0
        for perm in itertools.permutations(range(k_val)):
            out32, _, _ = moment_pool_belief(pts32[:, list(perm), :], d_vec32, d_max=8, eps=1e-6)
            max_e32 = max(max_e32, float(torch.max(torch.abs(out32 - ref32)).item()))
        perm_err_fp32[f"K={k_val}"] = max_e32

    # Gate 0.1 Pass Criterion
    sr_k16_subopt = lqg_results["ShiftReg_WM_K16"]["suboptimality_T50_pct"]
    sr_k2_ret = lqg_results["ShiftReg_WM_K2"]["true_deploy_return_T50"]
    sr_k16_ret = lqg_results["ShiftReg_WM_K16"]["true_deploy_return_T50"]
    st_ret = lqg_results["SingleTrack_DA_Dreamer"]["true_deploy_return_T50"]
    v1d_ret = lqg_results["Veto1d_TwoTrack_OpenLoop"]["true_deploy_return_T50"]
    st_crash = lqg_results["SingleTrack_DA_Dreamer"]["true_deploy_crash_rate_T50"]
    sr_k16_crash = lqg_results["ShiftReg_WM_K16"]["true_deploy_crash_rate_T50"]

    gate01_pass = bool(
        (sr_k16_ret > st_ret)
        and (sr_k16_ret > v1d_ret)
        and (sr_k2_ret > st_ret)
        and (sr_k2_ret > v1d_ret)
        and (sr_k16_crash < st_crash)
        and (abs(sr_k16_subopt) < 1.0)
        and (max_causal_leak_fp64 < 1e-13)
        and (post_arrival_diff_fp64 > 1e-3)
        and (monotonic_violations == 0)
        and (bounds_violations == 0)
        and (abs(r_p_m1) < 0.03)
        and (rssm_rng_corr < 0.05)
        and (rssm_m1_div_norm > 0.5)
        and (max(perm_err_fp64.values()) < 1e-13)
        and (max(perm_err_fp32.values()) < 1e-6)
    )

    return {
        "wall_clock_s": round(time.perf_counter() - t0, 3),
        "cliff_lqg_fp64": {
            "spectral_radius_A": rho_A,
            "delay_d": d_delay,
            "imag_horizon_H": H_imag,
            "eval_horizon_T": T_eval,
            "analytic_belief_var_trace": {
                "SingleTrack_DA_Dreamer": analytic_trace_single,
                "Veto1d_TwoTrack_OpenLoop": analytic_trace_veto1d,
                "ShiftReg_WM": analytic_trace_shiftreg,
                "TrueDeployment": analytic_trace_deploy,
                "Veto1d_hH_over_Pd_ratio": float(analytic_trace_veto1d[-1] / analytic_trace_deploy[-1]),
            },
            "policies": lqg_results,
        },
        "unit_tests": {
            "causal_future_leakage_fp64_max_abs_diff": max_causal_leak_fp64,
            "causal_post_arrival_signal_fp64": post_arrival_diff_fp64,
            "tier1_zero_t0_leakage_shiftreg_fp64": t0_leak_fp64_check,
            "tier1_zero_t0_leakage_mujoco_hopper": t0_leak_mujoco_check,
            "monotonic_arrival_age": {
                "trajectories": 10000,
                "horizon": 64,
                "d_max": d_max_ut,
                "monotonic_violations": monotonic_violations,
                "bounds_violations": bounds_violations,
                "stationary_mean_d_eff": stationary_mean_d_eff,
                "naive_iid_mean_d": iid_mean_d,
            },
            "rng_independence": {
                "fp64_track1_vs_m1_corr": r_p_m1,
                "rssm_max_cross_stream_corr": rssm_rng_corr,
                "rssm_m1_l2_divergence_norm": rssm_m1_div_norm,
            },
            "moment_pooling_permutation_invariance": {
                "fp64_max_abs_diff": perm_err_fp64,
                "fp32_max_abs_diff": perm_err_fp32,
            },
        },
        "gate01_passed": gate01_pass,
    }


# =============================================================================
# Gate 0.2: Single-GPU Strict FP32 Wall-Clock & Peak VRAM Calibration
# =============================================================================


def run_gate02_fp32_wallclock(
    r2_mods: dict[str, Any],
    device: str = "cuda:0",
    warmup_updates: int = 20,
    timed_updates: int = 200,
    batch_size: int = 16,
    seq_len: int = 64,
    k_starts: int = 16,
    d_max: int = 8,
    seed: int = 101,
) -> dict[str, Any]:
    """Benchmark strict-FP32 per-update wall-clock & peak VRAM on NM512/r2dreamer (deter=512)."""
    t_gate0 = time.perf_counter()
    obs_dim, act_dim = 11, 3
    dev = torch.device(device)

    # Synthetic fixed replay batch (identical shapes & dtypes across all world-model arms)
    torch.manual_seed(seed)
    syn_data = {
        "state": torch.randn(batch_size, seq_len, obs_dim, dtype=torch.float32, device=dev),
        "action": torch.clamp(torch.randn(batch_size, seq_len, act_dim, dtype=torch.float32, device=dev), -1.0, 1.0),
        "reward": torch.randn(batch_size, seq_len, 1, dtype=torch.float32, device=dev),
        "is_first": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
        "is_last": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
        "is_terminal": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
    }
    syn_data["is_first"][:, 0] = True

    arms_timing: dict[str, Any] = {}

    for arm in ("B0_DA_Dreamer_K1", "Veto1d_TwoTrack_OpenLoop", "ShiftReg_WM_K2"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        agent = ShiftRegDreamerAgent(
            mode=arm,
            obs_dim=obs_dim,
            act_dim=act_dim,
            r2_mods=r2_mods,
            d_max=d_max,
            k_starts=k_starts,
            k_particles=2 if arm != "B0_DA_Dreamer_K1" else 1,
            deter=512,
            hidden=256,
            units=256,
            stoch=32,
            discrete=16,
            imag_horizon=15,
            device=device,
            seed=seed,
        )
        for _ in range(warmup_updates):
            agent.update(syn_data)
        torch.cuda.synchronize(dev)

        step_times_ms = []
        for _ in range(timed_updates):
            t_s = time.perf_counter()
            agent.update(syn_data)
            torch.cuda.synchronize(dev)
            step_times_ms.append((time.perf_counter() - t_s) * 1000.0)

        peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        mean_ms = float(np.mean(step_times_ms))
        med_ms = float(np.median(step_times_ms))
        p95_ms = float(np.percentile(step_times_ms, 95))
        # At train_ratio=64, B*T=1024 => 1 update per 16 env steps => 250k env steps = 15,625 updates
        proj_250k_h = (15625.0 * mean_ms / 1000.0) / 3600.0
        n_params = int(sum(p.numel() for p in agent._named_params.values()))
        arms_timing[arm] = {
            "num_params": n_params,
            "mean_ms_per_update": round(mean_ms, 4),
            "median_ms_per_update": round(med_ms, 4),
            "p95_ms_per_update": round(p95_ms, 4),
            "peak_vram_mib": round(peak_vram_mib, 2),
            "projected_250k_train_hours": round(proj_250k_h, 4),
        }
        del agent
        torch.cuda.empty_cache()

    # Also benchmark Veto1c_DRT_Encoding (16 SAC updates = 16 env steps equivalent to 1 WM update at train_ratio=64)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    drt = DRTEncodingSACAgent(obs_dim=obs_dim, act_dim=act_dim, d_max=d_max, batch_size=256, device=device, seed=seed)
    drt_batch = (
        torch.randn(256, obs_dim, dtype=torch.float32, device=dev),
        torch.randn(256, d_max, act_dim, dtype=torch.float32, device=dev),
        torch.ones(256, d_max, dtype=torch.float32, device=dev),
        torch.randint(0, d_max + 1, (256,), dtype=torch.long, device=dev),
        torch.clamp(torch.randn(256, act_dim, dtype=torch.float32, device=dev), -1.0, 1.0),
        torch.randn(256, 1, dtype=torch.float32, device=dev),
        torch.zeros(256, 1, dtype=torch.float32, device=dev),
        torch.randn(256, obs_dim, dtype=torch.float32, device=dev),
        torch.randn(256, d_max, act_dim, dtype=torch.float32, device=dev),
        torch.ones(256, d_max, dtype=torch.float32, device=dev),
        torch.randint(0, d_max + 1, (256,), dtype=torch.long, device=dev),
    )
    for _ in range(warmup_updates):
        drt.update_from_batch(*drt_batch)
    torch.cuda.synchronize(dev)
    drt_times_ms = []
    for _ in range(timed_updates):
        t_s = time.perf_counter()
        drt.update_from_batch(*drt_batch)
        torch.cuda.synchronize(dev)
        drt_times_ms.append((time.perf_counter() - t_s) * 1000.0)
    drt_peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    drt_mean_ms = float(np.mean(drt_times_ms))
    arms_timing["Veto1c_DRT_Encoding"] = {
        "num_params": int(sum(p.numel() for p in drt.parameters() if p.requires_grad)),
        "mean_ms_per_update": round(drt_mean_ms, 4),
        "median_ms_per_update": round(float(np.median(drt_times_ms)), 4),
        "p95_ms_per_update": round(float(np.percentile(drt_times_ms, 95)), 4),
        "peak_vram_mib": round(drt_peak_vram, 2),
        "projected_250k_utd1_hours": round((250000.0 * drt_mean_ms / 1000.0) / 3600.0, 4),
    }
    del drt
    torch.cuda.empty_cache()

    b0_ms = arms_timing["B0_DA_Dreamer_K1"]["mean_ms_per_update"]
    for k_arm, info in arms_timing.items():
        info["ratio_vs_B0"] = round(info["mean_ms_per_update"] / b0_ms, 4)

    sr_ratio = arms_timing["ShiftReg_WM_K2"]["ratio_vs_B0"]
    sr_proj_h = arms_timing["ShiftReg_WM_K2"]["projected_250k_train_hours"]
    gate02_pass = bool((sr_ratio <= 1.35) and (sr_proj_h <= 1.20))

    return {
        "wall_clock_s": round(time.perf_counter() - t_gate0, 3),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "strict_fp32": {
            "default_dtype": str(torch.get_default_dtype()),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "protocol": {
            "deter": 512,
            "hidden": 256,
            "units": 256,
            "stoch": 32,
            "discrete": 16,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "k_starts": k_starts,
            "imag_horizon": 15,
            "d_max": d_max,
            "warmup_updates": warmup_updates,
            "timed_updates": timed_updates,
        },
        "arms": arms_timing,
        "shiftreg_ratio_vs_B0": sr_ratio,
        "shiftreg_projected_250k_hours": sr_proj_h,
        "gate02_passed": gate02_pass,
    }


# =============================================================================
# Gate 0.3: Real Stochastic Delayed MuJoCo Hopper-v4 Fast Crucible
# =============================================================================


@torch.no_grad()
def evaluate_delayed_agent(
    agent: ShiftRegDreamerAgent | DRTEncodingSACAgent,
    env_id: str,
    d_max: int,
    alpha: float,
    max_steps: int,
    eval_seeds: list[int],
    collect_wm_diag: bool = False,
) -> dict[str, Any]:
    """Evaluate an agent strictly causally on fixed-CRN delayed MuJoCo episodes."""
    returns = []
    lengths = []
    val_ests_all = []
    disc_mc_all = []
    deploy_belief_errs = []
    gamma = 1.0 - 1.0 / 333.0

    is_wm = isinstance(agent, ShiftRegDreamerAgent)
    eval_env = DelayedStochasticMujocoEnv(
        env_id=env_id, d_max=d_max, action_noise_alpha=alpha, max_steps=max_steps, seed=eval_seeds[0]
    )
    try:
        for es in eval_seeds:
            pkt = eval_env.reset(seed=es)
            if is_wm:
                agent.reset_deployment_state()
            ep_ret = 0.0
            ep_len = 0
            ep_rews = []
            ep_vals = []
            ep_obs_true = [pkt["replay_obs"].copy()]
            ep_prev_acts = [np.zeros((eval_env.act_dim,), dtype=np.float32)]
            ep_bel_mus = []
            ep_deffs = []

            done = False
            while not done:
                if is_wm:
                    act, diag = agent.act_delayed(pkt, eval_mode=True, return_diagnostics=collect_wm_diag)
                    if collect_wm_diag:
                        ep_vals.append(diag["value_est"])
                        ep_bel_mus.append(diag["belief_mu"])
                        ep_deffs.append(diag["d_eff"])
                else:
                    act = agent.act_delayed(pkt, eval_mode=True)
                pkt, r, term, trunc, _ = eval_env.step(act)
                ep_ret += r
                ep_len += 1
                ep_rews.append(r)
                done = term or trunc
                if not done and collect_wm_diag and is_wm:
                    ep_obs_true.append(pkt["replay_obs"].copy())
                    ep_prev_acts.append(act.copy())

            returns.append(ep_ret)
            lengths.append(ep_len)

            if collect_wm_diag and is_wm and len(ep_rews) > 0:
                # Compute true discounted MC return from each step
                G = 0.0
                mc_rets = [0.0] * len(ep_rews)
                for i in reversed(range(len(ep_rews))):
                    G = ep_rews[i] + gamma * G
                    mc_rets[i] = G
                val_ests_all.extend(ep_vals)
                disc_mc_all.extend(mc_rets)

                # Retroactively compute true filtered RSSM posterior z_t^{post} on this eval ep
                # purely for offline diagnostic measurement of real deployment belief error ||z_t - mu_t||
                T_ep = len(ep_obs_true)
                obs_t = torch.as_tensor(np.asarray(ep_obs_true), dtype=torch.float32, device=agent.device).unsqueeze(0)
                act_t = torch.as_tensor(np.asarray(ep_prev_acts), dtype=torch.float32, device=agent.device).unsqueeze(0)
                first_t = torch.zeros((1, T_ep), dtype=torch.bool, device=agent.device)
                first_t[0, 0] = True
                embed = agent.encoder({"state": obs_t})
                ps, pd, _ = agent.rssm.observe(embed, act_t, agent.rssm.initial(1), first_t)
                true_feats = agent.rssm.get_feat(ps, pd)[0].detach().cpu().numpy()  # (T_ep, F)
                bel_mus = np.asarray(ep_bel_mus[:T_ep], dtype=np.float32)
                for ti in range(T_ep):
                    if ep_deffs[ti] > 0:
                        deploy_belief_errs.append(float(np.linalg.norm(true_feats[ti] - bel_mus[ti])))
    finally:
        eval_env.close()

    res: dict[str, Any] = {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "median_return": float(np.median(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_length": float(np.mean(lengths)),
        "n_episodes": len(returns),
        "episode_returns": [round(float(x), 3) for x in returns],
    }
    if collect_wm_diag and is_wm and val_ests_all:
        mean_v = float(np.mean(val_ests_all))
        mean_mc = float(np.mean(disc_mc_all))
        res["mean_imagined_value_est"] = mean_v
        res["mean_true_discounted_return"] = mean_mc
        res["value_overestimation_pct"] = float(100.0 * (mean_v - mean_mc) / max(abs(mean_mc), 1e-6))
        res["mean_deploy_belief_err_l2"] = float(np.mean(deploy_belief_errs)) if deploy_belief_errs else 0.0
    return res


def train_wm_arm(
    arm_name: str,
    r2_mods: dict[str, Any],
    env_id: str,
    d_max: int,
    alpha: float,
    max_steps: int,
    env_steps: int,
    train_ratio: float,
    batch_size: int,
    seq_len: int,
    k_starts: int,
    eval_every: int,
    eval_seeds: list[int],
    equal_wall_target_s: float | None,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Train one delayed world-model arm under strict FP32 and evaluate equal-step + equal-wall."""
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")

    env = DelayedStochasticMujocoEnv(
        env_id=env_id, d_max=d_max, action_noise_alpha=alpha, max_steps=max_steps, seed=seed
    )
    arm_cfg = env.arm_config()
    agent = ShiftRegDreamerAgent(
        mode=arm_name,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        r2_mods=r2_mods,
        d_max=d_max,
        k_starts=k_starts,
        k_particles=2 if arm_name in ("Veto1d_TwoTrack_OpenLoop", "ShiftReg_WM_K2") else 1,
        deter=512,
        hidden=256,
        units=256,
        stoch=32,
        discrete=16,
        imag_horizon=15,
        lr=3e-4,
        warmup=50,
        use_fused_adam=True,
        device=device,
        seed=seed,
    )
    buf = EpisodeReplayBuffer(obs_dim=env.obs_dim, act_dim=env.act_dim, max_episodes=3000, seed=seed + 31)

    prefill_steps = 1000
    steps_per_update = float(batch_size * seq_len) / float(train_ratio)
    update_budget = 0.0
    total_updates = 0
    train_wall_s = 0.0  # pure training + env interaction wall clock (excluding offline eval)

    checkpoints: list[dict[str, Any]] = []
    equal_wall_eval: dict[str, Any] | None = None
    next_eval_step = eval_every

    pkt = env.reset(seed=seed)
    agent.reset_deployment_state()
    ep_obs = [pkt["replay_obs"].copy()]
    ep_prev_act = [np.zeros((env.act_dim,), dtype=np.float32)]
    ep_rew = [0.0]
    ep_first = [True]
    ep_last = [False]
    ep_term = [False]
    use_random_ep = True  # Prefill complete episodes with random actions so agent always starts episodes at t=0

    t_chunk = time.perf_counter()
    for step in range(1, env_steps + 1):
        if use_random_ep:
            act = env.rng.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
        else:
            act, _ = agent.act_delayed(pkt, eval_mode=False, return_diagnostics=False)

        next_pkt, rew, term, trunc, _ = env.step(act)
        done = term or trunc

        ep_obs.append(next_pkt["replay_obs"].copy())
        ep_prev_act.append(act.copy())
        ep_rew.append(float(rew))
        ep_first.append(False)
        ep_last.append(bool(done))
        ep_term.append(bool(term))

        if done:
            buf.add_episode(ep_obs, ep_prev_act, ep_rew, ep_first, ep_last, ep_term)
            pkt = env.reset()
            agent.reset_deployment_state()
            ep_obs = [pkt["replay_obs"].copy()]
            ep_prev_act = [np.zeros((env.act_dim,), dtype=np.float32)]
            ep_rew = [0.0]
            ep_first = [True]
            ep_last = [False]
            ep_term = [False]
            if step >= prefill_steps:
                use_random_ep = False
        else:
            pkt = next_pkt

        if step > prefill_steps and len(buf.episodes) >= 4 and buf.total_steps >= seq_len * 2:
            update_budget += 1.0
            while update_budget >= steps_per_update:
                batch = buf.sample_sequences(batch_size, seq_len, agent.device)
                agent.update(batch, collect_diagnostics=False)
                update_budget -= steps_per_update
                total_updates += 1

        # Exact equal-wall-clock evaluation trigger (no interpolation!)
        if equal_wall_target_s is not None and equal_wall_eval is None:
            cur_wall = train_wall_s + (time.perf_counter() - t_chunk)
            if cur_wall >= equal_wall_target_s:
                train_wall_s = cur_wall
                ev = evaluate_delayed_agent(
                    agent, env_id, d_max, alpha, max_steps, eval_seeds, collect_wm_diag=False
                )
                equal_wall_eval = {
                    "env_step": step,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "mean_return": ev["mean_return"],
                    "std_return": ev["std_return"],
                    "median_return": ev["median_return"],
                }
                t_chunk = time.perf_counter()

        if step >= next_eval_step and step < env_steps:
            train_wall_s += time.perf_counter() - t_chunk
            ev = evaluate_delayed_agent(
                agent, env_id, d_max, alpha, max_steps, eval_seeds, collect_wm_diag=False
            )
            checkpoints.append(
                {
                    "env_step": step,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "mean_return": round(ev["mean_return"], 3),
                    "std_return": round(ev["std_return"], 3),
                }
            )
            print(
                f"  [{arm_name}] step={step}/{env_steps} upd={total_updates} "
                f"wall={train_wall_s:.1f}s eval_ret={ev['mean_return']:.1f} +- {ev['std_return']:.1f}",
                flush=True,
            )
            next_eval_step += eval_every
            t_chunk = time.perf_counter()

    # Final flush of training wall clock
    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    # Final comprehensive evaluation with diagnostics (value overestimation + deployment belief error)
    final_eval = evaluate_delayed_agent(
        agent, env_id, d_max, alpha, max_steps, eval_seeds, collect_wm_diag=True
    )
    checkpoints.append(
        {
            "env_step": env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "mean_return": round(final_eval["mean_return"], 3),
            "std_return": round(final_eval["std_return"], 3),
        }
    )

    # If this arm finished faster than equal_wall_target_s, its final eval IS its equal-wall eval
    if equal_wall_eval is None:
        equal_wall_eval = {
            "env_step": env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "mean_return": final_eval["mean_return"],
            "std_return": final_eval["std_return"],
            "median_return": final_eval["median_return"],
        }

    # Collect 8-batch imagination belief-divergence diagnostics on trained model (no optimizer update needed)
    diag_curves = []
    diag_lt_d = []
    diag_ge_d = []
    diag_latent_stds = []
    for _ in range(8):
        batch = buf.sample_sequences(batch_size, seq_len, agent.device)
        m_diag = agent.update(batch, collect_diagnostics=True)
        if "diag_div_h_curve" in m_diag:
            diag_curves.append(m_diag["diag_div_h_curve"])
        if "diag_div_h_lt_d_mean" in m_diag:
            diag_lt_d.append(m_diag["diag_div_h_lt_d_mean"])
        if "diag_div_h_ge_d_mean" in m_diag:
            diag_ge_d.append(m_diag["diag_div_h_ge_d_mean"])
        if "diag_latent_feat_std" in m_diag:
            diag_latent_stds.append(m_diag["diag_latent_feat_std"])

    mean_div_curve = np.mean(np.asarray(diag_curves, dtype=np.float64), axis=0).tolist() if diag_curves else []
    imag_diag: dict[str, Any] = {
        "mean_plant_belief_div_h_curve": [round(float(x), 4) for x in mean_div_curve],
        "div_at_h0": round(float(mean_div_curve[0]), 4) if mean_div_curve else 0.0,
        "div_at_hH": round(float(mean_div_curve[-1]), 4) if mean_div_curve else 0.0,
    }
    if diag_latent_stds:
        lstd = float(np.mean(diag_latent_stds))
        d_lt = float(np.mean(diag_lt_d)) if diag_lt_d else 0.0
        d_ge = float(np.mean(diag_ge_d)) if diag_ge_d else 0.0
        imag_diag["latent_feat_std"] = round(lstd, 4)
        imag_diag["div_h_lt_d_mean"] = round(d_lt, 4)
        imag_diag["div_h_ge_d_mean"] = round(d_ge, 4)
        imag_diag["div_h_lt_d_over_std"] = round(d_lt / max(lstd, 1e-6), 4)
        imag_diag["div_h_ge_d_over_std"] = round(d_ge / max(lstd, 1e-6), 4)

    dep_err = float(final_eval.get("mean_deploy_belief_err_l2", 0.0))
    if dep_err > 1e-6 and mean_div_curve:
        imag_diag["hH_drift_over_deploy_err_ratio"] = round(float(mean_div_curve[-1] / dep_err), 4)

    print(
        f"  [{arm_name} DONE] step={env_steps} upd={total_updates} wall={train_wall_s:.1f}s "
        f"eq_step_ret={final_eval['mean_return']:.1f} eq_wall_ret={equal_wall_eval['mean_return']:.1f} "
        f"deploy_err={dep_err:.2f} div_hH={imag_diag['div_at_hH']:.2f}",
        flush=True,
    )

    del agent
    torch.cuda.empty_cache()

    return {
        "arm_config": arm_cfg,
        "env_steps": env_steps,
        "total_updates": total_updates,
        "train_wall_s": round(train_wall_s, 3),
        "equal_step_eval": final_eval,
        "equal_wall_eval": equal_wall_eval,
        "imagination_diagnostics": imag_diag,
        "checkpoints": checkpoints,
    }


def train_drt_arm(
    env_id: str,
    d_max: int,
    alpha: float,
    max_steps: int,
    env_steps: int,
    utd_ratio: float,
    eval_every: int,
    eval_seeds: list[int],
    equal_wall_target_s: float | None,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Train Veto1c_DRT_Encoding (model-free Transformer-SAC) under strict FP32."""
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")

    env = DelayedStochasticMujocoEnv(
        env_id=env_id, d_max=d_max, action_noise_alpha=alpha, max_steps=max_steps, seed=seed
    )
    arm_cfg = env.arm_config()
    agent = DRTEncodingSACAgent(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        d_max=d_max,
        batch_size=256,
        buffer_capacity=max(env_steps + 5000, 100000),
        lr=3e-4,
        device=device,
        seed=seed,
    )

    prefill_steps = 1000
    train_wall_s = 0.0
    total_updates = 0
    upd_accum = 0.0
    checkpoints: list[dict[str, Any]] = []
    equal_wall_eval: dict[str, Any] | None = None
    next_eval_step = eval_every

    pkt = env.reset(seed=seed)
    t_chunk = time.perf_counter()

    for step in range(1, env_steps + 1):
        if step <= prefill_steps:
            act = env.rng.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
        else:
            act = agent.act_delayed(pkt, eval_mode=False)

        next_pkt, rew, term, trunc, _ = env.step(act)
        agent.add_transition(pkt, act, rew, next_pkt, term)
        done = term or trunc
        pkt = env.reset() if done else next_pkt

        if step > prefill_steps:
            upd_accum += utd_ratio
            while upd_accum >= 1.0:
                agent.update()
                upd_accum -= 1.0
                total_updates += 1

        if equal_wall_target_s is not None and equal_wall_eval is None:
            cur_wall = train_wall_s + (time.perf_counter() - t_chunk)
            if cur_wall >= equal_wall_target_s:
                train_wall_s = cur_wall
                ev = evaluate_delayed_agent(
                    agent, env_id, d_max, alpha, max_steps, eval_seeds, collect_wm_diag=False
                )
                equal_wall_eval = {
                    "env_step": step,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "mean_return": ev["mean_return"],
                    "std_return": ev["std_return"],
                    "median_return": ev["median_return"],
                }
                t_chunk = time.perf_counter()

        if step >= next_eval_step and step < env_steps:
            train_wall_s += time.perf_counter() - t_chunk
            ev = evaluate_delayed_agent(
                agent, env_id, d_max, alpha, max_steps, eval_seeds, collect_wm_diag=False
            )
            checkpoints.append(
                {
                    "env_step": step,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "mean_return": round(ev["mean_return"], 3),
                    "std_return": round(ev["std_return"], 3),
                }
            )
            print(
                f"  [Veto1c_DRT_Encoding] step={step}/{env_steps} upd={total_updates} "
                f"wall={train_wall_s:.1f}s eval_ret={ev['mean_return']:.1f} +- {ev['std_return']:.1f}",
                flush=True,
            )
            next_eval_step += eval_every
            t_chunk = time.perf_counter()

    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    final_eval = evaluate_delayed_agent(
        agent, env_id, d_max, alpha, max_steps, eval_seeds, collect_wm_diag=False
    )
    checkpoints.append(
        {
            "env_step": env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "mean_return": round(final_eval["mean_return"], 3),
            "std_return": round(final_eval["std_return"], 3),
        }
    )
    if equal_wall_eval is None:
        equal_wall_eval = {
            "env_step": env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "mean_return": final_eval["mean_return"],
            "std_return": final_eval["std_return"],
            "median_return": final_eval["median_return"],
        }

    print(
        f"  [Veto1c_DRT_Encoding DONE] step={env_steps} upd={total_updates} wall={train_wall_s:.1f}s "
        f"eq_step_ret={final_eval['mean_return']:.1f} eq_wall_ret={equal_wall_eval['mean_return']:.1f}",
        flush=True,
    )
    del agent
    torch.cuda.empty_cache()

    return {
        "arm_config": arm_cfg,
        "env_steps": env_steps,
        "total_updates": total_updates,
        "utd_ratio": utd_ratio,
        "train_wall_s": round(train_wall_s, 3),
        "equal_step_eval": final_eval,
        "equal_wall_eval": equal_wall_eval,
        "checkpoints": checkpoints,
    }


def run_gate03_hopper_crucible(
    r2_mods: dict[str, Any],
    device: str = "cuda:0",
    env_steps: int = 32000,
    train_ratio: float = 64.0,
    drt_utd: float = 0.5,
    eval_every: int = 8000,
    n_eval_episodes: int = 20,
    d_max: int = 8,
    alpha: float = 0.3,
    seed: int = 101,
) -> dict[str, Any]:
    """Run Gate 0.3: 5-arm fast crucible on stochastic delayed Hopper-v4 (seed=101)."""
    t_gate0 = time.perf_counter()
    env_id = "Hopper-v4"
    max_steps = 1000
    eval_seeds = [seed * 100 + i for i in range(n_eval_episodes)]

    # Run B0_DA_Dreamer_K1 FIRST to establish exact equal-wall-clock target T_wall_B0
    arms_out: dict[str, Any] = {}
    print(f"[Gate 0.3] Running B0_DA_Dreamer_K1 (env_steps={env_steps}, alpha={alpha}, d_max={d_max})...", flush=True)
    arms_out["B0_DA_Dreamer_K1"] = train_wm_arm(
        arm_name="B0_DA_Dreamer_K1",
        r2_mods=r2_mods,
        env_id=env_id,
        d_max=d_max,
        alpha=alpha,
        max_steps=max_steps,
        env_steps=env_steps,
        train_ratio=train_ratio,
        batch_size=32,
        seq_len=16,
        k_starts=4,
        eval_every=eval_every,
        eval_seeds=eval_seeds,
        equal_wall_target_s=None,
        device=device,
        seed=seed,
    )
    t_wall_b0 = float(arms_out["B0_DA_Dreamer_K1"]["train_wall_s"])

    for arm_name in ("B0_DA_Dreamer_K1_repval_restored", "Veto1d_TwoTrack_OpenLoop", "ShiftReg_WM_K2"):
        print(f"[Gate 0.3] Running {arm_name} (equal_wall_target={t_wall_b0:.1f}s)...", flush=True)
        arms_out[arm_name] = train_wm_arm(
            arm_name=arm_name,
            r2_mods=r2_mods,
            env_id=env_id,
            d_max=d_max,
            alpha=alpha,
            max_steps=max_steps,
            env_steps=env_steps,
            train_ratio=train_ratio,
            batch_size=32,
            seq_len=16,
            k_starts=4,
            eval_every=eval_every,
            eval_seeds=eval_seeds,
            equal_wall_target_s=t_wall_b0,
            device=device,
            seed=seed,
        )

    print(f"[Gate 0.3] Running Veto1c_DRT_Encoding (utd={drt_utd}, equal_wall_target={t_wall_b0:.1f}s)...", flush=True)
    arms_out["Veto1c_DRT_Encoding"] = train_drt_arm(
        env_id=env_id,
        d_max=d_max,
        alpha=alpha,
        max_steps=max_steps,
        env_steps=env_steps,
        utd_ratio=drt_utd,
        eval_every=eval_every,
        eval_seeds=eval_seeds,
        equal_wall_target_s=t_wall_b0,
        device=device,
        seed=seed,
    )

    # Mandatory 5-key arm parity assertion (tier1_harness)
    arm_cfgs = {k: v["arm_config"] for k, v in arms_out.items()}
    parity_receipt = tier1_harness.assert_arm_parity(arm_cfgs)

    # Compute relative gains of ShiftReg_WM_K2 vs every baseline (equal-step & equal-wall)
    sr_eq_step = float(arms_out["ShiftReg_WM_K2"]["equal_step_eval"]["mean_return"])
    sr_eq_wall = float(arms_out["ShiftReg_WM_K2"]["equal_wall_eval"]["mean_return"])

    gains_vs_baselines: dict[str, Any] = {}
    baselines = ("B0_DA_Dreamer_K1", "B0_DA_Dreamer_K1_repval_restored", "Veto1d_TwoTrack_OpenLoop", "Veto1c_DRT_Encoding")
    min_eq_step_gain_pct = float("inf")
    min_eq_wall_gain_pct = float("inf")
    for bname in baselines:
        b_step = float(arms_out[bname]["equal_step_eval"]["mean_return"])
        b_wall = float(arms_out[bname]["equal_wall_eval"]["mean_return"])
        g_step = 100.0 * (sr_eq_step - b_step) / max(abs(b_step), 1e-6)
        g_wall = 100.0 * (sr_eq_wall - b_wall) / max(abs(b_wall), 1e-6)
        gains_vs_baselines[bname] = {
            "baseline_eq_step_return": round(b_step, 3),
            "shiftreg_eq_step_return": round(sr_eq_step, 3),
            "eq_step_gain_pct": round(g_step, 2),
            "baseline_eq_wall_return": round(b_wall, 3),
            "shiftreg_eq_wall_return": round(sr_eq_wall, 3),
            "eq_wall_gain_pct": round(g_wall, 2),
        }
        min_eq_step_gain_pct = min(min_eq_step_gain_pct, g_step)
        min_eq_wall_gain_pct = min(min_eq_wall_gain_pct, g_wall)

    # Evaluate Gate 0.3 binary criteria
    sr_diag = arms_out["ShiftReg_WM_K2"]["imagination_diagnostics"]
    v1d_diag = arms_out["Veto1d_TwoTrack_OpenLoop"]["imagination_diagnostics"]
    b0_overest = float(arms_out["B0_DA_Dreamer_K1"]["equal_step_eval"].get("value_overestimation_pct", 0.0))

    div_ge_ratio = float(sr_diag.get("div_h_ge_d_over_std", 0.0))
    v1d_drift_ratio = float(v1d_diag.get("hH_drift_over_deploy_err_ratio", 0.0))
    sr_drift_ratio = float(sr_diag.get("hH_drift_over_deploy_err_ratio", 0.0))

    gate03_subchecks = {
        "shiftreg_div_h_ge_d_ge_0_15_std": bool(div_ge_ratio >= 0.15),
        "b0_overestimation_ge_20pct": bool(b0_overest >= 20.0),
        "veto1d_hH_drift_ge_2x_deploy_or_gt_shiftreg": bool(v1d_drift_ratio >= 2.0),
        "shiftreg_hH_drift_within_25pct_deploy": bool(0.75 <= sr_drift_ratio <= 1.25),
        "shiftreg_beats_all_baselines_eq_step_ge_15pct": bool(min_eq_step_gain_pct >= 15.0),
        "shiftreg_beats_all_baselines_eq_wall_ge_15pct": bool(min_eq_wall_gain_pct >= 15.0),
    }
    gate03_pass = bool(
        gate03_subchecks["shiftreg_div_h_ge_d_ge_0_15_std"]
        and gate03_subchecks["shiftreg_beats_all_baselines_eq_step_ge_15pct"]
        and gate03_subchecks["shiftreg_beats_all_baselines_eq_wall_ge_15pct"]
    )

    return {
        "wall_clock_s": round(time.perf_counter() - t_gate0, 3),
        "env_id": env_id,
        "seed": seed,
        "d_max": d_max,
        "action_noise_alpha": alpha,
        "env_steps": env_steps,
        "train_ratio": train_ratio,
        "equal_wall_target_s": round(t_wall_b0, 3),
        "eval_seeds": eval_seeds,
        "arm_parity_receipt": parity_receipt,
        "arms": arms_out,
        "shiftreg_gains_vs_baselines": gains_vs_baselines,
        "diagnostics_summary": {
            "shiftreg_div_h_lt_d_over_std": sr_diag.get("div_h_lt_d_over_std", 0.0),
            "shiftreg_div_h_ge_d_over_std": div_ge_ratio,
            "b0_value_overestimation_pct": round(b0_overest, 2),
            "veto1d_hH_drift_over_deploy_ratio": v1d_drift_ratio,
            "shiftreg_hH_drift_over_deploy_ratio": sr_drift_ratio,
            "min_eq_step_gain_pct": round(min_eq_step_gain_pct, 2),
            "min_eq_wall_gain_pct": round(min_eq_wall_gain_pct, 2),
        },
        "gate03_subchecks": gate03_subchecks,
        "gate03_passed": gate03_pass,
    }


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-08 ShiftReg-WM Phase-0.0 3-Gate Binary Hard-Kill Probe")
    parser.add_argument("--stage", choices=("all", "gate01", "gate02", "gate03", "gate01_02"), default="all")
    parser.add_argument("--r2dreamer-dir", type=str, default="/root/qll/ar-exp/AR109-08/r2dreamer")
    parser.add_argument("--out-json", type=str, default=str(THIS_DIR / "results" / "phase00_shiftreg_probe.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--warmup-updates", type=int, default=20)
    parser.add_argument("--timed-updates", type=int, default=200)
    parser.add_argument("--env-steps", type=int, default=16000)
    parser.add_argument("--train-ratio", type=float, default=20.0)
    parser.add_argument("--drt-utd", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=8000)
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--d-max", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.3)
    args = parser.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")

    r2_mods = load_r2dreamer_modules(args.r2dreamer_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing JSON if running staged incrementally
    if out_path.exists() and args.stage != "all":
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment_id": "AR109-08",
            "method": "ShiftReg-WM",
            "stage": "phase00_3gate_binary_probe",
            "r2dreamer_dir": str(args.r2dreamer_dir),
            "r2dreamer_git_sha": _git_sha(Path(args.r2dreamer_dir)),
            "fp32_hardware_receipt": fp32_info,
            "gpu_wall_clock_s_total": 0.0,
            "gpu_hours_total": 0.0,
        }

    if args.stage in ("all", "gate01", "gate01_02"):
        print("=== Running Gate 0.1 (FP64 Cliff-LQG + Causal Unit Tests) ===", flush=True)
        g1 = run_gate01_lqg_and_unit_tests(r2_mods=r2_mods, seed=args.seed, device=args.device)
        payload["gate01_lqg_and_unit_tests"] = g1
        print(f"Gate 0.1 PASSED={g1['gate01_passed']} ({g1['wall_clock_s']}s)", flush=True)

    if args.stage in ("all", "gate02", "gate01_02"):
        print("=== Running Gate 0.2 (Strict FP32 Single-GPU Wall-Clock Calibration) ===", flush=True)
        g2 = run_gate02_fp32_wallclock(
            r2_mods=r2_mods,
            device=args.device,
            warmup_updates=args.warmup_updates,
            timed_updates=args.timed_updates,
            d_max=args.d_max,
            seed=args.seed,
        )
        payload["gate02_fp32_wallclock"] = g2
        print(
            f"Gate 0.2 PASSED={g2['gate02_passed']} ratio_vs_B0={g2['shiftreg_ratio_vs_B0']}x "
            f"proj_250k={g2['shiftreg_projected_250k_hours']}h ({g2['wall_clock_s']}s)",
            flush=True,
        )

    if args.stage in ("all", "gate03"):
        print("=== Running Gate 0.3 (Real Stochastic Delayed Hopper-v4 Fast Crucible) ===", flush=True)
        g3 = run_gate03_hopper_crucible(
            r2_mods=r2_mods,
            device=args.device,
            env_steps=args.env_steps,
            train_ratio=args.train_ratio,
            drt_utd=args.drt_utd,
            eval_every=args.eval_every,
            n_eval_episodes=args.eval_episodes,
            d_max=args.d_max,
            alpha=args.alpha,
            seed=args.seed,
        )
        payload["gate03_hopper_crucible"] = g3
        print(f"Gate 0.3 PASSED={g3['gate03_passed']} ({g3['wall_clock_s']}s)", flush=True)

    # Update cumulative GPU wall-clock & final verdict
    gpu_s = 0.0
    if "gate02_fp32_wallclock" in payload:
        gpu_s += float(payload["gate02_fp32_wallclock"]["wall_clock_s"])
    if "gate03_hopper_crucible" in payload:
        gpu_s += float(payload["gate03_hopper_crucible"]["wall_clock_s"])
    payload["gpu_wall_clock_s_total"] = round(gpu_s, 3)
    payload["gpu_hours_total"] = round(gpu_s / 3600.0, 5)

    g1_ok = payload.get("gate01_lqg_and_unit_tests", {}).get("gate01_passed")
    g2_ok = payload.get("gate02_fp32_wallclock", {}).get("gate02_passed")
    g3_ok = payload.get("gate03_hopper_crucible", {}).get("gate03_passed")
    if g1_ok is not None and g2_ok is not None and g3_ok is not None:
        payload["phase00_overall_verdict"] = "PASS_ALL_3_GATES" if (g1_ok and g2_ok and g3_ok) else "STOP_FALSIFIED"

    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"Saved results to {out_path} (GPUh={payload['gpu_hours_total']:.5f})", flush=True)


if __name__ == "__main__":
    main()
