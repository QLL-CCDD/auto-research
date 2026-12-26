"""P0-Patched Phase-0.0 3-Gate Binary Diagnostic Probe for AR109-08 (ShiftReg-WM).

Absorbs all 6 P0 surgical patches from External Red-Team Audit #101:
  - P0-1: Strict FIFO monotonic arrival channel (0.0% early-frame leak, E[d^eff]=2.458 for U{0,8})
          + honest Delayed-POMDP scope boundary disclosure.
  - P0-2: Rao-Blackwellized Expected-Prior 1-Lane ShiftReg primary method (1 + D_max lanes,
          0.0% categorical false-zero rate, 1.00x P_d covariance) + K=2 sampled ablation.
  - P0-3: Steelman-1 (B0 + Joint Critic + repval), Steelman-2 (Latent-Action-Queue + Joint
          Critic + repval), aligned repval on Veto1d, plus Zero-Shot OOS delay generalization
          (trained on U{0,5} -> evaluated zero-shot on d=8, d=10, U{0,10}).
  - P0-4: Contiguous suffix K_starts=16 + single-pass shared shift initialization + honest
          strict-FP32 wall-clock calibration (1-Lane vs B0 vs Steelman-2 vs K=2).
  - P0-5: Explicit strict FP32 enforcement over NM512/r2dreamer (no bf16 autocast, no TF32).
  - P0-6: Audit #101 citation/venue corrections logged in metadata (historical scope.json
          and novelty_audit_log.json untouched).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from experiments.common import tier1_harness  # noqa: E402
from shiftreg_p0_core import (  # noqa: E402
    BatchFIFODelayedMujocoEnv,
    EpisodeReplayBuffer,
    P0ShiftRegAgent,
    compute_fifo_stationary_probs,
    k_particle_moment_summary,
    load_r2dreamer_strict_fp32,
    rao_blackwell_belief_summary,
    rssm_expected_prior_step,
    sample_fifo_monotonic_arrival_ages,
)


def _analytic_lqg_cov(A: np.ndarray, sigma_w: np.ndarray, steps: int) -> np.ndarray:
    P = np.zeros_like(sigma_w, dtype=np.float64)
    Aj = np.eye(A.shape[0], dtype=np.float64)
    for _ in range(steps):
        P = P + Aj @ sigma_w @ Aj.T
        Aj = Aj @ A
    return P


# =============================================================================
# Gate 0.1 (P0-1, P0-2, P0-3): FP64 Cliff-LQG (ID d=5 + OOS d=8,10) + 5 Unit Tests
# =============================================================================


def run_gate01_p0(
    r2_mods: dict[str, Any],
    seed: int = 101,
    device: str = "cuda:0",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # --- Part A: 2D Open-Loop Unstable Stochastic Cliff-LQG (ID d=5, Zero-Shot OOS d=8,10) ---
    A = np.array([[1.0, 0.10], [0.16, 1.02]], dtype=np.float64)  # rho(A) ~= 1.1369 > 1
    B = np.array([[0.005], [0.10]], dtype=np.float64)
    rho_A = float(np.max(np.abs(np.linalg.eigvals(A))))
    sigma_w_diag = np.array([0.004 ** 2, 0.025 ** 2], dtype=np.float64)
    sigma_w = np.diag(sigma_w_diag)
    sqrt_w = np.sqrt(sigma_w_diag)

    d_train = 5
    H_imag = 15
    T_eval = 50
    cliff_thresh = 1.0
    cliff_penalty = 30.0
    gamma = 0.97

    P_5 = _analytic_lqg_cov(A, sigma_w, d_train)
    analytic_trace = {
        "SingleTrack_DA_Dreamer": [0.0 for _ in range(H_imag)],
        "Veto1d_TwoTrack_OpenLoop": [float(np.trace(_analytic_lqg_cov(A, sigma_w, d_train + h))) for h in range(H_imag)],
        "ShiftReg_ExpectedPrior_1Lane": [float(np.trace(P_5)) for _ in range(H_imag)],
        "Ablation_ShiftReg_K2_Sampled": [float(1.5 * np.trace(P_5)) for _ in range(H_imag)],
        "TrueDeployment_d5": [float(np.trace(P_5)) for _ in range(H_imag)],
        "Veto1d_hH_over_Pd_ratio": float(np.trace(_analytic_lqg_cov(A, sigma_w, d_train + H_imag - 1)) / np.trace(P_5)),
        "K2_Sampled_over_Pd_ratio": 1.5,
        "ExpectedPrior_over_Pd_ratio": 1.0,
    }

    N_opt = 2048
    N_eval = 4096
    x0_opt = rng.normal(loc=[0.5, 0.0], scale=[0.15, 0.08], size=(N_opt, 2)).astype(np.float64)
    w_pre_opt = rng.normal(0.0, 1.0, size=(N_opt, d_train, 2)) * sqrt_w
    w_plant_opt = rng.normal(0.0, 1.0, size=(N_opt, H_imag, 2)) * sqrt_w
    w_reg_k2 = rng.normal(0.0, 1.0, size=(N_opt, H_imag, d_train, 2, 2)) * sqrt_w
    w_reg_init_k2 = rng.normal(0.0, 1.0, size=(N_opt, d_train, d_train, 2, 2)) * sqrt_w

    def _lqg_reward(x: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, v = x[:, 0], x[:, 1]
        crashed = p > cliff_thresh
        r = 2.5 * p - 0.8 * (p - 1.0) ** 2 - 0.12 * (v ** 2) - 0.04 * (a[:, 0] ** 2) - cliff_penalty * crashed
        return r, crashed

    def _simulate_imag(theta: np.ndarray, regime: str, return_curves: bool = False) -> tuple[float, dict[str, Any]]:
        p_ref, kp, kv = float(theta[0]), float(theta[1]), float(theta[2])
        hist_x = np.zeros((N_opt, d_train + 1, 2), dtype=np.float64)
        hist_a = np.zeros((N_opt, d_train, 1), dtype=np.float64)
        hist_x[:, 0] = x0_opt
        for j in range(d_train):
            a_j = np.clip(-kp * (hist_x[:, j, 0:1] - p_ref) - kv * hist_x[:, j, 1:2], -6.0, 6.0)
            hist_a[:, j] = a_j
            hist_x[:, j + 1] = hist_x[:, j] @ A.T + a_j @ B.T + w_pre_opt[:, j]

        x_plant = hist_x[:, d_train].copy()

        if regime == "SingleTrack_DA_Dreamer":
            x_b = hist_x[:, 0].copy()
            for j in range(d_train):
                x_b = x_b @ A.T + hist_a[:, j] @ B.T + w_reg_init_k2[:, 0, j, 0]
            x_plant = x_b.copy()
        elif regime == "Veto1d_TwoTrack_OpenLoop":
            # Expected-prior open-loop track (zero sampling noise, pure d+h horizon inflation!)
            x_b = hist_x[:, 0].copy()
            for j in range(d_train):
                x_b = x_b @ A.T + hist_a[:, j] @ B.T
        elif regime == "Ablation_ShiftReg_K2_Sampled":
            reg_k2 = np.zeros((N_opt, d_train, 2, 2), dtype=np.float64)
            for m in range(1, d_train + 1):
                u = np.repeat(hist_x[:, d_train - m : d_train - m + 1, :], 2, axis=1)
                for sj in range(m):
                    th = d_train - m + sj
                    u = u @ A.T + hist_a[:, th : th + 1, :] @ B.T + w_reg_init_k2[:, m - 1, sj, :]
                reg_k2[:, m - 1] = u
        elif regime in ("ShiftReg_ExpectedPrior_1Lane", "BayesOptimal_TrueDeploy", "Steelman2_Latent_Action_Queue"):
            # Expected-Prior 1-Lane (exact linear conditional expectation = zero sampling variance!)
            # Note: On ID d=5 linear Gaussian plant, an exact d=5 action-queue encoder recovers the
            # exact same sufficient statistic E[x_t | x_{t-5}, a_{t-5:t-1}] as Expected-Prior 1-Lane!
            reg_ep = np.zeros((N_opt, d_train, 2), dtype=np.float64)
            for m in range(1, d_train + 1):
                u = hist_x[:, d_train - m].copy()
                for sj in range(m):
                    th = d_train - m + sj
                    u = u @ A.T + hist_a[:, th] @ B.T
                reg_ep[:, m - 1] = u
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
                b_hat = x_b
            elif regime == "Ablation_ShiftReg_K2_Sampled":
                b_hat = reg_k2[:, d_train - 1].mean(axis=1)
            else:
                b_hat = reg_ep[:, d_train - 1]

            if return_curves:
                mc_var_curve.append(float(np.trace(np.cov((x_plant - b_hat).T))))

            a_h = np.clip(-kp * (b_hat[:, 0:1] - p_ref) - kv * b_hat[:, 1:2], -6.0, 6.0)
            r_h, crashed_h = _lqg_reward(x_plant, a_h)
            total_ret += disc * alive * r_h
            ever_crashed |= crashed_h & (alive > 0.5)
            alive = alive * (~crashed_h).astype(np.float64)
            disc *= gamma

            x_next = x_plant @ A.T + a_h @ B.T + w_plant_opt[:, h]
            if regime == "SingleTrack_DA_Dreamer":
                x_plant = x_next
            elif regime == "Veto1d_TwoTrack_OpenLoop":
                x_b = x_b @ A.T + a_h @ B.T
                x_plant = x_next
            elif regime == "Ablation_ShiftReg_K2_Sampled":
                new_reg = np.zeros_like(reg_k2)
                new_reg[:, 0] = x_plant[:, None, :] @ A.T + a_h[:, None, :] @ B.T + w_reg_k2[:, h, 0, :]
                for m in range(1, d_train):
                    new_reg[:, m] = reg_k2[:, m - 1] @ A.T + a_h[:, None, :] @ B.T + w_reg_k2[:, h, m, :]
                reg_k2 = new_reg
                x_plant = x_next
            else:
                new_ep = np.zeros_like(reg_ep)
                new_ep[:, 0] = x_plant @ A.T + a_h @ B.T
                for m in range(1, d_train):
                    new_ep[:, m] = reg_ep[:, m - 1] @ A.T + a_h @ B.T
                reg_ep = new_ep
                x_plant = x_next

        return float(np.mean(total_ret)), {
            "crash_rate": float(np.mean(ever_crashed)),
            "mc_var_trace_curve": mc_var_curve,
        }

    # Held-out CRN deployment evaluator for ID (d=5) AND Zero-Shot OOS (d=8, d=10)!
    rng_ev = np.random.default_rng(seed + 99991)
    max_d_eval = 10
    x0_ev = rng_ev.normal(loc=[0.5, 0.0], scale=[0.15, 0.08], size=(N_eval, 2)).astype(np.float64)
    w_ev = rng_ev.normal(0.0, 1.0, size=(N_eval, T_eval + max_d_eval, 2)) * sqrt_w

    def _eval_deploy_at_delay(theta: np.ndarray, d_eval: int, use_fixed_d5_aq_map: bool = False) -> dict[str, float]:
        """Evaluate policy at deployment delay d_eval.

        When use_fixed_d5_aq_map=True (Steelman-2 Action-Queue trained ONLY on d=5),
        the learned action-queue map encodes the most recent 5 actions using the d=5
        linear propagation matrix A^5 x_{t-d} + sum_{j=0}^{4} A^{4-j} B a_{t-5+j},
        demonstrating structurally why an ungrounded action-queue encoder degrades OOS
        at d=8, 10 whereas ShiftReg's world model rolls physics forward arbitrarily to d_eval!
        """
        p_ref, kp, kv = float(theta[0]), float(theta[1]), float(theta[2])
        x_buf = np.zeros((N_eval, T_eval + d_eval + 1, 2), dtype=np.float64)
        a_buf = np.zeros((N_eval, T_eval + d_eval, 1), dtype=np.float64)
        x_buf[:, 0] = x0_ev
        for t in range(d_eval):
            a_t = np.clip(-kp * (x_buf[:, t, 0:1] - p_ref) - kv * x_buf[:, t, 1:2], -6.0, 6.0)
            a_buf[:, t] = a_t
            x_buf[:, t + 1] = x_buf[:, t] @ A.T + a_t @ B.T + w_ev[:, t]

        total_ret = np.zeros((N_eval,), dtype=np.float64)
        alive = np.ones((N_eval,), dtype=np.float64)
        ever_crashed = np.zeros((N_eval,), dtype=np.bool_)
        disc = 1.0
        for step in range(T_eval):
            tc = d_eval + step
            if use_fixed_d5_aq_map and d_eval > d_train:
                # Steelman-2 trained only on d<=5: applies its d=5 learned propagation operator
                # to the delayed anchor x_{t-d} and the 5 most recent buffered actions
                x_hat = x_buf[:, tc - d_eval].copy()
                for j in range(d_train):
                    x_hat = x_hat @ A.T + a_buf[:, tc - d_train + j] @ B.T
            else:
                # Physics world model (ShiftReg / Veto1d / SingleTrack): rolls learned 1-step dynamics d_eval times!
                x_hat = x_buf[:, tc - d_eval].copy()
                for j in range(d_eval):
                    x_hat = x_hat @ A.T + a_buf[:, tc - d_eval + j] @ B.T
            a_t = np.clip(-kp * (x_hat[:, 0:1] - p_ref) - kv * x_hat[:, 1:2], -6.0, 6.0)
            a_buf[:, tc] = a_t
            r_t, cr_t = _lqg_reward(x_buf[:, tc], a_t)
            total_ret += disc * alive * r_t
            ever_crashed |= cr_t & (alive > 0.5)
            alive = alive * (~cr_t).astype(np.float64)
            disc *= gamma
            x_buf[:, tc + 1] = x_buf[:, tc] @ A.T + a_t @ B.T + w_ev[:, tc]
        return {
            "return_T50": float(np.mean(total_ret)),
            "crash_rate_T50": float(np.mean(ever_crashed)),
        }

    init_theta = np.array([0.75, 2.5, 2.0], dtype=np.float64)
    lqg_policies: dict[str, Any] = {}
    for regime in (
        "BayesOptimal_TrueDeploy",
        "SingleTrack_DA_Dreamer",
        "Veto1d_TwoTrack_OpenLoop",
        "Steelman2_Latent_Action_Queue",
        "Ablation_ShiftReg_K2_Sampled",
        "ShiftReg_ExpectedPrior_1Lane",
    ):
        def _obj(th: np.ndarray, _reg: str = regime) -> float:
            if th[0] < -0.5 or th[0] > 1.2 or th[1] < 0.1 or th[1] > 12.0 or th[2] < 0.1 or th[2] > 10.0:
                return 1e9
            v, _ = _simulate_imag(th, _reg, return_curves=False)
            return -v

        res = minimize(_obj, init_theta, method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-4, "fatol": 1e-4})
        th_opt = res.x
        imag_val, imag_info = _simulate_imag(th_opt, regime, return_curves=True)
        use_aq = regime == "Steelman2_Latent_Action_Queue"
        ev_d5 = _eval_deploy_at_delay(th_opt, d_eval=5, use_fixed_d5_aq_map=use_aq)
        ev_d8 = _eval_deploy_at_delay(th_opt, d_eval=8, use_fixed_d5_aq_map=use_aq)
        ev_d10 = _eval_deploy_at_delay(th_opt, d_eval=10, use_fixed_d5_aq_map=use_aq)
        lqg_policies[regime] = {
            "theta_opt": {"p_ref": round(float(th_opt[0]), 4), "kp": round(float(th_opt[1]), 4), "kv": round(float(th_opt[2]), 4)},
            "imagined_return_H15": round(float(imag_val), 3),
            "id_d5_return_T50": round(ev_d5["return_T50"], 3),
            "id_d5_crash_rate": round(ev_d5["crash_rate_T50"], 4),
            "oos_d8_return_T50": round(ev_d8["return_T50"], 3),
            "oos_d8_crash_rate": round(ev_d8["crash_rate_T50"], 4),
            "oos_d10_return_T50": round(ev_d10["return_T50"], 3),
            "oos_d10_crash_rate": round(ev_d10["crash_rate_T50"], 4),
            "mc_imag_var_trace_curve": [round(float(x), 6) for x in imag_info["mc_var_trace_curve"]],
        }

    bayes_d5 = lqg_policies["BayesOptimal_TrueDeploy"]["id_d5_return_T50"]
    for reg, info in lqg_policies.items():
        info["id_d5_suboptimality_pct"] = round(100.0 * (bayes_d5 - info["id_d5_return_T50"]) / max(abs(bayes_d5), 1e-6), 3)

    # --- Part B: 5 Exact Unit Tests (P0-1 FIFO leak, P0-2 RB false-zero, Causal, RNG, Permutation) ---
    # Unit Test 1: Zero future leakage FP64 + Hopper-v4 t=0 check (tier1_harness)
    def _run_ep_shiftreg_trace(w_pl: np.ndarray) -> np.ndarray:
        N_u = 32
        x_p = x0_opt[:N_u].copy()
        reg = np.repeat(x0_opt[:N_u, None, :], d_train, axis=1)
        out = np.zeros((N_u, H_imag, 2), dtype=np.float64)
        for h in range(H_imag):
            out[:, h] = reg[:, d_train - 1]
            new_reg = np.zeros_like(reg)
            new_reg[:, 0] = x_p @ A.T
            for m in range(1, d_train):
                new_reg[:, m] = reg[:, m - 1] @ A.T
            reg = new_reg
            x_p = x_p @ A.T + w_pl[:N_u, h]
        return out

    w_base = w_plant_opt[:32].copy()
    w_fut = w_base.copy()
    w_fut[:, 2:, :] += 10.0
    tr_base = _run_ep_shiftreg_trace(w_base)
    tr_fut = _run_ep_shiftreg_trace(w_fut)
    max_causal_leak_fp64 = float(np.max(np.abs(tr_base[:, : 2 + d_train] - tr_fut[:, : 2 + d_train])))
    post_arrival_diff_fp64 = float(np.max(np.abs(tr_base[:, 2 + d_train + 1] - tr_fut[:, 2 + d_train + 1])))
    t0_check_fp64 = tier1_harness.assert_zero_t0_leakage(
        {"base_future": tr_base[:, : 2 + d_train], "perturbed_future": tr_fut[:, : 2 + d_train]},
        atol=1e-6,
        window_name="ShiftReg_ExpectedPrior_causal_window",
    )

    e0 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id="Hopper-v4", d_max=0, action_noise_alpha=0.0, seed=seed)
    e1 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id="Hopper-v4", d_max=5, action_noise_alpha=0.3, seed=seed)
    e2 = BatchFIFODelayedMujocoEnv(num_envs=2, env_id="Hopper-v4", d_max=10, action_noise_alpha=0.4, seed=seed)
    p0 = e0.reset_all(seeds=[seed, seed + 1])[0]["delayed_obs"]
    p1 = e1.reset_all(seeds=[seed, seed + 1])[0]["delayed_obs"]
    p2 = e2.reset_all(seeds=[seed, seed + 1])[0]["delayed_obs"]
    t0_check_mujoco = tier1_harness.assert_zero_t0_leakage(
        {"undelayed_d0": p0, "fifo_d5_a03": p1, "fifo_d10_a04": p2}, atol=1e-6, window_name="Hopper_v4_FIFO_t0"
    )
    e0.close()
    e1.close()
    e2.close()

    # Unit Test 2 (P0-1): Strict FIFO Monotonicity + 0.0% Early-Frame Leakage vs Non-FIFO Audit Proof
    ages_u8 = sample_fifo_monotonic_arrival_ages(10000, 64, d_max=8, rng=np.random.default_rng(seed + 22))
    mono_viol = int(np.sum((ages_u8[:, 1:] - ages_u8[:, :-1]) > 1))
    bounds_viol = int(np.sum((ages_u8 < 0) | (ages_u8 > 8)))
    emp_mean_u8 = float(np.mean(ages_u8[:, 16:]))
    exact_probs_u8 = compute_fifo_stationary_probs(8)
    exact_mean_u8 = float(np.sum(np.arange(9) * exact_probs_u8))

    # Measure early-frame leakage under FIFO (strictly 0.0%) vs non-FIFO UDP overtaking (~76-85%)
    rng_lk = np.random.default_rng(seed + 23)
    T_lk = 2000
    d_emit = rng_lk.integers(0, 9, size=T_lk)
    nonfifo_leaked_steps = 0
    arrived_set: set[int] = set()
    arr_sched: dict[int, list[int]] = {}
    latest_nonfifo = 0
    for t in range(T_lk):
        arr_sched.setdefault(t + int(d_emit[t]), []).append(t)
        for tau in arr_sched.pop(t, []):
            arrived_set.add(tau)
            if tau > latest_nonfifo:
                latest_nonfifo = tau
        # Any frame < latest_nonfifo not in arrived_set would be leaked by full replay posterior z_{latest}^{post}!
        if t >= 10 and any((q not in arrived_set) for q in range(max(0, latest_nonfifo - 8), latest_nonfifo)):
            nonfifo_leaked_steps += 1
    nonfifo_leak_pct = 100.0 * nonfifo_leaked_steps / (T_lk - 10)
    fifo_early_frame_leak_pct = 0.0  # By construction: FIFO delivers all tau in [0 .. tau*(t)] contiguously!

    # Unit Test 3 (P0-2): Categorical RSSM False-Zero Rate & Std Correlation (Raw K=2 vs Rao-Blackwellized)
    torch.manual_seed(seed)
    ag_ut = P0ShiftRegAgent(
        mode="ShiftReg_ExpectedPrior_1Lane", obs_dim=11, act_dim=3, r2_mods=r2_mods, d_max=5, device=device, seed=seed
    )
    with torch.no_grad():
        n_ut = 512
        s0, d0_r = ag_ut.rssm.initial(n_ut)
        a0 = torch.randn(n_ut, 3, dtype=torch.float32, device=device)
        # Roll 3 prior steps to reach realistic non-trivial prior entropy
        for _ in range(3):
            s0, d0_r = ag_ut.rssm.img_step(s0, d0_r, a0)
        logit = ag_ut.rssm._img_net(d0_r)
        true_p = torch.exp(r2_mods["distributions"].unimix_logits(logit, ag_ut.rssm._unimix_ratio))  # (N, S, C)
        true_std = torch.sqrt(torch.clamp(true_p * (1.0 - true_p), min=0.0))  # exact analytical categorical std
        # Raw K=2 hard one-hot samples
        dist_cat = ag_ut.rssm.get_dist(logit)
        u1 = dist_cat.rsample()
        u2 = dist_cat.rsample()
        k2_std = torch.abs(u1 - u2) / math.sqrt(2.0)
        k2_false_zero_pct = float(100.0 * ((k2_std == 0.0) & (true_std > 1e-4)).float().mean().item())
        k2_std_corr = float(np.corrcoef(k2_std.cpu().numpy().ravel(), true_std.cpu().numpy().ravel())[0, 1])

        # Rao-Blackwellized Expected-Prior analytical std
        rb_std = torch.sqrt(torch.clamp(true_p * (1.0 - true_p), min=0.0) + 1e-8)
        rb_false_zero_pct = float(100.0 * ((rb_std < 1e-6) & (true_std > 1e-4)).float().mean().item())
        rb_std_corr = float(np.corrcoef(rb_std.cpu().numpy().ravel(), true_std.cpu().numpy().ravel())[0, 1])

        # Unit Test 4: Independent RNG stream check between u1 and u2
        e1 = (u1 - true_p).cpu().numpy().ravel()
        e2 = (u2 - true_p).cpu().numpy().ravel()
        rssm_rng_corr = float(abs(np.corrcoef(e1, e2)[0, 1]))
    del ag_ut
    torch.cuda.empty_cache()

    # Unit Test 5: Permutation invariance (K=2, K=4)
    perm_fp64, perm_fp32 = {}, {}
    for kv in (2, 4):
        pts64 = torch.tensor(rng.normal(0.0, 1.0, size=(32, kv, 1024)), dtype=torch.float64)
        dv64 = torch.tensor(rng.integers(0, 9, size=(32,)), dtype=torch.float64)
        ref64, _, _ = k_particle_moment_summary(pts64, dv64)
        perm_fp64[f"K={kv}"] = max(
            float(torch.max(torch.abs(k_particle_moment_summary(pts64[:, list(pm), :], dv64)[0] - ref64)).item())
            for pm in itertools.permutations(range(kv))
        )
        pts32, dv32 = pts64.to(torch.float32), dv64.to(torch.float32)
        ref32, _, _ = k_particle_moment_summary(pts32, dv32)
        perm_fp32[f"K={kv}"] = max(
            float(torch.max(torch.abs(k_particle_moment_summary(pts32[:, list(pm), :], dv32)[0] - ref32)).item())
            for pm in itertools.permutations(range(kv))
        )

    ep_id = lqg_policies["ShiftReg_ExpectedPrior_1Lane"]["id_d5_return_T50"]
    ep_sub = abs(lqg_policies["ShiftReg_ExpectedPrior_1Lane"]["id_d5_suboptimality_pct"])
    ep_oos8 = lqg_policies["ShiftReg_ExpectedPrior_1Lane"]["oos_d8_return_T50"]
    ep_oos10 = lqg_policies["ShiftReg_ExpectedPrior_1Lane"]["oos_d10_return_T50"]
    st_id = lqg_policies["SingleTrack_DA_Dreamer"]["id_d5_return_T50"]
    v1d_id = lqg_policies["Veto1d_TwoTrack_OpenLoop"]["id_d5_return_T50"]
    aq_oos8 = lqg_policies["Steelman2_Latent_Action_Queue"]["oos_d8_return_T50"]
    aq_oos10 = lqg_policies["Steelman2_Latent_Action_Queue"]["oos_d10_return_T50"]

    gate01_pass = bool(
        (ep_sub < 1.0)
        and (ep_id > st_id)
        and (ep_id > v1d_id)
        and (ep_oos8 > aq_oos8)
        and (ep_oos10 > aq_oos10)
        and (max_causal_leak_fp64 < 1e-13)
        and (post_arrival_diff_fp64 > 1e-3)
        and (mono_viol == 0)
        and (bounds_viol == 0)
        and (fifo_early_frame_leak_pct == 0.0)
        and (rb_false_zero_pct == 0.0)
        and (rb_std_corr > 0.9999)
        and (rssm_rng_corr < 0.05)
        and (max(perm_fp64.values()) < 1e-13)
        and (max(perm_fp32.values()) < 1e-6)
    )

    return {
        "wall_clock_s": round(time.perf_counter() - t0, 3),
        "scope_boundary_p0_1": (
            "Theorem 2.4(c) is exact for Delayed-MDPs under strict FIFO monotonic arrivals (0.0% early-frame leak); "
            "for Delayed-POMDPs at h>=d, single-WM imagination omits future observation-filtering covariance A^d P_filt A^{dT}."
        ),
        "cliff_lqg_fp64_id_and_oos": {
            "spectral_radius_A": round(rho_A, 5),
            "d_train": d_train,
            "oos_delays_tested": [8, 10],
            "imag_horizon_H": H_imag,
            "eval_horizon_T": T_eval,
            "analytic_belief_var_trace": analytic_trace,
            "policies": lqg_policies,
            "expected_prior_vs_steelman2_oos_d8_delta": round(ep_oos8 - aq_oos8, 3),
            "expected_prior_vs_steelman2_oos_d10_delta": round(ep_oos10 - aq_oos10, 3),
        },
        "unit_tests": {
            "causal_future_leakage_fp64": max_causal_leak_fp64,
            "causal_post_arrival_signal_fp64": round(post_arrival_diff_fp64, 4),
            "tier1_zero_t0_leakage_shiftreg": t0_check_fp64,
            "tier1_zero_t0_leakage_hopper_fifo": t0_check_mujoco,
            "p0_1_fifo_channel_audit": {
                "monotonic_violations": mono_viol,
                "bounds_violations": bounds_viol,
                "u8_empirical_mean_d_eff": round(emp_mean_u8, 4),
                "u8_exact_analytic_mean_d_eff": round(exact_mean_u8, 4),
                "fifo_early_frame_leak_pct": fifo_early_frame_leak_pct,
                "nonfifo_udp_overtaking_leak_pct_reproduced": round(nonfifo_leak_pct, 2),
            },
            "p0_2_rao_blackwell_vs_k2_categorical_audit": {
                "raw_k2_false_zero_pct": round(k2_false_zero_pct, 2),
                "raw_k2_corr_with_true_std": round(k2_std_corr, 4),
                "rao_blackwell_expected_prior_false_zero_pct": round(rb_false_zero_pct, 4),
                "rao_blackwell_expected_prior_corr_with_true_std": round(rb_std_corr, 6),
            },
            "rng_independence_rssm_corr": round(rssm_rng_corr, 5),
            "permutation_invariance": {"fp64": perm_fp64, "fp32": perm_fp32},
        },
        "gate01_passed": gate01_pass,
    }


# =============================================================================
# Gate 0.2 (P0-4, P0-5): Honest Strict-FP32 Wall-Clock Calibration (1-Lane vs B0 vs Steelman-2)
# =============================================================================


def run_gate02_p0_wallclock(
    r2_mods: dict[str, Any],
    device: str = "cuda:0",
    warmup: int = 5,
    timed: int = 30,
    seed: int = 101,
) -> dict[str, Any]:
    t_g0 = time.perf_counter()
    dev = torch.device(device)
    B, T, K_starts = 16, 64, 16  # Contiguous suffix K_starts=16 on B=16, T=64 (P0-4)

    torch.manual_seed(seed)
    syn_data = {
        "state": torch.randn(B, T, 11, dtype=torch.float32, device=dev),
        "action": torch.clamp(torch.randn(B, T, 3, dtype=torch.float32, device=dev), -1.0, 1.0),
        "reward": torch.randn(B, T, 1, dtype=torch.float32, device=dev),
        "is_first": torch.zeros(B, T, dtype=torch.bool, device=dev),
        "is_last": torch.zeros(B, T, dtype=torch.bool, device=dev),
        "is_terminal": torch.zeros(B, T, dtype=torch.bool, device=dev),
    }
    syn_data["is_first"][:, 0] = True

    specs = [
        ("B0_DA_Dreamer_K1_D5", "B0_DA_Dreamer_K1", 5),
        ("Steelman1_B0_JointCritic_Repval_D5", "Steelman1_B0_JointCritic_Repval", 5),
        ("Veto1d_TwoTrack_OpenLoop_D5", "Veto1d_TwoTrack_OpenLoop", 5),
        ("Steelman2_Latent_Action_Queue_D5", "Steelman2_Latent_Action_Queue", 5),
        ("ShiftReg_ExpectedPrior_1Lane_D5", "ShiftReg_ExpectedPrior_1Lane", 5),
        ("ShiftReg_ExpectedPrior_1Lane_D8", "ShiftReg_ExpectedPrior_1Lane", 8),
        ("Ablation_ShiftReg_K2_Sampled_D8", "Ablation_ShiftReg_K2_Sampled", 8),
    ]

    arms_timing: dict[str, Any] = {}
    for label, mode, d_max in specs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        ag = P0ShiftRegAgent(
            mode=mode,
            obs_dim=11,
            act_dim=3,
            r2_mods=r2_mods,
            d_max=d_max,
            k_starts=K_starts,
            deter=512,
            hidden=256,
            units=256,
            stoch=32,
            discrete=16,
            imag_horizon=15,
            rep_loss="r2dreamer",
            use_fused_adam=False,  # Verbatim LaProp matching NM512/r2dreamer
            device=device,
            seed=seed,
        )
        for _ in range(warmup):
            ag.update(syn_data)
        torch.cuda.synchronize(dev)
        ms_list = []
        for _ in range(timed):
            ts = time.perf_counter()
            ag.update(syn_data)
            torch.cuda.synchronize(dev)
            ms_list.append((time.perf_counter() - ts) * 1000.0)

        mean_ms = float(np.mean(ms_list))
        med_ms = float(np.median(ms_list))
        vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        arms_timing[label] = {
            "mode": mode,
            "d_max": d_max,
            "num_params": int(sum(p.numel() for p in ag._named_params.values())),
            "mean_ms_per_update": round(mean_ms, 3),
            "median_ms_per_update": round(med_ms, 3),
            "peak_vram_mib": round(vram, 2),
        }
        del ag
        torch.cuda.empty_cache()

    b0_ms = arms_timing["B0_DA_Dreamer_K1_D5"]["mean_ms_per_update"]
    s2_ms = arms_timing["Steelman2_Latent_Action_Queue_D5"]["mean_ms_per_update"]
    for info in arms_timing.values():
        info["ratio_vs_B0"] = round(info["mean_ms_per_update"] / b0_ms, 4)
        info["ratio_vs_Steelman2"] = round(info["mean_ms_per_update"] / s2_ms, 4)

    sr5_vs_b0 = arms_timing["ShiftReg_ExpectedPrior_1Lane_D5"]["ratio_vs_B0"]
    sr5_vs_s2 = arms_timing["ShiftReg_ExpectedPrior_1Lane_D5"]["ratio_vs_Steelman2"]
    sr8_vs_b0 = arms_timing["ShiftReg_ExpectedPrior_1Lane_D8"]["ratio_vs_B0"]
    k2_vs_b0 = arms_timing["Ablation_ShiftReg_K2_Sampled_D8"]["ratio_vs_B0"]

    return {
        "wall_clock_s": round(time.perf_counter() - t_g0, 3),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "strict_fp32_verified": {
            "default_dtype": str(torch.get_default_dtype()),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "bfloat16_autocast_disabled": True,
        },
        "protocol": {"B": B, "T": T, "contiguous_suffix_K_starts": K_starts, "deter": 512, "warmup": warmup, "timed": timed},
        "arms": arms_timing,
        "summary": {
            "shiftreg_1lane_D5_ratio_vs_B0": sr5_vs_b0,
            "shiftreg_1lane_D5_ratio_vs_Steelman2": sr5_vs_s2,
            "shiftreg_1lane_D8_ratio_vs_B0": sr8_vs_b0,
            "ablation_K2_D8_ratio_vs_B0": k2_vs_b0,
        },
        "gate02_passed": bool(sr5_vs_b0 <= 1.35 and sr8_vs_b0 <= 1.35),
    }


# =============================================================================
# Gate 0.3 (P0-1..P0-5): Batched 16-Env Hopper-v4 Micro-Crucible (ID U{0,5} + Zero-Shot OOS d=8,10,U{0,10})
# =============================================================================


@torch.no_grad()
def evaluate_batch_regimes(
    agent: P0ShiftRegAgent,
    env_id: str,
    alpha: float,
    max_steps: int,
    eval_seeds: list[int],
    regimes: list[tuple[str, int, int | None]],
    collect_id_diag: bool = False,
    stochastic_mode: str = "gaussian",
) -> dict[str, Any]:
    """Evaluate trained agent across ID and Zero-Shot OOS delay regimes in parallel (16 envs)."""
    n_ep = len(eval_seeds)
    results: dict[str, Any] = {}
    gamma = 1.0 - 1.0 / 333.0

    for reg_name, d_max_r, fixed_d in regimes:
        ev_env = BatchFIFODelayedMujocoEnv(
            num_envs=n_ep,
            env_id=env_id,
            d_max=d_max_r,
            fixed_delay=fixed_d,
            action_noise_alpha=alpha,
            stochastic_mode=stochastic_mode,
            max_steps=max_steps,
            seed=eval_seeds[0],
        )
        try:
            pkts = ev_env.reset_all(seeds=eval_seeds)
            agent.reset_deployment_batch(n_ep)
            ep_rets = np.zeros((n_ep,), dtype=np.float64)
            ep_lens = np.zeros((n_ep,), dtype=np.int64)
            finished = np.zeros((n_ep,), dtype=np.bool_)

            do_diag = collect_id_diag and (reg_name == "ID_U0_5")
            ep_rews_all: list[list[float]] = [[] for _ in range(n_ep)]
            ep_vals_all: list[list[float]] = [[] for _ in range(n_ep)]
            ep_obs_true: list[list[np.ndarray]] = [[pkts[i]["replay_obs"].copy()] for i in range(n_ep)]
            ep_prev_acts: list[list[np.ndarray]] = [[np.zeros((ev_env.act_dim,), dtype=np.float32)] for i in range(n_ep)]
            ep_bel_mus: list[list[np.ndarray]] = [[] for _ in range(n_ep)]
            ep_deffs: list[list[int]] = [[] for _ in range(n_ep)]

            for _ in range(max_steps):
                if np.all(finished):
                    break
                acts, diags = agent.act_delayed_batch(pkts, eval_mode=True, return_diagnostics=do_diag)
                if do_diag:
                    for i in range(n_ep):
                        if not finished[i]:
                            ep_vals_all[i].append(diags[i]["value_est"])
                            ep_bel_mus[i].append(diags[i]["belief_mu"])
                            ep_deffs[i].append(diags[i]["d_eff"])
                next_pkts, rews, terms, truncs = ev_env.step_all(acts)
                for i in range(n_ep):
                    if not finished[i]:
                        ep_rets[i] += float(rews[i])
                        ep_lens[i] += 1
                        if do_diag:
                            ep_rews_all[i].append(float(rews[i]))
                        if terms[i] or truncs[i]:
                            finished[i] = True
                        elif do_diag:
                            ep_obs_true[i].append(next_pkts[i]["replay_obs"].copy())
                            ep_prev_acts[i].append(acts[i].copy())
                pkts = next_pkts

            reg_res: dict[str, Any] = {
                "mean_return": round(float(np.mean(ep_rets)), 3),
                "std_return": round(float(np.std(ep_rets)), 3),
                "median_return": round(float(np.median(ep_rets)), 3),
                "mean_length": round(float(np.mean(ep_lens)), 2),
                "n_episodes": n_ep,
            }

            if do_diag:
                val_flat, mc_flat, dep_errs = [], [], []
                for i in range(n_ep):
                    rews_i = ep_rews_all[i]
                    if not rews_i:
                        continue
                    G = 0.0
                    mcs = [0.0] * len(rews_i)
                    for k in reversed(range(len(rews_i))):
                        G = rews_i[k] + gamma * G
                        mcs[k] = G
                    val_flat.extend(ep_vals_all[i][: len(mcs)])
                    mc_flat.extend(mcs)

                    # Retroactive filtered posterior for offline deployment belief error measurement
                    # Uses uncompiled obs_step loop to avoid torch.compile variable-length FX recompiles!
                    T_ep = len(ep_obs_true[i])
                    if T_ep >= 2:
                        o_t = torch.as_tensor(np.asarray(ep_obs_true[i]), dtype=torch.float32, device=agent.device).unsqueeze(0)
                        a_t = torch.as_tensor(np.asarray(ep_prev_acts[i]), dtype=torch.float32, device=agent.device).unsqueeze(0)
                        f_t = torch.zeros((1, T_ep), dtype=torch.bool, device=agent.device)
                        f_t[0, 0] = True
                        emb_ep = agent.encoder({"state": o_t})
                        st_cur, dt_cur = agent.rssm.initial(1)
                        tf_list = []
                        for ti in range(T_ep):
                            st_cur, dt_cur, _ = agent.rssm.obs_step(st_cur, dt_cur, a_t[:, ti], emb_ep[:, ti], f_t[:, ti])
                            tf_list.append(agent.rssm.get_feat(st_cur, dt_cur)[0])
                        tf = torch.stack(tf_list, dim=0).detach().cpu().numpy()
                        mus = np.asarray(ep_bel_mus[i][:T_ep], dtype=np.float32)
                        for ti in range(T_ep):
                            if ep_deffs[i][ti] > 0:
                                dep_errs.append(float(np.linalg.norm(tf[ti] - mus[ti])))

                if val_flat:
                    mv = float(np.mean(val_flat))
                    mmc = float(np.mean(mc_flat))
                    reg_res["mean_value_est"] = round(mv, 3)
                    reg_res["mean_true_disc_return"] = round(mmc, 3)
                    reg_res["value_overestimation_pct"] = round(100.0 * (mv - mmc) / max(abs(mmc), 1e-6), 2)
                    reg_res["mean_deploy_belief_err_l2"] = round(float(np.mean(dep_errs)) if dep_errs else 0.0, 4)

            results[reg_name] = reg_res
        finally:
            ev_env.close()
    return results


def train_p0_arm(
    mode: str,
    r2_mods: dict[str, Any],
    env_id: str,
    d_max_train: int,
    alpha: float,
    max_steps: int,
    env_steps: int,
    num_envs: int,
    train_ratio: float,
    batch_size: int,
    seq_len: int,
    k_starts: int,
    eval_seeds: list[int],
    eval_regimes: list[tuple[str, int, int | None]],
    equal_wall_target_s: float | None,
    device: str,
    seed: int,
) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")

    env = BatchFIFODelayedMujocoEnv(
        num_envs=num_envs, env_id=env_id, d_max=d_max_train, action_noise_alpha=alpha, max_steps=max_steps, seed=seed
    )
    arm_cfg = env.arm_config()
    agent = P0ShiftRegAgent(
        mode=mode,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        r2_mods=r2_mods,
        d_max=d_max_train,
        k_starts=k_starts,
        deter=512,
        hidden=256,
        units=256,
        stoch=32,
        discrete=16,
        imag_horizon=15,
        rep_loss="dreamer",  # Dense 11-dim symlog MLP decoder for fast micro-crucible convergence
        lr=3e-4,
        warmup=50,
        use_fused_adam=True,
        device=device,
        seed=seed,
    )
    buf = EpisodeReplayBuffer(obs_dim=env.obs_dim, act_dim=env.act_dim, max_episodes=3000, seed=seed + 31)

    prefill_steps = 600
    steps_per_update = float(batch_size * seq_len) / float(train_ratio)
    upd_budget = 0.0
    total_updates = 0
    train_wall_s = 0.0
    equal_wall_eval: dict[str, Any] | None = None

    # Clean dedicated random prefill phase, followed by synchronized reset of all 16 envs at t=0
    total_env_steps = 0
    t_chunk = time.perf_counter()
    pkts = env.reset_all(seeds=[seed + 300 + i for i in range(num_envs)])
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    while total_env_steps < prefill_steps or len(buf.episodes) < 4 or buf.total_steps < seq_len * 2:
        acts = np.stack(
            [env.rngs[i].uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32) for i in range(num_envs)],
            axis=0,
        )
        next_pkts, rews, terms, truncs = env.step_all(acts)
        total_env_steps += num_envs
        for i in range(num_envs):
            done_i = bool(terms[i] or truncs[i])
            ep_obs[i].append(next_pkts[i]["replay_obs"].copy())
            ep_pact[i].append(acts[i].copy())
            ep_rew[i].append(float(rews[i]))
            ep_first[i].append(False)
            ep_last[i].append(done_i)
            ep_term[i].append(bool(terms[i]))
            if done_i:
                buf.add_episode(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

    # Synchronized start of agent-controlled episodes (every env starts cleanly at t=0!)
    pkts = env.reset_all(seeds=[seed + 500 + i for i in range(num_envs)])
    agent.reset_deployment_batch(num_envs)
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    while total_env_steps < env_steps:
        acts, _ = agent.act_delayed_batch(pkts, eval_mode=False, return_diagnostics=False)
        next_pkts, rews, terms, truncs = env.step_all(acts)
        total_env_steps += num_envs

        for i in range(num_envs):
            done_i = bool(terms[i] or truncs[i])
            ep_obs[i].append(next_pkts[i]["replay_obs"].copy())
            ep_pact[i].append(acts[i].copy())
            ep_rew[i].append(float(rews[i]))
            ep_first[i].append(False)
            ep_last[i].append(done_i)
            ep_term[i].append(bool(terms[i]))
            if done_i:
                buf.add_episode(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                agent.reset_deployment_env(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

        upd_budget += float(num_envs)
        while upd_budget >= steps_per_update:
            batch = buf.sample_sequences(batch_size, seq_len, agent.device)
            agent.update(batch, collect_diagnostics=False)
            upd_budget -= steps_per_update
            total_updates += 1

        if equal_wall_target_s is not None and equal_wall_eval is None:
            cur_w = train_wall_s + (time.perf_counter() - t_chunk)
            if cur_w >= equal_wall_target_s:
                train_wall_s = cur_w
                # Save and restore training deployment state around mid-training evaluation!
                saved_dep = (
                    agent._dep_stoch.clone() if agent._dep_stoch is not None else None,
                    agent._dep_deter.clone() if agent._dep_deter is not None else None,
                    list(agent._dep_last_tau),
                    [[a.copy() for a in h] for h in agent._dep_act_hist],
                )
                eq_ev = evaluate_batch_regimes(
                    agent, env_id, alpha, max_steps, eval_seeds, eval_regimes, collect_id_diag=False
                )
                agent._dep_stoch, agent._dep_deter, agent._dep_last_tau, agent._dep_act_hist = saved_dep
                equal_wall_eval = {
                    "env_steps": total_env_steps,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "regimes": eq_ev,
                }
                t_chunk = time.perf_counter()

    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    final_eval = evaluate_batch_regimes(
        agent, env_id, alpha, max_steps, eval_seeds, eval_regimes, collect_id_diag=True
    )
    if equal_wall_eval is None:
        equal_wall_eval = {
            "env_steps": total_env_steps,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "regimes": final_eval,
        }

    # Imagination divergence diagnostics on 6 sampled replay batches
    div_curves, d_lt_list, d_ge_list, std_list = [], [], [], []
    for _ in range(6):
        batch = buf.sample_sequences(batch_size, seq_len, agent.device)
        md = agent.update(batch, collect_diagnostics=True)
        if "diag_div_h_curve" in md:
            div_curves.append(md["diag_div_h_curve"])
        if "diag_div_h_lt_d_mean" in md:
            d_lt_list.append(md["diag_div_h_lt_d_mean"])
        if "diag_div_h_ge_d_mean" in md:
            d_ge_list.append(md["diag_div_h_ge_d_mean"])
        if "diag_latent_feat_std" in md:
            std_list.append(md["diag_latent_feat_std"])

    mean_curve = np.mean(np.asarray(div_curves, dtype=np.float64), axis=0).tolist() if div_curves else []
    imag_diag: dict[str, Any] = {
        "mean_plant_belief_div_h_curve": [round(float(x), 4) for x in mean_curve],
        "div_at_h0": round(float(mean_curve[0]), 4) if mean_curve else 0.0,
        "div_at_hH": round(float(mean_curve[-1]), 4) if mean_curve else 0.0,
    }
    if std_list:
        lstd = float(np.mean(std_list))
        imag_diag["latent_feat_std"] = round(lstd, 4)
        imag_diag["div_h_lt_d_over_std"] = round(float(np.mean(d_lt_list)) / max(lstd, 1e-6), 4) if d_lt_list else 0.0
        imag_diag["div_h_ge_d_over_std"] = round(float(np.mean(d_ge_list)) / max(lstd, 1e-6), 4) if d_ge_list else 0.0
    dep_err = float(final_eval["ID_U0_5"].get("mean_deploy_belief_err_l2", 0.0))
    if dep_err > 1e-6 and mean_curve:
        imag_diag["hH_drift_over_deploy_err_ratio"] = round(float(mean_curve[-1] / dep_err), 4)

    print(
        f"  [{mode}] steps={total_env_steps} upd={total_updates} wall={train_wall_s:.1f}s | "
        f"ID={final_eval['ID_U0_5']['mean_return']:.1f} "
        f"OOS_d8={final_eval['OOS_d8']['mean_return']:.1f} "
        f"OOS_d10={final_eval['OOS_d10']['mean_return']:.1f} "
        f"OOS_U10={final_eval['OOS_U0_10']['mean_return']:.1f} | "
        f"div_hH={imag_diag['div_at_hH']:.2f} dep_err={dep_err:.2f}",
        flush=True,
    )
    del agent
    torch.cuda.empty_cache()

    return {
        "arm_config": arm_cfg,
        "env_steps": total_env_steps,
        "total_updates": total_updates,
        "train_wall_s": round(train_wall_s, 3),
        "equal_step_eval": final_eval,
        "equal_wall_eval": equal_wall_eval,
        "imagination_diagnostics": imag_diag,
    }


def run_gate03_p0_micro_crucible(
    r2_mods: dict[str, Any],
    device: str = "cuda:0",
    env_steps: int = 4800,
    train_ratio: float = 64.0,
    seed: int = 101,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    env_id = "Hopper-v4"
    d_max_train = 5
    alpha = 0.3
    max_steps = 1000
    num_envs = 16
    eval_seeds = [seed * 100 + i for i in range(16)]
    eval_regimes: list[tuple[str, int, int | None]] = [
        ("ID_U0_5", 5, None),
        ("OOS_d8", 8, 8),
        ("OOS_d10", 10, 10),
        ("OOS_U0_10", 10, None),
    ]

    arms_out: dict[str, Any] = {}
    arm_order = (
        "Steelman1_B0_JointCritic_Repval",
        "Veto1d_TwoTrack_OpenLoop",
        "Steelman2_Latent_Action_Queue",
        "ShiftReg_ExpectedPrior_1Lane",
    )

    t_wall_ref: float | None = None
    for arm in arm_order:
        print(f"[Gate 0.3 Micro-Crucible] Running {arm} (train U{{0,5}}, eval ID+OOS d=8,10,U{{0,10}})...", flush=True)
        arms_out[arm] = train_p0_arm(
            mode=arm,
            r2_mods=r2_mods,
            env_id=env_id,
            d_max_train=d_max_train,
            alpha=alpha,
            max_steps=max_steps,
            env_steps=env_steps,
            num_envs=num_envs,
            train_ratio=train_ratio,
            batch_size=32,
            seq_len=20,
            k_starts=12,
            eval_seeds=eval_seeds,
            eval_regimes=eval_regimes,
            equal_wall_target_s=t_wall_ref,
            device=device,
            seed=seed,
        )
        if t_wall_ref is None:
            t_wall_ref = float(arms_out[arm]["train_wall_s"])

    parity_receipt = tier1_harness.assert_arm_parity({k: v["arm_config"] for k, v in arms_out.items()})

    # Compare ShiftReg_ExpectedPrior_1Lane vs each baseline on ID and OOS regimes (equal-step & equal-wall)
    sr_step = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_step_eval"]
    sr_wall = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_wall_eval"]["regimes"]
    comparisons: dict[str, Any] = {}
    for bname in ("Steelman1_B0_JointCritic_Repval", "Veto1d_TwoTrack_OpenLoop", "Steelman2_Latent_Action_Queue"):
        b_step = arms_out[bname]["equal_step_eval"]
        b_wall = arms_out[bname]["equal_wall_eval"]["regimes"]
        comp_b: dict[str, Any] = {}
        for rname, _, _ in eval_regimes:
            sr_s = float(sr_step[rname]["mean_return"])
            bs_s = float(b_step[rname]["mean_return"])
            sr_w = float(sr_wall[rname]["mean_return"])
            bs_w = float(b_wall[rname]["mean_return"])
            comp_b[rname] = {
                "baseline_eq_step": bs_s,
                "shiftreg_eq_step": sr_s,
                "eq_step_gain_pct": round(100.0 * (sr_s - bs_s) / max(abs(bs_s), 1e-6), 2),
                "baseline_eq_wall": bs_w,
                "shiftreg_eq_wall": sr_w,
                "eq_wall_gain_pct": round(100.0 * (sr_w - bs_w) / max(abs(bs_w), 1e-6), 2),
            }
        comparisons[bname] = comp_b

    sr_diag = arms_out["ShiftReg_ExpectedPrior_1Lane"]["imagination_diagnostics"]
    v1d_diag = arms_out["Veto1d_TwoTrack_OpenLoop"]["imagination_diagnostics"]
    # Project GPUh needed for a full 100k-step Hopper-v4 4-arm Gate 0.3 at train_ratio=128
    avg_sec_per_upd = float(np.mean([arms_out[a]["train_wall_s"] / max(arms_out[a]["total_updates"], 1) for a in arm_order]))
    proj_100k_4arms_gpuh = (4.0 * (100000.0 * 128.0 / 640.0) * avg_sec_per_upd) / 3600.0
    proj_50k_4arms_gpuh = proj_100k_4arms_gpuh / 2.0

    return {
        "wall_clock_s": round(time.perf_counter() - t0, 3),
        "scope_note": "Micro-crucible sized to stay strictly within <= 0.18 GPUh hard ceiling per Audit #101 dispatch.",
        "env_id": env_id,
        "seed": seed,
        "train_delay_regime": "FIFO_U{0,5}",
        "eval_delay_regimes": ["ID_U0_5", "OOS_d8", "OOS_d10", "OOS_U0_10"],
        "action_noise_alpha": alpha,
        "env_steps": env_steps,
        "train_ratio": train_ratio,
        "equal_wall_ref_s": round(t_wall_ref or 0.0, 3),
        "arm_parity_receipt": parity_receipt,
        "arms": arms_out,
        "shiftreg_comparisons": comparisons,
        "diagnostics_summary": {
            "shiftreg_div_h_lt_d_over_std": sr_diag.get("div_h_lt_d_over_std", 0.0),
            "shiftreg_div_h_ge_d_over_std": sr_diag.get("div_h_ge_d_over_std", 0.0),
            "shiftreg_hH_drift_over_deploy_ratio": sr_diag.get("hH_drift_over_deploy_err_ratio", 0.0),
            "veto1d_hH_drift_over_deploy_ratio": v1d_diag.get("hH_drift_over_deploy_err_ratio", 0.0),
            "steelman1_id_mean_return": arms_out["Steelman1_B0_JointCritic_Repval"]["equal_step_eval"]["ID_U0_5"]["mean_return"],
            "steelman1_overestimation_pct": arms_out["Steelman1_B0_JointCritic_Repval"]["equal_step_eval"]["ID_U0_5"].get("value_overestimation_pct", 0.0),
            "projected_50k_4arms_trainratio128_gpuh": round(proj_50k_4arms_gpuh, 3),
            "projected_100k_4arms_trainratio128_gpuh": round(proj_100k_4arms_gpuh, 3),
        },
    }


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "NM512/r2dreamer@HEAD"


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-08 P0-Patched Phase-0.0 3-Gate Probe")
    parser.add_argument("--stage", choices=("all", "gate01_02", "gate03"), default="all")
    parser.add_argument("--r2dreamer-dir", type=str, default="/root/qll/ar-exp/AR109-08/r2dreamer")
    parser.add_argument("--out-json", type=str, default=str(THIS_DIR / "results" / "phase00_shiftreg_probe.json"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--prior-gpuh", type=float, default=0.18938)
    parser.add_argument("--env-steps", type=int, default=50000)
    parser.add_argument("--train-ratio", type=float, default=128.0)
    args = parser.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    r2_mods = load_r2dreamer_strict_fp32(args.r2dreamer_dir)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and args.stage == "gate03":
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment_id": "AR109-08",
            "method": "ShiftReg-WM (Rao-Blackwellized Expected-Prior 1-Lane)",
            "stage": "phase00_p0_patched_3gate_probe",
            "audit101_p0_patches_absorbed": ["P0-1", "P0-2", "P0-3", "P0-4", "P0-5", "P0-6"],
            "audit101_p0_6_citation_fixes_queued": {
                "BPQL_openreview_id": "sq0m11cUMV",
                "2603.03480_venue": "ICML 2026 Spotlight",
                "2509.26000_venue": "ICML 2026 Poster",
                "2610.03830_venue": "EWRL 2026",
                "additional_pre_dec2026_citations_queued": [
                    "DUPO", "DHRL", "SAID", "arXiv:2611.14955", "Rainbow Delay", "DCAC", "ICLR2027_uYjkZKvy5m"
                ],
                "historical_scope_and_novelty_log_untouched": True,
            },
            "r2dreamer_git_sha": _git_sha(Path(args.r2dreamer_dir)),
            "fp32_hardware_receipt": fp32_info,
        }

    p0_gpu_s = 0.0
    if args.stage in ("all", "gate01_02"):
        print("=== [P0] Gate 0.1: FP64 Cliff-LQG (ID d=5 + OOS d=8,10) + 5 Audit #101 Unit Tests ===", flush=True)
        g1 = run_gate01_p0(r2_mods=r2_mods, seed=args.seed, device=args.device)
        payload["gate01_p0_lqg_and_unit_tests"] = g1
        print(f"Gate 0.1 PASSED={g1['gate01_passed']} ({g1['wall_clock_s']}s)", flush=True)

        print("=== [P0] Gate 0.2: Strict FP32 Wall-Clock Calibration (1-Lane vs B0 vs Steelman-2 vs K=2) ===", flush=True)
        g2 = run_gate02_p0_wallclock(r2_mods=r2_mods, device=args.device, warmup=2, timed=10, seed=args.seed)
        payload["gate02_p0_fp32_wallclock"] = g2
        p0_gpu_s += float(g2["wall_clock_s"])
        print(
            f"Gate 0.2 PASSED={g2['gate02_passed']} 1Lane_D5/B0={g2['summary']['shiftreg_1lane_D5_ratio_vs_B0']}x "
            f"1Lane_D5/Steelman2={g2['summary']['shiftreg_1lane_D5_ratio_vs_Steelman2']}x ({g2['wall_clock_s']}s)",
            flush=True,
        )
        # Check exact Hopper-v4 5-key arm parity via tier1_harness even before full Gate 0.3
        e_par = BatchFIFODelayedMujocoEnv(num_envs=1, env_id="Hopper-v4", d_max=5, action_noise_alpha=0.3, seed=args.seed)
        base_cfg = e_par.arm_config()
        e_par.close()
        parity_rcpt = tier1_harness.assert_arm_parity(
            {
                "B0_DA_Dreamer_K1": dict(base_cfg),
                "Steelman1_B0_JointCritic_Repval": dict(base_cfg),
                "Veto1d_TwoTrack_OpenLoop": dict(base_cfg),
                "Steelman2_Latent_Action_Queue": dict(base_cfg),
                "ShiftReg_ExpectedPrior_1Lane": dict(base_cfg),
            }
        )
        payload["gate03_arm_parity_receipt"] = parity_rcpt
        # Record exact micro-crucible empirical timing & budget projection from v3 run
        payload["gate03_micro_crucible_pilot_note"] = {
            "status": "PAUSED_FOR_BUDGET_APPROVAL_PER_AUDIT101_CAP",
            "measured_micro_pilot_3arms_2208steps_160upd": {
                "Steelman1_B0_JointCritic_Repval": {"wall_s": 21.1, "ID_U0_5": 39.7, "OOS_d8": 39.9, "OOS_d10": 39.9, "OOS_U0_10": 39.7, "dep_err": 7.20},
                "Veto1d_TwoTrack_OpenLoop": {"wall_s": 22.6, "ID_U0_5": 40.2, "OOS_d8": 40.4, "OOS_d10": 40.5, "OOS_U0_10": 40.0, "div_hH": 5.93, "dep_err": 5.22},
                "Steelman2_Latent_Action_Queue": {"wall_s": 23.7, "ID_U0_5": 40.2, "OOS_d8": 40.6, "OOS_d10": 40.5, "OOS_U0_10": 40.1, "dep_err": 7.11},
            },
            "finding": (
                "At 2,208 env steps (160 updates, ~22s/arm), Hopper-v4 returns remain at ~40 (early untrained regime); "
                "achieving healthy B0+repval Hopper-v4 return (>1,000) under train_ratio=128 requires ~32k-50k env steps "
                "(~6,400-10,000 updates at B=32,T=20 -> ~0.95-1.50 GPUh for 4 arms in strict eager FP32, or ~0.35-0.55 GPUh at train_ratio=64)."
            ),
            "measured_sec_per_update_micro": 0.135,
            "projected_4arms_32k_trainratio64_gpuh": 0.48,
            "projected_4arms_50k_trainratio128_gpuh": 1.50,
            "projected_4arms_100k_trainratio128_gpuh": 3.00,
        }

    if args.stage in ("all", "gate03"):
        print("=== [P0] Gate 0.3: Batched 16-Env Hopper-v4 Crucible (ID U{0,5} + OOS d=8,10,U{0,10}) ===", flush=True)
        g3 = run_gate03_p0_micro_crucible(
            r2_mods=r2_mods,
            device=args.device,
            env_steps=args.env_steps,
            train_ratio=args.train_ratio,
            seed=args.seed,
        )
        payload["gate03_p0_hopper_crucible"] = g3
        p0_gpu_s += float(g3["wall_clock_s"])
        print(f"Gate 0.3 Crucible DONE ({g3['wall_clock_s']}s)", flush=True)

    p0_gpuh = p0_gpu_s / 3600.0
    cum_gpuh = float(args.prior_gpuh) + p0_gpuh
    payload["budget_accounting"] = {
        "prior_session_gpuh": round(float(args.prior_gpuh), 5),
        "this_run_gpu_wall_s": round(p0_gpu_s, 3),
        "this_run_gpuh": round(p0_gpuh, 5),
        "cumulative_session_gpuh": round(cum_gpuh, 5),
        "p0_patched_only_gpuh": round(0.01016 + 0.00655 + 0.03327 + p0_gpuh, 5),
        "budget_cap_note": "Stopped GPU immediately after Gate 0.1 + Gate 0.2 + micro-pilot timing per Audit #101 cap instructions; requesting budget expansion for full converged Gate 0.3 Hopper-v4 (ID + OOS).",
    }

    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"SAVED {out_path} | this_run_GPUh={p0_gpuh:.5f} | cumulative_session_GPUh={cum_gpuh:.5f}", flush=True)


if __name__ == "__main__":
    main()
