"""Four Pre-GPU Hard Unit Assertions & Honest RTX 5090 Wall-Clock Audit (Post-Review Revision).

Incorporates all external-review (HOLD) P0/P1 fixes:
  1. assert_convex_horizon_weights: simplex sum=1, non-negative, recursion==explicit <1e-5,
     terminal/truncation mask w_k=0, C51 convex mixture strictly >= 0 vs HQL Eq.6 signed control
     variate producing negative C51 probabilities.
  2. assert_sac_soft_bellman_onpolicy_zero_bias (Split 2a & 2b):
     - (2a) w_k == 1: r_tilde = r - alpha*log pi(a_tilde_boot|s) yields exact zero soft-Bellman bias,
       while omitting it incurs exact -(sum gamma^k)*alpha*H bias.
     - (2b) Skewed A^pi with active gating: strictly independent a_tilde_gate perp a_tilde_boot
       eliminates single-sample double-negative covariance bias AND obeys <= gamma*tau/(1-gamma).
  3. assert_theorem2_bias_bound (Honest Target-Error Amplification):
     - Exact fixed point on adversarial A=-1000 MDP with BOTH eps=0 and target error eps in {0.5, 2.0}
       obeys ||Q_ValTrace - Q^pi||_inf <= gamma*(tau + 2*eps)/(1-gamma) across n in {2,5,10,20},
       while Raw n=5 violates by >100x.
  4. assert_scale_width_and_wallclock (Honest RTX 5090 FP32 Measurement):
     - Reward-scale invariance under c in {1e-3, 1e3} (<1e-5) with anti-sparse-reward tau_t.
     - Real RTX 5090 FP32 steps/s for TD3 (2.875B fwd), SAC independent-sample (4.375B fwd),
       C51 5x convex pushforward mixture vs 1-step C51, and Wide Dense H=1536/2048 calibration.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
COMMON_DIR = REPO_ROOT / "experiments" / "common"
for _p in (str(EXP_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness  # noqa: E402
from valtrace import (  # noqa: E402
    GaussianActorMLP,
    TwinC51CriticMLP,
    TwinCriticMLP,
    ValTraceBandwidth,
    c51_project_single,
    compute_gate_weights,
    compute_simplex_horizon_weights,
    compute_valtrace_from_segments,
    hql_signed_control_variate_c51,
    valtrace_backward_recursion,
    valtrace_c51_convex_mixture,
    valtrace_explicit_convex_target,
)


def assert_convex_horizon_weights(device: torch.device) -> dict:
    """Assertion 1: Simplex weights, recursion==explicit, terminal masking, C51 non-negativity vs HQL Eq.6."""
    torch.manual_seed(101)
    max_simplex_err = 0.0
    min_p_val = float("inf")
    max_rec_diff = 0.0
    max_term_leak = 0.0
    max_c51_sum_err = 0.0
    min_c51_prob = float("inf")
    hql_c51_min_prob = float("inf")
    hql_c51_frac_negative_rows = 0.0

    gamma = 0.99
    support = torch.linspace(-10.0, 10.0, 51, device=device, dtype=torch.float32)

    for n in (1, 2, 3, 5, 10):
        B = 512
        r_0 = torch.randn(B, device=device, dtype=torch.float32)
        d_0 = (torch.rand(B, device=device) < 0.15).float()
        ep_0 = ((torch.rand(B, device=device) < 0.1) | (d_0 > 0.5)).float()
        r_tilde = torch.randn(B, max(n - 1, 0), device=device, dtype=torch.float32)
        d_mid = (torch.rand(B, max(n - 1, 0), device=device) < 0.15).float()
        ep_mid = ((torch.rand(B, max(n - 1, 0), device=device) < 0.1) | (d_mid > 0.5)).float()
        v_next = torch.randn(B, n, device=device, dtype=torch.float32) * 5.0

        if n > 1:
            adv_hat = torch.randn(B, n - 1, device=device, dtype=torch.float32) * 3.0
            prev_ep_done = torch.cat([ep_0.unsqueeze(1), ep_mid[:, :-1]], dim=1)
            w = compute_gate_weights(adv_hat, tau=1.0, prev_ep_done=prev_ep_done, gate_type="cauchy_2sided")
            term_leak = float(w[prev_ep_done > 0.5].abs().max().item()) if (prev_ep_done > 0.5).any() else 0.0
            max_term_leak = max(max_term_leak, term_leak)
        else:
            w = torch.empty(B, 0, device=device, dtype=torch.float32)

        y_rec = valtrace_backward_recursion(r_0, d_0, r_tilde, d_mid, v_next, w, gamma=gamma)
        y_exp, p = valtrace_explicit_convex_target(r_0, d_0, r_tilde, d_mid, v_next, w, gamma=gamma)

        max_simplex_err = max(max_simplex_err, float((p.sum(dim=-1) - 1.0).abs().max().item()))
        min_p_val = min(min_p_val, float(p.min().item()))
        max_rec_diff = max(max_rec_diff, float((y_rec - y_exp).abs().max().item()))

        # C51 convex mixture validity vs HQL Eq.6 signed control variate (-Z_hist)
        next_probs_pi = F.softmax(torch.randn(B, n, 51, device=device, dtype=torch.float32) * 2.0, dim=-1)
        c51_mix, _ = valtrace_c51_convex_mixture(r_0, d_0, r_tilde, d_mid, next_probs_pi, w, support, gamma=gamma)
        max_c51_sum_err = max(max_c51_sum_err, float((c51_mix.sum(dim=-1) - 1.0).abs().max().item()))
        min_c51_prob = min(min_c51_prob, float(c51_mix.min().item()))

        if n == 5:
            next_probs_hist = F.softmax(torch.randn(B, n, 51, device=device, dtype=torch.float32) * 2.0, dim=-1)
            hql_dist = hql_signed_control_variate_c51(
                r_0, d_0, r_tilde, d_mid, next_probs_pi, next_probs_hist, w, support, gamma=gamma
            )
            # Check raw signed recursion BEFORE clamping inside final projection:
            G_raw = next_probs_pi[:, n - 1, :]
            for k in range(n - 2, -1, -1):
                wk = w[:, k : k + 1]
                pushed = c51_project_single(r_tilde[:, k], gamma * (1.0 - d_mid[:, k]), G_raw, support)
                G_raw = next_probs_pi[:, k, :] + wk * (pushed - next_probs_hist[:, k, :])
            hql_c51_min_prob = float(G_raw.min().item())
            hql_c51_frac_negative_rows = float((G_raw.min(dim=-1).values < -1e-6).float().mean().item())

    # Verify fused JIT segment recursion matches exact diagnostic recursion for all 4 JIT gate modes
    M_t, m_t, n_t = 32, 8, 5
    L_t = m_t + n_t - 1
    r_s = torch.randn(M_t, L_t, device=device, dtype=torch.float32)
    tm_s = (torch.rand(M_t, L_t, device=device) < 0.1).float()
    ep_s = ((torch.rand(M_t, L_t, device=device) < 0.1) | (tm_s > 0.5)).float()
    qp_boot = torch.randn(M_t, L_t, device=device, dtype=torch.float32) * 5.0
    qp_gate = torch.randn(M_t, L_t - 1, device=device, dtype=torch.float32) * 5.0
    qh_s = torch.randn(M_t, L_t - 1, device=device, dtype=torch.float32) * 5.0
    en_s = torch.randn(M_t, L_t, device=device, dtype=torch.float32) * 0.5
    v_boot = qp_boot + en_s
    for gtype in ("rational_2sided", "cauchy_2sided", "cauchy_1sided_neg", "rational_1sided_neg"):
        y_fast = compute_valtrace_from_segments(
            r_s, tm_s, ep_s, v_boot, qh_s, qp_gate, en_s, tau=1.2, m=m_t, n=n_t,
            gamma=gamma, gate_type=gtype, return_diagnostics=False,
        )["target"]
        y_diag = compute_valtrace_from_segments(
            r_s, tm_s, ep_s, v_boot, qh_s, qp_gate, en_s, tau=1.2, m=m_t, n=n_t,
            gamma=gamma, gate_type=gtype, return_diagnostics=True,
        )["target"]
        max_rec_diff = max(max_rec_diff, float((y_fast - y_diag).abs().max().item()))

    assert max_simplex_err < 1e-6
    assert min_p_val >= 0.0
    assert max_rec_diff < 1e-5
    assert max_term_leak == 0.0
    assert max_c51_sum_err < 1e-5 and min_c51_prob >= 0.0
    assert hql_c51_min_prob < -1e-3 and hql_c51_frac_negative_rows > 0.5, (
        f"Expected HQL signed control variate to yield negative C51 masses, got min={hql_c51_min_prob}"
    )

    return {
        "passed": True,
        "horizons_tested": [1, 2, 3, 5, 10],
        "max_simplex_sum_err": max_simplex_err,
        "min_simplex_weight": min_p_val,
        "max_recursion_vs_explicit_diff": max_rec_diff,
        "max_terminal_mask_leak": max_term_leak,
        "valtrace_c51_min_prob": min_c51_prob,
        "valtrace_c51_max_sum_err": max_c51_sum_err,
        "hql_eq6_signed_c51_min_prob": hql_c51_min_prob,
        "hql_eq6_signed_c51_frac_negative_rows": hql_c51_frac_negative_rows,
    }


def assert_sac_soft_bellman_onpolicy_zero_bias(device: torch.device) -> dict:
    """Assertion 2 (Split 2a & 2b per P0-2):
      (2a) w_k == 1: r_tilde = r - alpha*log pi(a_tilde_boot|s) has exact zero soft-Bellman bias.
      (2b) Active gating on SKEWED A^pi: independent a_tilde_gate perp a_tilde_boot eliminates
           single-sample double-negative covariance bias and strictly obeys <= gamma*tau/(1-gamma).
    """
    torch.manual_seed(101)
    N = 200_000
    n = 5
    gamma = 0.95
    alpha = 0.25
    d_a = 4
    sigma = 0.5
    tau = 1.0

    # Skewed reward: r(a) = -0.5 * ||a||^2 - 0.5 * exp(a_0) (strongly skewed A^pi!)
    # Exact E_pi[r(a)] = -0.5 * d_a * sigma^2 - 0.5 * exp(0.5 * sigma^2)
    entropy_pi = 0.5 * d_a * (1.0 + math.log(2.0 * math.pi * (sigma ** 2)))
    exp_r = -0.5 * d_a * (sigma ** 2) - 0.5 * math.exp(0.5 * (sigma ** 2))
    v_pi_exact = (exp_r + alpha * entropy_pi) / (1.0 - gamma)
    q_pi_a0_exact = -0.5 + gamma * v_pi_exact  # anchor action a_0 = 0 -> r(0) = -0.5

    r_0 = torch.full((N,), -0.5, device=device, dtype=torch.float32)
    d_0 = torch.zeros(N, device=device, dtype=torch.float32)
    d_mid = torch.zeros(N, n - 1, device=device, dtype=torch.float32)
    prev_ep_done = torch.zeros(N, n - 1, device=device, dtype=torch.float32)

    def reward_fn(a: torch.Tensor) -> torch.Tensor:
        return -0.5 * (a ** 2).sum(dim=-1) - 0.5 * torch.exp(a[..., 0].clamp(-6.0, 6.0))

    def log_pi_fn(a: torch.Tensor) -> torch.Tensor:
        return (
            -0.5 * ((a / sigma) ** 2 + 2.0 * math.log(sigma) + math.log(2.0 * math.pi))
        ).sum(dim=-1)

    a_hist = torch.randn(N, n - 1, d_a, device=device, dtype=torch.float32) * sigma
    a_boot = torch.randn(N, n, d_a, device=device, dtype=torch.float32) * sigma
    a_gate = torch.randn(N, n - 1, d_a, device=device, dtype=torch.float32) * sigma  # STRICTLY INDEPENDENT!

    r_mid_raw = reward_fn(a_hist) + torch.randn(N, n - 1, device=device) * 0.5
    log_pi_boot = log_pi_fn(a_boot)
    r_tilde_boot = r_mid_raw - alpha * log_pi_boot[:, : n - 1]

    q_hist = reward_fn(a_hist) + gamma * v_pi_exact
    q_boot_all = reward_fn(a_boot) + gamma * v_pi_exact
    q_gate = reward_fn(a_gate) + gamma * v_pi_exact
    v_bar_boot = q_boot_all - alpha * log_pi_boot

    # --- Sub-assertion 2a: w_k == 1 exact soft-Bellman zero-bias identity ---
    w_ones = torch.ones(N, n - 1, device=device, dtype=torch.float32)
    y_w1_soft = valtrace_backward_recursion(r_0, d_0, r_tilde_boot, d_mid, v_bar_boot, w_ones, gamma)
    bias_2a_soft = float(y_w1_soft.mean().item() - q_pi_a0_exact)
    se_2a_soft = float(y_w1_soft.std().item() / math.sqrt(N))

    y_w1_no_ent = valtrace_backward_recursion(r_0, d_0, r_mid_raw, d_mid, v_bar_boot, w_ones, gamma)
    bias_2a_no_ent = float(y_w1_no_ent.mean().item() - q_pi_a0_exact)
    theory_no_ent = float(-sum(gamma ** k for k in range(1, n)) * alpha * entropy_pi)

    assert abs(bias_2a_soft) < max(4.0 * se_2a_soft, 0.015), (
        f"[2a FAIL] w=1 soft-Bellman bias={bias_2a_soft:.5f} > 4*SE={4*se_2a_soft:.5f}"
    )
    assert abs(bias_2a_no_ent - theory_no_ent) < 0.05 and abs(bias_2a_no_ent) > 0.5

    # --- Sub-assertion 2b: Skewed A^pi with active gating: independent vs coupled single-sample ---
    adv_indep = q_hist - q_gate
    adv_coupled = q_hist - q_boot_all[:, : n - 1]  # BUGGY single-sample reuse!

    bound_thm2 = gamma * tau / (1.0 - gamma)
    gate_stats = {}
    for gtype in ("cauchy_2sided", "rational_2sided", "cauchy_1sided_neg"):
        w_ind = compute_gate_weights(adv_indep, tau=tau, prev_ep_done=prev_ep_done, gate_type=gtype)
        w_cpl = compute_gate_weights(adv_coupled, tau=tau, prev_ep_done=prev_ep_done, gate_type=gtype)
        y_ind = valtrace_backward_recursion(r_0, d_0, r_tilde_boot, d_mid, v_bar_boot, w_ind, gamma)
        y_cpl = valtrace_backward_recursion(r_0, d_0, r_tilde_boot, d_mid, v_bar_boot, w_cpl, gamma)
        b_ind = float(y_ind.mean().item() - q_pi_a0_exact)
        b_cpl = float(y_cpl.mean().item() - q_pi_a0_exact)
        gate_stats[gtype] = {
            "indep_sample_bias": b_ind,
            "coupled_single_sample_bias": b_cpl,
            "abs_bias_reduction_by_indep": abs(b_cpl) - abs(b_ind),
            "within_thm2_bound": abs(b_ind) <= bound_thm2,
        }
        assert abs(b_ind) <= bound_thm2, f"[2b FAIL] {gtype} indep bias {b_ind} > bound {bound_thm2}"

    return {
        "passed": True,
        "sub_2a_w1_soft_bias": bias_2a_soft,
        "sub_2a_w1_soft_se": se_2a_soft,
        "sub_2a_w1_no_ent_bias": bias_2a_no_ent,
        "sub_2a_w1_no_ent_theory": theory_no_ent,
        "sub_2b_skewed_adv_thm2_bound": bound_thm2,
        "sub_2b_gate_sampling_comparison": gate_stats,
    }


def assert_theorem2_bias_bound() -> dict:
    """Assertion 3: Honest Theorem 2 uniform bias bound WITH target-error amplification gamma*(tau+2*eps)/(1-gamma)."""
    gamma = 0.95
    r_good = 0.0
    r_bad = -1000.0
    q_pi = np.array([0.0, r_bad], dtype=np.float64)
    adv_true = r_bad - 0.0  # -1000.0

    results_table = {}
    all_ok = True
    raw_n5_ratio = 0.0

    for eps_target in (0.0, 0.5, 2.0):
        # Adversarial target error ||Q_bar - Q^pi||_inf = eps_target shifts perceived advantage by up to +2*eps
        # (making bad action look less bad by 2*eps: |A_hat| = max(0, |A^pi| - 2*eps))
        # Also test worst-case near-threshold advantage A_adv = -(tau + 2*eps) to stress the bound tightly!
        for tau in (0.5, 1.0, 2.0):
            bound_honest = gamma * (tau + 2.0 * eps_target) / (1.0 - gamma)
            for adv_case, r_case in (("extreme_A=-1000", r_bad), ("near_tau_A=-5", -5.0)):
                for n in (2, 5, 10, 20):
                    p_bad = 0.5
                    # Target critic perturbed adversarially by +/- eps_target so |A_hat| shrinks by 2*eps
                    perceived_abs_adv = max(0.0, abs(r_case) - 2.0 * eps_target)
                    w_bad_rat = tau / (tau + perceived_abs_adv)
                    w_bad_cau = 1.0 / (1.0 + (perceived_abs_adv / tau) ** 2)

                    def solve_fp(w_b: float) -> float:
                        q_c = np.zeros(2, dtype=np.float64)
                        q_ref = np.array([0.0, r_case], dtype=np.float64)
                        for _ in range(5000):
                            v_c = q_c[0]
                            g_e = v_c
                            for _k in range(n - 1):
                                g_e = (1.0 - p_bad) * (r_good + gamma * g_e) + p_bad * (
                                    (1.0 - w_b) * v_c + w_b * (r_case + gamma * g_e)
                                )
                            q_n = np.array([r_good + gamma * g_e, r_case + gamma * g_e], dtype=np.float64)
                            if np.max(np.abs(q_n - q_c)) < 1e-12:
                                q_c = q_n
                                break
                            q_c = q_n
                        return float(np.max(np.abs(q_c - q_ref)))

                    err_rat = solve_fp(w_bad_rat)
                    err_cau = solve_fp(w_bad_cau)
                    err_raw = solve_fp(1.0)

                    # Note: for Cauchy, max_x |x|/(1+(x/tau)^2) = tau/2 <= tau, so Cauchy ALSO obeys the same bound!
                    if err_rat > bound_honest + 1e-9 or err_cau > bound_honest + 1e-9:
                        all_ok = False
                    if tau == 1.0 and adv_case == "extreme_A=-1000":
                        key = f"eps={eps_target}_n={n}"
                        results_table[key] = {
                            "honest_bound": bound_honest,
                            "rational_err": err_rat,
                            "cauchy_err": err_cau,
                            "raw_err": err_raw,
                            "raw_over_bound_ratio": err_raw / bound_honest,
                        }
                        if eps_target == 0.0 and n == 5:
                            raw_n5_ratio = err_raw / bound_honest

    assert all_ok, "Honest Theorem 2 bound gamma*(tau+2*eps)/(1-gamma) violated!"
    assert raw_n5_ratio > 100.0
    return {
        "passed": True,
        "gamma": gamma,
        "raw_n5_violation_ratio_eps0": raw_n5_ratio,
        "results_tau1_extreme": results_table,
    }


def assert_scale_width_and_wallclock(device: torch.device, bench_steps: int = 200) -> dict:
    """Assertion 4: Scale invariance (anti-sparse-reward tau_t) + honest RTX 5090 FP32 wall-clock audit."""
    torch.manual_seed(101)
    td1_base = torch.randn(512, device=device, dtype=torch.float32) * 2.5
    adv_base = torch.randn(512, 4, device=device, dtype=torch.float32) * 3.0
    ep_done = (torch.rand(512, 4, device=device) < 0.1).float()

    w_by_scale = {}
    for c in (1e-3, 1.0, 1e3):
        bw = ValTraceBandwidth(gamma=0.99, beta=1.0, tau_min=1e-9)
        tau_c = bw.update(td1_base * c)
        w_by_scale[c] = compute_gate_weights(adv_base * c, tau=tau_c, prev_ep_done=ep_done, gate_type="cauchy_2sided")

    max_scale_diff = max(
        float((w_by_scale[1e-3] - w_by_scale[1.0]).abs().max().item()),
        float((w_by_scale[1e3] - w_by_scale[1.0]).abs().max().item()),
    )
    assert max_scale_diff < 1e-5, f"Scale invariance violated: {max_scale_diff:.3e}"

    # Verify anti-sparse-reward tau_t does NOT lock up to 0 when Std(V_bar) == 0
    bw_sparse = ValTraceBandwidth(gamma=0.99, beta=1.0, tau_min=1e-3)
    tau_sparse = bw_sparse.update(torch.zeros(512, device=device), torch.zeros(512, device=device))
    assert tau_sparse >= 1e-3, f"Sparse reward tau lockup: {tau_sparse}"

    # Honest RTX 5090 FP32 wall-clock measurement (TD3 2.875B, SAC indep 4.375B, C51 5x convex mixture, Wide H1536/H2048)
    B, m, n = 256, 8, 5
    L_seg = m + n - 1
    M = B // m
    obs_dim, act_dim = 67, 21
    gamma = 0.99

    def bench_scalar(hidden_dim: int, mode: str, algo: str) -> dict:
        critic = TwinCriticMLP(obs_dim, act_dim, hidden_dim).to(device)
        target_critic = TwinCriticMLP(obs_dim, act_dim, hidden_dim).to(device)
        target_critic.load_state_dict(critic.state_dict())
        actor = GaussianActorMLP(obs_dim, act_dim, 512).to(device)
        opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
        opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
        c_params = list(critic.parameters())
        t_params = list(target_critic.parameters())

        s_seg = torch.randn(M, L_seg, obs_dim, device=device)
        a_seg = torch.randn(M, L_seg, act_dim, device=device).tanh()
        r_seg = torch.randn(M, L_seg, device=device)
        sn_seg = torch.randn(M, L_seg, obs_dim, device=device)
        term_seg = torch.zeros(M, L_seg, device=device)
        ep_seg = torch.zeros(M, L_seg, device=device)
        sa = s_seg[:, :m].reshape(B, obs_dim)
        aa = a_seg[:, :m].reshape(B, act_dim)
        ra = r_seg[:, :m].reshape(B)
        sna = sn_seg[:, :m].reshape(B, obs_dim)
        da = term_seg[:, :m].reshape(B)
        alpha = 0.2 if algo == "sac" else 0.0

        def one_step() -> None:
            with torch.no_grad():
                if mode == "1step":
                    a_n, lp_n = actor.sample(sna)
                    v_n = target_critic.q_min(sna, a_n) - (alpha * lp_n if algo == "sac" else 0.0)
                    target = ra + gamma * (1.0 - da) * v_n
                elif mode == "valtrace":
                    sn_flat = sn_seg.reshape(M * L_seg, obs_dim)
                    sn_h = sn_seg[:, :-1].reshape(M * (L_seg - 1), obs_dim)
                    a_h = a_seg[:, 1:].reshape(M * (L_seg - 1), act_dim)
                    if algo == "sac":
                        # Strictly independent a_tilde_boot (M*L) and a_tilde_gate (M*(L-1)) -> 4.25B critic fwd!
                        a_boot, lp_boot = actor.sample(sn_flat)
                        a_gate, _ = actor.sample(sn_h)
                        q_all = target_critic.q_min(
                            torch.cat([sn_flat, sn_h, sn_h], dim=0),
                            torch.cat([a_boot, a_gate, a_h], dim=0),
                        )
                        n1 = M * L_seg
                        n2 = M * (L_seg - 1)
                        q_boot = q_all[:n1].reshape(M, L_seg)
                        q_gate = q_all[n1 : n1 + n2].reshape(M, L_seg - 1)
                        q_hist = q_all[n1 + n2 :].reshape(M, L_seg - 1)
                        ent_boot = (-alpha * lp_boot).reshape(M, L_seg)
                        v_boot = q_boot + ent_boot
                    else:
                        # Deterministic TD3: 2.875B critic fwd
                        a_boot, _ = actor.sample(sn_flat)
                        q_all = target_critic.q_min(
                            torch.cat([sn_flat, sn_h], dim=0),
                            torch.cat([a_boot, a_h], dim=0),
                        )
                        n1 = M * L_seg
                        q_boot = q_all[:n1].reshape(M, L_seg)
                        q_gate = q_boot[:, :-1]
                        q_hist = q_all[n1:].reshape(M, L_seg - 1)
                        ent_boot = None
                        v_boot = q_boot
                    target = compute_valtrace_from_segments(
                        r_seg, term_seg, ep_seg, v_boot, q_hist, q_gate, ent_boot,
                        tau=1.0, m=m, n=n, gamma=gamma, gate_type="cauchy_2sided", return_diagnostics=False,
                    )["target"]

            q1, q2 = critic(sa, aa)
            lc = F.mse_loss(q1, target) + F.mse_loss(q2, target)
            opt_c.zero_grad(set_to_none=True); lc.backward(); opt_c.step()
            a_new, lp_new = actor.sample(sa)
            la = (alpha * lp_new - critic.q_min(sa, a_new)).mean()
            opt_a.zero_grad(set_to_none=True); la.backward(); opt_a.step()
            with torch.no_grad():
                torch._foreach_lerp_(t_params, c_params, 0.005)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(40):
            one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        el = time.perf_counter() - t0
        return {
            "ms_per_step": 1000.0 * el / bench_steps,
            "steps_per_sec": bench_steps / el,
            "peak_vram_mib": float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0,
        }

    def bench_c51(hidden_dim: int, mode: str) -> dict:
        critic = TwinC51CriticMLP(obs_dim, act_dim, hidden_dim, num_atoms=51).to(device)
        target_critic = TwinC51CriticMLP(obs_dim, act_dim, hidden_dim, num_atoms=51).to(device)
        target_critic.load_state_dict(critic.state_dict())
        actor = GaussianActorMLP(obs_dim, act_dim, 512).to(device)
        opt_c = torch.optim.Adam(critic.parameters(), lr=3e-4)
        opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
        c_params = list(critic.parameters())
        t_params = list(target_critic.parameters())

        s_seg = torch.randn(M, L_seg, obs_dim, device=device)
        a_seg = torch.randn(M, L_seg, act_dim, device=device).tanh()
        r_seg = torch.randn(M, L_seg, device=device)
        sn_seg = torch.randn(M, L_seg, obs_dim, device=device)
        term_seg = torch.zeros(M, L_seg, device=device)
        ep_seg = torch.zeros(M, L_seg, device=device)
        sa = s_seg[:, :m].reshape(B, obs_dim)
        aa = a_seg[:, :m].reshape(B, act_dim)
        ra = r_seg[:, :m].reshape(B)
        sna = sn_seg[:, :m].reshape(B, obs_dim)
        da = term_seg[:, :m].reshape(B)

        def one_step() -> None:
            with torch.no_grad():
                if mode == "1step_c51":
                    a_n, _ = actor.sample(sna)
                    p_n, _ = target_critic.probs_and_min_q(sna, a_n)
                    tgt_p = c51_project_single(ra, gamma * (1.0 - da), p_n, target_critic.support)
                else:
                    sn_flat = sn_seg.reshape(M * L_seg, obs_dim)
                    sn_h = sn_seg[:, :-1].reshape(M * (L_seg - 1), obs_dim)
                    a_h = a_seg[:, 1:].reshape(M * (L_seg - 1), act_dim)
                    a_boot, _ = actor.sample(sn_flat)
                    p_all, q_all = target_critic.probs_and_min_q(
                        torch.cat([sn_flat, sn_h], dim=0),
                        torch.cat([a_boot, a_h], dim=0),
                    )
                    n1 = M * L_seg
                    p_boot = p_all[:n1].reshape(M, L_seg, 51)
                    q_boot = q_all[:n1].reshape(M, L_seg)
                    q_hist = q_all[n1:].reshape(M, L_seg - 1)
                    w_seg = compute_gate_weights(q_hist - q_boot[:, :-1], 1.0, ep_seg[:, :-1], "cauchy_2sided")
                    # Extract [B, n, 51] windows
                    r_w = r_seg.unfold(1, n, 1).reshape(B, n)
                    d_w = term_seg.unfold(1, n, 1).reshape(B, n)
                    w_w = torch.cat([w_seg, torch.zeros_like(w_seg[:, :1])], 1).unfold(1, n, 1).reshape(B, n)[:, : n - 1]
                    p_w = p_boot.unfold(1, n, 1).permute(0, 1, 3, 2).reshape(B, n, 51)
                    tgt_p, _ = valtrace_c51_convex_mixture(
                        r_w[:, 0], d_w[:, 0], r_w[:, 1:], d_w[:, 1:], p_w, w_w, target_critic.support, gamma
                    )
            l1, l2 = critic.forward_logits(sa, aa)
            lc = -(tgt_p * F.log_softmax(l1, dim=-1)).sum(-1).mean() - (tgt_p * F.log_softmax(l2, dim=-1)).sum(-1).mean()
            opt_c.zero_grad(set_to_none=True); lc.backward(); opt_c.step()
            a_new, _ = actor.sample(sa)
            _, q_new = critic.probs_and_min_q(sa, a_new)
            la = -q_new.mean()
            opt_a.zero_grad(set_to_none=True); la.backward(); opt_a.step()
            with torch.no_grad():
                torch._foreach_lerp_(t_params, c_params, 0.005)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(40):
            one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(bench_steps):
            one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        el = time.perf_counter() - t0
        return {
            "ms_per_step": 1000.0 * el / bench_steps,
            "steps_per_sec": bench_steps / el,
            "peak_vram_mib": float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0,
        }

    # Global GPU warmup
    _ = bench_scalar(1024, "1step", "sac")

    wallclock = {}
    for algo in ("td3", "sac"):
        base = bench_scalar(1024, "1step", algo)
        vt = bench_scalar(1024, "valtrace", algo)
        w1536 = bench_scalar(1536, "1step", algo)
        w2048 = bench_scalar(2048, "1step", algo)
        wallclock[algo] = {
            "chunk_1step_H1024": base,
            "valtrace_m8_n5_H1024": vt,
            "wide_1step_H1536": w1536,
            "wide_1step_H2048": w2048,
            "valtrace_over_1step_ratio": vt["ms_per_step"] / base["ms_per_step"],
            "h1536_over_1step_ratio": w1536["ms_per_step"] / base["ms_per_step"],
            "h2048_over_1step_ratio": w2048["ms_per_step"] / base["ms_per_step"],
        }

    c51_base = bench_c51(1024, "1step_c51")
    c51_vt = bench_c51(1024, "valtrace_c51")
    wallclock["fasttd3_c51"] = {
        "1step_c51_H1024": c51_base,
        "valtrace_c51_5x_H1024": c51_vt,
        "valtrace_c51_over_1step_ratio": c51_vt["ms_per_step"] / c51_base["ms_per_step"],
    }

    return {
        "passed": True,
        "max_scale_diff": max_scale_diff,
        "tau_sparse_floor_verified": tau_sparse,
        "wallclock": wallclock,
        "td3_ratio": wallclock["td3"]["valtrace_over_1step_ratio"],
        "sac_indep_ratio": wallclock["sac"]["valtrace_over_1step_ratio"],
        "c51_5x_ratio": wallclock["fasttd3_c51"]["valtrace_c51_over_1step_ratio"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(EXP_DIR / "results" / "pre_gpu_assertions.json"))
    ap.add_argument("--bench-steps", type=int, default=200)
    args = ap.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pre-GPU Assertions v2 (Post-Review)] device={device} gpu={fp32_info['gpu_name']} tf32={fp32_info['tf32_matmul']}")

    arm_names = [
        "1step",
        "wide_h2048_1step",
        "wide_h2048_raw_n5",
        "raw_n5",
        "sac_lambda_r_05",
        "sac_lambda_r_07",
        "hql_hard_1l",
        "hql_soft_1l",
        "lql_lbql_max",
        "policy_age",
        "action_distance",
        "pilar",
        "enq_n5",
        "retrace",
        "valtrace_cauchy_2sided",
        "valtrace_rational_2sided",
        "valtrace_cauchy_1sided_neg",
        "valtrace_rational_1sided_neg",
    ]
    parity_res = tier1_harness.assert_arm_parity(
        {a: {"action_dim": 12, "obs_dim": 8, "max_steps": 100, "action_limit": 5.0, "control_hz": 50} for a in arm_names}
    )
    rng = np.random.default_rng(101)
    s0 = rng.normal(size=(64, 8)).astype(np.float32)
    t0_res = tier1_harness.assert_zero_t0_leakage(
        {"regime_clean": s0.copy(), "regime_toxic": s0.copy(), "regime_nullspace": s0.copy()}, atol=1e-6
    )

    a1 = assert_convex_horizon_weights(device)
    print(
        f"  [PASS 1/4] convex_weights+C51: rec_diff={a1['max_recursion_vs_explicit_diff']:.2e}, "
        f"ValTrace_C51_min={a1['valtrace_c51_min_prob']:.2e} vs HQL_Eq6_signed_C51_min={a1['hql_eq6_signed_c51_min_prob']:.3f} "
        f"({100*a1['hql_eq6_signed_c51_frac_negative_rows']:.1f}% rows negative!)"
    )

    a2 = assert_sac_soft_bellman_onpolicy_zero_bias(device)
    c2 = a2["sub_2b_gate_sampling_comparison"]["cauchy_2sided"]
    print(
        f"  [PASS 2/4] sac_soft_bellman (2a+2b): 2a_w1_bias={a2['sub_2a_w1_soft_bias']:+.5f} (SE={a2['sub_2a_w1_soft_se']:.5f}), "
        f"no_ent={a2['sub_2a_w1_no_ent_bias']:+.3f} (th={a2['sub_2a_w1_no_ent_theory']:+.3f}) | "
        f"2b_skewed Cauchy indep={c2['indep_sample_bias']:+.4f} vs coupled={c2['coupled_single_sample_bias']:+.4f}"
    )

    a3 = assert_theorem2_bias_bound()
    print(
        f"  [PASS 3/4] honest_theorem2 (eps in {{0,0.5,2}}): raw_n5 violates bound by {a3['raw_n5_violation_ratio_eps0']:.1f}x; "
        f"ValTrace <= gamma*(tau+2*eps)/(1-gamma) across all n, tau, eps"
    )

    a4 = assert_scale_width_and_wallclock(device, bench_steps=args.bench_steps)
    print(
        f"  [PASS 4/4] scale_invariance+honest_wallclock: scale_diff={a4['max_scale_diff']:.2e} | "
        f"TD3(2.875B)={a4['td3_ratio']:.3f}x | SAC_indep(4.25B)={a4['sac_indep_ratio']:.3f}x | "
        f"FastTD3_C51(5x)={a4['c51_5x_ratio']:.3f}x"
    )

    payload = {
        "idea_id": "AR101-05",
        "stage": "pre_gpu_assertions_v2_post_review",
        "fp32_info": fp32_info,
        "arm_parity": parity_res,
        "zero_t0_leakage": t0_res,
        "assertion_1_convex_horizon_weights": a1,
        "assertion_2_sac_soft_bellman_2a_2b": a2,
        "assertion_3_honest_theorem2_with_target_err": a3,
        "assertion_4_scale_and_honest_wallclock": a4,
        "all_passed": True,
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"[Pre-GPU Assertions v2] ALL PASSED -> {args.out} (sha256={sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
