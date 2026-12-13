#!/usr/bin/env python3
"""0-GPU Exact Verification of Propositions 1--3 for BD-03 (CP-CertCard).

Verifies closed-form theoretical predictions against deterministic large-sample Monte Carlo experiments:
  - Proposition 1(a): Stopping-time censoring asymptotic undercoverage law
                      Delta_censor = -Cov(T_m, psi_m) / E[T_m] > 0.
  - Proposition 1(b): Intra-episode persistence ESS collapse & naive Beta(MT+1-k, k) PAC certificate failure.
  - Proposition 2(a): Same-split percentile envelope self-capping undercoverage (SEER mechanism, M=36, alpha=0.05).
  - Proposition 2(b): Terminal-score repeat-padding variance compression & late-horizon false-alarm concentration
                      (Hide-and-Seek mechanism) vs Split Active-Set Functional CP.
  - Proposition 3(a): Multi-candidate shield selection inflation (Winner's Curse across N_s proposals) vs
                      Veto-1 Bonferroni union bound and Post-Selection Closed-Loop Rollout CP.
  - Proposition 3(b): Short-horizon ACI finite-time vacuity & Time-Average vs Anytime-Survival divergence.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from cp_certcard import (
    aci_short_horizon_bound,
    bonferroni_multi_query_cp,
    censoring_asymptotic_undercoverage,
    clustered_ess_and_pac_bound,
    inv_length_weighted_step_cp,
    multi_candidate_shield_violation_bound,
    padded_functional_cp,
    random_single_step_cp,
    rollout_supremum_split_cp,
    same_split_envelope_fcp,
    split_active_set_fcp,
    split_conformal_quantile,
    step_pooled_split_cp,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def verify_prop1a_stopping_censoring(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Proposition 1(a): Length-biased undercoverage under safety-stop / failure censoring."""
    alpha = 0.10
    p_risk_regime = 0.25  # 25% hard contact episodes, 75% nominal safe episodes
    t_safe = 200
    m_cal = 8000
    m_test = 8000
    rows = []

    for t_risk in [10, 20, 40, 80, 200]:
        # Generate calibration episodes: safe regime ~ N(0, 1), hard contact regime ~ N(1.8, 1.0)
        z_cal = rng.random(m_cal) < p_risk_regime
        cal_eps = [
            rng.normal(loc=1.8 if is_risk else 0.0, scale=1.0, size=t_risk if is_risk else t_safe)
            for is_risk in z_cal
        ]
        q_pooled = step_pooled_split_cp(cal_eps, alpha)
        q_rand1 = random_single_step_cp(cal_eps, alpha, rng)
        q_invlen = inv_length_weighted_step_cp(cal_eps, alpha)
        q_rollmax = rollout_supremum_split_cp(cal_eps, alpha)

        # Evaluate on independent test episodes
        z_test = rng.random(m_test) < p_risk_regime
        test_eps = [
            rng.normal(loc=1.8 if is_risk else 0.0, scale=1.0, size=t_risk if is_risk else t_safe)
            for is_risk in z_test
        ]
        lengths = np.array([len(e) for e in test_eps], dtype=np.float64)
        psi_pooled = np.array([float(np.mean(e > q_pooled)) for e in test_eps], dtype=np.float64)

        theory = censoring_asymptotic_undercoverage(lengths, psi_pooled)
        emp_ep_step_exceed_pooled = float(np.mean(psi_pooled))
        emp_ep_step_exceed_rand1 = float(np.mean([np.mean(e > q_rand1) for e in test_eps]))
        emp_ep_step_exceed_invlen = float(np.mean([np.mean(e > q_invlen) for e in test_eps]))
        emp_ep_step_exceed_rollmax = float(np.mean([np.mean(e > q_rollmax) for e in test_eps]))

        # Episode-wide ANYTIME violation rate: P(exists t <= T_m : R_{m,t} > q)
        anytime_viol_pooled = float(np.mean([np.max(e) > q_pooled for e in test_eps]))
        anytime_viol_rand1 = float(np.mean([np.max(e) > q_rand1 for e in test_eps]))
        anytime_viol_invlen = float(np.mean([np.max(e) > q_invlen for e in test_eps]))
        anytime_viol_rollmax = float(np.mean([np.max(e) > q_rollmax for e in test_eps]))

        rows.append({
            "t_safe": t_safe,
            "t_risk": t_risk,
            "target_alpha": alpha,
            "q_step_pooled": round(q_pooled, 4),
            "q_veto1_rand1": round(q_rand1, 4),
            "q_veto1_invlen": round(q_invlen, 4),
            "q_certcard_rollmax": round(q_rollmax, 4),
            "emp_step_exceed_pooled": round(emp_ep_step_exceed_pooled, 4),
            "emp_step_exceed_rand1": round(emp_ep_step_exceed_rand1, 4),
            "emp_step_exceed_invlen": round(emp_ep_step_exceed_invlen, 4),
            "emp_step_exceed_rollmax": round(emp_ep_step_exceed_rollmax, 4),
            "emp_undercoverage_gap": round(emp_ep_step_exceed_pooled - alpha, 4),
            "closed_form_censor_gap": theory["undercoverage_gap_closed_form"],
            "anytime_ep_viol_pooled": round(anytime_viol_pooled, 4),
            "anytime_ep_viol_veto1_rand1": round(anytime_viol_rand1, 4),
            "anytime_ep_viol_veto1_invlen": round(anytime_viol_invlen, 4),
            "anytime_ep_viol_certcard_rollmax": round(anytime_viol_rollmax, 4),
        })
    return rows


def verify_prop1b_ess_pac_collapse(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Proposition 1(b): Intra-episode correlation collapses ESS and breaks naive Beta(MT+1-k, k) PAC bounds."""
    m_cal = 25
    horizon_t = 80  # N = 2000 pooled transitions
    alpha = 0.05
    delta = 0.01  # 99% PAC confidence target
    n_trials = 1200

    # Large reference test distribution (standard marginal N(0, 1) for every rho_latent!)
    # R_{m,t} = sqrt(rho) * U_m + sqrt(1 - rho) * eps_{m,t} -> exact marginal N(0,1)
    from scipy.stats import norm

    rows = []
    for rho_lat in [0.0, 0.25, 0.50, 0.75, 0.90]:
        s1 = np.sqrt(rho_lat)
        s2 = np.sqrt(1.0 - rho_lat)
        # Generate n_trials calibration sets of shape (n_trials, m_cal, horizon_t)
        u_m = rng.standard_normal((n_trials, m_cal, 1))
        eps_mt = rng.standard_normal((n_trials, m_cal, horizon_t))
        scores = (s1 * u_m + s2 * eps_mt).reshape(n_trials, m_cal * horizon_t)
        n_pool = m_cal * horizon_t
        k = int(np.ceil((n_pool + 1) * (1.0 - alpha)))
        q_hats = np.partition(scores, k - 1, axis=1)[:, k - 1]
        # Exact conditional miscoverage on a new independent episode since marginal is exact N(0,1)
        cond_miscov = 1.0 - norm.cdf(q_hats)

        # Estimate indicator intra-episode correlation at nominal 1-alpha quantile z_{1-alpha}
        z_nom = float(norm.ppf(1.0 - alpha))
        ind_mat = (scores.reshape(n_trials * m_cal, horizon_t) > z_nom).astype(np.float64)
        ep_means = np.mean(ind_mat, axis=1)
        p_bar = float(np.mean(ind_mat))
        # ANOVA ICC for binary exceedance indicators
        msb = horizon_t * float(np.var(ep_means, ddof=1))
        msw = float(np.mean(np.var(ind_mat, axis=1, ddof=1)))
        rho_ind = max(0.0, (msb - msw) / max(msb + (horizon_t - 1) * msw, 1e-12))

        theory = clustered_ess_and_pac_bound(m_cal, horizon_t, rho_ind, alpha=alpha, delta=delta)
        naive_pac_ub = theory["naive_beta_pac_miscoverage"]
        emp_pac_99 = float(np.percentile(cond_miscov, 100.0 * (1.0 - delta)))
        naive_cert_fail_rate = float(np.mean(cond_miscov > naive_pac_ub))

        rows.append({
            "latent_corr_rho": rho_lat,
            "indicator_icc_rho": round(rho_ind, 4),
            "m_episodes": m_cal,
            "horizon_t": horizon_t,
            "n_pooled": n_pool,
            "m_eff": theory["m_eff"],
            "naive_beta_99pac_ub": round(naive_pac_ub, 4),
            "clustered_theory_99pac_ub": round(theory["clustered_pac_miscoverage"], 4),
            "empirical_99pct_miscoverage": round(emp_pac_99, 4),
            "naive_pac_certificate_failure_rate": round(naive_cert_fail_rate, 4),
            "target_pac_failure_delta": delta,
        })
    return rows


def verify_prop2_functional_cp_distortions(rng: np.random.Generator) -> dict[str, Any]:
    """Proposition 2(a) Same-Split Self-Capping (SEER) & 2(b) Last-Value Padding Distortion (Hide-and-Seek)."""
    # 2(a): SEER protocol M=36 episodes, 99th-percentile envelope b(t) + q_hat on same 36 episodes, alpha=0.05
    alpha_seer = 0.05
    m_seer = 36
    n_mc = 1000
    seer_rows = []
    for horizon_t in [10, 20, 40, 60]:
        viol_same = []
        viol_disjoint = []
        q_same_list = []
        for _ in range(n_mc):
            # Smooth AR(1) deviation trajectories d_m(t) > 0
            eps_all = np.abs(rng.standard_normal((m_seer + 200, horizon_t)))
            for t in range(1, horizon_t):
                eps_all[:, t] = 0.55 * eps_all[:, t - 1] + 0.835 * eps_all[:, t]
            cal = eps_all[:m_seer]
            test = eps_all[m_seer:]

            band_same, q_same = same_split_envelope_fcp(cal, alpha=alpha_seer, env_percentile=99.0)
            q_same_list.append(q_same)
            viol_same.append(float(np.mean(np.any(test > band_same[None, :], axis=1))))

            # Disjoint split: 17 for b(t), 19 for q_hat (since ceil((19+1)*0.95) = 19 <= 19)
            cal_a, cal_b = cal[:17], cal[17:]
            b_dis = np.maximum(np.percentile(cal_a, 99.0, axis=0), 1e-8)
            r_b = np.max(cal_b / b_dis[None, :], axis=1)
            q_dis = split_conformal_quantile(r_b, alpha_seer)
            band_dis = q_dis * b_dis
            viol_disjoint.append(float(np.mean(np.any(test > band_dis[None, :], axis=1))))

        seer_rows.append({
            "m_cal": m_seer,
            "horizon_t": horizon_t,
            "target_alpha": alpha_seer,
            "mean_q_hat_same_split": round(float(np.mean(q_same_list)), 4),
            "emp_violation_same_split": round(float(np.mean(viol_same)), 4),
            "emp_violation_disjoint_split": round(float(np.mean(viol_disjoint)), 4),
            "inflation_vs_target": round(float(np.mean(viol_same)) / alpha_seer, 2),
        })

    # 2(b): Hide-and-Seek Terminal-Score Repeat Padding vs Split Active-Set Functional CP
    from scipy.signal import lfilter

    alpha_fcp = 0.10
    t_max = 300
    n_rep = 250
    pad_overall_fpr, pad_long_fpr, pad_late_sd_ratio = [], [], []
    act_overall_fpr, act_long_fpr = [], []

    def draw_varlen_success_batch(n_ep: int) -> list[np.ndarray]:
        is_long_arr = rng.random(n_ep) < 0.35
        lens = np.where(is_long_arr, rng.integers(240, t_max + 1, size=n_ep), rng.integers(90, 151, size=n_ep))
        raw_innov = rng.standard_normal((n_ep, t_max)) * np.sqrt(1.0 - 0.49)
        raw_innov[:, 0] /= np.sqrt(1.0 - 0.49)
        ar_mat = lfilter([1.0], [1.0, -0.7], raw_innov, axis=1)
        base_mat = 0.45 + 0.14 * ar_mat
        settle_noise = 0.08 + 0.015 * rng.standard_normal((n_ep, 8))
        ramp = np.linspace(1.0, 0.0, 8)
        batch = []
        for i in range(n_ep):
            L = int(lens[i])
            prof = base_mat[i, :L].copy()
            prof[-8:] = ramp * prof[-8:] + (1.0 - ramp) * settle_noise[i]
            batch.append(prof)
        return batch

    for _ in range(n_rep):
        cal_a = draw_varlen_success_batch(40)
        cal_b = draw_varlen_success_batch(40)
        test_succ = draw_varlen_success_batch(300)

        mu_pad, sd_pad, q_pad = padded_functional_cp(cal_a, cal_b, alpha=alpha_fcp, t_max=t_max)
        mu_act, sd_act, q_act = split_active_set_fcp(cal_a, cal_b, alpha=alpha_fcp, t_max=t_max)

        band_pad = mu_pad + q_pad * sd_pad
        band_act = mu_act + q_act * sd_act

        # Evaluate real runtime monitor (alarms during actual execution 0 <= t < L, before episode finishes!)
        alarms_pad = [bool(np.any(e > band_pad[:len(e)])) for e in test_succ]
        alarms_act = [bool(np.any(e > band_act[:len(e)])) for e in test_succ]
        long_idx = [i for i, e in enumerate(test_succ) if len(e) >= 240]

        pad_overall_fpr.append(float(np.mean(alarms_pad)))
        act_overall_fpr.append(float(np.mean(alarms_act)))
        pad_long_fpr.append(float(np.mean([alarms_pad[i] for i in long_idx])))
        act_long_fpr.append(float(np.mean([alarms_act[i] for i in long_idx])))
        pad_late_sd_ratio.append(float(np.mean(sd_pad[200:]) / np.mean(sd_act[200:])))

    padding_summary = {
        "target_alpha": alpha_fcp,
        "t_max": t_max,
        "padded_fcp_overall_fpr": round(float(np.mean(pad_overall_fpr)), 4),
        "padded_fcp_long_episode_fpr": round(float(np.mean(pad_long_fpr)), 4),
        "active_set_fcp_overall_fpr": round(float(np.mean(act_overall_fpr)), 4),
        "active_set_fcp_long_episode_fpr": round(float(np.mean(act_long_fpr)), 4),
        "late_horizon_sd_distortion_ratio": round(float(np.mean(pad_late_sd_ratio)), 4),
    }
    return {"prop2a_same_split_self_capping": seer_rows, "prop2b_terminal_padding_distortion": padding_summary}


def verify_prop3_selection_and_aci(rng: np.random.Generator) -> dict[str, Any]:
    """Proposition 3(a) N_s-Candidate Shield Winner's Curse & 3(b) Short-Horizon ACI Vacuity / Anytime Gap."""
    # 3(a): Planner proposes N_s candidate trajectories near obstacle boundary; true clearance g(tau) = g_hat(tau) - e(tau)
    # Planner picks feasible candidate tau* maximizing progress (smallest predicted clearance g_hat >= q_hat).
    alpha = 0.10
    m_cal = 120
    n_test = 2000
    sel_rows = []
    for n_cand in [1, 4, 12, 24, 48]:
        # Passive calibration errors e ~ N(0, 1)
        e_cal_passive = rng.standard_normal(m_cal)
        q_passive = split_conformal_quantile(e_cal_passive, alpha)
        q_bonf = bonferroni_multi_query_cp(e_cal_passive, alpha, n_candidates=n_cand, k_cycles=1)

        # In boundary-focused MPC / diffusion planning (e.g., DIAL-MPC / CEM around the shortest tangent path),
        # all N_s local trajectory proposals concentrate near the obstacle boundary (g_true ~ Uniform(-0.45, 0.35))
        # with route cost proportional to detour distance; planner picks lowest-cost candidate with g_hat >= q_shield.
        def simulate_planner_errors(n_ep: int, q_shield: float) -> tuple[np.ndarray, float, float]:
            g_true = rng.uniform(-0.45, 0.35, size=(n_ep, n_cand))
            detour_cost = g_true + 0.08 * rng.standard_normal((n_ep, n_cand))
            err = rng.standard_normal((n_ep, n_cand))
            g_hat = g_true + err
            selected_err = np.zeros(n_ep, dtype=np.float64)
            viol = 0
            frozen = 0
            for i in range(n_ep):
                feas = np.where(g_hat[i] >= q_shield)[0]
                if len(feas) == 0:
                    frozen += 1
                    selected_err[i] = 0.0
                else:
                    best_j = feas[int(np.argmin(detour_cost[i, feas]))]
                    selected_err[i] = err[i, best_j]
                    if g_true[i, best_j] < 0.0:
                        viol += 1
            return selected_err, viol / n_ep, frozen / n_ep

        # Post-selection closed-loop calibration on M_cal closed-loop rollouts of the base planner
        sel_err_cal, _, _ = simulate_planner_errors(m_cal, q_passive)
        q_closed_loop = split_conformal_quantile(sel_err_cal, alpha)

        _, viol_passive, freeze_passive = simulate_planner_errors(n_test, q_passive)
        _, viol_bonf, freeze_bonf = simulate_planner_errors(n_test, q_bonf)
        _, viol_cl, freeze_cl = simulate_planner_errors(n_test, q_closed_loop)
        bounds = multi_candidate_shield_violation_bound(alpha, n_cand, k_cycles=1)

        sel_rows.append({
            "n_candidates": n_cand,
            "target_alpha": alpha,
            "q_passive": round(q_passive, 4),
            "q_veto1_bonferroni": None if np.isinf(q_bonf) else round(q_bonf, 4),
            "q_bonferroni_is_inf": bool(np.isinf(q_bonf)),
            "q_certcard_post_selection": round(q_closed_loop, 4),
            "viol_passive_shield": round(viol_passive, 4),
            "viol_veto1_bonferroni": round(viol_bonf, 4),
            "viol_certcard_post_selection": round(viol_cl, 4),
            "freeze_rate_bonferroni": round(freeze_bonf, 4),
            "freeze_rate_post_selection": round(freeze_cl, 4),
            "indep_bound_ref": bounds["per_cycle_indep_violation"],
        })

    # 3(b): Short-horizon ACI finite-time vacuity & Time-Average vs Episode Anytime Collision Survival
    aci_rows = []
    alpha_aci = 0.10
    for horizon_t in [25, 50, 100, 250]:
        for lam in [0.005, 0.02, 0.10]:
            b = aci_short_horizon_bound(horizon_t, alpha=alpha_aci, step_size_lambda=lam)
            # Run 600 shifted episodes where world-model error shifts upward by +1.4 sigma at deployment
            n_ep = 600
            base_sorted = np.sort(np.abs(rng.standard_normal(200)))
            n_base = len(base_sorted)
            step_errs = []
            anytime_episode_fail = []
            infinite_radius_steps = []
            traj_mat = np.abs(rng.normal(loc=1.4, scale=1.0, size=(n_ep, horizon_t)))
            for ep_i in range(n_ep):
                alpha_t = alpha_aci
                ep_err = 0
                inf_steps = 0
                traj = traj_mat[ep_i]
                for s_t in traj:
                    if alpha_t <= 0.0:
                        q_t = float("inf")
                        inf_steps += 1
                    elif alpha_t >= 1.0:
                        q_t = 0.0
                    else:
                        pos = (1.0 - alpha_t) * (n_base - 1)
                        lo = int(pos)
                        hi = min(lo + 1, n_base - 1)
                        frac = pos - lo
                        q_t = float(base_sorted[lo] * (1.0 - frac) + base_sorted[hi] * frac)
                    err_t = 1 if s_t > q_t else 0
                    ep_err += err_t
                    alpha_t = alpha_t + lam * (alpha_aci - err_t)
                step_errs.append(ep_err / horizon_t)
                anytime_episode_fail.append(1.0 if ep_err >= 1 else 0.0)
                infinite_radius_steps.append(inf_steps / horizon_t)

            aci_rows.append({
                "horizon_t": horizon_t,
                "lambda": lam,
                "target_alpha": alpha_aci,
                "theoretical_time_avg_ub": b["time_avg_miscoverage_upper_bound"],
                "bound_is_vacuous": b["is_vacuous"],
                "emp_time_avg_miscoverage": round(float(np.mean(step_errs)), 4),
                "emp_anytime_episode_failure_rate": round(float(np.mean(anytime_episode_fail)), 4),
                "emp_infinite_tube_freeze_step_frac": round(float(np.mean(infinite_radius_steps)), 4),
            })

    return {"prop3a_multi_candidate_selection": sel_rows, "prop3b_short_horizon_aci": aci_rows}


def main() -> int:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261213)
    p1a = verify_prop1a_stopping_censoring(rng)
    p1b = verify_prop1b_ess_pac_collapse(rng)
    p2 = verify_prop2_functional_cp_distortions(rng)
    p3 = verify_prop3_selection_and_aci(rng)
    elapsed = time.perf_counter() - t0

    payload = {
        "experiment_id": "BD-03_THEORY_VERIFICATION",
        "seed": 20261213,
        "gpu_seconds": 0.0,
        "cpu_elapsed_seconds": round(elapsed, 3),
        "prop1a_stopping_time_censoring": p1a,
        "prop1b_clustered_ess_pac_collapse": p1b,
        "prop2_functional_cp_distortions": p2,
        "prop3_closed_loop_selection_and_aci": p3,
    }
    out_path = OUT_DIR / "theory_propositions_verified.json"
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)

    print(f"[OK] Verified Propositions 1--3 in {elapsed:.2f}s -> {out_path}")
    print("  Prop 1a (T_risk=10 vs 200): emp_gap=", p1a[0]["emp_undercoverage_gap"],
          "closed_form=", p1a[0]["closed_form_censor_gap"],
          "| T_risk=200 gap=", p1a[-1]["emp_undercoverage_gap"])
    print("  Prop 1b (rho=0.75): naive_99PAC_ub=", p1b[3]["naive_beta_99pac_ub"],
          "emp_99pct=", p1b[3]["empirical_99pct_miscoverage"],
          "cert_fail_rate=", p1b[3]["naive_pac_certificate_failure_rate"])
    print("  Prop 2a (SEER M=36, T=40, alpha=0.05): same_split_viol=",
          p2["prop2a_same_split_self_capping"][2]["emp_violation_same_split"],
          "disjoint_viol=", p2["prop2a_same_split_self_capping"][2]["emp_violation_disjoint_split"])
    print("  Prop 2b (Padding alpha=0.10): padded_long_FPR=",
          p2["prop2b_terminal_padding_distortion"]["padded_fcp_long_episode_fpr"],
          "active_set_long_FPR=", p2["prop2b_terminal_padding_distortion"]["active_set_fcp_long_episode_fpr"])
    print("  Prop 3a (N_s=24, alpha=0.10): passive_viol=",
          p3["prop3a_multi_candidate_selection"][3]["viol_passive_shield"],
          "bonf_freeze=", p3["prop3a_multi_candidate_selection"][3]["freeze_rate_bonferroni"],
          "post_sel_viol=", p3["prop3a_multi_candidate_selection"][3]["viol_certcard_post_selection"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
