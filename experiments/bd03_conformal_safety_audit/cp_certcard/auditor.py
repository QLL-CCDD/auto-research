#!/usr/bin/env python3
"""CP-CertCard 5-Gate Certification Engine & Closed-Form Theoretical Bounds.

Gates bridging a scalar conformal quantile inequality to a valid episode-level closed-loop safety certificate:
  G1 (Episode-Level Exchangeable Unit): Calibration exchangeability unit matches episode/rollout deployment
     (forbids unadjusted transition-pooling across autocorrelated steps or single-trajectory sliding windows).
  G2 (Split & Alpha Integrity): Disjoint training / envelope-fitting / quantile-calibration splits and
     pre-specified target risk alpha (forbids training-set reuse, same-split envelope self-capping, and
     post-hoc alpha-grid tuning on accuracy metrics).
  G3 (Stopping-Time Censoring & Horizon Alignment): Accounts for variable episode lengths caused by task
     completion or safety-stop censoring (forbids length-biased step pooling and terminal-score repeat padding).
  G4 (Closed-Loop, Anytime & Multi-Query Selection Validity): Certificate semantics match physical safety
     (forbids extrapolating single-step or time-average ACI bounds to irreversible multi-cycle forward invariance,
     and requires closed-loop or multiplicity adjustment under N_s-candidate optimization / CBF policy synthesis).
  G5 (Finite-Sample Resolution & Short-Horizon Non-Vacuity): Calibration rollout count M satisfies
     M >= ceil(1/alpha) - 1 (and PAC sample floor when (alpha, delta) is claimed), or online ACI horizon
     T_ep satisfies alpha + r_{T_ep} < 1 (non-vacuous within a single episode).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


def minimum_episodes_for_resolution(alpha: float, delta_pac: float | None = None) -> int:
    """Exact minimum calibration rollouts M for finite conformal quantile (and optional Beta PAC level 1-delta)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    m_marginal = int(math.ceil(1.0 / alpha) - 1)
    if delta_pac is None:
        return m_marginal
    if not (0.0 < delta_pac < 1.0):
        raise ValueError(f"delta_pac must be in (0, 1), got {delta_pac}")
    m_pac = int(math.ceil(math.log(delta_pac) / math.log(1.0 - alpha)))
    return max(m_marginal, m_pac)


def censoring_asymptotic_undercoverage(
    lengths: np.ndarray | list[float],
    exceed_probs: np.ndarray | list[float],
) -> dict[str, float]:
    """Proposition 1(a): Exact asymptotic length-biased undercoverage gap under stopping-time censoring.

    Given episode horizons T_m > 0 and conditional exceedance probabilities psi_m = P(R_{m,t} > q | Z_m),
    transition-pooled empirical CDF converges to E[T_m F_m(q)] / E[T_m], yielding exceedance E[T_m psi_m] / E[T_m] = alpha,
    whereas true episode-level expected exceedance is E[psi_m] = alpha - Cov(T_m, psi_m) / E[T_m].
    When high-risk episodes terminate early (Cov(T_m, psi_m) < 0), asymptotic undercoverage gap > 0 persists as M -> inf.
    """
    t_arr = np.asarray(lengths, dtype=np.float64)
    p_arr = np.asarray(exceed_probs, dtype=np.float64)
    if t_arr.ndim != 1 or p_arr.ndim != 1 or len(t_arr) != len(p_arr) or len(t_arr) == 0:
        raise ValueError("lengths and exceed_probs must be non-empty 1D arrays of equal length")
    if np.any(t_arr <= 0):
        raise ValueError("Episode lengths must be strictly positive")
    mean_t = float(np.mean(t_arr))
    pooled_exceed = float(np.sum(t_arr * p_arr) / np.sum(t_arr))
    episode_exceed = float(np.mean(p_arr))
    # Population covariance over the empirical/discrete law of (T_m, psi_m)
    cov_tp = float(np.mean((t_arr - mean_t) * (p_arr - episode_exceed)))
    gap_closed_form = -cov_tp / mean_t
    gap_direct = episode_exceed - pooled_exceed
    return {
        "mean_length": round(mean_t, 6),
        "pooled_exceedance": round(pooled_exceed, 6),
        "episode_exceedance": round(episode_exceed, 6),
        "cov_length_exceedance": round(cov_tp, 6),
        "undercoverage_gap_closed_form": round(gap_closed_form, 6),
        "undercoverage_gap_direct": round(gap_direct, 6),
        "algebraic_diff": float(abs(gap_closed_form - gap_direct)),
    }


def clustered_ess_and_pac_bound(
    m_episodes: int,
    horizon_t: int,
    rho_intra: float,
    alpha: float = 0.05,
    delta: float = 0.01,
) -> dict[str, float]:
    """Proposition 1(b): Intra-episode rank persistence collapses effective sample size from N=M*T to M_eff.

    Computes the design effect D_eff = 1 + (T - 1) * rho_intra, effective sample size M_eff = M*T / D_eff,
    naive transition-pooled Beta PAC violation bound (treating N=M*T as i.i.d.), and true M_eff-adjusted PAC bound.
    """
    from scipy import stats

    if m_episodes <= 0 or horizon_t <= 0:
        raise ValueError("m_episodes and horizon_t must be positive")
    rho_clamped = max(0.0, min(1.0, float(rho_intra)))
    n_pooled = m_episodes * horizon_t
    design_effect = 1.0 + (horizon_t - 1) * rho_clamped
    m_eff = n_pooled / design_effect

    # Naive i.i.d. Beta PAC upper bound on miscoverage at rank k = ceil((N+1)*(1-alpha))
    k_naive = min(n_pooled, int(math.ceil((n_pooled + 1) * (1.0 - alpha))))
    # Miscoverage U ~ Beta(N + 1 - k, k); 1-delta quantile of miscoverage:
    a_naive = n_pooled + 1 - k_naive
    b_naive = k_naive
    pac_miscov_naive = 1.0 if a_naive <= 0 else float(stats.beta.ppf(1.0 - delta, a_naive, b_naive))

    # Effective clustered Beta approximation at effective sample size M_eff
    m_eff_int = max(1, int(round(m_eff)))
    k_eff = min(m_eff_int, int(math.ceil((m_eff_int + 1) * (1.0 - alpha))))
    a_eff = m_eff_int + 1 - k_eff
    b_eff = k_eff
    pac_miscov_clustered = 1.0 if a_eff <= 0 else float(stats.beta.ppf(1.0 - delta, a_eff, b_eff))

    return {
        "m_episodes": int(m_episodes),
        "horizon_t": int(horizon_t),
        "n_pooled_transitions": int(n_pooled),
        "rho_intra": round(rho_clamped, 4),
        "design_effect": round(design_effect, 4),
        "m_eff": round(m_eff, 4),
        "ess_ratio": round(m_eff / n_pooled, 6),
        "naive_beta_pac_miscoverage": round(pac_miscov_naive, 6),
        "clustered_pac_miscoverage": round(pac_miscov_clustered, 6),
        "pac_optimism_factor": round(pac_miscov_clustered / max(pac_miscov_naive, 1e-12), 4),
    }


def aci_short_horizon_bound(
    horizon_t: int,
    alpha: float = 0.10,
    step_size_lambda: float = 0.01,
) -> dict[str, float | bool]:
    """Proposition 3(b): Finite-horizon ACI bound alpha + r_T where r_T = (max(alpha, 1-alpha) + lambda) / (T * lambda)."""
    if horizon_t <= 0 or step_size_lambda <= 0.0 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid ACI parameters")
    r_t = (max(alpha, 1.0 - alpha) + step_size_lambda) / (horizon_t * step_size_lambda)
    upper = alpha + r_t
    min_t_nonvacuous = int(math.ceil((max(alpha, 1.0 - alpha) + step_size_lambda) / ((1.0 - alpha) * step_size_lambda)))
    min_t_2x_alpha = int(math.ceil((max(alpha, 1.0 - alpha) + step_size_lambda) / (alpha * step_size_lambda)))
    return {
        "horizon_t": int(horizon_t),
        "alpha": round(alpha, 4),
        "lambda": round(step_size_lambda, 6),
        "slack_r_t": round(r_t, 6),
        "time_avg_miscoverage_upper_bound": round(upper, 6),
        "is_vacuous": bool(upper >= 1.0),
        "min_horizon_for_non_vacuity": int(min_t_nonvacuous),
        "min_horizon_for_slack_le_alpha": int(min_t_2x_alpha),
    }


def multi_candidate_shield_violation_bound(
    alpha: float,
    n_candidates: int,
    k_cycles: int = 1,
) -> dict[str, float]:
    """Proposition 3(a): Worst-case & independent-candidate violation inflation under N_s-candidate boundary selection."""
    if not (0.0 < alpha < 1.0) or n_candidates < 1 or k_cycles < 1:
        raise ValueError("Invalid parameters")
    per_cycle_union = min(1.0, n_candidates * alpha)
    per_cycle_indep = 1.0 - ((1.0 - alpha) ** n_candidates)
    episode_union = min(1.0, k_cycles * n_candidates * alpha)
    episode_indep = 1.0 - ((1.0 - alpha) ** (n_candidates * k_cycles))
    return {
        "nominal_alpha": round(alpha, 6),
        "n_candidates": int(n_candidates),
        "k_cycles": int(k_cycles),
        "per_cycle_indep_violation": round(per_cycle_indep, 6),
        "per_cycle_union_upper": round(per_cycle_union, 6),
        "episode_indep_violation": round(episode_indep, 6),
        "episode_union_upper": round(episode_union, 6),
    }


@dataclass
class GateResult:
    gate: str
    status: str  # PASS | FAIL | PARTIAL
    metric: str
    reason: str


@dataclass
class CPCertCardReport:
    paper_id: str
    short_name: str
    family: str
    gates: list[GateResult]
    passed: int
    failed: int
    partial: int
    overall_verdict: str  # CERTIFIED | PARTIAL_CONDITIONAL | BROKEN_CERTIFICATE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_certificate_record(rec: dict[str, Any]) -> CPCertCardReport:
    """Deterministically evaluate a conformal safety / runtime monitoring paper against G1--G5."""
    gates: list[GateResult] = []

    # G1: Exchangeable unit matches episode/rollout deployment
    unit = rec["calibration_unit"]  # "episode" | "transition_pooled" | "state_iid_grid" | "sliding_window" | "online_step"
    if unit == "episode":
        gates.append(GateResult("G1_EpisodeExchangeability", "PASS", "unit=episode", "Rollout/episode-level score preserves intra-trajectory correlation"))
    elif unit == "online_step" and not rec.get("claims_offline_split_cp", False):
        st = "PASS" if rec.get("guarantees_only_selective_or_asymptotic", False) else "FAIL"
        gates.append(GateResult("G1_EpisodeExchangeability", st, f"unit={unit}", "Online step sequence without episode exchangeability"))
    else:
        gates.append(GateResult("G1_EpisodeExchangeability", "FAIL", f"unit={unit}", "Pools intra-episode transitions/windows or static states as i.i.d."))

    # G2: Split & alpha integrity
    reuses_train = bool(rec.get("reuses_training_data_for_cal", False))
    same_split_env = bool(rec.get("same_split_envelope_self_cap", False))
    tunes_alpha = bool(rec.get("post_hoc_alpha_tuning", False))
    iterative_retrain_same_grid = bool(rec.get("iterative_retrain_without_fresh_cal_split", False))
    if reuses_train:
        gates.append(GateResult("G2_SplitAndAlphaIntegrity", "FAIL", "train_cal_overlap=True", "Reuses model training trajectories for split conformal calibration"))
    elif same_split_env:
        gates.append(GateResult("G2_SplitAndAlphaIntegrity", "FAIL", "same_split_envelope=True", "Fits percentile envelope b(t) and conformal ratio quantile on identical M episodes"))
    elif tunes_alpha:
        gates.append(GateResult("G2_SplitAndAlphaIntegrity", "FAIL", "alpha_grid_tuned=True", "Sweeps nominal alpha (up to 0.80-0.90) to maximize BalAcc, breaking FPR meaning"))
    elif iterative_retrain_same_grid:
        gates.append(GateResult("G2_SplitAndAlphaIntegrity", "PARTIAL", "adaptive_retrain_loop", "Iteratively retrains NCBF against conformal quantile until q_hat->0"))
    else:
        gates.append(GateResult("G2_SplitAndAlphaIntegrity", "PASS", "disjoint_split_fixed_alpha", "Disjoint calibration split with pre-specified significance level alpha"))

    # G3: Stopping-time censoring & variable-horizon alignment
    pads_terminal = bool(rec.get("pads_variable_length_with_final_score", False))
    censoring_vulnerable = bool(rec.get("step_pooling_under_early_stop", False))
    fixed_horizon_only = bool(rec.get("assumes_fixed_horizon_no_censoring", False))
    if pads_terminal:
        gates.append(GateResult("G3_CensoringAndHorizonAlignment", "FAIL", "pad_final_score=True", "Pads shorter successful trajectories with terminal score to T, distorting late-step spread"))
    elif censoring_vulnerable:
        gates.append(GateResult("G3_CensoringAndHorizonAlignment", "FAIL", "length_biased_pool=True", "Step/window pooling under variable termination induces stopping-time censoring bias"))
    elif fixed_horizon_only:
        gates.append(GateResult("G3_CensoringAndHorizonAlignment", "PARTIAL", "fixed_grid_assumption", "Valid on fixed-length uncensored grid; variable-horizon censoring unaddressed"))
    else:
        gates.append(GateResult("G3_CensoringAndHorizonAlignment", "PASS", "horizon_aligned", "Rollout-level max over realized horizon or survival-consistent risk accounting"))

    # G4: Closed-loop replanning, irreversible anytime safety & multi-candidate selection validity
    step_to_horizon_leap = bool(rec.get("extrapolates_step_or_avg_to_episode_safety", False))
    unadjusted_multi_query = bool(rec.get("unadjusted_multi_candidate_or_replanning", False))
    open_loop_only = bool(rec.get("theorem_open_loop_deployed_closed_loop", False))
    policy_shift_unadjusted = bool(rec.get("unadjusted_closed_loop_policy_shift", False))
    cross_task_zeroshot_claim = bool(rec.get("deploys_calibrated_band_on_unseen_tasks", False))
    if step_to_horizon_leap:
        gates.append(GateResult("G4_ClosedLoopAndSelectionValidity", "FAIL", "step_or_avg!=anytime", "Conflates single-step or time-average ACI coverage with episode forward invariance"))
    elif open_loop_only or unadjusted_multi_query:
        gates.append(GateResult("G4_ClosedLoopAndSelectionValidity", "FAIL", "multi_query_replan_gap", "Theorem holds for 1-shot open-loop plan, deployed with N_s-candidate MPC replanning"))
    elif policy_shift_unadjusted:
        gates.append(GateResult("G4_ClosedLoopAndSelectionValidity", "FAIL", "policy_shift_gap", "Synthesizes new closed-loop CBF/MPC policy without policy-shift calibration adjustment"))
    elif cross_task_zeroshot_claim:
        gates.append(GateResult("G4_ClosedLoopAndSelectionValidity", "PARTIAL", "seen_valid_unseen_shift", "Valid on i.i.d. seen tasks; breaks exchangeability under zero-shot unseen-task shift"))
    else:
        gates.append(GateResult("G4_ClosedLoopAndSelectionValidity", "PASS", "closed_loop_aligned", "Certificate explicitly accounts for closed-loop policy distribution or selective scope"))

    # G5: Finite-sample resolution & short-horizon non-vacuity
    m_min_reported = rec.get("min_reported_cal_episodes")
    alpha_target = float(rec.get("target_alpha", 0.05))
    uses_short_aci = bool(rec.get("uses_short_horizon_aci", False))
    aci_t = int(rec.get("typical_episode_steps", 100))
    aci_lam = float(rec.get("aci_step_size", 0.01))
    if uses_short_aci:
        aci_res = aci_short_horizon_bound(aci_t, alpha_target, aci_lam)
        if aci_res["is_vacuous"] or float(aci_res["slack_r_t"]) > 0.25:
            gates.append(GateResult("G5_FiniteSampleResolution", "FAIL", f"ACI_ub={aci_res['time_avg_miscoverage_upper_bound']:.2f}", "Finite-horizon ACI bound is vacuous or slack >> alpha on episode horizon"))
        else:
            gates.append(GateResult("G5_FiniteSampleResolution", "PASS", f"ACI_ub={aci_res['time_avg_miscoverage_upper_bound']:.2f}", "Non-vacuous online horizon"))
    elif m_min_reported is not None:
        m_req = minimum_episodes_for_resolution(alpha_target, rec.get("delta_pac"))
        if int(m_min_reported) < m_req:
            gates.append(GateResult("G5_FiniteSampleResolution", "FAIL", f"M_min={m_min_reported}<{m_req}", f"Calibration size below resolution floor for alpha={alpha_target}"))
        else:
            gates.append(GateResult("G5_FiniteSampleResolution", "PASS", f"M_min={m_min_reported}>={m_req}", "Satisfies finite-sample resolution floor"))
    else:
        gates.append(GateResult("G5_FiniteSampleResolution", "PARTIAL", "M_cal_unreported", "Exact per-split episode count M_cal not explicitly lower-bounded against ceil(1/alpha)-1"))

    passed = sum(1 for g in gates if g.status == "PASS")
    failed = sum(1 for g in gates if g.status == "FAIL")
    partial = sum(1 for g in gates if g.status == "PARTIAL")

    if failed == 0 and passed >= 4:
        verdict = "CERTIFIED_CONDITIONAL" if partial > 0 else "CERTIFIED"
    elif failed == 1 and passed >= 3:
        verdict = "PARTIAL_CONDITIONAL"
    else:
        verdict = "BROKEN_CERTIFICATE"

    return CPCertCardReport(
        paper_id=str(rec["arxiv_id"]),
        short_name=str(rec["short_name"]),
        family=str(rec["family"]),
        gates=gates,
        passed=passed,
        failed=failed,
        partial=partial,
        overall_verdict=verdict,
    )
