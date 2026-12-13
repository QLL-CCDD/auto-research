#!/usr/bin/env python3
"""WM-EvalCard core certification engine implementing the 5-Gate Protocol.

Gates:
  G1 (Action-Counterfactual & Failure Support): Failure-distribution delta-error / shuffled-action ratio <= 0.65
     AND no target-policy self-bootstrap fine-tuning leakage.
  G2 (No-Floor Cross-Architecture Selection): Competitive-regime (no-floor) Kendall tau >= 0.70 AND
     cross-architecture Top-1 regret <= 10.0 pp (and >= 2 distinct policy families evaluated).
  G3 (Role-Decoupled Reporting): No pooled single-scalar leaderboard across orthogonal embodied roles
     (cross-role tau < 0.50 triggers mandatory role-split reporting).
  G4 (Judge Calibration & Composite Power): Judge Youden's J (kappa_J = TP - FP) >= 0.80 (or per-dim
     physics judge tau >= 0.40) AND composite MDE(n, kappa_J) <= 15.0 pp (<= 30% adjacent indistinguishability).
  G5 (Within-Decision & Real-Audit Certification): Within-decision AUROC >= 0.70 (or certified real-audit
     savings >= 1.5x) rather than pooled detection or open-loop QA alone.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from scipy import stats


def composite_mde_pp(
    n_trials: int,
    kappa_j: float = 1.0,
    p_obs: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """Exact two-sample composite MDE (in percentage points) under imperfect judge kappa_J = TP - FP."""
    if n_trials <= 0 or kappa_j <= 0.0:
        return float("inf")
    za = float(stats.norm.ppf(1.0 - alpha / 2.0))
    zb = float(stats.norm.ppf(power))
    mde = ((za + zb) / kappa_j) * math.sqrt(2.0 * p_obs * (1.0 - p_obs) / n_trials)
    return round(100.0 * mde, 2)


def required_trials_for_mde(
    target_mde_pp: float = 10.0,
    kappa_j: float = 1.0,
    p_obs: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int | None:
    """Minimum real/world-model rollouts per policy per task needed for target MDE."""
    if kappa_j <= 0.0 or target_mde_pp <= 0.0:
        return None
    za = float(stats.norm.ppf(1.0 - alpha / 2.0))
    zb = float(stats.norm.ppf(power))
    delta = target_mde_pp / 100.0
    n = 2.0 * p_obs * (1.0 - p_obs) * ((za + zb) / (kappa_j * delta)) ** 2
    return int(math.ceil(n))


@dataclass
class GateResult:
    gate: str
    status: str  # PASS | FAIL | UNREPORTED
    metric: str
    reason: str


@dataclass
class WMEvalCardReport:
    suite_name: str
    arxiv_id: str
    role: str
    gates: list[GateResult]
    passed: int
    failed: int
    unreported: int
    overall_verdict: str  # CERTIFIED | PROVISIONAL | NOT_CERTIFIED

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def audit_evaluator_record(rec: dict[str, Any]) -> WMEvalCardReport:
    gates: list[GateResult] = []

    # G1: Failure-distribution action-counterfactual ratio & no self-bootstrap leakage
    shuf_ratio = rec.get("failure_to_shuffled_ratio")
    leak = rec.get("self_bootstrap_leakage")
    if leak is True:
        gates.append(GateResult("G1_FailureSupport", "FAIL", "bootstrap_leak=True", "Target final-policy latent actions used to fine-tune evaluator"))
    elif shuf_ratio is not None:
        st = "PASS" if shuf_ratio <= 0.65 else "FAIL"
        gates.append(GateResult("G1_FailureSupport", st, f"fail/shuf={shuf_ratio:.3f}x", "Threshold <= 0.65x shuffled-action baseline"))
    elif rec.get("contact_collapse_pp") is not None:
        gap = abs(float(rec["contact_collapse_pp"]))
        st = "PASS" if gap <= 15.0 else "FAIL"
        gates.append(GateResult("G1_FailureSupport", st, f"max_gap={gap:.1f}pp", "Severe failure/contact collapse > 15pp"))
    else:
        gates.append(GateResult("G1_FailureSupport", "UNREPORTED", "N/A", "No failure-distribution or action-shuffle check reported"))

    # G2: No-floor competitive tau & cross-architecture selection
    comp_tau = rec.get("competitive_tau")
    regret = rec.get("top1_regret_pp")
    single_fam = rec.get("single_policy_family_only", False)
    if single_fam:
        gates.append(GateResult("G2_CrossArchSelection", "FAIL", "1_family_only", "Only single policy family evaluated; no cross-architecture test"))
    elif comp_tau is not None:
        ok_tau = comp_tau >= 0.70
        ok_reg = (regret is None) or (regret <= 10.0)
        st = "PASS" if (ok_tau and ok_reg) else "FAIL"
        mstr = f"tau={comp_tau:.3f}" + (f", regret={regret:.1f}pp" if regret is not None else "")
        gates.append(GateResult("G2_CrossArchSelection", st, mstr, "Requires no-floor tau >= 0.70 and regret <= 10pp"))
    elif rec.get("unseen_mmrv") is not None:
        mv = float(rec["unseen_mmrv"])
        st = "PASS" if mv <= 0.10 else "FAIL"
        gates.append(GateResult("G2_CrossArchSelection", st, f"MMRV={mv:.2f}", "Independent unseen-scene MMRV exceeds 0.10"))
    else:
        gates.append(GateResult("G2_CrossArchSelection", "UNREPORTED", "N/A", "No competitive no-floor cross-policy selection reported"))

    # G3: Role-decoupled reporting (no pooled scalar across orthogonal roles)
    cross_role_tau = rec.get("cross_role_tau")
    pooled_roles = rec.get("pools_orthogonal_roles", False)
    if cross_role_tau is not None:
        st = "FAIL" if (cross_role_tau < 0.50 and pooled_roles) or cross_role_tau < 0.25 else "PASS"
        gates.append(GateResult("G3_RoleDecoupling", st, f"cross_role_tau={cross_role_tau:.3f}", "Orthogonal embodied roles cannot be collapsed into one ranking"))
    elif rec.get("anchor_replication_inflation") is not None:
        inf = float(rec["anchor_replication_inflation"])
        st = "FAIL" if inf > 0.05 else "PASS"
        gates.append(GateResult("G3_RoleDecoupling", st, f"anchor_dR=+{inf:.3f}", "Replicating non-WM anchors inflates pooled correlation"))
    else:
        gates.append(GateResult("G3_RoleDecoupling", "UNREPORTED", "N/A", "Single-role benchmark or cross-role transfer untested"))

    # G4: Judge calibration & composite statistical power
    indist_pct = rec.get("adjacent_indist_pct")
    judge_tau = rec.get("physics_judge_tau")
    judge_kappa = rec.get("judge_kappa")
    n_trials = rec.get("n_trials")
    if judge_tau is not None:
        st = "PASS" if judge_tau >= 0.40 else "FAIL"
        gates.append(GateResult("G4_JudgeAndPower", st, f"phys_judge_tau={judge_tau:.3f}", "Automated physics judge below human-floor 0.40"))
    elif rec.get("baselines_beating_chance") is not None:
        bc = str(rec["baselines_beating_chance"])
        st = "FAIL" if bc.startswith("0/") else "PASS"
        gates.append(GateResult("G4_JudgeAndPower", st, f"beat_50%={bc}", "Existing physics judges fail to beat 50% coin flip"))
    elif indist_pct is not None:
        mde = composite_mde_pp(int(n_trials or 10), float(judge_kappa or 1.0))
        st = "PASS" if (indist_pct <= 30.0 and mde <= 15.0) else "FAIL"
        gates.append(GateResult("G4_JudgeAndPower", st, f"indist={indist_pct:.1f}%, MDE={mde:.1f}pp", "Underpowered leaderboard (>30% adjacent indistinguishability)"))
    elif rec.get("auto_rater_unseen_pc_r") is not None:
        r_pc = float(rec["auto_rater_unseen_pc_r"])
        st = "PASS" if r_pc >= 0.60 else "FAIL"
        gates.append(GateResult("G4_JudgeAndPower", st, f"unseen_PC_r={r_pc:.3f}", "Auto-rater physical commonsense correlation < 0.60"))
    else:
        gates.append(GateResult("G4_JudgeAndPower", "UNREPORTED", "N/A", "No judge calibration or trial power audit reported"))

    # G5: Within-decision / real-audit certification (not open-loop QA / pooled AUROC)
    within_auroc = rec.get("within_decision_auroc")
    h2_saving = rec.get("audit_budget_saving")
    qa_zero_pct = rec.get("qa100_zero_phys_pct")
    if within_auroc is not None:
        st = "PASS" if within_auroc >= 0.70 else "FAIL"
        gates.append(GateResult("G5_DecisionCertification", st, f"within_AUROC={within_auroc:.3f}", "Within-decision action choice near chance (0.50)"))
    elif h2_saving is not None:
        st = "PASS" if h2_saving >= 1.5 else "FAIL"
        gates.append(GateResult("G5_DecisionCertification", st, f"audit_save={h2_saving:.2f}x", "Fails certified real-audit efficiency threshold"))
    elif qa_zero_pct is not None:
        st = "FAIL" if qa_zero_pct > 15.0 else "PASS"
        gates.append(GateResult("G5_DecisionCertification", st, f"QA100_zero_phys={qa_zero_pct:.1f}%", "Terminal semantic QA masks zero physical interaction credit"))
    else:
        gates.append(GateResult("G5_DecisionCertification", "UNREPORTED", "N/A", "No within-decision or certified real-audit check reported"))

    passed = sum(1 for g in gates if g.status == "PASS")
    failed = sum(1 for g in gates if g.status == "FAIL")
    unrep = sum(1 for g in gates if g.status == "UNREPORTED")
    if failed == 0 and passed == 5:
        verdict = "CERTIFIED"
    elif failed == 0 and passed >= 3:
        verdict = "PROVISIONAL"
    else:
        verdict = "NOT_CERTIFIED"
    return WMEvalCardReport(
        suite_name=rec["suite_name"],
        arxiv_id=rec["arxiv_id"],
        role=rec["role"],
        gates=gates,
        passed=passed,
        failed=failed,
        unreported=unrep,
        overall_verdict=verdict,
    )
