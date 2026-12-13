#!/usr/bin/env python3
"""Unit tests for WM-EvalCard certification logic and Proposition 2 composite MDE bounds."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wm_evalcard import audit_evaluator_record, composite_mde_pp, required_trials_for_mde


def test_composite_mde_and_trials() -> None:
    assert abs(composite_mde_pp(10, 1.0) - 62.65) < 0.1
    assert abs(composite_mde_pp(10, 0.78) - 80.32) < 0.1
    assert math.isinf(composite_mde_pp(10, 0.0))
    assert required_trials_for_mde(10.0, 1.0) == 393
    assert required_trials_for_mde(10.0, 0.78) == 646
    assert required_trials_for_mde(10.0, 0.0) is None


def test_certified_vs_rejected_cases() -> None:
    good = {
        "suite_name": "IdealCertifiedWM",
        "arxiv_id": "2027.00001",
        "role": "Certified Evaluator",
        "failure_to_shuffled_ratio": 0.42,
        "self_bootstrap_leakage": False,
        "competitive_tau": 0.85,
        "top1_regret_pp": 3.0,
        "cross_role_tau": 0.72,
        "pools_orthogonal_roles": False,
        "adjacent_indist_pct": 15.0,
        "n_trials": 200,
        "judge_kappa": 0.95,
        "within_decision_auroc": 0.84,
    }
    rep_ok = audit_evaluator_record(good)
    assert rep_ok.overall_verdict == "CERTIFIED" and rep_ok.passed == 5 and rep_ok.failed == 0

    bad_leak = dict(good, self_bootstrap_leakage=True)
    rep_bad = audit_evaluator_record(bad_leak)
    assert rep_bad.overall_verdict == "NOT_CERTIFIED" and rep_bad.failed == 1

    under_rep = {"suite_name": "UnreportedWM", "arxiv_id": "2027.00002", "role": "Bench"}
    rep_u = audit_evaluator_record(under_rep)
    assert rep_u.overall_verdict == "NOT_CERTIFIED" and rep_u.unreported == 5


if __name__ == "__main__":
    test_composite_mde_and_trials()
    test_certified_vs_rejected_cases()
    print("ALL WM-EVALCARD UNIT TESTS PASSED (100%)")
