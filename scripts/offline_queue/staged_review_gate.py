#!/usr/bin/env python3
"""Staged review & late-stage simulated AI peer-review selector (P1-04).

Design guarantees:
- Early stage (P0-P2): problem gap, falsifiability, cheapest counterexample only (NO full AI peer review).
- Mid stage (P3): strongest alternative explanation, fairness, ablation, transferability.
- Late stage (P4/P5): full simulated AI review ONLY when:
  1. maturity in ('P4', 'P5')
  2. strong-comparator net gain CI lower bound > 0 and >= pre-registered minimum
  3. independent holdout & replay verified, guard_ok == True, required transfer verified, zero blocking issues
  4. new decisive evidence digest not already reviewed (same evidence with new title is skipped; cross-runtime cached review reused)
  5. >= 2 hours (7200s) since last simulated AI review (no new scheduler/cron; reuses existing checkpoints)
  6. at most 1 candidate selected per checkpoint; 0 allowed (zero model calls when none qualify; missed slots not backfilled)
- Output strictly capped at 1-3 decision-relevant findings + at most 1 actionable follow-up test.
- Never replaces formal auditor/controller gates and never auto-dispatches follow-up experiments.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

STATE_NAME = "sim_review_state.json"
MIN_INTERVAL_S = 7200.0  # 2 hours


def stage_checklist(maturity: str) -> dict[str, Any]:
    m = str(maturity or "").strip().upper()
    if m in ("P0", "P1", "P2"):
        return {
            "maturity": m,
            "tier": "early",
            "allow_full_ai_review": False,
            "checks": ["problem_gap", "verifiability", "cheapest_falsifier"],
        }
    if m == "P3":
        return {
            "maturity": m,
            "tier": "mid",
            "allow_full_ai_review": False,
            "checks": ["strongest_alternative", "comparison_fairness", "ablation_contribution", "claim_transferability"],
        }
    if m in ("P4", "P5"):
        return {
            "maturity": m,
            "tier": "late",
            "allow_full_ai_review": True,
            "checks": ["late_simulated_ai_review_eligible_if_gated"],
        }
    return {"maturity": m, "tier": "unknown", "allow_full_ai_review": False, "checks": []}


def _load_state(qdir: Path) -> dict[str, Any]:
    p = qdir / STATE_NAME
    if not p.is_file():
        return {"last_run_at": 0.0, "reviewed_digests": {}, "history": []}
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(d, dict):
            d.setdefault("last_run_at", 0.0)
            d.setdefault("reviewed_digests", {})
            d.setdefault("history", [])
            return d
    except (OSError, ValueError):
        pass
    return {"last_run_at": 0.0, "reviewed_digests": {}, "history": []}


def _save_state(qdir: Path, st: dict[str, Any]) -> None:
    p = qdir / STATE_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def evaluate_eligibility(cand: dict[str, Any], state: dict[str, Any]) -> tuple[bool, str, dict[str, Any] | None]:
    """Return (eligible, reason, reused_review_or_none) for a single candidate."""
    mat = str(cand.get("maturity") or "").strip().upper()
    if mat not in ("P4", "P5"):
        return False, f"maturity={mat or 'unknown'} (requires P4/P5)", None
    ev_digest = str(cand.get("evidence_digest") or "").strip()
    if not ev_digest:
        return False, "missing evidence_digest", None
    # Deduplicate by immutable evidence digest (retitling same evidence never re-triggers)
    if ev_digest in (state.get("reviewed_digests") or {}):
        cached = state["reviewed_digests"][ev_digest]
        return False, "already_reviewed_same_evidence", cached
    if cand.get("cross_runtime_review") and isinstance(cand["cross_runtime_review"], dict):
        if cand["cross_runtime_review"].get("evidence_digest") == ev_digest:
            return False, "reused_cross_runtime_review", cand["cross_runtime_review"]
    ci = cand.get("ci")
    minimum = cand.get("minimum")
    if not (isinstance(ci, list) and len(ci) == 2 and all(isinstance(x, (int, float)) for x in ci) and ci[0] <= ci[1]):
        return False, "missing_or_invalid_ci", None
    if not isinstance(minimum, (int, float)):
        return False, "missing_minimum_threshold", None
    if float(ci[0]) <= 0.0 or float(ci[0]) < float(minimum):
        return False, f"ci_lower={ci[0]} below positive/minimum={minimum}", None
    if cand.get("holdout_verified") is not True or cand.get("replayed_verified") is not True:
        return False, "holdout_or_replay_unverified", None
    if cand.get("guard_ok") is not True:
        return False, "guard_not_ok", None
    if cand.get("transfer_verified") is not True:
        return False, "required_transfer_unverified", None
    if cand.get("blocking_issues"):
        return False, f"blocking_issues={cand['blocking_issues']}", None
    return True, "eligible", None


def select_late_review_candidate(
    candidates: list[dict[str, Any]],
    qdir: Path,
    *,
    now: float | None = None,
    min_interval_s: float = MIN_INTERVAL_S,
    commit: bool = False,
) -> dict[str, Any]:
    """Select at most 1 late-stage (P4/P5) candidate for full simulated AI review.

    Returns {'selected': dict|None, 'reused': list, 'skipped': list, 'invoke_model': bool, 'reason': str}.
    """
    t_now = time.time() if now is None else float(now)
    st = _load_state(qdir)
    last_at = float(st.get("last_run_at") or 0.0)
    if last_at > 0 and (t_now - last_at) < float(min_interval_s):
        remain = int(float(min_interval_s) - (t_now - last_at))
        return {
            "selected": None,
            "reused": [],
            "skipped": [{"id": c.get("id"), "reason": f"cooldown_active ({remain}s remaining)"} for c in candidates],
            "invoke_model": False,
            "reason": f"cooldown_active ({remain}s remaining)",
        }

    eligible: list[dict[str, Any]] = []
    reused: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for c in candidates:
        ok, reason, cached = evaluate_eligibility(c, st)
        if ok:
            eligible.append(c)
        elif cached is not None:
            reused.append({"id": c.get("id"), "evidence_digest": c.get("evidence_digest"), "reason": reason, "review": cached})
        else:
            skipped.append({"id": c.get("id"), "reason": reason})

    if not eligible:
        return {
            "selected": None,
            "reused": reused,
            "skipped": skipped,
            "invoke_model": False,
            "reason": "no_qualified_candidate",
        }

    # Pick at most ONE highest-value candidate (P5 before P4, then higher CI lower bound)
    eligible.sort(key=lambda c: (str(c.get("maturity", "")) == "P5", float(c["ci"][0]), str(c.get("id", ""))), reverse=True)
    chosen = eligible[0]
    for extra in eligible[1:]:
        skipped.append({"id": extra.get("id"), "reason": "max_one_per_slot"})

    if commit:
        st["last_run_at"] = t_now
        st["reviewed_digests"][chosen["evidence_digest"]] = {
            "id": chosen.get("id"),
            "evidence_digest": chosen["evidence_digest"],
            "selected_at": t_now,
            "status": "selected",
        }
        st["history"].append({"at": t_now, "id": chosen.get("id"), "evidence_digest": chosen["evidence_digest"]})
        st["history"] = st["history"][-200:]
        _save_state(qdir, st)

    return {
        "selected": chosen,
        "reused": reused,
        "skipped": skipped,
        "invoke_model": True,
        "reason": "selected_one",
    }


def format_late_review_output(findings: list[dict[str, Any]], followup: dict[str, Any] | None = None) -> dict[str, Any]:
    """Enforce concise decision-focused late review output: 1-3 findings + at most 1 actionable follow-up."""
    top_findings = list(findings or [])[:3]
    out_followup = None
    if isinstance(followup, dict):
        # P2-03: drop follow-up test if both outcomes lead to the exact same action
        if_pass = str(followup.get("if_pass") or "").strip()
        if_fail = str(followup.get("if_fail") or "").strip()
        if if_pass and if_fail and if_pass.lower() != if_fail.lower():
            out_followup = {
                "test": str(followup.get("test") or "").strip(),
                "cost": followup.get("cost"),
                "if_pass": if_pass,
                "if_fail": if_fail,
            }
    return {
        "findings": top_findings,
        "followup_test": out_followup,
        "replaces_formal_gate": False,
        "auto_dispatched": False,
    }
