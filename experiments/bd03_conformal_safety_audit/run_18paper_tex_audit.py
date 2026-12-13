#!/usr/bin/env python3
"""0-GPU Programmatic Source-Level Forensic Audit of 18 Conformal Safe Control &
Embodied Runtime Monitoring Frameworks (2025.03 -- 2026.12).

100% programmatic verification against official arXiv API metadata (`arxiv_api_verified_18papers.xml`)
and official downloaded arXiv LaTeX sources (`data/arxiv_tex/<id>/*.tex`).
Every single paper's verbatim LaTeX evidence snippet is extracted directly by regex at runtime;
missing any regex match raises an immediate AssertionError.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any
import xml.etree.ElementTree as ET

from cp_certcard import audit_certificate_record

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TEX_ROOT = DATA_DIR / "arxiv_tex"
XML_PATH = DATA_DIR / "arxiv_api_verified_18papers.xml"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


PAPER_SPECS: list[dict[str, Any]] = [
    # Family I: Conformal CBF & Safe Feedback Control (6 papers)
    {
        "arxiv_id": "2503.17395",
        "short_name": "CP-NCBF",
        "family": "CBF_SafeControl",
        "venue_year": "arXiv 2025.03",
        "evidence_regex": r"sample\s+\$N\$\s+i\.i\.d\.\s+samples\s+from\s+\$\\mathcal\{X\}\$",
        "calibration_unit": "state_iid_grid",
        "iterative_retrain_without_fresh_cal_split": True,
        "assumes_fixed_horizon_no_censoring": True,
        "unadjusted_closed_loop_policy_shift": True,
        "target_alpha": 0.001,
        "delta_pac": 0.001,
        "min_reported_cal_episodes": None,
        "forensic_note": "Samples N static state points on X (not closed-loop trajectories), iteratively retrains NCBF against q_hat, and claims 99.9% trajectory safety without closed-loop policy-shift recalibration.",
    },
    {
        "arxiv_id": "2607.00424",
        "short_name": "Robust-OSCTC-CP",
        "family": "CBF_SafeControl",
        "venue_year": "arXiv 2026.07",
        "evidence_regex": r"sliding-window\s+conformal\s+prediction",
        "calibration_unit": "sliding_window",
        "step_pooling_under_early_stop": True,
        "extrapolates_step_or_avg_to_episode_safety": True,
        "target_alpha": 0.10,
        "min_reported_cal_episodes": None,
        "forensic_note": "Applies sliding-window CP over autocorrelated 1 kHz disturbance derivatives on a 7-DoF Franka FR3 and directly extrapolates single-step 1-alpha coverage to continuous forward invariance (Theorem 1).",
    },
    {
        "arxiv_id": "2609.23280",
        "short_name": "ACQ-CBF-MPC",
        "family": "CBF_SafeControl",
        "venue_year": "arXiv 2026.09",
        "evidence_regex": r"time-lagged\s+conformal\s+score\s+computation",
        "calibration_unit": "transition_pooled",
        "step_pooling_under_early_stop": True,
        "extrapolates_step_or_avg_to_episode_safety": True,
        "uses_short_horizon_aci": True,
        "typical_episode_steps": 100,
        "aci_step_size": 0.01,
        "target_alpha": 0.10,
        "forensic_note": "Initializes conformal quantile at 0, aggregates multi-step overlapping MPC errors S_{k-1+tau|k-1} into a single score pool, and equates per-step ACP updates with closed-loop DT-CBF safety.",
    },
    {
        "arxiv_id": "2608.13819",
        "short_name": "PO-CBVF-CP",
        "family": "CBF_SafeControl",
        "venue_year": "arXiv 2026.08",
        "evidence_regex": r"S\^\{\(j\)\}\s*:=\s*\\max_\{k=0,\\dots,N\}",
        "calibration_unit": "episode",
        "assumes_fixed_horizon_no_censoring": True,
        "unadjusted_closed_loop_policy_shift": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 100,
        "forensic_note": "Properly uses rollout-supremum score max_k ||eps_k^(j)|| across M rollouts, but assumes offline calibration and online CBVF-QP filtered deployment share an identical closed-loop distribution on a fixed uncensored grid.",
    },
    {
        "arxiv_id": "2610.05542",
        "short_name": "Neural-Barriers",
        "family": "CBF_SafeControl",
        "venue_year": "arXiv 2026.10",
        "evidence_regex": r"weighted\s+conformal\s+prediction\s+\(WCP\)",
        "calibration_unit": "transition_pooled",
        "step_pooling_under_early_stop": True,
        "extrapolates_step_or_avg_to_episode_safety": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": None,
        "forensic_note": "Calibrates step-level 100 Hz KNODE residual pairs via online WCP and claims all-time safety without accounting for multi-step horizon multiplicity or stopping-time censoring.",
    },
    {
        "arxiv_id": "2606.15366",
        "short_name": "Iter-CP-CBF",
        "family": "CBF_SafeControl",
        "venue_year": "L4DC / arXiv 2026.06",
        "evidence_regex": r"Bounding\s+Policy-Induced\s+Distribution\s+Shifts",
        "calibration_unit": "episode",
        "assumes_fixed_horizon_no_censoring": True,
        "target_alpha": 0.10,
        "delta_pac": 0.05,
        "min_reported_cal_episodes": 200,
        "forensic_note": "Positive methodological benchmark: explicitly proves baseline CBF-QP breaks CP exchangeability and restores PAC episode certificates via episodic sensitivity shift budgets (conditional on fixed horizon T and fresh episodic rollouts).",
    },

    # Family II: World-Model, Reachability & Diffusion Conformal Shields (5 papers)
    {
        "arxiv_id": "2603.12220",
        "short_name": "CDDR",
        "family": "WorldModel_Reachability",
        "venue_year": "arXiv 2026.03",
        "evidence_regex": r"number\s+of\s+calibration\s+trajectories\s+does\s+not\s+depend\s+on\s+the\s+horizon",
        "calibration_unit": "episode",
        "assumes_fixed_horizon_no_censoring": True,
        "target_alpha": 0.05,
        "delta_pac": 0.05,
        "min_reported_cal_episodes": 100,
        "forensic_note": "Positive open-loop reachability benchmark: clean train/cal split and exact Beta PAC trajectory score (T=5 steps), conditional on fixed open-loop/non-adaptive query dynamics without multi-candidate MPC selection.",
    },
    {
        "arxiv_id": "2604.06058",
        "short_name": "SI-OCP",
        "family": "WorldModel_Reachability",
        "venue_year": "arXiv 2026.04",
        "evidence_regex": r"long-run\s+probability\s+of\s+safety\s+still\s+converges\s+to\s+\$1-\\alpha\$",
        "calibration_unit": "online_step",
        "guarantees_only_selective_or_asymptotic": False,
        "extrapolates_step_or_avg_to_episode_safety": True,
        "uses_short_horizon_aci": True,
        "typical_episode_steps": 150,
        "aci_step_size": 0.01,
        "target_alpha": 0.10,
        "forensic_note": "Provides only asymptotic long-run time-average frequency convergence (T -> inf), which neither bounds finite-episode slack nor guarantees irreversible episode survival.",
    },
    {
        "arxiv_id": "2606.15594",
        "short_name": "SLS2-PixelsToProofs",
        "family": "WorldModel_Reachability",
        "venue_year": "arXiv 2026.06",
        "evidence_regex": r"constructed\s+using\s+the\s+same\s+expert\s+rollouts\s+used\s+to\s+train\s+the\s+models",
        "calibration_unit": "transition_pooled",
        "reuses_training_data_for_cal": True,
        "step_pooling_under_early_stop": True,
        "unadjusted_multi_candidate_or_replanning": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": None,
        "forensic_note": "Flattens trajectories into latent transitions, explicitly reuses the model's own expert training rollouts as D_cal, and deploys inside receding-horizon gradient-optimized MPC.",
    },
    {
        "arxiv_id": "2609.34300",
        "short_name": "WhenWorldModelsLie",
        "family": "WorldModel_Reachability",
        "venue_year": "arXiv 2026.09",
        "evidence_regex": r"\\frac\{1\}\{T\}\\sum_\{t=1\}\^T\s*\\mathbf\{1\}\[e_t\s*>\s*\\bar\{q\}_t\]",
        "calibration_unit": "online_step",
        "extrapolates_step_or_avg_to_episode_safety": True,
        "uses_short_horizon_aci": True,
        "typical_episode_steps": 75,
        "aci_step_size": 0.01,
        "target_alpha": 0.10,
        "forensic_note": "Theorem 1 bounds only within-episode time-average error <= alpha + alpha_traj + r_T; on short manipulation horizons r_T is vacuous (>1), and 10% missed steps still cause irreversible collision.",
    },
    {
        "arxiv_id": "2611.29609",
        "short_name": "JEPA-Shield",
        "family": "WorldModel_Reachability",
        "venue_year": "arXiv 2026.11",
        "evidence_regex": r"executing\s+the\s+returned\s+sequence\s+without\s+replanning",
        "calibration_unit": "episode",
        "assumes_fixed_horizon_no_censoring": True,
        "theorem_open_loop_deployed_closed_loop": True,
        "target_alpha": 0.10,
        "min_reported_cal_episodes": 500,
        "forensic_note": "Proposition 2 carefully restricts safety to open-loop execution of a single sequence without replanning, whereas closed-loop deployment screens N_s DIAL-MPC diffusion samples every planning cycle.",
    },

    # Family III: VLA & Imitation Policy Conformal Runtime Monitors / Shields (7 papers)
    {
        "arxiv_id": "2503.08558",
        "short_name": "FAIL-Detect",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "RSS 2025",
        "evidence_regex": r"split\s+the\s+set\s+of\s+calibration\s+scores\s+\$\\mathcal\{D\}_\{cal\}\$\s+into\s+two\s+disjoint\s+parts",
        "calibration_unit": "episode",
        "assumes_fixed_horizon_no_censoring": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 25,
        "forensic_note": "Properly splits D_cal into disjoint D_{cal,A} (envelope) and D_{cal,B} (quantile) on fixed-length rollouts, though half-splitting ~20-50 real-robot successes leaves N_2 near or below the alpha=0.05 resolution floor.",
    },
    {
        "arxiv_id": "2605.30834",
        "short_name": "Hide-and-Seek",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "NeurIPS 2026",
        "evidence_regex": r"padded\s+to\s+a\s+common\s+length\s+\$T\$\s+by\s+repeating\s+the\s+final\s+score",
        "calibration_unit": "episode",
        "pads_variable_length_with_final_score": True,
        "deploys_calibrated_band_on_unseen_tasks": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 30,
        "forensic_note": "Pads variable-length successful VLA trajectories to T by repeating the terminal score (compressing late-horizon spread and over-flagging slow valid completions) and deploys seen-task thresholds zero-shot on unseen tasks.",
    },
    {
        "arxiv_id": "2606.08508",
        "short_name": "ActProbe",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "arXiv 2026.06",
        "evidence_regex": r"q_\{\\lceil\(n\+1\)\(1-\\alpha\)\\rceil/n\}",
        "calibration_unit": "episode",
        "deploys_calibrated_band_on_unseen_tasks": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 20,
        "forensic_note": "Applies constant episode-max split conformal threshold on successful validation rollouts; transfers fixed thresholds zero-shot to unseen tasks where exchangeability fails.",
    },
    {
        "arxiv_id": "2606.23085",
        "short_name": "Foresight",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "arXiv 2026.06",
        "evidence_regex": r"operating\s+\$\\alpha\$\s+is\s+selected\s+per\s+method\s+and\s+benchmark\s+by\s+maximizing\s+balanced\s+accuracy",
        "calibration_unit": "episode",
        "post_hoc_alpha_tuning": True,
        "assumes_fixed_horizon_no_censoring": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 30,
        "forensic_note": "Sweeps nominal significance alpha across {0.02, ..., 0.80, 0.90} to maximize 3-fold Balanced Accuracy, turning a statistical false-alarm guarantee into an unconstrained decision threshold hyperparameter.",
    },
    {
        "arxiv_id": "2611.08425",
        "short_name": "VLA-Tug",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "arXiv 2026.11",
        "evidence_regex": r"calibration\s+part\s+has\s+only\s+12\s+to\s+14\s+successes",
        "calibration_unit": "episode",
        "deploys_calibrated_band_on_unseen_tasks": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 12,
        "forensic_note": "Transparently adopts episode-level LTT/Max-CP, directly exposing the finite-sample resolution wall on real hardware: with M_succ=12..14, alpha=0.05 is unattainable (min FPR ~8%) and LTT certifies empty sets.",
    },
    {
        "arxiv_id": "2612.09158",
        "short_name": "SEER",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "arXiv 2026.12",
        "evidence_regex": r"99th\s+percentile\s+of\s+the\s+deviation\s+at\s+each\s+horizon\s+step\s+on\s+the\s+remaining\s+36\s+episodes",
        "calibration_unit": "episode",
        "same_split_envelope_self_cap": True,
        "unadjusted_multi_candidate_or_replanning": True,
        "target_alpha": 0.05,
        "min_reported_cal_episodes": 36,
        "forensic_note": "Theory assumes deterministic prior profile b(t), but implementation fits 99th-percentile b(t) AND conformal ratio quantile q_hat on the identical 36 episodes (self-capping q_hat) while resampling chunks online.",
    },
    {
        "arxiv_id": "2612.10763",
        "short_name": "OCS",
        "family": "VLA_RuntimeMonitor",
        "venue_year": "arXiv 2026.12",
        "evidence_regex": r"realized\s+average\s+safety\s+cost\s+among\s+executed\s+task\s+actions",
        "calibration_unit": "online_step",
        "guarantees_only_selective_or_asymptotic": True,
        "extrapolates_step_or_avg_to_episode_safety": False,
        "assumes_fixed_horizon_no_censoring": False,
        "target_alpha": 0.025,
        "min_reported_cal_episodes": 200,
        "forensic_note": "Cleanly bounds cumulative selective risk averaged across N^act executed steps via online conformal abstention, though step-average selective risk permits concentrated early-episode collisions.",
    },
]


def load_arxiv_xml_metadata() -> dict[str, dict[str, Any]]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(XML_PATH.read_bytes())
    meta: dict[str, dict[str, Any]] = {}
    for entry in root.findall("atom:entry", ns):
        raw_id = entry.find("atom:id", ns).text.strip().split("/abs/")[-1]
        base_id = re.sub(r"v\d+$", "", raw_id)
        title = " ".join(entry.find("atom:title", ns).text.split())
        published = entry.find("atom:published", ns).text.strip()[:10]
        authors = [a.find("atom:name", ns).text.strip() for a in entry.findall("atom:author", ns)]
        meta[base_id] = {
            "versioned_id": raw_id,
            "title": title,
            "published": published,
            "authors": authors,
        }
    return meta


def extract_verbatim_tex_evidence(arxiv_id: str, pattern: str) -> dict[str, Any]:
    pdir = TEX_ROOT / arxiv_id.replace(".", "_")
    if not pdir.exists():
        raise FileNotFoundError(f"Missing staged LaTeX directory: {pdir}")
    rx = re.compile(pattern, re.IGNORECASE | re.DOTALL)
    for tex_path in sorted(pdir.rglob("*.tex")):
        raw = tex_path.read_text(encoding="utf-8", errors="ignore")
        compact = " ".join(raw.split())
        m = rx.search(compact)
        if m:
            s = max(0, m.start() - 90)
            e = min(len(compact), m.end() + 150)
            return {
                "matched_file": str(tex_path.relative_to(pdir)).replace("\\", "/"),
                "char_offset": int(m.start()),
                "matched_phrase": m.group(0)[:180],
                "verbatim_context": compact[s:e],
            }
    raise AssertionError(f"Regex failed to match any .tex file for {arxiv_id}: {pattern}")


def main() -> int:
    t0 = time.perf_counter()
    xml_meta = load_arxiv_xml_metadata()
    assert len(PAPER_SPECS) == 18, f"Expected 18 papers, got {len(PAPER_SPECS)}"

    audited_records: list[dict[str, Any]] = []
    gate_fail_counts = {
        "G1_EpisodeExchangeability": 0,
        "G2_SplitAndAlphaIntegrity": 0,
        "G3_CensoringAndHorizonAlignment": 0,
        "G4_ClosedLoopAndSelectionValidity": 0,
        "G5_FiniteSampleResolution": 0,
    }
    gate_pass_counts = {k: 0 for k in gate_fail_counts}
    verdict_counts: dict[str, int] = {}
    family_summary: dict[str, dict[str, int]] = {}

    for spec in PAPER_SPECS:
        aid = spec["arxiv_id"]
        assert aid in xml_meta, f"Paper {aid} missing from verified arXiv API XML"
        ev = extract_verbatim_tex_evidence(aid, spec["evidence_regex"])
        rep = audit_certificate_record(spec)

        verdict_counts[rep.overall_verdict] = verdict_counts.get(rep.overall_verdict, 0) + 1
        fam = spec["family"]
        family_summary.setdefault(fam, {"total": 0, "BROKEN_CERTIFICATE": 0, "PARTIAL_CONDITIONAL": 0, "CERTIFIED_CONDITIONAL": 0, "CERTIFIED": 0})
        family_summary[fam]["total"] += 1
        family_summary[fam][rep.overall_verdict] = family_summary[fam].get(rep.overall_verdict, 0) + 1

        for g in rep.gates:
            if g.status == "FAIL":
                gate_fail_counts[g.gate] += 1
            elif g.status == "PASS":
                gate_pass_counts[g.gate] += 1

        audited_records.append({
            "arxiv_id": aid,
            "versioned_id": xml_meta[aid]["versioned_id"],
            "short_name": spec["short_name"],
            "family": fam,
            "venue_year": spec["venue_year"],
            "published_date": xml_meta[aid]["published"],
            "title": xml_meta[aid]["title"],
            "first_author": xml_meta[aid]["authors"][0],
            "num_authors": len(xml_meta[aid]["authors"]),
            "tex_evidence": ev,
            "forensic_note": spec["forensic_note"],
            "certcard_report": rep.to_dict(),
        })

    elapsed = time.perf_counter() - t0

    manifest_path = OUT_DIR / "cp_certcard_manifest_18papers.json"
    manifest_tmp = manifest_path.with_suffix(".tmp")
    manifest_tmp.write_text(json.dumps(PAPER_SPECS, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_tmp.replace(manifest_path)

    audit_payload = {
        "audit_id": "BD-03_18PAPER_TEX_FORENSIC_AUDIT",
        "num_papers_audited": len(audited_records),
        "date_range": "2025-03 to 2026-12",
        "gpu_seconds": 0.0,
        "cpu_elapsed_seconds": round(elapsed, 4),
        "verdict_distribution": verdict_counts,
        "gate_fail_counts": gate_fail_counts,
        "gate_pass_counts": gate_pass_counts,
        "family_breakdown": family_summary,
        "papers": audited_records,
    }
    out_path = OUT_DIR / "forensic_18paper_tex_audit.json"
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)

    print(f"[OK] 18/18 official arXiv .tex sources verified in {elapsed:.3f}s -> {out_path}")
    print("  Verdict distribution:", verdict_counts)
    print("  Gate FAIL counts:", gate_fail_counts)
    print("  Gate PASS counts:", gate_pass_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
