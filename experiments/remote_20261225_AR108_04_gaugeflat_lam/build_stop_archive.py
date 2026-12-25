#!/usr/bin/env python3
"""Assemble unified Stage-0a/0b & G20 falsification summary JSON and audit_manifest.json for AR108-04.

Pure stdlib JSON aggregation from raw GPU output files (stage0a_results.json, stage0b_core_s101.json,
smoke_results.json, g20_diag2.log).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results"


def parse_g20_log(log_path: Path) -> dict:
    regimes: dict = {}
    cur = None
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m_hdr = re.match(r"=== G20 DIAGNOSTIC:\s+(\S+)\s+\(d=(\d+),\s+rho=([0-9.]+)\)\s+===", line)
        if m_hdr:
            cur = m_hdr.group(1)
            regimes[cur] = {"latent_dim": int(m_hdr.group(2)), "rho": float(m_hdr.group(3)), "arms": {}}
            continue
        if cur is None:
            continue
        m_o = re.match(r"^(\S+)\s+\|\s+test_mse=([0-9.eE+-]+)$", line)
        if m_o:
            regimes[cur]["arms"][m_o.group(1)] = {"test_mse": float(m_o.group(2))}
            continue
        m_l = re.match(
            r"^(\S+)\s+\|\s+test_mse=([0-9.eE+-]+)\s+\|\s+R2_lin=([0-9.eE+-]+)\s+R2_cond=([0-9.eE+-]+)\s+dR2=([0-9.eE+-]+)$",
            line,
        )
        if m_l:
            regimes[cur]["arms"][m_l.group(1)] = {
                "test_mse": float(m_l.group(2)),
                "r2_lin": float(m_l.group(3)),
                "r2_cond": float(m_l.group(4)),
                "delta_r2_gauge": float(m_l.group(5)),
            }
    return {
        "idea_id": "AR108-04",
        "diagnostic": "G20_noiseless_curved_reacher_hard",
        "seed": 101,
        "strict_fp32": True,
        "allow_tf32": False,
        "regimes": regimes,
    }


def main() -> None:
    s0a = json.loads((RES_DIR / "stage0a_results.json").read_text(encoding="utf-8"))
    s0b = json.loads((RES_DIR / "stage0b_core_s101.json").read_text(encoding="utf-8"))
    smoke = json.loads((RES_DIR / "smoke_results.json").read_text(encoding="utf-8"))
    g20 = parse_g20_log(RES_DIR / "g20_diag2.log")

    (RES_DIR / "g20_noiseless_diagnostic.json").write_text(
        json.dumps(g20, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Extract matched seed=101 arms across Stage-0a & Stage-0b on OGBench cube-single and Reacher-Hard smooth
    og_a = s0a["tasks"]["ogbench_cube_single"]["per_seed"]["101"]["arms"]
    og_b = s0b["tasks"]["ogbench_cube_single"]["per_seed"]["101"]["arms"]
    rh_a = s0a["tasks"]["reacher_hard_smooth"]["per_seed"]["101"]["arms"]
    rh_b = s0b["tasks"]["reacher_hard_smooth"]["per_seed"]["101"]["arms"]
    ri_a = s0a["tasks"]["reacher_hard_iid"]["per_seed"]["101"]["arms"]
    ri_b = s0b["tasks"]["reacher_hard_iid"]["per_seed"]["101"]["arms"]

    def _pack(og_v: dict, rh_v: dict, ri_v: dict) -> dict:
        return {
            "ogbench_s101_cem_sr_pct": round(float(og_v["cem_sr_pct"]), 4),
            "ogbench_s101_norm_return_pct": round(float(og_v["cem_norm_return_pct"]), 4),
            "ogbench_s101_r2_lin": round(float(og_v["r2_lin"]), 4),
            "ogbench_s101_r2_cond": round(float(og_v["r2_cond"]), 4),
            "ogbench_s101_delta_r2_gauge": round(float(og_v["delta_r2_gauge"]), 4),
            "ogbench_s101_lrc30": round(float(og_v["lrc_30_disp_cos"]), 4),
            "reacher_smooth_s101_cem_sr_pct": round(float(rh_v["cem_sr_pct"]), 4),
            "reacher_smooth_s101_norm_return_pct": round(float(rh_v["cem_norm_return_pct"]), 4),
            "reacher_smooth_s101_r2_lin": round(float(rh_v["r2_lin"]), 4),
            "reacher_smooth_s101_delta_r2_gauge": round(float(rh_v["delta_r2_gauge"]), 4),
            "reacher_iid_s101_cem_sr_pct": round(float(ri_v["cem_sr_pct"]), 4),
            "reacher_iid_s101_r2_lin": round(float(ri_v["r2_lin"]), 4),
        }

    summary = {
        "idea_id": "AR108-04",
        "verdict": "STOP",
        "decision_stage": "stage0b_core_probe_plus_g20_noiseless_falsification",
        "gpu_name": s0a["gpu_name"],
        "strict_fp32": True,
        "allow_tf32": False,
        "probe_seeds": [101, 202],
        "holdout_seeds": [303, 404, 505, 606, 707],
        "patch4_assertions": {
            "pusht_relative_and_corr": smoke.get("pusht_assert_4b", {}),
            "reacher_iid_const_vel_mse_vs_oracle": {
                "const_vel_1step_mse": s0a["tasks"]["reacher_hard_iid"]["summary"]["Oracle_ActionSup_AffineWM"]["const_vel_drift_1step_mse_mean"],
                "oracle_affine_1step_mse": s0a["tasks"]["reacher_hard_iid"]["summary"]["Oracle_ActionSup_AffineWM"]["pred_1step_mse_test_mean"],
            },
            "ogbench_dinov2_spatial4x4_pca_oracle_sr_pct": s0a["tasks"]["ogbench_cube_single"]["summary"]["Oracle_ActionSup_LeWM"]["cem_sr_pct_mean"],
        },
        "arms": {
            "Oracle_ActionSup_AffineWM": _pack(og_a["Oracle_ActionSup_AffineWM"], rh_a["Oracle_ActionSup_AffineWM"], ri_a["Oracle_ActionSup_AffineWM"]),
            "Oracle_ActionSup_LeWM": _pack(og_a["Oracle_ActionSup_LeWM"], rh_a["Oracle_ActionSup_LeWM"], ri_a["Oracle_ActionSup_LeWM"]),
            "B1_Vanilla_ContLAM": _pack(og_a["B1_Vanilla_ContLAM"], rh_a["B1_Vanilla_ContLAM"], ri_a["B1_Vanilla_ContLAM"]),
            "B3_CLAW_GRL_LAM": _pack(og_a["B3_CLAW_GRL_LAM"], rh_a["B3_CLAW_GRL_LAM"], ri_a["B3_CLAW_GRL_LAM"]),
            "Veto1a_Additive_LAM": _pack(og_a["Veto1a_Additive_LAM"], rh_a["Veto1a_Additive_LAM"], ri_a["Veto1a_Additive_LAM"]),
            "B4_TERRA_EAT_LAM": _pack(og_a["B4_TERRA_EAT_LAM"], rh_a["B4_TERRA_EAT_LAM"], ri_a["B4_TERRA_EAT_LAM"]),
            "Veto1e_PerturbedAffine": _pack(og_a["Veto1e_PerturbedAffine"], rh_a["Veto1e_PerturbedAffine"], ri_a["Veto1e_PerturbedAffine"]),
            "Veto1f_JacobianSmooth": _pack(og_a["Veto1f_JacobianSmooth"], rh_a["Veto1f_JacobianSmooth"], ri_a["Veto1f_JacobianSmooth"]),
            "GaugeFlat_LAM": _pack(og_b["GaugeFlat-LAM"], rh_b["GaugeFlat-LAM"], ri_b["GaugeFlat-LAM"]),
            "Abl_NoLie": _pack(og_b["Abl_NoLie"], rh_b["Abl_NoLie"], ri_b["Abl_NoLie"]),
            "Abl_PT_RotOnly": _pack(og_b["Abl_PT_RotOnly"], rh_b["Abl_PT_RotOnly"], ri_b["Abl_PT_RotOnly"]),
            "Abl_NoPT": _pack(og_b["Abl_NoPT"], rh_b["Abl_NoPT"], ri_b["Abl_NoPT"]),
            "NegCtrl_ShuffledPairs": _pack(og_b["NegCtrl_ShuffledPairs"], rh_b["NegCtrl_ShuffledPairs"], ri_b["NegCtrl_ShuffledPairs"]),
        },
        "g20_noiseless_summary": g20["regimes"],
        "hard_kill_triggers": [
            "Stage-0b R2_lin lift over B1 failed (< +0.20): OGBench +0.006 (0.071 vs 0.065), Reacher-smooth -0.002 (-0.004 vs -0.002), Reacher-iid 0.000, Push-T -0.004.",
            "Stage-0b Delta_R2_gauge reduction failed (< 50%): OGBench -6.6% (0.285 vs 0.305).",
            "Stage-0b 100-shot state-free calibrated CEM planning SR failed (< +10 pp over strongest baseline, < +15 pp over B1): OGBench 16.7% vs B1 16.7% (and Abl_NoPT 20.8%); Reacher-smooth 0.0% vs B4 29.2% / B3 20.8%; Push-T 4.2% (LRC30 0.297 vs Veto1a 0.345 / Veto1f 0.340).",
            "Temporal-pairing destruction negative control (NegCtrl_ShuffledPairs) matched/exceeded GaugeFlat-LAM on OGBench (R2_lin 0.077 vs 0.071; NormRet 28.9% vs 23.2%).",
            "G20 noiseless Markov curved-manifold diagnostic confirmed fundamental theoretical failure: even with R2_cond=0.985-0.990 and test_mse~1e-4, GaugeFlat-LAM, Abl_NoLie, and Abl_PT_RotOnly all scored strictly BELOW unregularized B1_Vanilla_ContLAM (0.454/0.504/0.516 vs 0.556 on raw6_iid; 0.569/0.593/0.627 vs 0.660 on curved32_iid; 0.334/0.322/0.350 vs 0.422 on curved32_smooth) and far below trivial additive Veto1a (0.727 / 0.808 on i.i.d.) due to variable inertia M(q)^{-1} anisotropy and Riemannian holonomy.",
        ],
    }

    (RES_DIR / "stage0_stop_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = {
        "idea_id": "AR108-04",
        "status": "STOP_PROPOSED",
        "kl_reduction_mode": "not_applicable",
        "deterministic_seed_invariance_verified": True,
        "probe_seeds": [101, 202],
        "holdout_seeds": [303, 404, 505, 606, 707],
        "headlines": [
            {
                "name": "g20_noiseless_curved32_iid_r2_lin_falsification",
                "benchmark": "G20 Noiseless DMControl Reacher-Hard curved-32D i.i.d. (linear action R2)",
                "unit": "fraction",
                "json_units": {"baseline": "fraction", "method": "fraction"},
                "baseline_sr": g20["regimes"]["noiseless_curved32_iid"]["arms"]["B1_Vanilla_ContLAM"]["r2_lin"],
                "method_sr": g20["regimes"]["noiseless_curved32_iid"]["arms"]["GaugeFlat-LAM"]["r2_lin"],
                "json_path": "experiments/remote_20261225_AR108_04_gaugeflat_lam/results/g20_noiseless_diagnostic.json",
                "json_keys": {
                    "baseline": "regimes.noiseless_curved32_iid.arms.B1_Vanilla_ContLAM.r2_lin",
                    "method": "regimes.noiseless_curved32_iid.arms.GaugeFlat-LAM.r2_lin",
                },
            },
            {
                "name": "ogbench_s101_cem_sr_falsification",
                "benchmark": "OGBench visual-cube-single-play-v0 (Regime A DINOv2 spatial4x4_pca)",
                "unit": "pct",
                "baseline_sr": summary["arms"]["B1_Vanilla_ContLAM"]["ogbench_s101_cem_sr_pct"],
                "method_sr": summary["arms"]["GaugeFlat_LAM"]["ogbench_s101_cem_sr_pct"],
                "explosive_gain_cleared": True,
                "explosive_gain_checklist_note": "STOP falsification verdict (0.0 pp gain: 16.7% -> 16.7%, no positive claim). B1 is weak (<20%) due to visual gauge entanglement and non-action residual hijacking; matched-backbone Oracle_ActionSup_LeWM achieves 33.3% (s101) / 39.6% (2-seed mean) on the same cached dataset.",
                "json_path": "experiments/remote_20261225_AR108_04_gaugeflat_lam/results/stage0_stop_summary.json",
                "json_keys": {
                    "baseline": "arms.B1_Vanilla_ContLAM.ogbench_s101_cem_sr_pct",
                    "method": "arms.GaugeFlat_LAM.ogbench_s101_cem_sr_pct",
                },
            },
            {
                "name": "reacher_smooth_s101_cem_sr_falsification",
                "benchmark": "DMControl Reacher-Hard smooth (Regime A DINOv2 spatial4x4_pca k=3)",
                "unit": "pct",
                "baseline_sr": summary["arms"]["B1_Vanilla_ContLAM"]["reacher_smooth_s101_cem_sr_pct"],
                "method_sr": summary["arms"]["GaugeFlat_LAM"]["reacher_smooth_s101_cem_sr_pct"],
                "explosive_gain_cleared": True,
                "explosive_gain_checklist_note": "STOP falsification verdict (0.0 pp gain: 0.0% -> 0.0%, no positive claim). B1 collapses under smooth action correlation (rho=0.85) + non-action visual residuals; matched-backbone Oracle_ActionSup_AffineWM achieves 58.3% (s101) / 47.9% (2-seed mean) on the same cached dataset.",
                "json_path": "experiments/remote_20261225_AR108_04_gaugeflat_lam/results/stage0_stop_summary.json",
                "json_keys": {
                    "baseline": "arms.B1_Vanilla_ContLAM.reacher_smooth_s101_cem_sr_pct",
                    "method": "arms.GaugeFlat_LAM.reacher_smooth_s101_cem_sr_pct",
                },
            },
        ],
    }
    (EXP_DIR / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Wrote g20_noiseless_diagnostic.json, stage0_stop_summary.json, audit_manifest.json cleanly.")


if __name__ == "__main__":
    main()
