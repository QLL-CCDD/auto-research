#!/usr/bin/env python3
"""Unit & Forensic Integrity Test Suite (U1--U8) for BD-03 / CP-CertCard."""
from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

import numpy as np

from cp_certcard import (
    aci_short_horizon_bound,
    audit_certificate_record,
    censoring_asymptotic_undercoverage,
    clustered_ess_and_pac_bound,
    inv_length_weighted_step_cp,
    minimum_episodes_for_resolution,
    rollout_supremum_split_cp,
    same_split_envelope_fcp,
    split_active_set_fcp,
    split_conformal_quantile,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


class TestCPCertCard(unittest.TestCase):
    def test_u1_finite_sample_resolution_floor(self) -> None:
        # For alpha=0.05, minimum M is ceil(1/0.05) - 1 = 19
        self.assertEqual(minimum_episodes_for_resolution(0.05), 19)
        scores_18 = np.arange(1.0, 19.0)
        self.assertTrue(math.isinf(split_conformal_quantile(scores_18, 0.05)))
        scores_19 = np.arange(1.0, 20.0)
        self.assertEqual(split_conformal_quantile(scores_19, 0.05), 19.0)

    def test_u2_censoring_algebraic_identity(self) -> None:
        rng = np.random.default_rng(42)
        lengths = rng.integers(5, 250, size=500).astype(np.float64)
        psi = rng.uniform(0.0, 1.0, size=500)
        res = censoring_asymptotic_undercoverage(lengths, psi)
        self.assertLess(res["algebraic_diff"], 1e-13)
        # Constant horizon -> zero censoring gap
        res_const = censoring_asymptotic_undercoverage(np.full(100, 50.0), psi[:100])
        self.assertAlmostEqual(res_const["undercoverage_gap_closed_form"], 0.0, places=12)

    def test_u3_clustered_ess_limits(self) -> None:
        r0 = clustered_ess_and_pac_bound(m_episodes=30, horizon_t=100, rho_intra=0.0, alpha=0.05, delta=0.01)
        self.assertAlmostEqual(r0["m_eff"], 3000.0, places=6)
        self.assertAlmostEqual(r0["ess_ratio"], 1.0, places=6)

        r1 = clustered_ess_and_pac_bound(m_episodes=30, horizon_t=100, rho_intra=1.0, alpha=0.05, delta=0.01)
        self.assertAlmostEqual(r1["m_eff"], 30.0, places=6)
        self.assertAlmostEqual(r1["ess_ratio"], 0.01, places=6)
        self.assertGreater(r1["clustered_pac_miscoverage"], r0["naive_beta_pac_miscoverage"] * 2.0)

    def test_u4_aci_short_horizon_vacuity(self) -> None:
        b50 = aci_short_horizon_bound(horizon_t=50, alpha=0.10, step_size_lambda=0.01)
        self.assertTrue(b50["is_vacuous"])
        self.assertAlmostEqual(float(b50["time_avg_miscoverage_upper_bound"]), 1.92, places=6)
        self.assertEqual(int(b50["min_horizon_for_slack_le_alpha"]), 910)

    def test_u5_exact_rollout_and_active_set_exchangeability(self) -> None:
        rng = np.random.default_rng(12345)
        alpha = 0.10
        viol_roll = []
        viol_act = []
        for _ in range(250):
            # Variable-length exchangeable episodes
            lens = rng.integers(15, 60, size=110)
            eps = [rng.standard_normal(int(L)) for L in lens]
            cal_a, cal_b, test = eps[:25], eps[25:55], eps[55:]
            q_r = rollout_supremum_split_cp(cal_a + cal_b, alpha)
            viol_roll.append(float(np.mean([np.max(e) > q_r for e in test])))

            mu_a, sd_a, q_a = split_active_set_fcp(cal_a, cal_b, alpha, t_max=60, min_active=3)
            band_a = mu_a + q_a * sd_a
            viol_act.append(float(np.mean([np.any(e > band_a[:len(e)]) for e in test])))

        self.assertLessEqual(float(np.mean(viol_roll)), alpha + 0.015)
        self.assertLessEqual(float(np.mean(viol_act)), alpha + 0.015)

    def test_u6_same_split_self_capping_undercoverage(self) -> None:
        rng = np.random.default_rng(777)
        alpha = 0.05
        m_cal = 36
        horizon_t = 30
        viols = []
        q_hats_same = []
        q_hats_disjoint = []
        for _ in range(200):
            data = np.abs(rng.standard_normal((m_cal + 100, horizon_t)))
            band, q_h = same_split_envelope_fcp(data[:m_cal], alpha=alpha, env_percentile=99.0)
            q_hats_same.append(q_h)
            viols.append(float(np.mean(np.any(data[m_cal:] > band[None, :], axis=1))))
            b_dis = np.percentile(data[:17], 99.0, axis=0)
            r_dis = np.max(data[17:m_cal] / np.maximum(b_dis[None, :], 1e-8), axis=1)
            q_hats_disjoint.append(split_conformal_quantile(r_dis, alpha))
        # Linear-interpolated 99th percentile at M=36 (index 34.65) self-caps q_same near ~1.17 << disjoint ~1.85+
        self.assertLess(float(np.mean(q_hats_same)), 0.75 * float(np.mean(q_hats_disjoint)))
        self.assertGreater(float(np.mean(viols)), 0.30)  # > 6x nominal 0.05

    def test_u7_auditor_gate_verdicts(self) -> None:
        broken_rec = {
            "arxiv_id": "0000.00001",
            "short_name": "BrokenMock",
            "family": "CBF_SafeControl",
            "calibration_unit": "transition_pooled",
            "reuses_training_data_for_cal": True,
            "step_pooling_under_early_stop": True,
            "extrapolates_step_or_avg_to_episode_safety": True,
            "target_alpha": 0.05,
            "min_reported_cal_episodes": 10,
        }
        rep_b = audit_certificate_record(broken_rec)
        self.assertEqual(rep_b.overall_verdict, "BROKEN_CERTIFICATE")
        self.assertEqual(rep_b.failed, 5)

        valid_rec = {
            "arxiv_id": "0000.00002",
            "short_name": "ValidCertCard",
            "family": "WorldModel_Reachability",
            "calibration_unit": "episode",
            "target_alpha": 0.05,
            "min_reported_cal_episodes": 48,
        }
        rep_v = audit_certificate_record(valid_rec)
        self.assertEqual(rep_v.overall_verdict, "CERTIFIED")
        self.assertEqual(rep_v.passed, 5)

    def test_u8_results_json_integrity_and_no_bom(self) -> None:
        expected = [
            "forensic_18paper_tex_audit.json",
            "cp_certcard_manifest_18papers.json",
            "theory_propositions_verified.json",
            "real_robot_4dataset_audit.json",
            "panda_7dof_3d_mujoco_5seed.json",
        ]
        for fname in expected:
            fpath = RESULTS_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing expected result JSON: {fpath}")
            raw = fpath.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {fpath}")
            parsed = json.loads(raw.decode("utf-8"))
            self.assertIsNotNone(parsed)

        audit = json.loads((RESULTS_DIR / "forensic_18paper_tex_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["num_papers_audited"], 18)
        self.assertEqual(len(audit["papers"]), 18)
        for p in audit["papers"]:
            self.assertIn("verbatim_context", p["tex_evidence"])
            self.assertGreater(len(p["tex_evidence"]["verbatim_context"]), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
