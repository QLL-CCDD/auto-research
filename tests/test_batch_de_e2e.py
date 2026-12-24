#!/usr/bin/env python3
"""Isolated end-to-end & Batch D/E regression tests (P1-03, P1-04, P1-06, P1-07, P2-03, P2-04 + Full E2E)."""
from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "offline_queue"))

import ar_mail  # noqa: E402
import audit_preflight as ap  # noqa: E402
import gpt_bridge_host as gbh  # noqa: E402
import gpu_queue as gq  # noqa: E402
import make_evidence as me  # noqa: E402
import research_batch as rb  # noqa: E402
import staged_review_gate as srg  # noqa: E402
import wait_job_done as wjd  # noqa: E402


@contextlib.contextmanager
def isolated_env(td: str):
    root = Path(td)
    q = root / "q"
    repo = root / "repo"
    q.mkdir(parents=True, exist_ok=True)
    repo.mkdir(parents=True, exist_ok=True)
    assert "offline-queue" not in str(q).lower()
    with mock.patch.object(gq, "QUEUE_DIR", q), \
         mock.patch.object(gq, "REPO_ROOT", repo), \
         mock.patch.object(wjd, "STATE_DIR", q), \
         mock.patch.object(wjd, "REVIEW_QUEUE_FILE", q / "review_queue.json"), \
         mock.patch.object(wjd, "NV_LANES_FILE", q / "nv_lanes.json"), \
         mock.patch.object(wjd, "CACHE_FILE", q / "l40s_queue_cache.json"), \
         mock.patch.object(gbh, "QUEUE_DIR", q), \
         mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_QUEUE_DIR": str(q)}):
        yield root, q, repo


class TestBatchDEAndFullE2E(unittest.TestCase):
    def test_p103_single_source_scope_views_and_digest_invalidation(self):
        scope = {
            "id": "NV12-01",
            "brief": {
                "science_question": "跨接触相位增益失配导致稀疏 RL 收敛退化",
                "loss": "固定增益在刚性接触跳变时失稳",
                "prior": "Prior2025 仅单任务手工调参",
                "gap": "缺跨套件统一接触相位自适应机制",
                "baseline": "3-LR SAC + Live-EMA",
                "falsifier": "调优 SAC 追平 5pp 内即证伪",
                "covered": False,
            },
            "plan": {
                "experiment": "experiments/nv12_01_demo",
                "axis": "success_rate",
                "unit": "fraction",
                "target": 0.12,
                "minimum": 0.05,
                "guard": "overhead <= 10%",
                "split": "holdout 100-149",
                "cost_cap": 10.0,
                "stop": "gap < 0.15",
            },
        }
        v1 = me.render_views_from_scope(scope)
        self.assertIn("3-LR SAC + Live-EMA", v1["idea_card_md"])
        self.assertEqual(v1["comparison_row"]["axis"], "success_rate")
        # Modify baseline/axis once -> all views update & source_digest changes
        scope2 = json.loads(json.dumps(scope))
        scope2["brief"]["baseline"] = "3-LR PPO + Veto-1 Uniform"
        scope2["plan"]["axis"] = "violation_rate"
        v2 = me.render_views_from_scope(scope2)
        self.assertNotEqual(v1["source_digest"], v2["source_digest"])
        self.assertIn("3-LR PPO + Veto-1 Uniform", v2["idea_card_md"])
        self.assertEqual(v2["comparison_row"]["axis"], "violation_rate")

    def test_p104_staged_review_gate_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            q = Path(td)
            # Early high-mean candidate (P2) -> skipped
            early = {"id": "A", "maturity": "P2", "evidence_digest": "d_early", "ci": [0.20, 0.30], "minimum": 0.05,
                     "holdout_verified": True, "replayed_verified": True, "guard_ok": True, "transfer_verified": True}
            # Missing CI / guard failed -> skipped
            no_ci = {"id": "B", "maturity": "P4", "evidence_digest": "d_noci", "ci": None, "minimum": 0.05,
                     "holdout_verified": True, "replayed_verified": True, "guard_ok": True, "transfer_verified": True}
            bad_g = {"id": "C", "maturity": "P4", "evidence_digest": "d_badg", "ci": [0.08, 0.14], "minimum": 0.05,
                     "holdout_verified": True, "replayed_verified": True, "guard_ok": False, "transfer_verified": True}
            res_none = srg.select_late_review_candidate([early, no_ci, bad_g], q, now=10000.0, commit=True)
            self.assertIsNone(res_none["selected"])
            self.assertFalse(res_none["invoke_model"])  # zero model calls when none qualify

            # Two qualified late candidates -> at most ONE selected (P5 prioritized over P4)
            ok1 = {"id": "D1", "maturity": "P4", "evidence_digest": "d_ok1", "ci": [0.08, 0.14], "minimum": 0.05,
                   "holdout_verified": True, "replayed_verified": True, "guard_ok": True, "transfer_verified": True}
            ok2 = {"id": "D2", "maturity": "P5", "evidence_digest": "d_ok2", "ci": [0.07, 0.13], "minimum": 0.05,
                   "holdout_verified": True, "replayed_verified": True, "guard_ok": True, "transfer_verified": True}
            res1 = srg.select_late_review_candidate([ok1, ok2], q, now=10000.0, commit=True)
            self.assertEqual(res1["selected"]["id"], "D2")
            self.assertTrue(res1["invoke_model"])
            self.assertTrue(any(s["id"] == "D1" and s["reason"] == "max_one_per_slot" for s in res1["skipped"]))

            # Within 2 hours (7200s) -> cooldown blocks even qualified candidate
            res_cool = srg.select_late_review_candidate([ok1], q, now=10000.0 + 3600.0, commit=True)
            self.assertIsNone(res_cool["selected"])
            self.assertIn("cooldown", res_cool["reason"])

            # After 2 hours: retitling same reviewed digest D2 is deduplicated (reused, not re-triggered)
            ok2_retitled = dict(ok2, title="Brand New Fancy Title")
            res_dup = srg.select_late_review_candidate([ok2_retitled], q, now=10000.0 + 7500.0, commit=True)
            self.assertIsNone(res_dup["selected"])
            self.assertEqual(len(res_dup["reused"]), 1)

            # P2-03: followup test dropped if both outcomes lead to the exact same action
            fmt_drop = srg.format_late_review_output(
                [{"claim": "c1"}, {"claim": "c2"}, {"claim": "c3"}, {"claim": "c4"}],
                {"test": "extra plot", "cost": 0.5, "if_pass": "WRITE_CANDIDATE", "if_fail": "WRITE_CANDIDATE"},
            )
            self.assertEqual(len(fmt_drop["findings"]), 3)
            self.assertIsNone(fmt_drop["followup_test"])
            fmt_keep = srg.format_late_review_output(
                [{"claim": "c1"}],
                {"test": "20 seeds", "cost": 0.5, "if_pass": "WRITE_CANDIDATE", "if_fail": "STOP"},
            )
            self.assertIsNotNone(fmt_keep["followup_test"])

    def test_p106_same_runtime_handover_requires_replace_and_p107_l40s_remote_layers(self):
        with tempfile.TemporaryDirectory() as td, isolated_env(td) as (root, q, repo):
            # P1-06: same-runtime lane handover MUST require --replace <old_cid> (no silent dual-write!)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.enroll_nv_lane("NV12", "cid_old", "track1"), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(wjd.enroll_nv_lane("NV12", "cid_new", "track1"), 5)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.enroll_nv_lane("NV12", "cid_new", "track1", replace="cid_old"), 0)

            # P1-07: all L40S jumps down -> UNKNOWN, schedulable=False, allow_redispatch_inflight=False
            with mock.patch.object(wjd, "l40s_live_counts", return_value=None):
                h = wjd.probe_l40s_health()
            self.assertEqual(h["status"], "UNKNOWN")
            self.assertFalse(h["schedulable"])
            self.assertFalse(h["allow_redispatch_inflight"])

            # P1-07: Colab CDP online WITHOUT runtime connected -> NOT schedulable; boden executor_ready=False -> NOT schedulable
            cfg = gq.config()
            pool = gq._Pool({"tasks": []}, cfg)
            with mock.patch.object(gq.subprocess, "run", return_value=mock.Mock(
                returncode=0, stdout=json.dumps({"cdp_online": True, "connected": False, "schedulable_idle": True})
            )):
                import run_remote_experiment as rre
                with mock.patch.object(rre, "COLAB_GRABBER_CLI", Path(__file__)):
                    import colab_remote as cr
                    with mock.patch.object(cr, "query_remote_status", return_value={"boden_in_flight_count": 0, "executor_ready": False}):
                        cands = pool.remote_candidates()
            self.assertEqual(cands, [])

    def test_p204_actionable_patrol_fault_injection(self):
        with tempfile.TemporaryDirectory() as td, isolated_env(td) as (root, q, repo):
            now = time.time()
            # Inject: stale unconsumed terminal (>30m), reconcile_needed, duplicate active task, stale capability (>14d)
            d = {"version": 1, "next": 5, "tasks": [
                {"id": "T0001", "status": "done", "lane": "NV12", "topic": "NV12-01", "stage": "probe",
                 "argv_task": "t1", "argv": [], "attempts": 1, "created_at": now - 7200, "started_at": now - 7000,
                 "ended_at": now - 3600, "node": "4090-D", "note": ""},
                {"id": "T0002", "status": "failed", "lane": "NV12", "topic": "NV12-02", "stage": "probe",
                 "argv_task": "t2", "argv": [], "attempts": 1, "created_at": now - 1000, "started_at": now - 900,
                 "ended_at": now - 100, "node": "4090-D", "reconcile_needed": True, "note": "stale local json"},
                {"id": "T0003", "status": "pending", "lane": "NV12", "topic": "NV12-03", "stage": "probe",
                 "argv_task": "dup_t", "argv": [], "attempts": 0, "created_at": now - 100, "started_at": None,
                 "ended_at": None, "node": "", "node_pref": "auto", "note": ""},
                {"id": "T0004", "status": "running", "lane": "NV12", "topic": "NV12-03", "stage": "probe",
                 "argv_task": "dup_t", "argv": [], "attempts": 1, "created_at": now - 200, "started_at": now - 50,
                 "ended_at": None, "node": "4090-D", "node_pref": "auto", "note": ""},
            ]}
            gq._atomic_write(q / gq.STORE, d)
            (q / gq.CAPABILITIES_FILE).write_text(json.dumps({
                "4090-D": {"verified_at": "2025-01-01T00:00:00Z", "packages": ["torch"], "isolated_packages": {}}
            }), encoding="utf-8")
            _, alerts = gq.status_lines()
            joined = "\n".join(alerts)
            self.assertIn("GPUQ_UNCONSUMED_STALE", joined)
            self.assertIn("GPUQ_RECONCILE_NEEDED", joined)
            self.assertIn("GPUQ_DUP_ATTEMPT", joined)
            self.assertIn("GPUQ_CAP_STALE", joined)

    def test_full_isolated_e2e_lifecycle(self):
        """Full path: scope -> preflight(probe) -> Stage-0 -> Tier-1 -> auditor -> optional GPT cross_check -> confirm -> controller -> card -> idea-manager."""
        with tempfile.TemporaryDirectory() as td, isolated_env(td) as (root, q, repo):
            exp = repo / "experiments" / "nv12_01_e2e"
            (exp / "results").mkdir(parents=True)
            (exp / "run.py").write_text("import torch\n", encoding="utf-8")
            (exp / "novelty_audit_log.json").write_text(json.dumps({
                "stage": "ideation", "verdict": "GREEN", "openreview_attribution_clean": True,
                "searchers": [{"name": "s1", "queries": ["q1"]}, {"name": "s2", "queries": ["q2"]}],
                "candidates": [{"id": f"2601.1000{i}", "title": f"P{i}", "overlap": "low"} for i in range(10)],
            }), encoding="utf-8")

            # 1) Enroll roles & lane
            with contextlib.redirect_stdout(io.StringIO()):
                wjd.enroll_nv_lane("NV12", "lane12_cid", "contact")
                wjd.bind_role("auditor", "aud_cid_1", "antigravity")
                wjd.bind_role("controller", "ctrl_cid_1", "antigravity")

            # 2) Scope & single-source view rendering
            scope_p = exp / "scope.json"
            scope = {
                "id": "NV12-01",
                "brief": {"loss": "slip loss", "prior": "P25", "gap": "contact phase", "baseline": "3-LR SAC",
                          "falsifier": "if delta<5pp stop", "covered": False},
                "plan": {"experiment": "experiments/nv12_01_e2e", "axis": "success_rate", "unit": "fraction",
                         "target": 0.12, "minimum": 0.05, "guard": "overhead<=10%", "split": "holdout 100-149",
                         "cost_cap": 10.0, "stop": "gap<0.15"},
            }
            scope_p.write_text(json.dumps(scope), encoding="utf-8")
            views = me.render_views_from_scope(scope)
            self.assertIn("NV12-01", views["idea_card_md"])

            # 3) Stage-aware preflight: probe passes without manifest; confirm blocks without manifest
            self.assertFalse(any("audit_manifest.json" in e for e in ap.audit_dir(exp, strict=True, stage="probe").errors))
            self.assertTrue(any("audit_manifest.json" in e for e in ap.audit_dir(exp, strict=True, stage="confirm").errors))

            # 4) Stage-0 probe & Tier-1 receipts -> make_evidence build (auditor)
            probe_p = exp / "results" / "stage0_probe.json"
            probe_p.write_text(json.dumps({"probe_receipt": {
                "inputs": {"oracle_or_nominal_sr": 0.85, "baseline_srs": {"sac": 0.45, "ema": 0.40},
                           "probe_seeds": [0, 1, 2], "tier1_holdout_seeds": [100, 101, 102],
                           "probe_state_ids": ["p0", "p1", "p2"], "holdout_state_ids": ["h0", "h1", "h2"]},
                "ours_sr": 0.58, "ablation_sr": 0.48, "duel_passed": True, "source": "results/stage0_probe.json", "cost": 0.4,
            }}), encoding="utf-8")
            pilot_p = exp / "results" / "tier1.json"
            pilot_p.write_text(json.dumps({"passed": True, "source": "results/tier1.json", "cost": 2.0, "confirm_cost_cap": 4.0}), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_b1 = me.main(["build", "--id", "NV12-01", "--version-tag", "v1", "--lane", "NV12",
                                 "--out-dir", str(exp / "review"), "--scope", str(scope_p),
                                 "--probe", str(probe_p), "--pilot", str(pilot_p), "--queue-dir", str(q)])
            self.assertEqual(rc_b1, 0, buf.getvalue())
            ver1 = [l.split("=", 1)[1].strip() for l in buf.getvalue().splitlines() if l.startswith("version=")][0]
            rev_dir1 = exp / "review" / ver1[:12]

            # 5) Auditor enqueue -> resolve with lock check -> outbox notify -> NV12 receives PASS
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.manage_review_queue("enqueue", idea_id="NV12-01", role="auditor",
                                                         sender_cid="lane12_cid", sender_lane="NV12",
                                                         exp_dir=str(rev_dir1), note="evidence.json", version=ver1), 0)
                self.assertEqual(wjd.manage_review_queue("resolve", idea_id="NV12-01", role="auditor",
                                                         version=ver1, verdict="PASS", resolver_cid="aud_cid_1",
                                                         note="clean pilot", notify=True), 0)
            self.assertTrue(any("PASS" in m["subject"] for m in ar_mail.inbox("NV12", qdir=q)))

            # 6) Optional GPT cross_check (read-only sandbox, host writes reply & mails back)
            (q / gbh.CONFIG_FILE).write_text(json.dumps({"enabled": True, "repo": str(repo), "workdir": str(root)}), encoding="utf-8")
            req_cc = exp / "gpt" / "NV12-01-cc1" / "request.md"
            req_cc.parent.mkdir(parents=True)
            req_cc.write_text(
                "---\nid: NV12-01-cc1\nkind: cross_check\ntopic: NV12-01\nfrom: NV12\n"
                "evidence: [\"experiments/nv12_01_e2e/results/stage0_probe.json#probe_receipt\"]\nbudget_gpuh: 0\n---\n核查种子互斥。\n",
                encoding="utf-8",
            )
            ar_mail.send("NV12", "gpt", "[GPT委托][cross_check] NV12-01 复核", refs=[str(req_cc)], push=False, qdir=q)
            captured_cc_argv = []
            def fake_cc_popen(argv, **kw):
                captured_cc_argv.append(list(argv))
                lm = Path(argv[argv.index("--output-last-message") + 1])
                lm.write_text(json.dumps({"id": "NV12-01-cc1", "verdict": "OK",
                                          "summary": "seeds verified disjoint", "findings": [], "gpuh": 0.0}), encoding="utf-8")
                class _DoneProc:
                    pid = 9999
                    def wait(self, timeout=None):
                        return 0
                    def poll(self):
                        return 0
                    def kill(self):
                        pass
                return _DoneProc()
            def spawn_inproc(mid):
                with mock.patch.object(gbh.subprocess, "Popen", side_effect=fake_cc_popen), \
                     mock.patch.object(gbh, "resolve_codex", return_value="codex.exe"):
                    gbh.main(["run", "--mail", mid])
                return 9999
            gbh.tick(spawn=spawn_inproc)
            self.assertEqual(len(captured_cc_argv), 1)
            sb_i = captured_cc_argv[0].index("--sandbox")
            self.assertEqual(captured_cc_argv[0][sb_i + 1], "read-only")
            self.assertTrue((req_cc.parent / "reply.json").is_file())

            # 7) Tier-2 confirm result + audit_manifest.json -> build evidence_result.json -> controller checks.json -> decide WRITE_CANDIDATE -> idea-manager receives card
            (exp / "audit_manifest.json").write_text(json.dumps({
                "idea_id": "NV12-01", "kl_reduction_mode": "sum", "deterministic_seed_invariance_verified": True,
                "headlines": [{"name": "sr_gain", "value": 0.11}],
            }), encoding="utf-8")
            res_p = exp / "results" / "tier2.json"
            res_p.write_text(json.dumps({
                "headline": "sr_gain", "source": "results/tier2.json", "estimate": 0.11,
                "ci": [0.06, 0.16], "worst": "peg_hard_0.06", "guard_ok": True, "cost": 3.2,
            }), encoding="utf-8")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_b2 = me.main(["build", "--id", "NV12-01", "--version-tag", "v1", "--lane", "NV12",
                                 "--out-dir", str(exp / "review"), "--scope", str(scope_p),
                                 "--probe", str(probe_p), "--pilot", str(pilot_p), "--result", str(res_p),
                                 "--repo-root", str(repo), "--advisory", str(req_cc.parent / "reply.json"),
                                 "--queue-dir", str(q)])
            self.assertEqual(rc_b2, 0, buf2.getvalue())
            ver2 = [l.split("=", 1)[1].strip() for l in buf2.getvalue().splitlines() if l.startswith("version=")][0]
            rev_dir2 = exp / "review" / ver2[:12]

            checks = {
                "evidence_version": ver2, "reviewer": "ctrl_cid_1",
                "independent": True, "fair": True, "replayed": True, "novel": True, "holdout": True,
                "objection": "only 2 3D suites verified", "report": "holdout gain +11pp CI [6,16]pp, guard ok",
            }
            (rev_dir2 / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.manage_review_queue("enqueue", idea_id="NV12-01", role="controller",
                                                         sender_cid="lane12_cid", sender_lane="NV12",
                                                         exp_dir=str(rev_dir2), note="evidence_result.json", version=ver2), 0)
                self.assertEqual(wjd.manage_review_queue("resolve", idea_id="NV12-01", role="controller",
                                                         version=ver2, verdict="PASS", resolver_cid="ctrl_cid_1",
                                                         note="controller verified", notify=True), 0)

            ev2 = json.loads((rev_dir2 / "evidence_result.json").read_text(encoding="utf-8"))
            card = me.decide_card(ev2, checks, advisory_evidence=ev2.get("advisory_evidence"))
            self.assertEqual(card["decision"], "WRITE_CANDIDATE")
            self.assertFalse(card["write_authorized"])
            self.assertIn("最强反例", card["decision_line"])

            # Deliver card summary to idea-manager
            ar_mail.send("NV12", "idea-manager", f"交卡 NV12-01 {card['decision']}", card["decision_line"],
                         refs=[str(rev_dir2 / "evidence_result.json")], push=False, qdir=q)
            im_inbox = ar_mail.inbox("idea-manager", qdir=q)
            self.assertEqual(len(im_inbox), 1)
            self.assertIn("WRITE_CANDIDATE", im_inbox[0]["subject"])


if __name__ == "__main__":
    unittest.main()
