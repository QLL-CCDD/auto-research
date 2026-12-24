#!/usr/bin/env python3
"""Isolated regression suite for Batch B (P0-02, P0-03, P0-04, P0-05, P0-06) + P1-02/P1-05."""
from __future__ import annotations

import contextlib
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
import gpu_queue as gq  # noqa: E402
import make_evidence as me  # noqa: E402
import research_batch as rb  # noqa: E402
import run_remote_experiment as rre  # noqa: E402
import wait_job_done as wjd  # noqa: E402


@contextlib.contextmanager
def isolated_queue(td: str):
    q = Path(td) / "q"
    q.mkdir(parents=True, exist_ok=True)
    # Guard: assert never pointing at production offline-queue
    assert "offline-queue" not in str(q).lower()
    with mock.patch.object(gq, "QUEUE_DIR", q), \
         mock.patch.object(wjd, "STATE_DIR", q), \
         mock.patch.object(wjd, "REVIEW_QUEUE_FILE", q / "review_queue.json"), \
         mock.patch.object(wjd, "NV_LANES_FILE", q / "nv_lanes.json"), \
         mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_QUEUE_DIR": str(q)}):
        yield q


def _base_scope(exp_rel="experiments/demo_b"):
    brief = {
        "loss": "contact slip under sparse reward causes 22pp drop",
        "prior": "PriorWork (ICML 2025) uses fixed gain without contact-phase adaptation",
        "gap": "No method isolates contact-transition gain scheduling across 3D tasks",
        "baseline": "3-LR tuned SAC + Live-EMA Veto-1 baseline",
        "falsifier": "If tuned SAC matches within 5pp or ablation equals ours, stop",
        "covered": False,
    }
    plan = {
        "experiment": exp_rel,
        "axis": "success_rate",
        "unit": "fraction",
        "target": 0.12,
        "minimum": 0.05,
        "guard": "zero t0 leakage and runtime overhead <= 10%",
        "split": "holdout seeds 100-149 disjoint from probe seeds 0-4",
        "cost_cap": 10.0,
        "stop": "stop if gate0 gap < 0.15 or duel < 0.05",
    }
    return brief, plan


def _base_probe_inputs():
    return {
        "oracle_or_nominal_sr": 0.85,
        "baseline_srs": {"sac_3lr": 0.45, "veto1_ema": 0.40},
        "probe_seeds": [0, 1, 2],
        "tier1_holdout_seeds": [100, 101, 102],
        "probe_state_ids": ["p_s0", "p_s1", "p_s2"],
        "holdout_state_ids": ["h_s100", "h_s101", "h_s102"],
    }


class TestP002CapabilitiesAndRegistration(unittest.TestCase):
    def test_4090a_isolated_selects_4090d_and_explicit_a_rejected(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td):
            # 4090-A has metaworld isolated by default; 4090-D is healthy
            gm = {
                "4090-A": {"state": "online", "ok": True, "util": 0, "used": 200, "free": 22000, "active": []},
                "4090-D": {"state": "online", "ok": True, "util": 0, "used": 200, "free": 22000, "active": []},
            }
            # Explicit submit to 4090-A with --needs metaworld must fail with explicit isolation reason
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = gq.main(["submit", "--lane", "NV12", "--topic", "NV12-01", "--node", "4090-A",
                              "--needs", "metaworld", "--no-check", "--",
                              "--dir", "experiments/x", "--script", "experiments/x/run.py",
                              "--task", "t1", "--remote-json", "out.json"])
            self.assertEqual(rc, 2)
            self.assertIn("isolated=", err_buf.getvalue())

            # Auto submit picks 4090-D (skipping isolated 4090-A and busy l40s)
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = gq.main(["submit", "--lane", "NV12", "--topic", "NV12-01", "--node", "auto",
                               "--needs", "metaworld", "--no-check", "--",
                               "--dir", "experiments/x", "--script", "experiments/x/run.py",
                               "--task", "t2", "--remote-json", "out2.json"])
            self.assertEqual(rc2, 0)
            cfg = gq.config()
            d = gq.load()
            with mock.patch.object(gq, "_gpu_overview", return_value=gm):
                pool = gq._Pool(d, cfg)
                pool._l40s = False
                picked = pool.pick(d["tasks"][0], d)
            self.assertEqual(picked, "4090-D")

    def test_same_node_locked_never_switches_and_remote_fallback_scans_second_node(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td):
            gm = {
                "4090-A": {"state": "online", "ok": True, "util": 0, "used": 200, "free": 22000, "active": []},
                "4090-D": {"state": "online", "ok": True, "util": 0, "used": 200, "free": 22000, "active": []},
            }
            # Task T0001 on 4090-A (torch only); Task T0002 locked same_node_as=T0001 needing metaworld -> MUST return None (blocked), not switch to 4090-D
            d = {"version": 1, "next": 3, "tasks": [
                {"id": "T0001", "status": "done", "node": "4090-A", "vram_mib": 4000, "share_ok": True, "needs": ["torch"]},
                {"id": "T0002", "status": "pending", "node": "", "node_pref": "auto", "same_node_as": "T0001",
                 "vram_mib": 4000, "share_ok": True, "needs": ["metaworld"]},
            ]}
            cfg = gq.config()
            with mock.patch.object(gq, "_gpu_overview", return_value=gm):
                pool = gq._Pool(d, cfg)
                pool._l40s = False
                self.assertIsNone(pool.pick(d["tasks"][1], d))

            # Remote fallback: colab online (lacks metaworld), boden-4090d available (has metaworld) -> must pick boden-4090d!
            t_rem = {"id": "T0003", "status": "pending", "node": "", "node_pref": "auto", "same_node_as": "",
                     "vram_mib": 4000, "share_ok": False, "needs": ["metaworld"]}
            with mock.patch.object(gq, "_gpu_overview", return_value={}):
                pool = gq._Pool({"tasks": []}, cfg)
                pool._l40s = False
                pool._remote = {"colab": True, "boden": 0, "g1": True}
                self.assertEqual(pool.pick(t_rem, {"tasks": []}), "boden-4090d")

    def test_timing_exclusive_cannot_share_and_pre_registration_failure_blocks_launch(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td):
            gm = {"4090-D": {"state": "online", "ok": True, "util": 10, "used": 1000, "free": 20000, "active": []}}
            running_share = {"id": "T0001", "status": "running", "node": "4090-D", "vram_mib": 4000,
                             "share_ok": True, "timing_exclusive": False, "started_at": time.time(), "argv_task": "a"}
            timing_task = {"id": "T0002", "status": "pending", "node": "", "node_pref": "auto", "same_node_as": "",
                           "vram_mib": 4000, "share_ok": False, "timing_exclusive": True, "needs": ["torch"]}
            cfg = gq.config()
            with mock.patch.object(gq, "_gpu_overview", return_value=gm):
                pool = gq._Pool({"tasks": [running_share]}, cfg)
                pool._l40s = False
                self.assertFalse(pool.ssh_ok("4090-D", timing_task))

            # Pre-registration failure in run_remote_experiment._launch must abort BEFORE ssh launch
            pending = Path(td) / "out.json.pending"
            args = mock.MagicMock(task="t_reg", gpu="0", vram_mib=4000, allow_unregistered=False)
            state = {"node": "4090-D", "rdir": "/tmp/x", "attempt": "a" * 32, "pid": None, "job": ""}
            with mock.patch.object(rre, "_gpu_manager_call", return_value=(False, "", "manager down")), \
                 mock.patch.object(rre.subprocess, "run") as m_sub:
                m_sub.return_value = mock.MagicMock(returncode=0, stdout="")
                with self.assertRaises(RuntimeError) as ctx:
                    rre._launch(args, state, pending, [], "echo hi")
                self.assertIn("GPU_MANAGER_REGISTER_FAILED", str(ctx.exception))
                # Ensure no nohup launch command was issued
                for call_args in m_sub.call_args_list:
                    joined = " ".join(str(x) for x in call_args.args[0])
                    self.assertNotIn("nohup", joined)
                self.assertFalse(pending.exists())


class TestP003NoMissedWakesAndStaleJsonGuard(unittest.TestCase):
    def test_ended_before_wait_and_manual_ack_crash_recovery(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td) as q:
            # Submit two tasks and mark BOTH done BEFORE cmd_wait even starts
            with contextlib.redirect_stdout(io.StringIO()):
                gq.main(["submit", "--lane", "NV12", "--topic", "NV12-01", "--no-check", "--",
                         "--dir", "experiments/x", "--script", "experiments/x/a.py", "--task", "a1", "--remote-json", "a1.json"])
                gq.main(["submit", "--lane", "NV12", "--topic", "NV12-01", "--no-check", "--",
                         "--dir", "experiments/x", "--script", "experiments/x/a.py", "--task", "a2", "--remote-json", "a2.json"])
            now = time.time()
            def finish_both(d):
                for t in d["tasks"]:
                    t.update(status="done", attempts=1, rc=0, node="4090-D", started_at=now - 20, ended_at=now - 5)
            gq.mutate(finish_both)

            # 1) manual-ack wait sees BOTH tasks; simulate crash before ack -> second wait still sees BOTH!
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc1 = gq.main(["wait", "--lane", "NV12", "--no-mail", "--manual-ack", "--timeout", "1", "--interval", "1"])
            self.assertEqual(rc1, 0)
            self.assertIn("T0001#1,T0002#1", buf1.getvalue())

            # Simulate crash / window rotation before ack -> re-running wait recovers both!
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = gq.main(["wait", "--lane", "NV12", "--no-mail", "--manual-ack", "--timeout", "1", "--interval", "1"])
            self.assertEqual(rc2, 0)
            self.assertIn("T0001#1,T0002#1", buf2.getvalue())

            # Ack both -> next wait times out cleanly (each result processed once)
            with contextlib.redirect_stdout(io.StringIO()):
                rc_ack = gq.main(["ack-lane", "--lane", "NV12", "--keys", "T0001#1,T0002#1"])
            self.assertEqual(rc_ack, 0)
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc3 = gq.main(["wait", "--lane", "NV12", "--no-mail", "--timeout", "1", "--interval", "1"])
            self.assertEqual(rc3, 3)

    def test_corrupt_mailbox_reported_not_silently_empty(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td):
            err_buf = io.StringIO()
            with mock.patch.object(ar_mail, "inbox", side_effect=OSError("disk corrupt")), \
                 contextlib.redirect_stderr(err_buf), contextlib.redirect_stdout(io.StringIO()):
                rc = gq.main(["wait", "--lane", "NV12", "--fail-on-mail-err", "--timeout", "2", "--interval", "1"])
            self.assertEqual(rc, 6)
            self.assertIn("GPUQ_MAIL_ERR", err_buf.getvalue())

    def test_runner_lost_does_not_eat_stale_preexisting_json(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td) as q:
            stale = Path(td) / "stale_result.json"
            stale.write_text(json.dumps({"task": "old_task", "sr": 0.99}), encoding="utf-8")
            # Backdate mtime before task start
            old_t = time.time() - 3600
            os.utime(stale, (old_t, old_t))
            pre_sha = gq._file_sha256(stale)
            d = {"version": 1, "next": 2, "tasks": [{
                "id": "T0001", "status": "running", "lane": "NV12", "topic": "NV12-01", "stage": "probe",
                "priority": 40, "est_gpuh": 0.2, "vram_mib": 4000, "node_pref": "auto", "same_node_as": "",
                "share_ok": False, "needs": [], "override": "", "argv_task": "new_task",
                "argv": ["--dir", "experiments/x", "--script", "experiments/x/run.py", "--task", "new_task",
                         "--remote-json", "stale_result.json", "--local-json", str(stale)],
                "node": "4090-D", "runner_pid": 999999, "attempts": 1, "created_at": time.time() - 1200,
                "started_at": time.time() - 900, "ended_at": None, "rc": None, "note": "",
                "pre_existing_sha256": pre_sha, "history": [],
            }]}
            gq._atomic_write(q / gq.STORE, d)
            with mock.patch.object(gq, "_pid_alive", return_value=False), \
                 mock.patch.object(gq, "_gpu_overview", return_value={}):
                gq.dispatch_pass(dry=False)
            after = gq.load()["tasks"][0]
            self.assertNotEqual(after["status"], "done")
            self.assertTrue(after.get("reconcile_needed"))


class TestP004PreflightAndDuelAlt(unittest.TestCase):
    def test_stage_aware_preflight_probe_vs_confirm(self):
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td) / "demo_exp"
            exp.mkdir()
            (exp / "run.py").write_text("import torch\n", encoding="utf-8")
            # Valid novelty log so only manifest is missing
            nov = {
                "stage": "ideation", "verdict": "GREEN", "openreview_attribution_clean": True,
                "searchers": [
                    {"name": "r1", "queries": ["q1", "q2"]},
                    {"name": "r2", "queries": ["q3", "q4"]},
                ],
                "candidates": [{"id": f"2601.0000{i}", "title": f"Paper {i}", "overlap": "low"} for i in range(10)],
            }
            (exp / "novelty_audit_log.json").write_text(json.dumps(nov), encoding="utf-8")
            rep_probe = ap.audit_dir(exp, strict=True, stage="probe")
            self.assertFalse(any("audit_manifest.json" in e for e in rep_probe.errors), rep_probe.errors)
            rep_confirm = ap.audit_dir(exp, strict=True, stage="confirm")
            self.assertTrue(any("audit_manifest.json" in e for e in rep_confirm.errors), rep_confirm.errors)

    def test_diagnose_probe_matrix(self):
        inp = _base_probe_inputs()
        # 1) Pure SR pass
        p_sr = {"inputs": inp, "ours_sr": 0.55, "ablation_sr": 0.46, "duel_passed": True, "source": "res.json"}
        self.assertEqual(rb.diagnose_probe(p_sr)["status"], "PASS")
        # 2) Legacy bare duel_alt_ratio WITH passing SR -> not falsely killed
        p_leg_sr = dict(p_sr, duel_alt_ratio=2.5)
        self.assertEqual(rb.diagnose_probe(p_leg_sr)["status"], "PASS")
        # 3) Legacy bare duel_alt_ratio WITHOUT passing SR -> CONTRACT_MISSING (not SCIENCE_FAIL!)
        p_leg_only = {"inputs": inp, "ours_sr": 0.46, "ablation_sr": 0.45, "duel_alt_ratio": 2.5,
                      "duel_passed": True, "source": "res.json"}
        self.assertEqual(rb.diagnose_probe(p_leg_only)["status"], "CONTRACT_MISSING")
        # 4) Higher-is-better raw duel_alt pass
        p_hi = {"inputs": inp, "ours_sr": 0.46, "ablation_sr": 0.45, "duel_passed": True, "source": "res.json",
                "duel_alt": {"metric": "throughput", "direction": "higher", "ours": 300.0, "ablation": 120.0,
                             "baselines": {"sac_3lr": 100.0, "veto1_ema": 110.0}},
                "duel_alt_ratio": 2.5}
        self.assertEqual(rb.diagnose_probe(p_hi)["status"], "PASS")
        # 5) Lower-is-better raw duel_alt pass
        p_lo = {"inputs": inp, "ours_sr": 0.46, "ablation_sr": 0.45, "duel_passed": True, "source": "res.json",
                "duel_alt": {"metric": "violation_rate", "direction": "lower", "ours": 0.05, "ablation": 0.12,
                             "baselines": {"sac_3lr": 0.15, "veto1_ema": 0.20}},
                "duel_alt_ratio": 2.4}
        self.assertEqual(rb.diagnose_probe(p_lo)["status"], "PASS")
        # 6) Contradictory duel_alt_ratio -> CONTRACT_MISSING
        p_bad_ratio = dict(p_lo, duel_alt_ratio=9.9)
        self.assertEqual(rb.diagnose_probe(p_bad_ratio)["status"], "CONTRACT_MISSING")
        # 7) True scientific negative -> SCIENCE_FAIL
        p_neg = {"inputs": inp, "ours_sr": 0.46, "ablation_sr": 0.45, "duel_passed": False, "source": "res.json"}
        self.assertEqual(rb.diagnose_probe(p_neg)["status"], "SCIENCE_FAIL")
        # 8) Infra error -> INFRA_ERROR (never SCIENCE_FAIL)
        p_inf = {"infra_error": "CUDA OOM on 4090-D"}
        self.assertEqual(rb.diagnose_probe(p_inf)["status"], "INFRA_ERROR")

    def test_gate0_alt_metric_ratio_kept_and_thresholds_not_receipt_settable(self):
        # Small SR headroom (<0.15): Gate-0 passes only through the >=2x alternative-metric ratio.
        inp = dict(_base_probe_inputs(), baseline_srs={"sac_3lr": 0.75, "veto1_ema": 0.70})
        duel = {"ours_sr": 0.81, "ablation_sr": 0.75, "duel_passed": True, "source": "res.json"}
        self.assertEqual(rb.diagnose_probe(dict(duel, inputs=dict(inp, alt_metric_ratio=2.5)))["status"], "PASS")
        self.assertEqual(rb.diagnose_probe(dict(duel, inputs=inp))["status"], "SCIENCE_FAIL")
        # A receipt cannot lower the gate thresholds.
        loose = dict(inp, alt_metric_ratio=1.2, min_alt_ratio=1.0, min_headroom_sr=0.0, min_solvable_sr=0.0)
        self.assertEqual(rb.diagnose_probe(dict(duel, inputs=loose))["status"], "SCIENCE_FAIL")


class TestP005ReviewRoutingAndIdempotentOutbox(unittest.TestCase):
    def test_routing_anti_self_sign_stale_hub_and_crash_outbox_recovery(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td) as q:
            # Enroll lane NV12 and bind auditor & controller
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.enroll_nv_lane("NV12", "lane_cid_v1", "contact"), 0)
                self.assertEqual(wjd.bind_role("auditor", "auditor_cid_1", "antigravity"), 0)
                self.assertEqual(wjd.bind_role("controller", "controller_cid_1", "antigravity"), 0)

            exp_dir = Path(td) / "rev_v1"
            exp_dir.mkdir()
            # Enqueue ticket from NV12
            with contextlib.redirect_stdout(io.StringIO()):
                rc = wjd.manage_review_queue("enqueue", idea_id="NV12-01", role="auditor",
                                             sender_cid="lane_cid_v1", exp_dir=str(exp_dir),
                                             note="evidence.json", version="v1_hash_full")
            self.assertEqual(rc, 0)
            tickets = wjd.pending_reviews("auditor")
            self.assertEqual(len(tickets), 1)
            self.assertEqual(tickets[0]["sender_lane"], "NV12")
            self.assertEqual(tickets[0]["sender_cid"], "lane_cid_v1")
            self.assertEqual(tickets[0]["reply_to"], "NV12")

            # Lane rotates to a new window cid_v2 -> lane name NV12 stays stable!
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.enroll_nv_lane("NV12", "lane_cid_v2", "contact", replace="lane_cid_v1"), 0)

            # Submitter cannot self-approve
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(wjd.manage_review_queue(
                    "resolve", idea_id="NV12-01", role="auditor", version="v1_hash_full",
                    verdict="PASS", resolver_cid="lane_cid_v1", note="self"), 5)

            # Rotate auditor to auditor_cid_2 -> stale auditor_cid_1 MUST be refused!
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.bind_role("auditor", "auditor_cid_2", "antigravity", replace="auditor_cid_1"), 0)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(wjd.manage_review_queue(
                    "resolve", idea_id="NV12-01", role="auditor", version="v1_hash_full",
                    verdict="PASS", resolver_cid="auditor_cid_1", note="stale"), 5)

            # Valid auditor_cid_2 resolves WITHOUT notify (simulating crash right after resolve before sending mail)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(wjd.manage_review_queue(
                    "resolve", idea_id="NV12-01", role="auditor", version="v1_hash_full",
                    verdict="PASS", resolver_cid="auditor_cid_2", note="verified", notify=False), 0)
            # Flush outbox twice -> delivered ONCE to NV12, idempotent on second flush!
            res1 = wjd.flush_review_outbox(qdir=q)
            self.assertEqual(len(res1["sent"]), 1)
            res2 = wjd.flush_review_outbox(qdir=q)
            self.assertEqual(len(res2["sent"]), 0)
            inbox = ar_mail.inbox("NV12", qdir=q)
            self.assertEqual(len(inbox), 1)
            self.assertIn("PASS", inbox[0]["subject"])


class TestP006CardSeparationAndP102P105(unittest.TestCase):
    def test_three_field_result_rejected_and_reject_verdict_escalated_never_scientific_stop(self):
        brief, plan = _base_scope()
        probe = {"inputs": _base_probe_inputs(), "ours_sr": 0.58, "ablation_sr": 0.48, "duel_passed": True, "source": "p.json"}
        pilot = {"passed": True, "source": "t1.json", "cost": 2.0, "confirm_cost_cap": 4.0}
        # Only 3 fields -> MUST fail contract!
        thin_result = {"headline": "sr_gain", "source": "t2.json", "estimate": 0.10}
        errs = me.check(brief, plan, probe, pilot, thin_result, require_stages=("probe", "pilot", "result"))
        self.assertTrue(any("worst" in e or "ci" in e or "guard_ok" in e for e in errs), errs)

        # Full valid result -> passes contract
        full_result = {"headline": "sr_gain", "source": "t2.json", "estimate": 0.11,
                       "ci": [0.06, 0.16], "worst": "hard_peg_0.06", "guard_ok": True, "cost": 3.5}
        self.assertEqual(me.check(brief, plan, probe, pilot, full_result, require_stages=("probe", "pilot", "result")), [])

        ev = {"id": "NV12-01", "version": "v1", "brief": brief, "plan": plan,
              "probe": probe, "pilot": pilot, "result": full_result}
        ver = rb.digest(ev)

        # 1) Stale checks.json version -> HOLD
        stale_ch = {"evidence_version": "old_ver", "reviewer": "ctrl1", "independent": True,
                    "fair": True, "replayed": True, "novel": True, "holdout": True,
                    "objection": "none", "report": "ok"}
        self.assertEqual(me.decide_card(ev, stale_ch)["decision"], "HOLD")

        # 2) Guard failure -> STOP
        ev_bad_guard = dict(ev, result=dict(full_result, guard_ok=False))
        ch_ok = {"evidence_version": rb.digest(ev_bad_guard), "reviewer": "ctrl1", "independent": True,
                 "fair": True, "replayed": True, "novel": True, "holdout": True,
                 "objection": "guard failed", "report": "checked"}
        self.assertEqual(me.decide_card(ev_bad_guard, ch_ok)["decision"], "STOP")

        # 3) CI straddling minimum -> ONE_TEST when affordable test given
        ev_straddle = dict(ev, result=dict(full_result, ci=[0.02, 0.12]))
        ch_one = {"evidence_version": rb.digest(ev_straddle), "reviewer": "ctrl1", "independent": True,
                  "fair": True, "replayed": True, "novel": True, "holdout": True,
                  "objection": "ci crosses 0.05", "report": "need 1 test",
                  "one_test": {"test": "add 20 holdout seeds", "if_pass": "WRITE_CANDIDATE", "if_fail": "STOP", "cost_cap": 1.5}}
        c_one = me.decide_card(ev_straddle, ch_one)
        self.assertEqual(c_one["decision"], "ONE_TEST")
        self.assertFalse(c_one["write_authorized"])

        # 4) REJECT -> HOLD + escalation VIOLATION_REJECT, NEVER STOP
        ch_rej = {"evidence_version": ver, "reviewer": "ctrl1", "verdict": "REJECT",
                  "objection": "fabricated seed", "report": "integrity violation"}
        c_rej = me.decide_card(ev, ch_rej)
        self.assertEqual(c_rej["decision"], "HOLD")
        self.assertEqual(c_rej.get("escalation"), "VIOLATION_REJECT")
        self.assertEqual(c_rej.get("raw_verdict"), "REJECT")

        # 5) Full positive -> WRITE_CANDIDATE with write_authorized=False
        ch_pass = {"evidence_version": ver, "reviewer": "ctrl1", "independent": True,
                   "fair": True, "replayed": True, "novel": True, "holdout": True,
                   "objection": "limited to 2 suites", "report": "solid gain"}
        c_win = me.decide_card(ev, ch_pass, advisory_evidence=[{"path": "gpt/reply.json", "role": "advisory"}])
        self.assertEqual(c_win["decision"], "WRITE_CANDIDATE")
        self.assertFalse(c_win["write_authorized"])

    def test_p102_plan_version_cap_and_p105_cost_separation(self):
        with tempfile.TemporaryDirectory() as td, isolated_queue(td) as q:
            # Same plan_version=v1 across 2 suites + 0a/0b + tier1 -> does NOT consume extra formal versions; cap is 4!
            for task, stage, pv, suite, sub in [
                ("nv12_v1_s1_0a", "probe", "v1", "metaworld", "0a"),
                ("nv12_v1_s2_0a", "probe", "v1", "robosuite", "0a"),
                ("nv12_v1_s1_0b", "probe", "v1", "metaworld", "0b"),
                ("nv12_v1_t1", "tier1", "v1", "metaworld", "tier1"),
                ("nv12_v2_s1_0a", "probe", "v2", "metaworld", "0a"),
                ("nv12_v3_s1_0a", "probe", "v3", "metaworld", "0a"),
                ("nv12_v4_s1_0a", "probe", "v4", "metaworld", "0a"),
            ]:
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = gq.main(["submit", "--lane", "NV12", "--topic", "NV12-01", "--stage", stage,
                                  "--plan-version", pv, "--suite", suite, "--substage", sub, "--no-check", "--",
                                  "--dir", "experiments/x", "--script", "experiments/x/run.py",
                                  "--task", task, "--remote-json", f"{task}.json"])
                self.assertEqual(rc, 0, f"failed on {task}")
            # 5th formal plan_version v5 without --override MUST be rejected with rc 4!
            with contextlib.redirect_stderr(io.StringIO()):
                rc5 = gq.main(["submit", "--lane", "NV12", "--topic", "NV12-01", "--stage", "probe",
                               "--plan-version", "v5", "--no-check", "--",
                               "--dir", "experiments/x", "--script", "experiments/x/run.py",
                               "--task", "nv12_v5_0a", "--remote-json", "v5.json"])
            self.assertEqual(rc5, 4)

            # P1-05: cost_ledger separates stages, deduplicates resumed remote_attempt, never returns 0 on missing topic
            d = gq.load()
            d["tasks"][0]["attempt_records"] = [
                {"attempt": 1, "remote_attempt": "rem_A", "stage": "probe", "started_at": 1000.0, "ended_at": 1360.0, "wall_s": 360.0, "queue_s": 60.0},
                {"attempt": 2, "remote_attempt": "rem_A", "stage": "probe", "started_at": 1000.0, "ended_at": 1720.0, "wall_s": 720.0, "queue_s": 60.0},
            ]
            d["tasks"][3]["attempt_records"] = [
                {"attempt": 1, "remote_attempt": "rem_B", "stage": "tier1", "started_at": 2000.0, "ended_at": 5600.0, "wall_s": 3600.0, "queue_s": 120.0},
            ]
            gq._atomic_write(q / gq.STORE, d)
            led = me.cost_ledger("NV12-01", q)
            self.assertEqual(led["status"], "measured")
            self.assertAlmostEqual(led["by_stage"]["probe"]["wall_gpuh"], 0.2, places=3)  # 720s deduplicated, NOT 360+720
            self.assertAlmostEqual(led["by_stage"]["tier1"]["wall_gpuh"], 1.0, places=3)
            self.assertAlmostEqual(led["topic_total_gpuh"], 1.2, places=3)
            miss = me.cost_ledger("NV99-99", q)
            self.assertEqual(miss["status"], "unknown")
            self.assertIsNone(miss["topic_total_gpuh"])


if __name__ == "__main__":
    unittest.main()
