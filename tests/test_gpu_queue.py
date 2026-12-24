"""Unified GPU task queue (scripts/offline_queue/gpu_queue.py): store, ordering, self-healing, patrol lines."""
from __future__ import annotations

import importlib
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
OQ = HERE.parent / "scripts" / "offline_queue"
if str(OQ) not in sys.path:
    sys.path.insert(0, str(OQ))

ARGS = ["--", "--dir", "experiments/x", "--script", "experiments/x/run.py", "--task", "t_{n}",
        "--remote-json", "out_{n}.json"]


class GpuQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"AUTO_RESEARCH_QUEUE_DIR": self.tmp.name,
                                                "AUTO_RESEARCH_MODE": "explore"})
        self.env.start()
        import gpu_queue
        self.q = importlib.reload(gpu_queue)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def submit(self, n, *extra):
        args = [a.replace("{n}", str(n)) for a in ARGS]
        return self.q.main(["submit", "--lane", "NV1", "--topic", f"NV1-{n}", "--no-check", *extra, *args])

    def tasks(self):
        return self.q.load()["tasks"]

    def test_submit_dedup_and_validation(self):
        self.assertEqual(self.submit(1), 0)
        self.assertEqual(self.submit(1), 0)  # identical args: ALREADY_QUEUED, no second task
        self.assertEqual(len(self.tasks()), 1)
        t = self.tasks()[0]
        self.assertEqual((t["id"], t["status"], t["stage"]), ("T0001", "pending", "probe"))
        self.assertIn("--vram-mib", t["argv"])
        # --node must go to submit, not to the run_remote_experiment args
        bad = self.q.main(["submit", "--lane", "NV1", "--topic", "x", "--no-check", "--", "--dir", "d",
                           "--script", "d/s.py", "--task", "t9", "--remote-json", "o.json", "--node", "4090-A"])
        self.assertEqual(bad, 2)
        with mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": ""}):
            self.assertEqual(self.submit(2), 2)

    def test_priority_order_and_unplaceable_does_not_block(self):
        self.submit(1)
        self.submit(2, "--priority", "10")
        self.submit(3, "--node", "4090-A")
        order = []

        def pick(pool, t, d):
            order.append(t["id"])
            return None if t["node_pref"] == "4090-A" else "4090-C"

        with mock.patch.object(self.q._Pool, "pick", pick), mock.patch.object(self.q, "_gpu_overview", return_value={}):
            out = self.q.dispatch_pass(dry=True)
        self.assertEqual(order[0], "T0002")
        self.assertEqual(out, ["WOULD_DISPATCH T0002 -> 4090-C", "WOULD_DISPATCH T0001 -> 4090-C"])

    def test_dispatch_spawns_and_lost_runner_requeues(self):
        self.submit(1)
        with mock.patch.object(self.q._Pool, "pick", lambda p, t, d: "4090-C"), \
                mock.patch.object(self.q, "_gpu_overview", return_value={}), \
                mock.patch.object(self.q, "_spawn_runner", return_value=999999) as sp:
            ev = self.q.dispatch_pass()
        self.assertEqual(ev, ["DISPATCHED T0001 -> 4090-C runner=999999"])
        t = self.tasks()[0]
        self.assertEqual((t["status"], t["node"], t["attempts"], t["runner_pid"]), ("running", "4090-C", 1, 999999))
        self.assertEqual(sp.call_args[0][1], t["run_token"])
        # runner never wrote a beat and its PID is gone -> requeued, not frozen
        mutate_age = lambda d: d["tasks"][0].update(started_at=time.time() - 3600)
        self.q.mutate(mutate_age)
        with mock.patch.object(self.q._Pool, "pick", lambda p, t, d: None), \
                mock.patch.object(self.q, "_gpu_overview", return_value={}):
            ev = self.q.dispatch_pass()
        self.assertIn("RECONCILED T0001 -> pending", ev)
        self.assertEqual(self.tasks()[0]["status"], "pending")

    def test_monitor_controls(self):
        self.submit(1)
        self.submit(2)
        self.assertEqual(self.q.main(["prio", "--id", "T0002", "--priority", "5"]), 0)
        self.assertEqual(self.q.main(["move", "--id", "T0001", "--node", "4090-D"]), 0)
        self.assertEqual(self.q.main(["move", "--id", "T0001", "--node", "qianlei-2"]), 2)
        self.assertEqual(self.q.main(["move", "--id", "T0001", "--node", "4090_youxian1"]), 2)
        self.assertEqual(self.q.main(["cancel", "--id", "T0002", "--why", "dup"]), 0)
        ts = {t["id"]: t for t in self.tasks()}
        self.assertEqual((ts["T0001"]["node_pref"], ts["T0002"]["status"], ts["T0002"]["priority"]),
                         ("4090-D", "cancelled", 5))
        self.assertEqual(self.q.main(["retry", "--id", "T0002"]), 0)
        self.assertEqual(self.q.load()["tasks"][1]["status"], "pending")

    def test_runner_token_and_resume(self):
        lj_path = Path(self.tmp.name, "res", "out_1.json")
        self.submit(1, "--note", "x")
        self.q.mutate(lambda d: d["tasks"][0]["argv"].extend(["--local-json", str(lj_path)]))
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="4090-C", run_token="abc", attempts=1,
                                                     started_at=time.time()))
        lj = self.q._local_json(self.tasks()[0]["argv"])
        self.assertEqual(lj, lj_path.resolve())
        lj.parent.mkdir(parents=True, exist_ok=True)
        pend = lj.with_name(lj.name + ".pending")

        class P:
            pid = 1

            def __init__(self, rc):
                self.rc = rc

            def wait(self, timeout=None):
                return self.rc
        try:
            pend.write_text(json.dumps({"attempt": "a" * 32}), encoding="utf-8")
            with mock.patch.object(self.q.subprocess, "Popen", return_value=P(1)):
                self.q.main(["run", "--id", "T0001", "--token", "zzz"])  # stale runner: ignored
                self.assertEqual(self.tasks()[0]["status"], "running")
                self.q.main(["run", "--id", "T0001", "--token", "abc"])
            t = self.tasks()[0]
            self.assertEqual((t["status"], t["node_pref"]), ("pending", "4090-C"))  # remote still owns it: resume
            self.assertEqual(t["resume_attempt"], "a" * 32)
            with mock.patch.object(self.q, "_gpu_overview", return_value={}):
                pool = self.q._Pool(self.q.load(), self.q.config())
                self.assertEqual(pool.pick(t, self.q.load()), "4090-C")
            self.q.mutate(lambda d: d["tasks"][0].update(status="running", attempts=2, started_at=time.time()))
            with mock.patch.object(self.q.subprocess, "Popen", return_value=P(3)) as popen:
                self.q.main(["run", "--id", "T0001", "--token", "abc"])
            self.assertEqual(popen.call_args.args[0][-2:], ["--resume-attempt", "a" * 32])
            self.assertEqual(self.tasks()[0]["status"], "pending")
        finally:
            pend.unlink(missing_ok=True)

    def test_needs_routing_and_probe_cap(self):
        cfg = self.q.config()
        gm = {n: dict(ok=True, util=0, used=100, free=30000, active=[]) for n in ("4090-A", "4090-D", "qianlei-2")}
        with mock.patch.object(self.q, "_gpu_overview", return_value=gm):
            pool = self.q._Pool({"tasks": []}, cfg)
        t = dict(vram_mib=6000, share_ok=False, needs=["robosuite"])
        self.assertFalse(pool.ssh_ok("4090-A", t))      # no robosuite on lab 4090s
        self.assertFalse(pool.ssh_ok("qianlei-2", t))   # AutoDL removed & banned
        self.assertFalse(pool.ssh_ok("4090-A", dict(t, needs=["metaworld"])))  # isolated on 4090-A
        self.assertTrue(pool.ssh_ok("4090-D", dict(t, needs=["metaworld"])))
        self.assertEqual(self.submit(1, "--needs", "robosuite", "--node", "4090-A"), 2)
        # Stage-0 formal versions per topic are capped at 4; a 5th --task needs --override
        for n in (1, 2, 3, 4):
            args = [a.replace("{n}", str(n)) for a in ARGS]
            self.assertEqual(self.q.main(["submit", "--lane", "NV1", "--topic", "NV1-99", "--no-check", *args]), 0)
        args = [a.replace("{n}", "5") for a in ARGS]
        self.assertEqual(self.q.main(["submit", "--lane", "NV1", "--topic", "NV1-99", "--no-check", *args]), 4)
        self.assertEqual(self.q.main(["submit", "--lane", "NV1", "--topic", "NV1-99", "--no-check",
                                      "--override", "idea-manager ok", *args]), 0)

    def test_lane_wait_returns_on_end_with_digest(self):
        lj_path = Path(self.tmp.name, "res", "out_1.json")
        lj_path.parent.mkdir(parents=True)
        lj_path.write_text(json.dumps({"stage_stopped": "Stage-0a", "gate0": {"gate0_passed": False},
                                       "probe_receipt": {"inputs": {"oracle_or_nominal_sr": 0.02,
                                                                    "baseline_srs": {"sac": 0.0}}}}),
                           encoding="utf-8")
        self.submit(1, "--no-check")
        self.q.mutate(lambda d: d["tasks"][0]["argv"].extend(["--local-json", str(lj_path)]))
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="4090-A", started_at=time.time()))
        import threading
        threading.Timer(0.3, lambda: self.q.mutate(lambda d: d["tasks"][0].update(status="done", rc=0))).start()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = self.q.main(["wait", "--lane", "NV1", "--interval", "1", "--timeout", "20", "--no-mail"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("GPUQ_DONE id=T0001", out)
        self.assertIn("stage_stopped=Stage-0a", out)
        self.assertIn("gate0_passed=False", out)
        self.assertIn("oracle=0.02", out)

    def test_patrol_lines(self):
        lines, alerts = self.q.status_lines()
        self.assertTrue(lines[0].startswith("GPUQ | pending=0 running=0"))
        self.assertEqual(alerts, [])
        self.submit(1)
        _, alerts = self.q.status_lines()
        self.assertTrue(any(a.startswith("GPUQ_DISPATCHER_DOWN") for a in alerts))
        Path(self.tmp.name, "gpu_dispatcher.json").write_text(json.dumps({"at": time.time(), "idle_ssh": ["4090-A"]}),
                                                               encoding="utf-8")
        lines, alerts = self.q.status_lines()
        self.assertIn("idle_ssh=4090-A", lines[0])
        self.assertEqual(alerts, [])

    def test_ssh_idle_rules(self):
        cfg = self.q.config()
        gm = {"4090-A": dict(ok=True, util=3, used=500, free=24000, active=[]),
              "4090-C": dict(ok=True, util=14, used=3284, free=21000, active=[]),
              "4090-D": dict(ok=True, util=0, used=100, free=24000, active=["a2r_train"])}
        with mock.patch.object(self.q, "_gpu_overview", return_value=gm):
            pool = self.q._Pool({"tasks": []}, cfg)
        t = dict(vram_mib=6000, share_ok=False)
        self.assertTrue(pool.ssh_ok("4090-A", t))
        self.assertFalse(pool.ssh_ok("4090-C", t))   # someone else's memory on it
        self.assertFalse(pool.ssh_ok("4090-D", t))   # registered foreign task (e.g. a2r)
        self.assertFalse(pool.ssh_ok("4090_youxian1", t))

    def test_l40s_retry_locks_pending_node_and_validates_reservation(self):
        # 1) Retry with a valid 32-hex l40s-1 .pending reservation locks node_pref & binds resume_attempt
        lj = Path(self.tmp.name, "res", "p1015.json")
        lj.parent.mkdir(parents=True, exist_ok=True)
        res_p = lj.with_name(lj.name + ".pending")
        self.submit(1, "--no-check")
        self.q.mutate(lambda d: (
            d["tasks"][0]["argv"].extend(["--local-json", str(lj)]),
            d["tasks"][0].update(status="failed", node="l40s-1", node_pref="auto", rc=3),
        ))
        t_task = self.q.load()["tasks"][0]["argv_task"]
        att1 = "a" * 32
        valid_res = {
            "node": "l40s-1", "task": t_task, "attempt": att1, "job": "p1015_job",
            "pid": None, "request": "req1", "rdir": "/workspace/runs/" + att1,
        }
        res_p.write_text(json.dumps(valid_res), encoding="utf-8")
        self.assertEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)
        t0 = self.q.load()["tasks"][0]
        self.assertEqual(t0["status"], "pending")
        self.assertEqual(t0["node_pref"], "l40s-1")
        self.assertEqual(t0["resume_attempt"], att1)

        # 2) Invalid attempt format ("att123"), mismatched task, or mismatched resume_attempt all refuse retry
        for bad_patch in (
            {"attempt": "att123"},
            {"task": "wrong_task"},
            {"attempt": "b" * 32},  # differs from bound resume_attempt=att1
            {"job": "BAD-JOB!"},
        ):
            self.q.mutate(lambda d: d["tasks"][0].update(status="failed", node="l40s-1", node_pref="auto"))
            bad = dict(valid_res, **bad_patch)
            res_p.write_text(json.dumps(bad), encoding="utf-8")
            self.assertNotEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)

        # 2b) P1-A counterexample: first manual retry (no resume_attempt yet) with attempt_records=[att1] rejects valid att2
        att2 = "c" * 32
        self.q.mutate(lambda d: (
            d["tasks"][0].pop("resume_attempt", None),
            d["tasks"][0].update(status="failed", node="l40s-1", node_pref="auto",
                                 attempt_records=[{"attempt": 1, "remote_attempt": att1, "node": "l40s-1", "rc": 1}]),
        ))
        res_p.write_text(json.dumps(dict(valid_res, attempt=att2)), encoding="utf-8")
        self.assertNotEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)

        # 2c) P1-B: valid retry with matching att1 forwards --resume-attempt att1 to RRE under destination lock
        res_p.write_text(json.dumps(valid_res), encoding="utf-8")
        self.assertEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)
        spawned_ok: list[list[str]] = []
        def fake_popen_ok(cmd, **kw):
            spawned_ok.append(list(cmd))
            m = mock.Mock(pid=4321)
            m.wait.return_value = 0
            return m
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="l40s-1", attempts=2,
                                                     started_at=time.time(), run_token="tok-ok"))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_popen_ok):
            self.assertEqual(self.q.cmd_run(mock.Mock(id="T0001", token="tok-ok")), 0)
        self.assertEqual(len(spawned_ok), 1)
        idx_ra = spawned_ok[0].index("--resume-attempt")
        self.assertEqual(spawned_ok[0][idx_ra + 1], att1)

        # 3) If .pending disappears before cmd_run for a resume_attempt task:
        #    3a) P1-C: stale token runner MUST NOT clobber active runner's status/runner_pid
        res_p.unlink()
        spawned: list[list[str]] = []
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="l40s-1", attempts=3, runner_pid=9999,
                                                     started_at=time.time(), run_token="tok-active",
                                                     resume_attempt=att1, reconcile_needed=False))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=lambda cmd, **kw: spawned.append(list(cmd))):
            rc_stale = self.q.cmd_run(mock.Mock(id="T0001", token="tok-stale"))
        self.assertEqual(rc_stale, 1)
        t_cur = self.q.load()["tasks"][0]
        self.assertEqual(t_cur["status"], "running")
        self.assertEqual(t_cur["runner_pid"], 9999)
        self.assertFalse(t_cur["reconcile_needed"])
        #    3b) P1-C mid-flight token switch: entry check passes with tok-active, then another runner takes over before mutate(_abort_res)
        orig_mutate = self.q.mutate
        switched = {"done": False}
        def racing_mutate(fn):
            if not switched["done"]:
                switched["done"] = True
                orig_mutate(lambda d: d["tasks"][0].update(run_token="tok-new-owner", runner_pid=8888))
            return orig_mutate(fn)
        with mock.patch.object(self.q, "mutate", side_effect=racing_mutate), \
             mock.patch.object(self.q.subprocess, "Popen", side_effect=lambda cmd, **kw: spawned.append(list(cmd))):
            rc_race = self.q.cmd_run(mock.Mock(id="T0001", token="tok-active"))
        self.assertEqual(rc_race, 1)
        t_after_race = self.q.load()["tasks"][0]
        self.assertEqual(t_after_race["status"], "running")
        self.assertEqual(t_after_race["run_token"], "tok-new-owner")
        self.assertEqual(t_after_race["runner_pid"], 8888)
        self.assertFalse(t_after_race["reconcile_needed"])
        #    3c) matching active token fails closed and marks reconcile_needed=True without launching
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=lambda cmd, **kw: spawned.append(list(cmd))):
            rc = self.q.cmd_run(mock.Mock(id="T0001", token="tok-new-owner"))
        self.assertEqual(rc, 2)
        self.assertEqual(len(spawned), 0)
        self.assertTrue(self.q.load()["tasks"][0]["reconcile_needed"])

        # 4) P1-B race 1: concurrent .pending deletion right after validation inside cmd_retry MUST NOT drop resume_attempt
        self.q.mutate(lambda d: (
            d["tasks"][0].pop("resume_attempt", None),
            d["tasks"][0].update(status="failed", node="l40s-1", node_pref="auto",
                                 attempt_records=[{"attempt": 1, "remote_attempt": att1, "node": "l40s-1", "rc": 1}]),
        ))
        res_p.write_text(json.dumps(valid_res), encoding="utf-8")
        orig_val = self.q._valid_l40s_reservation
        def val_and_unlink(info, t_row):
            out = orig_val(info, t_row)
            res_p.unlink(missing_ok=True)
            return out
        with mock.patch.object(self.q, "_valid_l40s_reservation", side_effect=val_and_unlink):
            self.assertEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)
        self.assertEqual(self.q.load()["tasks"][0].get("resume_attempt"), att1)

        # 5) P1-B race 2: dispatch_pass recon with unreadable/vanished .pending marks failed+reconcile_needed (never unbound pending)
        res_p.write_text("{corrupt", encoding="utf-8")
        self.q.mutate(lambda d: (
            d["tasks"][0].pop("resume_attempt", None),
            d["tasks"][0].update(status="running", node="l40s-1", attempts=1, runner_pid=999999,
                                 started_at=time.time() - 9999, reconcile_needed=False),
        ))
        with mock.patch.object(self.q, "_pid_alive", return_value=False), \
             mock.patch.object(self.q, "_gpu_overview", return_value={}):
            self.q.dispatch_pass(dry=False)
        t_rec = self.q.load()["tasks"][0]
        self.assertEqual(t_rec["status"], "failed")
        self.assertTrue(t_rec["reconcile_needed"])
        res_p.unlink(missing_ok=True)

        # 6) P1-B race 3: precheck passes, then .pending vanishes before RRE locks -> RRE returns rc=2:
        #    cmd_run MUST keep resume_attempt, mark reconcile_needed=True, and refuse subsequent retry.
        res_p.write_text(json.dumps(valid_res), encoding="utf-8")
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="l40s-1", attempts=2,
                                                     started_at=time.time(), run_token="tok-rre-rc2",
                                                     resume_attempt=att1, reconcile_needed=False))
        def fake_rre_lost_res(cmd, **kw):
            res_p.unlink(missing_ok=True)
            m = mock.Mock(pid=5555)
            m.wait.return_value = 2
            return m
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_rre_lost_res):
            self.assertEqual(self.q.cmd_run(mock.Mock(id="T0001", token="tok-rre-rc2")), 1)
        t_lost = self.q.load()["tasks"][0]
        self.assertEqual(t_lost["status"], "failed")
        self.assertTrue(t_lost["reconcile_needed"])
        self.assertEqual(t_lost.get("resume_attempt"), att1)
        self.assertNotEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)

        # 7) Counterexample: .pending vanishes after validation + generic REMOTE_JOB_FAILED (rc=1, no terminal release marker)
        #    MUST STILL preserve resume_attempt and refuse unbound retry.
        res_p.write_text(json.dumps(valid_res), encoding="utf-8")
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="l40s-1", attempts=3,
                                                     started_at=time.time(), run_token="tok-rre-generic-fail",
                                                     resume_attempt=att1, reconcile_needed=False))
        def fake_rre_generic_fail(cmd, **kw):
            res_p.unlink(missing_ok=True)
            kw["stdout"].write(b"REMOTE_JOB_FAILED node=l40s-1 dir=/workspace/runs/x: scratch unavailable\n")
            kw["stdout"].flush()
            m = mock.Mock(pid=5556)
            m.wait.return_value = 1
            return m
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_rre_generic_fail):
            self.assertEqual(self.q.cmd_run(mock.Mock(id="T0001", token="tok-rre-generic-fail")), 1)
        t_gen = self.q.load()["tasks"][0]
        self.assertEqual(t_gen["status"], "failed")
        self.assertTrue(t_gen["reconcile_needed"])
        self.assertEqual(t_gen.get("resume_attempt"), att1)
        self.assertNotEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)

        # 8) Contrast: _harvest confirmed terminal release (REMOTE_JOB_TERMINAL_RELEASED with matching attempt, rc=1) clears binding
        res_p.write_text(json.dumps(valid_res), encoding="utf-8")
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="l40s-1", attempts=4,
                                                     started_at=time.time(), run_token="tok-rre-term",
                                                     resume_attempt=att1, reconcile_needed=False))
        def fake_rre_confirmed_fail(cmd, **kw):
            res_p.unlink(missing_ok=True)
            kw["stdout"].write(f"REMOTE_JOB_TERMINAL_RELEASED node=l40s-1 attempt={att1} status=failed\n".encode())
            kw["stdout"].flush()
            m = mock.Mock(pid=5557)
            m.wait.return_value = 1
            return m
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_rre_confirmed_fail):
            self.assertEqual(self.q.cmd_run(mock.Mock(id="T0001", token="tok-rre-term")), 1)
        t_term = self.q.load()["tasks"][0]
        self.assertEqual(t_term["status"], "failed")
        self.assertFalse(t_term["reconcile_needed"])
        self.assertIsNone(t_term.get("resume_attempt"))
        self.assertEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)

    def test_l40s_cmd_run_forwards_and_normalizes_resource_flags(self):
        spawned: list[list[str]] = []
        def fake_popen(cmd, **kw):
            spawned.append(list(cmd))
            m = mock.Mock(pid=1234)
            m.wait.return_value = 0
            return m
        self.submit(2, "--no-check")
        # Conflicting legacy entry (timing_exclusive=True + share_ok=True) MUST fail closed in cmd_run (P1-4a)
        self.q.mutate(lambda d: (
            d["tasks"][0]["argv"].append("--l40s-resource=cpu"),
            d["tasks"][0].update(status="running", node="l40s-1", attempts=1, started_at=time.time(),
                                 run_token="tok-conflict", timing_exclusive=True, share_ok=True),
        ))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_popen):
            rc_bad = self.q.cmd_run(mock.Mock(id="T0001", token="tok-conflict"))
        self.assertEqual(rc_bad, 2)
        self.assertEqual(len(spawned), 0)
        # Valid timing_exclusive=True + share_ok=False normalizes --l40s-resource=cpu -> exclusive without duplicates
        self.q.mutate(lambda d: d["tasks"][0].update(status="running", node="l40s-1", attempts=1, started_at=time.time(),
                                                     run_token="tok-1", timing_exclusive=True, share_ok=False))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_popen):
            rc1 = self.q.cmd_run(mock.Mock(id="T0001", token="tok-1"))
        self.assertEqual(rc1, 0)
        self.q.mutate(lambda d: (
            d["tasks"][0]["argv"][:] == d["tasks"][0]["argv"],
            d["tasks"][0].update(status="running", node="l40s-1", attempts=2, started_at=time.time(),
                                 run_token="tok-2", timing_exclusive=False, share_ok=True),
        ))
        self.q.mutate(lambda d: d["tasks"][0]["argv"].remove("--l40s-resource=cpu"))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_popen):
            rc2 = self.q.cmd_run(mock.Mock(id="T0001", token="tok-2"))
        self.assertEqual(rc2, 0)
        self.assertEqual(len(spawned), 2)
        self.assertEqual(spawned[0].count("--l40s-resource"), 1)
        self.assertIn("exclusive", spawned[0])
        self.assertNotIn("--l40s-resource=cpu", spawned[0])
        self.assertNotIn("--share-ok", spawned[0])
        self.assertIn("--share-ok", spawned[1])
        self.assertNotIn("--l40s-resource", spawned[1])

    def test_wait_l40s_job_returns_4_on_interrupted(self):
        import wait_job_done as wjd
        snap = {"jobs": [{"job_id": "p1099_demo", "priority": "P1099", "state": "interrupted", "elapsed": "12.0s"}]}
        with mock.patch.object(wjd, "get_l40s_status", return_value=snap):
            self.assertEqual(wjd.wait_l40s_job("p1099_demo", interval_s=1, max_wait_s=5), 4)

    def test_gpu_queue_runner_dual_sched_and_store_lock(self):
        root = HERE.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from experiments.common import gpu_queue_runner as gqr

        # 1) QueueStore handles stale empty lock file without crashing with ValueError
        wdir = Path(self.tmp.name) / "gqr"
        store = gqr.QueueStore(wdir)
        store.lock_path.write_text("", encoding="utf-8")
        if gqr.fcntl is None:
            store._acquire_lock(timeout_s=0.01)
            store._release_lock()
        job = gqr.add_job(store, "j1", "demo", "echo hi", str(wdir), 10, False, resource_kind="light")
        self.assertEqual(job["resource"], "light")

        # 2) Scheduling matrix: CPU+GPU, light+light paired, exclusive barrier, serial.only, legacy missing resource
        p_cpu = {"id": "c1", "name": "c", "cmd": "echo c", "cwd": str(wdir), "priority": 10, "added_at": "1", "resource": "cpu"}
        p_light = {"id": "l1", "name": "l", "cmd": "echo l", "cwd": str(wdir), "priority": 10, "added_at": "2", "resource": "light"}
        p_gpu = {"id": "g1", "name": "g", "cmd": "echo g", "cwd": str(wdir), "priority": 10, "added_at": "3", "resource": "gpu"}
        p_legacy = {"id": "x1", "name": "x", "cmd": "echo x", "cwd": str(wdir), "priority": 5, "added_at": "0"}
        self.assertEqual(gqr.resource(p_legacy), "exclusive")
        # Exclusive barrier blocks lower-priority backfill
        self.assertIsNone(gqr.choose([{"id": "a", "lane": "cpu"}], [p_legacy, p_gpu], gpu_idle=True, can_pair=False))
        # CPU + GPU allowed when GPU is idle; blocked under serial.only
        self.assertEqual(gqr.choose([{"id": "a", "lane": "gpu"}], [p_cpu], gpu_idle=False, can_pair=False)["id"], "c1")
        self.assertIsNone(gqr.choose([{"id": "a", "lane": "gpu"}], [p_cpu], gpu_idle=False, can_pair=False, serial=True))
        # Bounded light + light pairing only when can_pair=True and not already paired
        self.assertEqual(gqr.choose([{"id": "a", "lane": "light"}], [p_light], gpu_idle=False, can_pair=True)["id"], "l1")
        self.assertIsNone(gqr.choose([{"id": "a", "lane": "light", "paired": True}], [p_light], gpu_idle=False, can_pair=True))


if __name__ == "__main__":
    unittest.main()
