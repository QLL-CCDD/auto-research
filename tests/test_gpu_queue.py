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
            pend.write_text("{}", encoding="utf-8")
            with mock.patch.object(self.q.subprocess, "Popen", return_value=P(1)):
                self.q.main(["run", "--id", "T0001", "--token", "zzz"])  # stale runner: ignored
                self.assertEqual(self.tasks()[0]["status"], "running")
                self.q.main(["run", "--id", "T0001", "--token", "abc"])
            t = self.tasks()[0]
            self.assertEqual((t["status"], t["node_pref"]), ("pending", "4090-C"))  # remote still owns it: resume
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
        # Stage-0 formal versions per topic are capped; a third --task needs --override
        for n in (1, 2):
            args = [a.replace("{n}", str(n)) for a in ARGS]
            self.assertEqual(self.q.main(["submit", "--lane", "NV1", "--topic", "NV1-99", "--no-check", *args]), 0)
        args = [a.replace("{n}", "3") for a in ARGS]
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

    def test_l40s_retry_locks_pending_node_and_forwards_resource_flags(self):
        # 1) Retry with a valid l40s-1 .pending reservation locks node_pref="l40s-1" for collection
        lj = Path(self.tmp.name, "res", "p1015.json")
        lj.parent.mkdir(parents=True, exist_ok=True)
        res_p = lj.with_name(lj.name + ".pending")
        self.submit(1, "--no-check")
        self.q.mutate(lambda d: (
            d["tasks"][0]["argv"].extend(["--local-json", str(lj)]),
            d["tasks"][0].update(status="failed", node="l40s-1", node_pref="auto", rc=3),
        ))
        t_task = self.q.load()["tasks"][0]["argv_task"]
        res_p.write_text(json.dumps({
            "node": "l40s-1", "task": t_task, "attempt": "att123", "job": "p1015_job"
        }), encoding="utf-8")
        self.assertEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)
        t0 = self.q.load()["tasks"][0]
        self.assertEqual(t0["status"], "pending")
        self.assertEqual(t0["node_pref"], "l40s-1")

        # 2) Mismatched reservation refuses retry instead of silently dropping or re-dispatching
        self.q.mutate(lambda d: d["tasks"][0].update(status="failed", node="l40s-1", node_pref="auto"))
        res_p.write_text(json.dumps({"node": "l40s-1", "task": "wrong_task", "attempt": "a", "job": "j"}), encoding="utf-8")
        self.assertNotEqual(self.q.main(["retry", "--id", "T0001", "--by", "monitor"]), 0)

        # 3) cmd_run forwards --l40s-resource exclusive for timing tasks and --share-ok for shareable tasks
        spawned: list[list[str]] = []
        def fake_popen(cmd, **kw):
            spawned.append(list(cmd))
            m = mock.Mock(pid=1234)
            m.wait.return_value = 0
            return m
        self.submit(2, "--no-check")
        self.q.mutate(lambda d: d["tasks"][1].update(status="running", node="l40s-1", attempts=1, started_at=time.time(),
                                                     timing_exclusive=True, share_ok=True))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_popen):
            self.q.cmd_run(mock.Mock(id="T0002", token=""))
        self.q.mutate(lambda d: d["tasks"][1].update(status="running", node="l40s-1", attempts=2, started_at=time.time(),
                                                     timing_exclusive=False, share_ok=True))
        with mock.patch.object(self.q.subprocess, "Popen", side_effect=fake_popen):
            self.q.cmd_run(mock.Mock(id="T0002", token=""))
        self.assertIn("--l40s-resource", spawned[0])
        self.assertIn("exclusive", spawned[0])
        self.assertNotIn("--share-ok", spawned[0])
        self.assertIn("--share-ok", spawned[1])
        self.assertNotIn("--l40s-resource", spawned[1])


if __name__ == "__main__":
    unittest.main()
