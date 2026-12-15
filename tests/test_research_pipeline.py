"""No real ledger writes, GPU jobs, manuscripts or external calls."""
import contextlib
import io
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from experiments.common import tier1_harness as harness
from scripts import audit_preflight as audit, research_batch as batch, run_p_accept_gate as gate
from scripts.offline_queue import wait_job_done as queue


def store(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture(iid="TEST"):
    return dict(id=iid, version="v1",
                brief=dict(loss="late contact", prior="paper Table 2", gap="bursts",
                           baseline="predictor", falsifier="shuffle", covered=False),
                plan=dict(axis="SR gain", unit="pp", guard="cost", stop="no gain",
                          split="independent states", target=6, minimum=5, cost_cap=6,
                          experiment="experiments/mock", preflight_ok=True, preflight_log="gates.log"),
                probe=dict(inputs=dict(oracle_or_nominal_sr=.8, baseline_srs={"pid": .5, "ppo": .4},
                                       probe_seeds=[1], tier1_holdout_seeds=[2],
                                       probe_state_ids=["a"], holdout_state_ids=["b"]),
                           duel_passed=True, source="probe.json"),
                pilot=dict(passed=True, source="pilot.json", cost=2, confirm_cost_cap=3),
                result=dict(headline="delta", estimate=8, ci=[5, 10], cost=4, source="results.json#delta",
                            worst="late", guard_ok=True),
                checks=dict(independent=True, fair=True, replayed=True, novel=True, holdout=True,
                            objection="bias", report="audit.md"))


class Tests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        for obj, name, value in [(queue, "REVIEW_QUEUE_FILE", self.tmp / "queue.json"),
                                 (queue, "NV_LANES_FILE", self.tmp / "lanes.json"),
                                 (audit, "ROOT", self.tmp), (batch, "ROOT", self.tmp)]:
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.real_root = Path(__file__).resolve().parents[1]
        self.cfg = SimpleNamespace(mode="review", state=self.tmp / "state", authorize=[],
                                   worker=None, scope=None, timeout=10)

    def make_experiment(self):
        folder = self.tmp / "experiments/mock"
        store(folder / "novelty_audit_log.json",
              dict(stage="gateA", date=str(datetime.date.today()), openreview_attribution_clean=True,
                   searchers=[dict(queries=list(range(5))) for _ in range(2)]))
        store(folder / "value.json", dict(delta_pp=8))
        store(folder / "audit_manifest.json", dict(headlines=[
            dict(name="delta", method_sr=8, json_path="experiments/mock/value.json",
                 unit="pp", json_keys=dict(method="delta_pp"))]))

    def test_preflight(self):
        self.make_experiment()
        batch.preflight(fixture(), final=True)
        store(self.tmp / "experiments/mock/value.json", dict(delta_pp=3))
        with self.assertRaisesRegex(ValueError, "G1"):
            batch.preflight(fixture(), final=True)

    def test_g1(self):
        row = dict(baseline_sr=50, method_sr=51, json_path="raw.json", unit="pct",
                   json_keys={"baseline": "base_pct", "method": "method_pct"})
        def check(x, value=51):
            store(self.tmp / "raw.json", dict(base_pct=50, method_pct=value, count=value))
            store(self.tmp / "audit_manifest.json", dict(headlines=[x]))
            report = audit.Report("test")
            audit.check_manifest(self.tmp, report, required=True)
            return report.errors
        self.assertFalse(check(row))
        for changes in [dict(method_sr=60, json_keys={"baseline": "base_pct"}),
                        dict(method_sr=60), dict(unit="fraction"), dict(method_sr=True),
                        dict(method_sr=float("nan")), dict(json_path="../outside.json")]:
            self.assertTrue(check({**row, **changes}))
        for val in [None, float("inf"), float("nan"), True, -1, 101]:
            self.assertTrue(check(row, val))
        self.assertFalse(check(dict(method_sr=51, unit="count", json_path="raw.json",
                                    json_keys={"method": "count"}, json_units={"method": "count"})))

    def test_gate0(self):
        args = fixture()["probe"]["inputs"]
        self.assertTrue(harness.evaluate_gate0_probe(**args)["gate0_passed"])
        for changes in (dict(probe_seeds=[]), dict(probe_state_ids=None),
                        dict(tier1_holdout_seeds=[1]), dict(holdout_state_ids=["a"]),
                        dict(baseline_srs={"only": .3}), dict(probe_seeds=[1, 1])):
            with self.assertRaises((ValueError, AssertionError)):
                harness.evaluate_gate0_probe(**{**args, **changes})

    def test_g37(self):
        run = harness.verify_g37_twin_positive_control
        never = lambda p, r: False
        res = run(never, p_true=[.5]*3, n_real=1, n_proxy=1, n_reps=300, seed=17)
        self.assertEqual((res["valid_reps"], res["degenerate_reps"]), (178, 122))
        self.assertEqual(res["max_allowed_type1"], .04)
        self.assertFalse(res["g37_release_ok"])
        self.assertEqual(run(never, p_true=[0, 0])["calibration"], "INSUFFICIENT")
        self.assertEqual(run(never, p_true=[0, 1], n_reps=8)["calibration"], "INSUFFICIENT")
        params = dict(p_true=[0, 1], n_reps=200, bad_order=[1, 0])
        self.assertFalse(run(never, **params)["g37_release_ok"])
        self.assertEqual(run(lambda p, r: True, **params)["calibration"], "EXCEEDED")
        good = run(lambda p, r: bool(p[0] > p[1]), **params)
        self.assertTrue(good["g37_release_ok"])
        self.assertEqual(good["bad_hits"], 200)
        self.assertLess(good["conditional_ci95"][1], .04)
        with self.assertRaises(ValueError):
            run(never, p_true=[.5, .5], bad_order=[1, 0])

    def test_g38(self):
        base = dict(source_arxiv_id="2611.12345", source_table_or_fig="Table 2",
                    extracted_metric_col="SR", is_authors_primary_method=True, n_real=12,
                    n_real_provenance="caption", n_proxy_rollouts=40, omitted_sibling_cols=[],
                    truth_group="a", truth_vector=[0, 1])
        def check(data):
            store(self.tmp / "data_public" / "x.json", data)
            report = audit.Report("test")
            audit.check_public_data_provenance(self.tmp, report)
            return report.errors
        self.assertFalse(check([base]))
        self.assertFalse(check(dict(defaults=base, panels=[{"label": "a"}, {"label": "b"}])))
        self.assertTrue(check([base, {}]))
        for delta in [dict(n_real=True), dict(n_proxy_rollouts=0), dict(source_arxiv_id="fake"),
                      dict(is_authors_primary_method=False), dict(truth_group="b"),
                      dict(n_real=42)]:
            self.assertTrue(check([base, {**base, **delta}]))
        self.assertFalse(check([{**base, "is_authors_primary_method": False, "use": "diagnostic"}]))

    def test_budget_and_missing_checks(self):
        row = fixture()
        row["plan"]["statistical"] = True
        self.assertEqual(batch.card(row)["decision"], "HOLD")
        row["pilot"]["g37"] = {"g37_release_ok": True}
        self.assertEqual(batch.card(row)["decision"], "WRITE_CANDIDATE")
        self.cfg.mode = "explore"
        folder = self.cfg.state / "TEST" / "v1"
        row["pilot"]["cost"] = 6
        store(folder / "work.json", {k: v for k, v in row.items() if k not in ("result", "checks")})
        result = batch.route(dict(id="TEST", version="v1"), self.cfg)
        self.assertEqual(result["decision"], "HOLD")
        self.assertFalse(queue.REVIEW_QUEUE_FILE.exists())

    def test_queue_replay(self):
        q = queue.manage_review_queue
        self.assertNotEqual(q("enqueue", "X"), 0)
        self.assertEqual(q("enqueue", "X", version="old"), 0)
        self.assertEqual(q("resolve", "X", version="old", verdict="PASS"), 0)
        self.assertEqual(q("enqueue", "X", version="new"), 0)
        self.assertEqual(q("enqueue", "X", version="new"), 0)
        self.assertNotEqual(q("resolve", "X", version="old", verdict="PASS"), 0)
        self.assertNotEqual(q("resolve", "X", version="new", role="controller", verdict="PASS"), 0)
        latest = queue._read_reviews(queue.REVIEW_QUEUE_FILE)["items"][-1]
        self.assertEqual((latest["status"], latest["verdict"]), ("PENDING", ""))
        for _ in range(2):
            self.assertEqual(q("resolve", "X", version="new", verdict="PASS"), 0)
        self.assertNotEqual(q("resolve", "X", version="new", verdict="FAIL"), 0)

    def test_queue_contention_and_recovery(self):
        path = queue.REVIEW_QUEUE_FILE
        q = queue.manage_review_queue
        with ThreadPoolExecutor(max_workers=4) as workers:
            self.assertEqual(list(workers.map(lambda i: q("enqueue", f"T{i}", version="v"), range(16))), [0]*16)
        self.assertEqual(len(queue._read_reviews(path)["items"]), 16)
        valid = path.read_bytes()
        path.write_text("{")
        self.assertEqual(q("enqueue", "T", version="v"), 4)
        self.assertEqual(path.read_text(), "{")
        self.assertEqual(q("restore"), 0)
        self.assertEqual(path.read_bytes(), valid)
        self.assertNotEqual(q("restore"), 0)
        self.assertTrue(list(self.tmp.glob("*.corrupt.*")))

    def test_read_only(self):
        self.cfg.mode = "survey"
        self.assertEqual(batch.route(fixture(), self.cfg)["missing"], [])
        self.cfg.mode = "review"
        row = fixture()
        self.assertEqual(batch.route(row, self.cfg)["decision"], "WRITE_CANDIDATE")
        row["result"]["ci"] = [-3, 19]
        self.assertEqual(batch.route(row, self.cfg)["decision"], "HOLD")
        row["checks"]["one_test"] = dict(test="paired", cost_cap=2, if_pass="consider", if_fail="stop")
        self.assertEqual(batch.card(row)["decision"], "ONE_TEST")
        row["result"]["guard_ok"] = False
        self.assertEqual(batch.card(row)["decision"], "STOP")
        self.assertEqual(batch.card(dict(id="screenshot"))["expectation"], "未知")
        self.assertFalse(list(self.tmp.iterdir()))

    def test_entry_guards(self):
        for cmd in ["scripts/ledger_cli.py lessons --sync-digest",
                    "scripts/offline_queue/wait_job_done.py --alloc-l40s-slot test",
                    "scripts/offline_queue/colab_exec.py exec test",
                    "scripts/offline_queue/l40s_exec.py exec test",
                    "experiments/common/gpu_queue_runner.py add --id dummy --cmd test",
                    "scripts/run_p_accept_gate.py evaluate missing.pdf"]:
            proc = subprocess.run([sys.executable, *cmd.split()], env={**os.environ, "AUTO_RESEARCH_MODE": "review"},
                                  capture_output=True, text=True, cwd=self.real_root)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("require", proc.stderr)

    def test_lane(self):
        self.assertEqual(queue.enroll_nv_lane("NV1", "a"), 0)
        self.assertNotEqual(queue.enroll_nv_lane("NV1", "wrong", retire=True), 0)
        self.assertEqual(queue.enroll_nv_lane("NV1", "a", retire=True), 0)
        self.assertEqual(queue.load_nv_lanes(), [])

    def test_batch(self):
        self.make_experiment()
        cfg = self.cfg
        cfg.mode = "explore"
        cfg.worker = self.tmp / "mock.py"
        cfg.worker.write_text(
            "import sys,json,pathlib\n"
            "p=json.load(sys.stdin)\n"
            "d=pathlib.Path(__file__).parent\n"
            "with (d/'calls').open('a') as f: print(p['action'],file=f)\n"
            "print(json.dumps(json.loads((d/'answers').read_text()).get(p['action'],{'mock':True})))\n")
        store(self.tmp / "answers", fixture())
        row = dict(id="TEST", version="v1")
        for role in ("auditor", "controller"):
            pending = batch.route(row, cfg)
            self.assertEqual(pending["action"], "WAIT_" + role.upper())
            self.assertEqual(batch.route(row, cfg), pending)
            self.assertEqual(queue.manage_review_queue("resolve", "TEST", role,
                             version=pending["evidence_version"], verdict="PASS"), 0)
        saved = batch.route(row, cfg)
        self.assertEqual(saved["decision"], "WRITE_CANDIDATE")
        self.assertEqual(batch.route(row, cfg), saved)
        with self.assertRaises(ValueError):
            batch.route({**row, "plan": {}}, cfg)
        calls = self.tmp / "calls"
        self.assertEqual(calls.read_text().splitlines(), list(batch.FIELDS))
        cfg.mode, cfg.scope = "write", "draft"
        with self.assertRaises(ValueError):
            batch.route({**row, "authorize": saved["token"]}, cfg)
        cfg.authorize = [saved["token"]]
        self.assertEqual(batch.route(row, cfg)["action"], "DELIVERED")
        self.assertEqual(batch.route(row, cfg)["action"], "ALREADY_DELIVERED")
        self.assertEqual(calls.read_text().splitlines(), list(batch.FIELDS) + ["draft"])
        print("MOCK_ACTIONS", calls.read_text().splitlines(), "files",
              sorted(p.name for p in (cfg.state / "TEST/v1").iterdir()))

    def test_batch_follow(self):
        self.make_experiment()
        # Simulate the local agent producing receipts while the router waits.
        inbox = self.tmp / "in.jsonl"
        inbox.write_text(json.dumps(dict(id="TASK", version="v2")) + "\n" +
                         json.dumps(dict(id="OTHER", version="v2", brief={**fixture()["brief"], "covered": True})))
        calls = []
        def respond(_):
            folder = self.tmp / "run/TASK/v2"
            for stage in batch.FIELDS:
                request = folder / f"{stage}.request.json"
                receipt = folder / f"{stage}.json"
                if request.exists() and not receipt.exists():
                    calls.append(stage)
                    store(receipt, fixture()[stage])
                    return
            rec = queue._read_reviews(queue.REVIEW_QUEUE_FILE)["items"][-1]
            self.assertEqual(rec["status"], "PENDING")
            calls.append(rec["role"])
            with contextlib.redirect_stdout(io.StringIO()):
                queue.manage_review_queue("resolve", "TASK", role=rec["role"],
                                          version=rec["version"], verdict="PASS")
        out = io.StringIO()
        argv = ["router", "explore", str(inbox), "--state", str(self.tmp / "run"), "--follow-sec", "30"]
        with patch.object(sys, "argv", argv), patch.object(batch.time, "sleep", respond), contextlib.redirect_stdout(out):
            self.assertEqual(batch.main(), 0)
        events = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual([x["decision"] for x in events if "decision" in x], ["STOP", "WRITE_CANDIDATE"])
        self.assertEqual(calls, ["brief", "plan", "probe", "pilot", "auditor", "controller", "result", "checks"])
        self.assertFalse(list(self.tmp.rglob("draft*")))

    def test_worker_failure_does_not_respawn(self):
        self.cfg.mode = "explore"
        self.cfg.worker = self.tmp / "fail.py"
        self.cfg.worker.write_text("raise SystemExit(3)")
        row = dict(id="T", version="v1")
        with self.assertRaises(ValueError):
            batch.route(row, self.cfg)
        with self.assertRaisesRegex(ValueError, "reconcile"):
            batch.route(row, self.cfg)
        self.assertFalse(queue.REVIEW_QUEUE_FILE.exists())

    def test_batch_authorized_subset(self):
        self.make_experiment()
        cfg = self.cfg
        cfg.mode, cfg.scope = "write", "outline"
        for iid in ("A", "B", "C"):
            data = fixture(iid)
            token = f"{iid}@{batch.digest(data)}"
            store(cfg.state / iid / "v1/work.json", data)
            store(cfg.state / iid / "v1/card.json", dict(batch.card(data), token=token))
            if iid != "C":
                cfg.authorize.append(token)
        for iid in ("A", "B"):
            event = batch.route(dict(id=iid, version="v1"), cfg)
            self.assertEqual(event["action"], "WAIT_OUTLINE")
        with self.assertRaises(ValueError):
            batch.route(dict(id="C", version="v1"), cfg)
        self.assertEqual(len(list(self.tmp.rglob("outline.request.json"))), 2)
        store(self.tmp / "experiments/mock/value.json", dict(delta_pp=12))
        with self.assertRaisesRegex(ValueError, "G1"):
            batch.route(dict(id="A", version="v1"), cfg)

    def test_full_review_receipt(self):
        # No actual manuscript or evaluator. A fixture byte string binds the CLI token.
        folder = self.tmp / "experiments/demo"
        store(folder / "audit_manifest.json", dict(idea_id="TEST"))
        candidate = folder / "fixture.md"
        candidate.write_bytes(b"dummy")
        token = "TEST@" + hashlib.sha256(candidate.read_bytes()).hexdigest()
        args = ["gate", "evaluate", str(candidate), "--authorize-evaluate", token]
        def fake(cmd, **kwargs):
            out = Path(cmd[cmd.index("--out") + 1])
            out.touch()
            store(out.with_suffix(".json"), {"protocol_receipt": {"compliant": True}})
            return 0
        with patch.object(gate, "ROOT", self.tmp), patch.object(sys, "argv", args), \
                patch.dict(os.environ, AUTO_RESEARCH_MODE="write"), \
                patch.object(gate, "find_p_accept_exe", return_value=Path("mock")), \
                patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0)), \
                patch.object(subprocess, "call", side_effect=fake) as invoked:
            self.assertEqual(gate.main(), 0)
            self.assertEqual(gate.main(), 0)
            self.assertEqual(invoked.call_count, 1)
            candidate.write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                gate.main()
            self.assertEqual(invoked.call_count, 1)

    def test_mixed_inbox(self):
        path = self.tmp / "batch.jsonl"
        path.write_text("{bad\n" + json.dumps(fixture()) + "\n")
        out = io.StringIO()
        with patch.object(sys, "argv", ["batch", "review", str(path)]), contextlib.redirect_stdout(out):
            self.assertEqual(batch.main(), 1)
        self.assertIn("WRITE_CANDIDATE", out.getvalue())


if __name__ == "__main__":
    unittest.main()
