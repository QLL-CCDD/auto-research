"""No real ledger writes, GPU jobs, manuscripts or external calls."""
import contextlib
import io
import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time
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


def paper_fixture(hypothesis="Same progress hides different remaining control authority"):
    return dict(hypothesis=hypothesis, importance="failed recovery", delta="delayed effect under matched progress",
                simple="direct recurrent classifier", prediction="gap on delayed actions",
                falsifier="rule ties", transfer="hold out new targets",
                anchor=dict(venue="Test 2026", url="https://example.org/a", locator="Table 1", finding="action gap"),
                nearest=dict(url="https://example.org/b", locator="Sec 3", finding="immediate response"))


def review_fixture():
    return dict(verdict="test", evidence="matched_public", source="fixture Table 1", loss_value=8, unit="pp",
                boundary="no delayed outcomes", objection="more supervision", control="label-matched GRU",
                negative="no effect on instantaneous actions", holdout="new task", feasibility="existing setup")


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


def receipts(iid="TEST"):
    """Work-request receipts for the three stages, built from the same fixture."""
    row = fixture(iid)
    return {"scope": dict(brief=row["brief"], plan=row["plan"]),
            "probe": dict(probe=row["probe"], pilot=row["pilot"]),
            "confirm": dict(result=row["result"])}


def controller_checks(folder, version, iid="TEST"):
    store(folder / "checks.json", dict(fixture(iid)["checks"], evidence_version=version, reviewer="controller-hub"))


class Tests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        for obj, name, value in [(queue, "REVIEW_QUEUE_FILE", self.tmp / "queue.json"),
                                 (queue, "STATE_DIR", self.tmp / "hub"),
                                 (queue, "NV_LANES_FILE", self.tmp / "lanes.json"),
                                 (audit, "ROOT", self.tmp), (batch, "ROOT", self.tmp)]:
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        # Never read the office machine's real Codex control root or threads from a test.
        env = patch.dict(os.environ, {"AUTO_RESEARCH_WATCH_DIR": str(self.tmp / "no_watch"),
                                      "CODEX_HOME": str(self.tmp / "no_codex")})
        env.start()
        self.addCleanup(env.stop)
        self.real_root = Path(__file__).resolve().parents[1]
        (self.tmp / "hub").mkdir()
        (self.tmp / "hub/lead_controller_id.txt").write_text("controller-hub\n", encoding="utf-8")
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
        def check(data, strict=False, errors_only=False):
            store(self.tmp / "data_public" / "x.json", data)
            report = audit.Report("test")
            audit.check_public_data_provenance(self.tmp, report, strict=strict)
            return report.errors if errors_only else report.errors + report.warns
        self.assertFalse(check([base]))
        self.assertFalse(check(dict(defaults=base, panels=[{"label": "a"}, {"label": "b"}])))
        self.assertTrue(check([base, {}]))
        for delta in [dict(n_real=True), dict(n_proxy_rollouts=0), dict(source_arxiv_id="fake"),
                      dict(is_authors_primary_method=False), dict(truth_group="b"),
                      dict(n_real=42)]:
            self.assertTrue(check([base, {**base, **delta}]))
        self.assertFalse(check([{**base, "is_authors_primary_method": False, "use": "diagnostic"}]))
        # History stays readable: counts and core gaps are warnings until a manuscript depends on them.
        no_source = {k: v for k, v in base.items() if k != "source_arxiv_id"}
        self.assertFalse(check([no_source], errors_only=True))
        self.assertTrue(check([no_source], strict=True, errors_only=True))
        self.assertFalse(check([{**base, "truth_group": ""}], strict=True, errors_only=True))
        # A table's own keys reach its rows; siblings never lend fields.
        table = {k: v for k, v in base.items() if k not in ("n_real", "truth_vector")}
        self.assertFalse(check({"t": dict(table, tasks=[{"n_real": 12}, {"n_real": 12}])}))
        self.assertTrue(check([base, {"n_real": 12}], strict=True, errors_only=True))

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
        self.assertFalse([x for x in self.tmp.iterdir() if x.name != "hub"])

    def test_entry_guards(self):
        for cmd in ["scripts/ledger_cli.py lessons --sync-digest",
                    "scripts/offline_queue/wait_job_done.py --alloc-l40s-slot test",
                    "experiments/common/l40s_bridge.py run test",
                    "experiments/common/enqueue_p48_p49.py",
                    "experiments/common/enqueue_p69.py",
                    "experiments/common/enqueue_p72.py",
                    "experiments/common/enqueue_p73.py",
                    "experiments/common/gpu_queue_runner.py add --id dummy --cmd test",
                    "scripts/run_p_accept_gate.py evaluate missing.pdf"]:
            proc = subprocess.run([sys.executable, *cmd.split()], env={**os.environ, "AUTO_RESEARCH_MODE": "review"},
                                  capture_output=True, text=True, cwd=self.real_root)
            self.assertEqual(proc.returncode, 2, f"{cmd}: {proc.stderr}")
            self.assertIn("require", proc.stderr)

    def test_lane(self):
        self.assertEqual(queue.enroll_nv_lane("NV1", "a"), 0)
        self.assertNotEqual(queue.enroll_nv_lane("NV1", "wrong", retire=True), 0)
        self.assertEqual(queue.enroll_nv_lane("NV1", "a", retire=True), 0)
        self.assertEqual(queue.load_nv_lanes(), [])

        # A direction thread on another runtime (Codex desktop driving a host) is listed from its batch state, not
        # reported as a missing Antigravity transcript, and its id is never scanned as an Antigravity inbox.
        sd = self.tmp / "gpt_watch/GPT-D01/QA/state"
        store(sd / "batch_ledger.json", dict(active={"G-D01-1": {}}, completed={}, refills=[]))
        self.assertEqual(queue.enroll_nv_lane("GPT-D01", "019b2f00-thread", "接触切换", runtime="codex", state=str(sd)), 0)
        self.assertEqual(queue.enroll_nv_lane("NV2", "b"), 0)
        self.assertEqual(queue.enroll_nv_lane("GPT-D02", "t2", runtime="Codex!"), 2)
        rec = {x["name"]: x for x in queue.load_lane_records()}
        self.assertEqual((rec["GPT-D01"]["runtime"], rec["GPT-D01"]["state"]), ("codex", str(sd)))
        self.assertEqual((rec["NV2"]["runtime"], rec["NV2"]["state"]), ("antigravity", ""))
        self.assertEqual(sorted(queue.load_nv_lanes()), [("GPT-D01", "gpt-d01", "019b2f00-thread"), ("NV2", "nv2", "b")])
        # Re-enrolling the same thread for its next batch moves the state and keeps the runtime.
        sd2 = self.tmp / "gpt_watch/GPT-D01/QB/state"
        self.assertEqual(queue.enroll_nv_lane("GPT-D01", "019b2f00-thread", state=str(sd2)), 0)
        rec = {x["name"]: x for x in queue.load_lane_records()}
        self.assertEqual((rec["GPT-D01"]["runtime"], rec["GPT-D01"]["state"]), ("codex", str(sd2)))
        import urllib.request
        sd3 = self.tmp / "gpt_watch/GPT-D01/QC/state"
        sd3.mkdir(parents=True)
        (sd3 / "batch_ledger.json").write_text("bad", encoding="utf-8")
        for state, want in ((sd2, "no batch ledger yet"), (sd3, "batch ledger unreadable (see [5])"),
                            (sd, "active=1 agents=0 unclaimed=0 frozen=0")):
            queue.enroll_nv_lane("GPT-D01", "019b2f00-thread", state=str(state))
            buf = io.StringIO()
            with patch.object(queue, "get_l40s_status", return_value={"jobs": []}), \
                    patch.object(urllib.request, "build_opener", side_effect=OSError("offline")), \
                    patch.object(queue, "_scan_undelivered_for_cid", wraps=queue._scan_undelivered_for_cid) as scan, \
                    contextlib.redirect_stdout(buf):
                self.assertEqual(queue.check_nv_stalls(), 0)
            out = buf.getvalue()
            self.assertIn(f"[CODEX] GPT-D01 (019b2f00-thread) | state={state} | {want}", out)
            self.assertNotIn("MISSING transcript (019b2f00-thread)", out)
            self.assertIn("[NV2] MISSING transcript (b)", out)  # Antigravity lanes are checked as before
            self.assertIn("all 1 active Antigravity lanes", out)  # the Codex lane is not counted as checked here
            self.assertIn("1 other-runtime lanes are listed above", out)
            self.assertNotIn("019b2f00-thread", [c.args[1] for c in scan.call_args_list])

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
        store(self.tmp / "answers", receipts())
        row = dict(id="TEST", version="v1")
        for role in ("auditor", "controller"):
            pending = batch.route(row, cfg)
            self.assertEqual(pending["action"], "WAIT_" + role.upper())
            self.assertEqual(batch.route(row, cfg), pending)
            if role == "controller":
                controller_checks(cfg.state / "TEST/v1", pending["evidence_version"])
            self.assertEqual(queue.manage_review_queue("resolve", "TEST", role,
                             version=pending["evidence_version"], verdict="PASS"), 0)
        saved = batch.route(row, cfg)
        self.assertEqual(saved["decision"], "WRITE_CANDIDATE")
        self.assertEqual(batch.route(row, cfg), saved)
        with self.assertRaises(ValueError):
            batch.route({**row, "plan": {}}, cfg)
        calls = self.tmp / "calls"
        self.assertEqual(calls.read_text().splitlines(), list(batch.STAGES))
        cfg.mode, cfg.scope = "write", "draft"
        with self.assertRaises(ValueError):
            batch.route({**row, "authorize": saved["token"]}, cfg)
        cfg.authorize = [saved["token"]]
        self.assertEqual(batch.route(row, cfg)["action"], "DELIVERED")
        self.assertEqual(batch.route(row, cfg)["action"], "ALREADY_DELIVERED")
        self.assertEqual(calls.read_text().splitlines(), list(batch.STAGES) + ["draft"])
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
            for stage in batch.STAGES:
                request = folder / f"{stage}.request.json"
                receipt = folder / f"{stage}.json"
                if request.exists() and not receipt.exists():
                    calls.append(stage)
                    key = json.loads(request.read_text())["key"]
                    answer = dict(receipts()[stage], key=key)
                    if stage == "scope":
                        answer["brief"].update(paper=paper_fixture(), paper_review=review_fixture())
                    store(receipt, answer)
                    return
            rec = queue._read_reviews(queue.REVIEW_QUEUE_FILE)["items"][-1]
            self.assertEqual(rec["status"], "PENDING")
            calls.append(rec["role"])
            if rec["role"] == "controller":
                controller_checks(folder, rec["version"])
            with contextlib.redirect_stdout(io.StringIO()):
                queue.manage_review_queue("resolve", "TASK", role=rec["role"],
                                          version=rec["version"], verdict="PASS")
        out = io.StringIO()
        argv = ["router", "explore", str(inbox), "--state", str(self.tmp / "run"), "--follow-sec", "30"]
        with patch.object(sys, "argv", argv), patch.object(batch.time, "sleep", respond), contextlib.redirect_stdout(out):
            self.assertEqual(batch.main(), 0)
        events = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertEqual([x["decision"] for x in events if "decision" in x], ["STOP", "WRITE_CANDIDATE"])
        self.assertEqual(calls, ["scope", "probe", "auditor", "confirm", "controller"])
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

    def test_gate_anti_spoofing_booleans(self):
        # 1) Spoofed duel_passed=True when ours_sr fails to beat baseline/ablation by +5pp -> rejected
        bad_probe = dict(fixture()["probe"], ours_sr=0.52, ablation_sr=0.51, duel_passed=True)
        self.assertFalse(batch.validate_probe(bad_probe))
        # 2) Spoofed G37 boolean or inflated ceiling in explore mode -> rejected
        self.assertFalse(batch.validate_g37({"g37_release_ok": True}, strict_full=True))
        fake_g37 = {
            "n_reps": 200, "valid_reps": 200, "degenerate_reps": 0, "false_rejects": 25,
            "bad_hits": 195, "max_allowed_type1": 0.25, "min_power": 0.80,
            "bad_order": [1, 0], "g37_release_ok": True,
        }
        self.assertFalse(batch.validate_g37(fake_g37, strict_full=False))
        row = fixture()
        row["plan"]["statistical"] = True
        row["pilot"]["g37"] = fake_g37
        self.assertEqual(batch.card(row)["decision"], "HOLD")
        # 3) Spoofed preflight_ok=True when underlying manifest fails G1 -> blocked immediately at plan
        self.make_experiment()
        store(self.tmp / "experiments/mock/value.json", dict(delta_pp=99))
        cfg = self.cfg
        cfg.mode = "explore"
        key = f"SPOOF@{batch.digest(dict(id='SPOOF', version='v1'))}:scope"
        store(cfg.state / "SPOOF/v1/scope.json", dict(receipts("SPOOF")["scope"], key=key))
        with self.assertRaisesRegex(ValueError, "G1"):
            batch.route(dict(id="SPOOF", version="v1"), cfg)
        self.assertFalse((cfg.state / "SPOOF/v1/probe.request.json").exists())

    def test_incoming_extractor_and_dedup(self):
        from scripts import research_consumer as consumer
        log_p = self.tmp / "screenshot_note.txt"
        log_p.write_text("Observed +9.5 pp over baseline, screenshots attached.", encoding="utf-8")
        recs = consumer.extract_incoming_record(log_p, repo_root=self.tmp)
        self.assertEqual(recs[0]["result"]["estimate"], 9.5)
        self.assertEqual(batch.card(recs[0])["decision"], "HOLD")
        # Mechanism deduplication drops buzzword-renamed duplicates
        c1 = {"id": "A1", "topic": "contact burst delay recovery pid shuffle"}
        c2 = {"id": "A2", "topic": "embodied robotic vla contact burst delay recovery pid shuffle"}
        kept, dropped = consumer.deduplicate_candidates([c1, c2], repo_root=self.tmp)
        self.assertEqual([x["id"] for x in kept], ["A1"])
        self.assertEqual(len(dropped), 1)

    def test_e2e_12_item_mixed_batch_and_selective_write_replay(self):
        from scripts import research_consumer as consumer
        qdir = self.tmp / "isolated_queue"
        sdir = self.tmp / "batch_state"
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "early_auditor_id.txt").write_text("00773743-61af-49e6-9369-02d3f1c9f587\n", encoding="utf-8")
        (qdir / "lead_controller_id.txt").write_text("7d32f4f4-2eb3-45c9-bbad-207d030da53d\n", encoding="utf-8")

        # Seed an old resolved v0 review on SIM-06 so a late v0 PASS will be tested against SUPERSEDED
        env_explore = {**os.environ, "AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_QUEUE_DIR": str(qdir)}
        for cmd_args in [
            ["--enqueue-review", "SIM-06", "--role", "auditor", "--evidence-version", "v0_old_hash"],
            ["--resolve-review", "SIM-06", "--role", "auditor", "--evidence-version", "v0_old_hash", "--verdict", "HOLD"],
        ]:
            r0 = subprocess.run(
                [sys.executable, "-X", "utf8", str(self.real_root / "scripts/offline_queue/wait_job_done.py"), *cmd_args],
                env=env_explore, capture_output=True, text=True,
            )
            self.assertEqual(r0.returncode, 0, r0.stderr)

        ideas_rows = [
            {"id": "SIM-01", "version": "v1", "topic": "alpha collision already solved"},
            {"id": "SIM-02", "version": "v1", "topic": "beta probe ceiling saturated"},
            {"id": "SIM-03", "version": "v1", "topic": "gamma pilot exhausts confirm budget"},
            {"id": "SIM-04", "version": "v1", "topic": "delta statistical spoofed g37 boolean"},
            {"id": "SIM-05", "version": "v1", "topic": "epsilon ci straddles threshold one test"},
            {"id": "SIM-06", "version": "v1", "topic": "zeta contact burst phase recovery late review"},
            {"id": "SIM-07", "version": "v1", "topic": "eta executor crash during paid pilot"},
            {"id": "SIM-08", "version": "v1", "topic": "theta crash after disk stage then statistical pass"},
            {"id": "SIM-09", "version": "v1", "topic": "iota auditor holds temporarily without blocking others"},
            {"id": "SIM-10", "version": "v1", "topic": "kappa independent auditor stops mirage"},
            {"id": "SIM-11", "version": "v1", "topic": "lambda missing independent replay confirmation"},
            {"id": "SIM-12", "version": "v1", "topic": "embodied robotic vla novel zeta contact burst phase recovery late review"},
        ]
        inbox_p = self.tmp / "pool_12.jsonl"
        inbox_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ideas_rows) + "\n", encoding="utf-8")

        sim_spec = {
            "ideas": {
                "SIM-01": {"covered": True},
                "SIM-02": {"probe_fail": True},
                "SIM-03": {"cost_cap": 6.0, "pilot_cost": 4.5, "confirm_cost_cap": 2.5},
                "SIM-04": {"statistical": True, "fake_g37_bool_only": True},
                "SIM-05": {
                    "cost_cap": 6.0, "final_cost": 4.2, "final_estimate": 7.5, "final_ci": [3.2, 11.8],
                    "one_test": {
                        "test": "扩跑 100 独立接触初态配对验证",
                        "cost_cap": 1.5,
                        "if_pass": "CI 下界 >= 5pp 升 WRITE_CANDIDATE",
                        "if_fail": "CI 下界 < 5pp 停止该切口",
                    },
                },
                "SIM-06": {
                    "final_estimate": 8.4, "final_ci": [5.8, 11.0],
                    "inject_stale_pass_version": "v0_old_hash",
                },
                "SIM-07": {"probe": {"fail_exit_code": 13}},
                "SIM-08": {
                    "statistical": True,
                    "final_estimate": 9.0, "final_ci": [6.1, 11.9],
                    "probe": {"crash_after_disk_stage": True},
                },
                "SIM-09": {
                    "final_estimate": 7.8, "final_ci": [5.3, 10.3],
                    "review_verdicts": {"auditor": "WAIT", "controller": "PASS"},
                },
                "SIM-10": {"review_verdicts": {"auditor": "STOP"}},
                "SIM-11": {"checks": {"receipt_overrides": {"replayed": False}}},
            }
        }
        spec_p = self.tmp / "sim_spec.json"
        store(spec_p, sim_spec)

        # Phase 1: Run consumer until SIM-08 crashes after staging probe artifact on disk (simulates process crash!)
        p1 = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py"),
                "run-batch", str(inbox_p), "--state", str(sdir), "--queue-dir", str(qdir),
                "--work-root", str(self.tmp), "--max-active", "3", "--batch-budget-gpuh", "100", "--backend", "sim",
                "--sim-spec", str(spec_p), "--stop-after-ticks", "25",
            ],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        # Verify SIM-08 staged artifact exists before restart
        # Remove the crash flag so on restart reconciliation promotes the already-landed disk artifact without re-running probe
        sim_spec["ideas"]["SIM-08"]["probe"]["crash_after_disk_stage"] = False
        store(spec_p, sim_spec)

        # Phase 2: Restart consumer while SIM-09 is still waiting on auditor -> verify other items finish non-blocking!
        p2 = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py"),
                "run-batch", str(inbox_p), "--state", str(sdir), "--queue-dir", str(qdir),
                "--work-root", str(self.tmp), "--max-active", "3", "--batch-budget-gpuh", "100", "--backend", "sim",
                "--sim-spec", str(spec_p),
            ],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        mid_ledger = json.loads((sdir / "batch_ledger.json").read_text(encoding="utf-8"))
        # SIM-09 is waiting on auditor, yet 9 other cards (including SIM-10 and SIM-11 queued AFTER SIM-09!) already finished!
        self.assertIn("SIM-09@v1", mid_ledger["active"])
        self.assertEqual(len(mid_ledger["completed"]), 9)
        self.assertEqual(len(mid_ledger["isolated_errors"]), 1)
        self.assertEqual(mid_ledger["isolated_errors"][0]["id"], "SIM-07")

        # Phase 3: Auditor replies PASS for SIM-09 -> consumer finishes SIM-09 cleanly
        sim_spec["ideas"]["SIM-09"]["review_verdicts"]["auditor"] = "PASS"
        store(spec_p, sim_spec)
        p3 = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py"),
                "run-batch", str(inbox_p), "--state", str(sdir), "--queue-dir", str(qdir),
                "--work-root", str(self.tmp), "--max-active", "3", "--batch-budget-gpuh", "100", "--backend", "sim",
                "--sim-spec", str(spec_p),
            ],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(p3.returncode, 0, p3.stderr)
        fin_ledger = json.loads((sdir / "batch_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(fin_ledger["active"], [])
        self.assertEqual(len(fin_ledger["completed"]), 10)
        self.assertEqual(fin_ledger["duplicate_paid_dispatches"], 0)
        self.assertEqual(fin_ledger["recovered_from_disk"], 1)
        self.assertEqual(fin_ledger["stale_reviews_blocked"], 2)
        self.assertTrue(all(c == 1 for c in fin_ledger["paid_dispatches"].values()))
        # Zero manuscript files created during exploration!
        self.assertEqual(list(self.tmp.rglob("manuscript_sim")), [])

        decisions = {
            k.split("@")[0]: json.loads((sdir / k.split("@")[0] / "v1" / "card.json").read_text(encoding="utf-8"))["decision"]
            for k in fin_ledger["completed"]
        }
        self.assertEqual(decisions, {
            "SIM-01": "STOP",
            "SIM-02": "STOP",
            "SIM-03": "HOLD",
            "SIM-04": "HOLD",
            "SIM-05": "ONE_TEST",
            "SIM-06": "WRITE_CANDIDATE",
            "SIM-08": "WRITE_CANDIDATE",
            "SIM-09": "WRITE_CANDIDATE",
            "SIM-10": "STOP",
            "SIM-11": "HOLD",
        })

        # Phase 4: 3 WRITE_CANDIDATEs exist (SIM-06, SIM-08, SIM-09); authorize ONLY 2 (SIM-06,SIM-08) without manual hash tokens!
        pw = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py"),
                "write-selected", "--state", str(sdir), "--queue-dir", str(qdir),
                "--work-root", str(self.tmp), "--ideas", "SIM-06,SIM-08",
                "--scope", "draft", "--backend", "sim", "--sim-spec", str(spec_p),
            ],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(pw.returncode, 0, pw.stderr)
        self.assertTrue((self.tmp / "experiments/sim_sim_06/manuscript_sim/draft_SIM-06_v1.md").is_file())
        self.assertTrue((self.tmp / "experiments/sim_sim_08/manuscript_sim/draft_SIM-08_v1.md").is_file())
        # Third candidate SIM-09 MUST have ZERO requests, ZERO receipts, and ZERO manuscript files!
        self.assertFalse((sdir / "SIM-09/v1/draft.request.json").exists())
        self.assertFalse((sdir / "SIM-09/v1/draft.json").exists())
        self.assertFalse((self.tmp / "experiments/sim_sim_09/manuscript_sim").exists())

        # Phase 5: Tamper underlying raw metric on SIM-06 -> old card/authorization MUST NOT be reusable!
        raw06 = self.tmp / "experiments/sim_sim_06/results/raw_metrics.json"
        d06 = json.loads(raw06.read_text(encoding="utf-8"))
        d06["method_sr_pct"] += 3.0
        store(raw06, d06)
        pw_tampered = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py"),
                "write-selected", "--state", str(sdir), "--queue-dir", str(qdir),
                "--work-root", str(self.tmp), "--ideas", "SIM-06",
                "--scope", "revise", "--backend", "sim", "--sim-spec", str(spec_p),
            ],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertNotEqual(pw_tampered.returncode, 0)
        self.assertFalse((self.tmp / "experiments/sim_sim_06/manuscript_sim/revise_SIM-06_v1.md").exists())

    def test_research_briefs_stay_out_of_writing(self):
        from scripts import research_consumer as consumer
        r_api = subprocess.run(
            [sys.executable, "-X", "utf8", str(self.real_root / "experiments/common/tier1_harness.py"), "--api"],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(r_api.returncode, 0, r_api.stderr)
        self.assertLess(len(r_api.stdout.encode("utf-8")), 4500)
        sdir, qdir = self.tmp / "state_na", self.tmp / "queue_na"
        cfg = SimpleNamespace(mode="explore", state=sdir, authorize=[], worker=None, scope=None, timeout=10)
        ev = batch.route({"id": "ISO-01", "version": "v1", "topic": "contact delay recovery"}, cfg)
        self.assertEqual(ev["action"], "WAIT_SCOPE")
        na = consumer.emit_next_actions(sdir, qdir)
        self.assertEqual(na["count"], 1)
        self.assertEqual(na["actions"][0]["subagent"]["Model"], "inherit")
        brief_txt = Path(na["actions"][0]["brief_path"]).read_text(encoding="utf-8")
        self.assertIn(ev["key"], brief_txt)
        self.assertNotIn("PAPER_WRITING", brief_txt)
        request = json.loads(Path(na["actions"][0]["request_path"]).read_text(encoding="utf-8"))
        self.assertNotIn("PAPER_WRITING", json.dumps(request, ensure_ascii=False))
        # Only probe/confirm take --subagent-model ('pro' / aliases 'neon','gemini-neon' -> 'pro');
        # 'scope' and authorized writing stages stay 'inherit'; 'carbon', 'flash', 'flash_lite' and
        # --scope-subagent-model are rejected BEFORE any request is claimed.
        batch.route({"id": "ISO-02", "version": "v1", "topic": "another"}, cfg)
        for bad_tier in ("carbon", "flash", "flash_lite", "hydrogen", "unknown-model"):
            with self.assertRaisesRegex(ValueError, "subagent_model"):
                consumer.emit_next_actions(sdir, qdir, subagent_model=bad_tier)
        self.assertFalse((sdir / "ISO-02/v1/scope.claim.json").exists())
        with self.assertRaises(TypeError):
            consumer.emit_next_actions(sdir, qdir, subagent_model="pro", scope_subagent_model="pro")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            consumer.main(["next-actions", "--state", str(sdir), "--scope-subagent-model", "pro"])
        self.assertNotEqual(cm.exception.code, 0)
        self.assertFalse((sdir / "ISO-02/v1/scope.claim.json").exists())

        na_scope = consumer.emit_next_actions(sdir, qdir, subagent_model="gemini-neon")
        self.assertEqual([(a["stage"], a["subagent"]["Model"]) for a in na_scope["actions"]], [("scope", "inherit")])
        self.make_experiment()
        store(sdir / "ISO-02/v1/scope.json", dict(receipts("ISO-02")["scope"], key=json.loads((sdir / "ISO-02/v1/scope.request.json").read_text(encoding="utf-8"))["key"]))
        self.assertEqual(batch.route({"id": "ISO-02", "version": "v1", "topic": "another"}, cfg)["action"], "WAIT_PROBE")
        na_probe = consumer.emit_next_actions(sdir, qdir, subagent_model="gemini-neon")
        self.assertEqual([(a["stage"], a["subagent"]["Model"]) for a in na_probe["actions"]], [("probe", "pro")])

        # Authorized writing stages (e.g. draft) remain 'inherit' even when --subagent-model pro is passed.
        store(sdir / "WR-01/v1/card.json", {"decision": "WRITE_CANDIDATE", "token": "WR-01@tok1"})
        store(sdir / "WR-01/v1/draft.request.json", {"action": "draft", "key": "WR-01@tok1:draft", "item": {"id": "WR-01", "version": "v1"}})
        (sdir / "write_grants.jsonl").write_text(json.dumps({"id": "WR-01", "version": "v1", "scope": "draft", "token": "WR-01@tok1"}) + "\n", encoding="utf-8")
        na_draft = consumer.emit_next_actions(sdir, qdir, subagent_model="pro")
        self.assertEqual([(a["id"], a["stage"], a["subagent"]["Model"]) for a in na_draft["actions"]], [("WR-01", "draft", "inherit")])

    def test_stale_receipt_and_preflight_cache(self):
        self.make_experiment()
        cfg = self.cfg
        cfg.mode = "explore"
        row = dict(id="TEST", version="v2")
        folder = cfg.state / "TEST/v2"
        ev = batch.route(row, cfg)
        self.assertEqual(ev["action"], "WAIT_SCOPE")
        # A receipt copied from another version or request is refused, not merged.
        store(folder / "scope.json", dict(receipts()["scope"], key="TEST@old:scope"))
        with self.assertRaisesRegex(ValueError, "does not answer"):
            batch.route(row, cfg)
        store(folder / "scope.json", dict(receipts()["scope"], key=ev["key"]))
        calls = []
        real = audit.audit_dir
        with patch.object(audit, "audit_dir", side_effect=lambda *a, **k: calls.append(1) or real(*a, **k)):
            self.assertEqual(batch.route(row, cfg)["action"], "WAIT_PROBE")
            data = json.loads((folder / "work.json").read_text())
            batch.preflight(data, folder=folder, before_results=True)
            self.assertEqual(len(calls), 1)  # same inputs and files: no second run
            store(self.tmp / "experiments/mock/extra.json", {"changed": True})
            batch.preflight(data, folder=folder, before_results=True)
            self.assertEqual(len(calls), 2)  # evidence changed: re-run

    def test_orchestrator_boundaries(self):
        from scripts import research_consumer as consumer
        A, B = dict(id="A", version="v1", topic="alpha"), dict(id="B", version="v1", topic="beta")
        def run(name, rows, **kw):
            d = self.tmp / name
            d.mkdir(exist_ok=True)
            pool = d / "pool"
            pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with patch.object(consumer, "load_l0_tombstones", return_value=[]):
                return consumer.run_batch_orchestrator(pool, state_dir=d / "s", queue_dir=d / "q", work_root=d / "w", **kw)
        # A driver answering another request is isolated, never stamped into a card.
        drv = self.tmp / "driver.py"
        drv.write_text('import json;print(json.dumps(dict(key="STALE",brief=dict(covered=True))))')
        out = run("driver", [A], live_driver=drv)
        self.assertEqual(out["cards"], [])
        self.assertFalse((self.tmp / "driver/s/A/v1/scope.json").exists())
        run("driver", [A], live_driver=drv)
        self.assertEqual([e["id"] for e in out["ledger"]["isolated_errors"]] or
                         [e["id"] for e in json.loads((self.tmp / "driver/s/batch_ledger.json").read_text())["isolated_errors"]], ["A"])
        # A foreign pending ticket in the same queue is never answered by the simulator.
        (self.tmp / "budget/q").mkdir(parents=True)
        with patch.object(queue, "REVIEW_QUEUE_FILE", self.tmp / "budget/q/review_queue.json"), \
                contextlib.redirect_stdout(io.StringIO()):
            queue.manage_review_queue("enqueue", "UNRELATED", "auditor", version="LIVE001", exp_dir="elsewhere")
        out = run("budget", [A, B], backend="sim", max_active=2, batch_budget_gpuh=1)
        foreign = [x for x in queue._read_reviews(self.tmp / "budget/q/review_queue.json")["items"] if x["idea_id"] == "UNRELATED"]
        self.assertEqual(foreign[0]["status"], "PENDING")
        # Budget counts reservations: a 1 GPUh batch with 6 GPUh plans opens no paid request.
        self.assertEqual(out["status"], "BUDGET_EXHAUSTED")
        self.assertEqual(out["ledger"]["paid_dispatches"], {})
        # A 0 GPUh batch still runs 0-GPU scope requests and blocks before paid probe (null brief/plan is treated as missing).
        for tag, row0 in (("budget_zero", dict(A)), ("budget_zero_null", dict(A, brief=None, plan=None))):
            out0 = run(tag, [row0], backend="sim", max_active=1, batch_budget_gpuh=0)
            self.assertEqual(out0["status"], "BUDGET_EXHAUSTED", tag)
            self.assertTrue((self.tmp / f"{tag}/s/A/v1/scope.json").is_file(), tag)
            self.assertFalse((self.tmp / f"{tag}/s/A/v1/probe.request.json").exists(), tag)
        # One GPU slot is shared by probe and confirm.
        out = run("slots", [A, B], backend="sim", max_active=1, batch_budget_gpuh=100)
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(len(out["cards"]), 2)
        # A new version of a finished idea in the same state is explored, not skipped.
        run("versions", [dict(A, brief=dict(fixture()["brief"], covered=True))])
        out = run("versions", [dict(A, version="v2")])
        self.assertTrue((self.tmp / "versions/s/A/v2/scope.request.json").exists())
        # Dropping an active idea from the input does not lose or crash it.
        run("reduced", [A, B])
        out = run("reduced", [B])
        self.assertEqual(sorted(w["id"] for w in out["waiting"]), ["A", "B"])
        # Changing a running item's input keeps the item and its slot; the change is reported, not applied.
        run("changed", [A])
        out = run("changed", [dict(A, topic="alpha changed")])
        self.assertEqual([w["id"] for w in out["waiting"]], ["A"])
        self.assertEqual(out["isolated_errors"], [])
        self.assertEqual(len(out["ledger"]["input_conflicts"]), 1)
        # Two versions of one ID in one batch are reported, not chosen by input order.
        for rows in ([A, dict(A, version="v2")], [dict(A, version="v2"), A]):
            kept, dropped = consumer.deduplicate_candidates(rows, repo_root=self.tmp)
            self.assertEqual((kept, dropped[0]["reason"]), ([], "version_conflict:v1,v2"))

    def test_controller_identity_and_content_cache(self):
        self.make_experiment()
        cfg = self.cfg
        cfg.mode = "explore"
        cfg.worker = self.tmp / "mock.py"
        cfg.worker.write_text("import sys,json,pathlib\np=json.load(sys.stdin)\n"
                              "print(json.dumps(json.loads((pathlib.Path(__file__).parent/'answers').read_text())[p['action']]))\n")
        store(self.tmp / "answers", receipts())
        def to_controller(iid):
            row = dict(id=iid, version="v1")
            ev = batch.route(row, cfg)
            with contextlib.redirect_stdout(io.StringIO()):
                queue.manage_review_queue("resolve", iid, "auditor", version=ev["evidence_version"], verdict="PASS")
            ev = batch.route(row, cfg)
            with contextlib.redirect_stdout(io.StringIO()):
                queue.manage_review_queue("resolve", iid, "controller", version=ev["evidence_version"], verdict="PASS")
            return row, ev["evidence_version"]
        row, ver = to_controller("PRODUCER")
        store(cfg.state / "PRODUCER/v1/checks.json", dict(fixture()["checks"], evidence_version=ver, reviewer="producer"))
        self.assertEqual(batch.route(row, cfg)["reason"], "总控复核人身份不符")
        (self.tmp / "hub/lead_controller_id.txt").unlink()
        row, ver = to_controller("NOHUB")
        store(cfg.state / "NOHUB/v1/checks.json", dict(fixture()["checks"], evidence_version=ver, reviewer="anyone"))
        self.assertEqual(batch.route(row, cfg)["action"], "WAIT_CONTROLLER_ID")
        # Restoring mtime after editing a raw number still invalidates the cache.
        data = json.loads((cfg.state / "NOHUB/v1/work.json").read_text())
        folder = cfg.state / "NOHUB/v1"
        batch.preflight(data, folder=folder)
        raw = self.tmp / "experiments/mock/value.json"
        st = raw.stat()
        store(raw, dict(delta_pp=3))
        os.utime(raw, ns=(st.st_atime_ns, st.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "G1"):
            batch.preflight(data, folder=folder)

    def test_live_handoff_edges(self):
        from scripts import research_consumer as consumer
        sdir, qdir = self.tmp / "s", self.tmp / "q"
        cfg = SimpleNamespace(mode="explore", state=sdir, authorize=[], worker=None, scope=None, timeout=10)
        batch.route(dict(id="A", version="v1", topic="alpha"), cfg)
        # A request is handed out once; a foreign pending ticket in the shared queue is not ours to emit.
        with patch.object(queue, "REVIEW_QUEUE_FILE", qdir / "review_queue.json"), contextlib.redirect_stdout(io.StringIO()):
            qdir.mkdir()
            queue.manage_review_queue("enqueue", "UNRELATED", "auditor", version="LIVE001", exp_dir=str(self.tmp / "elsewhere"))
        first = consumer.emit_next_actions(sdir, qdir)
        self.assertEqual([a["type"] for a in first["actions"]], ["SUBAGENT_STAGE"])
        self.assertEqual(consumer.emit_next_actions(sdir, qdir)["actions"], [])
        # A bare writing request without a recorded grant is never handed to an agent.
        store(sdir / "STALE/v1/card.json", {"decision": "WRITE_CANDIDATE", "token": "STALE@x"})
        store(sdir / "STALE/v1/draft.request.json", {"action": "draft", "key": "STALE@x:draft", "item": {}})
        self.assertEqual(consumer.emit_next_actions(sdir, qdir)["actions"], [])
        # Inputs cannot grow after the scope request: the request key would no longer match.
        with self.assertRaisesRegex(ValueError, "new version"):
            batch.route(dict(id="A", version="v1", topic="alpha", brief=fixture()["brief"]), cfg)
        # The first probe needs no result manifest yet; the final card does.
        self.make_experiment()
        (self.tmp / "experiments/mock/audit_manifest.json").unlink()
        batch.preflight(fixture(), folder=sdir, before_results=True)
        with self.assertRaisesRegex(ValueError, "G24"):
            batch.preflight(fixture(), final=True)
        # A research task cannot grant itself a writing scope.
        with patch.dict(os.environ, AUTO_RESEARCH_MODE="explore"), self.assertRaisesRegex(ValueError, "authorization"):
            consumer.write_selected_candidates(state_dir=sdir, idea_specs=["A"], scope="draft")

    def test_watch_wakes_only_on_work(self):
        from scripts import research_consumer as consumer
        d = self.tmp / "watch"
        d.mkdir()
        pool = d / "pool"
        pool.write_text(json.dumps(dict(id="A", version="v1", topic="alpha")) + "\n")
        kw = dict(state_dir=d / "s", queue_dir=d / "q", work_root=d / "w", interval=0.01, timeout=0.2)
        with patch.object(consumer, "load_l0_tombstones", return_value=[]):
            first = consumer.watch_batch(pool, **kw)
            self.assertTrue(first["wake"] and first["open_requests"] == 1)
            consumer.emit_next_actions(d / "s", d / "q")  # the agent takes the scope request
            self.assertEqual(consumer.watch_batch(pool, **kw), {"wake": False, "status": "TIMEOUT"})
            req = json.loads((d / "s/A/v1/scope.request.json").read_text())
            answer = consumer._build_sim_stage_artifacts_and_receipt("scope", req["item"], {}, d / "w")
            answer["brief"].update(paper=paper_fixture(), paper_review=review_fixture())
            store(d / "s/A/v1/scope.json", dict(answer, key=req["key"]))
            woke = consumer.watch_batch(pool, **kw)  # receipt landed: re-run, a probe request appears
            self.assertTrue(woke["wake"] and woke["open_requests"] == 1)
            self.assertTrue((d / "s/A/v1/probe.request.json").exists())
            # An orphan writing request without a grant is not work: no empty wake-ups.
            consumer.emit_next_actions(d / "s", d / "q")
            store(d / "s/Z/v1/card.json", {"decision": "WRITE_CANDIDATE", "token": "Z@x"})
            store(d / "s/Z/v1/draft.request.json", {"action": "draft", "key": "Z@x:draft", "item": {}})
            self.assertEqual(consumer.watch_batch(pool, **kw)["status"], "TIMEOUT")
        # A read-only task cannot start or advance a batch, and writes nothing.
        with patch.dict(os.environ, AUTO_RESEARCH_MODE="review"), self.assertRaisesRegex(ValueError, "read-only"):
            consumer.watch_batch(pool, **dict(kw, state_dir=self.tmp / "ro"))
        self.assertFalse((self.tmp / "ro").exists())

    def test_patrol_batch_view_lists_agents_and_flags_stuck_lanes(self):
        """The monitor sees every v2 state: in-flight agents (with pid/log), requests nobody took, frozen claims."""
        root = self.tmp / "scratch"
        now = time.time()
        a, b = root / "batch_1216", root / "gpt_watch/GPT-B/b1/state"
        store(a / "batch_ledger.json", {"active": ["A@v1", "B@v1", "C@v1"], "completed": ["D@v1"],
                                         "isolated_errors": [], "refills": {"r001": {}}, "refill_retry_at": now + 1800})
        store(a / "A/v1/scope.request.json", {})
        os.utime(a / "A/v1/scope.request.json", (now - 1800, now - 1800))  # 30 min, nobody took it
        store(a / "B/v1/probe.request.json", {})
        store(a / "B/v1/probe.claim.json", {"status": "RUNNING", "claimer": "host", "attempt": "abc", "agent_pid": 4242})
        store(a / "C/v1/scope.request.json", {})
        store(a / "C/v1/scope.claim.json", {"status": "NEEDS_RECONCILE", "attempt": "x"})
        store(a / "D/v1/scope.request.json", {})
        store(a / "D/v1/scope.json", {})  # answered: not work
        store(b / "batch_ledger.json", {"active": [], "completed": []})
        store(b / "E/v1/confirm.request.json", {})  # fresh: unclaimed but not yet stuck
        old = root / "old_batch/batch_ledger.json"
        store(old, {"active": ["Z@v1"]})
        os.utime(old, (now - 5 * 86400, now - 5 * 86400))
        # Damaged states are named by path and never hide the healthy ones.
        broken = root / "broken"
        store(broken / "batch_ledger.json", None)
        odd = root / "odd"
        store(odd / "batch_ledger.json", {"active": None, "refill_retry_at": "bad"})
        for i, claim in enumerate((None, '{"status":', {}, {"status": "NEEDS_RECONCILE", "attempt": "z"})):
            store(odd / f"O{i}/v1/probe.request.json", {})
            cp = odd / f"O{i}/v1/probe.claim.json"
            store(cp, claim) if not isinstance(claim, str) else cp.write_text(claim)
        store(odd / "O3/v1/probe.json", {})  # frozen next to a receipt the host never promoted: still frozen
        out = queue.batch_states_summary(root, stall_mins=20, detail=True)
        rows = {Path(r["state"]).name: r for r in out["states"]}
        self.assertEqual(set(rows), {"batch_1216", "state", "odd"})  # 4 levels deep found, stale ledger skipped
        self.assertEqual((rows["odd"]["active"], rows["odd"]["frozen"], rows["odd"]["running"]), (0, 4, 0))
        self.assertTrue(any(a.startswith("BATCH_LEDGER_UNREADABLE") and "broken" in a for a in out["alerts"]))
        odd_alert = next(a for a in out["alerts"] if "BATCH_NEEDS_RECONCILE" in a and "odd" in a)
        for tag in ("O0@v1:probe", "O1@v1:probe", "O2@v1:probe", "O3@v1:probe"):  # no status: no host takes it either
            self.assertIn(tag, odd_alert)
        out["alerts"] = [a for a in out["alerts"] if "odd" not in a and "broken" not in a]
        del rows["odd"]
        ra = rows["batch_1216"]
        self.assertEqual((ra["active"], ra["cards"], ra["unclaimed"], ra["running"], ra["frozen"], ra["refills"]),
                         (3, 1, 1, 1, 1, 1))
        self.assertGreater(ra["refill_backoff_min"], 25)
        self.assertEqual(out["gpu_work"], 2)  # B's probe in flight + E's confirm waiting
        self.assertEqual(len(out["alerts"]), 2)
        self.assertIn("BATCH_UNCLAIMED_STALL", out["alerts"][0])
        self.assertIn("A@v1:scope", out["alerts"][0])
        self.assertIn("BATCH_NEEDS_RECONCILE", out["alerts"][1])
        text = "\n".join(queue._batch_lines(out))
        self.assertIn("B@v1:probe", text)
        self.assertIn("pid=4242", text)
        self.assertIn(str(a / "agent_logs" / "B_v1_probe_abc.log"), text)
        # A genuinely empty L40S queue is a state, not L40S_ERR; garbage output still is an error.
        with patch.object(queue, "CACHE_FILE", self.tmp / "l40s_cache.json"), \
                patch.object(queue, "LOCK_FILE", self.tmp / ".l40s.lock"):
            with patch.object(queue, "_exec_l40s", return_value="Daemon PID: 7 | Updated: now\n(queue empty)\n"):
                self.assertEqual(queue.get_l40s_status(force_refresh=True)["jobs"], [])
            with patch.object(queue, "_exec_l40s", return_value="bash: python: not found\n"), \
                    self.assertRaises(RuntimeError):
                queue.get_l40s_status(force_refresh=True)
        with patch.object(sys, "argv", ["wait_job_done.py", "--batches", str(root)]), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(queue.main(), 0)
        self.assertIn("[UNCLAIMED      ] E@v1:confirm", buf.getvalue())

    def test_generic_runtime_host_and_hub_hosts(self):
        """A runtime without subagents or send_message (e.g. a GPT CLI) runs a batch end to end via hosts."""
        from scripts import research_consumer as consumer
        d = self.tmp / "gpt"
        d.mkdir()
        q, st, w = d / "q", d / "s", d / "w"
        q.mkdir()
        (q / "early_auditor_id.txt").write_text("gpt-auditor\n", encoding="utf-8")
        (q / "lead_controller_id.txt").write_text("gpt-controller\n", encoding="utf-8")
        pool = d / "pool.jsonl"
        pool.write_text(json.dumps(dict(id="G-01", version="v1", topic="alpha contact delay")) + "\n" +
                        json.dumps(dict(id="G-02", version="v1", topic="beta grasp slip")) + "\n")
        spec = d / "spec.json"
        store(spec, {"ideas": {"G-02": {"covered": True}}})
        agent = d / "agent.py"
        agent.write_text(
            "import json,os,sys\n"
            f"sys.path.insert(0, {str(self.real_root)!r})\n"
            "from scripts import research_consumer as c\n"
            "req=json.load(open(sys.argv[1],encoding='utf-8'))\n"
            "spec=json.load(open(os.environ['FAKE_SPEC'],encoding='utf-8'))['ideas'].get(req['item']['id'],{})\n"
            "out=c._build_sim_stage_artifacts_and_receipt(req['action'],req['item'],spec,__import__('pathlib').Path(os.environ['FAKE_WORK']))\n"
            f"if req['action']=='scope': out['brief'].update(paper={paper_fixture()!r},paper_review={review_fixture()!r})\n"
            "c.atomic_write_json(__import__('pathlib').Path(sys.argv[2]),dict(out,key=req['key']))\n", encoding="utf-8")
        hub = d / "hub.py"
        hub.write_text(
            "import json,os,sys,pathlib\n"
            f"sys.path.insert(0, {str(self.real_root)!r})\n"
            "from scripts import research_consumer as c\n"
            "t=json.load(open(sys.argv[1],encoding='utf-8'))\n"
            "if t['role']=='controller':\n"
            "  work=json.load(open(pathlib.Path(t['state_dir'])/'work.json',encoding='utf-8'))\n"
            "  ck=c._build_sim_stage_artifacts_and_receipt('checks',work,{},pathlib.Path(os.environ['FAKE_WORK']))\n"
            "  c.atomic_write_json(pathlib.Path(t['checks_path']),dict(ck,evidence_version=t['evidence_version'],reviewer=t['reviewer']))\n"
            "v={k:t[k] for k in ('idea_id','role','evidence_version','attempt')}\n"
            "c.atomic_write_json(pathlib.Path(t['verdict_path']),dict(v,verdict='PASS',report='r.md'))\n", encoding="utf-8")
        env = {**os.environ, "FAKE_SPEC": str(spec), "FAKE_WORK": str(w), "AUTO_RESEARCH_QUEUE_DIR": str(q)}
        env.pop("AUTO_RESEARCH_MODE", None)
        cli = [sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py")]
        hubs = [subprocess.Popen(cli + ["hub-host", "--role", r, "--queue-dir", str(q), "--interval", "0.2", "--timeout", "40",
                                        "--agent-cmd", f"{sys.executable} {hub} {{ticket}}"], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in ("auditor", "controller")]
        host = subprocess.run(cli + ["host", str(pool), "--state", str(st), "--queue-dir", str(q), "--work-root", str(w),
                                     "--max-agents", "1", "--interval", "0.2", "--timeout", "40", "--refill-below", "0",
                                     "--agent-cmd", f"{sys.executable} {agent} {{request}} {{receipt}}"],
                              env=env, capture_output=True, text=True)
        for h in hubs:
            h.kill()
            h.communicate()
        self.assertEqual(host.returncode, 0, host.stdout + host.stderr)
        out = json.loads(host.stdout.strip().splitlines()[-1])
        self.assertEqual(out["status"], "COMPLETED")
        self.assertEqual(out["needs_reconcile"], [])
        self.assertEqual(out["open_claims"], [])
        cards = {k: json.loads((st / k / "v1/card.json").read_text())["decision"] for k in ("G-01", "G-02")}
        self.assertEqual(cards, {"G-01": "WRITE_CANDIDATE", "G-02": "STOP"})
        # One agent per request, never twice.
        self.assertEqual(sorted(out["started"]), ["G-01@v1:confirm", "G-01@v1:probe", "G-01@v1:scope", "G-02@v1:scope"])
        # A second host on the same state is refused at once.
        with self.assertRaisesRegex(RuntimeError, "another host"):
            with consumer._HostLock(st / "orchestrator.host"):
                with consumer._HostLock(st / "orchestrator.host"):
                    pass

    def test_host_runs_refill_attempts_like_stage_work(self):
        """An uncapped host batch never ends on its own: low pool -> refill attempt -> new idea scoped -> empty
        refill backs off instead of looping."""
        d = self.tmp / "hostrefill"
        d.mkdir()
        st, w = d / "s", d / "w"
        pool = d / "pool.jsonl"
        pool.write_text(json.dumps(dict(id="G-01", version="v1", topic="alpha contact delay")) + "\n")
        spec = d / "spec.json"
        store(spec, {"ideas": {"G-01": {"covered": True}, "G-03": {"covered": True}}})
        agent = d / "agent.py"
        agent.write_text(
            "import json,os,sys,pathlib\n"
            f"sys.path.insert(0, {str(self.real_root)!r})\n"
            "from scripts import research_consumer as c\n"
            "req=json.load(open(sys.argv[1],encoding='utf-8'))\n"
            "out=pathlib.Path(sys.argv[2])\n"
            "if req.get('stage')=='refill':\n"
            "  first=not (pathlib.Path(req['state'])/'_refill'/'r001'/'refill.json').exists()\n"
            f"  c.atomic_write_json(out,dict(key=req['key'],candidates=[dict(id='G-03',topic='gamma slip under load',paper={paper_fixture()!r})] if first else []))\n"
            "else:\n"
            "  spec=json.load(open(os.environ['FAKE_SPEC'],encoding='utf-8'))['ideas'].get(req['item']['id'],{})\n"
            "  c.atomic_write_json(out,dict(c._build_sim_stage_artifacts_and_receipt(req['action'],req['item'],spec,pathlib.Path(os.environ['FAKE_WORK'])),key=req['key']))\n",
            encoding="utf-8")
        env = {**os.environ, "FAKE_SPEC": str(spec), "FAKE_WORK": str(w)}
        env.pop("AUTO_RESEARCH_MODE", None)
        host = subprocess.run([sys.executable, "-X", "utf8", str(self.real_root / "scripts/research_consumer.py"), "host",
                               str(pool), "--state", str(st), "--queue-dir", str(d / "q"), "--work-root", str(w),
                               "--max-agents", "1", "--interval", "0.1", "--timeout", "15", "--refill-below", "1",
                               "--direction", "contact slip",
                               "--agent-cmd", f"{sys.executable} {agent} {{request}} {{receipt}}"],
                              env=env, capture_output=True, text=True)
        self.assertEqual(host.returncode, 3, host.stdout + host.stderr)  # TIMEOUT: still exploring, not finished
        out = json.loads(host.stdout.strip().splitlines()[-1])
        self.assertEqual(sorted(out["started"]), ["G-01@v1:scope", "G-03@v1:scope", "_refill@r001:refill",
                                                  "_refill@r002:refill"])
        self.assertEqual((out["needs_reconcile"], out["open_claims"]), ([], []))
        rows = [json.loads(x) for x in pool.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["id"], r.get("source")) for r in rows], [("G-01", None), ("G-03", "refill:r001")])
        self.assertEqual(json.loads((st / "G-03/v1/card.json").read_text(encoding="utf-8"))["decision"], "STOP")
        ledger = json.loads((st / "batch_ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["refills"], {"r001": {"added": ["G-03"], "ignored": 0},
                                             "r002": {"added": [], "ignored": 0}})
        self.assertGreater(ledger["refill_retry_at"], time.time() + 600)
        self.assertFalse((st / "_refill/r003").exists())  # backing off, not looping
        self.assertEqual(json.loads((st / "_refill/r001/refill.request.json").read_text(encoding="utf-8"))["direction"],
                         "contact slip")

    def test_host_claims_only_current_work_and_old_attempts_cannot_land(self):
        from scripts import research_consumer as consumer
        d = self.tmp / "h2"
        st, q = d / "s", d / "q"
        q.mkdir(parents=True)
        (q / "early_auditor_id.txt").write_text("hub\n", encoding="utf-8")
        pool = d / "pool.jsonl"
        pool.write_text("")
        # A stray request outside the batch is never claimed, and an empty batch finishes.
        store(st / "Z/v1/probe.request.json", {"action": "probe", "key": "Z@x:probe", "item": {}})
        agent = d / "agent.py"
        agent.write_text("import sys\n")
        out = consumer.run_host(pool, agent_cmd=f"{sys.executable} {agent} {{receipt}}", interval=0.05, timeout=2,
                                state_dir=st, queue_dir=q, work_root=d / "w", batch_budget_gpuh=0)
        self.assertEqual((out["status"], out["started"]), ("COMPLETED", []))
        self.assertFalse((st / "Z/v1/probe.claim.json").exists())
        # Hub: an old attempt's late PASS lands in its own directory and is ignored by the new attempt.
        with patch.object(queue, "STATE_DIR", q), patch.object(queue, "REVIEW_QUEUE_FILE", q / "review_queue.json"), \
                contextlib.redirect_stdout(io.StringIO()):
            queue.manage_review_queue("enqueue", "T", "auditor", version="v9", exp_dir=str(d))
        hub = d / "hub.py"
        hub.write_text("import json,sys,pathlib\nt=json.load(open(sys.argv[1]))\n"
                       "old=pathlib.Path(t['verdict_path']).parent.parent/'oldattempt'\nold.mkdir(exist_ok=True)\n"
                       "(old/'verdict.json').write_text(json.dumps({'idea_id':'T','role':'auditor','evidence_version':'v9','attempt':'oldattempt','verdict':'PASS'}))\n")
        out = consumer.run_hub_host("auditor", agent_cmd=f"{sys.executable} {hub} {{ticket}}", queue_dir=q, once=True)
        self.assertEqual(out["handled"][0]["outcome"], "error")
        items = queue._read_reviews(q / "review_queue.json")["items"]
        self.assertEqual(items[0]["status"], "PENDING")

    def test_host_restart_respects_exit_codes(self):
        """A restarted host never promotes a still-running attempt from its receipt alone (shenhe restart14d)."""
        from scripts import research_consumer as consumer
        for code in (17, 0):
            d = self.tmp / f"rs{code}"
            d.mkdir()
            agent = d / "agent.py"
            agent.write_text(
                "from pathlib import Path\nimport json,sys,time\n"
                "req=json.loads(Path(sys.argv[1]).read_text())\np=Path(sys.argv[2])\nr=Path(__file__).parent\n"
                "i=req['item']['id']\n(r/(i+'.started')).touch()\n"
                "tmp=p.with_suffix('.tmp')\ntmp.write_text(json.dumps(dict(key=req['key'],brief=dict(loss='l',prior='p',gap='g',baseline='b',falsifier='f',covered=True))))\ntmp.replace(p)\n"
                "if i=='A':\n"
                "    end=time.monotonic()+8\n"
                "    while not (r/'release').exists() and time.monotonic()<end: time.sleep(.02)\n"
                "    (r/'A.exited').touch()\n    sys.exit(int(sys.argv[3]))\n")
            pool = d / "pool"
            pool.write_text("".join(json.dumps(dict(id=i, version="v1", topic=i + " idea")) + "\n" for i in "AB"))
            s = d / "s"
            kw = dict(state_dir=s, queue_dir=d / "q", work_root=d / "w", max_agents=1, interval=.03, timeout=.8,
                      agent_cmd=json.dumps([sys.executable, str(agent), "{request}", "{receipt}", str(code)]))
            one = consumer.run_host(pool, **kw)
            self.assertEqual(one["started"], ["A@v1:scope"])
            two = consumer.run_host(pool, **kw)  # A still running: no promotion, no second agent
            self.assertEqual((two["status"], two["started"]), ("TIMEOUT", []))
            self.assertFalse((d / "B.started").exists() or (s / "A/v1/card.json").exists())
            (d / "release").touch()
            end = time.monotonic() + 5
            while not (d / "A.exited").exists() and time.monotonic() < end:
                time.sleep(.02)
            time.sleep(.3)
            last = consumer.run_host(pool, **dict(kw, timeout=3))
            cards = list(s.glob("*/*/card.json"))
            if code:
                self.assertEqual((last["status"], last["started"], cards), ("NEEDS_RECONCILE", [], []))
            else:
                self.assertEqual((last["status"], last["started"], len(cards)), ("COMPLETED", ["B@v1:scope"], 2))

    def test_host_rejects_malformed_and_bypassing_receipts(self):
        """GPT-view review: a key-correct but empty receipt, or an agent writing the official receipt itself,
        must not be accepted as success."""
        from scripts import research_consumer as consumer
        for mode in ("empty", "official"):
            d = self.tmp / f"bad_{mode}"
            d.mkdir()
            agent = d / "agent.py"
            agent.write_text(
                "import json,sys,pathlib\nreq=json.load(open(sys.argv[1]))\np=pathlib.Path(sys.argv[2])\n"
                + ("p.write_text(json.dumps({'key':req['key'],'brief':{}}))\n" if mode == "empty" else
                   "off=pathlib.Path(sys.argv[1]).with_name('scope.json')\n"
                   "off.write_text(json.dumps({'key':req['key'],'brief':dict(loss='l',prior='p',gap='g',baseline='b',falsifier='f',covered=True)}))\n"))
            pool = d / "pool"
            pool.write_text(json.dumps(dict(id="A", version="v1", topic="alpha")) + "\n")
            with patch.object(consumer, "load_l0_tombstones", return_value=[]):
                out = consumer.run_host(pool, agent_cmd=json.dumps([sys.executable, str(agent), "{request}", "{receipt}"]),
                                        state_dir=d / "s", queue_dir=d / "q", work_root=d / "w", interval=.05, timeout=3)
            self.assertNotIn(out["status"], ("COMPLETED", "BUDGET_EXHAUSTED"), mode)
            self.assertEqual(len(out["needs_reconcile"]), 1, mode)
            self.assertFalse((d / "s/A/v1/card.json").exists(), mode)

    def test_failed_probe_cost_counts_against_the_batch_budget(self):
        """A failed probe's GPUh stays spent: with 6 GPUh plan caps, A's spend decides when B's probe opens.
        A template pilot never overrides the failed probe's own cost; an invalid cost keeps the plan reservation."""
        from scripts import research_consumer as consumer
        self.make_experiment()

        def scenario(tag, probe_extra, pilot, limits):
            state, pool = self.tmp / f"state_{tag}", self.tmp / f"pool_{tag}.jsonl"
            a, b = [dict(id=k, version="v1", topic=k, **receipts()["scope"]) for k in ("A", "B")]
            for item in (a, b):
                item["brief"].update(paper=paper_fixture(item["id"] + " hypothesis"), paper_review=review_fixture())
            pool.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n", encoding="utf-8")

            def run(limit):
                return consumer.run_batch_orchestrator(pool, state_dir=state, queue_dir=self.tmp / "hub",
                                                       work_root=self.tmp, max_active=1, batch_budget_gpuh=limit)
            run(6)
            af, bp = state / "A/v1", state / "B/v1/probe.request.json"
            self.assertFalse(bp.exists())
            key = json.loads((af / "probe.request.json").read_text(encoding="utf-8"))["key"]
            rec = dict(key=key, probe=dict(receipts()["probe"]["probe"], duel_passed=False, **probe_extra))
            if pilot is not None:
                rec["pilot"] = pilot
            store(af / "probe.json", rec)
            seen, costs = [], set()
            for limit in limits:
                r = run(limit)
                card = next(x for x in r["cards"] if x["id"] == "A")
                self.assertEqual((r["isolated_errors"], card["decision"]), ([], "STOP"))
                costs.add(card.get("actual_cost"))
                seen.append(bp.is_file())
                pool.write_text(json.dumps(b) + "\n", encoding="utf-8")
            return seen, costs

        self.assertEqual(scenario("cost", dict(cost=.5), None, (6, 6.49, 6.5)), ([False, False, True], {.5}))
        self.assertEqual(scenario("tpl", dict(cost=.5), dict(passed=False, source="x", cost=0, confirm_cost_cap=0),
                                  (6, 6.49, 6.5)), ([False, False, True], {.5}))
        self.assertEqual(scenario("neg", dict(cost=-.5), None, (6, 11.99, 12)), ([False, False, True], {None}))
        self.assertEqual(scenario("old", {}, None, (6, 11.99, 12)), ([False, False, True], {None}))

    def test_explicit_reconciliation_cannot_promote_or_replace_a_new_attempt(self):
        from scripts import research_consumer as c
        d = self.tmp / "blocked" / "A" / "v1"
        claim, receipt, exit_file = d / "probe.claim.json", d / "probe.attempt-x.json", d / "exit.json"
        info = dict(key="A@v1:probe", stage="probe", status="RUNNING", attempt="x",
                    attempt_exit=str(exit_file), attempt_receipt=str(receipt))
        store(claim, info)
        store(exit_file, dict(attempt="x", rc=0))
        valid = dict(receipts()["probe"], key=info["key"])
        self.assertEqual(c._receipt_problem("probe", valid), "")
        for record in (dict(key=info["key"]), valid):
            store(claim, info)
            store(receipt, dict(record, status="NEEDS_RECONCILE", reason="blocked before dispatch"))
            original = receipt.read_bytes()
            self.assertFalse(c._promote(claim, info))
            frozen = claim.read_bytes()
            self.assertEqual(json.loads(frozen)["status"], "NEEDS_RECONCILE")
            self.assertIn("no scientific result", json.loads(frozen)["note"])
            self.assertEqual(receipt.read_bytes(), original)
            self.assertFalse(c._promote(claim, info))
            self.assertEqual(frozen, claim.read_bytes())
            store(receipt, valid)
            self.assertFalse(c._promote(claim, info))
            self.assertEqual(frozen, claim.read_bytes())
            self.assertFalse((d / "probe.json").exists())
        store(claim, dict(info, attempt="y"))
        newer = claim.read_bytes()
        store(receipt, dict(key=info["key"], probe={}))
        self.assertFalse(c._promote(claim, info))
        self.assertEqual(newer, claim.read_bytes())

    def test_receipt_schema_and_staged_bypass(self):
        from scripts import research_consumer as consumer
        P = consumer._receipt_problem
        b = dict(loss="l", prior="未知", gap="g", baseline="b", falsifier="f", covered=False)
        self.assertEqual(P("scope", {"brief": b}), "")  # honest HOLD without a plan
        self.assertTrue(P("scope", {"brief": {"covered": False}, "plan": {}}))
        self.assertTrue(P("scope", {"brief": dict(b, prior="Table 2")}))  # full evidence needs a plan
        self.assertTrue(P("probe", {"probe": {"duel_passed": False, "source": "s", "inputs": {}}}))
        failed = dict(fixture()["probe"], duel_passed=False)
        self.assertIn("probe.cost", P("probe", {"probe": failed}))
        self.assertEqual(P("probe", {"probe": dict(failed, cost=0.5)}), "")
        self.assertTrue(P("confirm", {"result": dict(estimate=1, cost=1, ci=[3, 1], guard_ok=True, headline="h", source="s", worst="w")}))
        # A staged receipt never settles a host attempt claim.
        d = self.tmp / "stg"
        pool = d / "pool"
        d.mkdir()
        pool.write_text(json.dumps(dict(id="A", version="v1", topic="alpha")) + "\n")
        kw = dict(state_dir=d / "s", queue_dir=d / "q", work_root=d / "w")
        with patch.object(consumer, "load_l0_tombstones", return_value=[]):
            consumer.run_batch_orchestrator(pool, **kw)
            act = consumer.emit_generic_actions(d / "s", d / "q", attempt=True)["actions"][0]
            req = json.loads(Path(act["request_path"]).read_text())
            store(Path(act["claim_path"]).with_name("scope.staged_receipt.json"),
                  {"key": req["key"], "brief": dict(b, covered=True)})
            consumer.run_batch_orchestrator(pool, **kw)
        self.assertFalse((d / "s/A/v1/scope.json").exists())
        self.assertFalse((d / "s/A/v1/card.json").exists())

    def test_stage_receipts_can_raise_new_leads(self):
        from scripts import research_consumer as consumer
        d = self.tmp / "leads"
        d.mkdir()
        pool = d / "pool"
        pool.write_text(json.dumps(dict(id="A", version="v1", topic="alpha")) + "\n")
        kw = dict(state_dir=d / "s", queue_dir=d / "q", work_root=d / "w")
        brief = dict(loss="l", prior="未知", gap="g", baseline="b", falsifier="f", covered=True)
        leads = [dict(topic="chatter only above 200 Hz control", evidence="experiments/a/probe_log.json",
                      why_unsolved="no measurement in prior work"),
                 dict(topic="no evidence path"), dict(topic="t", evidence="e", why_unsolved=33), "not an object"]
        with patch.object(consumer, "load_l0_tombstones", return_value=[]):
            consumer.run_batch_orchestrator(pool, **kw)
            act = consumer.emit_generic_actions(d / "s", d / "q")["actions"][0]
            req = json.loads(Path(act["request_path"]).read_text())
            store(Path(act["receipt_path"]), {"key": req["key"], "brief": brief, "leads": leads})
            consumer.run_batch_orchestrator(pool, **kw)
        self.assertTrue((d / "s/A/v1/card.json").exists())  # leads never block a receipt
        store(d / "s/A/v1/scope.attempt-x.json", {"leads": leads})  # only official receipts count

        pending = consumer.pending_leads(d / "s")
        self.assertEqual([(x["lead_id"], x["evidence"]) for x in pending], [("A@v1/scope#0", "experiments/a/probe_log.json")])
        self.assertEqual(consumer.emit_next_actions(d / "s", d / "q")["leads"], pending)
        self.assertEqual(consumer.emit_generic_actions(d / "s", d / "q")["leads"], pending)
        for lead_id, decision in (("A@v1/scope#0", "maybe"), ("A@v1/scope#0", "dropped: "), ("A@v1/scope#1", "dropped:typo")):
            with self.assertRaises(ValueError):
                consumer.record_lead_decision(d / "s", lead_id, decision)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(consumer.main(["leads", "--state", str(d / "s")]), 0)
        self.assertEqual(json.loads(out.getvalue()), pending)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = consumer.main(["lead-done", "--state", str(d / "s"), "--lead-id", "A@v1/scope#0", "--decision", "pooled:A2"])
        self.assertEqual(rc, 0)
        self.assertEqual(consumer.pending_leads(d / "s"), [])
        self.assertIn('"pooled:A2"', (d / "s" / consumer.LEADS_DONE).read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):  # settled once
            consumer.record_lead_decision(d / "s", "A@v1/scope#0", "dropped:again")
        done_p = d / "s" / consumer.LEADS_DONE
        done_p.write_text('{"lead_id": "Z@v1/scope#0", "decision": "dropped:x"}', encoding="utf-8")  # no final newline
        consumer.record_lead_decision(d / "s", "A@v1/scope#0", "dropped:x")
        self.assertEqual(consumer.pending_leads(d / "s"), [])
        # a damaged leads_done.jsonl must not cost a dispatch, nor quietly re-list settled leads
        for n, bad in enumerate(('{"lead_id": "A@v1/sc', "null", '{"lead_id": []}')):
            store(d / f"s/B{n}/v1/scope.request.json", {"key": f"B{n}@v1/scope"})
            done_p.write_text(bad, encoding="utf-8")
            out = consumer.emit_generic_actions(d / "s", d / "q")
            self.assertEqual((out["count"], out["leads"]), (1, []))
            self.assertIn("leads_done.jsonl", out["leads_error"])

    def test_paper_refill_keeps_independent_questions_and_groups_repeated_tests(self):
        from scripts import research_consumer as consumer
        sd, pool, peer, ledger = self.tmp / "s", self.tmp / "p.jsonl", self.tmp / "peer.jsonl", {}
        peer.write_text(json.dumps(dict(id="X", topic="external", paper=paper_fixture("Peer hypothesis"))))
        root = sd / "_refill/r001"
        store(root / "refill.request.json", dict(key="one", paper_policy=1))
        store(root / "refill.json", dict(key="one", candidates=[
            dict(id="A", topic="sweep", paper=paper_fixture("Order changes contact")),
            dict(id="B", topic="tilt", paper=paper_fixture("Goal cue leaks dynamics")),
            dict(id="C", topic="pour", paper=paper_fixture("ORDER changes contact!")),
            dict(id="D", topic="turn", paper=paper_fixture("Peer hypothesis")),
            dict(id="E", topic="task only"),
            dict(id="F", topic="weak", paper=dict(paper_fixture(), delta="未知")),
            dict(id="G", topic="no citation", paper=dict(paper_fixture(), anchor={})),
        ]))
        self.assertTrue(consumer._ingest_refills(sd, pool, ledger, (str(peer),), self.tmp))
        self.assertEqual(ledger["refills"]["r001"], dict(added=["A", "B"], ignored=5,
                         paper_rejections=dict(duplicate_hypothesis=2, paper=1, delta=1, anchor=1)))
        self.assertFalse(consumer._ingest_refills(sd, pool, ledger, (str(peer),), self.tmp))
        store(sd / "_refill/r002/refill.request.json", dict(key="old"))
        store(sd / "_refill/r002/refill.json", dict(key="old", candidates=[dict(id="Z", topic="legacy")]))
        consumer._ingest_refills(sd, pool, ledger, (), self.tmp)
        self.assertEqual([json.loads(line)["id"] for line in pool.read_text().splitlines()], ["A", "B", "Z"])

    def test_paper_review_fails_closed_before_any_probe(self):
        from scripts import research_consumer as consumer
        self.cfg.mode = "explore"
        self.cfg.require_paper = True
        self.cfg.gate = lambda *a: False
        for iid, review in (("OK", review_fixture()), ("MISSING", None),
                            ("BAD", dict(review_fixture(), loss_value=True)),
                            ("WEAK", dict(review_fixture(), evidence="different_task")),
                            ("HOLD", dict(verdict="hold", objection="rule matches")),
                            ("NULL", dict(review_fixture(), negative="未知"))):
            row = dict(id=iid, version="v1", topic="question", paper=paper_fixture())
            req = batch.route(row, self.cfg)
            folder = self.cfg.state / iid / "v1"
            with self.assertRaisesRegex(ValueError, "changed paper"):
                batch.route(dict(row, paper=paper_fixture("changed")), self.cfg)
            ans = dict(receipts(iid)["scope"], key=req["key"])
            ans["brief"]["paper_review"] = review
            if iid == "HOLD":
                ans.pop("plan")
                self.assertEqual(consumer._receipt_problem("scope", ans), "")
            store(folder / "scope.json", ans)
            event = batch.route(row, self.cfg)
            if iid == "OK":
                self.assertEqual(event["action"], "READY_FOR_PROBE")
            else:
                self.assertEqual(event["decision"], "HOLD")
                self.assertFalse((folder / "probe.request.json").exists())
                self.assertEqual(batch.route(row, self.cfg), event)

    def test_paper_priority_and_legacy_continuity(self):
        a, b = fixture("A"), fixture("B")
        a["brief"].update(crowding=1, paper_review=review_fixture())
        b["brief"].update(crowding=20, paper_review=dict(review_fixture(), evidence="local_replay"))
        self.assertLess(batch.rank_key(b), batch.rank_key(a))
        self.cfg.mode = "explore"
        self.cfg.gate = lambda *a: False
        row = dict(id="OLD", version="v1", topic="existing")
        req = batch.route(row, self.cfg)
        self.cfg.require_paper = True
        store(self.cfg.state / "OLD/v1/scope.json", dict(receipts("OLD")["scope"], key=req["key"]))
        self.assertEqual(batch.route(row, self.cfg)["action"], "READY_FOR_PROBE")

    def test_low_pool_asks_for_refill_and_appends_new_candidates(self):
        from scripts import research_consumer as consumer
        d = self.tmp / "refill"
        d.mkdir()
        pool = d / "pool.jsonl"
        pool.write_text(json.dumps(dict(id="A", version="v1", topic="alpha")), encoding="utf-8")  # no final newline
        peer = d / "peer.jsonl"
        peer.write_text(json.dumps(dict(id="P1", topic="gamma slip", brief=dict(gap="hint"))) + "\n", encoding="utf-8")
        kw = dict(state_dir=d / "s", queue_dir=d / "q", work_root=d / "w", max_active=2, refill_below=2,
                  peer_pools=(str(d / "*.jsonl"),), direction="peg insertion recovery")  # glob: own pool left out
        (d / "e").mkdir()
        snap0 = consumer._watch_snapshot(d / "e", d / "e", pool)
        led = lambda: json.loads((d / "s/batch_ledger.json").read_text(encoding="utf-8"))  # noqa: E731
        with patch.object(consumer, "load_l0_tombstones", return_value=[{"id": "T-9", "title": "t", "summary": ""}]):
            out = consumer.run_batch_orchestrator(pool, **kw)  # 0 unstarted left < 2: one refill request
            self.assertIn(dict(id="_refill", version="r001", action="WAIT_REFILL", budget_blocked=False), out["waiting"])
            self.assertEqual(out["status"], "PARTIAL_WAITING")
            req = json.loads((d / "s/_refill/r001/refill.request.json").read_text(encoding="utf-8"))
            self.assertEqual((req["key"], req["pool_ids"], req["peer_pools"], req["direction"]),
                             ("refill@r001", ["A"], [str(peer.resolve())], "peg insertion recovery"))
            acts = consumer.emit_generic_actions(d / "s", d / "q", stages=("refill",))["actions"]
            self.assertEqual([(a["stage"], a["needs"]) for a in acts], [("refill", ["web_search"])])
            self.assertEqual(str(pool.resolve()), json.loads(Path(acts[0]["request_path"]).read_text(encoding="utf-8"))["pool"])
            self.assertEqual(req["paper_policy"], 1)
            self.assertIn("lead-done", Path(acts[0]["brief_path"]).read_text(encoding="utf-8"))
            self.assertTrue(consumer._receipt_problem("refill", {"candidates": "B"}))
            self.assertEqual(consumer._receipt_problem("refill", {"candidates": []}), "")
            consumer.run_batch_orchestrator(pool, **kw)  # still open: no second request
            self.assertFalse((d / "s/_refill/r002").exists())
            # Receipts without a matching request never feed the pool; they are recorded, not fatal.
            store(d / "s/_refill/r777/refill.json", {"key": "refill@r777", "candidates": [dict(id="GHOST", topic="x")]})
            store(Path(acts[0]["receipt_path"]), {"key": "refill@r001", "candidates": [
                dict(id="B", topic="beta drift", paper=paper_fixture(), brief=dict(covered=True)), dict(id="a", topic="dup id of A"),
                dict(id="A2", topic="alpha"), dict(id="D", topic="gamma slip"), dict(id="T-9", topic="tomb id"),
                dict(id="_x", topic="reserved"), dict(id="C"), "not an object"]})
            consumer.run_batch_orchestrator(pool, **kw)
            rows = [json.loads(x) for x in pool.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[1:], [dict(id="B", version="v1", topic="beta drift", paper=paper_fixture(), source="refill:r001")])
            item = json.loads((d / "s/B/v1/scope.request.json").read_text(encoding="utf-8"))["item"]
            self.assertEqual(item["paper"], paper_fixture())
            self.assertTrue(item["paper_required"])
            self.assertTrue((d / "s/B/v1/scope.request.json").is_file())  # admitted in the same run, scope still runs
            self.assertEqual(led()["refills"]["r001"], {"added": ["B"], "ignored": 7})
            self.assertIn("error", led()["refills"]["r777"])
            self.assertTrue((d / "s/_refill/r778/refill.request.json").is_file())  # still low: ask again, fresh number
            store(d / "s/_refill/r778/refill.json", {"key": "refill@r001", "candidates": [dict(id="MIX", topic="m")]})
            out = consumer.run_batch_orchestrator(pool, **kw)  # wrong key: recorded, nothing added, back-off starts
            self.assertIn("error", led()["refills"]["r778"])
            self.assertEqual(out["status"], "PARTIAL_WAITING")  # an empty refill never ends an uncapped batch
            self.assertIn("REFILL_BACKOFF", [w["action"] for w in out["waiting"]])
            self.assertFalse((d / "s/_refill/r779").exists())
            ledger = led()
            ledger["refill_retry_at"] = time.time() - 1  # back-off over: the next run asks again
            store(d / "s/batch_ledger.json", ledger)
            consumer.run_batch_orchestrator(pool, **kw)
            self.assertTrue((d / "s/_refill/r779/refill.request.json").is_file())
            self.assertEqual(len(pool.read_text(encoding="utf-8").splitlines()), 2)  # re-runs never re-append
        for bad in ("nan", "-1", "-inf"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                consumer.main(["run-batch", str(pool), "--state", str(d / "s3"), "--batch-budget-gpuh", bad])
            with self.assertRaises(ValueError):
                consumer.run_batch_orchestrator(pool, state_dir=d / "s3", queue_dir=d / "q", batch_budget_gpuh=float(bad))
        self.assertNotEqual(snap0, consumer._watch_snapshot(d / "e", d / "e", pool))  # pool edits wake the watch

    def test_controller_checks_must_be_complete(self):
        from scripts import research_consumer as consumer
        q, st = self.tmp / "cq", self.tmp / "cs"
        q.mkdir()
        st.mkdir()
        (q / "lead_controller_id.txt").write_text("hub-c\n", encoding="utf-8")
        with patch.object(queue, "STATE_DIR", q), patch.object(queue, "REVIEW_QUEUE_FILE", q / "review_queue.json"), \
                contextlib.redirect_stdout(io.StringIO()):
            queue.manage_review_queue("enqueue", "C1", "controller", version="v1", exp_dir=str(st))
        hub = self.tmp / "hub_c.py"
        hub.write_text("import json,os,sys,pathlib\n"
                       "assert pathlib.Path(sys.argv[2]).is_dir() and pathlib.Path(sys.argv[3]).is_dir()\n"
                       "t=json.load(open(sys.argv[1]))\n"
                       "pathlib.Path(t['checks_path']).write_text(json.dumps({'evidence_version':t['evidence_version'],'reviewer':t['reviewer']}))\n"
                       "v={k:t[k] for k in ('idea_id','role','evidence_version','attempt')}\n"
                       "pathlib.Path(t['verdict_path']).write_text(json.dumps(dict(v,verdict='PASS',report='r')))\n")
        out = consumer.run_hub_host("controller", agent_cmd=f"{sys.executable} {hub} {{ticket}} {{attempt_dir}} {{hub_briefs}}", queue_dir=q, once=True)
        self.assertEqual(out["handled"][0]["outcome"], "error")
        self.assertIn("fields missing", out["handled"][0]["detail"])
        self.assertEqual(queue._read_reviews(q / "review_queue.json")["items"][0]["status"], "PENDING")
        self.assertFalse((st / "checks.json").exists())
        # A missing queue with a backup present is a broken queue, not an empty one.
        (q / "review_queue.json").replace(q / "review_queue.backup.json")
        out = consumer.run_hub_host("controller", agent_cmd=f"{sys.executable} {hub} {{ticket}}", queue_dir=q, once=True)
        self.assertEqual(out["rc"], 4)

    def test_hub_host_backoff_and_wait_reviews(self):
        from scripts import research_consumer as consumer
        q = self.tmp / "hq"
        q.mkdir()
        (q / "early_auditor_id.txt").write_text("gpt-auditor\n", encoding="utf-8")
        cli = [sys.executable, "-X", "utf8", str(self.real_root / "scripts/offline_queue/wait_job_done.py")]
        env = {**os.environ, "AUTO_RESEARCH_QUEUE_DIR": str(q), "AUTO_RESEARCH_MODE": "explore"}
        r = subprocess.run(cli + ["--wait-reviews", "--role", "auditor", "--timeout", "0.1"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 3)
        for iid in ("BAD", "GOOD"):
            subprocess.run(cli + ["--enqueue-review", iid, "--role", "auditor", "--evidence-version", "v" + iid, "--dir", str(q)],
                           env=env, capture_output=True, text=True, check=True)
        r = subprocess.run(cli + ["--wait-reviews", "--role", "auditor", "--timeout", "1"], env=env, capture_output=True, text=True)
        self.assertEqual((r.returncode, len(r.stdout.strip().splitlines())), (0, 2))
        hub = self.tmp / "hub_bad.py"
        hub.write_text("import json,sys,pathlib\nt=json.load(open(sys.argv[1]))\n"
                       "v={k:t[k] for k in ('idea_id','role','evidence_version','attempt')}\n"
                       "if t['idea_id']=='GOOD': pathlib.Path(t['verdict_path']).write_text(json.dumps(dict(v,verdict='HOLD',report='x')))\n"
                       "if t['idea_id']=='BAD': pathlib.Path(t['verdict_path']).write_text('[]')\n")
        out = consumer.run_hub_host("auditor", agent_cmd=f"{sys.executable} {hub} {{ticket}}", queue_dir=q, once=True)
        res = {h["idea_id"]: h["outcome"] for h in out["handled"]}
        self.assertEqual(res, {"BAD": "error", "GOOD": "resolved"})  # a malformed verdict does not block the next one
        again = consumer.run_hub_host("auditor", agent_cmd=f"{sys.executable} {hub} {{ticket}}", queue_dir=q, once=True)
        self.assertEqual(again["handled"], [])  # BAD is cooling down (60 s), not re-woken at once
        (q / "review_queue.json").write_text("{")
        r = subprocess.run(cli + ["--wait-reviews", "--role", "auditor", "--timeout", "1"], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 4)

    def test_scope_request_carries_real_tombstones(self):
        # The real ledger (85 L0 ideas) feeds the scope agent the closest causes of death, at 0 tokens.
        with patch.object(batch, "ROOT", self.real_root):
            hints = batch.tombstone_hints({"topic": "UncertainArray LLM 口算 3D 正交坐标 主动三角化"})
        self.assertIn("RUA-02", [h["id"] for h in hints])
        self.assertTrue(all(h["lesson"] for h in hints))

    def test_dedup_and_summary_are_order_and_unit_free(self):
        from scripts import research_consumer as consumer
        one = dict(id="A", topic="t", brief=dict(loss="l", baseline="b", falsifier="f", gap="g"))
        two = dict(id="B", topic="t", brief={**one["brief"], "prior": "Table 1", "covered": False})
        with patch.object(consumer, "load_l0_tombstones", return_value=[]):
            for rows in ([one, two], [two, one]):
                kept, dropped = consumer.deduplicate_candidates(rows)
                self.assertEqual([r["id"] for r in kept], ["B"])
                self.assertEqual(dropped, [{"id": "A", "reason": "duplicate_mechanism_of:B"}])
        def order(scale, unit):
            cards = [dict(id="Delay", axis="latency", unit=unit, ci=[10 * scale, 20 * scale], decision="WRITE_CANDIDATE"),
                     dict(id="SR", axis="success", unit="pp", ci=[5, 7], decision="WRITE_CANDIDATE")]
            md = consumer.render_batch_summary_md(cards, waiting_items=[], isolated_errors=[], dropped=[], metrics={})
            return re.findall(r"\*\*`([\w-]+)@", md)[:2]
        self.assertEqual(order(1, "ms"), order(.001, "s"))

    def test_probe_slots_go_to_best_evidence_first(self):
        from scripts import research_consumer as consumer
        # B has a replay and more neighbours. Evidence quality takes priority over rarity.
        qdir, sdir, work = self.tmp / "q", self.tmp / "s", self.tmp / "w"
        rows = [dict(id="A", version="v1", topic="alpha"), dict(id="B", version="v1", topic="beta")]
        inbox = self.tmp / "pool.jsonl"
        for order in (rows, rows[::-1]):
            for d in (qdir, sdir, work):
                if d.exists():
                    import shutil
                    shutil.rmtree(d)
            inbox.write_text("".join(json.dumps(r) + "\n" for r in order))
            first = []
            def fake(stage, item, spec, root, real=consumer._build_sim_stage_artifacts_and_receipt):
                out = real(stage, item, spec, root)
                if stage == "scope":
                    review = review_fixture()
                    if item["id"] == "B":
                        review["evidence"] = "local_replay"
                    out["brief"].update(crowding={"A": 1, "B": 9}[item["id"]],
                                        paper=paper_fixture(item["topic"]), paper_review=review)
                if stage == "probe" and not first:
                    first.append(item["id"])
                return out
            with patch.object(consumer, "_build_sim_stage_artifacts_and_receipt", fake), \
                    patch.object(consumer, "load_l0_tombstones", return_value=[]):
                spec = self.tmp / "spec.json"
                store(spec, {"ideas": {}})
                for _ in range(3):  # live wakes: route, then an agent answers each request in-process
                    consumer.run_batch_orchestrator(inbox, state_dir=sdir, queue_dir=qdir, work_root=work,
                                                    max_active=1, backend="live")
                    for a in consumer.emit_next_actions(sdir, qdir)["actions"]:
                        if a["type"] == "SUBAGENT_STAGE":
                            req = json.loads(Path(a["request_path"]).read_text(encoding="utf-8"))
                            store(Path(a["receipt_path"]), dict(fake(a["stage"], req["item"], {}, work), key=req["key"]))
            self.assertEqual(first, ["B"])

    def test_token_saving_strategies_end_to_end(self):
        from concurrent.futures import Future
        from experiments.common import stage0_3d_runners as s0

        # 1) Knife #4: 0-Token API cheatsheet (<4500B) + >15KB JSON summarizer (<4000B) + >15KB script harness reuse check
        r_api = subprocess.run(
            [sys.executable, "-X", "utf8", str(self.real_root / "experiments/common/tier1_harness.py"), "--api"],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(r_api.returncode, 0, r_api.stderr)
        self.assertLess(len(r_api.stdout.encode("utf-8")), 4500)
        self.assertIn("stage0_3d_runners", r_api.stdout)
        self.assertIn("run_remote_experiment.py", r_api.stdout)

        big_json = self.tmp / "big_result.json"
        store(big_json, {"headline": 61.5, "trials": [{"ep": i, "sr": 0.6} for i in range(900)]})
        self.assertGreater(big_json.stat().st_size, 15000)
        summary_txt = harness.summarize_result_json(big_json, max_depth=2)
        self.assertLess(len(summary_txt.encode("utf-8")), 1800)

        exp_tok = self.tmp / "experiments/tok_check"
        exp_tok.mkdir(parents=True)
        pad = "# " + ("x" * 16000) + "\n"
        (exp_tok / "run_heavy.py").write_text(pad, encoding="utf-8")
        rep1 = audit.Report("tok1")
        audit.check_code(exp_tok, rep1)
        self.assertTrue(any(w.startswith("[TOKEN]") for w in rep1.warns))
        (exp_tok / "run_heavy.py").write_text("from experiments.common import stage0_3d_runners\n" + pad, encoding="utf-8")
        rep2 = audit.Report("tok2")
        audit.check_code(exp_tok, rep2)
        self.assertFalse(any(w.startswith("[TOKEN]") for w in rep2.warns))

        # 2) Knife #4/#2: stage0_3d_runners self-test + 3-request key-bound probe early-stop & pass integration
        self.assertEqual(s0._self_test(), 0)
        splits = s0.build_disjoint_probe_holdout_splits(
            [1, 2], [101, 102], state_sampler_fn=lambda k: {"q": [k * 0.25, -0.1]}
        )
        arms = {
            "ours": {"action_dim": 4, "obs_dim": 8, "max_steps": 100, "action_limit": 1.0, "control_hz": 20},
            "dsal": {"action_dim": 4, "obs_dim": 8, "max_steps": 100, "action_limit": 1.0, "control_hz": 20},
            "herm": {"action_dim": 4, "obs_dim": 8, "max_steps": 100, "action_limit": 1.0, "control_hz": 20},
        }
        obs_t0 = {"nom": [[0.0] * 8], "pert": [[0.0] * 8]}
        self.make_experiment()
        cfg = SimpleNamespace(mode="explore", state=self.tmp / "s0_state", authorize=[], worker=None, scope=None, timeout=10)
        ev_scope = batch.route({"id": "S0STOP", "version": "v1"}, cfg)
        store(cfg.state / "S0STOP/v1/scope.json", dict(receipts("S0STOP")["scope"], key=ev_scope["key"]))
        ev_probe = batch.route({"id": "S0STOP", "version": "v1"}, cfg)
        self.assertEqual(ev_probe["action"], "WAIT_PROBE")
        s0.run_two_stage_gate0(
            idea_id="S0STOP", exp_dir=self.tmp / "experiments/mock", benchmark_name="Mock3D",
            arm_configs=arms, obs_t0_by_regime=obs_t0,
            probe_seeds=splits["probe_seeds"], holdout_seeds=splits["tier1_holdout_seeds"],
            probe_state_ids=splits["probe_state_ids"], holdout_state_ids=splits["holdout_state_ids"],
            stage0a_eval_fn=lambda _: {"oracle_sr": 0.80, "baseline_srs": {"dsal": 0.72, "herm": 0.71}},
            stage0b_duel_fn=lambda _: (_ for _ in ()).throw(AssertionError("Stage-0b must not run on Stage-0a fail")),
            receipt_path=cfg.state / "S0STOP/v1/probe.json",
            request_key=ev_probe["key"],
        )
        fin = batch.route({"id": "S0STOP", "version": "v1"}, cfg)
        self.assertEqual(fin["decision"], "STOP")

        # 3) Knife #1: Compact patrol <350B 3-line heartbeat when healthy, auto-expands on >600KB hub watermark
        class _FakePool:
            gpu_work = 0
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False
            def submit(self, fn, *a, **kw):
                fut = Future()
                name = getattr(fn, "__name__", "")
                if "l40s" in name:
                    fut.set_result("L40S_QUEUE (cached=True, active=1, pending=0, max_slot=P188):")
                elif "colab" in name:
                    fut.set_result("COLAB_STATUS cdp=True daemon_alive=True connected=True schedulable_idle=True")
                elif "gpumgr" in name:
                    fut.set_result("节点在线 7/12 | 远端可用空卡 1/5")
                elif "health" in name:
                    fut.set_result('DASHBOARD_8768: HTTP 200 {"ok": true}\nLEDGER_SUMMARY total=123 | L5=0')
                elif "batches" in name:
                    fut.set_result({"states": [], "alerts": [], "gpu_work": self.gpu_work})
                else:
                    fut.set_result("NUDGE_REQUIRED count=0\nUNDELIVERED_ALERT_REQUIRED count=0")
                return fut

        import concurrent.futures
        buf_ok = io.StringIO()
        with patch.object(concurrent.futures, "ThreadPoolExecutor", return_value=_FakePool()), \
                patch.object(queue, "_check_hub_context_watermarks", return_value=[]), \
                patch.object(queue, "l40s_live_counts", return_value=dict(running=1, pending=0, daemon_alive=True, daemon_pid="7")), \
                contextlib.redirect_stdout(buf_ok):
            self.assertEqual(queue.run_full_patrol(compact=True), 0)
        self.assertIn("PATROL_COMPACT_OK | L40S_LIVE running=1 pending=0 daemon=up", buf_ok.getvalue())
        self.assertLess(len(buf_ok.getvalue().encode("utf-8")), 350)

        buf_rot = io.StringIO()
        with patch.object(concurrent.futures, "ThreadPoolExecutor", return_value=_FakePool()), \
                patch.object(queue, "_check_hub_context_watermarks", return_value=["repo_manager(1397a2a7:720KB>=600KB)"]), \
                patch.object(queue, "l40s_live_counts", return_value=dict(running=1, pending=0, daemon_alive=True, daemon_pid="7")), \
                contextlib.redirect_stdout(buf_rot):
            self.assertEqual(queue.run_full_patrol(compact=True), 0)
        self.assertIn("HUB_ROTATION_RECOMMENDED", buf_rot.getvalue())

        # L40S idle while research GPU work is in flight is an alert (it must never stop); judged from a fresh full
        # read, so a running job hidden above 25 finished ones in the cached tail is not "idle".
        def patrol_with(live):
            pool = _FakePool()
            pool.gpu_work = 1
            buf = io.StringIO()
            with patch.object(concurrent.futures, "ThreadPoolExecutor", return_value=pool), \
                    patch.object(queue, "_check_hub_context_watermarks", return_value=[]), \
                    patch.object(queue, "l40s_live_counts", return_value=live), contextlib.redirect_stdout(buf):
                self.assertEqual(queue.run_full_patrol(compact=True), 0)
            return buf.getvalue()
        idle = patrol_with(dict(running=0, pending=0, daemon_alive=True, daemon_pid="7"))
        self.assertIn("L40S_IDLE gpu_work=1", idle)
        self.assertNotIn("PATROL_COMPACT_OK", idle)
        self.assertIn("PATROL_COMPACT_OK", patrol_with(dict(running=1, pending=0, daemon_alive=True, daemon_pid="7")))
        self.assertIn("L40S_DAEMON_DOWN pid=64", patrol_with(dict(running=0, pending=1, daemon_alive=False, daemon_pid="64")))
        self.assertIn("L40S_UNREADABLE", patrol_with(None))

        # 4) Knife #5: 0-Token offline novelty audit log assembly via batch_novelty_fetch.py --build-audit-log -
        nov_dir = self.tmp / "experiments/nov_zero_tok"
        nov_dir.mkdir(parents=True)
        spec_in = {
            "idea_id": "NOV-01",
            "stage": "gateA",
            "verdict": "YELLOW",
            "openreview_attribution_clean": True,
            "searchers": [
                {"id": "sA", "queries": ["q1", "q2", "q3", "q4", "q5"]},
                {"id": "sB", "queries": ["q6", "q7", "q8", "q9", "q10"]},
            ],
            "hits": [{"arxiv_id": "2612.14443", "title": "DSAL", "overlap_level": "high", "cited": True, "delta_boundary": "burst lag"}],
        }
        r_nov = subprocess.run(
            [
                sys.executable, "-X", "utf8", str(self.real_root / "scripts/batch_novelty_fetch.py"),
                "--out-dir", str(nov_dir), "--skip-online-verify", "--build-audit-log", "-",
            ],
            input=json.dumps(spec_in), capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(r_nov.returncode, 0, r_nov.stderr)
        rep_nov = audit.Report("nov")
        audit.check_novelty(nov_dir, rep_nov, required=True)
        self.assertEqual(rep_nov.errors, [])


    def test_codex_patrol_folds_status_usage_and_review_backlog(self):
        """All dialogues on Codex: the 30-minute patrol reads W once (lane/hub state, its own alerts, automatic
        pauses, stale heartbeats, 24h token use); a fresh ticket stays compact only while the service of its role
        takes tickets; the rotation watermark reads a Codex thread's context from its rollout. One bad file never
        breaks the patrol."""
        import concurrent.futures
        from concurrent.futures import Future
        w = self.tmp / "watch"
        now = time.time()

        def put(name, **st):
            (w / name).mkdir(parents=True, exist_ok=True)
            (w / name / "status.json").write_text(json.dumps(st), encoding="utf-8")
        put("B", status="ACTIVE")
        put("hub-auditor", status="WAITING")
        put("hub-controller", status="RUNNING", alerts=[])
        sess = w / "B" / "sessions"
        sess.mkdir()
        fresh = time.strftime("%Y%m%d-%H%M%S", time.localtime(now - 600))
        old = time.strftime("%Y%m%d-%H%M%S", time.localtime(now - 3 * 86400))
        (sess / f"{fresh}-aaaaaaaaaaaa.json").write_text(json.dumps({"role": "probe", "usage": {"input_tokens": 2_000_000,
                                  "cached_input_tokens": 1_500_000, "output_tokens": 40_000}}), encoding="utf-8")
        (sess / f"{fresh}-cccccccccccc.json").write_text(json.dumps({"role": "probe", "usage": ["bad"]}), encoding="utf-8")
        (sess / f"{fresh}-dddddddddddd.json").write_text(json.dumps({"role": "probe", "usage": {"input_tokens": "x"}}),
                                                          encoding="utf-8")
        (sess / f"{old}-bbbbbbbbbbbb.json").write_text(json.dumps({"role": "probe", "usage": {"input_tokens": 9_000_000}}),
                                                        encoding="utf-8")
        res = queue.codex_watch_summary(w, now=now)
        self.assertEqual(res["alerts"], [])
        self.assertEqual(res["usage"]["probe"], {"n": 1, "input": 2_000_000, "cached": 1_500_000, "output": 40_000})
        self.assertIn("tok24h in=2.0M cached=1.5M out=0.0M n=1", queue._codex_lines(res, compact=True)[0])

        # States ar_watch 0.2.3 actually writes that need the monitor.
        put("D01", status="REBIND_REQUIRED", reason="protected paths differ")
        put("D02", status="NEEDS_RECONCILE", needs_reconcile=["c1"])
        put("D03", status="PAUSED", reason="RuntimeError boom")
        put("D04", status="PAUSED", reason="manual pause, keep in-flight attempts")
        put("D05", status="ACTIVE", unregistered_hubs=["controller"])
        (w / "D06").mkdir()
        (w / "D06" / "settings.json").write_text("{}", encoding="utf-8")
        put("hub-controller", status="RUNNING", alerts=[{"idea": "X"}])
        os.utime(w / "hub-auditor" / "status.json", (now - 600, now - 600))
        alerts = queue.codex_watch_summary(w, now=now)["alerts"]
        for want in ("CODEX_REBIND_REQUIRED D01", "CODEX_NEEDS_RECONCILE D02", "CODEX_AUTO_PAUSED D03",
                     "CODEX_UNREGISTERED_HUBS D05", "CODEX_NO_STATUS D06", "CODEX_ALERT hub-controller (1)",
                     "CODEX_STALE hub-auditor"):
            self.assertTrue(any(a.startswith(want) for a in alerts), (want, alerts))
        self.assertFalse(any("D04" in a for a in alerts))
        for name in ("D01", "D02", "D03", "D04", "D05"):
            (w / name / "status.json").unlink()
        (w / "D06" / "settings.json").unlink()
        put("hub-controller", status="RUNNING", alerts=[])
        os.utime(w / "hub-auditor" / "status.json", None)

        class _Pool:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False
            def submit(self, fn, *a, **kw):
                fut, name = Future(), getattr(fn, "__name__", "")
                fut.set_result({"states": [], "alerts": [], "gpu_work": 0} if "batches" in name else
                               'DASHBOARD_8768: HTTP 200 {"ok": true}\nLEDGER_SUMMARY total=1' if "health" in name else
                               "NUDGE_REQUIRED count=0\nUNDELIVERED_ALERT_REQUIRED count=0\n"
                               "PENDING_REVIEW_QUEUE count=1 items=[x]" if "stalls" in name else
                               "COLAB_STATUS schedulable_idle=True" if "colab" in name else "OK")
                return fut

        def patrol(submitted, role="auditor", raw=None):
            queue.REVIEW_QUEUE_FILE.write_text(raw if raw is not None else json.dumps({"items": [{"idea_id": "X",
                "role": role, "version": "v1", "status": "PENDING",
                "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(submitted))}]}), encoding="utf-8")
            buf = io.StringIO()
            with patch.object(concurrent.futures, "ThreadPoolExecutor", return_value=_Pool()), \
                    patch.object(queue, "_check_hub_context_watermarks", return_value=[]), \
                    patch.object(queue, "l40s_live_counts", return_value=dict(running=1, pending=0, daemon_alive=True, daemon_pid="7")), \
                    patch.dict(os.environ, {"AUTO_RESEARCH_WATCH_DIR": str(w)}), contextlib.redirect_stdout(buf):
                self.assertEqual(queue.run_full_patrol(compact=True), 0)
            return buf.getvalue()
        ok = patrol(now - 300)
        self.assertIn("PATROL_COMPACT_OK", ok)
        self.assertIn("pending_reviews=1", ok)
        self.assertIn("CODEX | B=ACTIVE hub-auditor=WAITING hub-controller=RUNNING", ok)
        late = patrol(now - 2 * 3600)
        self.assertNotIn("PATROL_COMPACT_OK", late)
        self.assertIn("REVIEW_BACKLOG count=1", late)
        self.assertIn("=== [6] CODEX LANES & REVIEW SERVICES ===", late)
        # The service of the ticket's role is stopped: a fresh ticket alerts at once.
        put("hub-controller", status="STOPPED")
        self.assertIn("REVIEW_BACKLOG count=1 oldest=5m roles=controller", patrol(now - 300, role="controller"))
        self.assertIn("PATROL_COMPACT_OK", patrol(now - 300, role="auditor"))
        (w / "hub-controller" / "status.json").unlink()
        self.assertNotIn("PATROL_COMPACT_OK", patrol(now - 300, role="controller"))
        put("hub-controller", status="WAITING")
        self.assertIn("REVIEW_BACKLOG", patrol(0, raw=json.dumps({"items": None})))
        self.assertIn("REVIEW_BACKLOG", patrol(0, raw=json.dumps({"items": ["bad"]})))

        cid = "019b2c3d-4e5f-7a8b-9c0d-1e2f_3a4b5c6d"
        roll = self.tmp / "codex" / "sessions" / "2026" / "12" / "17"
        roll.mkdir(parents=True)
        def tc(total):
            return json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {
                "last_token_usage": {"input_tokens": total - 1000, "output_tokens": 1000, "total_tokens": total},
                "model_context_window": 272_000}}})
        filler = json.dumps({"type": "response_item", "payload": {"text": "x" * 1000}})
        (roll / f"rollout-2026-12-17T00-00-00-{cid}.jsonl").write_text(
            "\n".join([json.dumps({"type": "session_meta"}), tc(50_000)] + [filler] * 300 + [tc(100_000), filler, tc(180_000)])
            + "\n", encoding="utf-8")
        self.assertEqual(queue._codex_context_tokens(cid, self.tmp / "codex" / "sessions"), (180_000, 272_000))
        self.assertIsNone(queue._codex_context_tokens("missing-thread-id", self.tmp / "codex" / "sessions"))
        queue.STATE_DIR.mkdir(parents=True, exist_ok=True)
        (queue.STATE_DIR / "repo_manager_id.txt").write_text("\ufeff" + cid + "\n", encoding="utf-8")
        with patch.dict(os.environ, {"CODEX_HOME": str(self.tmp / "codex")}):
            warns = queue._check_hub_context_watermarks(self.tmp / "no-antigravity")
            self.assertEqual(warns, ["repo_manager(019b2c3d:180k/272k tokens)"])
            self.assertEqual(queue._check_hub_context_watermarks(self.tmp / "no-antigravity", codex_ratio=0.7), [])

if __name__ == "__main__":
    unittest.main()
