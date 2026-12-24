"""Use the real queue transaction on temporary files and replace only preflight and Bridge I/O."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import re
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import general_gpu_resume as resume
from general_bridge import Bridge, load_queue_file
from general_store import atomic, encoded, find_repo_root
from plan_gate import read_object
from plan_strategy import digest


_REPO = find_repo_root(Path(__file__).resolve().parent)
_DEPLOYED_Q = _REPO.parent / "offline-queue"
SOURCE = _DEPLOYED_Q if (_DEPLOYED_Q / "gpu_queue.py").is_file() else (_REPO / "scripts" / "offline_queue")
TOPIC = "NV504-09"
REQUEST = f"{TOPIC}-general-execution-0010-674d5eb2d2"
ATTEMPT = "a1_64141d85"
MAIL = "local-fixture"


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo = self.base / "repo"
        self.queue_dir = self.base / "queue"
        self.queue_dir.mkdir()
        self.root = self.repo / "_scratch" / "codex_a2r_physics_20261218" / "controller_v14"
        self.area = self.root / "general" / TOPIC
        self.request = self.area / "bridge" / REQUEST / "request.md"
        self.attempt = self.request.parent / "attempts" / ATTEMPT
        self.started = self.request.with_name("start.json")
        self.journal = self.attempt / "gpu-submission.json"
        self.work = self.repo / "experiments" / "nv504_09_fixture" / "gpt-work" / f"{TOPIC}-general-execution-0010"
        self.experiment = self.work.parents[1]
        self.remote = self.work / "remote"
        self.remote.mkdir(parents=True)
        script = self.remote / "run_stage0.py"
        script.write_text("raise AssertionError('the isolated test never runs this')", encoding="utf-8")
        evidence = self.experiment / "reuse.json"
        evidence.write_text("{}", encoding="utf-8")
        baseline = self.experiment / "baseline.py"
        baseline.write_text("# fixture", encoding="utf-8")
        self.output = self.work / "stage0a.json"
        self.preflights = Mock(return_value=SimpleNamespace(returncode=0, stdout="", stderr=""))
        self.queue = self.make_queue(self.preflights)
        atomic(self.queue_dir / self.queue.STORE, encoded(self.queue._empty()))
        self.env = dict(AUTO_RESEARCH_MODE="explore", CODEX_GENERAL_GPU_TOPIC=TOPIC,
                        CODEX_GENERAL_GPU_REQUEST=REQUEST, CODEX_GENERAL_GPU_ATTEMPT=ATTEMPT,
                        CODEX_GENERAL_GPU_MAIL=MAIL)
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, self.env).start()
        patch.object(resume, "validate_binding").start()
        patch.dict("sys.modules", {"context_watermarks": SimpleNamespace(evaluate_cid_watermark=lambda *_a, **_k: {
            "tokens": 1, "soft": 100, "hard": 200, "role": "direction"})}).start()
        token = "fixture-original-token"
        token_sha = digest(token.encode())
        atomic(self.request, b"request fixture\n")
        atomic(self.started, encoded(dict(topic=TOPIC, request=REQUEST, attempt=ATTEMPT, item="probe",
                                          event="frozen-event", token_sha256=token_sha)))
        atomic(self.attempt / "start-token.json", encoded(dict(request=REQUEST, attempt=ATTEMPT, token=token)))
        budget = dict(gpu_hours=1.5, cpu_seconds=5141)
        contract = dict(allow_gpu=True, allow_write=True, budget_gpuh=1.5,
                        execution_route="astra_high_v1", stage="probe", sandbox_mode="workspace-write",
                        isolated_workdir=self.rel(self.work), network_access=True,
                        route={"model": "gpt-6.3-astra", "effort": "high", "profile": "astra_high_coding"})
        self.record = dict(id=REQUEST, topic=TOPIC, role="execution", local_handoff="binding", contract=contract,
                           request=self.rel(self.request), request_sha256=digest(self.request.read_bytes()))
        self.slot = dict(request=REQUEST, status="started", attempt=ATTEMPT, workdir=self.rel(self.work),
                         token_sha256=token_sha, contract=dict(stage="probe", budget=budget))
        self.state = dict(local_handoff="binding", requests={REQUEST: self.record},
                          batch=dict(event="frozen-event", items={"probe": self.slot}),
                          pack=dict(direction="NV504", owner="nv504-owner", experiment_dir=self.rel(self.experiment),
                                    budget={"gpu_hours": 2.0, "cpu_seconds": 8192}),
                          spent=dict(gpu_hours=0, cpu_seconds=0))
        self.save_state()
        self.job = dict(contract=contract.copy(), worker_stamp=42)
        bridge = SimpleNamespace(
            host=SimpleNamespace(_runner_alive=lambda job: job.get("worker_stamp") == 42),
            receipt=Mock(return_value=(self.request, self.job, ATTEMPT)),
            state=lambda **_: {"by_request_key": {REQUEST: {"primary_mail": MAIL}}},
            state_path=self.queue_dir / "bridge-state.json",
        )
        self.controller = SimpleNamespace(repository=self.repo, path=lambda _: self.area,
                                          direction_session=lambda _: "nv504-direction-session",
                                          bridge=bridge, active_item=Mock())
        self.argv = ["--lane", "gpt", "--cid", "nv504-owner", "--topic", TOPIC, "--stage", "probe", "--est-gpuh", "1.5",
                     "--", "--dir", self.rel(self.remote), "--script", self.rel(script), "--task", REQUEST,
                     "--remote-json", "stage0a.json", f"--local-json={self.rel(self.output)}",
                     "--script-args", "--out {out} --wall-seconds 4820 --cpu-seconds 4696",
                     "--remote-timeout", "4980", "--remote-cpu-limit", "4856", "--max-wait", "9000",
                     "--vram-mib", "8000", "--l40s-resource", "exclusive", "--require-key", "status",
                     "--extra-upload", self.rel(evidence), "--extra-upload", self.rel(baseline)]

    def save_state(self):
        atomic(self.area / "state.json", encoded(self.state))

    def rel(self, path):
        return path.relative_to(self.repo).as_posix()

    def make_queue(self, preflight):
        queue = load_queue_file(SOURCE / "gpu_queue.py", "gpu_queue_test_loaded")
        queue.QUEUE_DIR, queue.REPO_ROOT = self.queue_dir, self.repo
        queue.subprocess = SimpleNamespace(run=preflight)
        return queue

    def run_cli(self, action, *args):
        messages = io.StringIO()
        with redirect_stdout(messages), redirect_stderr(messages), patch.object(resume, "load_queue", return_value=self.queue), \
                patch.object(resume.general, "Controller", return_value=self.controller):
            rc = resume.main([action, *args])
        return rc, messages.getvalue()

    def submit(self, args=None):
        return self.run_cli("submit-once", *(self.argv if args is None else args))

    def change_store(self, update):
        self.queue.mutate(update)

    def proof(self):
        with patch.object(resume, "ROOT", self.root), patch.object(resume, "load_queue", return_value=self.queue), \
                patch.object(resume.general, "Controller", return_value=self.controller):
            return resume.can_retry_intent(self.queue_dir, self.journal)

    def test_terminal_and_changed_payload_reuse_same_id(self):
        self.assertEqual(self.submit()[0], 0)
        self.preflights.assert_called_once()
        row = self.queue.load()["tasks"][0]
        self.assertEqual(row["argv_task"], REQUEST)
        self.assertEqual(row["codex_general"]["attempt"], ATTEMPT)
        self.assertEqual(read_object(self.journal.read_bytes())["id"], "T0001")
        for status in ("failed", "cancelled", "done"):
            with self.subTest(status=status):
                self.change_store(lambda data: data["tasks"][0].update(status=status, note="mutable queue note"))
                rc, out = self.submit()
                self.assertEqual(rc, 0, out)
                self.assertIn('"id": "T0001"', out)
                self.assertIn(f'"status": "{status}"', out)
        rc, out = self.submit(["--priority", "45", *self.argv])
        self.assertEqual(rc, 1)
        self.assertIn("different GPU payload", out)
        self.preflights.assert_called_once()
        self.assertEqual(len(self.queue.load()["tasks"]), 1)

    def test_commit_before_receipt_reattaches_after_power_loss(self):
        def interrupted(path, raw):
            if path == self.journal and read_object(raw)["id"] is not None:
                raise OSError("injected loss after native queue commit")
            atomic(path, raw)

        with patch.object(resume, "atomic", side_effect=interrupted):
            self.assertEqual(self.submit()[0], 1)
        self.assertIsNone(read_object(self.journal.read_bytes())["id"])
        self.assertFalse(self.proof())
        self.assertIn('"id": "T0001"', self.run_cli("status")[1])
        self.assertEqual(self.submit()[0], 0)
        self.assertEqual(read_object(self.journal.read_bytes())["id"], "T0001")
        self.preflights.assert_called_once()

    def test_intent_before_queue_commit_retries_only_when_store_proves_empty(self):
        with patch.object(self.queue, "_atomic_write", side_effect=OSError("injected loss before native queue commit")):
            self.assertEqual(self.submit()[0], 1)
        self.assertIsNone(read_object(self.journal.read_bytes())["id"])
        self.assertTrue(self.proof())
        self.assertIn('"status": "not_submitted"', self.run_cli("status")[1])
        pending = self.output.with_name(self.output.name + ".pending")
        pending.touch()
        self.assertFalse(self.proof())
        self.assertEqual(self.submit()[0], 1)
        pending.unlink()
        self.output.write_text("{}", encoding="utf-8")
        self.assertFalse(self.proof())
        self.output.unlink()
        self.assertEqual(self.submit()[0], 0)
        self.assertEqual(self.queue.load()["tasks"][0]["id"], "T0001")

    def test_missing_store_or_original_id_denies_requeue(self):
        self.assertEqual(self.submit()[0], 0)
        self.change_store(lambda data: data["tasks"].clear())
        self.assertIn("missing or ambiguous", self.submit()[1])
        (self.queue_dir / self.queue.STORE).unlink()
        self.assertIn("store unavailable", self.submit()[1])
        self.preflights.assert_called_once()

    def test_authority_scope_budget_and_strict_preflight(self):
        cases = [(["--no-check", *self.argv], "strict preflight"),
                 (self.argv + ["--local-json=elsewhere.json"], "duplicate runner"),
                 (self.argv + ["--allow-unregistered"], "strict preflight"),
                 (self.argv + ["--remote-timeout=5400"], "duplicate runner")]
        for argv, expected in cases:
            with self.subTest(expected=expected):
                rc, out = self.submit(argv)
                self.assertEqual(rc, 1)
                self.assertIn(expected, out)
        self.slot["token_sha256"] = "0" * 64
        self.save_state()
        self.assertIn("token do not match", self.submit()[1])
        self.preflights.assert_not_called()

    def test_one_original_transaction_with_concurrent_requests(self):
        pref = Barrier(2)
        captured = []
        for _ in range(2):
            queue = self.make_queue(lambda *_a, **_k: (pref.wait(timeout=5), SimpleNamespace(returncode=0))[1])
            native = queue.cmd_submit
            queue.cmd_submit = captured.append
            queue.main(["submit", *self.argv])
            queue.cmd_submit = native
            captured[-1] = (resume.Submission(self.controller, queue, TOPIC, REQUEST, ATTEMPT, MAIL), captured[-1])

        def run(instance, options):
            try:
                return instance.submit(options)["id"]
            except (OSError, ValueError) as exc:
                return str(exc)

        with ThreadPoolExecutor(2) as pool:
            outcomes = [future.result() for future in [pool.submit(run, *pair) for pair in captured]]
        self.assertEqual(outcomes, ["T0001", "T0001"])
        self.assertEqual([row["id"] for row in self.queue.load()["tasks"]], ["T0001"])
        self.assertIn('"id": "T0001"', self.submit()[1])

    def test_cancel_guard_checks_explicit_and_implicit_output_paths(self):
        bridge = Bridge(self.repo, host=SimpleNamespace(), state_path=self.queue_dir / "bridge.json")
        row = dict(status="cancelled", est_gpuh=0, vram_mib=0, attempts=0, node="", attempt_records=[],
                   history=[dict(ev="cancel", confirmed_stopped=True)])
        for style in ("separate", "equals", "default"):
            with self.subTest(style=style), patch("general_bridge.load_queue", return_value=self.queue):
                argv = ["--dir", self.rel(self.remote), "--remote-json=stage0a.json"]
                output = self.output
                if style == "separate":
                    argv += ["--local-json", self.rel(output)]
                elif style == "equals":
                    argv += [f"--local-json={self.rel(output)}"]
                else:
                    output = self.remote / "results" / "stage0a.json"
                    output.parent.mkdir(exist_ok=True)
                pending = output.with_name(output.name + ".pending")
                pending.touch()
                self.assertFalse(bridge._row_is_verified_zero_cost_cancelled(dict(row, argv=argv)))
                pending.unlink()
                self.assertTrue(bridge._row_is_verified_zero_cost_cancelled(dict(row, argv=argv)))
                self.assertFalse(bridge._row_is_verified_zero_cost_cancelled(
                    dict(row, argv=argv, attempts=1, note="STOPPED", node="4090-A")))

    def test_l40s_terminal_check_matches_every_exact_job_id(self):
        bridge = Bridge(self.repo, host=SimpleNamespace(), state_path=self.queue_dir / "bridge.json")
        for name in ("l40s_exec.py", "wait_job_done.py"):
            (self.queue_dir / name).touch()
        terminal = Mock(return_value="[done] P1 p1_aa_extra | 0 | p1_aa\n[done] P2 p2_bb | 0 | finished")
        watcher = SimpleNamespace(L40S_STATUS_CMD="fixture only", QUEUE_LINE_RE=re.compile(
            r"^\[(\w+)\] (P\d+) (\S+) \| ([^|]+) \| (.*)$"))
        with patch("general_bridge.load_queue_file", side_effect=lambda path, _: (
                watcher if path.name == "wait_job_done.py" else SimpleNamespace(run_remote=terminal))):
            self.assertFalse(bridge._l40s_jobs_are_terminal({"p1_aa", "p2_bb"}))
            terminal.return_value += "\n[failed] P1 p1_aa | 0 | finished"
            self.assertTrue(bridge._l40s_jobs_are_terminal({"p1_aa", "p2_bb"}))
            terminal.return_value += "\n[running] P1 p1_aa | 0 | conflicting"
            self.assertFalse(bridge._l40s_jobs_are_terminal({"p1_aa", "p2_bb"}))


if __name__ == "__main__":
    unittest.main()
