"""Isolated local handoff and worker tests with mock model outputs."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import general
import general_local
from general_bridge import request_bytes
from plan_gate import read_object
import plan_strategy
import test_general


class LocalFlowTests(unittest.TestCase):
    # Share only data construction and mocked model templates with the original suite.
    setUp = test_general.GeneralFlowTests.setUp
    ref = test_general.GeneralFlowTests.ref
    ptr = test_general.GeneralFlowTests.ptr
    save = staticmethod(test_general.GeneralFlowTests.save)
    plan_answer = test_general.GeneralFlowTests.plan_answer
    host = test_general.load_host(test_general.SOURCE, prefer_deployed=False)

    def setup_local(self, **settings):
        self.m = self.repo / self.host.GENERAL_RUNTIME_DIR
        self.m.mkdir(parents=True)
        code_dir = self.repo / self.host.GENERAL_CONTROLLER_DIR
        code_dir.mkdir(parents=True, exist_ok=True)
        (code_dir / "general_local.py").touch()
        self.ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: self.row)
        self.local = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: self.row, local=True)
        self.cfg = dict(self.bridge.config(), codex="fixture-no-codex", **settings)
        self.save(self.queue / self.host.CONFIG_FILE, self.cfg)
        self.spawned = []
        for key, fn in {"_local_controller": lambda cfg: self.local, "_spawn": self.spawn,
                        "_pid_alive": lambda pid: pid == 404, "resolve_codex": lambda _cfg: "mock-model"}.items():
            patcher = patch.object(self.host, key, fn)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.ctrl.register(self.pack)

    def spawn(self, mid):
        self.spawned.append(mid)
        return 404

    def handoff(self):
        auth = dict(os.environ, AUTO_RESEARCH_MODE="explore", AUTO_RESEARCH_DIRECTION="NV77",
                    AUTO_RESEARCH_DIRECTION_SESSION=self.pack["direction_session"])
        with patch.object(os, "environ", auth):
            return self.ctrl.handoff(self.topic, self.research, self.due)

    def terminal(self):
        return read_object((self.local.path(self.topic) / general_local.RESULT).read_bytes())

    def model(self, *, outcome="completed", decision="continue", red=False, outlet=None,
              blocked=None, bad_digest=False, conflicting_plan=False, transient_start=False,
              missing_comparator=False):
        mid = self.spawned[-1]
        seen = []

        def invoke(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
            if transient_start and not seen:
                seen.append(None)
                return self.host.CLI_START_TRANSIENT
            packet = read_object((req.parent / "input.json").read_bytes())
            role = packet["role"]
            seen.append(role)
            current = self.host._state()["jobs"][mid]
            contract = current["contract"]
            mother_plan = packet.get("planning_route") == self.host.GENERAL_MOTHER_PLAN
            self.assertEqual(contract["route"]["effort"], "high")
            self.assertEqual(contract["route"]["model"], "gpt-6.3-astra")
            self.assertEqual(argv[argv.index("-m") + 1], "gpt-6.3-astra")
            self.assertIn('model_reasoning_effort="high"', argv)
            self.assertNotIn("AUTO_RESEARCH_DIRECTION_SESSION", env)
            if role in {"plan", "accept"}:
                self.assertEqual(packet["scientific_design"]["subject"], self.subject)
                self.assertIn("**科学设计**", req.read_text(encoding="utf-8"))
                self.assertLessEqual(req.stat().st_size, 4096)
            if role == "plan":
                brief = prompt.decode("utf-8")
                self.assertNotIn("3 条内", brief)
                exact = self.inherited_values(brief)
                self.assertEqual(exact["binding"], packet["binding"])
                self.assertEqual(exact["research"], packet["research"])
                self.assertEqual(exact["prior_closeout"], packet["prior_closeout"])
                if mother_plan:
                    self.assertEqual(contract["planning_route"], self.host.GENERAL_MOTHER_PLAN)
                    thread = "local-fixture-mother"
                    if "resume" in argv:
                        self.assertIn(thread, argv)
                        self.assertEqual(argv[argv.index("--sandbox") + 1], "read-only")
                    for event in (
                        {"type": "thread.started", "thread_id": thread},
                        {"type": "event_msg", "payload": {"type": "token_count", "info": {
                            "model_context_window": 258400, "last_token_usage": {"total_tokens": 45000}}}},
                    ):
                        log.write((json.dumps(event) + "\n").encode("utf-8"))
            elif role == "accept":
                self.assertNotIn("resume", argv)
                self.assertTrue(contract["fresh_thread"])
            if "acceptance_thesis" in self.pack:
                self.assertEqual(packet["acceptance_thesis"], self.pack["acceptance_thesis"])
            if blocked is not None:
                result = {}
            elif role == "plan" and outlet:
                result = dict(continuation=dict(decision=outlet, reason="原件对照已关闭这项未决判断", stage=None))
            elif role == "plan":
                result = self.plan_answer(packet)
                if missing_comparator:
                    result["plan"]["tasks"][0].update(
                        purpose="mainline", control="fixture control omits reviewed comparator")
                if mother_plan:
                    for key in (*packet["binding"], "schema_version", "hypothesis_id", "hypothesis", "original_endpoint"):
                        del result["plan"][key]
                    for key in ("schema_version", "code", "plan_id", "generation", "hub", "subject", "research", "closeout"):
                        del result["strategy"][key]
                    if conflicting_plan:
                        result["plan"]["original_endpoint"] = "conflicting endpoint"
                for item in result["execution"].values():
                    item.pop("task_mode")
                if packet.get("prior_batch"):
                    self.assertTrue(packet["prior_batch"]["items"]["reconcile"]["artifacts"])
            elif role == "execution":
                self.assertEqual(contract["execution_route"], "astra_high_v1")
                self.assertEqual(contract["route"]["profile"], "astra_high_coding")
                self.assertNotIn(str(self.repo), argv)
                claimed = self.ctrl.start(self.topic, packet["request_id"], current["attempt_id"])
                with self.assertRaises(ValueError):
                    self.ctrl.start(self.topic, packet["request_id"], current["attempt_id"])
                artifact = self.repo / claimed["workdir"] / "data.json"
                self.save(artifact, {"provenance": "isolated mock execution"})
                result = dict(token=claimed["token"], cpu_seconds=3, outcome=outcome,
                              artifacts=[self.ptr(artifact)], findings=[self.ref(artifact)])
            else:
                items = packet["items"]
                refs = [items["reconcile"]["artifacts"][0]["path"]]
                complete = items["reconcile"]["outcome"] == "completed"
                completed = len(self.ctrl.status(self.topic)["history"])
                result = dict(
                    continuation=dict(decision=decision, stage=None, reason="Reviewed mock evidence."),
                    acceptance=dict(evidence=refs, opportunities=[], paths={"CPL-original-protocol-recheck": dict(
                        impact="changed" if complete else "not_run", failure_scope="none",
                        judgment="Independent mock groups", evidence=refs)}),
                    closeout=dict(dimensions={key: dict(judgment="Independent groups", evidence=refs)
                                              for key in plan_strategy.RESULTS},
                                  versions=[dict(version=f"v{completed+1}", kind="research" if complete else "infrastructure",
                                                 stage="probe", stage_complete=False,
                                                 endpoint=dict(net=-1 if red else 1, interval=[-2, -0.5] if red else [0.2, 2],
                                                               win_rate=0 if red else 0.5, guardrails=True,
                                                               evidence=refs) if complete else None,
                                                 proxy_improved=False, oracle_gain_pct=None,
                                                 online_delta=None, evidence=refs)],
                                  reviews=[], goal_shift=None, evidence=refs,
                                  resources=dict(used="3 CPU secs, 0 GPU", excluded="none")))
            if not mother_plan:
                result.update(role=role, packet_sha256=plan_strategy.digest((req.parent / "input.json").read_bytes()))
            if bad_digest:
                result["packet_sha256"] = "0" * 64
            verdict = "BLOCKED" if blocked else "OK" if outlet else "DONE"
            reply = dict(id=packet["request_id"], verdict=verdict, summary=blocked or "Temporary model response.",
                         findings=[], artifacts=[], next=[], gpuh=0, general=result)
            self.save(attempt_dir / ("reply.json" if role == "execution" else "last_message.txt"), reply)
            return 0

        with patch.object(self.host, "_run_codex", invoke):
            self.assertEqual(self.host.cmd_run(SimpleNamespace(mail=mid)), 0)
        return seen[-1]

    def test_two_batches_and_once_only_delivery(self):
        self.pack["acceptance_thesis"] = {"claim": "关键现象预测与替代解释 🧪" * 180, "stop_for_paper": "验证分叉后收口"}
        self.setup_local()
        with self.assertRaisesRegex(ValueError, "bound Antigravity"):
            self.ctrl.handoff(self.topic, self.research, self.due)
        first = self.handoff()
        with self.assertRaisesRegex(ValueError, "once-only"):
            self.handoff()
        with self.assertRaisesRegex(ValueError, "different Bridge"):
            self.ctrl.plan_request(self.topic, self.research, self.due)
        self.host.tick(spawn=self.spawn)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), 1)
        self.assertIn(first["request"], self.spawned[0])
        self.assertEqual([self.model(), self.model(), self.model()], ["plan", "execution", "accept"])
        self.assertEqual([self.model(), self.model(), self.model(decision="stop")], ["plan", "execution", "accept"])
        self.assertEqual(len(self.spawned), 6)
        self.assertEqual(self.terminal()["outcome"], "completed")
        self.assertEqual(len(self.terminal()["history"]), 2)
        self.assertEqual(self.terminal()["spent"]["cpu_seconds"], 6)
        self.host.tick(spawn=self.spawn)
        messages = self.host.ar_mail.inbox("NV77", include_done=True, qdir=self.queue)
        self.assertEqual(len(messages), 1)
        self.assertEqual(self.host.ar_mail.inbox("gpt", include_done=True, qdir=self.queue), [])
        self.host.ar_mail.ack("NV77", [messages[0]["id"]], qdir=self.queue)
        (self.local.path(self.topic) / "codex_result_delivery.json").unlink()
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.host.ar_mail.inbox("NV77", include_done=True, qdir=self.queue)), 1)

    def test_no_experiment_planning_outlet_keeps_one_verified_reply(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model(outlet="stop")
        self.host.tick(spawn=self.spawn)
        result = self.terminal()
        self.assertEqual(result["outcome"], "stopped")
        self.assertIn("本轮规划未派实验", result["reason"])
        self.assertIsNone(result["batch"])
        self.assertIsNone(result["accepted"])
        self.assertEqual(len(self.spawned), 1)
        self.assertIn("/reply.json", result["planning_terminal"]["receipt"]["path"])
        self.assertEqual(len(self.host.ar_mail.inbox("NV77", include_done=True, qdir=self.queue)), 1)

    def test_wrong_digest_cannot_accept_a_planning_outlet(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model(outlet="stop", bad_digest=True)
        result = self.terminal()
        self.assertEqual(result["outcome"], "review")
        self.assertIn("without a verified reply", result["reason"])
        self.assertNotIn("planning_terminal", result)
        self.assertEqual(len(self.spawned), 1)

    def test_blocked_plan_preserves_verified_reason(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        reason = "原终点与强基线分母冲突，需要方向窗裁定。"
        self.model(blocked=reason)
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertEqual(self.terminal()["reason"], reason)
        self.assertEqual(len(self.spawned), 1)

    def test_mother_reuses_signed_thread_beyond_short_cache_limits_and_keeps_acceptance_fresh(self):
        self.setup_local(thread_reuse_ttl_s=1, thread_reuse_max_turns=1, thread_reuse_max_tokens=1)
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.model(), "plan")
        self.assertEqual(self.model(), "execution")
        self.assertEqual(self.model(), "accept")
        self.assertEqual(self.model(), "plan")
        state = self.host._read_threads()["mothers"][self.topic]
        self.assertEqual(state["thread_id"], "local-fixture-mother")
        self.assertEqual(state["generation"], 1)
        self.assertEqual(state["history"], [])
        second = [mid for mid in self.spawned if "-general-plan-" in mid][-1]
        log = (self.queue / self.host.LOGS / f"{second}.log").read_text(encoding="utf-8")
        self.assertIn("thread_mode=resume thread_id=local-fixture-mother", log)
        self.assertEqual(self.host._acquire_mother_thread(self.topic, self.local.path(self.topic), "a1_abcdefgh")[0],
                         "local-fixture-mother")
        with patch.object(self.host, "_pid_is_alive", return_value=True):
            contender = self.host._acquire_mother_thread(self.topic, self.local.path(self.topic), "a1_bcdefghi")
        self.assertEqual(contender, (None, None, "mother_in_use"))

    def test_mother_automatic_fields_reject_an_explicit_scientific_conflict(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model(conflicting_plan=True)
        result = self.terminal()
        self.assertEqual(result["outcome"], "review")
        self.assertIn("frozen planning field original_endpoint", result["reason"])
        self.assertEqual(len(self.spawned), 1)

    def test_adopt_mother_verifies_original_attempt_and_is_idempotent(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        cache_path = self.queue / self.host.THREADS_FILE
        cache_path.unlink()
        expected = "local-fixture-mother"
        report = self.host._adopt_mothers([self.topic, "NV77-04"], self.repo, dry_run=True)
        self.assertEqual(report[self.topic]["thread_id"], expected)
        self.assertEqual(report["NV77-04"]["status"], "unavailable")
        self.assertFalse(cache_path.exists())
        adopted = self.host._adopt_mothers([self.topic], self.repo, dry_run=False)
        self.assertEqual(adopted[self.topic]["status"], "adopted")
        original = cache_path.read_bytes()
        repeated = self.host._adopt_mothers([self.topic], self.repo, dry_run=False)
        self.assertEqual(repeated[self.topic]["status"], "existing")
        self.assertEqual(cache_path.read_bytes(), original)

    def test_unsigned_first_plan_keeps_only_the_verified_mother_session(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model(missing_comparator=True)
        terminal = self.terminal()
        self.assertEqual(terminal["outcome"], "review")
        self.assertIn("missing the reviewed strong comparator", terminal["reason"])
        self.assertIsNone(terminal["batch"])
        self.assertEqual(len(self.spawned), 1)
        area = self.local.path(self.topic)
        self.assertEqual(self.host._inherit_mother_thread(self.topic, area), {})

        cache = self.queue / self.host.THREADS_FILE
        original = cache.read_bytes()
        topic_state = (area / "state.json").read_bytes()
        for field, invalid in (("thread_id", "fixture-other-thread"),
                               ("source_attempt", "a9_1234abcd"),
                               ("last_request_id", "NV99-01-general-plan-0001-0123456789")):
            with self.subTest(field=field):
                wrong = json.loads(original)
                wrong["mothers"][self.topic]["candidate"][field] = invalid
                self.save(cache, wrong)
                refused = self.host._adopt_mothers([self.topic], self.repo, dry_run=False)
                self.assertEqual(refused[self.topic]["status"], "unavailable")
        cache.write_bytes(original)
        job = self.host._state()["jobs"][self.spawned[0]]
        reply = Path(job["request"]).with_name("reply.json")
        published = reply.read_bytes()
        reply.write_bytes(published + b"\n")
        refused = self.host._adopt_mothers([self.topic], self.repo, dry_run=True)
        self.assertEqual(refused[self.topic]["status"], "unavailable")
        reply.write_bytes(published)
        verified = self.host._adopt_mothers([self.topic], self.repo, dry_run=True)
        self.assertEqual(verified[self.topic]["status"], "verified")
        self.assertEqual(verified[self.topic]["thread_id"], "local-fixture-mother")
        self.assertEqual(cache.read_bytes(), original)
        adopted = self.host._adopt_mothers([self.topic], self.repo, dry_run=False)
        self.assertEqual(adopted[self.topic]["status"], "adopted")
        self.assertEqual(self.host._read_threads()["mothers"][self.topic]["thread_id"], "local-fixture-mother")
        self.assertEqual((area / "state.json").read_bytes(), topic_state)
        self.assertEqual(len(self.spawned), 1)
        cache.write_bytes(original)
        tid, lease, _ = self.host._acquire_mother_thread(self.topic, area, "a1_1234abcd")
        self.assertEqual(tid, "local-fixture-mother")
        self.assertTrue(lease)

    def test_adopt_mother_verifies_folded_acceptance_packet_and_does_not_fall_back(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        for _ in range(2):
            self.assertEqual(self.model(), "plan")
            self.assertEqual(self.model(), "execution")
            self.assertEqual(self.model(), "accept")
        area = self.local.path(self.topic)
        result = self.host._inherit_mother_thread(self.topic, area)
        self.assertIn("-general-plan-0004-", result["last_request_id"])
        self.assertEqual(result["thread_id"], "local-fixture-mother")
        state = general_local.read_state(area)
        last = state["history"][-1]
        acceptance = self.repo / last["receipt"]["path"]
        packet = acceptance.with_name("input.json")
        packet.write_bytes(packet.read_bytes() + b"\n")
        self.assertEqual(self.host._inherit_mother_thread(self.topic, area), {})

    def test_dead_mother_lease_keeps_the_same_thread_and_generation(self):
        self.setup_local()
        threads = self.queue / self.host.THREADS_FILE
        self.save(threads, {"schema_version": 1, "scopes": {}, "mothers": {self.topic: {
            "thread_id": "local-fixture-mother", "generation": 2, "history": [{"generation": 1}],
            "reason": "context_capacity", "lease": "abandoned", "lease_pid": 987654,
        }}})
        with patch.object(self.host, "_pid_is_alive", return_value=False):
            tid, lease, _ = self.host._acquire_mother_thread(self.topic, self.local.path(self.topic), "a1_1234abcd")
        entry = self.host._read_threads()["mothers"][self.topic]
        self.assertEqual(tid, "local-fixture-mother")
        self.assertEqual(entry["lease"], lease)
        self.assertEqual(entry["generation"], 2)
        self.assertEqual(entry["history"], [{"generation": 1}])

    def test_local_cli_prelaunch_retry_stays_on_the_original_attempt(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        mid = self.spawned[-1]
        original_attempt = self.host._state()["jobs"][mid]["attempt_id"]
        self.assertEqual(self.model(transient_start=True), "plan")
        self.assertEqual(self.host._state()["jobs"][mid]["attempt_id"], original_attempt)
        self.assertEqual(self.host._state()["jobs"][mid]["attempts"], 1)
        trace = (self.queue / self.host.LOGS / f"{mid}.log").read_text(encoding="utf-8")
        self.assertEqual(trace.count(f" ({original_attempt}) profile="), 2)
        self.assertIn("thread_mode=fresh_prelaunch_retry", trace)

        mid = self.spawned[-1]
        job = self.host._state()["jobs"][mid]
        with patch.object(self.host, "_run_codex", return_value=self.host.CLI_START_TRANSIENT) as cli:
            self.host.cmd_run(SimpleNamespace(mail=mid))
        self.assertEqual(cli.call_count, 2)
        self.assertEqual(self.host._state()["jobs"][mid]["attempt_id"], job["attempt_id"])
        self.assertEqual(self.host._state()["jobs"][mid]["status"], "reconcile_needed")

    @unittest.skipUnless(os.name == "nt", "Windows write slot only")
    def test_one_extra_local_write_requires_a_live_original_gpu_wait(self):
        self.setup_local(windows_write_parallel=1, windows_write_stagger_s=0, max_parallel=3)
        rid = f"{self.topic}-general-execution-0002-0123456789"
        attempt = "a1_1234abcd"
        contract = dict(id=rid, topic=self.topic, allow_write=True, allow_gpu=True)
        active = {"contract": contract, "local_handoff": "fixture", "attempt_id": attempt}
        log = self.queue / self.host.LOGS / f"local-{rid}.log"
        log.parent.mkdir()
        store = self.queue / "gpu_tasks.json"
        row = dict(id="T0168", lane="gpt", topic=self.topic, argv_task=rid, status="running")
        self.save(store, {"tasks": [row]})
        command = f'& E:/miniconda3/python.exe -B -X utf8 "{self.queue.as_posix()}/gpu_queue.py" wait --id T0168'
        prefix = f"=== 2026-12-24 12:00:00 attempt 1 ({attempt}) profile=astra_high_coding\n"
        item = dict(id="item_70", type="command_execution", command=command)

        def trace(*events):
            log.write_text(prefix + "".join(json.dumps({"type": tag, "item": body}) + "\n"
                                              for tag, body in events), encoding="utf-8")

        with patch.object(self.host, "_runner_alive", return_value=True):
            trace(("item.started", item))
            self.assertTrue(self.host._can_dispatch(contract, [active], self.cfg, local=True))
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=False))
            self.assertFalse(self.host._can_dispatch(contract, [active, active], self.cfg, local=True))
            self.assertFalse(self.host._can_dispatch(contract, [active] * 3, self.cfg, local=True))
            trace(("item.started", item), ("item.completed", item))
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=True))
            trace(("item.started", {**item, "command": command + "; Get-ChildItem"}))
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=True))
            trace(("item.started", item))
            self.save(store, {"tasks": [{**row, "argv_task": "different-request"}]})
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=True))
            self.save(store, {"tasks": [row, {**row, "id": "T0169"}]})
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=True))

            self.save(store, {"tasks": [row]})
            event = json.dumps({"type": "item.started", "item": item}) + "\n"
            filler = "long invocation output\n" * 25000
            log.write_text("\n" + prefix + filler + event, encoding="utf-8")
            self.assertTrue(self.host._can_dispatch(contract, [active], self.cfg, local=True))
            other = {"id": "item_3", "type": "command_execution", "command": "other local work"}
            overlap = json.dumps({"type": "item.started", "item": other}) + "\n"
            log.write_text("\n" + prefix + overlap + filler + event, encoding="utf-8")
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=True))
            newer = prefix.replace(attempt, "a2_2234abcd")
            log.write_text("\n" + prefix + filler + "\n" + newer + event, encoding="utf-8")
            self.assertFalse(self.host._can_dispatch(contract, [active], self.cfg, local=True))

    def test_blocked_accept_cannot_arm_a_successor(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        self.model()
        reason = "留出实物存在多个版本，需核定实际分母。"
        self.model(blocked=reason)
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertEqual(self.terminal()["reason"], reason)
        self.assertEqual(len(self.spawned), 3)

    def test_started_stall_is_reconciled_without_retry(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        mid = self.spawned[-1]

        def timeout(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
            state = self.host._state()["jobs"][mid]
            self.ctrl.start(self.topic, state["contract"]["id"], state["attempt_id"])
            return -9

        with patch.object(self.host, "_run_codex", timeout):
            self.host.cmd_run(SimpleNamespace(mail=mid))
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertIn("rc=-9", self.terminal()["reason"])
        self.assertEqual(self.terminal()["batch"]["items"]["reconcile"]["status"], "started")
        self.assertEqual(self.host._state()["jobs"][mid]["status"], "reconcile_needed")
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), 2)

    def test_red_light_stops_a_continue_vote(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        self.model()
        self.model(red=True)
        self.assertEqual(len(self.spawned), 3)
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertIn("R1", self.terminal()["reason"])

    def test_verified_engineering_only_batch_gets_one_repair(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        # Up to MAX_CONSECUTIVE_ENG_RETRIES=4 consecutive 0-GPU engineering batches are allowed
        # before escalating to scientific review.
        for outcome in ("infrastructure", "not_run", "infrastructure", "not_run"):
            self.model()  # plan
            self.model(outcome=outcome)  # execution
            self.model()  # accept
        self.assertEqual(len(self.spawned), 12)
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertEqual(self.terminal()["review_kind"], "scientific")
        self.assertIn("Engineering repair", self.terminal()["reason"])
        self.assertFalse(self.ctrl.strategy(self.topic)["triggers"])

    def test_windows_single_write_slot_allows_readonly_progress(self):
        self.setup_local()
        cfg = dict(self.cfg, max_parallel=10, windows_write_parallel=2)
        with patch.object(self.host, "os", SimpleNamespace(name="nt")):
            active = [dict(contract=dict(allow_write=True))]
            self.assertFalse(self.host._can_dispatch(dict(allow_write=True), active, cfg))
            self.assertTrue(self.host._can_dispatch(dict(allow_write=False), active, cfg))
            self.assertTrue(self.host._can_dispatch(dict(allow_write=True), active, cfg, local=True))
            active[0]["started"] = self.host._now()
            self.assertFalse(self.host._can_dispatch(dict(allow_write=True), active, cfg, local=True))
            readonly = dict(allow_write=False)
            self.assertTrue(self.host._can_dispatch(readonly, [dict(contract=readonly)] * 9, cfg))
            self.assertFalse(self.host._can_dispatch(readonly, [dict(contract=readonly)] * 10, cfg))

    def test_legacy_original_logged_start_failure_prevents_redispatch(self):
        self.setup_local()
        rid = f"{self.topic}-general-execution-0002-1234567890"
        mid = "20261224T041200Z-00000001"
        attempt = "a1_12345678"
        req = self.local.path(self.topic) / "bridge" / rid / "request.md"
        req.parent.mkdir(parents=True)
        host_job = dict(status="retry", rc=1, attempt_id=attempt, request=str(req),
                        contract=dict(id=rid, allow_write=True))
        self.save(self.state_path, {"jobs": {mid: host_job}, "by_request_key": {rid: dict(primary_mail=mid)}})
        logs = self.queue / self.host.LOGS
        logs.mkdir()
        (logs / (mid + ".log")).write_text(
            f"=== 2026-12-24 04:12:01 attempt 1 ({attempt}) profile=sol_high_coding\n"
            '{"type":"item.completed","item":{"type":"command_execution",'
            '"command":"python general.py start NV77-03","aggregated_output":"PermissionError: lock"}}\n',
            encoding="utf-8")
        self.host.tick(spawn=self.spawn)
        state = self.host._state()
        self.assertEqual(self.spawned, [])
        self.assertEqual(state["jobs"][mid]["status"], "reconcile_needed")
        self.assertEqual(state["jobs"][mid]["attempt_id"], attempt)
        self.assertEqual(state["by_request_key"][rid]["status"], "reconcile_needed")

    def test_watchdog_bounds_stall_and_completed_process_exit(self):
        self.setup_local()
        attempt_dir = self.repo / "mock-attempt"
        attempt_dir.mkdir()
        req = attempt_dir / "request.md"
        req.write_bytes(request_bytes({"topic": self.topic, "id": "fixture-watch", "allow_gpu": False}, "Fixture."))
        log_path = attempt_dir / "fake.log"
        cfg = dict(self.cfg, stall_warn_s=0.05, stall_timeout_s=0.05, exit_grace_s=0.05, timeout_s=15)

        def launch(code):
            with log_path.open("wb") as log:
                return self.host._run_codex([sys.executable, "-B", "-c", code], b"", log, log_path, 0,
                                            os.environ, cfg, attempt_dir, req)

        self.assertEqual(launch("import time; time.sleep(30)"), -10)
        progress = read_object((attempt_dir / "progress.json").read_bytes())
        self.assertEqual(progress["phase"], "stall_timeout")
        cfg["stall_timeout_s"] = 10
        self.assertEqual(launch("import time; print('{\"type\":\"turn.completed\"}', flush=True); time.sleep(30)"), -11)
        progress = read_object((attempt_dir / "progress.json").read_bytes())
        self.assertEqual(progress["phase"], "completed_cli_exit_timeout")
        req.write_bytes(request_bytes({"topic": self.topic, "id": "fixture-watch", "allow_gpu": True}, "Fixture."))
        self.save(self.queue / "gpu_tasks.json", {"tasks": [dict(id="fixture", lane="gpt", status="running",
                                                                  topic=self.topic, note="fixture-watch")]})
        cfg["stall_timeout_s"] = 0.05
        self.assertEqual(launch("import time; time.sleep(3)"), 0)

    def legacy_mails(self, count):
        mails = []
        for index in range(count):
            rid = f"{self.topic}-slot-{index}"
            req = self.directory / "bridge-slots" / rid / "request.md"
            req.parent.mkdir(parents=True)
            meta = {"id": rid, "kind": "cross_check", "topic": self.topic, "from": "NV77", "due": self.due,
                    "budget_gpuh": 0, "allow_gpu": False, "allow_write": False}
            req.write_bytes(request_bytes(meta, "Independent analysis fixture."))
            mails.append(self.host.ar_mail.send("NV77", "gpt", f"[GPT委托][cross_check] {rid}", refs=[str(req)],
                                                push=False, qdir=self.queue)["id"])
        return mails

    def test_full_ten_slots_releases_before_delivery_and_refills(self):
        self.setup_local(max_parallel=10, windows_write_parallel=2)
        self.legacy_mails(11)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), 10)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), 10)
        mid = self.spawned[0]

        def reply(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
            rid = self.host.parse_request(req)["meta"]["id"]
            self.save(attempt_dir / "last_message.txt", dict(id=rid, verdict="DONE", summary="Fixture result."))
            return 0

        with patch.object(self.host, "_run_codex", reply), patch.object(self.host, "_deliver_reply_and_ack",
                                                                      side_effect=PermissionError("temporary")):
            job = self.host._state()["jobs"][mid]
            self.assertEqual(self.host.cmd_run(SimpleNamespace(mail=mid, attempt="wrong")), 2)
            self.host.cmd_run(SimpleNamespace(mail=mid, attempt=job["attempt_id"]))
            job = self.host._state()["jobs"][mid]
            self.assertEqual(job["status"], "done")
            self.assertFalse(job["mail_acked"])
            self.host.tick(spawn=self.spawn)
            self.assertEqual(len(self.spawned), 11)
        self.host.tick(spawn=self.spawn)
        job = self.host._state()["jobs"][mid]
        self.assertTrue(job["reply_sent"] and job["mail_acked"])
        self.assertEqual(len(self.host.ar_mail.inbox("NV77", qdir=self.queue)), 1)

    def test_spawn_and_worker_exceptions_release_without_waiting_for_gc(self):
        self.setup_local(max_parallel=1)
        self.legacy_mails(2)
        failed = []

        def first_fails(mid):
            if not failed:
                failed.append(mid)
                raise OSError("fixture launch denied")
            return self.spawn(mid)

        self.host.tick(spawn=first_fails)
        self.assertEqual(len(self.spawned), 1)
        state = self.host._state()
        self.assertEqual(state["jobs"][failed[0]]["status"], "retry")
        mid = self.spawned[0]
        with patch.object(self.host, "_execute_job", side_effect=PermissionError("preparation failed")):
            self.host.cmd_run(SimpleNamespace(mail=mid))
        job = self.host._state()["jobs"][mid]
        self.assertEqual(job["status"], "retry")
        self.assertIsNone(job["worker_pid"])

    def test_pid_reuse_releases_slot_but_leaves_original_gpu_job(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        mid = self.spawned[-1]
        state = self.host._state()
        job = state["jobs"][mid]
        self.ctrl.start(self.topic, job["contract"]["id"], job["attempt_id"])
        store = self.queue / "gpu_tasks.json"
        self.save(store, {"tasks": [dict(id="isolated-gpu", status="running", lane="gpt", topic=self.topic,
                                         note=job["contract"]["id"])]})
        original = store.read_bytes()
        job.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, state)
        with patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)
        self.assertEqual(self.host._state()["jobs"][mid]["status"], "reconcile_needed")
        self.assertEqual(store.read_bytes(), original)
        self.assertEqual(len(self.spawned), 2)
        self.assertIn("保留原键待对账", self.terminal()["reason"])

    def test_verified_reboot_resumes_same_pending_plan_and_leaves_live_worker_alone(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        mid = self.spawned[-1]
        job = self.host._state()["jobs"][mid]
        attempt = job["attempt_id"]
        trace = self.queue / self.host.LOGS / f"{mid}.log"
        trace.parent.mkdir(exist_ok=True)
        trace.write_text(
            f"=== 2026-12-24 12:00:00 attempt 1 ({attempt}) "
            "profile=astra_high_analysis model=gpt-6.3-astra effort=high sandbox=read-only "
            "thread_mode=fresh thread_id=new\n"
            '{"type":"thread.started","thread_id":"local-fixture-mother"}\n',
            encoding="utf-8",
        )
        self.host._mutate(lambda state: state["jobs"][mid].update(
            started=self.host._now() - 90, worker_pid=404, worker_boot={"id": "boot-previous"}))
        with patch.object(self.host, "_machine_boot", return_value={"id": "boot-now"}):
            with patch.object(self.host, "_runner_alive", return_value=True):
                self.host.tick(spawn=self.spawn)
                self.assertEqual(self.spawned, [mid])
            with patch.object(self.host, "_runner_alive", return_value=False):
                events = self.host.tick(spawn=self.spawn)
        self.assertTrue(any(event.startswith("LOCAL_RESUMED") for event in events))
        self.assertEqual(self.spawned, [mid, mid])
        recovered = self.host._state()["jobs"][mid]
        self.assertEqual((recovered["attempt_id"], recovered["attempts"], recovered["resume_mode"]),
                         (attempt, 1, "plan"))
        self.assertEqual(recovered["request"], job["request"])
        self.assertEqual(self.model(), "plan")
        self.assertIn("thread_mode=resume thread_id=local-fixture-mother reuse=original_interrupted_mother_turn",
                      trace.read_text(encoding="utf-8"))

    def test_same_boot_sleep_or_clock_change_is_never_a_reboot(self):
        current = {"id": "unchanged-boot", "filetime": 134425654565000000, "uptime_ms": 1000}
        original = {"worker_boot": {"id": "unchanged-boot", "filetime": 134425650565000000, "uptime_ms": 5000},
                    "worker_stamp": 134425652565000000, "started": 1798085656.5}
        self.assertFalse(self.host._interrupted_by_boot(original, current))
        self.assertTrue(self.host._interrupted_by_boot(original, dict(current, id="new-boot")))

    def test_reboot_promotes_original_durable_receipt_without_relaunch(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        mid = self.spawned[-1]
        attempt = self.host._state()["jobs"][mid]["attempt_id"]
        with patch.object(self.host, "_finish"):
            self.assertEqual(self.model(), "plan")
        self.host._mutate(lambda state: state["jobs"][mid].update(
            started=self.host._now() - 90, worker_pid=404, worker_boot={"id": "boot-previous"}))
        with (patch.object(self.host, "_machine_boot", return_value={"id": "boot-now"}),
              patch.object(self.host, "_runner_alive", return_value=False)):
            events = self.host.tick(spawn=self.spawn)
        self.assertTrue(any(event.startswith("LOCAL_RECEIPT_RECOVERED") for event in events))
        self.assertEqual(self.spawned.count(mid), 1)
        self.assertEqual(self.host._state()["jobs"][mid]["attempt_id"], attempt)
        self.assertEqual(self.host._state()["jobs"][mid]["status"], "done")

    def test_verified_reboot_reuses_original_started_token_for_local_preparation(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()
        mid = self.spawned[-1]
        job = self.host._state()["jobs"][mid]
        contract = job["contract"]
        start = self.ctrl.start(self.topic, contract["id"], job["attempt_id"])
        area = self.local.path(self.topic)
        state = general_local.read_state(area)
        request = state["requests"][contract["id"]]
        original = general_local.validate_recovery(self.local, area, state, request, job)
        self.assertEqual((original["mode"], original["token"]), ("local_prep", start["token"]))
        attempt_dir = Path(job["request"]).parent / "attempts" / job["attempt_id"]
        (attempt_dir / "start-token.json").unlink()
        trace = self.queue / self.host.LOGS / f"{mid}.log"
        trace.parent.mkdir(exist_ok=True)
        old_start = {
            "type": "item.completed",
            "item": {"type": "command_execution",
                     "command": "python -B -X utf8 controller_v14/general.py start NV77-03",
                     "aggregated_output": json.dumps({"ok": True, "result": start})},
        }
        trace.write_text(f"=== 2026-12-24 12:00:00 attempt 1 ({job['attempt_id']}) profile=astra_high_coding\n"
                         + json.dumps(old_start) + "\n", encoding="utf-8")
        legacy = general_local.validate_recovery(self.local, area, state, request, job)
        self.assertEqual((legacy["mode"], legacy["token"]), ("local_prep", start["token"]))
        self.host._mutate(lambda state: state["jobs"][mid].update(
            started=self.host._now() - 90, worker_pid=404, worker_boot={"id": "boot-previous"}))
        with (patch.object(self.host, "_machine_boot", return_value={"id": "boot-now"}),
              patch.object(self.host, "_runner_alive", return_value=False)):
            self.host.tick(spawn=self.spawn)
        recovered = self.host._state()["jobs"][mid]
        self.assertEqual((recovered["attempt_id"], recovered["resume_mode"]), (job["attempt_id"], "local_prep"))

    def test_boot_gpu_recovery_never_resubmits_and_waits_for_original_reservation(self):
        self.setup_local()
        self.handoff()
        store = self.queue / "gpu_tasks.json"
        self.save(store, {"tasks": [], "next": 1})
        self.host.tick(spawn=self.spawn)
        plan_answer = self.plan_answer
        with patch.object(self, "plan_answer", side_effect=lambda packet: plan_answer(packet, gpuh=.25)):
            self.model()
        mid = self.spawned[-1]
        job = self.host._state()["jobs"][mid]
        rid, attempt = job["contract"]["id"], job["attempt_id"]
        claimed = self.ctrl.start(self.topic, rid, attempt)
        work = self.repo / claimed["workdir"]
        work.mkdir(parents=True)
        output = work / "original.json"
        pending = output.with_name(output.name + ".pending")
        pending.write_text("fixture reservation", encoding="utf-8")
        gpu = dict(id="T0001", topic=self.topic, argv_task=rid, lane="gpt", status="running",
                   argv=[f"--local-json={output}"])
        self.save(store, {"tasks": [gpu], "next": 2})
        self.host._mutate(lambda state: state["jobs"][mid].update(
            started=self.host._now() - 90, worker_pid=404, worker_boot={"id": "boot-previous"}))
        with (patch.object(self.host, "_machine_boot", return_value={"id": "boot-now"}),
              patch.object(self.host, "_runner_alive", return_value=False),
              patch("general_bridge.load_queue", return_value=SimpleNamespace(_local_json=lambda _: output))):
            self.host.tick(spawn=self.spawn)
            self.assertEqual(self.host._state()["jobs"][mid]["status"], "recovery_pending")
            self.save(store, {"tasks": [{**gpu, "status": "done"}], "next": 2})
            self.host.tick(spawn=self.spawn)
            self.assertEqual(self.host._state()["jobs"][mid]["status"], "recovery_pending")
            self.assertEqual(self.spawned.count(mid), 1)
            pending.unlink()
            self.host.tick(spawn=self.spawn)
            self.assertEqual(self.spawned.count(mid), 2)
            recovered = self.host._state()["jobs"][mid]
            self.assertEqual((recovered["attempt_id"], recovered["attempts"], recovered["resume_mode"]),
                             (attempt, 1, "collect_gpu"))
            argv_received = []
            def mock_collect(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
                argv_received.extend(argv)
                self.assertNotIn("CODEX_GENERAL_GPU_REQUEST", env)
                self.assertNotIn(str(self.queue), argv)
                self.assertIn("sandbox_workspace_write.network_access=false", argv)
                self.assertIn("T0001", prompt.decode("utf-8"))
                self.assertIn(claimed["token"], prompt.decode("utf-8"))
                return 126
            with patch.object(self.host, "_run_codex", mock_collect):
                self.host.cmd_run(SimpleNamespace(mail=mid))
            self.assertTrue(argv_received)
        self.assertEqual(self.host._state()["jobs"][mid]["status"], "recovery_pending")

    @staticmethod
    def inherited_values(pack):
        return json.loads(pack.split("```json\n", 1)[1].split("\n```", 1)[0])

    def context_fixture(self, packet):
        rid = f"{self.topic}-general-plan-0010-1234567890"
        folder = self.m / "general" / self.topic / "bridge" / rid
        original = folder / "input.json"
        self.save(original, packet)
        supporting = self.directory / "related.txt"
        supporting.write_text("必要对照开始\n" + "长中文证据📌" * 1800, encoding="utf-8")
        meta = {"id": rid, "topic": self.topic, "kind": "analyze",
                "evidence": [self.ref(original), self.ref(supporting)]}
        body = f"role=plan、packet_sha256={plan_strategy.digest(original.read_bytes())}。"
        req = folder / "request.md"
        req.write_bytes(request_bytes(meta, body))
        parsed = self.host.parse_request(req)
        self.assertLessEqual(req.stat().st_size, 4096)
        return parsed, req, original

    def test_planning_context_preserves_long_utf8_and_older_packet_shapes(self):
        excerpt = "观察实际计算成本和同信息基线，保留整段文字📌" * 105
        packet = {"binding": {"plan_id": "fresh-id"}, "research": {"subject": self.subject,
                  "research": {"dimensions": {"cost": {"excerpt": excerpt}}}}, "prior_closeout": None,
                  "registration": {"initial_request": "保留必要登记摘要"}}
        parsed, req, _ = self.context_fixture(packet)
        pack = self.host._build_context_pack(parsed["meta"], req, self.repo, request_body=parsed["body"])
        exact = self.inherited_values(pack)
        self.assertEqual(exact, {key: packet[key] for key in ("binding", "research", "prior_closeout")})
        self.assertEqual(pack.count(excerpt), 1)
        self.assertIn("本包未给定 research.decision", pack)
        self.assertIn("保留必要登记摘要", pack)
        self.assertIn("必要对照开始", pack)

    def test_planning_context_tells_model_to_read_oversize_keys_without_slicing_values(self):
        excerpt = "超长必读原件📌" * 7000
        packet = {"binding": {"plan_id": "fresh-id"}, "research": {"subject": self.subject,
                  "decision": {"reason": "保持研究端点"},
                  "research": {"dimensions": {"cost": {"excerpt": excerpt}}}},
                  "prior_closeout": {"evidence": ["原版实际成本"]}}
        parsed, req, _ = self.context_fixture(packet)
        pack = self.host._build_context_pack(parsed["meta"], req, self.repo, max_bytes=1550,
                                              request_body=parsed["body"])
        exact = self.inherited_values(pack)
        self.assertEqual(exact["research"]["decision"], packet["research"]["decision"])
        self.assertNotIn("research", exact["research"])
        self.assertEqual(exact["prior_closeout"], packet["prior_closeout"])
        self.assertIn("按键完整补读后再填：research.research", pack)
        self.assertNotIn("超长必读原件", pack)
        heading = "\n==== 预提取证据包"
        self.assertLessEqual(len((heading + pack.split(heading)[1]).encode("utf-8")), 1550)

    def test_missing_or_changed_planning_input_leaves_other_evidence_usable(self):
        parsed, req, original = self.context_fixture({"binding": {"plan_id": "fixture-original"},
            "research": {"subject": self.subject, "research": {}}, "prior_closeout": None})
        self.save(original, {"binding": {"plan_id": "fixture-substitution"}})
        pack = self.host._build_context_pack(parsed["meta"], req, self.repo, request_body=parsed["body"])
        self.assertIn("规划包摘要与委托不一致", pack)
        self.assertNotIn("fixture-substitution", pack)
        self.assertIn("必要对照开始", pack)
        original.unlink()
        pack = self.host._build_context_pack(parsed["meta"], req, self.repo, request_body=parsed["body"])
        self.assertIn("宿主未能读取原规划包", pack)
        self.assertIn("按原件中的 JSON 键核对", pack)
        self.assertNotIn("```json", pack)
        self.assertIn("必要对照开始", pack)

    def test_plan_context_checks_the_original_controller_digests(self):
        parsed, req, original = self.context_fixture({"binding": {"plan_id": "fixture-original"},
            "research": {"subject": self.subject, "research": {}}, "prior_closeout": None})
        rid = parsed["meta"]["id"]
        self.save(req.parents[2] / "state.json", {"requests": {rid: {
            "request_sha256": plan_strategy.digest(req.read_bytes()), "packet": self.ptr(original)}}})
        self.save(original, {"binding": {"plan_id": "fixture-substitution"}})
        revised_body = f"role=plan、packet_sha256={plan_strategy.digest(original.read_bytes())}。"
        req.write_bytes(request_bytes(parsed["meta"], revised_body))
        pack = self.host._build_context_pack(parsed["meta"], req, self.repo, request_body=revised_body)
        self.assertIn("与 controller 原登记摘要不一致", pack)
        self.assertNotIn("fixture-substitution", pack)

    def _manager_recovery_record(self, name, payload):
        rel = f"general_recoveries/{self.topic}/{name}.json"
        fp = self.queue / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        fp.write_bytes(raw)
        return {"path": rel, "sha256": plan_strategy.digest(raw)}

    def test_reopen_handoff_after_plan_review_archives_and_mounts_amendment_and_extra_evidence(self):
        self.setup_local()
        first = self.handoff()
        prior_plan_id = first["request"]
        self.host.tick(spawn=self.spawn)
        mid = self.spawned[-1]

        def blocked_plan(argv, prompt, log, log_path, offset, env, cfg, attempt_dir, req):
            rid = self.host.parse_request(req)["meta"]["id"]
            self.save(attempt_dir / "last_message.txt", dict(
                id=rid, verdict="BLOCKED", summary="Need FP64 precision amendment and protocol spec."))
            return 0

        with patch.object(self.host, "_run_codex", blocked_plan):
            self.host.cmd_run(SimpleNamespace(mail=mid, attempt=self.host._state()["jobs"][mid]["attempt_id"]))
        self.host.tick(spawn=self.spawn)
        term = self.terminal()
        self.assertEqual(term["outcome"], "review")

        st = self.ctrl.status(self.topic)
        prior_req_sha = st["requests"][prior_plan_id]["request_sha256"]
        spec_file = self.directory / "stage0a_protocol_spec.md"
        spec_file.write_text("# FP64 protocol spec\n", encoding="utf-8")

        dir_sess = self.pack["direction_session"]
        # Self-signed by direction session must fail
        bad_rec = self._manager_recovery_record("self-signed", {
            "status": "APPROVED", "issued_by": dir_sess, "override_analyze_cap": True,
            "topic": self.topic, "request": prior_plan_id, "role": "plan",
            "generation": st["generation"], "request_sha256": prior_req_sha,
            "direction_session": dir_sess, "source": "s", "unavailable": "u",
        })
        good_rec = self._manager_recovery_record(prior_plan_id, {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": prior_plan_id, "role": "plan",
            "generation": st["generation"], "request_sha256": prior_req_sha,
            "direction_session": dir_sess,
            "source": "manager approved FP64 precision amendment",
            "unavailable": "first plan blocked pending FP64 spec",
            "protocol_amendment": {"precision": "FP64", "reason": "kappa>=1e7 ill-conditioned in FP32"},
        })
        env_ctx = patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": dir_sess,
        })
        with env_ctx:
            with self.assertRaisesRegex(ValueError, "does not authorize reopening"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, bad_rec)

            reopened = self.ctrl.reopen_handoff(
                self.topic, self.research, self.due, good_rec,
                extra_evidence=[spec_file.relative_to(self.repo).as_posix()],
            )
        self.assertEqual(reopened["reopen_index"], 1)
        self.assertNotEqual(reopened["request"], prior_plan_id)
        area = self.ctrl.path(self.topic)
        self.assertFalse((area / "codex_result.json").exists())
        self.assertTrue((self.repo / reopened["archived_to"] / "codex_result.json").is_file())
        self.assertTrue((self.repo / reopened["archived_to"] / "codex_handoff.json").is_file())

        new_st = self.ctrl.status(self.topic)
        new_rec = new_st["requests"][reopened["request"]]
        new_req_md = (self.repo / new_rec["request"]).read_text(encoding="utf-8")
        self.assertIn("override_analyze_cap: true", new_req_md)
        new_pkt = json.loads((self.repo / new_rec["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(new_pkt["protocol_amendment"]["precision"], "FP64")
        self.assertTrue(any("stage0a_protocol_spec.md" in e["path"] for e in new_pkt["extra_evidence"]))

        # Host tick should enqueue the reopened plan automatically
        before_spawn = len(self.spawned)
        self.host.tick(spawn=self.spawn)
        self.assertEqual(len(self.spawned), before_spawn + 1)

    def test_reopen_handoff_after_zero_gpu_execution_review_archives_batch(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()  # signs plan and enqueues execution
        exec_mid = self.spawned[-1]
        state = self.host._state()
        job = state["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        self.ctrl.start(self.topic, exec_id, job["attempt_id"])
        job.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, state)
        with patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)
        self.assertEqual(self.terminal()["outcome"], "review")

        st = self.ctrl.status(self.topic)
        exec_sha = st["requests"][exec_id]["request_sha256"]
        rec = self._manager_recovery_record(exec_id, {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id, "role": "execution",
            "generation": st["generation"], "request_sha256": exec_sha,
            "direction_session": self.pack["direction_session"], "zero_side_effect_verified": True,
            "source": "monitor verified 0 GPUh and safe cancel",
            "unavailable": "queue timeout before GPU start",
        })
        with patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }):
            reopened = self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        self.assertEqual(reopened["reopen_index"], 1)
        new_st = self.ctrl.status(self.topic)
        self.assertIsNone(new_st["batch"])
        self.assertEqual(len(new_st["reopened_batches"]), 1)
        # Verify archived zero-side-effect execution released phantom budget in Bridge state (actual_gpuh=0.0)
        b_row = self.host._state()["by_request_key"][exec_id]
        self.assertEqual(b_row["status"], "done")
        self.assertEqual(b_row["actual_gpuh"], 0.0)
        self.assertTrue(b_row["zero_side_effect_archived"])

    def test_reopen_protocol_amendment_propagates_across_exec_accept_and_next_batch(self):
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        prior_plan_id = self.ctrl.status(self.topic)["pending_plan"]
        mid = self.spawned[-1]
        job = self.host._state()["jobs"][mid]
        req = Path(job["request"])
        attempt_dir = req.parent / "attempts" / job["attempt_id"]
        attempt_dir.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "reply.json").write_text(json.dumps({
            "id": prior_plan_id, "verdict": "BLOCKED", "summary": "FP32 vs FP64 conflict",
            "findings": ["needs FP64"], "next": ["amend"], "artifacts": [], "gpuh": 0,
            "general": {"role": "plan", "packet_sha256": self.ctrl.status(self.topic)["requests"][prior_plan_id]["packet"]["sha256"]},
        }), encoding="utf-8")
        with patch.object(self.host, "_execute_job", return_value=0):
            self.host.cmd_run(SimpleNamespace(mail=mid, attempt=job["attempt_id"]))
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.terminal()["outcome"], "review")

        st = self.ctrl.status(self.topic)
        prior_req_sha = st["requests"][prior_plan_id]["request_sha256"]
        spec_file = self.directory / "fp64_spec.md"
        spec_file.write_text("# FP64\n", encoding="utf-8")
        rec = self._manager_recovery_record(prior_plan_id, {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": prior_plan_id, "role": "plan",
            "generation": st["generation"], "request_sha256": prior_req_sha,
            "direction_session": self.pack["direction_session"],
            "source": "FP64 approved", "unavailable": "blocked on FP32",
            "protocol_amendment": {"precision": "FP64"},
        })
        with patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }):
            self.ctrl.reopen_handoff(
                self.topic, self.research, self.due, rec,
                extra_evidence=[spec_file.relative_to(self.repo).as_posix()],
            )
        # Run full batch 1 (plan -> exec -> accept continue) into batch 2 plan
        self.host.tick(spawn=self.spawn)
        self.model()  # plan -> exec
        exec_id = self.host._state()["jobs"][self.spawned[-1]]["contract"]["id"]
        exec_pkt = json.loads((self.repo / self.ctrl.status(self.topic)["requests"][exec_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(exec_pkt["protocol_amendment"], {"precision": "FP64"})
        self.model()  # exec -> accept
        acc_id = self.host._state()["jobs"][self.spawned[-1]]["contract"]["id"]
        acc_pkt = json.loads((self.repo / self.ctrl.status(self.topic)["requests"][acc_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(acc_pkt["protocol_amendment"], {"precision": "FP64"})
        self.model(decision="continue")  # accept continue -> batch 2 plan
        plan2_id = self.host._state()["jobs"][self.spawned[-1]]["contract"]["id"]
        plan2_pkt = json.loads((self.repo / self.ctrl.status(self.topic)["requests"][plan2_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(plan2_pkt["protocol_amendment"], {"precision": "FP64"})
        self.assertTrue(any("fp64_spec.md" in e["path"] for e in plan2_pkt["extra_evidence"]))

    def test_reopen_result_sha_rejects_started_batch_without_zero_side_effect_and_lock_defers_advance(self):
        import general_local
        from general_store import lock
        self.setup_local()
        self.handoff()
        area = self.ctrl.path(self.topic)
        # While topic lock is held, advance must raise OriginUnavailable instead of concluding review
        local_c = type(self.ctrl)(self.ctrl.root, repository=self.ctrl.repository, bridge=self.ctrl.bridge,
                                  ledger=self.ctrl.ledger, local=True)
        with lock(area / ".lock"):
            with self.assertRaises(general_local.OriginUnavailable):
                general_local.advance(local_c, self.topic, lambda *a: None)
        self.assertFalse((area / "codex_result.json").exists())

        # Now start an execution, force reconcile_needed -> review, and verify result_sha256 branch enforces zero_side_effect_verified
        self.host.tick(spawn=self.spawn)
        self.model()
        exec_mid = self.spawned[-1]
        state = self.host._state()
        job = state["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        self.ctrl.start(self.topic, exec_id, job["attempt_id"])
        job.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, state)
        with patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)
        res_sha = general_local.digest((area / "codex_result.json").read_bytes())
        st = self.ctrl.status(self.topic)
        bad_res_rec = self._manager_recovery_record("res-no-zse", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "result_sha256": res_sha, "generation": st["generation"],
            "direction_session": self.pack["direction_session"],
            "source": "manager", "unavailable": "timeout",
        })
        with patch.dict(os.environ, {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }):
            with self.assertRaisesRegex(ValueError, "zero_side_effect_verified"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, bad_res_rec)

    def test_reopen_nv504_09_deadlock_fix_and_transactional_rollback(self):
        import general_local
        self.setup_local()
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()  # plan -> exec
        exec_mid = self.spawned[-1]
        exec_id = self.host._state()["jobs"][exec_mid]["contract"]["id"]
        # Execution finishes with outcome=infrastructure, 0 GPUh -> accept armed
        self.model(outcome="infrastructure")
        acc_mid = self.spawned[-1]
        acc_job = self.host._state()["jobs"][acc_mid]
        # Exhaust readonly transient retries then simulate WinError 87 (rc=127) -> review with reported infrastructure batch
        st_j = self.host._state()
        st_j["jobs"][acc_mid]["local_transient_retries"] = 2
        self.save(self.state_path, st_j)
        acc_job = self.host._state()["jobs"][acc_mid]
        with patch.object(self.host, "_run_codex", return_value=127):
            self.host.cmd_run(SimpleNamespace(mail=acc_mid, attempt=acc_job["attempt_id"]))
        self.host.tick(spawn=self.spawn)
        self.assertEqual(self.terminal()["outcome"], "review")
        self.assertEqual(self.terminal()["review_kind"], "engineering")

        st = self.ctrl.status(self.topic)
        area = self.ctrl.path(self.topic)
        res_sha = general_local.digest((area / "codex_result.json").read_bytes())
        old_handoff_bytes = (area / "codex_handoff.json").read_bytes()
        old_result_bytes = (area / "codex_result.json").read_bytes()

        # Put a cancelled 0-GPU l40s preflight row in gpu_tasks.json matching exec_id
        self.save(self.queue / "gpu_tasks.json", {"tasks": [{
            "id": "T9999", "status": "cancelled", "topic": self.topic,
            "est_gpuh": 0.0, "vram_mib": 0, "reconcile_needed": False,
            "argv_task": exec_id,
            "note": "cancelled l40s job=p1078_test_preflight: cancel it in the l40s queue by hand",
            "argv": ["--local-json", str(self.directory / "unproduced.json")],
            "actual_gpuh": 0.0, "attempts": 1, "history": [],
            "attempt_records": [{"attempt": 1, "node": "l40s-1", "remote_job_id": "p1078_test_preflight"}],
        }]})

        rec = self._manager_recovery_record("nv504-09-style", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id,
            "request_sha256": st["requests"][exec_id]["request_sha256"],
            "result_sha256": res_sha, "generation": st["generation"],
            "direction_session": self.pack["direction_session"],
            "zero_side_effect_verified": True,
            "source": "manager verified 0 GPUh infrastructure failure",
            "unavailable": "accept rc=127 WinError 87",
            "protocol_amendment": "switch to native Meta-World 3.1.2",
        })
        env_ctx = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }
        # 1) While remote l40s job is still active/unverified -> MUST block!
        with patch.dict(os.environ, env_ctx), patch.object(self.ctrl.bridge, "_l40s_jobs_are_terminal", return_value=False):
            with self.assertRaisesRegex(ValueError, "original GPU queue already records"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        # 2) If prepare_plan fails -> transactional rollback preserves prior handoff & result untouched!
        with patch.dict(os.environ, env_ctx), patch.object(self.ctrl.bridge, "_l40s_jobs_are_terminal", return_value=True):
            with patch.object(type(self.ctrl), "prepare_plan", side_effect=ValueError("simulated plan failure")):
                with self.assertRaisesRegex(ValueError, "simulated plan failure"):
                    self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        self.assertEqual((area / "codex_handoff.json").read_bytes(), old_handoff_bytes)
        self.assertEqual((area / "codex_result.json").read_bytes(), old_result_bytes)
        # 3) Once remote l40s job is confirmed terminal -> reopen succeeds & clears deadlock!
        with patch.dict(os.environ, env_ctx), patch.object(self.ctrl.bridge, "_l40s_jobs_are_terminal", return_value=True):
            reopened = self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        self.assertEqual(reopened["reopen_index"], 1)
        self.assertFalse((area / "codex_result.json").exists())
        self.assertEqual(self.ctrl.status(self.topic)["active_protocol_amendment"], "switch to native Meta-World 3.1.2")

    def test_amend_budget_chain_idempotency_cost_cap_and_continuation(self):
        import general
        import general_local
        self.setup_local()
        area = self.ctrl.path(self.topic)
        reg_before = (area / "registration.json").read_bytes()
        scope_path = self.repo / self.pack["scope"]["path"]
        scope_before = scope_path.read_bytes()
        reg_sha = general.digest(reg_before)

        def write_amend(name, body):
            p = self.queue / "general_budget_amendments" / self.topic / f"{name}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            raw = general.encoded(body)
            p.write_bytes(raw)
            return {"path": f"general_budget_amendments/{self.topic}/{name}.json", "sha256": general.digest(raw)}

        base = {
            "status": "APPROVED", "issued_by": "idea-manager",
            "topic": self.topic, "owner": self.pack["owner"],
            "direction_session": self.pack["direction_session"],
            "generation": self.ctrl.status(self.topic)["generation"],
            "registration_sha256": reg_sha,
            "scope_sha256": self.pack["scope"]["sha256"],
            "amendment_seq": 1, "previous_amendment_sha256": None,
            "previous_budget": dict(self.pack["budget"]),
            "new_budget": {"gpu_hours": 10.0, "cpu_seconds": 36000},
            "source": "im-jepawm ICML expansion", "evidence": ["stage0a_probe.json"],
        }
        # 1) Exceeds original scope.plan.cost_cap (2.0 in fixture) without scope_cost_cap_amendment -> rejected
        rec_no_cap = write_amend("b01_nocap", base)
        with self.assertRaisesRegex(ValueError, "scope_cost_cap_amendment"):
            self.ctrl.amend_budget(self.topic, rec_no_cap)

        # 2) With approved scope_cost_cap_amendment -> succeeds, idempotent on replay, rejects conflicting seq
        with_cap = dict(base, scope_cost_cap_amendment={
            "status": "APPROVED", "scope_sha256": self.pack["scope"]["sha256"],
            "new_cost_cap": 15.0, "reason": "Stage-0 showed strong phenomenon; expand for Tier-1",
        })
        rec1 = write_amend("b01", with_cap)
        r1 = self.ctrl.amend_budget(self.topic, rec1)
        self.assertFalse(r1["idempotent"])
        self.assertEqual(r1["effective_budget"]["gpu_hours"], 10.0)
        self.assertEqual(r1["effective_cost_cap"], 15.0)
        # Idempotent replay
        r1_dup = self.ctrl.amend_budget(self.topic, rec1)
        self.assertTrue(r1_dup["idempotent"])
        # Conflicting digest for seq=1 rejected
        bad_dup = write_amend("b01_conflict", dict(with_cap, new_budget={"gpu_hours": 12.0, "cpu_seconds": 36000}))
        with self.assertRaisesRegex(ValueError, "conflicting budget amendment"):
            self.ctrl.amend_budget(self.topic, bad_dup)
        # Immutable originals untouched
        self.assertEqual((area / "registration.json").read_bytes(), reg_before)
        self.assertEqual(scope_path.read_bytes(), scope_before)

        # 3) Plan packet & execution request honor amended effective_budget (10.0 GPUh)
        self.handoff()
        self.host.tick(spawn=self.spawn)
        plan_id = self.ctrl.status(self.topic)["pending_plan"]
        plan_pkt = json.loads((self.repo / self.ctrl.status(self.topic)["requests"][plan_id]["packet"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(plan_pkt["effective_budget"]["gpu_hours"], 10.0)
        self.assertEqual(plan_pkt["remaining"]["gpu_hours"], 10.0)
        self.assertEqual(plan_pkt["budget_amendment_sha256"], rec1["sha256"])

        # 4) Crash-replay test for amend-budget: pre-existing matching b02.json archive replays cleanly without deadlock
        amend2_body = dict(with_cap, amendment_seq=2, previous_amendment_sha256=rec1["sha256"],
                           previous_budget={"gpu_hours": 10.0, "cpu_seconds": 36000},
                           new_budget={"gpu_hours": 14.0, "cpu_seconds": 50000})
        rec2 = write_amend("b02", amend2_body)
        # Complete current plan first so bridge has no running request, then simulate crashed archive b02.json
        self.host._mutate(lambda st: st["by_request_key"][plan_id].update(status="done"))
        b2_arch = area / "budget_amendments" / "b02.json"
        b2_arch.write_bytes(general.encoded({
            "seq": 2, "at": "2026-12-24T00:00:00+00:00", "issued_by": "idea-manager",
            "previous_budget": {"gpu_hours": 10.0, "cpu_seconds": 36000},
            "new_budget": {"gpu_hours": 14.0, "cpu_seconds": 50000},
            "previous_amendment_sha256": rec1["sha256"], "record": rec2,
            "source": amend2_body["source"], "evidence": amend2_body["evidence"],
            "scope_cost_cap_amendment": amend2_body["scope_cost_cap_amendment"],
        }))
        r2 = self.ctrl.amend_budget(self.topic, rec2)
        self.assertEqual(r2["effective_budget"]["gpu_hours"], 14.0)

    def test_round3_unknown_cost_refused_reopen_tx_recovery_and_strict_cancel_guard(self):
        import general_local
        self.setup_local()
        # 1) Strict cancelled guard rejects missing telemetry, SSH ALIVE, and G1 cancel requested
        for bad_row in (
            {"status": "cancelled", "est_gpuh": None, "vram_mib": 0, "note": "STOPPED"},
            {"status": "cancelled", "est_gpuh": 0.0, "vram_mib": None, "note": "STOPPED"},
            {"status": "cancelled", "est_gpuh": 0.0, "vram_mib": 0, "node": "4090-A", "attempts": 1, "note": "ssh 4090-A kill 99: ALIVE"},
            {"status": "cancelled", "est_gpuh": 0.0, "vram_mib": 0, "node": "boden-4090d", "attempts": 1, "note": "g1 cancel requested job=x"},
        ):
            self.assertFalse(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(bad_row))
        self.assertTrue(self.ctrl.bridge._row_is_verified_zero_cost_cancelled(
            {"status": "cancelled", "est_gpuh": 0.0, "vram_mib": 0, "attempts": 0,
             "argv": ["--local-json", str(self.directory / "unproduced.json")], "attempt_records": [],
             "history": [{"ev": "cancel", "confirmed_stopped": True}]}
        ))

        # 2) Unknown gpuh=None in original reply MUST block zero-reconcile precheck in reopen_handoff
        self.handoff()
        self.host.tick(spawn=self.spawn)
        self.model()  # plan -> exec
        exec_mid = self.spawned[-1]
        bstate = self.host._state()
        job = bstate["jobs"][exec_mid]
        exec_id = job["contract"]["id"]
        self.ctrl.start(self.topic, exec_id, job["attempt_id"])
        req_path = Path(job["request"])
        (req_path.with_name("reply.json")).write_text(json.dumps({"id": exec_id, "gpuh": None}), encoding="utf-8")
        job.update(started=self.host._now() - 90, worker_pid=404, worker_stamp=123)
        self.save(self.state_path, bstate)
        with patch.object(self.host, "_process_stamp", return_value=124):
            self.host.tick(spawn=self.spawn)
        st = self.ctrl.status(self.topic)
        rec = self._manager_recovery_record("unknown-gpuh-block", {
            "status": "APPROVED", "issued_by": "idea-manager", "override_analyze_cap": True,
            "topic": self.topic, "request": exec_id, "role": "execution",
            "generation": st["generation"], "request_sha256": st["requests"][exec_id]["request_sha256"],
            "direction_session": self.pack["direction_session"], "zero_side_effect_verified": True,
            "source": "manager", "unavailable": "timeout",
        })
        env_ctx = {
            "AUTO_RESEARCH_MODE": "explore",
            "AUTO_RESEARCH_DIRECTION": self.pack["direction"],
            "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"],
        }
        with patch.dict(os.environ, env_ctx):
            with self.assertRaisesRegex(ValueError, "original reply has gpuh=None"):
                self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)

        # A normalized zero parent receipt cannot hide a conflicting raw attempt receipt.
        complete = {"id": exec_id, "kind": job["contract"]["kind"], "attempt_id": job["attempt_id"],
                    "evidence_digest": job["contract"]["evidence_digest"], "gpuh": 0,
                    "general": {"role": "execution", "outcome": "not_run"}}
        self.save(req_path.with_name("reply.json"), complete)
        raw_reply = req_path.parent / "attempts" / job["attempt_id"] / "reply.json"
        self.save(raw_reply, {**complete, "gpuh": None})
        with self.assertRaisesRegex(ValueError, "original reply has gpuh=None"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        self.save(raw_reply, {**complete, "general": {**complete["general"], "outcome": "infrastructure"}})
        with self.assertRaisesRegex(ValueError, "original receipts conflict"):
            self.host.precheck_zero_cost_archived_requests([exec_id], allow_unknown_without_reply=True)
        raw_reply.unlink()

        # Interrupt before state.json is replaced, and verify an unexpected state cannot clear costs.
        req_path.with_name("reply.json").unlink()
        uncertain = self.host._state()
        uncertain["jobs"][exec_mid]["contract"]["allow_gpu"] = True
        with self.assertRaisesRegex(ValueError, "unknown actual_gpuh"):
            self.host._verify_zero_cost_candidate(uncertain, exec_id, allow_unknown_without_reply=True)
        area = self.ctrl.path(self.topic)
        state_path = area / "state.json"
        original_state = state_path.read_bytes()
        real_atomic = general_local.atomic

        def crash_before_state(target, raw):
            if target == state_path and (area / "reopen_tx.json").is_file():
                raise OSError("fixture reboot before state commit")
            return real_atomic(target, raw)

        with (patch.dict(os.environ, env_ctx), patch.object(general_local, "atomic", crash_before_state),
              self.assertRaisesRegex(OSError, "fixture reboot before state commit")):
            self.ctrl.reopen_handoff(self.topic, self.research, self.due, rec)
        self.assertTrue((area / "reopen_tx.json").is_file())
        self.assertEqual(state_path.read_bytes(), original_state)
        self.assertTrue((area / "codex_result.json").is_file())
        enqueued = []
        local_c = type(self.ctrl)(self.ctrl.root, repository=self.ctrl.repository, bridge=self.ctrl.bridge,
                                  ledger=self.ctrl.ledger, local=True)
        state_path.write_bytes(original_state + b"\n")
        with self.assertRaisesRegex(ValueError, "journal conflicts"):
            general_local.advance(local_c, self.topic, lambda *a: enqueued.append(a[3]["id"]))
        self.assertIsNone(self.host._state()["by_request_key"][exec_id].get("actual_gpuh"))
        self.assertTrue((area / "codex_result.json").is_file())
        state_path.write_bytes(original_state)
        general_local.advance(local_c, self.topic, lambda *a: enqueued.append(a[3]["id"]))
        self.assertFalse((area / "reopen_tx.json").is_file())
        self.assertFalse((area / "codex_result.json").is_file())
        self.assertEqual(self.host._state()["by_request_key"][exec_id]["actual_gpuh"], 0.0)
        self.assertEqual(len(enqueued), 1)

    @unittest.skipUnless(os.name == "nt", "Windows write slot only")
    def test_gpu_wait_id_accepts_real_ps_preamble_and_rejects_injections(self):
        self.setup_local(windows_write_parallel=1, windows_write_stagger_s=0, max_parallel=4)
        q_posix = self.queue.as_posix()
        q_win = str(self.queue)
        # 1) Real Codex single-line PowerShell wrapper with shlex mixed quotes, $q expansion, and Select-Object pipe
        real_shlex = (
            '"C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '
            "'[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
            f"Set-Location C:'\"\\Users\\33539\\Desktop\\auto\\auto-research; \"'$q='\"'{q_posix}'; "
            "\"'$env:Path='\"'E:\\miniconda3;'+\"'$env:Path; "
            'python -B -X utf8 "$q/gpu_queue.py" wait --id T0213 | Select-Object -Last 60\''
        )
        self.assertEqual(self.host._gpu_wait_id(real_shlex), "T0213")
        # 2) Multi-line PowerShell preamble with Resolve-Path and .Replace (authentic shlex-quoted form)
        import shlex
        ps_multiline = (
            "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n"
            "Set-Location C:\\work\\repo\n"
            '$w="experiments/nv504/run-0026"\n'
            "$p=$w.Replace('0026','0024')\n"
            '$env:PYTHONPATH="$(Resolve-Path "$w/remote");$(Resolve-Path "$p/native")"\n'
            f'python -B -X utf8 "{q_posix}/gpu_queue.py" wait --id T0212'
        )
        real_multiline = (
            '"C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command '
            + shlex.quote(ps_multiline)
        )
        self.assertEqual(self.host._gpu_wait_id(real_multiline), "T0212")
        # 3) Backslash Windows path + single-line preamble + read-only Get-Content | ConvertFrom-Json
        real_win = (
            f'Set-Location C:\\work; [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); '
            f'$inp=Get-Content -Raw -Encoding UTF8 "$req/input.json"|ConvertFrom-Json; '
            f'$env:AUTO_RESEARCH_MODE=\'explore\'; python -B -X utf8 "{q_win}\\gpu_queue.py" wait --id T0211'
        )
        self.assertEqual(self.host._gpu_wait_id(real_win), "T0211")
        # 4) Negative security / injection cases must all return None
        negatives = [
            f'python -B "{q_posix}/gpu_queue.py" wait --id T0213; Get-ChildItem',
            f'python -B "{q_posix}/gpu_queue.py" wait --id T0213 | Out-File evil.txt',
            f'python -B "{q_posix}/gpu_queue.py" wait --id T0213 > evil.txt',
            f'Get-ChildItem; python -B "{q_posix}/gpu_queue.py" wait --id T0213',
            f'$x="$(Remove-Item foo)"; python -B "{q_posix}/gpu_queue.py" wait --id T0213',
            f'$x=Get-Content -Raw "$(Start-Process calc.exe)"|ConvertFrom-Json; python -B "{q_posix}/gpu_queue.py" wait --id T0213',
            f'$x=Get-Content -Raw "$(Invoke-Expression $cmd)"|ConvertFrom-Json; python -B "{q_posix}/gpu_queue.py" wait --id T0213',
            f'$q="{q_posix}"; python -B "$q/gpu_queue.py" wait --id T0213 && whoami',
            'python -B "relative/gpu_queue.py" wait --id T0213',
            f'python -B "{q_posix}/gpu_queue.py" wait --id T0213 | ForEach-Object {{ $_ }}',
        ]
        for bad in negatives:
            self.assertIsNone(self.host._gpu_wait_id(bad), f"Expected None for {bad!r}")

    @unittest.skipUnless(os.name == "nt", "Windows write slot only")
    def test_distinct_verified_gpu_waits_release_proportional_write_slots(self):
        self.setup_local(windows_write_parallel=1, windows_write_stagger_s=0, max_parallel=4)
        logs_dir = self.queue / self.host.LOGS
        logs_dir.mkdir(exist_ok=True)
        q_posix = self.queue.as_posix()

        def make_waiting_job(topic, seq, tid, attempt):
            rid = f"{topic}-general-execution-{seq:04d}-0123456789"
            contract = dict(id=rid, topic=topic, allow_write=True, allow_gpu=True)
            job = {"contract": contract, "local_handoff": "fixture", "attempt_id": attempt}
            cmd = (
                f'$q=\'{q_posix}\'; python -B -X utf8 "$q/gpu_queue.py" '
                f"wait --id {tid} | Select-Object -Last 60"
            )
            prefix = f"=== 2026-12-25 03:00:00 attempt 1 ({attempt}) profile=astra_high_coding\n"
            ev = json.dumps({"type": "item.started", "item": {"id": "item_1", "type": "command_execution", "command": cmd}})
            (logs_dir / f"local-{rid}.log").write_text(prefix + ev + "\n", encoding="utf-8")
            row = dict(id=tid, lane="gpt", topic=topic, argv_task=rid, status="running")
            return job, row

        job_a, row_a = make_waiting_job("NV77-01", 2, "T0301", "a1_1111aaaa")
        job_b, row_b = make_waiting_job("NV77-02", 3, "T0302", "a1_2222bbbb")
        self.save(self.queue / "gpu_tasks.json", {"tasks": [row_a, row_b]})
        new_contract = dict(id="NV77-03-general-execution-0001-abcdef1234", topic="NV77-03", allow_write=True, allow_gpu=True)
        with patch.object(self.host, "_runner_alive", return_value=True):
            # Two distinct GPU-waiting jobs release 2 slots -> active_writes = 2 - 2 = 0 < limit(1) -> allowed
            self.assertEqual(self.host._verified_gpu_wait_count([job_a, job_b]), 2)
            self.assertTrue(self.host._can_dispatch(new_contract, [job_a, job_b], self.cfg, local=True))
            # Duplicate same (topic, rid) only counts once -> active_writes = 2 - 1 = 1 >= limit(1) -> blocked
            self.assertEqual(self.host._verified_gpu_wait_count([job_a, job_a]), 1)
            self.assertFalse(self.host._can_dispatch(new_contract, [job_a, job_a], self.cfg, local=True))
            # Respect max_parallel=4 even when all running jobs are waiting
            self.assertFalse(self.host._can_dispatch(new_contract, [job_a, job_b, job_a, job_b], self.cfg, local=True))

    def test_advance_local_fifo_and_kick_local_prevent_alphabetical_starvation(self):
        self.setup_local(windows_write_parallel=1, windows_write_stagger_s=0, max_parallel=4)
        runtime_gen = self.repo / self.host.GENERAL_RUNTIME_DIR / "general"
        for name, rid, mtime in [
            ("NV10-01", "NV10-01-general-execution-0008-aaaaaaaaaa", 1798142000.0),
            ("NV99-09", "NV99-09-general-execution-0002-bbbbbbbbbb", 1798130000.0),
            ("NV55-05", "NV55-05-general-execution-0003-cccccccccc", 1798135000.0),
        ]:
            tdir = runtime_gen / name
            req_dir = tdir / "bridge" / rid
            req_dir.mkdir(parents=True, exist_ok=True)
            (tdir / "codex_handoff.json").write_text("{}", encoding="utf-8")
            (tdir / "state.json").write_text(
                json.dumps({"batch": {"items": {"main": {"status": "requested", "request": rid}}}}),
                encoding="utf-8",
            )
            req_file = req_dir / "request.md"
            req_file.write_text("fixture", encoding="utf-8")
            os.utime(req_file, (mtime, mtime))

        visited = []
        with patch.object(general_local, "advance", side_effect=lambda ctl, topic, enq: visited.append(topic)):
            self.host._advance_local(self.cfg, self.spawn, [])
        self.assertEqual(visited, ["NV99-09", "NV55-05", "NV10-01"])

        # _kick_local(finishing_topic) must advance globally in FIFO order instead of passing only=topic.
        kicked_only = []
        with (
            patch.object(self.host, "load_config_info", return_value={"ok": True, "status": "enabled", "config": self.cfg}),
            patch.object(self.host, "_advance_local", side_effect=lambda cfg, sp, ev, only=None: kicked_only.append(only)),
        ):
            self.host._kick_local("NV10-01")
        self.assertEqual(kicked_only, [None])


if __name__ == "__main__":
    unittest.main()
