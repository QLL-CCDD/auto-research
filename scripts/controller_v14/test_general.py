"""Temporary full Bridge-contract round trip. No model, mailbox, or GPU calls."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import general
from general_bridge import Bridge, load_host
from general_store import atomic, encoded, find_repo_root
from plan_gate import read_object
import plan_strategy


HERE = Path(__file__).resolve().parent
SOURCE = find_repo_root(HERE)


class GeneralFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = load_host(SOURCE, prefer_deployed=False)
        assert Path(cls.host.__file__).resolve().is_relative_to(SOURCE.resolve()), cls.host.__file__

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name).resolve()
        self.m = self.repo / self.host.GENERAL_RUNTIME_DIR
        self.topic = "NV77-03"
        self.directory = self.repo / "experiments" / "nv77_03_fixture"
        self.queue = self.repo / "queue"
        self.state_path = self.queue / self.host.STATE
        self.directory.mkdir(parents=True)
        self.queue.mkdir()
        queue_patch = patch.object(self.host, "QUEUE_DIR", self.queue)
        queue_patch.start()
        self.addCleanup(queue_patch.stop)
        self.bridge_state = {"jobs": {}, "by_request_key": {}}
        self.save(self.state_path, self.bridge_state)
        self.bridge = Bridge(self.repo, self.host, self.state_path,
                             dict(self.host.DEFAULTS, repo=str(self.repo), workdir=str(self.repo)))
        self.row = {"id": self.topic, "status": "L1_STAGED", "evidence_level": "L1_STAGED",
                    "artifacts": [self.ref(self.directory)]}
        self.ctrl = general.Controller(self.m, repository=self.repo, bridge=self.bridge, ledger=lambda *_: self.row)
        self.subject = dict(idea=self.topic, hypothesis_id="flow-original", original_endpoint="独立端点净收益",
                            target="处理独立对象上的端到端量", scope="固定数据与原预算",
                            mechanism="观察量中含有可外推信号", comparator="固定数值强基线")
        self.pack = dict(schema_version=1, topic=self.topic, direction="NV77", direction_session="agy-77-session",
                         owner="direction-owner-77", experiment_dir=self.ref(self.directory), subject=self.subject,
                         budget=dict(gpu_hours=1, cpu_seconds=90), independent_review=None,
                         initial_request="规划现有独立对象的强基线与首批机制检验")
        self.save(self.queue / "nv_lanes.json", {"lanes": [dict(name="NV77", cid=self.pack["direction_session"],
                                                                  owner="idea-manager", active=True)]})
        scope = self.directory / "scope.json"
        self.save(scope, dict(id=self.topic, lane="NV77",
                              brief=dict(science_question=self.subject["original_endpoint"],
                                         transfer_scope=self.subject["scope"], baseline=self.subject["comparator"],
                                         mechanism=self.subject["mechanism"]),
                              plan=dict(experiment=self.ref(self.directory), axis=self.subject["target"], cost_cap=1)))
        novelty = self.directory / "novelty_audit_log.json"
        self.save(novelty, {"entries": [dict(idea_id=self.topic, verdict="YELLOW", openreview_attribution_clean=True,
                                              searchers=[dict(name="one", queries=["closest baseline"]),
                                                         dict(name="two", queries=["direct competitor"])],
                                              hits=[{"title": "A fixture comparison"}])]})
        self.pack.update(scope=self.ptr(scope), novelty=self.ptr(novelty))
        authorization = self.queue / "general_authorizations" / f"{self.topic}.json"
        self.save(authorization, {"status": "APPROVED", "issued_by": "idea-manager", "source": "original fixture approval",
                                  **self.pack})
        source = self.directory / "original.txt"
        source.write_text("Three disjoint groups and frozen observations.", encoding="utf-8")
        self.pack.update(authorization=dict(path=authorization.relative_to(self.queue).as_posix(),
                                            sha256=plan_strategy.digest(authorization.read_bytes())),
                         evidence=[self.ptr(source)])
        now = datetime.now(timezone.utc).replace(microsecond=0)
        self.due = (now + timedelta(hours=2)).isoformat()
        cid = "12345678-1234-1234-1234-123456789abc"
        review = self.directory / "research"
        session, result = review / "session.json", review / "initial.response.json"
        self.save(session, dict(id=cid, codex="independent", at=(now - timedelta(days=1)).isoformat()))
        answer = [f"Subject-SHA256: {plan_strategy.fingerprint(self.subject)}", "Decision: continue"]
        dimensions = {}
        for name in sorted(plan_strategy.DIMENSIONS):
            finding = f"{name}: compare matched groups, holdout, and total measurement costs for this topic."
            cite = f"https://example.org/fixture/{name}"
            dimensions[name] = dict(excerpt=finding, sources=[cite])
            answer.extend((finding, cite))
        self.save(result, dict(conversation_id=cid, status="SUCCESS", response="\n".join(answer)))
        self.research = {"subject": self.subject,
                         "research": dict(response=self.ptr(result), session=self.ptr(session), case=None,
                                          conversation_id=cid, expires_at=self.due, dimensions=dimensions)}

    def ref(self, path):
        return path.relative_to(self.repo).as_posix()

    def ptr(self, path):
        return general.pointer(self.repo, path)

    @staticmethod
    def save(path, obj):
        atomic(path, encoded(obj))

    def packet(self, request):
        return read_object((self.repo / request["packet"]["path"]).read_bytes())

    def host_attempt(self, rec, reply=None, *, attempt="a1_1234abcd", gpuh=0, mail_id=None):
        path = self.repo / rec["request"]
        self.assertLessEqual(path.stat().st_size, 4096)
        parsed = self.host.parse_request(path)
        self.assertIn("/general_docs/contracts.md", parsed["body"])
        ok, errors, contract = self.host.validate_contract(path, parsed, {"from": "NV77"},
                                                          self.bridge.config(), self.bridge_state)
        self.assertTrue(ok, errors)
        self.assertEqual(contract, rec["contract"])
        rid, status = rec["id"], "running" if reply is None else "done"
        mail = mail_id or "mail-" + rid
        job = dict(request=str(path), sender="NV77", status=status, attempt_id=attempt, contract=contract)
        if reply is not None:
            result = dict(id=rid, verdict="OK", summary="One sentence for the mailbox.", findings=[],
                          next=[], artifacts=[], gpuh=gpuh,
                          general=dict(reply, role=rec["role"], packet_sha256=rec["packet"]["sha256"]))
            isolated = path.parent / "attempts" / attempt
            target = isolated / ("last_message.txt" if contract["sandbox_mode"] == "read-only" else "reply.json")
            self.save(target, result)
            host_promotion = self.host._valid_attempt_reply(isolated, contract, attempt)
            self.assertIsNotNone(host_promotion)
            self.save(path.parent / "reply.json", host_promotion)
            job.update(rc=0, reply_sent=True, mail_acked=True, verdict="OK")
        self.bridge_state["jobs"][mail] = job
        self.bridge_state["by_request_key"][rid] = dict(primary_mail=mail, topic=self.topic,
                                                        kind=contract["kind"], attempt_id=attempt, status=status,
                                                        evidence_digest=contract["evidence_digest"])
        self.save(self.state_path, self.bridge_state)
        return attempt

    def plan_answer(self, packet, *, mode="run_only", gpuh=0, stage="probe"):
        plan = read_object((HERE / "plans" / "example.json").read_bytes())
        plan.update(packet["binding"], hypothesis_id=self.subject["hypothesis_id"],
                    hypothesis=self.subject["mechanism"], original_endpoint=self.subject["original_endpoint"])
        task = plan["tasks"][0]
        task.update(status="ready", control=self.subject["comparator"])
        if stage == "confirm":
            plan["stage"] = "confirmation"
            task["purpose"] = "confirm"
        strategy = {"schema_version": 1, **{key: plan[key] for key in ("code", "plan_id", "generation", "hub")},
                    **packet["research"], "closeout": packet["prior_closeout"], "signals": [],
                    "decision": dict(state="continue", reason="原目标保留", gates=None, review=None, baseline=None),
                    "opportunities": {task["opportunity_id"]: dict(
                        oracle="合成数据上界", visible_information="观测输入", sensitivity="独立分组覆盖",
                        cost="同预算", alternative="固定数值强基线", basis="online_feasible",
                        evidence=["独立观测分组"])}}
        return dict(plan=plan, strategy=strategy, execution={task["id"]: dict(
            kind="branch_run" if stage == "probe" else "validate", stage=stage, task_mode=mode,
            budget={"gpu_hours": gpuh, "cpu_seconds": 10},
            independent_review=None if stage == "probe" else {"evidence_version": "frozen-v1"})})

    def initial_plan(self, *, mode="run_only", gpuh=0, stage="probe"):
        self.ctrl.register(self.pack)
        req = self.ctrl.plan_request(self.topic, self.research, self.due)
        self.host_attempt(req, self.plan_answer(self.packet(req), mode=mode, gpuh=gpuh, stage=stage))
        return req

    def recovery_approval(self, req, **changes):
        path = self.queue / "general_recoveries" / self.topic / (req["id"] + ".json")
        self.save(path, dict({"status": "APPROVED", "issued_by": "idea-manager", "topic": self.topic,
                              "request": req["id"], "role": req["role"], "generation": self.topic + "-1",
                              "request_sha256": req["request_sha256"], "direction_session": self.pack["direction_session"],
                              "source": "fixture authority", "unavailable": "expired with no valid receipt"}, **changes))
        return dict(path=path.relative_to(self.queue).as_posix(), sha256=plan_strategy.digest(path.read_bytes()))

    def expire_bridge_clock(self):
        clock = patch("general_bridge.datetime")
        mocked = clock.start()
        self.addCleanup(clock.stop)
        mocked.now.return_value = datetime.fromisoformat(self.due) + timedelta(minutes=1)

    def test_expired_planning_request_recovers_without_adopting_late_receipt(self):
        self.ctrl.register(self.pack)
        old = self.ctrl.plan_request(self.topic, self.research, self.due)
        approval = self.recovery_approval(old)
        with self.assertRaisesRegex(ValueError, "deadline has not expired"):
            self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.expire_bridge_clock()
        with self.assertRaisesRegex(ValueError, "does not authorize"):
            self.ctrl.recover_readonly(self.topic, old["id"],
                                       self.recovery_approval(old, issued_by=self.pack["owner"]), self.due)
        approval = self.recovery_approval(old)
        self.host_attempt(old)
        with self.assertRaisesRegex(ValueError, "may still be running"):
            self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.bridge_state["jobs"]["mail-" + old["id"]]["pid"] = 424242
        self.save(self.state_path, self.bridge_state)
        with patch.object(self.host, "_pid_alive", return_value=False):
            new = self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.assertNotEqual(new["id"], old["id"])
        self.assertEqual(new["supersedes"], old["id"])
        self.assertEqual(self.packet(new), dict(self.packet(old), request_id=new["id"]))
        with self.assertRaisesRegex(ValueError, "current pending request"):
            self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.host_attempt(old, self.plan_answer(self.packet(old)))
        self.assertEqual(self.ctrl.status(self.topic)["late_retired_replies"], [old["id"]])
        with self.assertRaises(ValueError):
            self.ctrl.sign(self.topic)
        self.host_attempt(new, self.plan_answer(self.packet(new)))
        self.assertEqual(self.ctrl.sign(self.topic)["planning_receipt"]["path"],
                         (self.repo / new["request"]).with_name("reply.json").relative_to(self.repo).as_posix())

    def test_recovery_keeps_valid_original_and_never_replaces_execution(self):
        old = self.initial_plan()
        self.expire_bridge_clock()
        with self.assertRaisesRegex(ValueError, "returned a bound receipt"):
            self.ctrl.recover_readonly(self.topic, old["id"], self.recovery_approval(old), self.due)
        job = self.bridge_state["jobs"]["mail-" + old["id"]]
        job["mail_acked"] = False
        self.save(self.state_path, self.bridge_state)
        with self.assertRaisesRegex(ValueError, "returned a bound receipt"):
            self.ctrl.recover_readonly(self.topic, old["id"], self.recovery_approval(old), self.due)
        with self.assertRaisesRegex(ValueError, "unacknowledged"):
            self.ctrl.sign(self.topic)
        job["mail_acked"] = True
        self.save(self.state_path, self.bridge_state)
        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        with self.assertRaisesRegex(ValueError, "cannot replace an execution"):
            self.ctrl.recover_readonly(self.topic, execution["id"], self.recovery_approval(execution), self.due)

    def test_acceptance_recovery_keeps_the_signed_batch_and_respects_stop(self):
        self.initial_plan()
        batch = self.ctrl.sign(self.topic)
        old = self.ctrl.acceptance_request(self.topic, self.due, close_unstarted=True)
        self.expire_bridge_clock()
        approval = self.recovery_approval(old)
        with patch.object(plan_strategy, "stopped", return_value=True):
            with self.assertRaisesRegex(ValueError, "unstopped topic"):
                self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        new = self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        state = self.ctrl.status(self.topic)
        self.assertEqual(state["pending_acceptance"], new["id"])
        self.assertEqual(state["batch"]["event"], batch["event"])
        self.assertEqual(state["batch"]["items"]["reconcile"]["status"], "not_run")
        self.assertIsNone(state["accepted"])
        self.assertEqual(self.packet(new), dict(self.packet(old), request_id=new["id"]))

    def test_recovery_requires_valid_original_host_state(self):
        self.ctrl.register(self.pack)
        old = self.ctrl.plan_request(self.topic, self.research, self.due)
        self.expire_bridge_clock()
        approval = self.recovery_approval(old)
        self.state_path.unlink()
        with self.assertRaisesRegex(ValueError, "host state is missing"):
            self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.save(self.state_path, {"jobs": []})
        with self.assertRaisesRegex(ValueError, "host state is invalid"):
            self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)

    def test_expired_stage0a_requires_scoped_manager_cap_exception(self):
        self.pack["initial_request"] = "Stage-0a investigate original held-out performance"
        self.ctrl.register(self.pack)
        old = self.ctrl.plan_request(self.topic, self.research, self.due)
        self.host_attempt(old)
        self.bridge_state["jobs"]["mail-" + old["id"]].update(status="done", rc=-9, verdict="BLOCKED")
        self.bridge_state["by_request_key"][old["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)
        self.expire_bridge_clock()
        with self.assertRaisesRegex(ValueError, "stage0a analyze cap reached"):
            self.ctrl.recover_readonly(self.topic, old["id"], self.recovery_approval(old), self.due)
        approval = self.recovery_approval(old, override_analyze_cap=True)
        new = self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.assertTrue(new["analyze_cap_override"])
        parsed = self.host.parse_request(self.repo / new["request"])
        self.assertIs(parsed["meta"]["override_analyze_cap"], True)
        self.assertEqual(self.packet(new), dict(self.packet(old), request_id=new["id"]))
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"]}
        self.bridge_state["by_request_key"]["unrelated"] = dict(topic=self.topic, kind="analyze", status="done")
        self.save(self.state_path, self.bridge_state)
        with patch.dict("os.environ", env), patch.object(self.host.ar_mail, "send") as send:
            with self.assertRaisesRegex(ValueError, "quota exception no longer applies"):
                self.ctrl.dispatch(self.topic, new["id"])
            send.assert_not_called()

    def test_end_to_end(self):
        req = self.initial_plan(mode="code_edit")
        self.assertEqual(req["contract"]["route"]["model"], "gpt-6.3-astra")
        batch = self.ctrl.sign(self.topic)
        self.assertEqual(batch["prepare"]["science"]["authorized_items"], ["reconcile"])
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        self.assertEqual(execution["contract"]["route"]["model"], "gpt-6.3-astra")
        self.assertEqual(execution["contract"]["route"]["profile"], "astra_high_coding")
        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)
        output = self.repo / claimed["workdir"] / "observations.json"
        self.save(output, {"independent_groups": 3, "same_card": "fixture"})
        self.host_attempt(execution, dict(token=claimed["token"], cpu_seconds=3.0, outcome="completed",
                                         artifacts=[self.ptr(output)], findings=["three independent groups"]))
        reported = self.ctrl.collect(self.topic)
        self.assertEqual(reported["spent"], {"gpu_hours": 0, "cpu_seconds": 3.0})
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        evidence = [self.ref(output)]
        route = batch["prepare"]["science"]["batch_paths"][0]
        self.host_attempt(acceptance, dict(
            acceptance=dict(evidence=evidence, opportunities=[], paths={route: dict(
                impact="changed", failure_scope="none", judgment="支持原机制的限定范围", evidence=evidence)}),
            closeout=dict(dimensions={key: dict(judgment="独立原件", evidence=evidence)
                                      for key in plan_strategy.RESULTS},
                          versions=[dict(version="v1", kind="research", stage="probe", stage_complete=True,
                                         endpoint=dict(net=0.2, interval=[0.1, 0.3], win_rate=0.4,
                                                       guardrails=True, evidence=evidence),
                                         proxy_improved=False, oracle_gain_pct=None, online_delta=None,
                                         evidence=evidence)],
                          reviews=[], resources=dict(used="3 CPU seconds", excluded="no GPU"),
                          goal_shift=None, evidence=evidence)))
        raw = output.read_bytes()
        output.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "evidence.*changed"):
            self.ctrl.accept(self.topic)
        output.write_bytes(raw)
        closed = self.ctrl.accept(self.topic)
        self.assertEqual(closed["event"], batch["event"])
        handoff = self.queue / "general_handoffs" / f"{self.topic}.json"
        self.save(handoff, {"status": "APPROVED", "topic": self.topic, "owner": self.pack["owner"],
                            "from": self.pack["direction_session"], "to": "next-agy-session",
                            "issued_by": "idea-manager", "source": "official fixture session switch"})
        self.save(self.queue / "nv_lanes.json", {"lanes": [dict(name="NV77", cid="next-agy-session",
                                                                  owner="idea-manager", active=True)]})
        swapped = self.ctrl.rebind(self.topic, dict(path=handoff.relative_to(self.queue).as_posix(),
                                                   sha256=plan_strategy.digest(handoff.read_bytes())))
        self.assertEqual(swapped["generation"], self.topic + "-2")
        successor = self.ctrl.plan_request(self.topic, self.research, self.due)
        packet = self.packet(successor)
        self.assertEqual(packet["binding"]["previous_acceptance"], closed["acceptance"])
        self.assertEqual(packet["remaining"]["cpu_seconds"], 87)
        self.host_attempt(successor, self.plan_answer(packet))
        self.assertEqual(self.ctrl.sign(self.topic)["prepare"]["strategy"]["history"]["versions"],
                         {"v1": batch["event"]})

    def test_general_execution_routes_and_model_gate(self):
        self.initial_plan(mode="code_edit")
        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        path = self.repo / execution["request"]
        parsed = self.host.parse_request(path)
        self.assertEqual(parsed["meta"]["execution_route"], "astra_high_v1")
        cfg = dict(self.bridge.config(), codex="fixture-no-codex")

        def validate(request, *, request_path=path, config=cfg, state=None):
            return self.host.validate_contract(request_path, request, {"from": "NV77"}, config, state or {})

        for mode in ("code_edit", "debug", "script_repro", "run_only"):
            with self.subTest(mode=mode):
                request = {**parsed, "meta": {**parsed["meta"], "task_mode": mode}}
                ok, errors, contract = validate(request)
                self.assertTrue(ok, errors)
                route = contract["route"]
                expected = "astra_high_run_only" if mode == "run_only" else "astra_high_coding"
                self.assertEqual(route["profile"], expected)
                argv = self.host.build_codex_argv(cfg, contract, route, path.parent / "last.txt", path, path.parent)
                self.assertEqual(argv[argv.index("-m") + 1], "gpt-6.3-astra")
                self.assertIn('model_reasoning_effort="high"', argv)
                mixed = {**request, "body": "Implement the probe and provide an independent scientific judgment."}
                ok, errors, _ = validate(mixed)
                self.assertFalse(ok)
                self.assertTrue(any("HYBRID_SPLIT_REQUIRED" in err for err in errors))

        for field, incorrect in (("model_by_profile", "gpt-6.2-sol"), ("effort_by_profile", "medium")):
            with self.subTest(field=field):
                drifted = {**cfg, field: {"astra_high_coding": incorrect}}
                ok, errors, _ = validate(parsed, config=drifted)
                self.assertFalse(ok)
                self.assertIn("general execution request resolved to the wrong model profile", errors)

        ordinary_path = self.directory / "ordinary" / "request.md"
        self.assertFalse(validate(parsed, request_path=ordinary_path)[0])
        for route_version in ("astra_high_v2", ""):
            invalid = {**parsed, "meta": {**parsed["meta"], "execution_route": route_version}}
            self.assertFalse(validate(invalid)[0])
        legacy = deepcopy(parsed)
        del legacy["meta"]["execution_route"]
        ok, errors, ordinary = validate(legacy, request_path=ordinary_path)
        self.assertTrue(ok, errors)
        self.assertEqual(ordinary["route"]["model"], "gpt-6.2-sol")
        old_state = {"by_request_key": {execution["id"]: {"evidence_digest": ordinary["evidence_digest"]}}}
        ok, errors, _ = validate(parsed, state=old_state)
        self.assertFalse(ok)
        self.assertTrue(any("DUPLICATE_KEY_CONTENT_MISMATCH" in err for err in errors))

        self.host_attempt(execution)
        job = next(job for job in self.bridge_state["jobs"].values() if job["request"] == str(path))
        job["contract"]["route"]["model"] = "gpt-6.2-sol"
        self.save(self.state_path, self.bridge_state)
        with patch.object(self.host, "_run_codex") as run:
            with self.assertRaisesRegex(ValueError, "wrong frozen general execution model profile"):
                self.host._execute_job("isolated-worker", job, cfg)
            run.assert_not_called()
        with self.assertRaisesRegex(ValueError, "exact request/attempt"):
            self.bridge.receipt(execution, "running")

    def test_existing_general_execution_keeps_original_contract_and_key(self):
        self.initial_plan(mode="run_only")
        self.ctrl.sign(self.topic)
        original_arm = self.ctrl.arm

        def legacy_arm(area, state, role, packet, due, contract):
            legacy_contract = {key: value for key, value in contract.items() if key != "execution_route"}
            return original_arm(area, state, role, packet, due, legacy_contract)

        with patch.object(self.ctrl, "arm", legacy_arm):
            legacy = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        path = self.repo / legacy["request"]
        self.assertNotIn("execution_route", self.host.parse_request(path)["meta"])
        self.assertEqual(legacy["contract"]["route"]["model"], "gpt-6.2-sol")
        self.assertEqual(legacy["contract"]["route"]["profile"], "sol_high_run_only")
        self.assertEqual(self.ctrl.execution_request(self.topic, "reconcile", self.due), legacy)
        attempt = self.host_attempt(legacy)
        self.assertEqual(self.ctrl.start(self.topic, legacy["id"], attempt)["attempt"], attempt)

    def test_requires_real_host_receipt_and_no_parallel_start(self):
        self.ctrl.register(self.pack)
        req = self.ctrl.plan_request(self.topic, self.research, self.due)
        with self.assertRaisesRegex(ValueError, "Bridge does not record"):
            self.ctrl.sign(self.topic)
        self.host_attempt(req, self.plan_answer(self.packet(req)), attempt="a2_1234abcd")
        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)

        def claim(_):
            try:
                return self.ctrl.start(self.topic, execution["id"], attempt)
            except (OSError, ValueError):
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            starts = list(executor.map(claim, range(2)))
        self.assertEqual(sum(value is not None for value in starts), 1)
        with self.assertRaisesRegex(ValueError, "already claimed"):
            self.ctrl.start(self.topic, execution["id"], attempt)

    def test_rejects_legacy_registration_cross_topic_and_pass_fabrication(self):
        with self.assertRaisesRegex(ValueError, "existing A2R"):
            self.ctrl.register(dict(self.pack, topic="NV10-01"))
        with self.assertRaisesRegex(ValueError, "contained"):
            self.ctrl.register(dict(self.pack, experiment_dir="../outside"))
        self.initial_plan(stage="confirm")
        auditor = self.queue / "review_queue.json"
        row = dict(topic=self.topic, evidence_version="frozen-v1", role="auditor", status="RESOLVED",
                   verdict="PASS", reviewer=self.pack["owner"], resolver_verified=True)
        self.save(auditor, {"items": [row]})
        with self.assertRaisesRegex(ValueError, "lock-verified auditor PASS"):
            self.ctrl.sign(self.topic)
        row["reviewer"] = "independent-auditor"
        self.save(auditor, {"items": [row]})
        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        metadata = self.host.parse_request(self.repo / execution["request"])["meta"]
        self.assertEqual((metadata["kind"], metadata["stage"], metadata["evidence_version"]),
                         ("validate", "confirm", "frozen-v1"))

    def test_live_hold_and_existing_gpu_work_block_prepared_execution(self):
        self.initial_plan(gpuh=0.1)
        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)
        queue = self.queue / "gpu_tasks.json"
        with self.assertRaisesRegex(ValueError, "queue state is missing"):
            self.ctrl.start(self.topic, execution["id"], attempt)
        self.save(queue, {"tasks": [{"topic": self.topic, "status": "running", "note": "other existing task"}]})
        with self.assertRaisesRegex(ValueError, "already records"):
            self.ctrl.start(self.topic, execution["id"], attempt)
        self.save(queue, {"tasks": []})
        signal = dict(signals=[dict(rule="R4", finding="实时退化", evidence=["复核原件"])], stop_reason=None)
        self.ctrl.hold(self.topic, signal)
        with self.assertRaisesRegex(ValueError, "new strategic red light"):
            self.ctrl.start(self.topic, execution["id"], attempt)
        self.assertTrue(self.ctrl.strategy(self.topic)["triggers"])

    def test_once_dispatch_refuses_wrong_session_and_unknown_mail_replay(self):
        self.ctrl.register(self.pack)
        req = self.ctrl.plan_request(self.topic, self.research, self.due)
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"]}
        with self.assertRaisesRegex(ValueError, "bound Antigravity"):
            self.ctrl.dispatch(self.topic, req["id"])
        with patch.dict("os.environ", env), patch.object(self.host.ar_mail, "inbox", return_value=[]):
            with patch.object(self.host.ar_mail, "send", side_effect=OSError("fixture uncertain receipt")) as send:
                with self.assertRaisesRegex(ValueError, "result unknown"):
                    self.ctrl.dispatch(self.topic, req["id"])
                with self.assertRaisesRegex(ValueError, "already attempted"):
                    self.ctrl.dispatch(self.topic, req["id"])
                send.assert_called_once()

    def test_dispatch_uses_original_mailbox_and_acknowledgment(self):
        self.ctrl.register(self.pack)
        req = self.ctrl.plan_request(self.topic, self.research, self.due)
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"]}
        with patch.dict("os.environ", env), patch.object(self.host.ar_mail, "inbox", return_value=[]):
            with patch.object(self.host.ar_mail, "send", return_value=dict(id="fixture-real-id", to="gpt")) as send:
                receipt = self.ctrl.dispatch(self.topic, req["id"])
                self.assertEqual(receipt["id"], "fixture-real-id")
                self.assertEqual(send.call_args.args[:2], ("NV77", "gpt"))
                self.assertEqual(send.call_args.kwargs["qdir"], self.queue)

    def test_red_novelty_untrusted_approval_and_self_review_are_refused(self):
        novelty = self.repo / self.pack["novelty"]["path"]
        original = read_object(novelty.read_bytes())
        red = deepcopy(original)
        red["entries"][0]["verdict"] = "RED"
        self.save(novelty, red)
        with self.assertRaisesRegex(ValueError, "non-RED"):
            self.ctrl.register(dict(self.pack, novelty=self.ptr(novelty)))
        self.save(novelty, original)
        forged = self.directory / "authorization.json"
        self.save(forged, dict(self.pack, status="APPROVED"))
        with self.assertRaisesRegex(ValueError, "deployed manager"):
            self.ctrl.register(dict(self.pack, authorization=self.ptr(forged)))
        self.ctrl.register(self.pack)
        sess = self.repo / self.research["research"]["session"]["path"]
        session = read_object(sess.read_bytes())
        self.save(sess, dict(session, codex=self.pack["owner"]))
        self.research["research"]["session"] = self.ptr(sess)
        with self.assertRaisesRegex(ValueError, "not independent"):
            self.ctrl.plan_request(self.topic, self.research, self.due)

    def test_zero_budget_plans_read_only_and_rejects_execution_signing(self):
        initial = dict(self.pack, authorization=None, budget=dict(gpu_hours=0, cpu_seconds=0))
        self.ctrl.register(initial)
        request = self.ctrl.plan_request(self.topic, self.research, self.due)
        self.assertEqual(request["contract"]["sandbox_mode"], "read-only")
        self.host_attempt(request, self.plan_answer(self.packet(request)))
        with self.assertRaisesRegex(ValueError, "cumulative topic resource budget"):
            self.ctrl.sign(self.topic)

    def test_zero_dispatch_rejection_can_close_without_minting_another_start(self):
        self.initial_plan()
        self.ctrl.sign(self.topic)
        rec = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        req = self.repo / rec["request"]
        self.save(req.parent / "reply.json", dict(id=rec["id"], kind=rec["kind"], verdict="BLOCKED",
                                                  gpuh=0, gpuh_status="zero_not_dispatched"))
        self.bridge_state["jobs"]["zero-dispatch"] = dict(request=str(req), sender="NV77", status="done",
                                                           verdict="BLOCKED", attempts=0, reply_sent=True,
                                                           mail_acked=True)
        self.save(self.state_path, self.bridge_state)
        self.ctrl.reconcile(self.topic, rec["id"])
        with self.assertRaisesRegex(ValueError, "one execution request"):
            self.ctrl.execution_request(self.topic, "reconcile", self.due)
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        self.assertEqual(self.packet(acceptance)["items"]["reconcile"]["status"], "not_run")

    def test_real_stage0a_cap_keeps_one_plan_but_allows_independent_cross_check(self):
        self.assertEqual(self.bridge.config()["stage0a_analyze_cap_per_topic"], 1)
        self.pack["initial_request"] = "Stage-0a investigate original held-out performance"
        planning = self.initial_plan()
        self.assertIn("Stage-0a", self.host.parse_request(self.repo / planning["request"])["body"])
        batch = self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)
        output = self.repo / claimed["workdir"] / "observations.json"
        self.save(output, {"independent": 3, "stage": "Stage-0a"})
        self.host_attempt(execution, dict(token=claimed["token"], outcome="completed", cpu_seconds=1,
                                         artifacts=[self.ptr(output)], findings=["same groups"]))
        self.ctrl.collect(self.topic)
        request = self.ctrl.acceptance_request(self.topic, self.due)
        meta = self.host.parse_request(self.repo / request["request"])
        self.assertIn("Stage-0a", meta["body"])
        self.assertEqual(meta["meta"]["kind"], "cross_check")
        self.assertEqual(meta["meta"]["executor"], batch["prepare"]["owner"])
        self.assertEqual(request["contract"]["sandbox_mode"], "read-only")
        refs = [self.ref(output)]
        self.host_attempt(request, dict(
            acceptance=dict(evidence=refs, opportunities=[], paths={batch["prepare"]["science"]["batch_paths"][0]:
                dict(impact="unchanged", failure_scope="evidence", judgment="stay undecided", evidence=refs)}),
            closeout=dict(dimensions={name: dict(judgment="undecided", evidence=refs)
                                      for name in plan_strategy.RESULTS},
                          versions=[dict(version="v1", kind="research", stage="Stage-0a", stage_complete=False,
                                         endpoint=None, proxy_improved=False, oracle_gain_pct=None,
                                         online_delta=None, evidence=refs)],
                          reviews=[], resources=dict(used="1 CPU second", excluded="none"),
                          goal_shift=None, evidence=refs)))
        self.ctrl.accept(self.topic)
        with self.assertRaisesRegex(ValueError, "stage0a analyze cap reached"):
            self.ctrl.plan_request(self.topic, self.research, self.due)
        with self.assertRaisesRegex(ValueError, "until an accepted Stage-0a closure"):
            self.ctrl.plan_request(self.topic, dict(self.research, stage="Stage-0b"), self.due)

    def test_temporary_real_mailbox_path_and_early_ack_does_not_authorize(self):
        self.ctrl.register(self.pack)
        req = self.ctrl.plan_request(self.topic, self.research, self.due)
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "ANTIGRAVITY_CONVERSATION_ID": self.pack["direction_session"]}
        with patch.dict("os.environ", env):
            receipt = self.ctrl.dispatch(self.topic, req["id"])
        mailbox = self.host.ar_mail.inbox("gpt", qdir=self.queue)
        self.assertEqual([row["id"] for row in mailbox], [receipt["id"]])
        self.assertEqual(self.host._request_path(mailbox[0]), (self.repo / req["request"]).resolve())
        self.host.ar_mail.ack("gpt", [receipt["id"]], "fixture early ack", qdir=self.queue)
        with self.assertRaisesRegex(ValueError, "Bridge does not record"):
            self.ctrl.sign(self.topic)
        self.host_attempt(req, self.plan_answer(self.packet(req)), mail_id=receipt["id"])
        self.bridge_state["jobs"][receipt["id"]]["mail_acked"] = False
        self.save(self.state_path, self.bridge_state)
        with self.assertRaisesRegex(ValueError, "unacknowledged"):
            self.ctrl.sign(self.topic)
        self.bridge_state["jobs"][receipt["id"]]["mail_acked"] = True
        self.save(self.state_path, self.bridge_state)
        self.ctrl.sign(self.topic)
        with self.assertRaisesRegex(ValueError, "no unconsumed formal"):
            self.ctrl.sign(self.topic)

    def test_acceptance_thesis_propagates_to_plan_execution_and_acceptance(self):
        # Include long CJK, emoji, and scientific-judgment keywords to test 4KB UTF-8 budget & routing isolation
        thesis = {
            "hero_concept": "Coupling Ceiling 🧪",
            "claim": "证明科学判断与最强反例如何界定可用区间：" + ("高刚度耦合机制验证与边界刻画🔥" * 60),
            "key_evidence": "Diagnostic counterfactual + iso-budget table + failure boundary.",
            "stop_for_paper": "Once the counterfactual and iso-budget claim hold on held-out cases, freeze and write.",
        }
        bad = deepcopy(self.pack)
        bad["acceptance_thesis"] = {"hero_concept": "Missing claim"}
        with self.assertRaisesRegex(ValueError, "acceptance_thesis"):
            self.ctrl.check_pack(bad, self.topic)

        self.pack["acceptance_thesis"] = thesis
        planning = self.initial_plan()
        self.assertEqual(self.packet(planning)["acceptance_thesis"], thesis)
        plan_path = self.repo / planning["request"]
        self.assertLessEqual(len(plan_path.read_bytes()), 4096)
        plan_body = self.host.parse_request(plan_path)["body"]
        self.assertIn("[[THESIS_BG]]", plan_body)
        self.assertIn("决定性实验与最强反例", plan_body)
        self.assertIn("**科学设计**", plan_body)
        self.assertIn("/general_docs/scientific_design.md", plan_body)
        self.assertEqual(self.packet(planning)["scientific_design"]["subject"], self.subject)
        self.assertIn("论文主图表", "".join(self.packet(planning)["scientific_design"]["guidance"]))

        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        self.assertEqual(self.packet(execution)["acceptance_thesis"], thesis)
        exec_path = self.repo / execution["request"]
        self.assertLessEqual(len(exec_path.read_bytes()), 4096)
        exec_body = self.host.parse_request(exec_path)["body"]
        self.assertIn("执行沿用签定协议和参数", exec_body)
        self.assertNotIn("scientific_design", self.packet(execution))

        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)
        output = self.repo / claimed["workdir"] / "observations.json"
        self.save(output, {"independent": 3})
        self.host_attempt(execution, dict(token=claimed["token"], outcome="completed", cpu_seconds=1,
                                         artifacts=[self.ptr(output)], findings=["held-out confirmed"]))
        self.ctrl.collect(self.topic)
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        self.assertEqual(self.packet(acceptance)["acceptance_thesis"], thesis)
        acc_path = self.repo / acceptance["request"]
        self.assertLessEqual(len(acc_path.read_bytes()), 4096)
        acc_body = self.host.parse_request(acc_path)["body"]
        self.assertIn("支持、反驳或未决", acc_body)
        self.assertIn("/general_docs/scientific_design.md", acc_body)
        self.assertEqual(self.packet(acceptance)["scientific_design"]["subject"], self.subject)
        self.assertIn("实现载体", "".join(self.packet(acceptance)["scientific_design"]["guidance"]))

    def test_recovery_allows_schema_invalid_done_plan_before_due_and_lists_purposes(self):
        self.pack["initial_request"] = "Stage-0a investigate original held-out performance"
        self.ctrl.register(self.pack)
        old = self.ctrl.plan_request(self.topic, self.research, self.due)
        old_body = self.host.parse_request(self.repo / old["request"])["body"]
        self.assertIn("plan.tasks[*].purpose 仅限 mainline|confirm|alternative|countercheck|recheck|correction|auxiliary|writing_evidence", old_body)

        bad_answer = self.plan_answer(self.packet(old))
        bad_answer["plan"]["tasks"][0]["purpose"] = "probe"
        self.host_attempt(old, bad_answer)
        with self.assertRaisesRegex(ValueError, "invalid task purpose"):
            self.ctrl.sign(self.topic)

        approval = self.recovery_approval(old, override_analyze_cap=True)
        new = self.ctrl.recover_readonly(self.topic, old["id"], approval, self.due)
        self.assertNotEqual(new["id"], old["id"])
        self.assertEqual(new["supersedes"], old["id"])
        self.assertTrue(new["analyze_cap_override"])
        self.assertLessEqual(len((self.repo / new["request"]).read_bytes()), 4096)

        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"]}
        with patch.dict("os.environ", env):
            mail = self.ctrl.dispatch(self.topic, new["id"])
        self.assertEqual(mail["request"], new["id"])

        self.host_attempt(new, self.plan_answer(self.packet(new)), mail_id=mail["id"])
        signed = self.ctrl.sign(self.topic)
        self.assertEqual(signed["planning_receipt"]["path"],
                         (self.repo / new["request"]).with_name("reply.json").relative_to(self.repo).as_posix())

    def test_initial_no_red_light_baseline_once_and_reconciled_blocked_replan(self):
        self.pack["initial_request"] = "Stage-0a investigate original held-out performance"
        self.ctrl.register(self.pack)
        response_path = self.repo / self.research["research"]["response"]["path"]
        saved = json.loads(response_path.read_text(encoding="utf-8"))
        saved["response"] = saved["response"].replace("Decision: continue", "Decision: baseline_once")
        self.save(response_path, saved)
        self.research["research"]["response"] = self.ptr(response_path)
        self.research["decision"] = {
            "state": "baseline_once",
            "reason": "首次独立外审限定一次性零学习数值基线判别",
            "gates": None,
            "review": None,
            "baseline": {
                "item": "reconcile",
                "scope": "同信息无学习数值判别",
                "method": "nonlearning_numerical",
                "cost_limit": "0 GPUh, CPU <= 1800s",
                "stop": "一次判别后即停",
                "evidence": [self.research["research"]["response"]["path"]],
            },
        }
        old = self.ctrl.plan_request(self.topic, self.research, self.due)
        path = self.repo / old["request"]
        attempt = "a1_deadbeef"
        blocked = {
            "id": old["id"], "kind": old["kind"], "verdict": "BLOCKED",
            "summary": "Blocked for schema fix.", "findings": [], "next": [], "artifacts": [], "gpuh": 0.0,
            "attempt_id": attempt, "evidence_digest": old["evidence_digest"],
        }
        self.save(path.with_name("reply.json"), blocked)
        self.save(path.parent / "attempts" / attempt / "last_message.txt", blocked)
        self.bridge_state["jobs"]["mail-" + old["id"]] = dict(
            request=str(path), sender="NV77", status="done", attempt_id=attempt,
            contract=old["contract"], verdict="BLOCKED", rc=0, reply_sent=True, mail_acked=True, attempts=1,
        )
        self.bridge_state["by_request_key"][old["id"]] = dict(
            primary_mail="mail-" + old["id"], status="done", attempt_id=attempt,
            topic=self.topic, kind=old["kind"], evidence_digest=old["evidence_digest"],
        )
        self.save(self.state_path, self.bridge_state)

        rec_out = self.ctrl.reconcile(self.topic, old["id"])
        self.assertEqual(rec_out["request"], old["id"])
        self.assertIsNone(self.ctrl.status(self.topic)["pending_plan"])

        approval = self.recovery_approval(old, override_analyze_cap=True)
        new = self.ctrl.plan_request(self.topic, self.research, self.due, record=approval)
        self.assertEqual(new["replaces_rejected"], old["id"])
        self.assertTrue(new["analyze_cap_override"])

        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"]}
        with patch.dict("os.environ", env):
            mail = self.ctrl.dispatch(self.topic, new["id"])
        answer = self.plan_answer(self.packet(new))
        answer["plan"]["tasks"][0]["purpose"] = "countercheck"
        answer["strategy"]["decision"] = deepcopy(self.research["decision"])
        self.host_attempt(new, answer, mail_id=mail["id"])
        signed = self.ctrl.sign(self.topic)
        self.assertEqual(signed["planning_receipt"]["path"],
                         (self.repo / new["request"]).with_name("reply.json").relative_to(self.repo).as_posix())

    def test_execution_uses_absolute_python_and_allows_manager_approved_retry_after_reconcile(self):
        import sys
        self.initial_plan()
        self.ctrl.sign(self.topic)
        old = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        body = self.host.parse_request(self.repo / old["request"])["body"]
        self.assertIn(Path(sys.executable).as_posix(), body)
        self.assertNotIn("投入前执行 python -B", body)

        path = self.repo / old["request"]
        attempt = "a1_74b9e219"
        blocked = {
            "id": old["id"], "kind": old["kind"], "verdict": "BLOCKED",
            "summary": "python.exe unavailable", "findings": [], "next": [], "artifacts": [], "gpuh": 0.0,
            "attempt_id": attempt, "evidence_digest": old["evidence_digest"],
        }
        self.save(path.with_name("reply.json"), blocked)
        self.save(path.parent / "attempts" / attempt / "reply.json", blocked)
        self.bridge_state["jobs"]["mail-" + old["id"]] = dict(
            request=str(path), sender="NV77", status="done", attempt_id=attempt,
            contract=old["contract"], verdict="BLOCKED", rc=0, reply_sent=True, mail_acked=True, attempts=1,
        )
        self.bridge_state["by_request_key"][old["id"]] = dict(
            primary_mail="mail-" + old["id"], status="done", attempt_id=attempt,
            topic=self.topic, kind=old["kind"], evidence_digest=old["evidence_digest"],
        )
        self.save(self.state_path, self.bridge_state)

        self.ctrl.reconcile(self.topic, old["id"])
        with self.assertRaisesRegex(ValueError, "one execution request"):
            self.ctrl.execution_request(self.topic, "reconcile", self.due)

        approval = self.recovery_approval(old)
        retry = self.ctrl.execution_request(self.topic, "reconcile", self.due, record=approval)
        self.assertNotEqual(retry["id"], old["id"])
        self.assertEqual(retry["replaces_rejected"], old["id"])
        retry_body = self.host.parse_request(self.repo / retry["request"])["body"]
        self.assertIn(Path(sys.executable).as_posix(), retry_body)

    def test_in_flight_batch_rebind_preserves_generation_until_accept_and_allows_gen2_dispatch(self):
        self.initial_plan()
        batch = self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)

        handoff = self.queue / "general_handoffs" / f"{self.topic}.json"
        self.save(handoff, {
            "status": "APPROVED", "topic": self.topic, "owner": self.pack["owner"],
            "from": self.pack["direction_session"], "to": "gen2-agy-session",
            "issued_by": "idea-manager", "source": "220K hard handover during in-flight execution",
        })
        self.save(self.queue / "nv_lanes.json", {"lanes": [
            dict(name="NV77", cid="gen2-agy-session", owner="idea-manager", active=True)
        ]})
        swapped = self.ctrl.rebind(self.topic, {
            "path": handoff.relative_to(self.queue).as_posix(),
            "sha256": plan_strategy.digest(handoff.read_bytes()),
        })
        self.assertTrue(swapped["in_flight"])
        self.assertEqual(swapped["session"], "gen2-agy-session")
        self.assertEqual(swapped["generation"], f"{self.topic}-1")
        self.assertEqual(swapped["pending_generation"], f"{self.topic}-2")

        output = self.repo / claimed["workdir"] / "observations.json"
        self.save(output, {"independent": 3})
        self.host_attempt(execution, dict(token=claimed["token"], outcome="completed", cpu_seconds=5,
                                          artifacts=[self.ptr(output)], findings=["held-out verified"]))
        self.ctrl.collect(self.topic)
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": "gen2-agy-session"}
        with patch.dict("os.environ", env):
            mail = self.ctrl.dispatch(self.topic, acceptance["id"])
        self.assertEqual(mail["request"], acceptance["id"])

        refs = [self.ref(output)]
        self.host_attempt(acceptance, dict(
            acceptance=dict(evidence=refs, opportunities=[], paths={batch["prepare"]["science"]["batch_paths"][0]:
                dict(impact="unchanged", failure_scope="evidence", judgment="stay undecided", evidence=refs)}),
            closeout=dict(dimensions={name: dict(judgment="undecided", evidence=refs)
                                      for name in plan_strategy.RESULTS},
                          versions=[dict(version="v1", kind="research", stage="Stage-0a", stage_complete=False,
                                         endpoint=None, proxy_improved=False, oracle_gain_pct=None,
                                         online_delta=None, evidence=refs)],
                          reviews=[], resources=dict(used="5 CPU seconds", excluded="none"),
                          goal_shift=None, evidence=refs)),
            mail_id=mail["id"])
        self.ctrl.accept(self.topic)
        after = self.ctrl.status(self.topic)
        self.assertEqual(after["generation"], f"{self.topic}-2")
        self.assertIsNone(after["batch"])

    def test_started_execution_blocked_infrastructure_receipt_can_be_collected_and_accepted(self):
        self.initial_plan()
        self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)
        output = self.repo / claimed["workdir"] / "partial.json"
        self.save(output, {"partial": True})
        path = self.repo / execution["request"]
        blocked_exec = dict(
            id=execution["id"], kind=execution["kind"], verdict="BLOCKED",
            summary="Partial infrastructure block after authorized start.",
            findings=[dict(claim="missing external source", evidence=self.ref(output), severity="major")],
            next=["hand back for acceptance"], artifacts=[self.ref(output)], gpuh=0.0,
            attempt_id=attempt, evidence_digest=execution["evidence_digest"],
            general=dict(role="execution", packet_sha256=execution["packet"]["sha256"],
                         token=claimed["token"], outcome="infrastructure",
                         artifacts=[self.ptr(output)], cpu_seconds=42, findings=[self.ref(output)]),
        )
        self.save(path.with_name("reply.json"), blocked_exec)
        self.save(path.parent / "attempts" / attempt / "reply.json", blocked_exec)
        self.bridge_state["jobs"]["mail-" + execution["id"]].update(
            status="done", verdict="BLOCKED", rc=0, reply_sent=True, mail_acked=True)
        self.bridge_state["by_request_key"][execution["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)

        collected = self.ctrl.collect(self.topic)
        self.assertEqual(collected["outcome"], "infrastructure")
        self.assertEqual(collected["spent"]["cpu_seconds"], 42)
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        self.assertEqual(self.packet(acceptance)["items"]["reconcile"]["status"], "reported")

        batch = self.ctrl.status(self.topic)["batch"]
        refs = [self.ref(output)]
        acc_path = self.repo / acceptance["request"]
        acc_attempt = "a1_01d98a19"
        blocked_acc = dict(
            id=acceptance["id"], kind=acceptance["kind"], verdict="BLOCKED",
            summary="Stage-0a incomplete; closeout recorded.",
            findings=[dict(claim="missing source", evidence=self.ref(output), severity="major")],
            next=["recheck"], artifacts=[], gpuh=0.0,
            attempt_id=acc_attempt, evidence_digest=acceptance["evidence_digest"],
            general=dict(
                role="accept", packet_sha256=acceptance["packet"]["sha256"],
                acceptance=dict(evidence=refs, opportunities=[], paths={
                    batch["prepare"]["science"]["batch_paths"][0]: dict(
                        impact="not_run", failure_scope="infrastructure",
                        judgment="uncompleted infrastructure block", evidence=refs)}),
                closeout=dict(
                    dimensions={name: dict(judgment="undecided", evidence=refs) for name in plan_strategy.RESULTS},
                    versions=[dict(version="v1", kind="infrastructure", stage="Stage-0a", stage_complete=False,
                                   endpoint=None, proxy_improved=False, oracle_gain_pct=None,
                                   online_delta=None, evidence=refs)],
                    reviews=[], resources=dict(used="42 CPU seconds", excluded="none"),
                    goal_shift=None, evidence=refs),
            ),
        )
        self.save(acc_path.with_name("reply.json"), blocked_acc)
        self.save(acc_path.parent / "attempts" / acc_attempt / "last_message.txt", blocked_acc)
        self.bridge_state["jobs"]["mail-" + acceptance["id"]] = dict(
            request=str(acc_path), sender="NV77", status="done", attempt_id=acc_attempt,
            contract=acceptance["contract"], verdict="BLOCKED", rc=0, reply_sent=True, mail_acked=True, attempts=1,
        )
        self.bridge_state["by_request_key"][acceptance["id"]] = dict(
            primary_mail="mail-" + acceptance["id"], status="done", attempt_id=acc_attempt,
            topic=self.topic, kind=acceptance["kind"], evidence_digest=acceptance["evidence_digest"],
        )
        self.save(self.state_path, self.bridge_state)
        closed = self.ctrl.accept(self.topic)
        self.assertEqual(closed["event"], batch["event"])
        self.assertIsNone(self.ctrl.status(self.topic)["batch"])

    def test_plan_request_record_allows_nonzero_gpu_infrastructure_not_run_recovery(self):
        self.initial_plan()
        batch = self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)
        output = self.repo / claimed["workdir"] / "infra_fail.json"
        self.save(output, {"error": "cuda_uuid_serialize"})
        path = self.repo / execution["request"]
        blocked_exec = dict(
            id=execution["id"], kind=execution["kind"], verdict="BLOCKED",
            summary="infrastructure failure before scoring",
            findings=[dict(claim="cuda uuid type error", evidence=self.ref(output), severity="major")],
            next=["fix serialization"], artifacts=[self.ref(output)], gpuh=0.013944,
            attempt_id=attempt, evidence_digest=execution["evidence_digest"],
            general=dict(role="execution", packet_sha256=execution["packet"]["sha256"],
                         token=claimed["token"], outcome="infrastructure",
                         artifacts=[self.ptr(output)], cpu_seconds=6.5, findings=[self.ref(output)]),
        )
        self.save(path.with_name("reply.json"), blocked_exec)
        self.save(path.parent / "attempts" / attempt / "reply.json", blocked_exec)
        self.bridge_state["jobs"]["mail-" + execution["id"]].update(
            status="done", verdict="BLOCKED", rc=0, reply_sent=True, mail_acked=True)
        self.bridge_state["by_request_key"][execution["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)

        collected = self.ctrl.collect(self.topic)
        self.assertGreater(collected["spent"]["gpu_hours"], 0)
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        refs = [self.ref(output)]
        self.host_attempt(acceptance, dict(
            acceptance=dict(evidence=refs, opportunities=[], paths={
                batch["prepare"]["science"]["batch_paths"][0]: dict(
                    impact="not_run", failure_scope="infrastructure",
                    judgment="infra failure before scoring", evidence=refs)}),
            closeout=dict(
                dimensions={name: dict(judgment="undecided", evidence=refs) for name in plan_strategy.RESULTS},
                versions=[dict(version="v1", kind="not_run", stage="Stage-0a", stage_complete=False,
                               endpoint=None, proxy_improved=False, oracle_gain_pct=None,
                               online_delta=None, evidence=refs)],
                reviews=[],
                resources=dict(used="0.013944 GPUh", excluded="none"),
                goal_shift=None, evidence=refs)))
        closed = self.ctrl.accept(self.topic)

        st = self.ctrl.status(self.topic)
        acc_sha = st["history"][-1]["acceptance"]["sha256"]
        approval_rel = f"general_recoveries/{self.topic}/{closed['event']}.json"
        approval_file = self.state_path.parent / approval_rel
        approval_file.parent.mkdir(parents=True, exist_ok=True)
        approval_bytes = json.dumps(dict(
            status="APPROVED", issued_by="idea-manager", override_analyze_cap=True,
            topic=self.topic, event=closed["event"], role="plan",
            generation=st["generation"], acceptance_sha256=acc_sha,
            direction_session=self.bridge.lane(st["pack"]["direction"])[0],
            source="manager approved micro-GPUh infra recovery",
            unavailable="infra failure before scoring",
        ), ensure_ascii=False).encode("utf-8")
        approval_file.write_bytes(approval_bytes)
        record = dict(path=approval_rel, sha256=plan_strategy.digest(approval_bytes))

        replan = self.ctrl.plan_request(
            self.topic, dict(self.research, stage="Stage-0a"), self.due, record=record)
        self.assertEqual(replan["replaces_not_run_event"], closed["event"])
        self.assertTrue(replan["cap_approval"]["approval"]["override_analyze_cap"])

    def test_recover_readonly_propagates_override_with_prior_topic_plans(self):
        self.pack["initial_request"] = "Stage-0a investigate original held-out performance"
        self.ctrl.register(self.pack)
        first = self.ctrl.plan_request(self.topic, self.research, self.due)
        self.host_attempt(first)
        self.bridge_state["jobs"]["mail-" + first["id"]].update(status="done", rc=0, verdict="BLOCKED")
        self.bridge_state["by_request_key"][first["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)
        self.expire_bridge_clock()
        second = self.ctrl.recover_readonly(
            self.topic, first["id"], self.recovery_approval(first, override_analyze_cap=True), self.due)
        self.host_attempt(second)
        self.bridge_state["jobs"]["mail-" + second["id"]].update(status="done", rc=-9, verdict="BLOCKED")
        self.bridge_state["by_request_key"][second["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)
        self.expire_bridge_clock()
        third = self.ctrl.recover_readonly(
            self.topic, second["id"], self.recovery_approval(second, override_analyze_cap=True), self.due)
        self.assertTrue(third["analyze_cap_override"])
        parsed = self.host.parse_request(self.repo / third["request"])
        self.assertIs(parsed["meta"]["override_analyze_cap"], True)
        env = {"AUTO_RESEARCH_MODE": "explore", "AUTO_RESEARCH_DIRECTION": "NV77",
               "AUTO_RESEARCH_DIRECTION_SESSION": self.pack["direction_session"]}
        with patch.dict("os.environ", env), patch.object(
            self.host.ar_mail, "send", return_value={"id": "mail-third", "to": "gpt"}
        ):
            dispatched = self.ctrl.dispatch(self.topic, third["id"])
        self.assertEqual(dispatched["request"], third["id"])

    def test_recover_readonly_allows_done_reply_rejected_by_summary_before_due(self):
        self.ctrl.register(self.pack)
        old = self.ctrl.plan_request(self.topic, self.research, self.due)
        attempt = self.host_attempt(old)
        plan_path = self.repo / old["request"]
        bad_reply = dict(
            id=old["id"], kind=old["kind"], verdict="OK",
            summary="plan with fatal finding",
            findings=[dict(claim="fatal schema", evidence=old["request"], severity="fatal")],
            next=["fix"], artifacts=[], gpuh=0.0,
            attempt_id=attempt, evidence_digest=old["evidence_digest"],
            general=self.plan_answer(self.packet(old)),
        )
        self.save(plan_path.with_name("reply.json"), bad_reply)
        self.save(plan_path.parent / "attempts" / attempt / "reply.json", bad_reply)
        self.bridge_state["jobs"]["mail-" + old["id"]].update(
            status="done", verdict="OK", rc=0, reply_sent=True, mail_acked=True)
        self.bridge_state["by_request_key"][old["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)

        replacement = self.ctrl.recover_readonly(
            self.topic, old["id"], self.recovery_approval(old), self.due)
        self.assertEqual(replacement["supersedes"], old["id"])
        self.assertEqual(self.ctrl.status(self.topic)["pending_plan"], replacement["id"])

    def test_accept_allows_done_with_fatal_finding_when_closeout_complete(self):
        self.initial_plan()
        batch = self.ctrl.sign(self.topic)
        execution = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(execution)
        claimed = self.ctrl.start(self.topic, execution["id"], attempt)
        output = self.repo / claimed["workdir"] / "out.json"
        self.save(output, {"ok": True})
        self.host_attempt(execution, dict(
            token=claimed["token"], outcome="completed",
            artifacts=[self.ptr(output)], cpu_seconds=5, findings=[self.ref(output)]))
        self.ctrl.collect(self.topic)
        acceptance = self.ctrl.acceptance_request(self.topic, self.due)
        acc_attempt = self.host_attempt(acceptance)
        acc_path = self.repo / acceptance["request"]
        refs = [self.ref(output)]
        fatal_done_reply = dict(
            id=acceptance["id"], kind=acceptance["kind"], verdict="DONE",
            summary="accepted not_run with fatal finding recorded",
            findings=[dict(claim="protocol mismatch before GPU", evidence=self.ref(output), severity="fatal")],
            next=["fix script"], artifacts=[], gpuh=0.0,
            attempt_id=acc_attempt, evidence_digest=acceptance["evidence_digest"],
            general=dict(
                role="accept", packet_sha256=acceptance["packet"]["sha256"],
                acceptance=dict(evidence=refs, opportunities=[], paths={
                    batch["prepare"]["science"]["batch_paths"][0]: dict(
                        impact="not_run", failure_scope="infrastructure",
                        judgment="protocol mismatch before GPU", evidence=refs)}),
                closeout=dict(
                    dimensions={name: dict(judgment="undecided", evidence=refs) for name in plan_strategy.RESULTS},
                    versions=[], reviews=[], resources=dict(used="5 CPU seconds", excluded="none"),
                    goal_shift=None, evidence=refs),
            ),
        )
        self.save(acc_path.with_name("reply.json"), fatal_done_reply)
        self.save(acc_path.parent / "attempts" / acc_attempt / "reply.json", fatal_done_reply)
        self.bridge_state["jobs"]["mail-" + acceptance["id"]].update(
            status="done", verdict="DONE", rc=0, reply_sent=True, mail_acked=True)
        self.bridge_state["by_request_key"][acceptance["id"]]["status"] = "done"
        self.save(self.state_path, self.bridge_state)

        closed = self.ctrl.accept(self.topic)
        self.assertEqual(closed["event"], batch["event"])
        self.assertIsNone(self.ctrl.status(self.topic)["batch"])

    def test_started_reconcile_needed_zero_side_effect_can_reconcile_and_retry(self):
        self.initial_plan()
        self.ctrl.sign(self.topic)
        first = self.ctrl.execution_request(self.topic, "reconcile", self.due)
        attempt = self.host_attempt(first)
        claimed = self.ctrl.start(self.topic, first["id"], attempt)
        # Simulate Task Scheduler / server restart interrupt after start.json with zero workdir side effects
        self.bridge_state["jobs"]["mail-" + first["id"]].update(
            status="reconcile_needed", pid=None, rc=-1, note="interrupted after start.json")
        self.bridge_state["by_request_key"][first["id"]]["status"] = "reconcile_needed"
        self.save(self.state_path, self.bridge_state)

        approval = self.recovery_approval(first, zero_side_effect_verified=True)
        reconciled = self.ctrl.reconcile(self.topic, first["id"], record=approval)
        self.assertEqual(reconciled["request"], first["id"])
        # start.json must remain intact on disk
        self.assertTrue((self.repo / first["request"]).with_name("start.json").is_file())
        self.assertEqual(self.ctrl.status(self.topic)["batch"]["items"]["reconcile"]["status"], "not_run")

        # Retrying execution_request with the same manager approval should succeed cleanly
        second = self.ctrl.execution_request(self.topic, "reconcile", self.due, record=approval)
        self.assertNotEqual(second["id"], first["id"])
        self.assertEqual(second["replaces_rejected"], first["id"])

    def test_plan_request_extra_evidence_mounts_scoped_files_and_rejects_escape(self):
        self.ctrl.register(self.pack)
        exp_dir = self.repo / self.pack["experiment_dir"]
        manifest = exp_dir / "seed_manifest.json"
        probe_py = exp_dir / "run_stage0a_probe.py"
        outside = self.repo / "outside_secret.txt"
        self.save(manifest, {"seeds": [1, 2, 3]})
        probe_py.write_text("print('ok')\n", encoding="utf-8")
        outside.write_text("nope\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "must stay inside topic experiment_dir"):
            self.ctrl.plan_request(
                self.topic, self.research, self.due,
                extra_evidence=[outside.relative_to(self.repo).as_posix()],
            )

        rec = self.ctrl.plan_request(
            self.topic, self.research, self.due,
            extra_evidence=[
                manifest.relative_to(self.repo).as_posix(),
                str(probe_py),
            ],
        )
        req_text = (self.repo / rec["request"]).read_text(encoding="utf-8")
        self.assertIn("seed_manifest.json", req_text)
        self.assertIn("run_stage0a_probe.py", req_text)
        pkt = json.loads((self.repo / rec["packet"]["path"]).read_text(encoding="utf-8"))
        extra_paths = [e["path"] for e in pkt["extra_evidence"]]
        self.assertEqual(len(extra_paths), 2)
        self.assertTrue(all(len(e["sha256"]) == 64 for e in pkt["extra_evidence"]))


if __name__ == "__main__":
    unittest.main()
